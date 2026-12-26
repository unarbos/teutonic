"""Unit tests for teutonic_m1.trainer (CPU-only, no network)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from teutonic_m1 import config
from teutonic_m1.data import EpochSampler, SimpleByteTokenizer
from teutonic_m1.trainer import adapter_weights_sha256, train_lora, train_mock_miners
from teutonic_m1.trainer.train_lora import main as cli_main


def _make_tiny_qwen_checkpoint(out_dir: Path, vocab_size: int = 260, seed: int = 0) -> Path:
    """Create and save a tiny Qwen2ForCausalLM checkpoint with q/k/v/o/gate/up/down projections."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    return out_dir


def _eval_model_loss(base_dir: Path, adapter_dir: Path | None, tokens: np.ndarray) -> float:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    batch = torch.as_tensor(tokens, dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=batch, labels=batch)
    return float(out.loss.item())


def test_light_top_level_imports():
    code = (
        "import sys; import teutonic_m1.trainer; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert 'peft' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_train_lora_reduces_loss_and_peft_format(tmp_path: Path):
    base_dir = _make_tiny_qwen_checkpoint(tmp_path / "base", vocab_size=260, seed=42)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=1, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=1, train_tokens_per_miner=128, eval_tokens=64, seq_len=32
    )
    tokens_path = tmp_path / "train.npy"
    np.save(tokens_path, ep.miner_train[0])

    adapter_dir = tmp_path / "adapter_sft"
    res = train_lora(
        base_dir=base_dir,
        tokens=tokens_path,
        out_dir=adapter_dir,
        rank=4,
        alpha=8,
        steps=20,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        mode="sft",
        seed=0,
    )

    assert res.final_loss < res.initial_loss, (
        f"Expected training to reduce loss: initial={res.initial_loss:.4f}, final={res.final_loss:.4f}"
    )

    # Check PEFT / vLLM-compatible files
    cfg_path = adapter_dir / config.ADAPTER_CONFIG_FILE
    weights_path = adapter_dir / config.ADAPTER_WEIGHTS_FILE
    assert cfg_path.exists()
    assert weights_path.exists()

    ac = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert ac["peft_type"] == "LORA"
    assert ac["r"] == 4
    assert ac["lora_alpha"] == 8
    assert ac["lora_dropout"] == 0.0
    assert ac["bias"] == "none"
    assert set(ac["target_modules"]) == set(config.LORA_TARGET_MODULES)

    expected_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    assert res.lora_ref.sha256 == expected_sha
    assert adapter_weights_sha256(adapter_dir) == expected_sha

    from safetensors.torch import load_file

    st = load_file(str(weights_path))
    assert len(st) == 2 * len(config.LORA_TARGET_MODULES) * 2  # 2 layers * 7 projs * (A, B)
    for k, tensor in st.items():
        assert k.startswith("base_model.model.")
        assert k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")
        if k.endswith(".lora_A.weight"):
            assert tensor.shape[0] == 4
        else:
            assert tensor.shape[1] == 4

    # Reload via PEFT and confirm loss matches reduced loss
    base_loss = _eval_model_loss(base_dir, None, ep.miner_train[0])
    reloaded_loss = _eval_model_loss(base_dir, adapter_dir, ep.miner_train[0])
    assert reloaded_loss < base_loss
    assert abs(reloaded_loss - res.final_loss) < 1e-4


def test_train_lora_poison_modes_increase_loss(tmp_path: Path):
    base_dir = _make_tiny_qwen_checkpoint(tmp_path / "base", vocab_size=260, seed=11)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=2, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=1, train_tokens_per_miner=128, eval_tokens=64, seq_len=32
    )
    seqs = ep.miner_train[0]
    base_loss = _eval_model_loss(base_dir, None, seqs)

    ascent_res = train_lora(
        base_dir=base_dir,
        tokens=seqs,
        out_dir=tmp_path / "poison_ascent",
        rank=4,
        alpha=8,
        steps=10,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        mode="ascent",
        seed=1,
    )
    assert ascent_res.final_loss > ascent_res.initial_loss
    assert _eval_model_loss(base_dir, Path(ascent_res.lora_ref.path), seqs) > base_loss

    noise_res = train_lora(
        base_dir=base_dir,
        tokens=seqs,
        out_dir=tmp_path / "poison_noise",
        rank=4,
        alpha=8,
        steps=0,
        device="cpu",
        mode="noise",
        noise_std=2.0,
        seed=2,
    )
    from safetensors.torch import load_file

    noise_st = load_file(str(Path(noise_res.lora_ref.path) / config.ADAPTER_WEIGHTS_FILE))
    ascent_st = load_file(str(Path(ascent_res.lora_ref.path) / config.ADAPTER_WEIGHTS_FILE))
    noise_norm = sum(float(t.float().norm().item()) for t in noise_st.values())
    ascent_norm = sum(float(t.float().norm().item()) for t in ascent_st.values())
    assert noise_norm > 5.0 * ascent_norm, (
        f"Expected high-noise poison norm ({noise_norm:.2f}) >> normal ({ascent_norm:.2f})"
    )


def test_train_mock_miners_disjoint_and_poison(tmp_path: Path):
    base_dir = _make_tiny_qwen_checkpoint(tmp_path / "base", vocab_size=260, seed=7)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=9, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=4, train_tokens_per_miner=128, eval_tokens=64, seq_len=32
    )

    refs = train_mock_miners(
        base_dir=base_dir,
        epoch_data=ep,
        n_miners=4,
        out_dir=tmp_path / "miners",
        poison={2: "ascent", 3: "noise"},
        rank=4,
        alpha=8,
        steps=12,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        seed=5,
        noise_std=1.0,
    )

    assert len(refs) == 4
    assert [r.uid for r in refs] == [0, 1, 2, 3]
    assert len({r.sha256 for r in refs}) == 4  # all distinct adapters

    # Honest miners improve on their train slice; poison miners degrade vs base
    for uid in (0, 1):
        b_loss = _eval_model_loss(base_dir, None, ep.miner_train[uid])
        m_loss = _eval_model_loss(base_dir, Path(refs[uid].path), ep.miner_train[uid])
        assert m_loss < b_loss

    # Ascent miner degrades loss vs base; noise miner has huge weight norm
    b_loss_2 = _eval_model_loss(base_dir, None, ep.miner_train[2])
    m_loss_2 = _eval_model_loss(base_dir, Path(refs[2].path), ep.miner_train[2])
    assert m_loss_2 > b_loss_2

    from safetensors.torch import load_file

    honest_st = load_file(str(Path(refs[0].path) / config.ADAPTER_WEIGHTS_FILE))
    noise_st = load_file(str(Path(refs[3].path) / config.ADAPTER_WEIGHTS_FILE))
    honest_norm = sum(float(t.float().norm().item()) for t in honest_st.values())
    noise_norm = sum(float(t.float().norm().item()) for t in noise_st.values())
    assert noise_norm > 5.0 * honest_norm


def test_train_lora_cli(tmp_path: Path, capsys):
    base_dir = _make_tiny_qwen_checkpoint(tmp_path / "base", vocab_size=260, seed=3)
    tokens_path = tmp_path / "toks.npy"
    np.save(tokens_path, np.arange(128, dtype=np.int64) % 256)
    out_dir = tmp_path / "cli_out"

    rc = cli_main(
        [
            "--base",
            str(base_dir),
            "--tokens",
            str(tokens_path),
            "--out",
            str(out_dir),
            "--rank",
            "4",
            "--alpha",
            "8",
            "--steps",
            "5",
            "--lr",
            "0.005",
            "--batch",
            "2",
            "--seq-len",
            "32",
            "--device",
            "cpu",
            "--mode",
            "sft",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["mode"] == "sft"
    assert payload["final_loss"] < payload["initial_loss"]
    assert (out_dir / config.ADAPTER_CONFIG_FILE).exists()
    assert (out_dir / config.ADAPTER_WEIGHTS_FILE).exists()
