"""LoRA ranks up to 256 and the 4 GiB submission / adapter byte caps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1 import config
from teutonic_m1.model.config import LoopedQwenConfig
from teutonic_m1.model.modeling import LoopedQwenForCausalLM
from teutonic_m1.protocol.adapter import validate_adapter
from teutonic_m1.storage import r2
from teutonic_m1.trainer import train_full_layer

FOUR_GIB = 4 * 1024 * 1024 * 1024
# Measured on live epoch-31 bf16 full-layer submissions for teutonic-looped-qwen-35b:
# 12,480,512 LoRA bytes per rank unit + 2,359,296 delta bytes + 81,048 header bytes.
LORA_BYTES_PER_RANK = 12_480_512
DELTA_BYTES = 2_359_296
HEADER_BYTES = 81_048


def _tiny_base(out_dir: Path) -> tuple[Path, dict[str, tuple[int, ...]]]:
    torch.manual_seed(0)
    cfg = LoopedQwenConfig(
        vocab_size=260,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        num_loops=2,
        max_position_embeddings=128,
        sandwich_norm=True,
        prelude_reinjection=True,
        loop_modulation="adaln",
        tie_word_embeddings=False,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    LoopedQwenForCausalLM(cfg).save_pretrained(str(out_dir))
    model = LoopedQwenForCausalLM.from_pretrained(str(out_dir), dtype=torch.float32)
    return out_dir, {n: tuple(p.shape) for n, p in model.named_parameters()}


def test_byte_caps_are_4_gib():
    assert config.MAX_LORA_RANK == 256
    assert config.DEFAULT_LORA_RANK == 16
    assert config.MAX_ADAPTER_BYTES == FOUR_GIB
    assert r2.DEFAULT_MAX_SUBMISSION_BYTES == FOUR_GIB
    # Stay under Cloudflare R2's 5 GiB single-PUT limit.
    assert FOUR_GIB < 5 * 1024 * 1024 * 1024


def test_rank256_bf16_submission_fits_4_gib():
    size_r256 = HEADER_BYTES + 256 * LORA_BYTES_PER_RANK + DELTA_BYTES
    assert size_r256 == 3_197_451_416
    assert size_r256 < r2.DEFAULT_MAX_SUBMISSION_BYTES
    assert size_r256 < config.MAX_ADAPTER_BYTES


def test_cli_defaults_use_4_gib():
    from teutonic_m1 import cli

    vp = cli._build_validator_parser() if hasattr(cli, "_build_validator_parser") else None
    if vp is None:
        pytest.skip("validator parser builder not exposed")
    pre = vp.parse_args(["publish-presigned"])
    assert pre.max_bytes == FOUR_GIB


def test_miner_run_accepts_rank_and_alpha_flags():
    from teutonic_m1 import cli

    mp = cli._build_miner_parser()
    a = mp.parse_args(["run", "--uid", "1"])
    assert a.rank == 16 and a.alpha is None
    a = mp.parse_args(["run", "--uid", "1", "--rank", "256", "--alpha", "512"])
    assert a.rank == 256 and a.alpha == 512


def test_validate_adapter_accepts_rank_256_and_rejects_257(tmp_path: Path):
    base_dir, shapes = _tiny_base(tmp_path / "base")
    tokens = torch.randint(0, 260, (2, 32))
    out = tmp_path / "r256"
    train_full_layer(
        base_dir=str(base_dir),
        tokens=tokens,
        out_dir=str(out),
        rank=256,
        alpha=512,
        steps=1,
        seed=0,
        save_dtype="bfloat16",
    )
    res = validate_adapter(out, expected_shapes=shapes, require_full_coverage=True)
    assert res.valid, res.errors
    assert res.rank == 256

    cfg_path = out / config.ADAPTER_CONFIG_FILE
    cfg = json.loads(cfg_path.read_text())
    cfg["r"] = 257
    cfg_path.write_text(json.dumps(cfg))
    bad = validate_adapter(out, expected_shapes=shapes)
    assert not bad.valid and any("rank" in e.lower() for e in bad.errors)


def _sparse(path: Path, size: int) -> None:
    with open(path, "wb") as f:
        f.truncate(size)


def test_validate_adapter_size_cap_4_gib(tmp_path: Path):
    ok = tmp_path / "ok"
    ok.mkdir()
    (ok / config.ADAPTER_CONFIG_FILE).write_text(json.dumps({"r": 256, "lora_alpha": 512, "format_version": 2}))
    _sparse(ok / config.ADAPTER_WEIGHTS_FILE, 3_197_451_416)  # ~r=256 bf16 size, > old 1 GiB cap
    res = validate_adapter(ok)
    assert not any("exceeds max_bytes" in e for e in res.errors), res.errors

    big = tmp_path / "big"
    big.mkdir()
    (big / config.ADAPTER_CONFIG_FILE).write_text(json.dumps({"r": 256, "lora_alpha": 512, "format_version": 2}))
    _sparse(big / config.ADAPTER_WEIGHTS_FILE, FOUR_GIB + 1)
    res = validate_adapter(big)
    assert not res.valid and any(f"exceeds max_bytes={FOUR_GIB}" in e for e in res.errors), res.errors


def test_upload_size_cap_4_gib(tmp_path: Path):
    big = tmp_path / "big.safetensors"
    _sparse(big, FOUR_GIB + 1)
    with pytest.raises(ValueError, match=f"exceeds max_bytes={FOUR_GIB}"):
        r2.upload_adapter_via_presigned_url("http://127.0.0.1:9/never", big)
