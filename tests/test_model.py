"""CPU-only unit tests for Module A (teutonic_m1.model)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from teutonic_m1.config import (
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    LORA_TARGET_MODULES,
    VOCAB_SIZE,
)


def _micro_config(**overrides):
    """Very small config for ultra-fast exactness & ablation unit tests."""
    from teutonic_m1.model.config import LoopedQwenConfig

    defaults = dict(
        vocab_size=257,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_loops=3,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        max_position_embeddings=128,
        sandwich_norm=True,
        prelude_reinjection=True,
        loop_modulation="adaln",
        initializer_range=0.02,
        scale="tiny",
    )
    defaults.update(overrides)
    return LoopedQwenConfig(**defaults)


def test_lazy_top_level_import():
    """Importing teutonic_m1.model and vllm_plugin must not import torch/transformers/vllm."""
    code = (
        "import sys; "
        "import teutonic_m1.model; "
        "import teutonic_m1.model.vllm_plugin as vp; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'transformers' not in sys.modules, 'transformers eagerly imported'; "
        "assert 'vllm' not in sys.modules, 'vllm eagerly imported'; "
        "assert hasattr(vp, 'VllmLoopedQwenForCausalLM'); "
        "assert hasattr(vp, 'register')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"


def test_configs_and_parameter_counts():
    from teutonic_m1.model.config import CONFIGS, count_parameters, get_config
    from teutonic_m1.model.modeling import LoopedQwenForCausalLM

    cfg_35b = get_config("35b")
    assert cfg_35b.model_type == "looped_qwen"
    assert cfg_35b.vocab_size == VOCAB_SIZE
    assert cfg_35b.scale == "35b"
    params_35b = count_parameters(cfg_35b)
    assert 33_000_000_000 <= params_35b <= 37_000_000_000, (
        f"35b physical params {params_35b:,} outside [33B, 37B]"
    )
    assert cfg_35b.estimate_num_parameters() == params_35b

    cfg_tiny = get_config("tiny")
    assert cfg_tiny.scale == "tiny"
    params_tiny = count_parameters(cfg_tiny)
    assert 20_000_000 <= params_tiny <= 80_000_000

    # Verify get_config returns independent copies
    cfg_tiny.hidden_size = 999
    assert CONFIGS["tiny"].hidden_size != 999

    with pytest.raises(ValueError):
        get_config("nonexistent")

    # Verify exact integer parameter count match across architectural variants
    for tie in (True, False):
        for sandwich in (True, False):
            for reinj in (True, False):
                for mod in ("adaln", "none"):
                    cfg = _micro_config(
                        tie_word_embeddings=tie,
                        sandwich_norm=sandwich,
                        prelude_reinjection=reinj,
                        loop_modulation=mod,
                    )
                    model = LoopedQwenForCausalLM(cfg)
                    actual = sum(p.numel() for p in model.parameters())
                    expected = count_parameters(cfg)
                    assert actual == expected, (
                        f"Mismatch for tie={tie}, sandwich={sandwich}, reinj={reinj}, mod={mod}: "
                        f"actual={actual} != expected={expected}"
                    )


def test_manual_forward_and_loss_agreement():
    """Verify HF LoopedQwenForCausalLM logits and loss match a manual step-by-step reference."""
    from teutonic_m1.model.modeling import (
        LoopedQwenForCausalLM,
        apply_rotary_pos_emb,
        repeat_kv,
    )

    torch.manual_seed(123)
    cfg = _micro_config(num_loops=2, tie_word_embeddings=False)
    model = LoopedQwenForCausalLM(cfg)
    model.apply_takase_init(seed=123)
    # Set non-zero AdaLN scale/shift so modulation is genuinely exercised
    with torch.no_grad():
        model.model.loop_adaln_scale.uniform_(-0.2, 0.2)
        model.model.loop_adaln_shift.uniform_(-0.1, 0.1)
    model.eval()

    bsz, seq_len = 2, 7
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    labels = input_ids.clone()
    labels[0, 0] = -100  # also test ignore_index

    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels, use_cache=False)

        # Manual forward computation
        def rms_norm(x, weight, eps):
            x_f = x.float()
            y = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
            return weight * y.to(x.dtype)

        pos_ids = torch.arange(seq_len).unsqueeze(0).expand(bsz, -1)
        cos, sin = model.model.rotary_emb(model.model.embed_tokens(input_ids), pos_ids)

        def run_layer(layer, h):
            res = h
            x = rms_norm(h, layer.input_layernorm.weight, cfg.rms_norm_eps)
            q = layer.self_attn.q_proj(x).view(bsz, seq_len, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(x).view(bsz, seq_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(x).view(bsz, seq_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = repeat_kv(k, cfg.num_attention_heads // cfg.num_key_value_heads)
            v = repeat_kv(v, cfg.num_attention_heads // cfg.num_key_value_heads)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(cfg.head_dim)
            causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
            attn_out = layer.self_attn.o_proj(attn)
            if cfg.sandwich_norm:
                attn_out = rms_norm(attn_out, layer.post_self_attn_layernorm.weight, cfg.rms_norm_eps)
            h = res + attn_out

            res = h
            x = rms_norm(h, layer.post_attention_layernorm.weight, cfg.rms_norm_eps)
            mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(x)) * layer.mlp.up_proj(x))
            if cfg.sandwich_norm:
                mlp_out = rms_norm(mlp_out, layer.post_mlp_layernorm.weight, cfg.rms_norm_eps)
            return res + mlp_out

        h = model.model.embed_tokens(input_ids)
        for layer in model.model.prelude:
            h = run_layer(layer, h)
        prelude_h = h
        for r in range(cfg.num_loops):
            g = torch.sigmoid(model.model.prelude_reinjection_gate[r])
            h = (1.0 - g) * h + g * prelude_h
            h = rms_norm(h, model.model.loop_adaln_norm.weight, cfg.rms_norm_eps) * (
                1.0 + model.model.loop_adaln_scale[r]
            ) + model.model.loop_adaln_shift[r]
            for layer in model.model.core:
                h = run_layer(layer, h)
        for layer in model.model.coda:
            h = run_layer(layer, h)
        h = rms_norm(h, model.model.norm.weight, cfg.rms_norm_eps)
        manual_logits = model.lm_head(h)

        manual_loss = F.cross_entropy(
            manual_logits[:, :-1, :].contiguous().float().view(-1, cfg.vocab_size),
            labels[:, 1:].contiguous().view(-1),
            ignore_index=-100,
        )

    assert torch.allclose(out.logits, manual_logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out.loss, manual_loss, atol=1e-6, rtol=1e-6)


def test_distinct_per_loop_kv_cache_slots():
    """Prefill + incremental decode with KV cache matches full forward, with distinct slots per loop."""
    from teutonic_m1.model.modeling import LoopedQwenForCausalLM

    cfg = _micro_config(num_prelude_layers=1, num_core_layers=2, num_coda_layers=1, num_loops=3)
    model = LoopedQwenForCausalLM(cfg)
    model.apply_takase_init(seed=7)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        full_logits = model(input_ids=input_ids, use_cache=False).logits

        # Prefill 6 tokens, then decode 4 tokens one-by-one
        out = model(input_ids=input_ids[:, :6], use_cache=True)
        past = out.past_key_values
        logits_chunks = [out.logits]
        for t in range(6, 10):
            step_out = model(input_ids=input_ids[:, t : t + 1], past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            logits_chunks.append(step_out.logits)
        cached_logits = torch.cat(logits_chunks, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4)

    # Check that there are exactly effective_num_layers distinct cache slots
    assert len(past) == cfg.effective_num_layers
    # Verify loop 0 and loop 1 of core layer 0 have distinct cached K tensors
    slot_loop0 = cfg.kv_slot_core(0, 0)
    slot_loop1 = cfg.kv_slot_core(1, 0)
    k0 = past.layers[slot_loop0].keys
    k1 = past.layers[slot_loop1].keys
    assert k0.shape == k1.shape
    assert not torch.allclose(k0, k1), "Core loop 0 and loop 1 must have distinct KV cache entries"


def test_peft_lora_attachment_and_training_step(tmp_path: Path):
    """PEFT LoRA attaches to all target modules on tiny model and reduces loss on a toy batch."""
    from peft import LoraConfig, TaskType, get_peft_model
    from safetensors.torch import load_file

    from teutonic_m1.model.config import get_config
    from teutonic_m1.model.modeling import LoopedQwenForCausalLM

    cfg = get_config("tiny")
    base = LoopedQwenForCausalLM(cfg)
    base.apply_takase_init(seed=0)

    lora_cfg = LoraConfig(
        r=DEFAULT_LORA_RANK,
        lora_alpha=DEFAULT_LORA_ALPHA,
        target_modules=list(LORA_TARGET_MODULES),
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base, lora_cfg)

    # Verify all physical layers (prelude + core + coda) received LoRA on all 7 projections
    lora_a_keys = [n for n, _ in peft_model.named_parameters() if "lora_A" in n]
    expected_modules = cfg.physical_num_layers * len(LORA_TARGET_MODULES)
    assert len(lora_a_keys) == expected_modules
    assert any("model.prelude.0.self_attn.q_proj" in k for k in lora_a_keys)
    assert any("model.core.0.mlp.gate_proj" in k for k in lora_a_keys)
    assert any("model.coda.0.self_attn.o_proj" in k for k in lora_a_keys)

    # Save adapter and inspect safetensors key layout (SPEC.md section 3)
    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(str(adapter_dir))
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "adapter_model.safetensors").is_file()
    adapter_tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    assert len(adapter_tensors) == 2 * expected_modules
    assert "base_model.model.model.core.0.self_attn.q_proj.lora_A.weight" in adapter_tensors
    assert "base_model.model.model.core.0.self_attn.q_proj.lora_B.weight" in adapter_tensors

    # Quick 4-step gradient descent check: loss decreases
    peft_model.train()
    opt = torch.optim.AdamW(peft_model.parameters(), lr=1e-3)
    tokens = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)
    losses = []
    for _ in range(4):
        opt.zero_grad()
        loss = peft_model(input_ids=tokens, labels=tokens).loss
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Expected LoRA training loss to decrease, got {losses}"


def test_save_and_auto_from_pretrained_roundtrip(tmp_path: Path):
    from transformers import AutoConfig, AutoModelForCausalLM

    from teutonic_m1.model.modeling import LoopedQwenForCausalLM

    cfg = _micro_config(tie_word_embeddings=True)
    model = LoopedQwenForCausalLM(cfg)
    model.apply_takase_init(seed=99)
    model.eval()

    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(str(ckpt_dir))

    loaded_cfg = AutoConfig.from_pretrained(str(ckpt_dir))
    assert loaded_cfg.model_type == "looped_qwen"
    loaded = AutoModelForCausalLM.from_pretrained(str(ckpt_dir))
    loaded.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 6))
    with torch.no_grad():
        y1 = model(input_ids=x).logits
        y2 = loaded(input_ids=x).logits
    assert torch.allclose(y1, y2, atol=0.0, rtol=0.0)


def test_init_checkpoint_cli_sharded_and_takase_init(tmp_path: Path):
    """CLI writes sharded safetensors + config.json + tokenizer, loads cleanly, and applies Takase init."""
    from transformers import AutoModelForCausalLM

    from teutonic_m1.model.config import get_config
    from teutonic_m1.model.init_checkpoint import main as init_main

    out_dir = tmp_path / "tiny_sharded"
    rc = init_main(
        [
            "--scale",
            "tiny",
            "--out",
            str(out_dir),
            "--seed",
            "42",
            "--dtype",
            "float32",
            "--max-shard-size",
            "30MB",
            "--offline",
        ]
    )
    assert rc == 0

    # Sharded safetensors + index + config + stub tokenizer
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()

    cfg_json = json.loads((out_dir / "config.json").read_text())
    assert cfg_json["model_type"] == "looped_qwen"
    assert cfg_json["architectures"] == ["LoopedQwenForCausalLM"]

    tok_json = json.loads((out_dir / "tokenizer_config.json").read_text())
    assert tok_json["teutonic_stub_tokenizer"] is True

    # Load back with AutoModelForCausalLM and verify zero missing/unexpected keys
    model, load_info = AutoModelForCausalLM.from_pretrained(
        str(out_dir), output_loading_info=True
    )
    assert not load_info["missing_keys"]
    assert not load_info["unexpected_keys"]

    # Verify Takase depth-scaled init ratio on residual output projections
    cfg = get_config("tiny")
    expected_ratio = 1.0 / math.sqrt(2.0 * cfg.effective_num_layers)
    gate_std = model.model.core[0].mlp.gate_proj.weight.std().item()
    down_std = model.model.core[0].mlp.down_proj.weight.std().item()
    observed_ratio = down_std / gate_std
    assert abs(observed_ratio - expected_ratio) < 0.05, (
        f"Takase init ratio mismatch: observed {observed_ratio:.4f}, expected {expected_ratio:.4f}"
    )

    # Forward pass produces finite logits
    x = torch.randint(0, cfg.vocab_size, (1, 5))
    with torch.no_grad():
        logits = model(input_ids=x).logits
    assert torch.isfinite(logits).all()

    # Verify --tokenizer-dir copies local tokenizer files
    fake_tok = tmp_path / "local_tok"
    fake_tok.mkdir()
    (fake_tok / "tokenizer.json").write_text('{"version": "1.0"}\n')
    (fake_tok / "tokenizer_config.json").write_text('{"custom": true}\n')

    out_dir2 = tmp_path / "tiny_local_tok"
    rc2 = init_main(
        [
            "--scale",
            "tiny",
            "--out",
            str(out_dir2),
            "--seed",
            "42",
            "--dtype",
            "bfloat16",
            "--tokenizer-dir",
            str(fake_tok),
        ]
    )
    assert rc2 == 0
    assert (out_dir2 / "tokenizer.json").read_text() == '{"version": "1.0"}\n'
    assert json.loads((out_dir2 / "tokenizer_config.json").read_text())["custom"] is True


def test_vllm_plugin_metadata_and_registration(monkeypatch):
    """vllm_plugin exposes SupportsLoRA metadata and registers cleanly when vLLM is mocked."""
    import types

    from teutonic_m1.model import vllm_plugin

    cls = vllm_plugin.VllmLoopedQwenForCausalLM
    assert cls.packed_modules_mapping == {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    assert set(cls.supported_lora_modules) == {
        "qkv_proj",
        "o_proj",
        "gate_up_proj",
        "down_proj",
    }
    assert "embed_tokens" in cls.embedding_modules
    assert "lm_head" in cls.embedding_modules

    if not vllm_plugin.VLLM_AVAILABLE:
        with pytest.raises(ImportError):
            cls()
        with pytest.raises(ImportError):
            vllm_plugin.register()

    # Mock vllm.ModelRegistry to verify register() wires the right model name & class
    registered = {}

    class _FakeRegistry:
        @staticmethod
        def register_model(arch_name, model_cls):
            registered[arch_name] = model_cls

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.ModelRegistry = _FakeRegistry
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(vllm_plugin, "VLLM_AVAILABLE", True)

    vllm_plugin.register_vllm_plugin()
    assert registered == {"LoopedQwenForCausalLM": vllm_plugin.VllmLoopedQwenForCausalLM}


def test_padding_attention_mask():
    """Right-padded sequences produce identical logits on valid tokens as unpadded inputs."""
    from teutonic_m1.model.modeling import LoopedQwenForCausalLM

    cfg = _micro_config()
    model = LoopedQwenForCausalLM(cfg)
    model.apply_takase_init(seed=11)
    model.eval()

    seq = torch.tensor([[5, 12, 33, 44]], dtype=torch.long)
    padded = torch.tensor([[5, 12, 33, 44, 0, 0]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)

    with torch.no_grad():
        y_unpadded = model(input_ids=seq, use_cache=False).logits
        y_padded = model(input_ids=padded, attention_mask=attn_mask, use_cache=False).logits

    assert torch.allclose(y_unpadded, y_padded[:, :4, :], atol=1e-5, rtol=1e-5)


def test_init_checkpoint_determinism_and_cli_entrypoint(tmp_path: Path):
    """Same seed produces byte-identical safetensors via CLI invocation."""
    import hashlib

    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    for d in (d1, d2):
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "teutonic_m1.model.init_checkpoint",
                "--scale",
                "tiny",
                "--out",
                str(d),
                "--seed",
                "1234",
                "--dtype",
                "bfloat16",
                "--offline",
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"
        assert "physical params" in res.stdout

    h1 = hashlib.sha256((d1 / "model.safetensors").read_bytes()).hexdigest()
    h2 = hashlib.sha256((d2 / "model.safetensors").read_bytes()).hexdigest()
    assert h1 == h2

