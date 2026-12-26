"""Comprehensive tests for full-layer (100% parameter) adapters and vLLM dense collective_rpc weight-swap."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from teutonic_m1 import config
from teutonic_m1.data import EpochSampler, SimpleByteTokenizer
from teutonic_m1.eval_server import (
    EvalClient,
    LocalHFScorer,
    LocalWeightSwapWorker,
    ServerConfig,
    build_coalition_with_info,
    build_vllm_args,
    build_vllm_env,
)
from teutonic_m1.eval_server import server as eval_server_mod
from teutonic_m1.model.config import LoopedQwenConfig
from teutonic_m1.model.modeling import LoopedQwenForCausalLM
from teutonic_m1.protocol import (
    classify_model_parameters,
    merge_loras,
    score_epoch_loo_lcb,
    validate_adapter,
)
from teutonic_m1.trainer import train_full_layer, train_mock_miners


def _make_tiny_looped_checkpoint(out_dir: Path, seed: int = 0) -> tuple[Path, LoopedQwenConfig]:
    torch.manual_seed(seed)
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
    model = LoopedQwenForCausalLM(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    return out_dir, cfg


class _FusedVllmAttn(nn.Module):
    def __init__(self, hidden: int, q_size: int, kv_size: int):
        super().__init__()
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_proj = nn.Linear(hidden, q_size + 2 * kv_size, bias=False)
        self.o_proj = nn.Linear(q_size, hidden, bias=False)


class _FusedVllmMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)


class _FusedVllmLayer(nn.Module):
    def __init__(self, cfg: LoopedQwenConfig):
        super().__init__()
        q_size = cfg.num_attention_heads * cfg.head_dim
        kv_size = cfg.num_key_value_heads * cfg.head_dim
        self.self_attn = _FusedVllmAttn(cfg.hidden_size, q_size, kv_size)
        self.mlp = _FusedVllmMLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_self_attn_layernorm = nn.Module()
        self.post_self_attn_layernorm.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_mlp_layernorm = nn.Module()
        self.post_mlp_layernorm.weight = nn.Parameter(torch.ones(cfg.hidden_size))


class _FusedVllmLoopedModel(nn.Module):
    """Mimics VllmLoopedQwenForCausalLM's exact parameter layout (fused qkv_proj & gate_up_proj)."""

    def __init__(self, cfg: LoopedQwenConfig, hf_state_dict: dict[str, torch.Tensor]):
        super().__init__()
        self.config = cfg
        inner = nn.Module()
        inner.config = cfg
        inner.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        inner.prelude = nn.ModuleList([_FusedVllmLayer(cfg) for _ in range(cfg.num_prelude_layers)])
        inner.core = nn.ModuleList([_FusedVllmLayer(cfg) for _ in range(cfg.num_core_layers)])
        inner.coda = nn.ModuleList([_FusedVllmLayer(cfg) for _ in range(cfg.num_coda_layers)])
        inner.norm = nn.Module()
        inner.norm.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        inner.loop_adaln_norm = nn.Module()
        inner.loop_adaln_norm.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        inner.prelude_reinjection_gate = nn.Parameter(torch.zeros(cfg.num_loops, cfg.hidden_size))
        inner.loop_adaln_scale = nn.Parameter(torch.zeros(cfg.num_loops, cfg.hidden_size))
        inner.loop_adaln_shift = nn.Parameter(torch.zeros(cfg.num_loops, cfg.hidden_size))
        self.model = inner
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # Load HF weights into fused vLLM layout
        with torch.no_grad():
            params = dict(self.named_parameters())
            for k, v in hf_state_dict.items():
                if k in params:
                    params[k].copy_(v)
            for section, n_layers in (
                ("prelude", cfg.num_prelude_layers),
                ("core", cfg.num_core_layers),
                ("coda", cfg.num_coda_layers),
            ):
                for i in range(n_layers):
                    base = f"model.{section}.{i}"
                    q = hf_state_dict[f"{base}.self_attn.q_proj.weight"]
                    k_w = hf_state_dict[f"{base}.self_attn.k_proj.weight"]
                    v_w = hf_state_dict[f"{base}.self_attn.v_proj.weight"]
                    params[f"{base}.self_attn.qkv_proj.weight"].copy_(torch.cat([q, k_w, v_w], dim=0))

                    g = hf_state_dict[f"{base}.mlp.gate_proj.weight"]
                    u = hf_state_dict[f"{base}.mlp.up_proj.weight"]
                    params[f"{base}.mlp.gate_up_proj.weight"].copy_(torch.cat([g, u], dim=0))


def test_100_percent_parameter_coverage_on_looped_qwen():
    cfg = LoopedQwenConfig(
        vocab_size=260,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_prelude_layers=2,
        num_core_layers=3,
        num_coda_layers=2,
        num_loops=2,
        sandwich_norm=True,
        prelude_reinjection=True,
        loop_modulation="adaln",
        tie_word_embeddings=False,
    )
    model = LoopedQwenForCausalLM(cfg)
    lora_names, delta_names, report = classify_model_parameters(model)

    assert report.is_full_coverage
    assert report.coverage_ratio == 1.0
    assert report.uncovered_names == ()
    assert report.trainable_params == report.total_params
    assert report.trainable_tensors == report.total_tensors
    # 7 physical layers * 7 projs + embed_tokens + lm_head = 51 LoRA matrices
    assert len(lora_names) == 7 * 7 + 2
    # 7 physical layers * 4 norms + model.norm + loop_adaln_norm + 3 loop gates/scales/shifts = 33 deltas
    assert len(delta_names) == 7 * 4 + 2 + 3
    assert "model.embed_tokens.weight" in lora_names
    assert "lm_head.weight" in lora_names
    assert "model.prelude_reinjection_gate" in delta_names
    assert "model.loop_adaln_scale" in delta_names
    assert "model.loop_adaln_shift" in delta_names
    assert "model.loop_adaln_norm.weight" in delta_names
    assert "model.norm.weight" in delta_names


def test_train_full_layer_and_strict_validation(tmp_path: Path):
    base_dir, cfg = _make_tiny_looped_checkpoint(tmp_path / "base", seed=42)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=7, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=2, train_tokens_per_miner=128, eval_tokens=64, seq_len=32
    )

    out_dir = tmp_path / "adapter_fl"
    res = train_full_layer(
        base_dir=base_dir,
        tokens=ep.miner_train[0],
        out_dir=out_dir,
        rank=4,
        alpha=8,
        steps=15,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        seed=0,
    )
    assert res.full_layer is True
    assert res.trainable_params == res.total_base_params
    assert res.final_loss < res.initial_loss

    # Validate strict schema + 100% parameter coverage
    base_model = LoopedQwenForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32)
    expected_shapes = {n: tuple(p.shape) for n, p in base_model.named_parameters()}
    vres = validate_adapter(out_dir, expected_shapes=expected_shapes, require_full_coverage=True)
    assert vres.valid, f"Validation errors: {vres.errors}"
    assert vres.format_version == 2
    assert vres.num_lora_pairs == 3 * 7 + 2  # 3 layers * 7 + embed_tokens + lm_head
    assert vres.num_deltas == 3 * 4 + 2 + 3  # 3 layers * 4 norms + 2 norms + 3 loop tensors

    # Verify non-zero updates on embed_tokens, lm_head, norms, and loop_adaln
    st = load_file(str(out_dir / config.ADAPTER_WEIGHTS_FILE))
    assert any("embed_tokens.lora_B.weight" in k for k in st)
    assert any("lm_head.lora_B.weight" in k for k in st)
    assert float(st["delta.model.norm.weight"].abs().max().item()) > 0.0
    assert float(st["delta.model.loop_adaln_scale"].abs().max().item()) > 0.0

    # Verify LocalHFScorer reproduces exact trained loss
    scorer = LocalHFScorer(base_dir, device="cpu", dtype="float32")
    eval_seqs = ep.miner_train[0].tolist()
    base_loss = scorer.loss(eval_seqs, lora_path=None).mean_nll
    fl_loss = scorer.loss(eval_seqs, lora_path=str(out_dir)).mean_nll
    assert fl_loss < base_loss
    assert abs(fl_loss - res.final_loss) < 1e-4


def test_validator_rejects_bad_adapters(tmp_path: Path):
    base_dir, _ = _make_tiny_looped_checkpoint(tmp_path / "base", seed=3)
    base_model = LoopedQwenForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32)
    expected_shapes = {n: tuple(p.shape) for n, p in base_model.named_parameters()}

    # 1. NaN tensor
    bad_nan = tmp_path / "bad_nan"
    bad_nan.mkdir()
    (bad_nan / config.ADAPTER_CONFIG_FILE).write_text(json.dumps({"r": 4, "lora_alpha": 8, "format_version": 2}))
    save_file({"delta.model.norm.weight": torch.full((64,), float("nan"))}, str(bad_nan / config.ADAPTER_WEIGHTS_FILE))
    r_nan = validate_adapter(bad_nan, expected_shapes=expected_shapes)
    assert not r_nan.valid and any("NaN" in e for e in r_nan.errors)

    # 2. Disallowed tensor key
    bad_key = tmp_path / "bad_key"
    bad_key.mkdir()
    (bad_key / config.ADAPTER_CONFIG_FILE).write_text(json.dumps({"r": 4, "lora_alpha": 8, "format_version": 2}))
    save_file({"evil.payload.weight": torch.zeros(4, 4)}, str(bad_key / config.ADAPTER_WEIGHTS_FILE))
    r_key = validate_adapter(bad_key)
    assert not r_key.valid and any("unrecognized" in e.lower() for e in r_key.errors)

    # 3. Rank exceeds max_lora_rank
    bad_rank = tmp_path / "bad_rank"
    bad_rank.mkdir()
    (bad_rank / config.ADAPTER_CONFIG_FILE).write_text(json.dumps({"r": 512, "lora_alpha": 512, "format_version": 2}))
    save_file({"delta.model.norm.weight": torch.zeros(64)}, str(bad_rank / config.ADAPTER_WEIGHTS_FILE))
    r_rank = validate_adapter(bad_rank, max_lora_rank=256)
    assert not r_rank.valid and any("rank" in e.lower() for e in r_rank.errors)

    # 4. Excessive L2 norm
    bad_norm = tmp_path / "bad_norm"
    bad_norm.mkdir()
    (bad_norm / config.ADAPTER_CONFIG_FILE).write_text(json.dumps({"r": 4, "lora_alpha": 8, "format_version": 2}))
    save_file({"delta.model.norm.weight": torch.full((64,), 1e6)}, str(bad_norm / config.ADAPTER_WEIGHTS_FILE))
    r_norm = validate_adapter(bad_norm, max_delta_l2_norm=100.0)
    assert not r_norm.valid and any("L2 norm" in e for e in r_norm.errors)


def test_weight_swap_bit_exact_parity_with_merge_on_fused_vllm_model(tmp_path: Path):
    base_dir, cfg = _make_tiny_looped_checkpoint(tmp_path / "base", seed=99)
    # Match real 35B bf16 checkpoint on disk so both merge_loras and weight-swap start from identical bf16 weights
    _bf16_sd = {k: v.to(dtype=torch.bfloat16) for k, v in load_file(str(base_dir / "model.safetensors")).items()}
    save_file(_bf16_sd, str(base_dir / "model.safetensors"))
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=13, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=2, train_tokens_per_miner=128, eval_tokens=64, seq_len=32
    )

    refs = train_mock_miners(
        base_dir=base_dir,
        epoch_data=ep,
        n_miners=2,
        out_dir=tmp_path / "miners",
        rank=4,
        alpha=8,
        steps=10,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        seed=5,
        full_layer=True,
    )
    weighted = [(refs[0].path, 0.6), (refs[1].path, 0.4)]

    # 1. Standalone deterministic FP32 merge -> bf16 checkpoint
    merged_dir = tmp_path / "merged_bf16"
    merge_loras(base_dir, weighted, merged_dir, epoch=1, output_dtype="bfloat16", device="cpu")
    merged_sd = load_file(str(merged_dir / "model.safetensors"))

    # 2. Fused vLLM-layout model in bf16 + LocalWeightSwapWorker
    base_sd_bf16 = {
        k: v.to(dtype=torch.bfloat16)
        for k, v in load_file(str(base_dir / "model.safetensors")).items()
    }
    fused_model = _FusedVllmLoopedModel(cfg, base_sd_bf16).to(dtype=torch.bfloat16)
    worker = LocalWeightSwapWorker(fused_model)

    snap_info = worker.snapshot_base_weights()
    assert snap_info["num_tensors"] > 0

    # Apply coalition via JSON string (exact same format as POST /collective_rpc)
    payload_json = json.dumps({"adapters": [{"path": p, "weight": w} for p, w in weighted]})
    swap_info = worker.apply_coalition(payload_json)
    assert swap_info["num_adapters"] == 2

    fused_params = dict(fused_model.named_parameters())
    # Check bit-exact equality on EVERY non-fused parameter (embed_tokens, lm_head, o_proj, down_proj, norms, adaln)
    for k, merged_t in merged_sd.items():
        if k in fused_params:
            assert torch.equal(fused_params[k].detach(), merged_t), f"Mismatch on {k}"

    # Check bit-exact equality on EVERY fused QKV and gate_up slice
    q_size = cfg.num_attention_heads * cfg.head_dim
    kv_size = cfg.num_key_value_heads * cfg.head_dim
    for section, n_layers in (
        ("prelude", cfg.num_prelude_layers),
        ("core", cfg.num_core_layers),
        ("coda", cfg.num_coda_layers),
    ):
        for i in range(n_layers):
            base = f"model.{section}.{i}"
            qkv = fused_params[f"{base}.self_attn.qkv_proj.weight"].detach()
            assert torch.equal(qkv[:q_size], merged_sd[f"{base}.self_attn.q_proj.weight"])
            assert torch.equal(qkv[q_size : q_size + kv_size], merged_sd[f"{base}.self_attn.k_proj.weight"])
            assert torch.equal(qkv[q_size + kv_size :], merged_sd[f"{base}.self_attn.v_proj.weight"])

            gu = fused_params[f"{base}.mlp.gate_up_proj.weight"].detach()
            half = gu.shape[0] // 2
            assert torch.equal(gu[:half], merged_sd[f"{base}.mlp.gate_proj.weight"])
            assert torch.equal(gu[half:], merged_sd[f"{base}.mlp.up_proj.weight"])

    # Verify reset_to_base restores exact base weights bit-for-bit
    worker.reset_to_base()
    for k, base_t in base_sd_bf16.items():
        if k in fused_params:
            assert torch.equal(fused_params[k].detach(), base_t), f"Reset mismatch on {k}"


def test_eval_client_weight_swap_rpc_and_loo_lcb_end_to_end(tmp_path: Path):
    base_dir, _ = _make_tiny_looped_checkpoint(tmp_path / "base", seed=21)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=19, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=3, train_tokens_per_miner=128, eval_tokens=128, seq_len=32
    )
    refs = train_mock_miners(
        base_dir=base_dir,
        epoch_data=ep,
        n_miners=3,
        out_dir=tmp_path / "miners",
        poison={2: "ascent"},
        rank=4,
        alpha=8,
        steps=10,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        seed=3,
        full_layer=True,
    )

    live_model = LoopedQwenForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32)
    live_model.eval()
    worker = LocalWeightSwapWorker(live_model)
    worker.snapshot_base_weights()
    rpc_calls: list[str] = []
    cache_resets: list[bool] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json({"status": "ok"})
            elif self.path == "/v1/models":
                self._send_json({"data": [{"id": "teutonic-m1-dense"}]})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/collective_rpc":
                method = body["method"]
                args = body.get("args", [])
                kwargs = body.get("kwargs", {})
                rpc_calls.append(method)
                res = getattr(worker, method)(*args, **kwargs)
                self._send_json({"results": [res]})
            elif self.path.startswith("/reset_prefix_cache"):
                cache_resets.append(True)
                self._send_json({"success": True})
            elif self.path == "/v1/completions":
                prompts = body["prompt"]
                choices = []
                with torch.no_grad():
                    for idx, seq in enumerate(prompts):
                        inp = torch.tensor([seq], dtype=torch.long)
                        logits = live_model(input_ids=inp).logits[0]
                        log_probs = torch.log_softmax(logits, dim=-1)
                        plp: list[Any] = [None]
                        for pos in range(1, len(seq)):
                            tid = int(seq[pos])
                            plp.append({str(tid): {"logprob": float(log_probs[pos - 1, tid].item())}})
                        choices.append({"index": idx, "prompt_logprobs": plp})
                self._send_json({"choices": choices})
            else:
                self._send_json({"error": "not found"}, 404)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        eval_seqs = ep.eval_tokens.tolist()
        client = EvalClient(f"http://127.0.0.1:{port}", weight_swap=True, max_concurrency=1)

        full_weighted = [(r.path, 1.0 / len(refs)) for r in refs]
        coal_res = client.loss_coalition(eval_seqs, full_weighted)

        # Verify exact numerical parity with LocalHFScorer
        hf_scorer = LocalHFScorer(base_dir, device="cpu", dtype="float32")
        hf_coal = hf_scorer.loss_coalition(eval_seqs, full_weighted)
        assert abs(coal_res.mean_nll - hf_coal.mean_nll) < 1e-5

        # Score LOO for every miner + run Pure LOO+LCB
        loo_by_uid: dict[int, list[float]] = {}
        for r in refs:
            others = [(o.path, 1.0 / (len(refs) - 1)) for o in refs if o.uid != r.uid]
            loo_by_uid[r.uid] = client.loss_coalition(eval_seqs, others).per_seq_nll

        epoch_res = score_epoch_loo_lcb(
            [r.uid for r in refs], coal_res.per_seq_nll, loo_by_uid, z=1.0, gain_scale=0.05
        )
        assert len(epoch_res.results) == 3
        assert "apply_coalition" in rpc_calls
        assert len(cache_resets) >= 4  # full + 3 LOO swaps
        # Poison ascent miner (uid=2) should not receive positive LCB reward
        assert epoch_res.reward_weights[2] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_coalition_builder_combines_full_layer_deltas(tmp_path: Path):
    base_dir, _ = _make_tiny_looped_checkpoint(tmp_path / "base", seed=55)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    sampler = EpochSampler(seed=31, cache_dir=tmp_path / "cache", offline=True, tokenizer=tok)
    ep = sampler.sample_epoch(
        epoch=0, n_miners=2, train_tokens_per_miner=128, eval_tokens=64, seq_len=32
    )
    refs = train_mock_miners(
        base_dir=base_dir,
        epoch_data=ep,
        n_miners=2,
        out_dir=tmp_path / "miners",
        rank=4,
        alpha=8,
        steps=8,
        lr=5e-3,
        batch_size=4,
        device="cpu",
        seed=1,
        full_layer=True,
    )
    weighted = [(refs[0].path, 0.7), (refs[1].path, 0.3)]
    coal_dir = tmp_path / "coal_v2"
    info = build_coalition_with_info(weighted, coal_dir, max_lora_rank=64, dtype="float32")
    assert info.rank == 8

    cfg_json = json.loads((coal_dir / config.ADAPTER_CONFIG_FILE).read_text())
    assert cfg_json["format_version"] == 2
    assert cfg_json["full_layer"] is True
    assert len(cfg_json["delta_keys"]) > 0

    scorer = LocalHFScorer(base_dir, device="cpu", dtype="float32")
    seqs = ep.eval_tokens.tolist()
    loss_direct = scorer.loss_coalition(seqs, weighted).mean_nll
    loss_built = scorer.loss(seqs, lora_path=str(coal_dir)).mean_nll
    assert abs(loss_direct - loss_built) < 1e-5


def test_server_config_dense_weight_swap_and_cli(capsys):
    cfg = ServerConfig.dense_weight_swap(model="/models/looped-35b", port=8000)
    assert cfg.enable_lora is False
    assert cfg.weight_swap is True
    assert cfg.dev_mode is True
    assert cfg.worker_extension_cls == config.VLLM_WEIGHT_SWAP_EXTENSION_CLS

    env = build_vllm_env({"PATH": "/usr/bin"}, cfg=cfg)
    assert env["VLLM_SERVER_DEV_MODE"] == "1"

    args = build_vllm_args(cfg)
    assert "--enable-lora" not in args
    assert "--worker-extension-cls" in args
    assert config.VLLM_WEIGHT_SWAP_EXTENSION_CLS in args

    rc = eval_server_mod.main(
        ["--model", "/models/looped-35b", "--port", "8002", "--weight-swap", "--dry-run"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert "--enable-lora" not in out["command"]
    assert "--worker-extension-cls" in out["command"]
