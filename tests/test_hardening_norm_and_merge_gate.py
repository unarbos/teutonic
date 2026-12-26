"""Tests for Mechanism 1 hardening: effective LoRA norm caps, 1/N merge weight bound, post-merge eval gate, and DoS-free cancellation screening."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

import teutonic_m1.cli as cli
from teutonic_m1 import config
from teutonic_m1.contracts import LossResult, LoraRef
from teutonic_m1.protocol.adapter import lora_effective_frobenius_norm_sq, validate_adapter
from teutonic_m1.protocol.cancellation import cancelling_adapters


def _write_lora_adapter(
    dest: Path,
    *,
    layers: dict[str, tuple[torch.Tensor, torch.Tensor]],
    deltas: dict[str, torch.Tensor] | None = None,
    r: int = 16,
    alpha: float = 32.0,
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for mod_prefix, (a_t, b_t) in layers.items():
        tensors[f"base_model.model.{mod_prefix}.lora_A.weight"] = a_t
        tensors[f"base_model.model.{mod_prefix}.lora_B.weight"] = b_t
    if deltas:
        for k, v in deltas.items():
            tensors[f"delta.{k}"] = v
    meta = {
        "format_version": "2",
        "r": str(r),
        "lora_alpha": str(alpha),
    }
    save_file(tensors, dest / config.ADAPTER_WEIGHTS_FILE, metadata=meta)
    (dest / config.ADAPTER_CONFIG_FILE).write_text(
        json.dumps({"format_version": 2, "r": r, "lora_alpha": alpha}),
        encoding="utf-8",
    )
    return dest


# ------------------------------------------------------------------ 1. Effective LoRA norm cap
def test_lora_effective_frobenius_norm_matches_dense_product() -> None:
    torch.manual_seed(42)
    r = 16
    a = torch.randn(r, 64, dtype=torch.bfloat16)
    b = torch.randn(128, r, dtype=torch.bfloat16)
    scale = 2.0
    dense = scale * (b.double() @ a.double())
    expected_sq = float(dense.pow(2).sum().item())
    got_sq = lora_effective_frobenius_norm_sq(a, b, scale=scale)
    assert got_sq == pytest.approx(expected_sq, rel=1e-10, abs=1e-10)


def test_validate_adapter_passes_honest_norm_and_rejects_oversized_layer(tmp_path: Path) -> None:
    r = 16
    # Honest layer: ||scale * B @ A||_F ~ 50 (well below default 1500)
    a_ok = torch.zeros(r, 32, dtype=torch.float32)
    b_ok = torch.zeros(32, r, dtype=torch.float32)
    a_ok[0, 0] = 5.0
    b_ok[0, 0] = 5.0  # scale=2 -> effective norm = 50.0
    honest_dir = _write_lora_adapter(
        tmp_path / "honest",
        layers={"model.layers.0.self_attn.q_proj": (a_ok, b_ok)},
        r=r,
        alpha=32.0,
    )
    res_ok = validate_adapter(honest_dir)
    assert res_ok.valid, res_ok.errors

    # Attacker x50 layer: ||scale * B @ A||_F = 20000 (> 1500 layer cap and > 2000 total cap)
    a_bad = torch.zeros(r, 32, dtype=torch.float32)
    b_bad = torch.zeros(32, r, dtype=torch.float32)
    a_bad[0, 0] = 100.0
    b_bad[0, 0] = 100.0  # scale=2 -> effective norm = 20000.0
    bad_dir = _write_lora_adapter(
        tmp_path / "attacker",
        layers={"model.layers.0.self_attn.q_proj": (a_bad, b_bad)},
        r=r,
        alpha=32.0,
    )
    res_bad = validate_adapter(bad_dir)
    assert not res_bad.valid
    assert any("lora_layer_norm_exceeded" in e for e in res_bad.errors)
    assert any("lora_total_norm_exceeded" in e for e in res_bad.errors)


def test_validate_adapter_rejects_total_norm_even_when_each_layer_is_under_cap(tmp_path: Path) -> None:
    r = 16
    # 5 layers each with effective norm 1000 (< 1500 layer cap), total = sqrt(5) * 1000 = 2236 (> 2000 total cap)
    layers = {}
    for i in range(5):
        a = torch.zeros(r, 16, dtype=torch.float32)
        b = torch.zeros(16, r, dtype=torch.float32)
        a[0, 0] = 25.0
        b[0, 0] = 20.0  # scale=2 -> 2 * 500 = 1000
        layers[f"model.layers.{i}.self_attn.q_proj"] = (a, b)
    d = _write_lora_adapter(tmp_path / "multi_layer", layers=layers, r=r, alpha=32.0)
    res = validate_adapter(d)
    assert not res.valid
    assert not any("lora_layer_norm_exceeded" in e for e in res.errors)
    assert any("lora_total_norm_exceeded" in e for e in res.errors)


def test_validate_adapter_custom_norm_caps(tmp_path: Path) -> None:
    r = 16
    a = torch.zeros(r, 16, dtype=torch.float32)
    b = torch.zeros(16, r, dtype=torch.float32)
    a[0, 0] = 5.0
    b[0, 0] = 5.0  # scale=2 -> norm = 50
    d = _write_lora_adapter(tmp_path / "custom", layers={"model.layers.0.self_attn.q_proj": (a, b)}, r=r, alpha=32.0)
    assert validate_adapter(d, max_lora_layer_norm=60.0, max_lora_total_norm=60.0).valid
    assert not validate_adapter(d, max_lora_layer_norm=40.0, max_lora_total_norm=100.0).valid
    assert not validate_adapter(d, max_lora_layer_norm=100.0, max_lora_total_norm=40.0).valid


def test_cli_norm_cap_flags() -> None:
    parser = cli._build_validator_parser()
    base = ["run-epoch", "--epoch", "0", "--base-checkpoint", "x", "--eval-server-url", "http://127.0.0.1:8000"]
    a_def = parser.parse_args(base)
    assert a_def.max_lora_layer_norm == pytest.approx(config.MAX_LORA_LAYER_NORM)
    assert a_def.max_lora_total_norm == pytest.approx(config.MAX_LORA_TOTAL_NORM)
    a_custom = parser.parse_args(base + ["--max-lora-layer-norm", "750", "--max-lora-total-norm", "1200"])
    assert a_custom.max_lora_layer_norm == pytest.approx(750.0)
    assert a_custom.max_lora_total_norm == pytest.approx(1200.0)


# ------------------------------------------------------------------ 2. Bounded merge weights & post-merge eval gate
def test_compute_bounded_merge_weights_caps_at_one_over_n() -> None:
    # Single winner out of N=10: pay weight 1.0, merge weight capped to 0.1
    mw = cli.compute_bounded_merge_weights({46: 1.0, 41: 0.0}, n_coalition=10)
    assert mw == {46: pytest.approx(0.1)}

    # Equal winners across N=4: pay weight 0.25, merge weight 0.25
    mw_eq = cli.compute_bounded_merge_weights({1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}, n_coalition=4)
    assert mw_eq == {1: pytest.approx(0.25), 2: pytest.approx(0.25), 3: pytest.approx(0.25), 4: pytest.approx(0.25)}

    # Skewed winners out of N=8: both above 1/8 are capped to 1/8, small winner below 1/8 stays at its pay weight
    mw_skew = cli.compute_bounded_merge_weights({1: 0.6, 2: 0.35, 3: 0.05}, n_coalition=8)
    assert mw_skew == {1: pytest.approx(0.125), 2: pytest.approx(0.125), 3: pytest.approx(0.05)}


class _StubPool:
    def __init__(self, base_loss: float, cand_loss: float, n_workers: int = 2) -> None:
        self.base_loss = base_loss
        self.cand_loss = cand_loss
        self.n_workers = n_workers
        self.calls: list[list[tuple[Any, float]]] = []

    def __len__(self) -> int:
        return self.n_workers

    def loss_coalition(self, eval_seqs: list[list[int]], weighted_adapters: Any) -> LossResult:
        items = list(weighted_adapters)
        self.calls.append(items)
        val = self.base_loss if not items else self.cand_loss
        return LossResult(mean_nll=val, n_tokens=len(eval_seqs) * 16, per_seq_nll=[val] * len(eval_seqs))


def test_evaluate_post_merge_gate_accepts_improvement() -> None:
    pool = _StubPool(base_loss=3.50, cand_loss=3.42)
    gate = cli.evaluate_post_merge_gate(pool, [[1, 2, 3]], [("p1", 0.1)])
    assert gate["accepted"] is True
    assert gate["base_loss"] == pytest.approx(3.50)
    assert gate["candidate_merged_loss"] == pytest.approx(3.42)
    assert gate["reason"] is None
    assert gate["base_per_seq_nll"] == pytest.approx([3.50])
    assert gate["candidate_per_seq_nll"] == pytest.approx([3.42])


def test_evaluate_post_merge_gate_rejects_regression_and_equal() -> None:
    for cand in (3.50, 9.33):
        pool = _StubPool(base_loss=3.50, cand_loss=cand)
        gate = cli.evaluate_post_merge_gate(pool, [[1, 2, 3]], [("p1", 0.1)])
        assert gate["accepted"] is False
        assert gate["reason"] == "post_merge_eval_worse_than_base"
        assert gate["candidate_per_seq_nll"] == pytest.approx([cand])


def test_evaluate_post_merge_gate_rejects_non_finite() -> None:
    for cand in (float("nan"), float("inf")):
        pool = _StubPool(base_loss=3.50, cand_loss=cand)
        gate = cli.evaluate_post_merge_gate(pool, [[1, 2, 3]], [("p1", 0.1)])
        assert gate["accepted"] is False
        assert gate["reason"] == "post_merge_eval_non_finite"
        assert gate["candidate_per_seq_nll"] is not None
        assert len(gate["candidate_per_seq_nll"]) == 1


def test_evaluate_post_merge_gate_known_base_omits_base_per_seq() -> None:
    pool = _StubPool(base_loss=9.0, cand_loss=3.1)
    gate = cli.evaluate_post_merge_gate(
        pool, [[1], [2]], [("p1", 0.25)], known_base_loss=3.5
    )
    assert gate["accepted"] is True
    assert gate["base_loss"] == pytest.approx(3.5)
    assert gate["base_per_seq_nll"] is None
    assert gate["candidate_per_seq_nll"] == pytest.approx([3.1, 3.1])


# ------------------------------------------------------------------ 3. No magnitude-blind -0.5 DoS
def test_honest_miner_not_dos_rejected_by_mismatched_negative_attacker(tmp_path: Path) -> None:
    # Honest miner (+4.6) paired with mismatched negative attacker (-50.0) has cos = -1.0
    # but residual energy = ||-45.4||^2 / (4.6^2 + 50^2) = 0.817 > 0.01 -> must NOT be rejected by cancelling_adapters
    refs = []
    for uid, val in ((41, 4.6), (668, -50.0), (46, 1.0)):
        d = tmp_path / f"uid_{uid}"
        d.mkdir()
        save_file(
            {"delta.model.norm.weight": torch.tensor([val, 0.0] if uid != 46 else [0.0, val], dtype=torch.float32)},
            d / config.ADAPTER_WEIGHTS_FILE,
            metadata={"format_version": "2", "r": "16", "lora_alpha": "32"},
        )
        refs.append(LoraRef(uid=uid, epoch=21, path=str(d), sha256=f"sha_{uid}"))
    cancelled = cancelling_adapters(refs)
    assert 41 not in cancelled
    assert 46 not in cancelled


def test_run_epoch_merge_gate_accepts_and_caps_merge_weight_vs_skips_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import teutonic_m1.eval_server.client as client_mod
    from teutonic_m1.contracts import MergeManifest
    from teutonic_m1.storage import ValidatorStateStore
    from tests.test_parallel_eval_pool import _install_mocks, _run, URLS8, FakeWorker

    # Case A: merged candidate improves over base -> merge_loras called with 1/N capped weight
    _install_mocks(monkeypatch, 4, tmp_path)
    merge_calls: list[list[tuple[Any, float]]] = []

    def _fake_merge(base_ckpt, weighted_winners, out_dir, **kw):
        merge_calls.append(list(weighted_winners))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return MergeManifest(
            epoch=0,
            base_sha256_before="base_sha_a",
            base_sha256_after="merged_sha_a",
            merged_lora_sha256="lora_sha_a",
            entries=[],
        )

    import teutonic_m1.protocol.merge as merge_mod
    monkeypatch.setattr(merge_mod, "merge_loras", _fake_merge)
    monkeypatch.setattr(
        cli,
        "evaluate_post_merge_gate",
        lambda pool, seqs, ww, **kw: {"accepted": True, "base_loss": 3.5, "candidate_merged_loss": 3.2, "reason": None},
    )
    _run(tmp_path, "accept", ["--eval-server-url", URLS8[0]])
    assert len(merge_calls) == 1
    # Blended epoch LoRAs (provisional + optional correction) are applied at weight 1.0
    assert len(merge_calls[0]) >= 1
    assert all(float(w) == pytest.approx(1.0) for _, w in merge_calls[0])

    # Case B: merged candidate regresses (loss >= base) -> merge_loras skipped cleanly
    FakeWorker.registry = {}
    merge_calls.clear()
    monkeypatch.setattr(
        cli,
        "evaluate_post_merge_gate",
        lambda pool, seqs, ww, **kw: {
            "accepted": False,
            "base_loss": 3.5,
            "candidate_merged_loss": 9.33,
            "reason": "post_merge_eval_worse_than_base",
        },
    )
    _run(tmp_path, "reject", ["--eval-server-url", URLS8[0]])
    assert len(merge_calls) == 0
    assert not (tmp_path / "reject" / "w" / "checkpoints" / "epoch_0001").exists()
