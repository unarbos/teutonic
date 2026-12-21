"""Unit tests for pre-eval opposing-pair negative-cosine screening."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1 import config
from teutonic_m1.cli import _build_validator_parser
from teutonic_m1.protocol.opposing_screen import (
    _load_adapter_delta_repr,
    compute_effective_delta_inner_product,
    screen_opposing_pairs,
)


def _write_adapter_dir(
    root: Path,
    tensors: dict[str, torch.Tensor],
    *,
    r: int = 4,
    alpha: float = 8.0,
    format_version: int = 2,
    bare_file: bool = False,
) -> Path:
    meta = {
        "r": str(r),
        "lora_alpha": str(alpha),
        "format_version": str(format_version),
        "adapter_type": config.ADAPTER_TYPE_FULL_LAYER if format_version == 2 else "peft_lora",
    }
    if bare_file:
        root.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(root), metadata=meta)
        return root
    root.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(root / config.ADAPTER_WEIGHTS_FILE), metadata=meta)
    (root / config.ADAPTER_CONFIG_FILE).write_text(
        json.dumps(
            {
                "r": r,
                "lora_alpha": alpha,
                "format_version": format_version,
                "adapter_type": meta["adapter_type"],
            }
        ),
        encoding="utf-8",
    )
    return root


def _make_lora_tensors(
    seed: int,
    *,
    r: int = 4,
    in_dim: int = 16,
    out_dim: int = 12,
    mod: str = "model.layers.0.self_attn.q_proj",
    scale_a: float = 1.0,
    scale_b: float = 1.0,
    emb: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((r, in_dim), generator=g, dtype=torch.float32) * scale_a
    b = torch.randn((out_dim, r), generator=g, dtype=torch.float32) * scale_b
    if emb:
        return {
            f"base_model.model.{mod}.lora_embedding_A": a,
            f"base_model.model.{mod}.lora_embedding_B": b,
        }
    return {
        f"base_model.model.{mod}.lora_A.weight": a,
        f"base_model.model.{mod}.lora_B.weight": b,
    }


def test_exact_frobenius_inner_product_matches_materialized(tmp_path: Path) -> None:
    """Implicit trace formula must match explicit (scale * B @ A) Frobenius dot for same & differing ranks."""
    t1 = _make_lora_tensors(101, r=4, in_dim=20, out_dim=14)
    t1["delta.model.norm.weight"] = torch.tensor([0.5, -1.0, 2.0, 0.25], dtype=torch.float32)
    t2 = _make_lora_tensors(202, r=7, in_dim=20, out_dim=14)
    t2["delta.model.norm.weight"] = torch.tensor([-0.25, 0.75, 1.5, -0.5], dtype=torch.float32)

    p1 = _write_adapter_dir(tmp_path / "u1", t1, r=4, alpha=12.0)  # scale = 3.0
    p2 = _write_adapter_dir(tmp_path / "u2", t2, r=7, alpha=14.0)  # scale = 2.0

    rep1 = _load_adapter_delta_repr(1, p1)
    rep2 = _load_adapter_delta_repr(2, p2)
    tot_dot, lora_dot, delta_dot = compute_effective_delta_inner_product(rep1, rep2)

    dW1 = 3.0 * (t1["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ t1["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"])
    dW2 = 2.0 * (t2["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ t2["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"])
    expected_lora_dot = float((dW1 * dW2).sum().item())
    expected_delta_dot = float((t1["delta.model.norm.weight"] * t2["delta.model.norm.weight"]).sum().item())
    expected_norm1 = math.sqrt(float((dW1 * dW1).sum().item()) + float((t1["delta.model.norm.weight"] ** 2).sum().item()))
    expected_norm2 = math.sqrt(float((dW2 * dW2).sum().item()) + float((t2["delta.model.norm.weight"] ** 2).sum().item()))

    assert lora_dot == pytest.approx(expected_lora_dot, rel=1e-5, abs=1e-5)
    assert delta_dot == pytest.approx(expected_delta_dot, rel=1e-6, abs=1e-6)
    assert tot_dot == pytest.approx(expected_lora_dot + expected_delta_dot, rel=1e-5, abs=1e-5)
    assert rep1.norm == pytest.approx(expected_norm1, rel=1e-5, abs=1e-5)
    assert rep2.norm == pytest.approx(expected_norm2, rel=1e-5, abs=1e-5)


def test_rejects_opposing_lora_negated_B_and_negated_A(tmp_path: Path) -> None:
    base = _make_lora_tensors(11, r=4)
    neg_b = {
        k: (-v if "lora_B" in k else v.clone())
        for k, v in base.items()
    }
    neg_a = {
        k: (-v if "lora_A" in k else v.clone())
        for k, v in base.items()
    }

    p_base = _write_adapter_dir(tmp_path / "u1", base, r=4, alpha=8.0)
    p_neg_b = _write_adapter_dir(tmp_path / "u2", neg_b, r=4, alpha=8.0)
    res_b = screen_opposing_pairs([(1, p_base), (2, p_neg_b)])
    assert res_b.kept_uids == ()
    assert set(res_b.rejected.keys()) == {1, 2}
    assert res_b.pairwise_cosines[(1, 2)] == pytest.approx(-1.0, abs=1e-5)
    assert "opposing_pair_negative_cosine: uid=2" in res_b.rejected[1]
    assert "opposing_pair_negative_cosine: uid=1" in res_b.rejected[2]

    p_neg_a = _write_adapter_dir(tmp_path / "u3", neg_a, r=4, alpha=8.0)
    res_a = screen_opposing_pairs([(1, p_base), (3, p_neg_a)])
    assert res_a.kept_uids == ()
    assert set(res_a.rejected.keys()) == {1, 3}
    assert res_a.pairwise_cosines[(1, 3)] == pytest.approx(-1.0, abs=1e-5)


def test_rejects_rotated_and_asymmetrically_scaled_opposing_lora(tmp_path: Path) -> None:
    """Rotation-invariant check: B2 = -10 * (B1 @ R), A2 = R^{-1} @ A1 vs B1_scaled = 50 * B1."""
    base = _make_lora_tensors(22, r=4, in_dim=16, out_dim=12)
    a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    A1 = base[a_key]
    B1 = base[b_key]

    # Invertible random rotation/mixing matrix R in GL(4)
    g = torch.Generator().manual_seed(999)
    R = torch.randn((4, 4), generator=g, dtype=torch.float32) + 2.0 * torch.eye(4)
    R_inv = torch.linalg.inv(R)

    sub_pos = {a_key: A1.clone(), b_key: 50.0 * B1}
    sub_neg_rot = {a_key: R_inv @ A1, b_key: -10.0 * (B1 @ R)}

    p1 = _write_adapter_dir(tmp_path / "u668", sub_pos, r=4, alpha=8.0)
    p2 = _write_adapter_dir(tmp_path / "u669", sub_neg_rot, r=4, alpha=8.0)
    res = screen_opposing_pairs([(668, p1), (669, p2)])

    assert res.kept_uids == ()
    assert set(res.rejected.keys()) == {668, 669}
    assert res.pairwise_cosines[(668, 669)] == pytest.approx(-1.0, abs=1e-4)


def test_rejects_opposing_different_rank_lora(tmp_path: Path) -> None:
    """Opposing pair with r1=4 and r2=8 (rank-padded with zeros) must still yield cos == -1.0."""
    base = _make_lora_tensors(33, r=4, in_dim=16, out_dim=12)
    a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"

    A2 = torch.cat([base[a_key], torch.zeros((4, 16), dtype=torch.float32)], dim=0)
    B2 = torch.cat([-base[b_key], torch.zeros((12, 4), dtype=torch.float32)], dim=1)

    p1 = _write_adapter_dir(tmp_path / "r4", base, r=4, alpha=8.0)
    p2 = _write_adapter_dir(tmp_path / "r8", {a_key: A2, b_key: B2}, r=8, alpha=16.0)
    res = screen_opposing_pairs([(10, p1), (20, p2)])

    assert res.kept_uids == ()
    assert set(res.rejected.keys()) == {10, 20}
    assert res.pairwise_cosines[(10, 20)] == pytest.approx(-1.0, abs=1e-5)


def test_rejects_opposing_additive_delta_pair(tmp_path: Path) -> None:
    """Mimics Epoch 20 UIDs 271/273 opposing delta.model.norm.weight attack."""
    g = torch.Generator().manual_seed(271)
    v = torch.randn((4096,), generator=g, dtype=torch.float32) * 2.0

    p1 = _write_adapter_dir(tmp_path / "u271.safetensors", {"delta.model.norm.weight": v}, bare_file=True)
    p2 = _write_adapter_dir(tmp_path / "u273.safetensors", {"delta.model.norm.weight": -v}, bare_file=True)
    res = screen_opposing_pairs([(271, p1), (273, p2)])

    assert res.kept_uids == ()
    assert set(res.rejected.keys()) == {271, 273}
    assert res.pairwise_cosines[(271, 273)] == pytest.approx(-1.0, abs=1e-6)
    assert len(res.opposing_pairs) == 1
    assert res.opposing_pairs[0].delta_dot < 0.0
    assert res.opposing_pairs[0].lora_dot == 0.0


def test_mixed_epoch_keeps_honest_miners_and_rejects_only_opposing_pairs(tmp_path: Path) -> None:
    """Honest miners (positive / near-orthogonal) pass while both opposing LoRA & delta pairs are rejected."""
    # Honest miners: shared positive direction + independent orthogonal noise
    g_shared = torch.Generator().manual_seed(1)
    shared_a = torch.randn((4, 32), generator=g_shared, dtype=torch.float32) * 0.2
    shared_b = torch.randn((32, 4), generator=g_shared, dtype=torch.float32) * 0.2
    a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"

    honest_paths = []
    for uid, seed in [(46, 46), (624, 624), (666, 666)]:
        t = _make_lora_tensors(seed, r=4, in_dim=32, out_dim=32)
        t[a_key] = t[a_key] + shared_a
        t[b_key] = t[b_key] + shared_b
        t["delta.model.norm.weight"] = torch.randn((64,), generator=torch.Generator().manual_seed(seed)) * 0.1
        honest_paths.append((uid, _write_adapter_dir(tmp_path / f"u{uid}", t, r=4, alpha=8.0)))

    # Opposing LoRA pair (668, 669)
    opp_lora = _make_lora_tensors(668, r=4, in_dim=32, out_dim=32, scale_b=50.0)
    p668 = _write_adapter_dir(tmp_path / "u668", opp_lora, r=4, alpha=8.0)
    p669 = _write_adapter_dir(
        tmp_path / "u669",
        {k: (-v if "lora_B" in k else v.clone()) for k, v in opp_lora.items()},
        r=4,
        alpha=8.0,
    )

    # Opposing delta pair (271, 273)
    d_vec = torch.randn((64,), generator=torch.Generator().manual_seed(271)) * 5.0
    p271 = _write_adapter_dir(tmp_path / "u271", {"delta.model.norm.weight": d_vec}, r=4, alpha=8.0)
    p273 = _write_adapter_dir(tmp_path / "u273", {"delta.model.norm.weight": -d_vec}, r=4, alpha=8.0)

    subs = [honest_paths[0], (271, p271), honest_paths[1], (668, p668), (273, p273), honest_paths[2], (669, p669)]
    res = screen_opposing_pairs(subs, max_workers=4)

    assert res.kept_uids == (46, 624, 666)
    assert set(res.rejected.keys()) == {271, 273, 668, 669}
    assert res.pairwise_cosines[(271, 273)] == pytest.approx(-1.0, abs=1e-5)
    assert res.pairwise_cosines[(668, 669)] == pytest.approx(-1.0, abs=1e-5)


def test_edge_cases_empty_single_zero_norm_and_disjoint_keys(tmp_path: Path) -> None:
    # 0 submissions
    r0 = screen_opposing_pairs([])
    assert r0.kept_uids == ()
    assert r0.rejected == {}

    # 1 submission
    p1 = _write_adapter_dir(tmp_path / "s1", _make_lora_tensors(1, r=4), r=4, alpha=8.0)
    r1 = screen_opposing_pairs([(1, p1)])
    assert r1.kept_uids == (1,)
    assert r1.rejected == {}

    # Zero-norm submission vs normal submission
    p_zero = _write_adapter_dir(
        tmp_path / "s_zero",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((4, 16)),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros((12, 4)),
        },
        r=4,
        alpha=8.0,
    )
    rz = screen_opposing_pairs([(1, p1), (2, p_zero)])
    assert rz.kept_uids == (1, 2)
    assert rz.rejected == {}
    assert rz.pairwise_cosines[(1, 2)] == 0.0

    # Disjoint keys: different modules -> dot = 0, cos = 0, both kept
    p_other = _write_adapter_dir(
        tmp_path / "s_other",
        _make_lora_tensors(2, r=4, mod="model.layers.1.self_attn.v_proj"),
        r=4,
        alpha=8.0,
    )
    rd = screen_opposing_pairs([(1, p1), (3, p_other)])
    assert rd.kept_uids == (1, 3)
    assert rd.rejected == {}
    assert rd.pairwise_cosines[(1, 3)] == 0.0


def test_validator_cli_opposing_cosine_threshold_flag() -> None:
    parser = _build_validator_parser()
    args_default = parser.parse_args(
        ["run-epoch", "--epoch", "1", "--base-checkpoint", "/tmp/ckpt", "--eval-server-url", "http://127.0.0.1:8000"]
    )
    assert args_default.opposing_cosine_threshold == pytest.approx(config.DEFAULT_OPPOSING_PAIR_COSINE_THRESHOLD)

    args_custom = parser.parse_args(
        [
            "run-epoch",
            "--epoch",
            "1",
            "--base-checkpoint",
            "/tmp/ckpt",
            "--eval-server-url",
            "http://127.0.0.1:8000",
            "--opposing-cosine-threshold",
            "-0.7",
        ]
    )
    assert args_custom.opposing_cosine_threshold == pytest.approx(-0.7)
