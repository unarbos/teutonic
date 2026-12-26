"""Unit tests for teutonic_m1.eval_server.coalition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file as np_load_file
from safetensors.numpy import save_file as np_save_file

from teutonic_m1.config import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE
from teutonic_m1.eval_server.coalition import (
    COALITION_META_FILE,
    build_coalition,
    build_coalition_with_info,
)


def _make_adapter(
    out_dir: Path,
    *,
    modules: dict[str, tuple[int, int]],
    r: int,
    lora_alpha: float,
    seed: int,
    dtype: str = "float32",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Create a PEFT-format LoRA adapter directory and return {prefix: (A_fp64, B_fp64)}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors_fp64: dict[str, np.ndarray] = {}
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for prefix, (out_dim, in_dim) in modules.items():
        a = rng.standard_normal((r, in_dim)) * 0.1
        b = rng.standard_normal((out_dim, r)) * 0.1
        pairs[prefix] = (a, b)
        tensors_fp64[f"{prefix}.lora_A.weight"] = a
        tensors_fp64[f"{prefix}.lora_B.weight"] = b

    if dtype == "float32":
        np_save_file(
            {k: v.astype(np.float32) for k, v in tensors_fp64.items()},
            str(out_dir / ADAPTER_WEIGHTS_FILE),
        )
    elif dtype == "bfloat16":
        import torch
        from safetensors.torch import save_file as pt_save_file

        pt_save_file(
            {k: torch.from_numpy(v.astype(np.float32)).to(torch.bfloat16) for k, v in tensors_fp64.items()},
            str(out_dir / ADAPTER_WEIGHTS_FILE),
        )
    else:
        raise ValueError(dtype)

    target_modules = sorted({p.split(".")[-1] for p in modules})
    cfg = {
        "base_model_name_or_path": "/fake/base",
        "bias": "none",
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": r,
        "target_modules": target_modules,
    }
    (out_dir / ADAPTER_CONFIG_FILE).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return pairs


def _effective_deltas(adapter_dir: Path) -> dict[str, np.ndarray]:
    cfg = json.loads((adapter_dir / ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    raw = np_load_file(str(adapter_dir / ADAPTER_WEIGHTS_FILE))
    prefixes = sorted({k[: -len(".lora_A.weight")] for k in raw if k.endswith(".lora_A.weight")})
    out: dict[str, np.ndarray] = {}
    for p in prefixes:
        a = raw[f"{p}.lora_A.weight"].astype(np.float64)
        b = raw[f"{p}.lora_B.weight"].astype(np.float64)
        out[p] = scale * (b @ a)
    return out


def test_exact_rank_concatenation_matches_explicit_sum(tmp_path: Path):
    modules = {
        "base_model.model.model.core.0.self_attn.q_proj": (24, 16),
        "base_model.model.model.core.0.mlp.up_proj": (32, 16),
    }
    d1 = tmp_path / "m1"
    d2 = tmp_path / "m2"
    d3 = tmp_path / "m3"
    _make_adapter(d1, modules=modules, r=4, lora_alpha=8.0, seed=1)
    _make_adapter(d2, modules=modules, r=6, lora_alpha=12.0, seed=2)
    _make_adapter(d3, modules=modules, r=2, lora_alpha=1.0, seed=3)

    members = [(str(d1), 0.5), (str(d2), 1.25), (str(d3), -0.3)]
    out_dir = tmp_path / "coalition"
    info = build_coalition_with_info(members, out_dir, max_lora_rank=32)

    assert info.out_dir == str(out_dir)
    assert info.rank == 12
    assert info.uncompressed_rank == 12
    assert not info.compressed
    assert info.frob_error == 0.0

    cfg = json.loads((out_dir / ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
    assert cfg["r"] == 12
    assert cfg["lora_alpha"] == 12
    assert cfg["peft_type"] == "LORA"
    assert cfg["bias"] == "none"

    # Compare against explicitly summed deltas
    expected = {}
    deltas_by_member = [(_effective_deltas(Path(p)), c) for p, c in members]
    for prefix in modules:
        expected[prefix] = sum(c * d[prefix] for d, c in deltas_by_member)

    actual = _effective_deltas(out_dir)
    assert set(actual.keys()) == set(expected.keys())
    for prefix in modules:
        np.testing.assert_allclose(actual[prefix], expected[prefix], rtol=1e-5, atol=1e-6)

    # Verify recorded sha256 matches actual file bytes
    actual_sha = hashlib.sha256((out_dir / ADAPTER_WEIGHTS_FILE).read_bytes()).hexdigest()
    assert info.adapter_sha256 == actual_sha
    meta = json.loads((out_dir / COALITION_META_FILE).read_text(encoding="utf-8"))
    assert meta["adapter_sha256"] == actual_sha


def test_compression_thin_qr_svd_matches_optimal_truncated_svd(tmp_path: Path):
    modules = {
        "base_model.model.model.core.0.self_attn.q_proj": (40, 36),
        "base_model.model.model.core.0.mlp.down_proj": (36, 48),
    }
    member_dirs = []
    for i in range(4):
        d = tmp_path / f"m{i}"
        _make_adapter(d, modules=modules, r=6, lora_alpha=12.0, seed=10 + i)
        member_dirs.append((str(d), 0.25 * (i + 1)))

    # sum(r_i) = 24 > max_lora_rank = 10
    out_dir = tmp_path / "coalition_compressed"
    info = build_coalition_with_info(member_dirs, out_dir, max_lora_rank=10)

    assert info.compressed
    assert info.uncompressed_rank == 24
    assert info.rank == 10
    assert info.frob_error > 0.0
    assert 0.0 < info.rel_frob_error < 1.0

    deltas_by_member = [(_effective_deltas(Path(p)), c) for p, c in member_dirs]
    actual = _effective_deltas(out_dir)

    total_err_sq = 0.0
    for prefix in modules:
        exact_delta = sum(c * d[prefix] for d, c in deltas_by_member)
        # Eckart-Young optimal rank-10 approximation via full SVD of exact_delta
        u, s, vt = np.linalg.svd(exact_delta, full_matrices=False)
        opt_delta = (u[:, :10] * s[:10]) @ vt[:10, :]
        opt_err = float(np.linalg.norm(exact_delta - opt_delta, ord="fro"))

        actual_err = float(np.linalg.norm(exact_delta - actual[prefix], ord="fro"))
        # Must match optimal rank-10 SVD error (within float32 save precision)
        assert abs(actual_err - opt_err) < 1e-4
        assert abs(info.per_module_error[prefix]["frob_error"] - opt_err) < 1e-6
        np.testing.assert_allclose(actual[prefix], opt_delta, rtol=1e-4, atol=1e-5)
        total_err_sq += opt_err * opt_err

    assert abs(info.frob_error - np.sqrt(total_err_sq)) < 1e-6


def test_coalition_determinism_and_return_type(tmp_path: Path):
    modules = {"base_model.model.model.core.0.self_attn.v_proj": (32, 32)}
    d1 = tmp_path / "m1"
    d2 = tmp_path / "m2"
    _make_adapter(d1, modules=modules, r=8, lora_alpha=16.0, seed=100)
    _make_adapter(d2, modules=modules, r=8, lora_alpha=16.0, seed=200)

    members = [(str(d1), 0.7), (str(d2), 0.3)]
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    ret_a = build_coalition(members, out_a, max_lora_rank=6)
    ret_b = build_coalition(members, out_b, max_lora_rank=6)
    assert isinstance(ret_a, str) and ret_a == str(out_a)
    assert isinstance(ret_b, str) and ret_b == str(out_b)

    assert (out_a / ADAPTER_WEIGHTS_FILE).read_bytes() == (
        out_b / ADAPTER_WEIGHTS_FILE
    ).read_bytes()
    assert (out_a / ADAPTER_CONFIG_FILE).read_bytes() == (
        out_b / ADAPTER_CONFIG_FILE
    ).read_bytes()


def test_bfloat16_inputs_and_zero_coefficients(tmp_path: Path):
    modules = {"base_model.model.model.core.0.self_attn.k_proj": (16, 16)}
    d1 = tmp_path / "m1_bf16"
    _make_adapter(d1, modules=modules, r=4, lora_alpha=8.0, seed=42, dtype="bfloat16")

    out_dir = tmp_path / "out_bf16"
    info = build_coalition_with_info([(str(d1), 1.0)], out_dir, max_lora_rank=8, dtype="bfloat16")
    assert info.rank == 4
    assert not info.compressed

    out_zero = tmp_path / "out_zero"
    info_zero = build_coalition_with_info([(str(d1), 0.0)], out_zero, max_lora_rank=8)
    assert info_zero.rank == 1
    deltas = _effective_deltas(out_zero)
    np.testing.assert_array_equal(deltas["base_model.model.model.core.0.self_attn.k_proj"], 0.0)


def test_invalid_inputs_raise(tmp_path: Path):
    with pytest.raises(ValueError):
        build_coalition([], tmp_path / "empty", max_lora_rank=8)
    with pytest.raises(ValueError):
        build_coalition([("nonexistent", 1.0)], tmp_path / "bad_rank", max_lora_rank=0)
