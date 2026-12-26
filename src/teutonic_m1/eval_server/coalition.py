"""Exact rank-concatenated coalition LoRA + linear additive-delta construction.

Supports both:
- 2D LoRA pairs: B_sum = [c1*(a1/r1)*B1, ...], A_sum = [A1; ...], with thin-QR + SVD
  compression when sum(r_i) > max_lora_rank.
- Direct additive deltas (delta.<param_name>): exact linear sum sum_i c_i * delta_i.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from teutonic_m1 import config
from teutonic_m1.config import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE

logger = logging.getLogger(__name__)

COALITION_META_FILE = "coalition_meta.json"


@dataclass
class CoalitionInfo:
    out_dir: str
    adapter_sha256: str
    rank: int
    uncompressed_rank: int
    compressed: bool
    max_lora_rank: int
    frob_error: float
    rel_frob_error: float
    per_module_error: dict[str, dict[str, float]] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_safetensors_fp64(weights_path: Path) -> dict[str, np.ndarray]:
    """Load safetensors weights as float64 numpy arrays (handles bf16 via lazy torch)."""
    try:
        from safetensors.numpy import load_file as np_load_file

        raw = np_load_file(str(weights_path))
        return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
    except TypeError:
        import torch
        from safetensors.torch import load_file as pt_load_file

        raw_pt = pt_load_file(str(weights_path), device="cpu")
        return {k: v.to(dtype=torch.float64).numpy() for k, v in raw_pt.items()}


def _save_safetensors(tensors_fp64: dict[str, np.ndarray], out_path: Path, dtype: str) -> None:
    """Save tensors deterministically (sorted keys) in the requested dtype."""
    sorted_keys = sorted(tensors_fp64.keys())
    if dtype in ("float32", "fp32"):
        from safetensors.numpy import save_file as np_save_file

        out = {k: np.ascontiguousarray(tensors_fp64[k], dtype=np.float32) for k in sorted_keys}
        np_save_file(out, str(out_path), metadata={"format": "pt"})
    elif dtype in ("float16", "fp16"):
        from safetensors.numpy import save_file as np_save_file

        out = {k: np.ascontiguousarray(tensors_fp64[k], dtype=np.float16) for k in sorted_keys}
        np_save_file(out, str(out_path), metadata={"format": "pt"})
    elif dtype in ("bfloat16", "bf16"):
        import torch
        from safetensors.torch import save_file as pt_save_file

        out_pt = {
            k: torch.from_numpy(np.ascontiguousarray(tensors_fp64[k], dtype=np.float32))
            .to(dtype=torch.bfloat16)
            .contiguous()
            for k in sorted_keys
        }
        pt_save_file(out_pt, str(out_path), metadata={"format": "pt"})
    else:
        raise ValueError(f"Unsupported coalition dtype: {dtype!r}")


def _parse_lora_key(key: str) -> tuple[str, str] | None:
    """Parse a PEFT safetensors key into (module_prefix, 'A'|'B')."""
    for suffix, side in (
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)], side
    return None


def _canonicalize_svd_signs(
    u: np.ndarray, vt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fix SVD sign ambiguity deterministically so outputs are reproducible."""
    if u.size == 0:
        return u, vt
    u = u.copy()
    vt = vt.copy()
    for j in range(u.shape[1]):
        col = u[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            u[:, j] = -col
            vt[j, :] = -vt[j, :]
    return u, vt


def _compress_low_rank(
    b_sum: np.ndarray, a_sum: np.ndarray, target_rank: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compress B_sum @ A_sum to rank <= target_rank via thin QR + core SVD."""
    out_dim, _ = b_sum.shape
    _, in_dim = a_sum.shape

    q_b, r_b = np.linalg.qr(b_sum, mode="reduced")
    q_a, r_a = np.linalg.qr(a_sum.T, mode="reduced")
    core = r_b @ r_a.T

    u, s, vt = np.linalg.svd(core, full_matrices=False)
    u, vt = _canonicalize_svd_signs(u, vt)

    frob_norm = float(np.linalg.norm(s))
    k = min(target_rank, len(s))
    frob_error = float(np.linalg.norm(s[k:])) if k < len(s) else 0.0

    sqrt_s = np.sqrt(np.maximum(s[:k], 0.0))
    b_new = (q_b @ u[:, :k]) * sqrt_s[None, :]
    a_new = sqrt_s[:, None] * (vt[:k, :] @ q_a.T)

    if k < target_rank:
        b_pad = np.zeros((out_dim, target_rank), dtype=np.float64)
        a_pad = np.zeros((target_rank, in_dim), dtype=np.float64)
        b_pad[:, :k] = b_new
        a_pad[:k, :] = a_new
        b_new, a_new = b_pad, a_pad

    return b_new, a_new, frob_error, frob_norm


def build_coalition_with_info(
    members: list[tuple[str, float]],
    out_dir: str | os.PathLike[str],
    max_lora_rank: int = 256,
    *,
    dtype: str = "float32",
) -> CoalitionInfo:
    """Build a coalition adapter (2D LoRA + linear additive deltas) and return CoalitionInfo."""
    if not members:
        raise ValueError("members must be non-empty")
    if max_lora_rank <= 0:
        raise ValueError(f"max_lora_rank must be positive, got {max_lora_rank}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    loaded_members: list[dict[str, Any]] = []
    all_prefixes: set[str] = set()
    all_delta_keys: set[str] = set()
    target_modules_union: set[str] = set()
    base_model_name: str | None = None
    any_full_layer = False

    for adapter_dir_str, coeff in members:
        adapter_dir = Path(adapter_dir_str)
        cfg_path = adapter_dir / ADAPTER_CONFIG_FILE
        weights_path = adapter_dir / ADAPTER_WEIGHTS_FILE

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        r = int(cfg["r"])
        alpha = float(cfg.get("lora_alpha", r))
        if r <= 0:
            raise ValueError(f"Invalid rank r={r} in {cfg_path}")

        if int(cfg.get("format_version", 1)) >= 2 or cfg.get("full_layer"):
            any_full_layer = True

        if base_model_name is None and cfg.get("base_model_name_or_path"):
            base_model_name = str(cfg["base_model_name_or_path"])

        tm = cfg.get("target_modules")
        if isinstance(tm, list):
            target_modules_union.update(str(m) for m in tm)
        elif isinstance(tm, str):
            target_modules_union.add(tm)

        tensors = _load_safetensors_fp64(weights_path)
        pairs: dict[str, dict[str, np.ndarray]] = {}
        deltas: dict[str, np.ndarray] = {}
        for key, arr in tensors.items():
            if key.startswith(config.DELTA_KEY_PREFIX):
                deltas[key] = arr
                all_delta_keys.add(key)
                any_full_layer = True
                continue
            parsed = _parse_lora_key(key)
            if parsed is None:
                continue
            prefix, side = parsed
            pairs.setdefault(prefix, {})[side] = arr
            all_prefixes.add(prefix)

        for prefix, ab in pairs.items():
            if "A" not in ab or "B" not in ab:
                raise ValueError(f"Incomplete LoRA pair for {prefix} in {weights_path}")

        loaded_members.append(
            {
                "path": str(adapter_dir),
                "coeff": float(coeff),
                "r": r,
                "lora_alpha": alpha,
                "scale": float(coeff) * (alpha / float(r)),
                "sha256": _sha256_file(weights_path),
                "pairs": pairs,
                "deltas": deltas,
            }
        )

    if not all_prefixes and not all_delta_keys:
        raise ValueError("No LoRA A/B tensor pairs or delta tensors found in any member adapter")

    sorted_prefixes = sorted(all_prefixes)

    module_uncompressed_ranks: dict[str, int] = {}
    for prefix in sorted_prefixes:
        r_mod = sum(
            m["pairs"][prefix]["A"].shape[0]
            for m in loaded_members
            if prefix in m["pairs"] and m["coeff"] != 0.0
        )
        module_uncompressed_ranks[prefix] = r_mod

    uncompressed_rank = max(module_uncompressed_ranks.values()) if module_uncompressed_ranks else 0
    if uncompressed_rank == 0:
        r_out = 1
        compressed = False
    else:
        compressed = uncompressed_rank > max_lora_rank
        r_out = min(uncompressed_rank, max_lora_rank)

    out_tensors: dict[str, np.ndarray] = {}
    per_module_error: dict[str, dict[str, float]] = {}
    total_err_sq = 0.0
    total_norm_sq = 0.0

    for prefix in sorted_prefixes:
        b_blocks: list[np.ndarray] = []
        a_blocks: list[np.ndarray] = []
        out_dim: int | None = None
        in_dim: int | None = None

        for m in loaded_members:
            ab = m["pairs"].get(prefix)
            if ab is None:
                continue
            a_i = ab["A"]
            b_i = ab["B"]
            if out_dim is None:
                out_dim = b_i.shape[0]
                in_dim = a_i.shape[1]
            elif b_i.shape[0] != out_dim or a_i.shape[1] != in_dim:
                raise ValueError(
                    f"Shape mismatch for {prefix}: expected ({out_dim}, {in_dim}), "
                    f"got ({b_i.shape[0]}, {a_i.shape[1]}) in {m['path']}"
                )
            if m["coeff"] == 0.0:
                continue
            b_blocks.append(b_i * m["scale"])
            a_blocks.append(a_i)

        assert out_dim is not None and in_dim is not None
        if not b_blocks:
            b_out = np.zeros((out_dim, r_out), dtype=np.float64)
            a_out = np.zeros((r_out, in_dim), dtype=np.float64)
            mod_err = 0.0
            mod_norm = 0.0
        else:
            b_sum = np.concatenate(b_blocks, axis=1)
            a_sum = np.concatenate(a_blocks, axis=0)
            cur_rank = b_sum.shape[1]

            if cur_rank > r_out:
                b_out, a_out, mod_err, mod_norm = _compress_low_rank(b_sum, a_sum, r_out)
            else:
                if cur_rank < r_out:
                    b_out = np.zeros((out_dim, r_out), dtype=np.float64)
                    a_out = np.zeros((r_out, in_dim), dtype=np.float64)
                    b_out[:, :cur_rank] = b_sum
                    a_out[:cur_rank, :] = a_sum
                else:
                    b_out = b_sum
                    a_out = a_sum
                mod_err = 0.0
                mod_norm = 0.0

        total_err_sq += mod_err * mod_err
        total_norm_sq += mod_norm * mod_norm
        per_module_error[prefix] = {
            "frob_error": mod_err,
            "frob_norm": mod_norm,
            "rel_frob_error": (mod_err / mod_norm) if mod_norm > 0.0 else 0.0,
        }

        out_tensors[f"{prefix}.lora_A.weight"] = a_out
        out_tensors[f"{prefix}.lora_B.weight"] = b_out

    # Linearly combine all direct additive deltas: delta_out = sum_i coeff_i * delta_i
    for dkey in sorted(all_delta_keys):
        acc: np.ndarray | None = None
        for m in loaded_members:
            arr = m["deltas"].get(dkey)
            if arr is None:
                continue
            contrib = arr * m["coeff"]
            if acc is None:
                acc = contrib.copy()
            else:
                if contrib.shape != acc.shape:
                    raise ValueError(
                        f"Delta shape mismatch for {dkey}: {contrib.shape} vs {acc.shape} in {m['path']}"
                    )
                acc = acc + contrib
        if acc is not None:
            out_tensors[dkey] = acc

    frob_error = math.sqrt(total_err_sq)
    total_norm = math.sqrt(total_norm_sq)
    rel_frob_error = (frob_error / total_norm) if total_norm > 0.0 else 0.0

    weights_out = out_path / ADAPTER_WEIGHTS_FILE
    _save_safetensors(out_tensors, weights_out, dtype=dtype)
    adapter_sha256 = _sha256_file(weights_out)

    if not target_modules_union:
        for prefix in sorted_prefixes:
            target_modules_union.add(prefix.rsplit(".", 1)[-1])

    adapter_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r_out,
        "lora_alpha": r_out,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "target_modules": sorted(target_modules_union),
    }
    if any_full_layer:
        adapter_cfg["format_version"] = config.ADAPTER_FORMAT_VERSION
        adapter_cfg["adapter_type"] = config.ADAPTER_TYPE_FULL_LAYER
        adapter_cfg["full_layer"] = True
        adapter_cfg["delta_keys"] = sorted(
            k[len(config.DELTA_KEY_PREFIX) :] for k in all_delta_keys
        )
    if base_model_name is not None:
        adapter_cfg["base_model_name_or_path"] = base_model_name

    (out_path / ADAPTER_CONFIG_FILE).write_text(
        json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    meta = {
        "adapter_sha256": adapter_sha256,
        "compressed": compressed,
        "frob_error": frob_error,
        "full_layer": any_full_layer,
        "max_lora_rank": max_lora_rank,
        "members": [
            {
                "coeff": m["coeff"],
                "lora_alpha": m["lora_alpha"],
                "path": m["path"],
                "r": m["r"],
                "sha256": m["sha256"],
            }
            for m in loaded_members
        ],
        "per_module_error": per_module_error,
        "rank": r_out,
        "rel_frob_error": rel_frob_error,
        "uncompressed_rank": uncompressed_rank,
    }
    (out_path / COALITION_META_FILE).write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if compressed:
        logger.info(
            "Compressed coalition LoRA rank %d -> %d (frob_error=%.6e, rel_error=%.6e, sha256=%s)",
            uncompressed_rank,
            r_out,
            frob_error,
            rel_frob_error,
            adapter_sha256[:12],
        )

    return CoalitionInfo(
        out_dir=str(out_path),
        adapter_sha256=adapter_sha256,
        rank=r_out,
        uncompressed_rank=uncompressed_rank,
        compressed=compressed,
        max_lora_rank=max_lora_rank,
        frob_error=frob_error,
        rel_frob_error=rel_frob_error,
        per_module_error=per_module_error,
    )


def build_coalition(
    members: list[tuple[str, float]],
    out_dir: str | os.PathLike[str],
    max_lora_rank: int = 256,
    *,
    dtype: str = "float32",
) -> str:
    """Build a coalition adapter in out_dir and return str(out_dir)."""
    info = build_coalition_with_info(
        members=members,
        out_dir=out_dir,
        max_lora_rank=max_lora_rank,
        dtype=dtype,
    )
    return info.out_dir
