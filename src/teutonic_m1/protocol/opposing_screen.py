"""Pre-eval opposing-pair negative-cosine screening for Mechanism 1 adapters.

Detects colluding / opposing-adapter leave-one-out (LOO) attacks in which two
submissions (i, j) contain cancelling parameter updates (dW_j ≈ -c * dW_i) so
that they cancel in the full coalition S while leaving either one out ruins the
coalition loss and inflates both miners' LOO marginal contributions.

Computes the exact effective parameter-delta cosine similarity across BOTH:
  1. 2D LoRA pairs (dW = scale * B @ A, or transposed for PEFT embeddings) via
     exact rotation-invariant Frobenius inner products without materializing
     (out, in) weight matrices:
       <s1 B1 A1, s2 B2 A2>_F = s1 * s2 * tr((B2^T B1) @ (A1 A2^T))
                              = s1 * s2 * sum((B2^T B1) * (A2 A1^T))
     which holds for any ranks r1, r2 (including r1 != r2) and is invariant to
     invertible factor rotations (B -> B R, A -> R^{-1} A).
  2. Direct additive deltas (delta.<param_name>, e.g. RMSNorm / loop_adaln /
     gates / biases) via exact Euclidean dot products <d1, d2>.

When any pair (i, j) has cos(dW_i, dW_j) <= cosine_threshold (default -0.5),
BOTH submissions are rejected before coalition evaluation starts.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from teutonic_m1 import config
from teutonic_m1.protocol.adapter import (
    _load_adapter_config,
    lora_prefix_to_hf_weight_key,
    parse_delta_tensor_key,
    parse_lora_tensor_key,
)


@dataclass(frozen=True)
class OpposingPairMatch:
    """A pair of submissions flagged as opposing negative-cosine adapters."""

    uid_a: int
    uid_b: int
    cosine: float
    dot_product: float
    norm_a: float
    norm_b: float
    lora_dot: float
    delta_dot: float


@dataclass(frozen=True)
class OpposingScreenResult:
    """Outcome of pre-eval opposing-pair negative-cosine screening."""

    kept_uids: tuple[int, ...]
    rejected: dict[int, str]
    opposing_pairs: tuple[OpposingPairMatch, ...]
    pairwise_cosines: dict[tuple[int, int], float]
    threshold: float


@dataclass(frozen=True)
class _AdapterDeltaRepr:
    """Compact exact representation of an adapter's effective parameter delta."""

    uid: int
    scale: float
    lora_pairs: dict[str, tuple[Any, Any, bool]]  # hf_weight_key -> (A_fp32, B_fp32, transpose_product)
    additive_deltas: dict[str, Any]  # hf_param_name -> delta_fp32
    lora_norm_sq: float
    delta_norm_sq: float
    norm: float


def _resolve_weights_and_root(adapter_path: Union[str, Path]) -> tuple[Path, Path]:
    """Accept either an adapter directory (containing adapter_model.safetensors) or a bare .safetensors file."""
    p = Path(adapter_path)
    if p.is_file():
        return p.parent, p
    if p.is_dir():
        weights = p / config.ADAPTER_WEIGHTS_FILE
        if weights.is_file():
            return p, weights
        raise FileNotFoundError(f"Missing {config.ADAPTER_WEIGHTS_FILE} in adapter directory {p}")
    raise FileNotFoundError(f"Adapter path not found: {p}")


def _load_adapter_delta_repr(uid: int, adapter_path: Union[str, Path]) -> _AdapterDeltaRepr:
    """Load an adapter's LoRA factors and additive deltas and compute its exact effective L2 norm."""
    import torch
    from safetensors import safe_open

    root, weights_path = _resolve_weights_and_root(adapter_path)
    cfg = _load_adapter_config(root, weights_path)
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank r={r} in adapter {adapter_path}")
    scale = alpha / float(r)

    tmp_pairs: dict[str, dict[str, Any]] = {}
    is_emb_flag: dict[str, bool] = {}
    additive_deltas: dict[str, Any] = {}

    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            delta_param = parse_delta_tensor_key(key)
            if delta_param is not None:
                additive_deltas[delta_param] = f.get_tensor(key).to(dtype=torch.float32)
                continue

            parsed = parse_lora_tensor_key(key)
            if parsed is not None:
                mod_prefix, side, is_emb = parsed
                tmp_pairs.setdefault(mod_prefix, {})[side] = f.get_tensor(key).to(dtype=torch.float32)
                is_emb_flag[mod_prefix] = is_emb_flag.get(mod_prefix, False) or is_emb
                continue

    lora_pairs: dict[str, tuple[Any, Any, bool]] = {}
    for mod_prefix in sorted(tmp_pairs.keys()):
        pair = tmp_pairs[mod_prefix]
        if "A" in pair and "B" in pair:
            hf_key = lora_prefix_to_hf_weight_key(mod_prefix, None)
            if hf_key is not None:
                lora_pairs[hf_key] = (pair["A"], pair["B"], bool(is_emb_flag[mod_prefix]))

    lora_norm_sq = 0.0
    scale_sq = scale * scale
    for a_t, b_t, _tr in lora_pairs.values():
        if a_t.ndim != 2 or b_t.ndim != 2:
            continue
        # ||scale * B @ A||_F^2 = scale^2 * tr((B^T B) @ (A A^T)) = scale^2 * sum((B^T B) * (A A^T))
        # Invariant to transpose_product since ||X^T||_F^2 == ||X||_F^2.
        btb = torch.matmul(b_t.transpose(0, 1), b_t)
        aat = torch.matmul(a_t, a_t.transpose(0, 1))
        lora_norm_sq += scale_sq * float((btb * aat).sum(dtype=torch.float64).item())

    delta_norm_sq = 0.0
    for d_t in additive_deltas.values():
        delta_norm_sq += float((d_t * d_t).sum(dtype=torch.float64).item())

    norm_sq = max(0.0, lora_norm_sq + delta_norm_sq)
    return _AdapterDeltaRepr(
        uid=int(uid),
        scale=scale,
        lora_pairs=lora_pairs,
        additive_deltas=additive_deltas,
        lora_norm_sq=max(0.0, lora_norm_sq),
        delta_norm_sq=max(0.0, delta_norm_sq),
        norm=math.sqrt(norm_sq),
    )


def compute_effective_delta_inner_product(
    rep_a: _AdapterDeltaRepr,
    rep_b: _AdapterDeltaRepr,
) -> tuple[float, float, float]:
    """Return exact (total_dot, lora_dot, delta_dot) between two effective parameter deltas."""
    import torch

    lora_dot = 0.0
    scale_prod = rep_a.scale * rep_b.scale
    shared_lora_keys = rep_a.lora_pairs.keys() & rep_b.lora_pairs.keys()
    for key in shared_lora_keys:
        a1, b1, tr1 = rep_a.lora_pairs[key]
        a2, b2, tr2 = rep_b.lora_pairs[key]
        if a1.ndim != 2 or b1.ndim != 2 or a2.ndim != 2 or b2.ndim != 2:
            continue
        if tr1 == tr2:
            # Both standard (B @ A) or both transposed ((B @ A)^T):
            # <B1 A1, B2 A2>_F = tr((B2^T B1) @ (A1 A2^T)) = sum((B2^T B1) * (A2 A1^T))
            # Works for any ranks r1, r2 because both products have shape (r2, r1).
            if b1.shape[0] != b2.shape[0] or a1.shape[1] != a2.shape[1]:
                continue
            b_ip = torch.matmul(b2.transpose(0, 1), b1)  # (r2, r1)
            a_ip = torch.matmul(a2, a1.transpose(0, 1))  # (r2, r1)
            lora_dot += scale_prod * float((b_ip * a_ip).sum(dtype=torch.float64).item())
        else:
            # One standard, one transposed:
            # <B1 A1, (B2 A2)^T>_F = tr((B2 A2) @ (B1 A1)) = tr((A2 B1) @ (A1 B2))
            if b1.shape[0] != a2.shape[1] or a1.shape[1] != b2.shape[0]:
                continue
            ab1 = torch.matmul(a2, b1)  # (r2, r1)
            ab2 = torch.matmul(a1, b2).transpose(0, 1)  # (r2, r1)
            lora_dot += scale_prod * float((ab1 * ab2).sum(dtype=torch.float64).item())

    delta_dot = 0.0
    shared_delta_keys = rep_a.additive_deltas.keys() & rep_b.additive_deltas.keys()
    for key in shared_delta_keys:
        d1 = rep_a.additive_deltas[key]
        d2 = rep_b.additive_deltas[key]
        if d1.shape != d2.shape:
            continue
        delta_dot += float((d1 * d2).sum(dtype=torch.float64).item())

    return lora_dot + delta_dot, lora_dot, delta_dot


def screen_opposing_pairs(
    submissions: Sequence[tuple[int, Union[str, Path]]],
    *,
    cosine_threshold: float = config.DEFAULT_OPPOSING_PAIR_COSINE_THRESHOLD,
    max_workers: int = 1,
) -> OpposingScreenResult:
    """Screen verified submissions and reject both UIDs of any opposing negative-cosine pair.

    Args:
        submissions: Sequence of (uid, adapter_path) where adapter_path is either an adapter
            directory containing adapter_model.safetensors or a bare .safetensors file.
        cosine_threshold: Reject both submissions whenever cos(dW_i, dW_j) <= cosine_threshold.
            Default is config.DEFAULT_OPPOSING_PAIR_COSINE_THRESHOLD (-0.5).
        max_workers: Parallel loader threads for reading safetensors files.

    Returns:
        OpposingScreenResult with kept_uids (in input order), rejected {uid: reason},
        opposing_pairs, and all pairwise_cosines keyed by (min_uid, max_uid).
    """
    items = [(int(uid), path) for uid, path in submissions]
    threshold = float(cosine_threshold)

    if len(items) <= 1:
        return OpposingScreenResult(
            kept_uids=tuple(uid for uid, _ in items),
            rejected={},
            opposing_pairs=(),
            pairwise_cosines={},
            threshold=threshold,
        )

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(int(max_workers), len(items))) as ex:
            reps = list(ex.map(lambda item: _load_adapter_delta_repr(item[0], item[1]), items))
    else:
        reps = [_load_adapter_delta_repr(uid, path) for uid, path in items]

    pairwise_cosines: dict[tuple[int, int], float] = {}
    opposing_pairs: list[OpposingPairMatch] = []
    peers_by_uid: dict[int, list[tuple[int, float]]] = {}

    n = len(reps)
    for i in range(n):
        rep_a = reps[i]
        for j in range(i + 1, n):
            rep_b = reps[j]
            total_dot, lora_dot, delta_dot = compute_effective_delta_inner_product(rep_a, rep_b)
            denom = rep_a.norm * rep_b.norm
            if denom > 0.0:
                cos = max(-1.0, min(1.0, total_dot / denom))
            else:
                cos = 0.0

            pair_key = (min(rep_a.uid, rep_b.uid), max(rep_a.uid, rep_b.uid))
            pairwise_cosines[pair_key] = cos

            if cos <= threshold:
                opposing_pairs.append(
                    OpposingPairMatch(
                        uid_a=rep_a.uid,
                        uid_b=rep_b.uid,
                        cosine=cos,
                        dot_product=total_dot,
                        norm_a=rep_a.norm,
                        norm_b=rep_b.norm,
                        lora_dot=lora_dot,
                        delta_dot=delta_dot,
                    )
                )
                peers_by_uid.setdefault(rep_a.uid, []).append((rep_b.uid, cos))
                peers_by_uid.setdefault(rep_b.uid, []).append((rep_a.uid, cos))

    rejected: dict[int, str] = {}
    for uid, peers in peers_by_uid.items():
        peers_sorted = sorted(peers, key=lambda x: (x[1], x[0]))
        peer_desc = ", ".join(f"uid={p_uid} cos={p_cos:.6f}" for p_uid, p_cos in peers_sorted)
        rejected[uid] = f"opposing_pair_negative_cosine: {peer_desc} (threshold={threshold:.3f})"

    kept_uids = tuple(uid for uid, _ in items if uid not in rejected)
    return OpposingScreenResult(
        kept_uids=kept_uids,
        rejected=rejected,
        opposing_pairs=tuple(opposing_pairs),
        pairwise_cosines=pairwise_cosines,
        threshold=threshold,
    )
