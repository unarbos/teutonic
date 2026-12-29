"""Paired Split B Banzhaf attribution for epoch merges."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import numpy as np


FIRST_EPOCH = 0
ALL_VALID_FIRST_EPOCH = 4
BACKFILLED_EPOCHS: frozenset[int] = frozenset()
EPOCH_CREDIT_CAP = 1.0
CREDIT_RULE_V1 = "max(0, mean_B - 2*SE_B) * banzhaf_share"
CREDIT_RULE = "min(max(0, mean_B - 2*SE_B), 1.0) * banzhaf_share"
EXACT_LIMIT = 4


def credit_rule(epoch: int) -> str:
    if epoch >= ALL_VALID_FIRST_EPOCH:
        return CREDIT_RULE
    if epoch >= FIRST_EPOCH or epoch in BACKFILLED_EPOCHS:
        return CREDIT_RULE_V1
    return "max(0, mean_B - 2*SE_B) * fisher_share"


def masks_for(n: int, seed: int) -> list[int]:
    """Each mask bit identifies one player update, in commit order."""
    if n < 1:
        raise ValueError("Need at least one active update")
    if n <= EXACT_LIMIT:
        return list(range(1 << n))

    # Balanced, randomized orthogonal contrasts. Each column is balanced and
    # every row has a complement. A public random shift makes each row uniform
    # over subsets. For n <= 16 the columns are pairwise orthogonal, removing
    # interference from other additive effects. At most 32 trials in total.
    rng = np.random.default_rng([seed, 0xBA12])
    half = 8 if n <= 8 else 16
    codes = rng.permutation(half).tolist()
    shift = int.from_bytes(rng.bytes((n + 7) // 8), "little") & ((1 << n) - 1)
    extra = rng.integers(0, 2, size=(half, max(0, n - half)))
    full = (1 << n) - 1
    result = []
    for row in range(half):
        mask = shift
        for j in range(min(n, half)):
            mask ^= ((row & codes[j]).bit_count() % 2) << j
        for j, bit in enumerate(extra[row], start=half):
            mask ^= int(bit) << j
        result.extend((mask, full ^ mask))
    return result


@dataclass(frozen=True)
class Attribution:
    raw: np.ndarray
    share: np.ndarray
    audit: dict


def _job_key(job: Sequence[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
    return tuple((str(p), round(float(w), 12)) for p, w in job)


def _finalize(
    n: int,
    masks: list[int],
    losses: dict[int, Sequence[float]],
    base: Sequence[float],
    *,
    scope: Optional[str] = None,
    credit_cap: Optional[float] = None,
) -> Attribution:
    size = len(base)
    means = {}
    for mask, vector in losses.items():
        a = np.asarray(vector, dtype=np.float64)
        if not size or a.shape != (size,) or not np.isfinite(a).all():
            raise ValueError(f"Invalid Split B losses for mask {mask}")
        means[mask] = float(a.mean())

    # Equal-size in/out groups give E[L | absent] - E[L | present].
    raw = np.array([
        math.fsum((-1 if m & (1 << i) else 1) * means[m] for m in masks)
        / (len(masks) // 2)
        for i in range(n)
    ])
    positive = np.maximum(raw, 0.0)
    total = float(positive.sum())
    if not np.isfinite(total) or not np.isfinite(raw).all():
        raise ValueError("Nonfinite Banzhaf attribution")
    share = positive / total if total > 0 else np.zeros(n)
    audit: dict = {
        "method": "exact" if n <= EXACT_LIMIT else "sampled",
        "masks": [str(m) for m in masks],
        "mean_loss_b": {str(m): v for m, v in means.items()},
    }
    if scope is not None:
        audit["scope"] = scope
    if credit_cap is not None:
        audit["credit_cap"] = float(credit_cap)
    return Attribution(raw, share, audit)


def attribute(
    paths: Sequence[tuple[str, float]],
    alpha: float,
    seed: int,
    base: Sequence[float],
    merged: Sequence[float],
    evaluate,
) -> Attribution:
    """Reuse the base and full losses. Never refit or renormalize a subset."""
    n = len(paths)
    masks = masks_for(n, seed)
    full = (1 << n) - 1
    losses: dict[int, Sequence[float]] = {0: base, full: merged}
    missing = sorted(set(masks) - losses.keys())
    if missing:
        jobs = [[p for i, p in enumerate(paths) if mask & (1 << i)] for mask in missing]
        values = evaluate(jobs, alpha)
        if len(values) != len(jobs):
            raise ValueError("Incomplete Banzhaf trials")
        losses.update(zip(missing, values))
    return _finalize(n, masks, losses, base)


def attribute_coalitions(
    n: int,
    alpha: float,
    seed: int,
    base: Sequence[float],
    merged: Sequence[float],
    build_job: Callable[[Sequence[int]], list[tuple[str, float]]],
    evaluate,
    *,
    full_job: Optional[Sequence[tuple[str, float]]] = None,
    scope: Optional[str] = "all_valid",
    credit_cap: Optional[float] = EPOCH_CREDIT_CAP,
) -> Attribution:
    """Banzhaf attribution over all valid files by re-solving each coalition's merge.

    Reuses base (empty/invalid coalition), full (identical to grand coalition),
    and deduplicates identical coalition merges so dropped/harmful files incur
    zero extra GPU evaluations.
    """
    masks = masks_for(n, seed)
    full = (1 << n) - 1
    losses: dict[int, Sequence[float]] = {0: base, full: merged}
    missing = sorted(set(masks) - losses.keys())
    full_key = _job_key(full_job) if full_job is not None else None

    unique_jobs: list[list[tuple[str, float]]] = []
    key_to_idx: dict[tuple[tuple[str, float], ...], int] = {}
    job_masks: list[list[int]] = []

    for mask in missing:
        idxs = [i for i in range(n) if mask & (1 << i)]
        job = build_job(idxs)
        if not job:
            losses[mask] = base
            continue
        key = _job_key(job)
        if full_key is not None and key == full_key:
            losses[mask] = merged
            continue
        j_idx = key_to_idx.get(key)
        if j_idx is None:
            j_idx = len(unique_jobs)
            key_to_idx[key] = j_idx
            unique_jobs.append(job)
            job_masks.append([mask])
        else:
            job_masks[j_idx].append(mask)

    if unique_jobs:
        values = evaluate(unique_jobs, alpha)
        if len(values) != len(unique_jobs):
            raise ValueError("Incomplete Banzhaf trials")
        for mlist, val in zip(job_masks, values):
            for mask in mlist:
                losses[mask] = val

    return _finalize(n, masks, losses, base, scope=scope, credit_cap=credit_cap)


# ---------------------------------------------------------------------------
# Run 9: Paired per-sequence Split-A Banzhaf contribution-weighted LoRA merge
# ---------------------------------------------------------------------------

class NonFiniteLossError(ValueError):
    """Raised when a coalition evaluation produces NaN/Inf losses or scores."""

    def __init__(self, message: str, *, mask: Optional[int] = None) -> None:
        super().__init__(message)
        self.mask = mask


RUN9_GAIN_SCALE = 0.05
RUN9_Z = 2.0
RUN9_CREDIT_RULE = "w_i = s_i / max(0.05, sum_j s_j), s_i = max(0, mean_d(g_{i,d}) - 2*SE_d(g_{i,d}))"


@dataclass(frozen=True)
class Run9BanzhafResult:
    g: np.ndarray        # shape (n, D): per-miner per-sequence contrasts
    mean_g: np.ndarray   # shape (n,)
    se_g: np.ndarray     # shape (n,)
    s: np.ndarray        # shape (n,): max(0, mean_g - z * se_g)
    w: np.ndarray        # shape (n,): s / max(gain_scale, sum(s))
    audit: dict


def score_run9_banzhaf(
    n: int,
    masks: Sequence[int],
    losses: Mapping[int, Sequence[float]],
    *,
    seed: int,
    z: float = RUN9_Z,
    gain_scale: float = RUN9_GAIN_SCALE,
    uids: Optional[Sequence[int]] = None,
) -> Run9BanzhafResult:
    """Compute Run 9 paired per-sequence Banzhaf scores and merge weights.

    - For n <= EXACT_LIMIT (4): exact enumeration over all 2^n subsets.
    - For n > EXACT_LIMIT: balanced complementary masks with exact empty-row
      control-variate correction:
        L'_d(empty) = L_d(full), L'_d(S) = L_d(S) for S != empty;
        g_{i,d} = contrast_masks(L'_d) + (L_d(empty) - L_d(full)) / 2^(n-1).
    - s_i = max(0, mean_d(g_{i,d}) - z * SE_d(g_{i,d}))
    - w_i = s_i / max(gain_scale, sum_j s_j)
    """
    if n < 1:
        raise ValueError("Need at least one valid submission")
    if gain_scale <= 0.0:
        raise ValueError(f"gain_scale must be > 0, got {gain_scale}")
    if z < 0.0:
        raise ValueError(f"z must be >= 0, got {z}")

    mask_list = [int(m) for m in masks]
    full = (1 << n) - 1
    required = set(mask_list) | {0, full}
    missing = required - set(losses.keys())
    if missing:
        raise ValueError(f"Missing Split A losses for masks: {sorted(missing)}")

    base_arr = np.asarray(losses[0], dtype=np.float64)
    if base_arr.ndim != 1 or base_arr.size == 0:
        raise ValueError("Invalid base Split A per-sequence losses shape")
    if not np.isfinite(base_arr).all():
        raise NonFiniteLossError("Nonfinite base Split A per-sequence losses", mask=0)
    n_seqs = int(base_arr.size)

    loss_vecs: dict[int, np.ndarray] = {}
    for m in required:
        arr = np.asarray(losses[m], dtype=np.float64)
        if arr.shape != (n_seqs,):
            raise ValueError(f"Invalid Split A per-sequence losses shape for mask {m}")
        if not np.isfinite(arr).all():
            raise NonFiniteLossError(f"Nonfinite Split A per-sequence losses for mask {m}", mask=m)
        loss_vecs[m] = arr

    full_arr = loss_vecs[full]
    g = np.zeros((n, n_seqs), dtype=np.float64)

    if n <= EXACT_LIMIT:
        expected = list(range(1 << n))
        if sorted(mask_list) != expected:
            raise ValueError(f"Exact Banzhaf requires all {1 << n} masks for n={n}")
        denom = float(1 << (n - 1))
        for i in range(n):
            bit = 1 << i
            acc = np.zeros(n_seqs, dtype=np.float64)
            for m in mask_list:
                if not (m & bit):
                    acc += loss_vecs[m] - loss_vecs[m | bit]
            g[i] = acc / denom
        empty_corr: dict = {
            "applied": False,
            "description": (
                f"Exact enumeration over all {1 << n} subsets (n <= {EXACT_LIMIT}); "
                "no empty-row sampling correction applied."
            ),
        }
    else:
        if len(mask_list) == 0 or len(mask_list) % 2 != 0:
            raise ValueError(f"Balanced sampled masks must have even positive length, got {len(mask_list)}")
        half = float(len(mask_list) // 2)
        corr_scale = math.ldexp(1.0, -(n - 1))
        empty_term = (base_arr - full_arr) * corr_scale
        for i in range(n):
            bit = 1 << i
            acc = np.zeros(n_seqs, dtype=np.float64)
            for m in mask_list:
                vec = full_arr if m == 0 else loss_vecs[m]
                if m & bit:
                    acc -= vec
                else:
                    acc += vec
            g[i] = (acc / half) + empty_term
        empty_corr = {
            "applied": True,
            "description": (
                "Auxiliary L'(empty)=L(full) and L'(S)=L(S) otherwise; "
                "balanced absent-minus-present contrast of L' over masks plus "
                "per-sequence (L(empty)-L(full))/2^(n-1) before the 2*SE step."
            ),
            "scale": corr_scale,
        }

    mean_g = np.mean(g, axis=1)
    if n_seqs > 1:
        se_g = np.std(g, axis=1, ddof=1) / math.sqrt(float(n_seqs))
    else:
        se_g = np.zeros(n, dtype=np.float64)

    s = np.maximum(0.0, mean_g - float(z) * se_g)
    total_s = float(np.sum(s))
    if not (np.isfinite(g).all() and np.isfinite(s).all() and math.isfinite(total_s)):
        raise NonFiniteLossError("Nonfinite Run 9 Banzhaf scores")

    if total_s > 0.0:
        w = s / max(float(gain_scale), total_s)
    else:
        w = np.zeros(n, dtype=np.float64)

    if not np.isfinite(w).all():
        raise NonFiniteLossError("Nonfinite Run 9 Banzhaf weights")

    uid_list = [int(u) for u in uids] if uids is not None else list(range(n))
    audit: dict = {
        "schema": "run9_split_a_banzhaf_v1",
        "method": "exact" if n <= EXACT_LIMIT else "sampled",
        "split": "split_a",
        "coalition_rule": "uniform_average_1_over_size",
        "gain_scale": float(gain_scale),
        "z": float(z),
        "seed": int(seed),
        "n_seqs": n_seqs,
        "uids": uid_list,
        "masks": [str(m) for m in mask_list],
        "empty_row_correction": empty_corr,
        "base_loss_a": [float(x) for x in base_arr],
        "full_loss_a": [float(x) for x in full_arr],
        "mean_loss_a": {str(m): float(np.mean(loss_vecs[m])) for m in sorted(loss_vecs)},
        "per_seq_loss_a": {str(m): [float(x) for x in loss_vecs[m]] for m in sorted(loss_vecs)},
        "per_seq_contrasts": [[float(x) for x in g[i]] for i in range(n)],
        "miner_stats": [
            {
                "uid": uid_list[i],
                "mean_g": float(mean_g[i]),
                "se_g": float(se_g[i]),
                "s": float(s[i]),
                "w": float(w[i]),
            }
            for i in range(n)
        ],
    }
    return Run9BanzhafResult(g=g, mean_g=mean_g, se_g=se_g, s=s, w=w, audit=audit)


def evaluate_run9_banzhaf(
    paths: Sequence[str],
    seed: int,
    base_loss_a: Sequence[float],
    evaluate,
    *,
    z: float = RUN9_Z,
    gain_scale: float = RUN9_GAIN_SCALE,
    uids: Optional[Sequence[int]] = None,
) -> Run9BanzhafResult:
    """Evaluate Run 9 uniform-average coalitions on Split A and return Banzhaf weights."""
    n = len(paths)
    masks = masks_for(n, seed)
    full = (1 << n) - 1
    losses: dict[int, Sequence[float]] = {0: base_loss_a}
    missing = sorted((set(masks) | {full}) - {0})
    if missing:
        jobs: list[list[tuple[str, float]]] = []
        for mask in missing:
            idxs = [i for i in range(n) if mask & (1 << i)]
            w = 1.0 / float(len(idxs))
            jobs.append([(str(paths[i]), w) for i in idxs])
        values = evaluate(jobs, 1.0)
        if len(values) != len(jobs):
            raise ValueError("Incomplete Run 9 Banzhaf coalition trials")
        losses.update(zip(missing, values))
    return score_run9_banzhaf(
        n,
        masks,
        losses,
        seed=seed,
        z=z,
        gain_scale=gain_scale,
        uids=uids,
    )
