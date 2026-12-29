"""Paired Split B Banzhaf attribution for epoch merges."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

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
