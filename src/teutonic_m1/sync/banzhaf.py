"""Paired Split B Banzhaf attribution for a fixed, already selected merge."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


FIRST_EPOCH = 3
# Epochs 0-2 were scored with Fisher shares live and later backfilled to Banzhaf credit.
BACKFILLED_EPOCHS = frozenset({0, 1, 2})
CREDIT_RULE = "max(0, mean_B - 2*SE_B) * banzhaf_share"
EXACT_LIMIT = 4


def credit_rule(epoch: int) -> str:
    if epoch >= FIRST_EPOCH or epoch in BACKFILLED_EPOCHS:
        return CREDIT_RULE
    return "max(0, mean_B - 2*SE_B) * fisher_share"


def masks_for(n: int, seed: int) -> list[int]:
    """Each mask bit identifies one positive-weight update, in commit order."""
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
    losses = {0: base, full: merged}
    missing = sorted(set(masks) - losses.keys())
    if missing:
        jobs = [[p for i, p in enumerate(paths) if mask & (1 << i)] for mask in missing]
        values = evaluate(jobs, alpha)
        if len(values) != len(jobs):
            raise ValueError("Incomplete Banzhaf trials")
        losses.update(zip(missing, values))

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
    return Attribution(raw, share, {
        "method": "exact" if n <= EXACT_LIMIT else "sampled",
        "masks": [str(m) for m in masks],
        "mean_loss_b": {str(m): v for m, v in means.items()},
    })
