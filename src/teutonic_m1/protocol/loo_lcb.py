"""Pure Leave-One-Out (VCG) marginal contribution + paired document-level LCB + surplus burn.

Scoring rule for Mechanism 1:
- Given the full coalition S of screened LoRAs and paired per-document NLLs on held-out documents:
    delta_{i, d} = loss_d(S \ {i}) - loss_d(S)
- Document-clustered standard error:
    SE_i = std(delta_{i, :}, ddof=1) / sqrt(N_docs)
- Lower Confidence Bound (LCB):
    LCB_i = max(0, mean(delta_i) - z * SE_i)
- Payout fraction against fixed gain_scale (burning unallocated emission to UID 0):
    raw_i = LCB_i / gain_scale
    if sum(raw_i) < 1: weight_i = raw_i, burn_weight = 1 - sum(raw_i)
    else: weight_i = raw_i / sum(raw_i), burn_weight = 0
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class LooLcbMinerResult:
    uid: int
    n_docs: int
    coalition_mean_loss: float
    loo_mean_loss: float
    mean_delta: float
    se: float
    t_stat: float
    lcb: float
    reward_weight: float = 0.0


@dataclass(frozen=True)
class LooLcbEpochResult:
    coalition_uids: list[int]
    coalition_mean_loss: float
    z: float
    gain_scale: float
    burn_weight: float
    results: dict[int, LooLcbMinerResult] = field(default_factory=dict)

    @property
    def lcb_scores(self) -> dict[int, float]:
        return {uid: r.lcb for uid, r in self.results.items()}

    @property
    def reward_weights(self) -> dict[int, float]:
        return {uid: r.reward_weight for uid, r in self.results.items()}


def paired_doc_lcb(
    coalition_doc_losses: Sequence[float],
    loo_doc_losses: Sequence[float],
    *,
    z: float = 2.0,
) -> tuple[float, float, float, float]:
    """Return (mean_delta, se, t_stat, lcb) from paired per-document NLLs.

    Positive delta = loo_d - coalition_d means removing miner i hurts loss
    (i.e. miner i improved the coalition).
    """
    n = len(coalition_doc_losses)
    if n != len(loo_doc_losses):
        raise ValueError(f"Mismatched document counts: {n} vs {len(loo_doc_losses)}")
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    deltas = [float(l) - float(c) for c, l in zip(coalition_doc_losses, loo_doc_losses)]
    mean_d = sum(deltas) / n
    if n == 1:
        se = 0.0
    else:
        var = sum((d - mean_d) ** 2 for d in deltas) / (n - 1)
        se = math.sqrt(max(0.0, var) / n)

    if se > 0.0:
        t_stat = mean_d / se
    elif mean_d > 0.0:
        t_stat = float("inf")
    elif mean_d < 0.0:
        t_stat = float("-inf")
    else:
        t_stat = 0.0

    lcb = max(0.0, mean_d - z * se)
    return mean_d, se, t_stat, lcb


def score_epoch_loo_lcb(
    coalition_uids: Sequence[int],
    coalition_doc_losses: Sequence[float],
    loo_doc_losses_by_uid: dict[int, Sequence[float]],
    *,
    z: float = 2.0,
    gain_scale: float = 0.05,
) -> LooLcbEpochResult:
    """Score a full epoch using Pure LOO + paired document-level LCB + surplus burn to UID 0."""
    if gain_scale <= 0.0:
        raise ValueError(f"gain_scale must be > 0, got {gain_scale}")
    if z < 0.0:
        raise ValueError(f"z must be >= 0, got {z}")

    uids = [int(u) for u in coalition_uids]
    n_docs = len(coalition_doc_losses)
    coal_mean = (sum(float(x) for x in coalition_doc_losses) / n_docs) if n_docs > 0 else 0.0

    raw_stats: dict[int, tuple[float, float, float, float, float]] = {}
    for uid in uids:
        if uid not in loo_doc_losses_by_uid:
            raise KeyError(f"Missing LOO document losses for uid={uid}")
        loo_losses = loo_doc_losses_by_uid[uid]
        loo_mean = (sum(float(x) for x in loo_losses) / len(loo_losses)) if loo_losses else 0.0
        mean_d, se, t_stat, lcb = paired_doc_lcb(coalition_doc_losses, loo_losses, z=z)
        raw_stats[uid] = (loo_mean, mean_d, se, t_stat, lcb)

    raw_fracs = {uid: raw_stats[uid][4] / gain_scale for uid in uids}
    total_frac = sum(raw_fracs.values())

    if total_frac <= 0.0:
        weights = {uid: 0.0 for uid in uids}
        burn_weight = 1.0
    elif total_frac >= 1.0:
        weights = {uid: raw_fracs[uid] / total_frac for uid in uids}
        burn_weight = 0.0
    else:
        weights = dict(raw_fracs)
        burn_weight = 1.0 - total_frac

    results = {
        uid: LooLcbMinerResult(
            uid=uid,
            n_docs=n_docs,
            coalition_mean_loss=coal_mean,
            loo_mean_loss=raw_stats[uid][0],
            mean_delta=raw_stats[uid][1],
            se=raw_stats[uid][2],
            t_stat=raw_stats[uid][3],
            lcb=raw_stats[uid][4],
            reward_weight=weights[uid],
        )
        for uid in uids
    }
    return LooLcbEpochResult(
        coalition_uids=uids,
        coalition_mean_loss=coal_mean,
        z=z,
        gain_scale=gain_scale,
        burn_weight=burn_weight,
        results=results,
    )
