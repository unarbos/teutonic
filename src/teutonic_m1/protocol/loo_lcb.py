r"""Pure Leave-One-Out (VCG) marginal contribution + paired document-level LCB + surplus burn.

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


def compute_rolling_weights(
    state_db: Any,
    *,
    current_epoch: Optional[int] = None,
    window_epochs: int = 10,
) -> dict[str, Any]:
    """Compute rolling N-epoch average weights across the last window_epochs completed epochs.

    Missing an epoch counts as 0.0 (sum of epoch normalized weights divided by
    len(window)), rewarding consistent contribution. Positive rolling scores are
    normalized to sum to 1.0; if no UID has a positive score, returns an empty map
    (100% burn to UID 0).
    """
    if window_epochs < 1:
        raise ValueError(f"window_epochs must be >= 1, got {window_epochs}")

    scored_epochs: list[int] = state_db.list_scored_epochs(max_epoch=current_epoch)
    window = scored_epochs[-int(window_epochs):] if scored_epochs else []
    if not window:
        return {
            "window_epochs": [],
            "window_size": 0,
            "raw_averages": {},
            "normalized_weights": {},
        }

    sums: dict[int, float] = {}
    for ep in window:
        for row in state_db.list_scores(ep):
            uid = int(row["uid"])
            w = row.get("normalized_weight")
            if w is None:
                continue
            val = float(w)
            if math.isfinite(val) and val > 0.0:
                sums[uid] = sums.get(uid, 0.0) + val

    denom = float(len(window))
    raw_averages = {uid: total / denom for uid, total in sorted(sums.items())}
    positive = {uid: avg for uid, avg in raw_averages.items() if avg > 0.0}
    total_pos = sum(positive.values())
    if total_pos > 0.0:
        normalized = {uid: avg / total_pos for uid, avg in positive.items()}
    else:
        normalized = {}

    return {
        "window_epochs": list(window),
        "window_size": len(window),
        "raw_averages": raw_averages,
        "normalized_weights": normalized,
    }


def should_submit_weights(
    state_db: Any,
    *,
    current_epoch: int,
    interval_seconds: float = 3600.0,
    interval_epochs: int = 2,
    now_utc: Optional[Any] = None,
) -> tuple[bool, str, Optional[str]]:
    """Return (due, reason, next_due_utc_iso) for hourly/periodic weight submission."""
    import datetime as _dt

    now = now_utc if now_utc is not None else _dt.datetime.now(_dt.timezone.utc)
    if state_db is None:
        return True, "no_state_db", None

    last = state_db.latest_weight_submission(status="submitted")
    last_ts_str: Optional[str] = None
    last_ep: Optional[int] = None
    if last is not None:
        last_ts_str = last.get("submitted_at")
        last_ep = int(last["epoch"])
    else:
        legacy = state_db.latest_submitted_score_info()
        if legacy is not None:
            last_ts_str = legacy.get("updated_at")
            last_ep = int(legacy["epoch"])

    if last_ts_str is None or last_ep is None:
        return True, "initial_submission", None

    try:
        last_dt = _dt.datetime.fromisoformat(str(last_ts_str).replace("Z", "+00:00"))
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=_dt.timezone.utc)
    except Exception:
        return True, "unparseable_last_timestamp", None

    elapsed_s = (now - last_dt).total_seconds()
    epochs_since = int(current_epoch) - int(last_ep)
    next_due = (last_dt + _dt.timedelta(seconds=max(0.0, float(interval_seconds)))).isoformat().replace("+00:00", "Z")

    if interval_seconds <= 0.0 and interval_epochs <= 0:
        return True, "every_epoch", next_due
    if interval_seconds > 0.0 and elapsed_s >= float(interval_seconds):
        return True, f"interval_seconds_elapsed ({elapsed_s:.0f}s >= {interval_seconds:.0f}s)", next_due
    if interval_epochs > 0 and epochs_since >= int(interval_epochs):
        return True, f"interval_epochs_elapsed ({epochs_since} >= {interval_epochs})", next_due
    return False, f"waiting (elapsed={elapsed_s:.0f}s/{interval_seconds:.0f}s, epochs={epochs_since}/{interval_epochs})", next_due
