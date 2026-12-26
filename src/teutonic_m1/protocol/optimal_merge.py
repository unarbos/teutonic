r"""Shadow-mode optimal merge weights + pay-on-merged split (Mechanism 1).

LIVE payouts and LIVE merge acceptance stay on LOO+LCB + ``compute_bounded_merge_weights``.
This module only proposes an alternate weight vector and a pay split that attributes the
realized (or predicted) merge gain ``base_loss - merged_loss`` to each file.

Weight solve (from losses already measured each epoch)
------------------------------------------------------
At coalition scale ``α = 1/M`` the validator already measures:

* ``L_base`` — bare base
* ``L_solo_i`` — base + α · ΔW_i
* ``L_full`` — base + Σ_j α · ΔW_j
* ``L_loo_i`` — base + Σ_{j≠i} α · ΔW_j

Unique marginal at the equal-weight point::

    m_i = L_loo_i - L_full

Positive ``m_i`` means removing file ``i`` hurts loss (``i`` is uniquely useful).
Clones / saturated substitutes have ``m_i ≈ 0``. Harmful files have ``m_i < 0``.

A first-order model around the equal-weight point::

    L(w) ≈ L_full + Σ_i (-m_i / α) · (w_i - α)

Minimizing ``L(w)`` under ``w ≥ 0`` and ``Σ w_i = strength`` puts mass on files with
positive ``m_i``, proportional to ``m_i`` (closed form; no GPU). Solo-failing or
harmful files get weight 0. Relative weights sum to 1; ``strength`` scales them.

Pay-on-merged split
-------------------
Given merge weights ``w`` and a realized (or predicted) gain ``G = L_base - L_merged``::

    contrib_i = max(0, m_i / α) · w_i     # how much each weight moved loss
    pay_i = G · contrib_i / Σ contrib      # payouts sum to G; w_i=0 → pay_i=0

Exact clones that both carry positive unique mass share; absorbed / redundant files
with ``w_i ≈ 0`` get ``~0``.

Held-out strength line search
-----------------------------
``line_search_merge_strength`` evaluates a few scaled copies of the relative weights
via a caller-supplied loss oracle (2–3 merged-model passes). Designed to run AFTER
epoch publish on a shadow path — it does not belong on the critical cadence path.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence


SHADOW_OPTIMAL_MERGE_ENV = "TEUTONIC_SHADOW_OPTIMAL_MERGE"
# Default ON: log / publish shadow artifacts; never changes live pay or merge acceptance.
_SHADOW_DEFAULT = "1"


def shadow_optimal_merge_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when shadow optimal-merge logging should run.

    Reads ``TEUTONIC_SHADOW_OPTIMAL_MERGE``. Accepted truthy: 1/true/yes/on.
    Falsy: 0/false/no/off. Missing → default ON (log-only shadow path).
    """
    src = os.environ if env is None else env
    raw = str(src.get(SHADOW_OPTIMAL_MERGE_ENV, _SHADOW_DEFAULT)).strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return True


@dataclass(frozen=True)
class OptimalMergeMinerResult:
    uid: int
    solo_loss: float
    loo_loss: float
    unique_marginal: float
    solo_passed: bool
    merge_weight: float
    relative_weight: float
    loss_contribution: float
    pay_share: float
    pay_amount: float


@dataclass(frozen=True)
class OptimalMergeResult:
    """Shadow optimal-merge proposal for one epoch (never applied live by this module)."""

    uids: list[int]
    base_loss: float
    coalition_loss: float
    eval_scale: float
    strength: float
    predicted_merged_loss: float
    predicted_gain: float
    realized_merged_loss: Optional[float]
    realized_gain: Optional[float]
    merge_weights: dict[int, float]
    relative_weights: dict[int, float]
    pay_amounts: dict[int, float]
    pay_shares: dict[int, float]
    results: dict[int, OptimalMergeMinerResult] = field(default_factory=dict)
    note: str = "shadow_only"

    def to_public_dict(self) -> dict[str, Any]:
        """JSON-serializable side-by-side artifact for live_scores / eval_results."""
        return {
            "schema_version": 1,
            "mode": "shadow_optimal_merge",
            "note": self.note,
            "live_unchanged": True,
            "eval_scale": float(self.eval_scale),
            "strength": float(self.strength),
            "base_loss": float(self.base_loss),
            "coalition_loss": float(self.coalition_loss),
            "predicted_merged_loss": float(self.predicted_merged_loss),
            "predicted_gain": float(self.predicted_gain),
            "realized_merged_loss": (
                None if self.realized_merged_loss is None else float(self.realized_merged_loss)
            ),
            "realized_gain": None if self.realized_gain is None else float(self.realized_gain),
            "merge_weights": {str(u): float(w) for u, w in sorted(self.merge_weights.items())},
            "relative_weights": {str(u): float(w) for u, w in sorted(self.relative_weights.items())},
            "pay_amounts": {str(u): float(a) for u, a in sorted(self.pay_amounts.items())},
            "pay_shares": {str(u): float(s) for u, s in sorted(self.pay_shares.items())},
            "miners": [
                {
                    "uid": int(r.uid),
                    "solo_loss": float(r.solo_loss),
                    "loo_loss": float(r.loo_loss),
                    "unique_marginal": float(r.unique_marginal),
                    "solo_passed": bool(r.solo_passed),
                    "merge_weight": float(r.merge_weight),
                    "relative_weight": float(r.relative_weight),
                    "loss_contribution": float(r.loss_contribution),
                    "pay_share": float(r.pay_share),
                    "pay_amount": float(r.pay_amount),
                }
                for u, r in sorted(self.results.items())
            ],
        }


def _mean(xs: Sequence[float]) -> float:
    vals = [float(x) for x in xs]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def _finite(x: float) -> bool:
    return bool(math.isfinite(float(x)))


def predict_merged_loss(
    coalition_loss: float,
    unique_marginals: Mapping[int, float],
    merge_weights: Mapping[int, float],
    eval_scale: float,
) -> float:
    """First-order prediction of loss at ``merge_weights`` from equal-weight LOO marginals.

    ``L(w) ≈ L_full + Σ_i (-m_i / α) · (w_i - α)``
            ``= L_full + Σ_i m_i - Σ_i (m_i / α) · w_i``
    (sum over uids present in ``unique_marginals``; missing weights treated as 0).
    """
    alpha = float(eval_scale)
    if alpha <= 0.0:
        raise ValueError(f"eval_scale must be > 0, got {eval_scale}")
    total_m = 0.0
    weighted = 0.0
    for uid, m in unique_marginals.items():
        mv = float(m)
        total_m += mv
        weighted += (mv / alpha) * float(merge_weights.get(int(uid), 0.0))
    return float(coalition_loss) + total_m - weighted


def fit_nonnegative_merge_weights(
    unique_marginals: Mapping[int, float],
    *,
    solo_passed: Optional[Mapping[int, bool]] = None,
    strength: float = 1.0,
    marginal_floor: float = 0.0,
) -> tuple[dict[int, float], dict[int, float]]:
    """Fit non-negative merge weights proportional to unique LOO marginals.

    Returns ``(merge_weights, relative_weights)`` where ``relative`` sums to 1 when any
    file is eligible, else both maps are all zeros. Harmful (``m ≤ marginal_floor``) and
    solo-failed files get 0. ``merge_weight_i = strength * relative_i``.
    """
    if float(strength) < 0.0:
        raise ValueError(f"strength must be >= 0, got {strength}")
    scores: dict[int, float] = {}
    for uid, m in unique_marginals.items():
        u = int(uid)
        if solo_passed is not None and not bool(solo_passed.get(u, True)):
            scores[u] = 0.0
            continue
        mv = float(m)
        scores[u] = mv if (_finite(mv) and mv > float(marginal_floor)) else 0.0

    total = sum(scores.values())
    if total <= 0.0 or not _finite(total):
        zeros = {u: 0.0 for u in scores}
        return zeros, dict(zeros)

    relative = {u: scores[u] / total for u in scores}
    weights = {u: float(strength) * relative[u] for u in scores}
    return weights, relative


def split_merge_gain(
    gain: float,
    unique_marginals: Mapping[int, float],
    merge_weights: Mapping[int, float],
    eval_scale: float,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Split realized/predicted gain across files by how much each weight moved loss.

    ``contrib_i = max(0, m_i / α) · w_i``; ``pay_i = gain · contrib_i / Σ contrib``.
    Returns ``(pay_amounts, pay_shares, contributions)``. Payouts sum to ``max(gain, 0)``
    when any contribution is positive; non-positive gain yields all-zero pays.
    """
    alpha = float(eval_scale)
    if alpha <= 0.0:
        raise ValueError(f"eval_scale must be > 0, got {eval_scale}")

    uids = sorted({int(u) for u in unique_marginals} | {int(u) for u in merge_weights})
    contribs: dict[int, float] = {}
    for u in uids:
        m = float(unique_marginals.get(u, 0.0))
        w = float(merge_weights.get(u, 0.0))
        slope = (m / alpha) if (_finite(m) and m > 0.0) else 0.0
        c = slope * w if (_finite(w) and w > 0.0) else 0.0
        contribs[u] = c if _finite(c) and c > 0.0 else 0.0

    g = float(gain)
    if not _finite(g) or g <= 0.0:
        zeros = {u: 0.0 for u in uids}
        return zeros, dict(zeros), contribs

    total_c = sum(contribs.values())
    if total_c <= 0.0:
        zeros = {u: 0.0 for u in uids}
        return zeros, dict(zeros), contribs

    shares = {u: contribs[u] / total_c for u in uids}
    amounts = {u: g * shares[u] for u in uids}
    return amounts, shares, contribs


def score_optimal_merge(
    *,
    base_loss: float,
    coalition_loss: float,
    solo_losses: Mapping[int, float],
    loo_losses: Mapping[int, float],
    eval_scale: float,
    strength: float = 1.0,
    solo_passed: Optional[Mapping[int, bool]] = None,
    realized_merged_loss: Optional[float] = None,
    marginal_floor: float = 0.0,
) -> OptimalMergeResult:
    """Fit shadow merge weights + pay-on-merged split from epoch loss measurements.

    ``eval_scale`` is the per-file weight used in coalition/LOO/solo eval (``1/M``).
    ``strength`` is the L1 mass of the proposed merge (``Σ w_i``); relative weights
    always sum to 1 among eligible files.
    """
    alpha = float(eval_scale)
    if alpha <= 0.0:
        raise ValueError(f"eval_scale must be > 0, got {eval_scale}")
    if float(strength) < 0.0:
        raise ValueError(f"strength must be >= 0, got {strength}")

    uids = sorted({int(u) for u in solo_losses} | {int(u) for u in loo_losses})
    base = float(base_loss)
    coal = float(coalition_loss)

    passed: dict[int, bool] = {}
    marginals: dict[int, float] = {}
    solo_map: dict[int, float] = {}
    loo_map: dict[int, float] = {}
    for u in uids:
        solo = float(solo_losses.get(u, float("nan")))
        loo = float(loo_losses.get(u, float("nan")))
        solo_map[u] = solo
        loo_map[u] = loo
        if solo_passed is not None and u in solo_passed:
            ok = bool(solo_passed[u])
        else:
            ok = bool(_finite(base) and _finite(solo) and solo < base)
        passed[u] = ok
        if _finite(loo) and _finite(coal):
            marginals[u] = loo - coal
        else:
            marginals[u] = 0.0

    weights, relative = fit_nonnegative_merge_weights(
        marginals,
        solo_passed=passed,
        strength=float(strength),
        marginal_floor=float(marginal_floor),
    )

    pred = predict_merged_loss(coal, marginals, weights, alpha)
    pred_gain = (base - pred) if (_finite(base) and _finite(pred)) else 0.0

    realized = None if realized_merged_loss is None else float(realized_merged_loss)
    if realized is not None and _finite(base) and _finite(realized):
        gain_for_pay = base - realized
        realized_gain: Optional[float] = gain_for_pay
    else:
        gain_for_pay = pred_gain
        realized_gain = None

    pay_amounts, pay_shares, contribs = split_merge_gain(
        gain_for_pay, marginals, weights, alpha
    )

    results = {
        u: OptimalMergeMinerResult(
            uid=u,
            solo_loss=solo_map[u],
            loo_loss=loo_map[u],
            unique_marginal=float(marginals[u]),
            solo_passed=bool(passed[u]),
            merge_weight=float(weights.get(u, 0.0)),
            relative_weight=float(relative.get(u, 0.0)),
            loss_contribution=float(contribs.get(u, 0.0)),
            pay_share=float(pay_shares.get(u, 0.0)),
            pay_amount=float(pay_amounts.get(u, 0.0)),
        )
        for u in uids
    }
    return OptimalMergeResult(
        uids=uids,
        base_loss=base,
        coalition_loss=coal,
        eval_scale=alpha,
        strength=float(strength),
        predicted_merged_loss=float(pred) if _finite(pred) else float("nan"),
        predicted_gain=float(pred_gain) if _finite(pred_gain) else 0.0,
        realized_merged_loss=realized,
        realized_gain=realized_gain,
        merge_weights=weights,
        relative_weights=relative,
        pay_amounts=pay_amounts,
        pay_shares=pay_shares,
        results=results,
        note=(
            "shadow_only; live pay/merge still use LOO-LCB + compute_bounded_merge_weights"
        ),
    )


def score_optimal_merge_from_doc_losses(
    *,
    base_doc_losses: Sequence[float],
    coalition_doc_losses: Sequence[float],
    solo_doc_losses_by_uid: Mapping[int, Sequence[float]],
    loo_doc_losses_by_uid: Mapping[int, Sequence[float]],
    eval_scale: float,
    strength: float = 1.0,
    solo_passed: Optional[Mapping[int, bool]] = None,
    realized_merged_loss: Optional[float] = None,
    marginal_floor: float = 0.0,
) -> OptimalMergeResult:
    """Mean-aggregate per-doc losses, then call ``score_optimal_merge``."""
    solo_means = {int(u): _mean(xs) for u, xs in solo_doc_losses_by_uid.items()}
    loo_means = {int(u): _mean(xs) for u, xs in loo_doc_losses_by_uid.items()}
    return score_optimal_merge(
        base_loss=_mean(base_doc_losses),
        coalition_loss=_mean(coalition_doc_losses),
        solo_losses=solo_means,
        loo_losses=loo_means,
        eval_scale=eval_scale,
        strength=strength,
        solo_passed=solo_passed,
        realized_merged_loss=realized_merged_loss,
        marginal_floor=marginal_floor,
    )


@dataclass(frozen=True)
class StrengthSearchPoint:
    strength: float
    merged_loss: float
    gain: float


@dataclass(frozen=True)
class StrengthSearchResult:
    relative_weights: dict[int, float]
    points: list[StrengthSearchPoint]
    best_strength: float
    best_merged_loss: float
    best_gain: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "mode": "shadow_strength_line_search",
            "relative_weights": {
                str(u): float(w) for u, w in sorted(self.relative_weights.items())
            },
            "points": [
                {
                    "strength": float(p.strength),
                    "merged_loss": float(p.merged_loss),
                    "gain": float(p.gain),
                }
                for p in self.points
            ],
            "best_strength": float(self.best_strength),
            "best_merged_loss": float(self.best_merged_loss),
            "best_gain": float(self.best_gain),
        }


def line_search_merge_strength(
    relative_weights: Mapping[int, float],
    loss_fn: Callable[[Mapping[int, float]], float],
    *,
    base_loss: float,
    strengths: Sequence[float] = (0.5, 1.0, 1.5),
) -> StrengthSearchResult:
    """Evaluate 2–3 scaled merges on held-out docs via ``loss_fn(weights) -> mean_nll``.

    ``relative_weights`` should sum to ~1 among positive entries. Each trial uses
    ``w_i = strength * relative_i``. Intended for post-publish / async shadow eval —
    call after epoch publish so it does not lengthen the critical path.

    Example validator hook after publish::

        rel = shadow_result.relative_weights
        search = line_search_merge_strength(
            rel,
            lambda w: pool.loss_coalition(heldout_seqs, [(path_by_uid[u], w[u]) for u in w if w[u] > 0]).mean_nll,
            base_loss=standalone_base_loss,
            strengths=(0.5, 1.0, 1.5),
        )
    """
    rel = {int(u): float(v) for u, v in relative_weights.items()}
    base = float(base_loss)
    points: list[StrengthSearchPoint] = []
    for s in strengths:
        sf = float(s)
        if sf < 0.0 or not _finite(sf):
            raise ValueError(f"strengths must be finite and >= 0, got {s}")
        trial = {u: sf * rel.get(u, 0.0) for u in rel}
        loss = float(loss_fn(trial))
        gain = (base - loss) if (_finite(base) and _finite(loss)) else float("nan")
        points.append(StrengthSearchPoint(strength=sf, merged_loss=loss, gain=gain))

    finite = [p for p in points if _finite(p.merged_loss)]
    if not finite:
        best = points[0] if points else StrengthSearchPoint(1.0, float("nan"), float("nan"))
    else:
        best = min(finite, key=lambda p: p.merged_loss)
    return StrengthSearchResult(
        relative_weights=rel,
        points=points,
        best_strength=float(best.strength),
        best_merged_loss=float(best.merged_loss),
        best_gain=float(best.gain) if _finite(best.gain) else 0.0,
    )


def compare_live_vs_shadow(
    *,
    live_merge_weights: Mapping[int, float],
    live_pay_weights: Mapping[int, float],
    shadow: OptimalMergeResult,
) -> dict[str, Any]:
    """Side-by-side summary of live LOO-LCB weights vs shadow optimal proposal."""
    uids = sorted(
        {int(u) for u in live_merge_weights}
        | {int(u) for u in live_pay_weights}
        | set(shadow.uids)
    )
    rows = []
    for u in uids:
        rows.append(
            {
                "uid": u,
                "live_pay_weight": float(live_pay_weights.get(u, 0.0)),
                "live_merge_weight": float(live_merge_weights.get(u, 0.0)),
                "shadow_merge_weight": float(shadow.merge_weights.get(u, 0.0)),
                "shadow_pay_amount": float(shadow.pay_amounts.get(u, 0.0)),
                "shadow_pay_share": float(shadow.pay_shares.get(u, 0.0)),
                "shadow_unique_marginal": float(
                    shadow.results[u].unique_marginal if u in shadow.results else 0.0
                ),
            }
        )
    return {
        "schema_version": 2,
        "live_rule": "loo_lcb_pay + compute_bounded_merge_weights + post_merge_gate",
        "shadow_rule": "nonneg_unique_marginal_weights + pay_on_merged_gain",
        "shadow": shadow.to_public_dict(),
        "miners": rows,
    }
