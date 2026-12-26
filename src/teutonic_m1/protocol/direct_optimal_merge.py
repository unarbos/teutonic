r"""Live direct Optimal-Weight Merge scoring: min_{alpha >= 0} L(W + sum_i alpha_i * dW_i).

Replaces uniform-coalition LOO + symmetric opposing-pair cancellation screening in
SN3 Mechanism 1 with a three-stage, cheat-proof pipeline:

1. Stage 1 — Standalone loss gate: Every submitted adapter is evaluated standalone
   against bare base on round-0 docs. Only adapters with solo_loss < base_loss enter
   Stage 2; negated / harmful adapters are rejected immediately.
2. Stage 2 — Direct non-negative merge weight optimization: Optimizes
   alpha_i >= 0 directly against unweighted per-sequence NLL on the exact same
   round-0 docs using a parallel warm-start wave + coordinate-descent parallel line
   search across all eval GPUs, always guaranteeing L(alpha*) <= L(0) = base_loss.
3. Stage 3 — Cheat-proof per-miner scoring at alpha*: For each active miner
   i in S = {j : alpha_j* > 0}, evaluates the leave-one-out marginal loss improvement
   at alpha* in parallel on the same docs:

       marginal_gain_i = max(0.0, L(W + sum_{j != i} alpha_j* dW_j) - L(W + sum_j alpha_j* dW_j))

   Inactive miners (alpha_i* == 0) receive marginal_gain_i = 0.0 without extra GPU
   passes. When |S| == 1, dropping the sole active miner yields bare base (already
   measured in Stage 1), so marginal_gain = max(0.0, base_loss - optimal_loss).
"""

from __future__ import annotations

import datetime as _dt
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from teutonic_m1.protocol.loo_lcb import paired_doc_lcb
from teutonic_m1.storage.state_db import coalition_key_for

SCORING_MODE_DIRECT_OPTIMAL_MERGE = "direct_optimal_merge"
DEFAULT_MAX_ALPHA = 2.0
DEFAULT_MAX_SWEEPS = 2
DEFAULT_MIN_IMPROVEMENT = 1e-7
_ZERO_TOL = 1e-9


@dataclass(frozen=True)
class DirectOptimalMinerResult:
    uid: int
    n_docs: int
    optimal_weight: float
    optimal_mean_loss: float
    loo_mean_loss: float
    marginal_gain: float
    raw_delta: float
    se: float
    t_stat: float
    paired_lcb: float
    reward_weight: float = 0.0

    @property
    def mean_delta(self) -> float:
        return self.raw_delta

    @property
    def lcb(self) -> float:
        # Live score fed to state_db / record.json / set_weights is marginal_gain.
        return self.marginal_gain

    @property
    def coalition_mean_loss(self) -> float:
        return self.optimal_mean_loss


@dataclass(frozen=True)
class DirectOptimalEpochResult:
    coalition_uids: list[int]
    active_uids: list[int]
    base_mean_loss: float
    optimal_mean_loss: float
    optimal_weights: dict[int, float]
    z: float
    gain_scale: float
    burn_weight: float
    sweeps_completed: int = 0
    eval_passes: int = 0
    converged: bool = True
    scoring_mode: str = SCORING_MODE_DIRECT_OPTIMAL_MERGE
    results: dict[int, DirectOptimalMinerResult] = field(default_factory=dict)
    optimization_trace: Optional[dict[str, Any]] = None

    @property
    def coalition_mean_loss(self) -> float:
        return self.optimal_mean_loss

    @property
    def lcb_scores(self) -> dict[int, float]:
        return {uid: r.marginal_gain for uid, r in self.results.items()}

    @property
    def reward_weights(self) -> dict[int, float]:
        return {uid: r.reward_weight for uid, r in self.results.items()}

    @property
    def merge_weights(self) -> dict[int, float]:
        return {
            int(uid): float(w)
            for uid, w in self.optimal_weights.items()
            if float(w) > _ZERO_TOL
        }


@dataclass(frozen=True)
class OptimalMergeOptimizationResult:
    weights: dict[int, float]
    optimal_loss: float
    optimal_per_seq: list[float]
    base_loss: float
    sweeps_completed: int
    eval_passes: int
    converged: bool
    budget_exhausted: bool
    trace: Optional[dict[str, Any]] = None


def _finite_or_none(v: float) -> Optional[float]:
    return float(v) if math.isfinite(v) else None


def unweighted_seq_mean(res: Any, n_seqs: int) -> tuple[float, list[float]]:
    """Return (unweighted arithmetic mean of per_seq_nll, per_seq_nll list)."""
    per_seq = getattr(res, "per_seq_nll", None)
    if per_seq:
        vals = [float(x) for x in per_seq]
        return sum(vals) / len(vals), vals
    mean = float(res.mean_nll)
    return mean, [mean] * max(1, int(n_seqs))


def build_coordinate_grid(
    current_alpha: float,
    max_alpha: float = DEFAULT_MAX_ALPHA,
    n_points: int = 8,
) -> list[float]:
    """Build a deterministic non-negative 1D line-search grid for coordinate alpha_i.

    Excludes current_alpha (already evaluated) and always includes 0.0 when
    current_alpha > 0 so redundant or harmful adapters can be dropped cleanly.
    """
    cap = max(0.0, float(max_alpha))
    cur = max(0.0, float(current_alpha))
    limit = max(1, int(n_points))
    if cap <= _ZERO_TOL:
        return [0.0] if cur > _ZERO_TOL else []

    if cur <= _ZERO_TOL:
        raw = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
        if cap > 1.5:
            raw.append(cap)
    else:
        raw = [
            0.0,
            0.25 * cur,
            0.5 * cur,
            0.75 * cur,
            1.25 * cur,
            1.5 * cur,
            2.0 * cur,
            min(cap, cur + 0.25),
        ]

    seen: set[float] = set()
    pts: list[float] = []
    for val in raw:
        clipped = round(min(cap, max(0.0, float(val))), 8)
        if abs(clipped - cur) <= _ZERO_TOL:
            continue
        if clipped not in seen:
            seen.add(clipped)
            pts.append(clipped)
    pts.sort()
    if len(pts) > limit:
        if cur > _ZERO_TOL and pts and pts[0] == 0.0:
            rest = pts[1:]
            pts = [0.0] + rest[: limit - 1]
        else:
            pts = pts[:limit]
    return pts


def _weighted_from_alpha(
    alpha: dict[int, float],
    path_by_uid: dict[int, Any],
) -> list[tuple[Any, float]]:
    return [
        (path_by_uid[uid], float(alpha[uid]))
        for uid in sorted(alpha)
        if float(alpha[uid]) > _ZERO_TOL
    ]


def _alpha_signature(alpha: dict[int, float]) -> tuple[tuple[int, float], ...]:
    return tuple(
        (int(u), round(float(alpha[u]), 8))
        for u in sorted(alpha)
        if float(alpha[u]) > _ZERO_TOL
    )


def _eval_wave_parallel(
    pool: Any,
    eval_seqs: list[list[int]],
    candidates: Sequence[tuple[Any, str, list[tuple[Any, float]]]],
    *,
    progress: Any = None,
    on_progress: Optional[Callable[[], Any]] = None,
) -> dict[Any, tuple[float, list[float]]]:
    """Evaluate candidate weight vectors in parallel across pool workers.

    Relies on pool.loss_coalition finally: reset_to_base() so workers are never
    left with dirty weights even if a pass raises. If any candidate fails,
    in-flight futures settle before the first error is re-raised.
    """
    if not candidates:
        return {}
    n_seqs = len(eval_seqs)

    def _one(cand: tuple[Any, str, list[tuple[Any, float]]]) -> tuple[Any, float, list[float]]:
        cid, label, weighted = cand
        if progress is not None:
            progress.job_started(label)
        res = pool.loss_coalition(eval_seqs, weighted)
        mean_loss, per_seq = unweighted_seq_mean(res, n_seqs)
        return cid, mean_loss, per_seq

    out: dict[Any, tuple[float, list[float]]] = {}
    errors: list[BaseException] = []
    n_threads = max(1, min(len(pool), len(candidates)))
    with ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="opt-merge") as ex:
        futs = {ex.submit(_one, cand): cand for cand in candidates}
        for fut in as_completed(futs):
            cand = futs[fut]
            try:
                cid, mean_loss, per_seq = fut.result()
                out[cid] = (mean_loss, per_seq)
                if progress is not None:
                    progress.job_finished(cand[1])
                if on_progress is not None:
                    try:
                        on_progress()
                    except Exception:  # noqa: BLE001
                        pass
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
    if errors:
        raise errors[0]
    return out


def optimize_merge_weights_direct(
    *,
    pool: Any,
    valid_refs: Sequence[Any],
    eval_seqs: list[list[int]],
    base_per_seq: Sequence[float],
    standalone: Optional[dict[str, Any]] = None,
    max_alpha: float = DEFAULT_MAX_ALPHA,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    eval_budget_seconds: float = 1620.0,
    t_start: Optional[float] = None,
    clock: Callable[[], float] = time.monotonic,
    progress: Any = None,
    on_progress: Optional[Callable[[], Any]] = None,
    on_provisional_ready: Optional[Callable[[dict[int, float], float], Any]] = None,
) -> OptimalMergeOptimizationResult:
    """Directly minimize L(W + sum_i alpha_i * dW_i) over alpha_i in [0, max_alpha].

    Every comparison is evaluated on the exact same eval_seqs using unweighted
    per-sequence NLL mean. Guarantees optimal_loss <= base_loss and alpha_i >= 0.
    """
    base_list = [float(x) for x in base_per_seq]
    base_loss = (sum(base_list) / len(base_list)) if base_list else float("nan")
    cap = max(0.0, float(max_alpha))
    t0 = float(clock()) if t_start is None else float(t_start)

    if not valid_refs or not eval_seqs or not math.isfinite(base_loss) or cap <= _ZERO_TOL:
        empty_weights = {int(r.uid): 0.0 for r in valid_refs}
        return OptimalMergeOptimizationResult(
            weights=empty_weights,
            optimal_loss=base_loss,
            optimal_per_seq=base_list,
            base_loss=base_loss,
            sweeps_completed=0,
            eval_passes=0,
            converged=True,
            budget_exhausted=False,
            trace={
                "schema_version": 1,
                "base_loss": _finite_or_none(base_loss),
                "max_alpha": float(cap),
                "min_improvement": float(min_improvement),
                "ordered_uids": [],
                "warm_start": None,
                "sweeps": [],
                "sweeps_completed": 0,
                "eval_passes": 0,
                "converged": True,
                "budget_exhausted": False,
                "final_loss": _finite_or_none(base_loss),
                "final_weights": {str(int(u)): 0.0 for u in sorted(empty_weights)},
            },
        )

    path_by_uid = {int(r.uid): r.path for r in valid_refs}
    solo_miners = (standalone or {}).get("miners") or {}

    def _solo_gain(uid: int) -> float:
        row = solo_miners.get(str(int(uid))) or solo_miners.get(int(uid)) or {}
        d = row.get("solo_delta")
        try:
            v = float(d)
            return v if math.isfinite(v) else 0.0
        except (TypeError, ValueError):
            return 0.0

    ordered_uids = sorted(path_by_uid.keys(), key=lambda u: (-_solo_gain(u), u))
    m = len(ordered_uids)
    alpha: dict[int, float] = {u: 0.0 for u in ordered_uids}
    best_loss = base_loss
    best_per_seq = list(base_list)
    eval_passes = 0

    if m == 1:
        u0 = ordered_uids[0]
        grid = [
            round(min(cap, v), 8)
            for v in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
            if v <= cap + _ZERO_TOL
        ]
        seen_v: set[float] = set()
        uniq_grid = []
        for v in grid:
            if v > _ZERO_TOL and v not in seen_v:
                seen_v.add(v)
                uniq_grid.append(v)
        cands = [(v, f"opt:uid={u0}@{v:g}", [(path_by_uid[u0], v)]) for v in uniq_grid]
        loss_before = best_loss
        res = _eval_wave_parallel(pool, eval_seqs, cands, progress=progress, on_progress=on_progress)
        eval_passes += len(cands)
        updated_m1 = False
        for v in sorted(res.keys()):
            loss_v, per_seq_v = res[v]
            if math.isfinite(loss_v) and loss_v < best_loss - min_improvement:
                best_loss = loss_v
                best_per_seq = per_seq_v
                alpha[u0] = float(v)
                updated_m1 = True
        if (
            on_provisional_ready is not None
            and any(float(w) > _ZERO_TOL for w in alpha.values())
            and math.isfinite(best_loss)
            and best_loss < base_loss
        ):
            try:
                on_provisional_ready(
                    {int(u): float(w) for u, w in alpha.items() if float(w) > _ZERO_TOL},
                    float(best_loss),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[validator] WARNING: on_provisional_ready callback failed: {exc}", flush=True)
        m1_trace = {
            "schema_version": 1,
            "base_loss": _finite_or_none(base_loss),
            "max_alpha": float(cap),
            "min_improvement": float(min_improvement),
            "ordered_uids": [int(u0)],
            "warm_start": None,
            "sweeps": [
                {
                    "sweep": 0,
                    "budget_exhausted": False,
                    "steps": [
                        {
                            "uid": int(u0),
                            "alpha_before": 0.0,
                            "loss_before": _finite_or_none(loss_before),
                            "alpha_after": float(alpha[u0]),
                            "loss_after": _finite_or_none(best_loss),
                            "updated": bool(updated_m1),
                            "candidates": [
                                {"alpha": float(v), "loss": _finite_or_none(res[v][0])}
                                for v in sorted(res.keys())
                            ],
                        }
                    ],
                }
            ],
            "sweeps_completed": 1,
            "eval_passes": int(eval_passes),
            "converged": True,
            "budget_exhausted": False,
            "final_loss": _finite_or_none(best_loss),
            "final_weights": {str(int(u0)): float(alpha[u0])},
        }
        return OptimalMergeOptimizationResult(
            weights=alpha,
            optimal_loss=best_loss,
            optimal_per_seq=best_per_seq,
            base_loss=base_loss,
            sweeps_completed=1,
            eval_passes=eval_passes,
            converged=True,
            budget_exhausted=False,
            trace=m1_trace,
        )

    warm_proposals: list[tuple[str, dict[int, float]]] = []
    unif_w = min(cap, 1.0 / m)
    warm_proposals.append(("uniform", {u: unif_w for u in ordered_uids}))
    pos_gains = {u: max(0.0, _solo_gain(u)) for u in ordered_uids}
    sum_gains = sum(pos_gains.values())
    if sum_gains > 0.0:
        for strength in (0.5, 1.0, 1.5, 2.0):
            prop = {u: min(cap, strength * (pos_gains[u] / sum_gains)) for u in ordered_uids}
            warm_proposals.append((f"prop@{strength:g}", prop))
    top_u = ordered_uids[0]
    for s in (0.5, 1.0):
        if s <= cap + _ZERO_TOL:
            single = {u: (min(cap, s) if u == top_u else 0.0) for u in ordered_uids}
            warm_proposals.append((f"top@{s:g}", single))

    warm_cands: list[tuple[int, str, list[tuple[Any, float]]]] = []
    warm_alphas: dict[int, dict[int, float]] = {}
    warm_names: dict[int, str] = {}
    seen_sigs: set[tuple[tuple[int, float], ...]] = {()}
    for name, wdict in warm_proposals:
        sig = _alpha_signature(wdict)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        idx = len(warm_cands)
        warm_alphas[idx] = wdict
        warm_names[idx] = name
        warm_cands.append((idx, f"opt:warm:{name}", _weighted_from_alpha(wdict, path_by_uid)))
        if len(warm_cands) >= max(1, min(8, max(len(pool), 7))):
            break

    t_wave = float(clock())
    warm_res = _eval_wave_parallel(pool, eval_seqs, warm_cands, progress=progress, on_progress=on_progress)
    last_wave_s = max(0.0, float(clock()) - t_wave)
    eval_passes += len(warm_cands)
    warm_selected: Optional[str] = None
    for idx in sorted(warm_res.keys()):
        loss_c, per_seq_c = warm_res[idx]
        if math.isfinite(loss_c) and loss_c < best_loss - min_improvement:
            best_loss = loss_c
            best_per_seq = per_seq_c
            alpha = dict(warm_alphas[idx])
            warm_selected = warm_names[idx]
    warm_start_trace = {
        "selected": warm_selected,
        "best_loss": _finite_or_none(best_loss),
        "candidates": [
            {
                "name": warm_names[idx],
                "loss": _finite_or_none(warm_res[idx][0]),
                "weights": {str(int(u)): float(w) for u, w in sorted(warm_alphas[idx].items())},
            }
            for idx in sorted(warm_res.keys())
        ],
    }

    if (
        on_provisional_ready is not None
        and any(float(w) > _ZERO_TOL for w in alpha.values())
        and math.isfinite(best_loss)
        and best_loss < base_loss
    ):
        try:
            on_provisional_ready(
                {int(u): float(w) for u, w in alpha.items() if float(w) > _ZERO_TOL},
                float(best_loss),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[validator] WARNING: on_provisional_ready callback failed: {exc}", flush=True)

    sweeps_completed = 0
    converged = False
    budget_exhausted = False
    budget_s = float(eval_budget_seconds)
    n_grid = min(8, max(len(pool), 6))
    sweeps_trace: list[dict[str, Any]] = []

    for sweep in range(max(0, int(max_sweeps))):
        improved = False
        sweep_steps: list[dict[str, Any]] = []
        for uid in ordered_uids:
            if budget_s > 0.0:
                elapsed_s = max(0.0, float(clock()) - t0)
                remaining_s = max(0.0, budget_s - elapsed_s)
                reserve_s = max(90.0, last_wave_s * 2.5)
                if remaining_s < reserve_s:
                    budget_exhausted = True
                    break

            grid = build_coordinate_grid(alpha[uid], max_alpha=cap, n_points=n_grid)
            if not grid:
                continue
            wave_cands: list[tuple[float, str, list[tuple[Any, float]]]] = []
            for v in grid:
                trial = dict(alpha)
                trial[uid] = v
                wave_cands.append(
                    (v, f"opt:s{sweep}:uid={uid}@{v:g}", _weighted_from_alpha(trial, path_by_uid))
                )
            t_wave = float(clock())
            wave_res = _eval_wave_parallel(
                pool, eval_seqs, wave_cands, progress=progress, on_progress=on_progress
            )
            last_wave_s = max(0.0, float(clock()) - t_wave)
            eval_passes += len(wave_cands)

            alpha_before = float(alpha[uid])
            loss_before = best_loss
            best_v: Optional[float] = None
            best_v_loss = best_loss
            best_v_per_seq = best_per_seq
            for v in sorted(wave_res.keys()):
                loss_v, per_seq_v = wave_res[v]
                if math.isfinite(loss_v) and loss_v < best_v_loss - min_improvement:
                    best_v = float(v)
                    best_v_loss = loss_v
                    best_v_per_seq = per_seq_v

            if best_v is not None:
                alpha[uid] = best_v if best_v > _ZERO_TOL else 0.0
                best_loss = best_v_loss
                best_per_seq = best_v_per_seq
                improved = True

            sweep_steps.append(
                {
                    "uid": int(uid),
                    "alpha_before": alpha_before,
                    "loss_before": _finite_or_none(loss_before),
                    "alpha_after": float(alpha[uid]),
                    "loss_after": _finite_or_none(best_loss),
                    "updated": best_v is not None,
                    "candidates": [
                        {"alpha": float(v), "loss": _finite_or_none(wave_res[v][0])}
                        for v in sorted(wave_res.keys())
                    ],
                }
            )

        sweeps_trace.append(
            {
                "sweep": int(sweep),
                "budget_exhausted": bool(budget_exhausted),
                "steps": sweep_steps,
            }
        )
        sweeps_completed += 1
        if budget_exhausted:
            break
        if not improved:
            converged = True
            break

    clean_alpha = {u: (float(w) if float(w) > _ZERO_TOL else 0.0) for u, w in alpha.items()}
    trace = {
        "schema_version": 1,
        "base_loss": _finite_or_none(base_loss),
        "max_alpha": float(cap),
        "min_improvement": float(min_improvement),
        "ordered_uids": [int(u) for u in ordered_uids],
        "warm_start": warm_start_trace,
        "sweeps": sweeps_trace,
        "sweeps_completed": int(sweeps_completed),
        "eval_passes": int(eval_passes),
        "converged": bool(converged),
        "budget_exhausted": bool(budget_exhausted),
        "final_loss": _finite_or_none(best_loss),
        "final_weights": {str(int(u)): float(w) for u, w in sorted(clean_alpha.items())},
    }
    return OptimalMergeOptimizationResult(
        weights=clean_alpha,
        optimal_loss=best_loss,
        optimal_per_seq=best_per_seq,
        base_loss=base_loss,
        sweeps_completed=sweeps_completed,
        eval_passes=eval_passes,
        converged=converged,
        budget_exhausted=budget_exhausted,
        trace=trace,
    )


def score_direct_optimal_merge(
    coalition_uids: Sequence[int],
    optimal_weights: dict[int, float],
    optimal_per_seq: Sequence[float],
    loo_per_seq_by_uid: dict[int, Sequence[float]],
    *,
    base_mean_loss: float,
    z: float = 2.0,
    gain_scale: float = 0.05,
    sweeps_completed: int = 0,
    eval_passes: int = 0,
    converged: bool = True,
    optimization_trace: Optional[dict[str, Any]] = None,
) -> DirectOptimalEpochResult:
    """Compute cheat-proof per-miner marginal gains and emission weights at alpha*."""
    if gain_scale <= 0.0:
        raise ValueError(f"gain_scale must be > 0, got {gain_scale}")
    if z < 0.0:
        raise ValueError(f"z must be >= 0, got {z}")

    uids = [int(u) for u in coalition_uids]
    opt_losses = [float(x) for x in optimal_per_seq]
    n_docs = len(opt_losses)
    opt_mean = (sum(opt_losses) / n_docs) if n_docs > 0 else float(base_mean_loss)
    clean_w = {
        u: (float(optimal_weights.get(u, 0.0)) if float(optimal_weights.get(u, 0.0)) > _ZERO_TOL else 0.0)
        for u in uids
    }
    active_uids = [u for u in uids if clean_w[u] > _ZERO_TOL]

    raw_stats: dict[int, tuple[float, float, float, float, float, float]] = {}
    for uid in uids:
        if clean_w[uid] <= _ZERO_TOL:
            raw_stats[uid] = (opt_mean, 0.0, 0.0, 0.0, 0.0, 0.0)
            continue
        if uid not in loo_per_seq_by_uid:
            raise KeyError(f"Missing LOO document losses for active uid={uid}")
        loo_losses = [float(x) for x in loo_per_seq_by_uid[uid]]
        loo_mean = (sum(loo_losses) / len(loo_losses)) if loo_losses else opt_mean
        mean_d, se, t_stat, paired_lcb = paired_doc_lcb(opt_losses, loo_losses, z=z)
        marginal_gain = max(0.0, loo_mean - opt_mean)
        raw_stats[uid] = (loo_mean, marginal_gain, mean_d, se, t_stat, paired_lcb)

    raw_fracs = {uid: raw_stats[uid][1] / gain_scale for uid in uids}
    total_frac = sum(raw_fracs.values())
    if total_frac <= 0.0:
        reward_weights = {uid: 0.0 for uid in uids}
        burn_weight = 1.0
    elif total_frac >= 1.0:
        reward_weights = {uid: raw_fracs[uid] / total_frac for uid in uids}
        burn_weight = 0.0
    else:
        reward_weights = dict(raw_fracs)
        burn_weight = 1.0 - total_frac

    results = {
        uid: DirectOptimalMinerResult(
            uid=uid,
            n_docs=n_docs,
            optimal_weight=clean_w[uid],
            optimal_mean_loss=opt_mean,
            loo_mean_loss=raw_stats[uid][0],
            marginal_gain=raw_stats[uid][1],
            raw_delta=raw_stats[uid][2],
            se=raw_stats[uid][3],
            t_stat=raw_stats[uid][4],
            paired_lcb=raw_stats[uid][5],
            reward_weight=reward_weights[uid],
        )
        for uid in uids
    }
    return DirectOptimalEpochResult(
        coalition_uids=uids,
        active_uids=active_uids,
        base_mean_loss=float(base_mean_loss),
        optimal_mean_loss=opt_mean,
        optimal_weights=clean_w,
        z=float(z),
        gain_scale=float(gain_scale),
        burn_weight=burn_weight,
        sweeps_completed=int(sweeps_completed),
        eval_passes=int(eval_passes),
        converged=bool(converged),
        results=results,
        optimization_trace=optimization_trace,
    )


def run_direct_optimal_merge_epoch(
    *,
    pool: Any,
    valid_refs: list[Any],
    sample_round_fn: Callable[[int], list[list[int]]],
    eval_budget_seconds: float,
    lcb_z: float,
    gain_scale: float,
    eval_seq_len: int,
    epoch: int,
    hotkeys_by_uid: Optional[dict[int, str]] = None,
    on_round_complete: Optional[Callable[[dict[str, Any], Any], Any]] = None,
    state_db: Any = None,
    max_attempts: int = 3,
    progress: Any = None,
    on_progress: Optional[Callable[[], Any]] = None,
    clock: Callable[[], float] = time.monotonic,
    max_alpha: float = DEFAULT_MAX_ALPHA,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    standalone_prefilter_fn: Optional[Callable[..., dict[str, Any]]] = None,
    eval_passes_parallel_fn: Optional[Callable[..., dict[Any, list[float]]]] = None,
    on_provisional_ready: Optional[Callable[[dict[int, float], float], Any]] = None,
) -> tuple[DirectOptimalEpochResult, dict[str, Any], list[float], dict[int, list[float]]]:
    """Run the full 3-stage Direct Optimal-Weight Merge scoring pipeline for one epoch.

    Mutates valid_refs in place to contain the solo-passing adapters. Does NOT invoke
    any symmetric opposing-pair or cancelling-pair screen.
    """
    from teutonic_m1 import cli as _cli

    prefilter = standalone_prefilter_fn or _cli.run_standalone_prefilter
    run_parallel = eval_passes_parallel_fn or _cli.run_eval_passes_parallel

    hk_map = hotkeys_by_uid or {}
    t_start = float(clock())
    round0_seqs = sample_round_fn(0) if valid_refs else []
    base_per_seq: list[float] = []
    standalone: dict[str, Any] = {}

    if valid_refs:
        standalone = prefilter(
            pool=pool,
            valid_refs=valid_refs,
            eval_seqs=round0_seqs,
            epoch=epoch,
            state_db=state_db,
            max_attempts=max_attempts,
            progress=progress,
            on_progress=on_progress,
            eval_seq_len=eval_seq_len,
            out_base_losses=base_per_seq,
        )

    base_loss = (
        float(standalone["base_loss"])
        if standalone and standalone.get("base_loss") is not None
        else ((sum(base_per_seq) / len(base_per_seq)) if base_per_seq else 0.0)
    )
    if not base_per_seq and round0_seqs and standalone.get("base_loss") is not None:
        base_per_seq = [float(standalone["base_loss"])] * len(round0_seqs)

    uids = [int(r.uid) for r in valid_refs]
    n_solo_passed = len(valid_refs)

    if n_solo_passed == 0:
        elapsed_s = max(0.0, float(clock()) - t_start)
        epoch_res = DirectOptimalEpochResult(
            coalition_uids=[],
            active_uids=[],
            base_mean_loss=base_loss,
            optimal_mean_loss=base_loss,
            optimal_weights={},
            z=float(lcb_z),
            gain_scale=float(gain_scale),
            burn_weight=1.0,
            sweeps_completed=0,
            eval_passes=0,
            converged=True,
            results={},
        )
        live_scores = _build_live_scores_payload(
            epoch=epoch,
            epoch_res=epoch_res,
            standalone=standalone,
            hk_map=hk_map,
            n_docs=0,
            eval_seq_len=eval_seq_len,
            elapsed_s=elapsed_s,
            budget_s=max(0.0, float(eval_budget_seconds)),
            rounds_completed=0,
            max_alpha=max_alpha,
        )
        if on_round_complete is not None:
            on_round_complete(live_scores, epoch_res)
        if standalone:
            live_scores["standalone"] = standalone
        return epoch_res, live_scores, [], {}

    opt = optimize_merge_weights_direct(
        pool=pool,
        valid_refs=valid_refs,
        eval_seqs=round0_seqs,
        base_per_seq=base_per_seq,
        standalone=standalone,
        max_alpha=max_alpha,
        max_sweeps=max_sweeps,
        min_improvement=min_improvement,
        eval_budget_seconds=eval_budget_seconds,
        t_start=t_start,
        clock=clock,
        progress=progress,
        on_progress=on_progress,
        on_provisional_ready=on_provisional_ready,
    )

    active_refs = [r for r in valid_refs if opt.weights.get(int(r.uid), 0.0) > _ZERO_TOL]
    loo_per_seq_by_uid: dict[int, list[float]] = {}

    if len(active_refs) == 1:
        sole_uid = int(active_refs[0].uid)
        loo_per_seq_by_uid[sole_uid] = list(base_per_seq)
    elif len(active_refs) > 1:
        loo_jobs: list[tuple[Any, str, str, Any]] = []
        for r in active_refs:
            others = [o for o in active_refs if int(o.uid) != int(r.uid)]
            loo_weighted = [(o.path, float(opt.weights[int(o.uid)])) for o in others]
            key = f"left_out={int(r.uid)}|opt_merge|{coalition_key_for(o.uid for o in others)}"
            loo_jobs.append((int(r.uid), "loo", key, loo_weighted))
        if progress is not None:
            progress.start(
                epoch,
                len(loo_jobs),
                total_workers=len(pool),
                eval_seqs=len(round0_seqs),
                eval_seq_len=eval_seq_len,
            )
            if on_progress is not None:
                on_progress()
        loo_res = run_parallel(
            pool,
            loo_jobs,
            round0_seqs,
            epoch=epoch,
            state_db=state_db,
            max_attempts=max_attempts,
            progress=progress,
            on_progress=on_progress,
        )
        for r in active_refs:
            loo_per_seq_by_uid[int(r.uid)] = [float(x) for x in loo_res[int(r.uid)]]

    epoch_res = score_direct_optimal_merge(
        uids,
        opt.weights,
        opt.optimal_per_seq,
        loo_per_seq_by_uid,
        base_mean_loss=base_loss,
        z=lcb_z,
        gain_scale=gain_scale,
        sweeps_completed=opt.sweeps_completed,
        eval_passes=opt.eval_passes + (len(active_refs) if len(active_refs) > 1 else 0),
        converged=opt.converged,
        optimization_trace=opt.trace,
    )

    elapsed_s = max(0.0, float(clock()) - t_start)
    live_scores = _build_live_scores_payload(
        epoch=epoch,
        epoch_res=epoch_res,
        standalone=standalone,
        hk_map=hk_map,
        n_docs=len(opt.optimal_per_seq),
        eval_seq_len=eval_seq_len,
        elapsed_s=elapsed_s,
        budget_s=max(0.0, float(eval_budget_seconds)),
        rounds_completed=1,
        max_alpha=max_alpha,
    )
    if on_round_complete is not None:
        on_round_complete(live_scores, epoch_res)
    if standalone:
        live_scores["standalone"] = standalone
    return epoch_res, live_scores, list(opt.optimal_per_seq), loo_per_seq_by_uid


def _build_live_scores_payload(
    *,
    epoch: int,
    epoch_res: DirectOptimalEpochResult,
    standalone: dict[str, Any],
    hk_map: dict[int, str],
    n_docs: int,
    eval_seq_len: int,
    elapsed_s: float,
    budget_s: float,
    rounds_completed: int,
    max_alpha: float,
) -> dict[str, Any]:
    now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    solo_rows = (standalone or {}).get("miners") or {}
    miners_rows: list[dict[str, Any]] = []
    for u in sorted(epoch_res.coalition_uids):
        mr = epoch_res.results[u]
        solo = solo_rows.get(str(u)) or solo_rows.get(u)
        passed = True if solo is None else bool(solo["solo_passed"])
        row: dict[str, Any] = {
            "uid": int(u),
            "hotkey": str(hk_map.get(int(u), "")),
            "optimal_merge_weight": float(mr.optimal_weight),
            "loo_loss": float(mr.loo_mean_loss),
            "marginal_gain": float(mr.marginal_gain),
            "raw_delta": float(mr.raw_delta),
            "se": float(mr.se),
            "t_stat": float(mr.t_stat) if math.isfinite(mr.t_stat) else None,
            "marginal_lcb": float(mr.marginal_gain),
            "paired_lcb": float(mr.paired_lcb),
            "provisional_weight": float(mr.reward_weight),
            "provisional_merge_weight": float(mr.optimal_weight),
            "projected_merge": bool(mr.optimal_weight > _ZERO_TOL) and passed,
        }
        if solo is not None:
            row.update(
                {
                    "solo_loss": solo["solo_loss"],
                    "solo_delta": solo["solo_delta"],
                    "solo_passed": passed,
                }
            )
        miners_rows.append(row)

    base_loss = epoch_res.base_mean_loss if math.isfinite(epoch_res.base_mean_loss) else None
    opt_loss = epoch_res.optimal_mean_loss if math.isfinite(epoch_res.optimal_mean_loss) else None
    opt_gain = (
        (base_loss - opt_loss)
        if (base_loss is not None and opt_loss is not None)
        else None
    )

    return {
        "schema_version": 2,
        "scoring_mode": SCORING_MODE_DIRECT_OPTIMAL_MERGE,
        "epoch": int(epoch),
        "round": 0,
        "rounds_completed": int(rounds_completed),
        "round_elapsed_s": round(elapsed_s, 1),
        "elapsed_s": round(elapsed_s, 1),
        "budget_s": round(budget_s, 1),
        "remaining_s": round(max(0.0, budget_s - elapsed_s), 1),
        "base_loss": base_loss,
        "optimal_merge_loss": opt_loss,
        "optimal_merge_gain": opt_gain,
        "coalition_loss": opt_loss,
        "optimal_merge_weights": {
            str(int(u)): float(w) for u, w in sorted(epoch_res.merge_weights.items())
        },
        "optimizer": {
            "sweeps_completed": int(epoch_res.sweeps_completed),
            "eval_passes": int(epoch_res.eval_passes),
            "converged": bool(epoch_res.converged),
            "max_alpha": float(max_alpha),
            "active_uids": [int(u) for u in epoch_res.active_uids],
        },
        "standalone_gate": None if not standalone else {
            "round": 0,
            "scale": "1/N",
            "base_loss": standalone["base_loss"],
            "rule": "solo_loss < base_loss (mean over round-0 docs)",
            "n_eligible": int(standalone.get("n_eligible", len(epoch_res.coalition_uids))),
            "n_coalition": int(len(epoch_res.coalition_uids)),
            "solo_failed_uids": list(standalone.get("solo_failed_uids", [])),
        },
        "n_docs": int(n_docs),
        "n_tokens": int(n_docs * int(eval_seq_len)),
        "updated_at_utc": now_utc,
        "miners": miners_rows,
    }
