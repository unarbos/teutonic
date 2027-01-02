"""SN3 Run 10 exact paired Leave-One-Out (LOO) scoring & pre-LOO Gram screening.

Restores the early Dec 20 Mechanism 1 contribution-weighted LOO design
(mechanism-1 d935a5e / 14c961c, epochs 0-19) with the early-M1 duplicate and
opposing/cancelling-adapter protections (d398791, d6e3661, b792b87):

- Pre-LOO exact float64 Gram-matrix screen over effective LoRA + small-param deltas:
  1. Non-finite effective update norm -> rejected.
  2. Effective-update duplicates (including LoRA factor rescaling (c*B, A/c) or
     1-byte metadata edits where ||dW_i - dW_j||^2 <= 1e-6 * (||dW_i||^2 + ||dW_j||^2)):
     earliest commit wins; later commit is rejected.
  3. Cancelling pairs (||dW_i + dW_j||^2 <= 0.01 * (||dW_i||^2 + ||dW_j||^2)): both rejected.
  4. Scale-aware opposing large-norm pairs (cosine < -0.9 and min(||dW_i||, ||dW_j||) >= 25.0):
     both rejected.
  5. Cancelling groups of 3+ (minimal S with |S| >= 3 and ||sum(S)||^2 <= 0.01 * sum(||dW_k||^2)):
     all members rejected.

- Exact paired LOO on identical Split-A sequences (default 1024 seqs x 1024 tokens):
  - full = base + (1 / N) * sum_{j=1..N} dW_j
  - without_i = base + (1 / N) * sum_{j != i} dW_j  (or base when N == 1; fixed 1/N denominator, mechanism-1 623f9c5)
  - g_{i, d} = loss_{without_i, d} - loss_{full, d}
  - s_i = max(0, mean_d(g_i) - 2 * SE_d(g_i))
  - w_i = s_i / max(0.05, sum_j s_j)
  - Use w_i directly as both the coefficient on each original effective delta and the epoch credit.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from teutonic_m1.sync.updates import _cached_lora_plan

logger = logging.getLogger(__name__)

RUN10_Z = 2.0
RUN10_GAIN_SCALE = 0.05
RUN10_EVAL_SEQS = 1024
RUN10_EVAL_SEQ_LEN = 1024
RUN10_SPLIT_B_SEQS = 64
RUN10_SPLIT_B_SEQ_LEN = 2048
RUN10_LOO_SCHEMA_V1 = "run10_split_a_loo_v1"
RUN10_CREDIT_RULE_V1 = (
    "run10_split_a_loo_2se_v1: "
    "s_i = max(0, mean_d(g_{i,d}) - 2*SE_d(g_{i,d})), "
    "w_i = s_i / max(0.05, sum_j s_j)"
)
RUN10_LOO_SCHEMA = "run10_split_a_loo_v2"
RUN10_COALITION_RULE = "fixed_denominator_1_over_n"
RUN10_META_KEY_PREFIX = "loo_v2"
RUN10_CREDIT_RULE = (
    "run10_split_a_loo_2se_v2: "
    "fixed 1/N LOO (without_i keeps 1/N on survivors), "
    "s_i = max(0, mean_d(g_{i,d}) - 2*SE_d(g_{i,d})), "
    "w_i = s_i / max(0.05, sum_j s_j)"
)

# Early-M1 opposing / cancelling screen thresholds (mechanism-1 d398791, d6e3661, b792b87).
MAX_RESIDUAL_FRACTION = 0.01
MAX_OPPOSING_COSINE = -0.9
MIN_LARGE_OPPOSING_NORM = 25.0
MAX_SEARCH_NODES = 131_072
# Effective-update duplicate threshold (catches LoRA factor rescaling / 1-byte metadata edits).
MAX_DUPLICATE_DIFF_FRACTION = 1e-6
DUPLICATE_LOOKBACK_EPOCHS = 5


class NonFiniteLooLossError(ValueError):
    """Raised when a Split-A LOO evaluation produces nonfinite or malformed losses."""

    def __init__(
        self,
        message: str,
        *,
        label: Optional[str] = None,
        diagnostics: Optional[dict[str, Any]] = None,
        finite_omission_indices: Sequence[int] = (),
    ) -> None:
        super().__init__(message)
        self.label = label
        self.diagnostics = diagnostics
        self.finite_omission_indices = tuple(int(i) for i in finite_omission_indices)


@dataclass(frozen=True)
class Run10LooResult:
    mean_g: np.ndarray
    se_g: np.ndarray
    s: np.ndarray
    w: np.ndarray
    full_loss_a: np.ndarray
    without_losses_a: list[np.ndarray]
    per_seq_g: np.ndarray
    audit: dict[str, Any]


def _cancelling_groups(indices: list[int], uids: list[int], gram: np.ndarray) -> dict[int, str]:
    """Search the effective-update Gram matrix for minimal cancelling groups of size >= 3."""
    energy = gram.diagonal().copy()
    diagonal = (1.0 - MAX_RESIDUAL_FRACTION) * energy
    cross = 2.0 * gram
    np.fill_diagonal(cross, 0.0)
    active = np.flatnonzero(diagonal + np.minimum(cross, 0.0).sum(axis=1) < 0.0)
    if len(active) < 3:
        return {}

    order = sorted(active.tolist(), key=lambda i: (-float(energy[i]), int(uids[i])))
    cross = cross[np.ix_(order, order)]
    diagonal = diagonal[order]
    energy = energy[order]
    ord_indices = [indices[i] for i in order]
    ord_uids = [uids[i] for i in order]

    negative = np.minimum(cross, 0.0)
    suffix = np.cumsum(negative[:, ::-1], axis=1)[:, ::-1]
    matches: dict[int, str] = {}
    groups: dict[int, list[int]] = defaultdict(list)
    stack: list[tuple[int, tuple[int, ...], float, np.ndarray]] = [(0, (), 0.0, diagonal)]
    visits = 0
    while stack:
        if visits >= MAX_SEARCH_NODES:
            logger.warning("Cancellation search reached %d nodes; group screening incomplete", visits)
            break
        visits += 1
        k, chosen, margin, costs = stack.pop()
        if chosen and margin <= 0.0:
            if len(chosen) >= 3 and all(margin - float(costs[i]) > 0.0 for i in chosen):
                mask = sum(1 << i for i in chosen)
                groups[len(chosen)].append(mask)
                if all(ord_indices[i] in matches for i in chosen):
                    continue
                if any(
                    (mask & smaller) == smaller
                    for size, masks in groups.items()
                    if size < len(chosen)
                    for smaller in masks
                ):
                    continue
                total = math.fsum(float(energy[i]) for i in chosen)
                residual = max(0.0, MAX_RESIDUAL_FRACTION + (margin / total if total > 0 else 0.0))
                group_uids = sorted(int(ord_uids[i]) for i in chosen)
                reason = f"invalid_adapter: cancelling group uids={group_uids}, residual={residual:.6g}"
                for i in chosen:
                    matches.setdefault(ord_indices[i], reason)
                if len(matches) == len(ord_indices):
                    break
            continue
        if k == len(ord_indices) or len(chosen) + len(ord_indices) - k < 3:
            continue
        if any(float(costs[i]) + float(suffix[i, k]) >= 0.0 for i in chosen):
            continue
        lower = costs[k:] + 0.5 * suffix[k:, k]
        if margin + float(np.minimum(lower, 0.0).sum()) > 0.0:
            continue
        if float(costs[k]) + float(suffix[k, k]) < 0.0:
            stack.append((k + 1, chosen + (k,), margin + float(costs[k]), costs + cross[k]))
        stack.append((k + 1, chosen, margin, costs))
    return matches


def compute_effective_gram(
    paths: Sequence[Union[str, Path]],
    model_config: Any,
    *,
    previous_start: Optional[int] = None,
) -> np.ndarray:
    """Compute exact float64 Gram matrix G[i, j] = <dW_i, dW_j>_F without dense materialization."""
    n = len(paths)
    gram = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return gram

    plans = [_cached_lora_plan(p, model_config) for p in paths]

    # Collect all targets across pairs and additive deltas.
    pair_targets: set[str] = set()
    add_targets: set[str] = set()
    pair_maps: list[dict[str, tuple[str, str, bool, float]]] = []
    for plan in plans:
        pmap: dict[str, tuple[str, str, bool, float]] = {}
        for target, a_key, b_key, _r, is_emb in plan["pairs"]:
            pmap[target] = (a_key, b_key, bool(is_emb), float(plan["pair_scales"][target]))
            pair_targets.add(target)
        pair_maps.append(pmap)
        for target in plan["additive"]:
            add_targets.add(target)

    # 1. LoRA pair inner products via trace identity:
    #    tr((s_i B_i A_i)^T (s_j B_j A_j)) = s_i * s_j * tr((B_i^T B_j) (A_j A_i^T))
    #    If is_emb, dW = (B A)^T = A^T B^T; trace identity holds identically on (B, A)
    #    because tr(X^T Y) = tr(X Y^T) when both are transposed.
    with torch.no_grad():
        for target in sorted(pair_targets):
            factors: dict[int, tuple[torch.Tensor, torch.Tensor, float, bool]] = {}
            for idx in range(n):
                entry = pair_maps[idx].get(target)
                if entry is None:
                    continue
                a_key, b_key, is_emb, scale = entry
                tensors = plans[idx]["tensors"]
                a = tensors[a_key].to(dtype=torch.float64)
                b = tensors[b_key].to(dtype=torch.float64)
                factors[idx] = (a, b, scale, is_emb)

            active_idxs = sorted(factors.keys())
            for i, j in combinations_with_replacement(active_idxs, 2):
                # Historical submissions only need comparisons with the current epoch.
                if previous_start is not None and i != j and i >= previous_start:
                    continue
                ai, bi, si, ei = factors[i]
                aj, bj, sj, ej = factors[j]
                if ei == ej and ai.shape[1] == aj.shape[1] and bi.shape[0] == bj.shape[0]:
                    # Fast rank-by-rank trace: O(r^2 * (d_out + d_in))
                    btb = bi.T @ bj  # (r_i, r_j)
                    aat = ai @ aj.T  # (r_i, r_j)
                    dot = float((btb * aat).sum().item()) * si * sj
                else:
                    # Fallback if one is transposed relative to the other (unusual).
                    di = (bi @ ai) * si
                    if ei:
                        di = di.T
                    dj = (bj @ aj) * sj
                    if ej:
                        dj = dj.T
                    if di.shape != dj.shape:
                        continue
                    dot = float((di * dj).sum().item())
                gram[i, j] += dot
                if i != j:
                    gram[j, i] += dot

        # 2. Direct additive small-parameter deltas.
        for target in sorted(add_targets):
            vals: dict[int, torch.Tensor] = {}
            for idx in range(n):
                key = plans[idx]["additive"].get(target)
                if key is not None:
                    vals[idx] = plans[idx]["tensors"][key].to(dtype=torch.float64)
            active_idxs = sorted(vals.keys())
            for i, j in combinations_with_replacement(active_idxs, 2):
                # Historical submissions only need comparisons with the current epoch.
                if previous_start is not None and i != j and i >= previous_start:
                    continue
                if vals[i].shape != vals[j].shape:
                    continue
                dot = float((vals[i] * vals[j]).sum().item())
                gram[i, j] += dot
                if i != j:
                    gram[j, i] += dot

    return gram


def _is_effective_duplicate(gram: np.ndarray, i: int, j: int) -> bool:
    norm_sq_i = float(gram[i, i])
    norm_sq_j = float(gram[j, j])
    energy = norm_sq_i + norm_sq_j
    if energy <= 0.0:
        return True
    diff_frac = max(0.0, 1.0 - 2.0 * float(gram[i, j]) / energy)
    if diff_frac <= MAX_DUPLICATE_DIFF_FRACTION:
        return True
    # Scaled and partial copies (c * dW, optionally plus noise) pass the difference
    # test but point the same way. Mirror the opposing-pair threshold:
    # cosine >= -MAX_OPPOSING_COSINE (0.9). Independent miners sit near |cos| ~ 0.
    if norm_sq_i > 0.0 and norm_sq_j > 0.0:
        cosine = float(gram[i, j]) / math.sqrt(norm_sq_i * norm_sq_j)
        if math.isfinite(cosine) and cosine >= -MAX_OPPOSING_COSINE:
            return True
    return False


def screen_run10_submissions(
    paths: Sequence[Union[str, Path]],
    uids: Sequence[int],
    model_config: Any,
    *,
    commit_orders: Optional[Sequence[tuple[int, int]]] = None,
    previous: Sequence[tuple[int, int, Union[str, Path]]] = (),
) -> dict[int, str]:
    """Screen Run 10 submissions before LOO for non-finite norms, effective duplicates, and opposing/cancelling updates.

    Returns a mapping from rejected submission index (0..len(paths)-1) to rejection reason.
    """
    n = len(paths)
    if n == 0:
        return {}
    if len(uids) != n:
        raise ValueError(f"uids length {len(uids)} != paths length {n}")

    previous = sorted(previous, key=lambda item: int(item[0]))
    historical = (
        compute_effective_gram([*paths, *(item[2] for item in previous)], model_config, previous_start=n)
        if previous else None
    )
    gram = historical[:n, :n] if historical is not None else compute_effective_gram(paths, model_config)
    reasons: dict[int, str] = {}

    # 1. Non-finite effective update norm.
    for i in range(n):
        if not math.isfinite(float(gram[i, i])):
            reasons[i] = "invalid_adapter: non-finite effective update norm"

    # 2. Effective-update duplicates (earliest commit wins).
    #    Catches LoRA factor rescaling (c*B, A/c), 1-byte metadata re-uploads, and
    #    scaled copies c*dW (cosine >= 1 - MAX_RESIDUAL_FRACTION).
    if commit_orders is not None:
        if len(commit_orders) != n:
            raise ValueError(f"commit_orders length {len(commit_orders)} != paths length {n}")
        chronological = sorted(
            [i for i in range(n) if i not in reasons],
            key=lambda i: (int(commit_orders[i][0]), int(commit_orders[i][1]), int(uids[i]), i),
        )
    else:
        chronological = [i for i in range(n) if i not in reasons]

    # Remove cross-epoch copies before same-epoch duplicate selection, so a copy
    # cannot displace the original miner. The earliest matching prior submission
    # determines ownership, preserving the original UID's carryover.
    if historical is not None:
        for j in chronological:
            for k, (prev_epoch, prev_uid, _) in enumerate(previous):
                i = n + k
                prev_norm = float(historical[i, i])
                if not math.isfinite(prev_norm) or prev_norm <= 0.0 or float(gram[j, j]) <= 0.0:
                    continue
                if _is_effective_duplicate(historical, i, j):
                    if int(prev_uid) != int(uids[j]):
                        reasons[j] = (
                            f"duplicate_effective_update: matches uid={int(prev_uid)} "
                            f"from epoch={int(prev_epoch)}"
                        )
                    break

    kept_chron: list[int] = []
    for j in chronological:
        if j in reasons:
            continue
        dup_of: Optional[int] = None
        for i in kept_chron:
            if _is_effective_duplicate(gram, i, j):
                dup_of = i
                break
        if dup_of is not None:
            reasons[j] = f"duplicate_effective_update: matches uid={int(uids[dup_of])}"
        else:
            kept_chron.append(j)

    # 3. Cancelling pairs (residual <= 0.01) among remaining submissions, order-independent by UID.
    surviving = sorted([i for i in range(n) if i not in reasons], key=lambda i: (int(uids[i]), i))
    pair_reasons: dict[int, str] = {}
    for i, j in combinations(surviving, 2):
        energy = float(gram[i, i]) + float(gram[j, j])
        if not math.isfinite(energy) or energy <= 0.0:
            continue
        residual = max(0.0, 1.0 + 2.0 * float(gram[i, j]) / energy)
        if residual <= MAX_RESIDUAL_FRACTION:
            pair_reasons.setdefault(
                i, f"invalid_adapter: cancelling update with uid={int(uids[j])}, residual={residual:.6g}"
            )
            pair_reasons.setdefault(
                j, f"invalid_adapter: cancelling update with uid={int(uids[i])}, residual={residual:.6g}"
            )
    reasons.update(pair_reasons)

    # 4. Scale-aware opposing large-norm pairs (cosine < -0.9 and min_norm >= 25.0) among remaining.
    surviving2 = sorted([i for i in range(n) if i not in reasons], key=lambda i: (int(uids[i]), i))
    opposing_reasons: dict[int, str] = {}
    for i, j in combinations(surviving2, 2):
        gi, gj = float(gram[i, i]), float(gram[j, j])
        energy = gi + gj
        if not math.isfinite(energy) or energy <= 0.0 or gi <= 0.0 or gj <= 0.0:
            continue
        norm_i, norm_j = math.sqrt(gi), math.sqrt(gj)
        cosine = float(gram[i, j]) / (norm_i * norm_j)
        residual = max(0.0, 1.0 + 2.0 * float(gram[i, j]) / energy)
        if (
            math.isfinite(cosine)
            and cosine < MAX_OPPOSING_COSINE
            and min(norm_i, norm_j) >= MIN_LARGE_OPPOSING_NORM
        ):
            opposing_reasons.setdefault(
                i,
                f"invalid_adapter: opposing large-norm pair with uid={int(uids[j])}, "
                f"cosine={cosine:.6g}, residual={residual:.6g}",
            )
            opposing_reasons.setdefault(
                j,
                f"invalid_adapter: opposing large-norm pair with uid={int(uids[i])}, "
                f"cosine={cosine:.6g}, residual={residual:.6g}",
            )
    reasons.update(opposing_reasons)

    # 5. Cancelling groups of 3+ among remaining positive-norm submissions.
    remaining = [i for i in range(n) if i not in reasons and float(gram[i, i]) > 0.0]
    if len(remaining) >= 3:
        sub_gram = gram[np.ix_(remaining, remaining)]
        sub_uids = [int(uids[i]) for i in remaining]
        reasons.update(_cancelling_groups(remaining, sub_uids, sub_gram))

    return reasons


def score_run10_loo(
    full_loss_a: Sequence[float] | np.ndarray,
    without_losses_a: Sequence[Sequence[float] | np.ndarray],
    *,
    uids: Optional[Sequence[int]] = None,
    base_loss_a: Optional[Sequence[float] | np.ndarray] = None,
    seq_ids_a: Optional[Sequence[int]] = None,
    seed: int = 0,
    seq_len: int = RUN10_EVAL_SEQ_LEN,
    z: float = RUN10_Z,
    gain_scale: float = RUN10_GAIN_SCALE,
) -> Run10LooResult:
    """Compute exact paired Run 10 LOO scores, merge weights, and audit payload."""
    n = len(without_losses_a)
    if n <= 0:
        raise ValueError("need at least one player for LOO scoring")
    if uids is not None and len(uids) != n:
        raise ValueError(f"uids length {len(uids)} != n={n}")
    uid_list = [int(u) for u in uids] if uids is not None else list(range(n))

    full_vec = np.asarray(full_loss_a, dtype=np.float64)
    if full_vec.ndim != 1 or full_vec.size == 0 or not bool(np.isfinite(full_vec).all()):
        raise NonFiniteLooLossError("full coalition Split-A loss vector is nonfinite or empty", label="full")
    n_seqs = int(full_vec.size)

    base_vec: Optional[np.ndarray] = None
    if base_loss_a is not None:
        base_vec = np.asarray(base_loss_a, dtype=np.float64)
        if base_vec.shape != (n_seqs,) or not bool(np.isfinite(base_vec).all()):
            raise NonFiniteLooLossError("base Split-A loss vector is nonfinite or mismatched", label="base")

    without_vecs: list[np.ndarray] = []
    for i, raw in enumerate(without_losses_a):
        v = np.asarray(raw, dtype=np.float64)
        if v.shape != (n_seqs,) or not bool(np.isfinite(v).all()):
            raise NonFiniteLooLossError(
                f"without_i Split-A loss vector for uid={uid_list[i]} is nonfinite or mismatched",
                label=f"without_{uid_list[i]}",
            )
        without_vecs.append(v)

    per_seq_g = np.zeros((n, n_seqs), dtype=np.float64)
    mean_g = np.zeros(n, dtype=np.float64)
    se_g = np.zeros(n, dtype=np.float64)
    s = np.zeros(n, dtype=np.float64)
    for i in range(n):
        g_i = without_vecs[i] - full_vec
        per_seq_g[i] = g_i
        mg = float(np.mean(g_i))
        se = float(np.std(g_i, ddof=1) / math.sqrt(n_seqs)) if n_seqs > 1 else 0.0
        mean_g[i] = mg
        se_g[i] = se
        s[i] = max(0.0, mg - float(z) * se)

    total_s = float(np.sum(s))
    denom = max(float(gain_scale), total_s)
    w = np.where(s > 0.0, s / denom, 0.0) if total_s > 0.0 else np.zeros(n, dtype=np.float64)

    audit: dict[str, Any] = {
        "schema": RUN10_LOO_SCHEMA,
        "method": "exact_paired_loo",
        "split": "split_a",
        "coalition_rule": RUN10_COALITION_RULE,
        "gain_scale": float(gain_scale),
        "z": float(z),
        "seed": int(seed),
        "n_seqs": n_seqs,
        "seq_len": int(seq_len),
        "seq_ids_a": [int(x) for x in seq_ids_a] if seq_ids_a is not None else None,
        "uids": uid_list,
        "base_loss_a": [float(x) for x in base_vec] if base_vec is not None else None,
        "full_loss_a": [float(x) for x in full_vec],
        "without_loss_a": {str(uid_list[i]): [float(x) for x in without_vecs[i]] for i in range(n)},
        "per_seq_g": {str(uid_list[i]): [float(x) for x in per_seq_g[i]] for i in range(n)},
        "miner_stats": [
            {
                "uid": uid_list[i],
                "mean_g": float(mean_g[i]),
                "se_g": float(se_g[i]),
                "s": float(s[i]),
                "w": float(w[i]),
                "credit": float(w[i]),
                "full_mean_loss_a": float(np.mean(full_vec)),
                "without_mean_loss_a": float(np.mean(without_vecs[i])),
            }
            for i in range(n)
        ],
    }
    return Run10LooResult(
        mean_g=mean_g,
        se_g=se_g,
        s=s,
        w=w,
        full_loss_a=full_vec,
        without_losses_a=without_vecs,
        per_seq_g=per_seq_g,
        audit=audit,
    )


def evaluate_run10_loo(
    paths: Sequence[str],
    seed: int,
    base_loss_a: Sequence[float] | np.ndarray,
    eval_subsets: Callable[[Sequence[Sequence[tuple[str, float]]], float], Sequence[Sequence[float]]],
    *,
    uids: Optional[Sequence[int]] = None,
    seq_ids_a: Optional[Sequence[int]] = None,
    seq_len: int = RUN10_EVAL_SEQ_LEN,
    z: float = RUN10_Z,
    gain_scale: float = RUN10_GAIN_SCALE,
) -> Run10LooResult:
    """Evaluate all N+1 exact LOO coalitions (or 1 when N==1) in parallel and score Run 10."""
    n = len(paths)
    if n <= 0:
        raise ValueError("need at least one submission for Run 10 LOO")
    base_vec = np.asarray(base_loss_a, dtype=np.float64)
    if base_vec.ndim != 1 or base_vec.size == 0 or not bool(np.isfinite(base_vec).all()):
        raise NonFiniteLooLossError("base Split-A loss vector is nonfinite or empty", label="base")

    inv = 1.0 / n
    jobs: list[list[tuple[str, float]]] = [[(str(p), inv) for p in paths]]
    if n > 1:
        for i in range(n):
            jobs.append([(str(paths[j]), inv) for j in range(n) if j != i])

    raw_results = list(eval_subsets(jobs, 1.0))
    if len(raw_results) != len(jobs):
        raise NonFiniteLooLossError(
            f"expected {len(jobs)} LOO subset results, got {len(raw_results)}",
            label="subset_count",
        )

    uid_list = [int(u) for u in uids] if uids is not None else list(range(n))

    def _inspect(raw: Sequence[float], label: str, uid: Optional[int] = None) -> tuple[np.ndarray, dict[str, Any]]:
        vec = np.asarray(raw, dtype=np.float64)
        shape_ok = vec.shape == base_vec.shape
        finite_mask = np.isfinite(vec) if vec.size else np.asarray([], dtype=bool)
        is_finite = bool(shape_ok and finite_mask.all())
        first_bad: Optional[int] = None
        if not is_finite:
            if vec.size == 0:
                first_bad = 0
            else:
                bad_idxs = np.flatnonzero(~finite_mask)
                first_bad = int(bad_idxs[0]) if bad_idxs.size > 0 else int(min(vec.size, base_vec.size))
        info: dict[str, Any] = {
            "label": label,
            "shape": [int(x) for x in vec.shape],
            "finite": is_finite,
            "first_bad_index": first_bad,
        }
        if uid is not None:
            info["uid"] = int(uid)
        return vec, info

    full_vec, full_info = _inspect(raw_results[0], "full")
    omission_infos: list[dict[str, Any]] = []
    if n == 1:
        without_vecs = [base_vec]
    else:
        without_vecs = []
        for i in range(n):
            vec_i, info_i = _inspect(raw_results[1 + i], f"without_{i}", uid=uid_list[i])
            without_vecs.append(vec_i)
            omission_infos.append(info_i)

    bad_omissions = [info for info in omission_infos if not info["finite"]]
    if not full_info["finite"] or bad_omissions:
        finite_omission_indices: list[int] = []
        if not full_info["finite"] and n > 1:
            finite_omission_indices = [i for i, info in enumerate(omission_infos) if info["finite"]]
        if not full_info["finite"]:
            if len(finite_omission_indices) == 1:
                nonfinite_kind = "single_culprit"
            elif len(finite_omission_indices) > 1:
                nonfinite_kind = "multi_omission_finite"
            else:
                nonfinite_kind = "no_single_omission_finite"
            failed_label = "full"
        else:
            nonfinite_kind = "omission_nonfinite"
            failed_label = str(bad_omissions[0]["label"])
        diagnostics = {
            "full": full_info,
            "omissions": omission_infos,
            "finite_omission_indices": list(finite_omission_indices),
            "finite_omission_uids": [uid_list[i] for i in finite_omission_indices],
            "nonfinite_kind": nonfinite_kind,
        }
        raise NonFiniteLooLossError(
            f"nonfinite or malformed Split-A loss for LOO {failed_label}",
            label=failed_label,
            diagnostics=diagnostics,
            finite_omission_indices=finite_omission_indices,
        )

    return score_run10_loo(
        full_vec,
        without_vecs,
        uids=uids,
        base_loss_a=base_vec,
        seq_ids_a=seq_ids_a,
        seed=seed,
        seq_len=seq_len,
        z=z,
        gain_scale=gain_scale,
    )
