"""Screen epoch submissions for opposing effective updates before leave-one-out scoring."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from itertools import combinations, combinations_with_replacement
from typing import Sequence

import numpy as np

from teutonic_m1.contracts import LoraRef
from teutonic_m1.protocol.adapter import parse_adapter_dir


# The sum must retain at most 1% of the individual updates' squared norms.
MAX_RESIDUAL_FRACTION = 0.01
# Scale-aware opposing-pair screen: a pair whose effective updates point strongly against
# each other (cosine < -0.9) is rejected when BOTH updates are large. Attackers tuned the
# residual just above 0.01 (Epoch 23 uids 685/713 and Epoch 26 uids 1171/1173, residual
# 0.010001, cosine -0.99). Across Epochs 0-27 the most opposing pair of legitimate
# submissions had cosine -0.666, and the smallest attack norm was 49.75 (Epoch 25), so a
# floor of 25.0 on the smaller norm leaves legitimate submissions untouched and keeps
# small opposing adapters (the reason the magnitude-blind -0.5 cosine screen was removed)
# from being used to knock out a peer.
MAX_OPPOSING_COSINE = -0.9
MIN_LARGE_OPPOSING_NORM = 25.0
# Bound work on adversarially dense epochs. A complete binary search for 16
# updates visits at most 131071 nodes, before pruning.
MAX_SEARCH_NODES = 131_072


def _cancelling_groups(uids: list[int], gram: np.ndarray) -> dict[int, str]:
    """Search the effective-update Gram matrix for groups of three or more."""
    energy = gram.diagonal().copy()
    # The margin of S is ||sum(S)||² - threshold * sum(||x||² for x in S).
    # A nonempty group qualifies when this margin is nonpositive.
    diagonal = (1 - MAX_RESIDUAL_FRACTION) * energy
    cross = 2 * gram
    np.fill_diagonal(cross, 0)
    # Even including every negative interaction, a nonnegative marginal
    # cost means the member can be dropped without losing cancellation.
    active = np.flatnonzero(diagonal + np.minimum(cross, 0).sum(axis=1) < 0)
    if len(active) < 3:
        return {}

    # Resolve ties by UID so input order cannot affect screening.
    order = sorted(active.tolist(), key=lambda i: (-energy[i], uids[i]))
    cross = cross[np.ix_(order, order)]
    diagonal = diagonal[order]
    energy = energy[order]
    uids = [uids[i] for i in order]
    # For every suffix, lower-bound the remaining internal interactions by
    # assuming all negative cross terms are present and all positive ones absent.
    negative = np.minimum(cross, 0)
    suffix = np.cumsum(negative[:, ::-1], axis=1)[:, ::-1]
    matches: dict[int, str] = {}
    groups: dict[int, list[int]] = defaultdict(list)
    # costs[i] is the change in margin from adding i to the chosen subset.
    stack = [(0, (), 0.0, diagonal)]
    visits = 0
    while stack:
        if visits >= MAX_SEARCH_NODES:
            logging.getLogger(__name__).warning(
                "Cancellation search reached %d nodes; group screening incomplete", visits
            )
            break
        visits += 1
        k, chosen, margin, costs = stack.pop()
        if chosen and margin <= 0:
            # Removing any member must take the group back above the threshold.
            # Never sweep a small unrelated update into a cancelling group.
            if len(chosen) >= 3 and all(margin - costs[i] > 0 for i in chosen):
                # Exclusion-first traversal visits proper subsets first. Single
                # removals alone cannot detect two bystanders masking each other.
                mask = sum(1 << i for i in chosen)
                groups[len(chosen)].append(mask)
                if all(uids[i] in matches for i in chosen):
                    continue
                if any(
                    mask & smaller == smaller
                    for size, masks in groups.items() if size < len(chosen)
                    for smaller in masks
                ):
                    continue
                total = math.fsum(energy[i] for i in chosen)
                residual = max(0.0, MAX_RESIDUAL_FRACTION + margin / total)
                group = sorted(uids[i] for i in chosen)
                reason = f"invalid_adapter: cancelling group uids={group}, residual={residual:.6g}"
                for uid in group:
                    matches.setdefault(uid, reason)
                if len(matches) == len(uids):
                    break
            continue
        if k == len(uids) or len(chosen) + len(uids) - k < 3:
            continue
        # A chosen member that cannot help even in the best remaining subset
        # would be removable. No minimal cancelling group exists on this branch.
        if any(costs[i] + suffix[i, k] >= 0 for i in chosen):
            continue
        # Each remaining cross term is counted in two rows, hence the half.
        lower = costs[k:] + 0.5 * suffix[k:, k]
        if margin + np.minimum(lower, 0).sum() > 0:
            continue
        if costs[k] + suffix[k, k] < 0:
            stack.append((k + 1, chosen + (k,), margin + costs[k], costs + cross[k]))
        stack.append((k + 1, chosen, margin, costs))
    return matches


def cancelling_adapters(refs: Sequence[LoraRef]) -> dict[int, str]:
    """Return rejection reasons for members of cancelling pairs and groups, independent of order."""
    if len(refs) < 2:
        return {}

    adapters = {r.uid: parse_adapter_dir(r.path) for r in sorted(refs, key=lambda r: r.uid)}
    dots: dict[tuple[int, int], float] = defaultdict(float)
    # Safetensors are memory mapped. Convert only one target at a time to float64.
    # Missing targets contribute zero to cross terms, but still count in self norms.
    for key in sorted({k for a in adapters.values() for k in a.lora_pairs}):
        factors = {}
        for uid, adapter in adapters.items():
            if key not in adapter.lora_pairs:
                continue
            a, b, transpose = adapter.lora_pairs[key]
            if transpose:
                a, b = b.T, a.T
            factors[uid] = (a.double(), b.double(), adapter.scale)

        for i, j in combinations_with_replacement(factors, 2):
            ai, bi, si = factors[i]
            aj, bj, sj = factors[j]
            if ai.shape[1] != aj.shape[1] or bi.shape[0] != bj.shape[0]:
                continue
            # <Bi Ai, Bj Aj> = <Bi.T Bj, Ai Aj.T>. Never materialize dense model weights.
            inner = ((bi.T @ bj) * (ai @ aj.T)).sum().item()
            dots[i, j] += inner * si * sj

    for key in sorted({k for a in adapters.values() for k in a.additive_deltas}):
        values = {
            uid: a.additive_deltas[key].double()
            for uid, a in adapters.items() if key in a.additive_deltas
        }
        for i, j in combinations_with_replacement(values, 2):
            if values[i].shape == values[j].shape:
                dots[i, j] += (values[i] * values[j]).sum().item()

    reasons: dict[int, str] = {}
    for uid in adapters:
        if not math.isfinite(dots[uid, uid]):
            reasons[uid] = "invalid_adapter: non-finite effective update norm"
    for i, j in combinations(adapters, 2):
        energy = dots[i, i] + dots[j, j]
        if not math.isfinite(energy) or energy <= 0:
            continue
        residual = max(0.0, 1.0 + 2.0 * dots[i, j] / energy)
        if residual <= MAX_RESIDUAL_FRACTION:
            for uid, peer in ((i, j), (j, i)):
                reasons.setdefault(
                    uid, f"invalid_adapter: cancelling update with uid={peer}, residual={residual:.6g}"
                )
    # Scale-aware opposing pairs, only among submissions the residual pair screen kept, so an
    # already-rejected cancelling adapter cannot drag an opposing bystander out with it.
    opposing: dict[int, str] = {}
    for i, j in combinations([u for u in adapters if u not in reasons], 2):
        energy = dots[i, i] + dots[j, j]
        if not math.isfinite(energy) or energy <= 0:
            continue
        residual = max(0.0, 1.0 + 2.0 * dots[i, j] / energy)
        if dots[i, i] <= 0 or dots[j, j] <= 0:
            continue
        norm_i, norm_j = math.sqrt(dots[i, i]), math.sqrt(dots[j, j])
        cosine = dots[i, j] / (norm_i * norm_j)
        if (
            math.isfinite(cosine)
            and cosine < MAX_OPPOSING_COSINE
            and min(norm_i, norm_j) >= MIN_LARGE_OPPOSING_NORM
        ):
            for uid, peer in ((i, j), (j, i)):
                opposing.setdefault(
                    uid,
                    f"invalid_adapter: opposing large-norm pair with uid={peer}, cosine={cosine:.6g}, "
                    f"residual={residual:.6g}",
                )
    for uid, reason in opposing.items():
        reasons.setdefault(uid, reason)
    # Remove pair matches first. A cancelling pair plus a small valid update
    # can also satisfy the group threshold, even if the latter is unrelated.
    remaining = [uid for uid in adapters if uid not in reasons and dots[uid, uid] > 0]
    if len(remaining) >= 3:
        gram = np.array([[dots[min(i, j), max(i, j)] for j in remaining] for i in remaining])
        reasons.update(_cancelling_groups(remaining, gram))
    return reasons
