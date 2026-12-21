"""Screen epoch submissions for opposing effective updates before leave-one-out scoring."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations, combinations_with_replacement
from typing import Sequence

from teutonic_m1.contracts import LoraRef
from teutonic_m1.protocol.adapter import parse_adapter_dir


# Require the pair's sum to retain at most 1% of their separate squared norms.
# Unlike cosine alone, this also requires comparable update magnitudes.
MAX_RESIDUAL_FRACTION = 0.01


def cancelling_adapters(refs: Sequence[LoraRef]) -> dict[int, str]:
    """Return rejection reasons for all members of cancelling pairs, independent of order."""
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
    return reasons
