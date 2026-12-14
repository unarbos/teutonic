"""Paired whole-document bootstrap for raw BPB and Horizon deficits."""

import math
from datetime import UTC, datetime

import numpy as np

LEGACY_POLICY_VERSION = "horizon-deficit-bpb"
ACTIVE_POLICY_VERSION = "horizon-deficit-active-bpb"
RAW_BPB_POLICY_VERSION = "main4-raw-bpb"
POLICY_VERSION = RAW_BPB_POLICY_VERSION


def raw_bpb_verdict(king_nll, challenger_nll, byte_counts, *,
                    bootstrap_seed, n_bootstrap, alpha, delta_threshold):
    """Compare raw corpus BPB over every selected document, including ties."""
    return _paired_verdict(
        king_nll, challenger_nll, byte_counts, bootstrap_seed=bootstrap_seed,
        n_bootstrap=n_bootstrap, alpha=alpha, delta_threshold=delta_threshold,
        policy=RAW_BPB_POLICY_VERSION,
    )


def reference_verdict(king_nll, challenger_nll, reference_nll, byte_counts, *,
                      bootstrap_seed, n_bootstrap, alpha, delta_threshold, skip_both_zero=True):
    """Exclude both-zero deficits from the reward and bootstrap only.

    False retains the legacy rule for historical offline replays. Full corpus
    loss diagnostics and n_sequences retain their original meaning.
    """
    return _paired_verdict(
        king_nll, challenger_nll, byte_counts, bootstrap_seed=bootstrap_seed,
        n_bootstrap=n_bootstrap, alpha=alpha, delta_threshold=delta_threshold,
        policy=ACTIVE_POLICY_VERSION if skip_both_zero else LEGACY_POLICY_VERSION,
        reference_nll=reference_nll,
    )


def _paired_verdict(king_nll, challenger_nll, byte_counts, *, bootstrap_seed,
                    n_bootstrap, alpha, delta_threshold, policy, reference_nll=None):
    weights = np.asarray(byte_counts, dtype=np.float64)
    losses = [np.asarray(x, dtype=np.float64) for x in (king_nll, challenger_nll)]
    if policy != RAW_BPB_POLICY_VERSION:
        losses.append(np.asarray(reference_nll, dtype=np.float64))
    if (weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
            or (weights <= 0).any() or (weights != np.floor(weights)).any()
            or any(a.shape != weights.shape or not np.isfinite(a).all() or (a < 0).any()
                   for a in losses)):
        raise ValueError("losses and positive byte counts must be finite aligned vectors")
    if (type(n_bootstrap) is not int or n_bootstrap < 1 or not 0 < alpha < 1
            or not math.isfinite(delta_threshold) or delta_threshold < 0):
        raise ValueError("invalid bootstrap parameters")
    scale = math.log(2) * weights
    k, c = losses[0] / scale, losses[1] / scale
    included = np.ones(len(k), dtype=bool)
    if policy == RAW_BPB_POLICY_VERSION:
        differences = k - c
    else:
        r = losses[2] / scale
        differences = np.maximum(k - r, 0) - np.maximum(c - r, 0)
        if policy == ACTIVE_POLICY_VERSION:
            included = (losses[0] > losses[2]) | (losses[1] > losses[2])
    reward, reward_weights = differences[included], weights[included]
    rng = np.random.default_rng(bootstrap_seed)
    if len(reward):
        boot = np.empty(n_bootstrap)
        for i in range(n_bootstrap):
            rows = rng.integers(len(reward), size=len(reward))
            boot[i] = np.average(reward[rows], weights=reward_weights[rows])
        lcb = float(np.quantile(boot, alpha))
        mean = float(np.average(reward, weights=reward_weights))
    else:
        # No eligible comparison provides evidence to dethrone the king.
        mean = lcb = 0.0
    accepted = lcb > delta_threshold
    result = {"accepted": accepted, "verdict": "challenger" if accepted else "king",
            "mu_hat": mean, "lcb": lcb, "delta_threshold": delta_threshold,
            "delta": delta_threshold, "alpha": alpha, "n_bootstrap": n_bootstrap,
            "n_sequences": len(k), "scoring_policy": policy,
            "loss_unit": "bits/byte", "aggregation": "byte-weighted",
            "bootstrap_unit": "whole-document", "retention_gates": False,
            "avg_king_loss": float(np.average(k, weights=weights)),
            "avg_challenger_loss": float(np.average(c, weights=weights)),
            "timestamp": datetime.now(UTC).isoformat()}
    if policy != RAW_BPB_POLICY_VERSION:
        result["avg_reference_loss"] = float(np.average(r, weights=weights))
    if policy != LEGACY_POLICY_VERSION:
        result.update(n_scoring_sequences=int(included.sum()),
                      n_skipped_sequences=int((~included).sum()),
                      scoring_bytes=int(reward_weights.sum()),
                      skipped_bytes=int(weights[~included].sum()),
                      sample_filter="none" if policy == RAW_BPB_POLICY_VERSION else "exclude-both-zero-deficits")
    return result
