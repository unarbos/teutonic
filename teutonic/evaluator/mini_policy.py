"""Evaluation policies for the four Teutonic-mini channels."""

import math
from typing import NamedTuple

import numpy as np

from teutonic.evaluation.reference_policy import raw_bpb_verdict, reference_verdict

from teutonic.evaluation.mini_channels import MINI_BPB_THRESHOLD, POLICIES


class TokenizerSpec(NamedTuple):
    filename: str
    sha256: str
    eos: int


# Tokenizer artifact and EOS for each channel, independent of competitor weights.
TOKENIZERS = {
    1: TokenizerSpec(
        "tokenizer.json", "2fa69519ff1ee3ee55ac50927b00058e88b9eb90802fabaf3c6b05804601c53b", 1
    ),
    2: TokenizerSpec(
        "tokenizer.json", "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f", 1
    ),
    3: TokenizerSpec(
        "tiktoken.model", "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103", 163585
    ),
    4: TokenizerSpec(
        "tokenizer.json", "71e1168ef6233c01973f3b8b90abcd86236e146f7aee8da59655d2ca51afdb20", 151645
    ),
}
HORIZON_REPO = "IFM/K2-Horizon-7B"
HORIZON_REVISION = "981086dea5fece4134fc6b110ca1215d50c12a86"


def mini_verdict(
    channel_id,
    king_nll,
    challenger_nll,
    byte_counts,
    *,
    reference_nll=None,
    bootstrap_seed,
    n_bootstrap,
    alpha,
):
    if type(channel_id) is not int or channel_id not in POLICIES:
        raise ValueError("unknown mini channel")
    k, c, sizes = (np.asarray(x, dtype=np.float64) for x in (king_nll, challenger_nll, byte_counts))
    if (
        k.ndim != 1
        or not k.size
        or c.shape != k.shape
        or sizes.shape != k.shape
        or any(not np.isfinite(x).all() for x in (k, c, sizes))
        or (k < 0).any()
        or (c < 0).any()
        or (sizes < 1).any()
        or (sizes != np.floor(sizes)).any()
    ):
        raise ValueError("expected aligned document NLLs and positive byte counts")
    options = dict(bootstrap_seed=bootstrap_seed, n_bootstrap=n_bootstrap, alpha=alpha)
    rules = {}
    if channel_id in (1, 4):
        horizon = reference_verdict(
            k, c, reference_nll, sizes, delta_threshold=MINI_BPB_THRESHOLD, **options
        )
        rules["horizon_deficit"] = {
            key: horizon[key]
            for key in (
                "accepted",
                "mu_hat",
                "lcb",
                "delta_threshold",
                "n_scoring_sequences",
                "n_skipped_sequences",
            )
        }
    if channel_id in (2, 4):
        raw = raw_bpb_verdict(k, c, sizes, delta_threshold=MINI_BPB_THRESHOLD, **options)
        rules["raw_bpb"] = {
            key: raw[key] for key in ("accepted", "mu_hat", "lcb", "delta_threshold")
        }
    if channel_id in (3, 4):
        wins = int(np.count_nonzero(c < k))
        rules["document_wins"] = dict(
            accepted=5 * wins >= 3 * len(k),
            wins=wins,
            ties=int(np.count_nonzero(c == k)),
            documents=len(k),
            fraction=wins / len(k),
            required_fraction=0.6,
        )
    accepted = any(rule["accepted"] for rule in rules.values())
    denominator = math.log(2) * sizes.sum()
    return dict(
        channel_id=channel_id,
        scoring_policy=POLICIES[channel_id],
        tokenizer_sha256=TOKENIZERS[channel_id].sha256,
        verdict="challenger" if accepted else "king",
        accepted=accepted,
        rules=rules,
        n_sequences=len(k),
        avg_king_loss=float(k.sum() / denominator),
        avg_challenger_loss=float(c.sum() / denominator),
        loss_unit="bits/byte",
    )
