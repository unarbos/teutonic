"""Tests for UncheatableEval BPB scoring and private-holdout BPB backfill."""

from __future__ import annotations

import math

from teutonic_m1.benchmarks.store import BENCHMARK_DEFS, build_benchmarks_payload, compute_deltas
from teutonic_m1.benchmarks.uncheatable import (
    aggregate_uncheatable,
    prepare_uncheatable_requests,
)
from teutonic_m1.benchmarks.runner import add_private_ppl_bpb


def _ds():
    return {
        "prefix_token_id": 99,
        "chunk_size": 4,
        "docs": [
            {"category": "github_python", "domain": "code", "n_bytes": 10, "ids": [1, 2, 3]},
            {"category": "arxiv_cs", "domain": "papers", "n_bytes": 30, "ids": [4, 5, 6, 7, 8, 9]},
            {"category": "bbc_news", "domain": "news", "n_bytes": 20, "ids": [1, 1]},
        ],
    }


def test_prepare_uncheatable_requests_prefix_and_chunks():
    seqs, starts, doc_idx = prepare_uncheatable_requests(_ds())
    # doc 0: one chunk; doc 1: 6 tokens -> chunks of 4 and 2; doc 2: one chunk
    assert seqs == [[99, 1, 2, 3], [99, 4, 5, 6, 7], [99, 8, 9], [99, 1, 1]]
    assert starts == [1, 1, 1, 1]
    assert doc_idx == [0, 1, 1, 2]


def test_aggregate_uncheatable_bpb_overall_and_domains():
    ds = _ds()
    _, _, doc_idx = prepare_uncheatable_requests(ds)
    # per-sequence summed logprobs
    lls = [-math.log(2.0) * 5, -math.log(2.0) * 6, -math.log(2.0) * 3, -math.log(2.0) * 10]
    res = aggregate_uncheatable(ds, lls, doc_idx)
    # total bits = 24, total bytes = 60 -> 0.4
    assert math.isclose(res["bpb"], 0.4, rel_tol=1e-6)
    assert math.isclose(res["domains"]["code"]["bpb"], 5 / 10, rel_tol=1e-6)
    assert math.isclose(res["domains"]["papers"]["bpb"], 9 / 30, rel_tol=1e-6)
    assert math.isclose(res["domains"]["news"]["bpb"], 10 / 20, rel_tol=1e-6)
    assert res["n_bytes"] == 60
    assert res["n_docs"] == 3


def test_store_defs_primary_metrics():
    assert BENCHMARK_DEFS["private_ppl"]["metric"] == "bpb"
    assert BENCHMARK_DEFS["uncheatable_bpb"]["metric"] == "bpb"
    assert BENCHMARK_DEFS["uncheatable_bpb"]["higher_is_better"] is False
    deltas = compute_deltas(
        {"private_ppl": {"bpb": 1.2, "ppl": 50}, "uncheatable_bpb": {"bpb": 1.5}},
        {"private_ppl": {"bpb": 4.1, "ppl": 7e5}, "uncheatable_bpb": {"bpb": 9.0}},
    )
    assert deltas["private_ppl"] == -2.9
    assert deltas["uncheatable_bpb"] == -7.5
    payload = build_benchmarks_payload({"baseline": None, "runs": []})
    assert "uncheatable_bpb" in payload["benchmarks"]


def test_private_ppl_bpb_from_stored_nll(tmp_path):
    (tmp_path / "private_ppl_v1.bytes.json").write_text('{"n_scored_bytes": 1250331}')
    entry = {"ppl": 58.02186, "mean_nll": 4.0608, "n_tokens": 262016}
    add_private_ppl_bpb(entry, tmp_path)
    assert entry["n_bytes"] == 1250331
    assert math.isclose(entry["bpb"], 4.0608 * 262016 / (math.log(2.0) * 1250331), rel_tol=1e-5)
