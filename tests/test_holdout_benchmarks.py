"""Unit tests for SN3 Mechanism 1 holdout benchmarks."""

from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path

import pytest

from teutonic_m1.benchmarks.runner import (
    inspect_submission_window,
    parse_epoch_from_checkpoint_path,
)
from teutonic_m1.benchmarks.scorer import (
    BenchmarkAbortedError,
    VLLMPoolScorer,
    aggregate_mc_scores,
    compute_continuation_start,
    prepare_mc_requests,
    score_ppl_from_logliks,
)
from teutonic_m1.benchmarks.store import (
    SITE_BENCHMARKS_KEY,
    SiteBenchmarksPublisher,
    build_benchmarks_payload,
    compute_deltas,
    record_baseline,
    record_live_run,
)


def test_continuation_start_exact_and_bpe_boundary():
    assert compute_continuation_start([10, 20, 30], [10, 20, 30, 40, 50]) == 3
    # BPE merge changes last token of context
    assert compute_continuation_start([10, 20, 30], [10, 20, 99, 50]) == 2
    # Degenerate identical sequence falls back to final token
    assert compute_continuation_start([10, 20], [10, 20]) == 1


def test_prepare_and_aggregate_mc_scores():
    examples = [
        {"context": "Q1:", "choices": [" a", " bbbb"], "gold": 0},
        {"context": "Q2:", "choices": [" x", " yyyy"], "gold": 1},
    ]
    # Simple byte encoder
    enc = lambda s: [ord(c) for c in s]
    seqs, starts, idx_map = prepare_mc_requests(examples, enc, max_seq_len=64)
    assert len(seqs) == 4
    assert all(1 <= st < len(s) for st, s in zip(starts, seqs))
    # For ex 0: choice 0 len=2 ll=-1.0 (-0.5/ch), choice 1 len=5 ll=-2.0 (-0.4/ch)
    #   raw picks 0 (gold=0, correct), norm picks 1 (incorrect)
    # For ex 1: choice 0 len=2 ll=-3.0 (-1.5/ch), choice 1 len=5 ll=-2.5 (-0.5/ch)
    #   raw picks 1 (gold=1, correct), norm picks 1 (correct)
    res = aggregate_mc_scores(examples, [-1.0, -2.0, -3.0, -2.5], idx_map)
    assert res["acc"] == 1.0
    assert res["acc_norm"] == 0.5
    assert res["n"] == 2


def test_score_ppl_from_logliks():
    seqs = [[1, 2, 3, 4], [5, 6, 7, 8]]  # 3 + 3 = 6 scored tokens
    lls = [-3.0, -6.0]  # sum nll = 9.0, mean_nll = 1.5
    res = score_ppl_from_logliks(seqs, lls)
    assert res["n_tokens"] == 6
    assert math.isclose(res["mean_nll"], 1.5, rel_tol=1e-6)
    assert math.isclose(res["ppl"], math.exp(1.5), rel_tol=1e-5)


def test_vllm_scorer_aborts_before_request():
    scorer = VLLMPoolScorer(
        ["http://127.0.0.1:19999"],
        abort_check=lambda: "window closing soon",
    )
    try:
        with pytest.raises(BenchmarkAbortedError, match="window closing soon"):
            scorer.score_spans([[1, 2, 3]], [1])
    finally:
        scorer.close()


def test_history_store_deltas_and_publisher_guard(tmp_path: Path):
    hist_path = tmp_path / "benchmarks_history.json"
    base_scores = {
        "private_ppl": {"ppl": 20.0, "mean_nll": 2.9957, "bpb": 6.0},
        "hellaswag": {"acc_norm": 0.30, "acc": 0.28, "n": 1000},
        "arc_challenge": {"acc_norm": 0.25, "acc": 0.24, "n": 1172},
        "mmlu_5shot": {"acc": 0.25, "acc_norm": 0.25, "n": 1140},
    }
    live_scores = {
        "private_ppl": {"ppl": 14.5, "mean_nll": 2.6741, "bpb": 5.4},
        "hellaswag": {"acc_norm": 0.38, "acc": 0.35, "n": 1000},
        "arc_challenge": {"acc_norm": 0.31, "acc": 0.29, "n": 1172},
        "mmlu_5shot": {"acc": 0.33, "acc_norm": 0.33, "n": 1140},
    }
    record_baseline(hist_path, {"epoch": 0, "checkpoint": "epoch_0000", "scored_at": "2026-12-24T12:00:00+00:00", "scores": base_scores})
    hist = record_live_run(hist_path, {"epoch": 77, "checkpoint": "epoch_0077", "scored_at": "2026-12-24T16:00:00+00:00", "scores": live_scores})

    payload = build_benchmarks_payload(hist)
    assert payload["monitoring_only"] is True
    assert payload["baseline"]["epoch"] == 0
    assert payload["latest"]["epoch"] == 77
    assert payload["latest"]["deltas_vs_baseline"]["private_ppl"] == pytest.approx(-0.6)
    assert payload["latest"]["deltas_vs_baseline"]["hellaswag"] == pytest.approx(0.08)
    assert payload["latest"]["deltas_vs_baseline"]["arc_challenge"] == pytest.approx(0.06)
    assert payload["latest"]["deltas_vs_baseline"]["mmlu_5shot"] == pytest.approx(0.08)
    assert len(payload["history"]) == 2

    # Publisher must refuse any key other than mech1-benchmarks.json
    with pytest.raises(ValueError):
        SiteBenchmarksPublisher(
            bucket="teutonic-site",
            endpoint_url="https://example.invalid",
            access_key_id="k",
            secret_access_key="s",
            key="dashboard.json",
            s3_client=object(),
        )


def test_inspect_submission_window(tmp_path: Path):
    now_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
    dash = tmp_path / "mech1-dashboard.json"

    # Open window with 90 blocks left
    dash.write_text(json.dumps({
        "generated_at": now_iso,
        "pending": {"status": "collecting", "current_block": 1000, "cutoff_block": 1090},
        "eval_progress": {"status": "idle", "active_workers": 0},
    }), encoding="utf-8")
    ok, msg, _ = inspect_submission_window(dash, min_remaining_blocks=60)
    assert ok, msg

    # Closing soon (10 blocks left)
    dash.write_text(json.dumps({
        "generated_at": now_iso,
        "pending": {"status": "collecting", "current_block": 1080, "cutoff_block": 1090},
        "eval_progress": {"status": "idle", "active_workers": 0},
    }), encoding="utf-8")
    ok2, _, _ = inspect_submission_window(dash, min_remaining_blocks=25)
    assert not ok2

    # Validator actively evaluating
    dash.write_text(json.dumps({
        "generated_at": now_iso,
        "pending": {"status": "evaluating", "current_block": 1000, "cutoff_block": 1150},
        "eval_progress": {"status": "scoring", "active_workers": 8},
    }), encoding="utf-8")
    ok3, _, _ = inspect_submission_window(dash, min_remaining_blocks=25)
    assert not ok3

    assert parse_epoch_from_checkpoint_path("/root/validator_work/checkpoints/epoch_0077") == 77
