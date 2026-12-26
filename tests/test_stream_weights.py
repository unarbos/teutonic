"""Tests for decaying-sum scoring, Sybil invariance, UID 0 burn, and single-signer guards (Section 13.4)."""

from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path

import pytest

from teutonic_m1.stream.weights import (
    applied_update_ordinal,
    SingleSignerError,
    SingleSignerGuard,
    compute_decayed_scores,
    compute_stream_weights,
)


def _iso(ts: float) -> str:
    return (
        _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def test_decaying_sum_half_life_in_updates_and_negatives() -> None:
    h_u = 6.0

    rows = [
        # Miner A: +0.10 at the head (seq 12), +0.20 exactly 1 half-life (6 updates) earlier -> 0.10 + 0.10 = 0.20
        {"seq": 12, "hotkey": "hkA", "delta_loss": 0.10, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 6, "hotkey": "hkA", "delta_loss": 0.20, "commit_timestamp_utc": _iso(1_700_000_000.0)},
        # Miner B: +0.10 and -0.05 at the head -> 0.05
        {"seq": 12, "hotkey": "hkB", "delta_loss": 0.10, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 11, "hotkey": "hkB", "delta_loss": -0.05, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        # Miner C: +0.02 and -0.10 -> -0.08 (floored to 0)
        {"seq": 10, "hotkey": "hkC", "delta_loss": 0.02, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 9, "hotkey": "hkC", "delta_loss": -0.10, "commit_timestamp_utc": _iso(1_800_000_000.0)},
    ]
    hk_to_uid = {"hkA": 1, "hkB": 2, "hkC": 3}

    decayed, norm, dests, weights_u16 = compute_stream_weights(
        rows, hk_to_uid, head_seq=12, pay_half_life_updates=h_u
    )

    assert math.isclose(decayed["hkA"], 0.20, rel_tol=1e-9)
    # hkB's -0.05 is one update old: -0.05 * 2^(-1/6)
    assert math.isclose(decayed["hkB"], 0.10 - 0.05 * 2 ** (-1 / 6), rel_tol=1e-9)
    assert decayed["hkC"] < 0.0
    assert 3 not in norm
    assert math.isclose(sum(norm.values()), 1.0, rel_tol=1e-12)
    assert set(dests) == {1, 2}
    assert sum(weights_u16) == 65535


def test_pay_decay_ignores_wall_clock_and_default_is_50() -> None:
    rows = [
        {"seq": 1, "hotkey": "hkA", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1_000_000_000.0)},
        {"seq": 51, "hotkey": "hkB", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1_800_000_000.0)},
    ]
    hk = {"hkA": 1, "hkB": 2}
    # Default half-life is 50 applied updates: A is 50 updates old -> weight 0.5.
    d1 = compute_decayed_scores(rows, head_seq=51, now_ts=1_800_000_000.0)
    assert math.isclose(d1["hkA"], 0.5, rel_tol=1e-12)
    # Wall-clock time does not matter: same result years later.
    d2 = compute_decayed_scores(rows, head_seq=51, now_ts=1_900_000_000.0)
    assert d1 == d2
    # An unscored newer head still ages older updates.
    d3 = compute_decayed_scores(rows, head_seq=101)
    assert math.isclose(d3["hkA"], 0.25, rel_tol=1e-12)
    _, norm, _, _ = compute_stream_weights(rows, hk, head_seq=51)
    assert math.isclose(norm[1], 1 / 3, rel_tol=1e-12)


def test_reset_entries_do_not_count_as_updates() -> None:
    # Log: updates 1..5, reset at seq 6, updates 7..10. Head seq 10 -> 9 applied updates.
    rows = [{"seq": 5, "hotkey": "hkA", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1.0)}]
    with_reset = compute_decayed_scores(rows, head_seq=10, reset_seqs=[6], pay_half_life_updates=4.0)
    # n_i = 5, N = 10 - 1 = 9, age = 4 updates = one half-life.
    assert math.isclose(with_reset["hkA"], 0.5, rel_tol=1e-12)
    without = compute_decayed_scores(rows, head_seq=10, pay_half_life_updates=4.0)
    assert math.isclose(without["hkA"], 2 ** (-5 / 4), rel_tol=1e-12)
    assert applied_update_ordinal(10, [6]) == 9
    assert applied_update_ordinal(6, [6]) == 5


def test_lookback_cutoff_in_updates() -> None:
    rows = [
        {"seq": 1, "hotkey": "hkOld", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1.0)},
        {"seq": 100, "hotkey": "hkNew", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1.0)},
    ]
    # lookback = 16 half-lives * 6 updates = 96 updates; hkOld is 99 updates old -> dropped.
    scores = compute_decayed_scores(rows, head_seq=100, pay_half_life_updates=6.0, lookback_half_lives=16.0)
    assert "hkOld" not in scores
    assert math.isclose(scores["hkNew"], 1.0, rel_tol=1e-12)


def test_sybil_invariance() -> None:
    base_updates = [
        (0.04, 30),
        (0.06, 20),
        (0.02, 10),
    ]
    rows_single = [
        {"seq": q, "hotkey": "hkMiner", "delta_loss": d, "commit_timestamp_utc": _iso(1.0)}
        for d, q in base_updates
    ] + [{"seq": 29, "hotkey": "hkOther", "delta_loss": 0.10, "commit_timestamp_utc": _iso(1.0)}]

    rows_sybil = [
        {"seq": q, "hotkey": f"hkSybil{i}", "delta_loss": d, "commit_timestamp_utc": _iso(1.0)}
        for i, (d, q) in enumerate(base_updates)
    ] + [{"seq": 29, "hotkey": "hkOther", "delta_loss": 0.10, "commit_timestamp_utc": _iso(1.0)}]

    _, norm_single, _, _ = compute_stream_weights(
        rows_single, {"hkMiner": 10, "hkOther": 20}, head_seq=30
    )
    _, norm_sybil, _, _ = compute_stream_weights(
        rows_sybil,
        {"hkSybil0": 10, "hkSybil1": 11, "hkSybil2": 12, "hkOther": 20},
        head_seq=30,
    )

    combined_sybil = norm_sybil[10] + norm_sybil[11] + norm_sybil[12]
    assert math.isclose(norm_single[10], combined_sybil, rel_tol=1e-12)
    assert math.isclose(norm_single[20], norm_sybil[20], rel_tol=1e-12)


def test_all_nonpositive_burns_100_percent_to_uid_0() -> None:
    rows = [
        {"seq": 1, "hotkey": "hkA", "delta_loss": -0.03, "commit_timestamp_utc": _iso(1.0)},
        {"seq": 2, "hotkey": "hkB", "delta_loss": 0.0, "commit_timestamp_utc": _iso(1.0)},
    ]
    _, norm, dests, weights_u16 = compute_stream_weights(
        rows, {"hkA": 5, "hkB": 6}, head_seq=2
    )
    assert norm == {}
    assert dests == [0]
    assert weights_u16 == [65535]


def test_deregistered_hotkey_ignored() -> None:
    rows = [
        {"seq": 3, "hotkey": "hkGone", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1.0)},
        {"seq": 3, "hotkey": "hkLive", "delta_loss": 0.1, "commit_timestamp_utc": _iso(1.0)},
    ]
    scores = compute_decayed_scores(rows, head_seq=3, registered_hotkeys={"hkLive": 7})
    assert "hkGone" not in scores
    assert math.isclose(scores["hkLive"], 0.1, rel_tol=1e-12)


def test_single_signer_guards(tmp_path: Path) -> None:
    lock_path = tmp_path / "signer.lock"

    class _FakeChain:
        def __init__(self, cur_blk: int, last_upd: int) -> None:
            self._cur = cur_blk
            self._last = last_upd

        def current_block(self) -> int:
            return self._cur

        def get_last_update_block(self, hk: str) -> int:
            return self._last

    # 1. Dry-run bypasses locks & checks
    g_dry = SingleSignerGuard(
        lock_path=lock_path,
        hotkey_ss58="5Ftest",
        enable_live_weights=False,
        chain_client=_FakeChain(1000, 990),
    )
    g_dry.acquire()
    g_dry.release()

    # 2. Recent LastUpdate without --confirm-cutover aborts
    g_recent = SingleSignerGuard(
        lock_path=lock_path,
        hotkey_ss58="5Ftest",
        enable_live_weights=True,
        confirm_cutover=False,
        cutover_guard_blocks=600,
        chain_client=_FakeChain(1000, 900),
    )
    with pytest.raises(SingleSignerError, match="confirm-cutover"):
        g_recent.acquire()

    # 3. With --confirm-cutover, acquires lock; second concurrent guard fails on flock
    g1 = SingleSignerGuard(
        lock_path=lock_path,
        hotkey_ss58="5Ftest",
        enable_live_weights=True,
        confirm_cutover=True,
        chain_client=_FakeChain(1000, 900),
    )
    g1.acquire()
    try:
        g2 = SingleSignerGuard(
            lock_path=lock_path,
            hotkey_ss58="5Ftest",
            enable_live_weights=True,
            confirm_cutover=True,
            chain_client=_FakeChain(1000, 900),
        )
        with pytest.raises(SingleSignerError, match="signer lock"):
            g2.acquire()
    finally:
        g1.release()
