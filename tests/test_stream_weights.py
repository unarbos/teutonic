"""Tests for decaying-sum scoring, Sybil invariance, UID 0 burn, and single-signer guards (Section 13.4)."""

from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path

import pytest

from teutonic_m1.stream.weights import (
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


def test_decaying_sum_half_life_and_negatives() -> None:
    t_now = 1_800_000_000.0
    h_hours = 6.0
    h_sec = h_hours * 3600.0

    rows = [
        # Miner A: +0.10 right now, +0.20 exactly 1 half-life ago -> 0.10 + 0.10 = 0.20
        {"hotkey": "hkA", "delta_loss": 0.10, "commit_timestamp_utc": _iso(t_now)},
        {"hotkey": "hkA", "delta_loss": 0.20, "commit_timestamp_utc": _iso(t_now - h_sec)},
        # Miner B: +0.10 right now, -0.05 right now -> 0.05
        {"hotkey": "hkB", "delta_loss": 0.10, "commit_timestamp_utc": _iso(t_now)},
        {"hotkey": "hkB", "delta_loss": -0.05, "commit_timestamp_utc": _iso(t_now)},
        # Miner C: +0.02 right now, -0.10 right now -> -0.08 (floored to 0)
        {"hotkey": "hkC", "delta_loss": 0.02, "commit_timestamp_utc": _iso(t_now)},
        {"hotkey": "hkC", "delta_loss": -0.10, "commit_timestamp_utc": _iso(t_now)},
    ]
    hk_to_uid = {"hkA": 1, "hkB": 2, "hkC": 3}

    decayed, norm, dests, weights_u16 = compute_stream_weights(
        rows, hk_to_uid, now_ts=t_now, half_life_hours=h_hours
    )

    assert math.isclose(decayed["hkA"], 0.20, rel_tol=1e-9)
    assert math.isclose(decayed["hkB"], 0.05, rel_tol=1e-9)
    assert math.isclose(decayed["hkC"], -0.08, rel_tol=1e-9)

    assert math.isclose(norm[1], 0.80, rel_tol=1e-9)
    assert math.isclose(norm[2], 0.20, rel_tol=1e-9)
    assert 3 not in norm
    assert dests == [1, 2]
    assert sum(weights_u16) == 65535


def test_sybil_invariance() -> None:
    t_now = 1_800_000_000.0
    h_hours = 6.0

    # Single hotkey with 3 updates + competitor hkOther
    base_updates = [
        (0.04, t_now - 300),
        (0.06, t_now - 3600),
        (0.02, t_now - 7200),
    ]
    rows_single = [
        {"hotkey": "hkMiner", "delta_loss": d, "commit_timestamp_utc": _iso(ts)}
        for d, ts in base_updates
    ] + [{"hotkey": "hkOther", "delta_loss": 0.10, "commit_timestamp_utc": _iso(t_now - 600)}]

    # Split same 3 updates across 3 Sybil hotkeys
    rows_sybil = [
        {"hotkey": f"hkSybil{i}", "delta_loss": d, "commit_timestamp_utc": _iso(ts)}
        for i, (d, ts) in enumerate(base_updates)
    ] + [{"hotkey": "hkOther", "delta_loss": 0.10, "commit_timestamp_utc": _iso(t_now - 600)}]

    _, norm_single, _, _ = compute_stream_weights(
        rows_single, {"hkMiner": 10, "hkOther": 20}, now_ts=t_now, half_life_hours=h_hours
    )
    _, norm_sybil, _, _ = compute_stream_weights(
        rows_sybil,
        {"hkSybil0": 10, "hkSybil1": 11, "hkSybil2": 12, "hkOther": 20},
        now_ts=t_now,
        half_life_hours=h_hours,
    )

    combined_sybil = norm_sybil[10] + norm_sybil[11] + norm_sybil[12]
    assert math.isclose(norm_single[10], combined_sybil, rel_tol=1e-12)
    assert math.isclose(norm_single[20], norm_sybil[20], rel_tol=1e-12)


def test_all_nonpositive_burns_100_percent_to_uid_0() -> None:
    t_now = 1_800_000_000.0
    rows = [
        {"hotkey": "hkA", "delta_loss": -0.03, "commit_timestamp_utc": _iso(t_now)},
        {"hotkey": "hkB", "delta_loss": 0.0, "commit_timestamp_utc": _iso(t_now)},
    ]
    _, norm, dests, weights_u16 = compute_stream_weights(
        rows, {"hkA": 5, "hkB": 6}, now_ts=t_now, half_life_hours=6.0
    )
    assert norm == {}
    assert dests == [0]
    assert weights_u16 == [65535]


def test_deregistered_hotkey_ignored() -> None:
    t_now = 1_800_000_000.0
    rows = [
        {"hotkey": "hkGone", "delta_loss": 1.0, "commit_timestamp_utc": _iso(t_now)},
        {"hotkey": "hkLive", "delta_loss": 0.1, "commit_timestamp_utc": _iso(t_now)},
    ]
    scores = compute_decayed_scores(rows, now_ts=t_now, registered_hotkeys={"hkLive": 7})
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
