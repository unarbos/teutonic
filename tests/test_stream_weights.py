"""Tests for decaying-sum scoring, Sybil invariance, UID 0 burn, and single-signer guards (Section 13.4)."""

from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path

import pytest

from teutonic_m1.stream.weights import (
    applied_update_ordinal,
    compute_update_credit,
    pay_half_life_from_burn,
    resolve_pay_half_life_updates,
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


def test_decaying_sum_half_life_in_updates_and_credit_rule() -> None:
    h_u = 6.0

    rows = [
        # Miner A: +0.10 (se=0.01 -> credit=0.08) at seq 12, +0.20 (se=0 -> credit=0.20) 1 half-life earlier -> 0.08 + 0.10 = 0.18
        {"seq": 12, "hotkey": "hkA", "delta_loss": 0.10, "se": 0.01, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 6, "hotkey": "hkA", "delta_loss": 0.20, "se": 0.0, "commit_timestamp_utc": _iso(1_700_000_000.0)},
        # Miner B: +0.10 (se=0 -> credit=0.10) and -0.05 (credit=0) -> 0.10
        {"seq": 12, "hotkey": "hkB", "delta_loss": 0.10, "se": 0.0, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 11, "hotkey": "hkB", "delta_loss": -0.05, "se": 0.0, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        # Miner C: +0.02 with se=0.015 -> delta - 2*se = -0.01 -> credit=0; and -0.10 -> credit=0
        {"seq": 10, "hotkey": "hkC", "delta_loss": 0.02, "se": 0.015, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 9, "hotkey": "hkC", "delta_loss": -0.10, "se": 0.0, "commit_timestamp_utc": _iso(1_800_000_000.0)},
    ]
    hk_to_uid = {"hkA": 1, "hkB": 2, "hkC": 3}

    decayed, norm, dests, weights_u16 = compute_stream_weights(
        rows, hk_to_uid, head_seq=12, pay_half_life_updates=h_u
    )

    assert math.isclose(compute_update_credit(0.10, 0.01), 0.08, rel_tol=1e-12)
    assert compute_update_credit(0.02, 0.015) == 0.0
    assert math.isclose(decayed["hkA"], 0.18, rel_tol=1e-9)
    assert math.isclose(decayed["hkB"], 0.10, rel_tol=1e-9)
    assert decayed["hkC"] == 0.0
    assert 3 not in norm
    assert math.isclose(sum(norm.values()), 1.0, rel_tol=1e-12)
    assert set(dests) == {1, 2}
    assert sum(weights_u16) == 65535


def test_voided_seqs_excluded_from_pay() -> None:
    rows = [
        {"seq": 26, "hotkey": "hkGood", "delta_loss": 0.12, "se": 0.003, "commit_timestamp_utc": _iso(1_800_000_000.0)},
        {"seq": 28, "hotkey": "hkExploit", "delta_loss": 0.43, "se": 0.01, "commit_timestamp_utc": _iso(1_800_000_000.0)},
    ]
    hk_to_uid = {"hkGood": 273, "hkExploit": 1251}
    decayed, norm, dests, _ = compute_stream_weights(
        rows, hk_to_uid, head_seq=28, voided_seqs={28}
    )
    assert "hkExploit" not in decayed
    assert 1251 not in norm
    assert dests == [273]


def test_pay_decay_ignores_wall_clock_and_default_is_50() -> None:
    rows = [
        {"seq": 1, "hotkey": "hkA", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1_000_000_000.0)},
        {"seq": 51, "hotkey": "hkB", "delta_loss": 1.0, "commit_timestamp_utc": _iso(1_800_000_000.0)},
    ]
    hk = {"hkA": 1, "hkB": 2}
    # With a 50-update half-life, A is 50 updates old -> weight 0.5.
    d1 = compute_decayed_scores(rows, head_seq=51, now_ts=1_800_000_000.0, pay_half_life_updates=50.0)
    assert math.isclose(d1["hkA"], 0.5, rel_tol=1e-12)
    # Wall-clock time does not matter: same result years later.
    d2 = compute_decayed_scores(rows, head_seq=51, now_ts=1_900_000_000.0, pay_half_life_updates=50.0)
    assert d1 == d2
    # An unscored newer head still ages older updates.
    d3 = compute_decayed_scores(rows, head_seq=101, pay_half_life_updates=50.0)
    assert math.isclose(d3["hkA"], 0.25, rel_tol=1e-12)
    _, norm, _, _ = compute_stream_weights(rows, hk, head_seq=51, pay_half_life_updates=50.0)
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


class _Burn:
    def __init__(self, half_life: int, increase_mult: float) -> None:
        self.half_life = half_life
        self.increase_mult = increase_mult


class _Chain:
    def __init__(self, burn=None, fail: bool = False) -> None:
        self.burn = burn
        self.fail = fail
        self.calls = 0

    def fetch_commit_burn_config(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("rpc down")
        return self.burn


def test_pay_half_life_from_burn_target_rate() -> None:
    # half_life=50 blocks, increase_mult=1.2 -> 300 / (50 * log2(1.2)) = 22.84 -> 23
    assert pay_half_life_from_burn(50, 1.2) == 23
    # Retuning the burn retunes pay: slower burn decay -> fewer target commits per hour.
    assert pay_half_life_from_burn(100, 1.2) == 11
    assert pay_half_life_from_burn(25, 1.2) == 46
    with pytest.raises(ValueError):
        pay_half_life_from_burn(50, 1.0)
    with pytest.raises(ValueError):
        pay_half_life_from_burn(0, 1.2)


def test_resolve_pay_half_life_live_then_last_known(tmp_path: Path) -> None:
    from teutonic_m1.stream.state_db import StreamStateDB

    with StreamStateDB(tmp_path / "s.db") as db:
        # Nothing known yet -> fallback default 23.
        assert resolve_pay_half_life_updates(db, None) == (23.0, "default")
        # Live read.
        chain = _Chain(_Burn(50, 1.2))
        assert resolve_pay_half_life_updates(db, chain) == (23.0, "chain")
        assert chain.calls == 1
        # Chain fails -> last known live value.
        assert resolve_pay_half_life_updates(db, _Chain(fail=True)) == (23.0, "last_known")
        # Burn retuned on chain -> new half-life, stored.
        assert resolve_pay_half_life_updates(db, _Chain(_Burn(100, 1.2))) == (11.0, "chain")
        assert resolve_pay_half_life_updates(db, None) == (11.0, "last_known")
        # Explicit override wins.
        assert resolve_pay_half_life_updates(db, _Chain(_Burn(50, 1.2)), override=40) == (40.0, "override")
