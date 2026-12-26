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


# ---------------------------------------------------------------------------
# Tempo-integrated block-weighted accumulator & tempo timing tests
# ---------------------------------------------------------------------------


def test_tempo_accumulator_piecewise_constant_and_burn(tmp_path: Path) -> None:
    from teutonic_m1.stream.state_db import StreamStateDB
    from teutonic_m1.stream.weights import (
        compute_window_average_weights,
        instantaneous_share_vector,
    )

    with StreamStateDB(tmp_path / "acc.db") as db:
        # Cold start mid-tempo at block 1000 (tempo 360, start=900, end=1260)
        # Blocks 1000..1010 (10 blocks): all burn (UID 0 = 1.0)
        p0 = instantaneous_share_vector({}, burn_uid=0)
        assert p0 == {0: 1.0}
        w = db.accumulate_weight_window(
            tempo_start_block=900, tempo_end_block=1260, tempo=360,
            current_block=1000, current_shares=p0,
        )
        assert w["total_blocks"] == 0
        assert w["last_accumulated_block"] == 1000

        # At block 1010, UID 10 takes 100% -> credits 10 blocks to p0 ({0: 1.0})
        p1 = instantaneous_share_vector({10: 1.0}, burn_uid=0)
        w = db.accumulate_weight_window(
            tempo_start_block=900, tempo_end_block=1260, tempo=360,
            current_block=1010, current_shares=p1,
        )
        assert w["total_blocks"] == 10
        assert math.isclose(w["accumulated"][0], 10.0)

        # At block 1040 (+30 blocks), UID 10=0.25, UID 20=0.75 -> credits 30 blocks to {10: 1.0}
        p2 = instantaneous_share_vector({10: 0.25, 20: 0.75}, burn_uid=0)
        w = db.accumulate_weight_window(
            tempo_start_block=900, tempo_end_block=1260, tempo=360,
            current_block=1040, current_shares=p2,
        )
        assert w["total_blocks"] == 40
        assert math.isclose(w["accumulated"][0], 10.0)
        assert math.isclose(w["accumulated"][10], 30.0)

        # At block 1100 (+60 blocks), finalize interval for p2
        w = db.accumulate_weight_window(
            tempo_start_block=900, tempo_end_block=1260, tempo=360,
            current_block=1100, current_shares=p2,
        )
        assert w["total_blocks"] == 100
        # Expected averages over 100 blocks:
        # UID 0: 10 / 100 = 0.10
        # UID 10: (30 + 60*0.25) / 100 = 45 / 100 = 0.45
        # UID 20: (60*0.75) / 100 = 45 / 100 = 0.45
        avg, dests, w_u16 = compute_window_average_weights(
            w["accumulated"], w["total_blocks"], burn_uid=0
        )
        assert math.isclose(avg[0], 0.10, rel_tol=1e-9)
        assert math.isclose(avg[10], 0.45, rel_tol=1e-9)
        assert math.isclose(avg[20], 0.45, rel_tol=1e-9)
        assert dests == [0, 10, 20]
        assert sum(w_u16) == 65535
        # Check u16 proportions match 10% burn, 45% UID 10, 45% UID 20
        assert abs(w_u16[0] / 65535 - 0.10) < 1e-3
        assert abs(w_u16[1] / 65535 - 0.45) < 1e-3
        assert abs(w_u16[2] / 65535 - 0.45) < 1e-3


def test_tempo_accumulator_restart_idempotency_and_boundary_reset(tmp_path: Path) -> None:
    from teutonic_m1.stream.state_db import StreamStateDB
    from teutonic_m1.stream.weights import compute_window_average_weights

    db_path = tmp_path / "restart.db"
    with StreamStateDB(db_path) as db:
        db.accumulate_weight_window(
            tempo_start_block=1000, tempo_end_block=1360, tempo=360,
            current_block=1000, current_shares={1: 1.0},
        )
        db.accumulate_weight_window(
            tempo_start_block=1000, tempo_end_block=1360, tempo=360,
            current_block=1050, current_shares={2: 1.0},
        )
        # Idempotent same-block call + stale block call must not double-count
        w_same = db.accumulate_weight_window(
            tempo_start_block=1000, tempo_end_block=1360, tempo=360,
            current_block=1050, current_shares={2: 1.0},
        )
        w_stale = db.accumulate_weight_window(
            tempo_start_block=1000, tempo_end_block=1360, tempo=360,
            current_block=1040, current_shares={1: 1.0},
        )
        assert w_same["total_blocks"] == 50
        assert w_stale["total_blocks"] == 50

    # Simulate validator restart: reopen DB 50 blocks later at block 1100
    with StreamStateDB(db_path) as db:
        w = db.accumulate_weight_window(
            tempo_start_block=1000, tempo_end_block=1360, tempo=360,
            current_block=1100, current_shares={2: 1.0},
        )
        assert w["total_blocks"] == 100
        avg, _, _ = compute_window_average_weights(w["accumulated"], w["total_blocks"])
        assert math.isclose(avg[1], 0.5, rel_tol=1e-9)
        assert math.isclose(avg[2], 0.5, rel_tol=1e-9)

        # Cross tempo boundary: new tempo starts at 1360, observed at block 1362
        w_new = db.accumulate_weight_window(
            tempo_start_block=1360, tempo_end_block=1720, tempo=360,
            current_block=1362, current_shares={3: 1.0},
        )
        # Previous window closed cleanly up to 1360
        w_old = db.get_weight_window(1000)
        assert w_old is not None
        assert w_old["last_accumulated_block"] == 1360
        assert w_old["total_blocks"] == 360
        # New window reset and credited 2 boundary-crossing blocks (1360..1362) with prior share {2: 1.0}
        assert w_new["tempo_start_block"] == 1360
        assert w_new["total_blocks"] == 2
        assert math.isclose(w_new["accumulated"][2], 2.0)
        assert w_new["submitted_block"] is None


def test_tempo_weight_setter_timing_retry_rate_limit_and_restart(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from teutonic_m1.stream.chain import TempoStatus
    from teutonic_m1.stream.config import StreamConfig
    from teutonic_m1.stream.state_db import StreamStateDB
    from teutonic_m1.stream.weights import StreamWeightSetter

    class _FakeChain:
        def __init__(self) -> None:
            self.block = 1000
            self.tempo = 360
            self.last_epoch_block = 1000
            self.rate_limit_wait = 0
            self.fail_next = False
            self.submissions: list[tuple[int, dict[int, float]]] = []
            self.hk_map = {"hk1": 1, "hk2": 2}

        def fetch_metagraph(self, force: bool = False):
            return SimpleNamespace(hotkey_to_uid=dict(self.hk_map))

        def fetch_commit_burn_config(self):
            return SimpleNamespace(half_life=50, increase_mult=1.2)

        def current_block(self) -> int:
            return self.block

        def fetch_tempo_status(self) -> TempoStatus:
            bsls = max(0, self.block - self.last_epoch_block)
            rem = max(0, self.tempo - bsls)
            return TempoStatus(
                netuid=3,
                current_block=self.block,
                tempo=self.tempo,
                last_epoch_block=self.last_epoch_block,
                blocks_since_last_step=bsls,
                next_epoch_block=self.last_epoch_block + self.tempo,
                blocks_until_next_epoch=rem,
            )

        def weights_rate_limit_wait_blocks(self, hotkey_ss58: str) -> tuple[int, int]:
            return (self.rate_limit_wait, self.block + self.rate_limit_wait)

        def set_normalized_weights(self, *, keypair, normalized_weights, burn_uid, version_key, use_mechanism_weights, dry_run):
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("rpc timeout")
            self.submissions.append((self.block, dict(normalized_weights)))
            return {
                "is_success": True,
                "extrinsic_hash": f"0xtx_{self.block}",
                "dests": sorted(normalized_weights.keys()),
                "weights": [65535 // max(1, len(normalized_weights))] * len(normalized_weights),
            }

    class _FakeR2:
        def __init__(self) -> None:
            self.payloads: list[dict] = []

        def publish_weights_window(self, payload):
            self.payloads.append(dict(payload))

    cfg = StreamConfig(
        work_dir=tmp_path,
        enable_live_weights=True,
        weights_close_margin_blocks=15,
    )
    chain = _FakeChain()
    r2 = _FakeR2()
    kp = SimpleNamespace(ss58_address="5Validator")

    def _seed_score(db: StreamStateDB, seq: int, uid: int, hk: str, delta: float) -> None:
        db._conn.execute(
            """
            INSERT INTO stream_updates (
                seq, prev_head_hash, head_hash, uid, hotkey, block_number, extrinsic_index,
                commit_timestamp_utc, update_sha256, public_key, local_path, base_head_seq,
                norm_cap_ratio, tensor_scales_hex_json, norm_capped_count, checkpoint_snap, applied_at_utc
            ) VALUES (?, 'p', 'h', ?, ?, ?, 0, '2026-12-26T20:00:00Z', 'sha', 'pk', '', 0, 0.01, '{}', 0, 0, '2026-12-26T20:00:00Z')
            """,
            (seq, uid, hk, chain.block),
        )
        db._conn.execute(
            """
            INSERT INTO stream_scores (
                seq, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash, n_seqs, total_tokens,
                loss_before, loss_after, delta_loss, se, per_seq_json, eval_seconds, scored_at_utc,
                king_seq, crowned
            ) VALUES (?, ?, ?, 0, 's', 1, '0x1', 32, 65536, 10.0, ?, ?, 0.0, '[]', 1.0, '2026-12-26T20:00:00Z', 0, 1)
            """,
            (seq, uid, hk, 10.0 - delta, delta),
        )
        db.set_meta("head_seq", str(seq))

    db_path = tmp_path / "tempo.db"
    with StreamStateDB(db_path) as db:
        _seed_score(db, 1, 1, "hk1", 1.0)
        setter = StreamWeightSetter(cfg, db, chain_client=chain, keypair=kp)

        # 1. Start of tempo (block 1000, rem=360): must NOT submit
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert res["reason"] == "not_due"
        assert len(chain.submissions) == 0
        assert len(r2.payloads) == 1

        # 2. Mid-tempo (block 1180, rem=180): UID 2 joins equally -> still must NOT submit
        chain.block = 1180
        _seed_score(db, 2, 2, "hk2", 1.0)
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert len(chain.submissions) == 0

        # 3. Close window (block 1345, rem=15), but rate-limited -> defer
        chain.block = 1345
        chain.rate_limit_wait = 3
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert res.get("skipped_rate_limit") is True
        assert len(chain.submissions) == 0

        # 4. Rate limit clears at block 1348 (rem=12), first attempt fails -> must retry, not mark submitted
        chain.block = 1348
        chain.rate_limit_wait = 0
        chain.fail_next = True
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert len(chain.submissions) == 0

        # 5. Retry at block 1350 (rem=10) -> succeeds!
        chain.block = 1350
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is True
        assert len(chain.submissions) == 1
        sub_blk, sub_w = chain.submissions[0]
        assert sub_blk == 1350
        # Over blocks 1000..1180 (180 blks): hk1=1.0
        # Over blocks 1180..1350 (170 blks): hk1 has decay 2^(-1/23) vs hk2=1.0 -> both positive, hk1 > 0.5 overall
        assert sub_w[1] > 0.70 and sub_w[2] > 0.20 and math.isclose(sub_w[1] + sub_w[2], 1.0, rel_tol=1e-6)

        # 6. Subsequent tick in same tempo (block 1355, rem=5) -> must NOT re-submit
        chain.block = 1355
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert res["reason"] == "already_submitted"
        assert len(chain.submissions) == 1

    # 7. Restart in same tempo (block 1356, rem=4) -> still must NOT re-submit
    with StreamStateDB(db_path) as db:
        setter = StreamWeightSetter(cfg, db, chain_client=chain, keypair=kp)
        chain.block = 1356
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert res["reason"] == "already_submitted"
        assert len(chain.submissions) == 1

        # 8. Next tempo boundary crossed (last_epoch_block=1360, block=1361) -> reset, no submit yet
        chain.last_epoch_block = 1360
        chain.block = 1361
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False
        assert res["reason"] == "not_due"
        assert res["window"]["tempo_start_block"] == 1360

        # 9. End of next tempo (block 1706, rem=14) -> submits again!
        chain.block = 1706
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is True
        assert len(chain.submissions) == 2

        # 10. Next tempo (start 1720) accumulates, but the loop stalls through its close margin
        chain.last_epoch_block = 1720
        chain.block = 1725
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False and res["reason"] == "not_due"

        # 11. First tick after rollover (start 2080): the missed 1720 window is submitted late
        chain.last_epoch_block = 2080
        chain.block = 2090
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is True
        assert len(chain.submissions) == 3
        assert db.get_weight_window(1720)["submitted_block"] == 2090
        assert db.get_weight_window(2080)["submitted_block"] is None

        # 12. Late window is not re-submitted; current window waits for its own close
        chain.block = 2095
        res = setter.step_tempo_weights(r2_publisher=r2)
        assert res["submitted"] is False and res["reason"] == "not_due"
        assert len(chain.submissions) == 3
