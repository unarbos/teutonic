"""Tests for king-based scoring, crown rule, negation/duplicate resistance, FIFO scheduling, and resets."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pytest
import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import init_checkpoint
from teutonic_m1.storage.r2 import sha256_file
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    perform_stream_reset,
    recover_master_state,
)
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.dashboard import build_stream_dashboard
from teutonic_m1.stream.master import HashChainError
from teutonic_m1.stream.scorer import StreamScorerWorker
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import compute_stream_weights, compute_update_credit
from teutonic_m1.stream.wire import build_canonical_schema, encode_sparse_delta


class _FingerprintEvaluator:
    """Deterministic evaluator whose loss is a pure function of the synced fp32 weights.

    Maps each tensor state to a deterministic scalar loss via a fixed target vector on the
    first parameter, so exact weight equality yields bit-identical loss (delta == 0.0),
    and moving toward or away from target yields controllable positive/negative deltas.
    """

    def __init__(self, target_first_param: torch.Tensor) -> None:
        self._target = target_first_param.detach().clone().to(torch.float32)
        self._first_key: Optional[str] = None
        self._cur_loss: float = 0.0

    def sync_from_fp32(self, fp32_state: Mapping[str, torch.Tensor]) -> None:
        if self._first_key is None:
            self._first_key = sorted(fp32_state.keys())[0]
        w = fp32_state[self._first_key].detach().to(torch.float32)
        # MSE distance to target (scaled so small deltas produce clean, non-tiny loss shifts)
        self._cur_loss = float(torch.mean((w - self._target) ** 2).item() * 1e6)

    def evaluate_sequences(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        should_preempt: Optional[Any] = None,
    ) -> tuple[float, list[float], int]:
        n = len(token_sequences)
        per_seq = [self._cur_loss for _ in range(n)]
        total_tokens = sum(max(0, len(s) - 1) for s in token_sequences)
        return self._cur_loss, per_seq, total_tokens


def _make_delta_teu(
    schema: Any,
    first_key: str,
    delta_tensor: torch.Tensor,
    out_path: Path,
) -> tuple[Path, str]:
    deltas: dict[str, torch.Tensor] = {}
    for spec in schema.tensors:
        if spec.name == first_key:
            deltas[spec.name] = delta_tensor.detach().clone().to(torch.float32)
        else:
            deltas[spec.name] = torch.zeros(spec.shape, dtype=torch.float32)
    encode_sparse_delta(deltas, get_config("tiny"), out_path, chunk_size=schema.chunk_size, k=schema.k)
    return out_path, sha256_file(out_path)


def _setup_king_env(tmp_path: Path, *, num_scorers: int = 4):
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        work_dir=tmp_path / "val_work",
        norm_cap_ratio=1.0,  # generous so exact negation isn't asymmetrically norm-capped
        norm_cap_floor=1e6,
        checkpoint_interval_seconds=0.0,
        checkpoint_max_updates=None,
        min_hotkey_spacing_blocks=0,
        num_scorers=num_scorers,
        eval_seqs=4,
        eval_seq_len=16,
        scorer_patch_cache_size=32,
    )
    init_stream_genesis(cfg, start_block=1000, offline=True, seed=0)
    db = StreamStateDB(cfg.state_db_path)
    master = recover_master_state(cfg, db, device="cpu")
    schema = build_canonical_schema(get_config("tiny"), chunk_size=cfg.chunk_size, k=cfg.k)
    first_key = sorted(master.state.keys())[0]
    w0 = master.state[first_key].detach().clone().to(torch.float32)
    # Target is a fixed direction away from w0 on the first 16 elements (fits in k=16!)
    direction = torch.zeros_like(w0)
    direction.view(-1)[:16] = 0.01
    target = w0 + direction
    return cfg, db, master, schema, first_key, w0, direction, target


def _apply_commits(cfg: StreamConfig, db: StreamStateDB, master: Any, commits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for c in commits:
        db.record_block_commitments(c["block_number"], [c])
    engine = StreamApplyEngine(cfg, db, master)
    try:
        return engine.step_once(wait_prefetch=True)
    finally:
        engine.shutdown(wait=True)


def _commit(block: int, uid: int, hk: str, teu_path: Path, sha: str) -> dict[str, Any]:
    return {
        "block_number": block,
        "extrinsic_index": 1,
        "uid": uid,
        "hotkey": hk,
        "sha256_hex": sha,
        "object_key": str(teu_path),
        "commit_timestamp_utc": f"2026-12-26T20:{block % 60:02d}:00Z",
        "raw_payload": f"m1s:1:{sha}:{teu_path}",
    }


def _dummy_tokens(seq: int, seed: int, n_seqs: int, seq_len: int) -> list[list[int]]:
    return [[1 + ((i + j) % 100) for j in range(seq_len)] for i in range(n_seqs)]


def test_negation_exploit_earns_zero_credit(tmp_path: Path) -> None:
    """Seq 1 improves (crowned), seq 2 is bad (not crowned), seq 3 negates seq 2 -> scores 0 vs king=1."""
    cfg, db, master, schema, first_key, _, direction, target = _setup_king_env(tmp_path, num_scorers=1)

    good_delta = direction * 0.4
    bad_delta = -direction * 0.8
    neg_delta = -bad_delta  # exact negation of seq 2 -> restores head 1 weights!

    p1, s1 = _make_delta_teu(schema, first_key, good_delta, tmp_path / "u1.teu")
    p2, s2 = _make_delta_teu(schema, first_key, bad_delta, tmp_path / "u2.teu")
    p3, s3 = _make_delta_teu(schema, first_key, neg_delta, tmp_path / "u3.teu")

    applied = _apply_commits(
        cfg,
        db,
        master,
        [
            _commit(1001, 273, "5FGood" + "1" * 42, p1, s1),
            _commit(1002, 45, "5FBad" + "2" * 43, p2, s2),
            _commit(1003, 1251, "5FNeg" + "3" * 43, p3, s3),
        ],
    )
    assert [u["seq"] for u in applied] == [1, 2, 3]

    evaluator = _FingerprintEvaluator(target)
    scorer = StreamScorerWorker(
        cfg, db, gpu_id=0, num_scorers=1, device="cpu",
        evaluator=evaluator, sample_tokens_fn=_dummy_tokens, offline=True,
    )
    try:
        r1 = scorer.score_next_once()
        assert r1 is not None and r1["seq"] == 1
        assert r1["king_seq"] == 0
        assert r1["crowned"] is True
        assert r1["delta_loss"] > 0.0
        assert r1["credit"] > 0.0
        assert db.get_current_king_seq() == 1

        r2 = scorer.score_next_once()
        assert r2 is not None and r2["seq"] == 2
        assert r2["king_seq"] == 1
        assert r2["crowned"] is False
        assert r2["delta_loss"] < 0.0
        assert r2["credit"] == 0.0
        assert db.get_current_king_seq() == 1

        r3 = scorer.score_next_once()
        assert r3 is not None and r3["seq"] == 3
        assert r3["king_seq"] == 1  # scored against king=1, NOT bad head 2!
        assert abs(r3["delta_loss"]) < 1e-9
        assert r3["credit"] == 0.0
        assert r3["crowned"] is False
        assert db.get_current_king_seq() == 1
    finally:
        scorer.close()

    hk_to_uid = {"5FGood" + "1" * 42: 273, "5FBad" + "2" * 43: 45, "5FNeg" + "3" * 43: 1251}
    _, norm, dests, _ = compute_stream_weights(
        db.list_scores_with_timestamps(), hk_to_uid, head_seq=3
    )
    assert dests == [273]
    assert 1251 not in norm


def test_duplicate_and_noop_updates_earn_zero_credit(tmp_path: Path) -> None:
    """A zero/no-op update after a crowned head earns 0 credit and does not take the crown."""
    cfg, db, master, schema, first_key, _, direction, target = _setup_king_env(tmp_path, num_scorers=1)
    p1, s1 = _make_delta_teu(schema, first_key, direction * 0.5, tmp_path / "u1.teu")
    p2, s2 = _make_delta_teu(schema, first_key, torch.zeros_like(direction), tmp_path / "u2.teu")
    _apply_commits(
        cfg, db, master,
        [
            _commit(1001, 10, "5FA" + "1" * 45, p1, s1),
            _commit(1002, 11, "5FB" + "2" * 45, p2, s2),
        ],
    )
    scorer = StreamScorerWorker(
        cfg, db, gpu_id=0, num_scorers=1, device="cpu",
        evaluator=_FingerprintEvaluator(target), sample_tokens_fn=_dummy_tokens, offline=True,
    )
    try:
        r1 = scorer.score_next_once()
        assert r1 is not None and r1["crowned"] is True and r1["credit"] > 0.0
        r2 = scorer.score_next_once()
        assert r2 is not None and r2["seq"] == 2
        assert r2["king_seq"] == 1
        assert abs(r2["delta_loss"]) < 1e-9
        assert r2["credit"] == 0.0
        assert r2["crowned"] is False
        assert db.get_current_king_seq() == 1
    finally:
        scorer.close()


def test_normal_improving_chain_and_fifo_scheduling_no_idle(tmp_path: Path) -> None:
    """Improving chain advances king each step; unscored head i waits for i-1 verdict while GPU refines."""
    cfg, db, master, schema, first_key, _, direction, target = _setup_king_env(tmp_path, num_scorers=2)
    p1, s1 = _make_delta_teu(schema, first_key, direction * 0.25, tmp_path / "u1.teu")
    p2, s2 = _make_delta_teu(schema, first_key, direction * 0.25, tmp_path / "u2.teu")
    p3, s3 = _make_delta_teu(schema, first_key, direction * 0.25, tmp_path / "u3.teu")
    _apply_commits(
        cfg, db, master,
        [
            _commit(1001, 10, "5FA" + "1" * 45, p1, s1),
            _commit(1002, 11, "5FB" + "2" * 45, p2, s2),
            _commit(1003, 12, "5FC" + "3" * 45, p3, s3),
        ],
    )

    # Before seq 1 is scored, ONLY seq 1 is eligible (seq 2 and 3 wait for predecessor verdicts)
    slots_before = db.sync_scorer_slots(2)
    assert list(slots_before.values()) == [1]

    ev0 = _FingerprintEvaluator(target)
    ev1 = _FingerprintEvaluator(target)
    sc0 = StreamScorerWorker(
        cfg, db, gpu_id=0, num_scorers=2, device="cpu",
        evaluator=ev0, sample_tokens_fn=_dummy_tokens, offline=True,
    )
    sc1 = StreamScorerWorker(
        cfg, db, gpu_id=1, num_scorers=2, device="cpu",
        evaluator=ev1, sample_tokens_fn=_dummy_tokens, offline=True,
    )
    try:
        # GPU 0 scores seq 1 batch 0 -> crowned=True, king becomes 1
        r1 = sc0.score_next_once()
        assert r1 is not None and r1["seq"] == 1 and r1["king_seq"] == 0 and r1["crowned"] is True

        # Now seq 2 is eligible (takes GPU 1), while seq 1 stays in GPU 0 for refinement!
        slots_after_1 = db.sync_scorer_slots(2)
        assert set(slots_after_1.values()) == {1, 2}

        # GPU 0 refines seq 1 (batch 1) without idling; king_seq & crowned stay locked to batch 0
        r1_b1 = sc0.score_next_once()
        assert r1_b1 is not None and r1_b1["seq"] == 1 and r1_b1["eval_batches"] == 2
        assert r1_b1["king_seq"] == 0 and r1_b1["crowned"] is True

        # GPU 1 scores seq 2 batch 0 -> K_2=1, crowned=True
        r2 = sc1.score_next_once()
        assert r2 is not None and r2["seq"] == 2 and r2["king_seq"] == 1 and r2["crowned"] is True

        # Now seq 3 is eligible -> evicts oldest (seq 1 on GPU 0), GPU 0 scores seq 3 vs K_3=2
        r3 = sc0.score_next_once()
        assert r3 is not None and r3["seq"] == 3 and r3["king_seq"] == 2 and r3["crowned"] is True
        assert db.get_current_king_seq() == 3
    finally:
        sc0.close()
        sc1.close()


def test_reset_sets_new_king_and_blocks_backward_seek_across_reset(tmp_path: Path) -> None:
    """After a head reset at seq R, king becomes R, R+1 compares vs R, and scorer never steps back across R."""
    cfg, db, master, schema, first_key, _, direction, target = _setup_king_env(tmp_path, num_scorers=1)
    p1, s1 = _make_delta_teu(schema, first_key, direction * 0.3, tmp_path / "u1.teu")
    _apply_commits(cfg, db, master, [_commit(1001, 10, "5FA" + "1" * 45, p1, s1)])

    scorer = StreamScorerWorker(
        cfg, db, gpu_id=0, num_scorers=1, device="cpu",
        evaluator=_FingerprintEvaluator(target), sample_tokens_fn=_dummy_tokens, offline=True,
    )
    try:
        r1 = scorer.score_next_once()
        assert r1 is not None and r1["seq"] == 1 and db.get_current_king_seq() == 1

        # Perform a head reset at seq 2 using a fresh checkpoint
        reset_ckpt_src = tmp_path / "reset_ckpt"
        init_checkpoint("tiny", reset_ckpt_src, seed=7)
        reset_entry = perform_stream_reset(
            cfg,
            checkpoint_prefix="checkpoints/mech1/reset_test",
            checkpoint_dir=reset_ckpt_src,
            reset_block=1010,
            reason="test reset",
        )
        reset_seq = int(reset_entry["seq"])
        assert reset_seq == 2
        assert db.get_current_king_seq() == reset_seq

        # Apply seq 3 after the reset
        master_after = recover_master_state(cfg, db, device="cpu")
        w_reset = master_after.state[first_key].detach().clone().to(torch.float32)
        post_target = w_reset + direction
        p3, s3 = _make_delta_teu(schema, first_key, direction * 0.3, tmp_path / "u3.teu")
        _apply_commits(cfg, db, master_after, [_commit(1011, 11, "5FB" + "2" * 45, p3, s3)])

        # Scorer refuses to seek back across reset_seq
        with pytest.raises(HashChainError):
            scorer._seek_master_to(1)

        # Scoring seq 3 compares against K_3 = reset_seq (2) without stepping back across reset
        scorer.evaluator = _FingerprintEvaluator(post_target)
        r3 = scorer.score_next_once()
        assert r3 is not None and r3["seq"] == 3
        assert r3["king_seq"] == reset_seq
        assert r3["crowned"] is True
        assert db.get_current_king_seq() == 3

        # Dashboard exposes stream.king_seq and per-update king_seq / crowned / credit
        dash = build_stream_dashboard(cfg, db)
        assert dash["stream"]["king_seq"] == 3
        by_seq = {u["seq"]: u for u in dash["recent_updates"]}
        assert by_seq[3]["king_seq"] == reset_seq
        assert by_seq[3]["crowned"] is True
        assert by_seq[3]["credit"] > 0.0
    finally:
        scorer.close()


def test_legacy_score_migration_strict_from_genesis_no_grandfathering(tmp_path: Path) -> None:
    """Legacy rows where parent == king are kept; rows where parent != king are NOT grandfathered and earn 0 credit."""
    db_path = tmp_path / "legacy.db"
    db = StreamStateDB(db_path)
    # seq 1 (+0.2 vs 0 -> crowned, king=1), seq 2 (-0.3 vs 1 -> NOT crowned, king stays 1),
    # seq 3 (+0.3 vs parent 2 -> legacy repair! NOT against king=1!)
    db.record_score(
        seq=1, uid=10, hotkey="hk1", gpu_id=0, seed=1, seed_block=100, seed_block_hash="0x1",
        n_seqs=4, total_tokens=128, loss_before=3.0, loss_after=2.8, delta_loss=0.2, se=0.01,
        per_seq_before=[3.0] * 4, per_seq_after=[2.8] * 4, eval_seconds=1.0,
    )
    db.record_score(
        seq=2, uid=11, hotkey="hk2", gpu_id=0, seed=2, seed_block=101, seed_block_hash="0x2",
        n_seqs=4, total_tokens=128, loss_before=2.8, loss_after=3.1, delta_loss=-0.3, se=0.01,
        per_seq_before=[2.8] * 4, per_seq_after=[3.1] * 4, eval_seconds=1.0,
    )
    db.record_score(
        seq=3, uid=12, hotkey="hk3", gpu_id=0, seed=3, seed_block=102, seed_block_hash="0x3",
        n_seqs=4, total_tokens=128, loss_before=3.1, loss_after=2.8, delta_loss=0.3, se=0.01,
        per_seq_before=[3.1] * 4, per_seq_after=[2.8] * 4, eval_seconds=1.0,
    )
    db.close()

    # Simulate legacy rows with NULL king_seq / crowned
    raw = sqlite3.connect(str(db_path))
    raw.execute("UPDATE stream_scores SET king_seq = NULL, crowned = NULL")
    raw.execute("UPDATE stream_score_batches SET king_seq = NULL, crowned = NULL")
    raw.commit()
    raw.close()

    db2 = StreamStateDB(db_path)
    try:
        s1 = db2.get_score(1)
        s2 = db2.get_score(2)
        s3 = db2.get_score(3)
        assert s1 is not None and s1["king_seq"] == 0 and s1["crowned"] == 1
        assert s2 is not None and s2["king_seq"] == 1 and s2["crowned"] == 0
        # seq 3 was evaluated vs parent 2 != king 1 -> MUST NOT be grandfathered!
        assert s3 is not None and s3["king_seq"] is None and s3["crowned"] is None
        assert db2.get_current_king_seq() == 1
        assert db2.resolve_king_for_seq(3) == 1

        # Unverified seq 3 gets 0 credit in compute_stream_weights
        rows = [
            {"seq": 1, "block_number": 1001, "hotkey": "hk1", "delta_loss": 0.2, "se": 0.01, "king_seq": 0, "crowned": 1},
            {"seq": 3, "block_number": 1003, "hotkey": "hk3", "delta_loss": 0.3, "se": 0.01, "king_seq": None, "crowned": None},
        ]
        dec, norm, dests, _ = compute_stream_weights(rows, {"hk1": 10, "hk3": 12}, head_seq=3)
        assert "hk3" not in dec
        assert dests == [10]

        # Invalidating non-king scores deletes seq 3 and leaves seqs 1..2 intact
        res = db2.invalidate_non_king_scores_from_genesis()
        assert res["first_invalid_seq"] == 3
        assert res["deleted_scores"] == 1
        assert res["current_king_seq"] == 1
        assert db2.get_score(1) is not None
        assert db2.get_score(2) is not None
        assert db2.get_score(3) is None
    finally:
        db2.close()


def test_missing_staged_file_requeues_instead_of_skipping(tmp_path: Path) -> None:
    """If a ready commitment's staged file vanishes, apply_loop re-queues it to pending instead of skipping."""
    cfg, db, master, schema, first_key, _, direction, _ = _setup_king_env(tmp_path, num_scorers=1)
    p1, s1 = _make_delta_teu(schema, first_key, direction * 0.2, tmp_path / "u1.teu")
    c = _commit(1001, 273, "5F273" + "1" * 43, p1, s1)
    db.record_block_commitments(1001, [c])
    # Mark ready with a missing staged path (simulating crash after move before DB commit)
    missing_path = cfg.staging_dir / "1001_1.teu"
    db.update_commitment_status(1001, 1, "ready", staged_path=str(missing_path))
    assert not missing_path.exists()

    engine = StreamApplyEngine(cfg, db, master)
    try:
        # First step re-queues to pending instead of marking rejected/skipped
        applied = engine.step_once(wait_prefetch=True)
        # Re-queued and re-downloaded/applied on the next step (or same step)
        row = db._conn.execute(
            "SELECT status, reject_reason FROM stream_commitments WHERE block_number=1001 AND extrinsic_index=1"
        ).fetchone()
        assert row is not None
        assert row["status"] in ("pending", "ready", "applied")
        assert row["reject_reason"] is None
        if row["status"] != "applied":
            applied2 = engine.step_once(wait_prefetch=True)
            assert len(applied2) == 1
            assert applied2[0]["seq"] == 1
    finally:
        engine.shutdown(wait=True)
    db.close()
