"""Tests for 100%-utilization continuous scoring, preemption, patch stepping, and dashboard fields."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from teutonic_m1.data.teutonic_dataset import (
    SimpleByteTokenizer,
    build_offline_fixture_documents,
)
from teutonic_m1.model.config import get_config
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    recover_master_state,
)
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.dashboard import build_stream_dashboard
from teutonic_m1.stream.miner import StreamMiner
from teutonic_m1.stream.scorer import (
    PreemptedError,
    PyTorchLoopedQwenEvaluator,
    StreamScorerWorker,
    derive_stream_eval_seed,
)
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import compute_stream_weights


def _setup_tiny_stream(tmp_path: Path, n_updates: int = 3):
    work_dir = tmp_path / "val_work"
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        work_dir=work_dir,
        norm_cap_ratio=1e-3,
        norm_cap_floor=1.0,
        checkpoint_interval_seconds=0.0,
        checkpoint_max_updates=None,
        min_hotkey_spacing_blocks=0,
        num_scorers=4,
        eval_seqs=4,
        eval_seq_len=32,
        half_life_hours=6.0,
        scorer_patch_cache_size=8,
    )
    genesis = init_stream_genesis(cfg, start_block=1000, offline=True, seed=0)
    model_cfg = get_config("tiny")
    tokenizer = SimpleByteTokenizer(
        vocab_size=model_cfg.vocab_size, eos_token_id=model_cfg.eos_token_id
    )
    offline_texts = build_offline_fixture_documents(n_docs=64)
    genesis_dir = cfg.checkpoints_dir / "seq_00000000"

    commits = []
    hotkeys = {}
    for i in range(n_updates):
        uid = 10 + i
        hk = f"5FMinerHotkey{i:02d}" + "1" * 33
        hotkeys[hk] = uid
        miner = StreamMiner(
            work_dir=tmp_path / f"miner_{i}",
            model_scale="tiny",
            chunk_size=4096,
            k=16,
            device="cpu",
            train_dtype=torch.float32,
            lr=1e-3 * (i + 1),
            local_steps=2,
            seq_len=32,
            batch_size=1,
            tokenizer=tokenizer,
            offline=True,
            offline_texts=offline_texts,
        )
        miner.sync_from_local(
            genesis_dir, checkpoint_seq=0, checkpoint_head_hash=genesis["head_hash"]
        )
        teu_path, sha, _, _ = miner.train_and_encode(seed=100 + i)
        commits.append(
            {
                "block_number": 1001 + i,
                "extrinsic_index": 1,
                "uid": uid,
                "hotkey": hk,
                "sha256_hex": sha,
                "object_key": str(teu_path),
                "commit_timestamp_utc": f"2026-12-26T18:0{i}:00Z",
                "raw_payload": f"m1s:1:{sha}:{teu_path}",
            }
        )

    db = StreamStateDB(cfg.state_db_path)
    for c in commits:
        db.record_block_commitments(c["block_number"], [c])
    master = recover_master_state(cfg, db, device="cpu")
    engine = StreamApplyEngine(cfg, db, master)
    try:
        applied = engine.step_once(wait_prefetch=True)
    finally:
        engine.shutdown(wait=True)
    assert len(applied) == n_updates
    return cfg, db, tokenizer, offline_texts, hotkeys


def test_derive_stream_eval_seed_compat_and_batches() -> None:
    s0_default = derive_stream_eval_seed(5, "abcd" * 16, "0xdeadbeef")
    s0_explicit = derive_stream_eval_seed(5, "abcd" * 16, "0xdeadbeef", batch_idx=0)
    s1 = derive_stream_eval_seed(5, "abcd" * 16, "0xdeadbeef", batch_idx=1)
    s2 = derive_stream_eval_seed(5, "abcd" * 16, "0xdeadbeef", batch_idx=2)
    assert s0_default == s0_explicit
    assert len({s0_default, s1, s2}) == 3


def test_bidirectional_patch_stepping_bit_exact(tmp_path: Path) -> None:
    cfg, db, tokenizer, offline_texts, _ = _setup_tiny_stream(tmp_path, n_updates=3)
    try:
        worker = StreamScorerWorker(
            cfg,
            db,
            gpu_id=0,
            num_scorers=4,
            tokenizer=tokenizer,
            offline=True,
            offline_texts=offline_texts,
            device="cpu",
            eval_dtype=torch.float32,
        )
        # Snapshot genesis state
        state_0 = {k: v.clone() for k, v in worker.master.state.items()}
        hash_0 = worker.master.head_hash

        # Seek forward to seq 3 (populates patches for 1, 2, 3)
        worker._seek_master_to(3)
        assert worker.master.head_seq == 3
        assert set(worker._patch_cache.keys()) == {1, 2, 3}
        state_3 = {k: v.clone() for k, v in worker.master.state.items()}
        hash_3 = worker.master.head_hash

        # Step backward to seq 1 using cached undo patches
        worker._seek_master_to(1)
        assert worker.master.head_seq == 1
        state_1_back = {k: v.clone() for k, v in worker.master.state.items()}

        # Step backward to genesis (seq 0)
        worker._seek_master_to(0)
        assert worker.master.head_seq == 0
        assert worker.master.head_hash == hash_0
        for name in state_0:
            assert torch.equal(worker.master.state[name], state_0[name])

        # Step forward again to seq 3 using cached forward patches
        worker._seek_master_to(3)
        assert worker.master.head_seq == 3
        assert worker.master.head_hash == hash_3
        for name in state_3:
            assert torch.equal(worker.master.state[name], state_3[name])

        # Verify seq 1 via fresh replay matches backward-stepped seq 1 bit-for-bit
        fresh = recover_master_state(cfg, db, device="cpu")
        # Re-init from genesis and replay only seq 1
        worker._patch_cache.clear()
        worker._seek_master_to(0)
        worker._seek_master_to(1)
        for name in state_1_back:
            assert torch.equal(worker.master.state[name], state_1_back[name])
        worker.close()
    finally:
        db.close()


def test_continuous_refinement_aggregation_claims_and_dashboard(tmp_path: Path) -> None:
    cfg, db, tokenizer, offline_texts, hotkeys = _setup_tiny_stream(tmp_path, n_updates=2)
    try:
        w0 = StreamScorerWorker(
            cfg,
            db,
            gpu_id=0,
            num_scorers=2,
            tokenizer=tokenizer,
            offline=True,
            offline_texts=offline_texts,
            device="cpu",
            eval_dtype=torch.float32,
        )
        w1 = StreamScorerWorker(
            cfg,
            db,
            gpu_id=1,
            num_scorers=2,
            tokenizer=tokenizer,
            offline=True,
            offline_texts=offline_texts,
            device="cpu",
            eval_dtype=torch.float32,
        )

        # Base scores (batch_idx=0) for seq 1 and seq 2
        r1 = w0.score_next_once()
        r2 = w1.score_next_once()
        assert r1 is not None and r1["seq"] == 1 and r1["eval_batches"] == 1
        assert r2 is not None and r2["seq"] == 2 and r2["eval_batches"] == 1

        # Next calls automatically refine existing seqs (batch_idx >= 1)
        ref1 = w0.score_next_once()
        ref2 = w1.score_next_once()
        assert ref1 is not None and ref1["eval_batches"] >= 2
        assert ref2 is not None

        # Each GPU claims the next batch on its own FIFO slot (no duplicate work)
        c0 = db.claim_slot_batch(0, 2, now_ts=time.time())
        c1 = db.claim_slot_batch(1, 2, now_ts=time.time())
        assert c0 is not None and c1 is not None
        assert (c0[0]["seq"], c0[1]) != (c1[0]["seq"], c1[1])
        db.release_all_claims_for_gpu(0)
        db.release_all_claims_for_gpu(1)

        # Verify aggregation math in stream_scores matches stream_score_batches
        for seq in (1, 2):
            batches = db.list_score_batches(seq)
            sc = db.get_score(seq)
            assert sc is not None
            total_tok = sum(int(b["total_tokens"]) for b in batches)
            expected_lb = sum(float(b["loss_before"]) * int(b["total_tokens"]) for b in batches) / total_tok
            expected_la = sum(float(b["loss_after"]) * int(b["total_tokens"]) for b in batches) / total_tok
            assert sc["total_tokens"] == total_tok
            assert sc["n_seqs"] == sum(int(b["n_seqs"]) for b in batches)
            assert math.isclose(sc["loss_before"], expected_lb, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(sc["loss_after"], expected_la, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(sc["delta_loss"], expected_lb - expected_la, rel_tol=1e-9, abs_tol=1e-9)

        # Verify weights computation works unchanged
        score_rows = db.list_scores_with_timestamps()
        assert len(score_rows) == 2
        _, _, dests, weights_u16 = compute_stream_weights(score_rows, hotkeys)
        assert sum(weights_u16) == 65535 and len(dests) >= 1

        # Verify dashboard recent_updates carries eval_samples, eval_tokens, eval_batches
        dash = build_stream_dashboard(cfg, db, hotkey_to_uid=hotkeys)
        by_seq = {u["seq"]: u for u in dash["recent_updates"]}
        for seq in (1, 2):
            sc = db.get_score(seq)
            batches = db.list_score_batches(seq)
            assert by_seq[seq]["eval_samples"] == sc["n_seqs"]
            assert by_seq[seq]["eval_tokens"] == sc["total_tokens"]
            assert by_seq[seq]["eval_batches"] == len(batches)
            assert by_seq[seq]["eval_samples"] >= cfg.eval_seqs

        # Verify score_batches.jsonl was written
        assert cfg.score_batches_log_path.is_file()
        assert len(cfg.score_batches_log_path.read_text(encoding="utf-8").strip().splitlines()) == 4

        w0.close()
        w1.close()
    finally:
        db.close()


def test_mid_batch_preemption_yields_to_incoming_update(tmp_path: Path) -> None:
    cfg, db, tokenizer, offline_texts, _ = _setup_tiny_stream(tmp_path, n_updates=2)
    try:
        # Score seq 1 first, then hide seq 2 temporarily? Easier: start with 1 update,
        # score seq 1, then inject seq 2 mid-refinement!
        # Let's use a custom evaluator wrapper that inserts seq 2 after the 1st sequence of refinement.
        # Actually we already have seq 1 and seq 2; let's score seq 1 & seq 2, then apply seq 3 mid-refinement!
        w0 = StreamScorerWorker(
            cfg,
            db,
            gpu_id=0,
            num_scorers=2,
            tokenizer=tokenizer,
            offline=True,
            offline_texts=offline_texts,
            device="cpu",
            eval_dtype=torch.float32,
        )
        assert w0.score_next_once()["seq"] == 1
        # Score seq 2's batch 0 on gpu 1 so seq 3 will have a resolved king when injected
        w1 = StreamScorerWorker(
            cfg,
            db,
            gpu_id=1,
            num_scorers=2,
            tokenizer=tokenizer,
            offline=True,
            offline_texts=offline_texts,
            device="cpu",
            eval_dtype=torch.float32,
        )
        assert w1.score_next_once()["seq"] == 2
        w1.close()
        # FIFO slot: gpu 0 keeps evaluating its own slotted update batch after batch
        assert w0.score_next_once()["seq"] == 1

        # Prepare a 3rd update ready to be inserted into DB when refinement starts
        u2 = db.get_update(2)
        assert u2 is not None
        inserted = {"done": False, "preempted_checks": 0}
        real_eval = w0.evaluator

        class _InjectingEvaluator:
            def sync_from_fp32(self, fp32_state: Mapping[str, torch.Tensor]) -> None:
                real_eval.sync_from_fp32(fp32_state)

            def evaluate_sequences(
                self,
                token_sequences: Sequence[Sequence[int]],
                *,
                should_preempt: Optional[Callable[[], bool]] = None,
            ) -> tuple[float, list[float], int]:
                # On the first preemptible refinement call, apply seq 3 into DB and let should_preempt fire!
                if should_preempt is not None and not inserted["done"]:
                    inserted["done"] = True
                    # Apply seq 3 from u2's .teu file onto a fresh master
                    m = recover_master_state(cfg, db, device="cpu")
                    teu_path = Path(str(u2["local_path"]))
                    sha = str(u2["update_sha256"])
                    prev_h = m.head_hash
                    scales_hex, new_h = m.apply_update(teu_path, sha)
                    db.record_applied_update(
                        seq=3,
                        prev_head_hash=prev_h,
                        head_hash=new_h,
                        uid=int(u2["uid"]),
                        hotkey=str(u2["hotkey"]),
                        block_number=1010,
                        extrinsic_index=1,
                        commit_timestamp_utc="2026-12-26T18:05:00Z",
                        update_sha256=sha,
                        public_key=str(u2["public_key"]),
                        local_path=str(teu_path),
                        base_head_seq=2,
                        norm_cap_ratio=cfg.norm_cap_ratio,
                        tensor_scales_hex=scales_hex,
                        checkpoint_snap=False,
                    )
                    inserted["preempted_checks"] += 1
                    if should_preempt():
                        raise PreemptedError("injected seq 3 mid-refinement")
                return real_eval.evaluate_sequences(token_sequences, should_preempt=should_preempt)

        w0.evaluator = _InjectingEvaluator()
        w0._eval_supports_preempt = True

        # Calling score_next_once() keeps scoring gpu 0's slot (seq 1); seq 3 takes the
        # free... with 2 slots full, seq 3 evicts the oldest slotted update (seq 1), so
        # gpu 0 is preempted and scores seq 3 (batch_idx=0)!
        res = w0.score_next_once()
        assert inserted["done"] is True
        assert inserted["preempted_checks"] == 1
        assert res is not None
        assert res["seq"] == 3
        assert res["eval_batches"] == 1
        # Confirm no leaked refinement claim remains
        claims = db._conn.execute("SELECT COUNT(*) AS c FROM stream_score_claims").fetchone()
        assert int(claims["c"]) == 0
        w0.close()
    finally:
        db.close()


def test_additive_backfill_existing_stream_scores(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    db = StreamStateDB(db_path)
    try:
        db._conn.execute(
            """
            INSERT INTO stream_scores (
                seq, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                n_seqs, total_tokens, loss_before, loss_after, delta_loss,
                se, per_seq_json, eval_seconds, scored_at_utc
            ) VALUES (1, 10, '5Fhk', 0, '12345', 1002, '0xabc', 32, 50000, 13.5, 13.3, 0.2, 0.05, '{"before":[13.5],"after":[13.3]}', 40.0, '2026-12-26T18:00:00Z')
            """
        )
        db._conn.execute("DELETE FROM stream_score_batches")
    finally:
        db.close()

    # Re-opening DB triggers idempotent backfill
    db2 = StreamStateDB(db_path)
    try:
        batches = db2.list_score_batches(1)
        assert len(batches) == 1
        assert batches[0]["batch_idx"] == 0
        assert batches[0]["total_tokens"] == 50000
    finally:
        db2.close()


def test_fifo_slots_evict_oldest_and_dashboard_marks_slots(tmp_path: Path) -> None:
    cfg, db, tokenizer, offline_texts, _ = _setup_tiny_stream(tmp_path, n_updates=3)
    try:
        # Under king-based scoring, seq i becomes slot-eligible once seq i-1 has its batch-0 verdict.
        workers = [
            StreamScorerWorker(
                cfg, db, gpu_id=g, num_scorers=2, tokenizer=tokenizer,
                offline=True, offline_texts=offline_texts, device="cpu", eval_dtype=torch.float32,
            )
            for g in (0, 1)
        ]
        # Score seq 1 batch 0 -> unlocks seq 2; score seq 2 batch 0 -> unlocks seq 3 (evicts seq 1)
        assert workers[0].score_next_once()["seq"] == 1
        assert workers[1].score_next_once()["seq"] == 2
        # 2 slots and 3 king-eligible updates: the slots hold the 2 most recent (seq 2 and 3).
        slots = db.sync_scorer_slots(2)
        assert sorted(slots.values()) == [2, 3]
        seqs: list[tuple[int, int]] = []
        for _ in range(3):
            for w in workers:
                r = w.score_next_once()
                assert r is not None
                seqs.append((w.gpu_id, int(r["seq"])))
        for g in (0, 1):
            assert len({s for gg, s in seqs if gg == g}) == 1, seqs
        assert db.sync_scorer_slots(2) == slots
        batches = {s: len(db.list_score_batches(s)) for s in (2, 3)}
        assert all(v >= 3 for v in batches.values()), batches

        dash = build_stream_dashboard(cfg, db)
        assert dash["stream"]["scoring_count"] == 2
        assert sorted(x["seq"] for x in dash["stream"]["scoring_slots"]) == [2, 3]
        for x in dash["stream"]["scoring_slots"]:
            assert set(x) == {"gpu", "seq", "uid", "hotkey", "batches_so_far", "since_utc"}
            assert x["batches_so_far"] >= 3 and x["since_utc"]
        marks = {u["seq"]: u["scoring"] for u in dash["recent_updates"]}
        assert marks == {1: False, 2: True, 3: True}

        # With 3 slots, seq 1 takes the free slot instead of evicting anyone.
        slots3 = db.sync_scorer_slots(3)
        assert sorted(slots3.values()) == [1, 2, 3]
        for g, s in slots.items():
            assert slots3[g] == s
        # Back to 2 slots: the oldest (seq 1) is released again.
        assert db.sync_scorer_slots(2) == slots
        for w in workers:
            w.close()
    finally:
        db.close()
