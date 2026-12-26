"""Full CPU end-to-end integration test on tiny model (Section 13.6).

Flow:
1. Init tiny genesis (seq=0)
2. 2 simulated miners sync, train locally on offline corpus, encode .teu with error feedback
   (one miner's delta is oversized so it triggers per-tensor norm capping)
3. Serial apply loop prefetches, validates, and applies both in strict (block, ext_idx) order
4. Detached scorer scores both updates with unpredictable seed on paired public-corpus tokens
5. Decaying-sum weights computed
6. Schema-v3 mech1-dashboard.json generated and validated
"""

from __future__ import annotations

import json
import math
from pathlib import Path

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
from teutonic_m1.stream.scorer import StreamScorerWorker
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import StreamWeightSetter
from teutonic_m1.stream.wire import encode_sparse_delta


def test_stream_end_to_end_tiny_cpu(tmp_path: Path) -> None:
    work_dir = tmp_path / "val_work"
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        work_dir=work_dir,
        norm_cap_ratio=1e-3,
        norm_cap_floor=1.0,
        checkpoint_interval_seconds=0.0,  # disable timer snap; test explicit snap on seq 2
        checkpoint_max_updates=2,
        num_scorers=2,
        eval_seqs=4,
        eval_seq_len=32,
        half_life_hours=6.0,
    )

    # 1. Init tiny genesis
    genesis = init_stream_genesis(cfg, start_block=1000, offline=True, seed=0)
    assert genesis["seq"] == 0
    assert cfg.log_path.is_file()

    model_cfg = get_config("tiny")
    tokenizer = SimpleByteTokenizer(vocab_size=model_cfg.vocab_size, eos_token_id=model_cfg.eos_token_id)
    offline_texts = build_offline_fixture_documents(n_docs=64)

    # 2. Two simulated miners sync from genesis and train locally with error feedback
    genesis_dir = cfg.checkpoints_dir / "seq_00000000"
    miner1 = StreamMiner(
        work_dir=tmp_path / "miner1",
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        device="cpu",
        train_dtype=torch.float32,
        lr=1e-3,
        local_steps=2,
        seq_len=32,
        batch_size=1,
        tokenizer=tokenizer,
        offline=True,
        offline_texts=offline_texts,
    )
    miner1.sync_from_local(
        genesis_dir, checkpoint_seq=0, checkpoint_head_hash=genesis["head_hash"]
    )
    teu1_path, sha1, base1, loss1 = miner1.train_and_encode(seed=101)
    assert base1 == 0
    assert math.isfinite(loss1)
    assert len(miner1.error_feedback) > 0  # error feedback populated

    # Miner 2 trains and we scale up one tensor to guarantee norm capping triggers
    miner2 = StreamMiner(
        work_dir=tmp_path / "miner2",
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        device="cpu",
        train_dtype=torch.float32,
        lr=5e-2,  # large LR so at least one tensor exceeds 1e-3 norm cap
        local_steps=2,
        seq_len=32,
        batch_size=1,
        tokenizer=tokenizer,
        offline=True,
        offline_texts=offline_texts,
    )
    miner2.sync_from_local(
        genesis_dir, checkpoint_seq=0, checkpoint_head_hash=genesis["head_hash"]
    )
    teu2_path, sha2, base2, loss2 = miner2.train_and_encode(seed=202)
    assert base2 == 0
    assert math.isfinite(loss2)

    # 3. Record commitments in SQLite (same block, distinct extrinsic indices) and run apply loop
    hk1 = "5FMinerOneHotkey11111111111111111111111111111111"
    hk2 = "5FMinerTwoHotkey22222222222222222222222222222222"
    hk_to_uid = {hk1: 11, hk2: 22}

    with StreamStateDB(cfg.state_db_path) as db:
        db.record_block_commitments(
            1001,
            [
                {
                    "block_number": 1001,
                    "extrinsic_index": 2,
                    "uid": 11,
                    "hotkey": hk1,
                    "sha256_hex": sha1,
                    "object_key": str(teu1_path),
                    "commit_timestamp_utc": "2026-12-26T18:05:00Z",
                    "raw_payload": f"m1s:1:{sha1}:{teu1_path}",
                },
                {
                    "block_number": 1001,
                    "extrinsic_index": 5,
                    "uid": 22,
                    "hotkey": hk2,
                    "sha256_hex": sha2,
                    "object_key": str(teu2_path),
                    "commit_timestamp_utc": "2026-12-26T18:05:12Z",
                    "raw_payload": f"m1s:1:{sha2}:{teu2_path}",
                },
            ],
        )

        master = recover_master_state(cfg, db, device="cpu")
        engine = StreamApplyEngine(cfg, db, master)
        try:
            applied = engine.step_once(wait_prefetch=True)
        finally:
            engine.shutdown(wait=True)

        assert len(applied) == 2
        assert [a["seq"] for a in applied] == [1, 2]
        assert applied[0]["uid"] == 11
        assert applied[1]["uid"] == 22
        assert applied[1]["norm_capped_count"] >= 1  # oversized miner2 update was norm-capped
        assert applied[1]["checkpoint_snap"] is True  # checkpoint_max_updates=2 triggered snap!

        # Verify crash recovery reproduces live master bit-for-bit
        recovered = recover_master_state(cfg, db, device="cpu")
        assert recovered.head_seq == 2
        assert recovered.head_hash == master.head_hash
        for name in master.state:
            assert torch.equal(recovered.state[name], master.state[name])

        # 4. Detached scorers (gpu_id=0 scores seq=1, gpu_id=1 scores seq=2)
        scorer0 = StreamScorerWorker(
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
        scorer1 = StreamScorerWorker(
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
        sc1 = scorer0.score_next_once()
        sc2 = scorer1.score_next_once()
        assert sc1 is not None and sc1["seq"] == 1
        assert sc2 is not None and sc2["seq"] == 2
        assert math.isfinite(sc1["delta_loss"]) and math.isfinite(sc1["se"])
        assert math.isfinite(sc2["delta_loss"]) and math.isfinite(sc2["se"])
        assert cfg.scores_log_path.is_file()

        # 5. Decaying-sum weights computed (dry-run)
        weight_setter = StreamWeightSetter(cfg, db)
        w_res = weight_setter.submit_once(hotkey_to_uid=hk_to_uid)
        assert w_res["dry_run"] is True
        assert sum(w_res["weights_u16"]) == 65535

        # 6. Schema-v3 dashboard JSON generated and validated
        dash = build_stream_dashboard(
            cfg,
            db,
            hotkey_to_uid=hk_to_uid,
            current_block=1005,
            commit_burn_tao=0.042,
        )
        # Ensure strict JSON serialization (no NaN/Inf)
        raw_json = json.dumps(dash, allow_nan=False)
        parsed = json.loads(raw_json)

        assert parsed["schema_version"] == 3
        assert parsed["mode"] == "async_stream"
        assert parsed["network"]["current_block"] == 1005
        assert parsed["network"]["commit_burn_tao"] == 0.042
        assert parsed["stream"]["head_seq"] == 2
        assert parsed["stream"]["updates_applied"] == 2
        assert parsed["stream"]["updates_scored"] == 2
        assert parsed["stream"]["last_checkpoint_seq"] == 2
        assert parsed["stream"]["scorer_lag_by_gpu"]["0"] == 1  # gpu0 stopped at seq 1
        assert parsed["stream"]["scorer_lag_by_gpu"]["1"] == 0  # gpu1 at seq 2
        assert len(parsed["miners"]) == 2
        assert len(parsed["recent_updates"]) == 2
        assert all(u["status"] == "scored" for u in parsed["recent_updates"])
        assert sum(parsed["weights"]["weights_u16"]) == 65535
