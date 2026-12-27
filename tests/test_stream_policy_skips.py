from pathlib import Path

import pytest

from teutonic_m1.model.config import get_config
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    recover_master_state,
)
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.state_db import StreamStateDB
from tests.test_stream_spacing import _make_delta


@pytest.mark.parametrize("stage", ["prefetch", "apply"])
def test_policy_rejection_records_original_skip_reason(tmp_path: Path, monkeypatch, stage: str) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "work",
        min_hotkey_spacing_blocks=0,
        checkpoint_interval_seconds=0.0,
        sparse_enforce_block=100 if stage == "prefetch" else None,
    )
    init_stream_genesis(cfg, start_block=100, offline=True, seed=7)
    model_cfg = get_config("tiny")
    genesis_dir = cfg.checkpoints_dir / "seq_00000000"
    bad = tmp_path / "bad.teu"
    good = tmp_path / "good.teu"
    bad_sha = _make_delta(genesis_dir, model_cfg, bad, seed=1)
    good_sha = _make_delta(genesis_dir, model_cfg, good, seed=2)

    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        engine = StreamApplyEngine(cfg, db, master)
        try:
            def commit(block: int, path: Path, sha: str) -> None:
                db.record_block_commitments(block, [{
                    "block_number": block,
                    "extrinsic_index": 1,
                    "uid": 10,
                    "hotkey": "5HotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                    "sha256_hex": sha,
                    "object_key": str(path),
                    "commit_timestamp_utc": "2026-12-27T15:15:00Z",
                    "raw_payload": "m1s:1:test",
                }])

            commit(101, bad, bad_sha)
            engine._download_and_validate_one(db.get_next_unapplied_commitment())
            if stage == "apply":
                assert db.get_next_unapplied_commitment()["status"] == "ready"
                original = engine._validate_fragment_policy

                def policy(path, block_number):
                    if block_number == 101:
                        return None, "sparse_full_model_required_invalid_layout"
                    return original(path, block_number)

                monkeypatch.setattr(engine, "_validate_fragment_policy", policy)
                assert engine.apply_next_ready() is None

            skipped = db.list_commitments_by_status("skipped")
            assert len(skipped) == 1
            row = skipped[0]
            assert row["block_number"] == 101
            assert row["attempts"] == 1
            assert row["staged_path"] is None
            assert not (cfg.staging_dir / "101_1.teu").exists()
            reason = row["reject_reason"]
            assert reason and "sparse" in reason
            assert "download_failed" not in reason and "TypeError" not in reason

            skips = db.list_recent_skips()
            assert len(skips) == 1
            assert skips[0]["reason"] == reason
            assert skips[0]["commit_timestamp_utc"] == "2026-12-27T15:15:00Z"
            assert skips[0]["sha256_hex"] == bad_sha
            assert master.head_seq == 0

            # A later valid commitment from the same hotkey still applies.
            commit(102, good, good_sha)
            if stage == "prefetch":
                monkeypatch.setattr(
                    engine, "_validate_fragment_policy", lambda path, block_number: (None, None)
                )
            applied = engine.step_once(wait_prefetch=True)
            assert len(applied) == 1
            assert applied[0]["block_number"] == 102
        finally:
            engine.shutdown(wait=True)
