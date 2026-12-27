"""Startup recovery of commitments orphaned in 'downloading' by a validator restart."""

from __future__ import annotations

from pathlib import Path

from teutonic_m1.stream.state_db import StreamStateDB


def _row(block: int, ext: int) -> dict:
    return {
        "block_number": block,
        "extrinsic_index": ext,
        "uid": 1,
        "hotkey": "5HotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "sha256_hex": "ab" * 32,
        "object_key": f"submissions/{block}_{ext}.teu",
        "commit_timestamp_utc": "2026-12-27T16:00:00Z",
        "raw_payload": "m1s:1:x",
    }


def _status(db: StreamStateDB, block: int, ext: int) -> str:
    rows = db.list_unapplied_commitments(limit=100)
    return next(str(r["status"]) for r in rows if int(r["block_number"]) == block and int(r["extrinsic_index"]) == ext)


def test_startup_resets_orphaned_downloading_commitments(tmp_path: Path) -> None:
    db_path = tmp_path / "stream_state.db"
    with StreamStateDB(db_path) as db:
        db.record_block_commitments(200, [_row(200, 1)])
        db.record_block_commitments(201, [_row(201, 2)])
        db.record_block_commitments(202, [_row(202, 3)])
        db.update_commitment_status(200, 1, "downloading", increment_attempts=True)
        db.update_commitment_status(201, 2, "ready", staged_path=str(tmp_path / "201_2.teu"))
        db.update_commitment_status(202, 3, "rejected", reject_reason="bad")

    # Simulated restart: reopen the DB and run startup recovery.
    with StreamStateDB(db_path) as db:
        assert _status(db, 200, 1) == "downloading"
        assert db.reset_orphaned_downloading_commitments() == 1
        assert _status(db, 200, 1) == "pending"
        assert _status(db, 201, 2) == "ready"
        rows = {int(r["block_number"]): r for r in db.list_unapplied_commitments(limit=100)}
        assert rows[200]["staged_path"] is None
        # Idempotent: nothing left to reset.
        assert db.reset_orphaned_downloading_commitments() == 0
        rejected = db.list_commitments_by_status("rejected")
        assert [int(r["block_number"]) for r in rejected] == [202]
