"""Run 6: reject cross-UID object keys and re-committed sha256s (earliest commit wins)."""

from teutonic_m1.sync.state_db import SyncStateDB
from teutonic_m1.sync.validator import commit_slot_reject_reason


def test_slot_must_match_committer():
    key = "submissions/stream/20261228T1420Z_u0666_s00_b70ec9f8.teu"
    assert commit_slot_reject_reason(666, key) is None
    assert commit_slot_reject_reason(1288, key) == "object_key_not_own_slot"
    assert commit_slot_reject_reason(1288, "submissions/stream/20261228T1420Z_u1288_s03_abcd.teu") is None
    assert commit_slot_reject_reason(5, "submissions/stream/whatever.teu") == "object_key_not_own_slot"


def _ins(db, ep, blk, ext, uid, sha):
    db.insert_submission(epoch=ep, block_number=blk, extrinsic_index=ext, uid=uid, hotkey=f"hk{uid}",
                         sha256_hex=sha, object_key=f"submissions/stream/x_u{uid:04d}_s00_t.teu",
                         commit_timestamp_utc="2026-12-28T00:00:00Z")


def test_earliest_sha_wins(tmp_path):
    db = SyncStateDB(tmp_path / "s.db")
    _ins(db, 23, 100, 5, 666, "AA")
    _ins(db, 23, 104, 1, 1288, "aa")
    _ins(db, 24, 200, 0, 7, "aa")
    assert not db.has_earlier_commit_with_sha("aa", 100, 5)
    assert db.has_earlier_commit_with_sha("aa", 104, 1)
    assert db.has_earlier_commit_with_sha("aa", 200, 0)
    assert db.has_earlier_commit_with_sha("aa", 100, 6)
    assert not db.has_earlier_commit_with_sha("bb", 300, 0)


def test_rejected_commit_does_not_claim_sha(tmp_path):
    db = SyncStateDB(tmp_path / "s.db")
    _ins(db, 24, 100, 0, 1288, "cc")  # front-run copy / early commit
    db.update_submission(24, 100, 0, status="rejected", reject_reason="object_key_not_own_slot")
    _ins(db, 24, 101, 0, 666, "cc")
    assert not db.has_earlier_commit_with_sha("cc", 101, 0)
    _ins(db, 24, 102, 0, 7, "cc")
    assert db.has_earlier_commit_with_sha("cc", 102, 0)  # owner's pending/accepted commit still blocks copies
