"""History guard: the live dashboard must not republish a smaller epoch history."""

import json
import sqlite3

from teutonic_m1.dashboard import history_guard
from teutonic_m1.dashboard.history_guard import guard_history
from teutonic_m1.dashboard.live import LiveDashboard, SiteDashboardPublisher, build_live_dashboard
from teutonic_m1.storage.state_db import ValidatorStateStore


class FakeS3:
    def __init__(self):
        self.calls = []

    def put_object(self, **kw):
        self.calls.append(kw)
        return {}


def _full_db(path):
    db = ValidatorStateStore(path)
    for e in range(3):
        db.record_epoch_open(e, 1000 + 10 * e)
        db.update_epoch(e, status="published")
        for uid in (1, 2):
            db.upsert_submission(e, uid, hotkey=f"5Hot{uid}", committed_sha256="ab" * 32,
                                 commit_block=1001 + 10 * e, verification_status="verified")
            db.upsert_score(e, uid, hotkey=f"5Hot{uid}", raw_delta=0.01 * uid,
                            marginal_lcb=0.001, normalized_weight=0.5)
        db.start_eval_job(e, "coalition", "1,2")
        db.complete_eval_job(e, "coalition", "1,2", mean_loss=3.0 - e, per_doc_losses=[3.0 - e] * 8)
    return db


def _strip_history(path):
    """Simulate a DB rebuilt without old miner_submissions / eval_jobs rows."""
    c = sqlite3.connect(path)
    c.execute("delete from miner_submissions where epoch < 2")
    c.execute("delete from eval_jobs where epoch < 2")
    c.commit()
    c.close()


def _build(db):
    return build_live_dashboard(epoch=3, k=8, max_wait_blocks=150, start_block=1030, current_block=1031,
                                state_db=db, eval_seq_len=1024)


def _dash(tmp_path, db, s3):
    pub = SiteDashboardPublisher(bucket="b", endpoint_url="x", access_key_id="a", secret_access_key="s",
                                 s3_client=s3, local_copy=tmp_path / "mech1-dashboard.json")
    return LiveDashboard(pub, epoch=3, k=8, max_wait_blocks=150, base_sha256=None, state_db=db)


def _uploaded(s3):
    return json.loads(s3.calls[-1]["Body"])


def test_lost_history_is_filled_from_archive(tmp_path):
    db = _full_db(tmp_path / "s.db")
    s3 = FakeS3()
    dash = _dash(tmp_path, db, s3)
    assert dash.publish()
    full = _uploaded(s3)
    assert len(full["history"]) == 6
    assert (tmp_path / "mech1-dashboard-history.json").is_file()

    _strip_history(tmp_path / "s.db")
    degraded = _build(ValidatorStateStore(tmp_path / "s.db"))
    assert len(degraded["history"]) == 2  # what the unguarded builder would publish

    dash2 = _dash(tmp_path, ValidatorStateStore(tmp_path / "s.db"), s3)
    assert dash2.publish()
    out = _uploaded(s3)
    assert out["history"] == full["history"]
    assert [e["coalition_loss"] for e in out["epochs"]] == [e["coalition_loss"] for e in full["epochs"]]
    assert [e["n_committed"] for e in out["epochs"]] == [2, 2, 2]
    assert out["network"]["initial_loss"] == full["network"]["initial_loss"]


def test_lost_history_is_filled_from_public_records(tmp_path, monkeypatch):
    db = _full_db(tmp_path / "s.db")
    full = _build(db)
    _strip_history(tmp_path / "s.db")
    public = {}
    for e in range(3):
        public[f"published/epoch_{e:04d}/eval_results.json"] = {
            "finalized": True, "coalition_loss": 3.0 - e,
            "miners": [{"uid": u, "hotkey": f"5Hot{u}", "lora_sha256": "ab" * 32, "commit_block": 1001 + 10 * e,
                        "verification_status": "verified", "rejection_reason": None, "raw_delta": 0.01 * u,
                        "marginal_lcb": 0.001, "normalized_weight": 0.5, "loo_loss": None} for u in (1, 2)],
        }
        public[f"published/epoch_{e:04d}/per_doc_losses.json"] = {"cumulative": {"coalition": [3.0 - e] * 8, "loo": {}}}
    monkeypatch.setattr(history_guard, "_fetch_public", lambda base, key, timeout=15.0: public.get(key))
    history_guard._public_cache.clear()
    history_guard._public_failed_at.clear()

    degraded = _build(ValidatorStateStore(tmp_path / "s.db"))
    out, ok = guard_history(degraded, archive_path=tmp_path / "arch.json", previous_path=None,
                            public_base="https://public.example", eval_seq_len=1024, log=lambda m: None)
    assert ok
    assert [(h["epoch"], h["uid"], h["status"]) for h in out["history"]] == \
           [(h["epoch"], h["uid"], h["status"]) for h in full["history"]]
    assert [e["coalition_loss"] for e in out["epochs"]] == [3.0, 2.0, 1.0]
    assert [e["eval_sequences"] for e in out["epochs"]] == [8, 8, 8]


def test_unrecoverable_smaller_history_is_not_published(tmp_path, monkeypatch):
    db = _full_db(tmp_path / "s.db")
    s3 = FakeS3()
    dash = _dash(tmp_path, db, s3)
    assert dash.publish()
    before = (tmp_path / "mech1-dashboard.json").read_bytes()
    # No archive and public records unreachable.
    (tmp_path / "mech1-dashboard-history.json").unlink()
    monkeypatch.setattr(history_guard, "_fetch_public", lambda base, key, timeout=15.0: None)
    history_guard._public_cache.clear()
    history_guard._public_failed_at.clear()
    _strip_history(tmp_path / "s.db")
    dash2 = _dash(tmp_path, ValidatorStateStore(tmp_path / "s.db"), s3)
    assert dash2.publish() is False
    assert len(s3.calls) == 1
    assert (tmp_path / "mech1-dashboard.json").read_bytes() == before


def test_intact_db_publishes_unchanged(tmp_path):
    db = _full_db(tmp_path / "s.db")
    s3 = FakeS3()
    dash = _dash(tmp_path, db, s3)
    built = dash.snapshot()
    assert dash.publish()
    out = _uploaded(s3)
    for k in ("history", "epochs", "network"):
        assert out[k] == built[k]
