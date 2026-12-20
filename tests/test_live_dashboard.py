"""Live teutonic.ai dashboard JSON (mech1-dashboard.json) schema and eval progress."""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from teutonic_m1.dashboard.live import (
    EvalProgress,
    LiveDashboard,
    SiteDashboardPublisher,
    base_checkpoint_sha256,
    build_live_dashboard,
)
from teutonic_m1.storage.state_db import ValidatorStateStore


def _commit(uid, block, sha="ab" * 32, hk="5Hot"):
    return SimpleNamespace(uid=uid, hotkey=hk, sha256_prefix=sha, block=block,
                           raw_payload=f"m1:0:{sha}:submissions/x", url="submissions/x")


class FakeS3:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def put_object(self, **kw):
        if self.fail:
            raise RuntimeError("r2 down")
        self.calls.append(kw)
        return {}


def test_collecting_schema(tmp_path):
    db = ValidatorStateStore(tmp_path / "s.db")
    db.record_epoch_open(0, 9766218)
    d = build_live_dashboard(
        epoch=0, k=16, max_wait_blocks=360, start_block=9766218, current_block=9766260,
        commitments=[_commit(45, 9766253), _commit(181, 9766238), _commit(253, 9766254)],
        status="collecting", base_sha256="51228ee73f3f" + "0" * 52,
        eval_progress=EvalProgress().snapshot(), state_db=db,
    )
    json.dumps(d, allow_nan=False)
    assert d["schema_version"] == 1 and d["mech_id"] == 1
    p = d["pending"]
    assert p["epoch"] == 0 and p["k"] == 16 and p["quorum"] == 16
    assert p["n_pending"] == 3 and p["commitments_count"] == 3
    assert [c["uid"] for c in p["commitments"]] == [181, 45, 253]
    assert p["commitments"][0]["hotkey"] == "5Hot"
    assert p["commitments"][0]["payload"].startswith("m1:0:")
    assert p["start_block"] == 9766218 and p["current_block"] == 9766260
    assert p["max_wait_blocks"] == 360 and p["cutoff_block"] == 9766578
    assert p["base_sha256"].startswith("51228ee73f3f")
    assert p["base_checkpoint_sha256"] == p["base_sha256"]
    assert p["status"] == "collecting"
    ev = d["eval_progress"]
    assert ev["status"] == "idle" and ev["completed"] == 0 and ev["total"] == 0
    assert d["network"]["current_epoch"] == 0 and d["network"]["k"] == 16
    assert d["epochs"] == [] and d["history"] == []
    db.close()


def test_eval_progress_ticks_and_resume():
    pr = EvalProgress()
    pr.start(0, 17, total_workers=8, already_completed=["coalition"], eval_seqs=1024, eval_seq_len=1024)
    s = pr.snapshot()
    assert s["status"] == "evaluating" and s["completed"] == 1 and s["total"] == 17
    pr.job_started("coalition")
    pr.job_resumed("coalition")
    pr.job_finished("coalition")  # resumed pass must not be double counted
    assert pr.snapshot()["completed"] == 1
    seen = []

    def work(i):
        pr.job_started(f"loo:uid={i}")
        time.sleep(0.005)
        pr.job_finished(f"loo:uid={i}")
        seen.append(pr.snapshot()["completed"])

    ths = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    s = pr.snapshot()
    assert s["completed"] == 17 and sorted(seen) == list(range(2, 18))
    assert s["active_workers"] == 0 and s["eval_seqs"] == 1024
    pr.finish("done")
    s = pr.snapshot()
    assert s["status"] == "done" and s["completed"] == s["total"] == 17
    assert s["elapsed_s"] is not None


def test_publisher_only_writes_mech1_dashboard_and_never_raises():
    s3 = FakeS3()
    pub = SiteDashboardPublisher(bucket="teutonic-site", endpoint_url="", access_key_id="",
                                 secret_access_key="", s3_client=s3)
    assert pub.publish({"a": 1}) is True
    call = s3.calls[0]
    assert call["Key"] == "mech1-dashboard.json" and call["Bucket"] == "teutonic-site"
    assert call["CacheControl"] == "no-cache, must-revalidate"
    assert call["ContentType"].startswith("application/json")
    with pytest.raises(ValueError):
        SiteDashboardPublisher(bucket="b", endpoint_url="", access_key_id="", secret_access_key="",
                               s3_client=s3, key="dashboard.json")
    bad = SiteDashboardPublisher(bucket="b", endpoint_url="", access_key_id="", secret_access_key="",
                                 s3_client=FakeS3(fail=True), log=lambda m: None)
    assert bad.publish({"a": 1}) is False and bad.uploads_failed == 1


def test_live_dashboard_throttle_and_lifecycle():
    s3 = FakeS3()
    pub = SiteDashboardPublisher(bucket="teutonic-site", endpoint_url="", access_key_id="",
                                 secret_access_key="", s3_client=s3)
    dash = LiveDashboard(pub, epoch=0, k=16, max_wait_blocks=360, base_sha256="5122", min_interval_s=1000)
    dash.collecting(start_block=9766218, current_block=9766220, commitments=[], force=True)
    dash.collecting(start_block=9766218, current_block=9766221, commitments=[])  # throttled
    assert len(s3.calls) == 1
    dash.collecting(start_block=9766218, current_block=9766253, commitments=[_commit(45, 9766253)])
    assert len(s3.calls) == 2
    body = json.loads(s3.calls[-1]["Body"])
    assert body["pending"]["commitments_count"] == 1
    dash.closed(close_block=9766253, closed_by="quorum")
    dash.progress.start(0, 2, total_workers=8)
    dash.set_status("evaluating")
    body = json.loads(s3.calls[-1]["Body"])
    assert body["pending"]["status"] == "evaluating" and body["pending"]["closed_by"] == "quorum"
    assert body["eval_progress"]["total"] == 2
    dash.progress.finish("done")
    dash.set_status("published")
    body = json.loads(s3.calls[-1]["Body"])
    assert body["eval_progress"]["status"] == "done"
    assert body["pending"]["epoch"] == 1 and body["pending"]["commitments"] == []


def test_published_epoch_history_from_state_db(tmp_path):
    db = ValidatorStateStore(tmp_path / "s.db")
    db.record_epoch_open(0, 9766218)
    db.upsert_submission(0, 45, hotkey="5A", committed_sha256="aa", commit_block=9766253)
    db.upsert_submission(0, 7, hotkey="5B", committed_sha256="bb", commit_block=9766250)
    db.upsert_score(0, 45, raw_delta=-0.1, marginal_lcb=0.05, normalized_weight=1.0)
    db.upsert_score(0, 7, raw_delta=0.1, marginal_lcb=-0.05, normalized_weight=0.0)
    db.update_epoch(0, status="published", next_checkpoint_sha256="next123")
    d = build_live_dashboard(epoch=0, k=16, max_wait_blocks=360, start_block=9766218,
                             current_block=None, status="published", base_sha256="base0", state_db=db)
    assert [e["epoch"] for e in d["epochs"]] == [0]
    assert d["epochs"][0]["n_committed"] == 2 and d["epochs"][0]["n_merged"] == 1
    assert {h["uid"]: h["status"] for h in d["history"]} == {45: "merged", 7: "zero_reward"}
    assert d["network"]["base_sha256"] == "next123"
    assert d["pending"]["epoch"] == 1
    db.close()


def test_base_checkpoint_sha256_from_checkpoint_manifest(tmp_path):
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps({"checkpoint_sha256": "51228ee73f3f"}))
    assert base_checkpoint_sha256(tmp_path) == "51228ee73f3f"


def test_parallel_eval_reports_progress():
    from teutonic_m1.cli import run_eval_passes_parallel

    class Pool:
        urls = ["a", "b"]

        def __len__(self):
            return 2

        def loss_coalition(self, seqs, weighted):
            return SimpleNamespace(per_seq_nll=[1.0], mean_nll=1.0)

    jobs = [("coalition", "coalition", "1,2", [])] + [(u, "loo", f"left_out={u}", []) for u in (1, 2)]
    pr = EvalProgress()
    pr.start(0, len(jobs), total_workers=2)
    ticks = []
    res = run_eval_passes_parallel(Pool(), jobs, [], epoch=0, state_db=None, progress=pr,
                                   on_progress=lambda: ticks.append(pr.snapshot()["completed"]))
    assert set(res) == {"coalition", 1, 2}
    assert sorted(ticks) == [1, 2, 3]
    assert pr.snapshot()["completed"] == 3


def test_template_has_eval_slider_and_cache_busted_polling():
    from pathlib import Path
    import teutonic_m1.dashboard as dash

    html = (Path(dash.__file__).parent / "template.html").read_text()
    assert 'id="eval-progress"' in html and "LOO EVALUATIONS" in html
    assert 'fetch("{{DATA_URL}}?t=" + Date.now()' in html
    assert "renderEval(data.eval_progress" in html


def test_site_flag_parses(monkeypatch):
    from teutonic_m1.cli import _build_validator_parser

    monkeypatch.delenv("TEUTONIC_SITE_R2_ENV", raising=False)
    p = _build_validator_parser()
    a = p.parse_args(["--site-r2-env", "/x.env", "status"])
    assert str(a.site_r2_env) == "/x.env"
    assert p.parse_args(["status"]).site_r2_env is None


def test_miner_run_uses_miner_train_field():
    """Regression: `teutonic-miner run` referenced the non-existent EpochData.miner_slices."""
    import dataclasses
    import inspect

    from teutonic_m1 import cli
    from teutonic_m1.data.teutonic_dataset import EpochData

    fields = {f.name for f in dataclasses.fields(EpochData)}
    assert "miner_train" in fields and "miner_slices" not in fields
    src = inspect.getsource(cli.miner_main)
    assert "miner_slices" not in src
    assert "ep_data.miner_train[0]" in src


def test_published_epoch_includes_coalition_loss(tmp_path):
    import json as _json

    db = ValidatorStateStore(tmp_path / "loss.db")
    db.record_epoch_open(0, 9766218)
    for uid in (45, 181, 253):
        db.upsert_submission(0, uid, hotkey="5X", committed_sha256="aa", commit_block=9766253)
    db.upsert_score(0, 181, raw_delta=0.1276, marginal_lcb=0.1168, normalized_weight=1.0)
    key = "45,181,253"
    db.start_eval_job(0, "coalition", key)
    db.complete_eval_job(0, "coalition", key, mean_loss=7.8793, per_doc_losses=[7.8] * 1024)
    db.start_eval_job(0, "loo", "left_out=181|45,253")
    db.complete_eval_job(0, "loo", "left_out=181|45,253", mean_loss=8.0069, per_doc_losses=[8.0] * 1024)
    db.update_epoch(0, status="published")
    d = build_live_dashboard(epoch=0, k=16, max_wait_blocks=50, start_block=9766218,
                             current_block=None, status="published", base_sha256="b", state_db=db,
                             eval_seq_len=1024)
    row = d["epochs"][0]
    assert row["coalition_loss"] == 7.8793 and row["eval_loss_after_same_slice"] == 7.8793
    assert row["eval_tokens_count"] == 1024 * 1024
    assert d["network"]["latest_loss"] == 7.8793
    h = {r["uid"]: r for r in d["history"]}
    assert h[181]["loo_loss"] == 8.0069 and h[181]["coalition_loss"] == 7.8793
    _json.dumps(d, allow_nan=False)
    db.close()
