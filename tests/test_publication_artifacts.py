"""Public per-epoch audit artifacts: eval_results.json, eval_audit.json, per_doc_losses, weights, index links."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from teutonic_m1.storage.publication import (
    annotate_indexes,
    build_epoch_publication,
    collect_eval_jobs,
    db_epoch_list,
    publish_epoch_artifacts,
    publish_eval_audit_start,
)
from teutonic_m1.storage.r2 import R2ArtifactStore, R2Config
from teutonic_m1.storage.state_db import ValidatorStateStore


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kw: Any) -> dict[str, Any]:
        self.objects[Key] = bytes(Body)
        return {"ETag": "fake"}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            class _NotFound(Exception):
                response = {"Error": {"Code": "404"}}

            raise _NotFound(Key)
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            class _NoSuchKey(Exception):
                response = {"Error": {"Code": "NoSuchKey"}}

            raise _NoSuchKey(Key)
        raw = self.objects[Key]
        return {"Body": SimpleNamespace(read=lambda: raw)}


def _store() -> tuple[R2ArtifactStore, _FakeS3]:
    fake = _FakeS3()
    cfg = R2Config(
        bucket="teutonic-mech1",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        access_key_id="k",
        secret_access_key="s",
        public_base_url="https://pub.example.r2.dev",
    )
    return R2ArtifactStore(cfg, s3_client=fake), fake


def _job(db: ValidatorStateStore, epoch: int, jt: str, key: str, losses: list[float]) -> None:
    db.start_eval_job(epoch, jt, key)
    db.complete_eval_job(epoch, jt, key, mean_loss=sum(losses) / len(losses), per_doc_losses=losses)


def _seed_multiroun_epoch(db: ValidatorStateStore) -> None:
    db.ensure_epoch(2, start_block=100, status="published")
    db.update_epoch(2, status="published", close_block=250, close_reason="fixed_window", next_checkpoint_sha256="next2")
    db.record_eval_seed(2, eval_seed_block=250, eval_seed_block_hash="0xabc", eval_seed=12345)
    for uid, hk, cb in ((1, "hk1", 120), (2, "hk2", 130), (3, "hk3", 140)):
        db.upsert_submission(
            2, uid, hotkey=hk, commit_block=cb, verification_status="verified",
            actual_sha256=f"sha{uid}", size_bytes=1000 + uid,
        )
    # round 0 (no prefix), rounds 1; cumulative rows overwrite un-prefixed keys
    r0_coal = [1.0, 1.2, 1.1, 1.3]
    r1_coal = [2.0, 2.2, 2.1, 2.3]
    _job(db, 2, "coalition", "1,2,3", r0_coal + r1_coal)
    # miner 1 helps (loo higher), miner 2 hurts, miner 3 neutral
    _job(db, 2, "loo", "left_out=1|2,3", [x + 0.1 for x in r0_coal + r1_coal])
    _job(db, 2, "loo", "left_out=2|1,3", [x - 0.1 for x in r0_coal + r1_coal])
    _job(db, 2, "loo", "left_out=3|1,2", list(r0_coal + r1_coal))
    _job(db, 2, "coalition", "round=1|1,2,3", r1_coal)
    _job(db, 2, "loo", "round=1|left_out=1|2,3", [x + 0.1 for x in r1_coal])
    _job(db, 2, "loo", "round=1|left_out=2|1,3", [x - 0.1 for x in r1_coal])
    _job(db, 2, "loo", "round=1|left_out=3|1,2", list(r1_coal))
    db.upsert_score(2, 1, hotkey="hk1", raw_delta=0.1, marginal_lcb=0.09, normalized_weight=1.0, status="computed")
    db.upsert_score(2, 2, hotkey="hk2", raw_delta=-0.1, marginal_lcb=0.0, normalized_weight=0.0, status="computed")
    db.upsert_score(2, 3, hotkey="hk3", raw_delta=0.0, marginal_lcb=0.0, normalized_weight=0.0, status="computed")
    db.record_weight_submission(
        epoch=2, window_start_epoch=0, window_end_epoch=2, window_size=3,
        normalized_weights={1: 1.0}, dests=[1], weights_u16=[65535], status="submitted",
        tx_hash="0xfeed", submitted_block=300,
    )


def test_collect_eval_jobs_separates_rounds_and_cumulative(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "s.db")
    _seed_multiroun_epoch(db)
    jobs = collect_eval_jobs(db, 2)
    assert sorted(jobs["rounds"]) == [0, 1]
    assert jobs["rounds"][0]["coalition"] == [1.0, 1.2, 1.1, 1.3]
    assert jobs["rounds"][1]["coalition"] == [2.0, 2.2, 2.1, 2.3]
    assert len(jobs["cumulative"]["coalition"]) == 8
    assert sorted(jobs["cumulative"]["loo"]) == [1, 2, 3]
    db.close()


def test_publish_epoch_artifacts_writes_full_record_and_links(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "s.db")
    _seed_multiroun_epoch(db)
    store, fake = _store()
    store.upload_json("latest.json", {"current_epoch": 3, "evaluating_epoch": 3})
    store.upload_json("published/chain_index.json", {"schema_version": 1, "current_epoch": 3, "epochs": [
        {"epoch": 2, "merge_manifest_key": "published/epoch_0002/merge_manifest.json"}]})
    store.upload_json("published/epoch_0002/merge_manifest.json", {
        "epoch": 2, "winning_deltas": [{"uid": 1, "weight": 1.0}]})
    store.upload_json("published/epoch_0002/submissions_manifest.json", {
        "epoch": 2, "base_checkpoint_sha256": "base2", "submissions": []})

    out = publish_epoch_artifacts(
        db, store, 2,
        local_dir=tmp_path / "pub",
        index_epochs=[0, 2, 3],
        audit={"epoch": 2, "eval_seed": 12345},
        eval_docs={0: ["d1", "d2"], 1: ["d3"]},
        rolling_info={"window_epochs": [0, 1, 2], "window_size": 3, "normalized_weights": {1: 1.0}},
        weights_result={"extrinsic_hash": "0xfeed", "dests": [1], "weights": [65535]},
    )
    res = json.loads(fake.objects["published/epoch_0002/eval_results.json"])
    assert res["epoch"] == 2 and res["finalized"] is True
    assert res["window"] == {"start_block": 100, "close_block": 250, "close_reason": "fixed_window"}
    assert res["base_checkpoint_sha256"] == "base2"
    assert res["eval_seed"] == 12345 and res["eval_seed_block_hash"] == "0xabc"
    assert res["rounds_completed"] == 2 and res["n_docs"] == 8
    assert abs(res["coalition_loss"] - (sum([1.0, 1.2, 1.1, 1.3, 2.0, 2.2, 2.1, 2.3]) / 8)) < 1e-12
    miners = {m["uid"]: m for m in res["miners"]}
    assert miners[1]["merged"] is True and miners[1]["marginal_lcb"] > 0
    assert miners[2]["merged"] is False and miners[2]["marginal_lcb"] == 0.0
    assert miners[1]["lora_url"].endswith("published/epoch_0002/submissions/uid_0001.safetensors")
    assert miners[1]["commit_block"] == 120 and miners[1]["size_bytes"] == 1001
    assert res["merged_uids"] == [1]
    assert res["weights_tx_hash"] == "0xfeed" and res["weights_submitted_block"] == 300
    assert res["merge_manifest_url"].endswith("published/epoch_0002/merge_manifest.json")
    assert res["rounds"][0]["eval_docs_url"].endswith("published/epoch_0002/eval_docs/round_00.jsonl")

    audit = json.loads(fake.objects["published/epoch_0002/eval_audit.json"])
    assert audit["eval_seed"] == 12345 and [d["round"] for d in audit["eval_docs"]] == [0, 1]
    docs0 = fake.objects["published/epoch_0002/eval_docs/round_00.jsonl"].decode().splitlines()
    assert json.loads(docs0[1]) == {"seq": 1, "doc_id": "d2"}
    pdl = json.loads(fake.objects["published/epoch_0002/per_doc_losses.json"])
    assert len(pdl["rounds"]) == 2 and len(pdl["cumulative"]["coalition"]) == 8
    w = json.loads(fake.objects["published/epoch_0002/weights.json"])
    assert w["tx_hash"] == "0xfeed" and w["weights_submitted_this_epoch"] is True
    assert (tmp_path / "pub" / "eval_results.json").is_file()

    latest = json.loads(fake.objects["latest.json"])
    mirror = json.loads(fake.objects["published/latest.json"])
    assert mirror == latest
    assert set(latest["epoch_artifacts"]) == {"0", "2", "3"}
    for name in ("submissions_manifest", "live_scores", "eval_results", "eval_audit", "merge_manifest"):
        assert latest["epoch_artifacts"]["2"][f"{name}_url"].startswith("https://pub.example.r2.dev/published/epoch_0002/")
    idx = json.loads(fake.objects["published/chain_index.json"])
    rows = {r["epoch"]: r for r in idx["epochs"]}
    assert set(rows) == {0, 2, 3}
    assert rows[2]["merge_manifest_key"] == "published/epoch_0002/merge_manifest.json"
    assert rows[0]["eval_results_url"].endswith("published/epoch_0000/eval_results.json")
    assert "dashboard.json" not in fake.objects
    assert out["uploaded"]
    db.close()


def test_single_round_epoch_and_skipped_weights(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "s.db")
    db.ensure_epoch(0, start_block=10, status="published")
    db.update_epoch(0, status="published", close_block=60, close_reason="timeout")
    db.upsert_submission(0, 7, hotkey="h7", commit_block=20, verification_status="verified", actual_sha256="s7")
    _job(db, 0, "coalition", "7", [3.0, 3.5])
    _job(db, 0, "loo", "left_out=7|", [3.2, 3.6])
    db.upsert_score(0, 7, hotkey="h7", raw_delta=0.15, marginal_lcb=0.1, normalized_weight=1.0,
                    weight_u16=65535, tx_hash="0xold", submitted_block=70, status="submitted")
    store, fake = _store()
    built = build_epoch_publication(db, store, 0)
    res = built["eval_results"]
    assert res["rounds_completed"] == 1 and res["n_docs"] == 2
    assert res["miners"][0]["merged"] is True
    assert built["weights"]["tx_hash"] == "0xold"
    assert db_epoch_list(db) == [0]

    # skipped hourly weights -> no tx attributed to this epoch
    built2 = build_epoch_publication(db, store, 0, weights_result={"skipped": True, "reason": "not_due"})
    assert built2["weights"]["tx_hash"] == "0xold"  # legacy per-epoch record still applies
    db.close()


def test_eval_audit_start_and_annotate_preserve_latest_fields(tmp_path: Path) -> None:
    store, fake = _store()
    url = publish_eval_audit_start(store, 4, {"epoch": 4, "eval_seed": 9})
    assert url.endswith("published/epoch_0004/eval_audit.json")
    assert json.loads(fake.objects["published/epoch_0004/eval_audit.json"])["eval_seed"] == 9
    store.upload_json("latest.json", {"current_epoch": 4, "checkpoint_sha256": "abc"})
    latest = annotate_indexes(store, [4])
    assert latest["checkpoint_sha256"] == "abc"
    assert latest["eval_audit_url"].endswith("published/epoch_0004/eval_audit.json")


def test_submissions_manifest_includes_size_bytes(tmp_path: Path) -> None:
    store, fake = _store()
    f = tmp_path / "a.safetensors"
    f.write_bytes(b"0123456789")
    out = store.publish_epoch_submissions(
        epoch=5, submissions=[{"uid": 9, "hotkey": "h", "local_path": str(f), "sha256": "x", "commit_block": 1}]
    )
    assert out["manifest"]["submissions"][0]["size_bytes"] == 10
