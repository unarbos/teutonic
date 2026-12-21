"""Tests for snapshot cadence (every 4 epochs), serialized background snapshot uploads, and R2 pruning."""

from __future__ import annotations

import fcntl
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.cli import _build_validator_parser, should_trigger_snapshot, spawn_background_snapshot
from teutonic_m1.storage.r2 import (
    CHAIN_INDEX_KEY,
    R2ArtifactStore,
    R2Config,
    checkpoint_prefix,
    published_merge_manifest_key,
)

BUCKET = "teutonic-mech1"


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    def _missing(self, code: str) -> Exception:
        err = RuntimeError(code)
        err.response = {"Error": {"Code": code}}  # type: ignore[attr-defined]
        return err

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise self._missing("404")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise self._missing("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[Key] = bytes(Body)
        return {}

    def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: Any = None, Config: Any = None) -> None:
        self.objects[Key] = Path(Filename).read_bytes()

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.deleted.append(Key)
        self.objects.pop(Key, None)


def make_store(fake: FakeS3) -> R2ArtifactStore:
    cfg = R2Config(bucket=BUCKET, endpoint_url="https://example.invalid", public_base_url="https://pub.invalid",
                   access_key_id="k", secret_access_key="s")
    return R2ArtifactStore(cfg, s3_client=fake)


def jget(fake: FakeS3, key: str) -> Any:
    return json.loads(fake.objects[key].decode())


def jput(fake: FakeS3, key: str, obj: Any) -> None:
    fake.objects[key] = json.dumps(obj).encode()


AUDIT_NAMES = [
    "merge_manifest.json", "eval_results.json", "eval_audit.json", "per_doc_losses.json",
    "weights.json", "live_scores.json", "submissions_manifest.json",
]
SNAP_FILES = ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json"]


def seed_world(fake: FakeS3, snapshot_epochs: list[int], n_epochs: int = 13) -> None:
    """Build chain_index + per-epoch published artifacts; upload snapshot files for snapshot_epochs."""
    epochs = []
    for e in range(n_epochs):
        p = f"published/epoch_{e:04d}"
        for name in AUDIT_NAMES:
            if name == "merge_manifest.json":
                continue
            jput(fake, f"{p}/{name}", {"epoch": e, "artifact": name})
        fake.objects[f"{p}/submissions/uid_0001.safetensors"] = b"lora"
        nxt = e + 1
        mm = {
            "epoch": e, "next_epoch": nxt, "parent_epoch": e,
            "full_snapshot_available": nxt in snapshot_epochs,
            "winning_deltas": [{"uid": 1, "object_key": f"{p}/uid_0001.safetensors"}],
        }
        jput(fake, published_merge_manifest_key(e), mm)
        epochs.append({
            "epoch": e, "next_epoch": nxt, "full_snapshot_available": nxt in snapshot_epochs,
            "merge_manifest_key": published_merge_manifest_key(e),
        })
    for s in snapshot_epochs:
        pre = checkpoint_prefix(s)
        files = []
        for f in SNAP_FILES:
            fake.objects[f"{pre}/{f}"] = b"weights-" + f.encode()
            files.append({"path": f, "size": 1, "sha256": "x"})
        jput(fake, f"{pre}/checkpoint_manifest.json", {"epoch": s, "files": files})
    latest = max(snapshot_epochs)
    jput(fake, CHAIN_INDEX_KEY, {
        "schema_version": 1,
        "current_epoch": n_epochs,
        "full_snapshots": sorted(set(snapshot_epochs) | {0}),
        "latest_full_snapshot_epoch": latest,
        "latest_full_snapshot_prefix": checkpoint_prefix(latest),
        "epochs": epochs,
    })
    jput(fake, "latest.json", {"current_epoch": n_epochs, "latest_full_snapshot_epoch": latest})


def snapshot_keys(fake: FakeS3, e: int) -> list[str]:
    pre = checkpoint_prefix(e) + "/"
    return sorted(k for k in fake.objects if k.startswith(pre))


# ---------------------------------------------------------------- cadence defaults

def test_default_snapshot_every_epochs_is_4() -> None:
    parser = _build_validator_parser()
    args = parser.parse_args(["run-epoch", "--epoch", "1", "--base-checkpoint", "/tmp/b", "--eval-server-url", "http://x"])
    assert args.snapshot_every_epochs == 4
    assert args.keep_full_snapshots == 2
    snap = parser.parse_args(["publish-snapshot", "--epoch", "4", "--checkpoint-dir", "/tmp/x"])
    assert snap.keep_full_snapshots == 2
    assert [e for e in range(0, 13) if should_trigger_snapshot(e, args.snapshot_every_epochs)] == [4, 8, 12]


def test_spawn_passes_keep_full_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class P:
        pid = 1

    def fake_popen(cmd: list[str], **kw: Any) -> P:
        captured["cmd"] = cmd
        return P()

    monkeypatch.setattr("teutonic_m1.cli.subprocess.Popen", fake_popen)
    spawn_background_snapshot(epoch=4, checkpoint_dir=tmp_path / "c", work_dir=tmp_path / "w", log_dir=tmp_path / "l")
    cmd = captured["cmd"]
    assert cmd[cmd.index("--keep-full-snapshots") + 1] == "2"
    spawn_background_snapshot(epoch=8, checkpoint_dir=tmp_path / "c", work_dir=tmp_path / "w",
                              log_dir=tmp_path / "l", keep_full_snapshots=3)
    assert captured["cmd"][captured["cmd"].index("--keep-full-snapshots") + 1] == "3"


# ---------------------------------------------------------------- pruning

def test_prune_keeps_epoch0_and_latest_two_and_preserves_audit_artifacts() -> None:
    fake = FakeS3()
    seed_world(fake, [0, 4, 8, 12])
    store = make_store(fake)
    res = store.prune_full_snapshots(keep_full_snapshots=2)
    assert res["pruned"] == [4]
    assert res["kept"] == [0, 8, 12]
    assert res["errors"] == []

    # Epoch 0 + latest two snapshots intact
    for e in (0, 8, 12):
        assert snapshot_keys(fake, e) == sorted(
            [f"{checkpoint_prefix(e)}/{f}" for f in SNAP_FILES] + [f"{checkpoint_prefix(e)}/checkpoint_manifest.json"]
        )
    # Older intermediate snapshot 4: shards + manifest gone
    assert snapshot_keys(fake, 4) == []
    assert all(k.startswith(checkpoint_prefix(4) + "/") for k in fake.deleted)

    # Audit + LoRA artifacts of every epoch untouched (including pruned epoch's producer epoch 3 and epoch 4)
    for e in range(13):
        p = f"published/epoch_{e:04d}"
        for name in AUDIT_NAMES:
            assert f"{p}/{name}" in fake.objects, (e, name)
        assert f"{p}/submissions/uid_0001.safetensors" in fake.objects

    ci = jget(fake, CHAIN_INDEX_KEY)
    assert ci["full_snapshots"] == [0, 8, 12]
    assert ci["latest_full_snapshot_epoch"] == 12
    rows = {r["epoch"]: r for r in ci["epochs"]}
    assert rows[3]["full_snapshot_available"] is False  # merge that produced checkpoint 4
    assert rows[7]["full_snapshot_available"] is True
    assert rows[11]["full_snapshot_available"] is True
    mm3 = jget(fake, published_merge_manifest_key(3))
    assert mm3["full_snapshot_available"] is False
    assert mm3["winning_deltas"] == [{"uid": 1, "object_key": "published/epoch_0003/uid_0001.safetensors"}]
    assert jget(fake, published_merge_manifest_key(4))["epoch"] == 4  # epoch 4's own manifest untouched flag-wise
    assert jget(fake, published_merge_manifest_key(7))["full_snapshot_available"] is True
    assert jget(fake, "latest.json")["latest_full_snapshot_epoch"] == 12


def test_prune_multiple_old_snapshots_and_epoch0_never_pruned() -> None:
    fake = FakeS3()
    seed_world(fake, [0, 2, 4, 6, 8, 10], n_epochs=11)
    res = make_store(fake).prune_full_snapshots(keep_full_snapshots=2)
    assert res["pruned"] == [2, 4, 6]
    assert jget(fake, CHAIN_INDEX_KEY)["full_snapshots"] == [0, 8, 10]
    assert snapshot_keys(fake, 0)
    for e in (2, 4, 6):
        assert snapshot_keys(fake, e) == []
    for e in (8, 10):
        assert snapshot_keys(fake, e)


def test_prune_disabled_with_zero_and_noop_when_within_limit() -> None:
    fake = FakeS3()
    seed_world(fake, [0, 4, 8, 12])
    before = dict(fake.objects)
    res = make_store(fake).prune_full_snapshots(keep_full_snapshots=0)
    assert res.get("disabled") is True and fake.deleted == [] and fake.objects == before

    fake2 = FakeS3()
    seed_world(fake2, [0, 8, 12])
    res2 = make_store(fake2).prune_full_snapshots(keep_full_snapshots=2)
    assert res2["pruned"] == [] and fake2.deleted == []


def test_prune_never_deletes_protected_names_or_escaping_paths() -> None:
    fake = FakeS3()
    seed_world(fake, [0, 4, 8, 12])
    pre = checkpoint_prefix(4)
    m = jget(fake, f"{pre}/checkpoint_manifest.json")
    m["files"] += [{"path": "merge_manifest.json"}, {"path": "../../published/epoch_0004/weights.json"},
                   {"path": "submissions/uid_0001.safetensors"}]
    jput(fake, f"{pre}/checkpoint_manifest.json", m)
    fake.objects[f"{pre}/merge_manifest.json"] = b"{}"
    make_store(fake).prune_full_snapshots(keep_full_snapshots=2)
    assert f"{pre}/merge_manifest.json" in fake.objects
    assert "published/epoch_0004/weights.json" in fake.objects
    assert not any(k.startswith("published/") or k.startswith("loras/") for k in fake.deleted)


def test_prune_is_best_effort_on_delete_error() -> None:
    fake = FakeS3()
    seed_world(fake, [0, 4, 8, 12])

    def boom(Bucket: str, Key: str) -> None:
        raise RuntimeError("AccessDenied")

    fake.delete_object = boom  # type: ignore[method-assign]
    res = make_store(fake).prune_full_snapshots(keep_full_snapshots=2)
    assert res["pruned"] == []
    assert res["errors"]
    assert jget(fake, CHAIN_INDEX_KEY)["full_snapshots"] == [0, 4, 8, 12]


# ---------------------------------------------------------------- publish-snapshot CLI: lock + stale skip

def _ckpt(tmp_path: Path, tag: str) -> Path:
    d = tmp_path / f"ckpt_{tag}"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"w" + tag.encode())
    return d


@pytest.fixture()
def fake_r2(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    fake = FakeS3()
    monkeypatch.setattr("teutonic_m1.cli.R2Config.from_env", classmethod(lambda cls, env=None: None))
    monkeypatch.setattr("teutonic_m1.cli.R2ArtifactStore", lambda cfg: make_store(fake))
    return fake


def test_publish_snapshot_uploads_marks_and_prunes(tmp_path: Path, fake_r2: FakeS3) -> None:
    from teutonic_m1.cli import validator_main

    seed_world(fake_r2, [0, 4, 8])
    rc = validator_main(["publish-snapshot", "--epoch", "12", "--checkpoint-dir", str(_ckpt(tmp_path, "12")),
                         "--lock-file", str(tmp_path / "snap.lock")])
    assert rc == 0
    ci = jget(fake_r2, CHAIN_INDEX_KEY)
    assert ci["full_snapshots"] == [0, 8, 12]
    assert ci["latest_full_snapshot_epoch"] == 12
    assert snapshot_keys(fake_r2, 4) == []
    assert snapshot_keys(fake_r2, 12)
    assert jget(fake_r2, "latest.json")["latest_full_snapshot_epoch"] == 12


def test_publish_snapshot_keep_zero_disables_pruning(tmp_path: Path, fake_r2: FakeS3) -> None:
    from teutonic_m1.cli import validator_main

    seed_world(fake_r2, [0, 4, 8])
    rc = validator_main(["publish-snapshot", "--epoch", "12", "--checkpoint-dir", str(_ckpt(tmp_path, "12")),
                         "--lock-file", str(tmp_path / "snap.lock"), "--keep-full-snapshots", "0"])
    assert rc == 0
    assert jget(fake_r2, CHAIN_INDEX_KEY)["full_snapshots"] == [0, 4, 8, 12]
    assert snapshot_keys(fake_r2, 4)


def test_publish_snapshot_prune_failure_does_not_fail_publish(
    tmp_path: Path, fake_r2: FakeS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    from teutonic_m1.cli import validator_main

    seed_world(fake_r2, [0, 4, 8])

    def boom(self: Any, **kw: Any) -> Any:
        raise RuntimeError("prune exploded")

    monkeypatch.setattr(R2ArtifactStore, "prune_full_snapshots", boom)
    rc = validator_main(["publish-snapshot", "--epoch", "12", "--checkpoint-dir", str(_ckpt(tmp_path, "12")),
                         "--lock-file", str(tmp_path / "snap.lock")])
    assert rc == 0
    assert jget(fake_r2, CHAIN_INDEX_KEY)["latest_full_snapshot_epoch"] == 12


def test_stale_snapshot_skipped_when_newer_already_published(tmp_path: Path, fake_r2: FakeS3) -> None:
    from teutonic_m1.cli import validator_main

    seed_world(fake_r2, [0, 8, 12])
    rc = validator_main(["publish-snapshot", "--epoch", "8", "--checkpoint-dir", str(_ckpt(tmp_path, "old8")),
                         "--lock-file", str(tmp_path / "snap.lock")])
    assert rc == 0
    ci = jget(fake_r2, CHAIN_INDEX_KEY)
    assert ci["latest_full_snapshot_epoch"] == 12
    assert ci["full_snapshots"] == [0, 8, 12]
    assert f"{checkpoint_prefix(8)}/model.safetensors" not in fake_r2.objects  # nothing uploaded


def test_publish_snapshot_waits_for_lock_then_skips_if_newer_finished(tmp_path: Path, fake_r2: FakeS3,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    from teutonic_m1.cli import validator_main

    seed_world(fake_r2, [0, 4])
    lock_file = tmp_path / "snapshot-upload.lock"
    holder = open(lock_file, "a+")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
    result: dict[str, Any] = {}

    def run() -> None:
        result["rc"] = validator_main(["publish-snapshot", "--epoch", "8", "--checkpoint-dir", str(_ckpt(tmp_path, "8")),
                                       "--lock-file", str(lock_file)])

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.5)
    assert t.is_alive(), "publish-snapshot should block while another upload holds the lock"
    assert snapshot_keys(fake_r2, 8) == []
    # While we hold the lock, pretend a newer snapshot (epoch 12) finished publishing.
    ci = jget(fake_r2, CHAIN_INDEX_KEY)
    ci["full_snapshots"] = [0, 4, 12]
    ci["latest_full_snapshot_epoch"] = 12
    jput(fake_r2, CHAIN_INDEX_KEY, ci)
    fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
    holder.close()
    t.join(timeout=10)
    assert not t.is_alive()
    assert result["rc"] == 0
    out = capsys.readouterr().out
    assert "[snapshot] waiting for snapshot_upload.lock" in out
    assert "Skipping epoch 8" in out
    assert snapshot_keys(fake_r2, 8) == []
    assert jget(fake_r2, CHAIN_INDEX_KEY)["latest_full_snapshot_epoch"] == 12


def test_publish_snapshot_serializes_behind_lock_then_uploads(tmp_path: Path, fake_r2: FakeS3) -> None:
    from teutonic_m1.cli import validator_main

    seed_world(fake_r2, [0, 4])
    lock_file = tmp_path / "snapshot-upload.lock"
    holder = open(lock_file, "a+")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
    result: dict[str, Any] = {}
    ck = _ckpt(tmp_path, "8")

    t = threading.Thread(target=lambda: result.__setitem__(
        "rc", validator_main(["publish-snapshot", "--epoch", "8", "--checkpoint-dir", str(ck),
                              "--lock-file", str(lock_file)])))
    t.start()
    time.sleep(0.5)
    assert t.is_alive() and snapshot_keys(fake_r2, 8) == []
    fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
    holder.close()
    t.join(timeout=10)
    assert result["rc"] == 0
    assert snapshot_keys(fake_r2, 8)
    assert jget(fake_r2, CHAIN_INDEX_KEY)["latest_full_snapshot_epoch"] == 8
