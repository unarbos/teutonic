"""Checkpoint overlap, queue ordering, and publication barriers on CPU."""
import json
import threading
from collections import Counter
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import init_checkpoint
from teutonic_m1.stream.master import FP32MasterState
from teutonic_m1.sync.gpu_worker import SyncGpuPool
from teutonic_m1.sync.validator import SyncResidualValidator


def test_save_waits_for_final_reply_and_handles_lost_notification(tmp_path):
    pool = SyncGpuPool.__new__(SyncGpuPool)
    pool._req_counter = 0
    pool._cmd_qs = [Queue()]
    pool._res_qs = [Queue()]
    replies = pool._res_qs[0]
    replies.put(dict(req_id=-1, op="shard_ready", name="stale"))
    for name in ("a", "b"):
        replies.put(dict(req_id=1, op="shard_ready", name=name))
    replies.put(dict(req_id=1, op="save_checkpoint", ok=True, manifest={"epoch": 3}))
    notify = Mock(side_effect=[OSError("pool unavailable"), None])
    result = pool.save_checkpoint(tmp_path, tokenizer_dir=tmp_path, epoch=3, prefix="p", on_shard=notify)
    assert [c.args[0] for c in notify.call_args_list] == ["a", "b"]
    assert pool._cmd_qs[0].get_nowait()["notify_shards"]
    assert replies.empty() and result == {"epoch": 3}


def test_streamed_export_overlaps_and_matches_serial(tmp_path, monkeypatch):
    genesis = tmp_path / "base"
    init_checkpoint("tiny", genesis, seed=9, dtype="bfloat16", offline=True)
    master = FP32MasterState.from_checkpoint(genesis, get_config("tiny"), head_seq=3)
    serial_dir = tmp_path / "serial"
    serial = master.export_bf16_checkpoint(serial_dir, seq=3, prefix="p", max_shard_size="1MB")
    started = threading.Event()
    calls, objects, uploaded = Counter(), {}, []
    lock = threading.Lock()
    first = [None]

    def upload(path, key, **kwargs):
        assert key == "p/" + path.name
        data = path.read_bytes()
        with lock:
            calls[path.name] += 1
            if path.name == first[0] and calls[path.name] == 1:
                started.set()
                raise OSError("first attempt interrupted")
            if path.name == "checkpoint_manifest.json":
                assert set(objects) == {f["path"] for f in serial["files"]}
            objects[path.name] = data
            uploaded.append(path.name)

    def export(directory, *, on_shard, epoch, prefix, **kwargs):
        count = 0

        def ready(name):
            nonlocal count
            count += 1
            assert (directory / name).read_bytes() == (serial_dir / name).read_bytes()
            if count == 1:
                first[0] = name
                on_shard(name)
                assert started.wait(5), "upload should begin before export completes"
            elif count > 2:  # Missing second notification must be recovered from manifest.
                on_shard(name)

        m = master.export_bf16_checkpoint(directory, seq=epoch, prefix=prefix,
                                          max_shard_size="1MB", on_shard=ready)
        assert count > 1
        return m

    v = SyncResidualValidator.__new__(SyncResidualValidator)
    v.gpu_pool = SimpleNamespace(save_checkpoint=export)
    v.genesis_dir = genesis
    v.r2_pub = SimpleNamespace(public_store=SimpleNamespace(upload_file=upload))
    sha = v._save_streaming_checkpoint(tmp_path / "streamed", "p", 3)
    assert sha == serial["checkpoint_sha256"]
    assert calls[first[0]] == 2 and calls["checkpoint_manifest.json"] == 1
    assert uploaded[-1] == "checkpoint_manifest.json"
    for entry in serial["files"]:
        name = entry["path"]
        assert objects[name] == (serial_dir / name).read_bytes()


@pytest.mark.parametrize("fault", ["missing", "truncated", "export_failed"])
def test_bad_export_does_not_publish_manifest(tmp_path, fault):
    uploaded = []
    def save(directory, **kw):
        if fault == "export_failed":
            raise RuntimeError("failure")
        if fault == "truncated":
            (directory / "model.safetensors").write_bytes(b"x")
        m = dict(prefix="p", file_count=1, files=[dict(path="model.safetensors", size=10)])
        (directory / "checkpoint_manifest.json").write_text(json.dumps(m))
        return m

    def upload(path, key, **kwargs):
        uploaded.append(key)

    v = SyncResidualValidator.__new__(SyncResidualValidator)
    v.gpu_pool = SimpleNamespace(save_checkpoint=save)
    v.genesis_dir = tmp_path
    v.r2_pub = SimpleNamespace(public_store=SimpleNamespace(upload_file=upload))
    with pytest.raises(RuntimeError):
        v._save_streaming_checkpoint(tmp_path, "p", 3)
    assert "p/checkpoint_manifest.json" not in uploaded
