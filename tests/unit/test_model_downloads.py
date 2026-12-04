import hashlib
import json
from contextlib import ExitStack
from io import BytesIO
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from teutonic.evaluator.cache_lock import cache_lock
from teutonic.evaluator.model_downloads import ModelDownloads
from teutonic.evaluation.protocol_v2 import R2Artifact
from teutonic.storage.artifacts import R2ArtifactResolver, model_digest_from_inventory


@pytest.mark.parametrize("failed_role", ["king", "challenger"])
def test_download_failure_is_raised_by_both_check_and_gate(failed_role):
    calls = []

    def resolve(role):
        calls.append(role)
        if role == failed_role:
            raise ValueError("fixture integrity failure")
        return role + "-verified"

    with ModelDownloads(SimpleNamespace(resolve=resolve), "king", "challenger") as downloads:
        with pytest.raises(ValueError, match="integrity failure"):
            downloads.result()
        with pytest.raises(ValueError, match="integrity failure"):
            downloads.check()
        assert downloads.status()[failed_role]["state"] == "failed"
    assert calls == (["king"] if failed_role == "king" else ["king", "challenger"])


def test_reference_failure_joins_downloader_before_cache_cleanup(tmp_path):
    started, finish, returned = Event(), Event(), Event()
    downloads = []
    calls, errors = [], []

    def resolve(role):
        calls.append(role)
        started.set()
        assert finish.wait(5)
        with cache_lock(tmp_path, cleanup=True) as free:
            assert not free
        return str(tmp_path / role)

    def evaluation():
        try:
            with ExitStack() as stack:
                stack.enter_context(cache_lock(tmp_path))
                pending = stack.enter_context(ModelDownloads(SimpleNamespace(resolve=resolve), "king", "challenger"))
                downloads.append(pending)
                assert started.wait(5)
                raise RuntimeError("reference failed")
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            returned.set()

    thread = Thread(target=evaluation)
    thread.start()
    try:
        assert started.wait(5)
        # Wait for the exit path, not a timing-dependent sleep. The writer must
        # still be joined before the surrounding cache-lock context can exit.
        while not downloads:
            assert not returned.wait(0.01)
        assert downloads[0]._stop.wait(5)
        assert not returned.is_set()
        with cache_lock(tmp_path, cleanup=True) as free:
            assert not free
    finally:
        finish.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert returned.is_set()
    assert errors == ["reference failed"]
    assert calls == ["king"]  # No new challenger transfer after cancellation.
    with cache_lock(tmp_path, cleanup=True) as free:
        assert free


def test_only_complete_snapshots_are_returned():
    with ModelDownloads(SimpleNamespace(resolve=lambda role: role + "-verified"), "king", "challenger") as downloads:
        assert downloads.result() == {"king": "king-verified", "challenger": "challenger-verified"}
        assert all(row["state"] == "verified" for row in downloads.status().values())
        assert downloads.elapsed_seconds >= 0


@pytest.mark.parametrize("cached", [False, True])
def test_sampling_tokenizer_uses_only_pinned_metadata_while_weights_download(tmp_path, cached):
    objects, reads = {}, []
    tokenizer = b"fixture-tokenizer"

    def artifact(label, limit):
        files = {
            "tokenizer.json": tokenizer,
            "config.json": json.dumps({"max_position_embeddings": limit}).encode(),
            "model.safetensors": label.encode(),
        }
        entries = [(name, len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()]
        digest = model_digest_from_inventory(entries)
        prefix = f"models/sha256/{digest}/"
        objects.update({prefix + name: data for name, data in files.items()})
        objects[prefix + "manifest.json"] = json.dumps({
            "files": [dict(path=name, size=size, sha256=sha256) for name, size, sha256 in entries],
        }).encode()
        return R2Artifact("teutonic-models-enam", prefix, digest)

    def get_object(*, Bucket, Key):
        assert Bucket == "teutonic-models-enam"
        reads.append(Key)
        return {"Body": BytesIO(objects[Key])}

    king, challenger = artifact("king", 8192), artifact("challenger", 4096)
    cache = tmp_path / "weights"
    unrelated = cache / ("a" * 64)
    unrelated.mkdir(parents=True)
    (unrelated / "tokenizer.json").write_bytes(b"x" * len(tokenizer))
    if cached:
        matching = cache / ("b" * 64)
        matching.mkdir()
        (matching / "tokenizer.json").write_bytes(tokenizer)
    resolver = R2ArtifactResolver(cache, s3_client=SimpleNamespace(get_object=get_object))
    started, release = Event(), Event()

    def resolve(artifact):
        if artifact == challenger:
            started.set()
            assert release.wait(5)
        return artifact.expected_digest

    resolver.resolve = resolve
    with ModelDownloads(resolver, king, challenger) as downloads:
        try:
            assert started.wait(5)
            path, limit = downloads.prepare_sampling_tokenizer(tmp_path / "sampling")
            assert downloads.status()["challenger"]["state"] == "downloading"
            assert limit == 4096 and (path / "tokenizer.json").read_bytes() == tokenizer
        finally:
            release.set()
    assert reads[:4] == [
        king.prefix + "manifest.json", challenger.prefix + "manifest.json",
        king.prefix + "config.json", challenger.prefix + "config.json",
    ]
    assert reads[4:] == ([] if cached else [king.prefix + "tokenizer.json"])
    # A manifest with the right filenames is insufficient if its inventory hash changes.
    objects[challenger.prefix + "manifest.json"] = objects[king.prefix + "manifest.json"]
    assert downloads.prepare_sampling_tokenizer(tmp_path / "tampered") is None
    assert not (tmp_path / "tampered").exists()
