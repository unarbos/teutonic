"""Tests for R2ArtifactStore, checkpoint manifests, and resumable HTTP downloader."""

from __future__ import annotations

import functools
import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.storage.r2 import (
    R2ArtifactStore,
    R2Config,
    build_checkpoint_manifest,
    canonical_checkpoint_sha256,
    download_checkpoint,
    download_file_with_resume,
    sha256_file,
)


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.meta: dict[tuple[str, str], dict[str, Any]] = {}
        self.multiparts: dict[str, tuple[str, str]] = {}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("NotFound")
            err.response = {"Error": {"Code": "404"}}  # type: ignore[attr-defined]
            raise err
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        self.meta[(Bucket, Key)] = kwargs
        return {"ETag": '"fake"'}

    def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: Any = None, Config: Any = None) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.meta[(Bucket, Key)] = ExtraArgs or {}

    def create_multipart_upload(self, Bucket: str, Key: str, **kwargs: Any) -> dict[str, Any]:
        uid = f"upload-{len(self.multiparts) + 1}"
        self.multiparts[uid] = (Bucket, Key)
        return {"UploadId": uid}

    def generate_presigned_url(self, ClientMethod: str, Params: dict[str, Any], ExpiresIn: int = 3600) -> str:
        return f"https://presigned.example/{ClientMethod}/{Params.get('Key')}?part={Params.get('PartNumber', 0)}"

    def complete_multipart_upload(self, Bucket: str, Key: str, UploadId: str, MultipartUpload: Any) -> dict[str, Any]:
        return {"Location": f"https://example/{Bucket}/{Key}", "Parts": len(MultipartUpload["Parts"])}

    def abort_multipart_upload(self, Bucket: str, Key: str, UploadId: str) -> None:
        self.multiparts.pop(UploadId, None)


class _RangeHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        range_hdr = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if not range_hdr or not path.is_file():
            return super().do_GET()
        data = path.read_bytes()
        start = int(range_hdr.replace("bytes=", "").split("-")[0])
        if start >= len(data):
            self.send_response(416)
            self.end_headers()
            return
        chunk = data[start:]
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def test_build_manifest_excludes_hidden_files_and_is_deterministic(tmp_path: Path) -> None:
    ckpt = tmp_path / "epoch_0000"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"hidden_size": 128}\n', encoding="utf-8")
    (ckpt / "model-00001-of-00001.safetensors").write_bytes(b"weights-payload-123456")
    (ckpt / ".tmp_ignore_me").write_bytes(b"should not appear")

    m1 = build_checkpoint_manifest(ckpt, epoch=0)
    m2 = build_checkpoint_manifest(ckpt, epoch=0)
    assert [f["path"] for f in m1["files"]] == ["config.json", "model-00001-of-00001.safetensors"]
    assert m1["checkpoint_sha256"] == m2["checkpoint_sha256"]
    assert m1["checkpoint_sha256"] == canonical_checkpoint_sha256(m1["files"])
    assert m1["file_count"] == 2


def test_r2_store_publish_and_protected_keys_guard(tmp_path: Path) -> None:
    fake = _FakeS3Client()
    cfg = R2Config(
        bucket="teutonic-mech1",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        public_base_url="https://pub-test.r2.dev",
        access_key_id="k",
        secret_access_key="s",
    )
    store = R2ArtifactStore(cfg, s3_client=fake)

    for protected in ("dashboard.json", "mech1-dashboard.json", "index.html", "llms.txt", "favicon.png"):
        with pytest.raises(ValueError, match="protected site key"):
            store.upload_json(protected, {"bad": True})

    ckpt = tmp_path / "epoch_0000"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"ok": true}\n', encoding="utf-8")
    (ckpt / "shard.safetensors").write_bytes(b"abc" * 100)

    manifest = store.publish_checkpoint(ckpt, epoch=0, max_workers=2)
    assert ("teutonic-mech1", "checkpoints/mech1/epoch_0000/checkpoint_manifest.json") in fake.objects
    assert ("teutonic-mech1", "checkpoints/mech1/epoch_0000/shard.safetensors") in fake.objects

    latest = store.publish_latest_pointer(
        current_epoch=0,
        checkpoint_sha256=manifest["checkpoint_sha256"],
        validator_x25519_pubkey="ab" * 32,
    )
    assert latest["current_epoch"] == 0
    assert ("teutonic-mech1", "latest.json") in fake.objects

    plan = store.create_presigned_multipart("checkpoints/mech1/epoch_0000/big.bin", 250, part_size=100)
    assert plan["mode"] == "multipart"
    assert len(plan["parts"]) == 3
    comp = store.complete_presigned_multipart(
        plan["key"],
        plan["upload_id"],
        [{"part_number": i + 1, "etag": f'"e{i}"'} for i in range(3)],
    )
    assert comp["Parts"] == 3


def test_download_checkpoint_and_range_resume(tmp_path: Path) -> None:
    web_root = tmp_path / "www"
    prefix_dir = web_root / "checkpoints" / "mech1" / "epoch_0000"
    prefix_dir.mkdir(parents=True)
    shard_bytes = b"0123456789abcdef" * 200
    (prefix_dir / "config.json").write_text('{"loop": 4}\n', encoding="utf-8")
    (prefix_dir / "shard.safetensors").write_bytes(shard_bytes)

    manifest = build_checkpoint_manifest(prefix_dir, epoch=0)
    (prefix_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    handler = functools.partial(_RangeHTTPHandler, directory=str(web_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        dest = tmp_path / "dl"
        dest.mkdir()
        # Seed a partial .part file to exercise HTTP 206 Range resume
        part_file = dest / "shard.safetensors.part"
        part_file.write_bytes(shard_bytes[:500])

        got_manifest = download_checkpoint(base_url, 0, dest, max_workers=2, verify_sha256=True)
        assert got_manifest["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        assert (dest / "shard.safetensors").read_bytes() == shard_bytes
        assert not part_file.exists()

        # Verify SHA-256 mismatch is rejected
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            download_file_with_resume(
                f"{base_url}/checkpoints/mech1/epoch_0000/shard.safetensors",
                tmp_path / "bad.bin",
                expected_sha256="0" * 64,
                max_retries=1,
            )
    finally:
        server.shutdown()
        server.server_close()
