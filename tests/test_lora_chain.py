"""Tests for LoRA-chain + model-hash publishing, miner replay sync, and periodic background snapshots."""

from __future__ import annotations

import fcntl
import functools
import http.server
import io
import json
import threading
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1 import config
from teutonic_m1.cli import (
    should_trigger_snapshot,
    spawn_background_snapshot,
    validator_main,
)
from teutonic_m1.dashboard.live import base_checkpoint_sha256
from teutonic_m1.protocol.crypto import lora_weights_sha256
from teutonic_m1.protocol.merge import checkpoint_sha256, merge_loras, read_local_checkpoint_sha256
from teutonic_m1.storage.r2 import (
    CHAIN_INDEX_KEY,
    R2ArtifactStore,
    R2Config,
    published_delta_key,
    published_merge_manifest_key,
    sync_checkpoint,
)


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.meta: dict[tuple[str, str], dict[str, Any]] = {}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("NotFound")
            err.response = {"Error": {"Code": "404"}}  # type: ignore[attr-defined]
            raise err
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("NoSuchKey")
            err.response = {"Error": {"Code": "NoSuchKey"}}  # type: ignore[attr-defined]
            raise err
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        self.meta[(Bucket, Key)] = kwargs
        return {"ETag": '"fake"'}

    def upload_file(
        self, Filename: str, Bucket: str, Key: str, ExtraArgs: Any = None, Config: Any = None
    ) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.meta[(Bucket, Key)] = ExtraArgs or {}

    def materialize(self, bucket: str, root: Path) -> None:
        """Write all objects in `bucket` to a local directory tree for HTTP serving."""
        for (b, key), data in self.objects.items():
            if b != bucket:
                continue
            target = root / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


class _SilentHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def _make_base_checkpoint(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    s1 = {
        "model.prelude.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(16, dtype=torch.bfloat16),
    }
    s2 = {
        "model.prelude.0.mlp.down_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    save_file(s1, str(dst / "model-00001-of-00002.safetensors"))
    save_file(s2, str(dst / "model-00002-of-00002.safetensors"))
    (dst / "config.json").write_text('{"hidden_size": 16}\n', encoding="utf-8")
    (dst / "checkpoint_manifest.json").write_text(
        json.dumps({"checkpoint_sha256": "stale_genesis_hash"}) + "\n",
        encoding="utf-8",
    )
    return dst


def _make_bare_adapter(dst: Path, seed: int, r: int = 4, alpha: int = 8) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    tensors = {
        "base_model.model.model.prelude.0.self_attn.q_proj.lora_A.weight": torch.randn(
            r, 16, generator=g, dtype=torch.bfloat16
        ) * 0.05,
        "base_model.model.model.prelude.0.self_attn.q_proj.lora_B.weight": torch.randn(
            16, r, generator=g, dtype=torch.bfloat16
        ) * 0.05,
        "delta.model.norm.weight": torch.randn(16, generator=g, dtype=torch.bfloat16) * 0.01,
    }
    save_file(
        tensors,
        str(dst / config.ADAPTER_WEIGHTS_FILE),
        metadata={"r": str(r), "lora_alpha": str(alpha), "format_version": "2"},
    )
    return dst


def _make_store(fake: _FakeS3Client) -> R2ArtifactStore:
    cfg = R2Config(
        bucket="teutonic-mech1",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        public_base_url="https://pub-test.r2.dev",
        access_key_id="k",
        secret_access_key="s",
    )
    return R2ArtifactStore(cfg, s3_client=fake)


def test_validator_lora_chain_publish_no_full_checkpoint_upload(tmp_path: Path) -> None:
    fake = _FakeS3Client()
    store = _make_store(fake)

    ep0_dir = _make_base_checkpoint(tmp_path / "epoch_0000")
    a_181 = _make_bare_adapter(tmp_path / "a_181", seed=101)
    a_45 = _make_bare_adapter(tmp_path / "a_45", seed=202)
    ep1_dir = tmp_path / "epoch_0001"

    merged = merge_loras(ep0_dir, [(str(a_181), 0.7), (str(a_45), 0.3)], ep1_dir, epoch=0, device="cpu")
    # Streaming hash matches checkpoint_sha256 bit-identically
    assert merged.base_sha256_after == checkpoint_sha256(ep1_dir)
    assert read_local_checkpoint_sha256(ep1_dir) == merged.base_sha256_after
    # Stale checkpoint_manifest.json from epoch_0000 was NOT copied into epoch_0001
    assert not (ep1_dir / "checkpoint_manifest.json").exists()
    assert base_checkpoint_sha256(ep1_dir) == merged.base_sha256_after

    pub = store.publish_lora_chain_epoch(
        epoch=0,
        parent_checkpoint_sha256=merged.base_sha256_before,
        merged_checkpoint_sha256=merged.base_sha256_after,
        merged_lora_sha256=merged.merged_lora_sha256,
        winning_deltas=[
            {
                "uid": 181,
                "hotkey": "5Hk181",
                "local_path": str(a_181 / config.ADAPTER_WEIGHTS_FILE),
                "sha256": lora_weights_sha256(a_181),
                "weight": 0.7,
            },
            {
                "uid": 45,
                "hotkey": "5Hk45",
                "local_path": str(a_45 / config.ADAPTER_WEIGHTS_FILE),
                "sha256": lora_weights_sha256(a_45),
                "weight": 0.3,
            },
        ],
    )

    uploaded_keys = {k for (_, k) in fake.objects.keys()}
    # NO full checkpoint shards uploaded!
    assert not any(k.startswith("checkpoints/mech1/epoch_0001/") for k in uploaded_keys)
    # Only lightweight artifacts uploaded: winning deltas + merge_manifest.json + chain_index.json
    assert uploaded_keys == {
        published_delta_key(0, 45),
        published_delta_key(0, 181),
        published_merge_manifest_key(0),
        CHAIN_INDEX_KEY,
    }

    mm = pub["merge_manifest"]
    assert mm["epoch"] == 0
    assert mm["next_epoch"] == 1
    assert mm["parent_epoch"] == 0
    assert mm["parent_checkpoint_sha256"] == merged.base_sha256_before
    assert mm["merged_checkpoint_sha256"] == merged.base_sha256_after
    assert mm["full_snapshot_available"] is False
    # Winning deltas are canonically sorted by uid
    assert [d["uid"] for d in mm["winning_deltas"]] == [45, 181]
    assert mm["winning_deltas"][0]["hotkey"] == "5Hk45"
    assert mm["winning_deltas"][1]["weight"] == pytest.approx(0.7)

    ci = pub["chain_index"]
    assert ci["current_epoch"] == 1
    assert ci["current_checkpoint_sha256"] == merged.base_sha256_after
    assert ci["latest_full_snapshot_epoch"] == 0
    assert ci["full_snapshots"] == [0]
    assert len(ci["epochs"]) == 1


def test_miner_lora_chain_sync_replay_two_epochs_and_snapshot_jump(tmp_path: Path) -> None:
    fake = _FakeS3Client()
    store = _make_store(fake)

    # Genesis epoch 0 (published as full snapshot)
    ep0_dir = _make_base_checkpoint(tmp_path / "val_epoch_0000")
    store.publish_checkpoint(ep0_dir, epoch=0, max_workers=2)

    # Epoch 0 -> Epoch 1 (2 winning LoRAs, LoRA-chain only)
    a0_u7 = _make_bare_adapter(tmp_path / "ep0_u7", seed=11)
    a0_u2 = _make_bare_adapter(tmp_path / "ep0_u2", seed=12)
    ep1_dir = tmp_path / "val_epoch_0001"
    m0 = merge_loras(ep0_dir, [(str(a0_u7), 0.6), (str(a0_u2), 0.4)], ep1_dir, epoch=0, device="cpu")
    store.publish_lora_chain_epoch(
        epoch=0,
        parent_checkpoint_sha256=m0.base_sha256_before,
        merged_checkpoint_sha256=m0.base_sha256_after,
        merged_lora_sha256=m0.merged_lora_sha256,
        winning_deltas=[
            {"uid": 7, "hotkey": "5Hk7", "local_path": a0_u7 / config.ADAPTER_WEIGHTS_FILE, "sha256": lora_weights_sha256(a0_u7), "weight": 0.6},
            {"uid": 2, "hotkey": "5Hk2", "local_path": a0_u2 / config.ADAPTER_WEIGHTS_FILE, "sha256": lora_weights_sha256(a0_u2), "weight": 0.4},
        ],
    )

    # Epoch 1 -> Epoch 2 (1 winning LoRA, LoRA-chain only)
    a1_u9 = _make_bare_adapter(tmp_path / "ep1_u9", seed=21)
    ep2_dir = tmp_path / "val_epoch_0002"
    m1 = merge_loras(
        ep1_dir,
        [(str(a1_u9), 1.0)],
        ep2_dir,
        epoch=1,
        device="cpu",
        base_sha256_before=read_local_checkpoint_sha256(ep1_dir),
    )
    store.publish_lora_chain_epoch(
        epoch=1,
        parent_checkpoint_sha256=m1.base_sha256_before,
        merged_checkpoint_sha256=m1.base_sha256_after,
        merged_lora_sha256=m1.merged_lora_sha256,
        winning_deltas=[
            {"uid": 9, "hotkey": "5Hk9", "local_path": a1_u9 / config.ADAPTER_WEIGHTS_FILE, "sha256": lora_weights_sha256(a1_u9), "weight": 1.0},
        ],
    )

    web_root = tmp_path / "www"
    fake.materialize("teutonic-mech1", web_root)

    handler = functools.partial(_SilentHTTPHandler, directory=str(web_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"

        # Case A: Miner already has epoch_0000 locally -> replays LoRAs for epochs 0 & 1
        miner_a_dest = tmp_path / "miner_a" / "epoch_0002"
        res_a = sync_checkpoint(
            base_url,
            miner_a_dest,
            local_checkpoint_dir=ep0_dir,
            merge_device="cpu",
        )
        assert res_a["epoch"] == 2
        assert res_a["sync_mode"] == "lora-chain"
        assert res_a["start_epoch"] == 0
        assert res_a["replayed_epochs"] == [0, 1]
        assert res_a["checkpoint_sha256"] == m1.base_sha256_after
        assert checkpoint_sha256(miner_a_dest) == m1.base_sha256_after

        # Case B: Already synced -> no-op
        res_noop = sync_checkpoint(base_url, miner_a_dest, merge_device="cpu")
        assert res_noop["sync_mode"] == "already-synced"
        assert res_noop["replayed_epochs"] == []

        # Case C: Fresh miner (no local checkpoint) -> downloads epoch_0000 snapshot + replays 0 & 1
        miner_b_dest = tmp_path / "miner_b" / "epoch_0002"
        res_b = sync_checkpoint(base_url, miner_b_dest, merge_device="cpu")
        assert res_b["sync_mode"] == "snapshot+lora-chain"
        assert res_b["start_epoch"] == 0
        assert res_b["replayed_epochs"] == [0, 1]
        assert checkpoint_sha256(miner_b_dest) == m1.base_sha256_after

        # Case D: Publish periodic full snapshot at epoch 1 -> fresh miner jumps to snapshot 1 & replays ONLY epoch 1!
        store.publish_checkpoint(ep1_dir, epoch=1, max_workers=2)
        store.mark_snapshot_available(1)
        fake.materialize("teutonic-mech1", web_root)

        miner_c_dest = tmp_path / "miner_c" / "epoch_0002"
        res_c = sync_checkpoint(base_url, miner_c_dest, merge_device="cpu")
        assert res_c["sync_mode"] == "snapshot+lora-chain"
        assert res_c["start_epoch"] == 1
        assert res_c["replayed_epochs"] == [1]
        assert checkpoint_sha256(miner_c_dest) == m1.base_sha256_after

        # Case E: Tampered merged_checkpoint_sha256 in manifest is rejected
        mm1_file = web_root / published_merge_manifest_key(1)
        mm1_data = json.loads(mm1_file.read_text(encoding="utf-8"))
        mm1_data["merged_checkpoint_sha256"] = "0" * 64
        mm1_file.write_text(json.dumps(mm1_data), encoding="utf-8")
        with pytest.raises(ValueError, match="merged_checkpoint_sha256 mismatch"):
            sync_checkpoint(
                base_url,
                tmp_path / "miner_bad" / "epoch_0002",
                local_checkpoint_dir=ep1_dir,
                merge_device="cpu",
            )
    finally:
        server.shutdown()
        server.server_close()


def test_background_snapshot_trigger_and_lockfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Trigger cadence checks
    assert should_trigger_snapshot(1, 16) is False
    assert should_trigger_snapshot(15, 16) is False
    assert should_trigger_snapshot(16, 16) is True
    assert should_trigger_snapshot(32, 16) is True
    assert should_trigger_snapshot(16, 0) is False
    assert should_trigger_snapshot(0, 16) is False

    # spawn_background_snapshot invokes detached Popen with log & lockfile
    captured: dict[str, Any] = {}

    class _FakeProc:
        pid = 42424

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr("teutonic_m1.cli.subprocess.Popen", _fake_popen)
    info = spawn_background_snapshot(
        epoch=16,
        checkpoint_dir=tmp_path / "epoch_0016",
        work_dir=tmp_path / "work",
        r2_env=tmp_path / "r2.env",
        log_dir=tmp_path / "logs",
    )
    assert info["pid"] == 42424
    assert info["log_path"].endswith("snapshot-upload-epoch-0016.log")
    assert captured["kwargs"]["start_new_session"] is True
    assert "publish-snapshot" in captured["cmd"]
    assert "--epoch" in captured["cmd"] and "16" in captured["cmd"]
    assert "--lock-file" in captured["cmd"]

    # publish-snapshot exits cleanly (0) without uploading when lockfile is held
    lock_file = tmp_path / "snapshot.lock"
    with open(lock_file, "a+", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            rc = validator_main(
                [
                    "publish-snapshot",
                    "--epoch",
                    "16",
                    "--checkpoint-dir",
                    str(tmp_path / "epoch_0016"),
                    "--lock-file",
                    str(lock_file),
                ]
            )
            assert rc == 0
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)


def test_mark_snapshot_available_preserves_newer_latest_epoch() -> None:
    fake = _FakeS3Client()
    store = _make_store(fake)

    # Suppose validator already moved on to epoch 17 while snapshot 16 finishes uploading
    store.publish_latest_pointer(
        current_epoch=17,
        checkpoint_sha256="b" * 64,
        extra={"sync_mode": "lora-chain", "latest_full_snapshot_epoch": 0, "full_snapshot_available": False},
    )
    store.upload_json(
        published_merge_manifest_key(15),
        {"epoch": 15, "next_epoch": 16, "full_snapshot_available": False},
    )
    store.upload_json(
        CHAIN_INDEX_KEY,
        {
            "schema_version": 1,
            "current_epoch": 17,
            "current_checkpoint_sha256": "b" * 64,
            "full_snapshots": [0],
            "epochs": [
                {"epoch": 15, "next_epoch": 16, "full_snapshot_available": False},
                {"epoch": 16, "next_epoch": 17, "full_snapshot_available": False},
            ],
        },
    )

    idx = store.mark_snapshot_available(16)
    assert idx["full_snapshots"] == [0, 16]
    assert idx["latest_full_snapshot_epoch"] == 16
    assert idx["epochs"][0]["full_snapshot_available"] is True
    assert idx["epochs"][1]["full_snapshot_available"] is False

    mm15 = store.get_json(published_merge_manifest_key(15))
    assert mm15 is not None and mm15["full_snapshot_available"] is True

    latest = store.get_json("latest.json")
    assert latest is not None
    assert latest["current_epoch"] == 17  # NOT clobbered!
    assert latest["latest_full_snapshot_epoch"] == 16
    assert latest["full_snapshot_available"] is False
