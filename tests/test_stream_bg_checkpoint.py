"""Hourly checkpoint snapshot must not block the serial applier."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs, init_checkpoint
from teutonic_m1.stream.apply_loop import StreamApplyEngine, init_stream_genesis, recover_master_state
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.master import FP32MasterState
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.wire import build_canonical_schema, encode_sparse_delta


def _tiny_teu(tmp_path: Path, name: str, seed: int, base_head_seq: int) -> tuple[Path, str]:
    cfg = get_config("tiny")
    schema = build_canonical_schema(cfg, chunk_size=64, k=4)
    gen = torch.Generator().manual_seed(seed)
    delta = {
        n: torch.randn(shape, generator=gen, dtype=torch.float32) * 1e-3
        for n, shape, _ in _iter_parameter_specs(cfg)
    }
    out = tmp_path / name
    sha, _ = encode_sparse_delta(delta, cfg, out, chunk_size=64, k=4, base_head_seq=base_head_seq)
    return out, sha


def _commit(db: StreamStateDB, block: int, uid: int, sha: str) -> None:
    db.record_block_commitments(
        block,
        [{
            "block_number": block, "extrinsic_index": 1, "uid": uid, "hotkey": f"hk{uid}",
            "sha256_hex": sha, "object_key": f"submissions/{uid}.teu",
            "commit_timestamp_utc": "2026-12-26T18:30:00Z", "raw_payload": "m1s:1:a",
        }],
    )


def test_snapshot_export_matches_direct_export_and_is_isolated(tmp_path: Path) -> None:
    genesis = tmp_path / "genesis"
    init_checkpoint("tiny", genesis, seed=0, dtype="bfloat16", offline=True)
    cfg = get_config("tiny")
    m = FP32MasterState.from_checkpoint(genesis, cfg, head_seq=0, head_hash="ab" * 32)
    p, sha = _tiny_teu(tmp_path, "a.teu", 1, 0)
    m.apply_update(p, sha, checkpoint_snap=True)
    snap = m.snapshot_state_for_checkpoint()
    snap_hash = m.head_hash
    direct = m.export_bf16_checkpoint(tmp_path / "direct", seq=1)
    # Mutate the live master after the snapshot, as later applies would.
    p2, sha2 = _tiny_teu(tmp_path, "b.teu", 2, 1)
    m.apply_update(p2, sha2)
    bg = m.export_bf16_checkpoint(
        tmp_path / "bg", seq=1, state_snapshot=snap, head_hash=snap_hash
    )
    assert bg["checkpoint_sha256"] == direct["checkpoint_sha256"]
    assert bg["head_hash"] == direct["head_hash"] == snap_hash
    for f in sorted((tmp_path / "direct").iterdir()):
        if f.name != "checkpoint_manifest.json":
            assert f.read_bytes() == (tmp_path / "bg" / f.name).read_bytes(), f.name


def test_checkpoint_write_does_not_block_next_apply(tmp_path: Path, monkeypatch) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "val",
        min_hotkey_spacing_blocks=0,
        checkpoint_interval_seconds=3600.0,
    )
    init_stream_genesis(cfg, start_block=300, offline=True, seed=0)
    with StreamStateDB(cfg.state_db_path) as db:
        db.set_meta("last_checkpoint_at_utc", "2020-01-01T00:00:00Z")

    teus = {}
    for i, base in ((1, 0), (2, 1)):
        teus[i] = _tiny_teu(tmp_path, f"u{i}.teu", i, base)

    release = threading.Event()
    orig = FP32MasterState.export_bf16_checkpoint

    def slow_export(self, *a, **kw):
        assert release.wait(30), "test did not release checkpoint writer"
        return orig(self, *a, **kw)

    monkeypatch.setattr(FP32MasterState, "export_bf16_checkpoint", slow_export)

    def dl(k, d, u):
        src = teus[1][0] if k.endswith("1.teu") else teus[2][0]
        return Path(shutil.copy2(src, d))

    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        eng = StreamApplyEngine(cfg, db, master, download_fn=dl)
        _commit(db, 301, 1, teus[1][1])
        t0 = time.monotonic()
        applied = eng.step_once(wait_prefetch=True)
        elapsed = time.monotonic() - t0
        assert len(applied) == 1 and applied[0]["checkpoint_snap"] is True
        assert elapsed < 10, f"apply blocked on checkpoint write: {elapsed:.1f}s"
        # Checkpoint is still being written: recovery metadata still points at the previous one.
        assert db.get_meta_int("last_checkpoint_seq", 0) == 0
        assert not (cfg.checkpoints_dir / "seq_00000001").exists()

        # The next update applies while the checkpoint writer is still blocked.
        _commit(db, 302, 2, teus[2][1])
        applied2 = eng.step_once(wait_prefetch=True)
        assert len(applied2) == 1 and applied2[0]["seq"] == 2
        assert applied2[0]["checkpoint_snap"] is False

        release.set()
        eng.shutdown(wait=True)
        ck = cfg.checkpoints_dir / "seq_00000001"
        assert (ck / "checkpoint_manifest.json").is_file()
        assert not (cfg.checkpoints_dir / "seq_00000001.tmp").exists()
        assert db.get_meta_int("last_checkpoint_seq", 0) == 1
        row = db.get_update(1)
        assert row["checkpoint_sha256"]

    # Recovery from the background-written checkpoint reproduces the head exactly.
    with StreamStateDB(cfg.state_db_path) as db:
        rec = recover_master_state(cfg, db, device="cpu")
        assert rec.head_seq == 2
