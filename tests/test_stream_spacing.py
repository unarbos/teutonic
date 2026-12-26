"""Unit tests for deterministic per-hotkey commit spacing and incremental FP32 norm tracking."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.storage.r2 import sha256_file
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    recover_master_state,
)
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.dashboard import build_stream_dashboard
from teutonic_m1.stream.master import FP32MasterState, _tensor_l2_norm_f64
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.wire import encode_sparse_delta


def _make_delta(genesis_dir: Path, model_cfg, out_path: Path, *, seed: int, scale: float = 0.01) -> str:
    master = FP32MasterState.from_checkpoint(genesis_dir, model_cfg)
    g = torch.Generator().manual_seed(seed)
    delta = {
        name: torch.randn(t.shape, generator=g, dtype=torch.float32) * scale
        for name, t in master.state.items()
    }
    encode_sparse_delta(delta, model_cfg, out_path, chunk_size=64, k=4)
    return sha256_file(out_path)


def test_per_hotkey_spacing_skips_without_download_and_records_publicly(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "work",
        min_hotkey_spacing_blocks=25,
        checkpoint_interval_seconds=0.0,
    )
    init_stream_genesis(cfg, start_block=100, offline=True, seed=7)
    model_cfg = get_config("tiny")
    genesis_dir = cfg.checkpoints_dir / "seq_00000000"

    sub_dir = tmp_path / "subs"
    sub_dir.mkdir()
    p1 = sub_dir / "u1.teu"
    p2 = sub_dir / "u2.teu"
    p3 = sub_dir / "u3.teu"
    p4 = sub_dir / "u4.teu"
    p5 = sub_dir / "u5.teu"
    sha1 = _make_delta(genesis_dir, model_cfg, p1, seed=1)
    sha2 = _make_delta(genesis_dir, model_cfg, p2, seed=2)
    sha3 = _make_delta(genesis_dir, model_cfg, p3, seed=3)
    sha4 = _make_delta(genesis_dir, model_cfg, p4, seed=4)
    sha5 = _make_delta(genesis_dir, model_cfg, p5, seed=5)

    hk_a = "5HotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    hk_b = "5HotkeyBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"

    downloaded: list[str] = []

    def _download_fn(object_key: str, dst: Path, _max_bytes: int) -> Path:
        downloaded.append(object_key)
        shutil.copy2(Path(object_key), dst)
        return dst

    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        engine = StreamApplyEngine(cfg, db, master, download_fn=_download_fn)
        try:
            # Block 101: hk_a applies (seq 1)
            db.record_block_commitments(101, [{
                "block_number": 101, "extrinsic_index": 1, "uid": 10, "hotkey": hk_a,
                "sha256_hex": sha1, "object_key": str(p1),
                "commit_timestamp_utc": "2026-12-26T18:00:00Z", "raw_payload": "m1s:1:a",
            }])
            applied = engine.step_once(wait_prefetch=True)
            assert len(applied) == 1 and applied[0]["seq"] == 1

            # Block 110 (+9 < 25): hk_a -> MUST SKIP without downloading
            # Block 112: hk_b -> different hotkey, MUST APPLY (seq 2)
            # Block 125 (+24 < 25 from 101): hk_a -> MUST SKIP without downloading
            # Block 126 (+25 >= 25 from 101): hk_a -> MUST APPLY (seq 3)
            db.record_block_commitments(110, [{
                "block_number": 110, "extrinsic_index": 2, "uid": 10, "hotkey": hk_a,
                "sha256_hex": sha2, "object_key": str(p2),
                "commit_timestamp_utc": "2026-12-26T18:01:48Z", "raw_payload": "m1s:1:b",
            }])
            db.record_block_commitments(112, [{
                "block_number": 112, "extrinsic_index": 1, "uid": 20, "hotkey": hk_b,
                "sha256_hex": sha3, "object_key": str(p3),
                "commit_timestamp_utc": "2026-12-26T18:02:12Z", "raw_payload": "m1s:1:c",
            }])
            db.record_block_commitments(125, [{
                "block_number": 125, "extrinsic_index": 4, "uid": 10, "hotkey": hk_a,
                "sha256_hex": sha4, "object_key": str(p4),
                "commit_timestamp_utc": "2026-12-26T18:04:48Z", "raw_payload": "m1s:1:d",
            }])
            db.record_block_commitments(126, [{
                "block_number": 126, "extrinsic_index": 3, "uid": 10, "hotkey": hk_a,
                "sha256_hex": sha5, "object_key": str(p5),
                "commit_timestamp_utc": "2026-12-26T18:05:00Z", "raw_payload": "m1s:1:e",
            }])

            applied2 = engine.step_once(wait_prefetch=True)
            assert [u["seq"] for u in applied2] == [2, 3]
            assert [u["uid"] for u in applied2] == [20, 10]
            assert [u["block_number"] for u in applied2] == [112, 126]

            # Skipped commits p2 and p4 were NEVER downloaded
            assert str(p2) not in downloaded
            assert str(p4) not in downloaded
            assert downloaded == [str(p1), str(p3), str(p5)]

            # Skips recorded in DB, skips.jsonl, and dashboard JSON
            skips = db.list_recent_skips()
            assert len(skips) == 2
            assert [(s["block"], s["extrinsic_index"], s["reason"], s["prev_applied_block"]) for s in skips] == [
                (125, 4, "hotkey_spacing", 101),
                (110, 2, "hotkey_spacing", 101),
            ]
            assert cfg.skips_log_path.is_file()
            log_skips = [json.loads(line) for line in cfg.skips_log_path.read_text().splitlines() if line.strip()]
            assert len(log_skips) == 2
            assert log_skips[0]["block"] == 110 and log_skips[1]["block"] == 125

            dash = build_stream_dashboard(cfg, db, hotkey_to_uid={hk_a: 10, hk_b: 20}, current_block=130)
            assert dash["stream"]["min_hotkey_spacing_blocks"] == 25
            assert dash["stream"]["updates_skipped"] == 2
            assert len(dash["skipped"]) == 2
            assert dash["skipped"][0]["reason"] == "hotkey_spacing"
            assert dash["skipped"][0]["prev_applied_block"] == 101
        finally:
            engine.shutdown(wait=True)


def test_rejected_commit_does_not_block_later_commit_from_same_hotkey(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "work",
        min_hotkey_spacing_blocks=25,
        checkpoint_interval_seconds=0.0,
    )
    init_stream_genesis(cfg, start_block=200, offline=True, seed=9)
    model_cfg = get_config("tiny")
    genesis_dir = cfg.checkpoints_dir / "seq_00000000"

    sub_dir = tmp_path / "subs"
    sub_dir.mkdir()
    p_bad = sub_dir / "bad.teu"
    p_good = sub_dir / "good.teu"
    _make_delta(genesis_dir, model_cfg, p_bad, seed=11)
    sha_good = _make_delta(genesis_dir, model_cfg, p_good, seed=12)

    hk_a = "5HotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        engine = StreamApplyEngine(cfg, db, master)
        try:
            # Block 201: bad SHA -> rejected (not applied)
            # Block 205: valid commit from same hotkey -> must apply because block 201 was NOT applied
            db.record_block_commitments(201, [{
                "block_number": 201, "extrinsic_index": 1, "uid": 10, "hotkey": hk_a,
                "sha256_hex": "0" * 64, "object_key": str(p_bad),
                "commit_timestamp_utc": "2026-12-26T18:10:00Z", "raw_payload": "m1s:1:bad",
            }])
            db.record_block_commitments(205, [{
                "block_number": 205, "extrinsic_index": 1, "uid": 10, "hotkey": hk_a,
                "sha256_hex": sha_good, "object_key": str(p_good),
                "commit_timestamp_utc": "2026-12-26T18:10:48Z", "raw_payload": "m1s:1:good",
            }])
            # First pass rejects 201 and unblocks deferred 205; second pass applies 205
            engine.step_once(wait_prefetch=True)
            applied = engine.step_once(wait_prefetch=True)
            assert len(applied) == 1
            assert applied[0]["seq"] == 1
            assert applied[0]["block_number"] == 205
            assert db.count_skips() == 0
        finally:
            engine.shutdown(wait=True)


def test_incremental_sq_norm_matches_exact_l2_norm(tmp_path: Path) -> None:
    cfg = StreamConfig(model_scale="tiny", chunk_size=64, k=4, work_dir=tmp_path / "work")
    init_stream_genesis(cfg, start_block=1, offline=True, seed=3)
    model_cfg = get_config("tiny")
    genesis_dir = cfg.checkpoints_dir / "seq_00000000"

    m_inc = FP32MasterState.from_checkpoint(genesis_dir, model_cfg, chunk_size=64, k=4)
    m_ref = FP32MasterState.from_checkpoint(genesis_dir, model_cfg, chunk_size=64, k=4)

    for step in range(4):
        teu = tmp_path / f"step_{step}.teu"
        sha = _make_delta(genesis_dir, model_cfg, teu, seed=100 + step, scale=0.2)
        snap = step == 2

        scales_inc, hash_inc = m_inc.apply_update(teu, sha, norm_cap_ratio=1e-3, checkpoint_snap=snap)
        m_ref.invalidate_norm_cache()
        scales_ref, hash_ref = m_ref.apply_update(teu, sha, norm_cap_ratio=1e-3, checkpoint_snap=snap)

        assert scales_inc == scales_ref
        assert hash_inc == hash_ref

        sq_cached = m_inc._ensure_tensor_sq_norms_f64()
        for layout in m_inc.schema.tensors:
            exact = _tensor_l2_norm_f64(m_inc.state[layout.name])
            cached = math.sqrt(max(0.0, sq_cached[layout.name]))
            assert math.isclose(cached, exact, rel_tol=1e-10, abs_tol=1e-12), (
                f"Norm drift on {layout.name} at step {step}: cached={cached} exact={exact}"
            )
