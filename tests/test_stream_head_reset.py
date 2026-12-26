"""Tests for head resets (type="reset"), reset_block filtering, miner auto-resync, and auto-llms."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import init_checkpoint
from teutonic_m1.storage.r2 import sha256_file
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    perform_stream_reset,
    recover_master_state,
)
from teutonic_m1.stream.chain import StreamChainCommitment
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.dashboard import build_stream_dashboard
from teutonic_m1.stream.llms import (
    SiteLlmsPublisher,
    parse_llms_version,
    render_llms_txt,
)
from teutonic_m1.stream.master import (
    FP32MasterState,
    compute_head_hash,
    compute_reset_head_hash,
    is_reset_entry,
)
from teutonic_m1.stream.miner import StreamMiner
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.wire import build_canonical_schema, encode_sparse_delta


class _FakeR2Publisher:
    def __init__(self) -> None:
        self.latest_checkpoints: list[dict[str, Any]] = []
        self.log_heads: list[dict[str, Any]] = []
        self.published_updates: list[str] = []
        self.skips_published = 0

    def publish_update_file(self, local_path: Any, public_key: str) -> str:
        self.published_updates.append(str(public_key))
        return str(public_key)

    def publish_latest_checkpoint(
        self, *, seq: int, prefix: str, checkpoint_sha256: str, head_hash: str
    ) -> dict[str, Any]:
        rec = {
            "seq": int(seq),
            "prefix": str(prefix).rstrip("/"),
            "checkpoint_sha256": str(checkpoint_sha256),
            "head_hash": str(head_hash),
        }
        self.latest_checkpoints.append(rec)
        return rec

    def publish_log_and_head(
        self,
        log_path: Any,
        *,
        head_seq: int,
        head_hash: str,
        latest_checkpoint_seq: int,
        last_reset_seq: Optional[int] = None,
        last_reset_block: Optional[int] = None,
        base_checkpoint: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.log_heads.append(
            {
                "head_seq": int(head_seq),
                "head_hash": str(head_hash),
                "latest_checkpoint_seq": int(latest_checkpoint_seq),
                "last_reset_seq": last_reset_seq,
                "last_reset_block": last_reset_block,
                "base_checkpoint": dict(base_checkpoint) if base_checkpoint else None,
            }
        )

    def publish_log_bytes_and_head(
        self,
        log_bytes: bytes,
        *,
        head_seq: int,
        head_hash: str,
        latest_checkpoint_seq: int,
        last_reset_seq: Optional[int] = None,
        last_reset_block: Optional[int] = None,
        base_checkpoint: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.publish_log_and_head(
            None,
            head_seq=head_seq,
            head_hash=head_hash,
            latest_checkpoint_seq=latest_checkpoint_seq,
            last_reset_seq=last_reset_seq,
            last_reset_block=last_reset_block,
            base_checkpoint=base_checkpoint,
        )

    def publish_skips_log(self, skips_log_path: Any) -> None:
        self.skips_published += 1


def _make_tiny_teu(tmp_path: Path, name: str, scale_val: float, base_head_seq: int = 0) -> tuple[Path, str]:
    model_cfg = get_config("tiny")
    schema = build_canonical_schema(model_cfg, chunk_size=64, k=4)
    deltas = {
        layout.name: torch.full(layout.shape, scale_val, dtype=torch.float32)
        for layout in schema.tensors
    }
    out = tmp_path / name
    encode_sparse_delta(
        deltas,
        model_cfg,
        out,
        chunk_size=64,
        k=4,
        base_head_seq=base_head_seq,
    )
    return out, sha256_file(out)


def test_reset_head_hash_determinism_and_domain_separation() -> None:
    prev = "11" * 32
    ckpt = "22" * 32
    h1 = compute_reset_head_hash(prev, ckpt, 1000)
    h2 = compute_reset_head_hash(prev, ckpt, 1000)
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != compute_reset_head_hash(prev, ckpt, 1001)
    assert h1 != compute_reset_head_hash("33" * 32, ckpt, 1000)
    assert h1 != compute_reset_head_hash(prev, "44" * 32, 1000)
    assert h1 != compute_head_hash(prev, ckpt, {}, True)


def test_perform_stream_reset_updates_log_db_r2_and_recovers(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "val",
        min_hotkey_spacing_blocks=0,
        checkpoint_interval_seconds=999999.0,
    )
    pub = _FakeR2Publisher()
    genesis = init_stream_genesis(cfg, start_block=100, r2_publisher=pub, offline=True, seed=0)
    assert genesis["seq"] == 0
    assert pub.log_heads[-1]["last_reset_seq"] is None
    assert pub.log_heads[-1]["last_reset_block"] is None
    assert pub.log_heads[-1]["base_checkpoint"]["prefix"] == cfg.genesis_checkpoint_prefix

    # Apply seq=1 update before reset
    teu1, sha1 = _make_tiny_teu(tmp_path, "u1.teu", 1e-3, base_head_seq=0)
    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        engine = StreamApplyEngine(
            cfg,
            db,
            master,
            r2_publisher=pub,
            download_fn=lambda obj_key, dst, uid: Path(shutil.copy2(teu1, dst)),
        )
        db.record_block_commitments(
            101,
            [
                {
                    "block_number": 101,
                    "extrinsic_index": 1,
                    "uid": 1,
                    "hotkey": "hk1",
                    "sha256_hex": sha1,
                    "object_key": "submissions/u1.teu",
                    "commit_timestamp_utc": "2026-12-26T18:00:00Z",
                    "raw_payload": f"m1s:1:{sha1}:submissions/u1.teu",
                }
            ],
        )
        engine.dispatch_prefetch(wait=True)
        applied1 = engine.apply_next_ready()
        engine.shutdown(wait=True)
        assert applied1 is not None
        assert applied1["seq"] == 1
        seq1_hash = str(applied1["head_hash"])

    # Create a distinct reset checkpoint (seed=7) and run perform_stream_reset
    reset_ckpt_dir = tmp_path / "reset_ckpt"
    init_checkpoint(scale="tiny", out_dir=reset_ckpt_dir, seed=7, dtype="bfloat16", offline=True)
    reset_entry = perform_stream_reset(
        cfg,
        checkpoint_prefix="checkpoints/mech1/reset_v2",
        checkpoint_dir=reset_ckpt_dir,
        reset_block=150,
        reason="fresh restart from seed=7",
        r2_publisher=pub,
    )
    assert is_reset_entry(reset_entry)
    assert reset_entry["type"] == "reset"
    assert reset_entry["kind"] == "reset"
    assert reset_entry["seq"] == 2
    assert reset_entry["prev_head_hash"] == seq1_hash
    assert reset_entry["reset_block"] == 150
    expected_reset_hash = compute_reset_head_hash(seq1_hash, reset_entry["checkpoint_sha256"], 150)
    assert reset_entry["head_hash"] == expected_reset_hash

    # Check R2 pointers published
    assert pub.latest_checkpoints[-1]["seq"] == 2
    assert pub.latest_checkpoints[-1]["prefix"] == "checkpoints/mech1/reset_v2"
    assert pub.latest_checkpoints[-1]["head_hash"] == expected_reset_hash
    assert pub.log_heads[-1]["head_seq"] == 2
    assert pub.log_heads[-1]["last_reset_seq"] == 2
    assert pub.log_heads[-1]["last_reset_block"] == 150
    assert pub.log_heads[-1]["base_checkpoint"]["prefix"] == "checkpoints/mech1/reset_v2"

    # Recover master state after reset and apply a post-reset update seq=3
    teu3, sha3 = _make_tiny_teu(tmp_path, "u3.teu", 5e-4, base_head_seq=2)
    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        assert master.head_seq == 2
        assert master.head_hash == expected_reset_hash
        # Scorer must skip reset entry seq=2
        for g in range(8):
            assert db.next_unscored_for_gpu(g, 8, after_seq=1) is None

        engine = StreamApplyEngine(
            cfg,
            db,
            master,
            r2_publisher=pub,
            download_fn=lambda obj_key, dst, uid: Path(shutil.copy2(teu3, dst)),
        )
        db.record_block_commitments(
            155,
            [
                {
                    "block_number": 155,
                    "extrinsic_index": 2,
                    "uid": 1,
                    "hotkey": "hk1",
                    "sha256_hex": sha3,
                    "object_key": "submissions/u3.teu",
                    "commit_timestamp_utc": "2026-12-26T18:10:00Z",
                    "raw_payload": f"m1s:1:{sha3}:submissions/u3.teu",
                }
            ],
        )
        engine.dispatch_prefetch(wait=True)
        applied3 = engine.apply_next_ready()
        engine.shutdown(wait=True)
        assert applied3 is not None
        assert applied3["seq"] == 3
        assert applied3["prev_head_hash"] == expected_reset_hash
        # Scorer picks up seq=3 on GPU (3-1)%8 == 2
        nxt_score = db.next_unscored_for_gpu(2, 8, after_seq=1)
        assert nxt_score is not None
        assert nxt_score["seq"] == 3
        # Dashboard renders reset cleanly without crashing or counting reset as a miner
        dash = build_stream_dashboard(cfg, db)
        assert dash["stream"]["last_reset_seq"] == 2
        assert dash["stream"]["last_reset_block"] == 150
        assert all(m["hotkey"] != "" for m in dash["miners"])
        reset_rows = [r for r in dash["recent_updates"] if r.get("type") == "reset"]
        assert len(reset_rows) == 1
        assert reset_rows[0]["seq"] == 2

    # Crash recovery at seq=3 still matches head_hash
    with StreamStateDB(cfg.state_db_path) as db:
        recovered = recover_master_state(cfg, db, device="cpu")
        assert recovered.head_seq == 3
        assert recovered.head_hash == applied3["head_hash"]


def test_validator_drops_commitments_before_reset_block(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "val_filter",
        min_hotkey_spacing_blocks=0,
        finality_lag_blocks=0,
    )
    pub = _FakeR2Publisher()
    init_stream_genesis(cfg, start_block=200, r2_publisher=pub, offline=True, seed=0)
    reset_ckpt_dir = cfg.checkpoints_dir / "seq_00000000"
    perform_stream_reset(
        cfg,
        checkpoint_prefix=cfg.genesis_checkpoint_prefix,
        checkpoint_dir=reset_ckpt_dir,
        reset_block=210,
        reason="drop pre-210 commits",
        r2_publisher=pub,
    )

    teu_pre, sha_pre = _make_tiny_teu(tmp_path, "pre.teu", 1e-3, base_head_seq=0)
    teu_post, sha_post = _make_tiny_teu(tmp_path, "post.teu", 2e-3, base_head_seq=1)

    class _FakeChain:
        def current_block(self) -> int:
            return 212

        def scan_block(self, blk: int) -> list[StreamChainCommitment]:
            if blk == 205:
                return [
                    StreamChainCommitment(
                        block_number=205,
                        extrinsic_index=1,
                        uid=1,
                        hotkey="hk_pre",
                        sha256_hex=sha_pre,
                        object_key="submissions/pre.teu",
                        commit_timestamp_utc="2026-12-26T18:01:00Z",
                        raw_payload=f"m1s:1:{sha_pre}:submissions/pre.teu",
                    )
                ]
            if blk == 210:
                return [
                    StreamChainCommitment(
                        block_number=210,
                        extrinsic_index=1,
                        uid=2,
                        hotkey="hk_post",
                        sha256_hex=sha_post,
                        object_key="submissions/post.teu",
                        commit_timestamp_utc="2026-12-26T18:05:00Z",
                        raw_payload=f"m1s:1:{sha_post}:submissions/post.teu",
                    )
                ]
            return []

    downloaded: list[str] = []

    def _dl(obj_key: str, dst: Path, uid: int) -> Path:
        downloaded.append(obj_key)
        src = teu_pre if "pre" in obj_key else teu_post
        shutil.copy2(src, dst)
        return dst

    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        # Also inject a pre-reset commitment directly into DB to test defense-in-depth in apply_next_ready
        db.record_block_commitments(
            201,
            [
                {
                    "block_number": 201,
                    "extrinsic_index": 1,
                    "uid": 3,
                    "hotkey": "hk_injected",
                    "sha256_hex": sha_pre,
                    "object_key": "submissions/pre_injected.teu",
                    "commit_timestamp_utc": "2026-12-26T18:00:30Z",
                    "raw_payload": f"m1s:1:{sha_pre}:submissions/pre_injected.teu",
                }
            ],
        )
        engine = StreamApplyEngine(
            cfg, db, master, r2_publisher=pub, chain_client=_FakeChain(), download_fn=_dl
        )
        applied = engine.step_once(wait_prefetch=True)
        engine.shutdown(wait=True)

        assert len(applied) == 1
        assert applied[0]["block_number"] == 210
        assert applied[0]["hotkey"] == "hk_post"
        # Neither pre-reset submission should ever have been downloaded
        assert downloaded == ["submissions/post.teu"]
        assert db.count_skips("before_reset_block") == 1


def test_miner_detects_reset_resyncs_and_checks_llms_version(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Build a small R2 fixture backed by local files
    val_cfg = StreamConfig(model_scale="tiny", chunk_size=64, k=4, work_dir=tmp_path / "val_m")
    pub = _FakeR2Publisher()
    init_stream_genesis(val_cfg, start_block=500, r2_publisher=pub, offline=True, seed=0)
    teu1, sha1 = _make_tiny_teu(tmp_path, "m1.teu", 1e-3, base_head_seq=0)
    with StreamStateDB(val_cfg.state_db_path) as db:
        master = recover_master_state(val_cfg, db, device="cpu")
        eng = StreamApplyEngine(
            val_cfg, db, master, r2_publisher=pub,
            download_fn=lambda k, d, u: Path(shutil.copy2(teu1, d)),
        )
        db.record_block_commitments(
            501,
            [{
                "block_number": 501, "extrinsic_index": 1, "uid": 1, "hotkey": "hk1",
                "sha256_hex": sha1, "object_key": "submissions/m1.teu",
                "commit_timestamp_utc": "2026-12-26T18:00:00Z", "raw_payload": "m1s:1:x",
            }],
        )
        eng.step_once(wait_prefetch=True)
        eng.shutdown(wait=True)

    ckpt_map: dict[str, Path] = {
        val_cfg.genesis_checkpoint_prefix: val_cfg.checkpoints_dir / "seq_00000000",
    }

    class _MockR2Client:
        def fetch_log_head(self) -> dict[str, Any]:
            return dict(pub.log_heads[-1])

        def fetch_latest_checkpoint(self) -> dict[str, Any]:
            return dict(pub.latest_checkpoints[-1])

        def fetch_log_entries(self) -> list[dict[str, Any]]:
            return [
                json.loads(line)
                for line in val_cfg.log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        def download_checkpoint(self, prefix: str, dest: Path) -> Path:
            src = ckpt_map[prefix.rstrip("/")]
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
            return dest

        def download_key(self, key: str, dest: Path, expected_sha256: Optional[str] = None) -> Path:
            fname = Path(key).name
            # Look up archived update in val_cfg.updates_dir
            for p in val_cfg.updates_dir.iterdir():
                if expected_sha256 and p.name.endswith(f"{expected_sha256[:16]}.teu"):
                    shutil.copy2(p, dest)
                    return dest
            raise FileNotFoundError(fname)

    llms_v1, sha_v1 = render_llms_txt(
        val_cfg,
        code_commit="aaaa1111bbbb2222",
        updated_at_utc="2026-12-26T18:00:00Z",
    )
    llms_v2, sha_v2 = render_llms_txt(
        StreamConfig(model_scale="tiny", chunk_size=64, k=4, min_hotkey_spacing_blocks=50),
        code_commit="aaaa1111bbbb2222",
        updated_at_utc="2026-12-26T18:05:00Z",
    )
    assert sha_v1 != sha_v2
    current_llms = [llms_v1]

    miner = StreamMiner(
        work_dir=tmp_path / "miner",
        model_scale="tiny",
        chunk_size=64,
        k=4,
        r2_client=_MockR2Client(),
        offline=True,
        fetch_llms_fn=lambda _url: current_llms[0],
    )
    # Initial llms check records v1 without warning
    with caplog.at_level(logging.WARNING):
        c1 = miner.check_llms_version()
    assert c1 is not None and c1["sha256"] == sha_v1 and c1["changed"] is False
    assert not any("llms.txt CHANGED" in r.message for r in caplog.records)

    # Initial sync to seq=1, populate error feedback and persist it
    m1 = miner.sync_from_r2()
    assert m1.head_seq == 1
    first_tensor = next(iter(m1.state.keys()))
    miner.error_feedback[first_tensor] = torch.ones_like(m1.state[first_tensor])
    miner._save_error_feedback()
    assert miner._error_feedback_path.is_file()

    # Now validator performs a reset (seq=2) and applies a post-reset update (seq=3)
    reset_ckpt = tmp_path / "reset_ckpt_m"
    init_checkpoint(scale="tiny", out_dir=reset_ckpt, seed=42, dtype="bfloat16", offline=True)
    ckpt_map["checkpoints/mech1/reset_42"] = reset_ckpt
    perform_stream_reset(
        val_cfg,
        checkpoint_prefix="checkpoints/mech1/reset_42",
        checkpoint_dir=reset_ckpt,
        reset_block=550,
        reason="restart from seed 42",
        r2_publisher=pub,
    )
    teu3, sha3 = _make_tiny_teu(tmp_path, "m3.teu", 5e-4, base_head_seq=2)
    with StreamStateDB(val_cfg.state_db_path) as db:
        master = recover_master_state(val_cfg, db, device="cpu")
        eng = StreamApplyEngine(
            val_cfg, db, master, r2_publisher=pub,
            download_fn=lambda k, d, u: Path(shutil.copy2(teu3, d)),
        )
        db.record_block_commitments(
            555,
            [{
                "block_number": 555, "extrinsic_index": 1, "uid": 2, "hotkey": "hk2",
                "sha256_hex": sha3, "object_key": "submissions/m3.teu",
                "commit_timestamp_utc": "2026-12-26T18:10:00Z", "raw_payload": "m1s:1:y",
            }],
        )
        applied3 = eng.step_once(wait_prefetch=True)
        eng.shutdown(wait=True)
        assert len(applied3) == 1
        expected_seq3_hash = str(applied3[0]["head_hash"])

    # llms.txt changes to v2 -> warning logged
    current_llms[0] = llms_v2
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        c2 = miner.check_llms_version()
    assert c2 is not None and c2["sha256"] == sha_v2 and c2["changed"] is True
    assert any("llms.txt CHANGED" in r.message for r in caplog.records)

    # Miner syncs -> detects reset, resets error_feedback (in memory & on disk), replays seq=3
    m3 = miner.sync_from_r2()
    assert m3.head_seq == 3
    assert m3.head_hash == expected_seq3_hash
    assert miner.error_feedback == {}
    assert not miner._error_feedback_path.exists()


def test_llms_render_determinism_and_site_publisher_guard(tmp_path: Path) -> None:
    cfg = StreamConfig(model_scale="tiny", chunk_size=64, k=4, min_hotkey_spacing_blocks=25)
    txt1, sha1 = render_llms_txt(
        cfg,
        code_commit="88703c6487991bfdf5b019d34e89eca36a5f27d1",
        updated_at_utc="2026-12-26T18:30:00Z",
        reset_deployed=False,
    )
    txt2, sha2 = render_llms_txt(
        cfg,
        code_commit="88703c6487991bfdf5b019d34e89eca36a5f27d1",
        updated_at_utc="2026-12-26T18:30:00Z",
        reset_deployed=False,
    )
    assert txt1 == txt2
    assert sha1 == sha2
    # Different timestamp, identical content -> identical content sha256
    _, sha3 = render_llms_txt(
        cfg,
        code_commit="88703c6487991bfdf5b019d34e89eca36a5f27d1",
        updated_at_utc="2026-12-26T19:00:00Z",
        reset_deployed=False,
    )
    assert sha1 == sha3

    parsed = parse_llms_version(txt1)
    assert parsed is not None
    assert parsed["sha256"] == sha1
    assert parsed["updated_at_utc"] == "2026-12-26T18:30:00Z"
    assert "THE** source of truth" in txt1
    assert "Always check `stream/log_head.json`; if a reset happened after your base, resync from its checkpoint." in txt1
    assert "min_hotkey_spacing_blocks=25" in txt1
    assert "88703c648799" in txt1
    assert "CHANGELOG.md" in txt1

    # SiteLlmsPublisher strictly refuses any key other than llms.txt
    class _FakeS3:
        def __init__(self) -> None:
            self.puts: list[dict[str, Any]] = []

        def put_object(self, **kw: Any) -> None:
            self.puts.append(kw)

    for bad_key in ("index.html", "mech1-dashboard.json", "dashboard-v4/index.html", "async/SPEC.md"):
        with pytest.raises(ValueError):
            SiteLlmsPublisher(
                bucket="teutonic-site",
                endpoint_url="https://example.invalid",
                access_key_id="k",
                secret_access_key="s",
                s3_client=_FakeS3(),
                key=bad_key,
            )

    s3 = _FakeS3()
    pub = SiteLlmsPublisher(
        bucket="teutonic-site",
        endpoint_url="https://example.invalid",
        access_key_id="k",
        secret_access_key="s",
        s3_client=s3,
        local_copy=tmp_path / "llms.txt",
    )
    assert pub.publish_text(txt1) is True
    assert len(s3.puts) == 1
    assert s3.puts[0]["Bucket"] == "teutonic-site"
    assert s3.puts[0]["Key"] == "llms.txt"
    assert s3.puts[0]["ContentType"] == "text/plain; charset=utf-8"
    assert (tmp_path / "llms.txt").read_text(encoding="utf-8") == txt1


def test_hourly_checkpoint_persists_wall_clock_across_restarts(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        chunk_size=64,
        k=4,
        work_dir=tmp_path / "val_ckpt_persist",
        min_hotkey_spacing_blocks=0,
        checkpoint_interval_seconds=3600.0,
    )
    pub = _FakeR2Publisher()
    init_stream_genesis(cfg, start_block=300, r2_publisher=pub, offline=True, seed=0)

    # Backdate last_checkpoint_at_utc by 2 hours to simulate >1h elapsed with no hourly checkpoint yet
    with StreamStateDB(cfg.state_db_path) as db:
        db.set_meta("last_checkpoint_at_utc", "2020-01-01T00:00:00Z")

    teu1, sha1 = _make_tiny_teu(tmp_path, "c1.teu", 1e-3, base_head_seq=0)
    teu2, sha2 = _make_tiny_teu(tmp_path, "c2.teu", 1e-3, base_head_seq=1)

    # First fresh engine (simulating restart): next applied update MUST trigger checkpoint_snap=True
    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        eng1 = StreamApplyEngine(
            cfg, db, master, r2_publisher=pub,
            download_fn=lambda k, d, u: Path(shutil.copy2(teu1, d)),
        )
        db.record_block_commitments(
            301,
            [{
                "block_number": 301, "extrinsic_index": 1, "uid": 1, "hotkey": "hk1",
                "sha256_hex": sha1, "object_key": "submissions/c1.teu",
                "commit_timestamp_utc": "2026-12-26T18:30:00Z", "raw_payload": "m1s:1:a",
            }],
        )
        applied1 = eng1.step_once(wait_prefetch=True)
        eng1.shutdown(wait=True)
        assert len(applied1) == 1
        assert applied1[0]["checkpoint_snap"] is True
        assert db.get_meta_int("last_checkpoint_seq", 0) == 1
        assert db.get_meta("last_checkpoint_at_utc") != "2020-01-01T00:00:00Z"

    # Second fresh engine immediately after restart: elapsed < 3600s -> checkpoint_snap=False
    with StreamStateDB(cfg.state_db_path) as db:
        master = recover_master_state(cfg, db, device="cpu")
        eng2 = StreamApplyEngine(
            cfg, db, master, r2_publisher=pub,
            download_fn=lambda k, d, u: Path(shutil.copy2(teu2, d)),
        )
        db.record_block_commitments(
            302,
            [{
                "block_number": 302, "extrinsic_index": 1, "uid": 2, "hotkey": "hk2",
                "sha256_hex": sha2, "object_key": "submissions/c2.teu",
                "commit_timestamp_utc": "2026-12-26T18:31:00Z", "raw_payload": "m1s:1:b",
            }],
        )
        applied2 = eng2.step_once(wait_prefetch=True)
        eng2.shutdown(wait=True)
        assert len(applied2) == 1
        assert applied2[0]["checkpoint_snap"] is False
        assert db.get_meta_int("last_checkpoint_seq", 0) == 1
