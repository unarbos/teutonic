"""Unit tests for the local memory-mapped eval pool and scorer integration."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from teutonic_m1.config import DATASET_MANIFEST_URL, DATASET_MANIFEST_URL_R2_DEV, EOS_TOKEN_ID
from teutonic_m1.data.eval_pool import (
    EVAL_POOL_VERSION,
    EvalPoolReader,
    build_eval_pool,
)
from teutonic_m1.data.teutonic_dataset import ShardPair
from teutonic_m1.stream.apply_loop import init_stream_genesis
from teutonic_m1.stream.config import EVAL_POOL_DIR_ENV, StreamConfig, resolve_eval_pool_dir
from teutonic_m1.stream.llms import DEFAULT_DATA_MANIFEST_URL
from teutonic_m1.stream.scorer import StreamScorerWorker, derive_stream_eval_seed
from teutonic_m1.stream.state_db import StreamStateDB


def _make_synthetic_shard(shard_id: int, docs: list[str]) -> tuple[ShardPair, bytes, bytes]:
    text_buf = bytearray()
    dtype = np.dtype([
        ("doc_id", "V32"),
        ("shard_id", "<u4"),
        ("byte_offset", "<u8"),
        ("byte_length", "<u8"),
        ("text_sha256", "V32"),
    ])
    rows = np.zeros(len(docs), dtype=dtype)
    for i, doc in enumerate(docs):
        b = doc.encode("utf-8")
        off = len(text_buf)
        text_buf.extend(b)
        rows[i]["doc_id"] = hashlib.sha256(f"{shard_id}:{i}".encode()).digest()
        rows[i]["shard_id"] = shard_id
        rows[i]["byte_offset"] = off
        rows[i]["byte_length"] = len(b)
        rows[i]["text_sha256"] = hashlib.sha256(b).digest()
    idx_io = io.BytesIO()
    np.save(idx_io, rows, allow_pickle=False)
    idx_bytes = idx_io.getvalue()
    txt_bytes = bytes(text_buf)
    sp = ShardPair(
        dataset="synth",
        category="cat",
        shard_id=shard_id,
        index_path=f"index/synth/cat/part-{shard_id:09d}.documents.npy",
        index_sha256=hashlib.sha256(idx_bytes).hexdigest(),
        text_path=f"text/synth/cat/part-{shard_id:09d}.utf8",
        text_sha256=hashlib.sha256(txt_bytes).hexdigest(),
        document_count=len(docs),
    )
    return sp, idx_bytes, txt_bytes


def _simple_tok(text: str) -> list[int]:
    # Deterministic >65535 token IDs to verify uint32 handling
    return [70000 + b for b in text.encode("utf-8")]


def _build_fixture_pool(tmp_path: Path, *, target_tokens: int = 1024, seq_len: int = 16, seqs_per_shard: int = 20):
    shards: list[ShardPair] = []
    payloads: dict[str, tuple[bytes, bytes]] = {}
    for sid in range(8):
        docs = [f"shard-{sid}-doc-{d}-" + ("abcdefghij" * 4) for d in range(12)]
        sp, idx_b, txt_b = _make_synthetic_shard(sid, docs)
        shards.append(sp)
        payloads[sp.text_path] = (idx_b, txt_b)

    pool_dir = tmp_path / "eval_pool"
    manifest = build_eval_pool(
        pool_dir,
        target_tokens=target_tokens,
        seq_len=seq_len,
        seqs_per_shard=seqs_per_shard,
        sample_seed=42,
        shard_pairs=shards,
        fetch_shard_fn=lambda sp: payloads[sp.text_path],
        tokenizer=_simple_tok,
        eos_token_id=EOS_TOKEN_ID,
        mix_shards=2,
        min_free_bytes=0,
    )
    return pool_dir, manifest, shards, payloads


def test_r2_dev_manifest_default_restored():
    assert "text.teutonic.ai" not in DATASET_MANIFEST_URL
    assert DATASET_MANIFEST_URL == DATASET_MANIFEST_URL_R2_DEV
    assert "text.teutonic.ai" not in DEFAULT_DATA_MANIFEST_URL
    assert DEFAULT_DATA_MANIFEST_URL == DATASET_MANIFEST_URL_R2_DEV


def test_build_verify_and_sample_eval_pool(tmp_path: Path):
    pool_dir, manifest, _, _ = _build_fixture_pool(tmp_path, target_tokens=1024, seq_len=16, seqs_per_shard=20)
    assert manifest["version"] == EVAL_POOL_VERSION
    assert manifest["status"] == "complete"
    assert manifest["total_sequences"] == 64
    assert manifest["total_tokens"] == 1024
    assert len(manifest["shards"]) == 4  # 20 + 20 + 20 + 4

    reader = EvalPoolReader(pool_dir, verify_sha256=True)
    try:
        assert reader.total_sequences == 64
        assert reader.seq_len == 16
        # Check uint32 token values preserved (>65535 and EOS_TOKEN_ID)
        first = reader.read_sequence(0)
        assert len(first) == 16
        assert all(t >= 70000 for t in first)

        seed0 = derive_stream_eval_seed(5, "a" * 64, "b" * 64, batch_idx=0)
        seed1 = derive_stream_eval_seed(5, "a" * 64, "b" * 64, batch_idx=1)
        rows_a, idx_a = reader.sample_batch(seed=seed0, epoch=5, batch_idx=0, n_seqs=8, seq_len=16)
        rows_b, idx_b = reader.sample_batch(seed=seed0, epoch=5, batch_idx=0, n_seqs=8, seq_len=16)
        rows_c, idx_c = reader.sample_batch(seed=seed1, epoch=5, batch_idx=1, n_seqs=8, seq_len=16)
        assert rows_a == rows_b
        assert idx_a == idx_b
        assert len(set(idx_a)) == 8
        assert idx_a != idx_c

        # Prefix slicing for shorter seq_len
        short_rows, short_idx = reader.sample_batch(seed=seed0, epoch=5, batch_idx=0, n_seqs=8, seq_len=8)
        assert short_idx == idx_a
        assert [r[:8] for r in rows_a] == short_rows

        with pytest.raises(ValueError):
            reader.sample_batch(seed=seed0, epoch=5, batch_idx=0, n_seqs=8, seq_len=32)
    finally:
        reader.close()

    # Corrupting a shard must fail verify_integrity
    shard0 = pool_dir / manifest["shards"][0]["path"]
    raw = bytearray(shard0.read_bytes())
    raw[0] ^= 0xFF
    shard0.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        EvalPoolReader(pool_dir, verify_sha256=True)


def test_build_eval_pool_resumes_cleanly(tmp_path: Path):
    pool_dir, m1, shards, payloads = _build_fixture_pool(
        tmp_path, target_tokens=320, seq_len=16, seqs_per_shard=10
    )
    assert m1["total_sequences"] == 20
    assert m1["status"] == "complete"

    # Resume to a larger target_tokens; completed shards stay intact
    m2 = build_eval_pool(
        pool_dir,
        target_tokens=640,
        seq_len=16,
        seqs_per_shard=10,
        sample_seed=42,
        shard_pairs=shards,
        fetch_shard_fn=lambda sp: payloads[sp.text_path],
        tokenizer=_simple_tok,
        eos_token_id=EOS_TOKEN_ID,
        mix_shards=2,
        min_free_bytes=0,
    )
    assert m2["total_sequences"] == 40
    assert m2["status"] == "complete"
    assert m2["shards"][:2] == m1["shards"][:2]
    reader = EvalPoolReader(pool_dir, verify_sha256=True)
    reader.close()


def test_build_eval_pool_disk_guard(tmp_path: Path):
    with pytest.raises(RuntimeError, match="disk headroom"):
        shards: list[ShardPair] = []
        payloads: dict[str, tuple[bytes, bytes]] = {}
        sp, idx_b, txt_b = _make_synthetic_shard(0, ["hello world " * 50])
        shards.append(sp)
        payloads[sp.text_path] = (idx_b, txt_b)
        build_eval_pool(
            tmp_path / "guard_pool",
            target_tokens=64,
            seq_len=16,
            seqs_per_shard=4,
            shard_pairs=shards,
            fetch_shard_fn=lambda s: payloads[s.text_path],
            tokenizer=_simple_tok,
            min_free_bytes=10**18,  # impossible headroom
        )


def test_incomplete_pool_rejected_by_default(tmp_path: Path):
    pool_dir, manifest, _, _ = _build_fixture_pool(tmp_path, target_tokens=256, seq_len=16, seqs_per_shard=8)
    manifest["status"] = "building"
    (pool_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="not 'complete'"):
        EvalPoolReader(pool_dir)
    r = EvalPoolReader(pool_dir, allow_building=True)
    assert r.total_sequences == 16
    r.close()


class _DummyEvaluator:
    def load_from_fp32_master(self, master):
        pass

    def evaluate_sequences(self, seqs, should_preempt=None):
        return 1.0, sum(len(s) for s in seqs)


def test_scorer_eval_pool_flag_off_by_default_and_on_when_configured(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(EVAL_POOL_DIR_ENV, raising=False)
    assert resolve_eval_pool_dir(None) is None

    pool_dir, _, _, _ = _build_fixture_pool(tmp_path, target_tokens=1024, seq_len=16, seqs_per_shard=16)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Default (flag off): _eval_pool is None
    cfg_off = StreamConfig(model_scale="tiny", work_dir=work_dir, eval_seqs=4, eval_seq_len=16)
    assert cfg_off.eval_pool_dir is None
    init_stream_genesis(cfg_off, offline=True, seed=0)
    with StreamStateDB(cfg_off.state_db_path) as db:
        w_off = StreamScorerWorker(
            cfg_off, db, gpu_id=0, num_scorers=1, evaluator=_DummyEvaluator(), offline=True
        )
        assert w_off._eval_pool is None

    # Enabled via StreamConfig.eval_pool_dir
    cfg_on = StreamConfig(
        model_scale="tiny",
        work_dir=work_dir,
        eval_seqs=4,
        eval_seq_len=16,
        eval_pool_dir=pool_dir,
    )
    seed = derive_stream_eval_seed(7, "1" * 64, "2" * 64, batch_idx=2)
    with StreamStateDB(cfg_on.state_db_path) as db:
        w_on = StreamScorerWorker(
            cfg_on, db, gpu_id=0, num_scorers=1, evaluator=_DummyEvaluator(), offline=True
        )
        assert w_on._eval_pool is not None
        rows = w_on._sample_tokens(seq=7, seed=seed, batch_idx=2)
        reader = EvalPoolReader(pool_dir)
        expected, _ = reader.sample_batch(seed=seed, epoch=7, batch_idx=2, n_seqs=4, seq_len=16)
        assert rows == expected
        reader.close()
        w_on._eval_pool.close()

    # Enabled via env var TEUTONIC_EVAL_POOL_DIR (online mode)
    monkeypatch.setenv(EVAL_POOL_DIR_ENV, str(pool_dir))
    assert resolve_eval_pool_dir(None) == pool_dir
    with StreamStateDB(cfg_off.state_db_path) as db:
        w_env = StreamScorerWorker(
            cfg_off, db, gpu_id=0, num_scorers=1, evaluator=_DummyEvaluator(), offline=False
        )
        assert w_env._eval_pool is not None
        assert w_env._sample_tokens(seq=7, seed=seed, batch_idx=2) == expected
        w_env._eval_pool.close()
