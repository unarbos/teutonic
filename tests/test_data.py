"""Unit tests for teutonic_m1.data (CPU-only, no network)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from teutonic_m1.data import (
    EpochSampler,
    SimpleByteTokenizer,
    TeutonicR2Client,
    parse_manifest_shard_pairs,
)

INDEX_DTYPE = np.dtype(
    [
        ("doc_id", "|V32"),
        ("shard_id", "<u4"),
        ("byte_offset", "<u8"),
        ("byte_length", "<u8"),
        ("original_mimo_token_count", "<i8"),
        ("text_sha256", "|V32"),
    ]
)


class _FakeResponse:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 1024):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i : i + chunk_size]


class _FakeR2Session:
    """In-memory mock HTTP server supporting manifest, .documents.npy, and Range GETs."""

    def __init__(self, files: dict[str, bytes], base_url: str = "https://mock.r2.test/teutonic-text/") -> None:
        self.files = dict(files)
        self.base_url = base_url
        self.requests_log: list[tuple[str, dict[str, str]]] = []

    def get(self, url: str, headers: dict[str, str] | None = None, timeout: float = 30.0, stream: bool = False):
        hdrs = dict(headers or {})
        self.requests_log.append((url, hdrs))
        if not url.startswith(self.base_url):
            return _FakeResponse(404, b"not found")
        rel = url[len(self.base_url) :]
        if rel not in self.files:
            return _FakeResponse(404, b"not found")
        data = self.files[rel]
        if "Range" in hdrs:
            spec = hdrs["Range"]
            assert spec.startswith("bytes=")
            start_s, end_s = spec[len("bytes=") :].split("-")
            start, end = int(start_s), int(end_s)
            return _FakeResponse(206, data[start : end + 1])
        return _FakeResponse(200, data)


def _build_mock_r2_fixture(
    n_shards: int = 4,
    docs_per_shard: int = 16,
    corrupt_doc_sha: bool = False,
    corrupt_index_sha: bool = False,
    invalid_utf8: bool = False,
) -> tuple[str, _FakeR2Session]:
    base_url = "https://mock.r2.test/teutonic-text/"
    manifest_url = base_url + "manifest.json"
    files: dict[str, bytes] = {}
    objects: list[dict[str, Any]] = []

    for shard_id in range(n_shards):
        shard_buf = bytearray()
        rows = np.zeros(docs_per_shard, dtype=INDEX_DTYPE)
        for doc_idx in range(docs_per_shard):
            text = (
                f"Shard {shard_id} Doc {doc_idx}: "
                + f"Teutonic mechanism one deterministic text payload #{shard_id}-{doc_idx}. " * 6
            )
            raw = b"\xff\xfe\xfd" + text.encode("utf-8") if invalid_utf8 else text.encode("utf-8")
            offset = len(shard_buf)
            shard_buf.extend(raw)

            doc_id_digest = hashlib.sha256(f"{shard_id}:{doc_idx}".encode("utf-8")).digest()
            text_sha = hashlib.sha256(raw).digest()
            if corrupt_doc_sha:
                text_sha = bytes([text_sha[0] ^ 0xFF]) + text_sha[1:]

            rows[doc_idx]["doc_id"] = doc_id_digest
            rows[doc_idx]["shard_id"] = shard_id
            rows[doc_idx]["byte_offset"] = offset
            rows[doc_idx]["byte_length"] = len(raw)
            rows[doc_idx]["original_mimo_token_count"] = len(raw) // 4
            rows[doc_idx]["text_sha256"] = text_sha

        npy_buf = io.BytesIO()
        np.save(npy_buf, rows)
        npy_bytes = npy_buf.getvalue()
        text_bytes = bytes(shard_buf)

        idx_path = f"index/mock-ds/mock-cat/part-{shard_id:09d}.documents.npy"
        txt_path = f"text/mock-ds/mock-cat/part-{shard_id:09d}.utf8"
        files[idx_path] = npy_bytes
        files[txt_path] = text_bytes

        idx_sha = hashlib.sha256(npy_bytes).hexdigest()
        if corrupt_index_sha:
            idx_sha = "0" * 64

        objects.append(
            {
                "role": "index",
                "dataset": "mock-ds",
                "category": "mock-cat",
                "shard_id": shard_id,
                "document_count": docs_per_shard,
                "path": idx_path,
                "sha256": idx_sha,
                "size_bytes": len(npy_bytes),
            }
        )
        objects.append(
            {
                "role": "text",
                "dataset": "mock-ds",
                "category": "mock-cat",
                "shard_id": shard_id,
                "document_count": docs_per_shard,
                "path": txt_path,
                "sha256": hashlib.sha256(text_bytes).hexdigest(),
                "size_bytes": len(text_bytes),
            }
        )

    manifest = {
        "format": "teutonic-packed-text-v2",
        "documents": n_shards * docs_per_shard,
        "objects": objects,
    }
    files["manifest.json"] = json.dumps(manifest).encode("utf-8")
    return manifest_url, _FakeR2Session(files, base_url=base_url)


def test_light_top_level_imports():
    code = (
        "import sys; import teutonic_m1.data; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_r2_mock_sampling_disjoint_deterministic_and_cached(tmp_path: Path):
    manifest_url, session = _build_mock_r2_fixture(n_shards=4, docs_per_shard=20)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)

    sampler1 = EpochSampler(
        seed=123,
        cache_dir=tmp_path / "cache1",
        manifest_url=manifest_url,
        tokenizer=tok,
        session=session,
        cache_epochs=True,
    )
    ep0 = sampler1.sample_epoch(
        epoch=0, n_miners=3, train_tokens_per_miner=128, eval_tokens=128, seq_len=32
    )
    assert ep0.source == "r2"
    assert ep0.eval_tokens.shape == (4, 32)
    assert len(ep0.miner_train) == 3
    for uid in range(3):
        assert ep0.miner_train[uid].shape == (4, 32)

    # Verify Range GET headers were actually used for .utf8 shards
    range_reqs = [r for r in session.requests_log if "Range" in r[1]]
    assert len(range_reqs) > 0
    assert all(url.endswith(".utf8") or url.endswith(".documents.npy") for url, _ in range_reqs)

    # Disjointness across eval and all miners within epoch 0
    seen_ids: set[str] = set()
    for split_name, ids in ep0.doc_ids.items():
        assert len(ids) > 0, split_name
        overlap = seen_ids.intersection(ids)
        assert not overlap, f"Overlap in {split_name}: {overlap}"
        seen_ids.update(ids)

    # Determinism on a fresh cache_dir (re-fetching from mock R2)
    sampler2 = EpochSampler(
        seed=123,
        cache_dir=tmp_path / "cache2",
        manifest_url=manifest_url,
        tokenizer=tok,
        session=session,
        cache_epochs=False,
    )
    ep0_again = sampler2.sample_epoch(
        epoch=0, n_miners=3, train_tokens_per_miner=128, eval_tokens=128, seq_len=32
    )
    assert np.array_equal(ep0.eval_tokens, ep0_again.eval_tokens)
    for uid in range(3):
        assert np.array_equal(ep0.miner_train[uid], ep0_again.miner_train[uid])

    # Different epoch produces different eval slice
    ep1 = sampler1.sample_epoch(
        epoch=1, n_miners=3, train_tokens_per_miner=128, eval_tokens=128, seq_len=32
    )
    assert not np.array_equal(ep0.eval_tokens, ep1.eval_tokens)

    # Local epoch cache hit makes zero new HTTP requests
    reqs_before = len(session.requests_log)
    ep0_cached = sampler1.sample_epoch(
        epoch=0, n_miners=3, train_tokens_per_miner=128, eval_tokens=128, seq_len=32
    )
    assert len(session.requests_log) == reqs_before
    assert np.array_equal(ep0.eval_tokens, ep0_cached.eval_tokens)


def test_r2_sha256_and_strict_utf8_verification(tmp_path: Path):
    # Index SHA256 mismatch
    m_url, sess = _build_mock_r2_fixture(n_shards=1, docs_per_shard=4, corrupt_index_sha=True)
    client = TeutonicR2Client(cache_dir=tmp_path / "bad_idx", manifest_url=m_url, session=sess)
    pairs = client.load_shard_pairs()
    with pytest.raises(ValueError, match="Index SHA256 mismatch"):
        client.load_index(pairs[0])

    # Document SHA256 mismatch
    m_url2, sess2 = _build_mock_r2_fixture(n_shards=1, docs_per_shard=4, corrupt_doc_sha=True)
    client2 = TeutonicR2Client(cache_dir=tmp_path / "bad_doc", manifest_url=m_url2, session=sess2)
    pairs2 = client2.load_shard_pairs()
    with pytest.raises(ValueError, match="Document SHA256 mismatch"):
        client2.fetch_document(pairs2[0], 0)

    # Invalid UTF-8 bytes
    m_url3, sess3 = _build_mock_r2_fixture(n_shards=1, docs_per_shard=4, invalid_utf8=True)
    client3 = TeutonicR2Client(cache_dir=tmp_path / "bad_utf8", manifest_url=m_url3, session=sess3)
    pairs3 = client3.load_shard_pairs()
    with pytest.raises(UnicodeDecodeError):
        client3.fetch_document(pairs3[0], 0)


def test_offline_sampler_disjoint_and_deterministic(tmp_path: Path):
    sampler = EpochSampler(seed=7, cache_dir=tmp_path / "off_cache", offline=True)
    ep0 = sampler.sample_epoch(
        epoch=0, n_miners=4, train_tokens_per_miner=256, eval_tokens=128, seq_len=32
    )
    ep0_dup = EpochSampler(seed=7, cache_dir=tmp_path / "off_cache2", offline=True).sample_epoch(
        epoch=0, n_miners=4, train_tokens_per_miner=256, eval_tokens=128, seq_len=32
    )
    ep1 = sampler.sample_epoch(
        epoch=1, n_miners=4, train_tokens_per_miner=256, eval_tokens=128, seq_len=32
    )

    assert ep0.source == "offline"
    assert ep0.eval_tokens.shape == (4, 32)
    assert len(ep0.eval_token_lists()) == 4
    assert np.array_equal(ep0.eval_tokens, ep0_dup.eval_tokens)
    assert not np.array_equal(ep0.eval_tokens, ep1.eval_tokens)

    # Strictly disjoint documents across eval and all 4 miners
    seen: set[str] = set()
    for split, ids in ep0.doc_ids.items():
        assert not seen.intersection(ids), f"Overlap in {split}"
        seen.update(ids)


def test_r2_client_retries_429_and_503_with_backoff(tmp_path: Path) -> None:
    manifest_url, base_sess = _build_mock_r2_fixture(n_shards=1, docs_per_shard=4)
    calls = {"doc_429": 0}
    sleeps: list[float] = []

    class _FlakySession:
        def get(self, url: str, headers=None, timeout: float = 30.0, stream: bool = False):
            if headers and "Range" in headers and calls["doc_429"] < 2:
                calls["doc_429"] += 1
                resp = _FakeResponse(429 if calls["doc_429"] == 1 else 503, b"rate limited")
                resp.headers = {"Retry-After": "1.5"} if calls["doc_429"] == 1 else {}
                return resp
            return base_sess.get(url, headers=headers, timeout=timeout, stream=stream)

    client = TeutonicR2Client(
        cache_dir=tmp_path / "cache",
        manifest_url=manifest_url,
        session=_FlakySession(),
        max_retries=4,
        backoff_base=0.2,
        backoff_max=5.0,
        sleep_fn=sleeps.append,
    )
    shards = client.load_shard_pairs()
    doc_id, text = client.fetch_document(shards[0], 0)
    assert doc_id
    assert text
    assert calls["doc_429"] == 2
    assert len(sleeps) == 2
    assert sleeps[0] == 1.5
    assert 0.4 <= sleeps[1] <= 0.55


def test_r2_client_raises_after_exhausting_429_retries(tmp_path: Path) -> None:
    manifest_url, base_sess = _build_mock_r2_fixture(n_shards=1, docs_per_shard=2)
    sleeps: list[float] = []

    class _Always429DocSession:
        def get(self, url: str, headers=None, timeout: float = 30.0, stream: bool = False):
            if headers and "Range" in headers:
                resp = _FakeResponse(429, b"rate limited")
                resp.headers = {}
                return resp
            return base_sess.get(url, headers=headers, timeout=timeout, stream=stream)

    client = TeutonicR2Client(
        cache_dir=tmp_path / "cache",
        manifest_url=manifest_url,
        session=_Always429DocSession(),
        max_retries=2,
        backoff_base=0.1,
        backoff_max=1.0,
        sleep_fn=sleeps.append,
    )
    shards = client.load_shard_pairs()
    with pytest.raises(RuntimeError, match="HTTP 429"):
        client.fetch_document(shards[0], 0)
    assert len(sleeps) == 2


def test_partial_index_reads_match_full_index_and_skip_full_download(tmp_path: Path, monkeypatch):
    """Range-reading one .documents.npy row yields byte-identical documents to the full index."""
    manifest_url, session = _build_mock_r2_fixture(n_shards=4, docs_per_shard=20)
    monkeypatch.setenv("TEUTONIC_DATASET_PARTIAL_INDEX", "1")
    partial = TeutonicR2Client(cache_dir=tmp_path / "partial", manifest_url=manifest_url, session=session)
    monkeypatch.setenv("TEUTONIC_DATASET_PARTIAL_INDEX", "0")
    full = TeutonicR2Client(cache_dir=tmp_path / "full", manifest_url=manifest_url, session=session)
    monkeypatch.delenv("TEUTONIC_DATASET_PARTIAL_INDEX")

    p_pairs = partial.load_shard_pairs()
    f_pairs = full.load_shard_pairs()
    before = len(session.requests_log)
    got_partial = [
        [partial.fetch_document(shard_p, d) for d in range(shard_p.document_count)] for shard_p in p_pairs
    ]
    after_partial = len(session.requests_log)
    got_full = [
        [full.fetch_document(shard_f, d) for d in range(shard_f.document_count)] for shard_f in f_pairs
    ]
    assert got_partial == got_full
    partial_reqs = session.requests_log[before:after_partial]
    assert partial_reqs
    # Every index access is a small Range GET; the full ~1-2 MB index is never downloaded.
    assert all("Range" in hdrs for url, hdrs in partial_reqs if url.endswith(".documents.npy"))
    before_full = after_partial
    assert any(
        url.endswith(".documents.npy") and "Range" not in hdrs
        for url, hdrs in session.requests_log[before_full:]
    )
    # Partial reads never write a fake full index into the cache.
    assert not list((tmp_path / "partial" / "indexes").rglob("*.npy"))


def test_partial_index_eval_rounds_are_deterministic(tmp_path: Path, monkeypatch):
    manifest_url, session = _build_mock_r2_fixture(n_shards=4, docs_per_shard=20)
    tok = SimpleByteTokenizer(vocab_size=260, eos_token_id=256)
    outs = []
    for flag, name in (("0", "full"), ("1", "partial")):
        monkeypatch.setenv("TEUTONIC_DATASET_PARTIAL_INDEX", flag)
        sampler = EpochSampler(
            seed=99,
            cache_dir=tmp_path / name,
            manifest_url=manifest_url,
            tokenizer=tok,
            session=session,
            cache_epochs=False,
        )
        rounds = [
            sampler.sample_eval_round(epoch=3, round_index=b, eval_tokens=256, seq_len=32)[0]
            for b in range(4)
        ]
        outs.append(rounds)
    assert outs[0] == outs[1]


def test_partial_index_falls_back_to_full_download_on_bad_layout(tmp_path: Path, monkeypatch):
    manifest_url, session = _build_mock_r2_fixture(n_shards=1, docs_per_shard=4)
    monkeypatch.setenv("TEUTONIC_DATASET_PARTIAL_INDEX", "1")
    client = TeutonicR2Client(cache_dir=tmp_path / "c", manifest_url=manifest_url, session=session)
    pairs = client.load_shard_pairs()

    def boom(shard, doc_idx):
        raise ValueError("unexpected layout")

    monkeypatch.setattr(client, "_index_row_partial", boom)
    doc_id, text = client.fetch_document(pairs[0], 1)
    assert doc_id and text
    assert any(url.endswith(".documents.npy") and "Range" not in hdrs for url, hdrs in session.requests_log)
