"""Pre-tokenized local memory-mapped eval pool for SN3 Mechanism 1 scoring.

Layout inside pool_dir (e.g. /root/eval_pool/ or R2 eval_pool/v1/):
  - shards/pool_000000.bin, shards/pool_000001.bin, ...
      Raw little-endian uint32 arrays of shape (num_sequences, seq_len).
      Default: seq_len = 2048, seqs_per_shard = 65536 (512 MiB per shard).
  - index.npy
      uint64 cumulative sequence offsets of shape (num_shards + 1,):
      [0, n_0, n_0 + n_1, ..., total_sequences].
  - manifest.json
      Pool metadata, tokenizer pin, sample seed, per-shard byte sizes and SHA-256
      digests, index_sha256, and total_sequences so anyone can verify scoring.
  - build_state.json
      Resumable builder checkpoint (local only; not uploaded to R2).

When enabled in StreamScorerWorker (default: OFF), EvalPoolReader.sample_batch
uses the exact same block-hash-derived seed as EpochSampler to draw n_seqs
distinct sequences deterministically via memory-mapped reads (< 1 ms, zero network I/O).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob as _glob
import hashlib
import io
import json
import os
import pickle
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urljoin

import numpy as np
import requests

from teutonic_m1.config import (
    DATASET_MANIFEST_URL_R2_DEV,
    EOS_TOKEN_ID,
    TOKENIZER_REPO,
    TOKENIZER_REVISION,
)
from teutonic_m1.data import text_r2_auth
from teutonic_m1.data.teutonic_dataset import (
    ShardPair,
    _atomic_write_bytes,
    _derive_seed,
    parse_manifest_shard_pairs,
)

EVAL_POOL_VERSION = 1
EVAL_POOL_DTYPE = "uint32"
EVAL_POOL_NP_DTYPE = np.dtype("<u4")
DEFAULT_EVAL_POOL_SEQ_LEN = 2048
DEFAULT_SEQS_PER_SHARD = 65536  # 65,536 * 2,048 * 4 bytes = 512 MiB exact
DEFAULT_TARGET_TOKENS = 25_000_000_000  # 25B tokens (~12.2M seqs, ~93.2 GiB)
DEFAULT_SAMPLE_SEED = 20261226
DEFAULT_MIN_FREE_BYTES = 1024**4  # keep >= 1 TiB free on pod disk
DEFAULT_POOL_ID = "v1"


def _utc_now_iso() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _write_index_npy(path: Path, shard_seq_counts: Sequence[int]) -> str:
    offsets = np.zeros(len(shard_seq_counts) + 1, dtype=np.uint64)
    if shard_seq_counts:
        np.cumsum(np.asarray(shard_seq_counts, dtype=np.uint64), out=offsets[1:])
    buf = io.BytesIO()
    np.save(buf, offsets, allow_pickle=False)
    raw = buf.getvalue()
    _atomic_write_bytes(path, raw)
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PoolShardEntry:
    path: str
    num_sequences: int
    start_seq: int
    nbytes: int
    sha256: str


class EvalPoolReader:
    """Memory-mapped deterministic reader over a pre-tokenized eval pool."""

    def __init__(
        self,
        pool_dir: str | Path,
        *,
        allow_building: bool = False,
        verify_sha256: bool = False,
    ) -> None:
        self.pool_dir = Path(pool_dir)
        self.manifest_path = self.pool_dir / "manifest.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Eval pool manifest not found: {self.manifest_path}")

        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        version = int(self.manifest.get("version", 0))
        if version != EVAL_POOL_VERSION:
            raise ValueError(f"Unsupported eval pool version {version}; expected {EVAL_POOL_VERSION}")

        status = str(self.manifest.get("status", "complete"))
        if status != "complete" and not allow_building:
            raise ValueError(
                f"Eval pool at {self.pool_dir} has status={status!r} (not 'complete')"
            )

        dtype_name = str(self.manifest.get("dtype", ""))
        if dtype_name != EVAL_POOL_DTYPE:
            raise ValueError(f"Unsupported eval pool dtype {dtype_name!r}; expected {EVAL_POOL_DTYPE!r}")

        self.seq_len = int(self.manifest["seq_len"])
        if self.seq_len <= 0:
            raise ValueError(f"Invalid seq_len={self.seq_len}")

        self.pool_id = str(self.manifest.get("pool_id", DEFAULT_POOL_ID))
        self.shards: list[PoolShardEntry] = []
        running = 0
        for raw in self.manifest.get("shards", []):
            n_seqs = int(raw["num_sequences"])
            start_seq = int(raw.get("start_seq", running))
            expected_bytes = n_seqs * self.seq_len * EVAL_POOL_NP_DTYPE.itemsize
            nbytes = int(raw.get("bytes", expected_bytes))
            if start_seq != running:
                raise ValueError(
                    f"Non-contiguous start_seq in {raw['path']}: expected {running}, got {start_seq}"
                )
            if nbytes != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch in manifest for {raw['path']}: {nbytes} != {expected_bytes}"
                )
            shard_path = self.pool_dir / str(raw["path"])
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing eval pool shard: {shard_path}")
            actual_size = shard_path.stat().st_size
            if actual_size != expected_bytes:
                raise ValueError(
                    f"Shard file size mismatch for {shard_path}: {actual_size} != {expected_bytes}"
                )
            self.shards.append(
                PoolShardEntry(
                    path=str(raw["path"]),
                    num_sequences=n_seqs,
                    start_seq=start_seq,
                    nbytes=nbytes,
                    sha256=str(raw["sha256"]).lower(),
                )
            )
            running += n_seqs

        self.total_sequences = running
        manifest_total = int(self.manifest.get("total_sequences", running))
        if manifest_total != self.total_sequences:
            raise ValueError(
                f"Manifest total_sequences={manifest_total} != sum(shards)={self.total_sequences}"
            )
        if self.total_sequences <= 0:
            raise ValueError(f"Eval pool at {self.pool_dir} contains 0 sequences")

        index_name = str(self.manifest.get("index_file", "index.npy"))
        index_path = self.pool_dir / index_name
        expected_offsets = np.zeros(len(self.shards) + 1, dtype=np.uint64)
        for i, entry in enumerate(self.shards):
            expected_offsets[i + 1] = expected_offsets[i] + entry.num_sequences
        if index_path.is_file():
            loaded = np.load(index_path, allow_pickle=False)
            if loaded.dtype != np.uint64 or not np.array_equal(loaded, expected_offsets):
                raise ValueError(f"Eval pool index mismatch in {index_path}")
        self._offsets: np.ndarray = expected_offsets
        self._mmaps: list[Optional[np.memmap]] = [None] * len(self.shards)

        if verify_sha256:
            self.verify_integrity()

    def verify_integrity(self) -> None:
        """Verify SHA-256 of index.npy and every shard file against manifest.json."""
        index_sha = str(self.manifest.get("index_sha256", "")).lower()
        index_path = self.pool_dir / str(self.manifest.get("index_file", "index.npy"))
        if index_sha:
            if not index_path.is_file():
                raise FileNotFoundError(f"Missing eval pool index: {index_path}")
            actual_idx = _sha256_file(index_path)
            if actual_idx != index_sha:
                raise ValueError(
                    f"Index SHA-256 mismatch for {index_path}: expected {index_sha}, got {actual_idx}"
                )
        for entry in self.shards:
            p = self.pool_dir / entry.path
            actual = _sha256_file(p)
            if actual != entry.sha256:
                raise ValueError(
                    f"Shard SHA-256 mismatch for {p}: expected {entry.sha256}, got {actual}"
                )

    def _get_mmap(self, shard_idx: int) -> np.memmap:
        mm = self._mmaps[shard_idx]
        if mm is None:
            entry = self.shards[shard_idx]
            mm = np.memmap(
                self.pool_dir / entry.path,
                dtype=EVAL_POOL_NP_DTYPE,
                mode="r",
                shape=(entry.num_sequences, self.seq_len),
            )
            self._mmaps[shard_idx] = mm
        return mm

    def read_sequence(self, global_seq_idx: int, seq_len: Optional[int] = None) -> list[int]:
        if global_seq_idx < 0 or global_seq_idx >= self.total_sequences:
            raise IndexError(
                f"global_seq_idx={global_seq_idx} out of range [0, {self.total_sequences})"
            )
        target_len = self.seq_len if seq_len is None else int(seq_len)
        if target_len <= 0 or target_len > self.seq_len:
            raise ValueError(
                f"Requested seq_len={target_len} incompatible with pool seq_len={self.seq_len}"
            )
        shard_idx = int(np.searchsorted(self._offsets, global_seq_idx, side="right")) - 1
        local_row = int(global_seq_idx - int(self._offsets[shard_idx]))
        mm = self._get_mmap(shard_idx)
        row = mm[local_row, :target_len]
        return [int(x) for x in row]

    def sample_batch(
        self,
        *,
        seed: int,
        epoch: int,
        batch_idx: int,
        n_seqs: int,
        seq_len: int,
    ) -> tuple[list[list[int]], list[int]]:
        """Deterministically sample n_seqs distinct sequences from the pool."""
        n_seqs_i = int(n_seqs)
        seq_len_i = int(seq_len)
        if n_seqs_i <= 0:
            raise ValueError(f"n_seqs must be > 0, got {n_seqs_i}")
        if n_seqs_i > self.total_sequences:
            raise ValueError(
                f"Requested n_seqs={n_seqs_i} exceeds pool total_sequences={self.total_sequences}"
            )
        if seq_len_i <= 0 or seq_len_i > self.seq_len:
            raise ValueError(
                f"Requested seq_len={seq_len_i} exceeds pool seq_len={self.seq_len}"
            )

        rng = np.random.default_rng(
            _derive_seed(int(seed), int(epoch), "eval_pool", int(batch_idx))
        )
        picked: list[int] = []
        seen: set[int] = set()
        while len(picked) < n_seqs_i:
            idx = int(rng.integers(0, self.total_sequences))
            if idx not in seen:
                seen.add(idx)
                picked.append(idx)

        rows = [self.read_sequence(idx, seq_len=seq_len_i) for idx in picked]
        return rows, picked

    def close(self) -> None:
        for i, mm in enumerate(self._mmaps):
            if mm is not None:
                try:
                    mm._mmap.close()  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001
                    pass
                self._mmaps[i] = None


class _Scorer429Monitor:
    """Watches live scorer logs and reports recent HTTP 429s/min so the builder can yield."""

    def __init__(self, log_glob: str) -> None:
        self.log_glob = log_glob
        self._offsets: dict[str, int] = {}
        self._history: list[tuple[float, int]] = []
        self._snapshot_initial()

    def _snapshot_initial(self) -> None:
        for p in _glob.glob(self.log_glob):
            try:
                self._offsets[p] = os.path.getsize(p)
            except OSError:
                pass

    def recent_429_per_min(self, window_seconds: float = 60.0) -> float:
        now = time.monotonic()
        delta = 0
        for p in _glob.glob(self.log_glob):
            try:
                size = os.path.getsize(p)
                prev = self._offsets.get(p, size)
                if size < prev:
                    prev = 0
                if size > prev:
                    with open(p, "rb") as f:
                        f.seek(prev)
                        chunk = f.read(size - prev)
                    delta += chunk.count(b"HTTP 429")
                    self._offsets[p] = size
            except OSError:
                pass
        if delta > 0:
            self._history.append((now, delta))
        cutoff = now - window_seconds
        self._history = [(t, c) for (t, c) in self._history if t >= cutoff]
        total = sum(c for _, c in self._history)
        return total * (60.0 / max(window_seconds, 1.0))


def _load_shard_pairs(
    manifest_url: str,
    shard_pairs_cache: Optional[Path] = None,
) -> list[ShardPair]:
    if shard_pairs_cache is not None and shard_pairs_cache.is_file():
        with shard_pairs_cache.open("rb") as f:
            pairs = pickle.load(f)
        if pairs:
            return list(pairs)
    if os.path.exists(manifest_url):
        manifest = json.loads(Path(manifest_url).read_text(encoding="utf-8"))
    else:
        resp = requests.get(manifest_url, timeout=180)
        resp.raise_for_status()
        manifest = resp.json()
    pairs = parse_manifest_shard_pairs(manifest)
    if not pairs:
        raise ValueError(f"No valid shard pairs found in {manifest_url}")
    return pairs


def _polite_get_bytes(
    session: requests.Session,
    url: str,
    *,
    expected_sha256: Optional[str] = None,
    min_interval_seconds: float = 1.5,
    last_request_time: list[float],
    max_retries: int = 8,
    base_backoff: float = 5.0,
    max_backoff: float = 120.0,
    timeout: float = 180.0,
) -> bytes:
    """Polite HTTP GET with minimum spacing, exponential backoff on 429/5xx, and SHA-256 check."""
    auth_data = text_r2_auth.try_get_bytes(url)
    if auth_data is not None:
        if expected_sha256 and hashlib.sha256(auth_data).hexdigest() != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {url} (authenticated S3 read)")
        return auth_data
    for attempt in range(max_retries):
        now = time.monotonic()
        wait = min_interval_seconds - (now - last_request_time[0])
        if wait > 0:
            time.sleep(wait)
        last_request_time[0] = time.monotonic()
        try:
            resp = session.get(url, timeout=timeout)
        except requests.RequestException as exc:
            delay = min(max_backoff, base_backoff * (2**attempt))
            print(
                f"[eval_pool] request error for {url}: {exc} (attempt {attempt + 1}/{max_retries}); sleeping {delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            continue

        if resp.status_code == 200:
            data = resp.content
            if expected_sha256:
                actual = hashlib.sha256(data).hexdigest()
                if actual != expected_sha256.lower():
                    delay = min(max_backoff, base_backoff * (2**attempt))
                    print(
                        f"[eval_pool] SHA-256 mismatch for {url}: {actual} != {expected_sha256}; retrying in {delay:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
            return data

        if resp.status_code in (429, 500, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            delay = min(max_backoff, base_backoff * (2**attempt))
            if retry_after:
                try:
                    delay = max(delay, min(max_backoff, float(retry_after)))
                except ValueError:
                    pass
            print(
                f"[eval_pool] HTTP {resp.status_code} for {url} (attempt {attempt + 1}/{max_retries}); backing off {delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            continue

        resp.raise_for_status()

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts")


def _extract_docs_from_shard_bytes(index_bytes: bytes, text_bytes: bytes) -> list[str]:
    idx_arr = np.load(io.BytesIO(index_bytes), allow_pickle=False)
    docs: list[str] = []
    for row in idx_arr:
        off = int(row["byte_offset"])
        ln = int(row["byte_length"])
        if ln <= 0:
            continue
        docs.append(text_bytes[off : off + ln].decode("utf-8", errors="strict"))
    return docs


def _encode_batch_fn(tokenizer: Any, eos_token_id: int) -> Callable[[list[str]], list[list[int]]]:
    if callable(tokenizer) and not hasattr(tokenizer, "encode"):
        def _call_simple(texts: list[str]) -> list[list[int]]:
            out: list[list[int]] = []
            for t in texts:
                ids = list(tokenizer(t))
                ids.append(eos_token_id)
                out.append(ids)
            return out
        return _call_simple

    def _call_hf(texts: list[str]) -> list[list[int]]:
        enc = tokenizer(texts, add_special_tokens=False)
        out: list[list[int]] = []
        for ids in enc["input_ids"]:
            ids.append(eos_token_id)
            out.append(ids)
        return out

    return _call_hf


def build_eval_pool(
    output_dir: str | Path,
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    seq_len: int = DEFAULT_EVAL_POOL_SEQ_LEN,
    seqs_per_shard: int = DEFAULT_SEQS_PER_SHARD,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    pool_id: str = DEFAULT_POOL_ID,
    manifest_url: str = DATASET_MANIFEST_URL_R2_DEV,
    shard_pairs_cache: Optional[Path] = None,
    shard_pairs: Optional[Sequence[ShardPair]] = None,
    fetch_shard_fn: Optional[Callable[[ShardPair], tuple[bytes, bytes]]] = None,
    tokenizer: Any = None,
    eos_token_id: int = EOS_TOKEN_ID,
    mix_shards: int = 4,
    min_request_interval: float = 1.5,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    scorer_log_glob: Optional[str] = None,
    max_scorer_429_per_min: float = 2500.0,
    scorer_backoff_seconds: float = 45.0,
    tokenize_batch_size: int = 512,
) -> dict[str, Any]:
    """Build (or resume) a pre-tokenized memory-mapped eval pool."""
    out = Path(output_dir)
    shards_dir = out / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    index_path = out / "index.npy"
    state_path = out / "build_state.json"

    if seq_len <= 0 or seqs_per_shard <= 0 or target_tokens <= 0:
        raise ValueError("seq_len, seqs_per_shard, and target_tokens must be > 0")

    target_sequences = (int(target_tokens) + int(seq_len) - 1) // int(seq_len)

    pairs: list[ShardPair] = (
        list(shard_pairs)
        if shard_pairs is not None
        else _load_shard_pairs(manifest_url, shard_pairs_cache=shard_pairs_cache)
    )

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_REPO,
            revision=TOKENIZER_REVISION,
            trust_remote_code=True,
        )
    encode_batch = _encode_batch_fn(tokenizer, int(eos_token_id))

    perm_rng = np.random.default_rng(int(sample_seed))
    shard_order = perm_rng.permutation(len(pairs))

    completed_shards: list[dict[str, Any]] = []
    cursor = 0
    total_sequences = 0
    created_at_utc = _utc_now_iso()
    if state_path.is_file() and manifest_path.is_file():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            int(prev_manifest.get("sample_seed", -1)) == int(sample_seed)
            and int(prev_manifest.get("seq_len", -1)) == int(seq_len)
        ):
            completed_shards = list(prev_manifest.get("shards", []))
            cursor = int(prev_state.get("next_shard_cursor", 0))
            total_sequences = sum(int(s["num_sequences"]) for s in completed_shards)
            created_at_utc = str(prev_manifest.get("created_at_utc", created_at_utc))
            print(
                f"[eval_pool] Resuming build at cursor={cursor}, "
                f"completed_shards={len(completed_shards)}, "
                f"total_sequences={total_sequences:,}/{target_sequences:,}",
                flush=True,
            )

    def _save_manifest(status: str) -> dict[str, Any]:
        counts = [int(s["num_sequences"]) for s in completed_shards]
        idx_sha = _write_index_npy(index_path, counts)
        tot_seqs = sum(counts)
        tot_bytes = sum(int(s["bytes"]) for s in completed_shards)
        manifest_payload: dict[str, Any] = {
            "version": EVAL_POOL_VERSION,
            "pool_id": pool_id,
            "status": status,
            "created_at_utc": created_at_utc,
            "updated_at_utc": _utc_now_iso(),
            "corpus_manifest_url": manifest_url,
            "tokenizer_repo": TOKENIZER_REPO,
            "tokenizer_revision": TOKENIZER_REVISION,
            "eos_token_id": int(eos_token_id),
            "sample_seed": int(sample_seed),
            "dtype": EVAL_POOL_DTYPE,
            "seq_len": int(seq_len),
            "seqs_per_shard": int(seqs_per_shard),
            "target_tokens": int(target_tokens),
            "target_sequences": int(target_sequences),
            "total_sequences": int(tot_seqs),
            "total_tokens": int(tot_seqs) * int(seq_len),
            "total_bytes": int(tot_bytes),
            "source_shards_consumed": int(cursor),
            "index_file": "index.npy",
            "index_sha256": idx_sha,
            "shards": completed_shards,
        }
        _atomic_write_json(manifest_path, manifest_payload)
        _atomic_write_json(
            state_path,
            {
                "next_shard_cursor": int(cursor),
                "completed_pool_shards": len(completed_shards),
                "total_sequences": int(tot_seqs),
                "updated_at_utc": _utc_now_iso(),
            },
        )
        return manifest_payload

    if total_sequences >= target_sequences:
        return _save_manifest("complete")

    base_url = manifest_url.rsplit("/", 1)[0] + "/"
    session = requests.Session()
    session.headers.update({"User-Agent": "teutonic-eval-pool-builder/1.0"})
    last_req_t = [0.0]
    monitor = _Scorer429Monitor(scorer_log_glob) if scorer_log_glob else None

    def _default_fetch(sp: ShardPair) -> tuple[bytes, bytes]:
        if monitor is not None:
            rate = monitor.recent_429_per_min()
            if rate > max_scorer_429_per_min:
                print(
                    f"[eval_pool] Live scorer 429 rate high ({rate:.0f}/min > {max_scorer_429_per_min:.0f}/min); "
                    f"pausing {scorer_backoff_seconds:.0f}s",
                    flush=True,
                )
                time.sleep(scorer_backoff_seconds)
        idx_url = urljoin(base_url, sp.index_path)
        txt_url = urljoin(base_url, sp.text_path)
        idx_b = _polite_get_bytes(
            session,
            idx_url,
            expected_sha256=sp.index_sha256 or None,
            min_interval_seconds=min_request_interval,
            last_request_time=last_req_t,
        )
        txt_b = _polite_get_bytes(
            session,
            txt_url,
            expected_sha256=sp.text_sha256 or None,
            min_interval_seconds=min_request_interval,
            last_request_time=last_req_t,
        )
        return idx_b, txt_b

    fetcher = fetch_shard_fn or _default_fetch

    token_buf = np.empty(0, dtype=EVAL_POOL_NP_DTYPE)
    seq_chunks: list[np.ndarray] = []
    buffered_seqs = 0
    t_start = time.monotonic()
    start_seqs = total_sequences

    def _check_disk_free(required_bytes: int) -> None:
        free = shutil.disk_usage(out).free
        if free - required_bytes < min_free_bytes:
            raise RuntimeError(
                f"Stopping eval pool build to preserve disk headroom: "
                f"free={free / 1e9:.1f} GB, needed={required_bytes / 1e9:.1f} GB, "
                f"min_free={min_free_bytes / 1e9:.1f} GB"
            )

    def _flush_pool_shard(arr_2d: np.ndarray) -> None:
        nonlocal total_sequences
        n_rows = int(arr_2d.shape[0])
        if n_rows <= 0:
            return
        raw_bytes = arr_2d.astype(EVAL_POOL_NP_DTYPE, copy=False).tobytes()
        _check_disk_free(len(raw_bytes))
        shard_idx = len(completed_shards)
        rel_path = f"shards/pool_{shard_idx:06d}.bin"
        dst = out / rel_path
        _atomic_write_bytes(dst, raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        completed_shards.append(
            {
                "path": rel_path,
                "num_sequences": n_rows,
                "start_seq": int(total_sequences),
                "bytes": len(raw_bytes),
                "sha256": digest,
            }
        )
        total_sequences += n_rows
        _save_manifest("building")
        elapsed = max(time.monotonic() - t_start, 1e-6)
        done_seqs = total_sequences - start_seqs
        toks_per_sec = (done_seqs * seq_len) / elapsed
        rem_seqs = max(0, target_sequences - total_sequences)
        eta_h = ((rem_seqs * seq_len) / max(toks_per_sec, 1.0)) / 3600.0 if done_seqs > 0 else 0.0
        print(
            f"[eval_pool] Wrote {rel_path} ({n_rows:,} seqs, {len(raw_bytes) / (1024**2):.1f} MiB) | "
            f"total={total_sequences:,}/{target_sequences:,} seqs "
            f"({total_sequences * seq_len / 1e9:.2f}/{target_tokens / 1e9:.2f}B tok) | "
            f"rate={toks_per_sec / 1e6:.2f} Mtok/s | ETA={eta_h:.2f}h | src_shards={cursor}",
            flush=True,
        )

    while total_sequences + buffered_seqs < target_sequences and cursor < len(shard_order):
        batch_docs: list[str] = []
        end_cursor = min(cursor + max(1, int(mix_shards)), len(shard_order))
        while cursor < end_cursor:
            sp = pairs[int(shard_order[cursor])]
            cursor += 1
            try:
                idx_b, txt_b = fetcher(sp)
                docs = _extract_docs_from_shard_bytes(idx_b, txt_b)
                batch_docs.extend(docs)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[eval_pool] Skipping source shard {sp.text_path} due to error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

        if not batch_docs:
            continue

        mix_rng = np.random.default_rng(_derive_seed(int(sample_seed), "mix_batch", cursor))
        doc_perm = mix_rng.permutation(len(batch_docs))
        shuffled_docs = [batch_docs[int(i)] for i in doc_perm]
        del batch_docs

        parts: list[np.ndarray] = [token_buf] if len(token_buf) > 0 else []
        for i in range(0, len(shuffled_docs), tokenize_batch_size):
            encoded = encode_batch(shuffled_docs[i : i + tokenize_batch_size])
            flat = [tok for seq_ids in encoded for tok in seq_ids]
            if flat:
                parts.append(np.asarray(flat, dtype=EVAL_POOL_NP_DTYPE))
        del shuffled_docs

        if not parts:
            continue
        combined = np.concatenate(parts) if len(parts) > 1 else parts[0]
        n_full = len(combined) // seq_len
        if n_full > 0:
            rows_2d = combined[: n_full * seq_len].reshape(n_full, seq_len)
            token_buf = combined[n_full * seq_len :].copy()
            seq_chunks.append(rows_2d)
            buffered_seqs += n_full
        else:
            token_buf = combined.copy()

        while buffered_seqs >= seqs_per_shard and total_sequences < target_sequences:
            merged = np.concatenate(seq_chunks, axis=0) if len(seq_chunks) > 1 else seq_chunks[0]
            take = min(seqs_per_shard, target_sequences - total_sequences)
            _flush_pool_shard(merged[:take])
            rem = merged[take:]
            if len(rem) > 0:
                seq_chunks = [rem.copy()]
                buffered_seqs = len(rem)
            else:
                seq_chunks = []
                buffered_seqs = 0

    if buffered_seqs > 0 and total_sequences < target_sequences:
        merged = np.concatenate(seq_chunks, axis=0) if len(seq_chunks) > 1 else seq_chunks[0]
        take = min(len(merged), target_sequences - total_sequences)
        _flush_pool_shard(merged[:take])

    final_status = "complete" if total_sequences >= target_sequences else "incomplete"
    manifest = _save_manifest(final_status)
    print(
        f"[eval_pool] Build finished with status={final_status}: "
        f"{manifest['total_sequences']:,} seqs ({manifest['total_tokens'] / 1e9:.2f}B tokens) "
        f"across {len(manifest['shards'])} shards ({manifest['total_bytes'] / (1024**3):.2f} GiB).",
        flush=True,
    )
    return manifest


def _load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def upload_eval_pool_to_r2(
    pool_dir: str | Path,
    *,
    r2_env_path: str | Path,
    prefix: str = "eval_pool/v1",
    bucket: Optional[str] = None,
) -> dict[str, Any]:
    """Upload a completed eval pool to R2 (shards first, index.npy, then manifest.json last)."""
    import boto3
    from botocore.exceptions import ClientError

    reader = EvalPoolReader(pool_dir, allow_building=False, verify_sha256=False)
    env = _load_env_file(Path(r2_env_path))
    endpoint = env.get("R2_ENDPOINT_URL") or env.get("AWS_ENDPOINT_URL")
    access_key = env.get("R2_ACCESS_KEY_ID") or env.get("AWS_ACCESS_KEY_ID")
    secret_key = env.get("R2_SECRET_ACCESS_KEY") or env.get("AWS_SECRET_ACCESS_KEY")
    bucket_name = bucket or env.get("R2_BUCKET") or "teutonic-mech1"
    if not (endpoint and access_key and secret_key):
        raise ValueError(f"Missing R2 credentials in {r2_env_path}")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )
    pfx = prefix.strip("/")
    uploaded = 0
    skipped = 0

    def _upload_one(local_path: Path, rel_key: str, content_type: str) -> None:
        nonlocal uploaded, skipped
        key = f"{pfx}/{rel_key}"
        size = local_path.stat().st_size
        try:
            head = s3.head_object(Bucket=bucket_name, Key=key)
            if int(head.get("ContentLength", -1)) == size:
                skipped += 1
                return
        except ClientError:
            pass
        s3.upload_file(
            str(local_path),
            bucket_name,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        uploaded += 1

    for entry in reader.shards:
        _upload_one(reader.pool_dir / entry.path, entry.path, "application/octet-stream")
    index_name = str(reader.manifest.get("index_file", "index.npy"))
    _upload_one(reader.pool_dir / index_name, index_name, "application/octet-stream")
    s3.upload_file(
        str(reader.manifest_path),
        bucket_name,
        f"{pfx}/manifest.json",
        ExtraArgs={"ContentType": "application/json"},
    )
    uploaded += 1
    reader.close()
    return {
        "bucket": bucket_name,
        "prefix": pfx,
        "uploaded": uploaded,
        "skipped": skipped,
        "public_manifest_url": f"https://data.teutonic.ai/{pfx}/manifest.json",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build, verify, or upload a local SN3 eval pool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build", help="Build or resume the pre-tokenized local eval pool")
    p_b.add_argument("--output-dir", type=Path, default=Path("/root/eval_pool"))
    p_b.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p_b.add_argument("--seq-len", type=int, default=DEFAULT_EVAL_POOL_SEQ_LEN)
    p_b.add_argument("--seqs-per-shard", type=int, default=DEFAULT_SEQS_PER_SHARD)
    p_b.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    p_b.add_argument("--pool-id", default=DEFAULT_POOL_ID)
    p_b.add_argument("--manifest-url", default=DATASET_MANIFEST_URL_R2_DEV)
    p_b.add_argument("--shard-pairs-cache", type=Path, default=None)
    p_b.add_argument("--mix-shards", type=int, default=4)
    p_b.add_argument("--min-request-interval", type=float, default=1.5)
    p_b.add_argument("--min-free-gib", type=float, default=1024.0)
    p_b.add_argument("--scorer-log-glob", default="/root/logs/scorer-gpu*.log")
    p_b.add_argument("--max-scorer-429-per-min", type=float, default=2500.0)

    p_v = sub.add_parser("verify", help="Verify manifest, index, and SHA-256 digests of an eval pool")
    p_v.add_argument("--pool-dir", type=Path, default=Path("/root/eval_pool"))
    p_v.add_argument("--allow-building", action="store_true")

    p_u = sub.add_parser("upload", help="Upload a completed eval pool to R2")
    p_u.add_argument("--pool-dir", type=Path, default=Path("/root/eval_pool"))
    p_u.add_argument("--r2-env", type=Path, default=Path("/root/.secrets/r2-teutonic-mech1.env"))
    p_u.add_argument("--prefix", default="eval_pool/v1")
    p_u.add_argument("--bucket", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        build_eval_pool(
            args.output_dir,
            target_tokens=args.target_tokens,
            seq_len=args.seq_len,
            seqs_per_shard=args.seqs_per_shard,
            sample_seed=args.sample_seed,
            pool_id=args.pool_id,
            manifest_url=args.manifest_url,
            shard_pairs_cache=args.shard_pairs_cache,
            mix_shards=args.mix_shards,
            min_request_interval=args.min_request_interval,
            min_free_bytes=int(args.min_free_gib * (1024**3)),
            scorer_log_glob=args.scorer_log_glob or None,
            max_scorer_429_per_min=args.max_scorer_429_per_min,
        )
        return 0

    if args.cmd == "verify":
        reader = EvalPoolReader(
            args.pool_dir,
            allow_building=args.allow_building,
            verify_sha256=True,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "pool_id": reader.pool_id,
                    "status": reader.manifest.get("status"),
                    "total_sequences": reader.total_sequences,
                    "total_tokens": reader.total_sequences * reader.seq_len,
                    "num_shards": len(reader.shards),
                },
                indent=2,
            )
        )
        reader.close()
        return 0

    if args.cmd == "upload":
        res = upload_eval_pool_to_r2(
            args.pool_dir,
            r2_env_path=args.r2_env,
            prefix=args.prefix,
            bucket=args.bucket,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
