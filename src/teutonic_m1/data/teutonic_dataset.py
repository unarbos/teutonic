"""Public teutonic-text R2 dataset sampler and offline fallback (SPEC.md section 7).

Reads the public teutonic-text manifest, fetches `.documents.npy` shard indexes,
performs HTTP Range GETs on `.utf8` shards with SHA256 verification and strict
UTF-8 decoding, tokenizes with the pinned tokenizer, and deterministically samples
disjoint per-miner train slices and fresh per-epoch eval slices.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urljoin

import numpy as np

from teutonic_m1 import config
from teutonic_m1.data import text_r2_auth

DEFAULT_USER_AGENT = "teutonic-m1/0.0.1"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_HTTP_MAX_RETRIES = 8
DEFAULT_HTTP_BACKOFF_BASE = 0.5
DEFAULT_HTTP_BACKOFF_MAX = 20.0


@dataclass(frozen=True)
class ShardPair:
    """Paired `.documents.npy` index and `.utf8` text shard from manifest.json."""

    dataset: str
    category: str
    shard_id: int
    index_path: str
    index_sha256: str
    text_path: str
    text_sha256: str
    document_count: int


@dataclass
class EpochData:
    """Tokenized disjoint miner training slices and eval slice for one epoch."""

    epoch: int
    seed: int
    seq_len: int
    miner_train: dict[int, np.ndarray]  # uid -> int64 array [n_seqs, seq_len]
    eval_tokens: np.ndarray  # int64 array [n_eval_seqs, seq_len]
    source: str = "r2"  # "r2" or "offline"
    doc_ids: dict[str, list[str]] = field(default_factory=dict)

    def eval_token_lists(self) -> list[list[int]]:
        """Return eval sequences as list[list[int]] for contracts.Scorer."""
        return self.eval_tokens.tolist()

    def miner_train_lists(self, uid: int) -> list[list[int]]:
        """Return a miner's training sequences as list[list[int]]."""
        return self.miner_train[uid].tolist()


class SimpleByteTokenizer:
    """Deterministic offline byte-level tokenizer for CPU unit tests.

    Maps UTF-8 bytes to token IDs in ``[0, vocab_size - 1]`` with a dedicated
    ``eos_token_id`` so tiny-vocab models can train and evaluate without
    downloading HuggingFace tokenizer files.
    """

    def __init__(self, vocab_size: int = 260, eos_token_id: int = 256) -> None:
        if vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id % vocab_size)
        self._byte_mod = max(1, self.vocab_size - 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8", errors="strict")
        out: list[int] = []
        for b in raw:
            tok = b % self._byte_mod
            if tok >= self.eos_token_id:
                tok += 1
            if tok >= self.vocab_size:
                tok = 0
            out.append(tok)
        return out


def _derive_seed(*parts: Any) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest()[:8], "little")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _base_url_from_manifest(manifest_url: str) -> str:
    if manifest_url.endswith("/"):
        return manifest_url
    return manifest_url.rsplit("/", 1)[0] + "/"


def load_pinned_tokenizer(
    cache_dir: Optional[str | Path] = None,
    repo: str = config.TOKENIZER_REPO,
    revision: str = config.TOKENIZER_REVISION,
) -> Any:
    """Lazily load and cache the pinned HF tokenizer."""
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
    }
    if cache_dir is not None:
        tok_dir = Path(cache_dir) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = str(tok_dir)
    return AutoTokenizer.from_pretrained(repo, **kwargs)


def parse_manifest_shard_pairs(manifest: dict[str, Any]) -> list[ShardPair]:
    """Extract sorted paired (index, text) shards from a teutonic-text manifest."""
    objects = manifest.get("objects", [])
    text_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    index_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}

    for obj in objects:
        role = obj.get("role")
        if role not in ("text", "index"):
            continue
        key = (
            str(obj.get("dataset", "")),
            str(obj.get("category", "")),
            int(obj.get("shard_id", 0)),
        )
        if role == "text":
            text_by_key[key] = obj
        else:
            index_by_key[key] = obj

    pairs: list[ShardPair] = []
    for key in sorted(index_by_key.keys()):
        if key not in text_by_key:
            continue
        idx_obj = index_by_key[key]
        txt_obj = text_by_key[key]
        doc_count = int(idx_obj.get("document_count", txt_obj.get("document_count", 0)))
        if doc_count <= 0:
            continue
        pairs.append(
            ShardPair(
                dataset=key[0],
                category=key[1],
                shard_id=key[2],
                index_path=str(idx_obj["path"]),
                index_sha256=str(idx_obj.get("sha256", "")),
                text_path=str(txt_obj["path"]),
                text_sha256=str(txt_obj.get("sha256", "")),
                document_count=doc_count,
            )
        )
    return pairs


class TeutonicR2Client:
    """HTTP + local-cache client for public teutonic-text R2 shards."""

    def __init__(
        self,
        cache_dir: str | Path,
        manifest_url: str = config.DATASET_MANIFEST_URL,
        session: Optional[Any] = None,
        timeout: float = 60.0,
        verify_sha256: bool = True,
        max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
        backoff_base: float = DEFAULT_HTTP_BACKOFF_BASE,
        backoff_max: float = DEFAULT_HTTP_BACKOFF_MAX,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        env_manifest = os.environ.get("TEUTONIC_DATASET_MANIFEST_URL", "").strip()
        if env_manifest and manifest_url == config.DATASET_MANIFEST_URL:
            manifest_url = env_manifest
        self.manifest_url = manifest_url
        self.base_url = _base_url_from_manifest(manifest_url)
        self.timeout = float(timeout)
        self.verify_sha256 = bool(verify_sha256)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = float(backoff_base)
        self.backoff_max = float(backoff_max)
        self._sleep_fn = sleep_fn
        self._session = session
        self._shard_pairs: Optional[list[ShardPair]] = None
        self._index_cache: dict[str, np.ndarray] = {}
        self._index_lock = threading.Lock()
        # Per-shard .npy layout (data offset, itemsize, dtype, row count) learned from a
        # small header Range GET, so one index row can be fetched without the whole file.
        self._index_layout: dict[str, tuple[int, int, np.dtype, int]] = {}
        self._index_layout_locks: dict[str, threading.Lock] = {}
        self.partial_index_reads = os.environ.get(
            "TEUTONIC_DATASET_PARTIAL_INDEX", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        self._session_lock = threading.Lock()
        # Optional egress proxy used ONLY for eval-data HTTP fetches (not R2 API/chain).
        # Lets scorers leave a source IP that pub-*.r2.dev is rate-limiting (HTTP 429).
        self.https_proxy = (
            os.environ.get("TEUTONIC_DATASET_HTTPS_PROXY", "").strip() or None
        )
        # On-disk cache of individual .documents.npy index rows from partial reads.
        self._row_cache_dir = self.cache_dir / "index_rows"

    def _get_session(self) -> Any:
        if self._session is None:
            with self._session_lock:
                if self._session is None:
                    import requests
                    from requests.adapters import HTTPAdapter

                    s = requests.Session()
                    adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
                    s.mount("https://", adapter)
                    s.mount("http://", adapter)
                    s.headers.update({"User-Agent": DEFAULT_USER_AGENT})
                    if self.https_proxy:
                        s.proxies.update({"http": self.https_proxy, "https": self.https_proxy})
                    self._session = s
        return self._session

    def _retry_delay(self, attempt: int, retry_after: Optional[str] = None) -> float:
        if retry_after:
            try:
                val = float(retry_after.strip())
                if val >= 0:
                    return min(self.backoff_max, val)
            except (TypeError, ValueError):
                pass
        base = min(self.backoff_max, self.backoff_base * (2 ** attempt))
        jitter = random.uniform(0.0, min(0.25, base * 0.25)) if base > 0 else 0.0
        return min(self.backoff_max, base + jitter)

    def _get_with_retry(
        self,
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        stream: bool = False,
    ) -> Any:
        try:
            import requests

            transient_exc: tuple[type[BaseException], ...] = (
                requests.RequestException,
                ConnectionError,
                TimeoutError,
            )
        except Exception:
            transient_exc = (ConnectionError, TimeoutError)

        auth_resp = text_r2_auth.try_get(url, headers=headers)
        if auth_resp is not None:
            return auth_resp

        sess = self._get_session()
        for attempt in range(self.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {"timeout": self.timeout}
                if headers is not None:
                    kwargs["headers"] = headers
                if stream:
                    kwargs["stream"] = True
                resp = sess.get(url, **kwargs)
            except transient_exc as exc:
                if self.https_proxy and type(exc).__name__ == "ProxyError":
                    # Relay/proxy is down: fall back to direct fetches instead of stalling.
                    print(
                        f"[teutonic_dataset] dataset proxy {self.https_proxy} failed ({exc}); "
                        "falling back to direct fetch",
                        file=sys.stderr,
                    )
                    self.https_proxy = None
                    sess.proxies.clear()
                    continue
                if attempt >= self.max_retries:
                    raise
                delay = self._retry_delay(attempt)
                print(
                    f"[teutonic_dataset] transient error fetching {url} "
                    f"(attempt {attempt + 1}/{self.max_retries + 1}): {exc}; "
                    f"retrying in {delay:.2f}s",
                    file=sys.stderr,
                )
                self._sleep_fn(delay)
                continue

            status = getattr(resp, "status_code", 0)
            if status in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                resp_headers = getattr(resp, "headers", None) or {}
                retry_after = (
                    resp_headers.get("Retry-After")
                    or resp_headers.get("retry-after")
                )
                if hasattr(resp, "close"):
                    try:
                        resp.close()
                    except Exception:
                        pass
                delay = self._retry_delay(attempt, retry_after=retry_after)
                print(
                    f"[teutonic_dataset] HTTP {status} fetching {url} "
                    f"(attempt {attempt + 1}/{self.max_retries + 1}); "
                    f"retrying in {delay:.2f}s",
                    file=sys.stderr,
                )
                self._sleep_fn(delay)
                continue

            resp.raise_for_status()
            return resp
        raise RuntimeError(f"Unreachable retry loop exit for {url}")

    def _manifest_cache_key(self) -> str:
        return _sha256_hex(self.manifest_url.encode("utf-8"))[:16]

    def load_shard_pairs(self) -> list[ShardPair]:
        """Load (and locally cache) paired index/text shards from manifest.json."""
        if self._shard_pairs is not None:
            return self._shard_pairs

        key = self._manifest_cache_key()
        manifest_path = self.cache_dir / f"manifest_{key}.json"
        pairs_cache = self.cache_dir / f"shard_pairs_{key}.pkl"

        if pairs_cache.exists() and manifest_path.exists():
            if pairs_cache.stat().st_mtime >= manifest_path.stat().st_mtime:
                with pairs_cache.open("rb") as f:
                    cached = pickle.load(f)
                self._shard_pairs = cached
                return cached

        if not manifest_path.exists():
            if os.path.exists(self.manifest_url):
                raw = Path(self.manifest_url).read_bytes()
                _atomic_write_bytes(manifest_path, raw)
            else:
                resp = self._get_with_retry(self.manifest_url, stream=True)
                tmp = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                os.replace(tmp, manifest_path)

        with manifest_path.open("rb") as f:
            manifest = json.load(f)

        pairs = parse_manifest_shard_pairs(manifest)
        if not pairs:
            raise ValueError(f"No valid (index, text) shard pairs found in {self.manifest_url}")

        tmp_pkl = pairs_cache.with_suffix(f".pkl.tmp.{os.getpid()}")
        with tmp_pkl.open("wb") as f:
            pickle.dump(pairs, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_pkl, pairs_cache)

        self._shard_pairs = pairs
        return pairs

    def load_index(self, shard: ShardPair) -> np.ndarray:
        """Fetch (or read from cache), verify SHA256, and load `.documents.npy`."""
        with self._index_lock:
            cached = self._index_cache.get(shard.index_path)
        if cached is not None:
            return cached

        local_path = self.cache_dir / "indexes" / shard.index_path
        if local_path.exists():
            raw = local_path.read_bytes()
            if self.verify_sha256 and shard.index_sha256:
                if _sha256_hex(raw) != shard.index_sha256:
                    raw = b""  # force re-download if corrupted
        else:
            raw = b""

        if not raw:
            url = urljoin(self.base_url, shard.index_path)
            resp = self._get_with_retry(url)
            raw = resp.content
            if self.verify_sha256 and shard.index_sha256:
                actual = _sha256_hex(raw)
                if actual != shard.index_sha256:
                    raise ValueError(
                        f"Index SHA256 mismatch for {shard.index_path}: "
                        f"expected {shard.index_sha256}, got {actual}"
                    )
            _atomic_write_bytes(local_path, raw)

        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        with self._index_lock:
            self._index_cache[shard.index_path] = arr
        return arr

    def _range_bytes(self, url: str, start: int, end: int) -> tuple[int, bytes]:
        """Range GET bytes=start-end (inclusive). Returns (status, body)."""
        resp = self._get_with_retry(url, headers={"Range": f"bytes={start}-{end}"})
        return int(resp.status_code), bytes(resp.content)

    def _index_row_partial(self, shard: ShardPair, doc_idx: int) -> np.ndarray:
        """Return index row doc_idx using byte-range reads of the .documents.npy.

        The row bytes are exactly the bytes np.load would expose for that row, so the
        decoded offsets, lengths and hashes (and therefore the sampled tokens) are
        identical to loading the full index. Raises on any unexpected layout so the
        caller can fall back to the full-file path.
        """
        url = urljoin(self.base_url, shard.index_path)
        key = shard.index_path
        with self._index_lock:
            layout = self._index_layout.get(key)
            lock = self._index_layout_locks.setdefault(key, threading.Lock())
        if layout is None:
            with lock:
                with self._index_lock:
                    layout = self._index_layout.get(key)
                if layout is None:
                    status, head = self._range_bytes(url, 0, 1023)
                    if status == 200:
                        full = head  # server ignored Range: this is the whole file
                    elif status == 206:
                        full = b""
                    else:
                        raise ValueError(f"Unexpected HTTP status {status} for index header {key}")
                    bio = io.BytesIO(head)
                    version = np.lib.format.read_magic(bio)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(bio)
                    elif version == (2, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(bio)
                    else:
                        raise ValueError(f"Unsupported .npy version {version} for {key}")
                    data_offset = bio.tell()
                    if fortran or len(shape) != 1 or dtype.hasobject:
                        raise ValueError(f"Unsupported index layout for {key}")
                    if status == 200:
                        arr = np.load(io.BytesIO(full), allow_pickle=False)
                        with self._index_lock:
                            self._index_cache[key] = arr
                        return arr[doc_idx]
                    if data_offset > len(head):
                        raise ValueError(f"Index header longer than prefix for {key}")
                    layout = (int(data_offset), int(dtype.itemsize), dtype, int(shape[0]))
                    with self._index_lock:
                        self._index_layout[key] = layout
        data_offset, itemsize, dtype, nrows = layout
        if not (0 <= doc_idx < nrows):
            raise IndexError(f"doc_idx {doc_idx} out of range for {key} ({nrows} rows)")
        start = data_offset + doc_idx * itemsize
        status, body = self._range_bytes(url, start, start + itemsize - 1)
        if status == 200:
            row_bytes = body[start : start + itemsize]
        elif status == 206:
            row_bytes = body
        else:
            raise ValueError(f"Unexpected HTTP status {status} for index row {key}[{doc_idx}]")
        if len(row_bytes) != itemsize:
            raise ValueError(
                f"Index row length mismatch for {key}[{doc_idx}]: expected {itemsize}, got {len(row_bytes)}"
            )
        return np.frombuffer(row_bytes, dtype=dtype, count=1)[0]

    def _row_cache_path(self, shard: ShardPair, doc_idx: int) -> Path:
        return self._row_cache_dir / (shard.index_path + f".row{int(doc_idx)}.bin")

    def _index_row(self, shard: ShardPair, doc_idx: int) -> np.ndarray:
        """Index row for one document, preferring cached full indexes, else range reads."""
        with self._index_lock:
            cached = self._index_cache.get(shard.index_path)
        if cached is not None:
            return cached[doc_idx]
        local_path = self.cache_dir / "indexes" / shard.index_path
        if self.partial_index_reads and not local_path.exists():
            row_path = self._row_cache_path(shard, doc_idx)
            dtype_path = self._row_cache_dir / (shard.index_path + ".dtype")
            try:
                if row_path.is_file() and dtype_path.is_file():
                    dt = np.dtype(ast.literal_eval(dtype_path.read_text()))
                    raw = row_path.read_bytes()
                    if len(raw) == dt.itemsize:
                        return np.frombuffer(raw, dtype=dt, count=1)[0]
            except Exception:
                pass
            try:
                row = self._index_row_partial(shard, doc_idx)
                try:
                    _atomic_write_bytes(row_path, row.tobytes())
                    if not dtype_path.exists():
                        _atomic_write_bytes(
                            dtype_path, repr(row.dtype.descr).encode("utf-8")
                        )
                except Exception:
                    pass
                return row
            except IndexError:
                raise
            except (ValueError, KeyError, EOFError, TypeError) as exc:
                print(
                    f"[teutonic_dataset] partial index read failed for {shard.index_path}: {exc}; "
                    "falling back to full index download",
                    file=sys.stderr,
                )
        return self.load_index(shard)[doc_idx]

    def fetch_document(self, shard: ShardPair, doc_idx: int) -> tuple[str, str]:
        """Fetch one document via HTTP Range GET, verify SHA256, and strict UTF-8 decode.

        Returns ``(doc_id_hex, decoded_text)``.
        """
        row = self._index_row(shard, doc_idx)
        byte_offset = int(row["byte_offset"])
        byte_length = int(row["byte_length"])

        names = row.dtype.names or ()
        if "doc_id" in names:
            doc_id_val = row["doc_id"]
            doc_id_hex = (
                bytes(doc_id_val).hex()
                if isinstance(doc_id_val, (bytes, bytearray, np.bytes_, np.void))
                else str(doc_id_val)
            )
        else:
            doc_id_hex = f"{shard.dataset}/{shard.category}/{shard.shard_id}:{doc_idx}"

        expected_sha_hex = ""
        if "text_sha256" in names:
            sha_bytes = bytes(row["text_sha256"])
            if any(sha_bytes):
                expected_sha_hex = sha_bytes.hex()

        if byte_length == 0:
            if self.verify_sha256 and expected_sha_hex:
                actual = _sha256_hex(b"")
                if actual != expected_sha_hex:
                    raise ValueError(
                        f"Document SHA256 mismatch for {shard.text_path}[{doc_idx}]: "
                        f"expected {expected_sha_hex}, got {actual}"
                    )
            return doc_id_hex, ""

        doc_cache_path = (
            self.cache_dir
            / "docs"
            / _sha256_hex(shard.text_path.encode("utf-8"))[:16]
            / f"{doc_idx}_{byte_offset}_{byte_length}.utf8"
        )
        raw: Optional[bytes] = None
        if doc_cache_path.exists():
            cached_raw = doc_cache_path.read_bytes()
            if len(cached_raw) == byte_length and (
                not (self.verify_sha256 and expected_sha_hex)
                or _sha256_hex(cached_raw) == expected_sha_hex
            ):
                raw = cached_raw

        if raw is None:
            url = urljoin(self.base_url, shard.text_path)
            range_header = f"bytes={byte_offset}-{byte_offset + byte_length - 1}"
            resp = self._get_with_retry(url, headers={"Range": range_header})
            if resp.status_code == 206:
                raw = resp.content
            elif resp.status_code == 200:
                if len(resp.content) == byte_length:
                    raw = resp.content
                elif len(resp.content) >= byte_offset + byte_length:
                    raw = resp.content[byte_offset : byte_offset + byte_length]
                else:
                    raise ValueError(
                        f"Unexpected 200 body length {len(resp.content)} for range "
                        f"{byte_offset}+{byte_length} on {shard.text_path}"
                    )
            else:
                raise ValueError(
                    f"Unexpected HTTP status {resp.status_code} for Range GET {shard.text_path}"
                )

            if len(raw) != byte_length:
                raise ValueError(
                    f"Range GET length mismatch for {shard.text_path}[{doc_idx}]: "
                    f"expected {byte_length}, got {len(raw)}"
                )

            if self.verify_sha256 and expected_sha_hex:
                actual = _sha256_hex(raw)
                if actual != expected_sha_hex:
                    raise ValueError(
                        f"Document SHA256 mismatch for {shard.text_path}[{doc_idx}]: "
                        f"expected {expected_sha_hex}, got {actual}"
                    )

            _atomic_write_bytes(doc_cache_path, raw)

        text = raw.decode("utf-8", errors="strict")
        return doc_id_hex, text


def build_offline_fixture_documents(n_docs: int = 512) -> list[str]:
    """Generate deterministic, distinct synthetic corpus documents for offline tests."""
    templates = [
        (
            "Document {i}: In linear algebra, a rank-{r} matrix update B @ A adds a "
            "low-rank perturbation to weight matrix W of dimension {d}x{d}. "
            "When scaled by alpha/r = {a}/{r}, the spectral norm remains bounded."
        ),
        (
            "def compute_metric_{i}(xs: list[float]) -> float:\n"
            "    total = 0.0\n"
            "    for idx, val in enumerate(xs):\n"
            "        total += (val + {r}) / (idx + 1)\n"
            "    return total / max(1, len(xs))\n"
        ),
        (
            "Problem {i}: Evaluate the sum S = sum_{{k=1}}^{{{n}}} (k^2 + {r}*k). "
            "Using the closed-form identities for consecutive integers, "
            "S = {n}*({n}+1)*(2*{n}+1)/6 + {r}*{n}*({n}+1)/2."
        ),
        (
            "Note {i}: Teutonic Mechanism 1 evaluates encrypted LoRA adapters after "
            "quorum commitment. Each epoch draws fresh public evaluation slices "
            "disjoint from miner training slices to measure generalization."
        ),
    ]
    docs: list[str] = []
    for i in range(n_docs):
        tmpl = templates[i % len(templates)]
        body = tmpl.format(i=i, r=(i % 16) + 1, d=64 * ((i % 8) + 1), a=(i % 32) + 2, n=(i % 50) + 5)
        # Repeat a few variations so each document has plenty of tokens for chunking
        docs.append(f"{body}\nSection {i}-A: {body}\nSection {i}-B: {body}\n")
    return docs


def pack_whole_documents(
    docs: Any,
    n_seqs: int,
    seq_len: int,
) -> tuple[list[list[int]], list[list[str]]]:
    """Greedily pack whole tokenized documents into eval sequences (whole-document packing).

    ``docs`` is an iterable of ``(doc_id, tokens)`` in deterministic sampling order; each
    document already ends with the EOS separator (see ``EpochSampler._encode_doc``).

    Rules (deterministic, no padding):
    * A document of at most ``seq_len`` tokens is appended to the current row if it fits in
      the remaining space; otherwise the current row is closed and the document starts a new
      row. Documents are never split unless they are longer than ``seq_len``.
    * A document longer than ``seq_len`` closes the current row (if non-empty) and is split
      into consecutive ``seq_len`` chunks; its final remainder (if shorter than ``seq_len``)
      starts a new row that later documents may fill.
    * Rows are never padded: unused space at the end of a row is simply left out, so every
      token in a returned row is a real document token scored by the eval server.
    * Packing stops as soon as ``n_seqs`` rows are closed, or when ``docs`` is exhausted (the
      final partially filled row is then kept).

    Returns ``(rows, row_doc_ids)`` where ``row_doc_ids[i]`` lists the ids of the documents
    (or document chunks) contained in ``rows[i]``, in order.
    """
    if n_seqs <= 0 or seq_len <= 0:
        raise ValueError("n_seqs and seq_len must be > 0")
    rows: list[list[int]] = []
    row_ids: list[list[str]] = []
    cur: list[int] = []
    cur_ids: list[str] = []

    def close_cur() -> None:
        nonlocal cur, cur_ids
        if cur:
            rows.append(cur)
            row_ids.append(cur_ids)
            cur, cur_ids = [], []

    for doc_id, toks in docs:
        if len(rows) >= n_seqs:
            break
        toks = list(toks)
        if not toks:
            continue
        if len(toks) > seq_len:
            close_cur()
            for start in range(0, len(toks), seq_len):
                if len(rows) >= n_seqs:
                    break
                chunk = toks[start : start + seq_len]
                if len(chunk) == seq_len:
                    rows.append(chunk)
                    row_ids.append([str(doc_id)])
                else:
                    cur = chunk
                    cur_ids = [str(doc_id)]
            continue
        if cur and len(cur) + len(toks) > seq_len:
            close_cur()
            if len(rows) >= n_seqs:
                break
        cur.extend(toks)
        if str(doc_id) not in cur_ids:
            cur_ids.append(str(doc_id))
        if len(cur) == seq_len:
            close_cur()
    if len(rows) < n_seqs:
        close_cur()
    return rows[:n_seqs], row_ids[:n_seqs]


class EpochSampler:
    """Deterministic epoch sampler over public teutonic-text R2 or offline fixtures."""

    def __init__(
        self,
        seed: int = 0,
        cache_dir: str | Path = ".teutonic_cache",
        *,
        manifest_url: str = config.DATASET_MANIFEST_URL,
        offline: bool = False,
        offline_texts: Optional[Sequence[str]] = None,
        tokenizer: Optional[Any] = None,
        eos_token_id: Optional[int] = None,
        session: Optional[Any] = None,
        verify_sha256: bool = True,
        cache_epochs: bool = True,
    ) -> None:
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_url = manifest_url
        self.offline = bool(offline or offline_texts is not None)
        self._offline_texts: Optional[list[str]] = (
            list(offline_texts) if offline_texts is not None else None
        )
        self._tokenizer = tokenizer
        self._eos_token_id = eos_token_id
        self.cache_epochs = bool(cache_epochs)
        self._client: Optional[TeutonicR2Client] = None
        if not self.offline:
            self._client = TeutonicR2Client(
                cache_dir=self.cache_dir,
                manifest_url=manifest_url,
                session=session,
                verify_sha256=verify_sha256,
            )

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            if self.offline:
                self._tokenizer = SimpleByteTokenizer()
            else:
                self._tokenizer = load_pinned_tokenizer(cache_dir=self.cache_dir)
        return self._tokenizer

    def _get_eos_token_id(self) -> int:
        if self._eos_token_id is not None:
            return int(self._eos_token_id)
        tok = self._get_tokenizer()
        eos = getattr(tok, "eos_token_id", None)
        if eos is not None:
            return int(eos)
        return int(config.EOS_TOKEN_ID)

    def _encode_doc(self, text: str) -> list[int]:
        tok = self._get_tokenizer()
        if callable(tok) and not hasattr(tok, "encode"):
            ids = list(tok(text))
        else:
            ids = list(tok.encode(text, add_special_tokens=False))
        ids.append(self._get_eos_token_id())
        return ids

    def _epoch_cache_path(
        self,
        epoch: int,
        n_miners: int,
        train_tokens_per_miner: int,
        eval_tokens: int,
        seq_len: int,
    ) -> Path:
        mode_tag = "offline" if self.offline else _sha256_hex(self.manifest_url.encode("utf-8"))[:12]
        name = (
            f"epoch_{epoch}_seed_{self.seed}_m{n_miners}_"
            f"tr{train_tokens_per_miner}_ev{eval_tokens}_sl{seq_len}_{mode_tag}.npz"
        )
        return self.cache_dir / "epochs" / name

    def _draw_slice_r2(
        self,
        rng: np.random.Generator,
        shards: list[ShardPair],
        used_docs: set[tuple[int, int]],
        target_tokens: int,
        seq_len: int,
        pack_whole_docs: bool = False,
    ) -> tuple[Any, list[str]]:
        assert self._client is not None
        n_seqs = max(1, target_tokens // seq_len)
        if pack_whole_docs:
            return self._draw_packed_slice_r2(rng, shards, used_docs, n_seqs, seq_len)
        needed = n_seqs * seq_len
        buf: list[int] = []
        picked_ids: list[str] = []

        max_attempts = max(1000, needed // 4 + 200)
        attempts = 0
        while len(buf) < needed and attempts < max_attempts:
            attempts += 1
            shard_idx = int(rng.integers(0, len(shards)))
            shard = shards[shard_idx]
            doc_idx = int(rng.integers(0, shard.document_count))
            key = (shard_idx, doc_idx)
            if key in used_docs:
                continue
            used_docs.add(key)
            doc_id_hex, text = self._client.fetch_document(shard, doc_idx)
            toks = self._encode_doc(text)
            if toks:
                buf.extend(toks)
                picked_ids.append(doc_id_hex)

        if len(buf) < needed:
            raise RuntimeError(
                f"Exhausted sampling attempts ({max_attempts}) with only {len(buf)}/{needed} tokens"
            )

        arr = np.asarray(buf[:needed], dtype=np.int64).reshape(n_seqs, seq_len)
        return arr, picked_ids

    def _draw_packed_slice_r2(
        self,
        rng: np.random.Generator,
        shards: list[ShardPair],
        used_docs: set[tuple[int, int]],
        n_seqs: int,
        seq_len: int,
        *,
        fetch_workers: int = 32,
        prefetch_batch: int = 64,
    ) -> tuple[list[list[int]], list[str]]:
        """Draw eval documents exactly like ``_draw_slice_r2`` but pack them whole.

        Same shard/document RNG draws and the same shared ``used_docs`` set (no overlap
        across rounds). Documents are prefetched in deterministic batches over a thread
        pool and yielded in exact RNG order; ``used_docs`` is only updated for documents
        actually consumed before whole-document packing closes ``n_seqs`` rows. Returns
        variable-length rows (each <= ``seq_len``, never padded) and, per row, the
        comma-joined ids of the documents packed into that row.
        """
        assert self._client is not None
        target = n_seqs * seq_len
        max_attempts = max(1000, target // 4 + 200)
        attempts = 0
        effective_workers = max(1, int(fetch_workers))
        batch_size = max(1, min(int(prefetch_batch), max(8, n_seqs * 2)))

        def doc_stream():
            nonlocal attempts
            if effective_workers <= 1:
                while attempts < max_attempts:
                    attempts += 1
                    shard_idx = int(rng.integers(0, len(shards)))
                    shard = shards[shard_idx]
                    doc_idx = int(rng.integers(0, shard.document_count))
                    key = (shard_idx, doc_idx)
                    if key in used_docs:
                        continue
                    used_docs.add(key)
                    doc_id_hex, text = self._client.fetch_document(shard, doc_idx)
                    toks = self._encode_doc(text)
                    if toks:
                        yield doc_id_hex, toks
                return

            planned_seen = set(used_docs)
            with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="r2-doc") as ex:
                while attempts < max_attempts:
                    batch: list[tuple[int, int]] = []
                    while len(batch) < batch_size and attempts < max_attempts:
                        attempts += 1
                        shard_idx = int(rng.integers(0, len(shards)))
                        shard = shards[shard_idx]
                        doc_idx = int(rng.integers(0, shard.document_count))
                        key = (shard_idx, doc_idx)
                        if key in planned_seen:
                            continue
                        planned_seen.add(key)
                        batch.append(key)
                    if not batch:
                        continue
                    fetched = list(
                        ex.map(
                            lambda k: self._client.fetch_document(shards[k[0]], k[1]),
                            batch,
                        )
                    )
                    for key, (doc_id_hex, text) in zip(batch, fetched):
                        used_docs.add(key)
                        toks = self._encode_doc(text)
                        if toks:
                            yield doc_id_hex, toks

        rows, row_ids = pack_whole_documents(doc_stream(), n_seqs, seq_len)
        if len(rows) < n_seqs:
            raise RuntimeError(
                f"Exhausted sampling attempts ({max_attempts}) with only {len(rows)}/{n_seqs} packed eval sequences"
            )
        return rows, [",".join(ids) for ids in row_ids]

    def _draw_slice_offline(
        self,
        rng: np.random.Generator,
        docs: list[str],
        perm: np.ndarray,
        cursor: list[int],
        target_tokens: int,
        seq_len: int,
    ) -> tuple[np.ndarray, list[str]]:
        n_seqs = max(1, target_tokens // seq_len)
        needed = n_seqs * seq_len
        buf: list[int] = []
        picked_ids: list[str] = []

        while len(buf) < needed:
            if cursor[0] >= len(perm):
                raise RuntimeError(
                    f"Offline corpus exhausted ({len(docs)} docs) before collecting {needed} "
                    f"disjoint tokens; provide more offline_texts or smaller token counts."
                )
            doc_idx = int(perm[cursor[0]])
            cursor[0] += 1
            toks = self._encode_doc(docs[doc_idx])
            if toks:
                buf.extend(toks)
                picked_ids.append(f"offline:{doc_idx}")

        arr = np.asarray(buf[:needed], dtype=np.int64).reshape(n_seqs, seq_len)
        return arr, picked_ids

    def sample_epoch(
        self,
        epoch: int,
        n_miners: int,
        train_tokens_per_miner: int,
        eval_tokens: int,
        seq_len: int,
    ) -> EpochData:
        """Deterministically sample disjoint miner train slices and an eval slice."""
        if n_miners < 0:
            raise ValueError("n_miners must be >= 0")
        if seq_len <= 0:
            raise ValueError("seq_len must be > 0")
        if eval_tokens <= 0:
            raise ValueError("eval_tokens must be > 0")
        if train_tokens_per_miner <= 0 and not (train_tokens_per_miner == 0 and n_miners == 0):
            raise ValueError("train_tokens_per_miner must be > 0 (0 is allowed only for eval-only sampling with n_miners=0)")

        cache_path = self._epoch_cache_path(
            epoch, n_miners, train_tokens_per_miner, eval_tokens, seq_len
        )
        if self.cache_epochs and cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as z:
                miner_train = {uid: z[f"miner_{uid}"] for uid in range(n_miners)}
                eval_arr = z["eval_tokens"]
                meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
                return EpochData(
                    epoch=epoch,
                    seed=self.seed,
                    seq_len=seq_len,
                    miner_train=miner_train,
                    eval_tokens=eval_arr,
                    source=meta["source"],
                    doc_ids=meta["doc_ids"],
                )

        rng = np.random.default_rng(_derive_seed(self.seed, epoch))
        miner_train: dict[int, np.ndarray] = {}
        doc_ids: dict[str, list[str]] = {}

        if self.offline:
            docs = (
                self._offline_texts
                if self._offline_texts is not None
                else build_offline_fixture_documents(n_docs=max(512, (n_miners + 2) * 32))
            )
            perm = rng.permutation(len(docs))
            cursor = [0]
            eval_arr, eval_ids = self._draw_slice_offline(
                rng, docs, perm, cursor, eval_tokens, seq_len
            )
            doc_ids["eval"] = eval_ids
            for uid in range(n_miners):
                arr, ids = self._draw_slice_offline(
                    rng, docs, perm, cursor, train_tokens_per_miner, seq_len
                )
                miner_train[uid] = arr
                doc_ids[f"miner_{uid}"] = ids
            source = "offline"
        else:
            assert self._client is not None
            shards = self._client.load_shard_pairs()
            used_docs: set[tuple[int, int]] = set()
            eval_arr, eval_ids = self._draw_slice_r2(
                rng, shards, used_docs, eval_tokens, seq_len
            )
            doc_ids["eval"] = eval_ids
            for uid in range(n_miners):
                arr, ids = self._draw_slice_r2(
                    rng, shards, used_docs, train_tokens_per_miner, seq_len
                )
                miner_train[uid] = arr
                doc_ids[f"miner_{uid}"] = ids
            source = "r2"

        result = EpochData(
            epoch=epoch,
            seed=self.seed,
            seq_len=seq_len,
            miner_train=miner_train,
            eval_tokens=eval_arr,
            source=source,
            doc_ids=doc_ids,
        )

        if self.cache_epochs:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            meta_bytes = json.dumps({"source": source, "doc_ids": doc_ids}).encode("utf-8")
            save_dict: dict[str, Any] = {
                "eval_tokens": eval_arr,
                "meta_json": np.frombuffer(meta_bytes, dtype=np.uint8),
            }
            for uid, arr in miner_train.items():
                save_dict[f"miner_{uid}"] = arr
            tmp_npz = cache_path.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez(tmp_npz, **save_dict)
            os.replace(tmp_npz, cache_path)

        return result

    def sample_eval_round(
        self,
        *,
        epoch: int,
        round_index: int,
        eval_tokens: int,
        seq_len: int,
        used_docs: Optional[set] = None,
    ) -> tuple[list[list[int]], list[str]]:
        """Sample a deterministic, non-overlapping eval slice for continuous eval round r.

        Pass a shared used_docs set across rounds 0, 1, 2, ... to guarantee zero document
        overlap across rounds within an epoch.
        """
        if round_index < 0:
            raise ValueError(f"round_index must be >= 0, got {round_index}")
        if seq_len <= 0 or eval_tokens <= 0:
            raise ValueError("seq_len and eval_tokens must be > 0")

        rng = np.random.default_rng(_derive_seed(self.seed, int(epoch), "eval_round", int(round_index)))
        seen: set = used_docs if used_docs is not None else set()

        if self.offline:
            docs = (
                self._offline_texts
                if self._offline_texts is not None
                else build_offline_fixture_documents(n_docs=max(512, (round_index + 4) * 64))
            )
            n_seqs = max(1, eval_tokens // seq_len)
            perm = rng.permutation(len(docs))

            def offline_stream():
                for raw_idx in perm:
                    doc_idx = int(raw_idx)
                    if doc_idx in seen:
                        continue
                    seen.add(doc_idx)
                    toks = self._encode_doc(docs[doc_idx])
                    if toks:
                        yield f"offline:{doc_idx}", toks

            rows, row_ids = pack_whole_documents(offline_stream(), n_seqs, seq_len)
            if len(rows) < n_seqs:
                raise RuntimeError(
                    f"Offline corpus exhausted for round {round_index} ({len(rows)}/{n_seqs} packed sequences)"
                )
            return [[int(x) for x in row] for row in rows], [",".join(ids) for ids in row_ids]

        assert self._client is not None
        shards = self._client.load_shard_pairs()
        arr, picked_ids = self._draw_slice_r2(
            rng, shards, seen, eval_tokens, seq_len, pack_whole_docs=True
        )
        return [[int(x) for x in row] for row in arr], picked_ids
