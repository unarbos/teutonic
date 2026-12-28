"""TEU2 — byte-budget sparse update binary wire format.

Container (RFC 8878 single zstd frame):
  Exactly ONE zstd frame (no leading/trailing bytes, no concatenated frames,
  no skippable frames, no dictionary id, Window_Size <= 128 MiB) whose
  decompressed payload is:
    [64-byte TEU2 header][section 0][section 1]...[section S-1]

Header (64 bytes, LE, "<4sHHIIQ32sQ"):
  magic (4B b"TEU2"), version (u16=2), flags (u16=0), num_tensors (u32),
  num_sections (u32), total_entries (u64), model_schema_sha256 (32B),
  base_head_seq (u64).

Section (strictly increasing tensor_id):
  tensor_id (u32),
  dtype (u8: 0=int8, 1=fp16, 2=bf16, 3=int8-block),
  index_mode (u8: 0=dense, 1=sparse u16 gaps, 2=sparse u32 gaps),
  reserved (u16=0),
  n_entries (u64),
  [scale_block (u32) if dtype==3],
  [scales (fp32 LE, finite, sign bit 0): 1 if dtype==0, ceil(n_entries/scale_block) if dtype==3, else 0],
  [indices (sparse only): n_entries fixed-width LE unsigned gaps (u16 or u32)],
  values (n_entries * (1B int8 or 2B fp16/bf16)).

Decode arithmetic:
  IEEE-754 binary32, round-to-nearest-even, subnormals preserved (no FTZ/DAZ).
  Every listed entry is applied (W[idx] = float32(W[idx] + v)), including v == +0.0 or -0.0.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import mmap
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union

import numpy as np
import torch
import zstandard as zstd

from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.config import (
    DEFAULT_MAX_TOTAL_ENTRIES,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_SPARSE_CHUNK_SIZE,
    DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    DEFAULT_SPARSE_MIN_TENSOR_COVERAGE,
    DEFAULT_TEU2_DTYPE,
    DEFAULT_TEU2_INT4_SCALE_BLOCK,
    DEFAULT_TEU2_SCALE_BLOCK,
    DEFAULT_ZSTD_LEVEL,
    TEU2_DTYPE_BF16,
    TEU2_DTYPE_FP16,
    TEU2_DTYPE_INT4_BLOCK,
    TEU2_DTYPE_INT8,
    TEU2_DTYPE_INT8_BLOCK,
    TEU2_HEADER_SIZE,
    TEU2_INDEX_CHUNK_BITMAP,
    TEU2_INDEX_DENSE,
    TEU2_INDEX_SPARSE_U16,
    TEU2_INDEX_SPARSE_U32,
    TEU2_MAGIC,
    TEU2_MAX_WINDOW_BYTES,
    TEU2_VERSION,
    ZSTD_MAGIC,
    default_max_decompressed_bytes,
)

TEU2_HEADER_STRUCT = struct.Struct("<4sHHIIQ32sQ")
assert TEU2_HEADER_STRUCT.size == TEU2_HEADER_SIZE

TEU2_SECTION_PREFIX_STRUCT = struct.Struct("<IBBHQ")
assert TEU2_SECTION_PREFIX_STRUCT.size == 16

_SECTION_CHUNK_ELEMS = 8_388_608
_DIRECT_TOPK_MAX_NNZ = 20_000_000

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def max_k_for_chunk_len(
    chunk_len: int,
    *,
    max_k: int = DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    chunk_size: int = DEFAULT_SPARSE_CHUNK_SIZE,
) -> int:
    """Maximum allowed active entries in a chunk of length chunk_len (~10% cap)."""
    L = int(chunk_len)
    if L <= 0:
        return 0
    if L >= int(chunk_size):
        return min(int(max_k), L)
    return min(int(max_k), max(1, math.ceil(0.10 * L)))


def _chunk_bitmap_popcounts(
    bitmap: np.ndarray,
    numel: int,
    chunk_size: int,
) -> np.ndarray:
    """Compute per-chunk popcount array for a packed little-endian 1-bit bitmap."""
    n_chunks = (numel + chunk_size - 1) // chunk_size
    if n_chunks == 0:
        return np.empty(0, dtype=np.int32)
    if (chunk_size & 7) == 0:
        bpc = chunk_size // 8
        full_chunks = numel // chunk_size
        rem = numel - full_chunks * chunk_size
        out = np.empty(n_chunks, dtype=np.int32)
        if full_chunks > 0:
            mat = bitmap[: full_chunks * bpc].reshape(full_chunks, bpc)
            if hasattr(np, "bitwise_count"):
                # Same integer popcount as the LUT, without materializing a LUT gather.
                out[:full_chunks] = np.bitwise_count(mat).sum(axis=1, dtype=np.int32)
            else:
                out[:full_chunks] = _POPCOUNT_LUT[mat].sum(axis=1, dtype=np.int32)
        if rem > 0:
            tail = bitmap[full_chunks * bpc :]
            if hasattr(np, "bitwise_count"):
                out[-1] = int(np.bitwise_count(tail).sum(dtype=np.int64))
            else:
                out[-1] = int(_POPCOUNT_LUT[tail].sum(dtype=np.int64))
        return out
    bits = np.unpackbits(bitmap, bitorder="little")[:numel]
    out = np.empty(n_chunks, dtype=np.int32)
    full_chunks = numel // chunk_size
    if full_chunks > 0:
        out[:full_chunks] = bits[: full_chunks * chunk_size].reshape(full_chunks, chunk_size).sum(
            axis=1, dtype=np.int32
        )
    if full_chunks < n_chunks:
        out[-1] = int(bits[full_chunks * chunk_size :].sum(dtype=np.int64))
    return out


def _decode_int4_nibbles(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    values_offset: int,
    start: int,
    count: int,
) -> np.ndarray:
    """Unpack count offset-binary int4 nibbles starting at entry start -> int8 in [-8, 7]."""
    if count <= 0:
        return np.empty(0, dtype=np.int8)
    byte_start = start // 2
    byte_end = (start + count + 1) // 2
    packed = np.frombuffer(
        raw, dtype=np.uint8, count=byte_end - byte_start, offset=values_offset + byte_start
    )
    unpacked = np.empty(packed.size * 2, dtype=np.int8)
    unpacked[0::2] = (packed & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    unpacked[1::2] = (packed >> np.uint8(4)).astype(np.int8) - np.int8(8)
    q_start = start - byte_start * 2
    return unpacked[q_start : q_start + count]


class TEUValidationError(ValueError):
    """Raised when a .teu (TEU1 or TEU2) update file fails structural or content validation."""


@dataclass(frozen=True)
class TEU2Header:
    """Parsed 64-byte TEU2 binary header."""

    magic: bytes
    version: int
    flags: int
    num_tensors: int
    num_sections: int
    total_entries: int
    model_schema_sha256: bytes
    base_head_seq: int


@dataclass(frozen=True)
class _TEU2SectionSlice:
    """Validated byte offsets of a single section inside the decompressed TEU2 buffer."""

    tensor_id: int
    dtype: int
    index_mode: int
    n_entries: int
    scale_block: int
    scales_offset: int
    n_scales: int
    indices_offset: int
    values_offset: int


def _model_specs_and_sha(model_config: Any) -> tuple[list[tuple[str, tuple[int, ...], int]], bytes]:
    raw_specs = [
        (name, tuple(int(d) for d in shape), math.prod(int(d) for d in shape))
        for name, shape, _ in _iter_parameter_specs(model_config)
    ]
    schema_json = json.dumps(
        [[name, list(shape)] for name, shape, _ in raw_specs],
        separators=(",", ":"),
    ).encode("utf-8")
    return raw_specs, hashlib.sha256(schema_json).digest()


def _hex_to_float32(hex_str: str) -> np.float32:
    raw = bytes.fromhex(hex_str)
    if len(raw) != 4:
        raise ValueError(f"Expected 4 bytes (8 hex chars) for float32, got {len(raw)} bytes")
    return np.float32(struct.unpack(">f", raw)[0])


# ---------------------------------------------------------------------------
# Header pack / parse
# ---------------------------------------------------------------------------

def pack_teu2_header(
    *,
    num_tensors: int,
    num_sections: int,
    total_entries: int,
    model_schema_sha256: bytes,
    base_head_seq: int = 0,
    flags: int = 0,
) -> bytes:
    """Pack a 64-byte TEU2 header."""
    return TEU2_HEADER_STRUCT.pack(
        TEU2_MAGIC,
        TEU2_VERSION,
        int(flags),
        int(num_tensors),
        int(num_sections),
        int(total_entries),
        bytes(model_schema_sha256),
        int(base_head_seq),
    )


def parse_teu2_header(raw_header: bytes) -> TEU2Header:
    """Parse a 64-byte TEU2 header."""
    if len(raw_header) != TEU2_HEADER_SIZE:
        raise TEUValidationError(
            f"TEU2 header must be {TEU2_HEADER_SIZE} bytes, got {len(raw_header)}"
        )
    (
        magic,
        version,
        flags,
        num_tensors,
        num_sections,
        total_entries,
        schema_sha,
        base_head_seq,
    ) = TEU2_HEADER_STRUCT.unpack(raw_header)
    return TEU2Header(
        magic=magic,
        version=version,
        flags=flags,
        num_tensors=num_tensors,
        num_sections=num_sections,
        total_entries=total_entries,
        model_schema_sha256=schema_sha,
        base_head_seq=base_head_seq,
    )


# ---------------------------------------------------------------------------
# Hardened single-frame zstd streaming decompression (bounded disk-backed mmap)
# ---------------------------------------------------------------------------

def _resolve_decompressed_limit(
    max_update_bytes: int, max_decompressed_bytes: Optional[int]
) -> int:
    if max_decompressed_bytes is not None:
        return int(max_decompressed_bytes)
    return default_max_decompressed_bytes(int(max_update_bytes))


def _validate_zstd_frame_header(head: bytes, decomp_limit: int) -> None:
    if len(head) < 4 or not head.startswith(ZSTD_MAGIC):
        raise TEUValidationError(f"Invalid zstd magic: {head[:4]!r}")
    try:
        fp = zstd.get_frame_parameters(head)
    except zstd.ZstdError as exc:
        raise TEUValidationError(f"Invalid zstd frame header: {exc}") from exc

    if fp.dict_id != 0:
        raise TEUValidationError(
            f"Zstd frame references dictionary (dict_id={fp.dict_id}); dictionaries are forbidden"
        )
    if fp.window_size > TEU2_MAX_WINDOW_BYTES:
        raise TEUValidationError(
            f"Zstd frame window_size {fp.window_size} exceeds maximum {TEU2_MAX_WINDOW_BYTES}"
        )
    if fp.content_size != zstd.CONTENTSIZE_UNKNOWN and fp.content_size > decomp_limit:
        raise TEUValidationError(
            f"Zstd frame declared content size {fp.content_size} exceeds "
            f"max_decompressed_bytes {decomp_limit}"
        )


def _decompress_into_stream(
    file_path: Path,
    sink: Any,
    *,
    max_update_bytes: int,
    max_decompressed_bytes: Optional[int],
) -> int:
    """Incrementally decompress a single zstd frame into `sink`, enforcing all Section 1 rules."""
    if not file_path.is_file():
        raise TEUValidationError(f"TEU2 file does not exist: {file_path}")

    actual_size = file_path.stat().st_size
    if actual_size > int(max_update_bytes):
        raise TEUValidationError(
            f"Compressed file size {actual_size} exceeds max_update_bytes {int(max_update_bytes)}"
        )
    if actual_size < 4:
        raise TEUValidationError(f"TEU2 file too small ({actual_size} bytes)")

    decomp_limit = _resolve_decompressed_limit(max_update_bytes, max_decompressed_bytes)

    with open(file_path, "rb") as f:
        head = f.read(min(18, actual_size))
        _validate_zstd_frame_header(head, decomp_limit)

        f.seek(0)
        dctx = zstd.ZstdDecompressor(max_window_size=TEU2_MAX_WINDOW_BYTES)
        dobj = dctx.decompressobj()

        # Worst-case zstd RLE block is 4B -> 128 KiB (32768x).
        # Keeping input chunks <= 1024B caps single-step expansion while running ~700 MB/s.
        in_chunk = max(16, min(1024, max(1, decomp_limit // 32768)))
        total_out = 0

        while True:
            chunk = f.read(in_chunk)
            if not chunk:
                break
            if dobj.eof:
                raise TEUValidationError(
                    "Trailing data or concatenated/skippable frames after TEU2 zstd frame"
                )
            try:
                piece = dobj.decompress(chunk)
            except zstd.ZstdError as exc:
                raise TEUValidationError(f"Corrupt zstd frame: {exc}") from exc

            if total_out + len(piece) > decomp_limit:
                raise TEUValidationError(
                    f"Decompressed size exceeds max_decompressed_bytes ({decomp_limit})"
                )
            if piece:
                sink.write(piece)
                total_out += len(piece)
            if dobj.eof and dobj.unused_data:
                raise TEUValidationError(
                    "Trailing data or concatenated/skippable frames after TEU2 zstd frame"
                )

        if not dobj.eof:
            raise TEUValidationError("Truncated zstd frame")
        if dobj.unused_data:
            raise TEUValidationError(
                "Trailing data or concatenated/skippable frames after TEU2 zstd frame"
            )

    return total_out


# Optional shared decompressed-payload cache (tmpfs). Enabled only when
# TEUTONIC_TEU2_DECOMP_CACHE names a directory. The cached bytes are exactly the
# output of _decompress_into_stream for that file identity (path, inode, size, mtime),
# so readers see identical payloads; an flock makes concurrent workers decompress once.
_DECOMP_CACHE_MAX_BYTES = 96 * 1024**3


def _decomp_cache_path(file_path: Path) -> Optional[Path]:
    root = os.environ.get("TEUTONIC_TEU2_DECOMP_CACHE", "").strip()
    if not root:
        return None
    try:
        st = file_path.stat()
    except OSError:
        return None
    key = hashlib.sha256(
        f"{file_path.resolve()}|{st.st_dev}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}".encode()
    ).hexdigest()[:32]
    return Path(root) / f"{key}.teu2raw"


def prune_decompressed_teu2_cache(keep_paths: Optional[list] = None) -> None:
    """Drop cached decompressed payloads (all, or those not belonging to keep_paths)."""
    root = os.environ.get("TEUTONIC_TEU2_DECOMP_CACHE", "").strip()
    if not root or not Path(root).is_dir():
        return
    keep: Optional[set] = None
    if keep_paths is not None:
        keep = set()
        for kp in keep_paths:
            cp = _decomp_cache_path(Path(kp))
            if cp is not None:
                keep.add(cp.name)
    for f in Path(root).glob("*.teu2raw"):
        if keep is None or f.name not in keep:
            try:
                f.unlink()
            except OSError:
                pass
    if keep is None:
        # Epoch end: workers are idle, so stale lock and partial temp files can go too.
        for pattern in ("*.lock", "*.tmp*"):
            for f in Path(root).glob(pattern):
                try:
                    f.unlink()
                except OSError:
                    pass


def _prune_decomp_cache_by_size(root: Path) -> None:
    files = []
    total = 0
    for f in root.glob("*.teu2raw"):
        try:
            st = f.stat()
        except OSError:
            continue
        files.append((st.st_mtime, st.st_size, f))
        total += st.st_size
    files.sort()
    while files and total > _DECOMP_CACHE_MAX_BYTES:
        _, sz, f = files.pop(0)
        try:
            f.unlink()
            total -= sz
        except OSError:
            pass


@contextlib.contextmanager
def _open_cached_decompressed(
    file_path: Path,
    cached: Path,
    max_update_bytes: int,
    max_decompressed_bytes: Optional[int],
) -> Iterator[Union[mmap.mmap, bytes]]:
    import fcntl

    root = cached.parent
    root.mkdir(parents=True, exist_ok=True)
    lock_path = cached.with_suffix(".lock")
    with open(lock_path, "a+") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            if not cached.is_file():
                tmp = cached.with_suffix(f".tmp{os.getpid()}")
                try:
                    with open(tmp, "wb") as out:
                        _decompress_into_stream(
                            file_path,
                            out,
                            max_update_bytes=max_update_bytes,
                            max_decompressed_bytes=max_decompressed_bytes,
                        )
                    os.replace(tmp, cached)
                except BaseException:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
                _prune_decomp_cache_by_size(root)
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
    if cached.stat().st_size == 0:
        yield b""
        return
    with open(cached, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            yield mm
        finally:
            try:
                mm.close()
            except BufferError:
                pass


@contextlib.contextmanager
def _open_decompressed_teu2(
    path: Union[str, Path],
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
) -> Iterator[Union[mmap.mmap, bytes]]:
    """Decompress a TEU2 file into an unlinked temp file and yield a read-only mmap view.

    Keeps peak RAM O(chunk) in parallel prefetch workers rather than holding full
    decompressed payloads in heap memory (Section 2b).
    """
    file_path = Path(path)
    cached = _decomp_cache_path(file_path)
    if cached is not None:
        with _open_cached_decompressed(file_path, cached, max_update_bytes, max_decompressed_bytes) as raw:
            yield raw
        return
    with tempfile.TemporaryFile() as tmp:
        total_out = _decompress_into_stream(
            file_path,
            tmp,
            max_update_bytes=max_update_bytes,
            max_decompressed_bytes=max_decompressed_bytes,
        )
        if total_out == 0:
            yield b""
            return
        tmp.flush()
        mm = mmap.mmap(tmp.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            yield mm
        finally:
            try:
                mm.close()
            except BufferError:
                pass


def decompress_teu2_file(
    path: Union[str, Path],
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
) -> bytearray:
    """Decompress a TEU2 file into a bytearray (for small-scale callers and tests)."""
    buf = io.BytesIO()
    _decompress_into_stream(
        Path(path),
        buf,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
    )
    return bytearray(buf.getvalue())


def read_teu2_header(
    path: Union[str, Path],
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
) -> TEU2Header:
    """Read and parse only the first 64 decompressed bytes (TEU2 header)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise TEUValidationError(f"TEU2 file does not exist: {file_path}")

    actual_size = file_path.stat().st_size
    if actual_size > int(max_update_bytes):
        raise TEUValidationError(
            f"Compressed file size {actual_size} exceeds max_update_bytes {int(max_update_bytes)}"
        )
    if actual_size < 4:
        raise TEUValidationError(f"TEU2 file too small ({actual_size} bytes)")

    decomp_limit = _resolve_decompressed_limit(max_update_bytes, max_decompressed_bytes)

    with open(file_path, "rb") as f:
        head = f.read(min(18, actual_size))
        _validate_zstd_frame_header(head, decomp_limit)

        f.seek(0)
        dctx = zstd.ZstdDecompressor(max_window_size=TEU2_MAX_WINDOW_BYTES)
        dobj = dctx.decompressobj()
        out = bytearray()
        in_chunk = max(16, min(1024, max(1, decomp_limit // 32768)))
        while len(out) < TEU2_HEADER_SIZE:
            chunk = f.read(in_chunk)
            if not chunk:
                break
            try:
                piece = dobj.decompress(chunk)
            except zstd.ZstdError as exc:
                raise TEUValidationError(f"Corrupt zstd frame: {exc}") from exc
            if len(out) + len(piece) > decomp_limit:
                raise TEUValidationError(
                    f"Decompressed size exceeds max_decompressed_bytes ({decomp_limit})"
                )
            if piece:
                out.extend(piece)
            if dobj.eof:
                break

    if len(out) < TEU2_HEADER_SIZE:
        raise TEUValidationError(
            f"Decompressed TEU2 payload too small for header ({len(out)} < {TEU2_HEADER_SIZE})"
        )
    hdr = parse_teu2_header(bytes(out[:TEU2_HEADER_SIZE]))
    if hdr.magic != TEU2_MAGIC:
        raise TEUValidationError(f"Invalid TEU2 magic: {hdr.magic!r} != {TEU2_MAGIC!r}")
    if hdr.version != TEU2_VERSION:
        raise TEUValidationError(f"Unsupported TEU2 version: {hdr.version} != {TEU2_VERSION}")
    return hdr


# ---------------------------------------------------------------------------
# Fixed-width u16 / u32 sparse gap helpers (chunked, uint64 cumsum)
# ---------------------------------------------------------------------------

def _gap_dtype(index_mode: int) -> np.dtype:
    if index_mode == TEU2_INDEX_SPARSE_U16:
        return np.dtype("<u2")
    if index_mode == TEU2_INDEX_SPARSE_U32:
        return np.dtype("<u4")
    raise TEUValidationError(f"Not a sparse index_mode: {index_mode}")


def _validate_sparse_gaps_chunked(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    indices_offset: int,
    index_mode: int,
    n_entries: int,
    numel: int,
) -> None:
    """Validate fixed-width u16/u32 gaps in bounded chunks: g_i >= 1 for i >= 1 and idx_{n-1} < numel."""
    gdt = _gap_dtype(index_mode)
    elem_sz = gdt.itemsize
    running = np.uint64(0)

    for start in range(0, n_entries, _SECTION_CHUNK_ELEMS):
        cnt = min(_SECTION_CHUNK_ELEMS, n_entries - start)
        gaps = np.frombuffer(raw, dtype=gdt, count=cnt, offset=indices_offset + start * elem_sz)
        if start == 0:
            if cnt > 1 and np.any(gaps[1:] == 0):
                raise TEUValidationError("Zero gap in sparse indices (duplicate or unsorted index)")
        else:
            if np.any(gaps == 0):
                raise TEUValidationError("Zero gap in sparse indices (duplicate or unsorted index)")

        # Sum in uint64; max single chunk sum is 8M * (2^32 - 1) < 2^56 << 2^64
        chunk_sum = int(np.sum(gaps, dtype=np.uint64))
        running_int = int(running) + chunk_sum
        if running_int >= numel:
            raise TEUValidationError(
                f"Sparse index out of range: {running_int} >= {numel}"
            )
        running = np.uint64(running_int)


# ---------------------------------------------------------------------------
# Chunked section value decoding (IEEE-754 fp32, subnormals preserved)
# ---------------------------------------------------------------------------

def _decode_section_values_chunk_f32(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    sec: _TEU2SectionSlice,
    start: int,
    count: int,
) -> np.ndarray:
    """Decode entries [start, start + count) of a section to float32 (pre-norm-cap)."""
    dt = sec.dtype
    if dt == TEU2_DTYPE_INT8:
        scale = np.frombuffer(raw, dtype="<f4", count=1, offset=sec.scales_offset)[0]
        q = np.frombuffer(raw, dtype=np.int8, count=count, offset=sec.values_offset + start)
        return (q.astype(np.float32) * scale).astype(np.float32)

    if dt == TEU2_DTYPE_INT8_BLOCK:
        scales = np.frombuffer(raw, dtype="<f4", count=sec.n_scales, offset=sec.scales_offset)
        q = np.frombuffer(raw, dtype=np.int8, count=count, offset=sec.values_offset + start)
        sb = sec.scale_block
        first_blk = start // sb
        last_blk = (start + count - 1) // sb
        if first_blk == last_blk:
            # Fast path (also handles arbitrarily large scale_block > n_entries with zero extra alloc)
            return (q.astype(np.float32) * scales[first_blk]).astype(np.float32)
        if (start % sb) == 0 and (count % sb) == 0:
            n_blk = count // sb
            return (
                q.reshape(n_blk, sb).astype(np.float32)
                * scales[first_blk : first_blk + n_blk, None]
            ).reshape(-1).astype(np.float32)
        blk_idx = np.arange(start, start + count, dtype=np.uint64) // np.uint64(sb)
        return (q.astype(np.float32) * scales[blk_idx]).astype(np.float32)

    if dt == TEU2_DTYPE_FP16:
        v16 = np.frombuffer(raw, dtype="<f2", count=count, offset=sec.values_offset + start * 2)
        return v16.astype(np.float32)

    if dt == TEU2_DTYPE_BF16:
        bits = np.frombuffer(raw, dtype="<u2", count=count, offset=sec.values_offset + start * 2)
        return (bits.astype(np.uint32) << np.uint32(16)).view("<f4")

    if dt == TEU2_DTYPE_INT4_BLOCK:
        scales = np.frombuffer(raw, dtype="<f4", count=sec.n_scales, offset=sec.scales_offset)
        byte_start = start // 2
        byte_end = (start + count + 1) // 2
        packed = np.frombuffer(raw, dtype=np.uint8, count=byte_end - byte_start, offset=sec.values_offset + byte_start)
        unpacked = np.empty(packed.size * 2, dtype=np.int8)
        unpacked[0::2] = (packed & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        unpacked[1::2] = (packed >> np.uint8(4)).astype(np.int8) - np.int8(8)
        q_start = start - byte_start * 2
        q = unpacked[q_start : q_start + count]
        sb = sec.scale_block
        first_blk = start // sb
        last_blk = (start + count - 1) // sb
        if first_blk == last_blk:
            return (q.astype(np.float32) * scales[first_blk]).astype(np.float32)
        if (start % sb) == 0 and (count % sb) == 0:
            n_blk = count // sb
            return (
                q.reshape(n_blk, sb).astype(np.float32)
                * scales[first_blk : first_blk + n_blk, None]
            ).reshape(-1).astype(np.float32)
        blk_idx = np.arange(start, start + count, dtype=np.uint64) // np.uint64(sb)
        return (q.astype(np.float32) * scales[blk_idx]).astype(np.float32)

    raise TEUValidationError(f"Unknown TEU2 dtype: {dt}")


# ---------------------------------------------------------------------------
# Parse & validate full TEU2 payload
# ---------------------------------------------------------------------------

def _parse_and_validate_payload(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    model_config: Any,
    *,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    validate_values: bool = True,
    max_k_per_chunk: Optional[int] = DEFAULT_SPARSE_MAX_K_PER_CHUNK,
) -> tuple[TEU2Header, list[_TEU2SectionSlice], list[tuple[str, tuple[int, ...], int]]]:
    """Parse and validate a decompressed TEU2 buffer against model_config and Section 5 rules."""
    total_len = len(raw)
    if total_len < TEU2_HEADER_SIZE:
        raise TEUValidationError(
            f"Decompressed TEU2 payload too small ({total_len} < {TEU2_HEADER_SIZE})"
        )

    header = parse_teu2_header(bytes(raw[:TEU2_HEADER_SIZE]))
    if header.magic != TEU2_MAGIC:
        raise TEUValidationError(f"Invalid TEU2 magic: {header.magic!r} != {TEU2_MAGIC!r}")
    if header.version != TEU2_VERSION:
        raise TEUValidationError(f"Unsupported TEU2 version: {header.version} != {TEU2_VERSION}")
    if header.flags != 0:
        raise TEUValidationError(f"Non-zero reserved flags in TEU2 header: {header.flags}")

    specs, expected_schema_sha = _model_specs_and_sha(model_config)
    num_tensors = len(specs)
    if header.num_tensors != num_tensors:
        raise TEUValidationError(
            f"num_tensors mismatch: {header.num_tensors} != {num_tensors}"
        )
    if header.model_schema_sha256 != expected_schema_sha:
        raise TEUValidationError(
            f"model_schema_sha256 mismatch: {header.model_schema_sha256.hex()} != "
            f"{expected_schema_sha.hex()}"
        )
    if header.num_sections > num_tensors:
        raise TEUValidationError(
            f"num_sections ({header.num_sections}) exceeds num_tensors ({num_tensors})"
        )
    if header.total_entries > int(max_total_entries):
        raise TEUValidationError(
            f"header total_entries ({header.total_entries}) exceeds max_total_entries ({int(max_total_entries)})"
        )

    body_len = total_len - TEU2_HEADER_SIZE
    if header.total_entries > 2 * body_len:
        raise TEUValidationError(
            f"total_entries ({header.total_entries}) exceeds 2 * decompressed body size ({2 * body_len})"
        )

    sections: list[_TEU2SectionSlice] = []
    offset = TEU2_HEADER_SIZE
    prev_tensor_id = -1
    entries_sum = 0

    for sec_i in range(header.num_sections):
        if offset + TEU2_SECTION_PREFIX_STRUCT.size > total_len:
            raise TEUValidationError(
                f"Truncated section header at section {sec_i} (parsed {sec_i} != {header.num_sections})"
            )
        tensor_id, dtype, index_mode, reserved, n_entries = TEU2_SECTION_PREFIX_STRUCT.unpack_from(
            raw, offset
        )
        offset += TEU2_SECTION_PREFIX_STRUCT.size

        if tensor_id >= num_tensors:
            raise TEUValidationError(
                f"Invalid tensor_id {tensor_id} >= num_tensors ({num_tensors})"
            )
        if tensor_id <= prev_tensor_id:
            raise TEUValidationError(
                f"tensor_id not strictly increasing: {tensor_id} after {prev_tensor_id}"
            )
        prev_tensor_id = tensor_id

        if dtype not in (
            TEU2_DTYPE_INT8,
            TEU2_DTYPE_FP16,
            TEU2_DTYPE_BF16,
            TEU2_DTYPE_INT8_BLOCK,
            TEU2_DTYPE_INT4_BLOCK,
        ):
            raise TEUValidationError(f"Unknown section dtype: {dtype}")
        if index_mode not in (
            TEU2_INDEX_DENSE,
            TEU2_INDEX_SPARSE_U16,
            TEU2_INDEX_SPARSE_U32,
            TEU2_INDEX_CHUNK_BITMAP,
        ):
            raise TEUValidationError(f"Unknown section index_mode: {index_mode}")
        if index_mode == TEU2_INDEX_CHUNK_BITMAP and dtype != TEU2_DTYPE_INT4_BLOCK:
            raise TEUValidationError(
                f"TEU2_INDEX_CHUNK_BITMAP requires TEU2_DTYPE_INT4_BLOCK (4), got dtype={dtype}"
            )
        if reserved != 0:
            raise TEUValidationError(f"Non-zero reserved field in section {sec_i}: {reserved}")

        t_name, _, numel = specs[tensor_id]
        if n_entries == 0:
            raise TEUValidationError(f"Section for tensor {t_name!r} has n_entries == 0")
        if n_entries > numel:
            raise TEUValidationError(
                f"Section for tensor {t_name!r} has n_entries ({n_entries}) > numel ({numel})"
            )
        if index_mode == TEU2_INDEX_DENSE and n_entries != numel:
            raise TEUValidationError(
                f"Dense section for tensor {t_name!r} has n_entries ({n_entries}) != numel ({numel})"
            )
        if entries_sum + n_entries > int(max_total_entries):
            raise TEUValidationError(
                f"Cumulative n_entries exceeds max_total_entries ({int(max_total_entries)}) at tensor {t_name!r}"
            )
        if entries_sum + n_entries > 2 * body_len:
            raise TEUValidationError(
                f"Cumulative n_entries exceeds 2 * decompressed payload size at tensor {t_name!r}"
            )

        scale_block = 0
        n_scales = 0
        if dtype in (TEU2_DTYPE_INT8_BLOCK, TEU2_DTYPE_INT4_BLOCK):
            if offset + 4 > total_len:
                raise TEUValidationError(f"Truncated scale_block for tensor {t_name!r}")
            scale_block = struct.unpack_from("<I", raw, offset)[0]
            offset += 4
            if scale_block == 0:
                raise TEUValidationError(
                    f"dtype 3 section for tensor {t_name!r} has scale_block == 0"
                )
            # For CHUNK_BITMAP, one scale per chunk of numel; otherwise one per block of n_entries.
            if index_mode == TEU2_INDEX_CHUNK_BITMAP:
                n_scales = (numel + scale_block - 1) // scale_block
            else:
                n_scales = (n_entries + scale_block - 1) // scale_block
        elif dtype == TEU2_DTYPE_INT8:
            n_scales = 1

        scales_offset = offset
        if n_scales > 0:
            scale_bytes = 4 * n_scales
            if offset + scale_bytes > total_len:
                raise TEUValidationError(f"Truncated scale table for tensor {t_name!r}")
            scales = np.frombuffer(raw, dtype="<f4", count=n_scales, offset=offset)
            scales_finite = bool(np.all(np.isfinite(scales)))
            scales_neg = bool(np.any((scales.view(np.uint32) & np.uint32(0x80000000)) != 0))
            del scales
            if not scales_finite:
                raise TEUValidationError(f"Non-finite int8 scale in tensor {t_name!r}")
            # Reject any scale with sign bit set (including negative values AND -0.0)
            if scales_neg:
                raise TEUValidationError(
                    f"Negative or -0.0 int8 scale (sign bit set) in tensor {t_name!r}"
                )
            offset += scale_bytes

        indices_offset = offset
        if index_mode == TEU2_INDEX_CHUNK_BITMAP:
            bitmap_bytes = (numel + 7) // 8
            if offset + bitmap_bytes > total_len:
                raise TEUValidationError(f"Truncated chunk bitmap for tensor {t_name!r}")
            rem_bits = numel & 7
            if rem_bits != 0:
                last_bm = raw[offset + bitmap_bytes - 1]
                if isinstance(last_bm, bytes):
                    last_bm = last_bm[0]
                if (int(last_bm) >> rem_bits) != 0:
                    raise TEUValidationError(
                        f"Non-zero trailing bitmap padding bits in tensor {t_name!r}"
                    )
            bm = np.frombuffer(raw, dtype=np.uint8, count=bitmap_bytes, offset=offset)
            pops = _chunk_bitmap_popcounts(bm, numel, scale_block)
            total_pop = int(pops.sum(dtype=np.int64))
            del bm
            if total_pop != n_entries:
                raise TEUValidationError(
                    f"Bitmap popcount ({total_pop}) != n_entries ({n_entries}) in tensor {t_name!r}"
                )
            if max_k_per_chunk is not None:
                full_chunks = numel // scale_block
                rem_elems = numel - full_chunks * scale_block
                if full_chunks > 0 and bool(np.any(pops[:full_chunks] > int(max_k_per_chunk))):
                    worst = int(np.max(pops[:full_chunks]))
                    raise TEUValidationError(
                        f"Chunk popcount ({worst}) exceeds max_k ({int(max_k_per_chunk)}) in tensor {t_name!r}"
                    )
                if rem_elems > 0:
                    tail_cap = max_k_for_chunk_len(
                        rem_elems, max_k=int(max_k_per_chunk), chunk_size=scale_block
                    )
                    if int(pops[-1]) > tail_cap:
                        raise TEUValidationError(
                            f"Tail chunk popcount ({int(pops[-1])}) exceeds cap ({tail_cap}) for len={rem_elems} in tensor {t_name!r}"
                        )
            offset += bitmap_bytes
        elif index_mode != TEU2_INDEX_DENSE:
            gap_width = 2 if index_mode == TEU2_INDEX_SPARSE_U16 else 4
            idx_bytes = n_entries * gap_width
            if offset + idx_bytes > total_len:
                raise TEUValidationError(f"Truncated index array for tensor {t_name!r}")
            _validate_sparse_gaps_chunked(raw, indices_offset, index_mode, n_entries, numel)
            offset += idx_bytes

        if dtype == TEU2_DTYPE_INT4_BLOCK:
            val_bytes = (n_entries + 1) // 2
        else:
            elem_bytes = 1 if dtype in (TEU2_DTYPE_INT8, TEU2_DTYPE_INT8_BLOCK) else 2
            val_bytes = n_entries * elem_bytes
        if offset + val_bytes > total_len:
            raise TEUValidationError(f"Truncated value data for tensor {t_name!r}")
        values_offset = offset
        if dtype == TEU2_DTYPE_INT4_BLOCK and (n_entries & 1) == 1:
            last_byte = raw[values_offset + val_bytes - 1]
            if isinstance(last_byte, bytes):
                last_byte = last_byte[0]
            if (int(last_byte) & 0xF0) != 0:
                raise TEUValidationError(
                    f"Non-zero padding high nibble in odd-length int4-block section for tensor {t_name!r}"
                )
        offset += val_bytes

        sec = _TEU2SectionSlice(
            tensor_id=tensor_id,
            dtype=dtype,
            index_mode=index_mode,
            n_entries=n_entries,
            scale_block=scale_block,
            scales_offset=scales_offset,
            n_scales=n_scales,
            indices_offset=indices_offset,
            values_offset=values_offset,
        )

        if validate_values:
            if index_mode == TEU2_INDEX_CHUNK_BITMAP:
                scales_chk = np.frombuffer(raw, dtype="<f4", count=n_scales, offset=scales_offset)
                ok_mul = bool(np.all(np.isfinite(scales_chk * np.float32(8.0))))
                del scales_chk
                if not ok_mul:
                    raise TEUValidationError(
                        f"Scale overflow (scale * 8 non-finite) in chunk-bitmap tensor {t_name!r}"
                    )
            else:
                for c_start in range(0, n_entries, _SECTION_CHUNK_ELEMS):
                    c_cnt = min(_SECTION_CHUNK_ELEMS, n_entries - c_start)
                    vals_f32 = _decode_section_values_chunk_f32(raw, sec, c_start, c_cnt)
                    if not np.all(np.isfinite(vals_f32)):
                        raise TEUValidationError(
                            f"Non-finite decoded value (NaN/Inf) in tensor {t_name!r}"
                        )

        sections.append(sec)
        entries_sum += n_entries

    if entries_sum != header.total_entries:
        raise TEUValidationError(
            f"Sum of section n_entries ({entries_sum}) != header total_entries ({header.total_entries})"
        )
    if offset != total_len:
        raise TEUValidationError(
            f"Leftover bytes after last section: {total_len - offset} trailing bytes"
        )

    return header, sections, specs


def validate_teu2_file(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
) -> TEU2Header:
    """Validate a TEU2 update file against all Section 5 rules. Raises TEUValidationError on failure."""
    with _open_decompressed_teu2(
        path,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
    ) as raw:
        header, _, _ = _parse_and_validate_payload(
            raw,
            model_config,
            max_total_entries=max_total_entries,
            validate_values=True,
        )
    return header


# ---------------------------------------------------------------------------
# Delta norms (fp64 of decoded fp32 values) & chunked deterministic apply
# ---------------------------------------------------------------------------

def _section_delta_norm_f64(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    sec: _TEU2SectionSlice,
    numel: int = 0,
) -> float:
    sq = 0.0
    if sec.index_mode == TEU2_INDEX_CHUNK_BITMAP:
        sb = sec.scale_block
        n_chunks = sec.n_scales
        scales = np.frombuffer(raw, dtype="<f4", count=n_chunks, offset=sec.scales_offset)
        bitmap_bytes = (numel + 7) // 8
        bm = np.frombuffer(raw, dtype=np.uint8, count=bitmap_bytes, offset=sec.indices_offset)
        pops = _chunk_bitmap_popcounts(bm, numel, sb)
        del bm
        val_pos = 0
        chunk_batch = 4096
        for c0 in range(0, n_chunks, chunk_batch):
            c1 = min(n_chunks, c0 + chunk_batch)
            bp = pops[c0:c1]
            cnt = int(bp.sum(dtype=np.int64))
            if cnt == 0:
                continue
            q = _decode_int4_nibbles(raw, sec.values_offset, val_pos, cnt)
            sc_rep = np.repeat(scales[c0:c1], bp)
            vals = (q.astype(np.float32) * sc_rep).astype(np.float32)
            v64 = vals.astype(np.float64)
            sq += float(np.dot(v64, v64))
            val_pos += cnt
        return math.sqrt(sq)
    for start in range(0, sec.n_entries, _SECTION_CHUNK_ELEMS):
        cnt = min(_SECTION_CHUNK_ELEMS, sec.n_entries - start)
        vals = _decode_section_values_chunk_f32(raw, sec, start, cnt)
        v64 = vals.astype(np.float64)
        sq += float(np.dot(v64, v64))
    return math.sqrt(sq)


def compute_teu2_tensor_delta_norms(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    max_workers: int = 8,
) -> list[float]:
    """Compute exact L2 norm (in float64) of each canonical tensor's decoded pre-cap fp32 TEU2 delta."""
    with _open_decompressed_teu2(
        path,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
    ) as raw:
        _, sections, specs = _parse_and_validate_payload(
            raw,
            model_config,
            max_total_entries=max_total_entries,
            validate_values=False,
        )
        norms = [0.0] * len(specs)
        if not sections:
            return norms

        workers = min(max(1, int(max_workers)), len(sections))
        if workers > 1 and len(sections) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                sec_norms = list(
                    pool.map(lambda s: _section_delta_norm_f64(raw, s, specs[s.tensor_id][2]), sections)
                )
        else:
            sec_norms = [_section_delta_norm_f64(raw, s, specs[s.tensor_id][2]) for s in sections]

        for sec, val in zip(sections, sec_norms):
            norms[sec.tensor_id] = val
    return norms


def _apply_section_inplace(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    sec: _TEU2SectionSlice,
    numel: int,
    tensor: torch.Tensor,
    t_scale: np.float32,
    *,
    return_delta_sq: bool = False,
    return_patch: bool = False,
    fast_cache_key: Optional[tuple] = None,
) -> tuple[bool, float, Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Apply one section in bounded chunks (IEEE fp32, applying every entry including zeros)."""
    n = sec.n_entries
    flat = tensor.view(-1)
    delta_sq = 0.0
    is_cpu = tensor.device.type == "cpu"
    w_np = flat.numpy() if is_cpu else None

    patch_pos: Optional[np.ndarray] = None
    patch_old: Optional[np.ndarray] = None
    patch_new: Optional[np.ndarray] = None
    if return_patch:
        pos_dt = np.uint32 if numel < (1 << 32) else np.int64
        # Dense sections cover the whole tensor in order, so no position array is stored
        # (None = dense); this saves ~4 B/param and lets the cached step be a plain slice copy.
        if sec.index_mode != TEU2_INDEX_DENSE:
            patch_pos = np.empty(n, dtype=pos_dt)
        patch_old = np.empty(n, dtype=np.float32)
        patch_new = np.empty(n, dtype=np.float32)

    if sec.index_mode == TEU2_INDEX_DENSE:
        cuda_int4 = (not is_cpu) and (sec.dtype == TEU2_DTYPE_INT4_BLOCK)
        cuda_int8 = (not is_cpu) and (sec.dtype == TEU2_DTYPE_INT8_BLOCK)
        cuda_block = cuda_int4 or cuda_int8
        scales_cuda = (
            torch.from_numpy(
                np.array(
                    np.frombuffer(raw, dtype="<f4", count=sec.n_scales, offset=sec.scales_offset),
                    copy=True,
                )
            ).to(device=tensor.device, dtype=torch.float32)
            if cuda_block
            else None
        )
        # Dense GPU undo patches: snapshot the whole tensor once before and once after the
        # chunk loop instead of two synchronous GPU->CPU copies per 8M-element chunk.
        bulk_patch = bool(return_patch) and (not is_cpu) and n == numel
        if bulk_patch:
            assert patch_old is not None
            patch_old[:] = flat.detach().cpu().numpy()
        t_scale_f = float(t_scale)
        has_t_scale = t_scale != np.float32(1.0)
        for start in range(0, numel, _SECTION_CHUNK_ELEMS):
            cnt = min(_SECTION_CHUNK_ELEMS, numel - start)
            end = start + cnt
            if is_cpu:
                raw_val = _decode_section_values_chunk_f32(raw, sec, start, cnt)
                scaled_val = (raw_val * t_scale).astype(np.float32) if has_t_scale else raw_val
                assert w_np is not None
                old_c = w_np[start:end]
                new_c = (old_c + scaled_val).astype(np.float32)
                if return_delta_sq:
                    old64 = old_c.astype(np.float64)
                    new64 = new_c.astype(np.float64)
                    delta_sq += float(
                        np.sum((new64 - old64) * (new64 + old64), dtype=np.float64)
                    )
                if return_patch:
                    assert patch_old is not None and patch_new is not None
                    patch_old[start:end] = old_c
                    patch_new[start:end] = new_c
                w_np[start:end] = new_c
            else:
                if cuda_int8:
                    assert scales_cuda is not None
                    q_np = np.frombuffer(
                        raw, dtype=np.int8, count=cnt, offset=sec.values_offset + start
                    )
                    q_t = torch.from_numpy(np.array(q_np, copy=True)).to(device=tensor.device)
                    sb = sec.scale_block
                    first_blk = start // sb
                    last_blk = (start + cnt - 1) // sb
                    if first_blk == last_blk:
                        val_t = q_t.to(torch.float32) * scales_cuda[first_blk]
                    elif (start % sb) == 0 and (cnt % sb) == 0:
                        n_blk = cnt // sb
                        val_t = (
                            q_t.reshape(n_blk, sb).to(torch.float32)
                            * scales_cuda[first_blk : first_blk + n_blk, None]
                        ).reshape(-1)
                    else:
                        blk_idx = torch.arange(start, start + cnt, device=tensor.device, dtype=torch.long) // sb
                        val_t = q_t.to(torch.float32) * scales_cuda[blk_idx]
                    if has_t_scale:
                        val_t = val_t * t_scale_f
                elif cuda_int4:
                    assert scales_cuda is not None
                    byte_start = start // 2
                    byte_end = (start + cnt + 1) // 2
                    packed_np = np.frombuffer(
                        raw, dtype=np.uint8, count=byte_end - byte_start, offset=sec.values_offset + byte_start
                    )
                    p_t = torch.from_numpy(np.array(packed_np, copy=True)).to(device=tensor.device, dtype=torch.uint8)
                    lo = (p_t & 0x0F).to(torch.int8) - 8
                    hi = (p_t >> 4).to(torch.int8) - 8
                    q_start = start - byte_start * 2
                    q_t = torch.stack((lo, hi), dim=-1).reshape(-1)[q_start : q_start + cnt]
                    sb = sec.scale_block
                    first_blk = start // sb
                    last_blk = (start + cnt - 1) // sb
                    if first_blk == last_blk:
                        val_t = q_t.to(torch.float32) * scales_cuda[first_blk]
                    elif (start % sb) == 0 and (cnt % sb) == 0:
                        n_blk = cnt // sb
                        val_t = (
                            q_t.reshape(n_blk, sb).to(torch.float32)
                            * scales_cuda[first_blk : first_blk + n_blk, None]
                        ).reshape(-1)
                    else:
                        blk_idx = torch.arange(start, start + cnt, device=tensor.device, dtype=torch.long) // sb
                        val_t = q_t.to(torch.float32) * scales_cuda[blk_idx]
                    if has_t_scale:
                        val_t = val_t * t_scale_f
                else:
                    raw_val = _decode_section_values_chunk_f32(raw, sec, start, cnt)
                    scaled_val = (raw_val * t_scale).astype(np.float32) if has_t_scale else raw_val
                    val_t = torch.from_numpy(scaled_val).to(device=tensor.device, dtype=torch.float32)
                old_t = flat[start:end]
                new_t = old_t + val_t
                if return_delta_sq:
                    old64 = old_t.to(dtype=torch.float64)
                    new64 = new_t.to(dtype=torch.float64)
                    delta_sq += float(torch.sum((new64 - old64) * (new64 + old64)).item())
                if return_patch and not bulk_patch:
                    assert patch_old is not None and patch_new is not None
                    patch_old[start:end] = old_t.detach().cpu().numpy()
                    patch_new[start:end] = new_t.detach().cpu().numpy()
                flat[start:end] = new_t
        if bulk_patch:
            assert patch_new is not None
            patch_new[:] = flat.detach().cpu().numpy()
    elif sec.index_mode == TEU2_INDEX_CHUNK_BITMAP:
        if (
            fast_cache_key is not None
            and not is_cpu
            and not return_patch
            and not return_delta_sq
            and sec.dtype == TEU2_DTYPE_INT4_BLOCK
            and (sec.scale_block & 7) == 0
            and numel <= np.iinfo(np.int32).max
        ):
            secs = _FAST_DELTA_CACHE["sections"]
            cached = secs.get(sec.tensor_id)
            if cached is None:
                cached = _decode_chunk_bitmap_section_cuda(raw, sec, numel, tensor.device)
                secs[sec.tensor_id] = cached
            _apply_cached_delta_cuda(flat, cached[0], cached[1], t_scale)
            return True, 0.0, None
        sb = sec.scale_block
        n_chunks = sec.n_scales
        scales = np.frombuffer(raw, dtype="<f4", count=n_chunks, offset=sec.scales_offset)
        bitmap_bytes = (numel + 7) // 8
        bm = np.frombuffer(raw, dtype=np.uint8, count=bitmap_bytes, offset=sec.indices_offset)
        pops = _chunk_bitmap_popcounts(bm, numel, sb)
        byte_aligned = (sb & 7) == 0
        bpc = sb // 8
        full_bits: Optional[np.ndarray] = (
            None if byte_aligned else np.unpackbits(bm, bitorder="little")[:numel]
        )
        has_t_scale = t_scale != np.float32(1.0)
        val_pos = 0
        chunk_batch = 1024 if sb >= 1024 else max(1, _SECTION_CHUNK_ELEMS // max(1, sb))
        for c0 in range(0, n_chunks, chunk_batch):
            c1 = min(n_chunks, c0 + chunk_batch)
            bp = pops[c0:c1]
            cnt = int(bp.sum(dtype=np.int64))
            if cnt == 0:
                continue
            elem_start = c0 * sb
            elem_end = min(numel, c1 * sb)
            batch_elems = elem_end - elem_start
            if byte_aligned:
                b0 = c0 * bpc
                b1 = min(bitmap_bytes, c1 * bpc) if elem_end < numel else bitmap_bytes
                bits = np.unpackbits(bm[b0:b1], bitorder="little")[:batch_elems]
            else:
                assert full_bits is not None
                bits = full_bits[elem_start:elem_end]
            local_pos = np.flatnonzero(bits)
            indices = local_pos.astype(np.uint64) + np.uint64(elem_start)
            q = _decode_int4_nibbles(raw, sec.values_offset, val_pos, cnt)
            sc_rep = np.repeat(scales[c0:c1], bp)
            raw_val = (q.astype(np.float32) * sc_rep).astype(np.float32)
            scaled_val = (raw_val * t_scale).astype(np.float32) if has_t_scale else raw_val

            p_end = val_pos + cnt
            if is_cpu:
                assert w_np is not None
                old_c = w_np[indices]
                new_c = (old_c + scaled_val).astype(np.float32)
                w_np[indices] = new_c
                if return_delta_sq:
                    old64 = old_c.astype(np.float64)
                    new64 = new_c.astype(np.float64)
                    delta_sq += float(
                        np.sum((new64 - old64) * (new64 + old64), dtype=np.float64)
                    )
                if return_patch:
                    assert patch_pos is not None and patch_old is not None and patch_new is not None
                    patch_pos[val_pos:p_end] = indices.astype(patch_pos.dtype)
                    patch_old[val_pos:p_end] = old_c
                    patch_new[val_pos:p_end] = new_c
            else:
                pos_t = torch.from_numpy(indices.astype(np.int64)).to(
                    device=tensor.device, dtype=torch.long
                )
                val_t = torch.from_numpy(scaled_val).to(device=tensor.device, dtype=torch.float32)
                old_t = flat[pos_t]
                if old_t.dtype == torch.bfloat16:
                    new_t = (old_t.float() + val_t).to(torch.bfloat16)
                else:
                    new_t = old_t + val_t
                flat[pos_t] = new_t
                if return_delta_sq:
                    old64 = old_t.to(dtype=torch.float64)
                    new64 = new_t.to(dtype=torch.float64)
                    delta_sq += float(torch.sum((new64 - old64) * (new64 + old64)).item())
                if return_patch:
                    assert patch_pos is not None and patch_old is not None and patch_new is not None
                    patch_pos[val_pos:p_end] = indices.astype(patch_pos.dtype)
                    patch_old[val_pos:p_end] = old_t.detach().cpu().numpy()
                    patch_new[val_pos:p_end] = new_t.detach().cpu().numpy()
            val_pos = p_end
    else:
        gdt = _gap_dtype(sec.index_mode)
        elem_sz = gdt.itemsize
        running = np.uint64(0)

        for start in range(0, n, _SECTION_CHUNK_ELEMS):
            cnt = min(_SECTION_CHUNK_ELEMS, n - start)
            end = start + cnt
            gaps = np.frombuffer(
                raw, dtype=gdt, count=cnt, offset=sec.indices_offset + start * elem_sz
            )
            indices = np.cumsum(gaps, dtype=np.uint64)
            if start > 0:
                indices += running
            running = indices[-1]

            raw_val = _decode_section_values_chunk_f32(raw, sec, start, cnt)
            if t_scale != np.float32(1.0):
                scaled_val = (raw_val * t_scale).astype(np.float32)
            else:
                scaled_val = raw_val

            if is_cpu:
                assert w_np is not None
                old_c = w_np[indices]
                new_c = (old_c + scaled_val).astype(np.float32)
                w_np[indices] = new_c
                if return_delta_sq:
                    old64 = old_c.astype(np.float64)
                    new64 = new_c.astype(np.float64)
                    delta_sq += float(
                        np.sum((new64 - old64) * (new64 + old64), dtype=np.float64)
                    )
                if return_patch:
                    assert patch_pos is not None and patch_old is not None and patch_new is not None
                    patch_pos[start:end] = indices.astype(patch_pos.dtype)
                    patch_old[start:end] = old_c
                    patch_new[start:end] = new_c
            else:
                pos_t = torch.from_numpy(indices.astype(np.int64)).to(
                    device=tensor.device, dtype=torch.long
                )
                val_t = torch.from_numpy(scaled_val).to(device=tensor.device, dtype=torch.float32)
                old_t = flat[pos_t]
                if old_t.dtype == torch.bfloat16:
                    new_t = (old_t.float() + val_t).to(torch.bfloat16)
                else:
                    new_t = old_t + val_t
                flat[pos_t] = new_t
                if return_delta_sq:
                    old64 = old_t.to(dtype=torch.float64)
                    new64 = new_t.to(dtype=torch.float64)
                    delta_sq += float(torch.sum((new64 - old64) * (new64 + old64)).item())
                if return_patch:
                    assert patch_pos is not None and patch_old is not None and patch_new is not None
                    patch_pos[start:end] = indices.astype(patch_pos.dtype)
                    patch_old[start:end] = old_t.detach().cpu().numpy()
                    patch_new[start:end] = new_t.detach().cpu().numpy()

    patch_tuple = (
        (patch_pos, patch_old, patch_new)
        if (return_patch and patch_old is not None and patch_new is not None)
        else None
    )
    return True, delta_sq, patch_tuple



# Per-process cache of decoded chunk-bitmap deltas (GPU tensors), used only by the
# sync eval fast path. Holds at most one TEU2 file at a time (bounded memory).
_FAST_DELTA_CACHE: dict[str, Any] = {"key": None, "sections": {}}


def clear_fast_delta_cache() -> None:
    _FAST_DELTA_CACHE["key"] = None
    _FAST_DELTA_CACHE["sections"] = {}


def _fast_cache_key(path: Union[str, Path]) -> Optional[tuple]:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return (str(Path(path).resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _decode_chunk_bitmap_section_cuda(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    sec: _TEU2SectionSlice,
    numel: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode one chunk-bitmap/int4 section to (indices int32, unscaled fp32 values) on GPU.

    Reproduces the CPU decode of _apply_section_inplace exactly: same chunk order,
    same popcount-repeated scales, same fp32 products.
    """
    sb = sec.scale_block
    n_chunks = sec.n_scales
    scales = np.frombuffer(raw, dtype="<f4", count=n_chunks, offset=sec.scales_offset)
    bitmap_bytes = (numel + 7) // 8
    bm = np.frombuffer(raw, dtype=np.uint8, count=bitmap_bytes, offset=sec.indices_offset)
    pops = _chunk_bitmap_popcounts(bm, numel, sb)
    n = sec.n_entries
    idx_out = torch.empty(n, dtype=torch.int32, device=device)
    val_out = torch.empty(n, dtype=torch.float32, device=device)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    bpc = sb // 8
    chunk_batch = 1024 if sb >= 1024 else max(1, _SECTION_CHUNK_ELEMS // max(1, sb))
    val_pos = 0
    for c0 in range(0, n_chunks, chunk_batch):
        c1 = min(n_chunks, c0 + chunk_batch)
        bp = pops[c0:c1]
        cnt = int(bp.sum(dtype=np.int64))
        if cnt == 0:
            continue
        elem_start = c0 * sb
        elem_end = min(numel, c1 * sb)
        b0 = c0 * bpc
        b1 = min(bitmap_bytes, c1 * bpc) if elem_end < numel else bitmap_bytes
        g = torch.from_numpy(np.array(bm[b0:b1], dtype=np.uint8, copy=True)).to(device)
        bits = ((g[:, None] >> shifts) & 1).reshape(-1)[: elem_end - elem_start]
        local_pos = torch.nonzero(bits).view(-1)
        if local_pos.numel() != cnt:
            raise TEUValidationError("chunk bitmap popcount mismatch during fast decode")
        p_end = val_pos + cnt
        idx_out[val_pos:p_end] = (local_pos + elem_start).to(torch.int32)
        q = _decode_int4_nibbles(raw, sec.values_offset, val_pos, cnt)
        sc_rep = np.repeat(scales[c0:c1], bp)
        raw_val = (q.astype(np.float32) * sc_rep).astype(np.float32)
        val_out[val_pos:p_end] = torch.from_numpy(raw_val).to(device)
        val_pos = p_end
    if val_pos != n:
        raise TEUValidationError("chunk bitmap entry count mismatch during fast decode")
    return idx_out, val_out


def _apply_cached_delta_cuda(
    flat: torch.Tensor,
    idx: torch.Tensor,
    raw_val: torch.Tensor,
    t_scale: np.float32,
) -> None:
    n = idx.numel()
    step = _SECTION_CHUNK_ELEMS
    has_t_scale = t_scale != np.float32(1.0)
    for s in range(0, n, step):
        e = min(n, s + step)
        pos = idx[s:e].long()
        v = raw_val[s:e]
        if has_t_scale:
            v = torch.from_numpy((v.cpu().numpy() * t_scale).astype(np.float32)).to(flat.device)
        old_t = flat[pos]
        if old_t.dtype == torch.bfloat16:
            new_t = (old_t.float() + v).to(torch.bfloat16)
        else:
            new_t = old_t + v
        flat[pos] = new_t

def apply_teu2_to_state(
    path: Union[str, Path],
    state_dict: Mapping[str, torch.Tensor],
    model_config: Any,
    *,
    tensor_scales: Optional[Mapping[int, Union[float, np.float32, str]]] = None,
    global_scale: float = 1.0,
    delta_sq_out: Optional[dict[str, float]] = None,
    patch_out: Optional[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    max_workers: int = 8,
    fast_cache: bool = False,
    max_k_per_chunk: Optional[int] = DEFAULT_SPARSE_MAX_K_PER_CHUNK,
) -> int:
    """Apply a validated TEU2 update in-place to an fp32 state_dict deterministically.

    Applies every listed entry (including zeros) in IEEE-754 binary32 RNE with subnormals preserved.

    Returns:
        Number of modified tensors (sections applied).
    """
    fast_key: Optional[tuple] = None
    if fast_cache:
        fast_key = _fast_cache_key(path)
        if fast_key is not None and _FAST_DELTA_CACHE["key"] != fast_key:
            clear_fast_delta_cache()
            _FAST_DELTA_CACHE["key"] = fast_key
    with _open_decompressed_teu2(
        path,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
    ) as raw:
        _, sections, specs = _parse_and_validate_payload(
            raw,
            model_config,
            max_total_entries=max_total_entries,
            validate_values=False,
            max_k_per_chunk=max_k_per_chunk,
        )
        if not sections:
            return 0

        scales_map: dict[int, np.float32] = {}
        if tensor_scales:
            for idx, val in tensor_scales.items():
                if isinstance(val, str):
                    scales_map[int(idx)] = _hex_to_float32(val)
                else:
                    scales_map[int(idx)] = np.float32(val)

        work: list[tuple[_TEU2SectionSlice, str, int, torch.Tensor, np.float32]] = []
        for sec in sections:
            name, _, numel = specs[sec.tensor_id]
            tensor = state_dict[name]
            if tensor.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"Target tensor {name!r} must be float32 or bfloat16, got {tensor.dtype}")
            if tensor.dtype == torch.bfloat16 and tensor.device.type == "cpu":
                raise TypeError(f"Target tensor {name!r} bfloat16 apply is only supported on GPU")
            t_scale = np.float32(scales_map.get(sec.tensor_id, np.float32(1.0)) * np.float32(global_scale))
            work.append((sec, name, numel, tensor, t_scale))

        if not work:
            return 0

        want_dsq = delta_sq_out is not None
        want_patch = patch_out is not None

        def _do_one(
            item: tuple[_TEU2SectionSlice, str, int, torch.Tensor, np.float32],
        ) -> tuple[str, bool, float, Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
            sec, name, numel, ten, sc = item
            with torch.no_grad():
                mod, dsq, p = _apply_section_inplace(
                    raw, sec, numel, ten, sc, return_delta_sq=want_dsq, return_patch=want_patch, fast_cache_key=fast_key
                )
            return name, mod, dsq, p

        # Sections touch disjoint tensors, so GPU-resident masters (scorers) parallelize too:
        # bitmap decoding (flatnonzero) releases the GIL and dominates replay time.
        workers = min(max(1, int(max_workers)), len(work)) if len(work) > 1 else 1
        if workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_do_one, work))
        else:
            results = [_do_one(item) for item in work]

        modified = 0
        for name, mod, dsq, p in results:
            if mod:
                modified += 1
                if delta_sq_out is not None:
                    delta_sq_out[name] = dsq
                if patch_out is not None and p is not None:
                    patch_out[name] = p
    return modified


# ---------------------------------------------------------------------------
# Reference miner encoder (encode_teu2)
# ---------------------------------------------------------------------------

def _fp32_to_bf16_u16(vals: np.ndarray) -> np.ndarray:
    """Round finite fp32 values to nearest-even bf16 raw uint16 LE (never emits NaN/Inf)."""
    clamped = np.clip(vals, np.float32(-3.38953139e38), np.float32(3.38953139e38))
    bf16_t = torch.from_numpy(np.ascontiguousarray(clamped, dtype=np.float32)).to(torch.bfloat16)
    return bf16_t.view(torch.uint16).numpy().astype("<u2", copy=False)


def _bf16_u16_to_fp32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view("<f4")


def _quantize_values(
    vals: np.ndarray,
    dtype_code: int,
    *,
    scale_block: int = DEFAULT_TEU2_SCALE_BLOCK,
) -> tuple[bytes, bytes, np.ndarray, np.ndarray]:
    """Quantize 1D float32 array `vals` into (scale_header_bytes, value_bytes, decoded_f32, nonzero_mask).

    Guaranteed finite scales with sign bit 0 (+0.0 or positive), and decoded_f32 bit-exact
    with _decode_section_values_chunk_f32.
    """
    n = vals.size
    if dtype_code == TEU2_DTYPE_INT8:
        max_abs = float(np.max(np.abs(vals)))
        scale = np.float32(max_abs / 127.0)
        if not np.isfinite(scale) or scale <= np.float32(0.0):
            scale = np.float32(max_abs)
        if not np.isfinite(scale) or scale <= np.float32(0.0):
            q = np.zeros(n, dtype=np.int8)
            scale = np.float32(0.0)
        else:
            q = np.clip(np.rint(vals / scale), -127.0, 127.0).astype(np.int8)
        decoded = (q.astype(np.float32) * scale).astype(np.float32)
        return struct.pack("<f", float(scale)), q.tobytes(), decoded, (q != 0)

    if dtype_code == TEU2_DTYPE_INT8_BLOCK:
        sb = max(1, int(scale_block))
        n_scales = (n + sb - 1) // sb
        scales = np.zeros(n_scales, dtype="<f4")
        q = np.zeros(n, dtype=np.int8)
        decoded = np.zeros(n, dtype=np.float32)

        full_blocks = n // sb
        if full_blocks > 0:
            full_n = full_blocks * sb
            mat = vals[:full_n].reshape(full_blocks, sb)
            max_abs = np.max(np.abs(mat), axis=1).astype(np.float32)
            sc = (max_abs / np.float32(127.0)).astype(np.float32)
            bad = (~np.isfinite(sc)) | (sc <= np.float32(0.0))
            if np.any(bad):
                sc = np.where(bad, max_abs, sc)
            valid = np.isfinite(sc) & (sc > np.float32(0.0))
            scales[:full_blocks] = np.where(valid, sc, np.float32(0.0))
            if np.any(valid):
                if np.all(valid):
                    qf = np.clip(np.rint(mat / sc[:, None]), -127.0, 127.0).astype(np.int8)
                    q[:full_n] = qf.reshape(-1)
                    decoded[:full_n] = (qf.astype(np.float32) * sc[:, None]).reshape(-1)
                else:
                    v_idx = np.flatnonzero(valid)
                    qf = np.clip(np.rint(mat[v_idx] / sc[v_idx, None]), -127.0, 127.0).astype(np.int8)
                    q_mat = q[:full_n].reshape(full_blocks, sb)
                    d_mat = decoded[:full_n].reshape(full_blocks, sb)
                    q_mat[v_idx] = qf
                    d_mat[v_idx] = qf.astype(np.float32) * sc[v_idx, None]

        rem_start = full_blocks * sb
        if rem_start < n:
            blk = vals[rem_start:]
            max_abs_r = float(np.max(np.abs(blk)))
            sc_r = np.float32(max_abs_r / 127.0)
            if not np.isfinite(sc_r) or sc_r <= np.float32(0.0):
                sc_r = np.float32(max_abs_r)
            if np.isfinite(sc_r) and sc_r > np.float32(0.0):
                scales[-1] = sc_r
                qr = np.clip(np.rint(blk / sc_r), -127.0, 127.0).astype(np.int8)
                q[rem_start:] = qr
                decoded[rem_start:] = (qr.astype(np.float32) * sc_r).astype(np.float32)

        scale_hdr = struct.pack("<I", sb) + scales.tobytes()
        return scale_hdr, q.tobytes(), decoded, (q != 0)

    if dtype_code == TEU2_DTYPE_FP16:
        clamped = np.clip(vals, np.float32(-65504.0), np.float32(65504.0))
        v16 = clamped.astype("<f2")
        decoded = v16.astype(np.float32)
        return b"", v16.tobytes(), decoded, (decoded != np.float32(0.0))

    if dtype_code == TEU2_DTYPE_BF16:
        bits = _fp32_to_bf16_u16(vals)
        decoded = _bf16_u16_to_fp32(bits)
        return b"", bits.tobytes(), decoded, (decoded != np.float32(0.0))

    if dtype_code == TEU2_DTYPE_INT4_BLOCK:
        sb = max(1, int(scale_block))
        n_scales = (n + sb - 1) // sb
        scales = np.zeros(n_scales, dtype="<f4")
        q = np.zeros(n, dtype=np.int8)
        decoded = np.zeros(n, dtype=np.float32)

        full_blocks = n // sb
        if full_blocks > 0:
            full_n = full_blocks * sb
            mat = vals[:full_n].reshape(full_blocks, sb)
            max_abs = np.max(np.abs(mat), axis=1).astype(np.float32)
            sc = (max_abs / np.float32(7.0)).astype(np.float32)
            bad = (~np.isfinite(sc)) | (sc <= np.float32(0.0))
            if np.any(bad):
                sc = np.where(bad, max_abs, sc)
            valid = np.isfinite(sc) & (sc > np.float32(0.0))
            scales[:full_blocks] = np.where(valid, sc, np.float32(0.0))
            if np.any(valid):
                if np.all(valid):
                    qf = np.clip(np.rint(mat / sc[:, None]), -7.0, 7.0).astype(np.int8)
                    q[:full_n] = qf.reshape(-1)
                    decoded[:full_n] = (qf.astype(np.float32) * sc[:, None]).reshape(-1)
                else:
                    v_idx = np.flatnonzero(valid)
                    qf = np.clip(np.rint(mat[v_idx] / sc[v_idx, None]), -7.0, 7.0).astype(np.int8)
                    q_mat = q[:full_n].reshape(full_blocks, sb)
                    d_mat = decoded[:full_n].reshape(full_blocks, sb)
                    q_mat[v_idx] = qf
                    d_mat[v_idx] = qf.astype(np.float32) * sc[v_idx, None]

        rem_start = full_blocks * sb
        if rem_start < n:
            blk = vals[rem_start:]
            max_abs_r = float(np.max(np.abs(blk)))
            sc_r = np.float32(max_abs_r / 7.0)
            if not np.isfinite(sc_r) or sc_r <= np.float32(0.0):
                sc_r = np.float32(max_abs_r)
            if np.isfinite(sc_r) and sc_r > np.float32(0.0):
                scales[-1] = sc_r
                qr = np.clip(np.rint(blk / sc_r), -7.0, 7.0).astype(np.int8)
                q[rem_start:] = qr
                decoded[rem_start:] = (qr.astype(np.float32) * sc_r).astype(np.float32)

        # Pack offset-binary u = q + 8 into uint8 (low nibble = even, high nibble = odd; 0 padding if odd)
        u = (q.astype(np.int16) + np.int16(8)).astype(np.uint8)
        n_bytes = (n + 1) // 2
        packed = np.zeros(n_bytes, dtype=np.uint8)
        packed[:] = u[0::2] & np.uint8(0x0F)
        if n >= 2:
            packed[: n // 2] |= (u[1::2] & np.uint8(0x0F)) << np.uint8(4)

        scale_hdr = struct.pack("<I", sb) + scales.tobytes()
        return scale_hdr, packed.tobytes(), decoded, (q != 0)

    raise ValueError(f"Unsupported dtype_code: {dtype_code}")


def _parse_dtype_option(dtype: str) -> Optional[int]:
    d = str(dtype).strip().lower()
    if d == "auto":
        return None
    if d == "int8":
        return TEU2_DTYPE_INT8
    if d == "fp16":
        return TEU2_DTYPE_FP16
    if d == "bf16":
        return TEU2_DTYPE_BF16
    if d in ("int8-block", "int8_block"):
        return TEU2_DTYPE_INT8_BLOCK
    if d in ("int4", "int4-block", "int4_block"):
        return TEU2_DTYPE_INT4_BLOCK
    raise ValueError(
        f"Invalid teu2 dtype {dtype!r}; expected one of: auto, int8, fp16, bf16, int8-block, int4-block"
    )


def _choose_auto_dtype(
    sel_vals: np.ndarray,
    n_sel: int,
    *,
    is_dense: bool,
    idx_bytes_per_entry: float,
    scale_block: int,
) -> int:
    """Fast per-tensor dtype selector for dtype='auto' using rate-distortion on a bounded sample."""
    if n_sel > 65536:
        stride = max(1, n_sel // 65536)
        sample = sel_vals[::stride][:65536]
    else:
        sample = sel_vals

    signal_sq = float(np.dot(sample, sample))
    if signal_sq <= 0.0:
        return TEU2_DTYPE_INT8

    candidates = [TEU2_DTYPE_INT8, TEU2_DTYPE_BF16]
    if n_sel > scale_block:
        candidates.append(TEU2_DTYPE_INT8_BLOCK)
    if float(np.max(np.abs(sample))) <= 65504.0:
        candidates.append(TEU2_DTYPE_FP16)

    best_dt = TEU2_DTYPE_INT8
    best_score = -1.0
    idx_cost = 0.0 if is_dense else idx_bytes_per_entry

    for dt in candidates:
        _, _, dec, _ = _quantize_values(sample, dt, scale_block=scale_block)
        diff = sample - dec
        err_sq = float(np.dot(diff, diff))
        preserved = max(0.0, signal_sq - err_sq)
        if dt == TEU2_DTYPE_INT8:
            bpe = idx_cost + 1.0
        elif dt == TEU2_DTYPE_INT8_BLOCK:
            bpe = idx_cost + 1.0 + (4.0 / max(1, scale_block))
        else:
            bpe = idx_cost + 2.0
        score = preserved / max(0.1, bpe)
        if score > best_score:
            best_score = score
            best_dt = dt

    return best_dt


def _encode_single_section(
    tensor_id: int,
    numel: int,
    sel_indices: Optional[np.ndarray],
    sel_vals: np.ndarray,
    *,
    fixed_dtype: Optional[int],
    scale_block: int,
    allow_dense: bool = True,
) -> Optional[tuple[bytes, int, np.ndarray, np.ndarray, bool]]:
    """Build one serialized TEU2 section for a tensor's selected (sorted) indices and float32 values.

    Picks index_mode 0 (dense) when all elements selected or dense saves space,
    else index_mode 1 (u16 gaps) when max gap <= 65535, else index_mode 2 (u32 gaps).
    """
    n_sel = numel if sel_indices is None else sel_indices.size
    if n_sel == 0:
        return None

    use_dense = allow_dense and (
        sel_indices is None
        or n_sel == numel
        or n_sel >= (numel * 0.5)
        or (numel <= 4096 and n_sel >= (numel * 0.25))
    )

    if fixed_dtype is not None:
        dt = fixed_dtype
    else:
        idx_bpe = 2.0 if (numel / max(1, n_sel)) < 32768 else 4.0
        dt = _choose_auto_dtype(
            sel_vals,
            n_sel,
            is_dense=use_dense,
            idx_bytes_per_entry=idx_bpe,
            scale_block=scale_block,
        )

    if use_dense:
        if sel_indices is None or n_sel == numel:
            dense_vals = sel_vals
        else:
            dense_vals = np.zeros(numel, dtype=np.float32)
            dense_vals[sel_indices] = sel_vals
        scale_hdr, val_bytes, dec, nz = _quantize_values(
            dense_vals, dt, scale_block=scale_block
        )
        if not np.any(nz):
            return None
        sec_hdr = TEU2_SECTION_PREFIX_STRUCT.pack(
            tensor_id, dt, TEU2_INDEX_DENSE, 0, numel
        )
        return (
            sec_hdr + scale_hdr + val_bytes,
            int(numel),
            np.empty(0, dtype=np.uint64),
            dec,
            True,
        )

    assert sel_indices is not None
    scale_hdr, val_bytes, dec, nz = _quantize_values(
        sel_vals, dt, scale_block=scale_block
    )
    if not np.any(nz):
        return None
    if not np.all(nz):
        f_idx = sel_indices[nz]
        f_vals = sel_vals[nz]
        scale_hdr, val_bytes, dec, _ = _quantize_values(
            f_vals, dt, scale_block=scale_block
        )
    else:
        f_idx = sel_indices

    gaps = np.empty(f_idx.size, dtype=np.uint64)
    gaps[0] = f_idx[0]
    if f_idx.size > 1:
        gaps[1:] = f_idx[1:] - f_idx[:-1]

    max_gap = int(gaps.max())
    if max_gap <= 0xFFFF:
        idx_mode = TEU2_INDEX_SPARSE_U16
        idx_bytes = gaps.astype("<u2").tobytes()
    else:
        idx_mode = TEU2_INDEX_SPARSE_U32
        idx_bytes = gaps.astype("<u4").tobytes()

    sec_hdr = TEU2_SECTION_PREFIX_STRUCT.pack(
        tensor_id, dt, idx_mode, 0, f_idx.size
    )
    return sec_hdr + scale_hdr + idx_bytes + val_bytes, int(f_idx.size), f_idx, dec, False


def _find_global_threshold_for_k(
    delta_state: Mapping[str, torch.Tensor],
    specs: list[tuple[str, tuple[int, ...], int]],
    target_k: int,
    nnz_total: int,
    global_min_pos: float,
    global_max_abs: float,
    cached_abs: Optional[np.ndarray],
) -> tuple[float, int]:
    """Find threshold `tau` such that count(|x| > tau) <= target_k <= count(|x| >= tau)."""
    if target_k >= nnz_total:
        return 0.0, nnz_total
    if target_k <= 0:
        return float("inf"), 0

    if cached_abs is not None:
        idx = nnz_total - target_k
        tau = float(np.partition(cached_abs, idx)[idx])
        gt_count = int(np.count_nonzero(cached_abs > np.float32(tau)))
        return tau, gt_count

    lo_u32 = int(np.float32(global_min_pos).view(np.uint32))
    hi_u32 = int(np.float32(global_max_abs).view(np.uint32))

    n_bins = 2048
    if hi_u32 > lo_u32:
        bin_edges = np.linspace(lo_u32, hi_u32, n_bins + 1, dtype=np.uint64)
        hist = np.zeros(n_bins, dtype=np.int64)
        for name, _, _ in specs:
            arr = delta_state[name].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().reshape(-1)
            ab = np.abs(arr)
            valid = np.isfinite(arr) & (ab > np.float32(0.0))
            if not np.any(valid):
                continue
            u = ab[valid].view(np.uint32).astype(np.uint64)
            b = np.searchsorted(bin_edges[1:], u, side="left")
            b = np.clip(b, 0, n_bins - 1)
            hist += np.bincount(b, minlength=n_bins)
        cum = 0
        for bi in range(n_bins - 1, -1, -1):
            if cum + hist[bi] >= target_k:
                lo_u32 = int(bin_edges[bi])
                hi_u32 = int(bin_edges[bi + 1])
                break
            cum += int(hist[bi])

    while lo_u32 < hi_u32:
        mid_u32 = (lo_u32 + hi_u32 + 1) // 2
        mid_f = np.uint32(mid_u32).view(np.float32)
        ge_count = 0
        for name, _, _ in specs:
            arr = delta_state[name].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().reshape(-1)
            ab = np.abs(arr)
            ge_count += int(np.count_nonzero(np.isfinite(arr) & (ab >= mid_f)))
        if ge_count >= target_k:
            lo_u32 = mid_u32
        else:
            hi_u32 = mid_u32 - 1

    tau_f = np.uint32(lo_u32).view(np.float32)
    gt_count = 0
    for name, _, _ in specs:
        arr = delta_state[name].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().reshape(-1)
        ab = np.abs(arr)
        gt_count += int(np.count_nonzero(np.isfinite(arr) & (ab > tau_f)))
    return float(tau_f), gt_count


def _build_teu2_bytes_for_k(
    delta_state: Mapping[str, torch.Tensor],
    specs: list[tuple[str, tuple[int, ...], int]],
    schema_sha: bytes,
    target_k: int,
    nnz_total: int,
    global_min_pos: float,
    global_max_abs: float,
    cached_abs: Optional[np.ndarray],
    *,
    fixed_dtype: Optional[int],
    scale_block: int,
    zstd_level: int,
    base_head_seq: int,
    max_total_entries: int,
    return_reconstructed: bool,
) -> tuple[bytes, int, Optional[dict[str, torch.Tensor]]]:
    """Serialize & zstd-compress a TEU2 update for a given global top-k count."""
    num_tensors = len(specs)
    reconstructed: Optional[dict[str, torch.Tensor]] = (
        {name: torch.zeros(shape, dtype=torch.float32) for name, shape, _ in specs}
        if return_reconstructed
        else None
    )

    if target_k <= 0 or nnz_total == 0:
        header = pack_teu2_header(
            num_tensors=num_tensors,
            num_sections=0,
            total_entries=0,
            model_schema_sha256=schema_sha,
            base_head_seq=base_head_seq,
        )
        cctx = zstd.ZstdCompressor(level=int(zstd_level))
        return cctx.compress(header), 0, reconstructed

    tau, gt_count = _find_global_threshold_for_k(
        delta_state,
        specs,
        target_k,
        nnz_total,
        global_min_pos,
        global_max_abs,
        cached_abs,
    )
    tau_f32 = np.float32(tau)
    eq_budget = max(0, target_k - gt_count)

    section_chunks: list[bytes] = []
    total_entries = 0

    for tensor_id, (name, shape, numel) in enumerate(specs):
        arr = (
            delta_state[name]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .numpy()
            .reshape(-1)
        )
        if arr.size != numel:
            raise ValueError(
                f"Tensor {name!r} numel mismatch: expected {numel}, got {arr.size}"
            )

        finite = np.isfinite(arr)
        ab = np.abs(arr)

        if target_k >= nnz_total:
            mask = finite & (ab > np.float32(0.0))
        else:
            gt_mask = finite & (ab > tau_f32)
            if eq_budget > 0:
                eq_idx = np.flatnonzero(finite & (ab == tau_f32))
                if eq_idx.size > 0:
                    take = min(eq_budget, eq_idx.size)
                    eq_budget -= take
                    gt_mask[eq_idx[:take]] = True
            mask = gt_mask

        n_sel_t = int(np.count_nonzero(mask))
        if n_sel_t == 0:
            continue

        # Only allow dense if dense numel fits within remaining max_total_entries budget
        allow_dense = (total_entries + numel) <= max_total_entries

        if n_sel_t == numel and allow_dense:
            sel_idx_arg: Optional[np.ndarray] = None
            sel_vals = arr
        else:
            sel_idx_arg = np.flatnonzero(mask).astype(np.uint64)
            sel_vals = arr[sel_idx_arg]

        res = _encode_single_section(
            tensor_id,
            numel,
            sel_idx_arg,
            sel_vals,
            fixed_dtype=fixed_dtype,
            scale_block=scale_block,
            allow_dense=allow_dense,
        )
        if res is None:
            continue

        sec_bytes, n_ent, final_idx, decoded, is_dense = res
        section_chunks.append(sec_bytes)
        total_entries += n_ent

        if reconstructed is not None:
            if is_dense:
                reconstructed[name] = torch.from_numpy(decoded.reshape(shape).copy())
            else:
                recon_flat = reconstructed[name].view(-1).numpy()
                recon_flat[final_idx] = decoded

    header = pack_teu2_header(
        num_tensors=num_tensors,
        num_sections=len(section_chunks),
        total_entries=total_entries,
        model_schema_sha256=schema_sha,
        base_head_seq=base_head_seq,
    )

    cctx = zstd.ZstdCompressor(level=int(zstd_level))
    total_raw_len = len(header) + sum(len(s) for s in section_chunks)
    out_buf = io.BytesIO()
    with cctx.stream_writer(out_buf, size=total_raw_len, closefd=False) as writer:
        writer.write(header)
        for chunk in section_chunks:
            writer.write(chunk)
    return out_buf.getvalue(), total_entries, reconstructed


def encode_teu2(
    delta_state: Mapping[str, torch.Tensor],
    model_config: Any,
    out_path: Union[str, Path],
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    dtype: str = DEFAULT_TEU2_DTYPE,
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    scale_block: int = DEFAULT_TEU2_SCALE_BLOCK,
    base_head_seq: int = 0,
    return_reconstructed: bool = False,
) -> tuple[str, Optional[dict[str, torch.Tensor]]]:
    """Encode a full parameter-space delta dict into a compressed TEU2 file fitting `max_update_bytes`.

    Returns:
        (sha256_hex, reconstructed_delta_dict_or_None)
    """
    budget = int(max_update_bytes)
    entry_cap = int(max_total_entries)
    if budget <= 0:
        raise ValueError(f"max_update_bytes must be > 0, got {budget}")
    if entry_cap < 0:
        raise ValueError(f"max_total_entries must be >= 0, got {entry_cap}")
    fixed_dtype = _parse_dtype_option(dtype)
    if int(scale_block) < 1:
        raise ValueError(f"scale_block must be >= 1, got {scale_block}")

    specs, schema_sha = _model_specs_and_sha(model_config)
    for name, _, _ in specs:
        if name not in delta_state:
            raise KeyError(f"Missing tensor {name!r} in delta_state")

    nnz_total = 0
    global_max_abs = 0.0
    global_min_pos = float("inf")
    for name, _, numel in specs:
        arr = (
            delta_state[name]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .numpy()
            .reshape(-1)
        )
        if arr.size != numel:
            raise ValueError(
                f"Tensor {name!r} numel mismatch: expected {numel}, got {arr.size}"
            )
        ab = np.abs(arr)
        valid = np.isfinite(arr) & (ab > np.float32(0.0))
        cnt = int(np.count_nonzero(valid))
        if cnt > 0:
            nnz_total += cnt
            v = ab[valid]
            t_max = float(v.max())
            t_min = float(v.min())
            if t_max > global_max_abs:
                global_max_abs = t_max
            if t_min < global_min_pos:
                global_min_pos = t_min

    cached_abs: Optional[np.ndarray] = None
    if 0 < nnz_total <= _DIRECT_TOPK_MAX_NNZ:
        cached_abs = np.empty(nnz_total, dtype=np.float32)
        pos = 0
        for name, _, _ in specs:
            arr = (
                delta_state[name]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .numpy()
                .reshape(-1)
            )
            ab = np.abs(arr)
            valid = np.isfinite(arr) & (ab > np.float32(0.0))
            v = ab[valid]
            if v.size > 0:
                cached_abs[pos : pos + v.size] = v
                pos += v.size

    def _encode_k(
        k_val: int, want_recon: bool
    ) -> tuple[bytes, int, Optional[dict[str, torch.Tensor]]]:
        return _build_teu2_bytes_for_k(
            delta_state,
            specs,
            schema_sha,
            k_val,
            nnz_total,
            global_min_pos,
            global_max_abs,
            cached_abs,
            fixed_dtype=fixed_dtype,
            scale_block=int(scale_block),
            zstd_level=int(zstd_level),
            base_head_seq=int(base_head_seq),
            max_total_entries=entry_cap,
            return_reconstructed=want_recon,
        )

    def _fits(raw_bytes: bytes, total_ent: int) -> bool:
        return len(raw_bytes) <= budget and total_ent <= entry_cap

    max_k = min(nnz_total, entry_cap)
    best_bytes: Optional[bytes] = None
    best_recon: Optional[dict[str, torch.Tensor]] = None
    best_k = -1

    if max_k == 0:
        cand_bytes, cand_ent, cand_recon = _encode_k(0, return_reconstructed)
        if not _fits(cand_bytes, cand_ent):
            raise ValueError(
                f"max_update_bytes ({budget}) is smaller than empty TEU2 file ({len(cand_bytes)} bytes)"
            )
        best_bytes, best_recon, best_k = cand_bytes, cand_recon, 0
    else:
        if max_k <= budget * 4:
            cand_bytes, cand_ent, cand_recon = _encode_k(max_k, return_reconstructed)
            if _fits(cand_bytes, cand_ent):
                best_bytes, best_recon, best_k = cand_bytes, cand_recon, max_k

        if best_bytes is None:
            hi = min(max_k, max(1, budget * 2))
            lo = 0

            empty_bytes, empty_ent, _ = _encode_k(0, False)
            if not _fits(empty_bytes, empty_ent):
                raise ValueError(
                    f"max_update_bytes ({budget}) is smaller than empty TEU2 file ({len(empty_bytes)} bytes)"
                )
            best_bytes = empty_bytes
            best_k = 0

            est = min(hi, max(1, int(budget // 3)))
            est_bytes, est_ent, _ = _encode_k(est, False)
            if _fits(est_bytes, est_ent):
                lo = est
                best_bytes = est_bytes
                best_k = est
                while hi < max_k:
                    hi_bytes, hi_ent, _ = _encode_k(hi, False)
                    if _fits(hi_bytes, hi_ent):
                        lo = hi
                        best_bytes = hi_bytes
                        best_k = hi
                        hi = min(max_k, hi * 2)
                    else:
                        break
            else:
                hi = est

            for _ in range(18):
                if hi - lo <= max(1, hi // 100):
                    break
                mid = (lo + hi + 1) // 2
                if mid == lo or mid == hi:
                    break
                mid_bytes, mid_ent, _ = _encode_k(mid, False)
                if _fits(mid_bytes, mid_ent):
                    lo = mid
                    best_bytes = mid_bytes
                    best_k = mid
                else:
                    hi = mid - 1

            if return_reconstructed:
                best_bytes, _, best_recon = _encode_k(best_k, True)

    assert best_bytes is not None
    assert len(best_bytes) <= budget

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_suffix(out.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "wb") as f:
        f.write(best_bytes)
    os.replace(tmp_path, out)

    sha256_hex = hashlib.sha256(best_bytes).hexdigest()
    return sha256_hex, best_recon


def inspect_teu2_sections(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
) -> tuple[TEU2Header, list[dict[str, int]]]:
    """Return (header, section_summaries) for a validated TEU2 file without decoding values."""
    with _open_decompressed_teu2(
        path,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
    ) as raw:
        header, sections, _ = _parse_and_validate_payload(
            raw,
            model_config,
            max_total_entries=max_total_entries,
            validate_values=False,
        )
        summaries = [
            {
                "tensor_id": int(s.tensor_id),
                "dtype": int(s.dtype),
                "index_mode": int(s.index_mode),
                "n_entries": int(s.n_entries),
                "scale_block": int(s.scale_block),
            }
            for s in sections
        ]
        return header, summaries


def detect_teu2_fragment(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
) -> Optional[Any]:
    """Return the matched FragmentSpec if path is a valid dense single-fragment TEU2 update, else None."""
    from teutonic_m1.stream.fragments import get_fragments

    p = Path(path)
    with p.open("rb") as f:
        magic = f.read(4)
    if magic != ZSTD_MAGIC:
        return None
    _hdr, summaries = inspect_teu2_sections(
        p,
        model_config,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
        max_total_entries=max_total_entries,
    )
    if not summaries:
        return None
    if any(s["index_mode"] != TEU2_INDEX_DENSE for s in summaries):
        return None
    partition = get_fragments(model_config)
    return partition.match_tensor_ids([s["tensor_id"] for s in summaries])



def _quantize_int4_block_gpu(
    tensor: torch.Tensor,
    *,
    scale_block: int = DEFAULT_TEU2_INT4_SCALE_BLOCK,
    device: str = "cuda",
) -> tuple[bytes, bytes]:
    """GPU-accelerated int4-block quantization + offset-binary nibble packing.

    Matches CPU _quantize_values(..., TEU2_DTYPE_INT4_BLOCK) bit-for-bit on finite values.
    """
    sb = max(1, int(scale_block))
    flat = tensor.detach().to(device=device, dtype=torch.float32).reshape(-1)
    n = int(flat.numel())
    n_scales = (n + sb - 1) // sb
    pad = n_scales * sb - n
    if pad > 0:
        padded = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)])
    else:
        padded = flat
    mat = padded.view(n_scales, sb)
    max_abs = mat.abs().amax(dim=1)
    sc = max_abs / 7.0
    bad = (~torch.isfinite(sc)) | (sc <= 0.0)
    if torch.any(bad):
        sc = torch.where(bad, max_abs, sc)
    valid = torch.isfinite(sc) & (sc > 0.0)
    scales_safe = torch.where(valid, sc, torch.zeros_like(sc))
    inv_sc = torch.where(valid, 1.0 / torch.where(valid, scales_safe, torch.ones_like(scales_safe)), torch.zeros_like(scales_safe))
    q = torch.clamp(torch.round(mat * inv_sc[:, None]), -7.0, 7.0).to(torch.int16).reshape(-1)[:n]
    u = (q + 8).to(torch.uint8)
    if (n & 1) == 1:
        u_pad = torch.cat([u, torch.zeros(1, dtype=torch.uint8, device=u.device)])
        packed = (u_pad[0::2] & 0x0F) | ((u_pad[1::2] & 0x0F) << 4)
        # Ensure high nibble of last byte is strictly 0
        packed[-1] = u[-1] & 0x0F
    else:
        packed = (u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)

    scales_np = scales_safe.to(device="cpu", dtype=torch.float32).numpy().astype("<f4", copy=False)
    packed_bytes = packed.to(device="cpu").numpy().tobytes()
    scale_hdr = struct.pack("<I", sb) + scales_np.tobytes()
    return scale_hdr, packed_bytes


def encode_fragment_teu2(
    delta_state: Mapping[str, Union[torch.Tensor, np.ndarray]],
    fragment_key: Union[int, str],
    model_config: Any,
    out_path: Union[str, Path],
    *,
    base_head_seq: int = 0,
    dtype: str = "int4-block",
    scale_block: Optional[int] = None,
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    zstd_threads: int = -1,
    encode_device: Optional[str] = None,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    residual_out: Optional[dict[str, torch.Tensor]] = None,
) -> dict[str, Any]:
    """Encode a dense single-fragment TEU2 update (Streaming-DiLoCo).

    Streams sections directly into a single-frame zstd compressor so peak RAM stays bounded
    even for 5B-parameter fragments (~2.7 GB uncompressed -> ~2.0-2.5 GB compressed).
    """
    from teutonic_m1.stream.fragments import get_fragments

    partition = get_fragments(model_config)
    frag = partition.get(fragment_key)
    dt = _parse_dtype_option(dtype)
    if dt is None:
        dt = TEU2_DTYPE_INT4_BLOCK
    sb = int(scale_block) if scale_block is not None else (
        DEFAULT_TEU2_INT4_SCALE_BLOCK if dt == TEU2_DTYPE_INT4_BLOCK else DEFAULT_TEU2_SCALE_BLOCK
    )

    specs, schema_sha = _model_specs_and_sha(model_config)
    total_entries = int(frag.num_params)
    hdr_bytes = pack_teu2_header(
        num_tensors=len(specs),
        num_sections=frag.num_tensors,
        total_entries=total_entries,
        model_schema_sha256=schema_sha,
        base_head_seq=base_head_seq,
        flags=0,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")

    cctx = zstd.ZstdCompressor(level=int(zstd_level), threads=int(zstd_threads))
    use_gpu_int4 = (
        dt == TEU2_DTYPE_INT4_BLOCK
        and residual_out is None
        and (
            (encode_device is not None and str(encode_device).startswith("cuda"))
            or (encode_device is None and torch.cuda.is_available())
        )
    )
    gpu_dev = str(encode_device) if (encode_device and str(encode_device).startswith("cuda")) else "cuda"
    sha = hashlib.sha256()

    class _HashWriter:
        def __init__(self, fh: Any) -> None:
            self._fh = fh
            self.written = 0

        def write(self, data: bytes) -> int:
            self._fh.write(data)
            sha.update(data)
            self.written += len(data)
            return len(data)

        def flush(self) -> None:
            self._fh.flush()

    with tmp_out.open("wb") as raw_fh:
        hw = _HashWriter(raw_fh)
        with cctx.stream_writer(hw, closefd=False) as zw:
            zw.write(hdr_bytes)
            for tid in frag.tensor_ids:
                t_name, t_shape, numel = specs[tid]
                if use_gpu_int4:
                    if t_name in delta_state:
                        arr = delta_state[t_name]
                        ten = arr if isinstance(arr, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
                        if int(ten.numel()) != numel:
                            raise ValueError(f"Delta tensor {t_name!r} has {int(ten.numel())} elems != expected {numel}")
                        scale_hdr, val_bytes = _quantize_int4_block_gpu(ten, scale_block=sb, device=gpu_dev)
                    else:
                        scale_hdr, val_bytes = _quantize_int4_block_gpu(torch.zeros(numel, dtype=torch.float32), scale_block=sb, device=gpu_dev)
                    decoded = None
                else:
                    if t_name in delta_state:
                        arr = delta_state[t_name]
                        if isinstance(arr, torch.Tensor):
                            vals = arr.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().reshape(-1)
                        else:
                            vals = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
                        if vals.size != numel:
                            raise ValueError(f"Delta tensor {t_name!r} has {vals.size} elems != expected {numel}")
                    else:
                        vals = np.zeros(numel, dtype=np.float32)
                    scale_hdr, val_bytes, decoded, _nz = _quantize_values(vals, dt, scale_block=sb)
                sec_prefix = TEU2_SECTION_PREFIX_STRUCT.pack(
                    int(tid), int(dt), TEU2_INDEX_DENSE, 0, int(numel)
                )
                zw.write(sec_prefix)
                if scale_hdr:
                    zw.write(scale_hdr)
                zw.write(val_bytes)
                if residual_out is not None and decoded is not None:
                    residual_out[t_name] = torch.from_numpy((vals - decoded).reshape(t_shape).copy())

    file_size = hw.written
    if file_size > int(max_update_bytes):
        tmp_out.unlink(missing_ok=True)
        raise TEUValidationError(
            f"Encoded fragment {frag.name!r} size ({file_size}) exceeds max_update_bytes ({int(max_update_bytes)})"
        )
    os.replace(tmp_out, out)
    return {
        "format": "teu2",
        "fragment_id": frag.fragment_id,
        "fragment_name": frag.name,
        "dtype": dtype,
        "scale_block": sb,
        "num_sections": frag.num_tensors,
        "total_entries": total_entries,
        "file_bytes": file_size,
        "sha256_hex": sha.hexdigest(),
    }



# ---------------------------------------------------------------------------
# Run 5: Full-Model 10% Sparse Chunk-Bitmap + Int4 Validator & Encoder
# ---------------------------------------------------------------------------

def _section_has_nonzero_chunk_bitmap(
    raw: Union[bytes, bytearray, memoryview, mmap.mmap],
    sec: _TEU2SectionSlice,
    numel: int,
) -> bool:
    """Return True iff at least one decoded entry in this chunk-bitmap section is non-zero."""
    scales = np.frombuffer(raw, dtype="<f4", count=sec.n_scales, offset=sec.scales_offset)
    if not bool(np.any(scales > np.float32(0.0))):
        return False
    bitmap_bytes = (numel + 7) // 8
    bm = np.frombuffer(raw, dtype=np.uint8, count=bitmap_bytes, offset=sec.indices_offset)
    pops = _chunk_bitmap_popcounts(bm, numel, sec.scale_block)
    del bm
    val_pos = 0
    chunk_batch = 4096
    for c0 in range(0, sec.n_scales, chunk_batch):
        c1 = min(sec.n_scales, c0 + chunk_batch)
        bp = pops[c0:c1]
        cnt = int(bp.sum(dtype=np.int64))
        if cnt == 0:
            continue
        sc_slice = scales[c0:c1]
        if bool(np.any((sc_slice > np.float32(0.0)) & (bp > 0))):
            q = _decode_int4_nibbles(raw, sec.values_offset, val_pos, cnt)
            sc_rep = np.repeat(sc_slice, bp)
            if bool(np.any((q != 0) & (sc_rep > np.float32(0.0)))):
                return True
        val_pos += cnt
    return False


def validate_teu2_sparse_full_model(
    path: Union[str, Path],
    model_config: Any,
    *,
    chunk_size: int = DEFAULT_SPARSE_CHUNK_SIZE,
    max_k_per_chunk: int = DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    min_tensor_coverage: float = DEFAULT_SPARSE_MIN_TENSOR_COVERAGE,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    max_workers: int = 8,
) -> tuple[bool, Optional[str], dict[str, Any]]:
    """Validate Run 5 full-model 10% sparse policy deterministically before GPU eval.

    Checks:
      1. File is valid TEU2 (zstd) with all sections using TEU2_INDEX_CHUNK_BITMAP (3)
         and TEU2_DTYPE_INT4_BLOCK (4) with scale_block == chunk_size (4096).
      2. Every chunk popcount <= max_k_for_chunk_len(chunk_len, max_k=max_k_per_chunk).
      3. At least ceil(min_tensor_coverage * num_tensors) canonical tensors have at least
         one genuinely non-zero decoded entry (blocks lm_head-only and zero-scale spoofing).
    """
    p = Path(path)
    with p.open("rb") as fh:
        magic = fh.read(4)
    if magic == b"TEU1":
        return False, "sparse_full_model_required_teu1_rejected", {}
    if magic != ZSTD_MAGIC:
        return False, "sparse_full_model_required_invalid_layout", {}

    try:
        with _open_decompressed_teu2(
            p,
            max_update_bytes=max_update_bytes,
            max_decompressed_bytes=max_decompressed_bytes,
        ) as raw:
            header, sections, specs = _parse_and_validate_payload(
                raw,
                model_config,
                max_total_entries=max_total_entries,
                validate_values=True,
                max_k_per_chunk=int(max_k_per_chunk),
            )
            num_tensors = len(specs)
            min_required = int(math.ceil(float(min_tensor_coverage) * num_tensors))
            if not sections:
                return False, "sparse_full_model_insufficient_coverage", {
                    "nonzero_tensors": 0,
                    "required_tensors": min_required,
                    "num_tensors": num_tensors,
                }
            for sec in sections:
                if sec.index_mode != TEU2_INDEX_CHUNK_BITMAP or sec.dtype != TEU2_DTYPE_INT4_BLOCK:
                    return False, "sparse_full_model_required_invalid_layout", {
                        "tensor_id": sec.tensor_id,
                        "index_mode": sec.index_mode,
                        "dtype": sec.dtype,
                    }
                if sec.scale_block != int(chunk_size):
                    return False, "sparse_full_model_invalid_chunk_size", {
                        "tensor_id": sec.tensor_id,
                        "scale_block": sec.scale_block,
                        "expected_chunk_size": int(chunk_size),
                    }
            if len(sections) < min_required:
                return False, "sparse_full_model_insufficient_coverage", {
                    "present_tensors": len(sections),
                    "required_tensors": min_required,
                    "num_tensors": num_tensors,
                }

            workers = min(max(1, int(max_workers)), len(sections))
            if workers > 1 and len(sections) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    nz_flags = list(
                        pool.map(
                            lambda s: _section_has_nonzero_chunk_bitmap(raw, s, specs[s.tensor_id][2]),
                            sections,
                        )
                    )
            else:
                nz_flags = [
                    _section_has_nonzero_chunk_bitmap(raw, s, specs[s.tensor_id][2])
                    for s in sections
                ]
            nonzero_tensors = sum(1 for ok in nz_flags if ok)
            stats = {
                "num_sections": len(sections),
                "nonzero_tensors": nonzero_tensors,
                "required_tensors": min_required,
                "num_tensors": num_tensors,
                "total_entries": int(header.total_entries),
                "chunk_size": int(chunk_size),
                "max_k_per_chunk": int(max_k_per_chunk),
            }
            if nonzero_tensors < min_required:
                return False, "sparse_full_model_insufficient_coverage", stats
            return True, None, stats
    except TEUValidationError as exc:
        msg = str(exc)
        if "popcount" in msg.lower():
            return False, "sparse_full_model_popcount_exceeded", {"error": msg}
        return False, "sparse_full_model_required_invalid_layout", {"error": msg}


def _encode_chunk_bitmap_tensor(
    delta: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_SPARSE_CHUNK_SIZE,
    max_k_per_chunk: int = DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    return_reconstructed: bool = False,
) -> tuple[int, bytes, bytes, bytes, Optional[torch.Tensor]]:
    """Quantize a single tensor to per-chunk top-k 1-bit bitmap + packed signed int4.

    Supports both CUDA and CPU input tensors (uses GPU topk when delta is on CUDA).
    Returns: (n_entries, scales_bytes, bitmap_bytes, packed_values_bytes, reconstructed_or_None)
    """
    orig_shape = delta.shape
    flat = delta.detach().to(dtype=torch.float32).reshape(-1)
    numel = int(flat.numel())
    if numel == 0:
        return 0, b"", b"", b"", (torch.zeros(orig_shape, dtype=torch.float32) if return_reconstructed else None)

    sb = int(chunk_size)
    full_chunks = numel // sb
    rem = numel - full_chunks * sb
    n_chunks = full_chunks + (1 if rem > 0 else 0)
    scales_np = np.zeros(n_chunks, dtype="<f4")
    bitmap_bytes_len = (numel + 7) // 8
    bm_parts: list[np.ndarray] = []
    q_parts: list[np.ndarray] = []
    recon_flat = np.zeros(numel, dtype=np.float32) if return_reconstructed else None

    use_cuda = flat.is_cuda

    # Process full chunks in bounded batches to keep peak GPU/CPU RAM modest
    batch_chunks = 4096 if use_cuda else 2048
    k_full = max_k_for_chunk_len(sb, max_k=max_k_per_chunk, chunk_size=sb)

    for c0 in range(0, full_chunks, batch_chunks):
        c1 = min(full_chunks, c0 + batch_chunks)
        nb = c1 - c0
        mat_t = flat[c0 * sb : c1 * sb].reshape(nb, sb)
        if use_cuda:
            abs_t = mat_t.abs()
            top_abs, top_idx = torch.topk(abs_t, k=k_full, dim=1, largest=True, sorted=False)
            nz_mask_top = top_abs > 0.0
            mask_t = torch.zeros((nb, sb), dtype=torch.bool, device=flat.device)
            mask_t.scatter_(1, top_idx, nz_mask_top)
            # Per-chunk max_abs over selected entries (equals max of top_abs)
            max_abs_t = top_abs.max(dim=1).values
            sc_t = max_abs_t / 7.0
            bad = (~torch.isfinite(sc_t)) | (sc_t <= 0.0)
            sc_t = torch.where(bad, max_abs_t, sc_t)
            valid = torch.isfinite(sc_t) & (sc_t > 0.0)
            sc_t = torch.where(valid, sc_t, torch.zeros_like(sc_t))
            safe_sc = torch.where(valid, sc_t, torch.ones_like(sc_t))
            # Extract active values in ascending index order
            active_vals = mat_t[mask_t]
            pops_t = mask_t.sum(dim=1)
            active_sc = torch.repeat_interleave(safe_sc, pops_t)
            q_t = torch.clamp(torch.round(active_vals / active_sc), -7.0, 7.0).to(torch.int8)
            scales_np[c0:c1] = sc_t.detach().cpu().numpy().astype("<f4")
            mask_np = mask_t.detach().cpu().numpy()
            q_np = q_t.detach().cpu().numpy()
            if recon_flat is not None:
                dec_t = (q_t.to(torch.float32) * active_sc)
                rec_mat = torch.zeros((nb, sb), dtype=torch.float32, device=flat.device)
                rec_mat[mask_t] = dec_t
                recon_flat[c0 * sb : c1 * sb] = rec_mat.reshape(-1).detach().cpu().numpy()
        else:
            mat_np = mat_t.numpy()
            abs_np = np.abs(mat_np)
            if k_full >= sb:
                mask_np = abs_np > np.float32(0.0)
            else:
                part_idx = np.argpartition(abs_np, sb - k_full, axis=1)[:, sb - k_full :]
                part_abs = np.take_along_axis(abs_np, part_idx, axis=1)
                mask_np = np.zeros((nb, sb), dtype=bool)
                rows = np.arange(nb)[:, None]
                mask_np[rows, part_idx] = part_abs > np.float32(0.0)
            max_abs_np = np.max(np.where(mask_np, abs_np, np.float32(0.0)), axis=1).astype(np.float32)
            sc_np = (max_abs_np / np.float32(7.0)).astype(np.float32)
            bad = (~np.isfinite(sc_np)) | (sc_np <= np.float32(0.0))
            if np.any(bad):
                sc_np = np.where(bad, max_abs_np, sc_np)
            valid = np.isfinite(sc_np) & (sc_np > np.float32(0.0))
            sc_np = np.where(valid, sc_np, np.float32(0.0))
            scales_np[c0:c1] = sc_np
            safe_sc = np.where(valid, sc_np, np.float32(1.0))
            pops_np = mask_np.sum(axis=1, dtype=np.int64)
            active_vals = mat_np[mask_np]
            active_sc = np.repeat(safe_sc, pops_np)
            q_np = np.clip(np.rint(active_vals / active_sc), -7.0, 7.0).astype(np.int8)
            if recon_flat is not None:
                rec_mat = np.zeros((nb, sb), dtype=np.float32)
                rec_mat[mask_np] = (q_np.astype(np.float32) * active_sc).astype(np.float32)
                recon_flat[c0 * sb : c1 * sb] = rec_mat.reshape(-1)

        if (sb & 7) == 0:
            bm_parts.append(np.packbits(mask_np.reshape(-1), bitorder="little"))
        else:
            bm_parts.append(mask_np.reshape(-1))
        if q_np.size > 0:
            q_parts.append(q_np)

    if rem > 0:
        tail_np = flat[full_chunks * sb :].detach().cpu().numpy()
        abs_t = np.abs(tail_np)
        k_tail = max_k_for_chunk_len(rem, max_k=max_k_per_chunk, chunk_size=sb)
        if k_tail >= rem:
            mask_t = abs_t > np.float32(0.0)
        else:
            pidx = np.argpartition(abs_t, rem - k_tail)[rem - k_tail :]
            mask_t = np.zeros(rem, dtype=bool)
            mask_t[pidx] = abs_t[pidx] > np.float32(0.0)
        active_vals = tail_np[mask_t]
        if active_vals.size > 0:
            max_abs_r = float(np.max(np.abs(active_vals)))
            sc_r = np.float32(max_abs_r / 7.0)
            if not np.isfinite(sc_r) or sc_r <= np.float32(0.0):
                sc_r = np.float32(max_abs_r)
            if np.isfinite(sc_r) and sc_r > np.float32(0.0):
                scales_np[-1] = sc_r
                q_t = np.clip(np.rint(active_vals / sc_r), -7.0, 7.0).astype(np.int8)
                q_parts.append(q_t)
                if recon_flat is not None:
                    rec_tail = np.zeros(rem, dtype=np.float32)
                    rec_tail[mask_t] = (q_t.astype(np.float32) * sc_r).astype(np.float32)
                    recon_flat[full_chunks * sb :] = rec_tail
            else:
                mask_t[:] = False
        if (sb & 7) == 0:
            bm_parts.append(np.packbits(mask_t, bitorder="little"))
        else:
            bm_parts.append(mask_t)

    if (sb & 7) == 0:
        bitmap_arr = np.concatenate(bm_parts) if len(bm_parts) > 1 else (bm_parts[0] if bm_parts else np.zeros(0, dtype=np.uint8))
    else:
        full_mask = np.concatenate(bm_parts) if len(bm_parts) > 1 else (bm_parts[0] if bm_parts else np.zeros(0, dtype=bool))
        bitmap_arr = np.packbits(full_mask, bitorder="little")
    assert bitmap_arr.size == bitmap_bytes_len

    q_all = np.concatenate(q_parts) if len(q_parts) > 1 else (q_parts[0] if q_parts else np.empty(0, dtype=np.int8))
    n_entries = int(q_all.size)
    if n_entries == 0:
        return 0, b"", b"", b"", (torch.zeros(orig_shape, dtype=torch.float32) if return_reconstructed else None)

    u = (q_all.astype(np.int16) + np.int16(8)).astype(np.uint8)
    n_val_bytes = (n_entries + 1) // 2
    packed = np.zeros(n_val_bytes, dtype=np.uint8)
    packed[:] = u[0::2] & np.uint8(0x0F)
    if n_entries >= 2:
        packed[: n_entries // 2] |= (u[1::2] & np.uint8(0x0F)) << np.uint8(4)

    recon_tensor = (
        torch.from_numpy(recon_flat.reshape(orig_shape).copy()) if recon_flat is not None else None
    )
    return n_entries, scales_np.tobytes(), bitmap_arr.tobytes(), packed.tobytes(), recon_tensor


def encode_sparse_bitmap_teu2(
    deltas: Mapping[str, torch.Tensor],
    model_config: Any,
    out_path: Union[str, Path],
    *,
    chunk_size: int = DEFAULT_SPARSE_CHUNK_SIZE,
    max_k_per_chunk: int = DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    zstd_level: int = 1,
    zstd_threads: int = 8,
    base_head_seq: int = 0,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    return_reconstructed: bool = False,
) -> tuple[str, Optional[dict[str, torch.Tensor]], dict[str, Any]]:
    """Encode a full-model 10% sparse update into Run 5 TEU2 chunk-bitmap + int4 format.

    Returns:
        (sha256_hex, reconstructed_dict_or_None, stats_dict)
    """
    specs, schema_sha = _model_specs_and_sha(model_config)
    sb = int(chunk_size)
    if sb <= 0:
        raise ValueError(f"chunk_size must be positive, got {sb}")

    reconstructed: Optional[dict[str, torch.Tensor]] = {} if return_reconstructed else None
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")

    # Two-pass or temp-buffered streaming so header has exact num_sections & total_entries
    # without holding the full 6.2 GB decompressed payload in RAM.
    encoded_sections: list[tuple[int, int, bytes, bytes, bytes]] = []
    # To avoid holding 6.2 GB in RAM during 35B encoding, spool sections to a temp file on disk
    # while counting num_sections & total_entries, then stream header + spool into zstd.
    num_sections = 0
    total_entries = 0

    with tempfile.TemporaryFile(dir=str(out.parent)) as spool:
        for tid, (t_name, t_shape, numel) in enumerate(specs):
            t_delta = deltas.get(t_name)
            if t_delta is None:
                if reconstructed is not None:
                    reconstructed[t_name] = torch.zeros(t_shape, dtype=torch.float32)
                continue
            n_ent, sc_bytes, bm_bytes, val_bytes, rec_t = _encode_chunk_bitmap_tensor(
                t_delta,
                chunk_size=sb,
                max_k_per_chunk=int(max_k_per_chunk),
                return_reconstructed=return_reconstructed,
            )
            if reconstructed is not None:
                reconstructed[t_name] = (
                    rec_t if rec_t is not None else torch.zeros(t_shape, dtype=torch.float32)
                )
            if n_ent == 0:
                continue
            num_sections += 1
            total_entries += n_ent
            spool.write(
                TEU2_SECTION_PREFIX_STRUCT.pack(
                    int(tid), TEU2_DTYPE_INT4_BLOCK, TEU2_INDEX_CHUNK_BITMAP, 0, int(n_ent)
                )
            )
            spool.write(struct.pack("<I", sb))
            spool.write(sc_bytes)
            spool.write(bm_bytes)
            spool.write(val_bytes)

        spool.flush()
        spool_size = spool.tell()
        spool.seek(0)

        header = pack_teu2_header(
            num_tensors=len(specs),
            num_sections=num_sections,
            total_entries=total_entries,
            model_schema_sha256=schema_sha,
            base_head_seq=int(base_head_seq),
        )

        sha = hashlib.sha256()

        class _HashWriter:
            def __init__(self, f: Any) -> None:
                self._f = f
                self.written = 0

            def write(self, data: bytes) -> int:
                sha.update(data)
                n = self._f.write(data)
                self.written += n
                return n

            def flush(self) -> None:
                self._f.flush()

        cctx = zstd.ZstdCompressor(level=int(zstd_level), threads=int(zstd_threads))
        with tmp_out.open("wb") as raw_f:
            hw = _HashWriter(raw_f)
            with cctx.stream_writer(hw, closefd=False) as zw:
                zw.write(header)
                buf_sz = 16 * 1024 * 1024
                while True:
                    chunk = spool.read(buf_sz)
                    if not chunk:
                        break
                    zw.write(chunk)

    file_size = hw.written
    if file_size > int(max_update_bytes):
        tmp_out.unlink(missing_ok=True)
        raise TEUValidationError(
            f"Encoded sparse-bitmap update size ({file_size}) exceeds max_update_bytes ({int(max_update_bytes)})"
        )
    os.replace(tmp_out, out)
    stats = {
        "format": "teu2",
        "mode": "sparse_10pct_v1",
        "dtype": "int4-block",
        "index_mode": TEU2_INDEX_CHUNK_BITMAP,
        "chunk_size": sb,
        "max_k_per_chunk": int(max_k_per_chunk),
        "num_sections": num_sections,
        "total_entries": total_entries,
        "decompressed_bytes": TEU2_HEADER_SIZE + spool_size,
        "file_bytes": file_size,
        "sha256_hex": sha.hexdigest(),
    }
    return sha.hexdigest(), reconstructed, stats
