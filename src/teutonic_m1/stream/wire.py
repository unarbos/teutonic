"""Deterministic chunked top-k sparse delta binary wire format (.teu).

Implements Section 3 of docs/ASYNC_STREAM_SPEC.md:
- Fixed-size binary layout: 128-byte LE header + total_chunks * bytes_per_chunk body.
- Per-chunk: float32 scale (4B) + packed 12-bit indices ((12*k)//8 B) + int8 values (k B).
- Elementwise-only float32 decode with strictly unique active indices per chunk,
  guaranteeing bit-exact determinism across single/multi-threaded CPU and CUDA.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch

from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_TOTAL_ENTRIES,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_TOP_K,
    TEU_HEADER_SIZE,
    TEU_MAGIC,
    TEU_VERSION,
    ZSTD_MAGIC,
)
from teutonic_m1.stream.teu2 import (
    TEU2Header,
    TEUValidationError,
    apply_teu2_to_state,
    compute_teu2_tensor_delta_norms,
    decompress_teu2_file,
    detect_teu2_fragment,
    encode_fragment_teu2,
    encode_sparse_bitmap_teu2,
    encode_teu2,
    max_k_for_chunk_len,
    validate_teu2_sparse_full_model,
    inspect_teu2_sections,
    pack_teu2_header,
    parse_teu2_header,
    read_teu2_header,
    validate_teu2_file,
)

HEADER_STRUCT = struct.Struct("<4sHHIHHQ32sQ64s")
assert HEADER_STRUCT.size == TEU_HEADER_SIZE


@dataclass(frozen=True)
class TensorChunkLayout:
    """Chunk geometry for one canonical tensor in a .teu file."""

    index: int
    name: str
    shape: tuple[int, ...]
    numel: int
    n_chunks: int
    chunk_offset: int
    last_chunk_len: int


@dataclass(frozen=True)
class CanonicalSchema:
    """Canonical tensor order and chunk layout derived from a LoopedQwenConfig."""

    chunk_size: int
    k: int
    bytes_per_chunk: int
    packed_idx_bytes: int
    tensors: tuple[TensorChunkLayout, ...]
    total_chunks: int
    total_params: int
    expected_file_size: int
    model_schema_sha256: bytes

    @property
    def num_tensors(self) -> int:
        return len(self.tensors)

    @property
    def model_schema_sha256_hex(self) -> str:
        return self.model_schema_sha256.hex()


@dataclass(frozen=True)
class TEUHeader:
    """Parsed 128-byte .teu binary header."""

    magic: bytes
    version: int
    flags: int
    chunk_size: int
    k: int
    num_tensors: int
    total_chunks: int
    model_schema_sha256: bytes
    base_head_seq: int
    reserved: bytes


def float32_to_hex(value: float) -> str:
    """Encode a Python/NumPy float as an exact 8-char IEEE-754 big-endian float32 hex string."""
    f32 = float(np.float32(value))
    return struct.pack(">f", f32).hex()


def hex_to_float32(hex_str: str) -> np.float32:
    """Decode an 8-char IEEE-754 big-endian float32 hex string back to exact np.float32."""
    raw = bytes.fromhex(hex_str)
    if len(raw) != 4:
        raise ValueError(f"Expected 4 bytes (8 hex chars) for float32, got {len(raw)} bytes")
    return np.float32(struct.unpack(">f", raw)[0])


def _validate_chunk_params(chunk_size: int, k: int) -> None:
    if not (1 <= chunk_size <= 4096):
        raise ValueError(f"chunk_size must be in 1..4096 (12-bit index), got {chunk_size}")
    if k < 2 or k > chunk_size or (k % 2) != 0:
        raise ValueError(
            f"k must be even and in 2..chunk_size ({chunk_size}), got {k}"
        )


def build_canonical_schema(
    model_config: Any,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    k: int = DEFAULT_TOP_K,
) -> CanonicalSchema:
    """Build the canonical tensor & chunk layout matching _iter_parameter_specs(model_config)."""
    _validate_chunk_params(int(chunk_size), int(k))
    chunk_size = int(chunk_size)
    k = int(k)
    packed_idx_bytes = (k * 12) // 8
    bytes_per_chunk = 4 + packed_idx_bytes + k

    raw_specs = [(name, tuple(int(d) for d in shape)) for name, shape, _ in _iter_parameter_specs(model_config)]
    schema_json = json.dumps(
        [[name, list(shape)] for name, shape in raw_specs],
        separators=(",", ":"),
    ).encode("utf-8")
    schema_sha = hashlib.sha256(schema_json).digest()

    layouts: list[TensorChunkLayout] = []
    chunk_offset = 0
    total_params = 0
    for idx, (name, shape) in enumerate(raw_specs):
        numel = math.prod(shape)
        n_chunks = (numel + chunk_size - 1) // chunk_size
        last_len = numel - (n_chunks - 1) * chunk_size
        layouts.append(
            TensorChunkLayout(
                index=idx,
                name=name,
                shape=shape,
                numel=numel,
                n_chunks=n_chunks,
                chunk_offset=chunk_offset,
                last_chunk_len=last_len,
            )
        )
        chunk_offset += n_chunks
        total_params += numel

    expected_file_size = TEU_HEADER_SIZE + chunk_offset * bytes_per_chunk
    return CanonicalSchema(
        chunk_size=chunk_size,
        k=k,
        bytes_per_chunk=bytes_per_chunk,
        packed_idx_bytes=packed_idx_bytes,
        tensors=tuple(layouts),
        total_chunks=chunk_offset,
        total_params=total_params,
        expected_file_size=expected_file_size,
        model_schema_sha256=schema_sha,
    )


def pack_12bit_indices(indices: np.ndarray) -> np.ndarray:
    """Pack [N, k] uint16 indices (0..4095, k even) into [N, 3*k//2] uint8 array (LE pairs)."""
    arr = np.asarray(indices, dtype=np.uint16)
    if arr.ndim != 2 or (arr.shape[1] % 2) != 0:
        raise ValueError(f"Expected 2D array with even k, got shape {arr.shape}")
    n, k = arr.shape
    pairs = arr.reshape(n, k // 2, 2)
    i0 = pairs[:, :, 0]
    i1 = pairs[:, :, 1]
    b0 = (i0 & 0xFF).astype(np.uint8)
    b1 = (((i0 >> 8) & 0x0F) | ((i1 & 0x0F) << 4)).astype(np.uint8)
    b2 = ((i1 >> 4) & 0xFF).astype(np.uint8)
    out = np.empty((n, k // 2, 3), dtype=np.uint8)
    out[:, :, 0] = b0
    out[:, :, 1] = b1
    out[:, :, 2] = b2
    return out.reshape(n, (k * 3) // 2)


def unpack_12bit_indices(packed: np.ndarray, k: int) -> np.ndarray:
    """Unpack [N, 3*k//2] uint8 packed 12-bit indices into [N, k] uint16 array."""
    arr = np.asarray(packed, dtype=np.uint8)
    expected_cols = (k * 3) // 2
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(f"Expected shape [N, {expected_cols}], got {arr.shape}")
    n = arr.shape[0]
    triples = arr.reshape(n, k // 2, 3).astype(np.uint16)
    b0 = triples[:, :, 0]
    b1 = triples[:, :, 1]
    b2 = triples[:, :, 2]
    i0 = b0 | ((b1 & 0x0F) << 8)
    i1 = (b1 >> 4) | (b2 << 4)
    out = np.empty((n, k // 2, 2), dtype=np.uint16)
    out[:, :, 0] = i0
    out[:, :, 1] = i1
    return out.reshape(n, k)


def pack_teu_header(
    schema: CanonicalSchema,
    *,
    base_head_seq: int = 0,
    flags: int = 0,
) -> bytes:
    """Pack a 128-byte .teu header."""
    return HEADER_STRUCT.pack(
        TEU_MAGIC,
        TEU_VERSION,
        int(flags),
        schema.chunk_size,
        schema.k,
        schema.num_tensors,
        schema.total_chunks,
        schema.model_schema_sha256,
        int(base_head_seq),
        b"\x00" * 64,
    )


def parse_teu_header(raw_header: bytes) -> TEUHeader:
    """Parse a 128-byte .teu header."""
    if len(raw_header) != TEU_HEADER_SIZE:
        raise TEUValidationError(
            f"Header must be {TEU_HEADER_SIZE} bytes, got {len(raw_header)}"
        )
    (
        magic,
        version,
        flags,
        chunk_size,
        k,
        num_tensors,
        total_chunks,
        schema_sha,
        base_head_seq,
        reserved,
    ) = HEADER_STRUCT.unpack(raw_header)
    return TEUHeader(
        magic=magic,
        version=version,
        flags=flags,
        chunk_size=chunk_size,
        k=k,
        num_tensors=num_tensors,
        total_chunks=total_chunks,
        model_schema_sha256=schema_sha,
        base_head_seq=base_head_seq,
        reserved=reserved,
    )


def read_teu_header(path: Union[str, Path]) -> TEUHeader:
    """Read and parse the 128-byte header of a TEU1 .teu file."""
    with open(path, "rb") as f:
        raw = f.read(TEU_HEADER_SIZE)
    return parse_teu_header(raw)


def _chunk_dtype(k: int) -> np.dtype:
    packed_bytes = (k * 12) // 8
    return np.dtype(
        [
            ("scale", "<f4"),
            ("packed_idx", np.uint8, (packed_bytes,)),
            ("values", np.int8, (k,)),
        ],
        align=False,
    )


def _encode_tensor_chunks(
    tensor: torch.Tensor,
    layout: TensorChunkLayout,
    chunk_size: int,
    k: int,
    *,
    return_reconstructed: bool = False,
) -> tuple[np.ndarray, Optional[torch.Tensor]]:
    """Encode a single tensor into its structured chunk array (and optional fp32 reconstruction)."""
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().reshape(-1)
    if arr.size != layout.numel:
        raise ValueError(
            f"Tensor {layout.name!r} numel mismatch: expected {layout.numel}, got {arr.size}"
        )

    n_chunks = layout.n_chunks
    padded_len = n_chunks * chunk_size
    if padded_len == layout.numel:
        chunks = arr.reshape(n_chunks, chunk_size)
    else:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[: layout.numel] = arr
        chunks = padded.reshape(n_chunks, chunk_size)

    abs_vals = np.abs(chunks)
    # Replace non-finite values with -inf so they are never selected
    nonfinite = ~np.isfinite(chunks)
    if np.any(nonfinite):
        abs_vals = np.where(nonfinite, -np.inf, abs_vals)

    # Mask invalid tail positions in partial last chunk
    if layout.last_chunk_len < chunk_size:
        abs_vals[-1, layout.last_chunk_len :] = -np.inf

    # Select top-k positions per chunk
    if k < chunk_size:
        # argpartition is O(chunk_size) per chunk
        topk_idx = np.argpartition(abs_vals, -k, axis=1)[:, -k:]
    else:
        topk_idx = np.broadcast_to(np.arange(chunk_size, dtype=np.intp), (n_chunks, chunk_size)).copy()

    # Sort selected indices strictly ascending per chunk
    topk_idx.sort(axis=1)

    # Handle partial last chunk when last_chunk_len < k
    if layout.last_chunk_len < k:
        valid_len = layout.last_chunk_len
        last_idx = np.zeros(k, dtype=np.intp)
        last_idx[:valid_len] = np.arange(valid_len, dtype=np.intp)
        topk_idx[-1] = last_idx

    row_idx = np.arange(n_chunks)[:, None]
    selected = chunks[row_idx, topk_idx].copy()

    # Zero out non-finite or padded slots
    selected = np.where(np.isfinite(selected), selected, np.float32(0.0))
    if layout.last_chunk_len < k:
        selected[-1, layout.last_chunk_len :] = np.float32(0.0)

    max_abs = np.max(np.abs(selected), axis=1).astype(np.float32)
    nonzero_mask = np.isfinite(max_abs) & (max_abs > np.float32(0.0))

    scales = np.zeros(n_chunks, dtype=np.float32)
    scales[nonzero_mask] = (max_abs[nonzero_mask] / np.float32(127.0)).astype(np.float32)

    q_vals = np.zeros((n_chunks, k), dtype=np.int8)
    if np.any(nonzero_mask):
        scaled = selected[nonzero_mask] / scales[nonzero_mask, None]
        q_float = np.clip(np.rint(scaled), -127.0, 127.0)
        q_vals[nonzero_mask] = q_float.astype(np.int8)

    # For zero-scale chunks, set canonical sorted indices arange(min(k, chunk_len)) padded with 0
    if not np.all(nonzero_mask):
        zero_rows = np.where(~nonzero_mask)[0]
        base_idx = np.arange(k, dtype=np.intp)
        topk_idx[zero_rows] = base_idx
        if layout.last_chunk_len < k and (n_chunks - 1) in zero_rows:
            last_idx = np.zeros(k, dtype=np.intp)
            last_idx[: layout.last_chunk_len] = np.arange(layout.last_chunk_len, dtype=np.intp)
            topk_idx[-1] = last_idx

    packed = pack_12bit_indices(topk_idx.astype(np.uint16))

    out = np.empty(n_chunks, dtype=_chunk_dtype(k))
    out["scale"] = scales
    out["packed_idx"] = packed
    out["values"] = q_vals

    reconstructed: Optional[torch.Tensor] = None
    if return_reconstructed:
        recon_flat = np.zeros(layout.numel, dtype=np.float32)
        active = q_vals != 0
        if np.any(active):
            c_idx, j_idx = np.nonzero(active)
            pos = c_idx.astype(np.int64) * chunk_size + topk_idx[c_idx, j_idx].astype(np.int64)
            vals_f32 = q_vals[c_idx, j_idx].astype(np.float32) * scales[c_idx]
            recon_flat[pos] = vals_f32
        reconstructed = torch.from_numpy(recon_flat.reshape(layout.shape))

    return out, reconstructed


def encode_sparse_delta(
    delta_state: Mapping[str, torch.Tensor],
    model_config: Any,
    out_path: Union[str, Path],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    k: int = DEFAULT_TOP_K,
    base_head_seq: int = 0,
    return_reconstructed: bool = False,
) -> tuple[str, Optional[dict[str, torch.Tensor]]]:
    """Encode a full parameter-space delta dict into a .teu binary file.

    Streams tensor-by-tensor to disk to keep peak RAM low even at 35B scale.

    Returns:
        (sha256_hex, reconstructed_delta_dict_or_None)
    """
    schema = build_canonical_schema(model_config, chunk_size=chunk_size, k=k)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_suffix(out.suffix + f".tmp.{os.getpid()}")

    reconstructed_map: Optional[dict[str, torch.Tensor]] = {} if return_reconstructed else None
    hasher = hashlib.sha256()

    header_bytes = pack_teu_header(schema, base_head_seq=base_head_seq)
    hasher.update(header_bytes)

    with open(tmp_path, "wb") as f:
        f.write(header_bytes)
        for layout in schema.tensors:
            if layout.name not in delta_state:
                raise KeyError(f"Missing tensor {layout.name!r} in delta_state")
            chunk_arr, recon = _encode_tensor_chunks(
                delta_state[layout.name],
                layout,
                schema.chunk_size,
                schema.k,
                return_reconstructed=return_reconstructed,
            )
            raw_bytes = chunk_arr.tobytes()
            f.write(raw_bytes)
            hasher.update(raw_bytes)
            if reconstructed_map is not None and recon is not None:
                reconstructed_map[layout.name] = recon

    os.replace(tmp_path, out)
    return hasher.hexdigest(), reconstructed_map


def _validate_tensor_chunks(
    mm: mmap.mmap,
    layout: TensorChunkLayout,
    schema: CanonicalSchema,
    dt: np.dtype,
) -> Optional[str]:
    """Validate one tensor's chunks. Returns an error message string or None if valid."""
    byte_off = TEU_HEADER_SIZE + layout.chunk_offset * schema.bytes_per_chunk
    chunks = np.frombuffer(mm, dtype=dt, count=layout.n_chunks, offset=byte_off)
    scales = chunks["scale"]
    if not np.all(np.isfinite(scales)):
        return f"Non-finite chunk scale in tensor {layout.name!r}"
    if np.any(scales < np.float32(0.0)):
        return f"Negative chunk scale in tensor {layout.name!r}"

    indices = unpack_12bit_indices(chunks["packed_idx"], schema.k)
    values = chunks["values"]
    active = values != 0

    if not np.any(active):
        return None

    # Range check: 0 <= idx < chunk_len for all active entries
    if layout.n_chunks > 1:
        full_active = active[:-1]
        if np.any(full_active) and np.any(
            indices[:-1][full_active] >= schema.chunk_size
        ):
            return f"Out-of-range active index (>= {schema.chunk_size}) in tensor {layout.name!r}"
    last_active = active[-1]
    if np.any(last_active) and np.any(
        indices[-1][last_active] >= layout.last_chunk_len
    ):
        return (
            f"Out-of-range active index (>= {layout.last_chunk_len}) "
            f"in final chunk of tensor {layout.name!r}"
        )

    # Uniqueness check: fast vectorized check if strictly ascending across all k slots
    strictly_inc = np.all(indices[:, 1:] > indices[:, :-1], axis=1)
    if not np.all(strictly_inc):
        bad_rows = np.where((~strictly_inc) & np.any(active, axis=1))[0]
        for r in bad_rows:
            act_idx = indices[r][active[r]]
            if act_idx.size > 1:
                s = np.sort(act_idx)
                if np.any(s[1:] == s[:-1]):
                    return f"Duplicate active index in tensor {layout.name!r} chunk {int(r)}"
    return None


def _tensor_delta_norm_from_mmap(
    mm: mmap.mmap,
    layout: TensorChunkLayout,
    schema: CanonicalSchema,
    dt: np.dtype,
) -> float:
    byte_off = TEU_HEADER_SIZE + layout.chunk_offset * schema.bytes_per_chunk
    chunks = np.frombuffer(mm, dtype=dt, count=layout.n_chunks, offset=byte_off)
    scales = chunks["scale"].astype(np.float64)
    vals = chunks["values"].astype(np.float64)
    entries = vals * scales[:, None]
    sq_sum = float(np.sum(entries * entries, dtype=np.float64))
    return math.sqrt(sq_sum)


def _apply_tensor_from_mmap(
    mm: mmap.mmap,
    layout: TensorChunkLayout,
    schema: CanonicalSchema,
    dt: np.dtype,
    tensor: torch.Tensor,
    t_scale: np.float32,
    *,
    return_delta_sq: bool = False,
    return_patch: bool = False,
) -> Union[bool, tuple[bool, float], tuple[bool, float, Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]]]:
    byte_off = TEU_HEADER_SIZE + layout.chunk_offset * schema.bytes_per_chunk
    chunks = np.frombuffer(mm, dtype=dt, count=layout.n_chunks, offset=byte_off)
    chunk_scales = chunks["scale"]
    values = chunks["values"]

    active = (values != 0) & (chunk_scales[:, None] != np.float32(0.0))
    if not np.any(active):
        if return_patch:
            return (False, 0.0, None)
        return (False, 0.0) if return_delta_sq else False

    indices = unpack_12bit_indices(chunks["packed_idx"], schema.k)
    c_idx, j_idx = np.nonzero(active)
    pos = (
        c_idx.astype(np.int64) * schema.chunk_size
        + indices[c_idx, j_idx].astype(np.int64)
    )
    raw_val = (
        values[c_idx, j_idx].astype(np.float32) * chunk_scales[c_idx]
    ).astype(np.float32)
    if t_scale != np.float32(1.0):
        scaled_val = (raw_val * t_scale).astype(np.float32)
    else:
        scaled_val = raw_val

    flat = tensor.view(-1)
    delta_sq = 0.0
    patch_tuple: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    if tensor.device.type == "cpu":
        w_np = flat.numpy()
        old = w_np[pos]
        new = (old + scaled_val).astype(np.float32)
        w_np[pos] = new
        if return_delta_sq:
            old64 = old.astype(np.float64)
            new64 = new.astype(np.float64)
            delta_sq = float(np.sum((new64 - old64) * (new64 + old64), dtype=np.float64))
        if return_patch:
            pos_store = pos.astype(np.uint32) if flat.numel() < (1 << 32) else pos.astype(np.int64)
            patch_tuple = (pos_store, old.copy(), new.copy())
    else:
        pos_t = torch.from_numpy(pos).to(device=tensor.device, dtype=torch.long)
        val_t = torch.from_numpy(scaled_val).to(device=tensor.device, dtype=torch.float32)
        old_t = flat[pos_t]
        new_t = old_t + val_t
        flat[pos_t] = new_t
        if return_delta_sq:
            old64 = old_t.to(dtype=torch.float64)
            new64 = new_t.to(dtype=torch.float64)
            delta_sq = float(torch.sum((new64 - old64) * (new64 + old64)).item())
        if return_patch:
            pos_store = pos.astype(np.uint32) if flat.numel() < (1 << 32) else pos.astype(np.int64)
            patch_tuple = (
                pos_store,
                old_t.detach().cpu().numpy().copy(),
                new_t.detach().cpu().numpy().copy(),
            )
    if return_patch:
        return (True, delta_sq, patch_tuple)
    return (True, delta_sq) if return_delta_sq else True


def validate_teu_file(
    path: Union[str, Path],
    model_config: Any,
    *,
    expected_chunk_size: Optional[int] = None,
    expected_k: Optional[int] = None,
) -> TEUHeader:
    """Validate a .teu file against all Section 3.4 rules. Raises TEUValidationError on failure."""
    file_path = Path(path)
    if not file_path.is_file():
        raise TEUValidationError(f"TEU file does not exist: {file_path}")

    actual_size = file_path.stat().st_size
    if actual_size < TEU_HEADER_SIZE:
        raise TEUValidationError(
            f"TEU file too small ({actual_size} bytes < {TEU_HEADER_SIZE})"
        )

    header = read_teu_header(file_path)
    if header.magic != TEU_MAGIC:
        raise TEUValidationError(f"Invalid magic: {header.magic!r} != {TEU_MAGIC!r}")
    if header.version != TEU_VERSION:
        raise TEUValidationError(f"Unsupported version: {header.version} != {TEU_VERSION}")
    if header.flags != 0:
        raise TEUValidationError(f"Non-zero reserved flags: {header.flags}")

    if expected_chunk_size is not None and header.chunk_size != expected_chunk_size:
        raise TEUValidationError(
            f"chunk_size mismatch: {header.chunk_size} != expected {expected_chunk_size}"
        )
    if expected_k is not None and header.k != expected_k:
        raise TEUValidationError(f"k mismatch: {header.k} != expected {expected_k}")

    try:
        schema = build_canonical_schema(
            model_config, chunk_size=header.chunk_size, k=header.k
        )
    except ValueError as exc:
        raise TEUValidationError(f"Invalid chunk_size/k in header: {exc}") from exc

    if header.num_tensors != schema.num_tensors:
        raise TEUValidationError(
            f"num_tensors mismatch: {header.num_tensors} != {schema.num_tensors}"
        )
    if header.total_chunks != schema.total_chunks:
        raise TEUValidationError(
            f"total_chunks mismatch: {header.total_chunks} != {schema.total_chunks}"
        )
    if header.model_schema_sha256 != schema.model_schema_sha256:
        raise TEUValidationError(
            f"model_schema_sha256 mismatch: {header.model_schema_sha256.hex()} != "
            f"{schema.model_schema_sha256.hex()}"
        )
    if actual_size != schema.expected_file_size:
        raise TEUValidationError(
            f"File size mismatch: {actual_size} != expected {schema.expected_file_size}"
        )

    dt = _chunk_dtype(schema.k)
    err_msg: Optional[str] = None
    with open(file_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for layout in schema.tensors:
                err_msg = _validate_tensor_chunks(mm, layout, schema, dt)
                if err_msg is not None:
                    break
        finally:
            mm.close()
    if err_msg is not None:
        raise TEUValidationError(err_msg)

    return header


def compute_tensor_delta_norms(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_workers: int = 8,
) -> list[float]:
    """Compute exact L2 norm (in float64) of each canonical tensor's sparse delta via mmap."""
    header = read_teu_header(path)
    schema = build_canonical_schema(
        model_config, chunk_size=header.chunk_size, k=header.k
    )
    dt = _chunk_dtype(schema.k)

    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            workers = min(max(1, int(max_workers)), len(schema.tensors))
            if workers > 1 and schema.total_chunks >= 4096:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    norms = list(
                        pool.map(
                            lambda lay: _tensor_delta_norm_from_mmap(mm, lay, schema, dt),
                            schema.tensors,
                        )
                    )
            else:
                norms = [
                    _tensor_delta_norm_from_mmap(mm, layout, schema, dt)
                    for layout in schema.tensors
                ]
        finally:
            mm.close()

    return norms


def apply_teu_to_state(
    path: Union[str, Path],
    state_dict: Mapping[str, torch.Tensor],
    model_config: Any,
    *,
    tensor_scales: Optional[Mapping[int, Union[float, np.float32, str]]] = None,
    delta_sq_out: Optional[dict[str, float]] = None,
    patch_out: Optional[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    max_workers: int = 8,
) -> int:
    """Apply a validated .teu sparse delta in-place to an fp32 state_dict deterministically.

    Follows Section 3.5 bit-exact rule:
      raw_val    = float32(int8_val) * float32(chunk_scale)
      scaled_val = float32(raw_val) * float32(tensor_scale_t)
      W_fp32[pos] = float32(W_fp32[pos] + scaled_val)

    Args:
        path: Path to validated .teu file.
        state_dict: Mapping of canonical tensor name -> float32 torch.Tensor (CPU or CUDA).
        model_config: Model config matching the .teu schema.
        tensor_scales: Optional mapping {tensor_idx: float32_or_hex_str}. Missing entries default to 1.0.
        delta_sq_out: Optional dict populated with {tensor_name: delta_sq_f64} for modified tensors.
        max_workers: Thread pool size for disjoint CPU tensor updates (1 = serial).

    Returns:
        Number of modified tensors.
    """
    header = read_teu_header(path)
    schema = build_canonical_schema(
        model_config, chunk_size=header.chunk_size, k=header.k
    )
    dt = _chunk_dtype(schema.k)
    scales_map: dict[int, np.float32] = {}
    if tensor_scales:
        for idx, val in tensor_scales.items():
            if isinstance(val, str):
                scales_map[int(idx)] = hex_to_float32(val)
            else:
                scales_map[int(idx)] = np.float32(val)

    work: list[tuple[TensorChunkLayout, torch.Tensor, np.float32]] = []
    all_cpu = True
    for layout in schema.tensors:
        tensor = state_dict[layout.name]
        if tensor.dtype != torch.float32:
            raise TypeError(
                f"Target tensor {layout.name!r} must be float32, got {tensor.dtype}"
            )
        if tensor.device.type != "cpu":
            all_cpu = False
        t_scale = scales_map.get(layout.index, np.float32(1.0))
        if t_scale == np.float32(0.0):
            continue
        work.append((layout, tensor, t_scale))

    want_dsq = delta_sq_out is not None
    want_patch = patch_out is not None
    modified = 0
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            def _do_one(
                item: tuple[TensorChunkLayout, torch.Tensor, np.float32]
            ) -> tuple[str, bool, float, Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
                lay, ten, sc = item
                res = _apply_tensor_from_mmap(
                    mm, lay, schema, dt, ten, sc, return_delta_sq=want_dsq, return_patch=want_patch
                )
                if want_patch:
                    mod, dsq, p = res  # type: ignore[misc]
                    return lay.name, bool(mod), float(dsq), p
                if want_dsq:
                    mod, dsq = res  # type: ignore[misc]
                    return lay.name, bool(mod), float(dsq), None
                return lay.name, bool(res), 0.0, None

            workers = min(max(1, int(max_workers)), len(work)) if (all_cpu and len(work) > 1 and schema.total_chunks >= 4096) else 1
            if workers > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_do_one, work))
            else:
                results = [_do_one(item) for item in work]

            for name, mod, dsq, p in results:
                if mod:
                    modified += 1
                    if delta_sq_out is not None:
                        delta_sq_out[name] = dsq
                    if patch_out is not None and p is not None:
                        patch_out[name] = p
        finally:
            mm.close()

    return modified


def apply_sparse_patch_to_state(
    state_dict: Mapping[str, torch.Tensor],
    patch: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    direction: str = "backward",
) -> int:
    """Bit-exact in-place sparse step ('backward' restores old_f32, 'forward' writes new_f32)."""
    if direction not in ("backward", "forward"):
        raise ValueError(f"direction must be 'backward' or 'forward', got {direction!r}")
    val_idx = 1 if direction == "backward" else 2
    modified = 0
    for name, entry in patch.items():
        pos_arr = entry[0]
        vals = entry[val_idx]
        tensor = state_dict[name]
        flat = tensor.view(-1)
        if pos_arr is None:
            # Dense patch: whole tensor in order.
            if tensor.device.type == "cpu":
                flat.numpy()[:] = vals
            else:
                flat[:] = torch.from_numpy(np.ascontiguousarray(vals)).to(
                    device=tensor.device, dtype=torch.float32
                )
            modified += 1
            continue
        if tensor.device.type == "cpu":
            flat.numpy()[pos_arr] = vals
        else:
            pos_t = torch.from_numpy(pos_arr.astype(np.int64, copy=False)).to(
                device=tensor.device, dtype=torch.long
            )
            val_t = torch.from_numpy(vals).to(device=tensor.device, dtype=torch.float32)
            flat[pos_t] = val_t
        modified += 1
    return modified


# ---------------------------------------------------------------------------
# Version-dispatching wrappers (TEU1 + TEU2)
# ---------------------------------------------------------------------------

def detect_update_format(path: Union[str, Path]) -> str:
    """Detect update file format from leading 4 magic bytes: 'teu1' or 'teu2'."""
    file_path = Path(path)
    if not file_path.is_file():
        raise TEUValidationError(f"Update file does not exist: {file_path}")
    with open(file_path, "rb") as f:
        magic = f.read(4)
    if magic == TEU_MAGIC:
        return "teu1"
    if magic == ZSTD_MAGIC:
        return "teu2"
    raise TEUValidationError(
        f"Unrecognized update magic {magic!r}; expected {TEU_MAGIC!r} or zstd {ZSTD_MAGIC!r}"
    )


def read_update_header(
    path: Union[str, Path],
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
) -> Union[TEUHeader, TEU2Header]:
    """Version-dispatching header reader for TEU1 and TEU2 update files."""
    fmt = detect_update_format(path)
    if fmt == "teu2":
        return read_teu2_header(
            path,
            max_update_bytes=max_update_bytes,
            max_decompressed_bytes=max_decompressed_bytes,
        )
    return read_teu_header(path)


def validate_update_file(
    path: Union[str, Path],
    model_config: Any,
    *,
    expected_chunk_size: Optional[int] = None,
    expected_k: Optional[int] = None,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
) -> Union[TEUHeader, TEU2Header]:
    """Version-dispatching validator for TEU1 and TEU2 update files.

    TEU1 validation (including its exact expected_file_size check) is completely unchanged
    even if max_update_bytes is configured smaller than the TEU1 file size.
    """
    file_path = Path(path)
    fmt = detect_update_format(file_path)
    if fmt == "teu1":
        return validate_teu_file(
            file_path,
            model_config,
            expected_chunk_size=expected_chunk_size,
            expected_k=expected_k,
        )
    return validate_teu2_file(
        file_path,
        model_config,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
        max_total_entries=max_total_entries,
    )


def compute_update_tensor_delta_norms(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    max_workers: int = 8,
) -> list[float]:
    """Version-dispatching per-tensor L2 delta norm computation (fp64) for TEU1 and TEU2."""
    fmt = detect_update_format(path)
    if fmt == "teu1":
        return compute_tensor_delta_norms(path, model_config, max_workers=max_workers)
    return compute_teu2_tensor_delta_norms(
        path,
        model_config,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
        max_total_entries=max_total_entries,
        max_workers=max_workers,
    )


def apply_update_to_state(
    path: Union[str, Path],
    state_dict: Mapping[str, torch.Tensor],
    model_config: Any,
    *,
    tensor_scales: Optional[Mapping[int, Union[float, np.float32, str]]] = None,
    delta_sq_out: Optional[dict[str, float]] = None,
    patch_out: Optional[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
    max_decompressed_bytes: Optional[int] = None,
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
    max_workers: int = 8,
) -> int:
    """Version-dispatching deterministic in-place apply for TEU1 and TEU2 updates."""
    fmt = detect_update_format(path)
    if fmt == "teu1":
        return apply_teu_to_state(
            path,
            state_dict,
            model_config,
            tensor_scales=tensor_scales,
            delta_sq_out=delta_sq_out,
            patch_out=patch_out,
            max_workers=max_workers,
        )
    return apply_teu2_to_state(
        path,
        state_dict,
        model_config,
        tensor_scales=tensor_scales,
        delta_sq_out=delta_sq_out,
        patch_out=patch_out,
        max_update_bytes=max_update_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
        max_total_entries=max_total_entries,
        max_workers=max_workers,
    )
