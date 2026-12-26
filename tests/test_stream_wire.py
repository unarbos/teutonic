"""Tests for .teu deterministic chunked top-k wire format (Section 13.1)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.config import (
    EXPECTED_35B_CHUNKS,
    EXPECTED_35B_PARAMS,
    EXPECTED_35B_TENSORS,
    EXPECTED_35B_UPDATE_BYTES,
    TEU_HEADER_SIZE,
)
from teutonic_m1.stream.wire import (
    HEADER_STRUCT,
    TEUValidationError,
    apply_teu_to_state,
    build_canonical_schema,
    encode_sparse_delta,
    pack_12bit_indices,
    read_teu_header,
    unpack_12bit_indices,
    validate_teu_file,
)


def _make_tiny_delta(seed: int = 0) -> tuple[object, dict[str, torch.Tensor]]:
    cfg = get_config("tiny")
    gen = torch.Generator().manual_seed(seed)
    delta: dict[str, torch.Tensor] = {}
    for name, shape, _ in _iter_parameter_specs(cfg):
        delta[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
    return cfg, delta


def test_35b_exact_geometry_and_wire_size() -> None:
    cfg35 = get_config("35b")
    schema = build_canonical_schema(cfg35, chunk_size=4096, k=16)
    assert schema.num_tensors == EXPECTED_35B_TENSORS == 381
    assert schema.total_params == EXPECTED_35B_PARAMS == 35_015_229_440
    assert schema.total_chunks == EXPECTED_35B_CHUNKS == 8_548_640
    assert schema.bytes_per_chunk == 44
    assert schema.expected_file_size == EXPECTED_35B_UPDATE_BYTES == 376_140_288
    # Every single 35B tensor is evenly divisible by 4096
    for layout in schema.tensors:
        assert layout.numel % 4096 == 0
        assert layout.last_chunk_len == 4096


def test_pack_unpack_12bit_roundtrip() -> None:
    rng = np.random.default_rng(123)
    idx = rng.integers(0, 4096, size=(64, 16), dtype=np.uint16)
    packed = pack_12bit_indices(idx)
    assert packed.shape == (64, 24)
    unpacked = unpack_12bit_indices(packed, 16)
    assert np.array_equal(idx, unpacked)


def test_encode_decode_roundtrip_and_bit_determinism(tmp_path: Path) -> None:
    cfg, delta = _make_tiny_delta(seed=7)
    teu_path = tmp_path / "update.teu"
    sha, recon = encode_sparse_delta(
        delta, cfg, teu_path, chunk_size=4096, k=16, base_head_seq=42, return_reconstructed=True
    )
    assert len(sha) == 64
    assert recon is not None

    hdr = validate_teu_file(teu_path, cfg, expected_chunk_size=4096, expected_k=16)
    assert hdr.base_head_seq == 42

    # Tiny scale has partial final chunks (e.g. 1D layernorm of size 256 < 4096)
    schema = build_canonical_schema(cfg, chunk_size=4096, k=16)
    assert any(t.last_chunk_len < 4096 for t in schema.tensors)

    # Applying to zero state must match reconstructed delta bit-for-bit
    zero_state = {name: torch.zeros(shape, dtype=torch.float32) for name, shape, _ in _iter_parameter_specs(cfg)}
    apply_teu_to_state(teu_path, zero_state, cfg)
    for name in zero_state:
        assert torch.equal(zero_state[name], recon[name]), f"Mismatch on {name}"

    # Bit-exact determinism: applying to two identical non-zero fp32 copies produces identical bytes
    gen = torch.Generator().manual_seed(99)
    state_a = {name: torch.randn(shape, generator=gen, dtype=torch.float32) for name, shape, _ in _iter_parameter_specs(cfg)}
    state_b = {name: t.clone() for name, t in state_a.items()}
    apply_teu_to_state(teu_path, state_a, cfg)
    apply_teu_to_state(teu_path, state_b, cfg)
    for name in state_a:
        assert torch.equal(state_a[name], state_b[name])


def test_validation_rejections(tmp_path: Path) -> None:
    cfg, delta = _make_tiny_delta(seed=11)
    good = tmp_path / "good.teu"
    encode_sparse_delta(delta, cfg, good, chunk_size=4096, k=16)
    good_bytes = bytearray(good.read_bytes())

    # 1. Wrong file size
    bad_size = tmp_path / "bad_size.teu"
    bad_size.write_bytes(bytes(good_bytes[:-1]))
    with pytest.raises(TEUValidationError, match="File size mismatch"):
        validate_teu_file(bad_size, cfg)

    # 2. Bad magic
    bad_magic = tmp_path / "bad_magic.teu"
    b = bytearray(good_bytes)
    b[0:4] = b"NOPE"
    bad_magic.write_bytes(bytes(b))
    with pytest.raises(TEUValidationError, match="Invalid magic"):
        validate_teu_file(bad_magic, cfg)

    # 3. Bad version
    bad_ver = tmp_path / "bad_ver.teu"
    b = bytearray(good_bytes)
    struct.pack_into("<H", b, 4, 2)
    bad_ver.write_bytes(bytes(b))
    with pytest.raises(TEUValidationError, match="Unsupported version"):
        validate_teu_file(bad_ver, cfg)

    # 4. Mismatched model_schema_sha256
    bad_schema = tmp_path / "bad_schema.teu"
    b = bytearray(good_bytes)
    b[24] ^= 0xFF
    bad_schema.write_bytes(bytes(b))
    with pytest.raises(TEUValidationError, match="model_schema_sha256 mismatch"):
        validate_teu_file(bad_schema, cfg)

    # 5. NaN / Inf / negative scale in chunk 0
    for label, bad_val in [("nan", float("nan")), ("inf", float("inf")), ("neg", -0.5)]:
        bad_scale = tmp_path / f"bad_scale_{label}.teu"
        b = bytearray(good_bytes)
        struct.pack_into("<f", b, TEU_HEADER_SIZE, bad_val)
        bad_scale.write_bytes(bytes(b))
        with pytest.raises(TEUValidationError, match="chunk scale"):
            validate_teu_file(bad_scale, cfg)

    # 6. Duplicate active indices within chunk 0
    bad_dup = tmp_path / "bad_dup.teu"
    b = bytearray(good_bytes)
    # Chunk 0: scale=1.0, indices=[5, 5, 6, 7, ...], values=[1, 1, ...]
    struct.pack_into("<f", b, TEU_HEADER_SIZE, 1.0)
    dup_idx = np.arange(16, dtype=np.uint16).reshape(1, 16)
    dup_idx[0, 1] = dup_idx[0, 0]
    packed_dup = pack_12bit_indices(dup_idx).tobytes()
    b[TEU_HEADER_SIZE + 4 : TEU_HEADER_SIZE + 28] = packed_dup
    b[TEU_HEADER_SIZE + 28 : TEU_HEADER_SIZE + 44] = bytes([1] * 16)
    bad_dup.write_bytes(bytes(b))
    with pytest.raises(TEUValidationError, match="Duplicate active index"):
        validate_teu_file(bad_dup, cfg)

    # 7. Out-of-range index in partial final chunk (find first tensor with last_chunk_len < 4096)
    schema = build_canonical_schema(cfg, chunk_size=4096, k=16)
    partial = next(t for t in schema.tensors if t.last_chunk_len < 4096)
    chunk_idx = partial.chunk_offset + partial.n_chunks - 1
    off = TEU_HEADER_SIZE + chunk_idx * schema.bytes_per_chunk
    bad_oob = tmp_path / "bad_oob.teu"
    b = bytearray(good_bytes)
    struct.pack_into("<f", b, off, 1.0)
    oob_idx = np.arange(16, dtype=np.uint16).reshape(1, 16)
    oob_idx[0, 15] = partial.last_chunk_len  # out of range (>= last_chunk_len)
    b[off + 4 : off + 28] = pack_12bit_indices(oob_idx).tobytes()
    b[off + 28 : off + 44] = bytes([1] * 16)
    bad_oob.write_bytes(bytes(b))
    with pytest.raises(TEUValidationError, match="Out-of-range active index"):
        validate_teu_file(bad_oob, cfg)
