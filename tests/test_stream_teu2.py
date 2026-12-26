"""Comprehensive tests for TEU2 byte-budget sparse update format (Revised Spec Section 10)."""

from __future__ import annotations

import hashlib
import io
import math
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import zstandard as zstd

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs, init_checkpoint
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    recover_master_state,
)
from teutonic_m1.stream.config import (
    DEFAULT_MAX_TOTAL_ENTRIES,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_NORM_CAP_FLOOR,
    DEFAULT_NORM_CAP_RATIO,
    EXPECTED_35B_UPDATE_BYTES,
    TEU2_DTYPE_BF16,
    TEU2_DTYPE_FP16,
    TEU2_DTYPE_INT8,
    TEU2_DTYPE_INT8_BLOCK,
    TEU2_INDEX_DENSE,
    TEU2_INDEX_SPARSE_U16,
    TEU2_INDEX_SPARSE_U32,
    StreamConfig,
)
from teutonic_m1.stream.master import FP32MasterState, _tensor_l2_norm_f64
from teutonic_m1.stream.r2_stream import DEFAULT_SUBMISSION_MAX_BYTES
from teutonic_m1.stream.scorer import StreamScorerWorker, _CachedSeqPatch
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.teu2 import (
    TEU2_SECTION_PREFIX_STRUCT,
    _find_global_threshold_for_k,
    _model_specs_and_sha,
    encode_teu2,
    pack_teu2_header,
)
from teutonic_m1.stream.wire import (
    TEUValidationError,
    apply_sparse_patch_to_state,
    apply_teu2_to_state,
    apply_update_to_state,
    compute_teu2_tensor_delta_norms,
    encode_sparse_delta,
    read_teu_header,
    read_update_header,
    validate_teu2_file,
    validate_update_file,
)


def _zero_state(cfg) -> dict[str, torch.Tensor]:
    return {
        name: torch.zeros(shape, dtype=torch.float32)
        for name, shape, _ in _iter_parameter_specs(cfg)
    }


def _make_sparse_delta(cfg, seed: int = 0) -> dict[str, torch.Tensor]:
    """Build a tiny-model delta with both sparse (u16 and u32 gaps) and dense tensors."""
    gen = torch.Generator().manual_seed(seed)
    delta = _zero_state(cfg)
    specs = list(_iter_parameter_specs(cfg))
    for i, (name, shape, _) in enumerate(specs):
        numel = math.prod(shape)
        if i % 5 == 0 and numel <= 4096:
            delta[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
        elif i % 3 == 0:
            flat = delta[name].view(-1)
            n_pick = min(numel, 64)
            idx = torch.randperm(numel, generator=gen)[:n_pick]
            flat[idx] = torch.randn(n_pick, generator=gen, dtype=torch.float32) * 0.1
    return delta


def _compress_single_frame(raw: bytes, *, omit_content_size: bool = False, level: int = 3) -> bytes:
    cctx = zstd.ZstdCompressor(level=level)
    if not omit_content_size:
        return cctx.compress(raw)
    buf = io.BytesIO()
    with cctx.stream_writer(buf, closefd=False) as w:
        w.write(raw)
    return buf.getvalue()


def _build_valid_raw_payload(cfg) -> tuple[bytes, list[tuple[str, tuple[int, ...], int]], bytes]:
    """Construct a valid minimal raw TEU2 payload containing 1 sparse u16 int8 section."""
    specs, schema_sha = _model_specs_and_sha(cfg)
    # Tensor 0 with 3 entries at indices [2, 5, 10] -> u16 gaps [2, 3, 5]
    gaps = np.array([2, 3, 5], dtype="<u2").tobytes()
    sec = (
        TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U16, 0, 3)
        + struct.pack("<f", 0.5)
        + gaps
        + np.array([2, -4, 6], dtype=np.int8).tobytes()
    )
    hdr = pack_teu2_header(
        num_tensors=len(specs),
        num_sections=1,
        total_entries=3,
        model_schema_sha256=schema_sha,
        base_head_seq=77,
    )
    return hdr + sec, specs, schema_sha


# ---------------------------------------------------------------------------
# 1. Round-trip encode -> decode for every dtype, sparse (u16/u32) & dense
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["auto", "int8", "fp16", "bf16", "int8-block"])
def test_teu2_roundtrip_all_dtypes_sparse_and_dense(tmp_path: Path, dtype: str) -> None:
    cfg = get_config("tiny")
    delta = _make_sparse_delta(cfg, seed=42)
    # Inject NaN, Inf, and exact zeros to confirm encoder drops them safely
    first_name = next(iter(delta))
    delta[first_name].view(-1)[0] = float("nan")
    delta[first_name].view(-1)[1] = float("inf")
    delta[first_name].view(-1)[2] = float("-inf")
    # Also force a u32 gap (> 65535) on embed_tokens
    delta[first_name].view(-1)[10] = 0.25
    delta[first_name].view(-1)[100_000] = -0.25

    out = tmp_path / f"u_{dtype}.teu"
    sha, recon = encode_teu2(
        delta,
        cfg,
        out,
        dtype=dtype,
        scale_block=17,
        base_head_seq=123,
        return_reconstructed=True,
    )
    assert recon is not None
    assert sha == hashlib.sha256(out.read_bytes()).hexdigest()

    hdr = validate_update_file(out, cfg)
    assert hdr.version == 2
    assert hdr.base_head_seq == 123
    assert read_update_header(out).base_head_seq == 123

    state = _zero_state(cfg)
    apply_update_to_state(out, state, cfg)
    for name in state:
        assert torch.equal(state[name], recon[name]), f"Bit-exact mismatch for dtype={dtype} on {name}"
        assert torch.isfinite(state[name]).all()


def test_teu2_empty_zero_delta_and_corner_cases_5b(tmp_path: Path) -> None:
    cfg = get_config("tiny")
    specs, schema_sha = _model_specs_and_sha(cfg)

    # 1. num_sections == 0, total_entries == 0 is valid no-op
    delta = _zero_state(cfg)
    out = tmp_path / "empty.teu"
    sha, recon = encode_teu2(delta, cfg, out, base_head_seq=9, return_reconstructed=True)
    assert recon is not None
    hdr = validate_teu2_file(out, cfg)
    assert hdr.num_sections == 0
    assert hdr.total_entries == 0
    assert hdr.base_head_seq == 9
    assert compute_teu2_tensor_delta_norms(out, cfg) == [0.0] * hdr.num_tensors
    state = _zero_state(cfg)
    assert apply_teu2_to_state(out, state, cfg) == 0

    # 2. Corner cases from Section 5b + Section 4 zero-entry apply:
    # - int8 value -128 accepted
    # - int8 scale == +0.0 valid, and listed +0.0 entry IS applied: (-0.0) + (+0.0) = +0.0!
    # - dtype 3 with huge scale_block (2**31 > n_entries) is valid without large allocation
    sec0 = (
        TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U16, 0, 2)
        + struct.pack("<f", 0.0)  # +0.0 scale (sign bit 0)
        + np.array([0, 1], dtype="<u2").tobytes()
        + np.array([0, -128], dtype=np.int8).tobytes()
    )
    sec1 = (
        TEU2_SECTION_PREFIX_STRUCT.pack(1, TEU2_DTYPE_INT8_BLOCK, TEU2_INDEX_SPARSE_U16, 0, 2)
        + struct.pack("<If", 1 << 31, 0.25)  # scale_block = 2^31 >> n_entries (1 scale!)
        + np.array([0, 5], dtype="<u2").tobytes()
        + np.array([-128, 4], dtype=np.int8).tobytes()
    )
    raw = (
        pack_teu2_header(
            num_tensors=len(specs),
            num_sections=2,
            total_entries=4,
            model_schema_sha256=schema_sha,
        )
        + sec0
        + sec1
    )
    corner_p = tmp_path / "corner.teu"
    corner_p.write_bytes(_compress_single_frame(raw))
    validate_teu2_file(corner_p, cfg)

    # Start tensor 0 at -0.0; applying +0.0 at index 0 must flip -0.0 -> +0.0 per IEEE-754!
    st = _zero_state(cfg)
    st[specs[0][0]].fill_(-0.0)
    assert struct.pack("<f", st[specs[0][0]].view(-1)[0].item()) == b"\x00\x00\x00\x80"  # -0.0

    apply_teu2_to_state(corner_p, st, cfg)
    # Index 0 had value 0 * (+0.0) = +0.0 -> (-0.0) + (+0.0) = +0.0!
    assert struct.pack("<f", st[specs[0][0]].view(-1)[0].item()) == b"\x00\x00\x00\x00"  # +0.0
    # Index 2 was NOT listed -> remains -0.0!
    assert struct.pack("<f", st[specs[0][0]].view(-1)[2].item()) == b"\x00\x00\x00\x80"  # -0.0
    # Tensor 1: -128 * 0.25 = -32.0, 4 * 0.25 = 1.0
    assert st[specs[1][0]].view(-1)[0].item() == -32.0
    assert st[specs[1][0]].view(-1)[5].item() == 1.0


# ---------------------------------------------------------------------------
# 2. Golden byte vector, u16 & u32 modes, thread determinism, omitted size
# ---------------------------------------------------------------------------

def test_teu2_golden_byte_vector_and_thread_determinism(tmp_path: Path) -> None:
    cfg = get_config("tiny")
    specs, schema_sha = _model_specs_and_sha(cfg)

    small_idx = next(i for i, (_, _, n) in enumerate(specs) if i >= 3 and n <= 512)
    small_name, _, small_numel = specs[small_idx]

    # Section 0: tensor 0, sparse u32 gaps, int8: indices [0, 70000, 70001] -> gaps [0, 70000, 1]
    sec0 = (
        TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U32, 0, 3)
        + struct.pack("<f", 0.25)
        + np.array([0, 70000, 1], dtype="<u4").tobytes()
        + np.array([4, -8, 12], dtype=np.int8).tobytes()
    )

    # Section 1: tensor 1, sparse u16 gaps, fp16: indices [3, 10] -> gaps [3, 7]
    sec1 = (
        TEU2_SECTION_PREFIX_STRUCT.pack(1, TEU2_DTYPE_FP16, TEU2_INDEX_SPARSE_U16, 0, 2)
        + np.array([3, 7], dtype="<u2").tobytes()
        + np.array([1.5, -2.25], dtype="<f2").tobytes()
    )

    # Section 2: tensor 2, sparse u16 gaps, bf16: indices [1, 4] -> gaps [1, 3]
    sec2 = (
        TEU2_SECTION_PREFIX_STRUCT.pack(2, TEU2_DTYPE_BF16, TEU2_INDEX_SPARSE_U16, 0, 2)
        + np.array([1, 3], dtype="<u2").tobytes()
        + struct.pack("<HH", 0x3F80, 0xBF00)
    )

    # Section 3: tensor small_idx, dense (mode 0), int8-block (scale_block=100)
    sb = 100
    n_scales = (small_numel + sb - 1) // sb
    scales3 = np.array([0.1 * (j + 1) for j in range(n_scales)], dtype="<f4")
    vals3 = np.array([((i % 7) - 3) for i in range(small_numel)], dtype=np.int8)
    sec3 = (
        TEU2_SECTION_PREFIX_STRUCT.pack(small_idx, TEU2_DTYPE_INT8_BLOCK, TEU2_INDEX_DENSE, 0, small_numel)
        + struct.pack("<I", sb)
        + scales3.tobytes()
        + vals3.tobytes()
    )

    total_entries = 3 + 2 + 2 + small_numel
    hdr_bytes = pack_teu2_header(
        num_tensors=len(specs),
        num_sections=4,
        total_entries=total_entries,
        model_schema_sha256=schema_sha,
        base_head_seq=55,
    )
    assert len(hdr_bytes) == 64
    raw = hdr_bytes + sec0 + sec1 + sec2 + sec3

    f_sized = tmp_path / "golden_sized.teu"
    f_unsized = tmp_path / "golden_unsized.teu"
    f_sized.write_bytes(_compress_single_frame(raw, omit_content_size=False))
    f_unsized.write_bytes(_compress_single_frame(raw, omit_content_size=True))

    for fp in (f_sized, f_unsized):
        hdr = validate_teu2_file(fp, cfg)
        assert hdr.num_sections == 4
        assert hdr.total_entries == total_entries
        assert hdr.base_head_seq == 55

    state_1t = _zero_state(cfg)
    state_4t = _zero_state(cfg)
    patch: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    apply_teu2_to_state(f_sized, state_1t, cfg, patch_out=patch, max_workers=1)
    apply_teu2_to_state(f_unsized, state_4t, cfg, max_workers=4)

    for name in state_1t:
        assert torch.equal(state_1t[name], state_4t[name])

    # Verify patch backward/forward roundtrip is bit-exact!
    saved = {k: v.clone() for k, v in state_1t.items()}
    apply_sparse_patch_to_state(state_1t, patch, direction="backward")
    for name in state_1t:
        assert torch.count_nonzero(state_1t[name]).item() == 0
    apply_sparse_patch_to_state(state_1t, patch, direction="forward")
    for name in state_1t:
        assert torch.equal(state_1t[name], saved[name])

    t0 = state_1t[specs[0][0]].view(-1)
    assert t0[0].item() == 1.0
    assert t0[70000].item() == -2.0
    assert t0[70001].item() == 3.0
    assert torch.count_nonzero(t0).item() == 3

    t1 = state_1t[specs[1][0]].view(-1)
    assert t1[3].item() == 1.5
    assert t1[10].item() == -2.25

    t2 = state_1t[specs[2][0]].view(-1)
    assert t2[1].item() == 1.0
    assert t2[4].item() == -0.5

    t3 = state_1t[small_name].view(-1).numpy()
    expected_t3 = np.array(
        [np.float32(vals3[i]) * scales3[i // sb] for i in range(small_numel)],
        dtype=np.float32,
    )
    assert np.array_equal(t3, expected_t3)

    norms = compute_teu2_tensor_delta_norms(f_sized, cfg)
    assert math.isclose(norms[0], math.sqrt(1.0 + 4.0 + 9.0), rel_tol=1e-12)
    assert math.isclose(norms[1], math.sqrt(1.5**2 + 2.25**2), rel_tol=1e-12)
    assert math.isclose(norms[2], math.sqrt(1.0 + 0.25), rel_tol=1e-12)
    assert math.isclose(norms[small_idx], float(np.linalg.norm(expected_t3.astype(np.float64))), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. Malformed inputs — zstd hardening, bomb, skippable/dict/window, Section 5
# ---------------------------------------------------------------------------

def test_teu2_malformed_container_zstd_hardening_and_bomb(tmp_path: Path) -> None:
    cfg = get_config("tiny")
    valid_raw, _, _ = _build_valid_raw_payload(cfg)
    good_zst = _compress_single_frame(valid_raw)

    # 1. Compressed size > max_update_bytes
    p = tmp_path / "over_budget.teu"
    p.write_bytes(good_zst)
    with pytest.raises(TEUValidationError, match="exceeds max_update_bytes"):
        validate_update_file(p, cfg, max_update_bytes=len(good_zst) - 1)

    # 2. Declared content size > max_decompressed_bytes
    with pytest.raises(TEUValidationError, match="exceeds max_decompressed_bytes"):
        validate_teu2_file(p, cfg, max_decompressed_bytes=len(valid_raw) - 1)

    # 3. Zstd bomb (unknown content size, ~3 KiB compressed -> 100 MiB decompressed)
    buf = io.BytesIO()
    cctx = zstd.ZstdCompressor(level=3)
    with cctx.stream_writer(buf, closefd=False) as w:
        zero_mb = b"\x00" * (1024 * 1024)
        for _ in range(100):
            w.write(zero_mb)
    bomb_bytes = buf.getvalue()
    assert len(bomb_bytes) < 16_384
    bomb_path = tmp_path / "bomb.teu"
    bomb_path.write_bytes(bomb_bytes)
    t0 = time.monotonic()
    with pytest.raises(TEUValidationError, match="exceeds max_decompressed_bytes"):
        validate_teu2_file(bomb_path, cfg, max_decompressed_bytes=2 * 1024 * 1024)
    assert (time.monotonic() - t0) < 0.5

    # 4. Zstd frame with dictionary ID rejected
    samples = [f"sample data {i} repeated content ".encode() * 20 for i in range(100)]
    td = zstd.train_dictionary(16384, samples)
    dict_zst = zstd.ZstdCompressor(dict_data=td).compress(valid_raw)
    dict_path = tmp_path / "with_dict.teu"
    dict_path.write_bytes(dict_zst)
    with pytest.raises(TEUValidationError, match="dictionary"):
        validate_teu2_file(dict_path, cfg)

    # 5. Zstd frame with window_size > 128 MiB (window_log=28 = 256 MiB) rejected
    params28 = zstd.ZstdCompressionParameters(window_log=28)
    buf28 = io.BytesIO()
    with zstd.ZstdCompressor(compression_params=params28).stream_writer(buf28, closefd=False) as w:
        w.write(valid_raw)
    win28_path = tmp_path / "win28.teu"
    win28_path.write_bytes(buf28.getvalue())
    with pytest.raises(TEUValidationError, match="window_size"):
        validate_teu2_file(win28_path, cfg)

    # 6. Skippable frame (magic 0x184D2A50 LE = 50 2A 4D 18) leading and trailing rejected
    skip_frame = struct.pack("<II", 0x184D2A50, 4) + b"abcd"
    lead_skip = tmp_path / "lead_skip.teu"
    lead_skip.write_bytes(skip_frame + good_zst)
    with pytest.raises(TEUValidationError, match="Unrecognized update magic|Invalid zstd magic"):
        validate_update_file(lead_skip, cfg)

    trail_skip = tmp_path / "trail_skip.teu"
    trail_skip.write_bytes(good_zst + skip_frame)
    with pytest.raises(TEUValidationError, match="Trailing data|concatenated|skippable"):
        validate_teu2_file(trail_skip, cfg)

    # 7. Concatenated zstd frames
    concat_path = tmp_path / "concat.teu"
    concat_path.write_bytes(good_zst + good_zst)
    with pytest.raises(TEUValidationError, match="Trailing data|concatenated"):
        validate_teu2_file(concat_path, cfg)

    # 8. Trailing garbage after valid zstd frame
    trail_path = tmp_path / "trailing.teu"
    trail_path.write_bytes(good_zst + b"\x00")
    with pytest.raises(TEUValidationError, match="Trailing data|concatenated"):
        validate_teu2_file(trail_path, cfg)

    # 9. Truncated & corrupt zstd frame
    trunc_path = tmp_path / "truncated.teu"
    trunc_path.write_bytes(good_zst[:-4])
    with pytest.raises(TEUValidationError, match="Truncated|Corrupt"):
        validate_teu2_file(trunc_path, cfg)

    corrupt_path = tmp_path / "corrupt.teu"
    corrupt_path.write_bytes(b"\x28\xb5\x2f\xfd\xff\xff\xff\xff\xff\xff")
    with pytest.raises(TEUValidationError):
        validate_teu2_file(corrupt_path, cfg)

    # 10. Unrecognized leading magic
    bad_magic_path = tmp_path / "bad_magic.teu"
    bad_magic_path.write_bytes(b"NOPE" + b"\x00" * 128)
    with pytest.raises(TEUValidationError, match="Unrecognized update magic"):
        validate_update_file(bad_magic_path, cfg)


def test_teu2_malformed_header_sections_gaps_scales_and_values(tmp_path: Path) -> None:
    cfg = get_config("tiny")
    valid_raw, specs, schema_sha = _build_valid_raw_payload(cfg)
    n_tensors = len(specs)
    numel0 = specs[0][2]

    def _check_reject(raw: bytes, match: str, *, max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES) -> None:
        p = tmp_path / "bad.teu"
        p.write_bytes(_compress_single_frame(raw))
        with pytest.raises(TEUValidationError, match=match):
            validate_teu2_file(p, cfg, max_total_entries=max_total_entries)

    # Header checks
    _check_reject(valid_raw[:32], "too small")
    b = bytearray(valid_raw); b[0:4] = b"TEU9"
    _check_reject(bytes(b), "Invalid TEU2 magic")
    b = bytearray(valid_raw); struct.pack_into("<H", b, 4, 3)
    _check_reject(bytes(b), "Unsupported TEU2 version")
    b = bytearray(valid_raw); struct.pack_into("<H", b, 6, 1)
    _check_reject(bytes(b), "Non-zero reserved flags")
    b = bytearray(valid_raw); struct.pack_into("<I", b, 8, n_tensors + 1)
    _check_reject(bytes(b), "num_tensors mismatch")
    b = bytearray(valid_raw); b[24] ^= 0xFF
    _check_reject(bytes(b), "model_schema_sha256 mismatch")

    # num_sections > num_tensors rejected immediately after header
    b = bytearray(valid_raw); struct.pack_into("<I", b, 12, n_tensors + 1)
    _check_reject(bytes(b), "num_sections.*exceeds num_tensors")

    # header total_entries > max_total_entries rejected immediately
    _check_reject(valid_raw, "exceeds max_total_entries", max_total_entries=2)

    # Section count != num_sections
    b = bytearray(valid_raw); struct.pack_into("<I", b, 12, 2)
    _check_reject(bytes(b), "Truncated section header")

    # Leftover bytes after last section
    _check_reject(valid_raw + b"\x00", "Leftover bytes")

    # sum(n_entries) != header total_entries
    b = bytearray(valid_raw); struct.pack_into("<Q", b, 16, 4)
    _check_reject(bytes(b), "total_entries")

    def _wrap(sec: bytes, *, num_sections: int = 1, total_entries: int = 1) -> bytes:
        return (
            pack_teu2_header(
                num_tensors=n_tensors,
                num_sections=num_sections,
                total_entries=total_entries,
                model_schema_sha256=schema_sha,
            )
            + sec
        )

    u16_0 = struct.pack("<H", 0)

    # tensor_id >= num_tensors
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(n_tensors, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U16, 0, 1)
            + struct.pack("<f", 1.0) + u16_0 + b"\x01"
        ),
        "Invalid tensor_id",
    )

    # tensor_id not strictly increasing
    s0 = TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U16, 0, 1) + struct.pack("<f", 1.0) + u16_0 + b"\x01"
    s1 = TEU2_SECTION_PREFIX_STRUCT.pack(1, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U16, 0, 1) + struct.pack("<f", 1.0) + u16_0 + b"\x01"
    _check_reject(_wrap(s0 + s0, num_sections=2, total_entries=2), "strictly increasing")
    _check_reject(_wrap(s1 + s0, num_sections=2, total_entries=2), "strictly increasing")

    # Unknown dtype / index_mode / nonzero reserved
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 4, TEU2_INDEX_SPARSE_U16, 0, 1) + u16_0 + b"\x01"),
        "Unknown section dtype",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, 3, 0, 1) + struct.pack("<f", 1.0) + u16_0 + b"\x01"),
        "Unknown section index_mode",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U16, 1, 1) + struct.pack("<f", 1.0) + u16_0 + b"\x01"),
        "Non-zero reserved field",
    )

    # n_entries == 0, n_entries > numel, dense with n_entries != numel
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U16, 0, 0) + struct.pack("<f", 1.0), total_entries=0),
        "n_entries == 0",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U16, 0, numel0 + 1) + struct.pack("<f", 1.0), total_entries=numel0 + 1),
        "exceeds|n_entries",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_DENSE, 0, 1) + struct.pack("<f", 1.0) + b"\x01"),
        "Dense section.*n_entries",
    )

    # Gap 0 after first index (u16 and u32)
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U16, 0, 2)
            + struct.pack("<f", 1.0) + np.array([5, 0], dtype="<u2").tobytes() + b"\x01\x01",
            total_entries=2,
        ),
        "Zero gap",
    )
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U32, 0, 2)
            + struct.pack("<f", 1.0) + np.array([5, 0], dtype="<u4").tobytes() + b"\x01\x01",
            total_entries=2,
        ),
        "Zero gap",
    )

    # Truncated index array
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U32, 0, 2)
            + struct.pack("<f", 1.0) + b"\x00\x00\x00",
            total_entries=2,
        ),
        "Truncated index array",
    )

    # Index >= numel (u32 direct and cumulative)
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U32, 0, 1)
            + struct.pack("<f", 1.0) + struct.pack("<I", numel0) + b"\x01"
        ),
        "out of range",
    )
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U32, 0, 2)
            + struct.pack("<f", 1.0) + np.array([numel0 - 1, 1], dtype="<u4").tobytes() + b"\x01\x01",
            total_entries=2,
        ),
        "out of range",
    )

    # Scale NaN, Inf, negative, AND -0.0 (sign bit set!)
    for bad_sc in (float("nan"), float("inf"), -0.1, -0.0):
        _check_reject(
            _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, 0, TEU2_INDEX_SPARSE_U16, 0, 1) + struct.pack("<f", bad_sc) + u16_0 + b"\x01"),
            "int8 scale",
        )

    # dtype 3 with scale_block == 0
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_INT8_BLOCK, TEU2_INDEX_SPARSE_U16, 0, 1) + struct.pack("<If", 0, 1.0) + u16_0 + b"\x01"),
        "scale_block == 0",
    )

    # Non-finite decoded values: fp16 NaN/Inf, bf16 NaN/Inf, int8 * huge scale -> Inf
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_FP16, TEU2_INDEX_SPARSE_U16, 0, 1) + u16_0 + struct.pack("<H", 0x7E00)),
        "Non-finite decoded value",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_FP16, TEU2_INDEX_SPARSE_U16, 0, 1) + u16_0 + struct.pack("<H", 0x7C00)),
        "Non-finite decoded value",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_BF16, TEU2_INDEX_SPARSE_U16, 0, 1) + u16_0 + struct.pack("<H", 0x7FC0)),
        "Non-finite decoded value",
    )
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_BF16, TEU2_INDEX_SPARSE_U16, 0, 1) + u16_0 + struct.pack("<H", 0xFF80)),
        "Non-finite decoded value",
    )
    _check_reject(
        _wrap(
            TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_INT8, TEU2_INDEX_SPARSE_U16, 0, 1)
            + struct.pack("<f", 3.0e38) + u16_0 + np.array([127], dtype=np.int8).tobytes()
        ),
        "Non-finite decoded value",
    )

    # Truncated section value bytes
    _check_reject(
        _wrap(TEU2_SECTION_PREFIX_STRUCT.pack(0, TEU2_DTYPE_FP16, TEU2_INDEX_SPARSE_U16, 0, 1) + u16_0 + b"\x01"),
        "Truncated value data",
    )


# ---------------------------------------------------------------------------
# 4. TEU1 backward compatibility (Section 6b)
# ---------------------------------------------------------------------------

def test_teu1_compatibility_preserved_even_with_small_max_update_bytes(tmp_path: Path) -> None:
    cfg = get_config("tiny")
    delta = _make_sparse_delta(cfg, seed=31)
    teu1_path = tmp_path / "v1.teu"
    encode_sparse_delta(delta, cfg, teu1_path, chunk_size=4096, k=16, base_head_seq=17)

    # TEU1 validates even if max_update_bytes is configured smaller than TEU1 file size
    hdr = validate_update_file(
        teu1_path,
        cfg,
        expected_chunk_size=4096,
        expected_k=16,
        max_update_bytes=1024,
    )
    assert hdr.version == 1
    assert hdr.base_head_seq == 17
    assert read_teu_header(teu1_path).base_head_seq == 17
    assert read_update_header(teu1_path).base_head_seq == 17

    # read_teu_header stays TEU1-only (rejects or fails magic check on TEU2)
    teu2_path = tmp_path / "v2.teu"
    encode_teu2(delta, cfg, teu2_path, max_update_bytes=32_000, base_head_seq=18)
    assert read_update_header(teu2_path).base_head_seq == 18
    # read_teu_header on a tiny TEU2 file (< 128 bytes or non-TEU1 magic) does NOT return magic=TEU2
    try:
        h = read_teu_header(teu2_path)
        assert h.magic != b"TEU2"
    except TEUValidationError:
        pass


# ---------------------------------------------------------------------------
# 5. Budget binary search, deterministic tie-breaking, streaming threshold
# ---------------------------------------------------------------------------

def test_teu2_budget_binary_search_and_tie_breaking(tmp_path: Path) -> None:
    cfg = get_config("tiny")
    delta = _make_sparse_delta(cfg, seed=7)

    budget = 10_000
    out = tmp_path / "tight.teu"
    sha, recon = encode_teu2(
        delta, cfg, out, max_update_bytes=budget, dtype="int8", return_reconstructed=True
    )
    assert recon is not None
    assert out.stat().st_size <= budget
    hdr = validate_teu2_file(out, cfg, max_update_bytes=budget)
    assert hdr.total_entries > 0

    state = _zero_state(cfg)
    apply_teu2_to_state(out, state, cfg)
    for name in state:
        assert torch.equal(state[name], recon[name])

    # Deterministic tie-breaking
    tie_delta = _zero_state(cfg)
    specs = list(_iter_parameter_specs(cfg))
    tie_delta[specs[0][0]].view(-1)[:500] = 0.5
    tie_delta[specs[1][0]].view(-1)[:500] = -0.5
    out_a = tmp_path / "tie_a.teu"
    out_b = tmp_path / "tie_b.teu"
    sha_a, _ = encode_teu2(tie_delta, cfg, out_a, max_update_bytes=300, dtype="int8")
    sha_b, _ = encode_teu2(tie_delta, cfg, out_b, max_update_bytes=300, dtype="int8")
    assert sha_a == sha_b
    assert out_a.read_bytes() == out_b.read_bytes()

    # Streaming threshold path (cached_abs=None) matches exact partition path
    specs_full, _ = _model_specs_and_sha(cfg)
    abs_list = []
    for name, _, _ in specs_full:
        a = np.abs(delta[name].numpy().reshape(-1))
        abs_list.append(a[a > 0])
    all_abs = np.concatenate(abs_list)
    nnz = int(all_abs.size)
    tau_exact, gt_exact = _find_global_threshold_for_k(
        delta, specs_full, 200, nnz, float(all_abs.min()), float(all_abs.max()), all_abs
    )
    tau_stream, gt_stream = _find_global_threshold_for_k(
        delta, specs_full, 200, nnz, float(all_abs.min()), float(all_abs.max()), None
    )
    assert tau_stream == tau_exact
    assert gt_stream == gt_exact


# ---------------------------------------------------------------------------
# 6. Mixed TEU1 + TEU2 log replay + norm cap 1e-2 + incremental norms
# ---------------------------------------------------------------------------

def test_mixed_teu1_teu2_replay_norm_cap_1e2_and_incremental_norms(tmp_path: Path) -> None:
    assert DEFAULT_NORM_CAP_RATIO == 1e-2
    assert DEFAULT_NORM_CAP_FLOOR == 1.0
    assert DEFAULT_SUBMISSION_MAX_BYTES == max(EXPECTED_35B_UPDATE_BYTES, DEFAULT_MAX_UPDATE_BYTES)

    genesis_dir = tmp_path / "genesis"
    init_checkpoint("tiny", genesis_dir, seed=0, dtype="bfloat16", offline=True)
    cfg = get_config("tiny")
    genesis_hash = "cd" * 32

    live = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)
    ref = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)

    updates_meta: list[dict] = []
    paths: dict[int, Path] = {}
    ckpt2_dir = tmp_path / "ckpt_seq2"
    ckpt2_hash = ""

    specs = list(_iter_parameter_specs(cfg))
    idx_by_name = {name: i for i, (name, _, _) in enumerate(specs)}

    for seq in range(1, 6):
        delta = _make_sparse_delta(cfg, seed=200 + seq)
        if seq == 1:
            delta["model.embed_tokens.weight"].fill_(5.0)
        if seq == 4:
            delta["model.loop_adaln_scale"][0, :16] = 0.2  # norm = 0.8 > 1e-2 * 1.0 -> capped!

        p = tmp_path / f"u{seq}.teu"
        if seq in (1, 5):
            sha, _ = encode_sparse_delta(delta, cfg, p, chunk_size=4096, k=16, base_head_seq=seq - 1)
        elif seq == 2:
            sha, _ = encode_teu2(delta, cfg, p, dtype="auto", base_head_seq=seq - 1)
        elif seq == 3:
            sha, _ = encode_teu2(delta, cfg, p, dtype="fp16", base_head_seq=seq - 1)
        else:
            sha, _ = encode_teu2(delta, cfg, p, dtype="int8-block", scale_block=16, base_head_seq=seq - 1)

        paths[seq] = p
        do_snap = seq == 2
        prev_hash = live.head_hash

        scales_hex, new_hash = live.apply_update(p, sha, checkpoint_snap=do_snap)
        ref.invalidate_norm_cache()
        ref_scales, ref_hash = ref.apply_update(p, sha, checkpoint_snap=do_snap)
        assert scales_hex == ref_scales
        assert new_hash == ref_hash

        if seq == 1:
            assert str(idx_by_name["model.embed_tokens.weight"]) in scales_hex
        if seq == 4:
            assert str(idx_by_name["model.loop_adaln_scale"]) in scales_hex

        sq_cached = live._ensure_tensor_sq_norms_f64()
        for layout in live.schema.tensors:
            exact = _tensor_l2_norm_f64(live.state[layout.name])
            cached = math.sqrt(max(0.0, sq_cached[layout.name]))
            assert math.isclose(cached, exact, rel_tol=1e-10, abs_tol=1e-12), (
                f"Norm drift on {layout.name} at seq={seq}: cached={cached} exact={exact}"
            )

        if do_snap:
            live.export_bf16_checkpoint(ckpt2_dir, seq=seq)
            ckpt2_hash = new_hash

        updates_meta.append(
            {
                "seq": seq,
                "kind": "update",
                "prev_head_hash": prev_hash,
                "head_hash": new_hash,
                "update_sha256": sha,
                "tensor_scales_hex": scales_hex,
                "checkpoint_snap": do_snap,
            }
        )

    rep_gen = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)
    rep_gen.replay_updates(updates_meta, lambda e: paths[int(e["seq"])])
    assert rep_gen.head_seq == 5
    assert rep_gen.head_hash == live.head_hash
    for name in live.state:
        assert torch.equal(rep_gen.state[name], live.state[name])

    rep_ckpt = FP32MasterState.from_checkpoint(ckpt2_dir, cfg, head_seq=2, head_hash=ckpt2_hash)
    rep_ckpt.replay_updates(updates_meta, lambda e: paths[int(e["seq"])])
    assert rep_ckpt.head_seq == 5
    assert rep_ckpt.head_hash == live.head_hash
    for name in live.state:
        assert torch.equal(rep_ckpt.state[name], live.state[name])


# ---------------------------------------------------------------------------
# 7. Validator rejection & scorer patch cache byte bound
# ---------------------------------------------------------------------------

def test_validator_apply_loop_rejects_bad_teu2_and_accepts_good_teu2(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        work_dir=tmp_path / "val",
        max_update_bytes=64_000,
        checkpoint_interval_seconds=0.0,
    )
    init_stream_genesis(cfg, start_block=500, offline=True, seed=0)
    model_cfg = get_config("tiny")

    delta = _make_sparse_delta(model_cfg, seed=13)
    good_p = tmp_path / "good.teu"
    sha_good, _ = encode_teu2(delta, model_cfg, good_p, max_update_bytes=32_000, base_head_seq=0)

    bad_p = tmp_path / "bad.teu"
    bad_bytes = good_p.read_bytes() + b"trailing"
    bad_p.write_bytes(bad_bytes)
    sha_bad = hashlib.sha256(bad_bytes).hexdigest()

    hk = "5FMinerTEU2Hotkey1111111111111111111111111111111"
    with StreamStateDB(cfg.state_db_path) as db:
        db.record_block_commitments(
            501,
            [
                {
                    "block_number": 501,
                    "extrinsic_index": 1,
                    "uid": 5,
                    "hotkey": hk,
                    "sha256_hex": sha_bad,
                    "object_key": str(bad_p),
                    "commit_timestamp_utc": "2026-12-26T18:00:00Z",
                    "raw_payload": f"m1s:1:{sha_bad}:{bad_p}",
                },
                {
                    "block_number": 501,
                    "extrinsic_index": 2,
                    "uid": 5,
                    "hotkey": hk,
                    "sha256_hex": sha_good,
                    "object_key": str(good_p),
                    "commit_timestamp_utc": "2026-12-26T18:00:00Z",
                    "raw_payload": f"m1s:1:{sha_good}:{good_p}",
                },
            ],
        )
        master = recover_master_state(cfg, db, device="cpu")
        engine = StreamApplyEngine(cfg, db, master)
        try:
            engine.step_once(wait_prefetch=True)
            applied = engine.step_once(wait_prefetch=True)
        finally:
            engine.shutdown(wait=True)

        assert len(applied) == 1
        assert applied[0]["seq"] == 1
        assert applied[0]["update_sha256"] == sha_good
        # Bad commit was rejected with invalid_teu:... and staged file removed
        row = db._conn.execute(
            "SELECT status, reject_reason FROM stream_commitments WHERE block_number=501 AND extrinsic_index=1"
        ).fetchone()
        assert row is not None
        assert row["status"] == "skipped"
        assert str(row["reject_reason"]).startswith("invalid_teu:")
        assert not (cfg.staging_dir / "501_1.teu").exists()


def test_scorer_patch_cache_byte_bound_evicts_oldest(tmp_path: Path) -> None:
    cfg = StreamConfig(
        model_scale="tiny",
        work_dir=tmp_path / "val_sc",
        scorer_patch_cache_size=16,
        scorer_patch_cache_max_bytes=2500,  # each 100-entry patch is 1200 bytes -> holds at most 2
    )
    init_stream_genesis(cfg, start_block=1, offline=True, seed=0)

    class _DummyEval:
        def sync_from_fp32(self, fp32_state): pass
        def evaluate_sequences(self, token_sequences): return 1.0, [1.0], 10

    with StreamStateDB(cfg.state_db_path) as db:
        worker = StreamScorerWorker(
            cfg, db, gpu_id=0, num_scorers=1, evaluator=_DummyEval(), offline=True
        )
        for seq in (1, 2, 3):
            p = {
                "t": (
                    np.arange(100, dtype=np.uint32),
                    np.zeros(100, dtype=np.float32),
                    np.ones(100, dtype=np.float32),
                )
            }
            worker._store_patch(_CachedSeqPatch(seq=seq, prev_head_hash="a", head_hash="b", patch=p))

        assert sorted(worker._patch_cache.keys()) == [2, 3]
        assert worker._patch_cache_total_bytes == 2400

        # A single patch larger than max_bytes (3600 > 2500) is not cached and does not evict existing
        big_p = {
            "t": (
                np.arange(300, dtype=np.uint32),
                np.zeros(300, dtype=np.float32),
                np.ones(300, dtype=np.float32),
            )
        }
        worker._store_patch(_CachedSeqPatch(seq=4, prev_head_hash="b", head_hash="c", patch=big_p))
        assert sorted(worker._patch_cache.keys()) == [2, 3]
