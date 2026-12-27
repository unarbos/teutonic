"""Unit tests for SN3 Run 5 full-model 10% sparse chunk-bitmap + int4 TEU2 format."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import zstandard as zstd

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.config import (
    DEFAULT_SPARSE_CHUNK_SIZE,
    DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    TEU2_DTYPE_INT4_BLOCK,
    TEU2_INDEX_CHUNK_BITMAP,
    StreamConfig,
)
from teutonic_m1.stream.master import FP32MasterState
from teutonic_m1.stream.teu2 import (
    TEU2_SECTION_PREFIX_STRUCT,
    TEUValidationError,
    apply_teu2_to_state,
    compute_teu2_tensor_delta_norms,
    decompress_teu2_file,
    encode_sparse_bitmap_teu2,
    max_k_for_chunk_len,
    pack_teu2_header,
    validate_teu2_file,
    validate_teu2_sparse_full_model,
    _model_specs_and_sha,
)


def _make_tiny_state(seed: int = 0) -> tuple[object, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    cfg = get_config("tiny")
    gen = torch.Generator().manual_seed(seed)
    base: dict[str, torch.Tensor] = {}
    deltas: dict[str, torch.Tensor] = {}
    for name, shape, _numel in _iter_parameter_specs(cfg):
        base[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5
        deltas[name] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.01
    return cfg, base, deltas


def test_sparse_bitmap_roundtrip_bit_exact_and_patch(tmp_path: Path) -> None:
    cfg, base, deltas = _make_tiny_state(seed=7)
    out_path = tmp_path / "run5_valid.teu"

    sha_hex, recon, stats = encode_sparse_bitmap_teu2(
        deltas,
        cfg,
        out_path,
        chunk_size=DEFAULT_SPARSE_CHUNK_SIZE,
        max_k_per_chunk=DEFAULT_SPARSE_MAX_K_PER_CHUNK,
        zstd_level=1,
        base_head_seq=42,
        return_reconstructed=True,
    )
    assert len(sha_hex) == 64
    assert recon is not None
    assert stats["index_mode"] == TEU2_INDEX_CHUNK_BITMAP
    assert stats["num_sections"] == len(base)

    hdr = validate_teu2_file(out_path, cfg)
    assert hdr.base_head_seq == 42
    assert hdr.num_sections == len(base)

    ok, reason, vstats = validate_teu2_sparse_full_model(out_path, cfg)
    assert ok, f"Expected valid Run 5 update, got reason={reason} stats={vstats}"
    assert reason is None
    assert vstats["nonzero_tensors"] == len(base)

    # Check delta norms match reconstructed tensors in float64
    norms = compute_teu2_tensor_delta_norms(out_path, cfg)
    for idx, (name, _shape, _numel) in enumerate(_iter_parameter_specs(cfg)):
        expected_norm = float(torch.linalg.vector_norm(recon[name].to(torch.float64)).item())
        assert abs(norms[idx] - expected_norm) <= 1e-6 * max(1.0, expected_norm)

    # Apply to state and verify bit-exact equality with base + recon, plus patch_out & delta_sq_out
    state = {k: v.clone() for k, v in base.items()}
    delta_sq: dict[str, float] = {}
    patches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    n_applied = apply_teu2_to_state(
        out_path,
        state,
        cfg,
        delta_sq_out=delta_sq,
        patch_out=patches,
    )
    assert n_applied == len(base)
    for name in base:
        expected = (base[name] + recon[name]).to(torch.float32)
        assert torch.equal(state[name], expected), f"Mismatch in tensor {name}"
        old_sq = float(torch.sum(base[name].to(torch.float64) ** 2).item())
        new_sq = float(torch.sum(state[name].to(torch.float64) ** 2).item())
        assert abs((new_sq - old_sq) - delta_sq[name]) <= 1e-5 * max(1.0, abs(new_sq - old_sq))
        # Undo via patch restores base bit-for-bit
        pos, old_v, new_v = patches[name]
        flat = state[name].view(-1).numpy()
        assert np.array_equal(flat[pos], new_v)
        flat[pos] = old_v
        assert torch.equal(state[name], base[name])


def test_reject_lm_head_only_and_zero_scale_spoof(tmp_path: Path) -> None:
    cfg, _base, deltas = _make_tiny_state(seed=11)

    # 1. Only lm_head non-zero -> rejected (<95% tensor coverage)
    single_key = "lm_head.weight" if "lm_head.weight" in deltas else next(iter(deltas.keys()))
    lm_only = {single_key: deltas[single_key]}
    p_lm = tmp_path / "lm_only.teu"
    encode_sparse_bitmap_teu2(lm_only, cfg, p_lm, zstd_level=1)
    ok, reason, _ = validate_teu2_sparse_full_model(p_lm, cfg)
    assert not ok
    assert reason == "sparse_full_model_insufficient_coverage"

    # 2. Craft a spoofed file where all tensors have 1 active bit in bitmap,
    #    but only 1 tensor has scale > 0 (rest have scale == 0.0) -> rejected!
    specs, schema_sha = _model_specs_and_sha(cfg)
    sb = DEFAULT_SPARSE_CHUNK_SIZE
    buf = bytearray()
    buf.extend(
        pack_teu2_header(
            num_tensors=len(specs),
            num_sections=len(specs),
            total_entries=len(specs),
            model_schema_sha256=schema_sha,
            base_head_seq=0,
        )
    )
    for tid, (_nm, _sh, numel) in enumerate(specs):
        n_chunks = (numel + sb - 1) // sb
        scales = np.zeros(n_chunks, dtype="<f4")
        if tid == 0:
            scales[0] = np.float32(0.01)
        bm = np.zeros((numel + 7) // 8, dtype=np.uint8)
        bm[0] = np.uint8(1)  # 1 active bit at index 0
        vals = np.array([np.uint8(9)], dtype=np.uint8)  # q = +1 (low nibble = 9, high = 0)
        buf.extend(TEU2_SECTION_PREFIX_STRUCT.pack(tid, TEU2_DTYPE_INT4_BLOCK, TEU2_INDEX_CHUNK_BITMAP, 0, 1))
        buf.extend(struct.pack("<I", sb))
        buf.extend(scales.tobytes())
        buf.extend(bm.tobytes())
        buf.extend(vals.tobytes())
    p_spoof = tmp_path / "spoof_zero_scales.teu"
    p_spoof.write_bytes(zstd.ZstdCompressor(level=1).compress(bytes(buf)))
    ok2, reason2, stats2 = validate_teu2_sparse_full_model(p_spoof, cfg)
    assert not ok2
    assert reason2 == "sparse_full_model_insufficient_coverage"
    assert stats2["nonzero_tensors"] == 1


def test_reject_popcount_over_10pct_cap(tmp_path: Path) -> None:
    cfg, _base, _deltas = _make_tiny_state(seed=13)
    specs, schema_sha = _model_specs_and_sha(cfg)
    sb = DEFAULT_SPARSE_CHUNK_SIZE
    # Find a tensor with numel >= 4096 and put 409 active bits in chunk 0 (exceeds cap 408)
    big_tid, (_nm, _sh, big_numel) = next((i, s) for i, s in enumerate(specs) if s[2] >= sb)
    n_chunks = (big_numel + sb - 1) // sb
    scales = np.full(n_chunks, np.float32(0.01), dtype="<f4")
    mask = np.zeros(big_numel, dtype=bool)
    mask[: DEFAULT_SPARSE_MAX_K_PER_CHUNK + 1] = True  # 409 > 408!
    bm = np.packbits(mask, bitorder="little")
    n_entries = int(mask.sum())
    vals = np.full((n_entries + 1) // 2, np.uint8(0x99), dtype=np.uint8)
    if n_entries & 1:
        vals[-1] = np.uint8(0x09)
    buf = bytearray(
        pack_teu2_header(
            num_tensors=len(specs),
            num_sections=1,
            total_entries=n_entries,
            model_schema_sha256=schema_sha,
            base_head_seq=0,
        )
    )
    buf.extend(TEU2_SECTION_PREFIX_STRUCT.pack(big_tid, TEU2_DTYPE_INT4_BLOCK, TEU2_INDEX_CHUNK_BITMAP, 0, n_entries))
    buf.extend(struct.pack("<I", sb))
    buf.extend(scales.tobytes())
    buf.extend(bm.tobytes())
    buf.extend(vals.tobytes())
    p_over = tmp_path / "over_popcount.teu"
    p_over.write_bytes(zstd.ZstdCompressor(level=1).compress(bytes(buf)))

    with pytest.raises(TEUValidationError, match="popcount"):
        validate_teu2_file(p_over, cfg)

    ok, reason, _ = validate_teu2_sparse_full_model(p_over, cfg)
    assert not ok
    assert reason == "sparse_full_model_popcount_exceeded"


def test_norm_cap_0_03_and_master_replay(tmp_path: Path) -> None:
    cfg, base, deltas = _make_tiny_state(seed=19)
    # Blow up deltas so per-tensor norm cap c=0.03 definitely triggers
    big_deltas = {k: v * 50.0 for k, v in deltas.items()}
    out_path = tmp_path / "big_run5.teu"
    sha_hex, _recon, _stats = encode_sparse_bitmap_teu2(big_deltas, cfg, out_path, zstd_level=1)

    m1 = FP32MasterState(
        state={k: v.clone() for k, v in base.items()},
        model_config=cfg,
        head_seq=0,
        head_hash="0" * 64,
    )
    scales_hex, new_hash = m1.apply_update(
        out_path,
        sha_hex,
        norm_cap_ratio=0.03,
        norm_cap_floor=1.0,
    )
    assert len(scales_hex) > 0, "Expected per-tensor norm cap c=0.03 to clip large deltas"

    # Replay on a second master using recorded_tensor_scales_hex must match bit-for-bit
    m2 = FP32MasterState(
        state={k: v.clone() for k, v in base.items()},
        model_config=cfg,
        head_seq=0,
        head_hash="0" * 64,
    )
    _, replay_hash = m2.apply_update(
        out_path,
        sha_hex,
        recorded_tensor_scales_hex=scales_hex,
    )
    assert replay_hash == new_hash
    for name in base:
        assert torch.equal(m1.state[name], m2.state[name])
        # Effective delta norm must not exceed 0.03 * max(||W_base||, 1.0) + tiny fp32 tolerance
        w_norm = float(torch.linalg.vector_norm(base[name].to(torch.float64)).item())
        d_norm = float(torch.linalg.vector_norm((m1.state[name] - base[name]).to(torch.float64)).item())
        cap = 0.03 * max(w_norm, 1.0)
        assert d_norm <= cap * 1.001, f"Tensor {name} exceeded c=0.03 cap: {d_norm} > {cap}"
