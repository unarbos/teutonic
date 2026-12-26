"""Tests for per-tensor norm capping, zero-tensor floor, and exact scale replay (Section 13.2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import init_checkpoint
from teutonic_m1.stream.master import FP32MasterState
from teutonic_m1.stream.wire import (
    build_canonical_schema,
    compute_tensor_delta_norms,
    encode_sparse_delta,
    hex_to_float32,
)


def test_norm_cap_oversized_and_zero_floor_and_replay(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "genesis"
    init_checkpoint("tiny", ckpt_dir, seed=0, dtype="bfloat16", offline=True)
    cfg = get_config("tiny")
    schema = build_canonical_schema(cfg, chunk_size=4096, k=16)

    master = FP32MasterState.from_checkpoint(ckpt_dir, cfg, head_seq=0, head_hash="00" * 32)
    master_replay = FP32MasterState.from_checkpoint(ckpt_dir, cfg, head_seq=0, head_hash="00" * 32)

    # Confirm loop_adaln_scale is zero-initialized
    adaln_name = "model.loop_adaln_scale"
    assert torch.count_nonzero(master.state[adaln_name]).item() == 0

    # Construct a delta where:
    # - embed_tokens has a huge oversized delta (should be norm-capped)
    # - model.norm.weight has a tiny delta (should NOT be capped, omitted from tensor_scales_hex)
    # - model.loop_adaln_scale (zero-initialized!) has a small non-zero delta (uses norm_cap_floor)
    delta: dict[str, torch.Tensor] = {
        t.name: torch.zeros(t.shape, dtype=torch.float32) for t in schema.tensors
    }
    delta["model.embed_tokens.weight"].fill_(10.0)
    delta["model.norm.weight"][0] = 1e-5
    delta[adaln_name][0, :16] = 0.05  # norm = sqrt(16 * 0.05^2) = 0.2 > 1e-3 * 1.0 -> capped to 1e-3

    teu_path = tmp_path / "delta.teu"
    sha, _ = encode_sparse_delta(delta, cfg, teu_path, chunk_size=4096, k=16)

    norm_cap_ratio = 1e-3
    norm_cap_floor = 1.0

    # Pre-capture norms
    w_embed_before = master.state["model.embed_tokens.weight"].clone()
    w_embed_norm = float(torch.linalg.vector_norm(w_embed_before.double()).item())
    delta_norms = compute_tensor_delta_norms(teu_path, cfg)

    idx_by_name = {t.name: t.index for t in schema.tensors}
    embed_idx = idx_by_name["model.embed_tokens.weight"]
    norm_idx = idx_by_name["model.norm.weight"]
    adaln_idx = idx_by_name[adaln_name]

    scales_hex, new_hash = master.apply_update(
        teu_path,
        sha,
        norm_cap_ratio=norm_cap_ratio,
        norm_cap_floor=norm_cap_floor,
        checkpoint_snap=False,
    )

    # 1. Oversized embed_tokens was capped
    assert str(embed_idx) in scales_hex
    expected_embed_scale = np.float32((norm_cap_ratio * max(w_embed_norm, norm_cap_floor)) / delta_norms[embed_idx])
    assert hex_to_float32(scales_hex[str(embed_idx)]) == expected_embed_scale
    applied_embed_delta = master.state["model.embed_tokens.weight"] - w_embed_before
    applied_embed_norm = float(torch.linalg.vector_norm(applied_embed_delta.double()).item())
    assert math.isclose(applied_embed_norm, norm_cap_ratio * w_embed_norm, rel_tol=1e-4)

    # 2. Within-cap model.norm.weight omitted from tensor_scales_hex (scale == 1.0)
    assert str(norm_idx) not in scales_hex

    # 3. Zero-initialized loop_adaln_scale used norm_cap_floor (1.0) and is NOT frozen at 0!
    assert str(adaln_idx) in scales_hex
    adaln_applied_norm = float(torch.linalg.vector_norm(master.state[adaln_name].double()).item())
    assert adaln_applied_norm > 0.0
    assert math.isclose(adaln_applied_norm, norm_cap_ratio * norm_cap_floor, rel_tol=1e-4)

    # 4. Replaying recorded tensor_scales_hex produces bit-identical fp32 tensors
    replay_scales, replay_hash = master_replay.apply_update(
        teu_path,
        sha,
        recorded_tensor_scales_hex=scales_hex,
        checkpoint_snap=False,
    )
    assert replay_scales == scales_hex
    assert replay_hash == new_hash
    for name in master.state:
        assert torch.equal(master.state[name], master_replay.state[name])
