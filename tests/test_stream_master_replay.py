"""Tests for hash chain, bf16 checkpoint snap boundary, and bit-exact replay (Section 13.3)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs, init_checkpoint
from teutonic_m1.stream.master import FP32MasterState, HashChainError
from teutonic_m1.stream.wire import encode_sparse_delta


def _make_teu(cfg, out_path: Path, seed: int, scale: float = 0.02) -> str:
    gen = torch.Generator().manual_seed(seed)
    delta = {
        name: torch.randn(shape, generator=gen, dtype=torch.float32) * scale
        for name, shape, _ in _iter_parameter_specs(cfg)
    }
    sha, _ = encode_sparse_delta(delta, cfg, out_path, chunk_size=4096, k=16)
    return sha


def test_checkpoint_snap_replay_bit_exact_and_tamper_detection(tmp_path: Path) -> None:
    genesis_dir = tmp_path / "genesis"
    init_checkpoint("tiny", genesis_dir, seed=0, dtype="bfloat16", offline=True)
    cfg = get_config("tiny")
    genesis_hash = "ab" * 32

    live = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)

    # Apply 4 updates: seq=1 (no snap), seq=2 (checkpoint_snap=True!), seq=3 (no snap), seq=4 (no snap)
    log_entries: list[dict] = []
    teu_paths: dict[int, Path] = {}
    ckpt2_dir = tmp_path / "ckpt_seq2"
    ckpt2_hash = ""

    for seq in range(1, 5):
        p = tmp_path / f"u{seq}.teu"
        sha = _make_teu(cfg, p, seed=100 + seq, scale=0.05 if seq == 1 else 0.01)
        teu_paths[seq] = p
        prev_hash = live.head_hash
        do_snap = seq == 2
        scales_hex, new_hash = live.apply_update(
            p, sha, norm_cap_ratio=1e-3, norm_cap_floor=1.0, checkpoint_snap=do_snap
        )
        if do_snap:
            live.export_bf16_checkpoint(ckpt2_dir, seq=seq)
            ckpt2_hash = new_hash
        log_entries.append(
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

    # 1. Replaying from genesis matches live master bit-for-bit
    from_genesis = FP32MasterState.from_checkpoint(
        genesis_dir, cfg, head_seq=0, head_hash=genesis_hash
    )
    from_genesis.replay_updates(log_entries, lambda e: teu_paths[int(e["seq"])])
    assert from_genesis.head_seq == live.head_seq == 4
    assert from_genesis.head_hash == live.head_hash
    for name in live.state:
        assert torch.equal(from_genesis.state[name], live.state[name]), f"Genesis replay mismatch on {name}"

    # 2. Loading checkpoint_2 (bf16 -> fp32) + replaying seq 3..4 matches live master bit-for-bit!
    from_ckpt2 = FP32MasterState.from_checkpoint(
        ckpt2_dir, cfg, head_seq=2, head_hash=ckpt2_hash
    )
    from_ckpt2.replay_updates(log_entries, lambda e: teu_paths[int(e["seq"])])
    assert from_ckpt2.head_seq == live.head_seq == 4
    assert from_ckpt2.head_hash == live.head_hash
    for name in live.state:
        assert torch.equal(from_ckpt2.state[name], live.state[name]), f"Ckpt2 replay mismatch on {name}"

    # 3. Tampering with update hash, scale, or checkpoint_snap breaks hash chain verification
    # 3a. Tampered checkpoint_snap flag
    bad_snap = [dict(e) for e in log_entries]
    bad_snap[1]["checkpoint_snap"] = False
    m1 = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)
    with pytest.raises(HashChainError, match="head_hash mismatch"):
        m1.replay_updates(bad_snap, lambda e: teu_paths[int(e["seq"])])

    # 3b. Tampered tensor_scales_hex
    bad_scale = [dict(e) for e in log_entries]
    bad_scale[0]["tensor_scales_hex"] = {"0": "3f000000"}
    m2 = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)
    with pytest.raises(HashChainError, match="head_hash mismatch"):
        m2.replay_updates(bad_scale, lambda e: teu_paths[int(e["seq"])])

    # 3c. Tampered update_sha256
    bad_sha = [dict(e) for e in log_entries]
    bad_sha[2]["update_sha256"] = "00" * 32
    m3 = FP32MasterState.from_checkpoint(genesis_dir, cfg, head_seq=0, head_hash=genesis_hash)
    with pytest.raises(HashChainError, match="SHA-256 mismatch"):
        m3.replay_updates(bad_sha, lambda e: teu_paths[int(e["seq"])])
