from pathlib import Path
from unittest.mock import patch
import hashlib
import io

import torch

from teutonic_m1.sync import loo
from test_run10 import _TINY_2D_SHAPE, _make_run10_validator, _tiny_cfg, _write_lora_safetensors


def _files(tmp_path: Path):
    torch.manual_seed(7)
    a = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    original = _write_lora_safetensors(tmp_path / "original.safetensors", a_mat=a, b_mat=b, lora_alpha=4, rank=4)
    copy = _write_lora_safetensors(tmp_path / "copy.safetensors", a_mat=a * 2, b_mat=b * 0.475, lora_alpha=4, rank=4)
    other = _write_lora_safetensors(
        tmp_path / "other.safetensors",
        a_mat=torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1,
        lora_alpha=4, rank=4,
    )
    return original, copy, other


def test_cross_epoch_copies_rejected_and_own_carryover_allowed(tmp_path: Path):
    original, copy, other = _files(tmp_path)
    # The copy commits before the original miner resubmits; only the copy is rejected.
    rejected = loo.screen_run10_submissions(
        [copy, original, other], [20, 10, 30], _tiny_cfg(),
        commit_orders=[(100, 1), (100, 2), (100, 3)],
        previous=[(5, 10, original), (6, 20, copy)],
    )
    assert rejected == {0: "duplicate_effective_update: matches uid=10 from epoch=5"}


def test_cross_epoch_validator_restores_recent_files(tmp_path: Path):
    original, copy, _ = _files(tmp_path)
    v = _make_run10_validator(tmp_path, None)
    content = original.read_bytes()
    missing = tmp_path / "work" / "staging" / "missing.teu"
    for epoch, status, path in [
        (1, "accepted", original),
        (2, "accepted", original),
        (3, "screened_out", copy),
        (5, "discarded", original),
        (6, "accepted", missing),
    ]:
        v.db.open_epoch(
            epoch=epoch, open_block=100 + epoch * 10, close_block=109 + epoch * 10,
            base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
            base_checkpoint_local_dir=str(tmp_path / "genesis"),
        )
        blk = 101 + epoch * 10
        v.db.insert_submission(
            epoch=epoch, block_number=blk, extrinsic_index=0, uid=10,
            hotkey="hk10", sha256_hex=hashlib.sha256(content + bytes([epoch])).hexdigest(),
            object_key=f"submissions/{epoch}",
            commit_timestamp_utc="2026-12-29T00:00:00Z",
        )
        v.db.update_submission(epoch, blk, 0, status=status, local_path=str(path))

    with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: io.BytesIO(content + bytes([6]))) as opened:
        refs = v._previous_duplicate_references(7)
        assert "/epoch_0006/submissions/" in opened.call_args.args[0].full_url
    assert refs == [(2, 10, str(original)), (5, 10, str(original)), (6, 10, str(missing))]
    v.db.close()
