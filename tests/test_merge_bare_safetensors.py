"""Regression: live miner submissions are staged as a bare adapter_model.safetensors
(no adapter_config.json); merge_loras must read r / lora_alpha from the safetensors metadata."""

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from teutonic_m1 import config
from teutonic_m1.protocol.merge import _load_adapter_spec, merge_loras

from test_protocol import make_base_checkpoint, make_lora_adapter


def _strip_config_add_metadata(adapter_dir: Path, r: int, alpha: float) -> Path:
    tensors = load_file(str(adapter_dir / config.ADAPTER_WEIGHTS_FILE))
    save_file(
        tensors,
        str(adapter_dir / config.ADAPTER_WEIGHTS_FILE),
        metadata={
            "format_version": "2",
            "adapter_type": "teutonic_full_layer_v2",
            "r": str(r),
            "lora_alpha": str(alpha),
            "format": "pt",
        },
    )
    (adapter_dir / config.ADAPTER_CONFIG_FILE).unlink()
    return adapter_dir


def test_adapter_spec_falls_back_to_safetensors_metadata(tmp_path):
    a = make_lora_adapter(tmp_path / "a", r=4, alpha=8, seed=1)
    with_cfg = _load_adapter_spec(str(a), 0.5)
    _strip_config_add_metadata(a, 4, 8.0)
    bare = _load_adapter_spec(str(a), 0.5)
    assert bare.scale == with_cfg.scale == 2.0


def test_merge_bare_safetensors_matches_merge_with_config(tmp_path):
    base = make_base_checkpoint(tmp_path / "base", sharded=True, dtype=torch.bfloat16)
    a1 = make_lora_adapter(tmp_path / "a1", r=4, alpha=8, seed=11, scale=0.05)
    a2 = make_lora_adapter(tmp_path / "a2", r=4, alpha=16, seed=22, scale=0.05)
    ref = merge_loras(base, [(str(a1), 0.6), (str(a2), 0.4)], tmp_path / "ref", epoch=0)

    b1 = Path(shutil.copytree(a1, tmp_path / "published" / "uid_181"))
    b2 = Path(shutil.copytree(a2, tmp_path / "published" / "uid_45"))
    _strip_config_add_metadata(b1, 4, 8.0)
    _strip_config_add_metadata(b2, 4, 16.0)
    assert not (b1 / config.ADAPTER_CONFIG_FILE).exists()

    got = merge_loras(base, [(str(b1), 0.6), (str(b2), 0.4)], tmp_path / "got", epoch=0)
    assert got.base_sha256_after == ref.base_sha256_after
