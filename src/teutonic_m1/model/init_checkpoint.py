"""CLI to initialize a LoopedQwenForCausalLM checkpoint with Takase depth-scaled init.

Usage:
    python -m teutonic_m1.model.init_checkpoint --scale 35b|tiny --out <dir> \
        [--seed 0] [--dtype bfloat16] [--tokenizer-dir <dir>] [--max-shard-size 5GB] [--offline]
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Iterator, Optional, Sequence

from teutonic_m1.config import EOS_TOKEN_ID, TOKENIZER_REPO, TOKENIZER_REVISION, VOCAB_SIZE

TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "tokenizer.model",
    "chat_template.jinja",
)


def _parse_size_bytes(size_str: str) -> int:
    s = size_str.strip().upper()
    multipliers = {
        "GB": 1024**3,
        "G": 1024**3,
        "MB": 1024**2,
        "M": 1024**2,
        "KB": 1024,
        "K": 1024,
        "B": 1,
    }
    for suffix, mult in multipliers.items():
        if s.endswith(suffix):
            return int(float(s[: -len(suffix)].strip()) * mult)
    return int(s)


def _iter_parameter_specs(config) -> Iterator[tuple[str, tuple[int, ...], str]]:
    """Yield (param_name, shape, init_kind) in canonical model order.

    init_kind is one of:
      - 'normal'      : N(0, initializer_range)
      - 'residual'    : N(0, initializer_range / sqrt(2 * effective_num_layers))
      - 'ones'        : all 1.0 (RMSNorm weights)
      - 'zeros'       : all 0.0 (AdaLN scale/shift)
      - 'reinj_gate'  : all -2.0 (prelude reinjection gate)
    """
    h = config.hidden_size
    inter = config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim

    yield ("model.embed_tokens.weight", (config.vocab_size, h), "normal")

    def _layer_specs(prefix: str) -> Iterator[tuple[str, tuple[int, ...], str]]:
        yield (f"{prefix}.self_attn.q_proj.weight", (q_dim, h), "normal")
        yield (f"{prefix}.self_attn.k_proj.weight", (kv_dim, h), "normal")
        yield (f"{prefix}.self_attn.v_proj.weight", (kv_dim, h), "normal")
        yield (f"{prefix}.self_attn.o_proj.weight", (h, q_dim), "residual")
        yield (f"{prefix}.mlp.gate_proj.weight", (inter, h), "normal")
        yield (f"{prefix}.mlp.up_proj.weight", (inter, h), "normal")
        yield (f"{prefix}.mlp.down_proj.weight", (h, inter), "residual")
        yield (f"{prefix}.input_layernorm.weight", (h,), "ones")
        yield (f"{prefix}.post_attention_layernorm.weight", (h,), "ones")
        if config.sandwich_norm:
            yield (f"{prefix}.post_self_attn_layernorm.weight", (h,), "ones")
            yield (f"{prefix}.post_mlp_layernorm.weight", (h,), "ones")

    for i in range(config.num_prelude_layers):
        yield from _layer_specs(f"model.prelude.{i}")

    for i in range(config.num_core_layers):
        yield from _layer_specs(f"model.core.{i}")

    for i in range(config.num_coda_layers):
        yield from _layer_specs(f"model.coda.{i}")

    yield ("model.norm.weight", (h,), "ones")

    if config.prelude_reinjection:
        yield ("model.prelude_reinjection_gate", (config.num_loops, h), "reinj_gate")

    if config.loop_modulation == "adaln":
        yield ("model.loop_adaln_norm.weight", (h,), "ones")
        yield ("model.loop_adaln_scale", (config.num_loops, h), "zeros")
        yield ("model.loop_adaln_shift", (config.num_loops, h), "zeros")

    if not config.tie_word_embeddings:
        yield ("lm_head.weight", (config.vocab_size, h), "normal")


def _make_tensor(
    shape: tuple[int, ...],
    init_kind: str,
    *,
    dtype,
    base_std: float,
    residual_std: float,
    generator,
    device: str = "cpu",
):
    import torch

    if init_kind == "ones":
        return torch.ones(shape, dtype=dtype)
    if init_kind == "zeros":
        return torch.zeros(shape, dtype=dtype)
    if init_kind == "reinj_gate":
        return torch.full(shape, -2.0, dtype=dtype)
    if init_kind == "residual":
        # Generate in target dtype directly to minimize peak RAM for 35B scale.
        t = torch.empty(shape, dtype=dtype, device=device).normal_(
            mean=0.0, std=residual_std, generator=generator
        )
        return t.cpu() if device != "cpu" else t
    if init_kind == "normal":
        t = torch.empty(shape, dtype=dtype, device=device).normal_(
            mean=0.0, std=base_std, generator=generator
        )
        return t.cpu() if device != "cpu" else t
    raise ValueError(f"Unknown init_kind: {init_kind!r}")


def _write_stub_tokenizer(out_dir: Path, reason: str) -> None:
    """Write a minimal offline stub tokenizer for tiny-scale local testing."""
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "vocab_size": VOCAB_SIZE,
                "model_max_length": 32768,
                "teutonic_stub_tokenizer": True,
                "teutonic_stub_reason": reason,
                "source_repo": TOKENIZER_REPO,
                "source_revision": TOKENIZER_REVISION,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "eos_token_id": EOS_TOKEN_ID,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _copy_tokenizer_files(
    out_dir: Path,
    *,
    scale: str,
    tokenizer_dir: Optional[str] = None,
    offline: bool = False,
) -> str:
    """Copy tokenizer files into out_dir. Returns a status string describing the source."""
    if tokenizer_dir is not None:
        src = Path(tokenizer_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"--tokenizer-dir does not exist: {src}")
        copied = []
        for fname in TOKENIZER_FILENAMES:
            fp = src / fname
            if fp.is_file():
                shutil.copy2(fp, out_dir / fname)
                copied.append(fname)
        if not copied:
            raise FileNotFoundError(
                f"No tokenizer files ({', '.join(TOKENIZER_FILENAMES)}) found in {src}"
            )
        return f"local:{src} ({len(copied)} files)"

    if not offline:
        try:
            from huggingface_hub import snapshot_download

            snap_dir = Path(
                snapshot_download(
                    repo_id=TOKENIZER_REPO,
                    revision=TOKENIZER_REVISION,
                    allow_patterns=list(TOKENIZER_FILENAMES),
                )
            )
            copied = []
            for fname in TOKENIZER_FILENAMES:
                fp = snap_dir / fname
                if fp.is_file():
                    shutil.copy2(fp, out_dir / fname)
                    copied.append(fname)
            if copied:
                return f"hf:{TOKENIZER_REPO}@{TOKENIZER_REVISION[:12]} ({len(copied)} files)"
            reason = f"no tokenizer files found in {TOKENIZER_REPO}@{TOKENIZER_REVISION}"
        except Exception as exc:
            reason = f"download failed: {exc}"
    else:
        reason = "offline mode requested"

    if scale == "tiny":
        _write_stub_tokenizer(out_dir, reason=reason)
        return f"stub ({reason})"

    raise RuntimeError(
        f"Failed to obtain tokenizer for scale={scale!r} ({reason}). "
        "Provide --tokenizer-dir with a local copy of the pinned tokenizer."
    )


def init_checkpoint(
    scale: str,
    out_dir: str | Path,
    *,
    seed: int = 0,
    dtype: str = "bfloat16",
    tokenizer_dir: Optional[str] = None,
    max_shard_size: str = "5GB",
    offline: bool = False,
    device: str = "cpu",
) -> dict:
    """Initialize and write a sharded safetensors checkpoint for LoopedQwenForCausalLM.

    Streams tensors shard-by-shard so 35B initialization uses ~2-5 GB peak RAM.
    """
    import torch
    from safetensors.torch import save_file

    from teutonic_m1.model.config import count_parameters, get_config

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype.lower() not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(dtype_map)}")
    torch_dtype = dtype_map[dtype.lower()]

    config = get_config(scale)
    dtype_name = str(torch_dtype).replace("torch.", "")
    config.dtype = dtype_name

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Remove stale shard files if re-initializing an existing directory
    for stale in list(out_path.glob("model*.safetensors")) + list(
        out_path.glob("model.safetensors.index.json")
    ):
        stale.unlink()

    max_shard_bytes = _parse_size_bytes(max_shard_size)
    base_std = config.initializer_range
    residual_std = base_std / math.sqrt(2.0 * config.effective_num_layers)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    # Plan shards up front so we know exact shard count for naming.
    specs = list(_iter_parameter_specs(config))
    elem_size = torch.tensor([], dtype=torch_dtype).element_size()

    planned_shards: list[list[tuple[str, tuple[int, ...], str]]] = []
    cur_shard: list[tuple[str, tuple[int, ...], str]] = []
    cur_bytes = 0
    total_params = 0
    total_bytes = 0

    for name, shape, kind in specs:
        numel = math.prod(shape)
        nbytes = numel * elem_size
        total_params += numel
        total_bytes += nbytes
        if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
            planned_shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append((name, shape, kind))
        cur_bytes += nbytes
    if cur_shard:
        planned_shards.append(cur_shard)

    expected_params = count_parameters(config)
    assert total_params == expected_params, (
        f"Parameter count mismatch: streamed {total_params:,} vs analytical {expected_params:,}"
    )

    num_shards = len(planned_shards)
    weight_map: dict[str, str] = {}

    for shard_idx, shard_specs in enumerate(planned_shards, start=1):
        if num_shards == 1:
            shard_filename = "model.safetensors"
        else:
            shard_filename = f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"

        tensors: dict[str, torch.Tensor] = {}
        for name, shape, kind in shard_specs:
            tensors[name] = _make_tensor(
                shape,
                kind,
                dtype=torch_dtype,
                base_std=base_std,
                residual_std=residual_std,
                generator=gen,
                device=device,
            )
            weight_map[name] = shard_filename

        save_file(tensors, str(out_path / shard_filename), metadata={"format": "pt"})
        del tensors

    if num_shards > 1:
        index_obj = {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        }
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    config.save_pretrained(str(out_path))
    tok_status = _copy_tokenizer_files(
        out_path,
        scale=scale,
        tokenizer_dir=tokenizer_dir,
        offline=offline,
    )

    return {
        "scale": scale,
        "out_dir": str(out_path),
        "total_params": total_params,
        "total_bytes": total_bytes,
        "num_shards": num_shards,
        "physical_layers": config.physical_num_layers,
        "effective_layers": config.effective_num_layers,
        "dtype": dtype_name,
        "seed": seed,
        "tokenizer": tok_status,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Initialize a LoopedQwenForCausalLM checkpoint with Takase depth-scaled init."
    )
    parser.add_argument("--scale", required=True, choices=["35b", "tiny"])
    parser.add_argument("--out", required=True, help="Output checkpoint directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="Optional local directory containing tokenizer files",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Maximum safetensors shard size (e.g. 5GB, 500MB)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not contact HuggingFace Hub for tokenizer files",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="RNG device for initialization ('cpu' or 'cuda')",
    )
    args = parser.parse_args(argv)

    info = init_checkpoint(
        scale=args.scale,
        out_dir=args.out,
        seed=args.seed,
        dtype=args.dtype,
        tokenizer_dir=args.tokenizer_dir,
        max_shard_size=args.max_shard_size,
        offline=args.offline,
        device=args.device,
    )
    print(
        f"Initialized LoopedQwenForCausalLM ({info['scale']}): "
        f"{info['total_params']:,} physical params ({info['total_params'] / 1e9:.3f}B), "
        f"{info['physical_layers']} physical / {info['effective_layers']} effective layers, "
        f"{info['total_bytes'] / (1024**3):.2f} GiB in {info['num_shards']} shard(s) ({info['dtype']}), "
        f"tokenizer={info['tokenizer']}, out={info['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
