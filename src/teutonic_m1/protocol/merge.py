"""Deterministic FP32 full-layer LoRA + additive-delta merge into a base checkpoint + canonical JSON manifest."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from teutonic_m1 import config
from teutonic_m1.contracts import MergeManifest, MinerScore
from teutonic_m1.protocol.adapter import (
    ParsedAdapter,
    compute_lora_delta,
    lora_prefix_to_hf_weight_key,
    parse_adapter_dir,
    _load_adapter_config,
)
from teutonic_m1.protocol.crypto import lora_weights_sha256


def checkpoint_sha256(model_dir: Union[str, Path]) -> str:
    """Compute a deterministic SHA-256 over all .safetensors files in model_dir."""
    root = Path(model_dir)
    shard_paths = sorted(root.glob("*.safetensors"), key=lambda p: p.name)
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    h = hashlib.sha256()
    for sp in shard_paths:
        h.update(sp.name.encode("utf-8"))
        h.update(b"\0")
        with open(sp, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def read_local_checkpoint_sha256(model_dir: Union[str, Path]) -> Optional[str]:
    """Return cached merged weight SHA-256 from merge_manifest.json if present."""
    manifest_path = Path(model_dir) / "merge_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            sha = data.get("merged_checkpoint_sha256") or data.get("base_sha256_after")
            if isinstance(sha, str) and len(sha) == 64:
                return sha
    except Exception:  # noqa: BLE001
        return None
    return None


def canonical_json_dumps(obj: Any, *, float_precision: int = 12) -> str:
    """Serialize obj to canonical JSON with sorted keys and fixed float formatting."""
    fmt = f"{{:.{float_precision}f}}"

    def _emit(val: Any, indent_level: int) -> str:
        if val is None:
            return "null"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, int):
            return str(val)
        if isinstance(val, float):
            if not math.isfinite(val):
                return "null"
            if val == 0.0:
                val = 0.0
            return fmt.format(val)
        if isinstance(val, str):
            return json.dumps(val, ensure_ascii=True)
        if isinstance(val, (list, tuple)):
            if not val:
                return "[]"
            pad = "  " * (indent_level + 1)
            close_pad = "  " * indent_level
            items = [f"{pad}{_emit(v, indent_level + 1)}" for v in val]
            return "[\n" + ",\n".join(items) + f"\n{close_pad}]"
        if isinstance(val, dict):
            if not val:
                return "{}"
            pad = "  " * (indent_level + 1)
            close_pad = "  " * indent_level
            items = [
                f"{pad}{json.dumps(str(k), ensure_ascii=True)}: {_emit(val[k], indent_level + 1)}"
                for k in sorted(val.keys(), key=str)
            ]
            return "{\n" + ",\n".join(items) + f"\n{close_pad}" + "}"
        raise TypeError(f"Unsupported type for canonical JSON: {type(val)!r}")

    return _emit(obj, 0) + "\n"


def _lora_prefix_to_base_key(prefix: str, base_keys: set[str]) -> Optional[str]:
    """Map a PEFT LoRA module prefix to the matching base checkpoint weight key."""
    return lora_prefix_to_hf_weight_key(prefix, base_keys)


@dataclass
class _AdapterSpec:
    adapter_dir: str
    adapter_sha256: str
    weight: float
    scale: float


def _load_adapter_spec(adapter_dir: str, weight: float) -> _AdapterSpec:
    # adapter_config.json if present, else the safetensors header metadata (r / lora_alpha).
    # Live miner submissions are staged as a bare adapter_model.safetensors.
    root = Path(adapter_dir)
    cfg = _load_adapter_config(root, root / config.ADAPTER_WEIGHTS_FILE)
    r = float(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    sha = lora_weights_sha256(adapter_dir)
    return _AdapterSpec(
        adapter_dir=str(adapter_dir),
        adapter_sha256=sha,
        weight=float(weight),
        scale=alpha / r,
    )


def _compute_merged_lora_sha256(specs: list[_AdapterSpec]) -> Optional[str]:
    active = [s for s in specs if s.weight != 0.0]
    if not active:
        return None
    h = hashlib.sha256()
    for s in sorted(active, key=lambda x: (x.adapter_sha256, x.adapter_dir)):
        h.update(f"{s.adapter_sha256}:{s.weight:.12f}\n".encode("utf-8"))
    return h.hexdigest()


def _resolve_merge_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def merge_loras(
    base_dir: Union[str, Path],
    weighted: list[tuple[str, float]],
    out_dir: Union[str, Path],
    epoch: int,
    *,
    scores: Optional[list[MinerScore]] = None,
    adapter_by_uid: Optional[dict[int, str]] = None,
    output_dtype: str = "bfloat16",
    manifest_filename: str = "merge_manifest.json",
    device: str = "auto",
    base_sha256_before: Optional[str] = None,
    max_workers: int = 8,
) -> MergeManifest:
    """Deterministically merge weighted full-layer adapters (2D LoRA + 1D/loop deltas) in FP32.

    Computes in canonical sorted adapter order (on GPU when available, or CPU fallback):
      - 2D LoRA weights: W_new = W_base.fp32 + sum_i w_i * (alpha_i / r_i) * (B_i.fp32 @ A_i.fp32)
      - 1D/loop deltas:  w_new = w_base.fp32 + sum_i w_i * delta_i.fp32

    Saves weights in output_dtype (default bf16) safetensors shards, copies non-weight
    files from base_dir, and writes a canonical JSON manifest.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if output_dtype not in dtype_map:
        raise ValueError(f"Unsupported output_dtype: {output_dtype!r}")
    target_dtype = dtype_map[output_dtype]
    merge_device = torch.device(_resolve_merge_device(device))

    src_root = Path(base_dir).resolve()
    dst_root = Path(out_dir).resolve()
    if src_root == dst_root:
        raise ValueError("out_dir must be distinct from base_dir")
    dst_root.mkdir(parents=True, exist_ok=True)

    base_sha_before = base_sha256_before if base_sha256_before else checkpoint_sha256(src_root)

    # Copy all non-safetensors metadata/tokenizer/config files (skip stale manifests)
    _skip_manifests = {"checkpoint_manifest.json", "merge_manifest.json", manifest_filename}
    for item in sorted(src_root.iterdir(), key=lambda p: p.name):
        if item.suffix == ".safetensors" or item.name in _skip_manifests:
            continue
        dest_item = dst_root / item.name
        if item.is_dir():
            if dest_item.exists():
                shutil.rmtree(dest_item)
            shutil.copytree(item, dest_item)
        elif item.is_file():
            shutil.copy2(item, dest_item)

    # Load adapter specs and sort canonically for deterministic FP32 summation order
    specs = [_load_adapter_spec(adir, w) for adir, w in weighted]
    active_specs = sorted(
        [s for s in specs if s.weight != 0.0],
        key=lambda s: (s.adapter_sha256, str(Path(s.adapter_dir).resolve())),
    )

    # Pre-load active adapter tensors on CPU (tiny compared to 69 GB base model)
    loaded_adapters: list[tuple[_AdapterSpec, ParsedAdapter]] = []
    for spec in active_specs:
        parsed = parse_adapter_dir(spec.adapter_dir, available_hf_keys=None, device="cpu")
        loaded_adapters.append((spec, parsed))

    # Process base safetensors shards (optionally in parallel across a thread pool),
    # then hash each saved shard in sorted order while warm in page cache for an exact
    # byte-identical checkpoint_sha256.
    shard_paths = sorted(src_root.glob("*.safetensors"), key=lambda p: p.name)
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {src_root}")

    effective_workers = max(1, min(int(max_workers), len(shard_paths)))
    gpu_lock = threading.Lock() if merge_device.type == "cuda" and effective_workers > 1 else None

    def _process_shard(shard_path: Path) -> Path:
        with torch.no_grad():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                metadata = f.metadata()
                shard_keys = sorted(f.keys())
                shard_key_set = set(shard_keys)

                # Build per-base-key list of contributions for this shard in canonical order
                lora_for_key: dict[str, list[tuple[_AdapterSpec, Any, Any, bool]]] = {}
                delta_for_key: dict[str, list[tuple[_AdapterSpec, Any]]] = {}

                for spec, parsed in loaded_adapters:
                    for hf_key, (a_t, b_t, transpose_prod) in parsed.lora_pairs.items():
                        matched = hf_key if hf_key in shard_key_set else _lora_prefix_to_base_key(
                            hf_key[: -len(".weight")] if hf_key.endswith(".weight") else hf_key,
                            shard_key_set,
                        )
                        if matched is not None:
                            lora_for_key.setdefault(matched, []).append(
                                (spec, a_t, b_t, transpose_prod)
                            )

                    for hf_key, d_t in parsed.additive_deltas.items():
                        if hf_key in shard_key_set:
                            delta_for_key.setdefault(hf_key, []).append((spec, d_t))

                out_tensors: dict[str, torch.Tensor] = {}
                for key in shard_keys:
                    tensor = f.get_tensor(key)
                    l_contribs = lora_for_key.get(key)
                    d_contribs = delta_for_key.get(key)

                    if l_contribs or d_contribs:
                        if gpu_lock is not None:
                            gpu_lock.acquire()
                        try:
                            acc = tensor.to(device=merge_device, dtype=torch.float32)
                            if l_contribs:
                                for spec, a_t, b_t, transpose_prod in l_contribs:
                                    a_dev = a_t.to(device=merge_device, dtype=torch.float32)
                                    b_dev = b_t.to(device=merge_device, dtype=torch.float32)
                                    delta = compute_lora_delta(
                                        a_dev,
                                        b_dev,
                                        scale=spec.weight * spec.scale,
                                        transpose_product=transpose_prod,
                                    )
                                    if delta.shape == acc.shape:
                                        acc = acc + delta
                                    elif delta.T.shape == acc.shape:
                                        acc = acc + delta.T
                                    else:
                                        raise ValueError(
                                            f"LoRA delta shape {tuple(delta.shape)} incompatible with "
                                            f"base tensor {key!r} shape {tuple(acc.shape)}"
                                        )
                            if d_contribs:
                                for spec, d_t in d_contribs:
                                    d_dev = d_t.to(device=merge_device, dtype=torch.float32)
                                    if d_dev.shape != acc.shape:
                                        raise ValueError(
                                            f"Additive delta shape {tuple(d_dev.shape)} != "
                                            f"base tensor {key!r} shape {tuple(acc.shape)}"
                                        )
                                    acc = acc + d_dev * float(spec.weight)

                            out_tensors[key] = acc.to(dtype=target_dtype).cpu().contiguous()
                        finally:
                            if gpu_lock is not None:
                                gpu_lock.release()
                    else:
                        out_tensors[key] = (
                            tensor.to(dtype=target_dtype).contiguous()
                            if tensor.is_floating_point()
                            else tensor.contiguous()
                        )

            dst_shard = dst_root / shard_path.name
            save_file(out_tensors, str(dst_shard), metadata=metadata)
            del out_tensors
            return dst_shard

    def _hash_shard(hasher: Any, shard_name: str, dst_shard: Path) -> None:
        hasher.update(shard_name.encode("utf-8"))
        hasher.update(b"\0")
        with open(dst_shard, "rb") as hf:
            while True:
                chunk = hf.read(8 * 1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)

    after_hasher = hashlib.sha256()
    if effective_workers == 1:
        for shard_path in shard_paths:
            dst_shard = _process_shard(shard_path)
            _hash_shard(after_hasher, shard_path.name, dst_shard)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="merge-shard") as ex:
            futures = [(sp, ex.submit(_process_shard, sp)) for sp in shard_paths]
            for shard_path, fut in futures:
                dst_shard = fut.result()
                _hash_shard(after_hasher, shard_path.name, dst_shard)

    base_sha_after = after_hasher.hexdigest()
    merged_lora_sha = _compute_merged_lora_sha256(specs)

    # Build manifest entries with rankings, Shapley scores, exact merge weights, and hashes
    entries: list[dict[str, Any]] = []
    if scores is not None and adapter_by_uid is not None:
        weight_by_path = {str(Path(s.adapter_dir).resolve()): s for s in specs}
        for sc in scores:
            adir = adapter_by_uid.get(sc.uid)
            resolved = str(Path(adir).resolve()) if adir is not None else None
            spec = weight_by_path.get(resolved) if resolved is not None else None
            sha: Optional[str] = spec.adapter_sha256 if spec is not None else None
            if sha is None and adir is not None:
                try:
                    sha = lora_weights_sha256(adir)
                except FileNotFoundError:
                    sha = None
            entries.append(
                {
                    "adapter_dir": adir,
                    "adapter_sha256": sha,
                    "individual_loss": sc.individual_loss,
                    "passed_screen": sc.passed_screen,
                    "reject_reason": sc.reject_reason,
                    "shapley": sc.shapley,
                    "uid": sc.uid,
                    "weight": spec.weight if spec is not None else 0.0,
                }
            )
    else:
        score_by_idx: dict[int, MinerScore] = {}
        if scores is not None and len(scores) == len(specs):
            for i, sc in enumerate(scores):
                score_by_idx[i] = sc

        for i, spec in enumerate(specs):
            sc = score_by_idx.get(i)
            entries.append(
                {
                    "adapter_dir": spec.adapter_dir,
                    "adapter_sha256": spec.adapter_sha256,
                    "individual_loss": sc.individual_loss if sc is not None else None,
                    "passed_screen": sc.passed_screen if sc is not None else None,
                    "reject_reason": sc.reject_reason if sc is not None else None,
                    "shapley": sc.shapley if sc is not None else None,
                    "uid": sc.uid if sc is not None else None,
                    "weight": spec.weight,
                }
            )

    entries.sort(
        key=lambda e: (
            -float(e["weight"]),
            -(float(e["shapley"]) if e["shapley"] is not None else float("-inf")),
            e["uid"] if e["uid"] is not None else -1,
            e["adapter_sha256"] or "",
        )
    )
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank

    manifest = MergeManifest(
        epoch=epoch,
        base_sha256_before=base_sha_before,
        base_sha256_after=base_sha_after,
        merged_lora_sha256=merged_lora_sha,
        entries=entries,
    )

    manifest_payload = {
        "base_sha256_after": manifest.base_sha256_after,
        "base_sha256_before": manifest.base_sha256_before,
        "entries": manifest.entries,
        "epoch": manifest.epoch,
        "merged_checkpoint_sha256": manifest.base_sha256_after,
        "merged_lora_sha256": manifest.merged_lora_sha256,
        "parent_checkpoint_sha256": manifest.base_sha256_before,
    }
    (dst_root / manifest_filename).write_text(
        canonical_json_dumps(manifest_payload),
        encoding="utf-8",
    )
    return manifest
