"""FP32 master weight state, per-tensor norm capping, hash chain, bf16 snap & replay.

Implements Section 6.2 & 6.4 of docs/ASYNC_STREAM_SPEC.md.
"""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from teutonic_m1.model.init_checkpoint import (
    TOKENIZER_FILENAMES,
    _iter_parameter_specs,
    _parse_size_bytes,
)
from teutonic_m1.storage.r2 import canonical_checkpoint_sha256, sha256_file
from teutonic_m1.stream.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_TOTAL_ENTRIES,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_FRAGMENT_NORM_CAP_RATIO,
    DEFAULT_NORM_CAP_FLOOR,
    DEFAULT_NORM_CAP_RATIO,
    DEFAULT_TOP_K,
)
from teutonic_m1.stream.wire import (
    apply_sparse_patch_to_state,
    apply_update_to_state,
    build_canonical_schema,
    compute_update_tensor_delta_norms,
    detect_teu2_fragment,
    float32_to_hex,
    hex_to_float32,
)


class HashChainError(RuntimeError):
    """Raised when hash chain verification fails during replay or recovery."""


def compute_head_hash(
    prev_head_hash: str,
    update_sha256: str,
    tensor_scales_hex: Mapping[str, str],
    checkpoint_snap: bool,
) -> str:
    """Compute canonical SHA-256 head hash per Section 6.2."""
    scales_canonical = json.dumps(
        dict(tensor_scales_hex),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    snap_byte = b"\x01" if checkpoint_snap else b"\x00"
    h = hashlib.sha256()
    h.update(bytes.fromhex(prev_head_hash))
    h.update(bytes.fromhex(update_sha256))
    h.update(scales_canonical)
    h.update(snap_byte)
    return h.hexdigest()


def compute_reset_head_hash(
    prev_head_hash: str,
    checkpoint_sha256: str,
    reset_block: int,
) -> str:
    """Compute canonical SHA-256 head hash for a type='reset' log entry.

    head_hash = SHA256(
        bytes.fromhex(prev_head_hash)
        + b"reset"
        + bytes.fromhex(checkpoint_sha256)
        + int(reset_block).to_bytes(8, "big", signed=False)
    ).hexdigest()
    """
    h = hashlib.sha256()
    h.update(bytes.fromhex(prev_head_hash))
    h.update(b"reset")
    h.update(bytes.fromhex(checkpoint_sha256))
    h.update(int(reset_block).to_bytes(8, "big", signed=False))
    return h.hexdigest()


def is_reset_entry(entry: Mapping[str, Any]) -> bool:
    """Return True if a log entry or DB row represents a type='reset' event."""
    return (
        entry.get("type") == "reset"
        or entry.get("kind") == "reset"
        or entry.get("entry_type") == "reset"
    )


def _tensor_sq_norm_f64(tensor: torch.Tensor, chunk_elems: int = 8_388_608) -> float:
    """Compute exact squared L2 norm in float64 without materializing a full float64 copy."""
    flat = tensor.detach().reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0
    if flat.device.type == "cpu":
        arr = flat.numpy()
        if n <= chunk_elems:
            a64 = arr.astype(np.float64)
            return float(np.dot(a64, a64))
        total_sq = 0.0
        for start in range(0, n, chunk_elems):
            a64 = arr[start : start + chunk_elems].astype(np.float64)
            total_sq += float(np.dot(a64, a64))
        return total_sq
    if n <= chunk_elems:
        t64 = flat.to(dtype=torch.float64)
        return float(torch.sum(t64 * t64).item())
    total_sq = 0.0
    for start in range(0, n, chunk_elems):
        piece = flat[start : start + chunk_elems].to(dtype=torch.float64)
        total_sq += float(torch.sum(piece * piece).item())
    return total_sq


def _tensor_l2_norm_f64(tensor: torch.Tensor, chunk_elems: int = 8_388_608) -> float:
    """Compute exact L2 norm in float64 without materializing a full float64 copy of huge tensors."""
    return math.sqrt(max(0.0, _tensor_sq_norm_f64(tensor, chunk_elems=chunk_elems)))


def load_safetensors_as_fp32(
    checkpoint_dir: Union[str, Path],
    model_config: Any,
    *,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Load all canonical parameters from a single- or multi-shard safetensors directory into fp32."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")

    specs = [(name, tuple(int(d) for d in shape)) for name, shape, _ in _iter_parameter_specs(model_config)]
    expected_names = {name for name, _ in specs}

    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"

    state: dict[str, torch.Tensor] = {}
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for name, _ in specs:
            if name not in weight_map:
                raise KeyError(f"Tensor {name!r} missing from {index_path}")
            by_shard.setdefault(weight_map[name], []).append(name)
        for shard_name, names in by_shard.items():
            shard_path = root / shard_name
            with safe_open(str(shard_path), framework="pt", device=device) as f:
                for name in names:
                    state[name] = f.get_tensor(name).to(dtype=torch.float32).contiguous()
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device=device) as f:
            for name, _ in specs:
                state[name] = f.get_tensor(name).to(dtype=torch.float32).contiguous()
    else:
        raise FileNotFoundError(
            f"Neither model.safetensors nor model.safetensors.index.json found in {root}"
        )

    missing = expected_names - set(state.keys())
    if missing:
        raise KeyError(f"Missing {len(missing)} canonical tensors from {root}: {sorted(missing)[:5]}")

    # Return in canonical order
    ordered: dict[str, torch.Tensor] = {}
    for name, shape in specs:
        t = state[name]
        if tuple(t.shape) != shape:
            raise ValueError(f"Shape mismatch for {name!r}: expected {shape}, got {tuple(t.shape)}")
        ordered[name] = t
    return ordered


class FP32MasterState:
    """In-memory fp32 master model state with deterministic norm-cap, snap, export, and replay."""

    def __init__(
        self,
        model_config: Any,
        state: dict[str, torch.Tensor],
        *,
        head_seq: int = 0,
        head_hash: str = "",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        k: int = DEFAULT_TOP_K,
        max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
        max_decompressed_bytes: Optional[int] = None,
        max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
        source_checkpoint_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model_config = model_config
        self.state = state
        self.head_seq = int(head_seq)
        self.head_hash = str(head_hash)
        self.chunk_size = int(chunk_size)
        self.k = int(k)
        self.max_update_bytes = int(max_update_bytes)
        self.max_decompressed_bytes = (
            int(max_decompressed_bytes) if max_decompressed_bytes is not None else None
        )
        self.max_total_entries = int(max_total_entries)
        self.schema = build_canonical_schema(model_config, chunk_size=chunk_size, k=k)
        self.source_checkpoint_dir = (
            Path(source_checkpoint_dir) if source_checkpoint_dir is not None else None
        )
        # Cached per-tensor squared L2 norms in float64, maintained incrementally on every
        # sparse update (O(nnz) instead of O(35B)) and invalidated on bf16 snap.
        self._tensor_sq_norms_f64: Optional[dict[str, float]] = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        model_config: Any,
        *,
        head_seq: int = 0,
        head_hash: Optional[str] = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        k: int = DEFAULT_TOP_K,
        max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
        max_decompressed_bytes: Optional[int] = None,
        max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES,
        device: str = "cpu",
    ) -> "FP32MasterState":
        root = Path(checkpoint_dir)
        state = load_safetensors_as_fp32(root, model_config, device=device)
        resolved_hash = head_hash
        if not resolved_hash:
            manifest_path = root / "checkpoint_manifest.json"
            if manifest_path.is_file():
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                resolved_hash = str(m.get("head_hash") or m.get("checkpoint_sha256") or "")
        return cls(
            model_config,
            state,
            head_seq=head_seq,
            head_hash=resolved_hash or "",
            chunk_size=chunk_size,
            k=k,
            max_update_bytes=max_update_bytes,
            max_decompressed_bytes=max_decompressed_bytes,
            max_total_entries=max_total_entries,
            source_checkpoint_dir=root,
        )

    def _ensure_tensor_sq_norms_f64(self, *, max_workers: int = 16) -> dict[str, float]:
        if self._tensor_sq_norms_f64 is not None:
            return self._tensor_sq_norms_f64
        names = [layout.name for layout in self.schema.tensors]
        all_cpu = all(self.state[name].device.type == "cpu" for name in names)
        workers = min(max(1, int(max_workers)), len(names)) if (all_cpu and len(names) > 1) else 1
        if workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                vals = list(pool.map(lambda nm: _tensor_sq_norm_f64(self.state[nm]), names))
            self._tensor_sq_norms_f64 = dict(zip(names, vals))
        else:
            self._tensor_sq_norms_f64 = {
                nm: _tensor_sq_norm_f64(self.state[nm]) for nm in names
            }
        return self._tensor_sq_norms_f64

    def invalidate_norm_cache(self) -> None:
        self._tensor_sq_norms_f64 = None

    def compute_norm_cap_scales(
        self,
        teu_path: Union[str, Path],
        *,
        norm_cap_ratio: float = DEFAULT_NORM_CAP_RATIO,
        norm_cap_floor: float = DEFAULT_NORM_CAP_FLOOR,
        fragment_norm_cap_ratio: Optional[float] = DEFAULT_FRAGMENT_NORM_CAP_RATIO,
    ) -> tuple[dict[int, np.float32], dict[str, str]]:
        """Compute norm cap scale factors against current fp32 master weights.

        For dense single-fragment TEU2 updates (Streaming-DiLoCo), applies a single
        per-fragment norm cap: ||Delta_frag|| <= fragment_norm_cap_ratio * max(||W_frag||, floor),
        recording the same float32 scale on every tensor in the fragment so replay is exact.
        For legacy sparse TEU1/TEU2 updates, applies the per-tensor norm cap.

        Returns:
            (scales_by_idx, tensor_scales_hex) where both contain ONLY tensors with scale != 1.0.
        """
        delta_norms = compute_update_tensor_delta_norms(
            teu_path,
            self.model_config,
            max_update_bytes=self.max_update_bytes,
            max_decompressed_bytes=self.max_decompressed_bytes,
            max_total_entries=self.max_total_entries,
        )
        sq_norms = self._ensure_tensor_sq_norms_f64()
        scales_by_idx: dict[int, np.float32] = {}
        scales_hex: dict[str, str] = {}

        frag = None
        if fragment_norm_cap_ratio is not None:
            try:
                frag = detect_teu2_fragment(
                    teu_path,
                    self.model_config,
                    max_update_bytes=self.max_update_bytes,
                    max_decompressed_bytes=self.max_decompressed_bytes,
                    max_total_entries=self.max_total_entries,
                )
            except Exception:  # noqa: BLE001
                frag = None

        if frag is not None:
            frag_delta_sq = sum(float(delta_norms[tid]) ** 2 for tid in frag.tensor_ids)
            frag_delta_norm = math.sqrt(max(0.0, frag_delta_sq))
            if frag_delta_norm > 0.0:
                frag_w_sq = sum(max(0.0, sq_norms[nm]) for nm in frag.tensor_names)
                frag_w_norm = math.sqrt(max(0.0, frag_w_sq))
                effective_w_norm = max(frag_w_norm, float(norm_cap_floor))
                cap = float(fragment_norm_cap_ratio) * effective_w_norm
                if frag_delta_norm > cap:
                    scale_f = np.float32(cap / frag_delta_norm)
                    if scale_f != np.float32(1.0):
                        hex_s = float32_to_hex(float(scale_f))
                        for tid in frag.tensor_ids:
                            scales_by_idx[tid] = scale_f
                            scales_hex[str(tid)] = hex_s
            return scales_by_idx, scales_hex

        for layout, delta_norm in zip(self.schema.tensors, delta_norms):
            if delta_norm <= 0.0:
                continue
            w_norm = math.sqrt(max(0.0, sq_norms[layout.name]))
            effective_w_norm = max(w_norm, float(norm_cap_floor))
            cap = float(norm_cap_ratio) * effective_w_norm
            if delta_norm > cap:
                scale_t = np.float32(cap / delta_norm)
                if scale_t != np.float32(1.0):
                    scales_by_idx[layout.index] = scale_t
                    scales_hex[str(layout.index)] = float32_to_hex(float(scale_t))

        return scales_by_idx, scales_hex

    def snap_to_bf16_inplace(self) -> None:
        """Snap fp32 master to bf16 and back to fp32 in-place (deterministic checkpoint boundary)."""
        for layout in self.schema.tensors:
            t = self.state[layout.name]
            self.state[layout.name] = t.to(torch.bfloat16).to(torch.float32)
        self._tensor_sq_norms_f64 = None

    def apply_update(
        self,
        teu_path: Union[str, Path],
        update_sha256: str,
        *,
        norm_cap_ratio: float = DEFAULT_NORM_CAP_RATIO,
        norm_cap_floor: float = DEFAULT_NORM_CAP_FLOOR,
        fragment_norm_cap_ratio: Optional[float] = DEFAULT_FRAGMENT_NORM_CAP_RATIO,
        recorded_tensor_scales_hex: Optional[Mapping[str, str]] = None,
        checkpoint_snap: bool = False,
        patch_out: Optional[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> tuple[dict[str, str], str]:
        """Apply a validated .teu update in-place, advance head_seq and head_hash.

        If recorded_tensor_scales_hex is provided (replay mode), uses those exact scales.
        Otherwise computes per-tensor norm cap scales against current master weights.

        Returns:
            (tensor_scales_hex, new_head_hash)
        """
        if recorded_tensor_scales_hex is not None:
            tensor_scales_hex = {str(k): str(v) for k, v in recorded_tensor_scales_hex.items()}
            scales_by_idx = {int(k): hex_to_float32(v) for k, v in tensor_scales_hex.items()}
        else:
            scales_by_idx, tensor_scales_hex = self.compute_norm_cap_scales(
                teu_path,
                norm_cap_ratio=norm_cap_ratio,
                norm_cap_floor=norm_cap_floor,
                fragment_norm_cap_ratio=fragment_norm_cap_ratio,
            )

        delta_sq_out: Optional[dict[str, float]] = (
            {} if self._tensor_sq_norms_f64 is not None else None
        )
        apply_update_to_state(
            teu_path,
            self.state,
            self.model_config,
            tensor_scales=scales_by_idx,
            delta_sq_out=delta_sq_out,
            patch_out=patch_out if not checkpoint_snap else None,
            max_update_bytes=self.max_update_bytes,
            max_decompressed_bytes=self.max_decompressed_bytes,
            max_total_entries=self.max_total_entries,
        )
        if delta_sq_out is not None and self._tensor_sq_norms_f64 is not None:
            for nm, dsq in delta_sq_out.items():
                self._tensor_sq_norms_f64[nm] = max(0.0, self._tensor_sq_norms_f64[nm] + dsq)

        if checkpoint_snap:
            self.snap_to_bf16_inplace()

        new_head_hash = compute_head_hash(
            self.head_hash,
            update_sha256,
            tensor_scales_hex,
            checkpoint_snap,
        )
        self.head_seq += 1
        self.head_hash = new_head_hash
        return tensor_scales_hex, new_head_hash

    def snapshot_state_for_checkpoint(self) -> dict[str, torch.Tensor]:
        """Copy the current master tensors into host memory for a background checkpoint write.

        Uses pinned host memory when CUDA is available so the copy is fast and the
        background writer can read it without touching the live master, which keeps
        applying later updates. Falls back to ordinary host memory if pinning fails.
        """
        pin = bool(torch.cuda.is_available())
        snap: dict[str, torch.Tensor] = {}
        for layout in self.schema.tensors:
            src = self.state[layout.name].detach()
            dst: Optional[torch.Tensor] = None
            if pin:
                try:
                    dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
                except Exception:  # noqa: BLE001 - pinned allocation can fail; use pageable memory
                    pin = False
                    dst = None
            if dst is None:
                dst = torch.empty(src.shape, dtype=src.dtype, device="cpu")
            dst.copy_(src.to(device="cpu"))
            snap[layout.name] = dst
        return snap

    def export_bf16_checkpoint(
        self,
        out_dir: Union[str, Path],
        *,
        seq: Optional[int] = None,
        prefix: Optional[str] = None,
        max_shard_size: str = "5GB",
        tokenizer_dir: Optional[Union[str, Path]] = None,
        state_snapshot: Optional[Mapping[str, torch.Tensor]] = None,
        head_hash: Optional[str] = None,
        on_shard: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """Stream current weights as bf16 safetensors shards + config + tokenizer + checkpoint_manifest.json.

        Assumes weights have already been snapped to bf16 (or converts tensor-by-tensor to bf16).
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ckpt_seq = self.head_seq if seq is None else int(seq)

        for stale in list(out_path.glob("model*.safetensors")) + list(
            out_path.glob("model.safetensors.index.json")
        ):
            stale.unlink()

        max_shard_bytes = _parse_size_bytes(max_shard_size)
        elem_size = 2  # bfloat16

        planned_shards: list[list[str]] = []
        cur_shard: list[str] = []
        cur_bytes = 0
        total_bytes = 0

        for layout in self.schema.tensors:
            nbytes = layout.numel * elem_size
            total_bytes += nbytes
            if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
                planned_shards.append(cur_shard)
                cur_shard = []
                cur_bytes = 0
            cur_shard.append(layout.name)
            cur_bytes += nbytes
        if cur_shard:
            planned_shards.append(cur_shard)

        num_shards = len(planned_shards)
        weight_map: dict[str, str] = {}
        for shard_idx, names in enumerate(planned_shards, start=1):
            shard_name = (
                "model.safetensors"
                if num_shards == 1
                else f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
            )
            shard_tensors = {
                name: (self.state[name] if state_snapshot is None else state_snapshot[name])
                .detach()
                .to(device="cpu", dtype=torch.bfloat16)
                .contiguous()
                for name in names
            }
            for name in names:
                weight_map[name] = shard_name
            save_file(shard_tensors, str(out_path / shard_name), metadata={"format": "pt"})
            del shard_tensors
            if on_shard is not None:
                # save_file has closed the complete shard. Hashing below is read-only.
                on_shard(shard_name)

        if num_shards > 1:
            index_obj = {
                "metadata": {"total_size": total_bytes},
                "weight_map": weight_map,
            }
            (out_path / "model.safetensors.index.json").write_text(
                json.dumps(index_obj, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        self.model_config.dtype = "bfloat16"
        self.model_config.save_pretrained(str(out_path))

        # Copy tokenizer files from tokenizer_dir or source_checkpoint_dir
        tok_src = Path(tokenizer_dir) if tokenizer_dir is not None else self.source_checkpoint_dir
        if tok_src is not None and tok_src.is_dir():
            for fname in TOKENIZER_FILENAMES:
                fp = tok_src / fname
                if fp.is_file():
                    shutil.copy2(fp, out_path / fname)

        # Build checkpoint_manifest.json compatible with R2ArtifactStore & benchmarks
        entries: list[dict[str, Any]] = []
        manifest_total_bytes = 0
        for p in sorted(out_path.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(out_path).as_posix()
            if rel == "checkpoint_manifest.json" or any(
                part.startswith(".") for part in p.relative_to(out_path).parts
            ):
                continue
            sz = p.stat().st_size
            entries.append({"path": rel, "size": sz, "sha256": sha256_file(p)})
            manifest_total_bytes += sz

        ckpt_sha = canonical_checkpoint_sha256(entries)
        ckpt_prefix = prefix or f"stream/checkpoints/seq_{ckpt_seq:08d}"
        manifest = {
            "schema_version": 1,
            "seq": ckpt_seq,
            "head_hash": self.head_hash if head_hash is None else str(head_hash),
            "prefix": ckpt_prefix,
            "checkpoint_sha256": ckpt_sha,
            "total_bytes": manifest_total_bytes,
            "file_count": len(entries),
            "created_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": entries,
        }
        (out_path / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest

    def step_with_cached_patch(
        self,
        patch: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        direction: str,
        new_head_seq: int,
        new_head_hash: str,
    ) -> None:
        """Apply a cached sparse patch forward or backward bit-for-bit."""
        apply_sparse_patch_to_state(self.state, patch, direction=direction)
        self.head_seq = int(new_head_seq)
        self.head_hash = str(new_head_hash)
        self._tensor_sq_norms_f64 = None

    def apply_reset(
        self,
        checkpoint_dir: Union[str, Path],
        checkpoint_sha256: str,
        reset_block: int,
    ) -> str:
        """Reload FP32 master weights from a reset checkpoint and advance the hash chain."""
        root = Path(checkpoint_dir)
        device = str(next(iter(self.state.values())).device) if self.state else "cpu"
        self.state = load_safetensors_as_fp32(root, self.model_config, device=device)
        self.source_checkpoint_dir = root
        self._tensor_sq_norms_f64 = None
        new_hash = compute_reset_head_hash(
            self.head_hash,
            str(checkpoint_sha256).lower(),
            int(reset_block),
        )
        self.head_seq += 1
        self.head_hash = new_hash
        return new_hash

    def replay_updates(
        self,
        entries: Sequence[Mapping[str, Any]],
        resolve_teu_path: Callable[[Mapping[str, Any]], Union[str, Path]],
        *,
        verify_sha256: bool = True,
        resolve_checkpoint_dir: Optional[Callable[[Mapping[str, Any]], Union[str, Path]]] = None,
    ) -> int:
        """Deterministically replay a sequence of log entries (updates and resets) and verify hash chain."""
        applied = 0
        for entry in entries:
            seq = int(entry["seq"])
            if seq <= self.head_seq:
                continue
            if seq != self.head_seq + 1:
                raise HashChainError(
                    f"Non-contiguous replay sequence: expected {self.head_seq + 1}, got {seq}"
                )
            prev_expected = str(entry["prev_head_hash"])
            if self.head_hash != prev_expected:
                raise HashChainError(
                    f"prev_head_hash mismatch at seq={seq}: master={self.head_hash} != log={prev_expected}"
                )
            if is_reset_entry(entry):
                if resolve_checkpoint_dir is not None:
                    ckpt_dir = Path(resolve_checkpoint_dir(entry))
                elif entry.get("local_path"):
                    ckpt_dir = Path(str(entry["local_path"]))
                else:
                    raise HashChainError(
                        f"Cannot replay reset entry seq={seq}: no resolve_checkpoint_dir or local_path provided"
                    )
                ckpt_sha = str(entry["checkpoint_sha256"]).lower()
                reset_blk = int(entry.get("reset_block", entry.get("block_number", 0)))
                new_hash = self.apply_reset(ckpt_dir, ckpt_sha, reset_blk)
                expected_hash = str(entry["head_hash"])
                if new_hash != expected_hash:
                    raise HashChainError(
                        f"reset head_hash mismatch at seq={seq}: computed={new_hash} != log={expected_hash}"
                    )
                applied += 1
                continue

            teu_path = Path(resolve_teu_path(entry))
            update_sha = str(entry["update_sha256"]).lower()
            if verify_sha256:
                actual_sha = sha256_file(teu_path)
                if actual_sha != update_sha:
                    raise HashChainError(
                        f"SHA-256 mismatch for seq={seq} ({teu_path}): {actual_sha} != {update_sha}"
                    )
            scales_hex = entry.get("tensor_scales_hex") or {}
            snap = bool(entry.get("checkpoint_snap", False))
            _, new_hash = self.apply_update(
                teu_path,
                update_sha,
                recorded_tensor_scales_hex=scales_hex,
                checkpoint_snap=snap,
            )
            expected_hash = str(entry["head_hash"])
            if new_hash != expected_hash:
                raise HashChainError(
                    f"head_hash mismatch at seq={seq}: computed={new_hash} != log={expected_hash}"
                )
            applied += 1
        return applied
