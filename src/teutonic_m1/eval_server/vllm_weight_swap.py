"""vLLM 0.35.0 worker extension for in-VRAM collective_rpc coalition weight-swapping.

Usage with vLLM dense server (enable_lora=False, VLLM_SERVER_DEV_MODE=1):
    --worker-extension-cls teutonic_m1.eval_server.vllm_weight_swap.TeutonicWeightSwapExtension

How it works:
1. snapshot_base_weights() clones all live GPU nn.Parameter tensors into an immutable
   in-VRAM shadow dict (~69 GB bf16 on B300, leaving ~150 GB for KV cache/activations).
2. apply_coalition(payload_json) restores live weights from the shadow copy (~9 ms at
   8 TB/s HBM3e), accumulates sum_i c_i * dW_i in FP32 on GPU (handling 2D LoRA pairs
   across fused qkv_proj / gate_up_proj / embed_tokens / lm_head / o_proj / down_proj
   AND 1D/loop additive deltas across all RMSNorms / loop_adaln / prelude_reinjection_gate),
   and writes (W_base.fp32 + sum_deltas.fp32).to(dtype) in-place into live GPU weights.
3. reset_to_base() restores all live weights from the shadow copy.

Because summation order is canonicalized by (adapter_sha256, path) and computed in FP32
before casting to bf16, the live GPU weights are bit-exact with protocol/merge.py.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Sequence

from teutonic_m1 import config
from teutonic_m1.protocol.adapter import (
    ParsedAdapter,
    VllmParamSlice,
    compute_lora_delta,
    parse_adapter_dir,
    resolve_hf_param_to_vllm_slice,
)
from teutonic_m1.protocol.crypto import lora_weights_sha256


def _normalize_coalition_payload(
    payload: Any,
    weights: Optional[Sequence[float]] = None,
) -> list[tuple[str, float]]:
    """Parse coalition arguments from JSON string, dict, or (paths, weights) into [(path, weight)]."""
    if isinstance(payload, str):
        parsed = json.loads(payload)
    else:
        parsed = payload

    items: list[tuple[str, float]] = []

    if isinstance(parsed, dict):
        adapters = parsed.get("adapters", [])
        for entry in adapters:
            if isinstance(entry, dict):
                items.append((str(entry["path"]), float(entry.get("weight", 1.0))))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                items.append((str(entry[0]), float(entry[1])))
            else:
                raise ValueError(f"Unsupported adapter entry in payload dict: {entry!r}")
        return items

    if isinstance(parsed, (list, tuple)):
        if weights is not None:
            if len(parsed) != len(weights):
                raise ValueError(
                    f"Adapter paths length ({len(parsed)}) != weights length ({len(weights)})"
                )
            return [(str(p), float(w)) for p, w in zip(parsed, weights)]

        for entry in parsed:
            if isinstance(entry, dict):
                items.append((str(entry["path"]), float(entry.get("weight", 1.0))))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                items.append((str(entry[0]), float(entry[1])))
            elif isinstance(entry, str):
                items.append((entry, 1.0))
            else:
                raise ValueError(f"Unsupported adapter entry: {entry!r}")
        return items

    raise TypeError(f"Unsupported coalition payload type: {type(payload).__name__}")


class TeutonicWeightSwapExtension:
    """vLLM WorkerWrapperBase extension mixin for in-VRAM dense weight swapping.

    Important: intentionally avoids defining __init__ so it can be cleanly mixed into
    vLLM's Worker class by WorkerWrapperBase.init_worker without method conflicts.
    """

    def _ws_ensure_state(self) -> None:
        if not getattr(self, "_ws_initialized", False):
            self._ws_base_shadow: dict[str, Any] = {}
            self._ws_adapter_cache: OrderedDict[tuple[str, str], ParsedAdapter] = OrderedDict()
            self._ws_max_cached_adapters: int = 64
            self._ws_active_coalition_sha: str = "base"
            self._ws_initialized = True

    def _ws_get_live_model(self) -> Any:
        test_model = getattr(self, "_ws_test_model", None)
        if test_model is not None:
            return test_model
        get_model = getattr(self, "get_model", None)
        if callable(get_model):
            return get_model()
        runner = getattr(self, "model_runner", None)
        if runner is not None:
            if hasattr(runner, "get_model"):
                return runner.get_model()
            if hasattr(runner, "model"):
                return runner.model
        raise RuntimeError("Cannot locate live nn.Module on vLLM worker")

    def _ws_get_model_config_dims(self, model: Any) -> tuple[Optional[int], Optional[int], Optional[int]]:
        cfg = getattr(model, "config", None)
        if cfg is None and hasattr(model, "model"):
            cfg = getattr(model.model, "config", None)
        if cfg is None:
            return None, None, None
        num_heads = getattr(cfg, "num_attention_heads", None)
        num_kv_heads = getattr(cfg, "num_key_value_heads", None)
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim is None and num_heads and getattr(cfg, "hidden_size", None):
            head_dim = int(cfg.hidden_size) // int(num_heads)
        return num_heads, num_kv_heads, head_dim

    def _ws_load_adapter_cached(self, adapter_dir: str, sha256: str) -> ParsedAdapter:
        self._ws_ensure_state()
        key = (adapter_dir, sha256)
        cached = self._ws_adapter_cache.get(key)
        if cached is not None:
            self._ws_adapter_cache.move_to_end(key)
            return cached

        parsed = parse_adapter_dir(adapter_dir, available_hf_keys=None, device="cpu")
        self._ws_adapter_cache[key] = parsed
        while len(self._ws_adapter_cache) > self._ws_max_cached_adapters:
            self._ws_adapter_cache.popitem(last=False)
        return parsed

    def _ws_sync_cuda(self, params: dict[str, Any]) -> None:
        import torch

        if torch.cuda.is_available():
            for p in params.values():
                if p.is_cuda:
                    torch.cuda.synchronize(p.device)
                    break

    def snapshot_base_weights(self) -> dict[str, Any]:
        """Clone all live model parameters into an immutable in-VRAM shadow dictionary."""
        import torch

        self._ws_ensure_state()
        t0 = time.perf_counter()
        model = self._ws_get_live_model()
        shadow: dict[str, Any] = {}
        total_bytes = 0
        with torch.no_grad():
            for name, param in model.named_parameters():
                cloned = param.detach().clone()
                shadow[name] = cloned
                total_bytes += int(cloned.numel() * cloned.element_size())

        self._ws_base_shadow = shadow
        self._ws_active_coalition_sha = "base"
        self._ws_sync_cuda(shadow)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_tensors": len(shadow),
            "total_bytes": total_bytes,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def reset_to_base(self) -> dict[str, Any]:
        """Restore all live model parameters from the immutable base shadow copy."""
        import torch

        self._ws_ensure_state()
        if not self._ws_base_shadow:
            snap = self.snapshot_base_weights()
            return {
                "num_tensors": snap["num_tensors"],
                "elapsed_ms": 0.0,
                "coalition_sha256": "base",
            }

        t0 = time.perf_counter()
        model = self._ws_get_live_model()
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, shadow in self._ws_base_shadow.items():
                if name in params:
                    params[name].data.copy_(shadow)
        self._ws_sync_cuda(params)
        self._ws_active_coalition_sha = "base"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_tensors": len(self._ws_base_shadow),
            "elapsed_ms": round(elapsed_ms, 3),
            "coalition_sha256": "base",
        }

    def clear_adapter_cache(self) -> dict[str, Any]:
        """Evict cached CPU adapter tensors on the worker."""
        self._ws_ensure_state()
        n = len(self._ws_adapter_cache)
        self._ws_adapter_cache.clear()
        return {"evicted": n}

    def _ws_loaded_model_path(self) -> Optional[str]:
        """Return the ``--model`` path this vLLM worker was launched with (if discoverable)."""
        candidates = [getattr(self, "model_config", None)]
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is not None:
            candidates.append(getattr(vllm_config, "model_config", None))
        for mc in candidates:
            if mc is None:
                continue
            for attr in ("model", "model_weights"):
                val = getattr(mc, attr, None)
                if isinstance(val, (str, Path)) and str(val):
                    return str(val)
        override = getattr(self, "_ws_test_model_path", None)
        if isinstance(override, (str, Path)) and str(override):
            return str(override)
        return None

    @staticmethod
    def _ws_read_base_sha256(model_path: Optional[str]) -> Optional[str]:
        """Read the checkpoint SHA-256 recorded for ``model_path``.

        Prefers ``merge_manifest.json`` (``merged_checkpoint_sha256`` / ``base_sha256_after``),
        then ``checkpoint_manifest.json`` / ``manifest.json`` (``checkpoint_sha256``). Never
        re-hashes the multi-GB shards.
        """
        if not model_path:
            return None
        root = Path(model_path)
        if not root.is_dir():
            return None
        for name, keys in (
            ("merge_manifest.json", ("merged_checkpoint_sha256", "base_sha256_after")),
            ("checkpoint_manifest.json", ("checkpoint_sha256",)),
            ("manifest.json", ("checkpoint_sha256",)),
        ):
            mp = root / name
            if not mp.is_file():
                continue
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - unreadable manifest: try the next one
                continue
            if isinstance(data, dict):
                for k in keys:
                    sha = data.get(k)
                    if isinstance(sha, str) and sha:
                        return sha
        return None

    def get_weight_swap_status(self) -> dict[str, Any]:
        """Return diagnostic status of the weight-swap worker extension.

        Includes the loaded base checkpoint (``model_path`` and its recorded ``base_sha256``)
        so the validator can refuse to score against a stale base checkpoint.
        """
        self._ws_ensure_state()
        model_path = self._ws_loaded_model_path()
        resolved = None
        if model_path:
            try:
                resolved = str(Path(model_path).resolve())
            except Exception:  # noqa: BLE001
                resolved = model_path
        return {
            "shadow_ready": bool(self._ws_base_shadow),
            "shadow_tensors": len(self._ws_base_shadow),
            "cached_adapters": len(self._ws_adapter_cache),
            "active_coalition_sha256": self._ws_active_coalition_sha,
            "model_path": model_path,
            "model_path_resolved": resolved,
            "base_sha256": self._ws_read_base_sha256(model_path),
        }

    def apply_coalition(
        self,
        payload: Any,
        weights: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Restore base weights and apply sum_i w_i * dW_i in FP32 directly into live GPU weights.

        Args:
            payload: JSON string or Python object describing [(adapter_dir, weight), ...]
                or {"adapters": [{"path": ..., "weight": ...}, ...]}.
            weights: Optional separate list of weights when payload is a list of paths.

        Returns:
            JSON-serializable summary dict with timing breakdown and coalition hash.
        """
        import torch

        self._ws_ensure_state()
        t_total_start = time.perf_counter()

        weighted = _normalize_coalition_payload(payload, weights)

        if not self._ws_base_shadow:
            self.snapshot_base_weights()

        # Restore base shadow -> live parameters
        t_restore_start = time.perf_counter()
        model = self._ws_get_live_model()
        params = dict(model.named_parameters())
        modules = dict(model.named_modules())
        with torch.no_grad():
            for name, shadow in self._ws_base_shadow.items():
                if name in params:
                    params[name].data.copy_(shadow)
        self._ws_sync_cuda(params)
        restore_ms = (time.perf_counter() - t_restore_start) * 1000.0

        # Canonicalize active adapters by (sha256, resolved_path) — exact same order as merge.py
        active_specs: list[tuple[str, str, float]] = []
        for raw_path, w in weighted:
            wf = float(w)
            if wf == 0.0:
                continue
            resolved = str(Path(raw_path).resolve())
            sha = lora_weights_sha256(resolved)
            active_specs.append((sha, resolved, wf))
        active_specs.sort(key=lambda x: (x[0], x[1]))

        if not active_specs:
            self._ws_active_coalition_sha = "base"
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return {
                "num_adapters": 0,
                "num_updated_params": 0,
                "coalition_sha256": "base",
                "restore_ms": round(restore_ms, 3),
                "apply_ms": 0.0,
                "total_ms": round(total_ms, 3),
            }

        h = hashlib.sha256()
        for sha, path_str, wf in active_specs:
            h.update(f"{sha}:{wf:.12f}\n".encode("utf-8"))
        coalition_sha = h.hexdigest()

        t_apply_start = time.perf_counter()
        num_heads, num_kv_heads, head_dim = self._ws_get_model_config_dims(model)

        # Group all contributions by (vllm_param_name, row_start, row_end) in canonical adapter order
        # Each entry: (kind, coeff, data) where kind is "lora" or "delta"
        SliceKey = tuple[str, Optional[int], Optional[int]]
        contribs_by_slice: dict[SliceKey, list[tuple[str, float, Any]]] = {}

        for sha, resolved, wf in active_specs:
            parsed = self._ws_load_adapter_cached(resolved, sha)

            for hf_key, (a_t, b_t, transpose_prod) in parsed.lora_pairs.items():
                vslice: Optional[VllmParamSlice] = resolve_hf_param_to_vllm_slice(
                    hf_key,
                    params,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    vllm_modules=modules,
                )
                if vslice is None:
                    raise KeyError(
                        f"Adapter LoRA parameter {hf_key!r} could not be mapped to any live vLLM parameter"
                    )
                skey: SliceKey = (vslice.vllm_param_name, vslice.row_start, vslice.row_end)
                contribs_by_slice.setdefault(skey, []).append(
                    ("lora", wf * parsed.scale, (a_t, b_t, transpose_prod))
                )

            for hf_key, delta_t in parsed.additive_deltas.items():
                vslice = resolve_hf_param_to_vllm_slice(
                    hf_key,
                    params,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    vllm_modules=modules,
                )
                if vslice is None:
                    raise KeyError(
                        f"Adapter delta parameter {hf_key!r} could not be mapped to any live vLLM parameter"
                    )
                skey = (vslice.vllm_param_name, vslice.row_start, vslice.row_end)
                contribs_by_slice.setdefault(skey, []).append(("delta", wf, delta_t))

        updated_params: set[str] = set()
        with torch.no_grad():
            for (vllm_name, row_start, row_end), contribs in contribs_by_slice.items():
                live_param = params[vllm_name]
                shadow_param = self._ws_base_shadow[vllm_name]
                device = live_param.device
                target_dtype = live_param.dtype

                if row_start is not None and row_end is not None:
                    base_view = shadow_param[row_start:row_end]
                    live_view = live_param.data[row_start:row_end]
                else:
                    base_view = shadow_param
                    live_view = live_param.data

                acc = base_view.to(dtype=torch.float32)

                for kind, coeff, data in contribs:
                    if kind == "lora":
                        a_cpu, b_cpu, transpose_prod = data
                        a_dev = a_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
                        b_dev = b_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
                        delta = compute_lora_delta(
                            a_dev, b_dev, scale=coeff, transpose_product=transpose_prod
                        )
                    else:
                        delta = data.to(device=device, dtype=torch.float32, non_blocking=True) * float(coeff)

                    if delta.shape == acc.shape:
                        acc = acc + delta
                    elif (
                        delta.ndim == 2
                        and acc.ndim == 2
                        and delta.shape[1] == acc.shape[1]
                        and delta.shape[0] <= acc.shape[0]
                    ):
                        # Handle vocab padding on VocabParallelEmbedding / ParallelLMHead
                        acc[: delta.shape[0], :] = acc[: delta.shape[0], :] + delta
                    elif delta.T.shape == acc.shape:
                        acc = acc + delta.T
                    else:
                        raise ValueError(
                            f"Delta shape {tuple(delta.shape)} incompatible with live slice "
                            f"{tuple(acc.shape)} for {vllm_name!r}[{row_start}:{row_end}]"
                        )

                live_view.copy_(acc.to(dtype=target_dtype))
                updated_params.add(vllm_name)

        self._ws_sync_cuda(params)
        self._ws_active_coalition_sha = coalition_sha
        apply_ms = (time.perf_counter() - t_apply_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return {
            "num_adapters": len(active_specs),
            "num_updated_params": len(updated_params),
            "coalition_sha256": coalition_sha,
            "restore_ms": round(restore_ms, 3),
            "apply_ms": round(apply_ms, 3),
            "total_ms": round(total_ms, 3),
        }


class LocalWeightSwapWorker(TeutonicWeightSwapExtension):
    """Standalone wrapper around an nn.Module for unit/integration testing without vLLM."""

    def __init__(self, model: Any) -> None:
        self._ws_test_model = model
        self._ws_ensure_state()
