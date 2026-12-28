"""SN3 Run 6 update loader: any valid TEU2 delta or a plain LoRA .safetensors adapter.

The sparse_10pct_v1 restriction (index_mode=3, dtype=4, k<=408, >=95% coverage) is lifted.
Both formats are applied as W += alpha * dW and share one code path for eval trials and
the final checkpoint merge, so evaluation and merge stay identical.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch

from teutonic_m1.protocol.adapter import (
    lora_prefix_to_hf_weight_key,
    parse_delta_tensor_key,
    parse_lora_tensor_key,
)
from teutonic_m1.stream.config import DEFAULT_MAX_UPDATE_BYTES, ZSTD_MAGIC
from teutonic_m1.stream.teu2 import (
    TEUValidationError,
    _model_specs_and_sha,
    _open_decompressed_teu2,
    _parse_and_validate_payload,
    apply_teu2_to_state,
)

FORMAT_TEU2 = "teu2"
FORMAT_LORA = "lora_safetensors"

_LORA_PLAIN_SUFFIXES = ((".lora_A", "A"), (".lora_B", "B"))
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class UpdateValidationError(ValueError):
    """Raised when a submitted update is not an acceptable TEU2 or LoRA file."""


def detect_update_format(path: Union[str, Path]) -> str:
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == ZSTD_MAGIC:
        return FORMAT_TEU2
    return FORMAT_LORA


def _canonical_specs(model_config: Any) -> dict[str, tuple[int, ...]]:
    specs, _ = _model_specs_and_sha(model_config)
    return {name: tuple(shape) for name, shape, _ in specs}


def _resolve_param_name(name: str, specs: Mapping[str, tuple[int, ...]]) -> Optional[str]:
    if name in specs:
        return name
    for cand in (f"model.{name}", name[len("model."):] if name.startswith("model.") else None):
        if cand and cand in specs:
            return cand
    return None


def _parse_plain_lora_key(key: str) -> Optional[tuple[str, str]]:
    """<canonical_param>.lora_A / <canonical_param>.lora_B (no .weight suffix)."""
    for suffix, side in _LORA_PLAIN_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], side
    return None


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    size = path.stat().st_size
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise UpdateValidationError("safetensors_header_truncated")
        (hlen,) = struct.unpack("<Q", raw_len)
        if hlen <= 0 or hlen > 100_000_000 or 8 + hlen > size:
            raise UpdateValidationError("safetensors_header_invalid")
        try:
            header = json.loads(fh.read(hlen).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise UpdateValidationError(f"safetensors_header_invalid:{type(exc).__name__}") from exc
    if not isinstance(header, dict):
        raise UpdateValidationError("safetensors_header_invalid")
    meta = header.pop("__metadata__", None) or {}
    if not isinstance(meta, dict):
        meta = {}
    return header, {str(k): str(v) for k, v in meta.items()}


def _lora_scale(meta: Mapping[str, str]) -> tuple[Optional[float], Optional[float]]:
    """Return (global_scale or None, alpha or None).

    Mechanism 1 convention: dW = (lora_alpha / r) * (B @ A). If the file carries no
    lora_alpha/alpha metadata, scale = 1.0 (B @ A is the delta as submitted).
    """
    alpha_raw = meta.get("lora_alpha", meta.get("alpha"))
    if alpha_raw is None:
        return 1.0, None
    try:
        alpha = float(alpha_raw)
    except ValueError:
        raise UpdateValidationError("lora_alpha_invalid")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise UpdateValidationError("lora_alpha_invalid")
    if "r" in meta:
        try:
            r = int(meta["r"])
        except ValueError:
            raise UpdateValidationError("lora_rank_invalid")
        if r <= 0:
            raise UpdateValidationError("lora_rank_invalid")
        return alpha / float(r), alpha
    return None, alpha  # per-pair: alpha / r_pair


def load_lora_update(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
) -> dict[str, Any]:
    """Parse and strictly validate a LoRA .safetensors update. Returns a plan dict."""
    from safetensors import safe_open

    p = Path(path)
    size = p.stat().st_size
    if size > int(max_update_bytes):
        raise UpdateValidationError(f"update_too_large:{size}")
    header, meta = _read_safetensors_header(p)
    specs = _canonical_specs(model_config)

    pairs: dict[str, dict[str, str]] = {}
    emb: dict[str, bool] = {}
    additive: dict[str, str] = {}
    for key in header:
        plain = _parse_plain_lora_key(key)
        if plain is not None and plain[0] in specs:
            pairs.setdefault(plain[0], {})[plain[1]] = key
            continue
        parsed = parse_lora_tensor_key(key)
        if parsed is not None:
            prefix, side, is_emb = parsed
            hf = lora_prefix_to_hf_weight_key(prefix, set(specs))
            if hf is None:
                raise UpdateValidationError(f"unknown_tensor:{key}")
            if side in pairs.setdefault(hf, {}):
                raise UpdateValidationError(f"duplicate_tensor:{key}")
            pairs[hf][side] = key
            if is_emb:
                emb[hf] = True
            continue
        dname = parse_delta_tensor_key(key)
        if dname is None and key.endswith(".delta"):
            dname = key[: -len(".delta")]
        if dname is None:
            dname = key
        target = _resolve_param_name(dname, specs)
        if target is None:
            raise UpdateValidationError(f"unknown_tensor:{key}")
        if target in additive:
            raise UpdateValidationError(f"duplicate_tensor:{target}")
        additive[target] = key

    overlap = set(pairs) & set(additive)
    if overlap:
        raise UpdateValidationError(f"duplicate_tensor:{sorted(overlap)[0]}")
    if not pairs and not additive:
        raise UpdateValidationError("empty_update")

    plan_pairs: list[tuple[str, str, str, int]] = []
    for target, sides in pairs.items():
        if "A" not in sides or "B" not in sides:
            raise UpdateValidationError(f"incomplete_lora_pair:{target}")
        shape = specs[target]
        if len(shape) != 2:
            raise UpdateValidationError(f"lora_on_non_2d_param:{target}")
        out_f, in_f = int(shape[0]), int(shape[1])
        a_shape = tuple(int(x) for x in header[sides["A"]].get("shape", []))
        b_shape = tuple(int(x) for x in header[sides["B"]].get("shape", []))
        if len(a_shape) != 2 or len(b_shape) != 2:
            raise UpdateValidationError(f"bad_lora_shape:{target}")
        if emb.get(target):
            # PEFT embedding layout: lora_embedding_A [r, out], lora_embedding_B [in, r]; dW = (B @ A).T
            r = a_shape[0]
            if b_shape[1] != r or a_shape[1] != out_f or b_shape[0] != in_f:
                raise UpdateValidationError(f"bad_lora_shape:{target}")
        else:
            if a_shape[0] != b_shape[1]:
                raise UpdateValidationError(f"bad_lora_shape:{target}")
            r = a_shape[0]
            if b_shape[0] != out_f or a_shape[1] != in_f:
                raise UpdateValidationError(f"bad_lora_shape:{target}")
        if not (1 <= r <= min(out_f, in_f)):
            raise UpdateValidationError(f"bad_lora_rank:{target}")
        plan_pairs.append((target, sides["A"], sides["B"], r, bool(emb.get(target))))

    for target, key in additive.items():
        shp = tuple(int(x) for x in header[key].get("shape", []))
        if shp != tuple(specs[target]):
            raise UpdateValidationError(f"bad_delta_shape:{target}")

    global_scale, alpha = _lora_scale(meta)

    tensors: dict[str, torch.Tensor] = {}
    any_nonzero = False
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for key in header:
                t = f.get_tensor(key)
                if t.dtype not in _FLOAT_DTYPES:
                    raise UpdateValidationError(f"unsupported_dtype:{key}:{t.dtype}")
                t = t.to(torch.float32).contiguous()
                if not bool(torch.isfinite(t).all()):
                    raise UpdateValidationError(f"non_finite:{key}")
                if bool(torch.count_nonzero(t)):
                    any_nonzero = True
                tensors[key] = t
    except UpdateValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise UpdateValidationError(f"safetensors_unreadable:{type(exc).__name__}") from exc
    if not any_nonzero:
        raise UpdateValidationError("zero_update")

    pair_scales: dict[str, float] = {}
    for target, _a, _b, r, _e in plan_pairs:
        if global_scale is not None:
            pair_scales[target] = float(global_scale)
        else:
            pair_scales[target] = float(alpha) / float(r)  # type: ignore[arg-type]

    return {
        "format": FORMAT_LORA,
        "pairs": plan_pairs,
        "additive": dict(additive),
        "pair_scales": pair_scales,
        "tensors": tensors,
        "covered": len(plan_pairs) + len(additive),
    }


def validate_sync_update(
    path: Union[str, Path],
    model_config: Any,
    *,
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
) -> tuple[bool, Optional[str], dict[str, Any]]:
    """Accept any structurally valid TEU2 (no k / layout / coverage policy) or a valid LoRA file."""
    p = Path(path)
    fmt = detect_update_format(p)
    if fmt == FORMAT_TEU2:
        try:
            with _open_decompressed_teu2(p, max_update_bytes=max_update_bytes) as raw:
                header, sections, specs = _parse_and_validate_payload(
                    raw,
                    model_config,
                    validate_values=True,
                    max_k_per_chunk=None,
                )
        except TEUValidationError as exc:
            return False, f"invalid_teu2:{exc}", {"format": FORMAT_TEU2}
        except Exception as exc:  # noqa: BLE001
            return False, f"invalid_teu2:{type(exc).__name__}", {"format": FORMAT_TEU2}
        if not sections:
            return False, "empty_update", {"format": FORMAT_TEU2}
        return True, None, {
            "format": FORMAT_TEU2,
            "num_sections": len(sections),
            "nonzero_tensors": len(sections),
            "num_tensors": len(specs),
            "total_entries": int(header.total_entries),
        }
    try:
        plan = load_lora_update(p, model_config, max_update_bytes=max_update_bytes)
    except UpdateValidationError as exc:
        return False, f"invalid_lora:{exc}", {"format": FORMAT_LORA}
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid_lora:{type(exc).__name__}", {"format": FORMAT_LORA}
    return True, None, {"format": FORMAT_LORA, "nonzero_tensors": plan["covered"]}


_LORA_CACHE: dict[str, Any] = {"key": None, "plan": None}


def _file_key(path: Union[str, Path]) -> Optional[tuple]:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    rp = Path(path).resolve()
    return (str(rp), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _cached_lora_plan(path: Union[str, Path], model_config: Any) -> dict[str, Any]:
    key = _file_key(path)
    if key is not None and _LORA_CACHE["key"] == key:
        return _LORA_CACHE["plan"]
    plan = load_lora_update(path, model_config)
    _LORA_CACHE["key"] = key
    _LORA_CACHE["plan"] = plan
    return plan


def _add_scaled(target: torch.Tensor, delta: torch.Tensor, scale: float) -> None:
    d = delta.to(device=target.device, dtype=torch.float32)
    if scale != 1.0:
        d = d * float(scale)
    if target.dtype == torch.bfloat16:
        target.copy_((target.float() + d).to(torch.bfloat16))
    else:
        target.add_(d)


def apply_lora_to_state(
    path: Union[str, Path],
    state: Mapping[str, torch.Tensor],
    model_config: Any,
    *,
    alpha: float = 1.0,
) -> int:
    plan = _cached_lora_plan(path, model_config)
    tensors = plan["tensors"]
    modified = 0
    with torch.no_grad():
        for target, a_key, b_key, _r, is_emb in plan["pairs"]:
            w = state[target]
            a = tensors[a_key].to(device=w.device, dtype=torch.float32)
            b = tensors[b_key].to(device=w.device, dtype=torch.float32)
            delta = torch.matmul(b, a)
            if is_emb:
                delta = delta.T
            delta = delta * float(plan["pair_scales"][target])
            _add_scaled(w, delta, float(alpha))
            modified += 1
        for target, key in plan["additive"].items():
            _add_scaled(state[target], tensors[key], float(alpha))
            modified += 1
    return modified


def apply_update(
    path: Union[str, Path],
    state: Mapping[str, torch.Tensor],
    model_config: Any,
    *,
    alpha: float = 1.0,
) -> int:
    """Apply alpha * dW of a TEU2 or LoRA update in place (eval trials and merge)."""
    if detect_update_format(path) == FORMAT_TEU2:
        return apply_teu2_to_state(
            path,
            state,
            model_config,
            global_scale=float(alpha),
            max_workers=4,
            fast_cache=True,
            max_k_per_chunk=None,
        )
    return apply_lora_to_state(path, state, model_config, alpha=float(alpha))
