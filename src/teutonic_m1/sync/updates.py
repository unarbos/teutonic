"""SN3 Run 8 update loader: BF16 LoRA (rank <= 128) .safetensors + small-param direct deltas.

Large 2D matrices may only be submitted as BF16 LoRA pairs (rank <= 128; lower ranks and subsets
allowed). Direct BF16 deltas are permitted only for the small normalization, loop-modulation, and
prelude-reinjection parameters. TEU2 and dense large-matrix deltas are rejected.

Weighted products B_i A_i are merged as dense deltas without truncating the aggregate to the submission rank cap.
"""

from __future__ import annotations

import json
import math
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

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

RUN8_MAX_LORA_RANK = 128
# Full rank-128 BF16 LoRA across all 240 large 2D matrices + all 141 small params on 35B
# is (6,240,256 * 128 + 1,179,648) * 2 bytes = 1,599,864,832 bytes (1525.75 MiB) + ~100 KiB header.
RUN8_MAX_UPDATE_BYTES = 1600 * 1024 * 1024  # 1600 MiB (1,677,721,600 bytes)

_LORA_PLAIN_SUFFIXES = ((".lora_A", "A"), (".lora_B", "B"))
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Small normalization, loop-modulation, and reinjection parameters eligible for direct BF16 deltas.
_SMALL_DIRECT_DELTA_EXACT = frozenset(
    {
        "model.norm.weight",
        "model.prelude_reinjection_gate",
        "model.loop_adaln_norm.weight",
        "model.loop_adaln_scale",
        "model.loop_adaln_shift",
    }
)
_SMALL_DIRECT_DELTA_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".post_self_attn_layernorm.weight",
    ".post_mlp_layernorm.weight",
)


def is_small_direct_delta_param(param_name: str) -> bool:
    """Return True iff canonical param_name is an allowed small direct-delta parameter."""
    return param_name in _SMALL_DIRECT_DELTA_EXACT or param_name.endswith(
        _SMALL_DIRECT_DELTA_SUFFIXES
    )


class UpdateValidationError(ValueError):
    """Raised when a submitted update does not satisfy the sync update policy."""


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
    max_update_bytes: int = RUN8_MAX_UPDATE_BYTES,
    max_lora_rank: Optional[int] = RUN8_MAX_LORA_RANK,
    bf16_only: bool = True,
    small_params_only_for_direct_deltas: bool = True,
) -> dict[str, Any]:
    """Parse and strictly validate a LoRA .safetensors update. Returns a plan dict."""
    from safetensors import safe_open

    p = Path(path)
    size = p.stat().st_size
    if size > int(max_update_bytes):
        raise UpdateValidationError(f"update_too_large:{size}")
    header, meta = _read_safetensors_header(p)
    specs = _canonical_specs(model_config)

    if bf16_only:
        for key, entry in header.items():
            hdr_dtype = entry.get("dtype") if isinstance(entry, dict) else None
            if hdr_dtype != "BF16":
                raise UpdateValidationError(f"unsupported_dtype:{key}:{hdr_dtype}")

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

    plan_pairs: list[tuple[str, str, str, int, bool]] = []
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
        if max_lora_rank is not None and r > int(max_lora_rank):
            raise UpdateValidationError(f"lora_rank_exceeds_max:{target}:{r}>{max_lora_rank}")
        plan_pairs.append((target, sides["A"], sides["B"], r, bool(emb.get(target))))

    for target, key in additive.items():
        if small_params_only_for_direct_deltas and not is_small_direct_delta_param(target):
            raise UpdateValidationError(f"dense_delta_not_allowed:{target}")
        shp = tuple(int(x) for x in header[key].get("shape", []))
        if shp != tuple(specs[target]):
            raise UpdateValidationError(f"bad_delta_shape:{target}")

    global_scale, alpha = _lora_scale(meta)

    allowed_dtypes = (torch.bfloat16,) if bf16_only else _FLOAT_DTYPES
    tensors: dict[str, torch.Tensor] = {}
    any_nonzero = False
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for key in header:
                t = f.get_tensor(key)
                if t.dtype not in allowed_dtypes:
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

    # FP32 overflow screen: BF16 values are finite but B.float() @ A.float() (times the
    # LoRA scale) can overflow FP32, which turns the merged model nonfinite.
    # Cheap exact bound first: |(B@A)_ij| * |scale| <= r * maxabs(B) * maxabs(A) * |scale|.
    # Only pairs whose float64 bound reaches float32 max get an exact chunked FP32 check.
    fp32_max = float(torch.finfo(torch.float32).max)
    with torch.no_grad():
        for target, a_key, b_key, r, _is_emb in plan_pairs:
            a64 = tensors[a_key].to(torch.float64)
            b64 = tensors[b_key].to(torch.float64)
            ma = float(a64.abs().max().item()) if a64.numel() else 0.0
            mb = float(b64.abs().max().item()) if b64.numel() else 0.0
            if global_scale is not None:
                sc = float(global_scale)
            else:
                sc = float(alpha) / float(r)
            if not (math.isfinite(ma) and math.isfinite(mb) and math.isfinite(sc)):
                raise UpdateValidationError(f"fp32_overflow:{target}")
            # matmul(B, A) runs before scaling, so the unscaled product must stay finite too.
            bound = float(r) * mb * ma * max(1.0, abs(sc))
            if math.isfinite(bound) and bound < fp32_max:
                continue
            a32 = tensors[a_key].float()
            b32 = tensors[b_key].float()
            rows = max(1, int(b32.shape[0]))
            step = max(1, (1 << 24) // max(1, int(a32.shape[1])))
            for start in range(0, rows, step):
                prod = torch.matmul(b32[start : start + step], a32)
                if sc != 1.0:
                    prod = prod * sc
                if not bool(torch.isfinite(prod).all()):
                    raise UpdateValidationError(f"fp32_overflow:{target}")
        # Direct-delta small parameters (e.g. model.norm.weight): reject entries whose
        # FP32 square overflows (catches near-BF16-max deltas like 3e38 that blow up forward).
        for target, key in additive.items():
            t32 = tensors[key].float()
            if not bool(torch.isfinite(t32 * t32).all()):
                raise UpdateValidationError(f"fp32_overflow:{target}")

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
    max_update_bytes: int = RUN8_MAX_UPDATE_BYTES,
    max_lora_rank: Optional[int] = RUN8_MAX_LORA_RANK,
    allow_teu2: bool = False,
    bf16_only: bool = True,
    small_params_only_for_direct_deltas: bool = True,
) -> tuple[bool, Optional[str], dict[str, Any]]:
    """Validate a Run 8 BF16 LoRA (rank <= 128) + small-param direct-delta safetensors file."""
    p = Path(path)
    fmt = detect_update_format(p)
    if fmt == FORMAT_TEU2:
        if not allow_teu2:
            return False, "invalid_format:teu2_not_allowed", {"format": FORMAT_TEU2}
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
        plan = load_lora_update(
            p,
            model_config,
            max_update_bytes=max_update_bytes,
            max_lora_rank=max_lora_rank,
            bf16_only=bf16_only,
            small_params_only_for_direct_deltas=small_params_only_for_direct_deltas,
        )
    except UpdateValidationError as exc:
        return False, f"invalid_lora:{exc}", {"format": FORMAT_LORA}
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid_lora:{type(exc).__name__}", {"format": FORMAT_LORA}
    return True, None, {"format": FORMAT_LORA, "nonzero_tensors": plan["covered"]}


_LORA_CACHE_MAX = 32
_LORA_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()


def clear_lora_cache() -> None:
    _LORA_CACHE.clear()


def _file_key(path: Union[str, Path]) -> Optional[tuple]:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    rp = Path(path).resolve()
    return (str(rp), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _cached_lora_plan(path: Union[str, Path], model_config: Any) -> dict[str, Any]:
    key = _file_key(path)
    if key is not None and key in _LORA_CACHE:
        _LORA_CACHE.move_to_end(key)
        return _LORA_CACHE[key]
    # Already validated at staging time; keep apply path permissive for replay compatibility.
    plan = load_lora_update(
        path,
        model_config,
        max_update_bytes=DEFAULT_MAX_UPDATE_BYTES,
        max_lora_rank=None,
        bf16_only=False,
        small_params_only_for_direct_deltas=False,
    )
    if key is not None:
        _LORA_CACHE[key] = plan
        _LORA_CACHE.move_to_end(key)
        while len(_LORA_CACHE) > _LORA_CACHE_MAX:
            _LORA_CACHE.popitem(last=False)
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
    """Apply alpha * dW of an update in place (eval trials and dense FP32 merge)."""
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


def apply_merged_updates_from_fp32_base(
    weighted_paths: Sequence[tuple[Union[str, Path], float]],
    fp32_base: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    model_config: Any,
    *,
    alpha: float = 1.0,
) -> int:
    """Build target_state as (fp32_base + sum_k (alpha * w_k) * dW_k) cast once to target dtype.

    Accumulates one parameter at a time in FP32 in the exact order of weighted_paths so the
    resulting BF16 weights are bit-identical to committing each update into fp32_base and casting
    to BF16 once (no per-miner BF16 rounding drift).
    """
    active = [
        (p, float(alpha) * float(w))
        for p, w in weighted_paths
        if float(w) != 0.0 and float(alpha) != 0.0
    ]
    if not active:
        return 0

    # If any legacy TEU2 update is present, fall back to sequential FP32 accumulation on a
    # per-parameter basis only when all updates are LoRA; otherwise apply via apply_update.
    if any(detect_update_format(p) == FORMAT_TEU2 for p, _ in active):
        modified = 0
        for p, eff_scale in active:
            modified += apply_update(p, target_state, model_config, alpha=eff_scale)
        return modified

    ops_by_target: dict[str, list[tuple[Any, ...]]] = {}
    for p, eff_scale in active:
        plan = _cached_lora_plan(p, model_config)
        tensors = plan["tensors"]
        for target, a_key, b_key, _r, is_emb in plan["pairs"]:
            ops_by_target.setdefault(target, []).append(
                ("pair", tensors[a_key], tensors[b_key], float(plan["pair_scales"][target]), is_emb, eff_scale)
            )
        for target, key in plan["additive"].items():
            ops_by_target.setdefault(target, []).append(
                ("add", tensors[key], eff_scale)
            )

    with torch.no_grad():
        for target, ops in ops_by_target.items():
            dst_w = target_state[target]
            acc = fp32_base[target].to(device=dst_w.device, dtype=torch.float32, copy=True)
            for op in ops:
                if op[0] == "pair":
                    _, a_t, b_t, pair_scale, is_emb, eff_scale = op
                    a = a_t.to(device=dst_w.device, dtype=torch.float32)
                    b = b_t.to(device=dst_w.device, dtype=torch.float32)
                    delta = torch.matmul(b, a)
                    if is_emb:
                        delta = delta.T
                    delta = delta * pair_scale
                    if eff_scale != 1.0:
                        delta = delta * eff_scale
                    acc.add_(delta)
                else:
                    _, t_t, eff_scale = op
                    delta = t_t.to(device=dst_w.device, dtype=torch.float32)
                    if eff_scale != 1.0:
                        delta = delta * eff_scale
                    acc.add_(delta)
            dst_w.copy_(acc.to(dtype=dst_w.dtype))
            del acc

    return len(ops_by_target)
