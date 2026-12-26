"""Unified full-layer adapter contract, parameter inventory audit, vLLM slice mapping, and validator.

Format v2 (teutonic_full_layer_v2) packs 100% of trainable model updates into a single
adapter_model.safetensors + adapter_config.json bundle:

1. 2D LoRA pairs (base_model.model.<module>.lora_A.weight of shape [r, in] and
   base_model.model.<module>.lora_B.weight of shape [out, r]) on every 2D matrix:
   q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
   reinjection_proj (if present), embed_tokens, and lm_head.
   Contribution: dW = (alpha / r) * (B @ A).
   (Also supports PEFT lora_embedding_A / lora_embedding_B on read for compatibility.)

2. Direct additive deltas (delta.<param_name> of exact parameter shape) on every
   non-LoRA parameter: all RMSNorm weights (input_layernorm, post_attention_layernorm,
   post_self_attn_layernorm, post_mlp_layernorm, model.norm, model.loop_adaln_norm),
   model.prelude_reinjection_gate, model.loop_adaln_scale, model.loop_adaln_shift,
   and any bias vectors if present.
   Contribution: dw = delta.

Linear coalition combination is exact across both families:
    W_coalition = W_base + sum_i c_i * dW_i
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from teutonic_m1 import config

ALLOWED_LORA_LEAVES: frozenset[str] = frozenset(config.FULL_LAYER_LORA_TARGET_MODULES)

# Allowed suffixes / exact names for direct additive deltas.
ALLOWED_DELTA_SUFFIXES: tuple[str, ...] = (
    "layernorm.weight",
    "norm.weight",
    ".bias",
    "loop_adaln_scale",
    "loop_adaln_shift",
    "prelude_reinjection_gate",
    "reinjection_gate",
)


@dataclass(frozen=True)
class ParameterCoverageReport:
    """Audit result verifying what fraction of a model's parameters are trainable."""

    total_tensors: int
    total_params: int
    lora_2d_tensors: int
    lora_2d_params: int
    delta_tensors: int
    delta_params: int
    uncovered_names: tuple[str, ...] = ()

    @property
    def trainable_tensors(self) -> int:
        return self.lora_2d_tensors + self.delta_tensors

    @property
    def trainable_params(self) -> int:
        return self.lora_2d_params + self.delta_params

    @property
    def coverage_ratio(self) -> float:
        return (self.trainable_params / self.total_params) if self.total_params > 0 else 1.0

    @property
    def is_full_coverage(self) -> bool:
        return len(self.uncovered_names) == 0 and self.trainable_params == self.total_params


@dataclass(frozen=True)
class ParsedAdapter:
    """Parsed unified adapter tensors separated into 2D LoRA pairs and direct additive deltas."""

    rank: int
    alpha: float
    scale: float
    format_version: int
    lora_pairs: dict[str, tuple[Any, Any, bool]]  # hf_weight_key -> (A, B, transpose_product)
    additive_deltas: dict[str, Any]  # hf_param_name -> delta tensor
    raw_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterValidationResult:
    """Result of strict schema + numerical validation of a miner adapter directory."""

    valid: bool
    errors: tuple[str, ...]
    format_version: int
    rank: int
    alpha: float
    num_lora_pairs: int
    num_deltas: int
    total_bytes: int
    sha256: str


@dataclass(frozen=True)
class VllmParamSlice:
    """Exact mapping from an HF/checkpoint parameter key to a live vLLM parameter slice."""

    hf_param_name: str
    vllm_param_name: str
    row_start: Optional[int] = None
    row_end: Optional[int] = None


def is_allowed_delta_param_name(param_name: str) -> bool:
    """Return True if param_name is an allowed non-LoRA additive delta parameter."""
    if not param_name or ".." in param_name or param_name.startswith("."):
        return False
    return any(param_name.endswith(sfx) or param_name == sfx for sfx in ALLOWED_DELTA_SUFFIXES)


def strip_peft_prefix(module_prefix: str) -> str:
    """Strip PEFT's base_model.model. prefix if present."""
    if module_prefix.startswith("base_model.model."):
        return module_prefix[len("base_model.model.") :]
    return module_prefix


def parse_lora_tensor_key(key: str) -> Optional[tuple[str, str, bool]]:
    """Parse a LoRA tensor key into (module_prefix, 'A'|'B', is_embedding_style).

    Returns None if key is not a LoRA tensor key.
    """
    for suffix, side, is_emb in (
        (".lora_A.weight", "A", False),
        (".lora_B.weight", "B", False),
        (".lora_A.default.weight", "A", False),
        (".lora_B.default.weight", "B", False),
        (".lora_embedding_A", "A", True),
        (".lora_embedding_B", "B", True),
        (".lora_embedding_A.default", "A", True),
        (".lora_embedding_B.default", "B", True),
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)], side, is_emb
    return None


def parse_delta_tensor_key(key: str) -> Optional[str]:
    """Parse a delta.<param_name> key into <param_name>, or None."""
    if key.startswith(config.DELTA_KEY_PREFIX):
        param_name = key[len(config.DELTA_KEY_PREFIX) :]
        if param_name:
            return param_name
    return None


def lora_prefix_to_hf_weight_key(
    prefix: str,
    available_keys: Optional[set[str]] = None,
) -> Optional[str]:
    """Map a PEFT module prefix (e.g. base_model.model.model.core.0.self_attn.q_proj)
    to its canonical HF checkpoint parameter name (e.g. model.core.0.self_attn.q_proj.weight).
    """
    stripped = strip_peft_prefix(prefix)
    if available_keys is None:
        return f"{stripped}.weight"

    candidates = [
        f"{stripped}.weight",
        f"model.{stripped}.weight",
    ]
    if stripped.startswith("model."):
        candidates.append(f"{stripped[len('model.'):]}.weight")

    for cand in candidates:
        if cand in available_keys:
            return cand
    return None


def classify_model_parameters(
    model: Any,
    lora_target_leaves: Sequence[str] = config.FULL_LAYER_LORA_TARGET_MODULES,
) -> tuple[list[str], list[str], ParameterCoverageReport]:
    """Classify every parameter in model into (lora_2d_param_names, delta_param_names, report).

    Every 2D *.weight belonging to a module whose leaf name is in lora_target_leaves
    is assigned to 2D LoRA. Every remaining parameter (1D norms, biases, and small loop-modulation
    / reinjection gate tensors) is assigned to direct additive deltas.
    """
    target_set = set(lora_target_leaves)
    lora_names: list[str] = []
    delta_names: list[str] = []
    uncovered: list[str] = []

    total_tensors = 0
    total_params = 0
    lora_params = 0
    delta_params = 0

    for name, param in model.named_parameters():
        total_tensors += 1
        numel = int(param.numel())
        total_params += numel

        if name.endswith(".weight") and param.ndim == 2:
            mod_name = name[: -len(".weight")]
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in target_set:
                lora_names.append(name)
                lora_params += numel
                continue

        if is_allowed_delta_param_name(name) or param.ndim == 1:
            delta_names.append(name)
            delta_params += numel
        else:
            uncovered.append(name)

    report = ParameterCoverageReport(
        total_tensors=total_tensors,
        total_params=total_params,
        lora_2d_tensors=len(lora_names),
        lora_2d_params=lora_params,
        delta_tensors=len(delta_names),
        delta_params=delta_params,
        uncovered_names=tuple(uncovered),
    )
    return lora_names, delta_names, report


def resolve_hf_param_to_vllm_slice(
    hf_param_name: str,
    vllm_params: Mapping[str, Any],
    *,
    num_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    vllm_modules: Optional[Mapping[str, Any]] = None,
) -> Optional[VllmParamSlice]:
    """Map an HF checkpoint parameter name to its exact vLLM live parameter and row slice.

    Handles:
    - Fused QKV: *.self_attn.{q,k,v}_proj.weight -> *.self_attn.qkv_proj.weight[start:end]
    - Fused MLP: *.mlp.{gate,up}_proj.weight -> *.mlp.gate_up_proj.weight[start:end]
    - Direct 1:1 mappings: embed_tokens.weight, lm_head.weight, o_proj.weight,
      down_proj.weight, all RMSNorm weights, prelude_reinjection_gate,
      loop_adaln_scale, loop_adaln_shift.
    """
    # Direct 1:1 match first
    if hf_param_name in vllm_params:
        return VllmParamSlice(hf_param_name=hf_param_name, vllm_param_name=hf_param_name)

    # Fused QKV projection
    for proj, slot in (
        (".self_attn.q_proj.weight", "q"),
        (".self_attn.k_proj.weight", "k"),
        (".self_attn.v_proj.weight", "v"),
    ):
        if hf_param_name.endswith(proj):
            prefix = hf_param_name[: -len(proj)]
            vllm_name = f"{prefix}.self_attn.qkv_proj.weight"
            if vllm_name not in vllm_params:
                return None

            q_size: Optional[int] = None
            kv_size: Optional[int] = None

            # Prefer inspecting the live vLLM attention module if available (exact even under TP>1)
            if vllm_modules is not None:
                attn_mod = vllm_modules.get(f"{prefix}.self_attn")
                if attn_mod is not None and hasattr(attn_mod, "q_size") and hasattr(attn_mod, "kv_size"):
                    q_size = int(attn_mod.q_size)
                    kv_size = int(attn_mod.kv_size)

            if q_size is None or kv_size is None:
                if num_heads is not None and num_kv_heads is not None and head_dim is not None:
                    q_size = int(num_heads) * int(head_dim)
                    kv_size = int(num_kv_heads) * int(head_dim)
                else:
                    raise ValueError(
                        f"Cannot determine QKV slice offsets for {hf_param_name}: "
                        "pass vllm_modules or (num_heads, num_kv_heads, head_dim)"
                    )

            if slot == "q":
                return VllmParamSlice(hf_param_name, vllm_name, 0, q_size)
            if slot == "k":
                return VllmParamSlice(hf_param_name, vllm_name, q_size, q_size + kv_size)
            return VllmParamSlice(hf_param_name, vllm_name, q_size + kv_size, q_size + 2 * kv_size)

    # Fused gate_up projection
    for proj, slot in (
        (".mlp.gate_proj.weight", "gate"),
        (".mlp.up_proj.weight", "up"),
    ):
        if hf_param_name.endswith(proj):
            prefix = hf_param_name[: -len(proj)]
            vllm_name = f"{prefix}.mlp.gate_up_proj.weight"
            if vllm_name not in vllm_params:
                return None
            total_rows = int(vllm_params[vllm_name].shape[0])
            if total_rows % 2 != 0:
                raise ValueError(f"Expected even rows for {vllm_name}, got {total_rows}")
            half = total_rows // 2
            if slot == "gate":
                return VllmParamSlice(hf_param_name, vllm_name, 0, half)
            return VllmParamSlice(hf_param_name, vllm_name, half, total_rows)

    return None


def compute_lora_delta(a_t: Any, b_t: Any, *, scale: float, transpose_product: bool = False) -> Any:
    """Compute scale * (B @ A) in FP32 (or transposed for PEFT embedding LoRA)."""
    import torch

    prod = torch.matmul(b_t.to(dtype=torch.float32), a_t.to(dtype=torch.float32))
    if transpose_product:
        prod = prod.transpose(0, 1)
    if scale != 1.0:
        prod = prod * float(scale)
    return prod


def _load_adapter_config(root: Path, weights_path: Path) -> dict[str, Any]:
    """Load adapter config from adapter_config.json or fallback to safetensors header metadata."""
    cfg_path = root / config.ADAPTER_CONFIG_FILE
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))

    from safetensors import safe_open

    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        inferred_r: Optional[int] = None
        if "r" not in meta:
            for k in keys:
                parsed = parse_lora_tensor_key(k)
                if parsed is not None and parsed[1] == "A":
                    inferred_r = int(f.get_slice(k).get_shape()[0])
                    break
        has_deltas = any(parse_delta_tensor_key(k) is not None for k in keys)

    r_val = int(meta["r"]) if "r" in meta else (inferred_r if inferred_r is not None else config.DEFAULT_LORA_RANK)
    alpha_val = float(meta["lora_alpha"]) if "lora_alpha" in meta else float(2 * r_val)
    fmt_ver = int(meta["format_version"]) if "format_version" in meta else (2 if has_deltas else 1)
    return {
        "r": r_val,
        "lora_alpha": alpha_val,
        "format_version": fmt_ver,
        "adapter_type": meta.get("adapter_type", config.ADAPTER_TYPE_FULL_LAYER if fmt_ver == 2 else "peft_lora"),
    }


def parse_adapter_dir(
    adapter_dir: Union[str, Path],
    *,
    available_hf_keys: Optional[set[str]] = None,
    device: str = "cpu",
) -> ParsedAdapter:
    """Load and parse an adapter directory (v1 or v2) into 2D LoRA pairs and additive deltas."""
    from safetensors.torch import load_file

    root = Path(adapter_dir)
    weights_path = root / config.ADAPTER_WEIGHTS_FILE
    cfg = _load_adapter_config(root, weights_path)
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    fmt_ver = int(cfg.get("format_version", 1))
    scale = alpha / float(r)

    raw = load_file(str(root / config.ADAPTER_WEIGHTS_FILE), device=device)

    tmp_pairs: dict[str, dict[str, Any]] = {}
    is_emb_flag: dict[str, bool] = {}
    additive_deltas: dict[str, Any] = {}

    for key, tensor in raw.items():
        delta_param = parse_delta_tensor_key(key)
        if delta_param is not None:
            additive_deltas[delta_param] = tensor
            continue

        parsed = parse_lora_tensor_key(key)
        if parsed is not None:
            mod_prefix, side, is_emb = parsed
            tmp_pairs.setdefault(mod_prefix, {})[side] = tensor
            is_emb_flag[mod_prefix] = is_emb_flag.get(mod_prefix, False) or is_emb
            continue

        raise ValueError(f"Unrecognized tensor key in adapter {root}: {key!r}")

    lora_pairs: dict[str, tuple[Any, Any, bool]] = {}
    for mod_prefix in sorted(tmp_pairs.keys()):
        pair = tmp_pairs[mod_prefix]
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {mod_prefix!r} in {root}")
        hf_key = lora_prefix_to_hf_weight_key(mod_prefix, available_hf_keys)
        if hf_key is not None:
            lora_pairs[hf_key] = (pair["A"], pair["B"], bool(is_emb_flag[mod_prefix]))

    return ParsedAdapter(
        rank=r,
        alpha=alpha,
        scale=scale,
        format_version=fmt_ver,
        lora_pairs=lora_pairs,
        additive_deltas=additive_deltas,
        raw_config=cfg,
    )


def lora_effective_frobenius_norm_sq(a_t: Any, b_t: Any, *, scale: float) -> float:
    '''Exact ||scale * B @ A||_F^2 = scale^2 * tr((B^T B) @ (A A^T)) in float64 without dense B @ A.'''
    import torch

    a = a_t.to(dtype=torch.float64)
    b = b_t.to(dtype=torch.float64)
    btb = b.T @ b
    aat = a @ a.T
    val = float((btb * aat).sum().item()) * (float(scale) ** 2)
    return max(0.0, val)


def validate_adapter(
    adapter_dir: Union[str, Path],
    *,
    expected_shapes: Optional[Mapping[str, tuple[int, ...]]] = None,
    max_lora_rank: int = config.MAX_LORA_RANK,
    max_bytes: int = config.MAX_ADAPTER_BYTES,
    max_delta_l2_norm: Optional[float] = config.MAX_DELTA_L2_NORM,
    max_lora_layer_norm: Optional[float] = config.MAX_LORA_LAYER_NORM,
    max_lora_total_norm: Optional[float] = config.MAX_LORA_TOTAL_NORM,
    require_full_coverage: bool = False,
) -> AdapterValidationResult:
    """Strictly validate a miner adapter directory against Mechanism 1's v1/v2 contract."""
    import torch
    from safetensors.torch import load_file

    root = Path(adapter_dir)
    errors: list[str] = []

    weights_path = root / config.ADAPTER_WEIGHTS_FILE

    if not weights_path.is_file():
        return AdapterValidationResult(
            valid=False,
            errors=(f"Missing {config.ADAPTER_WEIGHTS_FILE}",),
            format_version=0,
            rank=0,
            alpha=0.0,
            num_lora_pairs=0,
            num_deltas=0,
            total_bytes=0,
            sha256="",
        )

    total_bytes = weights_path.stat().st_size
    if total_bytes > max_bytes:
        errors.append(f"Adapter size {total_bytes} exceeds max_bytes={max_bytes}")

    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    try:
        cfg = _load_adapter_config(root, weights_path)
    except Exception as exc:
        return AdapterValidationResult(
            valid=False,
            errors=(f"Invalid adapter config/metadata: {exc}",),
            format_version=0,
            rank=0,
            alpha=0.0,
            num_lora_pairs=0,
            num_deltas=0,
            total_bytes=total_bytes,
            sha256=sha256,
        )

    fmt_ver = int(cfg.get("format_version", 1))
    if fmt_ver not in (1, 2):
        errors.append(f"Unsupported format_version={fmt_ver}; expected 1 or 2")

    try:
        r = int(cfg["r"])
    except Exception:
        r = 0
        errors.append("Missing or non-integer 'r' in adapter_config.json")
    if r <= 0 or r > max_lora_rank:
        errors.append(f"LoRA rank r={r} out of allowed range [1, {max_lora_rank}]")

    try:
        alpha = float(cfg.get("lora_alpha", r))
    except Exception:
        alpha = 0.0
        errors.append("Invalid 'lora_alpha' in adapter_config.json")
    if not math.isfinite(alpha) or alpha <= 0.0:
        errors.append(f"Invalid lora_alpha={alpha}; must be finite and > 0")

    try:
        tensors = load_file(str(weights_path), device="cpu")
    except Exception as exc:
        errors.append(f"Failed to load safetensors: {exc}")
        return AdapterValidationResult(
            valid=False,
            errors=tuple(errors),
            format_version=fmt_ver,
            rank=r,
            alpha=alpha,
            num_lora_pairs=0,
            num_deltas=0,
            total_bytes=total_bytes,
            sha256=sha256,
        )

    if not tensors:
        errors.append("Adapter safetensors contains no tensors")

    tmp_pairs: dict[str, dict[str, Any]] = {}
    is_emb_flag: dict[str, bool] = {}
    deltas: dict[str, Any] = {}
    total_update_sq = 0.0
    scale = (alpha / float(r)) if (r > 0 and math.isfinite(alpha) and alpha > 0.0) else 0.0

    for key, t in tensors.items():
        if not torch.is_floating_point(t):
            errors.append(f"Tensor {key!r} has non-floating dtype {t.dtype}")
            continue
        if not bool(torch.isfinite(t).all().item()):
            errors.append(f"Tensor {key!r} contains NaN or Inf")
            continue

        delta_param = parse_delta_tensor_key(key)
        if delta_param is not None:
            if not is_allowed_delta_param_name(delta_param):
                errors.append(f"Disallowed delta parameter name: {delta_param!r}")
            else:
                deltas[delta_param] = t
                d_sq = float(t.to(dtype=torch.float64).pow(2).sum().item())
                total_update_sq += d_sq
                if max_delta_l2_norm is not None:
                    l2 = math.sqrt(max(0.0, d_sq))
                    if l2 > max_delta_l2_norm:
                        errors.append(
                            f"Delta {delta_param!r} L2 norm {l2:.4g} > max_delta_l2_norm={max_delta_l2_norm}"
                        )
                if expected_shapes is not None:
                    if delta_param not in expected_shapes:
                        errors.append(f"Unknown delta parameter {delta_param!r} not in model")
                    elif tuple(t.shape) != tuple(expected_shapes[delta_param]):
                        errors.append(
                            f"Delta {delta_param!r} shape {tuple(t.shape)} != expected {tuple(expected_shapes[delta_param])}"
                        )
            continue

        parsed = parse_lora_tensor_key(key)
        if parsed is None:
            errors.append(f"Disallowed/unrecognized tensor key: {key!r}")
            continue

        mod_prefix, side, is_emb = parsed
        leaf = strip_peft_prefix(mod_prefix).rsplit(".", 1)[-1]
        if leaf not in ALLOWED_LORA_LEAVES:
            errors.append(f"Disallowed LoRA target module leaf {leaf!r} in key {key!r}")
            continue
        if t.ndim != 2:
            errors.append(f"LoRA tensor {key!r} must be 2D, got shape {tuple(t.shape)}")
            continue
        tmp_pairs.setdefault(mod_prefix, {})[side] = t
        is_emb_flag[mod_prefix] = is_emb_flag.get(mod_prefix, False) or is_emb

    covered_keys: set[str] = set(deltas.keys())
    expected_key_set = set(expected_shapes.keys()) if expected_shapes is not None else None

    for mod_prefix, pair in sorted(tmp_pairs.items()):
        if "A" not in pair or "B" not in pair:
            errors.append(f"Orphan LoRA tensor for {mod_prefix!r} (missing A or B)")
            continue
        a_t, b_t = pair["A"], pair["B"]
        if a_t.shape[0] != r or b_t.shape[1] != r:
            errors.append(
                f"LoRA pair {mod_prefix!r} rank mismatch: A={tuple(a_t.shape)}, B={tuple(b_t.shape)}, expected r={r}"
            )
            continue
        if scale > 0.0 and (max_lora_layer_norm is not None or max_lora_total_norm is not None):
            layer_sq = lora_effective_frobenius_norm_sq(a_t, b_t, scale=scale)
            total_update_sq += layer_sq
            layer_norm = math.sqrt(layer_sq)
            if not math.isfinite(layer_norm):
                errors.append(f"lora_layer_norm_exceeded: {mod_prefix!r} has non-finite effective norm")
            elif max_lora_layer_norm is not None and layer_norm > max_lora_layer_norm:
                errors.append(
                    f"lora_layer_norm_exceeded: {mod_prefix!r} effective norm {layer_norm:.4g} "
                    f"> max_lora_layer_norm={max_lora_layer_norm}"
                )
        eff_shape = (
            (int(a_t.shape[1]), int(b_t.shape[0]))
            if is_emb_flag[mod_prefix]
            else (int(b_t.shape[0]), int(a_t.shape[1]))
        )
        hf_key = lora_prefix_to_hf_weight_key(mod_prefix, expected_key_set)
        if expected_shapes is not None:
            if hf_key is None or hf_key not in expected_shapes:
                errors.append(f"LoRA target {mod_prefix!r} not found in expected model parameters")
            else:
                if eff_shape != tuple(expected_shapes[hf_key]):
                    errors.append(
                        f"LoRA {hf_key!r} effective shape {eff_shape} != expected {tuple(expected_shapes[hf_key])}"
                    )
                covered_keys.add(hf_key)

    if max_lora_total_norm is not None:
        total_norm = math.sqrt(max(0.0, total_update_sq))
        if not math.isfinite(total_norm) or total_norm > max_lora_total_norm:
            errors.append(
                f"lora_total_norm_exceeded: total effective norm {total_norm:.4g} "
                f"> max_lora_total_norm={max_lora_total_norm}"
            )

    if require_full_coverage and expected_shapes is not None:
        missing = sorted(set(expected_shapes.keys()) - covered_keys)
        if missing:
            errors.append(
                f"Full coverage required, but {len(missing)} model parameters are uncovered "
                f"(first 5: {missing[:5]})"
            )

    return AdapterValidationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        format_version=fmt_ver,
        rank=r,
        alpha=alpha,
        num_lora_pairs=len(tmp_pairs),
        num_deltas=len(deltas),
        total_bytes=total_bytes,
        sha256=sha256,
    )
