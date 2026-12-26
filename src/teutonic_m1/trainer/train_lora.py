"""Fast bf16/fp32 PyTorch LoRA + full-layer trainer and mock miner driver (SPEC.md section 7).

Supports two modes:
- **Full-layer mode** (full_layer=True, format_version=2 / teutonic_full_layer_v2):
  Attaches LoRA (A, B) pairs to every 2D matrix (q/k/v/o_proj, gate/up/down_proj,
  reinjection_proj, embed_tokens, lm_head) AND unfreezes every non-LoRA parameter
  (all RMSNorm weights, loop_adaln scale/shift/norm, prelude_reinjection_gate, biases),
  recording their exact additive deltas (delta.<param_name> = w_trained - w_base).
  Achieves 100.0% parameter trainability in a single ~205 MB safetensors bundle.
- **Legacy 7-module LoRA mode** (full_layer=False, format_version=1):
  PEFT LoRA on q/k/v/o/gate/up/down projections only.

Heavy dependencies (torch, transformers, peft, safetensors) are imported lazily
inside functions so importing this module stays lightweight on CPU-only hosts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np

from teutonic_m1 import config
from teutonic_m1.contracts import LoraRef
from teutonic_m1.protocol.adapter import classify_model_parameters

if TYPE_CHECKING:
    from teutonic_m1.data.teutonic_dataset import EpochData


VALID_MODES = ("sft", "ascent", "noise")


@dataclass
class TrainResult:
    """Result returned by train_lora / train_full_layer."""

    lora_ref: LoraRef
    initial_loss: float
    final_loss: float
    steps: int
    mode: str
    loss_history: list[float] = field(default_factory=list)
    full_layer: bool = False
    trainable_params: int = 0
    total_base_params: int = 0


def adapter_weights_sha256(adapter_dir: str | Path) -> str:
    """Return sha256 hex digest of adapter_model.safetensors bytes (SPEC.md section 3)."""
    weights_path = Path(adapter_dir) / config.ADAPTER_WEIGHTS_FILE
    return hashlib.sha256(weights_path.read_bytes()).hexdigest()


def _try_register_looped_model() -> None:
    """Lazily import teutonic_m1.model if present so AutoModelForCausalLM knows looped_qwen."""
    try:
        import teutonic_m1.model  # noqa: F401
        try:
            import teutonic_m1.model.modeling  # noqa: F401
        except Exception:
            pass
    except Exception:
        pass


def _resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _load_base_model(base_dir: str | Path, device: str) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    _try_register_looped_model()
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(base_dir), torch_dtype=dtype)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _prepare_token_sequences(
    tokens: str | Path | np.ndarray,
    seq_len: Optional[int] = None,
) -> np.ndarray:
    arr = np.load(tokens, allow_pickle=False) if isinstance(tokens, (str, Path)) else np.asarray(tokens)
    arr = np.asarray(arr, dtype=np.int64)
    if arr.ndim == 1:
        if seq_len is None or seq_len <= 0:
            raise ValueError("seq_len must be > 0 when passing a 1D token array")
        n_seqs = arr.size // seq_len
        if n_seqs == 0:
            if arr.size < 2:
                raise ValueError("Need at least 2 tokens for causal LM training")
            return arr.reshape(1, arr.size)
        return arr[: n_seqs * seq_len].reshape(n_seqs, seq_len)
    if arr.ndim == 2:
        if seq_len is not None and seq_len > 0 and arr.shape[1] != seq_len:
            flat = arr.reshape(-1)
            n_seqs = flat.size // seq_len
            if n_seqs == 0:
                return arr
            return flat[: n_seqs * seq_len].reshape(n_seqs, seq_len)
        return arr
    raise ValueError(f"Expected 1D or 2D token array, got shape {arr.shape}")


def _find_matching_target_modules(
    model: Any,
    requested: Sequence[str],
) -> list[str]:
    """Return the subset of requested target module leaf names present in model."""
    leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    present = [m for m in requested if m in leaf_names]
    if not present:
        raise ValueError(
            f"None of target_modules {list(requested)} found in model; "
            f"available leaf names include {sorted(list(leaf_names))[:20]}"
        )
    return sorted(present)


@dataclass
class _FullLayerState:
    """Tracks unfrozen non-LoRA base parameters and their original snapshots for delta extraction."""

    # base_param_name -> (live_param_ref, base_fp32_cpu_snapshot, original_dtype)
    delta_params: dict[str, tuple[Any, Any, Any]] = field(default_factory=dict)
    total_base_params: int = 0
    covered_base_params: int = 0


def _attach_lora(
    base_model: Any,
    *,
    rank: int,
    alpha: int,
    target_modules: Sequence[str],
    full_layer: bool = False,
) -> tuple[Any, _FullLayerState]:
    import torch
    from peft import LoraConfig, get_peft_model

    matched = _find_matching_target_modules(base_model, target_modules)

    fl_state = _FullLayerState()
    base_param_map = dict(base_model.named_parameters())
    fl_state.total_base_params = sum(int(p.numel()) for p in base_param_map.values())

    delta_names: list[str] = []
    if full_layer:
        _lora_names, delta_names, report = classify_model_parameters(
            base_model, lora_target_leaves=matched
        )
        fl_state.covered_base_params = report.trainable_params
        if not report.is_full_coverage:
            raise ValueError(
                f"Full-layer training requires 100% parameter coverage, but "
                f"{len(report.uncovered_names)} parameters are uncovered: "
                f"{report.uncovered_names[:5]}"
            )
    else:
        fl_state.covered_base_params = sum(
            int(p.numel())
            for n, p in base_param_map.items()
            if n.endswith(".weight") and n[: -len(".weight")].rsplit(".", 1)[-1] in set(matched)
        )

    # Snapshot base non-LoRA parameters before PEFT wraps the model
    delta_snapshots: dict[str, tuple[Any, Any]] = {}
    if full_layer:
        for dname in delta_names:
            p = base_param_map[dname]
            delta_snapshots[dname] = (p.detach().float().cpu().clone(), p.dtype)

    lora_cfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        target_modules=matched,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    # Keep trainable LoRA weights in fp32 for stable optimizer updates even under bf16 autocast.
    for _name, param in peft_model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(dtype=torch.float32)

    # Unfreeze every delta parameter and keep in fp32 for exact delta tracking.
    if full_layer:
        peft_params = dict(peft_model.named_parameters())
        for dname in delta_names:
            peft_key = f"base_model.model.{dname}"
            if peft_key not in peft_params:
                raise KeyError(
                    f"Expected unfrozen delta parameter {peft_key!r} inside PEFT model"
                )
            p = peft_params[peft_key]
            snap_fp32, orig_dtype = delta_snapshots[dname]
            p.data = p.data.to(dtype=torch.float32)
            p.requires_grad_(True)
            fl_state.delta_params[dname] = (p, snap_fp32, orig_dtype)

    return peft_model, fl_state


def _restore_delta_params_to_base(fl_state: _FullLayerState, *, restore_dtype: bool = False) -> None:
    import torch

    with torch.no_grad():
        for _dname, (param, snap_fp32, orig_dtype) in fl_state.delta_params.items():
            target_dtype = orig_dtype if restore_dtype else torch.float32
            param.data = snap_fp32.to(device=param.device, dtype=target_dtype).clone()
            if restore_dtype:
                param.requires_grad_(False)


def _reset_lora_weights(
    peft_model: Any,
    fl_state: _FullLayerState,
    *,
    seed: int,
    mode: str,
    noise_std: float = 0.5,
) -> None:
    """Deterministically re-initialize LoRA A/B weights (and restore/perturb delta params) in-place."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    delta_param_ids = {id(p) for p, _, _ in fl_state.delta_params.values()}

    with torch.no_grad():
        # First restore all delta params back to exact base snapshot
        for _dname, (param, snap_fp32, _orig_dtype) in fl_state.delta_params.items():
            if mode == "noise":
                param.copy_(
                    snap_fp32.to(device=param.device, dtype=param.dtype)
                    + torch.randn_like(param) * float(noise_std)
                )
            else:
                param.copy_(snap_fp32.to(device=param.device, dtype=param.dtype))

        for name, param in peft_model.named_parameters():
            if not param.requires_grad or id(param) in delta_param_ids:
                continue
            if mode == "noise":
                param.copy_(torch.randn_like(param) * float(noise_std))
            elif "lora_A" in name or "lora_embedding_A" in name:
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
            elif "lora_B" in name or "lora_embedding_B" in name:
                nn.init.zeros_(param)


def _save_peft_adapter(
    peft_model: Any,
    out_dir: str | Path,
    *,
    full_layer: bool = False,
    fl_state: Optional[_FullLayerState] = None,
    save_dtype: str = "float32",
) -> str:
    """Save adapter_config.json + adapter_model.safetensors and return sha256.

    In legacy mode (full_layer=False), delegates directly to peft_model.save_pretrained().
    In full-layer mode (full_layer=True), writes canonical format_version=2 safetensors
    containing:
      - All 2D LoRA pairs normalized to base_model.model.<mod>.lora_A.weight [r, in]
        and base_model.model.<mod>.lora_B.weight [out, r] (including embed_tokens & lm_head)
      - All non-LoRA parameter deltas as delta.<param_name> = w_trained - w_base
    """
    import torch
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not full_layer:
        peft_model.save_pretrained(str(out_path), safe_serialization=True)
        cfg_path = out_path / config.ADAPTER_CONFIG_FILE
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg.get("target_modules"), list):
                cfg["target_modules"] = sorted(cfg["target_modules"])
            cfg_path.write_text(
                json.dumps(cfg, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return adapter_weights_sha256(out_path)

    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    out_dtype = dtype_map[save_dtype]

    # Collect PEFT LoRA state dict and canonicalize all keys (including lora_embedding_A/B -> lora_A/B.weight)
    from peft import get_peft_model_state_dict

    peft_sd = get_peft_model_state_dict(peft_model)
    out_tensors: dict[str, torch.Tensor] = {}

    emb_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in peft_sd.items():
        if k.endswith(".lora_embedding_A"):
            prefix = k[: -len(".lora_embedding_A")]
            emb_pairs.setdefault(prefix, {})["A"] = v
        elif k.endswith(".lora_embedding_B"):
            prefix = k[: -len(".lora_embedding_B")]
            emb_pairs.setdefault(prefix, {})["B"] = v
        elif k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight"):
            out_tensors[k] = v.detach().to(device="cpu", dtype=out_dtype).contiguous()
        elif k.endswith(".lora_A.default.weight"):
            canon = k[: -len(".lora_A.default.weight")] + ".lora_A.weight"
            out_tensors[canon] = v.detach().to(device="cpu", dtype=out_dtype).contiguous()
        elif k.endswith(".lora_B.default.weight"):
            canon = k[: -len(".lora_B.default.weight")] + ".lora_B.weight"
            out_tensors[canon] = v.detach().to(device="cpu", dtype=out_dtype).contiguous()

    # Convert PEFT embedding LoRA (lora_embedding_A [r, V], lora_embedding_B [H, r])
    # to canonical (lora_A.weight [r, H] = emb_B.T, lora_B.weight [V, r] = emb_A.T)
    # so B @ A = emb_A.T @ emb_B.T = (emb_B @ emb_A).T [V, H].
    for prefix, pair in sorted(emb_pairs.items()):
        a_canon = pair["B"].detach().transpose(0, 1).to(device="cpu", dtype=out_dtype).contiguous()
        b_canon = pair["A"].detach().transpose(0, 1).to(device="cpu", dtype=out_dtype).contiguous()
        out_tensors[f"{prefix}.lora_A.weight"] = a_canon
        out_tensors[f"{prefix}.lora_B.weight"] = b_canon

    # Extract exact additive deltas for all unfrozen non-LoRA parameters
    delta_keys: list[str] = []
    if fl_state is not None:
        for dname in sorted(fl_state.delta_params.keys()):
            param, snap_fp32, _orig_dtype = fl_state.delta_params[dname]
            delta = (param.detach().float().cpu() - snap_fp32).to(dtype=out_dtype).contiguous()
            key = f"{config.DELTA_KEY_PREFIX}{dname}"
            out_tensors[key] = delta
            delta_keys.append(dname)

    peft_cfg = peft_model.peft_config["default"]
    sorted_out = {k: out_tensors[k] for k in sorted(out_tensors.keys())}
    save_file(
        sorted_out,
        str(out_path / config.ADAPTER_WEIGHTS_FILE),
        metadata={
            "format": "pt",
            "format_version": str(config.ADAPTER_FORMAT_VERSION),
            "adapter_type": config.ADAPTER_TYPE_FULL_LAYER,
            "r": str(int(peft_cfg.r)),
            "lora_alpha": str(float(peft_cfg.lora_alpha)),
        },
    )
    target_mods = sorted(list(peft_cfg.target_modules)) if peft_cfg.target_modules else []
    adapter_cfg = {
        "adapter_type": config.ADAPTER_TYPE_FULL_LAYER,
        "bias": "none",
        "delta_keys": delta_keys,
        "format_version": config.ADAPTER_FORMAT_VERSION,
        "full_layer": True,
        "lora_alpha": int(peft_cfg.lora_alpha),
        "lora_dropout": float(peft_cfg.lora_dropout),
        "peft_type": "LORA",
        "r": int(peft_cfg.r),
        "target_modules": target_mods,
        "task_type": "CAUSAL_LM",
    }
    (out_path / config.ADAPTER_CONFIG_FILE).write_text(
        json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return adapter_weights_sha256(out_path)


def _eval_batch_loss(
    model: Any,
    seqs: np.ndarray,
    batch_size: int,
    device: str,
) -> float:
    import torch

    use_bf16 = device.startswith("cuda")
    model.eval()
    batch = torch.as_tensor(seqs[:batch_size], dtype=torch.long, device=device)
    with torch.no_grad():
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=batch, labels=batch)
        else:
            out = model(input_ids=batch, labels=batch)
    return float(out.loss.detach().float().item())


def _train_peft_in_place(
    peft_model: Any,
    fl_state: _FullLayerState,
    seqs: np.ndarray,
    *,
    out_dir: str | Path,
    uid: int,
    epoch: int,
    steps: int,
    lr: float,
    batch_size: int,
    device: str,
    mode: str,
    seed: int,
    noise_std: float,
    grad_clip: float,
    full_layer: bool = False,
    save_dtype: str = "float32",
) -> TrainResult:
    import torch

    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")

    _reset_lora_weights(peft_model, fl_state, seed=seed, mode=mode, noise_std=noise_std)

    n_seqs = seqs.shape[0]
    eff_batch = max(1, min(int(batch_size), n_seqs))
    initial_loss = _eval_batch_loss(peft_model, seqs, eff_batch, device)
    loss_history: list[float] = []

    if mode == "noise" or steps <= 0:
        final_loss = initial_loss
        sha = _save_peft_adapter(
            peft_model, out_dir, full_layer=full_layer, fl_state=fl_state, save_dtype=save_dtype
        )
        return TrainResult(
            lora_ref=LoraRef(uid=uid, epoch=epoch, path=str(out_dir), sha256=sha),
            initial_loss=initial_loss,
            final_loss=final_loss,
            steps=0,
            mode=mode,
            loss_history=loss_history,
            full_layer=full_layer,
            trainable_params=fl_state.covered_base_params,
            total_base_params=fl_state.total_base_params,
        )

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.0)
    rng = np.random.default_rng(seed)
    use_bf16 = device.startswith("cuda")

    peft_model.train()
    for _step in range(int(steps)):
        if n_seqs <= eff_batch:
            idx = np.arange(n_seqs)
        else:
            idx = rng.choice(n_seqs, size=eff_batch, replace=False)
        batch = torch.as_tensor(seqs[idx], dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = peft_model(input_ids=batch, labels=batch)
                loss = out.loss
        else:
            out = peft_model(input_ids=batch, labels=batch)
            loss = out.loss

        loss_val = float(loss.detach().float().item())
        loss_history.append(loss_val)

        objective = loss if mode == "sft" else -loss
        objective.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, float(grad_clip))
        optimizer.step()

    final_loss = _eval_batch_loss(peft_model, seqs, eff_batch, device)
    sha = _save_peft_adapter(
        peft_model, out_dir, full_layer=full_layer, fl_state=fl_state, save_dtype=save_dtype
    )
    return TrainResult(
        lora_ref=LoraRef(uid=uid, epoch=epoch, path=str(out_dir), sha256=sha),
        initial_loss=initial_loss,
        final_loss=final_loss,
        steps=int(steps),
        mode=mode,
        loss_history=loss_history,
        full_layer=full_layer,
        trainable_params=fl_state.covered_base_params,
        total_base_params=fl_state.total_base_params,
    )


def train_lora(
    base_dir: Optional[str | Path],
    tokens: str | Path | np.ndarray,
    out_dir: str | Path,
    *,
    rank: int = config.DEFAULT_LORA_RANK,
    alpha: int = config.DEFAULT_LORA_ALPHA,
    steps: int = 20,
    lr: float = 1e-3,
    batch_size: int = 4,
    seq_len: Optional[int] = None,
    device: str = "auto",
    mode: str = "sft",
    seed: int = 0,
    noise_std: float = 2.0,
    grad_clip: float = 1.0,
    uid: int = 0,
    epoch: int = 0,
    target_modules: Optional[Sequence[str]] = None,
    base_model: Optional[Any] = None,
    full_layer: bool = False,
    save_dtype: str = "float32",
) -> TrainResult:
    """Train a single adapter (legacy 7-module LoRA or full-layer v2) and save it to out_dir."""
    resolved_device = _resolve_device(device)
    seqs = _prepare_token_sequences(tokens, seq_len=seq_len)

    if base_model is None:
        if base_dir is None:
            raise ValueError("Either base_dir or base_model must be provided")
        model = _load_base_model(base_dir, resolved_device)
    else:
        model = base_model
        model.to(resolved_device)
        for p in model.parameters():
            p.requires_grad_(False)

    if target_modules is not None:
        targets = list(target_modules)
    elif full_layer:
        targets = list(config.FULL_LAYER_LORA_TARGET_MODULES)
    else:
        targets = list(config.LORA_TARGET_MODULES)

    peft_model, fl_state = _attach_lora(
        model, rank=rank, alpha=alpha, target_modules=targets, full_layer=full_layer
    )
    try:
        return _train_peft_in_place(
            peft_model,
            fl_state,
            seqs,
            out_dir=out_dir,
            uid=uid,
            epoch=epoch,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            device=resolved_device,
            mode=mode,
            seed=seed,
            noise_std=noise_std,
            grad_clip=grad_clip,
            full_layer=full_layer,
            save_dtype=save_dtype,
        )
    finally:
        if base_model is not None:
            if full_layer:
                _restore_delta_params_to_base(fl_state, restore_dtype=True)
            if hasattr(peft_model, "unload"):
                peft_model.unload()


def train_full_layer(
    base_dir: Optional[str | Path],
    tokens: str | Path | np.ndarray,
    out_dir: str | Path,
    **kwargs: Any,
) -> TrainResult:
    """Convenience wrapper for train_lora(..., full_layer=True) (100% parameter trainability)."""
    kwargs["full_layer"] = True
    return train_lora(base_dir=base_dir, tokens=tokens, out_dir=out_dir, **kwargs)


def train_mock_miners(
    base_dir: Optional[str | Path],
    epoch_data: EpochData,
    n_miners: int,
    out_dir: str | Path,
    poison: Optional[dict[int, str]] = None,
    *,
    rank: int = config.DEFAULT_LORA_RANK,
    alpha: int = config.DEFAULT_LORA_ALPHA,
    steps: int = 20,
    lr: float = 1e-3,
    batch_size: int = 4,
    device: str = "auto",
    seed: int = 0,
    noise_std: float = 2.0,
    grad_clip: float = 1.0,
    target_modules: Optional[Sequence[str]] = None,
    base_model: Optional[Any] = None,
    full_layer: bool = False,
    save_dtype: str = "float32",
) -> list[LoraRef]:
    """Train N mock miners on disjoint slices from epoch_data plus optional poison adapters."""
    poison_map = dict(poison or {})
    for uid, pmode in poison_map.items():
        if pmode not in ("ascent", "noise"):
            raise ValueError(f"Invalid poison mode {pmode!r} for uid {uid}; expected 'ascent' or 'noise'")

    resolved_device = _resolve_device(device)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if base_model is None:
        if base_dir is None:
            raise ValueError("Either base_dir or base_model must be provided")
        model = _load_base_model(base_dir, resolved_device)
    else:
        model = base_model
        model.to(resolved_device)
        for p in model.parameters():
            p.requires_grad_(False)

    if target_modules is not None:
        targets = list(target_modules)
    elif full_layer:
        targets = list(config.FULL_LAYER_LORA_TARGET_MODULES)
    else:
        targets = list(config.LORA_TARGET_MODULES)

    peft_model, fl_state = _attach_lora(
        model, rank=rank, alpha=alpha, target_modules=targets, full_layer=full_layer
    )
    refs: list[LoraRef] = []
    try:
        for uid in range(int(n_miners)):
            if uid not in epoch_data.miner_train:
                raise KeyError(f"epoch_data.miner_train missing uid {uid}")
            seqs = _prepare_token_sequences(epoch_data.miner_train[uid], seq_len=epoch_data.seq_len)
            mode = poison_map.get(uid, "sft")
            miner_out = out_root / f"miner_{uid:03d}"
            miner_seed = int(seed) + 10007 * int(epoch_data.epoch) + 131 * uid
            res = _train_peft_in_place(
                peft_model,
                fl_state,
                seqs,
                out_dir=miner_out,
                uid=uid,
                epoch=epoch_data.epoch,
                steps=steps,
                lr=lr,
                batch_size=batch_size,
                device=resolved_device,
                mode=mode,
                seed=miner_seed,
                noise_std=noise_std,
                grad_clip=grad_clip,
                full_layer=full_layer,
                save_dtype=save_dtype,
            )
            refs.append(res.lora_ref)
    finally:
        if base_model is not None:
            if full_layer:
                _restore_delta_params_to_base(fl_state, restore_dtype=True)
            if hasattr(peft_model, "unload"):
                peft_model.unload()

    return refs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Mechanism 1 LoRA / full-layer adapter.")
    p.add_argument("--base", required=True, help="Path to base HF checkpoint directory")
    p.add_argument("--tokens", required=True, help="Path to .npy token array (1D or 2D)")
    p.add_argument("--out", required=True, help="Output directory for adapter files")
    p.add_argument("--rank", type=int, default=config.DEFAULT_LORA_RANK)
    p.add_argument("--alpha", type=int, default=config.DEFAULT_LORA_ALPHA)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=4, dest="batch_size")
    p.add_argument("--seq-len", type=int, default=None, dest="seq_len")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--mode", default="sft", choices=list(VALID_MODES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-std", type=float, default=2.0, dest="noise_std")
    p.add_argument("--grad-clip", type=float, default=1.0, dest="grad_clip")
    p.add_argument("--uid", type=int, default=0)
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument(
        "--full-layer",
        action="store_true",
        default=False,
        help="Train 100%% of parameters (all 2D LoRA + 1D norm/AdaLN deltas, format v2)",
    )
    p.add_argument("--save-dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = train_lora(
        base_dir=args.base,
        tokens=args.tokens,
        out_dir=args.out,
        rank=args.rank,
        alpha=args.alpha,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=args.device,
        mode=args.mode,
        seed=args.seed,
        noise_std=args.noise_std,
        grad_clip=args.grad_clip,
        uid=args.uid,
        epoch=args.epoch,
        full_layer=args.full_layer,
        save_dtype=args.save_dtype,
    )
    print(
        json.dumps(
            {
                "uid": res.lora_ref.uid,
                "epoch": res.lora_ref.epoch,
                "path": res.lora_ref.path,
                "sha256": res.lora_ref.sha256,
                "mode": res.mode,
                "steps": res.steps,
                "full_layer": res.full_layer,
                "trainable_params": res.trainable_params,
                "total_base_params": res.total_base_params,
                "initial_loss": round(res.initial_loss, 6),
                "final_loss": round(res.final_loss, 6),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
