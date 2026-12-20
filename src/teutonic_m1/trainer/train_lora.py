"""Fast bf16/fp32 PyTorch LoRA trainer and mock miner driver (SPEC.md section 7).

Trains PEFT/vLLM-compatible LoRA adapters (`adapter_config.json` +
`adapter_model.safetensors`) on q/k/v/o/gate/up/down projections, supporting
normal SFT training as well as adversarial poison modes (`ascent` and `noise`).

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

if TYPE_CHECKING:
    from teutonic_m1.data.teutonic_dataset import EpochData


VALID_MODES = ("sft", "ascent", "noise")


@dataclass
class TrainResult:
    """Result returned by `train_lora`."""

    lora_ref: LoraRef
    initial_loss: float
    final_loss: float
    steps: int
    mode: str
    loss_history: list[float] = field(default_factory=list)


def adapter_weights_sha256(adapter_dir: str | Path) -> str:
    """Return sha256 hex digest of `adapter_model.safetensors` bytes (SPEC.md section 3)."""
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
    """Return the subset of requested target module leaf names present in `model`."""
    leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    present = [m for m in requested if m in leaf_names]
    if not present:
        raise ValueError(
            f"None of target_modules {list(requested)} found in model; "
            f"available leaf names include {sorted(list(leaf_names))[:20]}"
        )
    return sorted(present)


def _attach_lora(
    base_model: Any,
    *,
    rank: int,
    alpha: int,
    target_modules: Sequence[str],
) -> Any:
    import torch
    from peft import LoraConfig, get_peft_model

    matched = _find_matching_target_modules(base_model, target_modules)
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
    for name, param in peft_model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(dtype=torch.float32)
    return peft_model


def _reset_lora_weights(
    peft_model: Any,
    *,
    seed: int,
    mode: str,
    noise_std: float = 0.5,
) -> None:
    """Deterministically re-initialize LoRA A/B weights in-place."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if not param.requires_grad:
                continue
            if mode == "noise":
                param.copy_(torch.randn_like(param) * float(noise_std))
            elif "lora_A" in name:
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
            elif "lora_B" in name:
                nn.init.zeros_(param)


def _save_peft_adapter(peft_model: Any, out_dir: str | Path) -> str:
    """Save PEFT-format adapter_config.json + adapter_model.safetensors and return sha256."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_path), safe_serialization=True)

    # Canonicalize adapter_config.json for deterministic output across runs.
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
) -> TrainResult:
    import torch

    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")

    _reset_lora_weights(peft_model, seed=seed, mode=mode, noise_std=noise_std)

    n_seqs = seqs.shape[0]
    eff_batch = max(1, min(int(batch_size), n_seqs))
    initial_loss = _eval_batch_loss(peft_model, seqs, eff_batch, device)
    loss_history: list[float] = []

    if mode == "noise" or steps <= 0:
        final_loss = initial_loss
        sha = _save_peft_adapter(peft_model, out_dir)
        return TrainResult(
            lora_ref=LoraRef(uid=uid, epoch=epoch, path=str(out_dir), sha256=sha),
            initial_loss=initial_loss,
            final_loss=final_loss,
            steps=0,
            mode=mode,
            loss_history=loss_history,
        )

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=float(lr), weight_decay=0.0)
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
            torch.nn.utils.clip_grad_norm_(lora_params, float(grad_clip))
        optimizer.step()

    final_loss = _eval_batch_loss(peft_model, seqs, eff_batch, device)
    sha = _save_peft_adapter(peft_model, out_dir)
    return TrainResult(
        lora_ref=LoraRef(uid=uid, epoch=epoch, path=str(out_dir), sha256=sha),
        initial_loss=initial_loss,
        final_loss=final_loss,
        steps=int(steps),
        mode=mode,
        loss_history=loss_history,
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
) -> TrainResult:
    """Train a single PEFT LoRA adapter and save it to `out_dir`."""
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

    targets = list(target_modules) if target_modules is not None else list(config.LORA_TARGET_MODULES)
    peft_model = _attach_lora(model, rank=rank, alpha=alpha, target_modules=targets)
    try:
        return _train_peft_in_place(
            peft_model,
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
        )
    finally:
        # Unload PEFT wrapper if caller passed a reusable base_model
        if base_model is not None and hasattr(peft_model, "unload"):
            peft_model.unload()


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
) -> list[LoraRef]:
    """Train N mock miners on disjoint slices from `epoch_data` plus optional poison LoRAs.

    Loads the base model once and reuses it across all miners by resetting LoRA
    weights between miners, avoiding repeated checkpoint loads.
    """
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

    targets = list(target_modules) if target_modules is not None else list(config.LORA_TARGET_MODULES)
    peft_model = _attach_lora(model, rank=rank, alpha=alpha, target_modules=targets)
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
            )
            refs.append(res.lora_ref)
    finally:
        if base_model is not None and hasattr(peft_model, "unload"):
            peft_model.unload()

    return refs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a PEFT/vLLM-compatible LoRA adapter.")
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
                "initial_loss": round(res.initial_loss, 6),
                "final_loss": round(res.final_loss, 6),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
