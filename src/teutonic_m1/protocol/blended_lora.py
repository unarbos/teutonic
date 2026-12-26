"""Thin-QR SVD LoRA blender for 2-step private epoch publishing (Delta_prov + Delta_corr).

Given a weighted list of full-layer adapters [(path_i, w_i), ...] where w_i may be
positive or negative (e.g. w = -1.0 to subtract Delta_prov when forming Delta_corr =
Delta_opt - Delta_prov), blends all 2D LoRA modules per layer WITHOUT ever forming
the dense [d_out, d_in] matrix:

  B = [w_1 * s_1 * B_1, ..., w_K * s_K * B_K]   (shape [d_out, m], m = sum r_i)
  A = [A_1; ...; A_K]                           (shape [m, d_in])
  Q_B, R_B = qr(B, mode='reduced')
  Q_A, R_A = qr(A.T, mode='reduced')
  U, S, Vh = svd(R_B @ R_A.T, full_matrices=False)   # tiny m x m SVD
  B_out = Q_B @ (U[:, :R] * sqrt(S[:R]))
  A_out = (Vh[:R, :] * sqrt(S[:R])) @ Q_A.T

Because SVD rotates the subspaces into orthogonal singular vectors, individual miners'
adapters cannot be unmixed from the published blended LoRA. Storing r = R and
lora_alpha = float(R) gives scale = lora_alpha / r == 1.0, so standard merge_loras,
vLLM weight-swap, PEFT, and miner deterministic replay apply B_out @ A_out directly.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from teutonic_m1 import config
from teutonic_m1.protocol.adapter import (
    _load_adapter_config,
    parse_delta_tensor_key,
    parse_lora_tensor_key,
    strip_peft_prefix,
)

DEFAULT_BLENDED_LORA_RANK = config.DEFAULT_BLENDED_LORA_RANK
DEFAULT_ZERO_TOL = 1e-6


@dataclass(frozen=True)
class BlendedLoraResult:
    empty: bool
    dir: Optional[Path]
    path: Optional[Path]
    sha256: Optional[str]
    size_bytes: int
    rank: int
    num_lora_pairs: int
    num_deltas: int
    elapsed_s: float


def _resolve_weights_and_dir(adapter_path: Union[str, Path]) -> tuple[Path, Path]:
    p = Path(adapter_path)
    if p.is_file():
        return p.parent, p
    if p.is_dir():
        w = p / config.ADAPTER_WEIGHTS_FILE
        if w.is_file():
            return p, w
        st = sorted(p.glob('*.safetensors'))
        if len(st) == 1:
            return p, st[0]
    raise FileNotFoundError(f'Adapter safetensors not found at {adapter_path}')


def _resolve_device(device: str) -> str:
    import torch

    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def blend_loras(
    weighted_adapters: Sequence[tuple[Union[str, Path], float]],
    out_dir: Union[str, Path],
    *,
    target_rank: int = DEFAULT_BLENDED_LORA_RANK,
    device: str = 'auto',
    zero_tol: float = DEFAULT_ZERO_TOL,
    output_filename: str = config.ADAPTER_WEIGHTS_FILE,
    metadata_extra: Optional[dict[str, str]] = None,
) -> BlendedLoraResult:
    """Blend weighted LoRA adapters into a single thin-QR SVD LoRA safetensors file.

    Processes layer-by-layer (streaming from safetensors handles) so host RAM stays low.
    Supports positive and negative weights (e.g. -1.0 to form Delta_corr = Delta_opt - Delta_prov).
    Returns BlendedLoraResult(empty=True, ...) when the net residual is effectively zero.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    rank_cap = int(target_rank)
    if rank_cap <= 0:
        raise ValueError(f'target_rank must be > 0, got {target_rank}')

    active_inputs: list[tuple[Path, Path, float, float, str]] = []
    for raw_path, raw_w in weighted_adapters:
        w = float(raw_w)
        if w == 0.0:
            continue
        root, weights_path = _resolve_weights_and_dir(raw_path)
        cfg = _load_adapter_config(root, weights_path)
        r = float(cfg['r'])
        alpha = float(cfg.get('lora_alpha', r))
        scale = alpha / r
        sha = _sha256_file(weights_path)
        active_inputs.append((root, weights_path, w, scale, sha))

    # Canonical sort order for deterministic floating-point summation
    active_inputs.sort(key=lambda x: (x[4], str(x[1].resolve()), x[2]))

    if not active_inputs:
        return BlendedLoraResult(
            empty=True,
            dir=None,
            path=None,
            sha256=None,
            size_bytes=0,
            rank=0,
            num_lora_pairs=0,
            num_deltas=0,
            elapsed_s=time.monotonic() - t0,
        )

    blend_device = torch.device(_resolve_device(device))

    # Index keys across all adapters without loading all tensors into RAM at once.
    # lora_index[stripped_prefix] -> list of (adapter_idx, a_key, b_key, is_emb)
    # delta_index[param_name] -> list of (adapter_idx, raw_key)
    lora_index: dict[str, list[tuple[int, str, str, bool]]] = {}
    lora_is_emb: dict[str, bool] = {}
    delta_index: dict[str, list[tuple[int, str]]] = {}

    handles: list[Any] = []
    try:
        for idx, (_root, weights_path, _w, _scale, _sha) in enumerate(active_inputs):
            h = safe_open(str(weights_path), framework='pt', device='cpu')
            handles.append(h)
            tmp_pairs: dict[str, dict[str, str]] = {}
            tmp_emb: dict[str, bool] = {}
            for key in h.keys():
                d_param = parse_delta_tensor_key(key)
                if d_param is not None:
                    delta_index.setdefault(d_param, []).append((idx, key))
                    continue
                parsed = parse_lora_tensor_key(key)
                if parsed is not None:
                    mod_prefix, side, is_emb = parsed
                    norm_prefix = strip_peft_prefix(mod_prefix)
                    tmp_pairs.setdefault(norm_prefix, {})[side] = key
                    tmp_emb[norm_prefix] = tmp_emb.get(norm_prefix, False) or is_emb
                    continue
                raise ValueError(f'Unrecognized tensor key in {weights_path}: {key!r}')

            for norm_prefix in sorted(tmp_pairs.keys()):
                pair = tmp_pairs[norm_prefix]
                if 'A' not in pair or 'B' not in pair:
                    raise ValueError(f'Incomplete LoRA pair for {norm_prefix!r} in {weights_path}')
                is_emb = bool(tmp_emb[norm_prefix])
                lora_index.setdefault(norm_prefix, []).append((idx, pair['A'], pair['B'], is_emb))
                lora_is_emb[norm_prefix] = lora_is_emb.get(norm_prefix, False) or is_emb

        # First pass: thin-QR SVD per 2D LoRA module, storing compact bf16 factors on CPU
        # (each layer factor is tiny compared to full checkpoint).
        raw_lora_out: dict[str, tuple[Any, Any, bool]] = {}
        max_eff_rank = 0

        with torch.no_grad():
            for norm_prefix in sorted(lora_index.keys()):
                entries = lora_index[norm_prefix]
                is_emb = lora_is_emb[norm_prefix]
                b_parts: list[Any] = []
                a_parts: list[Any] = []
                # PEFT embedding-style pairs store lora_embedding_A [r, V] and
                # lora_embedding_B [H, r]. Canonical linear layout is
                # lora_A [r, H] = emb_B.T and lora_B [V, r] = emb_A.T.
                # If every contributing adapter uses embedding style, keep that
                # layout and the embedding output keys. If styles are mixed,
                # convert embedding-style tensors to the canonical layout so the
                # stacks can be concatenated, and write canonical linear keys.
                loaded: list[tuple[Any, Any, bool, float]] = []
                for idx, a_key, b_key, entry_emb in entries:
                    w = active_inputs[idx][2]
                    scale = active_inputs[idx][3]
                    eff_scale = float(w * scale)
                    if eff_scale == 0.0:
                        continue
                    a_t = handles[idx].get_tensor(a_key).to(device=blend_device, dtype=torch.float32)
                    b_t = handles[idx].get_tensor(b_key).to(device=blend_device, dtype=torch.float32)
                    loaded.append((a_t, b_t, bool(entry_emb), eff_scale))
                all_emb = bool(loaded) and all(item[2] for item in loaded)
                mixed_emb = any(item[2] for item in loaded) and not all_emb
                if mixed_emb:
                    is_emb = False
                for a_t, b_t, entry_emb, eff_scale in loaded:
                    if mixed_emb and entry_emb:
                        canon_a = b_t.transpose(0, 1).contiguous()
                        canon_b = a_t.transpose(0, 1).contiguous()
                        a_t, b_t = canon_a, canon_b
                    b_parts.append(b_t * eff_scale)
                    a_parts.append(a_t)
                if not b_parts:
                    continue

                B_stack = torch.cat(b_parts, dim=1)  # [d_out, m]
                A_stack = torch.cat(a_parts, dim=0)  # [m, d_in]
                del b_parts, a_parts

                Q_B, R_B = torch.linalg.qr(B_stack, mode='reduced')
                Q_A, R_A = torch.linalg.qr(A_stack.transpose(0, 1), mode='reduced')
                del B_stack, A_stack

                M = torch.matmul(R_B, R_A.transpose(0, 1))
                U, S, Vh = torch.linalg.svd(M, full_matrices=False)
                if S.numel() == 0:
                    continue
                s0 = float(S[0].item())
                if s0 <= float(zero_tol):
                    continue

                # Keep singular values above relative threshold, capped at rank_cap
                keep_mask = S > (float(zero_tol) * s0)
                r_nz = int(keep_mask.sum().item())
                r_use = min(rank_cap, int(S.numel()), max(1, r_nz))
                sqrt_S = torch.sqrt(S[:r_use].clamp_min(0.0))
                B_out = torch.matmul(Q_B, U[:, :r_use] * sqrt_S.unsqueeze(0)).to(device='cpu', dtype=torch.bfloat16).contiguous()
                A_out = torch.matmul(Vh[:r_use, :] * sqrt_S.unsqueeze(1), Q_A.transpose(0, 1)).to(device='cpu', dtype=torch.bfloat16).contiguous()
                raw_lora_out[norm_prefix] = (A_out, B_out, is_emb)
                if r_use > max_eff_rank:
                    max_eff_rank = r_use

            # Second pass: weighted sum of 1D / additive delta tensors
            out_tensors: dict[str, Any] = {}
            num_deltas = 0
            for param_name in sorted(delta_index.keys()):
                acc = None
                for idx, raw_key in delta_index[param_name]:
                    w = active_inputs[idx][2]
                    t = handles[idx].get_tensor(raw_key).to(device=blend_device, dtype=torch.float32)
                    contrib = t * float(w)
                    acc = contrib if acc is None else (acc + contrib)
                if acc is None:
                    continue
                norm_val = float(torch.linalg.vector_norm(acc).item())
                if norm_val <= float(zero_tol):
                    continue
                out_tensors[f'{config.DELTA_KEY_PREFIX}{param_name}'] = (
                    acc.to(device='cpu', dtype=torch.bfloat16).contiguous()
                )
                num_deltas += 1

        # Pad any lower-rank 2D LoRA layers to uniform out_rank = max_eff_rank so
        # validate_adapter, PEFT, and vLLM weight-swap see a single consistent rank r.
        out_rank = max_eff_rank
        for norm_prefix in sorted(raw_lora_out.keys()):
            A_out, B_out, is_emb = raw_lora_out[norm_prefix]
            cur_r = int(A_out.shape[0])
            if cur_r < out_rank:
                pad = out_rank - cur_r
                A_out = torch.cat([A_out, torch.zeros((pad, A_out.shape[1]), dtype=A_out.dtype)], dim=0).contiguous()
                B_out = torch.cat([B_out, torch.zeros((B_out.shape[0], pad), dtype=B_out.dtype)], dim=1).contiguous()
            if is_emb:
                out_tensors[f'{norm_prefix}.lora_embedding_A'] = A_out
                out_tensors[f'{norm_prefix}.lora_embedding_B'] = B_out
            else:
                out_tensors[f'{norm_prefix}.lora_A.weight'] = A_out
                out_tensors[f'{norm_prefix}.lora_B.weight'] = B_out
    finally:
        for h in handles:
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass

    if not out_tensors:
        return BlendedLoraResult(
            empty=True,
            dir=None,
            path=None,
            sha256=None,
            size_bytes=0,
            rank=0,
            num_lora_pairs=0,
            num_deltas=0,
            elapsed_s=time.monotonic() - t0,
        )

    meta_rank = max(1, out_rank)
    meta: dict[str, str] = {
        'r': str(meta_rank),
        'lora_alpha': str(float(meta_rank)),
        'format_version': '2',
        'adapter_type': str(config.ADAPTER_TYPE_FULL_LAYER),
        'blended_lora': 'true',
    }
    if metadata_extra:
        for k, v in metadata_extra.items():
            meta[str(k)] = str(v)

    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / output_filename
    save_file(out_tensors, str(dst_path), metadata=meta)
    sha = _sha256_file(dst_path)
    size_bytes = int(dst_path.stat().st_size)
    return BlendedLoraResult(
        empty=False,
        dir=dst_dir,
        path=dst_path,
        sha256=sha,
        size_bytes=size_bytes,
        rank=out_rank,
        num_lora_pairs=len(raw_lora_out),
        num_deltas=num_deltas,
        elapsed_s=time.monotonic() - t0,
    )
