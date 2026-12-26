"""Two-stage poison-resistant Monte Carlo Shapley scoring for Mechanism 1.

Pass 1 (individual screen):
  - Reject adapters with non-finite weights or norm violations (effective delta
    Frobenius norm computed via O(r^2 (m+n)) trace identity without materializing B @ A).
  - Reject adapters with NaN/Inf loss or loss worse than (or equal to) base.

Pass 2 (Monte Carlo permutation prefixes over survivors):
  - Evaluate each permutation prefix as a coalition LoRA via the injected
    coalition_builder (lazy-importing Module B's builder or using a local
    exact-concatenation + QR/SVD fallback) and the contracts.Scorer.
  - Marginal contribution = loss(prefix) - loss(prefix + i) (positive = improvement).
  - Map Shapley values to strictly proportional positive weights via
    contracts.positive_shapley_weights.
"""

from __future__ import annotations

import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

from teutonic_m1 import config
from teutonic_m1.contracts import MinerScore, Scorer, positive_shapley_weights

CoalitionBuilder = Callable[[list[tuple[str, float]], str, int], str]


@dataclass
class ScreenConfig:
    """Thresholds for Pass 1 poison screening."""

    max_delta_frobenius_norm: float = 1e4
    max_module_frobenius_norm: float = 1e3
    max_weight_abs: float = 1e3
    min_improvement: float = 0.0
    check_adapter_weights: bool = True


def _load_adapter_config(adapter_dir: Union[str, Path]) -> dict:
    cfg_path = Path(adapter_dir) / config.ADAPTER_CONFIG_FILE
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {config.ADAPTER_CONFIG_FILE} in {adapter_dir}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _pair_lora_tensors(tensors: dict) -> dict[str, tuple[object, object]]:
    """Group LoRA tensors by module prefix into {prefix: (A, B)}."""
    a_map: dict[str, object] = {}
    b_map: dict[str, object] = {}
    for key, tensor in tensors.items():
        if key.endswith(".lora_A.weight"):
            a_map[key[: -len(".lora_A.weight")]] = tensor
        elif key.endswith(".lora_B.weight"):
            b_map[key[: -len(".lora_B.weight")]] = tensor
    if set(a_map.keys()) != set(b_map.keys()):
        raise ValueError("Mismatched lora_A and lora_B keys in adapter")
    return {prefix: (a_map[prefix], b_map[prefix]) for prefix in sorted(a_map.keys())}


def inspect_adapter_weights(
    adapter_dir: Union[str, Path],
    screen_cfg: ScreenConfig,
) -> Optional[str]:
    """Inspect a PEFT LoRA adapter for non-finite values and norm violations.

    Returns:
        None if the adapter passes weight checks, else a short rejection reason string.
    """
    import torch
    from safetensors.torch import load_file

    try:
        cfg = _load_adapter_config(adapter_dir)
    except Exception as exc:
        return f"invalid_adapter_config: {exc}"

    r = cfg.get("r")
    alpha = cfg.get("lora_alpha", r)
    if not isinstance(r, (int, float)) or r <= 0 or not isinstance(alpha, (int, float)):
        return "invalid_lora_rank_or_alpha"
    scale = float(alpha) / float(r)
    if not math.isfinite(scale):
        return "non_finite_scale"

    weights_path = Path(adapter_dir) / config.ADAPTER_WEIGHTS_FILE
    if not weights_path.is_file():
        return "missing_adapter_weights"

    try:
        tensors = load_file(str(weights_path), device="cpu")
        pairs = _pair_lora_tensors(tensors)
    except Exception as exc:
        return f"invalid_adapter_weights: {exc}"

    total_frob_sq = 0.0
    for prefix, (a_t, b_t) in pairs.items():
        a_f = a_t.to(dtype=torch.float32)
        b_f = b_t.to(dtype=torch.float32)

        if not torch.isfinite(a_f).all() or not torch.isfinite(b_f).all():
            return f"non_finite_weights:{prefix}"

        max_abs = max(
            float(a_f.abs().max().item()) if a_f.numel() else 0.0,
            float(b_f.abs().max().item()) if b_f.numel() else 0.0,
        )
        if max_abs > screen_cfg.max_weight_abs:
            return f"weight_abs_exceeded:{prefix}"

        # Exact ||(alpha/r) B @ A||_F^2 = scale^2 * tr((B^T B)(A A^T))
        btb = b_f.T @ b_f
        aat = a_f @ a_f.T
        frob_sq = max(0.0, (scale * scale) * float((btb * aat).sum().item()))
        if not math.isfinite(frob_sq):
            return f"non_finite_norm:{prefix}"

        mod_norm = math.sqrt(frob_sq)
        if mod_norm > screen_cfg.max_module_frobenius_norm:
            return f"module_norm_exceeded:{prefix}"
        total_frob_sq += frob_sq

    total_norm = math.sqrt(total_frob_sq)
    if not math.isfinite(total_norm) or total_norm > screen_cfg.max_delta_frobenius_norm:
        return "total_norm_exceeded"

    return None


def fallback_build_coalition(
    members: list[tuple[str, float]],
    out_dir: str,
    max_lora_rank: int = 256,
) -> str:
    """Standalone fallback coalition LoRA builder (exact rank concat + thin QR/SVD truncation).

    Matches Module B's ``build_coalition(members, out_dir, max_lora_rank) -> str`` contract.
    """
    import torch
    from safetensors.torch import load_file, save_file

    if not members:
        raise ValueError("Cannot build coalition from empty members list")

    loaded: list[tuple[dict, dict[str, tuple[torch.Tensor, torch.Tensor]], float]] = []
    all_prefixes: set[str] = set()
    target_modules: set[str] = set()

    for adapter_dir, coeff in members:
        cfg = _load_adapter_config(adapter_dir)
        r = float(cfg["r"])
        alpha = float(cfg.get("lora_alpha", r))
        scale = float(coeff) * (alpha / r)
        tensors = load_file(str(Path(adapter_dir) / config.ADAPTER_WEIGHTS_FILE), device="cpu")
        pairs = _pair_lora_tensors(tensors)
        loaded.append((cfg, pairs, scale))
        all_prefixes.update(pairs.keys())
        for tm in cfg.get("target_modules", []):
            target_modules.add(tm)

    out_tensors: dict[str, torch.Tensor] = {}
    out_rank = 0

    for prefix in sorted(all_prefixes):
        b_blocks: list[torch.Tensor] = []
        a_blocks: list[torch.Tensor] = []
        for _, pairs, scale in loaded:
            if prefix not in pairs:
                continue
            a_t, b_t = pairs[prefix]
            a_f = a_t.to(dtype=torch.float32)
            b_f = b_t.to(dtype=torch.float32) * scale
            b_blocks.append(b_f)
            a_blocks.append(a_f)

        b_cat = torch.cat(b_blocks, dim=1)  # [out, R]
        a_cat = torch.cat(a_blocks, dim=0)  # [R, in]
        cur_rank = a_cat.shape[0]

        if cur_rank > max_lora_rank:
            # Thin QR on B_cat and A_cat^T, SVD of small R x R core
            q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
            core = r_b @ r_a.T
            u, s, vh = torch.linalg.svd(core, full_matrices=False)
            k = min(max_lora_rank, s.shape[0])
            sqrt_s = torch.sqrt(torch.clamp(s[:k], min=0.0))
            b_out = (q_b @ u[:, :k]) * sqrt_s.unsqueeze(0)
            a_out = (sqrt_s.unsqueeze(1) * vh[:k, :]) @ q_a.T
        else:
            b_out = b_cat
            a_out = a_cat

        out_rank = max(out_rank, a_out.shape[0])
        out_tensors[f"{prefix}.lora_A.weight"] = a_out.contiguous()
        out_tensors[f"{prefix}.lora_B.weight"] = b_out.contiguous()

    # Pad any module whose rank is smaller than out_rank (can happen if adapters had disjoint modules)
    for prefix in sorted(all_prefixes):
        a_key = f"{prefix}.lora_A.weight"
        b_key = f"{prefix}.lora_B.weight"
        r_here = out_tensors[a_key].shape[0]
        if r_here < out_rank:
            pad = out_rank - r_here
            out_tensors[a_key] = torch.cat(
                [out_tensors[a_key], torch.zeros((pad, out_tensors[a_key].shape[1]), dtype=torch.float32)],
                dim=0,
            ).contiguous()
            out_tensors[b_key] = torch.cat(
                [out_tensors[b_key], torch.zeros((out_tensors[b_key].shape[0], pad), dtype=torch.float32)],
                dim=1,
            ).contiguous()

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out_cfg = {
        "peft_type": "LORA",
        "r": int(out_rank),
        "lora_alpha": int(out_rank),  # scale = alpha / r = 1.0
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(target_modules) if target_modules else list(config.LORA_TARGET_MODULES),
    }
    (dest / config.ADAPTER_CONFIG_FILE).write_text(
        json.dumps(out_cfg, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    save_file(out_tensors, str(dest / config.ADAPTER_WEIGHTS_FILE))
    return str(dest)


def _resolve_coalition_builder(coalition_builder: Optional[CoalitionBuilder]) -> CoalitionBuilder:
    if coalition_builder is not None:
        return coalition_builder
    try:
        from teutonic_m1.eval_server.coalition import build_coalition

        return build_coalition
    except ImportError:
        return fallback_build_coalition


def score_epoch(
    scorer: Scorer,
    base_loss_tokens: list[list[int]],
    submissions: dict[int, str],
    *,
    n_permutations: int = 32,
    max_lora_rank: int = 256,
    coalition_builder: Optional[CoalitionBuilder] = None,
    seed: int = 0,
    screen_cfg: Optional[ScreenConfig] = None,
    coalition_weighting: str = "sum",
    work_dir: Optional[Union[str, Path]] = None,
) -> list[MinerScore]:
    """Score miner LoRA submissions with two-stage poison-resistant Monte Carlo Shapley.

    Args:
        scorer: ``contracts.Scorer`` evaluating token-level cross-entropy.
        base_loss_tokens: Tokenized eval sequences for the current epoch.
        submissions: Mapping ``{uid: adapter_dir}``.
        n_permutations: Number of Monte Carlo permutations in Pass 2.
        max_lora_rank: Maximum coalition LoRA rank passed to ``coalition_builder``.
        coalition_builder: Callable ``(members, out_dir, max_lora_rank) -> str``.
            If None, lazily imports ``teutonic_m1.eval_server.coalition.build_coalition``
            and falls back to ``fallback_build_coalition``.
        seed: RNG seed for deterministic permutation sampling.
        screen_cfg: Pass 1 screening configuration.
        coalition_weighting: ``"sum"`` (coefficient 1.0 per member) or ``"mean"`` (1/|S|).
        work_dir: Optional directory for temporary coalition adapters.

    Returns:
        List of ``MinerScore`` sorted by descending reward_weight, descending shapley, ascending uid.
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    if coalition_weighting not in ("sum", "mean"):
        raise ValueError(f"coalition_weighting must be 'sum' or 'mean', got {coalition_weighting!r}")

    cfg = screen_cfg if screen_cfg is not None else ScreenConfig()

    base_result = scorer.loss(base_loss_tokens, lora_path=None)
    base_loss = float(base_result.mean_nll)
    if not math.isfinite(base_loss):
        raise ValueError(f"Base model loss is not finite: {base_loss}")

    # Pass 1: individual screen
    scores_by_uid: dict[int, MinerScore] = {}
    survivors: list[int] = []

    for uid in sorted(submissions.keys()):
        adapter_dir = submissions[uid]

        if cfg.check_adapter_weights:
            weight_err = inspect_adapter_weights(adapter_dir, cfg)
            if weight_err is not None:
                scores_by_uid[uid] = MinerScore(
                    uid=uid,
                    individual_loss=float("nan"),
                    passed_screen=False,
                    reject_reason=weight_err,
                    shapley=None,
                    reward_weight=0.0,
                )
                continue

        res = scorer.loss(base_loss_tokens, lora_path=adapter_dir)
        ind_loss = float(res.mean_nll)

        if not math.isfinite(ind_loss):
            scores_by_uid[uid] = MinerScore(
                uid=uid,
                individual_loss=ind_loss,
                passed_screen=False,
                reject_reason="non_finite_loss",
                shapley=None,
                reward_weight=0.0,
            )
            continue

        if ind_loss >= base_loss - cfg.min_improvement:
            scores_by_uid[uid] = MinerScore(
                uid=uid,
                individual_loss=ind_loss,
                passed_screen=False,
                reject_reason="worse_than_base",
                shapley=None,
                reward_weight=0.0,
            )
            continue

        scores_by_uid[uid] = MinerScore(
            uid=uid,
            individual_loss=ind_loss,
            passed_screen=True,
            reject_reason=None,
            shapley=0.0,
            reward_weight=0.0,
        )
        survivors.append(uid)

    # Pass 2: Monte Carlo permutation prefixes over survivors
    if len(survivors) == 1:
        u = survivors[0]
        phi = base_loss - scores_by_uid[u].individual_loss
        phis = {u: phi}
        weights = positive_shapley_weights(phis)
        scores_by_uid[u].shapley = phi
        scores_by_uid[u].reward_weight = weights[u]
    elif len(survivors) >= 2:
        builder = _resolve_coalition_builder(coalition_builder)
        subset_cache: dict[frozenset[int], float] = {frozenset(): base_loss}
        for u in survivors:
            subset_cache[frozenset([u])] = scores_by_uid[u].individual_loss

        rng = random.Random(seed)
        phi_accum: dict[int, float] = {u: 0.0 for u in survivors}

        def _run_permutations(tmp_root: Path) -> None:
            coalition_idx = 0

            def eval_subset(subset: frozenset[int]) -> float:
                nonlocal coalition_idx
                if subset in subset_cache:
                    return subset_cache[subset]
                ordered_uids = sorted(subset)
                coeff = 1.0 if coalition_weighting == "sum" else 1.0 / len(ordered_uids)
                members = [(submissions[u], coeff) for u in ordered_uids]
                coalition_idx += 1
                c_dir = tmp_root / f"coalition_{coalition_idx}"
                built_path = builder(members, str(c_dir), max_lora_rank)
                loss_val = float(scorer.loss(base_loss_tokens, lora_path=built_path).mean_nll)
                subset_cache[subset] = loss_val
                return loss_val

            for _ in range(n_permutations):
                perm = list(survivors)
                rng.shuffle(perm)
                prev_loss = base_loss
                prefix: list[int] = []
                for u in perm:
                    prefix.append(u)
                    cur_loss = eval_subset(frozenset(prefix))
                    if math.isfinite(prev_loss) and math.isfinite(cur_loss):
                        marginal = prev_loss - cur_loss
                    else:
                        marginal = 0.0
                    phi_accum[u] += marginal
                    prev_loss = cur_loss

        if work_dir is not None:
            tmp_path = Path(work_dir)
            tmp_path.mkdir(parents=True, exist_ok=True)
            _run_permutations(tmp_path)
        else:
            with tempfile.TemporaryDirectory(prefix="teutonic_shapley_") as tmp_str:
                _run_permutations(Path(tmp_str))

        phis = {u: phi_accum[u] / n_permutations for u in survivors}
        weights = positive_shapley_weights(phis)
        for u in survivors:
            scores_by_uid[u].shapley = phis[u]
            scores_by_uid[u].reward_weight = weights[u]

    result = list(scores_by_uid.values())
    result.sort(
        key=lambda m: (
            -m.reward_weight,
            -(m.shapley if m.shapley is not None else float("-inf")),
            m.uid,
        )
    )
    return result
