"""Shadow-mode House Momentum for SN3 Mechanism 1.

Maintains a compact rank-R EMA "house momentum" LoRA M_t built ONLY from previously
merged epoch updates:

    M_{t+1} = beta * M_t + (1 - beta) * Delta_merged,t   (first M = Delta_merged of the first merged epoch)

and runs a SHADOW-ONLY evaluation of a house momentum candidate alpha_0 * M_t next to the
live Direct Optimal-Weight Merge result, in the spirit of Synth paying only for
out-competing the house model:

1. house-first line search:  L(W_t + a0 * M_t)                    over an a0 grid
2. joint shadow check:       L(W_t + a0 * M_t + Delta_live_opt)   over the same grid
3. beat-the-house LOO:       g_i^house = L(W_t + a0*M_t + sum_{j!=i} a_j dW_j) - L_joint

Nothing here changes live merge weights, the live checkpoint W_{t+1}, or set_weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

DEFAULT_HOUSE_MOMENTUM_BETA = 0.5
DEFAULT_HOUSE_MOMENTUM_RANK = 256
HOUSE_ALPHA_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
MOMENTUM_DIRNAME = "momentum"
MOMENTUM_WEIGHTS_FILE = "momentum_lora.safetensors"
MOMENTUM_STATE_FILE = "momentum_state.json"
SHADOW_RESULT_PREFIX = "shadow_house_momentum_epoch_"
_TIE_TOL = 1e-12


def momentum_dir(work_dir: Union[str, Path]) -> Path:
    return Path(work_dir) / MOMENTUM_DIRNAME


def momentum_weights_path(work_dir: Union[str, Path]) -> Path:
    return momentum_dir(work_dir) / MOMENTUM_WEIGHTS_FILE


def momentum_state_path(work_dir: Union[str, Path]) -> Path:
    return momentum_dir(work_dir) / MOMENTUM_STATE_FILE


def shadow_result_path(work_dir: Union[str, Path], epoch: int) -> Path:
    return momentum_dir(work_dir) / f"{SHADOW_RESULT_PREFIX}{int(epoch):04d}.json"


def shadow_house_momentum_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Env override TEUTONIC_SHADOW_HOUSE_MOMENTUM=0/false/off/no disables the shadow pass."""
    env = os.environ if env is None else env
    raw = str(env.get("TEUTONIC_SHADOW_HOUSE_MOMENTUM", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no")


def _sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_momentum_state(work_dir: Union[str, Path]) -> Optional[dict[str, Any]]:
    p = momentum_state_path(work_dir)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def load_momentum_for_epoch(work_dir: Union[str, Path], epoch: int) -> Optional[dict[str, Any]]:
    """Momentum usable as M_t for ``epoch`` (built only from epochs < epoch), else None."""
    wp = momentum_weights_path(work_dir)
    if not wp.is_file():
        return None
    st = load_momentum_state(work_dir) or {}
    last = st.get("last_epoch")
    if last is not None and int(last) >= int(epoch):
        return None
    sha = st.get("sha256")
    if sha and _sha256_file(wp) != sha:
        return None
    out = dict(st)
    # Directory holding adapter_model.safetensors (== momentum_lora.safetensors) for eval loaders.
    mirror = wp.parent / "adapter_model.safetensors"
    out["path"] = str(wp.parent) if mirror.is_file() else str(wp)
    out["weights_path"] = str(wp)
    return out


def merged_epoch_components(
    *,
    blended_adapters: Optional[Sequence[tuple[Any, float]]] = None,
    weighted_winners: Optional[Sequence[tuple[Any, float]]] = None,
) -> list[tuple[str, float]]:
    """Delta_merged,t as a weighted adapter list: blended LoRAs if computed, else weighted miners."""
    src = list(blended_adapters or []) or list(weighted_winners or [])
    return [(str(p), float(w)) for p, w in src if float(w) != 0.0 and p is not None]


def update_house_momentum(
    work_dir: Union[str, Path],
    *,
    epoch: int,
    merged_components: Sequence[tuple[Any, float]],
    beta: float = DEFAULT_HOUSE_MOMENTUM_BETA,
    rank: int = DEFAULT_HOUSE_MOMENTUM_RANK,
    device: str = "cpu",
    applied: bool = True,
) -> dict[str, Any]:
    """Advance M after epoch finished: M <- beta*M + (1-beta)*Delta_merged,epoch (first: M <- Delta).

    Merge not applied -> carry M forward unchanged. Idempotent per epoch (last_epoch >= epoch).
    Uses the streaming thin-QR SVD blender (blended_lora.blend_loras); no checkpoint diff.
    """
    from teutonic_m1.protocol.blended_lora import blend_loras

    t0 = time.monotonic()
    beta = float(beta)
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"house momentum beta must be in [0, 1), got {beta}")
    epoch = int(epoch)
    mdir = momentum_dir(work_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    wpath = momentum_weights_path(work_dir)
    prev = load_momentum_state(work_dir)
    has_prev = wpath.is_file() and prev is not None and prev.get("last_epoch") is not None

    if has_prev and int(prev["last_epoch"]) >= epoch:
        return {"status": "already_updated", "last_epoch": int(prev["last_epoch"]), "epoch": epoch}

    comps = [(str(p), float(w)) for p, w in (merged_components or []) if float(w) != 0.0]
    if not applied or not comps:
        if not has_prev:
            return {"status": "no_momentum_yet", "epoch": epoch, "reason": "merge_not_applied"}
        st = dict(prev)
        carried = list(st.get("carried_forward_epochs") or [])
        if epoch not in carried:
            carried.append(epoch)
        st["carried_forward_epochs"] = sorted(int(e) for e in carried)
        st["last_epoch"] = epoch
        _atomic_write_json(momentum_state_path(work_dir), st)
        return {"status": "carried_forward", "epoch": epoch, "last_epoch": epoch}

    if has_prev:
        inputs = [(str(wpath), beta)] + [(p, (1.0 - beta) * w) for p, w in comps]
        sources = list(prev.get("source_epochs") or []) + [epoch]
    else:
        inputs = list(comps)
        sources = [epoch]

    tmp_dir = mdir / f".tmp_epoch_{epoch:04d}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    res = blend_loras(
        inputs,
        tmp_dir,
        target_rank=int(rank),
        device=device,
        output_filename=MOMENTUM_WEIGHTS_FILE,
        metadata_extra={"role": "house_momentum", "last_epoch": str(epoch), "beta": str(beta)},
    )
    if res.empty or res.path is None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if has_prev:
            st = dict(prev)
            st["last_epoch"] = epoch
            _atomic_write_json(momentum_state_path(work_dir), st)
            return {"status": "carried_forward", "epoch": epoch, "reason": "empty_blend"}
        return {"status": "empty", "epoch": epoch}
    os.replace(res.path, wpath)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    # Mirror as adapter_model.safetensors so directory-based loaders (merge / vLLM weight swap)
    # can also consume the momentum dir directly.
    try:
        mirror = mdir / "adapter_model.safetensors"
        if mirror.exists():
            mirror.unlink()
        try:
            os.link(wpath, mirror)
        except OSError:
            shutil.copyfile(wpath, mirror)
    except Exception:  # noqa: BLE001
        pass
    sha = _sha256_file(wpath)
    st = {
        "schema_version": 1,
        "last_epoch": epoch,
        "beta": beta,
        "rank": int(res.rank),
        "target_rank": int(rank),
        "source_epochs": sorted(int(e) for e in sources),
        "carried_forward_epochs": list((prev or {}).get("carried_forward_epochs") or []) if has_prev else [],
        "sha256": sha,
        "size_bytes": int(wpath.stat().st_size),
        "num_lora_pairs": int(res.num_lora_pairs),
        "num_deltas": int(res.num_deltas),
        "initialized_from_epoch": int((prev or {}).get("initialized_from_epoch", epoch)) if has_prev else epoch,
        "updated_at_unix": time.time(),
    }
    if prev and prev.get("seeded"):
        st["seeded"] = prev["seeded"]
    _atomic_write_json(momentum_state_path(work_dir), st)
    return {
        "status": "initialized" if not has_prev else "updated",
        "epoch": epoch,
        "last_epoch": epoch,
        "beta": beta,
        "rank": int(res.rank),
        "sha256": sha,
        "source_epochs": st["source_epochs"],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _mean(res: Any, n: int) -> tuple[float, list[float]]:
    per_seq = getattr(res, "per_seq_nll", None)
    if per_seq:
        vals = [float(x) for x in per_seq]
        return sum(vals) / len(vals), vals
    m = float(res.mean_nll)
    return m, [m] * int(n)


def house_burn_share(g0: Optional[float], miner_gains_with_house: Mapping[Any, float]) -> Optional[float]:
    """Synth-style house share g_0 / (g_0 + sum_i g_i_with_house); None if no positive gain."""
    if g0 is None:
        return None
    g0 = max(0.0, float(g0))
    tot = g0 + sum(max(0.0, float(v)) for v in miner_gains_with_house.values())
    if tot <= 0.0:
        return None
    return g0 / tot


def _best(curve: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    best = None
    for r in curve:
        v = r.get("eval_loss")
        if v is None or not math.isfinite(v):
            continue
        if best is None or v < best["eval_loss"] - _TIE_TOL:
            best = r
    return best


def _skip(reason: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"schema_version": 1, "mode": "shadow_house_momentum", "status": "skipped",
                           "skipped_reason": reason, "live_unchanged": True}
    out.update(extra)
    return out


def run_shadow_house_momentum(
    pool: Any,
    eval_seqs: Optional[list[list[int]]],
    *,
    epoch: int,
    momentum: Optional[dict[str, Any]],
    live_weighted: Sequence[tuple[Any, int, float]],
    live_merge_inputs: Optional[Sequence[tuple[Any, float]]] = None,
    base_loss: Optional[float],
    live_optimal_loss: Optional[float],
    live_marginal_gains: Optional[Mapping[int, float]] = None,
    grid: Sequence[float] = HOUSE_ALPHA_GRID,
) -> dict[str, Any]:
    """Shadow house-momentum evaluation on the round-0 docs. Never raises.

    live_weighted: [(adapter_path, uid, alpha_i*)] of the live optimal merge.
    live_merge_inputs: exact inputs the live merge applies (blended LoRAs when used).
    """
    t_all = time.monotonic()
    try:
        if momentum is None:
            return _skip("no_momentum_lora", epoch=int(epoch))
        if not eval_seqs:
            return _skip("no_eval_seqs", epoch=int(epoch))
        try:
            n_workers = len(pool) if pool is not None else 0
        except Exception:  # noqa: BLE001
            n_workers = 0
        if n_workers <= 0:
            return _skip("no_eval_workers", epoch=int(epoch))
        if base_loss is None or live_optimal_loss is None:
            return _skip("missing_live_losses", epoch=int(epoch))
        base_loss = float(base_loss)
        live_optimal_loss = float(live_optimal_loss)
        m_path = str(momentum["path"])
        live_list = [(str(p), int(u), float(a)) for p, u, a in live_weighted if float(a) > 0.0]
        opt_inputs = (
            [(str(p), float(w)) for p, w in live_merge_inputs if float(w) != 0.0]
            if live_merge_inputs
            else [(p, a) for p, _u, a in live_list]
        )
        reset_warnings: list[str] = []
        errors: list[str] = []

        def _eval(adapters: Sequence[tuple[str, float]]) -> tuple[Optional[float], list[float], Optional[str]]:
            try:
                if hasattr(pool, "acquire"):
                    with pool.acquire() as client:
                        try:
                            res = client.loss_coalition(eval_seqs, list(adapters))
                        finally:
                            try:
                                client.reset_to_base()
                            except Exception as exc:  # noqa: BLE001
                                reset_warnings.append(f"reset_to_base failed: {type(exc).__name__}: {exc}")
                else:
                    res = pool.loss_coalition(eval_seqs, list(adapters))
                loss, per_seq = _mean(res, len(eval_seqs))
                if not math.isfinite(loss):
                    return None, per_seq, "non_finite_loss"
                return float(loss), per_seq, None
            except Exception as exc:  # noqa: BLE001
                return None, [], f"{type(exc).__name__}: {exc}"

        def _wave(jobs: list) -> dict:
            out: dict = {}
            if not jobs:
                return out
            with ThreadPoolExecutor(max_workers=max(1, min(len(jobs), n_workers)),
                                    thread_name_prefix="shadow-hm") as ex:
                futs = {k: ex.submit(_eval, ad) for k, ad in jobs}
                for k, f in futs.items():
                    out[k] = f.result()
            return out

        grid = [float(a) for a in grid]
        # House-only grid + joint grid in one parallel batch (<= 16 jobs = 2 waves on 8 GPUs).
        jobs: list = []
        for a0 in grid:
            jobs.append((("house", a0), [] if a0 == 0.0 else [(m_path, a0)]))
        for a0 in grid:
            jobs.append((("joint", a0), ([(m_path, a0)] if a0 != 0.0 else []) + opt_inputs))
        res = _wave(jobs)

        house_curve: list[dict[str, Any]] = []
        joint_curve: list[dict[str, Any]] = []
        for a0 in grid:
            hl, _hp, he = res[("house", a0)]
            row: dict[str, Any] = {"alpha_0": a0, "eval_loss": hl,
                                   "gain_vs_base": (base_loss - hl) if hl is not None else None}
            if he:
                row["error"] = he
                errors.append(f"house a0={a0}: {he}")
            house_curve.append(row)
            jl, _jp, je = res[("joint", a0)]
            jrow: dict[str, Any] = {"alpha_0": a0, "eval_loss": jl,
                                    "gain_vs_live_optimal": (live_optimal_loss - jl) if jl is not None else None}
            if je:
                jrow["error"] = je
                errors.append(f"joint a0={a0}: {je}")
            joint_curve.append(jrow)

        has_zero = bool(grid) and grid[0] == 0.0
        h0 = house_curve[0]["eval_loss"] if has_zero else None
        j0 = joint_curve[0]["eval_loss"] if has_zero else None
        best_h = _best(house_curve)
        best_j = _best(joint_curve)
        house_alpha_0 = None if best_h is None else float(best_h["alpha_0"])
        house_loss = None if best_h is None else float(best_h["eval_loss"])
        joint_alpha_0 = None if best_j is None else float(best_j["alpha_0"])
        joint_loss = None if best_j is None else float(best_j["eval_loss"])
        live_ref_joint = j0 if j0 is not None else live_optimal_loss
        house_gain = (base_loss - house_loss) if house_loss is not None else None
        joint_gain_over_live = (live_ref_joint - joint_loss) if joint_loss is not None else None
        house_marginal_gain = None if joint_gain_over_live is None else max(0.0, joint_gain_over_live)

        out: dict[str, Any] = {
            "schema_version": 1,
            "mode": "shadow_house_momentum",
            "status": "ok",
            "live_unchanged": True,
            "epoch": int(epoch),
            "eval_batch": "round-0 docs (same batch as live Direct Optimal-Weight Merge)",
            "loss_rule": "unweighted arithmetic mean of per_seq_nll",
            "alpha_grid": grid,
            "momentum": {
                "path": m_path,
                "last_epoch": momentum.get("last_epoch"),
                "beta": momentum.get("beta"),
                "rank": momentum.get("rank"),
                "source_epochs": momentum.get("source_epochs"),
                "sha256": momentum.get("sha256"),
            },
            "base_loss": base_loss,
            "live_optimal_loss": live_optimal_loss,
            "live_optimal_gain": base_loss - live_optimal_loss,
            "remeasured_base_loss": h0,
            "remeasured_live_optimal_loss": j0,
            "house_curve": house_curve,
            "house_alpha_0": house_alpha_0,
            "house_loss": house_loss,
            "house_gain": house_gain,
            "joint_curve": joint_curve,
            "joint_alpha_0": joint_alpha_0,
            "joint_loss": joint_loss,
            "joint_gain_over_live": joint_gain_over_live,
            "house_marginal_gain": house_marginal_gain,
            "live_merge_weights": {str(u): a for _p, u, a in sorted(live_list, key=lambda x: x[1])},
            "shadow_loo": None,
            "n_workers": int(n_workers),
        }

        active_uids = {u for _p, u, _a in live_list}
        if joint_loss is not None and ((joint_alpha_0 or 0.0) > 0.0 or (house_alpha_0 or 0.0) > 0.0):
            a0 = float(joint_alpha_0) if (joint_alpha_0 or 0.0) > 0.0 else float(house_alpha_0 or 0.0)
            live_g = {int(k): float(v) for k, v in (live_marginal_gains or {}).items()}
            loo_jobs = []
            for _p, u, _a in live_list:
                others = [(p, a) for p, uu, a in live_list if uu != u]
                loo_jobs.append((u, ([(m_path, a0)] if a0 != 0.0 else []) + others))
            loo_res = _wave(loo_jobs)
            rows = []
            gains_h: dict[int, float] = {}
            for _p, u, a in sorted(live_list, key=lambda x: x[1]):
                ll, _lp, le = loo_res.get(u, (None, [], "missing"))
                g_h = None if ll is None else max(0.0, ll - joint_loss)
                if le:
                    errors.append(f"loo uid={u}: {le}")
                if g_h is not None:
                    gains_h[u] = g_h
                g_live = live_g.get(u)
                rows.append({
                    "uid": int(u),
                    "live_alpha": float(a),
                    "live_marginal_gain": g_live,
                    "loo_loss_with_house": ll,
                    "shadow_marginal_gain_with_house": g_h,
                    "gain_ratio_shadow_over_live": (
                        (g_h / g_live) if (g_h is not None and g_live is not None and g_live > 0) else None
                    ),
                })
            share = house_burn_share(house_marginal_gain, gains_h) if len(gains_h) == len(live_list) else None
            out["shadow_loo"] = {
                "alpha_0_used": a0,
                "miners": rows,
                "sum_live_marginal_gain": sum(max(0.0, v) for u, v in live_g.items() if u in active_uids),
                "sum_shadow_marginal_gain_with_house": sum(gains_h.values()),
                "house_marginal_gain": house_marginal_gain,
                "synth_house_burn_share": share,
                "n_live_paid_zeroed_by_house": sum(
                    1 for r in rows
                    if (r["live_marginal_gain"] or 0.0) > 0.0 and r["shadow_marginal_gain_with_house"] == 0.0
                ),
            }
        elif joint_loss is not None:
            out["shadow_loo"] = {"skipped_reason": "house_alpha_0_zero", "synth_house_burn_share": 0.0}

        if errors:
            out["errors"] = errors
            out["status"] = "error" if (house_loss is None and joint_loss is None) else "partial"
        if reset_warnings:
            out["reset_warnings"] = reset_warnings
        out["total_elapsed_s"] = round(time.monotonic() - t_all, 2)
        return out
    except Exception as exc:  # noqa: BLE001 - shadow must never fail the epoch
        return {
            "schema_version": 1,
            "mode": "shadow_house_momentum",
            "status": "error",
            "live_unchanged": True,
            "epoch": int(epoch),
            "error": f"{type(exc).__name__}: {exc}",
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
        }


def _f(x: Any, nd: int = 6) -> str:
    try:
        return "n/a" if x is None else f"{float(x):.{nd}f}"
    except Exception:  # noqa: BLE001
        return "n/a"


def summary_line(epoch: int, shadow: Optional[dict[str, Any]], update: Optional[dict[str, Any]] = None) -> str:
    s = shadow or {}
    parts = [f"[shadow-momentum] epoch {int(epoch)}: status={s.get('status', 'none')}"]
    if s.get("skipped_reason"):
        parts.append(f"reason={s['skipped_reason']}")
    if s.get("error"):
        parts.append(f"error={s['error']}")
    if s.get("status") in ("ok", "partial"):
        loo = s.get("shadow_loo") or {}
        mom = s.get("momentum") or {}
        parts += [
            f"M_from_epoch={mom.get('last_epoch')}",
            f"base={_f(s.get('base_loss'))}",
            f"live_opt={_f(s.get('live_optimal_loss'))}",
            f"house_alpha_0={s.get('house_alpha_0')}",
            f"house_loss={_f(s.get('house_loss'))}",
            f"house_gain={_f(s.get('house_gain'))}",
            f"joint_alpha_0={s.get('joint_alpha_0')}",
            f"joint_loss={_f(s.get('joint_loss'))}",
            f"joint_gain_over_live={_f(s.get('joint_gain_over_live'))}",
            f"house_marginal_gain={_f(s.get('house_marginal_gain'))}",
            f"synth_house_burn_share={_f(loo.get('synth_house_burn_share'), 4)}",
            f"elapsed={s.get('total_elapsed_s')}s",
        ]
    if update is not None:
        parts.append(f"momentum_update={update.get('status')}")
        if update.get("rank") is not None:
            parts.append(f"momentum_rank={update.get('rank')}")
    parts.append("(shadow only; live merge/weights unchanged)")
    return " ".join(parts)


def persist_shadow_result(work_dir: Union[str, Path], epoch: int, payload: Mapping[str, Any]) -> Path:
    p = shadow_result_path(work_dir, epoch)
    _atomic_write_json(p, payload)
    pub = Path(work_dir) / "published" / f"epoch_{int(epoch):04d}" / "shadow_house_momentum.json"
    try:
        _atomic_write_json(pub, payload)
    except Exception:  # noqa: BLE001
        pass
    return p


def collect_shadow_results(work_dir: Union[str, Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mdir = momentum_dir(work_dir)
    if not mdir.is_dir():
        return out
    for p in sorted(mdir.glob(f"{SHADOW_RESULT_PREFIX}*.json")):
        try:
            ep = int(p.stem[len(SHADOW_RESULT_PREFIX):])
            out[str(ep)] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
    return out


def attach_shadow_results_to_dashboard(payload: dict[str, Any], work_dir: Union[str, Path]) -> dict[str, Any]:
    """Add shadow_house_momentum to dashboard epoch rows + a top-level map (additive only)."""
    try:
        res = collect_shadow_results(work_dir)
        st = load_momentum_state(work_dir)
        if st is not None:
            payload["house_momentum_state"] = st
        if not res:
            return payload
        payload["shadow_house_momentum"] = res
        for row in payload.get("epochs") or []:
            try:
                k = str(int(row.get("epoch")))
            except Exception:  # noqa: BLE001
                continue
            if k in res:
                row["shadow_house_momentum"] = res[k]
    except Exception:  # noqa: BLE001 - dashboard must never fail
        pass
    return payload
