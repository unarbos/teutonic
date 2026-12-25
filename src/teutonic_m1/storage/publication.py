"""Public audit artifacts for Mechanism 1 epochs.

Publishes, per epoch, a complete and reproducible record on public R2:

* ``published/epoch_{e:04d}/eval_audit.json``   - eval seed provenance + per-round eval doc ids
* ``published/epoch_{e:04d}/eval_results.json`` - full final eval record (window, base, seed,
  rounds, coalition loss, per-miner LOO metrics, merge outcome, rolling weights + Finney tx)
* ``published/epoch_{e:04d}/eval_docs/round_{r:02d}.jsonl`` and ``per_doc_losses.json``
  (coalition/LOO plus standalone base/solo and post-merge candidate per-seq NLLs)
* ``published/epoch_{e:04d}/weights.json``      - rolling-weight snapshot for the epoch

and links every artifact from ``latest.json``, ``published/latest.json`` (mirror) and each
epoch entry of ``published/chain_index.json``.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any, Optional

from teutonic_m1.protocol.loo_lcb import compute_rolling_weights, score_epoch_loo_lcb
from teutonic_m1.storage.r2 import (
    CHAIN_INDEX_KEY,
    published_delta_key,
    published_live_scores_key,
    published_merge_manifest_key,
    published_prefix,
    published_submission_key,
    published_submissions_manifest_key,
)

LATEST_KEY = "latest.json"
LATEST_MIRROR_KEY = "published/latest.json"

EVAL_SEED_FORMULA = (
    'int.from_bytes(sha256("teutonic-m1-eval:{netuid}:{epoch}:{eval_seed_block}:"'
    ' + eval_seed_block_hash.lower())[:8], "big")'
)
EVAL_SAMPLING_DESCRIPTION = (
    "Round r draws documents with numpy default_rng(seed derived from eval_seed, epoch, 'eval_round', r) "
    "from the public teutonic-text dataset shards via HTTP range requests; documents are shared across "
    "rounds within an epoch via a used-docs set (no overlap). Each round whole-document packs up to "
    "eval_seqs sequences of at most eval_seq_len tokens: whole documents (each ending with EOS) are placed "
    "in sampling order, a document that does not fit the remaining space starts the next sequence, and a "
    "document longer than eval_seq_len is split into consecutive eval_seq_len chunks. Sequences are not "
    "padded; unused space at the end of a sequence is left empty. Per-doc losses are per sequence, in "
    "sequence order; eval_docs lists the comma-separated doc ids packed into each sequence."
)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def published_eval_results_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/eval_results.json"


def published_eval_audit_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/eval_audit.json"


def published_weights_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/weights.json"


def published_per_doc_losses_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/per_doc_losses.json"


def published_eval_docs_key(epoch: int, round_index: int) -> str:
    return f"{published_prefix(epoch)}/eval_docs/round_{int(round_index):02d}.jsonl"


def epoch_artifact_links(store: Any, epoch: int) -> dict[str, str]:
    """Direct public URLs of every per-epoch artifact (keys + *_url)."""
    ep = int(epoch)
    keys = {
        "submissions_manifest": published_submissions_manifest_key(ep),
        "live_scores": published_live_scores_key(ep),
        "eval_results": published_eval_results_key(ep),
        "eval_audit": published_eval_audit_key(ep),
        "per_doc_losses": published_per_doc_losses_key(ep),
        "weights": published_weights_key(ep),
        "merge_manifest": published_merge_manifest_key(ep),
    }
    out: dict[str, str] = {}
    for name, key in keys.items():
        out[f"{name}_key"] = key
        out[f"{name}_url"] = store.public_url(key)
    return out


_ROUND_RE = re.compile(r"^round=(\d+)\|")


def _parse_job_key(job_type: str, key: str) -> tuple[Optional[int], Optional[int], str]:
    """Return (round_index or None for un-prefixed rows, left_out uid or None, coalition key)."""
    rnd: Optional[int] = None
    m = _ROUND_RE.match(key)
    if m:
        rnd = int(m.group(1))
        key = key[m.end():]
    left_out: Optional[int] = None
    coalition = key
    if job_type == "loo" and key.startswith("left_out="):
        rest = key[len("left_out="):]
        lo, _, coalition = rest.partition("|")
        left_out = int(lo)
    return rnd, left_out, coalition


def _job_losses(job: dict[str, Any]) -> list[float]:
    losses = job.get("per_doc_losses")
    if losses is None:
        raw = job.get("per_doc_losses_json")
        losses = json.loads(raw) if raw else []
    return [float(x) for x in losses]


def collect_eval_jobs(state_db: Any, epoch: int) -> dict[str, Any]:
    """Group completed eval jobs of an epoch into per-round and cumulative per-doc losses.

    Multi-round epochs store each round under ``round=r|...`` (round 0 has no prefix) and, at the
    end, overwrite the un-prefixed cumulative rows (coalition + LOO over all rounds). Single-round
    epochs only have the un-prefixed rows, which are then round 0.

    Also collects standalone (``base`` / ``solo``) and post-merge gate (``post_merge``) per-seq
    arrays used to audit the accept/reject decision.
    """
    jobs = [j for j in state_db.list_eval_jobs(int(epoch)) if j.get("status") == "completed"]
    has_later_rounds = any(_parse_job_key(str(j["job_type"]), str(j["coalition_key"]))[0] for j in jobs)
    rounds: dict[int, dict[str, Any]] = {}
    cumulative: dict[str, Any] = {"coalition": None, "loo": {}}
    standalone_base: Optional[list[float]] = None
    standalone_solo: dict[int, list[float]] = {}
    post_merge_candidate: Optional[list[float]] = None
    post_merge_base: Optional[list[float]] = None
    post_merge_candidate_mean: Optional[float] = None
    post_merge_base_mean: Optional[float] = None
    for job in jobs:
        jt0 = str(job["job_type"])
        if jt0 == "base":
            standalone_base = _job_losses(job)
            continue
        if jt0 == "solo":
            k = str(job["coalition_key"])
            if k.startswith("solo="):
                standalone_solo[int(k[len("solo="):])] = _job_losses(job)
            continue
        if jt0 == "post_merge":
            key = str(job["coalition_key"])
            losses = _job_losses(job)
            mean = job.get("mean_loss")
            if key == "candidate":
                post_merge_candidate = losses
                post_merge_candidate_mean = None if mean is None else float(mean)
            elif key == "base":
                post_merge_base = losses
                post_merge_base_mean = None if mean is None else float(mean)
            continue
    for job in jobs:
        jt = str(job["job_type"])
        if jt in ("base", "solo", "post_merge"):
            continue
        rnd, left_out, coalition = _parse_job_key(jt, str(job["coalition_key"]))
        losses = _job_losses(job)
        if has_later_rounds and rnd is None:
            target = cumulative
        else:
            r = 0 if rnd is None else rnd
            target = rounds.setdefault(r, {"coalition": None, "loo": {}, "coalition_key": coalition})
        if jt == "coalition":
            target["coalition"] = losses
            if target is not cumulative:
                target["coalition_key"] = coalition
        elif left_out is not None:
            target["loo"][int(left_out)] = losses
    if has_later_rounds and cumulative["coalition"] is not None and 0 not in rounds and rounds:
        # Round 0's own rows were overwritten by the cumulative rows: recover round 0 as the
        # cumulative prefix that precedes rounds 1..R-1 (rounds are concatenated in order).
        later = sorted(rounds)
        n_later = sum(len(rounds[r]["coalition"] or []) for r in later)
        cum_coal = cumulative["coalition"]
        if 0 < n_later < len(cum_coal):
            n0 = len(cum_coal) - n_later
            rounds[0] = {
                "coalition": cum_coal[:n0],
                "loo": {u: v[:n0] for u, v in cumulative["loo"].items() if len(v) == len(cum_coal)},
                "coalition_key": "",
                "reconstructed_from_cumulative": True,
            }
    if cumulative["coalition"] is None and rounds:
        order = sorted(rounds)
        cumulative = {
            "coalition": [x for r in order for x in (rounds[r]["coalition"] or [])],
            "loo": {
                u: [x for r in order for x in rounds[r]["loo"].get(u, [])]
                for u in sorted({u for r in order for u in rounds[r]["loo"]})
            },
        }
    standalone = None
    if standalone_base is not None:
        from teutonic_m1.cli import summarize_standalone_gate
        standalone = summarize_standalone_gate(standalone_base, standalone_solo)
        standalone["round"] = 0
        standalone["scale"] = "1/N"
        standalone["base_per_seq_nll"] = list(standalone_base)
        standalone["solo_per_seq_nll"] = {int(u): list(v) for u, v in standalone_solo.items()}
    post_merge = None
    if post_merge_candidate is not None or post_merge_base is not None:
        # Usual path reuses standalone round-0 base (known_base_loss); only a re-eval writes
        # post_merge/base. Document which published array is the gate's base for verification.
        if post_merge_base is not None:
            base_source = "post_merge_gate.base"
        elif standalone_base is not None:
            base_source = "standalone.base"
        else:
            base_source = None
        post_merge = {
            "round": 0,
            "base_source": base_source,
            "base": list(post_merge_base) if post_merge_base is not None else None,
            "base_loss": post_merge_base_mean,
            "candidate": list(post_merge_candidate) if post_merge_candidate is not None else None,
            "candidate_merged_loss": post_merge_candidate_mean,
        }
    return {
        "rounds": rounds,
        "cumulative": cumulative,
        "standalone": standalone,
        "post_merge_gate": post_merge,
    }


def _score(coal: list[float], loo: dict[int, list[float]], z: float, gain_scale: float) -> Any:
    uids = sorted(u for u in loo if len(loo[u]) == len(coal))
    if not coal or not uids:
        return None
    return score_epoch_loo_lcb(uids, coal, {u: loo[u] for u in uids}, z=z, gain_scale=gain_scale)


def _miner_metrics(res: Any, uid: int) -> dict[str, Any]:
    if res is None or uid not in res.results:
        return {"loo_loss": None, "raw_delta": None, "se": None, "t_stat": None, "marginal_lcb": None}
    mr = res.results[uid]
    t = float(mr.t_stat)
    return {
        "loo_loss": float(mr.loo_mean_loss),
        "raw_delta": float(mr.mean_delta),
        "se": float(mr.se),
        "t_stat": t if t not in (float("inf"), float("-inf")) else None,
        "marginal_lcb": float(mr.lcb),
    }


def _decode_submission(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for k in ("weights_json", "dests_json", "weights_u16_json"):
        if k in out:
            v = out.pop(k)
            if isinstance(v, str):
                try:
                    v = json.loads(v)
                except Exception:  # noqa: BLE001
                    v = None
            out[k[:-5]] = v
    return out


def _weights_records(state_db: Any, epoch: int) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    subs = [_decode_submission(s) for s in state_db.list_weight_submissions(limit=1000)]
    subs.sort(key=lambda r: int(r["id"]))
    own = [s for s in subs if int(s["epoch"]) == int(epoch) and s.get("status") == "submitted"]
    return (own[-1] if own else None), subs



def _standalone_fields(standalone: Optional[dict[str, Any]], uid: int) -> dict[str, Any]:
    if not standalone:
        return {}
    row = (standalone.get("miners") or {}).get(str(int(uid)))
    if not row:
        return {}
    return {
        "solo_loss": row.get("solo_loss"),
        "solo_delta": row.get("solo_delta"),
        "solo_passed": row.get("solo_passed"),
    }

def build_epoch_publication(
    state_db: Any,
    store: Any,
    epoch: int,
    *,
    audit: Optional[dict[str, Any]] = None,
    eval_docs: Optional[dict[int, list[str]]] = None,
    base_checkpoint_sha256: Optional[str] = None,
    rolling_info: Optional[dict[str, Any]] = None,
    weights_result: Optional[dict[str, Any]] = None,
    rejected: Optional[dict[int, str]] = None,
    lcb_z: float = 2.0,
    gain_scale: float = 0.05,
    eval_seq_len: int = 1024,
    status: Optional[str] = None,
    shadow_optimal_merge: Optional[dict[str, Any]] = None,
    scoring_mode: Optional[str] = None,
    optimal_merge: Optional[dict[str, Any]] = None,
    optimal_merge_trace: Optional[dict[str, Any]] = None,
    shadow_house_momentum: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build eval_results, eval_audit, per_doc_losses and weights payloads for one epoch from the state DB."""
    ep = int(epoch)
    erow = state_db.get_epoch(ep) or {}
    links = epoch_artifact_links(store, ep)
    jobs = collect_eval_jobs(state_db, ep)
    rounds, cum = jobs["rounds"], jobs["cumulative"]
    standalone = jobs.get("standalone")
    submissions = state_db.list_submissions(ep)
    scores = {int(s["uid"]): s for s in state_db.list_scores(ep)}
    rejected = {int(k): str(v) for k, v in (rejected or {}).items()}
    eval_docs = {int(k): list(v) for k, v in (eval_docs or {}).items()}

    def _get(key: str) -> Optional[dict[str, Any]]:
        try:
            return store.get_json(key)
        except Exception:  # noqa: BLE001
            return None

    sub_manifest = _get(published_submissions_manifest_key(ep))
    manifest_rows = {int(r["uid"]): r for r in (sub_manifest or {}).get("submissions", [])}
    if base_checkpoint_sha256 is None and sub_manifest:
        base_checkpoint_sha256 = sub_manifest.get("base_checkpoint_sha256")
    merge_manifest = _get(published_merge_manifest_key(ep))
    merged_weights = {
        int(d["uid"]): float(d["weight"]) for d in (merge_manifest or {}).get("winning_deltas", [])
    }

    final_status = status or erow.get("status")
    finalized = final_status == "published"
    cum_res = _score(cum.get("coalition") or [], cum.get("loo") or {}, lcb_z, gain_scale)

    rounds_out = []
    for r in sorted(rounds):
        rr = rounds[r]
        coal = rr.get("coalition") or []
        rres = _score(coal, rr.get("loo") or {}, lcb_z, gain_scale)
        docs = eval_docs.get(r)
        rounds_out.append(
            {
                "round": int(r),
                "n_docs": len(coal),
                "n_tokens": len(coal) * int(eval_seq_len),
                "coalition_loss": (sum(coal) / len(coal)) if coal else None,
                "eval_docs_key": published_eval_docs_key(ep, r) if docs else None,
                "eval_docs_url": store.public_url(published_eval_docs_key(ep, r)) if docs else None,
                "eval_doc_count": None if docs is None else len(docs),
                "miners": [
                    {"uid": int(u), **_miner_metrics(rres, int(u))} for u in sorted(rr.get("loo") or {})
                ],
            }
        )

    miners_out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for sub in submissions:
        uid = int(sub["uid"])
        seen.add(uid)
        sc = scores.get(uid, {})
        ver = sub.get("verification_status")
        mrow = manifest_rows.get(uid)
        submissions_are_public = (sub_manifest or {}).get("submissions_public", True)
        if submissions_are_public is False:
            lora_url = (mrow or {}).get("public_url")
        else:
            lora_url = (mrow or {}).get("public_url") or store.public_url(published_submission_key(ep, uid))
        norm_w = sc.get("normalized_weight")
        if merge_manifest is not None:
            merged: Optional[bool] = uid in merged_weights
        elif finalized and norm_w is not None:
            merged = bool(norm_w > 0)
        else:
            merged = None
        evaluated = cum_res is not None and uid in cum_res.results
        miners_out.append(
            {
                "uid": uid,
                "hotkey": sub.get("hotkey"),
                "commit_block": sub.get("commit_block"),
                "verification_status": ver,
                "rejection_reason": sub.get("rejection_reason") or rejected.get(uid),
                "lora_sha256": sub.get("actual_sha256") or sub.get("committed_sha256"),
                "size_bytes": sub.get("size_bytes"),
                "lora_url": lora_url if ver == "verified" else None,
                "lora_key": published_submission_key(ep, uid) if ver == "verified" else None,
                **_miner_metrics(cum_res, uid),
                "normalized_weight": None if norm_w is None else float(norm_w),
                "merged": merged,
                "merge_weight": merged_weights.get(uid),
                "merged_delta_url": (
                    store.public_url(published_delta_key(ep, uid)) if uid in merged_weights else None
                ),
                "evaluated": evaluated,
                **_standalone_fields(standalone, uid),
            }
        )
    for uid in sorted(rejected):
        if uid not in seen:
            miners_out.append(
                {"uid": uid, "verification_status": "rejected", "rejection_reason": rejected[uid]}
            )
    miners_out.sort(key=lambda m: int(m["uid"]))

    own_sub, all_subs = _weights_records(state_db, ep)
    tx_hash = None
    submitted_block = None
    submitted_now = bool(weights_result) and not weights_result.get("skipped")
    if submitted_now:
        tx_hash = weights_result.get("extrinsic_hash") or weights_result.get("tx_hash")
        submitted_block = weights_result.get("submitted_block") or weights_result.get("block_number")
    if own_sub is not None and (tx_hash is None or own_sub.get("tx_hash") == tx_hash):
        if tx_hash is None:
            tx_hash = own_sub.get("tx_hash")
        if submitted_block is None:
            submitted_block = own_sub.get("submitted_block")
        submitted_now = True
    if tx_hash is None:
        legacy = [s for s in scores.values() if s.get("tx_hash")]
        if legacy:
            tx_hash = legacy[0].get("tx_hash")
            submitted_block = legacy[0].get("submitted_block")
            submitted_now = True
    rolling = None
    if rolling_info is not None:
        rolling = {
            "window_epochs": rolling_info.get("window_epochs"),
            "window_size": rolling_info.get("window_size"),
            "normalized_weights": {
                str(k): float(v) for k, v in (rolling_info.get("normalized_weights") or {}).items()
            },
        }
    if rolling is None:
        try:
            rw = compute_rolling_weights(state_db, current_epoch=ep, window_epochs=10)
            rolling = {
                "window_epochs": rw.get("window_epochs"),
                "window_size": rw.get("window_size"),
                "normalized_weights": {str(k): float(v) for k, v in (rw.get("normalized_weights") or {}).items()},
            }
        except Exception:  # noqa: BLE001
            rolling = None
    if rolling is None and own_sub is not None:
        rolling = {
            "window_epochs": list(
                range(int(own_sub["window_start_epoch"]), int(own_sub["window_end_epoch"]) + 1)
            ),
            "window_size": own_sub.get("window_size"),
            "normalized_weights": own_sub.get("weights"),
        }
    weights_payload = {
        "schema_version": 1,
        "epoch": ep,
        "rolling_weights": rolling,
        "weights_submitted_this_epoch": bool(submitted_now and tx_hash),
        "tx_hash": tx_hash if submitted_now else None,
        "submitted_block": submitted_block if submitted_now else None,
        "finney_tx_url": (
            None if not (submitted_now and tx_hash) else f"https://taostats.io/extrinsic/{tx_hash}"
        ),
        "weights_result": None if weights_result is None else {
            k: weights_result.get(k)
            for k in ("skipped", "reason", "next_due_utc", "dests", "weights", "extrinsic_hash", "block_hash")
            if k in weights_result
        },
        "epoch_scores": [
            {
                "uid": int(s["uid"]),
                "weight_u16": s.get("weight_u16"),
                "tx_hash": s.get("tx_hash"),
                "submitted_block": s.get("submitted_block"),
                "status": s.get("status"),
            }
            for s in sorted(scores.values(), key=lambda s: int(s["uid"]))
        ],
        "weight_submissions_history": [
            {
                "epoch": s.get("epoch"),
                "window_start_epoch": s.get("window_start_epoch"),
                "window_end_epoch": s.get("window_end_epoch"),
                "weights": s.get("weights"),
                "dests": s.get("dests"),
                "weights_u16": s.get("weights_u16"),
                "tx_hash": s.get("tx_hash"),
                "submitted_block": s.get("submitted_block"),
                "status": s.get("status"),
                "submitted_at": s.get("submitted_at"),
            }
            for s in all_subs
        ],
        "updated_at_utc": _now(),
    }

    cum_coal = cum.get("coalition") or []
    n_docs = len(cum_coal)
    post_merge_jobs = jobs.get("post_merge_gate")
    merge_skipped = None if merge_manifest is None else bool(merge_manifest.get("merge_skipped"))
    post_merge_results: Optional[dict[str, Any]] = None
    if post_merge_jobs is not None or (
        merge_manifest is not None
        and (merge_manifest.get("candidate_merged_loss") is not None or merge_manifest.get("base_loss") is not None)
    ):
        # Pointers into per_doc_losses.json so outsiders can recompute mean(candidate) < mean(base).
        base_source = None if post_merge_jobs is None else post_merge_jobs.get("base_source")
        if base_source is None and standalone is not None:
            base_source = "standalone.base"
        mm_base = None if merge_manifest is None else merge_manifest.get("base_loss")
        mm_cand = None if merge_manifest is None else merge_manifest.get("candidate_merged_loss")
        job_base = None if post_merge_jobs is None else post_merge_jobs.get("base_loss")
        job_cand = None if post_merge_jobs is None else post_merge_jobs.get("candidate_merged_loss")
        standalone_base_loss = None if standalone is None else standalone.get("base_loss")
        if mm_base is not None:
            gate_base_loss = mm_base
        elif job_base is not None:
            gate_base_loss = job_base
        else:
            # Usual path: gate reused known_base_loss == standalone round-0 mean.
            gate_base_loss = standalone_base_loss
        post_merge_results = {
            "accepted": None if merge_skipped is None else (not merge_skipped),
            "merge_skipped": merge_skipped,
            "merge_skipped_reason": None if merge_manifest is None else merge_manifest.get("merge_skipped_reason"),
            "base_loss": gate_base_loss,
            "candidate_merged_loss": mm_cand if mm_cand is not None else job_cand,
            "base_source": base_source,
            "per_seq_base_field": (
                None
                if base_source is None
                else (
                    "per_doc_losses.post_merge_gate.base"
                    if base_source == "post_merge_gate.base"
                    else "per_doc_losses.standalone.base"
                )
            ),
            "per_seq_candidate_field": (
                None
                if post_merge_jobs is None or post_merge_jobs.get("candidate") is None
                else "per_doc_losses.post_merge_gate.candidate"
            ),
        }
    results = {
        "schema_version": 1,
        "epoch": ep,
        "status": final_status,
        "finalized": bool(finalized),
        "netuid": 3,
        "window": {
            "start_block": erow.get("start_block"),
            "close_block": erow.get("close_block"),
            "close_reason": erow.get("close_reason"),
        },
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "next_checkpoint_sha256": erow.get("next_checkpoint_sha256")
        or (merge_manifest or {}).get("merged_checkpoint_sha256"),
        "eval_seed": None if erow.get("eval_seed") is None else int(erow["eval_seed"]),
        "eval_seed_block": erow.get("eval_seed_block"),
        "eval_seed_block_hash": erow.get("eval_seed_block_hash"),
        "eval_seed_formula": EVAL_SEED_FORMULA,
        "scoring": {
            "rule": scoring_mode or "pure_loo_paired_lcb",
            "lcb_z": float(lcb_z),
            "gain_scale": float(gain_scale),
        },
        "scoring_mode": scoring_mode or "pure_loo_paired_lcb",
        "eval_seq_len": int(eval_seq_len),
        "rounds_completed": len(rounds_out),
        "n_docs": n_docs,
        "n_tokens": n_docs * int(eval_seq_len),
        "coalition_loss": (sum(cum_coal) / n_docs) if n_docs else None,
        "standalone_gate": None if not standalone else {
            "round": 0,
            "scale": "1/N",
            "base_loss": standalone.get("base_loss"),
            "rule": "solo_loss < base_loss (mean over round-0 docs)",
        },
        "post_merge_gate": post_merge_results,
        "rounds": rounds_out,
        "miners": miners_out,
        "merged_uids": sorted(int(m["uid"]) for m in miners_out if m.get("merged")),
        "artifacts": links,
        "merge_manifest_url": links["merge_manifest_url"] if merge_manifest is not None else None,
        "submissions_public": (sub_manifest or {}).get("submissions_public", True),
        "submissions_embargo_epochs": (sub_manifest or {}).get("submissions_embargo_epochs", 0),
        "submissions_public_after_epoch": (sub_manifest or {}).get("submissions_public_after_epoch"),
        "blended_loras": (merge_manifest or {}).get("blended_loras") or [],
        "rolling_weights": rolling,
        "weights_tx_hash": weights_payload["tx_hash"],
        "weights_submitted_block": weights_payload["submitted_block"],
        "updated_at_utc": _now(),
    }
    # Shadow optimal-merge is log/publish only: live pay + merge acceptance stay on LOO-LCB.
    if shadow_optimal_merge is None:
        try:
            live = _get(published_live_scores_key(ep))
            if isinstance(live, dict) and live.get("shadow_optimal_merge"):
                shadow_optimal_merge = live["shadow_optimal_merge"]
        except Exception:  # noqa: BLE001
            shadow_optimal_merge = None
    if optimal_merge is not None:
        results["optimal_merge"] = optimal_merge
        opt_mw = {
            int(k): float(v)
            for k, v in (optimal_merge.get("optimal_merge_weights") or {}).items()
        }
        for m in miners_out:
            uid = int(m["uid"])
            m["optimal_merge_weight"] = opt_mw.get(uid, 0.0)
            if m.get("raw_delta") is not None:
                m["marginal_gain"] = max(0.0, float(m["raw_delta"]))
    if shadow_optimal_merge is not None:
        results["shadow_optimal_merge"] = shadow_optimal_merge
        shadow_mw = {
            int(k): float(v)
            for k, v in ((shadow_optimal_merge.get("shadow") or {}).get("merge_weights") or {}).items()
        }
        shadow_pay = {
            int(k): float(v)
            for k, v in ((shadow_optimal_merge.get("shadow") or {}).get("pay_amounts") or {}).items()
        }
        for m in miners_out:
            uid = int(m["uid"])
            m["shadow_merge_weight"] = shadow_mw.get(uid)
            m["shadow_pay_amount"] = shadow_pay.get(uid)

    # Shadow house-momentum result (shadow only; additive key, never affects live scoring).
    if shadow_house_momentum is not None:
        results["shadow_house_momentum"] = shadow_house_momentum

    audit_out = dict(audit or {})
    audit_out.setdefault("epoch", ep)
    audit_out.setdefault("netuid", 3)
    for k in ("close_block", "close_reason", "eval_seed_block", "eval_seed_block_hash"):
        if audit_out.get(k) is None and erow.get(k) is not None:
            audit_out[k] = erow.get(k)
    if audit_out.get("eval_seed") is None and erow.get("eval_seed") is not None:
        audit_out["eval_seed"] = int(erow["eval_seed"])
    elif audit_out.get("eval_seed") is not None:
        audit_out["eval_seed"] = int(audit_out["eval_seed"])
    audit_out.setdefault("eval_seed_formula", EVAL_SEED_FORMULA)
    audit_out.setdefault("start_block", erow.get("start_block"))
    audit_out["base_checkpoint_sha256"] = base_checkpoint_sha256
    audit_out["sampling"] = EVAL_SAMPLING_DESCRIPTION
    audit_out["rounds_completed"] = len(rounds_out)
    audit_out["eval_docs"] = [
        {
            "round": int(r),
            "doc_count": len(eval_docs[r]),
            "key": published_eval_docs_key(ep, r),
            "url": store.public_url(published_eval_docs_key(ep, r)),
        }
        for r in sorted(eval_docs)
    ]
    audit_out["per_doc_losses_url"] = links["per_doc_losses_url"] if cum_coal else None
    audit_out["eval_results_url"] = links["eval_results_url"]
    if standalone:
        audit_out["standalone_gate"] = {
            "round": 0,
            "scale": "1/N",
            "base_loss": standalone.get("base_loss"),
            "miners": standalone.get("miners"),
        }
    if optimal_merge_trace is not None:
        audit_out["optimal_merge_trace"] = optimal_merge_trace
    audit_out["submissions_manifest_url"] = links["submissions_manifest_url"]
    audit_out["updated_at_utc"] = _now()

    standalone_per_doc = None
    if standalone and standalone.get("base_per_seq_nll") is not None:
        standalone_per_doc = {
            "round": 0,
            "scale": "1/N",
            "note": (
                "Round-0 bare-base and solo (1/N) per-sequence NLLs. "
                "When post_merge_gate.base_source is 'standalone.base', the post-merge "
                "accept/reject decision uses mean(standalone.base) as base_loss."
            ),
            "base": list(standalone["base_per_seq_nll"]),
            "solo": {
                str(u): list(v)
                for u, v in sorted((standalone.get("solo_per_seq_nll") or {}).items())
            },
        }
    post_merge_per_doc = None
    if post_merge_jobs is not None:
        post_merge_per_doc = {
            "round": 0,
            "note": (
                "Post-merge gate per-sequence NLLs on round-0 docs. Accept iff "
                "mean(candidate) < mean(base) and both finite. When base_source is "
                "'standalone.base', base was not re-evaluated; use standalone.base."
            ),
            "base_source": post_merge_jobs.get("base_source"),
            "base": post_merge_jobs.get("base"),
            "candidate": post_merge_jobs.get("candidate"),
            "base_loss": post_merge_results.get("base_loss") if post_merge_results else post_merge_jobs.get("base_loss"),
            "candidate_merged_loss": (
                post_merge_results.get("candidate_merged_loss")
                if post_merge_results
                else post_merge_jobs.get("candidate_merged_loss")
            ),
            "accepted": None if post_merge_results is None else post_merge_results.get("accepted"),
        }
    per_doc = {
        "schema_version": 1,
        "epoch": ep,
        "eval_seq_len": int(eval_seq_len),
        "note": "per-sequence NLL, sequence order; cumulative arrays concatenate rounds 0..R-1",
        "rounds": [
            {
                "round": int(r),
                "coalition": rounds[r].get("coalition"),
                "loo": {str(u): v for u, v in sorted((rounds[r].get("loo") or {}).items())},
            }
            for r in sorted(rounds)
        ],
        "cumulative": {
            "coalition": cum_coal,
            "loo": {str(u): v for u, v in sorted((cum.get("loo") or {}).items())},
        },
        "standalone": standalone_per_doc,
        "post_merge_gate": post_merge_per_doc,
    }
    return {
        "eval_results": results,
        "eval_audit": audit_out,
        "per_doc_losses": per_doc,
        "weights": weights_payload,
        "eval_docs": eval_docs,
        "links": links,
    }


def annotate_indexes(store: Any, epochs: list[int]) -> dict[str, Any]:
    """Add per-epoch artifact URLs to latest.json (+ published/latest.json mirror) and chain_index.json."""
    eps = sorted({int(e) for e in epochs})
    catalog = {str(e): {"epoch": e, **epoch_artifact_links(store, e)} for e in eps}
    now = _now()
    latest = store.get_json(LATEST_KEY) or {}
    existing = dict(latest.get("epoch_artifacts") or {})
    existing.update(catalog)
    latest["epoch_artifacts"] = {k: existing[k] for k in sorted(existing, key=lambda x: int(x))}
    active = latest.get("evaluating_epoch", latest.get("current_epoch"))
    if active is not None:
        al = epoch_artifact_links(store, int(active))
        latest["eval_results_url"] = al["eval_results_url"]
        latest["eval_audit_url"] = al["eval_audit_url"]
    latest["chain_index_url"] = store.public_url(CHAIN_INDEX_KEY)
    latest["published_latest_mirror_url"] = store.public_url(LATEST_MIRROR_KEY)
    latest["artifacts_updated_at_utc"] = now
    store.upload_json(LATEST_KEY, latest, cache_control="no-cache, must-revalidate")
    store.upload_json(LATEST_MIRROR_KEY, latest, cache_control="no-cache, must-revalidate")

    idx = store.get_json(CHAIN_INDEX_KEY)
    if idx is not None:
        rows = {
            int(r["epoch"]): dict(r) for r in idx.get("epochs", []) if isinstance(r, dict) and "epoch" in r
        }
        for e in sorted(set(rows) | set(eps)):
            row = rows.get(e, {"epoch": e})
            row.update(epoch_artifact_links(store, e))
            rows[e] = row
        idx["epochs"] = [rows[e] for e in sorted(rows)]
        idx["epoch_artifacts"] = latest["epoch_artifacts"]
        idx["latest_url"] = store.public_url(LATEST_KEY)
        idx["updated_at_utc"] = now
        store.upload_json(CHAIN_INDEX_KEY, idx, cache_control="no-cache, must-revalidate")
    return latest


def _upload_text(store: Any, key: str, body: str, content_type: str) -> str:
    clean = store._guard_key(key)
    store._s3.put_object(
        Bucket=store.config.bucket,
        Key=clean,
        Body=body.encode("utf-8"),
        ContentType=content_type,
        CacheControl="no-cache, must-revalidate",
    )
    return store.public_url(clean)


def publish_epoch_artifacts(
    state_db: Any,
    store: Any,
    epoch: int,
    *,
    local_dir: Optional[Path] = None,
    index_epochs: Optional[list[int]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build and upload all audit artifacts for an epoch, then annotate latest.json / chain_index.json."""
    ep = int(epoch)
    built = build_epoch_publication(state_db, store, ep, **kwargs)
    uploaded: dict[str, str] = {}
    for r, docs in sorted(built["eval_docs"].items()):
        body = "".join(json.dumps({"seq": i, "doc_id": d}) + "\n" for i, d in enumerate(docs))
        key = published_eval_docs_key(ep, r)
        uploaded[key] = _upload_text(store, key, body, "application/x-ndjson")
    if built["per_doc_losses"]["cumulative"]["coalition"]:
        k = published_per_doc_losses_key(ep)
        uploaded[k] = store.upload_json(k, built["per_doc_losses"], cache_control="no-cache, must-revalidate")
    for name, key in (
        ("eval_audit", published_eval_audit_key(ep)),
        ("weights", published_weights_key(ep)),
        ("eval_results", published_eval_results_key(ep)),
    ):
        uploaded[key] = store.upload_json(key, built[name], cache_control="no-cache, must-revalidate")
        if local_dir is not None:
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            (Path(local_dir) / f"{name}.json").write_text(
                json.dumps(built[name], sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )
    annotate_indexes(store, index_epochs if index_epochs is not None else [ep])
    return {"uploaded": uploaded, "eval_results": built["eval_results"]}


def publish_eval_audit_start(store: Any, epoch: int, audit: dict[str, Any]) -> str:
    """Mirror the eval-start audit (seed provenance) to published/epoch_{e:04d}/eval_audit.json."""
    payload = dict(audit)
    payload.setdefault("eval_seed_formula", EVAL_SEED_FORMULA)
    payload["sampling"] = EVAL_SAMPLING_DESCRIPTION
    payload["updated_at_utc"] = _now()
    key = published_eval_audit_key(epoch)
    return store.upload_json(key, payload, cache_control="no-cache, must-revalidate")


def db_epoch_list(state_db: Any) -> list[int]:
    """Epochs that have closed (evaluating/published/failed) - candidates for artifact links."""
    out = []
    for row in state_db.list_epochs():
        if row.get("status") in ("evaluating", "published", "failed", "closed"):
            out.append(int(row["epoch"]))
    return sorted(out)
