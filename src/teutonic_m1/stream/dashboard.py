"""Schema-v3 live streaming dashboard builder and publisher (`mech1-dashboard.json`).

Implements Section 9 of docs/ASYNC_STREAM_SPEC.md, reusing SiteDashboardPublisher
and enforcing SITE_DASHBOARD_KEY / PROTECTED_SITE_KEYS.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Mapping, Optional

from teutonic_m1.dashboard.live import SITE_DASHBOARD_KEY, SiteDashboardPublisher
from teutonic_m1.model.config import get_config
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.master import is_reset_entry
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import (
    compute_stream_weights,
    compute_update_credit,
    compute_window_average_weights,
    resolve_pay_now_block,
)
from teutonic_m1.stream.wire import build_canonical_schema

STREAM_DASHBOARD_SCHEMA_VERSION = 3


def _utc_now_iso() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def build_stream_dashboard(
    cfg: StreamConfig,
    db: StreamStateDB,
    *,
    hotkey_to_uid: Optional[Mapping[str, int]] = None,
    current_block: Optional[int] = None,
    commit_burn_tao: Optional[float] = None,
    next_weights_due_utc: Optional[str] = None,
    recent_limit: int = 50,
    now_ts: Optional[float] = None,
    chain_client: Optional[Any] = None,
) -> dict[str, Any]:
    """Assemble the schema-v3 `mech1-dashboard.json` payload for async streaming."""
    model_cfg = get_config(cfg.model_scale)
    schema = build_canonical_schema(model_cfg, chunk_size=cfg.chunk_size, k=cfg.k)

    head_seq = db.get_head_seq()
    head_hash = db.get_head_hash() or ""
    updates_rejected = db.count_commitments("rejected") + db.count_commitments("skipped")
    updates_skipped = db.count_skips()
    updates_scored = db.count_scores()
    queue_depth = db.count_queue_depth()

    last_ckpt_seq = db.get_meta_int("last_checkpoint_seq", 0)
    last_ckpt_sha = db.get_meta("last_checkpoint_sha256")
    last_ckpt_at = db.get_meta("last_checkpoint_at_utc")

    # Scorer lag per GPU
    heartbeats = db.get_scorer_heartbeats()
    scorer_lag_by_gpu: dict[str, int] = {}
    scorer_lag_max = 0
    for gpu_id in range(int(cfg.num_scorers)):
        hb = heartbeats.get(gpu_id)
        cur_s = int(hb["current_seq"]) if hb else 0
        lag = max(0, head_seq - cur_s)
        scorer_lag_by_gpu[str(gpu_id)] = lag
        if lag > scorer_lag_max:
            scorer_lag_max = lag

    # All updates + scores for miner stats
    all_updates = db.list_updates(after_seq=0)
    score_rows = db.list_scores_with_timestamps()
    score_by_seq = {int(r["seq"]): r for r in score_rows}
    score_batch_counts = db.get_score_batch_counts()

    # Build hotkey -> uid map from caller or fallback to observed updates
    hk_to_uid: dict[str, int] = dict(hotkey_to_uid) if hotkey_to_uid is not None else {}
    if not hk_to_uid:
        for u in all_updates:
            if is_reset_entry(u):
                continue
            hk_to_uid[str(u["hotkey"])] = int(u["uid"])

    reset_seqs = [
        int(u["seq"]) for u in all_updates
        if u.get("entry_type") == "reset" or u.get("type") == "reset" or u.get("kind") == "reset"
    ]
    voided_map = db.list_voided_seqs() if hasattr(db, "list_voided_seqs") else {}
    pay_h_b = float(cfg.pay_half_life_blocks)
    pay_b_now = resolve_pay_now_block(current_block, score_rows, db.get_last_scanned_block())
    decayed_scores, normalized_weights, dests, weights_u16 = compute_stream_weights(
        score_rows,
        hk_to_uid,
        current_block=pay_b_now,
        pay_half_life_blocks=pay_h_b,
        head_seq=int(head_seq),
        reset_seqs=reset_seqs,
        now_ts=now_ts,
        lookback_half_lives=cfg.lookback_half_lives,
        burn_uid=cfg.burn_uid,
        voided_seqs=set(voided_map.keys()),
    )

    # Aggregate per-miner stats
    miner_stats: dict[str, dict[str, Any]] = {}
    for u in all_updates:
        if is_reset_entry(u):
            continue
        hk = str(u["hotkey"])
        uid = hk_to_uid.get(hk, int(u["uid"]))
        st = miner_stats.setdefault(
            hk,
            {
                "uid": uid,
                "hotkey": hk,
                "submissions_applied": 0,
                "submissions_scored": 0,
                "last_delta": None,
                "last_submit_at_utc": None,
            },
        )
        st["submissions_applied"] += 1
        st["last_submit_at_utc"] = u["commit_timestamp_utc"]
        sc = score_by_seq.get(int(u["seq"]))
        if sc is not None:
            st["submissions_scored"] += 1
            st["last_delta"] = float(sc["delta_loss"])

    miners_list: list[dict[str, Any]] = []
    for hk, st in miner_stats.items():
        uid = int(st["uid"])
        miners_list.append(
            {
                "uid": uid,
                "hotkey": hk,
                "decayed_score": float(decayed_scores.get(hk, 0.0)),
                "weight": float(normalized_weights.get(uid, 0.0)),
                "submissions_applied": int(st["submissions_applied"]),
                "submissions_scored": int(st["submissions_scored"]),
                "last_delta": st["last_delta"],
                "last_submit_at_utc": st["last_submit_at_utc"],
            }
        )
    miners_list.sort(key=lambda m: (-m["weight"], -m["decayed_score"], m["uid"]))

    recent_updates_raw = db.list_recent_updates(limit=recent_limit)
    recent_updates: list[dict[str, Any]] = []
    for u in recent_updates_raw:
        seq = int(u["seq"])
        if is_reset_entry(u):
            recent_updates.append(
                {
                    "type": "reset",
                    "seq": seq,
                    "uid": None,
                    "hotkey": "",
                    "block": int(u["block_number"]),
                    "extrinsic_index": None,
                    "status": "reset",
                    "reason": u.get("reset_reason") or "",
                    "checkpoint_prefix": u.get("checkpoint_prefix"),
                    "checkpoint_sha256": u.get("checkpoint_sha256"),
                    "delta_loss": None,
                    "se": None,
                    "king_seq": seq,
                    "crowned": True,
                    "credit": None,
                    "loss_before": None,
                    "loss_after": None,
                    "norm_capped_count": 0,
                    "checkpoint_snap": True,
                    "applied_at_utc": u["applied_at_utc"],
                    "scored_at_utc": None,
                }
            )
            continue
        sc = score_by_seq.get(seq)
        void_info = voided_map.get(seq)
        recent_updates.append(
            {
                "seq": seq,
                "uid": int(u["uid"]),
                "hotkey": str(u["hotkey"]),
                "block": int(u["block_number"]),
                "extrinsic_index": int(u["extrinsic_index"]),
                "status": "voided" if void_info is not None else ("scored" if sc is not None else "applied"),
                "voided": void_info is not None,
                "void_reason": void_info["reason"] if void_info is not None else None,
                "delta_loss": float(sc["delta_loss"]) if sc is not None else None,
                "se": float(sc["se"]) if sc is not None else None,
                "king_seq": int(sc["king_seq"]) if (sc is not None and sc.get("king_seq") is not None) else None,
                "crowned": bool(sc["crowned"]) if (sc is not None and sc.get("crowned") is not None) else None,
                "credit": (
                    0.0
                    if void_info is not None
                    else (compute_update_credit(sc["delta_loss"], sc["se"]) if sc is not None else None)
                ),
                "loss_before": float(sc["loss_before"]) if sc is not None else None,
                "loss_after": float(sc["loss_after"]) if sc is not None else None,
                "eval_samples": int(sc["n_seqs"]) if sc is not None else 0,
                "eval_tokens": int(sc["total_tokens"]) if sc is not None else 0,
                "eval_batches": int(score_batch_counts.get(seq, 1)) if sc is not None else 0,
                "norm_capped_count": int(u["norm_capped_count"]),
                "checkpoint_snap": bool(u["checkpoint_snap"]),
                "applied_at_utc": u["applied_at_utc"],
                "scored_at_utc": sc["scored_at_utc"] if sc is not None else None,
            }
        )

    scoring_slots = db.list_scoring_slots()
    slotted_seqs = {int(x["seq"]) for x in scoring_slots}
    for ru in recent_updates:
        ru["scoring"] = int(ru["seq"]) in slotted_seqs

    latest_w = db.get_latest_weight_submission()
    latest_win = db.get_latest_weight_window() if hasattr(db, "get_latest_weight_window") else None
    window_summary: Optional[dict[str, Any]] = None
    if latest_win is not None:
        win_avg, _, _ = compute_window_average_weights(
            latest_win["accumulated"],
            latest_win["total_blocks"],
            fallback_shares=latest_win["last_shares"],
            burn_uid=cfg.burn_uid,
        )
        win_rem = (
            max(0, int(latest_win["tempo_end_block"]) - int(current_block))
            if current_block is not None
            else None
        )
        window_summary = {
            "tempo": int(latest_win["tempo"]),
            "tempo_start_block": int(latest_win["tempo_start_block"]),
            "tempo_end_block": int(latest_win["tempo_end_block"]),
            "blocks_until_next_epoch": win_rem,
            "close_margin_blocks": int(cfg.weights_close_margin_blocks),
            "blocks_covered": int(latest_win["total_blocks"]),
            "last_accumulated_block": int(latest_win["last_accumulated_block"]),
            "submitted": latest_win["submitted_block"] is not None,
            "submitted_block": latest_win["submitted_block"],
            "submitted_tx_hash": latest_win["submitted_tx_hash"],
            "average_shares": {str(u): float(v) for u, v in sorted(win_avg.items())},
        }
    weights_obj = {
        "last_submitted_at_utc": latest_w["submitted_at_utc"] if latest_w else None,
        "last_tx_hash": latest_w["tx_hash"] if latest_w else None,
        "next_due_at_utc": next_weights_due_utc,
        "dests": latest_w["dests"] if latest_w else dests,
        "weights_u16": latest_w["weights_u16"] if latest_w else weights_u16,
        "window": window_summary,
    }

    return {
        "schema_version": STREAM_DASHBOARD_SCHEMA_VERSION,
        "mode": "async_stream",
        "updated_at_utc": _utc_now_iso(),
        "network": {
            "netuid": int(cfg.netuid),
            "mecid": int(cfg.mecid),
            "channel": int(cfg.channel),
            "current_block": current_block,
            "commit_burn_tao": commit_burn_tao,
        },
        "stream": {
            "head_seq": head_seq,
            "head_hash": head_hash,
            "king_seq": int(db.get_current_king_seq()) if hasattr(db, "get_current_king_seq") else head_seq,
            "updates_applied": head_seq,
            "updates_rejected": updates_rejected,
            "updates_skipped": updates_skipped,
            "updates_scored": updates_scored,
            "min_hotkey_spacing_blocks": int(cfg.min_hotkey_spacing_blocks),
            "queue_depth": queue_depth,
            "scorer_lag_max": scorer_lag_max,
            "scorer_lag_by_gpu": scorer_lag_by_gpu,
            "last_checkpoint_seq": last_ckpt_seq,
            "last_checkpoint_sha256": last_ckpt_sha,
            "last_checkpoint_at_utc": last_ckpt_at,
            "last_reset_seq": db.get_last_reset_seq(),
            "last_reset_block": db.get_last_reset_block(),
            "base_checkpoint": db.get_base_checkpoint(r2_public_url=cfg.r2_public_url),
            "half_life_hours": float(cfg.half_life_hours),
            "pay_half_life_blocks": pay_h_b,
            "pay_half_life_hours": pay_h_b * 12.0 / 3600.0,
            "pay_decay": "blocks",
            "pay_decay_block": int(pay_b_now),
            "lookback_half_lives": float(cfg.lookback_half_lives),
            "norm_cap_ratio": float(cfg.norm_cap_ratio),
            "chunk_size": int(cfg.chunk_size),
            "k": int(cfg.k),
            "update_bytes": int(schema.expected_file_size),
            "scoring_slots": scoring_slots,
            "scoring_count": len(scoring_slots),
            "max_update_bytes": int(max(schema.expected_file_size, int(cfg.max_update_bytes))),
        },
        "miners": miners_list,
        "recent_updates": recent_updates,
        "skipped": list(db.list_recent_skips(limit=recent_limit)) + [
            {
                "seq": int(u["seq"]),
                "block_number": int(u["block_number"]),
                "extrinsic_index": int(u["extrinsic_index"]),
                "uid": int(u["uid"]),
                "hotkey": str(u["hotkey"]),
                "commit_timestamp_utc": u["commit_timestamp_utc"],
                "sha256_hex": u["update_sha256"],
                "reason": f"voided: {voided_map[int(u['seq'])]['reason']}",
                "skipped_at_utc": voided_map[int(u["seq"])]["voided_at_utc"],
            }
            for u in all_updates
            if int(u["seq"]) in voided_map
        ],
        "voided": list(voided_map.values()),
        "weights": weights_obj,
    }


class StreamDashboardPublisher:
    """Publishes schema-v3 `mech1-dashboard.json` to teutonic-site via SiteDashboardPublisher."""

    def __init__(
        self,
        publisher: Optional[SiteDashboardPublisher],
        cfg: StreamConfig,
        db: StreamStateDB,
        chain_client: Optional[Any] = None,
    ) -> None:
        if publisher is not None and publisher.key != SITE_DASHBOARD_KEY:
            raise ValueError(f"Publisher must write {SITE_DASHBOARD_KEY!r}")
        self.publisher = publisher
        self.cfg = cfg
        self.db = db
        self.chain_client = chain_client

    def publish_once(
        self,
        *,
        hotkey_to_uid: Optional[Mapping[str, int]] = None,
        current_block: Optional[int] = None,
        commit_burn_tao: Optional[float] = None,
        next_weights_due_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        payload = build_stream_dashboard(
            self.cfg,
            self.db,
            hotkey_to_uid=hotkey_to_uid,
            current_block=current_block,
            commit_burn_tao=commit_burn_tao,
            next_weights_due_utc=next_weights_due_utc,
            chain_client=self.chain_client,
        )
        if self.publisher is not None:
            self.publisher.publish(payload)
        return payload
