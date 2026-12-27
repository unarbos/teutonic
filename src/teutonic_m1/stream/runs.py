"""First-class SN3 Teutonic Runs (head lineages between resets).

Data contract (shared with teutonic.ai dashboard tabs):
  https://data.teutonic.ai/stream/runs/index.json = {
    "runs": [
      {
        "id": "run-0001",
        "status": "archived" | "live",
        "start_block": int,
        "end_block": int | null,
        "start_time": ISO-8601 UTC string,
        "end_time": ISO-8601 UTC string | null,
        "config": {...},
        "data_prefix": "stream/runs/run-0001/"
      }
    ],
    "current": "run-0002"
  }

Each archived run stores under its data_prefix:
  - summary.json   (head count, loss curve stats, final checkpoint, active miners)
  - updates.jsonl  (updates belonging to that run)
  - scores.jsonl   (scores belonging to that run)
  - live.json      (frozen live.json-shaped dashboard snapshot at cutover, when provided)
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from teutonic_m1.stream.config import (
    DEFAULT_EVAL_SEQS,
    DEFAULT_FRAGMENT_NORM_CAP_RATIO,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_NORM_CAP_RATIO,
    DEFAULT_SPARSE_CHUNK_SIZE,
    DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    DEFAULT_SPARSE_MIN_TENSOR_COVERAGE,
    FRAGMENTS_VERSION,
    SPARSE_FULL_MODEL_VERSION,
)


def _utc_now_iso() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def run_data_prefix(run_id: str) -> str:
    return f"stream/runs/{str(run_id).strip()}/"


def build_run_archive_artifacts(
    *,
    run_id: str,
    updates: Sequence[Mapping[str, Any]],
    scores_by_seq: Mapping[int, Mapping[str, Any]],
    start_seq: int,
    end_seq: int,
    start_block: int,
    end_block: int,
    start_time: str,
    end_time: str,
    config: Mapping[str, Any],
    final_checkpoint: Optional[Mapping[str, Any]] = None,
    frozen_live_json: Optional[Mapping[str, Any]] = None,
) -> dict[str, bytes]:
    """Build the bytes for all archived run artifacts under stream/runs/<run_id>/."""
    run_updates = [
        dict(u)
        for u in updates
        if int(start_seq) < int(u.get("seq", 0)) <= int(end_seq)
        and str(u.get("entry_type", "update")) == "update"
    ]
    run_scores = []
    loss_curve = []
    active_uids: set[int] = set()
    for u in run_updates:
        seq = int(u["seq"])
        uid = int(u.get("uid", -1))
        if uid >= 0:
            active_uids.add(uid)
        sc = scores_by_seq.get(seq)
        if sc is not None:
            sc_copy = dict(sc)
            run_scores.append(sc_copy)
            loss_curve.append(
                {
                    "seq": seq,
                    "uid": uid,
                    "block_number": int(u.get("block_number", 0)),
                    "applied_at_utc": u.get("applied_at_utc"),
                    "loss_before": sc_copy.get("loss_before"),
                    "loss_after": sc_copy.get("loss_after"),
                    "delta_loss": sc_copy.get("delta_loss"),
                    "credit": sc_copy.get("credit"),
                    "crowned": sc_copy.get("crowned"),
                    "king_seq": sc_copy.get("king_seq"),
                }
            )

    king_losses = [
        float(p["loss_after"])
        for p in loss_curve
        if p.get("loss_after") is not None and p.get("crowned")
    ]
    all_losses = [
        float(p["loss_after"])
        for p in loss_curve
        if p.get("loss_after") is not None
    ]

    summary = {
        "id": run_id,
        "status": "archived",
        "start_seq": int(start_seq),
        "end_seq": int(end_seq),
        "update_count": len(run_updates),
        "scored_count": len(run_scores),
        "active_miner_count": len(active_uids),
        "active_uids": sorted(active_uids),
        "start_block": int(start_block),
        "end_block": int(end_block),
        "start_time": start_time,
        "end_time": end_time,
        "best_king_loss": min(king_losses) if king_losses else (min(all_losses) if all_losses else None),
        "crowned_negative_refined_count": sum(
            1 for p in loss_curve if p.get("crowned") and p.get("delta_loss") is not None and float(p["delta_loss"]) < 0.0
        ),
        "final_loss": all_losses[-1] if all_losses else None,
        "final_checkpoint": dict(final_checkpoint) if final_checkpoint else None,
        "config": dict(config),
        "loss_curve": loss_curve,
    }

    artifacts: dict[str, bytes] = {
        "summary.json": (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "updates.jsonl": "".join(
            json.dumps(u, separators=(",", ":"), sort_keys=True) + "\n" for u in run_updates
        ).encode("utf-8"),
        "scores.jsonl": "".join(
            json.dumps(s, separators=(",", ":"), sort_keys=True) + "\n" for s in run_scores
        ).encode("utf-8"),
    }
    if frozen_live_json is not None:
        artifacts["live.json"] = (
            json.dumps(frozen_live_json, separators=(",", ":"), sort_keys=True) + "\n"
        ).encode("utf-8")
    return artifacts


def build_runs_index(
    runs: Sequence[Mapping[str, Any]],
    *,
    current_run_id: str,
) -> dict[str, Any]:
    """Build the canonical stream/runs/index.json payload matching the dashboard contract."""
    normalized: list[dict[str, Any]] = []
    for r in runs:
        rid = str(r["id"])
        normalized.append(
            {
                "id": rid,
                "status": str(r.get("status", "archived")),
                "start_block": int(r["start_block"]) if r.get("start_block") is not None else None,
                "end_block": int(r["end_block"]) if r.get("end_block") is not None else None,
                "start_time": r.get("start_time"),
                "end_time": r.get("end_time"),
                "config": dict(r.get("config") or {}),
                "data_prefix": str(r.get("data_prefix") or run_data_prefix(rid)),
            }
        )
    return {
        "runs": normalized,
        "current": str(current_run_id),
    }


def load_run_config(path: Path) -> dict[str, Any]:
    """Load a run config JSON file for frictionless stream-start-run."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw.get("run_id"):
        raise ValueError("Run config JSON must be an object containing 'run_id'")
    return {
        "run_id": str(raw["run_id"]),
        "checkpoint_prefix": str(raw.get("checkpoint_prefix", "checkpoints/mech1/epoch_0000")),
        "checkpoint_dir": raw.get("checkpoint_dir"),
        "reason": str(raw.get("reason", f"Start {raw['run_id']}")),
        "format": str(raw.get("format") or "teu2-sparse-10pct"),
        "update_policy": str(raw.get("update_policy") or SPARSE_FULL_MODEL_VERSION),
        "fragments_version": raw.get("fragments_version", FRAGMENTS_VERSION),
        "fragment_enforce_block": raw.get("fragment_enforce_block"),
        "sparse_enforce_block": raw.get("sparse_enforce_block"),
        "sparse_chunk_size": int(raw.get("sparse_chunk_size", DEFAULT_SPARSE_CHUNK_SIZE)),
        "sparse_max_k_per_chunk": int(raw.get("sparse_max_k_per_chunk", DEFAULT_SPARSE_MAX_K_PER_CHUNK)),
        "sparse_min_tensor_coverage": float(
            raw.get("sparse_min_tensor_coverage", DEFAULT_SPARSE_MIN_TENSOR_COVERAGE)
        ),
        "eval_seqs": int(raw.get("eval_seqs", DEFAULT_EVAL_SEQS)),
        "fragment_norm_cap_ratio": float(
            raw.get("fragment_norm_cap_ratio", DEFAULT_FRAGMENT_NORM_CAP_RATIO)
        ),
        "norm_cap_ratio": float(raw.get("norm_cap_ratio", DEFAULT_NORM_CAP_RATIO)),
        "max_update_bytes": int(raw.get("max_update_bytes", DEFAULT_MAX_UPDATE_BYTES)),
        "scoring": dict(raw.get("scoring") or {}),
        "breaking_change_at": raw.get("breaking_change_at") or _utc_now_iso(),
        "prev_run_id": raw.get("prev_run_id"),
        "prev_run_config": dict(raw.get("prev_run_config") or {}),
    }
