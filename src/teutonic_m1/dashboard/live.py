"""Live teutonic.ai dashboard publisher (`/mech1-dashboard.json`).

Builds the schema-v1 dashboard JSON that teutonic.ai renders from the validator's
SQLite state DB plus the in-memory live epoch (pending commitments, current block)
and an eval-progress tracker, and uploads it to the site R2 bucket.

Only the key `mech1-dashboard.json` is ever written; `dashboard.json` (the live
market feed) and every other site object are refused. Publishing failures are
logged as warnings and never propagate into the epoch.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

SITE_DASHBOARD_KEY = "mech1-dashboard.json"
SITE_CACHE_CONTROL = "no-cache, must-revalidate"
SITE_CONTENT_TYPE = "application/json; charset=utf-8"
SCHEMA_VERSION = 2


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def base_checkpoint_sha256(base_dir: Union[str, Path]) -> Optional[str]:
    """Canonical checkpoint hash: `merged_checkpoint_sha256` / `base_sha256_after` from
    merge_manifest.json, or `checkpoint_sha256` from checkpoint_manifest.json / manifest.json."""
    base = Path(base_dir)
    for name, keys in (
        ("merge_manifest.json", ("merged_checkpoint_sha256", "base_sha256_after")),
        ("checkpoint_manifest.json", ("checkpoint_sha256",)),
        ("manifest.json", ("checkpoint_sha256",)),
    ):
        p = base / name
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for k in keys:
                        sha = data.get(k)
                        if isinstance(sha, str) and sha:
                            return sha
            except Exception:  # noqa: BLE001 - fall through to file hash
                pass
    p = base / "manifest.json"
    if p.is_file():
        import hashlib

        return hashlib.sha256(p.read_bytes()).hexdigest()
    return None


class EvalProgress:
    """Thread-safe tracker for coalition + leave-one-out eval passes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self, epoch: Optional[int] = None) -> None:
        with self._lock:
            self.epoch = epoch
            self.status = "idle"
            self.completed = 0
            self.total = 0
            self.total_workers = 0
            self.running: list[str] = []
            self.completed_labels: list[str] = []
            self.t0: Optional[float] = None
            self.elapsed_final: Optional[float] = None
            self._resumed: set = set()
            self.eval_seqs: Optional[int] = None
            self.eval_seq_len: Optional[int] = None

    def start(
        self,
        epoch: int,
        total: int,
        *,
        total_workers: int,
        already_completed: Iterable[str] = (),
        eval_seqs: Optional[int] = None,
        eval_seq_len: Optional[int] = None,
        status: str = "evaluating",
    ) -> None:
        with self._lock:
            self.epoch = int(epoch)
            self.status = status
            self.total = int(total)
            done = list(already_completed)
            self.completed = len(done)
            self.completed_labels = done
            self.total_workers = int(total_workers)
            self.running = []
            self.t0 = time.monotonic()
            self.elapsed_final = None
            self._resumed = set()
            self.eval_seqs = eval_seqs
            self.eval_seq_len = eval_seq_len

    def preparing(self, epoch: int, *, total_workers: int, eval_seqs=None, eval_seq_len=None) -> None:
        self.start(epoch, 0, total_workers=total_workers, eval_seqs=eval_seqs,
                   eval_seq_len=eval_seq_len, status="preparing")

    def job_started(self, label: str) -> None:
        with self._lock:
            if label not in self.running:
                self.running.append(label)

    def job_finished(self, label: str) -> None:
        with self._lock:
            if label in self.running:
                self.running.remove(label)
            if label in self._resumed:
                self._resumed.discard(label)
                return
            self.completed += 1
            self.completed_labels.append(label)

    def job_resumed(self, label: str) -> None:
        """A pass restored from the state DB: it was already counted in already_completed."""
        with self._lock:
            if label in self.running:
                self.running.remove(label)
            self._resumed.add(label)

    def finish(self, status: str = "done") -> None:
        with self._lock:
            if self.t0 is not None and self.elapsed_final is None:
                self.elapsed_final = time.monotonic() - self.t0
            if status == "done" and self.total:
                self.completed = max(self.completed, self.total)
            self.status = status
            self.running = []

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self.elapsed_final is not None:
                elapsed = self.elapsed_final
            elif self.t0 is not None:
                elapsed = time.monotonic() - self.t0
            else:
                elapsed = None
            running = list(self.running)
            return {
                "epoch": self.epoch,
                "status": self.status,
                "completed": int(self.completed),
                "total": int(self.total),
                "active_workers": len(running),
                "total_workers": int(self.total_workers),
                "running_labels": running,
                "current_label": running[0] if running else None,
                "completed_labels": list(self.completed_labels),
                "elapsed_s": None if elapsed is None else round(elapsed, 1),
                "eval_seqs": self.eval_seqs,
                "eval_seq_len": self.eval_seq_len,
            }


def _total_delta(initial: Optional[float], latest: Optional[float]) -> Optional[float]:
    if initial is None or latest is None:
        return None
    return float(latest) - float(initial)


def _commitment_row(c: Any, status: str = "pending") -> dict[str, Any]:
    sha = getattr(c, "sha256_prefix", None)
    return {
        "uid": int(c.uid),
        "hotkey": getattr(c, "hotkey", None),
        "commitment": sha,
        "sha256": sha,
        "block": _int(getattr(c, "block", None)),
        "submitted_at": None,
        "status": status,
        "payload": getattr(c, "raw_payload", None),
        "object_key": getattr(c, "url", None),
    }


def _submission_row(s: dict[str, Any]) -> dict[str, Any]:
    sha = s.get("committed_sha256")
    vs = s.get("verification_status") or "pending"
    return {
        "uid": int(s["uid"]),
        "hotkey": s.get("hotkey"),
        "commitment": sha,
        "sha256": sha,
        "block": _int(s.get("commit_block")),
        "submitted_at": None,
        "status": "rejected" if vs in ("rejected", "download_failed") else "pending",
        "payload": s.get("raw_payload"),
        "object_key": s.get("object_key"),
    }


def build_live_dashboard(
    *,
    epoch: int,
    k: int,
    max_wait_blocks: int,
    start_block: Optional[int],
    current_block: Optional[int],
    commitments: Iterable[Any] = (),
    status: str = "collecting",
    close_block: Optional[int] = None,
    closed_by: Optional[str] = None,
    base_sha256: Optional[str] = None,
    eval_progress: Optional[dict[str, Any]] = None,
    state_db: Any = None,
    mode: str = "b300-35b-live",
    eval_seq_len: Optional[int] = None,
    window_mode: str = "fixed-window",
    epoch_duration_blocks: Optional[int] = None,
    target_commitments: Optional[int] = None,
    live_eval: Optional[dict[str, Any]] = None,
    rolling_weights: Optional[dict[str, Any]] = None,
    submissions_manifest_url: Optional[str] = None,
    live_scores_url: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble the live dashboard JSON (schema v1 keys + live additions)."""
    commits = list(commitments)
    epoch = int(epoch)
    epochs_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    db_epochs: dict[int, dict[str, Any]] = {}
    if state_db is not None:
        try:
            db_epochs = {int(r["epoch"]): r for r in state_db.list_epochs()}
        except Exception:  # noqa: BLE001
            db_epochs = {}

    live_eval_epoch = _int((live_eval or {}).get("epoch"))
    live_miners: dict[int, dict[str, Any]] = {}
    if live_eval_epoch is not None:
        for m in (live_eval or {}).get("miners") or []:
            try:
                live_miners[int(m["uid"])] = m
            except (KeyError, TypeError, ValueError):
                continue
    # Shadow optimal-merge side-by-side (log-only; never drives live pay/merge).
    shadow_by_uid: dict[int, dict[str, Any]] = {}
    _shadow_cmp = (live_eval or {}).get("shadow_optimal_merge") if live_eval else None
    if isinstance(_shadow_cmp, dict):
        for row in _shadow_cmp.get("miners") or []:
            try:
                shadow_by_uid[int(row["uid"])] = row
            except (KeyError, TypeError, ValueError):
                continue
        for row in ((_shadow_cmp.get("shadow") or {}).get("miners") or []):
            try:
                u = int(row["uid"])
                shadow_by_uid.setdefault(u, {})
                if row.get("merge_weight") is not None:
                    shadow_by_uid[u]["shadow_merge_weight"] = row.get("merge_weight")
                if row.get("pay_amount") is not None:
                    shadow_by_uid[u]["shadow_pay_amount"] = row.get("pay_amount")
            except (KeyError, TypeError, ValueError):
                continue

    for e in sorted(db_epochs):
        row = db_epochs[e]
        ep_status = row.get("status") or "open"
        finalized = ep_status == "published"
        if not finalized:
            # Also show an epoch whose eval finished but whose publish (e.g. set_weights) has not
            # succeeded yet, so its coalition loss is visible.
            try:
                scored = any(j.get("job_type") == "coalition" and j.get("status") == "completed"
                             for j in state_db.list_eval_jobs(e))
            except Exception:  # noqa: BLE001
                scored = False
            # An epoch that is being evaluated is shown even before its first coalition
            # pass completes, so miners see it as EVALUATING rather than not at all.
            in_eval = ep_status in ("evaluating", "failed", "closed")
            if not in_eval or not (scored or ep_status == "evaluating" or live_eval_epoch == e):
                continue
        subs = state_db.list_submissions(e)
        scores = {int(s["uid"]): s for s in state_db.list_scores(e)}
        n_rej = sum(1 for s in subs if s.get("verification_status") in ("rejected", "download_failed"))
        n_merged = sum(1 for s in scores.values() if (_num(s.get("normalized_weight")) or 0.0) > 0)
        jobs = [j for j in state_db.list_eval_jobs(e) if j.get("status") == "completed"]
        coal = [j for j in jobs if j.get("job_type") == "coalition"]
        # Multi-round epochs store per-round passes as "round=N|..."; the cumulative result over
        # all rounds is the un-prefixed job. Prefer it so the epoch shows the final coalition loss.
        coal_cum = [j for j in coal if not str(j.get("coalition_key") or "").startswith("round=")]
        coal_pick = coal_cum or coal
        coal_loss = _num(coal_pick[-1].get("mean_loss")) if coal_pick else None
        n_docs = None
        if coal_pick and coal_pick[-1].get("per_doc_losses_json"):
            try:
                n_docs = len(json.loads(coal_pick[-1]["per_doc_losses_json"]))
            except Exception:  # noqa: BLE001
                n_docs = None
        loo_loss: dict[int, Optional[float]] = {}
        ep_base_loss: Optional[float] = None
        is_opt_merge_epoch = False
        for j in jobs:
            jt = j.get("job_type")
            key = str(j.get("coalition_key") or "")
            if jt == "base":
                ep_base_loss = _num(j.get("mean_loss"))
            elif jt == "loo":
                if "|opt_merge|" in key:
                    is_opt_merge_epoch = True
                if key.startswith("round="):
                    continue  # per-round pass; the cumulative LOO is stored without the prefix
                if key.startswith("left_out="):
                    try:
                        loo_loss[int(key[len("left_out="):].split("|")[0])] = _num(j.get("mean_loss"))
                    except ValueError:
                        pass
        live_here = (not finalized) and live_eval_epoch == e
        if live_here and (live_eval or {}).get("scoring_mode") == "direct_optimal_merge":
            is_opt_merge_epoch = True
        if live_here and _num((live_eval or {}).get("base_loss")) is not None:
            ep_base_loss = _num(live_eval.get("base_loss"))
        if live_here and _num((live_eval or {}).get("coalition_loss")) is not None:
            # Show the newest cumulative live coalition / optimal-merge loss for the epoch being evaluated.
            coal_loss = _num(live_eval.get("coalition_loss"))
        ep_scoring_mode = "direct_optimal_merge" if is_opt_merge_epoch else "loo_lcb"
        opt_weights_map = (
            (live_eval or {}).get("optimal_merge_weights") or {}
            if (live_here or live_eval_epoch == e)
            else {}
        )
        n_projected = (sum(1 for m in live_miners.values() if m.get("projected_merge"))
                       if live_here else None)
        epochs_rows.append({
            "epoch": e,
            "status": ep_status,
            "finalized": finalized,
            "scoring_mode": ep_scoring_mode,
            "base_loss": ep_base_loss,
            "optimal_merge_loss": coal_loss if is_opt_merge_epoch else None,
            "n_projected_merge": n_projected,
            "eval_tokens_count": (n_docs * eval_seq_len) if (n_docs and eval_seq_len) else n_docs,
            "eval_loss_before": ep_base_loss,
            "eval_loss_after_same_slice": coal_loss,
            "coalition_loss": coal_loss,
            "eval_sequences": n_docs,
            "delta": None,
            "next_eval_loss": None,
            "n_committed": len(subs),
            # Not merged yet while the epoch is still evaluating: never show a misleading 0.
            "n_merged": n_merged if finalized else None,
            "n_rejected": n_rej,
            "closed_by": row.get("close_reason"),
            "close_block": _int(row.get("close_block")),
            "base_sha256_before": row.get("base_checkpoint_sha256"),
            "base_sha256_after": row.get("next_checkpoint_sha256") or row.get("base_checkpoint_sha256"),
            "merged_lora_sha256": None,
        })
        for s in sorted(subs, key=lambda r: int(r["uid"])):
            uid = int(s["uid"])
            sc = scores.get(uid, {})
            w = _num(sc.get("normalized_weight")) or 0.0
            rejected = s.get("verification_status") in ("rejected", "download_failed")
            reason = s.get("rejection_reason")
            if rejected:
                st = "poison" if reason and ("norm" in reason or "non_finite" in reason) else "screened_out"
            elif not finalized:
                # Scores are only final once the epoch is published; until then the row is
                # provisional and must never read as ZERO REWARD.
                st = ep_status if ep_status != "open" else "evaluating"
            elif w > 0:
                st = "merged"
            else:
                st = "zero_reward"
            delta = _num(sc.get("raw_delta"))
            lcb = _num(sc.get("marginal_lcb"))
            loo = loo_loss.get(uid)
            opt_w = _num(opt_weights_map.get(str(uid)))
            marginal_gain = delta if (delta is not None and is_opt_merge_epoch) else None
            projected: Optional[bool] = None
            provisional = not finalized
            if not finalized:
                # No final weights yet: blank rather than a misleading 0%.
                w_out: Optional[float] = None
                lm = live_miners.get(uid) if live_here else None
                if lm is not None:
                    pw = _num(lm.get("provisional_weight"))
                    if pw is None:
                        pw = _num(lm.get("reward_weight"))
                    w_out = pw
                    if _num(lm.get("optimal_merge_weight")) is not None:
                        opt_w = _num(lm.get("optimal_merge_weight"))
                    elif _num(lm.get("provisional_merge_weight")) is not None and is_opt_merge_epoch:
                        opt_w = _num(lm.get("provisional_merge_weight"))
                    if _num(lm.get("marginal_gain")) is not None:
                        marginal_gain = _num(lm.get("marginal_gain"))
                    if _num(lm.get("raw_delta")) is not None:
                        delta = _num(lm.get("raw_delta"))
                    if _num(lm.get("marginal_lcb")) is not None:
                        lcb = _num(lm.get("marginal_lcb"))
                    if _num(lm.get("loo_loss")) is not None:
                        loo = _num(lm.get("loo_loss"))
                    if lm.get("projected_merge") is not None:
                        projected = bool(lm.get("projected_merge"))
                    elif lcb is not None:
                        projected = lcb > 0
            else:
                w_out = w
            sh_row = shadow_by_uid.get(uid) if live_here else None
            history.append({
                "epoch": e,
                "uid": uid,
                "hotkey": s.get("hotkey"),
                "commitment": s.get("committed_sha256"),
                "block": _int(s.get("commit_block")),
                "status": st,
                "scoring_mode": ep_scoring_mode,
                "reject_reason": reason,
                "individual_loss": None,
                "loo_loss": loo,
                "coalition_loss": coal_loss,
                "base_loss": ep_base_loss,
                "delta_vs_base": delta,
                "marginal_gain": marginal_gain,
                "optimal_merge_weight": opt_w,
                "shapley": None,
                "marginal_lcb": lcb,
                "reward_weight": w_out,
                "reward_pct": None if w_out is None else 100.0 * w_out,
                "provisional": provisional,
                "projected_merge": projected,
                "merged": finalized and (not rejected) and w > 0,
                "rejected": rejected,
                "merge_weight": opt_w if opt_w is not None else (w if finalized else w_out),
                "shadow_merge_weight": None if sh_row is None else _num(
                    sh_row.get("shadow_merge_weight", sh_row.get("merge_weight"))
                ),
                "shadow_pay_amount": None if sh_row is None else _num(
                    sh_row.get("shadow_pay_amount", sh_row.get("pay_amount"))
                ),
                "lora_sha256": s.get("actual_sha256") or s.get("committed_sha256"),
                "weight_u16": _int(sc.get("weight_u16")),
            })

    # Pending commitments: live in-memory list while collecting; state DB once closed.
    if commits:
        pending_rows = [_commitment_row(c) for c in commits]
    elif state_db is not None and status != "collecting":
        try:
            pending_rows = [_submission_row(s) for s in state_db.list_submissions(epoch)]
        except Exception:  # noqa: BLE001
            pending_rows = []
    else:
        pending_rows = []
    pending_rows.sort(key=lambda r: ((r["block"] if r["block"] is not None else 1 << 62), r["uid"]))

    cur_row = db_epochs.get(epoch, {})
    if start_block is None:
        start_block = _int(cur_row.get("start_block"))
    if close_block is None:
        close_block = _int(cur_row.get("close_block"))
    if closed_by is None:
        closed_by = cur_row.get("close_reason")
    cutoff_block = None if start_block is None else int(start_block) + int(max_wait_blocks)

    # Current base = newest merged checkpoint of an earlier published epoch, else this epoch's base.
    net_base = base_sha256
    for er in epochs_rows:
        if er.get("base_sha256_after"):
            net_base = er["base_sha256_after"]
    merged_total = sum(er["n_merged"] or 0 for er in epochs_rows)
    epochs_completed = sum(1 for er in epochs_rows if er.get("finalized", True))
    poison_total = sum(er["n_rejected"] for er in epochs_rows)

    display_epoch = epoch
    if status == "published":
        display_epoch = epoch + 1

    # Compute rolling 10-epoch weights summary when state_db is available
    rw_payload = rolling_weights
    if rw_payload is None and state_db is not None:
        try:
            from teutonic_m1.protocol.loo_lcb import compute_rolling_weights, should_submit_weights

            rw = compute_rolling_weights(state_db, window_epochs=10)
            last_sub = state_db.latest_weight_submission(status="submitted")
            _, _, next_due = should_submit_weights(state_db, current_epoch=epoch)
            rw_payload = {
                "window_epochs": rw["window_epochs"],
                "window_size": rw["window_size"],
                "normalized_weights": {str(u): round(w, 6) for u, w in rw["normalized_weights"].items()},
                "last_submitted_epoch": None if last_sub is None else int(last_sub["epoch"]),
                "last_submitted_at_utc": None if last_sub is None else last_sub.get("submitted_at"),
                "last_tx_hash": None if last_sub is None else last_sub.get("tx_hash"),
                "next_weights_at_utc": next_due,
                "interval_seconds": 3600,
            }
        except Exception:  # noqa: BLE001
            rw_payload = None

    eff_window_blocks = int(epoch_duration_blocks) if epoch_duration_blocks is not None else int(max_wait_blocks)
    eff_target = int(target_commitments) if target_commitments is not None else int(k)
    cutoff_block = None if start_block is None else int(start_block) + eff_window_blocks
    live_coal_loss = _num((live_eval or {}).get("coalition_loss"))
    latest_completed_loss = next((er["coalition_loss"] for er in reversed(epochs_rows) if er.get("coalition_loss") is not None), None)

    return {
        "schema_version": 1,
        "live_schema": SCHEMA_VERSION,
        "mech_id": 1,
        "generated_at": _utc_now_iso(),
        "network": {
            "mode": mode,
            "scoring_mode": (live_eval or {}).get("scoring_mode") or "direct_optimal_merge",
            "started_at": None,
            "finished_at": None,
            "current_epoch": display_epoch,
            "k": int(k),
            "epochs_completed": epochs_completed,
            "base_sha256": net_base,
            "initial_loss": next((er["coalition_loss"] for er in epochs_rows if er.get("coalition_loss") is not None), None),
            "latest_loss": live_coal_loss if live_coal_loss is not None else latest_completed_loss,
            "latest_coalition_loss": live_coal_loss if live_coal_loss is not None else latest_completed_loss,
            "live_coalition_loss": live_coal_loss,
            "window_mode": window_mode,
            "epoch_duration_blocks": eff_window_blocks,
            "target_commitments": eff_target,
            # Loss change from the first published coalition to the latest (live) coalition;
            # negative = loss went down.
            "total_delta": _total_delta(
                next((er["coalition_loss"] for er in epochs_rows
                      if er.get("finalized", True) and er.get("coalition_loss") is not None), None),
                live_coal_loss if live_coal_loss is not None else latest_completed_loss),
            "merged_loras": merged_total,
            "poison_rejected": poison_total,
        },
        "epochs": epochs_rows,
        "history": history,
        "pending": {
            "epoch": epoch if status != "published" else epoch + 1,
            "k": int(k),
            "quorum": int(k),
            "target_commitments": eff_target,
            "window_mode": window_mode,
            "epoch_duration_blocks": eff_window_blocks,
            "n_pending": len(pending_rows) if status != "published" else 0,
            "commitments_count": len(pending_rows) if status != "published" else 0,
            "closed_by": closed_by,
            "close_block": close_block,
            "start_block": _int(start_block),
            "current_block": _int(current_block),
            "max_wait_blocks": int(max_wait_blocks),
            "cutoff_block": cutoff_block,
            "base_sha256": base_sha256,
            "base_checkpoint_sha256": base_sha256,
            "bucket_only": False,
            "status": status,
            "commitments": pending_rows if status != "published" else [],
        },
        "eval_progress": eval_progress or {
            "epoch": epoch, "status": "idle", "completed": 0, "total": 0,
            "active_workers": 0, "total_workers": 0, "running_labels": [],
            "current_label": None, "completed_labels": [], "elapsed_s": None,
            "eval_seqs": None, "eval_seq_len": None,
        },
        "live_eval": live_eval,
        "rolling_weights": rw_payload,
        "submissions_manifest_url": submissions_manifest_url,
        "live_scores_url": live_scores_url,
    }


def _read_env_file(path: Optional[Union[str, Path]]) -> dict[str, str]:
    vals: dict[str, str] = {}
    if path is None:
        return vals
    p = Path(path)
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            kk, v = line.split("=", 1)
            vals[kk.strip()] = v.strip().strip('"').strip("'")
    return vals


class SiteDashboardPublisher:
    """Uploads `mech1-dashboard.json` to the teutonic-site R2 bucket. Never raises."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        region_name: str = "auto",
        s3_client: Any = None,
        key: str = SITE_DASHBOARD_KEY,
        local_copy: Optional[Union[str, Path]] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        if key.lstrip("/") != SITE_DASHBOARD_KEY:
            raise ValueError(f"site dashboard publisher may only write {SITE_DASHBOARD_KEY!r}, got {key!r}")
        self.bucket = bucket
        self.key = SITE_DASHBOARD_KEY
        self.local_copy = Path(local_copy) if local_copy else None
        self._log = log
        self._lock = threading.Lock()
        self.uploads_ok = 0
        self.uploads_failed = 0
        if s3_client is not None:
            self._s3 = s3_client
        else:
            import boto3
            from botocore.config import Config

            self._s3 = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                region_name=region_name,
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 2, "mode": "standard"},
                    connect_timeout=10,
                    read_timeout=20,
                ),
            )

    @classmethod
    def from_env(
        cls, env_file: Optional[Union[str, Path]] = None, **kw: Any
    ) -> Optional["SiteDashboardPublisher"]:
        vals = _read_env_file(env_file)

        def g(name: str, default: str = "") -> str:
            # Prefer the env file so unrelated process env (e.g. the model R2 bucket) can't leak in.
            return vals.get(name) or os.environ.get(name) or default

        bucket = g("TEUTONIC_SITE_R2_BUCKET")
        endpoint = g("TEUTONIC_SITE_R2_ENDPOINT")
        acct = g("TEUTONIC_SITE_R2_ACCOUNT_ID")
        if not endpoint and acct:
            endpoint = f"https://{acct}.r2.cloudflarestorage.com"
        ak, sk = g("TEUTONIC_SITE_R2_ACCESS_KEY_ID"), g("TEUTONIC_SITE_R2_SECRET_ACCESS_KEY")
        if not (bucket and endpoint and ak and sk) and "s3_client" not in kw:
            kw.get("log", print)(
                "[dashboard] WARNING: site R2 config incomplete "
                f"(bucket={'set' if bucket else 'missing'}, endpoint={'set' if endpoint else 'missing'}, "
                f"credentials={'set' if ak and sk else 'missing'}); live dashboard publishing disabled"
            )
            return None
        try:
            return cls(bucket=bucket, endpoint_url=endpoint, access_key_id=ak, secret_access_key=sk,
                       region_name=g("TEUTONIC_SITE_R2_REGION", "auto"), **kw)
        except Exception as exc:  # noqa: BLE001
            kw.get("log", print)(f"[dashboard] WARNING: cannot init site publisher: {type(exc).__name__}: {exc}")
            return None

    def publish(self, payload: dict[str, Any]) -> bool:
        body = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        with self._lock:
            if self.local_copy is not None:
                try:
                    self.local_copy.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self.local_copy.with_suffix(".tmp")
                    tmp.write_bytes(body)
                    tmp.replace(self.local_copy)
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._s3.put_object(
                    Bucket=self.bucket,
                    Key=self.key,
                    Body=body,
                    ContentType=SITE_CONTENT_TYPE,
                    CacheControl=SITE_CACHE_CONTROL,
                )
                self.uploads_ok += 1
                return True
            except Exception as exc:  # noqa: BLE001 - dashboard must never fail the epoch
                self.uploads_failed += 1
                self._log(f"[dashboard] WARNING: mech1-dashboard.json upload failed: {type(exc).__name__}: {exc}")
                return False


class LiveDashboard:
    """Holds live epoch context and publishes snapshots at lifecycle events."""

    def __init__(
        self,
        publisher: Optional[SiteDashboardPublisher],
        *,
        epoch: int,
        k: int,
        max_wait_blocks: int,
        base_sha256: Optional[str],
        state_db: Any = None,
        min_interval_s: float = 25.0,
        log: Callable[[str], None] = print,
        window_mode: str = "fixed-window",
        epoch_duration_blocks: int = 150,
        target_commitments: int = 8,
    ) -> None:
        self.publisher = publisher
        self.epoch = int(epoch)
        self.k = int(k)
        self.max_wait_blocks = int(max_wait_blocks)
        self.window_mode = str(window_mode)
        self.epoch_duration_blocks = int(epoch_duration_blocks)
        self.target_commitments = int(target_commitments)
        self.base_sha256 = base_sha256
        self.state_db = state_db
        self.min_interval_s = float(min_interval_s)
        self.log = log
        self.live_eval: Optional[dict[str, Any]] = None
        self.rolling_weights: Optional[dict[str, Any]] = None
        self.submissions_manifest_url: Optional[str] = None
        self.live_scores_url: Optional[str] = None
        self.progress = EvalProgress()
        self.progress.reset(self.epoch)
        self.default_workers = 0
        self.default_eval: tuple = (None, None)

        self.status = "collecting"
        self.start_block: Optional[int] = None
        self.current_block: Optional[int] = None
        self.close_block: Optional[int] = None
        self.closed_by: Optional[str] = None
        self.commitments: list[Any] = []
        self._last_pub = 0.0
        self._last_count: Optional[int] = None
        self._lock = threading.RLock()
        # History guard: archive of finalized-epoch history rows, next to the local dashboard copy.
        lc = getattr(publisher, "local_copy", None)
        self.history_archive_path = (Path(lc).parent / "mech1-dashboard-history.json") if lc else None
        self.history_previous_path = Path(lc) if lc else None

    def set_eval_defaults(self, *, workers: int, eval_seqs, eval_seq_len) -> None:
        """Show configured workers / eval-set size while eval is idle."""
        self.default_workers = int(workers)
        self.default_eval = (eval_seqs, eval_seq_len)

    @property
    def enabled(self) -> bool:
        return self.publisher is not None

    def _progress_snapshot(self) -> dict[str, Any]:
        snap = self.progress.snapshot()
        if not snap.get("total_workers") and self.default_workers:
            snap["total_workers"] = self.default_workers
        if snap.get("eval_seqs") is None and self.default_eval[0] is not None:
            snap["eval_seqs"], snap["eval_seq_len"] = self.default_eval
        return snap

    def snapshot(self) -> dict[str, Any]:
        return build_live_dashboard(
            epoch=self.epoch, k=self.k, max_wait_blocks=self.max_wait_blocks,
            start_block=self.start_block, current_block=self.current_block,
            commitments=self.commitments, status=self.status,
            close_block=self.close_block, closed_by=self.closed_by,
            base_sha256=self.base_sha256, eval_progress=self._progress_snapshot(),
            eval_seq_len=(self._progress_snapshot().get("eval_seq_len")),
            state_db=self.state_db,
            window_mode=self.window_mode,
            epoch_duration_blocks=self.epoch_duration_blocks,
            target_commitments=self.target_commitments,
            live_eval=self.live_eval,
            rolling_weights=self.rolling_weights,
            submissions_manifest_url=self.submissions_manifest_url,
            live_scores_url=self.live_scores_url,
        )

    def publish(self, *, force: bool = True) -> bool:
        if self.publisher is None:
            return False
        try:
            with self._lock:
                now = time.monotonic()
                count = len(self.commitments)
                if not force and self._last_count == count and (now - self._last_pub) < self.min_interval_s:
                    return False
                payload = self.snapshot()
                if self.history_archive_path is not None:
                    try:
                        from teutonic_m1.dashboard.history_guard import default_public_base, guard_history

                        payload, ok_hist = guard_history(
                            payload,
                            archive_path=self.history_archive_path,
                            previous_path=self.history_previous_path,
                            public_base=default_public_base(),
                            eval_seq_len=self._progress_snapshot().get("eval_seq_len"),
                            log=self.log,
                        )
                        if not ok_hist:
                            return False
                    except Exception as exc:  # noqa: BLE001 - dashboard must never fail the epoch
                        self.log(f"[dashboard] WARNING: history guard skipped: {type(exc).__name__}: {exc}")
                if self.history_archive_path is not None:
                    try:
                        from teutonic_m1.protocol.house_momentum import attach_shadow_results_to_dashboard

                        attach_shadow_results_to_dashboard(payload, self.history_archive_path.parent)
                    except Exception:  # noqa: BLE001 - shadow info must never fail the dashboard
                        pass
                ok = self.publisher.publish(payload)
                self._last_pub = now
                self._last_count = count
                return ok
        except Exception as exc:  # noqa: BLE001
            self.log(f"[dashboard] WARNING: dashboard build failed: {type(exc).__name__}: {exc}")
            return False

    # lifecycle ------------------------------------------------------------
    def collecting(self, *, start_block, current_block, commitments, force=False) -> bool:
        with self._lock:
            self.status = "collecting"
            self.start_block = _int(start_block)
            if current_block is not None:
                self.current_block = _int(current_block)
            self.commitments = list(commitments)
        return self.publish(force=force)

    def closed(self, *, close_block, closed_by, commitments=None, current_block=None) -> bool:
        with self._lock:
            self.status = "closed"
            self.close_block = _int(close_block)
            self.closed_by = closed_by
            if commitments is not None:
                self.commitments = list(commitments)
            if current_block is not None:
                self.current_block = _int(current_block)
        return self.publish(force=True)

    def update_live_eval(
        self,
        live_eval: dict[str, Any],
        *,
        submissions_manifest_url: Optional[str] = None,
        live_scores_url: Optional[str] = None,
    ) -> bool:
        with self._lock:
            self.live_eval = dict(live_eval)
            if submissions_manifest_url is not None:
                self.submissions_manifest_url = submissions_manifest_url
            if live_scores_url is not None:
                self.live_scores_url = live_scores_url
        return self.publish(force=True)

    def set_status(self, status: str) -> bool:
        with self._lock:
            self.status = status
        return self.publish(force=True)
