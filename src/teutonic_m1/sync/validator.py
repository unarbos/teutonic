"""SN3 Run 6: Sync SparseLoCo (TEU2) + Greedy Sequential Residual Validator."""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from teutonic_m1.chain.finney import (
    BURN_UID,
    DEFAULT_CHANNEL,
    DEFAULT_MECID,
    DEFAULT_NETUID,
    FINNEY_WS_URL,
)
from teutonic_m1.dashboard.live import SiteDashboardPublisher
from teutonic_m1.data.eval_pool import EvalPoolReader
from teutonic_m1.model.config import get_config
from teutonic_m1.storage.r2 import (
    DEFAULT_R2_PUBLIC_URL,
    R2ArtifactStore,
    R2SubmissionsStore,
    sha256_file,
)
from teutonic_m1.stream.chain import StreamChainClient
from teutonic_m1.stream.config import (
    DEFAULT_EVAL_SEQ_LEN,
    DEFAULT_EVAL_SEQS,
    DEFAULT_LOOKBACK_HALF_LIVES,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_PAY_HALF_LIFE_BLOCKS,
    DEFAULT_PRESIGNED_REFRESH_SECONDS,
    DEFAULT_PRESIGNED_SLOTS_PER_UID,
    DEFAULT_PRESIGNED_TTL_SECONDS,
    DEFAULT_SPARSE_CHUNK_SIZE,
    DEFAULT_SPARSE_MAX_K_PER_CHUNK,
    DEFAULT_SPARSE_MIN_TENSOR_COVERAGE,
    GENESIS_CHECKPOINT_PREFIX,
    GENESIS_CHECKPOINT_SHA256,
)
from teutonic_m1.stream.r2_stream import (
    STREAM_PRESIGNED_MANIFEST_KEY,
    StreamR2Publisher,
)

STREAM_RUNS_INDEX_KEY = "stream/runs/index.json"
from teutonic_m1.stream.teu2 import prune_decompressed_teu2_cache
from teutonic_m1.sync.updates import validate_sync_update
from teutonic_m1.sync.gpu_worker import SyncGpuPool
from teutonic_m1.sync.state_db import SyncStateDB, compute_credit, utc_now_iso

logger = logging.getLogger(__name__)

RUN_ID = "run-0006"
DEFAULT_SUBMISSION_WINDOW_BLOCKS = 150
SCREEN_ALPHAS: tuple[float, ...] = (0.25, 0.5, 1.0)
LINE_SEARCH_ALPHAS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5)
LINE_SEARCH_DOUBLE_ALPHAS: tuple[float, ...] = (2.0, 3.0, 4.0)

SYNC_LATEST_KEY = f"sync/{RUN_ID}/latest.json"
SYNC_EPOCHS_JSONL_KEY = f"sync/{RUN_ID}/epochs.jsonl"
SYNC_PRESIGNED_KEY = f"sync/{RUN_ID}/presigned/manifest.json"


def _derive_epoch_eval_seed(epoch: int, close_block_hash: str) -> int:
    h = hashlib.sha256(
        f"teutonic:{RUN_ID}:epoch:{int(epoch)}:{str(close_block_hash).lower()}".encode("utf-8")
    ).digest()
    return int.from_bytes(h[:8], "big")


def _compute_bpb(mean_nll_nats: float, seqs: Sequence[Sequence[int]], tokenizer: Any = None) -> float:
    """Compute bits-per-byte using tokenizer UTF-8 byte count when available."""
    if not math.isfinite(mean_nll_nats):
        return 0.0
    if tokenizer is None:
        return float(mean_nll_nats / math.log(2.0))
    total_toks = 0
    total_bytes = 0
    for s in seqs:
        if len(s) < 2:
            continue
        total_toks += len(s) - 1
        try:
            text = tokenizer.decode(list(s[1:]), skip_special_tokens=False)
            total_bytes += max(1, len(text.encode("utf-8")))
        except Exception:
            total_bytes += max(1, (len(s) - 1) * 4)
    if total_bytes <= 0 or total_toks <= 0:
        return float(mean_nll_nats / math.log(2.0))
    return float((mean_nll_nats * total_toks) / (math.log(2.0) * total_bytes))


def _load_tokenizer(checkpoint_dir: str | Path) -> Any:
    try:
        from tokenizers import Tokenizer

        tok_path = Path(checkpoint_dir) / "tokenizer.json"
        if tok_path.is_file():
            return Tokenizer.from_file(str(tok_path))
    except Exception as exc:
        logger.warning("Could not load tokenizer.json for BPB: %s", exc)
    return None


def compute_sync_decayed_weights(
    pay_events: Sequence[Mapping[str, Any]],
    hotkey_to_uid: Mapping[str, int],
    *,
    current_block: int,
    pay_half_life_blocks: float = DEFAULT_PAY_HALF_LIFE_BLOCKS,
    lookback_half_lives: float = DEFAULT_LOOKBACK_HALF_LIVES,
    burn_uid: int = BURN_UID,
) -> tuple[dict[str, float], dict[int, float]]:
    """Compute 3h (900-block) block-height decayed scores and normalized weights."""
    h_b = float(pay_half_life_blocks)
    max_age = float(lookback_half_lives) * h_b
    b_now = int(current_block)
    scores: dict[str, float] = {}

    for ev in pay_events:
        hk = str(ev["hotkey"])
        if hk not in hotkey_to_uid:
            continue
        credit = float(ev.get("credit", 0.0) or 0.0)
        if not math.isfinite(credit) or credit <= 0.0:
            continue
        b_i = int(ev["block_number"])
        age = float(max(0, b_now - b_i))
        if age > max_age:
            continue
        decay = math.pow(2.0, -age / h_b)
        scores[hk] = scores.get(hk, 0.0) + credit * decay

    total = sum(v for v in scores.values() if v > 0.0)
    if total <= 0.0:
        return scores, {int(burn_uid): 1.0}
    weights: dict[int, float] = {}
    for hk, val in scores.items():
        if val > 0.0:
            uid = int(hotkey_to_uid[hk])
            weights[uid] = weights.get(uid, 0.0) + (val / total)
    return scores, weights


_SLOT_UID_RE = re.compile(r"_u(\d+)_s\d+_")


def commit_slot_reject_reason(uid: int, object_key: str) -> Optional[str]:
    """Reject commitments whose object key is not in the committer's own upload slot."""
    m = _SLOT_UID_RE.search(str(object_key).rsplit("/", 1)[-1])
    if m is None or int(m.group(1)) != int(uid):
        return "object_key_not_own_slot"
    return None


class SyncResidualValidator:
    """SN3 Run 6 Sync SparseLoCo + Greedy Sequential Residual Validator."""

    def __init__(
        self,
        *,
        work_dir: Path,
        scale: str,
        genesis_dir: Path,
        eval_pool_dir: Path,
        chain_client: StreamChainClient,
        r2_pub: StreamR2Publisher,
        site_pub: Optional[SiteDashboardPublisher],
        keypair: Any,
        carryover_stream_db: Optional[Path] = None,
        submission_window_blocks: int = DEFAULT_SUBMISSION_WINDOW_BLOCKS,
        num_gpus: int = 8,
        enable_live_weights: bool = True,
        public_base_url: str = DEFAULT_R2_PUBLIC_URL,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir = self.work_dir / "staging"
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = self.work_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.scale = scale
        self.model_config = get_config(scale)
        self.genesis_dir = Path(genesis_dir)
        self.eval_pool_dir = Path(eval_pool_dir)
        self.eval_pool = EvalPoolReader(self.eval_pool_dir)
        self.tokenizer = _load_tokenizer(self.genesis_dir)

        self.chain = chain_client
        self.r2_pub = r2_pub
        self.site_pub = site_pub
        self.keypair = keypair
        self.submission_window_blocks = int(submission_window_blocks)
        self.num_gpus = int(num_gpus)
        self.enable_live_weights = bool(enable_live_weights)
        self.public_base_url = str(public_base_url).rstrip("/")

        self.db = SyncStateDB(self.work_dir / "sync_state.db")
        if carryover_stream_db is not None and Path(carryover_stream_db).is_file():
            n_imp = self.db.import_stream_carryover(carryover_stream_db, source_run="run-0005")
            if n_imp > 0:
                logger.warning("Imported %d Run 5 carryover score rows from %s", n_imp, carryover_stream_db)

        self._last_presigned_ts = 0.0
        self._last_dashboard_ts = 0.0
        self._last_weights_ts = 0.0
        self._last_weights_block = 0
        self._eval_status: dict[str, Any] = {"phase": "idle"}
        self.gpu_pool: Optional[SyncGpuPool] = None

    def _ensure_epoch_initialized(self) -> dict[str, Any]:
        ep = self.db.get_latest_epoch()
        if ep is not None:
            return ep
        now_block = int(self.chain.current_block())
        ep = self.db.open_epoch(
            epoch=0,
            open_block=now_block,
            close_block=now_block + self.submission_window_blocks,
            base_checkpoint_prefix=GENESIS_CHECKPOINT_PREFIX,
            base_checkpoint_local_dir=str(self.genesis_dir),
        )
        self.db.set_meta("last_scanned_block", str(now_block - 1))
        self.db.set_meta("run_id", RUN_ID)
        self.db.set_meta("run_start_block", str(now_block))
        self.db.set_meta("run_start_time", utc_now_iso())
        logger.warning(
            "Initialized %s Epoch 0: open_block=%d close_block=%d base=%s",
            RUN_ID,
            ep["open_block"],
            ep["close_block"],
            ep["base_checkpoint_prefix"],
        )
        return ep

    def _publish_runs_index(self, run_start_block: int, run_start_time: str) -> None:
        if self.r2_pub.public_store is None:
            return
        try:
            existing = self.r2_pub.public_store.get_json(STREAM_RUNS_INDEX_KEY) or {}
        except Exception:
            existing = {}
        runs_list = list(existing.get("runs") or [])
        now_iso = utc_now_iso()
        found_r6 = False
        for r in runs_list:
            if r.get("id") == "run-0005" and r.get("status") != "archived":
                r["status"] = "archived"
                r["end_block"] = int(run_start_block)
                r["end_time"] = now_iso
            if r.get("id") == RUN_ID:
                r["status"] = "live"
                found_r6 = True
                cfg = r.get("config")
                if isinstance(cfg, dict):
                    cfg["format"] = "teu2-any-or-lora-safetensors"
                    cfg["update_policy"] = "unrestricted_v1"
                    for k in ("chunk_size", "max_k_per_chunk", "min_tensor_coverage"):
                        cfg.pop(k, None)
        if not found_r6:
            runs_list.append(
                {
                    "id": RUN_ID,
                    "status": "live",
                    "mode": "sync_residual",
                    "start_block": int(run_start_block),
                    "end_block": None,
                    "start_time": run_start_time,
                    "end_time": None,
                    "config": {
                        "mode": "sync_residual",
                        "format": "teu2-any-or-lora-safetensors",
                        "update_policy": "unrestricted_v1",
                        "norm_cap_ratio": None,
                        "submission_window_blocks": self.submission_window_blocks,
                        "eval_seqs_split_a": DEFAULT_EVAL_SEQS,
                        "eval_seqs_split_b": DEFAULT_EVAL_SEQS,
                        "eval_seq_len": DEFAULT_EVAL_SEQ_LEN,
                        "max_update_bytes": DEFAULT_MAX_UPDATE_BYTES,
                        "checkpoint_prefix": GENESIS_CHECKPOINT_PREFIX,
                        "scoring": {
                            "rule": "greedy_sequential_residual",
                            "screen_alphas": list(SCREEN_ALPHAS),
                            "line_search_alphas": list(LINE_SEARCH_ALPHAS),
                            "credit": "max(0, mean_B - 2*SE_B)",
                            "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
                            "pay_carryover": True,
                        },
                    },
                    "data_prefix": f"sync/{RUN_ID}/",
                }
            )
        payload = {
            "schema_version": 1,
            "updated_at_utc": now_iso,
            "current": RUN_ID,
            "runs": runs_list,
        }
        self.r2_pub.publish_json(STREAM_RUNS_INDEX_KEY, payload)

    def _refresh_presigned(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_presigned_ts) < DEFAULT_PRESIGNED_REFRESH_SECONDS:
            return
        try:
            mg = self.chain.fetch_metagraph(force=force)
            hotkeys_by_uid = {int(uid): str(hk) for uid, hk in mg.hotkeys.items()}
            manifest = self.r2_pub.publish_presigned_manifest(
                hotkeys_by_uid,
                slots_per_uid=DEFAULT_PRESIGNED_SLOTS_PER_UID,
                ttl_seconds=DEFAULT_PRESIGNED_TTL_SECONDS,
                max_bytes=DEFAULT_MAX_UPDATE_BYTES,
            )
            if manifest is not None and self.r2_pub.public_store is not None:
                self.r2_pub.publish_json(SYNC_PRESIGNED_KEY, manifest)
            self._last_presigned_ts = now
            logger.warning("Published presigned manifest for %d UIDs", len(hotkeys_by_uid))
        except Exception as exc:
            logger.warning("Presigned manifest refresh failed: %s", exc)

    def _publish_latest_manifest(self, current_epoch: dict[str, Any], current_block: int) -> None:
        if self.r2_pub.public_store is None:
            return
        prefix = str(current_epoch["base_checkpoint_prefix"]).strip("/")
        base_url = f"{self.public_base_url}/{prefix}"
        payload = {
            "schema_version": 2,
            "run_id": RUN_ID,
            "mode": "sync_residual",
            "updated_at_utc": utc_now_iso(),
            "current_block": int(current_block),
            "epoch": int(current_epoch["epoch"]),
            "status": str(current_epoch["status"]),
            "open_block": int(current_epoch["open_block"]),
            "close_block": int(current_epoch["close_block"]),
            "blocks_remaining": max(0, int(current_epoch["close_block"]) - int(current_block)),
            "submission_window_blocks": self.submission_window_blocks,
            "base_checkpoint_prefix": prefix,
            "base_checkpoint_url": base_url,
            "base_checkpoint_manifest_url": f"{base_url}/checkpoint_manifest.json",
            "presigned_manifest_url": f"{self.public_base_url}/{STREAM_PRESIGNED_MANIFEST_KEY}",
            "sync_presigned_manifest_url": f"{self.public_base_url}/{SYNC_PRESIGNED_KEY}",
            "commit_prefix": "m1s:1:",
            "channel": DEFAULT_CHANNEL,
            "netuid": DEFAULT_NETUID,
            "format": {
                "wire": ["TEU2", "lora_safetensors"],
                "update_policy": "unrestricted_v1",
                "teu2": "any supported index_mode/dtype/sparsity, any non-empty subset of canonical tensors",
                "lora_safetensors": "base_model.model.<module>.lora_A.weight [r,in] + .lora_B.weight [out,r] (or <param>.lora_A/.lora_B); additive delta.<param>, <param>.delta or <param>; scale = lora_alpha/r from metadata, else 1.0",
                "norm_cap_ratio": None,
                "max_update_bytes": DEFAULT_MAX_UPDATE_BYTES,
            },
            "eval": {
                "method": "greedy_sequential_residual",
                "split_a_seqs": DEFAULT_EVAL_SEQS,
                "split_b_seqs": DEFAULT_EVAL_SEQS,
                "seq_len": DEFAULT_EVAL_SEQ_LEN,
                "screen_alphas": list(SCREEN_ALPHAS),
                "line_search_alphas": list(LINE_SEARCH_ALPHAS),
                "credit_rule": "max(0, mean_B - 2*SE_B)",
                "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
            },
        }
        self.r2_pub.publish_json(SYNC_LATEST_KEY, payload)

    def _publish_epochs_jsonl(self) -> None:
        if self.r2_pub.public_store is None:
            return
        epochs = self.db.list_epochs(limit=500)
        lines = []
        for ep in epochs:
            subs = self.db.list_submissions(epoch=int(ep["epoch"]))
            rec = dict(ep)
            rec["submissions"] = [
                {
                    k: s[k]
                    for k in (
                        "epoch",
                        "block_number",
                        "extrinsic_index",
                        "uid",
                        "hotkey",
                        "sha256_hex",
                        "object_key",
                        "commit_timestamp_utc",
                        "update_bytes",
                        "status",
                        "reject_reason",
                        "screen_alpha",
                        "screen_gain_a",
                        "line_alpha",
                        "loss_a_before",
                        "loss_a_after",
                        "loss_b_before",
                        "loss_b_after",
                        "delta_loss_b",
                        "se_b",
                        "credit",
                        "rank_order",
                        "eval_seconds",
                        "evaluated_at_utc",
                    )
                }
                for s in subs
            ]
            lines.append(json.dumps(rec, separators=(",", ":")))
        body = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        tmp = self.work_dir / "epochs.jsonl"
        tmp.write_bytes(body)
        self.r2_pub.public_store.upload_file(
            tmp,
            SYNC_EPOCHS_JSONL_KEY,
            content_type="application/x-ndjson",
            cache_control="no-cache, must-revalidate",
        )

    def _publish_dashboard(self, current_epoch: dict[str, Any], current_block: int, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_dashboard_ts) < 15.0:
            return
        try:
            mg = self.chain.fetch_metagraph()
            pay_events = self.db.get_all_pay_events()
            scores, weights = compute_sync_decayed_weights(
                pay_events,
                mg.hotkey_to_uid,
                current_block=current_block,
            )
            epochs = self.db.list_epochs(limit=200)
            all_subs = self.db.list_submissions()
            sub_counts: dict[str, int] = {}
            for s in all_subs:
                if s["status"] in ("accepted", "discarded", "screened_out"):
                    hk = str(s["hotkey"])
                    sub_counts[hk] = sub_counts.get(hk, 0) + 1

            miners_list = []
            seen_hk = set()
            for hk, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
                uid = mg.hotkey_to_uid.get(hk)
                if uid is None:
                    continue
                seen_hk.add(hk)
                miners_list.append(
                    {
                        "uid": int(uid),
                        "hotkey": hk,
                        "decayed_score": round(float(sc), 8),
                        "weight": round(float(weights.get(int(uid), 0.0)), 8),
                        "submissions_scored": int(sub_counts.get(hk, 0)),
                    }
                )
            for s in all_subs:
                hk = str(s["hotkey"])
                if hk not in seen_hk and hk in mg.hotkey_to_uid:
                    seen_hk.add(hk)
                    miners_list.append(
                        {
                            "uid": int(mg.hotkey_to_uid[hk]),
                            "hotkey": hk,
                            "decayed_score": 0.0,
                            "weight": 0.0,
                            "submissions_scored": int(sub_counts.get(hk, 0)),
                        }
                    )

            cur_subs = [s for s in all_subs if int(s["epoch"]) == int(current_epoch["epoch"])]
            valid_staged = sum(1 for s in cur_subs if s["status"] == "valid")
            pending_staged = sum(1 for s in cur_subs if s["status"] == "pending")

            eval_epochs = [e for e in epochs if e.get("final_loss_b") is not None]
            latest_loss = eval_epochs[-1]["final_loss_b"] if eval_epochs else None
            latest_bpb = eval_epochs[-1]["final_bpb_b"] if eval_epochs else None

            payload = {
                "schema_version": 2,
                "mode": "sync_residual",
                "run_id": RUN_ID,
                "updated_at_utc": utc_now_iso(),
                "network": {
                    "netuid": DEFAULT_NETUID,
                    "mecid": DEFAULT_MECID,
                    "channel": DEFAULT_CHANNEL,
                    "current_block": int(current_block),
                    "last_scanned_block": int(self.db.get_meta("last_scanned_block") or current_block),
                },
                "sync": {
                    "epoch": int(current_epoch["epoch"]),
                    "status": str(current_epoch["status"]),
                    "open_block": int(current_epoch["open_block"]),
                    "close_block": int(current_epoch["close_block"]),
                    "blocks_remaining": max(0, int(current_epoch["close_block"]) - int(current_block)),
                    "submission_window_blocks": self.submission_window_blocks,
                    "base_checkpoint_prefix": str(current_epoch["base_checkpoint_prefix"]),
                    "valid_submissions_staged": valid_staged,
                    "pending_submissions_staged": pending_staged,
                    "total_epochs_completed": len(eval_epochs),
                    "latest_loss_b": latest_loss,
                    "latest_bpb_b": latest_bpb,
                    "eval_progress": dict(self._eval_status),
                    "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
                },
                "epochs": [
                    {
                        k: e[k]
                        for k in (
                            "epoch",
                            "open_block",
                            "close_block",
                            "status",
                            "base_checkpoint_prefix",
                            "merged_checkpoint_prefix",
                            "baseline_loss_a",
                            "baseline_loss_b",
                            "baseline_bpb_b",
                            "final_loss_a",
                            "final_loss_b",
                            "final_bpb_b",
                            "eval_seqs_a",
                            "eval_seqs_b",
                            "eval_tokens_b",
                            "total_submissions",
                            "valid_submissions",
                            "accepted_submissions",
                            "opened_at_utc",
                            "closed_at_utc",
                            "evaluated_at_utc",
                            "published_at_utc",
                        )
                    }
                    for e in epochs[-50:]
                ],
                "recent_submissions": [
                    {
                        k: s[k]
                        for k in (
                            "epoch",
                            "block_number",
                            "extrinsic_index",
                            "uid",
                            "hotkey",
                            "sha256_hex",
                            "object_key",
                            "commit_timestamp_utc",
                            "update_bytes",
                            "status",
                            "reject_reason",
                            "screen_alpha",
                            "screen_gain_a",
                            "line_alpha",
                            "loss_a_before",
                            "loss_a_after",
                            "loss_b_before",
                            "loss_b_after",
                            "delta_loss_b",
                            "se_b",
                            "credit",
                            "rank_order",
                            "eval_seconds",
                            "evaluated_at_utc",
                        )
                    }
                    for s in all_subs[-100:]
                ],
                "miners": miners_list,
            }

            if self.site_pub is not None:
                self.site_pub.publish(payload)
            self._publish_latest_manifest(current_epoch, current_block)
            self._last_dashboard_ts = now
        except Exception as exc:
            logger.warning("Dashboard publish failed: %s", exc)

    def _maybe_submit_weights(self, current_block: int, force: bool = False) -> None:
        if not self.enable_live_weights:
            return
        now = time.monotonic()
        if not force and (now - self._last_weights_ts) < 1200.0 and (current_block - self._last_weights_block) < 100:
            return
        try:
            hotkey = str(self.keypair.ss58_address)
            wait_blocks, _ = self.chain.weights_rate_limit_wait_blocks(hotkey)
            if wait_blocks > 0:
                logger.info("Weights rate limit active (%d blocks remaining)", wait_blocks)
                return
            mg = self.chain.fetch_metagraph(force=True)
            pay_events = self.db.get_all_pay_events()
            scores, weights = compute_sync_decayed_weights(
                pay_events,
                mg.hotkey_to_uid,
                current_block=current_block,
            )
            res = self.chain.set_normalized_weights(
                keypair=self.keypair,
                normalized_weights=weights,
                burn_uid=BURN_UID,
                version_key=6,
                use_mechanism_weights=False,
                dry_run=False,
                wait_for_inclusion=True,
                wait_for_finalization=False,
            )
            self._last_weights_ts = now
            self._last_weights_block = current_block
            top5 = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:5]
            logger.warning(
                "Submitted weights at block %d (%d UIDs, top5=%s): %s",
                current_block,
                len(weights),
                [(u, round(w, 4)) for u, w in top5],
                res,
            )
        except Exception as exc:
            logger.warning("Weight submission failed: %s", exc)

    def _scan_and_stage_commits(self, current_epoch: dict[str, Any], current_block: int) -> None:
        epoch_id = int(current_epoch["epoch"])
        open_block = int(current_epoch["open_block"])
        close_block = int(current_epoch["close_block"])
        last_scanned = int(self.db.get_meta("last_scanned_block") or (open_block - 1))
        safe_tip = min(current_block - 1, close_block)

        if safe_tip > last_scanned:
            mg = self.chain.fetch_metagraph()
            for blk in range(last_scanned + 1, safe_tip + 1):
                commits = self.chain.scan_block(blk)
                for c in commits:
                    if blk < open_block or blk > close_block:
                        continue
                    uid = mg.hotkey_to_uid.get(c.hotkey)
                    if uid is None:
                        continue
                    inserted = self.db.insert_submission(
                        epoch=epoch_id,
                        block_number=int(c.block_number),
                        extrinsic_index=int(c.extrinsic_index),
                        uid=int(uid),
                        hotkey=str(c.hotkey),
                        sha256_hex=str(c.sha256_hex),
                        object_key=str(c.object_key),
                        commit_timestamp_utc=str(c.commit_timestamp_utc),
                    )
                    if inserted:
                        logger.warning(
                            "Epoch %d: observed commit block=%d idx=%d uid=%d key=%s",
                            epoch_id,
                            c.block_number,
                            c.extrinsic_index,
                            uid,
                            c.object_key,
                        )
                self.db.set_meta("last_scanned_block", str(blk))

        pending = self.db.list_submissions(epoch=epoch_id, status="pending")
        for sub in pending:
            self._download_and_validate_one(sub)

    def _download_and_validate_one(self, sub: Mapping[str, Any]) -> None:
        ep = int(sub["epoch"])
        blk = int(sub["block_number"])
        ext = int(sub["extrinsic_index"])
        key = str(sub["object_key"])
        expected_sha = str(sub["sha256_hex"]).lower()
        reason = commit_slot_reject_reason(int(sub["uid"]), key)
        if reason is None and self.db.has_earlier_commit_with_sha(expected_sha, blk, ext):
            reason = "duplicate_sha256"
        if reason is not None:
            logger.warning("Rejected ep=%d uid=%d key=%s: %s", ep, sub["uid"], key, reason)
            self.db.update_submission(ep, blk, ext, status="rejected", reject_reason=reason)
            return
        dest = self.staging_dir / f"ep{ep:04d}_b{blk}_i{ext}_{expected_sha[:12]}.teu"

        try:
            self.r2_pub.download_submission(key, dest, max_bytes=DEFAULT_MAX_UPDATE_BYTES)
        except Exception as exc:
            logger.warning("Download failed for ep=%d uid=%d key=%s: %s", ep, sub["uid"], key, exc)
            self.db.update_submission(ep, blk, ext, status="rejected", reject_reason=f"download_failed:{type(exc).__name__}")
            return

        size_bytes = dest.stat().st_size
        actual_sha = sha256_file(dest).lower()
        if actual_sha != expected_sha:
            dest.unlink(missing_ok=True)
            self.db.update_submission(
                ep, blk, ext, update_bytes=size_bytes, status="rejected", reject_reason="sha256_mismatch"
            )
            return

        ok, reason, stats = validate_sync_update(
            dest,
            self.model_config,
            max_update_bytes=DEFAULT_MAX_UPDATE_BYTES,
        )
        if not ok:
            dest.unlink(missing_ok=True)
            logger.warning("Rejected ep=%d uid=%d: %s (%s)", ep, sub["uid"], reason, stats)
            self.db.update_submission(
                ep, blk, ext, update_bytes=size_bytes, status="rejected", reject_reason=str(reason or "invalid_teu2")
            )
            return

        logger.warning(
            "Validated ep=%d uid=%d format=%s size=%.1f MB tensors=%s",
            ep,
            sub["uid"],
            stats.get("format"),
            size_bytes / (1024 * 1024),
            stats.get("nonzero_tensors"),
        )
        self.db.update_submission(
            ep,
            blk,
            ext,
            update_bytes=size_bytes,
            status="valid",
            local_path=str(dest),
        )

    def _upload_checkpoint_dir(self, local_dir: Path, r2_prefix: str) -> str:
        if self.r2_pub.public_store is None:
            return ""
        prefix = r2_prefix.strip("/")
        files = sorted(p for p in local_dir.iterdir() if p.is_file())

        def _up(p: Path) -> None:
            ct = "application/json; charset=utf-8" if p.suffix == ".json" else "application/octet-stream"
            self.r2_pub.public_store.upload_file(  # type: ignore[union-attr]
                p,
                f"{prefix}/{p.name}",
                content_type=ct,
                cache_control="public, max-age=31536000, immutable" if p.suffix == ".safetensors" else "no-cache, must-revalidate",
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_up, files))

        manifest_path = local_dir / "checkpoint_manifest.json"
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            return str(m.get("checkpoint_sha256") or sha256_file(manifest_path))
        return ""

    def _prune_old_local_checkpoints(self, keep_last: int = 2) -> None:
        dirs = sorted(
            (p for p in self.checkpoints_dir.iterdir() if p.is_dir() and p.name.startswith("epoch_")),
            key=lambda p: p.name,
        )
        for old in dirs[:-keep_last]:
            shutil.rmtree(old, ignore_errors=True)

    def _evaluate_and_close_epoch(self, ep: dict[str, Any], current_block: int) -> dict[str, Any]:
        assert self.gpu_pool is not None
        epoch_id = int(ep["epoch"])
        close_block = int(ep["close_block"])
        close_block_hash = str(self.chain.get_block_hash(close_block))
        eval_seed = _derive_epoch_eval_seed(epoch_id, close_block_hash)

        self.db.update_epoch(
            epoch_id,
            status="evaluating",
            close_block_hash=close_block_hash,
            eval_seed=str(eval_seed),
            closed_at_utc=utc_now_iso(),
        )
        self._eval_status = {"phase": "baseline", "epoch": epoch_id}
        self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

        all_subs = self.db.list_submissions(epoch=epoch_id)
        valid_subs = [s for s in all_subs if s["status"] == "valid"]
        latest_by_hk: dict[str, dict[str, Any]] = {}
        for s in valid_subs:
            hk = str(s["hotkey"])
            if hk in latest_by_hk:
                prev = latest_by_hk[hk]
                self.db.update_submission(
                    epoch_id,
                    int(prev["block_number"]),
                    int(prev["extrinsic_index"]),
                    status="rejected",
                    reject_reason="superseded_in_epoch",
                )
            latest_by_hk[hk] = s
        dedup_valid = list(latest_by_hk.values())

        all_rows, _ = self.eval_pool.sample_batch(
            seed=eval_seed,
            epoch=epoch_id,
            batch_idx=0,
            n_seqs=DEFAULT_EVAL_SEQS * 2,
            seq_len=DEFAULT_EVAL_SEQ_LEN,
        )
        seqs_a = all_rows[:DEFAULT_EVAL_SEQS]
        seqs_b = all_rows[DEFAULT_EVAL_SEQS:]

        logger.warning(
            "Epoch %d closed at block %d (%s): evaluating %d valid submissions (%d total)",
            epoch_id,
            close_block,
            close_block_hash[:12],
            len(dedup_valid),
            len(all_subs),
        )

        base_res = self.gpu_pool.eval_base(seqs_a, seqs_b)
        L_A0 = float(base_res["loss_a"])
        L_B0 = float(base_res["loss_b"])
        bpb_B0 = _compute_bpb(L_B0, seqs_b, self.tokenizer)
        ell_B = np.array(base_res["per_seq_b"], dtype=np.float64)
        tokens_b = int(base_res["tokens_b"])

        logger.warning(
            "Epoch %d baseline: L_A0=%.5f L_B0=%.5f BPB_B0=%.5f (%.1fs)",
            epoch_id,
            L_A0,
            L_B0,
            bpb_B0,
            base_res.get("seconds", 0.0),
        )

        L_A = L_A0
        L_B = L_B0
        accepted_count = 0

        if dedup_valid:
            self._eval_status = {
                "phase": "screening",
                "epoch": epoch_id,
                "candidates": len(dedup_valid),
            }
            self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

            # Alpha-major order: with one submission per GPU, each GPU screens all
            # SCREEN_ALPHAS of the same file, so the decoded delta is reused.
            screen_trials = []
            for a in SCREEN_ALPHAS:
                for idx, s in enumerate(dedup_valid):
                    screen_trials.append((str(s["local_path"]), float(a), (idx, float(a))))
            screen_results = self.gpu_pool.eval_trials_parallel(screen_trials, seqs_a)

            best_screen: dict[int, tuple[float, float]] = {}
            for (idx, a), res in screen_results:
                gain = L_A0 - float(res["mean_loss"])
                if idx not in best_screen or gain > best_screen[idx][0]:
                    best_screen[idx] = (gain, a)

            survivors: list[tuple[float, float, dict[str, Any]]] = []
            for idx, s in enumerate(dedup_valid):
                gain, a = best_screen.get(idx, (-1e9, 1.0))
                if gain > 0.0:
                    survivors.append((gain, a, s))
                else:
                    self.db.update_submission(
                        epoch_id,
                        int(s["block_number"]),
                        int(s["extrinsic_index"]),
                        status="screened_out",
                        screen_alpha=a,
                        screen_gain_a=gain,
                        credit=0.0,
                        evaluated_at_utc=utc_now_iso(),
                    )
            survivors.sort(key=lambda t: t[0], reverse=True)
            logger.warning(
                "Epoch %d screen complete: %d/%d survivors",
                epoch_id,
                len(survivors),
                len(dedup_valid),
            )

            for rank, (scr_gain, scr_alpha, s) in enumerate(survivors, start=1):
                t_sub = time.monotonic()
                blk = int(s["block_number"])
                ext = int(s["extrinsic_index"])
                path = str(s["local_path"])
                self._eval_status = {
                    "phase": "greedy_residual",
                    "epoch": epoch_id,
                    "rank": rank,
                    "total_survivors": len(survivors),
                    "uid": int(s["uid"]),
                }
                self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

                grid_trials = [(path, float(a), float(a)) for a in LINE_SEARCH_ALPHAS]
                grid_res = self.gpu_pool.eval_trials_parallel(grid_trials, seqs_a)
                best_a, best_r = min(grid_res, key=lambda kv: float(kv[1]["mean_loss"]))
                best_la = float(best_r["mean_loss"])
                best_gpu = int(best_r["gpu_id"])
                best_gpu_overwritten = False

                if best_a == LINE_SEARCH_ALPHAS[-1] and best_la < L_A:
                    dbl_trials = [(path, float(a), float(a)) for a in LINE_SEARCH_DOUBLE_ALPHAS]
                    dbl_res = self.gpu_pool.eval_trials_parallel(dbl_trials, seqs_a)
                    da, dr = min(dbl_res, key=lambda kv: float(kv[1]["mean_loss"]))
                    if float(dr["mean_loss"]) < best_la:
                        best_a = da
                        best_la = float(dr["mean_loss"])
                        best_gpu = int(dr["gpu_id"])
                    elif best_gpu in {int(r["gpu_id"]) for _, r in dbl_res}:
                        best_gpu_overwritten = True

                if best_la >= L_A:
                    self.db.update_submission(
                        epoch_id,
                        blk,
                        ext,
                        status="discarded",
                        screen_alpha=scr_alpha,
                        screen_gain_a=scr_gain,
                        line_alpha=0.0,
                        loss_a_before=L_A,
                        loss_a_after=best_la,
                        loss_b_before=L_B,
                        loss_b_after=L_B,
                        delta_loss_b=0.0,
                        se_b=0.0,
                        credit=0.0,
                        rank_order=rank,
                        eval_seconds=round(time.monotonic() - t_sub, 2),
                        evaluated_at_utc=utc_now_iso(),
                    )
                    logger.warning(
                        "Epoch %d rank %d uid=%d: no Split-A gain (best_la=%.5f >= L_A=%.5f), discarded",
                        epoch_id,
                        rank,
                        s["uid"],
                        best_la,
                        L_A,
                    )
                    continue

                if best_gpu_overwritten:
                    res_b = self.gpu_pool.eval_trials_parallel([(path, best_a, best_a)], seqs_b)[0][1]
                else:
                    res_b = self.gpu_pool.eval_loaded(best_gpu, seqs_b)
                ell_B_new = np.array(res_b["per_seq"], dtype=np.float64)
                d = ell_B - ell_B_new
                mu = float(np.mean(d))
                se = float(np.std(d, ddof=1) / math.sqrt(max(1, len(d)))) if len(d) > 1 else 0.0
                cred = compute_credit(mu, se)
                new_lb = float(res_b["mean_loss"])

                if cred > 0.0:
                    self.gpu_pool.commit_delta_all(path, best_a)
                    prev_la, prev_lb = L_A, L_B
                    L_A = best_la
                    L_B = new_lb
                    ell_B = ell_B_new
                    accepted_count += 1
                    self.db.update_submission(
                        epoch_id,
                        blk,
                        ext,
                        status="accepted",
                        screen_alpha=scr_alpha,
                        screen_gain_a=scr_gain,
                        line_alpha=best_a,
                        loss_a_before=prev_la,
                        loss_a_after=L_A,
                        loss_b_before=prev_lb,
                        loss_b_after=L_B,
                        delta_loss_b=mu,
                        se_b=se,
                        credit=cred,
                        rank_order=rank,
                        eval_seconds=round(time.monotonic() - t_sub, 2),
                        evaluated_at_utc=utc_now_iso(),
                    )
                    logger.warning(
                        "Epoch %d rank %d uid=%d ACCEPTED: alpha*=%.2f dB=+%.5f SE=%.5f credit=%.5f L_B=%.5f",
                        epoch_id,
                        rank,
                        s["uid"],
                        best_a,
                        mu,
                        se,
                        cred,
                        L_B,
                    )
                else:
                    self.db.update_submission(
                        epoch_id,
                        blk,
                        ext,
                        status="discarded",
                        screen_alpha=scr_alpha,
                        screen_gain_a=scr_gain,
                        line_alpha=best_a,
                        loss_a_before=L_A,
                        loss_a_after=best_la,
                        loss_b_before=L_B,
                        loss_b_after=new_lb,
                        delta_loss_b=mu,
                        se_b=se,
                        credit=0.0,
                        rank_order=rank,
                        eval_seconds=round(time.monotonic() - t_sub, 2),
                        evaluated_at_utc=utc_now_iso(),
                    )
                    logger.warning(
                        "Epoch %d rank %d uid=%d DISCARDED (failed 2*SE): alpha*=%.2f dB=%.5f SE=%.5f",
                        epoch_id,
                        rank,
                        s["uid"],
                        best_a,
                        mu,
                        se,
                    )

        final_bpb_b = _compute_bpb(L_B, seqs_b, self.tokenizer)

        if accepted_count > 0:
            self._eval_status = {"phase": "publishing_checkpoint", "epoch": epoch_id}
            self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]
            ckpt_prefix = f"checkpoints/{RUN_ID}/epoch_{epoch_id:04d}"
            ckpt_dir = self.checkpoints_dir / f"epoch_{epoch_id:04d}"
            self.gpu_pool.save_checkpoint(
                ckpt_dir,
                tokenizer_dir=self.genesis_dir,
                epoch=epoch_id,
                prefix=ckpt_prefix,
            )
            ckpt_sha = self._upload_checkpoint_dir(ckpt_dir, ckpt_prefix)
            next_base_prefix = ckpt_prefix
            next_base_local = str(ckpt_dir)
            self._prune_old_local_checkpoints(keep_last=2)
        else:
            ckpt_prefix = str(ep["base_checkpoint_prefix"])
            ckpt_sha = GENESIS_CHECKPOINT_SHA256 if epoch_id == 0 else str(ep.get("merged_checkpoint_sha256") or "")
            next_base_prefix = str(ep["base_checkpoint_prefix"])
            next_base_local = str(ep["base_checkpoint_local_dir"])

        for s in all_subs:
            lp = s.get("local_path")
            if lp:
                Path(lp).unlink(missing_ok=True)
        prune_decompressed_teu2_cache()

        now_iso = utc_now_iso()
        self.db.update_epoch(
            epoch_id,
            status="published",
            merged_checkpoint_prefix=ckpt_prefix,
            merged_checkpoint_sha256=ckpt_sha,
            merged_checkpoint_local_dir=next_base_local,
            baseline_loss_a=L_A0,
            baseline_loss_b=L_B0,
            baseline_bpb_b=bpb_B0,
            final_loss_a=L_A,
            final_loss_b=L_B,
            final_bpb_b=final_bpb_b,
            eval_seqs_a=DEFAULT_EVAL_SEQS,
            eval_seqs_b=DEFAULT_EVAL_SEQS,
            eval_tokens_b=tokens_b,
            total_submissions=len(all_subs),
            valid_submissions=len(dedup_valid),
            accepted_submissions=accepted_count,
            evaluated_at_utc=now_iso,
            published_at_utc=now_iso,
        )

        ep_final = self.db.get_epoch(epoch_id)
        if self.r2_pub.public_store is not None and ep_final is not None:
            self.r2_pub.publish_json(f"sync/{RUN_ID}/epochs/epoch_{epoch_id:04d}.json", ep_final)
        self._publish_epochs_jsonl()

        now_block = int(self.chain.current_block())
        next_ep = self.db.open_epoch(
            epoch=epoch_id + 1,
            open_block=now_block,
            close_block=now_block + self.submission_window_blocks,
            base_checkpoint_prefix=next_base_prefix,
            base_checkpoint_local_dir=next_base_local,
        )
        self.db.set_meta("last_scanned_block", str(now_block - 1))
        self._eval_status = {"phase": "open", "epoch": epoch_id + 1}

        logger.warning(
            "Epoch %d PUBLISHED (L_B: %.5f -> %.5f, accepted=%d/%d). Opened Epoch %d [%d..%d]",
            epoch_id,
            L_B0,
            L_B,
            accepted_count,
            len(dedup_valid),
            next_ep["epoch"],
            next_ep["open_block"],
            next_ep["close_block"],
        )

        self._publish_dashboard(next_ep, now_block, force=True)
        self._maybe_submit_weights(now_block, force=True)
        return next_ep

    def run_forever(self) -> None:
        ep = self._ensure_epoch_initialized()
        start_blk = int(self.db.get_meta("run_start_block") or ep["open_block"])
        start_time = str(self.db.get_meta("run_start_time") or ep["opened_at_utc"])
        self._publish_runs_index(start_blk, start_time)
        self._refresh_presigned(force=True)

        self.gpu_pool = SyncGpuPool(
            self.scale,
            ep["base_checkpoint_local_dir"],
            num_gpus=self.num_gpus,
        )
        self.gpu_pool.start()
        self._eval_status = {"phase": "open", "epoch": int(ep["epoch"])}

        now_block = int(self.chain.current_block())
        self._publish_epochs_jsonl()
        self._publish_dashboard(ep, now_block, force=True)
        self._maybe_submit_weights(now_block, force=True)

        try:
            while True:
                try:
                    ep = self.db.get_latest_epoch()
                    assert ep is not None
                    now_block = int(self.chain.current_block())
                    self._refresh_presigned(force=False)
                    self._scan_and_stage_commits(ep, now_block)

                    if ep["status"] in ("open", "evaluating") and now_block >= int(ep["close_block"]) + 1:
                        ep = self._evaluate_and_close_epoch(ep, now_block)
                    else:
                        self._publish_dashboard(ep, now_block, force=False)
                        self._maybe_submit_weights(now_block, force=False)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    logger.exception("Sync validator loop error: %s", exc)
                time.sleep(6.0)
        finally:
            if self.gpu_pool is not None:
                self.gpu_pool.stop()
            self.db.close()
