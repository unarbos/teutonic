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
import sqlite3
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
from teutonic_m1.sync import banzhaf, loo
from teutonic_m1.sync.early_manifests import EarlyManifestPublisher
from teutonic_m1.sync.fisher import DEFAULT_FISHER_REL_RIDGE, solve_fisher_merge
from teutonic_m1.sync.updates import (
    RUN8_MAX_LORA_RANK,
    RUN8_MAX_UPDATE_BYTES,
    validate_sync_update,
)
from teutonic_m1.sync.gpu_worker import SyncGpuPool
from teutonic_m1.sync.state_db import SyncStateDB, compute_credit, utc_now_iso

logger = logging.getLogger(__name__)

RUN_ID = "run-0008"
DEFAULT_SUBMISSION_WINDOW_BLOCKS = 150
FISHER_LINE_SEARCH_ALPHAS: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
ALL_LINE_SEARCH_ALPHAS: tuple[float, ...] = (0.0,) + FISHER_LINE_SEARCH_ALPHAS

SYNC_LATEST_KEY = f"sync/{RUN_ID}/latest.json"
SYNC_TOP_LATEST_KEY = "sync/latest.json"
SYNC_EPOCHS_JSONL_KEY = f"sync/{RUN_ID}/epochs.jsonl"
SYNC_PRESIGNED_KEY = f"sync/{RUN_ID}/presigned/manifest.json"


def _derive_epoch_eval_seed(epoch: int, close_block_hash: str, run_id: str = RUN_ID) -> int:
    h = hashlib.sha256(
        f"teutonic:{run_id}:epoch:{int(epoch)}:{str(close_block_hash).lower()}".encode("utf-8")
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
    """SN3 Run 8 Sync LoRA-64 BF16 + Token-Level Fisher Merge + Split-B Banzhaf Validator."""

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
        run_id: str = RUN_ID,
        genesis_checkpoint_prefix: str = GENESIS_CHECKPOINT_PREFIX,
        max_update_bytes: int = RUN8_MAX_UPDATE_BYTES,
        max_lora_rank: int = RUN8_MAX_LORA_RANK,
        carryover_stream_db: Optional[Path] = None,
        submission_window_blocks: int = DEFAULT_SUBMISSION_WINDOW_BLOCKS,
        num_gpus: int = 8,
        enable_live_weights: bool = True,
        public_base_url: str = DEFAULT_R2_PUBLIC_URL,
    ) -> None:
        self.run_id = str(run_id)
        self.genesis_checkpoint_prefix = str(genesis_checkpoint_prefix).strip("/")
        self.max_update_bytes = int(max_update_bytes)
        self.max_lora_rank = int(max_lora_rank)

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
            cpath = Path(carryover_stream_db)
            is_sync_db = False
            try:
                _c = sqlite3.connect(f"file:{cpath}?mode=ro", uri=True, timeout=10.0)
                try:
                    is_sync_db = (
                        _c.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sync_submissions'"
                        ).fetchone()
                        is not None
                    )
                finally:
                    _c.close()
            except Exception:
                is_sync_db = False
            if is_sync_db:
                n_imp = self.db.import_sync_carryover(cpath, source_run=None)
                if n_imp > 0:
                    logger.warning("Imported %d sync carryover score rows from %s", n_imp, cpath)
            else:
                n_imp = self.db.import_stream_carryover(cpath, source_run="run-0005")
                if n_imp > 0:
                    logger.warning("Imported %d stream carryover score rows from %s", n_imp, cpath)

        self._last_presigned_ts = 0.0
        self._last_dashboard_ts = 0.0
        self._last_weights_ts = 0.0
        self._last_weights_block = 0
        self._eval_status: dict[str, Any] = {"phase": "idle"}
        self.gpu_pool: Optional[SyncGpuPool] = None
        self._early: Optional[EarlyManifestPublisher] = None
        self._early_latest_args: Optional[tuple[dict[str, Any], int]] = None

    @property
    def _run_id(self) -> str:
        return str(getattr(self, "run_id", RUN_ID))

    @property
    def _is_run10(self) -> bool:
        return self._run_id >= "run-0010"

    @property
    def _is_run9(self) -> bool:
        return self._run_id == "run-0009"

    def _get_loo_meta(self, epoch: int) -> Optional[str]:
        v2 = self.db.get_meta(f"{loo.RUN10_META_KEY_PREFIX}:{epoch}")
        if v2 is not None:
            return v2
        return self.db.get_meta(f"loo:{epoch}")

    def _set_loo_meta(self, epoch: int, audit: dict[str, Any]) -> None:
        self.db.set_meta(f"{loo.RUN10_META_KEY_PREFIX}:{epoch}", json.dumps(audit))

    def _credit_rule(self, epoch: int, loo_audit: Optional[dict[str, Any]] = None) -> str:
        if self._is_run10:
            audit_obj = loo_audit
            if audit_obj is None and getattr(self, "db", None) is not None:
                raw = self._get_loo_meta(epoch)
                if raw:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            audit_obj = parsed
                    except Exception:
                        audit_obj = None
            if isinstance(audit_obj, dict) and audit_obj.get("schema") == loo.RUN10_LOO_SCHEMA_V1:
                return loo.RUN10_CREDIT_RULE_V1
            return loo.RUN10_CREDIT_RULE
        if self._is_run9:
            return banzhaf.RUN9_CREDIT_RULE
        return banzhaf.credit_rule(epoch)

    @property
    def _genesis_prefix(self) -> str:
        return str(getattr(self, "genesis_checkpoint_prefix", GENESIS_CHECKPOINT_PREFIX)).strip("/")

    @property
    def _max_update_bytes(self) -> int:
        return int(getattr(self, "max_update_bytes", RUN8_MAX_UPDATE_BYTES))

    @property
    def _max_lora_rank(self) -> int:
        return int(getattr(self, "max_lora_rank", RUN8_MAX_LORA_RANK))

    @property
    def _sync_latest_key(self) -> str:
        return f"sync/{self._run_id}/latest.json"

    @property
    def _sync_epochs_jsonl_key(self) -> str:
        return f"sync/{self._run_id}/epochs.jsonl"

    @property
    def _sync_presigned_key(self) -> str:
        return f"sync/{self._run_id}/presigned/manifest.json"

    def _ensure_epoch_initialized(self) -> dict[str, Any]:
        ep = self.db.get_latest_epoch()
        if ep is not None:
            return ep
        now_block = int(self.chain.current_block())
        ep = self.db.open_epoch(
            epoch=0,
            open_block=now_block,
            close_block=now_block + self.submission_window_blocks,
            base_checkpoint_prefix=self._genesis_prefix,
            base_checkpoint_local_dir=str(self.genesis_dir),
        )
        self.db.set_meta("last_scanned_block", str(now_block - 1))
        self.db.set_meta("run_id", self._run_id)
        self.db.set_meta("run_start_block", str(now_block))
        self.db.set_meta("run_start_time", utc_now_iso())
        logger.warning(
            "Initialized %s Epoch 0: open_block=%d close_block=%d base=%s",
            self._run_id,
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
        found_cur = False
        run_id = self._run_id
        for r in runs_list:
            if r.get("id") != run_id and r.get("status") == "live":
                r["status"] = "archived"
                r["end_block"] = int(run_start_block)
                r["end_time"] = now_iso
            if r.get("id") == run_id:
                r["status"] = "live"
                found_cur = True
                cfg = r.get("config")
                if isinstance(cfg, dict):
                    cfg["format"] = "lora-bf16-safetensors"
                    cfg["update_policy"] = "lora_r64_bf16_v1"
                    cfg["max_lora_rank"] = self._max_lora_rank
                    cfg["max_update_bytes"] = self._max_update_bytes
                    for k in ("chunk_size", "max_k_per_chunk", "min_tensor_coverage"):
                        cfg.pop(k, None)
        if not found_cur:
            runs_list.append(
                {
                    "id": run_id,
                    "status": "live",
                    "mode": "sync_residual",
                    "start_block": int(run_start_block),
                    "end_block": None,
                    "start_time": run_start_time,
                    "end_time": None,
                    "config": {
                        "mode": "sync_residual",
                        "format": "lora-bf16-safetensors",
                        "update_policy": "lora_r64_bf16_v1",
                        "max_lora_rank": self._max_lora_rank,
                        "norm_cap_ratio": None,
                        "submission_window_blocks": self.submission_window_blocks,
                        "eval_seqs_split_a": DEFAULT_EVAL_SEQS,
                        "eval_seqs_split_b": DEFAULT_EVAL_SEQS,
                        "eval_seq_len": DEFAULT_EVAL_SEQ_LEN,
                        "max_update_bytes": self._max_update_bytes,
                        "checkpoint_prefix": self._genesis_prefix,
                        "scoring": {
                            "rule": "token_fisher_gram_nnls",
                            "rel_ridge": DEFAULT_FISHER_REL_RIDGE,
                            "split_a_screen": False,
                            "split_b_veto": False,
                            "line_search_alphas": list(ALL_LINE_SEARCH_ALPHAS),
                            "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
                            "pay_carryover": True,
                        },
                    },
                    "data_prefix": f"sync/{run_id}/",
                }
            )
        for run in runs_list:
            if run.get("id") == run_id:
                cfg = run.setdefault("config", {})
                scoring = cfg.setdefault("scoring", {})
                if self._is_run10:
                    cfg["eval_seqs_split_a"] = loo.RUN10_EVAL_SEQS
                    cfg["eval_seq_len_split_a"] = loo.RUN10_EVAL_SEQ_LEN
                    cfg["eval_seqs_split_b"] = loo.RUN10_SPLIT_B_SEQS
                    cfg["eval_seq_len_split_b"] = loo.RUN10_SPLIT_B_SEQ_LEN
                    cfg["eval_seq_len"] = loo.RUN10_EVAL_SEQ_LEN
                    scoring.clear()
                    scoring.update(
                        rule="loo_contribution_weighted_lora_merge",
                        credit=loo.RUN10_CREDIT_RULE,
                        banzhaf=False,
                        fisher=False,
                        alpha_search=False,
                        split_a_screen=False,
                        split_b_veto=False,
                        loo_split="split_a",
                        loo_schema=loo.RUN10_LOO_SCHEMA,
                        coalition_rule=loo.RUN10_COALITION_RULE,
                        loo_z=loo.RUN10_Z,
                        loo_gain_scale=loo.RUN10_GAIN_SCALE,
                        cancellation_screen=True,
                        effective_duplicate_screen=True,
                        pay_half_life_blocks=DEFAULT_PAY_HALF_LIFE_BLOCKS,
                        pay_carryover=True,
                    )
                elif self._is_run9:
                    scoring.clear()
                    scoring.update(
                        rule="banzhaf_contribution_weighted_lora_merge",
                        credit=banzhaf.RUN9_CREDIT_RULE,
                        fisher=False,
                        alpha_search=False,
                        split_a_screen=False,
                        split_b_veto=False,
                        banzhaf_split="split_a",
                        coalition_rule="uniform_average_1_over_size",
                        banzhaf_exact_limit=banzhaf.EXACT_LIMIT,
                        banzhaf_z=banzhaf.RUN9_Z,
                        banzhaf_gain_scale=banzhaf.RUN9_GAIN_SCALE,
                        empty_row_correction_above_exact_limit=True,
                        pay_half_life_blocks=DEFAULT_PAY_HALF_LIFE_BLOCKS,
                        pay_carryover=True,
                    )
                else:
                    scoring.update(
                        credit=banzhaf.CREDIT_RULE,
                        banzhaf_from_epoch=banzhaf.FIRST_EPOCH,
                        banzhaf_all_valid_from_epoch=banzhaf.ALL_VALID_FIRST_EPOCH,
                        epoch_credit_cap=banzhaf.EPOCH_CREDIT_CAP,
                        split_a_screen=False,
                        split_b_veto=False,
                        line_search_alphas=list(ALL_LINE_SEARCH_ALPHAS),
                    )
        payload = {
            "schema_version": 1,
            "updated_at_utc": now_iso,
            "current": run_id,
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
                max_bytes=self._max_update_bytes,
            )
            if manifest is not None and self.r2_pub.public_store is not None:
                self.r2_pub.publish_json(self._sync_presigned_key, manifest)
            self._last_presigned_ts = now
            logger.warning("Published presigned manifest for %d UIDs", len(hotkeys_by_uid))
        except Exception as exc:
            logger.warning("Presigned manifest refresh failed: %s", exc)

    def _publish_latest_manifest(self, current_epoch: dict[str, Any], current_block: int) -> None:
        self._early_latest_args = (current_epoch, int(current_block))
        if self.r2_pub.public_store is None:
            return
        prefix = str(current_epoch["base_checkpoint_prefix"]).strip("/")
        base_url = f"{self.public_base_url}/{prefix}"
        payload = {
            "schema_version": 2,
            "run_id": self._run_id,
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
            "sync_presigned_manifest_url": f"{self.public_base_url}/{self._sync_presigned_key}",
            "epochs_jsonl_url": f"{self.public_base_url}/{self._sync_epochs_jsonl_key}",
            **self._early_manifest_pointers(),
            "commit_prefix": "m1s:1:",
            "channel": DEFAULT_CHANNEL,
            "netuid": DEFAULT_NETUID,
            "format": {
                "wire": ["lora_safetensors"],
                "dtype": "bf16",
                "max_lora_rank": self._max_lora_rank,
                "update_policy": "lora_r64_bf16_v1",
                "lora_safetensors": "BF16 safetensors only: rank <= 64 LoRA pairs for large 2D matrices (no TEU2, no dense large-matrix deltas); direct BF16 deltas allowed only for small normalization, loop-modulation, and reinjection parameters; scale = lora_alpha/r from metadata, else 1.0",
                "norm_cap_ratio": None,
                "max_update_bytes": self._max_update_bytes,
            },
            "eval": (
                {
                    "method": "loo_contribution_weighted_lora_merge",
                    "split_a_seqs": loo.RUN10_EVAL_SEQS,
                    "split_a_seq_len": loo.RUN10_EVAL_SEQ_LEN,
                    "split_b_seqs": loo.RUN10_SPLIT_B_SEQS,
                    "split_b_seq_len": loo.RUN10_SPLIT_B_SEQ_LEN,
                    "seq_len": loo.RUN10_EVAL_SEQ_LEN,
                    "banzhaf": False,
                    "fisher": False,
                    "alpha_search": False,
                    "split_a_screen": False,
                    "split_b_veto": False,
                    "loo_split": "split_a",
                    "loo_schema": loo.RUN10_LOO_SCHEMA,
                    "coalition_rule": loo.RUN10_COALITION_RULE,
                    "loo_z": loo.RUN10_Z,
                    "loo_gain_scale": loo.RUN10_GAIN_SCALE,
                    "cancellation_screen": True,
                    "effective_duplicate_screen": True,
                    "credit_rule": self._credit_rule(int(current_epoch["epoch"])),
                    "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
                }
                if self._is_run10
                else {
                    "method": "banzhaf_contribution_weighted_lora_merge",
                    "split_a_seqs": DEFAULT_EVAL_SEQS,
                    "split_b_seqs": DEFAULT_EVAL_SEQS,
                    "seq_len": DEFAULT_EVAL_SEQ_LEN,
                    "fisher": False,
                    "alpha_search": False,
                    "split_a_screen": False,
                    "split_b_veto": False,
                    "banzhaf_split": "split_a",
                    "coalition_rule": "uniform_average_1_over_size",
                    "banzhaf_exact_limit": banzhaf.EXACT_LIMIT,
                    "banzhaf_z": banzhaf.RUN9_Z,
                    "banzhaf_gain_scale": banzhaf.RUN9_GAIN_SCALE,
                    "empty_row_correction_above_exact_limit": True,
                    "credit_rule": self._credit_rule(int(current_epoch["epoch"])),
                    "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
                }
                if self._is_run9
                else {
                    "method": "token_fisher_gram_nnls",
                    "split_a_seqs": DEFAULT_EVAL_SEQS,
                    "split_b_seqs": DEFAULT_EVAL_SEQS,
                    "seq_len": DEFAULT_EVAL_SEQ_LEN,
                    "rel_ridge": DEFAULT_FISHER_REL_RIDGE,
                    "split_a_screen": False,
                    "split_b_veto": False,
                    "line_search_alphas": list(ALL_LINE_SEARCH_ALPHAS),
                    "credit_rule": self._credit_rule(int(current_epoch["epoch"])),
                    "banzhaf_from_epoch": banzhaf.FIRST_EPOCH,
                    "banzhaf_all_valid_from_epoch": banzhaf.ALL_VALID_FIRST_EPOCH,
                    "epoch_credit_cap": banzhaf.EPOCH_CREDIT_CAP,
                    "banzhaf_exact_limit": banzhaf.EXACT_LIMIT,
                    "pay_half_life_blocks": DEFAULT_PAY_HALF_LIFE_BLOCKS,
                }
            ),
        }
        self.r2_pub.publish_json(self._sync_latest_key, payload)
        self.r2_pub.publish_json(SYNC_TOP_LATEST_KEY, payload)

    def _early_manifest_pointers(self) -> dict[str, Any]:
        if not self._is_run10 or getattr(self, "db", None) is None:
            return {}
        try:
            raw = self.db.get_meta("run10_early_manifests")
            cur = json.loads(raw) if raw else {}
        except Exception:
            cur = {}
        if not isinstance(cur, dict) or "epoch" not in cur:
            return {}
        out: dict[str, Any] = {"early_manifests_epoch": int(cur["epoch"])}
        for field in ("provisional_manifest_url", "weights_manifest_url"):
            if cur.get(field):
                out[field] = str(cur[field])
        return out

    def _early_publisher(self) -> EarlyManifestPublisher:
        pub = getattr(self, "_early", None)
        if pub is None:
            pub = EarlyManifestPublisher(
                run_id=self._run_id,
                work_dir=self.work_dir,
                r2_pub=self.r2_pub,
                db=self.db,
                refresh_latest=self._refresh_latest_for_early,
            )
            self._early = pub
        return pub

    def _refresh_latest_for_early(self) -> None:
        args = getattr(self, "_early_latest_args", None)
        if args is None:
            return
        try:
            ep = self.db.get_latest_epoch() or args[0]
            self._publish_latest_manifest(ep, int(args[1]))
        except Exception as exc:
            logger.warning("latest.json refresh for early manifests failed (continuing): %s", exc)

    def _early_weights(
        self,
        epoch_id: int,
        close_block: int,
        ep: Mapping[str, Any],
        active_subs: Sequence[Mapping[str, Any]],
        weights: Optional[Sequence[float]],
        hold_reason: Optional[str],
    ) -> None:
        """Publish epoch_XXXX_weights.json in the background right after LOO. Never raises."""
        try:
            wmap: dict[tuple[int, int], float] = {}
            if weights is not None:
                for sub, w in zip(active_subs, weights):
                    wmap[(int(sub["block_number"]), int(sub["extrinsic_index"]))] = float(w)
            else:
                for sub in active_subs:
                    wmap[(int(sub["block_number"]), int(sub["extrinsic_index"]))] = 0.0
            self._early_publisher().publish_weights(
                epoch=epoch_id,
                close_block=close_block,
                base_checkpoint_prefix=str(ep["base_checkpoint_prefix"]),
                all_subs=self.db.list_submissions(epoch=epoch_id),
                weights_by_key=wmap,
                hold_reason=hold_reason,
            )
        except Exception as exc:
            logger.warning("Epoch %d weights manifest not started (continuing): %s", epoch_id, exc)

    def _publish_epochs_jsonl(self) -> None:
        if self.r2_pub.public_store is None:
            return
        epochs = self.db.list_epochs(limit=500)
        lines = []
        for ep in epochs:
            subs = self.db.list_submissions(epoch=int(ep["epoch"]))
            rec = dict(ep)
            rec["credit_rule"] = self._credit_rule(int(ep["epoch"]))
            loo_audit = self._get_loo_meta(int(ep["epoch"]))
            if loo_audit and ep["status"] == "published":
                audit_obj = json.loads(loo_audit)
                rec["loo"] = audit_obj
                cand_b = audit_obj.get("candidate_split_b") if isinstance(audit_obj, dict) else None
                if isinstance(cand_b, dict) and cand_b.get("committed") is False and cand_b.get("reason"):
                    rec["hold_reason"] = str(cand_b["reason"])
            audit = self.db.get_meta(f"banzhaf:{ep['epoch']}")
            if audit and ep["status"] == "published":
                audit_obj = json.loads(audit)
                rec["banzhaf"] = audit_obj
                cand_b = audit_obj.get("candidate_split_b") if isinstance(audit_obj, dict) else None
                if isinstance(cand_b, dict) and cand_b.get("committed") is False and cand_b.get("reason"):
                    rec["hold_reason"] = str(cand_b["reason"])
            rec["submissions"] = [
                {
                    k: s.get(k)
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
                        "fisher_weight",
                        "fisher_share",
                        "banzhaf_raw",
                        "banzhaf_share",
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
            self._sync_epochs_jsonl_key,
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
                "run_id": self._run_id,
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
                    "credit_rule": self._credit_rule(int(current_epoch["epoch"])),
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
                            "fisher_weight",
                            "fisher_share",
                            "banzhaf_raw",
                            "banzhaf_share",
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
        scan_started = time.monotonic()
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
        # Preserve all validation and ownership checks. Use only the newest
        # successful upload for each hotkey in this scan to warm the CPU cache.
        staged: dict[str, Path] = {}
        for sub in pending:
            path = self._download_and_validate_one(sub)
            if path is not None:
                staged[str(sub["hotkey"])] = path

        if (
            staged and self._run_id == "run-0010" and self.gpu_pool is not None
            and os.environ.get("TEUTONIC_RUN10_PREFETCH") == "1"
            and current_epoch["status"] == "open" and close_block - current_block >= 3
        ):
            # Retain at least two blocks of slack. Never queue stale work on
            # catch-up scans that took a long time to download the submissions.
            deadline = scan_started + 12.0
            for path in staged.values():
                if time.monotonic() >= deadline:
                    break
                self.gpu_pool.prefetch_lora(epoch_id, path, deadline)

    def _download_and_validate_one(self, sub: Mapping[str, Any]) -> Optional[Path]:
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
            self.r2_pub.download_submission(key, dest, max_bytes=self._max_update_bytes)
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
            max_update_bytes=self._max_update_bytes,
            max_lora_rank=self._max_lora_rank,
            allow_teu2=False,
            bf16_only=True,
            small_params_only_for_direct_deltas=True,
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
        return dest

    def _upload_checkpoint_file(self, path: Path, prefix: str) -> None:
        store = self.r2_pub.public_store
        if store is None:
            raise RuntimeError("Missing public checkpoint store")
        store.upload_file(
            path,
            f"{prefix}/{path.name}",
            content_type="application/json; charset=utf-8" if path.suffix == ".json" else "application/octet-stream",
            cache_control="public, max-age=31536000, immutable" if path.suffix == ".safetensors"
            else "no-cache, must-revalidate",
        )

    def _save_streaming_checkpoint(self, local_dir: Path, prefix: str, epoch: int) -> str:
        """Start uploading completed shards during export, publish the manifest last."""
        assert self.gpu_pool is not None
        started = time.monotonic()

        def finish_upload(path: Path) -> None:
            # The FP32 merge has already committed. A transient store failure
            # must retry just the object, never re-enter the epoch scoring loop.
            delay = 2
            while True:
                try:
                    self._upload_checkpoint_file(path, prefix)
                    return
                except Exception:
                    logger.exception("Checkpoint upload failed for %s, retry in %ds", path.name, delay)
                    time.sleep(delay)
                    delay = min(delay * 2, 60)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            uploads: dict[str, concurrent.futures.Future] = {}

            def on_shard(name: str) -> None:
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError("Invalid shard name")
                if name not in uploads:
                    uploads[name] = pool.submit(self._upload_checkpoint_file, local_dir / name, prefix)

            manifest = self.gpu_pool.save_checkpoint(
                local_dir, tokenizer_dir=self.genesis_dir, epoch=epoch, prefix=prefix, on_shard=on_shard,
            )
            saved = time.monotonic()
            manifest_path = local_dir / "checkpoint_manifest.json"
            if manifest != json.loads(manifest_path.read_text(encoding="utf-8")) or manifest["prefix"] != prefix:
                raise RuntimeError("Checkpoint manifest disagrees with export")
            names = {entry["path"] for entry in manifest["files"]}
            if not names or not uploads.keys() <= names or len(names) != len(manifest["files"]) or len(names) != manifest["file_count"]:
                raise RuntimeError("Inconsistent checkpoint file list")
            for entry in manifest["files"]:
                name = entry["path"]
                path = local_dir / name
                if (Path(name).name != name or name == manifest_path.name
                        or not path.is_file() or path.stat().st_size != entry["size"]):
                    raise RuntimeError(f"Invalid or incomplete checkpoint file: {name}")
                if name not in uploads:
                    uploads[name] = pool.submit(self._upload_checkpoint_file, path, prefix)
            for name, future in uploads.items():
                try:
                    future.result()
                except Exception:
                    logger.exception("Retrying checkpoint file %s after export", name)
                    finish_upload(local_dir / name)

        finish_upload(manifest_path)
        logger.warning(
            "Epoch %d checkpoint export=%.2fs remaining upload=%.2fs total=%.2fs",
            epoch, saved - started, time.monotonic() - saved, time.monotonic() - started,
        )
        return str(manifest["checkpoint_sha256"])

    def _upload_checkpoint_dir(self, local_dir: Path, r2_prefix: str) -> str:
        if self.r2_pub.public_store is None:
            return ""
        prefix = r2_prefix.strip("/")
        files = sorted(p for p in local_dir.iterdir() if p.is_file())

        def _up(p: Path) -> None:
            self._upload_checkpoint_file(p, prefix)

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
        eval_seed = _derive_epoch_eval_seed(epoch_id, close_block_hash, run_id=self._run_id)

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

        if self._is_run10:
            seqs_a, seq_ids_a = self.eval_pool.sample_batch(
                seed=eval_seed,
                epoch=epoch_id,
                batch_idx=0,
                n_seqs=loo.RUN10_EVAL_SEQS,
                seq_len=loo.RUN10_EVAL_SEQ_LEN,
            )
            seqs_b, seq_ids_b = self.eval_pool.sample_batch(
                seed=eval_seed,
                epoch=epoch_id,
                batch_idx=1,
                n_seqs=loo.RUN10_SPLIT_B_SEQS,
                seq_len=loo.RUN10_SPLIT_B_SEQ_LEN,
            )
        else:
            all_rows, all_ids = self.eval_pool.sample_batch(
                seed=eval_seed,
                epoch=epoch_id,
                batch_idx=0,
                n_seqs=DEFAULT_EVAL_SEQS * 2,
                seq_len=DEFAULT_EVAL_SEQ_LEN,
            )
            seqs_a = all_rows[:DEFAULT_EVAL_SEQS]
            seqs_b = all_rows[DEFAULT_EVAL_SEQS:]
            seq_ids_a = list(all_ids[:DEFAULT_EVAL_SEQS]) if all_ids else []
            seq_ids_b = list(all_ids[DEFAULT_EVAL_SEQS:]) if all_ids else []

        logger.warning(
            "Epoch %d closed at block %d (%s): evaluating %d valid submissions (%d total)",
            epoch_id,
            close_block,
            close_block_hash[:12],
            len(dedup_valid),
            len(all_subs),
        )

        if self._is_run10 and hasattr(self.gpu_pool, "eval_base_parallel"):
            base_res = self.gpu_pool.eval_base_parallel(seqs_a, seqs_b)
        else:
            base_res = self.gpu_pool.eval_base(seqs_a, seqs_b)
        L_A0 = float(base_res["loss_a"])
        L_B0 = float(base_res["loss_b"])
        bpb_B0 = _compute_bpb(L_B0, seqs_b, self.tokenizer)
        ell_A0 = np.array(base_res["per_seq_a"], dtype=np.float64)
        tok_A0 = np.asarray(base_res["per_tok_a"], dtype=np.float64)
        ell_B0 = np.array(base_res["per_seq_b"], dtype=np.float64)
        tokens_b = int(base_res["tokens_b"])

        logger.warning(
            "Epoch %d baseline: L_A0=%.5f L_B0=%.5f BPB_B0=%.5f N_tok_A=%d (%.1fs)",
            epoch_id,
            L_A0,
            L_B0,
            bpb_B0,
            int(tok_A0.size),
            base_res.get("seconds", 0.0),
        )

        L_A = L_A0
        L_B = L_B0
        accepted_count = 0

        if self._is_run10 and not dedup_valid:
            try:
                early = self._early_publisher()
                early.start_provisional(
                    epoch=epoch_id,
                    close_block=close_block,
                    base_checkpoint_prefix=str(ep["base_checkpoint_prefix"]),
                    valid_subs=[],
                )
                early.publish_weights(
                    epoch=epoch_id,
                    close_block=close_block,
                    base_checkpoint_prefix=str(ep["base_checkpoint_prefix"]),
                    all_subs=self.db.list_submissions(epoch=epoch_id),
                    weights_by_key={},
                    hold_reason="no_valid_submissions",
                )
            except Exception as exc:
                logger.warning("Epoch %d early manifests not started (continuing): %s", epoch_id, exc)

        if dedup_valid and self._is_run10:
            t_eval_start = time.monotonic()
            shard_all = os.environ.get("TEUTONIC_RUN10_SHARD_EVAL") == "1"
            shard_candidate = shard_all or os.environ.get("TEUTONIC_RUN10_SHARD_CANDIDATE") == "1"
            shard_loo = shard_all or os.environ.get("TEUTONIC_RUN10_SHARD_LOO") == "1"
            self._eval_status = {
                "phase": "loo_screening",
                "epoch": epoch_id,
                "candidates": len(dedup_valid),
            }
            self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

            dedup_valid.sort(key=lambda s: (int(s["block_number"]), int(s["extrinsic_index"]), int(s["uid"])))
            overflow_kept: list[dict[str, Any]] = []
            for s in dedup_valid:
                ok_ov, reason_ov, _stats_ov = validate_sync_update(
                    str(s["local_path"]),
                    self.model_config,
                    max_update_bytes=self._max_update_bytes,
                    max_lora_rank=self._max_lora_rank,
                    allow_teu2=False,
                    bf16_only=True,
                    small_params_only_for_direct_deltas=True,
                )
                if ok_ov:
                    overflow_kept.append(s)
                    continue
                self.db.update_submission(
                    epoch_id,
                    int(s["block_number"]),
                    int(s["extrinsic_index"]),
                    status="rejected",
                    reject_reason=str(reason_ov or "invalid_lora"),
                    credit=0.0,
                )
                logger.warning(
                    "Epoch %d uid=%d REJECTED before LOO (Run 10 overflow screen): %s",
                    epoch_id,
                    s["uid"],
                    reason_ov,
                )
            dedup_valid = overflow_kept
            screen_reasons = loo.screen_run10_submissions(
                [str(s["local_path"]) for s in dedup_valid],
                [int(s["uid"]) for s in dedup_valid],
                self.model_config,
                commit_orders=[(int(s["block_number"]), int(s["extrinsic_index"])) for s in dedup_valid],
            )
            screened_out_map: dict[str, str] = {}
            active_subs: list[dict[str, Any]] = []
            for idx, s in enumerate(dedup_valid):
                if idx in screen_reasons:
                    reason = screen_reasons[idx]
                    screened_out_map[str(int(s["uid"]))] = reason
                    self.db.update_submission(
                        epoch_id,
                        int(s["block_number"]),
                        int(s["extrinsic_index"]),
                        status="screened_out",
                        reject_reason=reason,
                        screen_alpha=None,
                        screen_gain_a=None,
                        line_alpha=0.0,
                        loss_a_before=L_A0,
                        loss_a_after=L_A0,
                        loss_b_before=L_B0,
                        loss_b_after=L_B0,
                        delta_loss_b=0.0,
                        se_b=0.0,
                        credit=0.0,
                        fisher_weight=None,
                        fisher_share=None,
                        banzhaf_raw=None,
                        banzhaf_share=None,
                        evaluated_at_utc=utc_now_iso(),
                    )
                    logger.warning("Epoch %d uid=%d SCREENED OUT (Run 10): %s", epoch_id, s["uid"], reason)
                else:
                    active_subs.append(s)

            # Close is final (scanned through close_block) and the batch is validated and screened:
            # copy the valid files to public storage and publish the provisional 1/N manifest in the background.
            try:
                self._early_publisher().start_provisional(
                    epoch=epoch_id,
                    close_block=close_block,
                    base_checkpoint_prefix=str(ep["base_checkpoint_prefix"]),
                    valid_subs=active_subs,
                )
            except Exception as exc:
                logger.warning("Epoch %d provisional manifest not started (continuing): %s", epoch_id, exc)

            if not active_subs:
                total_eval_s = round(time.monotonic() - t_eval_start, 2)
                audit = {
                    "schema": loo.RUN10_LOO_SCHEMA,
                    "method": "exact_paired_loo",
                    "split": "split_a",
                    "coalition_rule": loo.RUN10_COALITION_RULE,
                    "gain_scale": float(loo.RUN10_GAIN_SCALE),
                    "z": float(loo.RUN10_Z),
                    "seed": int(eval_seed),
                    "n_seqs": int(len(ell_A0)),
                    "seq_len": int(loo.RUN10_EVAL_SEQ_LEN),
                    "seq_ids_a": [int(x) for x in seq_ids_a],
                    "split_b_n_seqs": int(len(ell_B0)),
                    "split_b_seq_len": int(loo.RUN10_SPLIT_B_SEQ_LEN),
                    "seq_ids_b": [int(x) for x in seq_ids_b],
                    "uids": [],
                    "screened_out": screened_out_map,
                    "base_loss_a": [float(x) for x in ell_A0],
                    "status": "all_screened_out",
                    "candidate_split_b": {
                        "committed": False,
                        "reason": "all_screened_out",
                        "base_mean_loss": L_B0,
                        "candidate_mean_loss": L_B0,
                        "delta_loss_b": 0.0,
                        "se_b": 0.0,
                    },
                }
                self._set_loo_meta(epoch_id, audit)
                logger.warning("Epoch %d Run 10: all %d submissions screened out; holding base", epoch_id, len(dedup_valid))
                self._early_weights(epoch_id, close_block, ep, [], None, "all_screened_out")
            else:
                self._eval_status = {
                    "phase": "loo_eval",
                    "epoch": epoch_id,
                    "candidates": len(active_subs),
                    "screened_out": len(screened_out_map),
                }
                self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

                t_loo = time.monotonic()
                eval_subsets = (
                    self.gpu_pool.eval_loo_parallel if shard_loo else self.gpu_pool.eval_subsets_parallel
                )
                uids_list = [int(s["uid"]) for s in active_subs]
                res10 = None
                nonfinite_loo_exc: Optional[loo.NonFiniteLooLossError] = None
                try:
                    res10 = loo.evaluate_run10_loo(
                        [str(s["local_path"]) for s in active_subs],
                        eval_seed,
                        ell_A0,
                        lambda jobs, a: eval_subsets(jobs, a, seqs_a),
                        uids=uids_list,
                        seq_ids_a=seq_ids_a,
                        seq_len=loo.RUN10_EVAL_SEQ_LEN,
                    )
                except loo.NonFiniteLooLossError as exc:
                    nonfinite_loo_exc = exc

                # Backstop: if the coalition is nonfinite, drop only files that fail the
                # overflow screen and rescore the rest, instead of zeroing the whole epoch.
                if nonfinite_loo_exc is not None and len(active_subs) > 1:
                    kept_bs: list[dict[str, Any]] = []
                    dropped_bs = 0
                    for s in active_subs:
                        ok_bs, reason_bs, _ = validate_sync_update(
                            str(s["local_path"]),
                            self.model_config,
                            max_update_bytes=self._max_update_bytes,
                            max_lora_rank=self._max_lora_rank,
                            allow_teu2=False,
                            bf16_only=True,
                            small_params_only_for_direct_deltas=True,
                        )
                        if ok_bs:
                            kept_bs.append(s)
                        else:
                            dropped_bs += 1
                            screened_out_map[str(int(s["uid"]))] = f"fp32_overflow_backstop:{reason_bs}"
                            self.db.update_submission(
                                epoch_id,
                                int(s["block_number"]),
                                int(s["extrinsic_index"]),
                                status="rejected",
                                reject_reason=str(reason_bs or "invalid_lora"),
                                credit=0.0,
                            )
                            logger.warning("Epoch %d uid=%d DROPPED by merge backstop: %s", epoch_id, s["uid"], reason_bs)
                    if dropped_bs and kept_bs:
                        active_subs = kept_bs
                        uids_list = [int(s["uid"]) for s in active_subs]
                        nonfinite_loo_exc = None
                        res10 = None
                        try:
                            res10 = loo.evaluate_run10_loo(
                                [str(s["local_path"]) for s in active_subs],
                                eval_seed,
                                ell_A0,
                                lambda jobs, a: eval_subsets(jobs, a, seqs_a),
                                uids=uids_list,
                                seq_ids_a=seq_ids_a,
                                seq_len=loo.RUN10_EVAL_SEQ_LEN,
                            )
                        except loo.NonFiniteLooLossError as exc:
                            nonfinite_loo_exc = exc

                # Single-culprit LOO recovery: if full coalition is nonfinite and EXACTLY ONE
                # LOO omission restores finite loss, reject that sole culprit (nonfinite_contribution)
                # and rerun LOO on the remaining survivors instead of zeroing the epoch.
                culprit_recovery_audit: Optional[dict[str, Any]] = None
                if (
                    nonfinite_loo_exc is not None
                    and len(active_subs) > 1
                    and len(nonfinite_loo_exc.finite_omission_indices) == 1
                ):
                    c_idx = int(nonfinite_loo_exc.finite_omission_indices[0])
                    culprit = active_subs[c_idx]
                    culprit_uid = int(culprit["uid"])
                    screened_out_map[str(culprit_uid)] = "nonfinite_contribution"
                    self.db.update_submission(
                        epoch_id,
                        int(culprit["block_number"]),
                        int(culprit["extrinsic_index"]),
                        status="rejected",
                        reject_reason="nonfinite_contribution",
                        credit=0.0,
                    )
                    logger.warning(
                        "Epoch %d uid=%d REJECTED (nonfinite_contribution: sole omission restoring finite Split-A LOO loss); rerunning LOO on %d survivors",
                        epoch_id,
                        culprit_uid,
                        len(active_subs) - 1,
                    )
                    culprit_recovery_audit = {
                        "rejected_uid": culprit_uid,
                        "reject_reason": "nonfinite_contribution",
                        "initial_diagnostics": nonfinite_loo_exc.diagnostics,
                    }
                    active_subs = [s for i, s in enumerate(active_subs) if i != c_idx]
                    uids_list = [int(s["uid"]) for s in active_subs]
                    nonfinite_loo_exc = None
                    res10 = None
                    try:
                        res10 = loo.evaluate_run10_loo(
                            [str(s["local_path"]) for s in active_subs],
                            eval_seed,
                            ell_A0,
                            lambda jobs, a: eval_subsets(jobs, a, seqs_a),
                            uids=uids_list,
                            seq_ids_a=seq_ids_a,
                            seq_len=loo.RUN10_EVAL_SEQ_LEN,
                        )
                    except loo.NonFiniteLooLossError as exc:
                        nonfinite_loo_exc = exc

                if nonfinite_loo_exc is not None or res10 is None:
                    total_eval_s = round(time.monotonic() - t_eval_start, 2)
                    audit = {
                        "schema": loo.RUN10_LOO_SCHEMA,
                        "method": "exact_paired_loo",
                        "split": "split_a",
                        "coalition_rule": loo.RUN10_COALITION_RULE,
                        "gain_scale": float(loo.RUN10_GAIN_SCALE),
                        "z": float(loo.RUN10_Z),
                        "seed": int(eval_seed),
                        "n_seqs": int(len(ell_A0)),
                        "seq_len": int(loo.RUN10_EVAL_SEQ_LEN),
                        "seq_ids_a": [int(x) for x in seq_ids_a],
                        "split_b_n_seqs": int(len(ell_B0)),
                        "split_b_seq_len": int(loo.RUN10_SPLIT_B_SEQ_LEN),
                        "seq_ids_b": [int(x) for x in seq_ids_b],
                        "uids": uids_list,
                        "screened_out": screened_out_map,
                        "base_loss_a": [float(x) for x in ell_A0],
                        "status": "nonfinite_coalition_loss",
                        "reason": str(nonfinite_loo_exc),
                        "failed_label": nonfinite_loo_exc.label if nonfinite_loo_exc is not None else None,
                        "nonfinite_diagnostics": nonfinite_loo_exc.diagnostics if nonfinite_loo_exc is not None else None,
                        **(
                            {"nonfinite_culprit_recovery": culprit_recovery_audit}
                            if culprit_recovery_audit is not None
                            else {}
                        ),
                        "candidate_split_b": {
                            "committed": False,
                            "reason": "nonfinite_coalition_loss",
                            "detail": str(nonfinite_loo_exc),
                            "base_mean_loss": L_B0,
                            "candidate_mean_loss": L_B0,
                            "delta_loss_b": 0.0,
                            "se_b": 0.0,
                        },
                    }
                    self._set_loo_meta(epoch_id, audit)
                    for k, s in enumerate(active_subs):
                        self.db.update_submission(
                            epoch_id,
                            int(s["block_number"]),
                            int(s["extrinsic_index"]),
                            status="discarded",
                            reject_reason="nonfinite_coalition_loss",
                            screen_alpha=None,
                            screen_gain_a=None,
                            line_alpha=0.0,
                            loss_a_before=L_A0,
                            loss_a_after=L_A0,
                            loss_b_before=L_B0,
                            loss_b_after=L_B0,
                            delta_loss_b=0.0,
                            se_b=0.0,
                            credit=0.0,
                            fisher_weight=None,
                            fisher_share=None,
                            banzhaf_raw=None,
                            banzhaf_share=None,
                            rank_order=k + 1,
                            eval_seconds=total_eval_s,
                            evaluated_at_utc=utc_now_iso(),
                        )
                    logger.error(
                        "Epoch %d Run 10: nonfinite Split-A LOO loss (%s); holding base, awarding zero, and advancing epoch",
                        epoch_id,
                        nonfinite_loo_exc,
                    )
                    self._early_weights(epoch_id, close_block, ep, active_subs, None, "nonfinite_coalition_loss")
                else:
                    audit = dict(res10.audit)
                    audit["split_b_n_seqs"] = int(len(ell_B0))
                    audit["split_b_seq_len"] = int(loo.RUN10_SPLIT_B_SEQ_LEN)
                    audit["seq_ids_b"] = [int(x) for x in seq_ids_b]
                    audit["screened_out"] = screened_out_map
                    if culprit_recovery_audit is not None:
                        audit["nonfinite_culprit_recovery"] = culprit_recovery_audit

                    weighted_paths = [
                        (str(s["local_path"]), float(w))
                        for s, w in zip(active_subs, res10.w)
                        if float(w) > 0.0
                    ]
                    logger.warning(
                        "Epoch %d Run 10 Split-A LOO (n=%d, seqs=%dx%d, sum_s=%.5f, sum_w=%.5f): %s",
                        epoch_id,
                        len(active_subs),
                        len(ell_A0),
                        loo.RUN10_EVAL_SEQ_LEN,
                        float(res10.s.sum()),
                        float(res10.w.sum()),
                        ", ".join(
                            f"uid={s['uid']}:g={mg:+.4f}/se={se:.4f}/s={si:.4f}/w={wi:.4f}"
                            for s, mg, se, si, wi in zip(active_subs, res10.mean_g, res10.se_g, res10.s, res10.w)
                        ),
                    )

                    order = sorted(
                        range(len(active_subs)),
                        key=lambda k: (float(res10.w[k]), float(res10.mean_g[k])),
                        reverse=True,
                    )
                    rank_by_k = {k: r for r, k in enumerate(order, start=1)}

                    if not weighted_paths:
                        total_eval_s = round(time.monotonic() - t_eval_start, 2)
                        audit["candidate_split_b"] = {
                            "committed": False,
                            "reason": "all_s_zero",
                            "base_mean_loss": L_B0,
                            "candidate_mean_loss": L_B0,
                            "delta_loss_b": 0.0,
                            "se_b": 0.0,
                        }
                        self._set_loo_meta(epoch_id, audit)
                        for k, s in enumerate(active_subs):
                            self.db.update_submission(
                                epoch_id,
                                int(s["block_number"]),
                                int(s["extrinsic_index"]),
                                status="discarded",
                                screen_alpha=None,
                                screen_gain_a=float(res10.mean_g[k]),
                                line_alpha=0.0,
                                loss_a_before=L_A0,
                                loss_a_after=L_A0,
                                loss_b_before=L_B0,
                                loss_b_after=L_B0,
                                delta_loss_b=0.0,
                                se_b=0.0,
                                credit=0.0,
                                fisher_weight=None,
                                fisher_share=None,
                                banzhaf_raw=None,
                                banzhaf_share=None,
                                rank_order=rank_by_k[k],
                                eval_seconds=total_eval_s,
                                evaluated_at_utc=utc_now_iso(),
                            )
                        logger.warning("Epoch %d Run 10: all s_i == 0; holding base and awarding zero", epoch_id)
                        self._early_weights(epoch_id, close_block, ep, active_subs, None, "all_s_zero")
                    else:
                        self._eval_status = {
                            "phase": "evaluating_candidate",
                            "epoch": epoch_id,
                            "active": len(weighted_paths),
                        }
                        self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

                        # Evaluate the ACTUAL weighted candidate on independent Split B (reporting only)
                        # and on Split A (never use average coalition as checkpoint loss).
                        # LOO is done: publish final w_i now, before the candidate eval and checkpoint.
                        self._early_weights(
                            epoch_id, close_block, ep, active_subs, [float(x) for x in res10.w], None
                        )
                        t_candidate = time.monotonic()
                        if shard_candidate:
                            candidate = self.gpu_pool.eval_candidate_parallel(weighted_paths, seqs_a, seqs_b)
                            ell_A_new = np.array(candidate["per_seq_a"], dtype=np.float64)
                            ell_B_new = np.array(candidate["per_seq_b"], dtype=np.float64)
                            new_la = float(candidate["loss_a"])
                            new_lb = float(candidate["loss_b"])
                        else:
                            cand_b_res = self.gpu_pool.eval_merged_trials_parallel(weighted_paths, [1.0], seqs_b)[0][1]
                            ell_B_new = np.array(cand_b_res["per_seq"], dtype=np.float64)
                            new_lb = float(cand_b_res["mean_loss"])
                            cand_a_res = self.gpu_pool.eval_loaded(int(cand_b_res["gpu_id"]), seqs_a)
                            ell_A_new = np.array(cand_a_res["per_seq"], dtype=np.float64)
                            new_la = float(cand_a_res["mean_loss"])
                        logger.warning(
                            "Run 10 epoch %d phase timing shard_candidate=%s shard_loo=%s screening=%.2fs loo=%.2fs candidate=%.2fs",
                            epoch_id, int(shard_candidate), int(shard_loo), t_loo - t_eval_start, t_candidate - t_loo,
                            time.monotonic() - t_candidate,
                        )

                        candidate_valid = (
                            math.isfinite(new_lb)
                            and ell_B_new.shape == ell_B0.shape
                            and bool(np.isfinite(ell_B_new).all())
                            and math.isfinite(new_la)
                            and ell_A_new.shape == ell_A0.shape
                            and bool(np.isfinite(ell_A_new).all())
                        )
                        total_eval_s = round(time.monotonic() - t_eval_start, 2)

                        if not candidate_valid:
                            audit["candidate_split_b"] = {
                                "committed": False,
                                "reason": "nonfinite_candidate_loss",
                                "base_mean_loss": L_B0,
                                "candidate_mean_loss": None,
                                "delta_loss_b": 0.0,
                                "se_b": 0.0,
                            }
                            self._set_loo_meta(epoch_id, audit)
                            for k, s in enumerate(active_subs):
                                self.db.update_submission(
                                    epoch_id,
                                    int(s["block_number"]),
                                    int(s["extrinsic_index"]),
                                    status="discarded",
                                    screen_alpha=None,
                                    screen_gain_a=float(res10.mean_g[k]),
                                    line_alpha=0.0,
                                    loss_a_before=L_A0,
                                    loss_a_after=L_A0,
                                    loss_b_before=L_B0,
                                    loss_b_after=L_B0,
                                    delta_loss_b=0.0,
                                    se_b=0.0,
                                    credit=0.0,
                                    fisher_weight=None,
                                    fisher_share=None,
                                    banzhaf_raw=None,
                                    banzhaf_share=None,
                                    rank_order=rank_by_k[k],
                                    eval_seconds=total_eval_s,
                                    evaluated_at_utc=utc_now_iso(),
                                )
                            try:
                                self._early_publisher().mark_hold(epoch_id, "nonfinite_candidate_loss")
                            except Exception as exc:
                                logger.warning("Epoch %d weights hold update failed (continuing): %s", epoch_id, exc)
                            logger.error(
                                "Epoch %d Run 10: nonfinite candidate loss (L_A=%r, L_B=%r); holding base and awarding zero",
                                epoch_id,
                                new_la,
                                new_lb,
                            )
                        else:
                            d_b = ell_B0 - ell_B_new
                            dLB = float(np.mean(d_b))
                            se_b = (
                                float(np.std(d_b, ddof=1) / math.sqrt(max(1, len(d_b))))
                                if len(d_b) > 1
                                else 0.0
                            )
                            audit["candidate_split_b"] = {
                                "committed": True,
                                "base_mean_loss": L_B0,
                                "candidate_mean_loss": new_lb,
                                "delta_loss_b": dLB,
                                "se_b": se_b,
                                "base_per_seq_b": [float(x) for x in ell_B0],
                                "candidate_per_seq_b": [float(x) for x in ell_B_new],
                                "candidate_mean_loss_a": new_la,
                            }
                            self._set_loo_meta(epoch_id, audit)
                            self.gpu_pool.commit_merged_all(weighted_paths, 1.0)
                            L_A = new_la
                            L_B = new_lb
                            accepted_count = len(weighted_paths)
                            for k, s in enumerate(active_subs):
                                wk = float(res10.w[k])
                                merged = wk > 0.0
                                self.db.update_submission(
                                    epoch_id,
                                    int(s["block_number"]),
                                    int(s["extrinsic_index"]),
                                    status="accepted" if merged else "discarded",
                                    screen_alpha=None,
                                    screen_gain_a=float(res10.mean_g[k]),
                                    line_alpha=wk if merged else 0.0,
                                    loss_a_before=L_A0,
                                    loss_a_after=new_la if merged else L_A0,
                                    loss_b_before=L_B0,
                                    loss_b_after=new_lb if merged else L_B0,
                                    delta_loss_b=dLB if merged else 0.0,
                                    se_b=se_b if merged else 0.0,
                                    credit=wk,
                                    fisher_weight=None,
                                    fisher_share=None,
                                    banzhaf_raw=None,
                                    banzhaf_share=None,
                                    rank_order=rank_by_k[k],
                                    eval_seconds=total_eval_s,
                                    evaluated_at_utc=utc_now_iso(),
                                )
                                if merged:
                                    logger.warning(
                                        "Epoch %d uid=%d ACCEPTED (Run 10 LOO): mean_g=%+.5f se_g=%.5f s=%.5f w=credit=%.5f dLB=%+.5f SE_B=%.5f L_B=%.5f",
                                        epoch_id,
                                        s["uid"],
                                        float(res10.mean_g[k]),
                                        float(res10.se_g[k]),
                                        float(res10.s[k]),
                                        wk,
                                        dLB,
                                        se_b,
                                        L_B,
                                    )

        elif dedup_valid and self._is_run9:
            t_eval_start = time.monotonic()
            self._eval_status = {
                "phase": "banzhaf",
                "epoch": epoch_id,
                "candidates": len(dedup_valid),
            }
            self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

            uids_list = [int(s["uid"]) for s in dedup_valid]
            res9 = None
            nonfinite_exc: Optional[banzhaf.NonFiniteLossError] = None
            try:
                res9 = banzhaf.evaluate_run9_banzhaf(
                    [str(s["local_path"]) for s in dedup_valid],
                    eval_seed,
                    ell_A0,
                    lambda jobs, a: self.gpu_pool.eval_subsets_parallel(jobs, a, seqs_a),
                    uids=uids_list,
                )
            except banzhaf.NonFiniteLossError as exc:
                nonfinite_exc = exc

            if nonfinite_exc is not None or res9 is None:
                total_eval_s = round(time.monotonic() - t_eval_start, 2)
                audit = {
                    "schema": "run9_split_a_banzhaf_v1",
                    "method": "exact" if len(dedup_valid) <= banzhaf.EXACT_LIMIT else "sampled",
                    "split": "split_a",
                    "coalition_rule": "uniform_average_1_over_size",
                    "gain_scale": float(banzhaf.RUN9_GAIN_SCALE),
                    "z": float(banzhaf.RUN9_Z),
                    "seed": int(eval_seed),
                    "n_seqs": int(len(ell_A0)),
                    "uids": uids_list,
                    "base_loss_a": [float(x) for x in ell_A0],
                    "status": "nonfinite_coalition_loss",
                    "reason": str(nonfinite_exc),
                    "failed_mask": nonfinite_exc.mask if nonfinite_exc is not None else None,
                    "candidate_split_b": {
                        "committed": False,
                        "reason": "nonfinite_coalition_loss",
                        "detail": str(nonfinite_exc),
                        "base_mean_loss": L_B0,
                        "candidate_mean_loss": L_B0,
                        "delta_loss_b": 0.0,
                        "se_b": 0.0,
                    },
                }
                self.db.set_meta(f"banzhaf:{epoch_id}", json.dumps(audit))
                for k, s in enumerate(dedup_valid):
                    self.db.update_submission(
                        epoch_id,
                        int(s["block_number"]),
                        int(s["extrinsic_index"]),
                        status="discarded",
                        reject_reason="nonfinite_coalition_loss",
                        screen_alpha=None,
                        screen_gain_a=None,
                        line_alpha=0.0,
                        loss_a_before=L_A0,
                        loss_a_after=L_A0,
                        loss_b_before=L_B0,
                        loss_b_after=L_B0,
                        delta_loss_b=0.0,
                        se_b=0.0,
                        credit=0.0,
                        fisher_weight=None,
                        fisher_share=None,
                        banzhaf_raw=None,
                        banzhaf_share=0.0,
                        rank_order=k + 1,
                        eval_seconds=total_eval_s,
                        evaluated_at_utc=utc_now_iso(),
                    )
                logger.error(
                    "Epoch %d Run 9: nonfinite Split-A coalition loss (%s); holding base, awarding zero, and advancing epoch",
                    epoch_id,
                    nonfinite_exc,
                )
            else:
                audit = dict(res9.audit)
                weighted_paths = [
                    (str(s["local_path"]), float(w))
                    for s, w in zip(dedup_valid, res9.w)
                    if float(w) > 0.0
                ]
                logger.warning(
                    "Epoch %d Run 9 Split-A Banzhaf %s (n=%d, masks=%d, sum_s=%.5f, sum_w=%.5f): %s",
                    epoch_id,
                    audit["method"],
                    len(dedup_valid),
                    len(audit["masks"]),
                    float(res9.s.sum()),
                    float(res9.w.sum()),
                    ", ".join(
                        f"uid={s['uid']}:g={mg:+.4f}/se={se:.4f}/s={si:.4f}/w={wi:.4f}"
                        for s, mg, se, si, wi in zip(dedup_valid, res9.mean_g, res9.se_g, res9.s, res9.w)
                    ),
                )

                order = sorted(
                    range(len(dedup_valid)),
                    key=lambda k: (float(res9.w[k]), float(res9.mean_g[k])),
                    reverse=True,
                )
                rank_by_k = {k: r for r, k in enumerate(order, start=1)}

                if not weighted_paths:
                    total_eval_s = round(time.monotonic() - t_eval_start, 2)
                    audit["candidate_split_b"] = {
                        "committed": False,
                        "reason": "all_s_zero",
                        "base_mean_loss": L_B0,
                        "candidate_mean_loss": L_B0,
                        "delta_loss_b": 0.0,
                        "se_b": 0.0,
                    }
                    self.db.set_meta(f"banzhaf:{epoch_id}", json.dumps(audit))
                    for k, s in enumerate(dedup_valid):
                        self.db.update_submission(
                            epoch_id,
                            int(s["block_number"]),
                            int(s["extrinsic_index"]),
                            status="discarded",
                            screen_alpha=None,
                            screen_gain_a=float(res9.mean_g[k]),
                            line_alpha=0.0,
                            loss_a_before=L_A0,
                            loss_a_after=L_A0,
                            loss_b_before=L_B0,
                            loss_b_after=L_B0,
                            delta_loss_b=0.0,
                            se_b=0.0,
                            credit=0.0,
                            fisher_weight=None,
                            fisher_share=None,
                            banzhaf_raw=float(res9.mean_g[k]),
                            banzhaf_share=0.0,
                            rank_order=rank_by_k[k],
                            eval_seconds=total_eval_s,
                            evaluated_at_utc=utc_now_iso(),
                        )
                    logger.warning("Epoch %d Run 9: all s_i == 0; holding base and awarding zero", epoch_id)
                else:
                    self._eval_status = {
                        "phase": "evaluating_candidate",
                        "epoch": epoch_id,
                        "active": len(weighted_paths),
                    }
                    self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

                    # Evaluate the ACTUAL weighted candidate on independent Split B (reporting only)
                    # and on Split A (never use average coalition as checkpoint loss).
                    cand_b_res = self.gpu_pool.eval_merged_trials_parallel(weighted_paths, [1.0], seqs_b)[0][1]
                    ell_B_new = np.array(cand_b_res["per_seq"], dtype=np.float64)
                    new_lb = float(cand_b_res["mean_loss"])
                    cand_a_res = self.gpu_pool.eval_loaded(int(cand_b_res["gpu_id"]), seqs_a)
                    ell_A_new = np.array(cand_a_res["per_seq"], dtype=np.float64)
                    new_la = float(cand_a_res["mean_loss"])

                    candidate_valid = (
                        math.isfinite(new_lb)
                        and ell_B_new.shape == ell_B0.shape
                        and bool(np.isfinite(ell_B_new).all())
                        and math.isfinite(new_la)
                        and ell_A_new.shape == ell_A0.shape
                        and bool(np.isfinite(ell_A_new).all())
                    )
                    total_eval_s = round(time.monotonic() - t_eval_start, 2)

                    if not candidate_valid:
                        audit["candidate_split_b"] = {
                            "committed": False,
                            "reason": "nonfinite_candidate_loss",
                            "base_mean_loss": L_B0,
                            "candidate_mean_loss": None,
                            "delta_loss_b": 0.0,
                            "se_b": 0.0,
                        }
                        self.db.set_meta(f"banzhaf:{epoch_id}", json.dumps(audit))
                        for k, s in enumerate(dedup_valid):
                            self.db.update_submission(
                                epoch_id,
                                int(s["block_number"]),
                                int(s["extrinsic_index"]),
                                status="discarded",
                                screen_alpha=None,
                                screen_gain_a=float(res9.mean_g[k]),
                                line_alpha=0.0,
                                loss_a_before=L_A0,
                                loss_a_after=L_A0,
                                loss_b_before=L_B0,
                                loss_b_after=L_B0,
                                delta_loss_b=0.0,
                                se_b=0.0,
                                credit=0.0,
                                fisher_weight=None,
                                fisher_share=None,
                                banzhaf_raw=float(res9.mean_g[k]),
                                banzhaf_share=0.0,
                                rank_order=rank_by_k[k],
                                eval_seconds=total_eval_s,
                                evaluated_at_utc=utc_now_iso(),
                            )
                        logger.error(
                            "Epoch %d Run 9: nonfinite candidate loss (L_A=%r, L_B=%r); holding base and awarding zero",
                            epoch_id,
                            new_la,
                            new_lb,
                        )
                    else:
                        d_b = ell_B0 - ell_B_new
                        dLB = float(np.mean(d_b))
                        se_b = (
                            float(np.std(d_b, ddof=1) / math.sqrt(max(1, len(d_b))))
                            if len(d_b) > 1
                            else 0.0
                        )
                        audit["candidate_split_b"] = {
                            "committed": True,
                            "base_mean_loss": L_B0,
                            "candidate_mean_loss": new_lb,
                            "delta_loss_b": dLB,
                            "se_b": se_b,
                            "base_per_seq_b": [float(x) for x in ell_B0],
                            "candidate_per_seq_b": [float(x) for x in ell_B_new],
                            "candidate_mean_loss_a": new_la,
                        }
                        # Save audit before mutating any worker's FP32 base.
                        self.db.set_meta(f"banzhaf:{epoch_id}", json.dumps(audit))
                        self.gpu_pool.commit_merged_all(weighted_paths, 1.0)
                        L_A = new_la
                        L_B = new_lb

                        for k, s in enumerate(dedup_valid):
                            blk = int(s["block_number"])
                            ext = int(s["extrinsic_index"])
                            wk = float(res9.w[k])
                            merged = wk > 0.0
                            accepted_count += int(merged)
                            self.db.update_submission(
                                epoch_id,
                                blk,
                                ext,
                                status="accepted" if merged else "discarded",
                                screen_alpha=None,
                                screen_gain_a=float(res9.mean_g[k]),
                                line_alpha=wk,
                                loss_a_before=L_A0,
                                loss_a_after=L_A,
                                loss_b_before=L_B0,
                                loss_b_after=L_B,
                                delta_loss_b=dLB,
                                se_b=se_b,
                                credit=wk,
                                fisher_weight=None,
                                fisher_share=None,
                                banzhaf_raw=float(res9.mean_g[k]),
                                banzhaf_share=wk,
                                rank_order=rank_by_k[k],
                                eval_seconds=total_eval_s,
                                evaluated_at_utc=utc_now_iso(),
                            )
                            if merged:
                                logger.warning(
                                    "Epoch %d uid=%d ACCEPTED (Run 9): mean_g=%+.5f se_g=%.5f s=%.5f w=credit=%.5f dLB=%+.5f SE_B=%.5f L_B=%.5f",
                                    epoch_id,
                                    s["uid"],
                                    float(res9.mean_g[k]),
                                    float(res9.se_g[k]),
                                    float(res9.s[k]),
                                    wk,
                                    dLB,
                                    se_b,
                                    L_B,
                                )

        elif dedup_valid:
            t_eval_start = time.monotonic()
            self._eval_status = {
                "phase": "split_a_measurement",
                "epoch": epoch_id,
                "candidates": len(dedup_valid),
            }
            self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

            # Step 1: Standalone Split-A screen at alpha=1.0 (returns per-seq and per-token losses).
            screen_trials = [
                (str(s["local_path"]), 1.0, idx)
                for idx, s in enumerate(dedup_valid)
            ]
            screen_results = self.gpu_pool.eval_trials_parallel(
                screen_trials, seqs_a, return_per_token=True
            )
            res_by_idx = {int(idx): res for idx, res in screen_results}

            kept_subs: list[dict[str, Any]] = []
            kept_v_tok: list[np.ndarray] = []
            kept_vbar_seq: list[float] = []
            kept_la_standalone: list[float] = []
            kept_screen_secs: list[float] = []

            # Step 1 (Run 8): No standalone Split-A 2*SE screen; feed every valid candidate's
            # per-token loss drops into the token-level Fisher NNLS solve.
            for idx, s in enumerate(dedup_valid):
                res = res_by_idx[idx]
                seq_a_i = np.array(res["per_seq"], dtype=np.float64)
                tok_a_i = np.asarray(res["per_tok"], dtype=np.float64)
                la_i = float(res["mean_loss"])
                sec_i = float(res.get("seconds", 0.0))
                v_seq = ell_A0 - seq_a_i
                vbar_seq = float(np.mean(v_seq))
                if tok_a_i.shape == tok_A0.shape and bool(np.isfinite(tok_a_i).all()):
                    kept_subs.append(s)
                    kept_v_tok.append(tok_A0 - tok_a_i)
                    kept_vbar_seq.append(vbar_seq)
                    kept_la_standalone.append(la_i)
                    kept_screen_secs.append(sec_i)
                else:
                    self.db.update_submission(
                        epoch_id,
                        int(s["block_number"]),
                        int(s["extrinsic_index"]),
                        status="discarded",
                        screen_alpha=1.0,
                        screen_gain_a=vbar_seq if math.isfinite(vbar_seq) else 0.0,
                        line_alpha=0.0,
                        loss_a_before=L_A0,
                        loss_a_after=la_i if math.isfinite(la_i) else L_A0,
                        loss_b_before=L_B0,
                        loss_b_after=L_B0,
                        delta_loss_b=0.0,
                        se_b=0.0,
                        credit=0.0,
                        fisher_weight=0.0,
                        fisher_share=0.0,
                        eval_seconds=round(sec_i, 2),
                        evaluated_at_utc=utc_now_iso(),
                    )
                    logger.warning(
                        "Epoch %d uid=%d DISCARDED (non-finite or mismatched Split-A token losses)",
                        epoch_id,
                        s["uid"],
                    )

            logger.warning(
                "Epoch %d Split-A token-drop measurement complete: %d/%d candidates fed to Fisher NNLS",
                epoch_id,
                len(kept_subs),
                len(dedup_valid),
            )

            if kept_subs:
                # Step 2: Token-level Fisher Gram-matrix NNLS solve
                fisher = solve_fisher_merge(kept_v_tok, rel_ridge=DEFAULT_FISHER_REL_RIDGE)
                if not fisher.valid:
                    for k, s in enumerate(kept_subs):
                        self.db.update_submission(
                            epoch_id,
                            int(s["block_number"]),
                            int(s["extrinsic_index"]),
                            status="discarded",
                            screen_alpha=1.0,
                            screen_gain_a=kept_vbar_seq[k],
                            line_alpha=0.0,
                            loss_a_before=L_A0,
                            loss_a_after=kept_la_standalone[k],
                            loss_b_before=L_B0,
                            loss_b_after=L_B0,
                            delta_loss_b=0.0,
                            se_b=0.0,
                            credit=0.0,
                            fisher_weight=0.0,
                            fisher_share=0.0,
                            eval_seconds=round(kept_screen_secs[k], 2),
                            evaluated_at_utc=utc_now_iso(),
                        )
                    logger.warning("Epoch %d Fisher NNLS returned no valid direction; no step", epoch_id)
                else:
                    self._eval_status = {
                        "phase": "fisher_merge",
                        "epoch": epoch_id,
                        "kept_candidates": len(kept_subs),
                    }
                    self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]

                    weighted_paths = [
                        (str(s["local_path"]), float(w))
                        for s, w in zip(kept_subs, fisher.w_norm)
                        if float(w) > 0.0
                    ]
                    logger.warning(
                        "Epoch %d Fisher NNLS solved (M=%d, eps=%.3e): %s",
                        epoch_id,
                        len(kept_subs),
                        fisher.eps,
                        ", ".join(
                            f"uid={s['uid']}:w={w:.3f}/sh={sh:.3f}"
                            for s, w, sh in zip(kept_subs, fisher.w_norm, fisher.share)
                        ),
                    )

                    # Step 3: Split-A 1D Line Search over {0, 0.25, 0.5, 1, 1.5, 2, 3}.
                    # Alpha 0 is the unchanged base (loss L_A0) and wins ties.
                    grid_res = self.gpu_pool.eval_merged_trials_parallel(
                        weighted_paths, FISHER_LINE_SEARCH_ALPHAS, seqs_a
                    )
                    best_a, best_r = min(
                        grid_res,
                        key=lambda kv: (float(kv[1]["mean_loss"]), float(kv[0])),
                    )
                    best_la = float(best_r["mean_loss"])
                    best_gpu = int(best_r["gpu_id"])

                    if not math.isfinite(best_la) or best_la >= L_A0:
                        total_eval_s = round(time.monotonic() - t_eval_start, 2)
                        order = sorted(
                            range(len(kept_subs)),
                            key=lambda k: (float(fisher.share[k]), float(fisher.w_norm[k])),
                            reverse=True,
                        )
                        rank_by_k = {k: r for r, k in enumerate(order, start=1)}
                        for k, s in enumerate(kept_subs):
                            self.db.update_submission(
                                epoch_id,
                                int(s["block_number"]),
                                int(s["extrinsic_index"]),
                                status="discarded",
                                screen_alpha=1.0,
                                screen_gain_a=kept_vbar_seq[k],
                                line_alpha=0.0,
                                loss_a_before=L_A0,
                                loss_a_after=L_A0,
                                loss_b_before=L_B0,
                                loss_b_after=L_B0,
                                delta_loss_b=0.0,
                                se_b=0.0,
                                credit=0.0,
                                fisher_weight=float(fisher.w_norm[k]),
                                fisher_share=float(fisher.share[k]),
                                rank_order=rank_by_k[k],
                                eval_seconds=total_eval_s,
                                evaluated_at_utc=utc_now_iso(),
                            )
                        logger.warning(
                            "Epoch %d line search chose alpha*=0.0 (best nonzero alpha=%.2f had L_A=%.5f >= L_A0=%.5f); no step",
                            epoch_id,
                            best_a,
                            best_la,
                            L_A0,
                        )
                    else:
                        # Step 4: Independent Split-B payment (no Split-B acceptance veto).
                        # Commit any valid nonzero winning step even when Split B awards zero credit.
                        if self.gpu_pool.num_gpus < len(FISHER_LINE_SEARCH_ALPHAS):
                            # Another trial may have overwritten the winning GPU's model.
                            res_b = self.gpu_pool.eval_merged_trials_parallel(weighted_paths, [best_a], seqs_b)[0][1]
                        else:
                            res_b = self.gpu_pool.eval_loaded(best_gpu, seqs_b)
                        ell_B_new = np.array(res_b["per_seq"], dtype=np.float64)
                        d_b = ell_B0 - ell_B_new
                        dLB = float(np.mean(d_b))
                        se_b = (
                            float(np.std(d_b, ddof=1) / math.sqrt(max(1, len(d_b))))
                            if len(d_b) > 1
                            else 0.0
                        )
                        use_all_valid = epoch_id >= banzhaf.ALL_VALID_FIRST_EPOCH
                        total_credit = compute_credit(
                            dLB, se_b, cap=banzhaf.EPOCH_CREDIT_CAP if use_all_valid else None
                        )
                        new_lb = float(res_b["mean_loss"])
                        shares = np.zeros_like(fisher.share)
                        raw = None
                        if total_credit > 0.0 and epoch_id >= banzhaf.FIRST_EPOCH:
                            if use_all_valid:
                                n_players = len(kept_subs)
                                self._eval_status = {
                                    "phase": "banzhaf",
                                    "epoch": epoch_id,
                                    "active": n_players,
                                }
                                self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)

                                def _build_coalition_job(idxs: Sequence[int]) -> list[tuple[str, float]]:
                                    sub = solve_fisher_merge(
                                        [kept_v_tok[i] for i in idxs],
                                        rel_ridge=DEFAULT_FISHER_REL_RIDGE,
                                    )
                                    if not sub.valid:
                                        return []
                                    return [
                                        (str(kept_subs[i]["local_path"]), float(w))
                                        for i, w in zip(idxs, sub.w_norm)
                                        if float(w) > 0.0
                                    ]

                                # Complete and validate attribution before mutating any worker's base.
                                result = banzhaf.attribute_coalitions(
                                    n_players,
                                    best_a,
                                    eval_seed,
                                    ell_B0,
                                    ell_B_new,
                                    _build_coalition_job,
                                    lambda jobs, a: self.gpu_pool.eval_subsets_parallel(jobs, a, seqs_b),
                                    full_job=weighted_paths,
                                    scope="all_valid",
                                    credit_cap=banzhaf.EPOCH_CREDIT_CAP,
                                )
                                shares = result.share
                                raw = result.raw
                                audit = dict(result.audit, uids=[int(s["uid"]) for s in kept_subs])
                                self.db.set_meta(f"banzhaf:{epoch_id}", json.dumps(audit))
                                logger.warning(
                                    "Epoch %d Banzhaf %s (all_valid): %d valid, %d masks, total share %.4f (cap=%.2f pool=%.5f)",
                                    epoch_id,
                                    audit["method"],
                                    n_players,
                                    len(audit["masks"]),
                                    shares.sum(),
                                    banzhaf.EPOCH_CREDIT_CAP,
                                    total_credit,
                                )
                            else:
                                active = np.flatnonzero(fisher.w_norm > 0.0)
                                self._eval_status = {"phase": "banzhaf", "epoch": epoch_id, "active": len(active)}
                                self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)
                                # Complete and validate attribution before mutating any worker's base.
                                result = banzhaf.attribute(
                                    weighted_paths, best_a, eval_seed, ell_B0, ell_B_new,
                                    lambda jobs, a: self.gpu_pool.eval_subsets_parallel(jobs, a, seqs_b),
                                )
                                shares = np.zeros_like(fisher.share)
                                raw = np.zeros_like(fisher.share)
                                shares[active] = result.share
                                raw[active] = result.raw
                                audit = dict(result.audit, uids=[int(kept_subs[i]["uid"]) for i in active])
                                self.db.set_meta(f"banzhaf:{epoch_id}", json.dumps(audit))
                                logger.warning(
                                    "Epoch %d Banzhaf %s: %d active, %d masks, total share %.4f",
                                    epoch_id,
                                    audit["method"],
                                    len(active),
                                    len(audit["masks"]),
                                    shares.sum(),
                                )
                        total_eval_s = round(time.monotonic() - t_eval_start, 2)

                        order = sorted(
                            range(len(kept_subs)),
                            key=lambda k: (float(shares[k]), float(fisher.w_norm[k])),
                            reverse=True,
                        )
                        rank_by_k = {k: r for r, k in enumerate(order, start=1)}

                        # Unconditionally commit the positive Split-A step.
                        self.gpu_pool.commit_merged_all(weighted_paths, best_a)
                        L_A = best_la
                        L_B = new_lb
                        for k, s in enumerate(kept_subs):
                            blk = int(s["block_number"])
                            ext = int(s["extrinsic_index"])
                            wk = float(fisher.w_norm[k])
                            shk = float(shares[k])
                            merged = wk > 0.0
                            accepted_count += int(merged)
                            self.db.update_submission(
                                epoch_id,
                                blk,
                                ext,
                                status="accepted" if merged else "discarded",
                                screen_alpha=1.0,
                                screen_gain_a=kept_vbar_seq[k],
                                line_alpha=best_a * wk if merged else 0.0,
                                loss_a_before=L_A0,
                                loss_a_after=L_A,
                                loss_b_before=L_B0,
                                loss_b_after=L_B,
                                delta_loss_b=dLB,
                                se_b=se_b,
                                credit=total_credit * shk if total_credit > 0.0 else 0.0,
                                fisher_weight=wk,
                                fisher_share=float(fisher.share[k]),
                                banzhaf_raw=float(raw[k]) if raw is not None else None,
                                banzhaf_share=shk if raw is not None else None,
                                rank_order=rank_by_k[k],
                                eval_seconds=total_eval_s,
                                evaluated_at_utc=utc_now_iso(),
                            )
                            credit_k = total_credit * shk if total_credit > 0.0 else 0.0
                            if merged or credit_k > 0.0:
                                logger.warning(
                                    "Epoch %d uid=%d %s: alpha*=%.2f w=%.3f share=%.3f dLB=%+.5f SE_B=%.5f credit=%.5f L_B=%.5f",
                                    epoch_id,
                                    s["uid"],
                                    "ACCEPTED" if merged else "CREDITED",
                                    best_a,
                                    wk,
                                    shk,
                                    dLB,
                                    se_b,
                                    credit_k,
                                    L_B,
                                )

        final_bpb_b = _compute_bpb(L_B, seqs_b, self.tokenizer)

        if accepted_count > 0:
            self._eval_status = {"phase": "publishing_checkpoint", "epoch": epoch_id}
            self._publish_dashboard(self.db.get_epoch(epoch_id), current_block, force=True)  # type: ignore[arg-type]
            ckpt_prefix = f"checkpoints/{self._run_id}/epoch_{epoch_id:04d}"
            ckpt_dir = self.checkpoints_dir / f"epoch_{epoch_id:04d}"
            if (
                self._run_id == "run-0010" and self.r2_pub.public_store is not None
                and os.environ.get("TEUTONIC_RUN10_STREAM_CHECKPOINT") == "1"
            ):
                ckpt_sha = self._save_streaming_checkpoint(ckpt_dir, ckpt_prefix, epoch_id)
            else:
                t_save = time.monotonic()
                self.gpu_pool.save_checkpoint(
                    ckpt_dir,
                    tokenizer_dir=self.genesis_dir,
                    epoch=epoch_id,
                    prefix=ckpt_prefix,
                )
                t_upload = time.monotonic()
                ckpt_sha = self._upload_checkpoint_dir(ckpt_dir, ckpt_prefix)
                logger.warning(
                    "Epoch %d checkpoint save=%.2fs upload=%.2fs",
                    epoch_id, t_upload - t_save, time.monotonic() - t_upload,
                )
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
            eval_seqs_a=len(seqs_a),
            eval_seqs_b=len(seqs_b),
            eval_tokens_b=tokens_b,
            total_submissions=len(all_subs),
            valid_submissions=len(dedup_valid),
            accepted_submissions=accepted_count,
            evaluated_at_utc=now_iso,
            published_at_utc=now_iso,
        )

        ep_final = self.db.get_epoch(epoch_id)
        if self.r2_pub.public_store is not None and ep_final is not None:
            ep_pub = dict(ep_final)
            ep_pub["credit_rule"] = self._credit_rule(epoch_id)
            loo_raw = self._get_loo_meta(epoch_id)
            if loo_raw:
                audit_obj = json.loads(loo_raw)
                ep_pub["loo"] = audit_obj
                cand_b = audit_obj.get("candidate_split_b") if isinstance(audit_obj, dict) else None
                if isinstance(cand_b, dict) and cand_b.get("committed") is False and cand_b.get("reason"):
                    ep_pub["hold_reason"] = str(cand_b["reason"])
            audit_raw = self.db.get_meta(f"banzhaf:{epoch_id}")
            if audit_raw:
                audit_obj = json.loads(audit_raw)
                ep_pub["banzhaf"] = audit_obj
                cand_b = audit_obj.get("candidate_split_b") if isinstance(audit_obj, dict) else None
                if isinstance(cand_b, dict) and cand_b.get("committed") is False and cand_b.get("reason"):
                    ep_pub["hold_reason"] = str(cand_b["reason"])
            self.r2_pub.publish_json(f"sync/{self._run_id}/epochs/epoch_{epoch_id:04d}.json", ep_pub)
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
        try:
            startup_blk = int(self.chain.current_block())
        except Exception:
            startup_blk = start_blk
        self._publish_latest_manifest(ep, startup_blk)
        self._publish_epochs_jsonl()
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
