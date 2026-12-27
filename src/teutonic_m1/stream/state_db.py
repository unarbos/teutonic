"""SQLite WAL state store for the Teutonic Mechanism 1 Async Streaming Validator.

Shared safely across the apply loop process and the 8 detached GPU scorer processes
via SQLite WAL mode and busy_timeout.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional, Union


def _compute_credit(delta_loss: float, se: float = 0.0) -> float:
    d = float(delta_loss)
    s = float(se)
    if not (math.isfinite(d) and math.isfinite(s)):
        return 0.0
    return max(0.0, d - 2.0 * max(0.0, s))


def _utc_now() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _parse_utc_ts(ts: Any) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = _dt.datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stream_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stream_commitments (
    block_number INTEGER NOT NULL,
    extrinsic_index INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    sha256_hex TEXT NOT NULL,
    object_key TEXT NOT NULL,
    commit_timestamp_utc TEXT NOT NULL,
    raw_payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    staged_path TEXT,
    reject_reason TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (block_number, extrinsic_index)
);

CREATE INDEX IF NOT EXISTS idx_commitments_status
    ON stream_commitments (status, block_number, extrinsic_index);

CREATE TABLE IF NOT EXISTS stream_updates (
    seq INTEGER PRIMARY KEY,
    prev_head_hash TEXT NOT NULL,
    head_hash TEXT NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    block_number INTEGER NOT NULL,
    extrinsic_index INTEGER NOT NULL,
    commit_timestamp_utc TEXT NOT NULL,
    update_sha256 TEXT NOT NULL,
    public_key TEXT NOT NULL,
    local_path TEXT,
    base_head_seq INTEGER NOT NULL DEFAULT 0,
    norm_cap_ratio REAL NOT NULL,
    tensor_scales_hex_json TEXT NOT NULL,
    norm_capped_count INTEGER NOT NULL DEFAULT 0,
    checkpoint_snap INTEGER NOT NULL DEFAULT 0,
    checkpoint_prefix TEXT,
    checkpoint_sha256 TEXT,
    entry_type TEXT NOT NULL DEFAULT 'update',
    reset_reason TEXT,
    applied_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_updates_hotkey
    ON stream_updates (hotkey, seq);

CREATE TABLE IF NOT EXISTS stream_scores (
    seq INTEGER PRIMARY KEY,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    gpu_id INTEGER NOT NULL,
    seed TEXT NOT NULL,
    seed_block INTEGER NOT NULL,
    seed_block_hash TEXT NOT NULL,
    n_seqs INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    loss_before REAL NOT NULL,
    loss_after REAL NOT NULL,
    delta_loss REAL NOT NULL,
    se REAL NOT NULL,
    per_seq_json TEXT NOT NULL,
    eval_seconds REAL NOT NULL,
    scored_at_utc TEXT NOT NULL,
    king_seq INTEGER,
    crowned INTEGER
);

CREATE INDEX IF NOT EXISTS idx_scores_hotkey
    ON stream_scores (hotkey, seq);

CREATE TABLE IF NOT EXISTS stream_score_batches (
    seq INTEGER NOT NULL,
    batch_idx INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    gpu_id INTEGER NOT NULL,
    seed TEXT NOT NULL,
    seed_block INTEGER NOT NULL,
    seed_block_hash TEXT NOT NULL,
    n_seqs INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    loss_before REAL NOT NULL,
    loss_after REAL NOT NULL,
    delta_loss REAL NOT NULL,
    se REAL NOT NULL,
    per_seq_json TEXT NOT NULL,
    eval_seconds REAL NOT NULL,
    scored_at_utc TEXT NOT NULL,
    king_seq INTEGER,
    crowned INTEGER,
    PRIMARY KEY (seq, batch_idx)
);

CREATE INDEX IF NOT EXISTS idx_score_batches_seq
    ON stream_score_batches (seq, batch_idx);

CREATE TABLE IF NOT EXISTS stream_score_claims (
    seq INTEGER NOT NULL,
    batch_idx INTEGER NOT NULL,
    gpu_id INTEGER NOT NULL,
    claimed_at_utc TEXT NOT NULL,
    lease_expires_at REAL NOT NULL,
    PRIMARY KEY (seq, batch_idx)
);

CREATE INDEX IF NOT EXISTS idx_score_claims_gpu
    ON stream_score_claims (gpu_id);

CREATE TABLE IF NOT EXISTS stream_weight_submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submitted_at_utc TEXT NOT NULL,
    block_number INTEGER,
    tx_hash TEXT,
    is_success INTEGER NOT NULL,
    dry_run INTEGER NOT NULL,
    dests_json TEXT NOT NULL,
    weights_u16_json TEXT NOT NULL,
    scores_json TEXT NOT NULL,
    error TEXT
);

CREATE TABLE IF NOT EXISTS stream_scorer_heartbeats (
    gpu_id INTEGER PRIMARY KEY,
    current_seq INTEGER NOT NULL,
    last_scored_seq INTEGER NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stream_skips (
    block_number INTEGER NOT NULL,
    extrinsic_index INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    commit_timestamp_utc TEXT NOT NULL,
    sha256_hex TEXT NOT NULL,
    reason TEXT NOT NULL,
    prev_applied_block INTEGER,
    min_spacing_blocks INTEGER,
    skipped_at_utc TEXT NOT NULL,
    PRIMARY KEY (block_number, extrinsic_index)
);

CREATE INDEX IF NOT EXISTS idx_skips_hotkey
    ON stream_skips (hotkey, block_number, extrinsic_index);

CREATE TABLE IF NOT EXISTS stream_voids (
    seq INTEGER PRIMARY KEY,
    reason TEXT NOT NULL,
    voided_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stream_weight_windows (
    tempo_start_block INTEGER PRIMARY KEY,
    tempo_end_block INTEGER NOT NULL,
    tempo INTEGER NOT NULL,
    last_accumulated_block INTEGER NOT NULL,
    last_shares_json TEXT NOT NULL,
    accumulated_json TEXT NOT NULL,
    total_blocks INTEGER NOT NULL DEFAULT 0,
    submitted_block INTEGER,
    submitted_tx_hash TEXT,
    submitted_at_utc TEXT,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stream_weight_intervals (
    tempo_start_block INTEGER NOT NULL,
    start_block INTEGER NOT NULL,
    end_block INTEGER NOT NULL,
    blocks INTEGER NOT NULL,
    shares_json TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    PRIMARY KEY (tempo_start_block, start_block, end_block)
);
"""


class StreamStateDB:
    """SQLite WAL state store for async streaming validator & detached scorers."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path),
            timeout=30.0,
            isolation_level=None,  # autocommit; explicit transactions via BEGIN IMMEDIATE
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute(
                """
                INSERT OR IGNORE INTO stream_score_batches (
                    seq, batch_idx, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                    n_seqs, total_tokens, loss_before, loss_after, delta_loss, se,
                    per_seq_json, eval_seconds, scored_at_utc
                )
                SELECT
                    seq, 0, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                    n_seqs, total_tokens, loss_before, loss_after, delta_loss, se,
                    per_seq_json, eval_seconds, scored_at_utc
                FROM stream_scores
                """
            )
            self._ensure_reset_columns()
            self._ensure_king_columns()
            self._ensure_fragment_columns()

    def _ensure_king_columns(self) -> None:
        """Add king_seq/crowned columns on existing DBs and backfill legacy parent-scored rows."""
        for tbl in ("stream_scores", "stream_score_batches"):
            cols = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "king_seq" not in cols:
                self._conn.execute(f"ALTER TABLE {tbl} ADD COLUMN king_seq INTEGER")
            if "crowned" not in cols:
                self._conn.execute(f"ALTER TABLE {tbl} ADD COLUMN crowned INTEGER")

        # Strict king-from-genesis backfill for legacy parent-scored rows:
        # ONLY rows whose actual comparison (parent = seq - 1) equals the true king from
        # genesis/last_reset are populated. Legacy rows where king != parent are NEVER
        # grandfathered and remain NULL (0 credit) until re-scored against their true king.
        last_reset = self.get_last_reset_seq() or 0
        expected_king = int(last_reset)
        rows = self._conn.execute(
            "SELECT seq, delta_loss, king_seq, crowned FROM stream_scores WHERE seq > ? ORDER BY seq ASC",
            (int(last_reset),),
        ).fetchall()
        for r in rows:
            s = int(r["seq"])
            k_existing = r["king_seq"]
            c_existing = r["crowned"]
            if k_existing is not None and c_existing is not None:
                if int(k_existing) != expected_king:
                    break
                if int(c_existing):
                    expected_king = s
                continue
            # Legacy row (evaluated vs parent = s - 1): valid iff parent == expected_king
            if (s - 1) != expected_king:
                break
            b0 = self._conn.execute(
                "SELECT delta_loss FROM stream_score_batches WHERE seq = ? ORDER BY batch_idx ASC LIMIT 1",
                (s,),
            ).fetchone()
            b0_delta = float(b0["delta_loss"]) if b0 is not None else float(r["delta_loss"])
            cr = 1 if b0_delta > 0.0 else 0
            self._conn.execute(
                "UPDATE stream_scores SET king_seq = ?, crowned = ? WHERE seq = ?",
                (expected_king, cr, s),
            )
            self._conn.execute(
                "UPDATE stream_score_batches SET king_seq = ?, crowned = ? WHERE seq = ?",
                (expected_king, cr, s),
            )
            if cr:
                expected_king = s

    def invalidate_non_king_scores_from_genesis(self) -> dict[str, Any]:
        """Walk from genesis/last_reset and delete any scores whose king_seq != true king.

        Preserves every prefix head whose comparison model already equals the true king;
        clears scores/batches/claims/slots from the first mismatch onward so scorers
        re-score them against their true king and they receive 0 credit until re-scored.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                last_reset = self.get_last_reset_seq() or 0
                expected_king = int(last_reset)
                rows = self._conn.execute(
                    "SELECT seq, delta_loss, king_seq, crowned FROM stream_scores WHERE seq > ? ORDER BY seq ASC",
                    (int(last_reset),),
                ).fetchall()
                first_invalid: Optional[int] = None
                for r in rows:
                    s = int(r["seq"])
                    k_val = r["king_seq"]
                    c_val = r["crowned"]
                    if k_val is None or c_val is None or int(k_val) != expected_king:
                        first_invalid = s
                        break
                    # Re-verify batch-0 crown verdict matches stored crowned
                    b0 = self._conn.execute(
                        "SELECT delta_loss FROM stream_score_batches WHERE seq = ? ORDER BY batch_idx ASC LIMIT 1",
                        (s,),
                    ).fetchone()
                    b0_delta = float(b0["delta_loss"]) if b0 is not None else float(r["delta_loss"])
                    expected_cr = 1 if b0_delta > 0.0 else 0
                    if int(c_val) != expected_cr:
                        self._conn.execute(
                            "UPDATE stream_scores SET crowned = ? WHERE seq = ?",
                            (expected_cr, s),
                        )
                        self._conn.execute(
                            "UPDATE stream_score_batches SET crowned = ? WHERE seq = ?",
                            (expected_cr, s),
                        )
                    if expected_cr:
                        expected_king = s

                deleted_scores = 0
                if first_invalid is not None:
                    cur = self._conn.execute(
                        "DELETE FROM stream_scores WHERE seq >= ?", (first_invalid,)
                    )
                    deleted_scores = int(cur.rowcount or 0)
                    self._conn.execute(
                        "DELETE FROM stream_score_batches WHERE seq >= ?", (first_invalid,)
                    )
                    self._conn.execute(
                        "DELETE FROM stream_score_claims WHERE seq >= ?", (first_invalid,)
                    )
                    exists = self._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'stream_scorer_slots'"
                    ).fetchone()
                    if exists is not None:
                        self._conn.execute(
                            "DELETE FROM stream_scorer_slots WHERE seq >= ?", (first_invalid,)
                        )
                self._conn.execute("COMMIT")
                return {
                    "last_reset_seq": int(last_reset),
                    "first_invalid_seq": first_invalid,
                    "deleted_scores": deleted_scores,
                    "current_king_seq": int(expected_king),
                }
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def resolve_king_for_seq(self, seq: int) -> Optional[int]:
        """Return the fixed comparison model K_seq for update seq (llms.txt section 9).

        K_{seq} = seq-1 if seq-1 was crowned on its first batch, else K_{seq-1}.
        Returns None while seq-1 has no crown verdict yet, so seq's batch 0 waits for
        it (seconds). Resolving against an older crowned king would let seq's delta
        include seq-1's gain and double-pay it (bug report from khersd, 2026-12-27).
        """
        s = int(seq)
        if s <= 0:
            return 0
        with self._lock:
            reset_row = self._conn.execute(
                "SELECT seq FROM stream_updates WHERE entry_type = 'reset' AND seq < ? ORDER BY seq DESC LIMIT 1",
                (s,),
            ).fetchone()
            last_reset = int(reset_row["seq"]) if reset_row is not None else 0
            if s == last_reset + 1:
                return last_reset
            prev = self._conn.execute(
                "SELECT king_seq, crowned FROM stream_scores WHERE seq = ?",
                (s - 1,),
            ).fetchone()
            if prev is None or prev["king_seq"] is None or prev["crowned"] is None:
                return None
            return (s - 1) if int(prev["crowned"]) else int(prev["king_seq"])

    def get_current_king_seq(self) -> int:
        """Return the current stream-level king seq (genesis/last_reset if no crowned update after it)."""
        with self._lock:
            last_reset = self.get_last_reset_seq() or 0
            row = self._conn.execute(
                "SELECT seq FROM stream_scores WHERE seq > ? AND crowned = 1 ORDER BY seq DESC LIMIT 1",
                (int(last_reset),),
            ).fetchone()
            return int(row["seq"]) if row is not None else int(last_reset)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "StreamStateDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ----------------------------------------------------------------- meta
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM stream_meta WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO stream_meta (key, value, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, str(value), now),
            )

    def get_meta_int(self, key: str, default: int = 0) -> int:
        val = self.get_meta(key)
        return int(val) if val is not None else int(default)

    def get_head_seq(self) -> int:
        return self.get_meta_int("head_seq", 0)

    def get_head_hash(self) -> Optional[str]:
        return self.get_meta("head_hash")

    def get_last_scanned_block(self) -> Optional[int]:
        val = self.get_meta("last_scanned_block")
        return int(val) if val is not None else None

    def set_last_scanned_block(self, block_number: int) -> None:
        self.set_meta("last_scanned_block", str(int(block_number)))

    def init_genesis(
        self,
        *,
        head_hash: str,
        checkpoint_prefix: str,
        checkpoint_sha256: str,
        model_scale: str,
        chunk_size: int,
        k: int,
        start_block: Optional[int] = None,
        local_checkpoint_dir: Optional[str] = None,
    ) -> dict[str, Any]:
        """Initialize genesis metadata at seq=0."""
        now = _utc_now()
        genesis = {
            "seq": 0,
            "kind": "genesis",
            "head_hash": head_hash,
            "checkpoint_prefix": checkpoint_prefix,
            "checkpoint_sha256": checkpoint_sha256,
            "model_scale": model_scale,
            "chunk_size": int(chunk_size),
            "k": int(k),
            "created_at_utc": now,
        }
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                pairs = [
                    ("genesis_json", json.dumps(genesis, separators=(",", ":"))),
                    ("head_seq", "0"),
                    ("head_hash", head_hash),
                    ("last_checkpoint_seq", "0"),
                    ("last_checkpoint_sha256", checkpoint_sha256),
                    ("last_checkpoint_prefix", checkpoint_prefix),
                    ("last_checkpoint_at_utc", now),
                ]
                if local_checkpoint_dir is not None:
                    pairs.append(("genesis_local_dir", str(local_checkpoint_dir)))
                    pairs.append(("last_checkpoint_local_dir", str(local_checkpoint_dir)))
                if start_block is not None:
                    pairs.append(("last_scanned_block", str(int(start_block))))
                for mk, mv in pairs:
                    self._conn.execute(
                        """
                        INSERT INTO stream_meta (key, value, updated_at_utc)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at_utc = excluded.updated_at_utc
                        """,
                        (mk, mv, now),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return genesis

    def _ensure_reset_columns(self) -> None:
        """Idempotently add entry_type and reset_reason columns to pre-reset DBs."""
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(stream_updates)").fetchall()
        }
        if "entry_type" not in cols:
            self._conn.execute(
                "ALTER TABLE stream_updates ADD COLUMN entry_type TEXT NOT NULL DEFAULT 'update'"
            )
        if "reset_reason" not in cols:
            self._conn.execute(
                "ALTER TABLE stream_updates ADD COLUMN reset_reason TEXT"
            )

    def _ensure_fragment_columns(self) -> None:
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(stream_updates)").fetchall()
        }
        changed = False
        if "fragment_id" not in cols:
            self._conn.execute("ALTER TABLE stream_updates ADD COLUMN fragment_id INTEGER")
            changed = True
        if "fragment_name" not in cols:
            self._conn.execute("ALTER TABLE stream_updates ADD COLUMN fragment_name TEXT")
            changed = True
        if changed:
            self._conn.commit()

    def get_genesis(self) -> Optional[dict[str, Any]]:
        raw = self.get_meta("genesis_json")
        return json.loads(raw) if raw else None

    def get_last_reset_seq(self) -> Optional[int]:
        raw = self.get_meta("last_reset_seq")
        return int(raw) if raw is not None else None

    def get_last_reset_block(self) -> Optional[int]:
        raw = self.get_meta("last_reset_block")
        return int(raw) if raw is not None else None

    def get_base_checkpoint(self, *, r2_public_url: Optional[str] = None) -> Optional[dict[str, Any]]:
        prefix = self.get_meta("base_checkpoint_prefix")
        sha = self.get_meta("base_checkpoint_sha256")
        if not prefix or not sha:
            genesis = self.get_genesis()
            if genesis is None:
                return None
            prefix = str(genesis.get("checkpoint_prefix") or "")
            sha = str(genesis.get("checkpoint_sha256") or "")
        if not prefix:
            return None
        prefix = prefix.rstrip("/")
        base_url = self.get_meta("base_checkpoint_base_url")
        manifest_url = self.get_meta("base_checkpoint_manifest_url")
        if not base_url and r2_public_url:
            base_url = f"{str(r2_public_url).rstrip('/')}/{prefix}"
        if not manifest_url and base_url:
            manifest_url = f"{base_url}/checkpoint_manifest.json"
        out: dict[str, Any] = {
            "prefix": prefix,
            "checkpoint_sha256": sha,
        }
        if manifest_url:
            out["manifest_url"] = manifest_url
        if base_url:
            out["base_url"] = base_url
        return out

    def get_log_head_reset_fields(self, *, r2_public_url: Optional[str] = None) -> dict[str, Any]:
        return {
            "last_reset_seq": self.get_last_reset_seq(),
            "last_reset_block": self.get_last_reset_block(),
            "base_checkpoint": self.get_base_checkpoint(r2_public_url=r2_public_url),
            "llms_version": self.get_meta("llms_version"),
            "breaking_change_at": self.get_meta("breaking_change_at"),
            "current_run": self.get_meta("active_run_id"),
        }

    # ----------------------------------------------------------- commitments
    def record_block_commitments(
        self,
        block_number: int,
        commitments: list[dict[str, Any]],
    ) -> int:
        """Atomically insert all commitments for a block and update last_scanned_block."""
        now = _utc_now()
        inserted = 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for c in commitments:
                    cur = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO stream_commitments (
                            block_number, extrinsic_index, uid, hotkey,
                            sha256_hex, object_key, commit_timestamp_utc,
                            raw_payload, status, attempts, created_at_utc, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                        """,
                        (
                            int(c["block_number"]),
                            int(c["extrinsic_index"]),
                            int(c["uid"]),
                            str(c["hotkey"]),
                            str(c["sha256_hex"]).lower(),
                            str(c["object_key"]),
                            str(c.get("commit_timestamp_utc") or now),
                            str(c.get("raw_payload") or ""),
                            now,
                            now,
                        ),
                    )
                    if cur.rowcount > 0:
                        inserted += 1
                self._conn.execute(
                    """
                    INSERT INTO stream_meta (key, value, updated_at_utc)
                    VALUES ('last_scanned_block', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (str(int(block_number)), now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return inserted

    def list_commitments_by_status(
        self, status: str, *, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM stream_commitments
                WHERE status = ?
                ORDER BY block_number ASC, extrinsic_index ASC
                LIMIT ?
                """,
                (status, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_next_unapplied_commitment(self) -> Optional[dict[str, Any]]:
        """Return the earliest commitment in (block_number, extrinsic_index) order not yet applied or skipped."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM stream_commitments
                WHERE status IN ('pending', 'downloading', 'ready', 'rejected')
                ORDER BY block_number ASC, extrinsic_index ASC
                LIMIT 1
                """
            ).fetchone()
            return dict(row) if row is not None else None

    def reset_orphaned_downloading_commitments(self) -> int:
        """Startup recovery: a restart kills in-flight downloads, so return them to pending.

        Prefetch only picks up 'pending' rows while apply waits on the earliest unapplied
        row, so a commitment left in 'downloading' by a restart would stall the queue.
        """
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE stream_commitments
                SET status = 'pending',
                    staged_path = NULL,
                    updated_at_utc = ?
                WHERE status = 'downloading'
                """,
                (now,),
            )
            return int(cur.rowcount or 0)

    def requeue_missing_staged_commitment(
        self, block_number: int, extrinsic_index: int
    ) -> None:
        """Reset a ready commitment whose staged file vanished back to pending for R2 re-download."""
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                UPDATE stream_commitments
                SET status = 'pending',
                    staged_path = NULL,
                    reject_reason = NULL,
                    updated_at_utc = ?
                WHERE block_number = ? AND extrinsic_index = ?
                """,
                (now, int(block_number), int(extrinsic_index)),
            )

    def update_commitment_status(
        self,
        block_number: int,
        extrinsic_index: int,
        status: str,
        *,
        staged_path: Optional[str] = None,
        reject_reason: Optional[str] = None,
        increment_attempts: bool = False,
    ) -> None:
        now = _utc_now()
        with self._lock:
            if increment_attempts:
                self._conn.execute(
                    """
                    UPDATE stream_commitments
                    SET status = ?,
                        staged_path = COALESCE(?, staged_path),
                        reject_reason = COALESCE(?, reject_reason),
                        attempts = attempts + 1,
                        updated_at_utc = ?
                    WHERE block_number = ? AND extrinsic_index = ?
                    """,
                    (
                        status,
                        staged_path,
                        reject_reason,
                        now,
                        int(block_number),
                        int(extrinsic_index),
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE stream_commitments
                    SET status = ?,
                        staged_path = COALESCE(?, staged_path),
                        reject_reason = COALESCE(?, reject_reason),
                        updated_at_utc = ?
                    WHERE block_number = ? AND extrinsic_index = ?
                    """,
                    (
                        status,
                        staged_path,
                        reject_reason,
                        now,
                        int(block_number),
                        int(extrinsic_index),
                    ),
                )

    def count_commitments(self, status: Optional[str] = None) -> int:
        with self._lock:
            if status is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM stream_commitments"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM stream_commitments WHERE status = ?",
                    (status,),
                ).fetchone()
            return int(row["c"]) if row else 0

    def count_queue_depth(self) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS c FROM stream_commitments
                WHERE status IN ('pending', 'downloading', 'ready')
                """
            ).fetchone()
            return int(row["c"]) if row else 0

    def list_unapplied_commitments(self, *, limit: int = 64) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM stream_commitments
                WHERE status IN ('pending', 'downloading', 'ready')
                ORDER BY block_number ASC, extrinsic_index ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_last_applied_block_for_hotkey(self, hotkey: str) -> Optional[int]:
        with self._lock:
            last_reset_seq = self.get_last_reset_seq()
            if last_reset_seq is not None:
                row = self._conn.execute(
                    """
                    SELECT MAX(block_number) AS b FROM stream_updates
                    WHERE hotkey = ?
                      AND COALESCE(entry_type, 'update') = 'update'
                      AND seq > ?
                    """,
                    (str(hotkey), int(last_reset_seq)),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT MAX(block_number) AS b FROM stream_updates
                    WHERE hotkey = ?
                      AND COALESCE(entry_type, 'update') = 'update'
                    """,
                    (str(hotkey),),
                ).fetchone()
            if row is None or row["b"] is None:
                return None
            return int(row["b"])

    def record_skipped_commitment(
        self,
        *,
        block_number: int,
        extrinsic_index: int,
        uid: int,
        hotkey: str,
        commit_timestamp_utc: str,
        sha256_hex: str,
        reason: str,
        prev_applied_block: Optional[int] = None,
        min_spacing_blocks: Optional[int] = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO stream_skips
                        (block_number, extrinsic_index, uid, hotkey, commit_timestamp_utc,
                         sha256_hex, reason, prev_applied_block, min_spacing_blocks, skipped_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(block_number),
                        int(extrinsic_index),
                        int(uid),
                        str(hotkey),
                        str(commit_timestamp_utc),
                        str(sha256_hex).lower(),
                        str(reason),
                        int(prev_applied_block) if prev_applied_block is not None else None,
                        int(min_spacing_blocks) if min_spacing_blocks is not None else None,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE stream_commitments
                    SET status = 'skipped',
                        staged_path = NULL,
                        reject_reason = ?,
                        updated_at_utc = ?
                    WHERE block_number = ? AND extrinsic_index = ?
                    """,
                    (str(reason), now, int(block_number), int(extrinsic_index)),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {
            "uid": int(uid),
            "hotkey": str(hotkey),
            "block": int(block_number),
            "extrinsic_index": int(extrinsic_index),
            "commit_timestamp_utc": str(commit_timestamp_utc),
            "sha256_hex": str(sha256_hex).lower(),
            "reason": str(reason),
            "prev_applied_block": int(prev_applied_block) if prev_applied_block is not None else None,
            "min_spacing_blocks": int(min_spacing_blocks) if min_spacing_blocks is not None else None,
            "skipped_at_utc": now,
        }

    def list_recent_skips(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM stream_skips
                ORDER BY block_number DESC, extrinsic_index DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [
                {
                    "uid": int(r["uid"]),
                    "hotkey": str(r["hotkey"]),
                    "block": int(r["block_number"]),
                    "extrinsic_index": int(r["extrinsic_index"]),
                    "commit_timestamp_utc": str(r["commit_timestamp_utc"]),
                    "sha256_hex": str(r["sha256_hex"]),
                    "reason": str(r["reason"]),
                    "prev_applied_block": (
                        int(r["prev_applied_block"])
                        if r["prev_applied_block"] is not None
                        else None
                    ),
                    "min_spacing_blocks": (
                        int(r["min_spacing_blocks"])
                        if r["min_spacing_blocks"] is not None
                        else None
                    ),
                    "skipped_at_utc": str(r["skipped_at_utc"]),
                }
                for r in rows
            ]

    def count_skips(self, reason: Optional[str] = None) -> int:
        with self._lock:
            if reason is None:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM stream_skips").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM stream_skips WHERE reason = ?",
                    (str(reason),),
                ).fetchone()
            return int(row["c"]) if row else 0

    # --------------------------------------------------------------- updates
    def record_applied_update(
        self,
        *,
        seq: int,
        prev_head_hash: str,
        head_hash: str,
        uid: int,
        hotkey: str,
        block_number: int,
        extrinsic_index: int,
        commit_timestamp_utc: str,
        update_sha256: str,
        public_key: str,
        local_path: Optional[str],
        base_head_seq: int,
        norm_cap_ratio: float,
        tensor_scales_hex: dict[str, str],
        checkpoint_snap: bool,
        checkpoint_prefix: Optional[str] = None,
        checkpoint_sha256: Optional[str] = None,
        checkpoint_local_dir: Optional[str] = None,
        fragment_id: Optional[int] = None,
        fragment_name: Optional[str] = None,
        applied_at_utc: Optional[str] = None,
        defer_checkpoint_meta: bool = False,
    ) -> dict[str, Any]:
        now = applied_at_utc or _utc_now()
        scales_json = json.dumps(tensor_scales_hex, sort_keys=True, separators=(",", ":"))
        norm_capped_count = len(tensor_scales_hex)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO stream_updates (
                        seq, prev_head_hash, head_hash, uid, hotkey,
                        block_number, extrinsic_index, commit_timestamp_utc,
                        update_sha256, public_key, local_path, base_head_seq,
                        norm_cap_ratio, tensor_scales_hex_json, norm_capped_count,
                        checkpoint_snap, checkpoint_prefix, checkpoint_sha256,
                        fragment_id, fragment_name, applied_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(seq),
                        prev_head_hash,
                        head_hash,
                        int(uid),
                        hotkey,
                        int(block_number),
                        int(extrinsic_index),
                        commit_timestamp_utc,
                        update_sha256,
                        public_key,
                        local_path,
                        int(base_head_seq),
                        float(norm_cap_ratio),
                        scales_json,
                        int(norm_capped_count),
                        1 if checkpoint_snap else 0,
                        checkpoint_prefix,
                        checkpoint_sha256,
                        int(fragment_id) if fragment_id is not None else None,
                        str(fragment_name) if fragment_name is not None else None,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE stream_commitments
                    SET status = 'applied', updated_at_utc = ?
                    WHERE block_number = ? AND extrinsic_index = ?
                    """,
                    (now, int(block_number), int(extrinsic_index)),
                )
                meta_updates = [
                    ("head_seq", str(int(seq))),
                    ("head_hash", head_hash),
                ]
                # defer_checkpoint_meta: the checkpoint files are still being written in the
                # background, so recovery must keep using the previous complete checkpoint
                # until update_checkpoint_info() records the finished one.
                if checkpoint_snap and not defer_checkpoint_meta:
                    meta_updates.append(("last_checkpoint_seq", str(int(seq))))
                    meta_updates.append(("last_checkpoint_at_utc", now))
                    if checkpoint_sha256:
                        meta_updates.append(("last_checkpoint_sha256", checkpoint_sha256))
                    if checkpoint_prefix:
                        meta_updates.append(("last_checkpoint_prefix", checkpoint_prefix))
                    if checkpoint_local_dir:
                        meta_updates.append(("last_checkpoint_local_dir", checkpoint_local_dir))
                for mk, mv in meta_updates:
                    self._conn.execute(
                        """
                        INSERT INTO stream_meta (key, value, updated_at_utc)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at_utc = excluded.updated_at_utc
                        """,
                        (mk, mv, now),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        return {
            "seq": int(seq),
            "kind": "update",
            "prev_head_hash": prev_head_hash,
            "head_hash": head_hash,
            "uid": int(uid),
            "hotkey": hotkey,
            "block_number": int(block_number),
            "extrinsic_index": int(extrinsic_index),
            "commit_timestamp_utc": commit_timestamp_utc,
            "update_sha256": update_sha256,
            "public_key": public_key,
            "base_head_seq": int(base_head_seq),
            "norm_cap_ratio": float(norm_cap_ratio),
            "tensor_scales_hex": dict(tensor_scales_hex),
            "norm_capped_count": int(norm_capped_count),
            "checkpoint_snap": bool(checkpoint_snap),
            "applied_at_utc": now,
        }

    def record_reset(
        self,
        *,
        seq: int,
        prev_head_hash: str,
        head_hash: str,
        reset_block: int,
        reason: str,
        checkpoint_prefix: str,
        checkpoint_sha256: str,
        local_checkpoint_dir: Optional[str] = None,
        r2_public_url: Optional[str] = None,
        applied_at_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        """Atomically record a type='reset' log entry, update checkpoint/reset meta, and drop pre-reset queued commits."""
        now = applied_at_utc or _utc_now()
        prefix = str(checkpoint_prefix).rstrip("/")
        sha = str(checkpoint_sha256).lower()
        base_url = f"{str(r2_public_url).rstrip('/')}/{prefix}" if r2_public_url else None
        manifest_url = f"{base_url}/checkpoint_manifest.json" if base_url else None

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO stream_updates (
                        seq, prev_head_hash, head_hash, uid, hotkey,
                        block_number, extrinsic_index, commit_timestamp_utc,
                        update_sha256, public_key, local_path, base_head_seq,
                        norm_cap_ratio, tensor_scales_hex_json, norm_capped_count,
                        checkpoint_snap, checkpoint_prefix, checkpoint_sha256,
                        entry_type, reset_reason, applied_at_utc
                    ) VALUES (?, ?, ?, -1, '', ?, -1, ?, '', '', ?, 0, 0.0, '{}', 0, 1, ?, ?, 'reset', ?, ?)
                    """,
                    (
                        int(seq),
                        str(prev_head_hash),
                        str(head_hash),
                        int(reset_block),
                        now,
                        str(local_checkpoint_dir) if local_checkpoint_dir is not None else None,
                        prefix,
                        sha,
                        str(reason),
                        now,
                    ),
                )
                # Drop any still-unapplied commitments with block_number < reset_block
                self._conn.execute(
                    """
                    UPDATE stream_commitments
                    SET status = 'skipped',
                        staged_path = NULL,
                        reject_reason = 'before_reset_block',
                        updated_at_utc = ?
                    WHERE block_number < ?
                      AND status IN ('pending', 'downloading', 'ready')
                    """,
                    (now, int(reset_block)),
                )
                meta_pairs = [
                    ("head_seq", str(int(seq))),
                    ("head_hash", str(head_hash)),
                    ("last_checkpoint_seq", str(int(seq))),
                    ("last_checkpoint_prefix", prefix),
                    ("last_checkpoint_sha256", sha),
                    ("last_checkpoint_at_utc", now),
                    ("last_reset_seq", str(int(seq))),
                    ("last_reset_block", str(int(reset_block))),
                    ("last_reset_reason", str(reason)),
                    ("base_checkpoint_prefix", prefix),
                    ("base_checkpoint_sha256", sha),
                ]
                if local_checkpoint_dir is not None:
                    meta_pairs.append(("last_checkpoint_local_dir", str(local_checkpoint_dir)))
                if base_url is not None:
                    meta_pairs.append(("base_checkpoint_base_url", base_url))
                if manifest_url is not None:
                    meta_pairs.append(("base_checkpoint_manifest_url", manifest_url))
                for mk, mv in meta_pairs:
                    self._conn.execute(
                        """
                        INSERT INTO stream_meta (key, value, updated_at_utc)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at_utc = excluded.updated_at_utc
                        """,
                        (mk, mv, now),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        entry: dict[str, Any] = {
            "type": "reset",
            "kind": "reset",
            "seq": int(seq),
            "prev_head_hash": str(prev_head_hash),
            "head_hash": str(head_hash),
            "reset_block": int(reset_block),
            "reason": str(reason),
            "checkpoint_prefix": prefix,
            "checkpoint_sha256": sha,
            "checkpoint_snap": True,
            "applied_at_utc": now,
        }
        if manifest_url is not None:
            entry["checkpoint_manifest_url"] = manifest_url
        if base_url is not None:
            entry["checkpoint_base_url"] = base_url
        return entry

    def get_update(self, seq: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stream_updates WHERE seq = ?", (int(seq),)
            ).fetchone()
            return self._decode_update_row(row) if row is not None else None

    def list_updates(
        self, *, after_seq: int = 0, up_to_seq: Optional[int] = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            if up_to_seq is None:
                rows = self._conn.execute(
                    "SELECT * FROM stream_updates WHERE seq > ? ORDER BY seq ASC",
                    (int(after_seq),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM stream_updates WHERE seq > ? AND seq <= ? ORDER BY seq ASC",
                    (int(after_seq), int(up_to_seq)),
                ).fetchall()
            return [self._decode_update_row(r) for r in rows]

    def list_reset_seqs(self) -> list[int]:
        """Seqs of type: reset log entries (they are not applied updates)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq FROM stream_updates WHERE COALESCE(entry_type, 'update') = 'reset' ORDER BY seq ASC"
            ).fetchall()
            return [int(r["seq"]) for r in rows]

    def list_recent_updates(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM stream_updates ORDER BY seq DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._decode_update_row(r) for r in rows]

    def update_checkpoint_info(
        self,
        seq: int,
        *,
        checkpoint_prefix: str,
        checkpoint_sha256: str,
        local_dir: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    UPDATE stream_updates
                    SET checkpoint_prefix = ?, checkpoint_sha256 = ?
                    WHERE seq = ?
                    """,
                    (checkpoint_prefix, checkpoint_sha256, int(seq)),
                )
                cur_ckpt = self.get_meta_int("last_checkpoint_seq", 0)
                if seq >= cur_ckpt:
                    pairs = [
                        ("last_checkpoint_seq", str(int(seq))),
                        ("last_checkpoint_prefix", checkpoint_prefix),
                        ("last_checkpoint_sha256", checkpoint_sha256),
                        ("last_checkpoint_at_utc", now),
                    ]
                    if local_dir:
                        pairs.append(("last_checkpoint_local_dir", local_dir))
                    for mk, mv in pairs:
                        self._conn.execute(
                            """
                            INSERT INTO stream_meta (key, value, updated_at_utc)
                            VALUES (?, ?, ?)
                            ON CONFLICT(key) DO UPDATE SET
                                value = excluded.value,
                                updated_at_utc = excluded.updated_at_utc
                            """,
                            (mk, mv, now),
                        )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _decode_update_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tensor_scales_hex"] = json.loads(d.pop("tensor_scales_hex_json"))
        d["checkpoint_snap"] = bool(d["checkpoint_snap"])
        entry_type = d.get("entry_type") or "update"
        d["entry_type"] = entry_type
        if entry_type == "reset":
            d["type"] = "reset"
            d["kind"] = "reset"
            d["reset_block"] = int(d["block_number"])
            d["reason"] = d.get("reset_reason") or ""
        return d

    # ---------------------------------------------------------------- scores
    def next_unscored_for_gpu(
        self, gpu_id: int, num_scorers: int, *, after_seq: int = 0
    ) -> Optional[dict[str, Any]]:
        """Find smallest seq > after_seq with (seq - 1) % num_scorers == gpu_id and not yet scored."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT u.* FROM stream_updates u
                LEFT JOIN stream_scores s ON s.seq = u.seq
                WHERE u.seq > ?
                  AND COALESCE(u.entry_type, 'update') = 'update'
                  AND ((u.seq - 1) % ?) = ?
                  AND s.seq IS NULL
                ORDER BY u.seq ASC
                LIMIT 1
                """,
                (int(after_seq), int(num_scorers), int(gpu_id)),
            ).fetchone()
            return self._decode_update_row(row) if row is not None else None

    def record_score(
        self,
        *,
        seq: int,
        uid: int,
        hotkey: str,
        gpu_id: int,
        seed: int,
        seed_block: int,
        seed_block_hash: str,
        n_seqs: int,
        total_tokens: int,
        loss_before: float,
        loss_after: float,
        delta_loss: float,
        se: float,
        per_seq_before: list[float],
        per_seq_after: list[float],
        eval_seconds: float,
        king_seq: Optional[int] = None,
        crowned: Optional[bool] = None,
        scored_at_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        now = scored_at_utc or _utc_now()
        if king_seq is None:
            resolved = self.resolve_king_for_seq(int(seq))
            king_seq = resolved if resolved is not None else max(0, int(seq) - 1)
        crowned_int = 1 if (crowned if crowned is not None else (float(delta_loss) > 0.0)) else 0
        per_seq_payload = json.dumps(
            {"before": per_seq_before, "after": per_seq_after},
            separators=(",", ":"),
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO stream_scores (
                    seq, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                    n_seqs, total_tokens, loss_before, loss_after, delta_loss,
                    se, per_seq_json, eval_seconds, scored_at_utc, king_seq, crowned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(seq),
                    int(uid),
                    hotkey,
                    int(gpu_id),
                    str(int(seed)),
                    int(seed_block),
                    seed_block_hash,
                    int(n_seqs),
                    int(total_tokens),
                    float(loss_before),
                    float(loss_after),
                    float(delta_loss),
                    float(se),
                    per_seq_payload,
                    float(eval_seconds),
                    now,
                    int(king_seq),
                    crowned_int,
                ),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO stream_score_batches (
                    seq, batch_idx, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                    n_seqs, total_tokens, loss_before, loss_after, delta_loss,
                    se, per_seq_json, eval_seconds, scored_at_utc, king_seq, crowned
                ) VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(seq),
                    int(uid),
                    hotkey,
                    int(gpu_id),
                    str(int(seed)),
                    int(seed_block),
                    seed_block_hash,
                    int(n_seqs),
                    int(total_tokens),
                    float(loss_before),
                    float(loss_after),
                    float(delta_loss),
                    float(se),
                    per_seq_payload,
                    float(eval_seconds),
                    now,
                    int(king_seq),
                    crowned_int,
                ),
            )
        return {
            "seq": int(seq),
            "uid": int(uid),
            "hotkey": hotkey,
            "gpu_id": int(gpu_id),
            "seed": int(seed),
            "seed_block": int(seed_block),
            "seed_block_hash": seed_block_hash,
            "n_seqs": int(n_seqs),
            "total_tokens": int(total_tokens),
            "loss_before": float(loss_before),
            "loss_after": float(loss_after),
            "delta_loss": float(delta_loss),
            "se": float(se),
            "king_seq": int(king_seq),
            "crowned": bool(crowned_int),
            "credit": _compute_credit(delta_loss, se),
            "eval_seconds": float(eval_seconds),
            "scored_at_utc": now,
        }

    def has_unclaimed_unscored_update(
        self,
        *,
        max_block_number: Optional[int] = None,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Fast check: is there an unscored update with no active claim (and ready seed block)?"""
        t_now = float(now_ts) if now_ts is not None else time.time()
        with self._lock:
            if max_block_number is not None:
                row = self._conn.execute(
                    """
                    SELECT 1 FROM stream_updates u
                    LEFT JOIN stream_scores s ON s.seq = u.seq
                    LEFT JOIN stream_score_claims c
                        ON c.seq = u.seq AND c.batch_idx = 0 AND c.lease_expires_at >= ?
                    WHERE s.seq IS NULL
                      AND c.seq IS NULL
                      AND u.block_number <= ?
                    LIMIT 1
                    """,
                    (t_now, int(max_block_number)),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT 1 FROM stream_updates u
                    LEFT JOIN stream_scores s ON s.seq = u.seq
                    LEFT JOIN stream_score_claims c
                        ON c.seq = u.seq AND c.batch_idx = 0 AND c.lease_expires_at >= ?
                    WHERE s.seq IS NULL
                      AND c.seq IS NULL
                    LIMIT 1
                    """,
                    (t_now,),
                ).fetchone()
            return row is not None

    def claim_next_unscored(
        self,
        gpu_id: int,
        *,
        lease_seconds: float = 300.0,
        max_block_number: Optional[int] = None,
        now_ts: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Atomically claim the smallest unscored seq (batch_idx=0) for gpu_id."""
        t_now = float(now_ts) if now_ts is not None else time.time()
        now_iso = _utc_now()
        expires = t_now + max(10.0, float(lease_seconds))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM stream_score_claims WHERE lease_expires_at < ?",
                    (t_now,),
                )
                if max_block_number is not None:
                    row = self._conn.execute(
                        """
                        SELECT u.* FROM stream_updates u
                        LEFT JOIN stream_scores s ON s.seq = u.seq
                        LEFT JOIN stream_score_claims c
                            ON c.seq = u.seq AND c.batch_idx = 0
                        WHERE s.seq IS NULL
                          AND c.seq IS NULL
                          AND u.block_number <= ?
                        ORDER BY u.seq ASC
                        LIMIT 1
                        """,
                        (int(max_block_number),),
                    ).fetchone()
                else:
                    row = self._conn.execute(
                        """
                        SELECT u.* FROM stream_updates u
                        LEFT JOIN stream_scores s ON s.seq = u.seq
                        LEFT JOIN stream_score_claims c
                            ON c.seq = u.seq AND c.batch_idx = 0
                        WHERE s.seq IS NULL
                          AND c.seq IS NULL
                        ORDER BY u.seq ASC
                        LIMIT 1
                        """
                    ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                seq = int(row["seq"])
                self._conn.execute(
                    """
                    INSERT INTO stream_score_claims (seq, batch_idx, gpu_id, claimed_at_utc, lease_expires_at)
                    VALUES (?, 0, ?, ?, ?)
                    """,
                    (seq, int(gpu_id), now_iso, expires),
                )
                self._conn.execute("COMMIT")
                return self._decode_update_row(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise


    # ---------------------------------------------------------------- FIFO slots
    def _ensure_slot_table(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stream_scorer_slots (
                gpu_id INTEGER PRIMARY KEY,
                seq INTEGER NOT NULL UNIQUE,
                assigned_at_utc TEXT
            )
            """
        )

    def sync_scorer_slots(
        self,
        num_scorers: int,
        *,
        max_block_number: Optional[int] = None,
    ) -> dict[int, int]:
        """Reconcile the per-GPU FIFO slots and return {gpu_id: seq}.

        The slots hold the num_scorers most recent applied updates (after the last reset)
        whose seed block is ready. An update that is not slotted yet takes a free slot if one
        exists; otherwise it replaces the oldest slotted update, and that GPU switches to it.
        Existing assignments are otherwise kept, so a GPU stays on its update batch after batch.
        """
        n = max(1, int(num_scorers))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._ensure_slot_table()
                last_reset = self.get_last_reset_seq() or 0
                base_params: list[Any] = [int(last_reset)]
                ready_sql = ""
                if max_block_number is not None:
                    ready_sql = " AND u.block_number <= ?"
                    base_params.append(int(max_block_number))
                # 1. Prioritize unscored ready updates in FIFO order (oldest unscored first)
                #    so all GPUs clear any first-score backlog in parallel.
                #    Batch 0 of seq needs seq-1's crown verdict (K_seq), so only heads whose
                #    predecessor is resolved (or the first head after a reset) are eligible.
                unscored_rows = self._conn.execute(
                    "SELECT u.seq FROM stream_updates u"
                    " LEFT JOIN stream_scores s ON s.seq = u.seq"
                    " LEFT JOIN stream_scores prev ON prev.seq = u.seq - 1"
                    " WHERE COALESCE(u.entry_type, 'update') = 'update'"
                    " AND u.seq > ?" + ready_sql +
                    " AND s.seq IS NULL"
                    " AND (u.seq = ? OR (prev.king_seq IS NOT NULL AND prev.crowned IS NOT NULL))"
                    " ORDER BY u.seq ASC LIMIT ?",
                    tuple(base_params + [int(last_reset) + 1, n]),
                ).fetchall()
                target = [int(r["seq"]) for r in unscored_rows]
                # 2. Fill remaining slots with the most recent scored updates (pure FIFO).
                rem = n - len(target)
                if rem > 0:
                    scored_rows = self._conn.execute(
                        "SELECT u.seq FROM stream_updates u"
                        " JOIN stream_scores s ON s.seq = u.seq"
                        " WHERE COALESCE(u.entry_type, 'update') = 'update'"
                        " AND u.seq > ?" + ready_sql +
                        " ORDER BY u.seq DESC LIMIT ?",
                        tuple(base_params + [rem]),
                    ).fetchall()
                    target.extend(int(r["seq"]) for r in scored_rows)
                target_set = set(target)
                slots = {
                    int(r["gpu_id"]): int(r["seq"])
                    for r in self._conn.execute("SELECT gpu_id, seq FROM stream_scorer_slots").fetchall()
                }
                for g, s in list(slots.items()):
                    if g >= n or s not in target_set:
                        del slots[g]
                        self._conn.execute("DELETE FROM stream_scorer_slots WHERE gpu_id = ?", (g,))
                held = set(slots.values())
                free = [g for g in range(n) if g not in slots]
                for s in sorted(x for x in target if x not in held):
                    if not free:
                        break
                    g = free.pop(0)
                    slots[g] = s
                    self._conn.execute(
                        "INSERT OR REPLACE INTO stream_scorer_slots (gpu_id, seq, assigned_at_utc) VALUES (?, ?, ?)",
                        (g, s, _utc_now()),
                    )
                self._conn.execute("COMMIT")
                return slots
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_scoring_slots(self) -> list[dict[str, Any]]:
        """Read-only view of occupied FIFO slots for the dashboard (never assigns slots)."""
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'stream_scorer_slots'"
            ).fetchone()
            if exists is None:
                return []
            rows = self._conn.execute(
                """
                SELECT sl.gpu_id, sl.seq, sl.assigned_at_utc, u.uid, u.hotkey,
                       COALESCE((SELECT COUNT(*) FROM stream_score_batches b WHERE b.seq = sl.seq), 0) AS batches
                FROM stream_scorer_slots sl
                JOIN stream_updates u ON u.seq = sl.seq
                ORDER BY sl.gpu_id ASC
                """
            ).fetchall()
            return [
                {
                    "gpu": int(r["gpu_id"]),
                    "seq": int(r["seq"]),
                    "uid": int(r["uid"]),
                    "hotkey": str(r["hotkey"]),
                    "batches_so_far": int(r["batches"]),
                    "since_utc": r["assigned_at_utc"],
                }
                for r in rows
            ]

    def get_scorer_slot(self, gpu_id: int) -> Optional[int]:
        with self._lock:
            self._ensure_slot_table()
            row = self._conn.execute(
                "SELECT seq FROM stream_scorer_slots WHERE gpu_id = ?", (int(gpu_id),)
            ).fetchone()
            return int(row["seq"]) if row is not None else None

    def claim_slot_batch(
        self,
        gpu_id: int,
        num_scorers: int,
        *,
        lease_seconds: float = 300.0,
        max_block_number: Optional[int] = None,
        now_ts: Optional[float] = None,
    ) -> Optional[tuple[dict[str, Any], int]]:
        """Sync FIFO slots, then claim this GPU's next batch on its slotted update.

        batch_idx is the next deterministic index for that update (0, 1, 2, ...), skipping
        any index already recorded or actively claimed.
        """
        self.sync_scorer_slots(num_scorers, max_block_number=max_block_number)
        t_now = float(now_ts) if now_ts is not None else time.time()
        now_iso = _utc_now()
        expires = t_now + max(10.0, float(lease_seconds))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM stream_score_claims WHERE lease_expires_at < ?", (t_now,)
                )
                slot = self._conn.execute(
                    "SELECT seq FROM stream_scorer_slots WHERE gpu_id = ?", (int(gpu_id),)
                ).fetchone()
                if slot is None:
                    self._conn.execute("COMMIT")
                    return None
                seq = int(slot["seq"])
                row = self._conn.execute("SELECT * FROM stream_updates WHERE seq = ?", (seq,)).fetchone()
                nxt = self._conn.execute(
                    """
                    SELECT COALESCE(MAX(b), -1) + 1 AS n FROM (
                        SELECT batch_idx AS b FROM stream_score_batches WHERE seq = ?
                        UNION ALL
                        SELECT batch_idx AS b FROM stream_score_claims WHERE seq = ?
                    )
                    """,
                    (seq, seq),
                ).fetchone()
                batch_idx = int(nxt["n"])
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO stream_score_claims (seq, batch_idx, gpu_id, claimed_at_utc, lease_expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (seq, batch_idx, int(gpu_id), now_iso, expires),
                )
                self._conn.execute("COMMIT")
                return self._decode_update_row(row), batch_idx
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def release_score_claim(
        self, seq: int, batch_idx: int, gpu_id: Optional[int] = None
    ) -> None:
        with self._lock:
            if gpu_id is None:
                self._conn.execute(
                    "DELETE FROM stream_score_claims WHERE seq = ? AND batch_idx = ?",
                    (int(seq), int(batch_idx)),
                )
            else:
                self._conn.execute(
                    "DELETE FROM stream_score_claims WHERE seq = ? AND batch_idx = ? AND gpu_id = ?",
                    (int(seq), int(batch_idx), int(gpu_id)),
                )

    def release_all_claims_for_gpu(self, gpu_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM stream_score_claims WHERE gpu_id = ?",
                (int(gpu_id),),
            )

    def record_score_batch(
        self,
        *,
        seq: int,
        batch_idx: int,
        uid: int,
        hotkey: str,
        gpu_id: int,
        seed: int,
        seed_block: int,
        seed_block_hash: str,
        n_seqs: int,
        total_tokens: int,
        loss_before: float,
        loss_after: float,
        delta_loss: float,
        se: float,
        per_seq_before: list[float],
        per_seq_after: list[float],
        eval_seconds: float,
        king_seq: Optional[int] = None,
        crowned: Optional[bool] = None,
        scored_at_utc: Optional[str] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Persist one evaluation batch and atomically update the aggregated stream_scores row."""
        now = scored_at_utc or _utc_now()
        if king_seq is None:
            resolved = self.resolve_king_for_seq(int(seq))
            king_seq = resolved if resolved is not None else max(0, int(seq) - 1)
        batch_crowned_int = 1 if (crowned if crowned is not None else (float(delta_loss) > 0.0)) else 0
        batch_per_seq_payload = json.dumps(
            {"before": per_seq_before, "after": per_seq_after},
            separators=(",", ":"),
        )
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO stream_score_batches (
                        seq, batch_idx, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                        n_seqs, total_tokens, loss_before, loss_after, delta_loss,
                        se, per_seq_json, eval_seconds, scored_at_utc, king_seq, crowned
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(seq),
                        int(batch_idx),
                        int(uid),
                        hotkey,
                        int(gpu_id),
                        str(int(seed)),
                        int(seed_block),
                        seed_block_hash,
                        int(n_seqs),
                        int(total_tokens),
                        float(loss_before),
                        float(loss_after),
                        float(delta_loss),
                        float(se),
                        batch_per_seq_payload,
                        float(eval_seconds),
                        now,
                        int(king_seq),
                        batch_crowned_int,
                    ),
                )
                self._conn.execute(
                    "DELETE FROM stream_score_claims WHERE seq = ? AND batch_idx = ?",
                    (int(seq), int(batch_idx)),
                )
                batch_rows = self._conn.execute(
                    "SELECT * FROM stream_score_batches WHERE seq = ? ORDER BY batch_idx ASC",
                    (int(seq),),
                ).fetchall()

                agg_tokens = 0
                sum_lb = 0.0
                sum_la = 0.0
                agg_eval_s = 0.0
                all_before: list[float] = []
                all_after: list[float] = []
                for br in batch_rows:
                    toks = int(br["total_tokens"])
                    agg_tokens += toks
                    sum_lb += float(br["loss_before"]) * toks
                    sum_la += float(br["loss_after"]) * toks
                    agg_eval_s += float(br["eval_seconds"])
                    ps = json.loads(br["per_seq_json"])
                    all_before.extend(float(x) for x in ps.get("before", []))
                    all_after.extend(float(x) for x in ps.get("after", []))

                agg_n_seqs = len(all_before)
                agg_lb = sum_lb / max(1, agg_tokens)
                agg_la = sum_la / max(1, agg_tokens)
                agg_delta = float(agg_lb - agg_la)
                diffs = [b - a for b, a in zip(all_before, all_after)]
                if len(diffs) > 1:
                    mean_d = sum(diffs) / len(diffs)
                    var_d = sum((d - mean_d) ** 2 for d in diffs) / (len(diffs) - 1)
                    agg_se = math.sqrt(max(0.0, var_d)) / math.sqrt(len(diffs))
                else:
                    agg_se = 0.0

                b0 = batch_rows[0]
                agg_king_seq = int(b0["king_seq"]) if b0["king_seq"] is not None else int(king_seq)
                agg_crowned_int = (
                    int(b0["crowned"])
                    if b0["crowned"] is not None
                    else (1 if float(b0["delta_loss"]) > 0.0 else 0)
                )
                agg_per_seq_payload = json.dumps(
                    {"before": all_before, "after": all_after},
                    separators=(",", ":"),
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO stream_scores (
                        seq, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                        n_seqs, total_tokens, loss_before, loss_after, delta_loss,
                        se, per_seq_json, eval_seconds, scored_at_utc, king_seq, crowned
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(seq),
                        int(b0["uid"]),
                        str(b0["hotkey"]),
                        int(b0["gpu_id"]),
                        str(b0["seed"]),
                        int(b0["seed_block"]),
                        str(b0["seed_block_hash"]),
                        int(agg_n_seqs),
                        int(agg_tokens),
                        float(agg_lb),
                        float(agg_la),
                        float(agg_delta),
                        float(agg_se),
                        agg_per_seq_payload,
                        float(agg_eval_s),
                        now,
                        agg_king_seq,
                        agg_crowned_int,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        batch_rec = {
            "seq": int(seq),
            "batch_idx": int(batch_idx),
            "uid": int(uid),
            "hotkey": hotkey,
            "gpu_id": int(gpu_id),
            "seed": int(seed),
            "seed_block": int(seed_block),
            "seed_block_hash": seed_block_hash,
            "n_seqs": int(n_seqs),
            "total_tokens": int(total_tokens),
            "loss_before": float(loss_before),
            "loss_after": float(loss_after),
            "delta_loss": float(delta_loss),
            "se": float(se),
            "king_seq": int(king_seq),
            "crowned": bool(batch_crowned_int),
            "credit": _compute_credit(delta_loss, se),
            "eval_seconds": float(eval_seconds),
            "scored_at_utc": now,
        }
        agg_rec = {
            "seq": int(seq),
            "uid": int(b0["uid"]),
            "hotkey": str(b0["hotkey"]),
            "gpu_id": int(b0["gpu_id"]),
            "seed": int(b0["seed"]),
            "seed_block": int(b0["seed_block"]),
            "seed_block_hash": str(b0["seed_block_hash"]),
            "n_seqs": int(agg_n_seqs),
            "total_tokens": int(agg_tokens),
            "eval_batches": len(batch_rows),
            "loss_before": float(agg_lb),
            "loss_after": float(agg_la),
            "delta_loss": float(agg_delta),
            "se": float(agg_se),
            "king_seq": int(agg_king_seq),
            "crowned": bool(agg_crowned_int),
            "credit": _compute_credit(agg_delta, agg_se),
            "eval_seconds": float(agg_eval_s),
            "scored_at_utc": now,
        }
        return batch_rec, agg_rec

    def list_score_batches(self, seq: Optional[int] = None) -> list[dict[str, Any]]:
        with self._lock:
            if seq is None:
                rows = self._conn.execute(
                    "SELECT * FROM stream_score_batches ORDER BY seq ASC, batch_idx ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM stream_score_batches WHERE seq = ? ORDER BY batch_idx ASC",
                    (int(seq),),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_score_batch_counts(self) -> dict[int, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, COUNT(*) AS cnt FROM stream_score_batches GROUP BY seq"
            ).fetchall()
            return {int(r["seq"]): int(r["cnt"]) for r in rows}

    def list_all_scores(self) -> list[dict[str, Any]]:
        """Return all aggregated score summary dicts ordered by seq ASC (for scores.jsonl)."""
        counts = self.get_score_batch_counts()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash,
                       n_seqs, total_tokens, loss_before, loss_after, delta_loss,
                       se, eval_seconds, scored_at_utc, king_seq, crowned
                FROM stream_scores
                ORDER BY seq ASC
                """
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                seq = int(r["seq"])
                out.append(
                    {
                        "seq": seq,
                        "uid": int(r["uid"]),
                        "hotkey": str(r["hotkey"]),
                        "gpu_id": int(r["gpu_id"]),
                        "seed": int(r["seed"]),
                        "seed_block": int(r["seed_block"]),
                        "seed_block_hash": str(r["seed_block_hash"]),
                        "n_seqs": int(r["n_seqs"]),
                        "total_tokens": int(r["total_tokens"]),
                        "eval_batches": int(counts.get(seq, 1)),
                        "loss_before": float(r["loss_before"]),
                        "loss_after": float(r["loss_after"]),
                        "delta_loss": float(r["delta_loss"]),
                        "se": float(r["se"]),
                        "king_seq": int(r["king_seq"]) if r["king_seq"] is not None else None,
                        "crowned": bool(r["crowned"]) if r["crowned"] is not None else None,
                        "credit": _compute_credit(r["delta_loss"], r["se"]),
                        "eval_seconds": float(r["eval_seconds"]),
                        "scored_at_utc": str(r["scored_at_utc"]),
                    }
                )
            return out

    def get_score(self, seq: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stream_scores WHERE seq = ?", (int(seq),)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_scores_with_timestamps(
        self, *, since_commit_utc: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Return scored updates joined with stream_updates.commit_timestamp_utc and block_number."""
        with self._lock:
            if since_commit_utc:
                rows = self._conn.execute(
                    """
                    SELECT s.*, u.commit_timestamp_utc, u.block_number AS block_number
                    FROM stream_scores s
                    JOIN stream_updates u ON u.seq = s.seq
                    WHERE u.commit_timestamp_utc >= ?
                    ORDER BY s.seq ASC
                    """,
                    (since_commit_utc,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT s.*, u.commit_timestamp_utc, u.block_number AS block_number
                    FROM stream_scores s
                    JOIN stream_updates u ON u.seq = s.seq
                    ORDER BY s.seq ASC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    def count_scores(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM stream_scores").fetchone()
            return int(row["c"]) if row else 0

    def update_scorer_heartbeat(
        self, gpu_id: int, *, current_seq: int, last_scored_seq: int
    ) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO stream_scorer_heartbeats (gpu_id, current_seq, last_scored_seq, updated_at_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(gpu_id) DO UPDATE SET
                    current_seq = excluded.current_seq,
                    last_scored_seq = excluded.last_scored_seq,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (int(gpu_id), int(current_seq), int(last_scored_seq), now),
            )

    def get_scorer_heartbeats(self) -> dict[int, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM stream_scorer_heartbeats ORDER BY gpu_id ASC"
            ).fetchall()
            return {int(r["gpu_id"]): dict(r) for r in rows}

    # --------------------------------------------------------------- weights
    def record_weight_submission(
        self,
        *,
        block_number: Optional[int],
        tx_hash: Optional[str],
        is_success: bool,
        dry_run: bool,
        dests: list[int],
        weights_u16: list[int],
        scores: dict[str, float],
        error: Optional[str] = None,
        submitted_at_utc: Optional[str] = None,
    ) -> None:
        now = submitted_at_utc or _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO stream_weight_submissions (
                    submitted_at_utc, block_number, tx_hash, is_success, dry_run,
                    dests_json, weights_u16_json, scores_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    None if block_number is None else int(block_number),
                    tx_hash,
                    1 if is_success else 0,
                    1 if dry_run else 0,
                    json.dumps(dests),
                    json.dumps(weights_u16),
                    json.dumps(scores, sort_keys=True),
                    error,
                ),
            )

    def get_latest_weight_submission(self) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stream_weight_submissions ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["dests"] = json.loads(d.pop("dests_json"))
            d["weights_u16"] = json.loads(d.pop("weights_u16_json"))
            d["scores"] = json.loads(d.pop("scores_json"))
            d["is_success"] = bool(d["is_success"])
            d["dry_run"] = bool(d["dry_run"])
            return d

    @staticmethod
    def _decode_weight_window_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        raw_last = json.loads(d.pop("last_shares_json"))
        raw_acc = json.loads(d.pop("accumulated_json"))
        d["last_shares"] = {int(k): float(v) for k, v in raw_last.items()}
        d["accumulated"] = {int(k): float(v) for k, v in raw_acc.items()}
        d["tempo_start_block"] = int(d["tempo_start_block"])
        d["tempo_end_block"] = int(d["tempo_end_block"])
        d["tempo"] = int(d["tempo"])
        d["last_accumulated_block"] = int(d["last_accumulated_block"])
        d["total_blocks"] = int(d["total_blocks"])
        if d["submitted_block"] is not None:
            d["submitted_block"] = int(d["submitted_block"])
        return d

    def get_weight_window(self, tempo_start_block: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stream_weight_windows WHERE tempo_start_block = ?",
                (int(tempo_start_block),),
            ).fetchone()
            return self._decode_weight_window_row(row) if row is not None else None

    def get_latest_weight_window(self) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stream_weight_windows ORDER BY tempo_start_block DESC LIMIT 1"
            ).fetchone()
            return self._decode_weight_window_row(row) if row is not None else None

    def list_weight_intervals(self, tempo_start_block: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM stream_weight_intervals WHERE tempo_start_block = ? ORDER BY start_block ASC, end_block ASC",
                (int(tempo_start_block),),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["shares"] = {int(k): float(v) for k, v in json.loads(d.pop("shares_json")).items()}
                out.append(d)
            return out

    def accumulate_weight_window(
        self,
        *,
        tempo_start_block: int,
        tempo_end_block: int,
        tempo: int,
        current_block: int,
        current_shares: dict[int, float],
        updated_at_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        """Idempotently accumulate block-weighted shares for the tempo starting at tempo_start_block.

        - Keyed by (tempo_start_block, start_block, end_block) so retries/restarts never double-count.
        - On tempo boundary crossing (a prior window exists with start < tempo_start_block), closes
          any remaining blocks of the prior window up to tempo_start_block and credits
          (tempo_start_block, current_block] in the new window using the prior share vector so
          zero blocks are lost across boundaries.
        - On cold start mid-tempo (no prior window), starts accumulating from current_block with
          total_blocks=0 and last_shares=current_shares.
        """
        w_start = int(tempo_start_block)
        w_end = int(tempo_end_block)
        t_len = int(tempo)
        cur_blk = int(current_block)
        now = updated_at_utc or _utc_now()
        clean_shares = {int(u): float(v) for u, v in current_shares.items() if math.isfinite(float(v)) and float(v) > 0.0}
        clean_shares_json = json.dumps({str(k): v for k, v in sorted(clean_shares.items())}, sort_keys=True)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM stream_weight_windows WHERE tempo_start_block = ?",
                    (w_start,),
                ).fetchone()

                if row is None:
                    prev_row = self._conn.execute(
                        "SELECT * FROM stream_weight_windows WHERE tempo_start_block < ? ORDER BY tempo_start_block DESC LIMIT 1",
                        (w_start,),
                    ).fetchone()
                    accum: dict[int, float] = {}
                    total_blocks = 0
                    carry_shares: Optional[dict[int, float]] = None

                    if prev_row is not None:
                        prev = self._decode_weight_window_row(prev_row)
                        carry_shares = dict(prev["last_shares"])
                        prev_last_blk = int(prev["last_accumulated_block"])
                        if w_start > prev_last_blk and carry_shares:
                            prev_delta = w_start - prev_last_blk
                            prev_acc = dict(prev["accumulated"])
                            for u, sh in carry_shares.items():
                                prev_acc[u] = prev_acc.get(u, 0.0) + sh * prev_delta
                            prev_total = int(prev["total_blocks"]) + prev_delta
                            carry_json = json.dumps({str(k): v for k, v in sorted(carry_shares.items())}, sort_keys=True)
                            self._conn.execute(
                                """
                                INSERT OR IGNORE INTO stream_weight_intervals (
                                    tempo_start_block, start_block, end_block, blocks, shares_json, recorded_at_utc
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (prev["tempo_start_block"], prev_last_blk, w_start, prev_delta, carry_json, now),
                            )
                            self._conn.execute(
                                """
                                UPDATE stream_weight_windows
                                SET last_accumulated_block = ?,
                                    accumulated_json = ?,
                                    total_blocks = ?,
                                    updated_at_utc = ?
                                WHERE tempo_start_block = ?
                                """,
                                (
                                    w_start,
                                    json.dumps({str(k): v for k, v in sorted(prev_acc.items())}, sort_keys=True),
                                    prev_total,
                                    now,
                                    prev["tempo_start_block"],
                                ),
                            )
                        if cur_blk > w_start and carry_shares:
                            init_delta = cur_blk - w_start
                            for u, sh in carry_shares.items():
                                accum[u] = accum.get(u, 0.0) + sh * init_delta
                            total_blocks = init_delta
                            carry_json = json.dumps({str(k): v for k, v in sorted(carry_shares.items())}, sort_keys=True)
                            self._conn.execute(
                                """
                                INSERT OR IGNORE INTO stream_weight_intervals (
                                    tempo_start_block, start_block, end_block, blocks, shares_json, recorded_at_utc
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (w_start, w_start, cur_blk, init_delta, carry_json, now),
                            )

                    acc_json = json.dumps({str(k): v for k, v in sorted(accum.items())}, sort_keys=True)
                    self._conn.execute(
                        """
                        INSERT INTO stream_weight_windows (
                            tempo_start_block, tempo_end_block, tempo,
                            last_accumulated_block, last_shares_json, accumulated_json,
                            total_blocks, submitted_block, submitted_tx_hash, submitted_at_utc, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?)
                        """,
                        (w_start, w_end, t_len, cur_blk, clean_shares_json, acc_json, total_blocks, now),
                    )
                else:
                    existing = self._decode_weight_window_row(row)
                    last_blk = int(existing["last_accumulated_block"])
                    prev_shares = dict(existing["last_shares"])
                    accum = dict(existing["accumulated"])
                    total_blocks = int(existing["total_blocks"])

                    if cur_blk > last_blk:
                        delta_blocks = cur_blk - last_blk
                        prev_json = json.dumps({str(k): v for k, v in sorted(prev_shares.items())}, sort_keys=True)
                        cur = self._conn.execute(
                            """
                            INSERT OR IGNORE INTO stream_weight_intervals (
                                tempo_start_block, start_block, end_block, blocks, shares_json, recorded_at_utc
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (w_start, last_blk, cur_blk, delta_blocks, prev_json, now),
                        )
                        if cur.rowcount > 0:
                            for u, sh in prev_shares.items():
                                accum[u] = accum.get(u, 0.0) + sh * delta_blocks
                            total_blocks += delta_blocks
                        self._conn.execute(
                            """
                            UPDATE stream_weight_windows
                            SET tempo_end_block = ?,
                                tempo = ?,
                                last_accumulated_block = ?,
                                last_shares_json = ?,
                                accumulated_json = ?,
                                total_blocks = ?,
                                updated_at_utc = ?
                            WHERE tempo_start_block = ?
                            """,
                            (
                                w_end,
                                t_len,
                                cur_blk,
                                clean_shares_json,
                                json.dumps({str(k): v for k, v in sorted(accum.items())}, sort_keys=True),
                                total_blocks,
                                now,
                                w_start,
                            ),
                        )
                    elif cur_blk == last_blk:
                        self._conn.execute(
                            """
                            UPDATE stream_weight_windows
                            SET tempo_end_block = ?,
                                tempo = ?,
                                last_shares_json = ?,
                                updated_at_utc = ?
                            WHERE tempo_start_block = ?
                            """,
                            (w_end, t_len, clean_shares_json, now, w_start),
                        )
                    # If cur_blk < last_blk (stale RPC read), ignore to stay monotonic & idempotent.

                updated_row = self._conn.execute(
                    "SELECT * FROM stream_weight_windows WHERE tempo_start_block = ?",
                    (w_start,),
                ).fetchone()
                self._conn.execute("COMMIT")
                return self._decode_weight_window_row(updated_row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_weight_window_submitted(
        self,
        *,
        tempo_start_block: int,
        submitted_block: Optional[int],
        tx_hash: Optional[str],
        submitted_at_utc: Optional[str] = None,
    ) -> None:
        now = submitted_at_utc or _utc_now()
        with self._lock:
            self._conn.execute(
                """
                UPDATE stream_weight_windows
                SET submitted_block = ?,
                    submitted_tx_hash = ?,
                    submitted_at_utc = ?,
                    updated_at_utc = ?
                WHERE tempo_start_block = ?
                """,
                (
                    None if submitted_block is None else int(submitted_block),
                    tx_hash,
                    now,
                    now,
                    int(tempo_start_block),
                ),
            )

    def get_scores_watermark(self) -> tuple[int, int, str, int]:
        """Lightweight signature for detecting score/head/void changes."""
        with self._lock:
            head_seq = self.get_head_seq()
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(scored_at_utc), '') AS max_ts FROM stream_scores"
            ).fetchone()
            vrow = self._conn.execute("SELECT COUNT(*) AS vcnt FROM stream_voids").fetchone()
            return (
                int(head_seq),
                int(row["cnt"] if row else 0),
                str(row["max_ts"] if row else ""),
                int(vrow["vcnt"] if vrow else 0),
            )

    # ----------------------------------------------------------------- voids
    def void_seq(self, seq: int, reason: str, *, voided_at_utc: Optional[str] = None) -> dict[str, Any]:
        now = voided_at_utc or _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO stream_voids (seq, reason, voided_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(seq) DO UPDATE SET
                    reason = excluded.reason,
                    voided_at_utc = excluded.voided_at_utc
                """,
                (int(seq), str(reason), now),
            )
        return {"seq": int(seq), "reason": str(reason), "voided_at_utc": now}

    def unvoid_seq(self, seq: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM stream_voids WHERE seq = ?", (int(seq),))

    def list_voided_seqs(self) -> dict[int, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, reason, voided_at_utc FROM stream_voids ORDER BY seq ASC"
            ).fetchall()
            return {int(r["seq"]): dict(r) for r in rows}

