"""SQLite WAL state store for the Teutonic Mechanism 1 Async Streaming Validator.

Shared safely across the apply loop process and the 8 detached GPU scorer processes
via SQLite WAL mode and busy_timeout.
"""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional, Union


def _utc_now() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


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
    scored_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scores_hotkey
    ON stream_scores (hotkey, seq);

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

    def get_genesis(self) -> Optional[dict[str, Any]]:
        raw = self.get_meta("genesis_json")
        return json.loads(raw) if raw else None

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
            row = self._conn.execute(
                "SELECT MAX(block_number) AS b FROM stream_updates WHERE hotkey = ?",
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
        applied_at_utc: Optional[str] = None,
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
                        applied_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                if checkpoint_snap:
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
        scored_at_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        now = scored_at_utc or _utc_now()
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
                    se, per_seq_json, eval_seconds, scored_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            "eval_seconds": float(eval_seconds),
            "scored_at_utc": now,
        }

    def get_score(self, seq: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stream_scores WHERE seq = ?", (int(seq),)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_scores_with_timestamps(
        self, *, since_commit_utc: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Return scored updates joined with stream_updates.commit_timestamp_utc."""
        with self._lock:
            if since_commit_utc:
                rows = self._conn.execute(
                    """
                    SELECT s.*, u.commit_timestamp_utc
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
                    SELECT s.*, u.commit_timestamp_utc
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
