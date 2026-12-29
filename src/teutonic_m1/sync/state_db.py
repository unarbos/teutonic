"""SQLite WAL state store for SN3 Run 6 Sync Greedy Sequential Residual."""

from __future__ import annotations

import datetime as _dt
import json
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def utc_now_iso() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def compute_credit(delta_loss: float, se: float = 0.0, *, cap: Optional[float] = None) -> float:
    d = float(delta_loss)
    s = float(se)
    if not (math.isfinite(d) and math.isfinite(s)):
        return 0.0
    credit = max(0.0, d - 2.0 * max(0.0, s))
    if cap is not None:
        credit = min(credit, float(cap))
    return credit


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sync_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_epochs (
    epoch INTEGER PRIMARY KEY,
    open_block INTEGER NOT NULL,
    close_block INTEGER NOT NULL,
    close_block_hash TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    base_checkpoint_prefix TEXT NOT NULL,
    base_checkpoint_local_dir TEXT NOT NULL,
    merged_checkpoint_prefix TEXT,
    merged_checkpoint_sha256 TEXT,
    merged_checkpoint_local_dir TEXT,
    eval_seed TEXT,
    baseline_loss_a REAL,
    baseline_loss_b REAL,
    baseline_bpb_b REAL,
    final_loss_a REAL,
    final_loss_b REAL,
    final_bpb_b REAL,
    eval_seqs_a INTEGER DEFAULT 64,
    eval_seqs_b INTEGER DEFAULT 64,
    eval_tokens_b INTEGER DEFAULT 0,
    total_submissions INTEGER DEFAULT 0,
    valid_submissions INTEGER DEFAULT 0,
    accepted_submissions INTEGER DEFAULT 0,
    opened_at_utc TEXT NOT NULL,
    closed_at_utc TEXT,
    evaluated_at_utc TEXT,
    published_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS sync_submissions (
    epoch INTEGER NOT NULL,
    block_number INTEGER NOT NULL,
    extrinsic_index INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    sha256_hex TEXT NOT NULL,
    object_key TEXT NOT NULL,
    commit_timestamp_utc TEXT NOT NULL,
    update_bytes INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    reject_reason TEXT,
    local_path TEXT,
    screen_alpha REAL,
    screen_gain_a REAL,
    line_alpha REAL,
    loss_a_before REAL,
    loss_a_after REAL,
    loss_b_before REAL,
    loss_b_after REAL,
    delta_loss_b REAL,
    se_b REAL,
    credit REAL DEFAULT 0.0,
    fisher_weight REAL,
    fisher_share REAL,
    rank_order INTEGER,
    eval_seconds REAL,
    created_at_utc TEXT NOT NULL,
    evaluated_at_utc TEXT,
    PRIMARY KEY (epoch, block_number, extrinsic_index)
);

CREATE INDEX IF NOT EXISTS idx_sync_subs_epoch_status
    ON sync_submissions (epoch, status, block_number, extrinsic_index);

CREATE TABLE IF NOT EXISTS sync_carryover_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_run TEXT NOT NULL,
    seq INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    block_number INTEGER NOT NULL,
    delta_loss REAL NOT NULL,
    se REAL NOT NULL,
    credit REAL NOT NULL,
    UNIQUE(source_run, seq)
);
"""


class SyncStateDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=60.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=60000;")
        self._conn.executescript(_SCHEMA_SQL)
        existing_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(sync_submissions)").fetchall()
        }
        for col_name, col_type in (
            ("fisher_weight", "REAL"), ("fisher_share", "REAL"),
            ("banzhaf_raw", "REAL"), ("banzhaf_share", "REAL"),
        ):
            if col_name not in existing_cols:
                self._conn.execute(f"ALTER TABLE sync_submissions ADD COLUMN {col_name} {col_type}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM sync_meta WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sync_meta (key, value, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, str(value), utc_now_iso()),
            )

    def import_stream_carryover(self, stream_db_path: str | Path, source_run: str = "run-0005") -> int:
        """Import scored rows from Run 5 stream_state.db so miner credit decays seamlessly."""
        src = Path(stream_db_path)
        if not src.is_file():
            return 0
        src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30.0)
        src_conn.row_factory = sqlite3.Row
        try:
            rows = src_conn.execute(
                """
                SELECT s.seq, s.uid, s.hotkey, s.delta_loss, s.se, s.king_seq, s.crowned, u.block_number
                FROM stream_scores s
                JOIN stream_updates u ON s.seq = u.seq
                WHERE s.king_seq IS NOT NULL AND s.crowned IS NOT NULL
                ORDER BY s.seq ASC
                """
            ).fetchall()
        finally:
            src_conn.close()

        imported = 0
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                for r in rows:
                    delta = float(r["delta_loss"])
                    se = float(r["se"] or 0.0)
                    cred = compute_credit(delta, se)
                    cur = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO sync_carryover_scores
                            (source_run, seq, uid, hotkey, block_number, delta_loss, se, credit)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            source_run,
                            int(r["seq"]),
                            int(r["uid"]),
                            str(r["hotkey"]),
                            int(r["block_number"]),
                            delta,
                            se,
                            cred,
                        ),
                    )
                    if cur.rowcount > 0:
                        imported += 1
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return imported

    def import_sync_carryover(
        self, prev_sync_db_path: str | Path, source_run: Optional[str] = None
    ) -> int:
        """Import accepted credits and prior carryover from a previous sync_state.db."""
        src = Path(prev_sync_db_path)
        if not src.is_file():
            return 0
        src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30.0)
        src_conn.row_factory = sqlite3.Row
        try:
            if not source_run:
                meta_row = src_conn.execute(
                    "SELECT value FROM sync_meta WHERE key = 'run_id'"
                ).fetchone()
                source_run = str(meta_row["value"]) if meta_row is not None else "prev-sync"
            rows = src_conn.execute(
                """
                SELECT s.rowid AS rid, s.uid, s.hotkey, e.close_block AS block_number,
                       COALESCE(s.delta_loss_b, 0.0) AS delta_loss,
                       COALESCE(s.se_b, 0.0) AS se,
                       s.credit
                FROM sync_submissions s
                JOIN sync_epochs e ON e.epoch = s.epoch
                WHERE s.status IN ('accepted', 'discarded') AND s.credit > 0
                ORDER BY e.epoch ASC, s.block_number ASC, s.extrinsic_index ASC
                """
            ).fetchall()
            prev_carry = src_conn.execute(
                """
                SELECT source_run, seq, uid, hotkey, block_number, delta_loss, se, credit
                FROM sync_carryover_scores
                WHERE credit > 0
                ORDER BY id ASC
                """
            ).fetchall()
        finally:
            src_conn.close()

        imported = 0
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                for r in prev_carry:
                    cur = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO sync_carryover_scores
                            (source_run, seq, uid, hotkey, block_number, delta_loss, se, credit)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(r["source_run"]),
                            int(r["seq"]),
                            int(r["uid"]),
                            str(r["hotkey"]),
                            int(r["block_number"]),
                            float(r["delta_loss"]),
                            float(r["se"]),
                            float(r["credit"]),
                        ),
                    )
                    if cur.rowcount > 0:
                        imported += 1
                for r in rows:
                    cur = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO sync_carryover_scores
                            (source_run, seq, uid, hotkey, block_number, delta_loss, se, credit)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            source_run,
                            int(r["rid"]),
                            int(r["uid"]),
                            str(r["hotkey"]),
                            int(r["block_number"]),
                            float(r["delta_loss"]),
                            float(r["se"]),
                            float(r["credit"]),
                        ),
                    )
                    if cur.rowcount > 0:
                        imported += 1
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return imported

    def open_epoch(
        self,
        *,
        epoch: int,
        open_block: int,
        close_block: int,
        base_checkpoint_prefix: str,
        base_checkpoint_local_dir: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sync_epochs (
                    epoch, open_block, close_block, status,
                    base_checkpoint_prefix, base_checkpoint_local_dir, opened_at_utc
                ) VALUES (?, ?, ?, 'open', ?, ?, ?)
                """,
                (
                    int(epoch),
                    int(open_block),
                    int(close_block),
                    str(base_checkpoint_prefix),
                    str(base_checkpoint_local_dir),
                    now,
                ),
            )
            self.set_meta("current_epoch", str(epoch))
        return self.get_epoch(epoch)  # type: ignore[return-value]

    def get_epoch(self, epoch: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sync_epochs WHERE epoch = ?", (int(epoch),)
            ).fetchone()
            return dict(row) if row is not None else None

    def get_latest_epoch(self) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sync_epochs ORDER BY epoch DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row is not None else None

    def list_epochs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sync_epochs ORDER BY epoch ASC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def update_epoch(self, epoch: int, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [int(epoch)]
        with self._lock:
            self._conn.execute(f"UPDATE sync_epochs SET {cols} WHERE epoch = ?", vals)

    def insert_submission(
        self,
        *,
        epoch: int,
        block_number: int,
        extrinsic_index: int,
        uid: int,
        hotkey: str,
        sha256_hex: str,
        object_key: str,
        commit_timestamp_utc: str,
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO sync_submissions (
                    epoch, block_number, extrinsic_index, uid, hotkey,
                    sha256_hex, object_key, commit_timestamp_utc, status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    int(epoch),
                    int(block_number),
                    int(extrinsic_index),
                    int(uid),
                    str(hotkey),
                    str(sha256_hex).lower(),
                    str(object_key),
                    str(commit_timestamp_utc),
                    utc_now_iso(),
                ),
            )
            return cur.rowcount > 0

    def update_submission(
        self,
        epoch: int,
        block_number: int,
        extrinsic_index: int,
        **fields: Any,
    ) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [int(epoch), int(block_number), int(extrinsic_index)]
        with self._lock:
            self._conn.execute(
                f"UPDATE sync_submissions SET {cols} WHERE epoch = ? AND block_number = ? AND extrinsic_index = ?",
                vals,
            )

    def has_earlier_commit_with_sha(self, sha256_hex: str, block_number: int, extrinsic_index: int) -> bool:
        """True if any non-rejected submission (any epoch, any hotkey) committed this sha256 at an earlier (block, idx).

        Rejected commits (download_failed, wrong slot, ...) don't claim the sha256, so the owner can retry.
        """
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM sync_submissions
                WHERE sha256_hex = ?
                  AND status != 'rejected'
                  AND (block_number < ? OR (block_number = ? AND extrinsic_index < ?))
                LIMIT 1
                """,
                (str(sha256_hex).lower(), int(block_number), int(block_number), int(extrinsic_index)),
            ).fetchone()
            return row is not None

    def list_submissions(
        self,
        epoch: Optional[int] = None,
        status: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if epoch is not None:
            clauses.append("epoch = ?")
            args.append(int(epoch))
        if status is not None:
            clauses.append("status = ?")
            args.append(str(status))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM sync_submissions {where} ORDER BY epoch ASC, block_number ASC, extrinsic_index ASC",
                args,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all_pay_events(self) -> list[dict[str, Any]]:
        """Return unified pay events (Run 5 carryover + Run 6 epoch credits) for 3h block decay."""
        events: list[dict[str, Any]] = []
        with self._lock:
            carry = self._conn.execute(
                "SELECT source_run, seq, uid, hotkey, block_number, delta_loss, se, credit FROM sync_carryover_scores ORDER BY id ASC"
            ).fetchall()
            for r in carry:
                events.append(
                    {
                        "source": "carryover",
                        "seq": int(r["seq"]),
                        "uid": int(r["uid"]),
                        "hotkey": str(r["hotkey"]),
                        "block_number": int(r["block_number"]),
                        "delta_loss": float(r["delta_loss"]),
                        "se": float(r["se"]),
                        "credit": float(r["credit"]),
                    }
                )
            r6 = self._conn.execute(
                """
                SELECT s.epoch, s.uid, s.hotkey, e.close_block, s.delta_loss_b, s.se_b, s.credit
                FROM sync_submissions s
                JOIN sync_epochs e ON s.epoch = e.epoch
                WHERE s.status IN ('accepted', 'discarded', 'screened_out')
                  AND s.credit IS NOT NULL
                ORDER BY s.epoch ASC, s.rank_order ASC
                """
            ).fetchall()
            for idx, r in enumerate(r6, start=1):
                events.append(
                    {
                        "source": self.get_meta("run_id") or "sync",
                        "seq": 1000000 + idx,
                        "epoch": int(r["epoch"]),
                        "uid": int(r["uid"]),
                        "hotkey": str(r["hotkey"]),
                        "block_number": int(r["close_block"]),
                        "delta_loss": float(r["delta_loss_b"] or 0.0),
                        "se": float(r["se_b"] or 0.0),
                        "credit": float(r["credit"] or 0.0),
                    }
                )
        return events
