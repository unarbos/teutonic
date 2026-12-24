"""Crash-safe SQLite (WAL) validator state persistence for Teutonic Mechanism 1.

Persists everything a validator restart would otherwise lose from the in-memory
``FinneyChainLedger._epochs`` dict and the ``run-epoch`` loop:

1. ``epochs``                - epoch lifecycle and block boundaries
2. ``miner_submissions``     - miner submissions and verification status
3. ``upload_authorizations`` - upload authorization (pre-signed URL) history
4. ``eval_jobs``             - evaluation jobs (coalition / LOO) and retries
5. ``scores_and_weights``    - scores and weight publication history

Uses only the stdlib ``sqlite3`` module. Path resolution order:
``--state-db`` CLI flag > ``TEUTONIC_STATE_DB`` env var > default
(``/root/state/validator_state.db`` when running as root, otherwise
``~/.teutonic_m1/validator_state.db``).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator, Optional, Union

STATE_DB_ENV = "TEUTONIC_STATE_DB"
ROOT_DEFAULT_STATE_DB = "/root/state/validator_state.db"
USER_DEFAULT_STATE_DB = "~/.teutonic_m1/validator_state.db"

EPOCH_STATUSES = ("open", "closed", "evaluating", "published", "failed")
SUBMISSION_STATUSES = ("pending", "verified", "rejected", "download_failed")
AUTHORIZATION_STATUSES = ("issued", "skipped", "refreshed")
EVAL_JOB_STATUSES = ("pending", "running", "completed", "failed")
SCORE_STATUSES = ("computed", "submitted", "failed")

TABLES = (
    "epochs",
    "miner_submissions",
    "upload_authorizations",
    "eval_jobs",
    "scores_and_weights",
    "weight_submissions",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS epochs (
    epoch INTEGER PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('open','closed','evaluating','published','failed')),
    start_block INTEGER,
    close_block INTEGER,
    close_reason TEXT,
    base_checkpoint_sha256 TEXT,
    next_checkpoint_sha256 TEXT,
    eval_seed_block INTEGER,
    eval_seed_block_hash TEXT,
    eval_seed TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS miner_submissions (
    epoch INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    object_key TEXT,
    committed_sha256 TEXT,
    actual_sha256 TEXT,
    commit_block INTEGER,
    channel INTEGER,
    verification_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (verification_status IN ('pending','verified','rejected','download_failed')),
    rejection_reason TEXT,
    local_path TEXT,
    size_bytes INTEGER,
    raw_payload TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (epoch, uid)
);
CREATE INDEX IF NOT EXISTS idx_miner_submissions_epoch_status
    ON miner_submissions (epoch, verification_status);
CREATE INDEX IF NOT EXISTS idx_miner_submissions_hotkey ON miner_submissions (hotkey);

CREATE TABLE IF NOT EXISTS upload_authorizations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    object_key TEXT,
    issued_at TEXT,
    expires_at TEXT,
    manifest_key TEXT,
    status TEXT NOT NULL CHECK (status IN ('issued','skipped','refreshed')),
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_upload_auth_epoch_uid ON upload_authorizations (epoch, uid);
CREATE INDEX IF NOT EXISTS idx_upload_auth_epoch_status ON upload_authorizations (epoch, status);

CREATE TABLE IF NOT EXISTS eval_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    job_type TEXT NOT NULL,
    coalition_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','running','completed','failed')),
    attempt INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    mean_loss REAL,
    per_doc_losses_json TEXT,
    error TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE (epoch, job_type, coalition_key)
);
CREATE INDEX IF NOT EXISTS idx_eval_jobs_epoch_status ON eval_jobs (epoch, status);

CREATE TABLE IF NOT EXISTS scores_and_weights (
    epoch INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT,
    raw_delta REAL,
    marginal_lcb REAL,
    normalized_weight REAL,
    weight_u16 INTEGER,
    tx_hash TEXT,
    submitted_block INTEGER,
    status TEXT NOT NULL DEFAULT 'computed' CHECK (status IN ('computed','submitted','failed')),
    error TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (epoch, uid)
);
CREATE INDEX IF NOT EXISTS idx_scores_epoch_status ON scores_and_weights (epoch, status);

CREATE TABLE IF NOT EXISTS weight_submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    window_start_epoch INTEGER NOT NULL,
    window_end_epoch INTEGER NOT NULL,
    window_size INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    dests_json TEXT NOT NULL,
    weights_u16_json TEXT NOT NULL,
    tx_hash TEXT,
    submitted_block INTEGER,
    status TEXT NOT NULL CHECK (status IN ('submitted','failed','dry_run')),
    error TEXT,
    submitted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_weight_submissions_status_id ON weight_submissions (status, id);
"""


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def default_state_db_path() -> Path:
    """Default DB path: /root/state/validator_state.db as root, else ~/.teutonic_m1/validator_state.db."""
    try:
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    except Exception:
        is_root = False
    if is_root:
        return Path(ROOT_DEFAULT_STATE_DB)
    return Path(USER_DEFAULT_STATE_DB).expanduser()


def resolve_state_db_path(path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve --state-db flag > TEUTONIC_STATE_DB env > default."""
    if path is not None and str(path).strip():
        return Path(str(path)).expanduser()
    env = os.environ.get(STATE_DB_ENV, "").strip()
    if env:
        return Path(env).expanduser()
    return default_state_db_path()


def _check(value: str, allowed: tuple[str, ...], what: str) -> str:
    if value not in allowed:
        raise ValueError(f"invalid {what} {value!r}; expected one of {allowed}")
    return value


def _row(r: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(r) if r is not None else None


class ValidatorStateStore:
    """Thread-safe SQLite (WAL) store for validator epoch state."""

    def __init__(self, path: Optional[Union[str, Path]] = None, *, timeout: float = 10.0) -> None:
        self.path = resolve_state_db_path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._depth = 0
        self._conn = sqlite3.connect(
            str(self.path),
            timeout=float(timeout),
            isolation_level=None,  # explicit transaction control
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=10000;")
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Additive migrations for DBs created by earlier schema versions."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(epochs)").fetchall()}
        for name, decl in (
            ("eval_seed_block", "INTEGER"),
            ("eval_seed_block_hash", "TEXT"),
            ("eval_seed", "TEXT"),  # decimal string: seeds are uint64 and exceed SQLite's signed INTEGER
            # Block at which run-epoch first opened the epoch after its base checkpoint was
            # published (submission-window readiness guarantee); NULL until applied.
            ("window_ready_block", "INTEGER"),
        ):
            if name not in cols:
                try:
                    self._conn.execute(f"ALTER TABLE epochs ADD COLUMN {name} {decl}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise

    @classmethod
    def open_optional(
        cls, path: Optional[Union[str, Path]] = None, *, enabled: bool = True
    ) -> Optional["ValidatorStateStore"]:
        if not enabled:
            return None
        return cls(path)

    def close(self) -> None:
        with self._lock:
            try:
                if str(self.path) != ":memory:":
                    with contextlib.suppress(sqlite3.Error):
                        self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            finally:
                self._conn.close()

    def __enter__(self) -> "ValidatorStateStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Atomic transaction (BEGIN IMMEDIATE); nested calls use SAVEPOINTs."""
        with self._lock:
            depth = self._depth
            sp = f"sp_{depth}"
            if depth == 0:
                self._conn.execute("BEGIN IMMEDIATE;")
            else:
                self._conn.execute(f"SAVEPOINT {sp};")
            self._depth += 1
            try:
                yield self._conn
            except BaseException:
                self._depth -= 1
                if depth == 0:
                    self._conn.execute("ROLLBACK;")
                else:
                    self._conn.execute(f"ROLLBACK TO {sp};")
                    self._conn.execute(f"RELEASE {sp};")
                raise
            else:
                self._depth -= 1
                if depth == 0:
                    self._conn.execute("COMMIT;")
                else:
                    self._conn.execute(f"RELEASE {sp};")

    def _query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def _query_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        with self._lock:
            return _row(self._conn.execute(sql, params).fetchone())

    def pragma(self, name: str) -> Any:
        with self._lock:
            row = self._conn.execute(f"PRAGMA {name};").fetchone()
            return row[0] if row is not None else None

    def journal_mode(self) -> str:
        return str(self.pragma("journal_mode")).lower()

    def table_names(self) -> list[str]:
        return [
            r["name"]
            for r in self._query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ]

    def count(self, table: str, where: str = "", params: tuple[Any, ...] = ()) -> int:
        if table not in TABLES:
            raise ValueError(f"unknown table {table!r}")
        sql = f"SELECT COUNT(*) AS n FROM {table}" + (f" WHERE {where}" if where else "")
        row = self._query_one(sql, params)
        return int(row["n"]) if row else 0

    # ----------------------------------------------------------------- epochs
    def ensure_epoch(
        self,
        epoch: int,
        *,
        start_block: Optional[int] = None,
        status: str = "open",
        base_checkpoint_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        """Insert the epoch if missing. Never overwrites an existing start_block."""
        _check(status, EPOCH_STATUSES, "epoch status")
        now = utc_now_iso()
        with self.transaction() as c:
            c.execute(
                """INSERT INTO epochs (epoch, status, start_block, base_checkpoint_sha256, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(epoch) DO NOTHING""",
                (int(epoch), status, None if start_block is None else int(start_block),
                 base_checkpoint_sha256, now, now),
            )
            if start_block is not None:
                c.execute(
                    "UPDATE epochs SET start_block=?, updated_at=? WHERE epoch=? AND start_block IS NULL",
                    (int(start_block), now, int(epoch)),
                )
            if base_checkpoint_sha256 is not None:
                c.execute(
                    "UPDATE epochs SET base_checkpoint_sha256=?, updated_at=? WHERE epoch=?",
                    (base_checkpoint_sha256, now, int(epoch)),
                )
        row = self.get_epoch(epoch)
        assert row is not None
        return row

    def record_epoch_open(
        self,
        epoch: int,
        start_block: int,
        *,
        base_checkpoint_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record epoch open; keeps the originally persisted start_block if present."""
        return self.ensure_epoch(
            epoch, start_block=int(start_block), status="open",
            base_checkpoint_sha256=base_checkpoint_sha256,
        )

    def update_epoch(
        self,
        epoch: int,
        *,
        status: Optional[str] = None,
        close_block: Optional[int] = None,
        close_reason: Optional[str] = None,
        base_checkpoint_sha256: Optional[str] = None,
        next_checkpoint_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        self.ensure_epoch(epoch)
        sets: list[str] = []
        vals: list[Any] = []
        if status is not None:
            sets.append("status=?")
            vals.append(_check(status, EPOCH_STATUSES, "epoch status"))
        if close_block is not None:
            sets.append("close_block=?")
            vals.append(int(close_block))
        if close_reason is not None:
            sets.append("close_reason=?")
            vals.append(str(close_reason))
        if base_checkpoint_sha256 is not None:
            sets.append("base_checkpoint_sha256=?")
            vals.append(base_checkpoint_sha256)
        if next_checkpoint_sha256 is not None:
            sets.append("next_checkpoint_sha256=?")
            vals.append(next_checkpoint_sha256)
        sets.append("updated_at=?")
        vals.append(utc_now_iso())
        vals.append(int(epoch))
        with self.transaction() as c:
            c.execute(f"UPDATE epochs SET {', '.join(sets)} WHERE epoch=?", tuple(vals))
        row = self.get_epoch(epoch)
        assert row is not None
        return row

    def get_window_ready_block(self, epoch: int) -> Optional[int]:
        row = self.get_epoch(epoch)
        if row is None or row.get("window_ready_block") is None:
            return None
        return int(row["window_ready_block"])

    def set_window_ready_block(self, epoch: int, block: int) -> None:
        """Record (once) the block at which the epoch's readiness guarantee was applied."""
        self.ensure_epoch(epoch)
        with self.transaction() as c:
            c.execute(
                "UPDATE epochs SET window_ready_block=?, updated_at=? WHERE epoch=? AND window_ready_block IS NULL",
                (int(block), utc_now_iso(), int(epoch)),
            )

    def record_epoch_close(
        self, epoch: int, close_block: Optional[int], close_reason: Optional[str]
    ) -> dict[str, Any]:
        cur = self.get_epoch(epoch)
        # Do not regress a later lifecycle status (evaluating/published) back to closed.
        status = None if cur and cur["status"] in ("evaluating", "published") else "closed"
        return self.update_epoch(epoch, status=status, close_block=close_block, close_reason=close_reason)

    def record_eval_seed(
        self,
        epoch: int,
        *,
        eval_seed_block: Optional[int],
        eval_seed_block_hash: Optional[str],
        eval_seed: int,
    ) -> dict[str, Any]:
        """Persist the epoch's eval seed once. An already-persisted seed is never overwritten."""
        self.ensure_epoch(epoch)
        with self.transaction() as c:
            c.execute(
                """UPDATE epochs SET eval_seed_block=?, eval_seed_block_hash=?, eval_seed=?, updated_at=?
                   WHERE epoch=? AND eval_seed IS NULL""",
                (
                    None if eval_seed_block is None else int(eval_seed_block),
                    eval_seed_block_hash,
                    str(int(eval_seed)),
                    utc_now_iso(),
                    int(epoch),
                ),
            )
        row = self.get_epoch(epoch)
        assert row is not None
        return row

    def get_epoch(self, epoch: int) -> Optional[dict[str, Any]]:
        return self._query_one("SELECT * FROM epochs WHERE epoch=?", (int(epoch),))

    def list_epochs(self) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM epochs ORDER BY epoch")

    # ------------------------------------------------------- miner_submissions
    def upsert_submission(
        self,
        epoch: int,
        uid: int,
        *,
        hotkey: str,
        object_key: Optional[str] = None,
        committed_sha256: Optional[str] = None,
        actual_sha256: Optional[str] = None,
        commit_block: Optional[int] = None,
        channel: Optional[int] = None,
        verification_status: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        local_path: Optional[str] = None,
        size_bytes: Optional[int] = None,
        raw_payload: Optional[str] = None,
        clear_rejection: bool = False,
    ) -> dict[str, Any]:
        if verification_status is not None:
            _check(verification_status, SUBMISSION_STATUSES, "verification_status")
        self.ensure_epoch(epoch)
        now = utc_now_iso()
        with self.transaction() as c:
            c.execute(
                """INSERT INTO miner_submissions
                   (epoch, uid, hotkey, object_key, committed_sha256, actual_sha256, commit_block,
                    channel, verification_status, rejection_reason, local_path, size_bytes, raw_payload, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(epoch, uid) DO UPDATE SET
                     hotkey=excluded.hotkey,
                     object_key=COALESCE(excluded.object_key, miner_submissions.object_key),
                     committed_sha256=COALESCE(excluded.committed_sha256, miner_submissions.committed_sha256),
                     actual_sha256=COALESCE(excluded.actual_sha256, miner_submissions.actual_sha256),
                     commit_block=COALESCE(excluded.commit_block, miner_submissions.commit_block),
                     channel=COALESCE(excluded.channel, miner_submissions.channel),
                     verification_status=COALESCE(?, miner_submissions.verification_status),
                     rejection_reason=CASE WHEN ? THEN NULL
                         ELSE COALESCE(excluded.rejection_reason, miner_submissions.rejection_reason) END,
                     local_path=COALESCE(excluded.local_path, miner_submissions.local_path),
                     size_bytes=COALESCE(excluded.size_bytes, miner_submissions.size_bytes),
                     raw_payload=COALESCE(excluded.raw_payload, miner_submissions.raw_payload),
                     updated_at=excluded.updated_at""",
                (
                    int(epoch), int(uid), str(hotkey), object_key, committed_sha256, actual_sha256,
                    None if commit_block is None else int(commit_block),
                    None if channel is None else int(channel),
                    verification_status or "pending", rejection_reason,
                    None if local_path is None else str(local_path),
                    None if size_bytes is None else int(size_bytes),
                    raw_payload, now,
                    verification_status, 1 if clear_rejection else 0,
                ),
            )
        row = self.get_submission(epoch, uid)
        assert row is not None
        return row

    def get_submission(self, epoch: int, uid: int) -> Optional[dict[str, Any]]:
        return self._query_one(
            "SELECT * FROM miner_submissions WHERE epoch=? AND uid=?", (int(epoch), int(uid))
        )

    def list_submissions(self, epoch: int, *, status: Optional[str] = None) -> list[dict[str, Any]]:
        if status is None:
            return self._query(
                "SELECT * FROM miner_submissions WHERE epoch=? ORDER BY commit_block, uid", (int(epoch),)
            )
        return self._query(
            "SELECT * FROM miner_submissions WHERE epoch=? AND verification_status=? ORDER BY commit_block, uid",
            (int(epoch), status),
        )

    # --------------------------------------------------- upload_authorizations
    def record_upload_authorization(
        self,
        epoch: int,
        uid: int,
        hotkey: str,
        *,
        status: str,
        object_key: Optional[str] = None,
        issued_at: Optional[str] = None,
        expires_at: Optional[str] = None,
        manifest_key: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> int:
        _check(status, AUTHORIZATION_STATUSES, "authorization status")
        with self.transaction() as c:
            cur = c.execute(
                """INSERT INTO upload_authorizations
                   (epoch, uid, hotkey, object_key, issued_at, expires_at, manifest_key, status, reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (int(epoch), int(uid), str(hotkey), object_key, issued_at or utc_now_iso(),
                 expires_at, manifest_key, status, reason),
            )
            return int(cur.lastrowid or 0)

    def record_presigned_manifest(
        self,
        epoch: int,
        manifest: dict[str, Any],
        *,
        manifest_key: Optional[str] = None,
    ) -> dict[str, int]:
        """Append one authorization row per UID from a publish_epoch_presigned_urls manifest.

        A UID that already had an 'issued'/'refreshed' row for this epoch is recorded as
        'refreshed'; first-time grants are 'issued'; non-Ed25519 UIDs are 'skipped' with reason.
        """
        if manifest_key is None:
            manifest_key = f"presigned/epoch_{int(epoch):04d}/manifest.json"
        issued_at = manifest.get("generated_at_utc") or utc_now_iso()
        counts = {"issued": 0, "refreshed": 0, "skipped": 0}
        prior = {
            int(r["uid"])
            for r in self._query(
                "SELECT DISTINCT uid FROM upload_authorizations WHERE epoch=? AND status IN ('issued','refreshed')",
                (int(epoch),),
            )
        }
        with self.transaction() as c:
            for e in manifest.get("available_hotkeys", []) or []:
                uid = int(e["uid"])
                status = "refreshed" if uid in prior else "issued"
                counts[status] += 1
                c.execute(
                    """INSERT INTO upload_authorizations
                       (epoch, uid, hotkey, object_key, issued_at, expires_at, manifest_key, status, reason)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)""",
                    (int(epoch), uid, str(e.get("hotkey", "")), e.get("object_key"), issued_at,
                     e.get("expires_at") or manifest.get("expires_at_utc"), manifest_key, status),
                )
            for e in manifest.get("skipped_hotkeys", []) or []:
                counts["skipped"] += 1
                c.execute(
                    """INSERT INTO upload_authorizations
                       (epoch, uid, hotkey, object_key, issued_at, expires_at, manifest_key, status, reason)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'skipped', ?)""",
                    (int(epoch), int(e["uid"]), str(e.get("hotkey", "")), e.get("object_key"), issued_at,
                     manifest.get("expires_at_utc"), manifest_key, e.get("reason")),
                )
        return counts

    def list_upload_authorizations(self, epoch: Optional[int] = None) -> list[dict[str, Any]]:
        if epoch is None:
            return self._query("SELECT * FROM upload_authorizations ORDER BY id")
        return self._query("SELECT * FROM upload_authorizations WHERE epoch=? ORDER BY id", (int(epoch),))

    def latest_upload_authorizations(self, epoch: int) -> dict[int, dict[str, Any]]:
        """Latest authorization row per UID for an epoch."""
        rows = self._query(
            """SELECT a.* FROM upload_authorizations a
               JOIN (SELECT uid, MAX(id) AS mid FROM upload_authorizations WHERE epoch=? GROUP BY uid) m
                 ON a.id = m.mid
               ORDER BY a.uid""",
            (int(epoch),),
        )
        return {int(r["uid"]): r for r in rows}

    # --------------------------------------------------------------- eval_jobs
    def get_eval_job(self, epoch: int, job_type: str, coalition_key: str) -> Optional[dict[str, Any]]:
        row = self._query_one(
            "SELECT * FROM eval_jobs WHERE epoch=? AND job_type=? AND coalition_key=?",
            (int(epoch), str(job_type), str(coalition_key)),
        )
        if row is not None and row.get("per_doc_losses_json"):
            row["per_doc_losses"] = json.loads(row["per_doc_losses_json"])
        return row

    def list_eval_jobs(self, epoch: int) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM eval_jobs WHERE epoch=? ORDER BY id", (int(epoch),))

    def completed_eval_jobs(self, epoch: int) -> dict[tuple[str, str], dict[str, Any]]:
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for r in self._query(
            "SELECT * FROM eval_jobs WHERE epoch=? AND status='completed' ORDER BY id", (int(epoch),)
        ):
            r["per_doc_losses"] = json.loads(r["per_doc_losses_json"]) if r.get("per_doc_losses_json") else []
            out[(r["job_type"], r["coalition_key"])] = r
        return out

    def start_eval_job(
        self, epoch: int, job_type: str, coalition_key: str, *, max_attempts: int = 3
    ) -> dict[str, Any]:
        """Mark a job running and increment its attempt counter (resets jobs left 'running' by a crash)."""
        now = utc_now_iso()
        with self.transaction() as c:
            c.execute(
                """INSERT INTO eval_jobs (epoch, job_type, coalition_key, status, attempt, max_attempts, updated_at)
                   VALUES (?, ?, ?, 'running', 1, ?, ?)
                   ON CONFLICT(epoch, job_type, coalition_key) DO UPDATE SET
                     status='running', attempt=eval_jobs.attempt+1, updated_at=excluded.updated_at""",
                (int(epoch), str(job_type), str(coalition_key), int(max_attempts), now),
            )
        row = self.get_eval_job(epoch, job_type, coalition_key)
        assert row is not None
        return row

    def complete_eval_job(
        self,
        epoch: int,
        job_type: str,
        coalition_key: str,
        *,
        mean_loss: float,
        per_doc_losses: list[float],
    ) -> dict[str, Any]:
        with self.transaction() as c:
            c.execute(
                """UPDATE eval_jobs SET status='completed', mean_loss=?, per_doc_losses_json=?, error=NULL, updated_at=?
                   WHERE epoch=? AND job_type=? AND coalition_key=?""",
                (float(mean_loss), json.dumps([float(x) for x in per_doc_losses]), utc_now_iso(),
                 int(epoch), str(job_type), str(coalition_key)),
            )
        row = self.get_eval_job(epoch, job_type, coalition_key)
        assert row is not None
        return row

    def fail_eval_job(self, epoch: int, job_type: str, coalition_key: str, error: str) -> dict[str, Any]:
        with self.transaction() as c:
            c.execute(
                """UPDATE eval_jobs SET status='failed', error=?, updated_at=?
                   WHERE epoch=? AND job_type=? AND coalition_key=?""",
                (str(error)[:4000], utc_now_iso(), int(epoch), str(job_type), str(coalition_key)),
            )
        row = self.get_eval_job(epoch, job_type, coalition_key)
        assert row is not None
        return row

    def run_eval_job(
        self,
        epoch: int,
        job_type: str,
        coalition_key: str,
        fn: Any,
        *,
        max_attempts: int = 3,
    ) -> tuple[float, list[float], bool]:
        """Run ``fn() -> LossResult`` with persistence.

        Returns ``(mean_loss, per_doc_losses, resumed)``. Already-``completed`` jobs are
        returned from the DB without calling ``fn``. Failed jobs are retried until
        ``attempt >= max_attempts`` (counted across restarts), then the last error is raised.
        """
        row = self.get_eval_job(epoch, job_type, coalition_key)
        if row is not None and row["status"] == "completed":
            losses = row.get("per_doc_losses")
            if losses is None:
                losses = json.loads(row["per_doc_losses_json"] or "[]")
            return float(row["mean_loss"] or 0.0), [float(x) for x in losses], True

        limit = int(row["max_attempts"]) if row is not None else int(max_attempts)
        last_exc: Optional[BaseException] = None
        while True:
            row = self.get_eval_job(epoch, job_type, coalition_key)
            if (
                row is not None
                and int(row["attempt"]) >= limit
                and row["status"] in ("failed", "running")
            ):
                msg = row.get("error") or "interrupted"
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError(
                    f"eval job epoch={epoch} {job_type}:{coalition_key} exhausted {limit} attempts: {msg}"
                )
            self.start_eval_job(epoch, job_type, coalition_key, max_attempts=limit)
            try:
                res = fn()
            except Exception as exc:  # noqa: BLE001 - persisted and retried
                last_exc = exc
                self.fail_eval_job(epoch, job_type, coalition_key, f"{type(exc).__name__}: {exc}")
                continue
            mean = float(getattr(res, "mean_nll"))
            per_doc = list(getattr(res, "per_seq_nll"))
            self.complete_eval_job(epoch, job_type, coalition_key, mean_loss=mean, per_doc_losses=per_doc)
            return mean, [float(x) for x in per_doc], False

    # ------------------------------------------------------- scores_and_weights
    def upsert_score(
        self,
        epoch: int,
        uid: int,
        *,
        hotkey: Optional[str] = None,
        raw_delta: Optional[float] = None,
        marginal_lcb: Optional[float] = None,
        normalized_weight: Optional[float] = None,
        weight_u16: Optional[int] = None,
        tx_hash: Optional[str] = None,
        submitted_block: Optional[int] = None,
        status: Optional[str] = None,
        error: Optional[str] = None,
        clear_error: bool = False,
    ) -> dict[str, Any]:
        if status is not None:
            _check(status, SCORE_STATUSES, "score status")
        now = utc_now_iso()
        with self.transaction() as c:
            c.execute(
                """INSERT INTO scores_and_weights
                   (epoch, uid, hotkey, raw_delta, marginal_lcb, normalized_weight, weight_u16,
                    tx_hash, submitted_block, status, error, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(epoch, uid) DO UPDATE SET
                     hotkey=COALESCE(excluded.hotkey, scores_and_weights.hotkey),
                     raw_delta=COALESCE(excluded.raw_delta, scores_and_weights.raw_delta),
                     marginal_lcb=COALESCE(excluded.marginal_lcb, scores_and_weights.marginal_lcb),
                     normalized_weight=COALESCE(excluded.normalized_weight, scores_and_weights.normalized_weight),
                     weight_u16=COALESCE(excluded.weight_u16, scores_and_weights.weight_u16),
                     tx_hash=COALESCE(excluded.tx_hash, scores_and_weights.tx_hash),
                     submitted_block=COALESCE(excluded.submitted_block, scores_and_weights.submitted_block),
                     status=COALESCE(?, scores_and_weights.status),
                     error=CASE WHEN ? THEN NULL ELSE COALESCE(excluded.error, scores_and_weights.error) END,
                     updated_at=excluded.updated_at""",
                (
                    int(epoch), int(uid), hotkey, raw_delta, marginal_lcb, normalized_weight,
                    None if weight_u16 is None else int(weight_u16), tx_hash,
                    None if submitted_block is None else int(submitted_block),
                    status or "computed", error, now, status, 1 if clear_error else 0,
                ),
            )
        row = self._query_one(
            "SELECT * FROM scores_and_weights WHERE epoch=? AND uid=?", (int(epoch), int(uid))
        )
        assert row is not None
        return row

    def list_scores(self, epoch: int) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM scores_and_weights WHERE epoch=? ORDER BY uid", (int(epoch),))

    def list_scored_epochs(self, *, max_epoch: Optional[int] = None) -> list[int]:
        """Return epochs with published status or computed scores, sorted ascending."""
        if max_epoch is not None:
            rows = self._query(
                """SELECT DISTINCT epoch FROM (
                       SELECT epoch FROM epochs WHERE status='published' AND epoch <= ?
                       UNION
                       SELECT epoch FROM scores_and_weights WHERE normalized_weight IS NOT NULL AND epoch <= ?
                   ) ORDER BY epoch ASC""",
                (int(max_epoch), int(max_epoch)),
            )
        else:
            rows = self._query(
                """SELECT DISTINCT epoch FROM (
                       SELECT epoch FROM epochs WHERE status='published'
                       UNION
                       SELECT epoch FROM scores_and_weights WHERE normalized_weight IS NOT NULL
                   ) ORDER BY epoch ASC"""
            )
        return [int(r["epoch"]) for r in rows]

    def record_weight_submission(
        self,
        *,
        epoch: int,
        window_start_epoch: int,
        window_end_epoch: int,
        window_size: int,
        normalized_weights: dict[int, float],
        dests: list[int],
        weights_u16: list[int],
        status: str,
        tx_hash: Optional[str] = None,
        submitted_block: Optional[int] = None,
        error: Optional[str] = None,
        submitted_at: Optional[str] = None,
    ) -> dict[str, Any]:
        _check(status, ("submitted", "failed", "dry_run"), "weight submission status")
        ts = submitted_at or utc_now_iso()
        w_json = json.dumps({str(int(k)): float(v) for k, v in sorted(normalized_weights.items())}, sort_keys=True)
        d_json = json.dumps([int(x) for x in dests])
        u_json = json.dumps([int(x) for x in weights_u16])
        with self.transaction() as c:
            cur = c.execute(
                """INSERT INTO weight_submissions
                   (epoch, window_start_epoch, window_end_epoch, window_size,
                    weights_json, dests_json, weights_u16_json,
                    tx_hash, submitted_block, status, error, submitted_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    int(epoch), int(window_start_epoch), int(window_end_epoch), int(window_size),
                    w_json, d_json, u_json, tx_hash,
                    None if submitted_block is None else int(submitted_block),
                    status, error, ts,
                ),
            )
            row_id = cur.lastrowid
        row = self._query_one("SELECT * FROM weight_submissions WHERE id=?", (int(row_id),))
        assert row is not None
        return row

    def latest_weight_submission(self, *, status: Optional[str] = "submitted") -> Optional[dict[str, Any]]:
        if status is not None:
            return self._query_one(
                "SELECT * FROM weight_submissions WHERE status=? ORDER BY id DESC LIMIT 1",
                (status,),
            )
        return self._query_one("SELECT * FROM weight_submissions ORDER BY id DESC LIMIT 1")

    def list_weight_submissions(self, *, limit: int = 20) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM weight_submissions ORDER BY id DESC LIMIT ?", (int(limit),))

    def latest_submitted_score_info(self) -> Optional[dict[str, Any]]:
        """Fallback for DBs created before weight_submissions existed."""
        return self._query_one(
            """SELECT epoch, tx_hash, submitted_block, MAX(updated_at) AS updated_at
               FROM scores_and_weights
               WHERE status='submitted' AND tx_hash IS NOT NULL
               GROUP BY epoch
               ORDER BY epoch DESC
               LIMIT 1"""
        )


def coalition_key_for(uids: Any) -> str:
    """Canonical coalition key: sorted unique UIDs joined by ',' ('' for the empty/base coalition)."""
    return ",".join(str(u) for u in sorted({int(u) for u in uids}))
