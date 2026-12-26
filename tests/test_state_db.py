"""Tests for crash-safe SQLite (WAL) validator state persistence and resume-on-startup."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.chain.finney import FinneyChainLedger, encode_commitment_payload
from teutonic_m1.contracts import LossResult
from teutonic_m1.crypto.presigned import generate_ed25519_hotkey
from teutonic_m1.protocol.quorum import QuorumError
from teutonic_m1.storage import ValidatorStateStore, coalition_key_for, resolve_state_db_path
from teutonic_m1.storage.r2 import R2Config, R2SubmissionsStore, submission_object_key


class _FakeVal:
    def __init__(self, v: Any) -> None:
        self.value = v


class _FakeSubstrate:
    def __init__(self, *, block: int, hotkeys: dict[int, str], channel_commits: dict) -> None:
        self._block = block
        self._hotkeys = hotkeys
        self._commits = channel_commits

    def get_block_number(self, _: Any) -> int:
        return self._block

    def query(self, module: str, storage: str, params: list[Any]) -> _FakeVal:
        if (module, storage) == ("SubtensorModule", "SubnetworkN"):
            return _FakeVal(len(self._hotkeys))
        if (module, storage) == ("SubtensorModule", "ValidatorPermit"):
            return _FakeVal([False] * len(self._hotkeys))
        if (module, storage) == ("Commitments", "ChannelCommitmentOf"):
            return _FakeVal(self._commits.get((int(params[0]), str(params[1]), int(params[2]))))
        return _FakeVal(None)

    def query_map(self, module: str, storage: str, params: list[Any], page_size: int = 256) -> list[Any]:
        if (module, storage) == ("SubtensorModule", "Keys"):
            return [(_FakeVal(uid), _FakeVal(hk)) for uid, hk in self._hotkeys.items()]
        return []


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": '"fake"'}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"ContentLength": len(self.objects[(Bucket, Key)]), "Body": io.BytesIO(self.objects[(Bucket, Key)])}


def test_wal_mode_pragmas_and_tables(tmp_path: Path) -> None:
    db = tmp_path / "state" / "validator_state.db"
    store = ValidatorStateStore(db)
    try:
        assert store.journal_mode() == "wal"
        assert int(store.pragma("synchronous")) == 1  # NORMAL
        assert int(store.pragma("foreign_keys")) == 1
        assert int(store.pragma("busy_timeout")) == 10000
        names = set(store.table_names())
        for t in ("epochs", "miner_submissions", "upload_authorizations", "eval_jobs", "scores_and_weights"):
            assert t in names
    finally:
        store.close()
    # journal_mode persists in the DB file itself
    con = sqlite3.connect(str(db))
    assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    con.close()


def test_state_db_path_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEUTONIC_STATE_DB", str(tmp_path / "env.db"))
    assert resolve_state_db_path(None) == tmp_path / "env.db"
    assert resolve_state_db_path(tmp_path / "flag.db") == tmp_path / "flag.db"
    monkeypatch.delenv("TEUTONIC_STATE_DB")
    d = resolve_state_db_path(None)
    assert d.name == "validator_state.db"


def test_transaction_rollback_is_atomic(tmp_path: Path) -> None:
    store = ValidatorStateStore(tmp_path / "s.db")
    try:
        with pytest.raises(RuntimeError):
            with store.transaction() as c:
                c.execute(
                    "INSERT INTO epochs (epoch, status, created_at, updated_at) VALUES (7, 'open', 'x', 'x')"
                )
                raise RuntimeError("boom")
        assert store.get_epoch(7) is None
        with store.transaction():
            store.ensure_epoch(8)
            with pytest.raises(ValueError):
                with store.transaction():
                    store.ensure_epoch(9)
                    raise ValueError("inner")
            assert store.get_epoch(9) is None
        assert store.get_epoch(8) is not None
    finally:
        store.close()


def test_epochs_crud_and_start_block_preserved(tmp_path: Path) -> None:
    store = ValidatorStateStore(tmp_path / "s.db")
    try:
        row = store.ensure_epoch(0)  # publisher-created, no start block yet
        assert row["status"] == "open" and row["start_block"] is None
        row = store.record_epoch_open(0, 1000)
        assert row["start_block"] == 1000
        row = store.record_epoch_open(0, 5555)  # idempotent: keeps original
        assert row["start_block"] == 1000
        store.record_epoch_close(0, 1100, "quorum")
        row = store.get_epoch(0)
        assert row["status"] == "closed" and row["close_block"] == 1100 and row["close_reason"] == "quorum"
        store.update_epoch(0, status="evaluating")
        store.record_epoch_close(0, 1100, "quorum")
        assert store.get_epoch(0)["status"] == "evaluating"  # no regression
        store.update_epoch(0, status="published", next_checkpoint_sha256="ab" * 32)
        assert store.get_epoch(0)["next_checkpoint_sha256"] == "ab" * 32
        with pytest.raises(ValueError):
            store.update_epoch(0, status="bogus")
        assert [r["epoch"] for r in store.list_epochs()] == [0]
    finally:
        store.close()


def test_miner_submissions_upsert_idempotent(tmp_path: Path) -> None:
    store = ValidatorStateStore(tmp_path / "s.db")
    try:
        store.upsert_submission(1, 5, hotkey="hk5", object_key="k5", committed_sha256="aa", commit_block=10, channel=1)
        store.upsert_submission(1, 5, hotkey="hk5", object_key="k5", committed_sha256="aa", commit_block=10, channel=1)
        assert store.count("miner_submissions") == 1
        row = store.get_submission(1, 5)
        assert row["verification_status"] == "pending"
        store.upsert_submission(1, 5, hotkey="hk5", verification_status="rejected", rejection_reason="commitment_mismatch: x")
        row = store.get_submission(1, 5)
        assert row["verification_status"] == "rejected"
        assert row["rejection_reason"] == "commitment_mismatch: x"
        assert row["commit_block"] == 10  # preserved
        store.upsert_submission(1, 5, hotkey="hk5", verification_status="verified", actual_sha256="aa", clear_rejection=True)
        row = store.get_submission(1, 5)
        assert row["verification_status"] == "verified" and row["rejection_reason"] is None
        store.upsert_submission(1, 6, hotkey="hk6", commit_block=11, verification_status="download_failed", rejection_reason="download_failed: 404")
        assert [r["uid"] for r in store.list_submissions(1, status="download_failed")] == [6]
        with pytest.raises(ValueError):
            store.upsert_submission(1, 6, hotkey="hk6", verification_status="nope")
    finally:
        store.close()


def test_upload_authorizations_issued_refreshed_skipped(tmp_path: Path) -> None:
    store = ValidatorStateStore(tmp_path / "s.db")
    try:
        m1 = {
            "generated_at_utc": "2026-12-20T19:00:00Z",
            "expires_at_utc": "2026-12-20T20:00:00Z",
            "available_hotkeys": [{"uid": 1, "hotkey": "a", "object_key": "k1"}, {"uid": 2, "hotkey": "b", "object_key": "k2"}],
            "skipped_hotkeys": [{"uid": 3, "hotkey": "c", "reason": "not ed25519"}],
        }
        assert store.record_presigned_manifest(0, m1) == {"issued": 2, "refreshed": 0, "skipped": 1}
        m2 = dict(m1, available_hotkeys=m1["available_hotkeys"] + [{"uid": 4, "hotkey": "d", "object_key": "k4"}])
        assert store.record_presigned_manifest(0, m2) == {"issued": 1, "refreshed": 2, "skipped": 1}
        rows = store.list_upload_authorizations(0)
        assert len(rows) == 7
        latest = store.latest_upload_authorizations(0)
        assert latest[1]["status"] == "refreshed"
        assert latest[4]["status"] == "issued"
        assert latest[3]["status"] == "skipped" and latest[3]["reason"] == "not ed25519"
        assert latest[1]["manifest_key"] == "presigned/epoch_0000/manifest.json"
    finally:
        store.close()


def test_eval_jobs_resume_and_retry_limits(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    store = ValidatorStateStore(path)
    calls = {"n": 0}

    def ok() -> LossResult:
        calls["n"] += 1
        return LossResult(mean_nll=1.5, n_tokens=10, per_seq_nll=[1.0, 2.0])

    mean, docs, resumed = store.run_eval_job(0, "coalition", "1,2", ok)
    assert (mean, docs, resumed) == (1.5, [1.0, 2.0], False)
    assert calls["n"] == 1
    store.close()

    # "restart": completed job is served from DB without recomputation
    store = ValidatorStateStore(path)
    mean, docs, resumed = store.run_eval_job(0, "coalition", "1,2", ok)
    assert (mean, docs, resumed) == (1.5, [1.0, 2.0], True)
    assert calls["n"] == 1

    # transient failure then success within max_attempts
    flaky = {"n": 0}

    def flaky_fn() -> LossResult:
        flaky["n"] += 1
        if flaky["n"] < 2:
            raise ConnectionError("eval server hiccup")
        return LossResult(mean_nll=0.7, n_tokens=1, per_seq_nll=[0.7])

    assert store.run_eval_job(0, "loo", "left_out=1|2", flaky_fn, max_attempts=3)[2] is False
    job = store.get_eval_job(0, "loo", "left_out=1|2")
    assert job["status"] == "completed" and job["attempt"] == 2

    def always_fail() -> LossResult:
        raise TimeoutError("down")

    with pytest.raises(TimeoutError):
        store.run_eval_job(0, "loo", "left_out=2|1", always_fail, max_attempts=2)
    job = store.get_eval_job(0, "loo", "left_out=2|1")
    assert job["status"] == "failed" and job["attempt"] == 2 and "TimeoutError" in job["error"]
    store.close()

    # after restart an exhausted job is not retried again
    store = ValidatorStateStore(path)
    with pytest.raises(RuntimeError, match="exhausted"):
        store.run_eval_job(0, "loo", "left_out=2|1", always_fail, max_attempts=2)
    assert set(store.completed_eval_jobs(0)) == {("coalition", "1,2"), ("loo", "left_out=1|2")}
    store.close()


def test_scores_and_weights_upsert(tmp_path: Path) -> None:
    store = ValidatorStateStore(tmp_path / "s.db")
    try:
        store.upsert_score(2, 4, hotkey="h4", raw_delta=0.02, marginal_lcb=0.01, normalized_weight=0.2, status="computed")
        store.upsert_score(2, 4, weight_u16=1234, tx_hash="0xabc", submitted_block=99, status="submitted")
        store.upsert_score(2, 4, weight_u16=1234, tx_hash="0xabc", submitted_block=99, status="submitted")
        rows = store.list_scores(2)
        assert len(rows) == 1
        r = rows[0]
        assert r["hotkey"] == "h4" and r["marginal_lcb"] == 0.01 and r["weight_u16"] == 1234
        assert r["tx_hash"] == "0xabc" and r["submitted_block"] == 99 and r["status"] == "submitted"
        store.upsert_score(2, 5, status="failed", error="rpc error")
        assert store.list_scores(2)[1]["error"] == "rpc error"
    finally:
        store.close()


def _setup_chain(tmp_path: Path):
    hks = {u: generate_ed25519_hotkey()[1] for u in range(4)}
    fake_s3 = _FakeS3()
    sub_store = R2SubmissionsStore(R2Config(bucket="teutonic-mech1-submissions", public_base_url=""), s3_client=fake_s3)
    bodies = {1: b"adapter-one", 2: b"adapter-two", 3: b"adapter-three"}
    commits = {}
    for uid, body in bodies.items():
        key = submission_object_key(0, uid, hks[uid])
        if uid != 3:  # uid 3 committed but never uploaded -> download_failed
            fake_s3.put_object("teutonic-mech1-submissions", key, body)
        sha = hashlib.sha256(body).hexdigest()
        if uid == 2:
            sha = "f" * 64  # uid 2 commits a wrong hash -> rejected
            key_commit = key
        elif uid == 1:
            key_commit = "submissions/epoch_0000/uid_0001_someone_else.safetensors"  # wrong key -> rejected
        else:
            key_commit = key
        commits[(3, hks[uid], 1)] = {"block": 100 + uid, "info": encode_commitment_payload(0, sha, key_commit)}
    sub = _FakeSubstrate(block=120, hotkeys=hks, channel_commits=commits)
    return hks, fake_s3, sub_store, sub, bodies


def test_crash_restart_recovery_end_to_end(tmp_path: Path) -> None:
    db = tmp_path / "state" / "validator_state.db"
    hks, fake_s3, sub_store, sub, bodies = _setup_chain(tmp_path)

    # ---- process 1: open epoch, poll commitments, close & verify, partial evals
    store1 = ValidatorStateStore(db)
    ledger1 = FinneyChainLedger(
        netuid=3, channel=1, k=3, max_wait_blocks=50,
        download_dir=tmp_path / "dl", public_dir=tmp_path / "pub",
        substrate=sub, state_db=store1,
    )
    assert ledger1.open_epoch(0, start_block=100) == 100
    polled = ledger1.poll_commitments(0)
    assert [c.uid for c in polled] == [1, 2, 3]
    assert ledger1.is_closed(0) and ledger1.close_reason(0) == "quorum"

    rejected: dict[int, str] = {}
    refs = ledger1.close_and_publish(0, submissions_store=sub_store, rejected=rejected)
    assert [r.uid for r in refs] == []
    assert set(rejected) == {1, 2, 3}

    subs = {r["uid"]: r for r in store1.list_submissions(0)}
    assert subs[1]["verification_status"] == "rejected" and subs[1]["rejection_reason"].startswith("invalid_object_key")
    assert subs[2]["verification_status"] == "rejected" and subs[2]["rejection_reason"].startswith("commitment_mismatch")
    assert subs[3]["verification_status"] == "download_failed" and subs[3]["rejection_reason"].startswith("download_failed")
    ep = store1.get_epoch(0)
    assert ep["start_block"] == 100 and ep["close_block"] == 103 and ep["close_reason"] == "quorum"

    # partial eval progress: coalition + one LOO complete, another LOO interrupted mid-run
    calls = {"coalition": 0, "loo1": 0, "loo2": 0}

    def mk(name: str, val: float):
        def _f() -> LossResult:
            calls[name] += 1
            return LossResult(mean_nll=val, n_tokens=4, per_seq_nll=[val, val + 0.1])
        return _f

    store1.run_eval_job(0, "coalition", "1,2", mk("coalition", 2.0))
    store1.run_eval_job(0, "loo", "left_out=1|2", mk("loo1", 2.2))
    store1.start_eval_job(0, "loo", "left_out=2|1")  # crash while running
    store1.upsert_score(0, 1, hotkey=hks[1], raw_delta=0.2, marginal_lcb=0.1, normalized_weight=1.0, status="computed")
    store1.upsert_score(0, 0, weight_u16=0, status="computed")

    # ---- crash: destroy ledger + store
    ledger1.close()
    store1.close()
    del ledger1, store1

    # ---- process 2: fresh instances on the same DB
    store2 = ValidatorStateStore(db)
    sub_after = _FakeSubstrate(block=130, hotkeys=hks, channel_commits=sub._commits)
    ledger2 = FinneyChainLedger(
        netuid=3, channel=1, k=3, max_wait_blocks=50,
        download_dir=tmp_path / "dl2", public_dir=tmp_path / "pub2",
        substrate=sub_after, state_db=store2,
    )
    assert 0 in ledger2._epochs
    # open_epoch is idempotent across restart and keeps the original start_block
    assert ledger2.open_epoch(0) == 100
    assert ledger2.open_epoch(0, start_block=999) == 100
    assert store2.get_epoch(0)["start_block"] == 100
    assert ledger2.is_closed(0)
    assert ledger2.close_reason(0) == "quorum"
    assert ledger2.close_block(0) == 103
    restored = ledger2.get_commitments(0)
    assert [c.uid for c in restored] == [1, 2, 3]
    assert [c.block for c in restored] == [101, 102, 103]
    assert restored[0].hotkey == hks[1]
    assert restored[2].sha256_prefix == hashlib.sha256(bodies[3]).hexdigest()
    assert ledger2.poll_commitments(0) == restored

    # completed eval jobs resume without recomputation; interrupted job is retried
    assert store2.run_eval_job(0, "coalition", "1,2", mk("coalition", -1.0)) == (2.0, [2.0, 2.1], True)
    assert store2.run_eval_job(0, "loo", "left_out=1|2", mk("loo1", -1.0)) == (2.2, pytest.approx([2.2, 2.3]), True)
    assert calls == {"coalition": 1, "loo1": 1, "loo2": 0}
    mean, docs, resumed = store2.run_eval_job(0, "loo", "left_out=2|1", mk("loo2", 2.4))
    assert (mean, resumed) == (2.4, False) and calls["loo2"] == 1
    job = store2.get_eval_job(0, "loo", "left_out=2|1")
    assert job["status"] == "completed" and job["attempt"] == 2

    scores = {r["uid"]: r for r in store2.list_scores(0)}
    assert scores[1]["marginal_lcb"] == 0.1 and scores[1]["status"] == "computed"

    # verification results survived the restart
    subs2 = {r["uid"]: r for r in store2.list_submissions(0)}
    assert subs2[3]["verification_status"] == "download_failed"
    ledger2.close()
    store2.close()


def test_verified_submission_persisted_and_resume_without_state_db_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    hk = generate_ed25519_hotkey()[1]
    body = b"good-adapter"
    key = submission_object_key(0, 1, hk)
    s3 = _FakeS3()
    s3.put_object("teutonic-mech1-submissions", key, body)
    store_r2 = R2SubmissionsStore(R2Config(bucket="teutonic-mech1-submissions", public_base_url=""), s3_client=s3)
    commits = {(3, hk, 1): {"block": 105, "info": encode_commitment_payload(0, hashlib.sha256(body).hexdigest(), key)}}
    sub = _FakeSubstrate(block=110, hotkeys={0: "x", 1: hk}, channel_commits=commits)
    dbstore = ValidatorStateStore(db)
    ledger = FinneyChainLedger(k=1, download_dir=tmp_path / "dl", public_dir=tmp_path / "pub", substrate=sub, state_db=dbstore)
    ledger.open_epoch(0, start_block=100)
    ledger.poll_commitments(0)
    refs = ledger.close_and_publish(0, submissions_store=store_r2)
    assert [r.uid for r in refs] == [1]
    row = dbstore.get_submission(0, 1)
    assert row["verification_status"] == "verified"
    assert row["actual_sha256"] == hashlib.sha256(body).hexdigest()
    assert row["size_bytes"] == len(body)
    dbstore.close()

    # Without a state_db the legacy behaviour is unchanged: reopening an epoch raises.
    plain = FinneyChainLedger(k=1, substrate=sub)
    plain.open_epoch(0, start_block=100)
    with pytest.raises(QuorumError):
        plain.open_epoch(0, start_block=100)


def test_publisher_records_epoch_and_cli_state_db_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    from teutonic_m1 import cli as cli_mod
    from teutonic_m1.storage.r2 import R2ArtifactStore

    pub = R2ArtifactStore(R2Config(bucket="teutonic-mech1", public_base_url="https://pub.example"), s3_client=_PubS3())
    subs = R2SubmissionsStore(R2Config(bucket="teutonic-mech1-submissions", public_base_url=""), s3_client=_PresignS3())
    monkeypatch.setattr(cli_mod, "R2ArtifactStore", lambda cfg: pub)
    monkeypatch.setattr(cli_mod, "R2SubmissionsStore", lambda cfg: subs)

    ed_hk = generate_ed25519_hotkey()[1]
    hotkeys_file = tmp_path / "hk.json"
    hotkeys_file.write_text(json.dumps({"5": ed_hk}), encoding="utf-8")
    db = tmp_path / "cli_state.db"
    rc = cli_mod.validator_main([
        "--state-db", str(db), "publish-presigned", "--epoch", "0", "--hotkeys-json", str(hotkeys_file),
    ])
    assert rc == 0
    capsys.readouterr()
    rc = cli_mod.validator_main([
        "--state-db", str(db), "publish-presigned", "--epoch", "0", "--hotkeys-json", str(hotkeys_file),
    ])
    assert rc == 0
    store = ValidatorStateStore(db)
    assert store.journal_mode() == "wal"
    assert store.get_epoch(0) is not None
    statuses = [r["status"] for r in store.list_upload_authorizations(0)]
    assert statuses == ["issued", "refreshed"]
    store.close()


class _PubS3:
    def __init__(self) -> None:
        self.objects: dict = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {}


class _PresignS3(_FakeS3):
    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int, HttpMethod: str = "PUT") -> str:
        return f"https://example.r2.cloudflarestorage.com/{Params['Bucket']}/{Params['Key']}?X-Amz-Signature=fake&e={ExpiresIn}"


def test_coalition_key_canonical() -> None:
    assert coalition_key_for([3, 1, 2, 1]) == "1,2,3"
    assert coalition_key_for([]) == ""


def test_migration_adds_eval_seed_columns_without_data_loss(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    con = sqlite3.connect(str(db))
    con.executescript(
        """CREATE TABLE epochs (
            epoch INTEGER PRIMARY KEY,
            status TEXT NOT NULL CHECK (status IN ('open','closed','evaluating','published','failed')),
            start_block INTEGER, close_block INTEGER, close_reason TEXT,
            base_checkpoint_sha256 TEXT, next_checkpoint_sha256 TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        INSERT INTO epochs VALUES (0, 'open', 100, NULL, NULL, NULL, NULL, 'x', 'x');
        CREATE TABLE upload_authorizations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, epoch INTEGER NOT NULL, uid INTEGER NOT NULL,
            hotkey TEXT NOT NULL, object_key TEXT, status TEXT NOT NULL, detail TEXT,
            expires_in INTEGER, issued_at TEXT NOT NULL);"""
    )
    for i in range(252):
        con.execute("INSERT INTO upload_authorizations (epoch, uid, hotkey, status, issued_at) VALUES (0, ?, ?, 'issued', 'x')", (i, f"hk{i}"))
    for i in range(4):
        con.execute("INSERT INTO upload_authorizations (epoch, uid, hotkey, status, issued_at) VALUES (0, ?, ?, 'skipped', 'x')", (300 + i, f"sr{i}"))
    con.commit()
    con.close()

    store = ValidatorStateStore(db)
    try:
        cols = {r["name"] for r in store._query("PRAGMA table_info(epochs)")}
        assert {"eval_seed_block", "eval_seed_block_hash", "eval_seed"} <= cols
        assert store.get_epoch(0)["start_block"] == 100
        assert store.count("upload_authorizations", "status='issued'") == 252
        assert store.count("upload_authorizations", "status='skipped'") == 4
        big = 2**64 - 12345
        row = store.record_eval_seed(0, eval_seed_block=1100, eval_seed_block_hash="0x" + "ab" * 32, eval_seed=big)
        assert row["eval_seed_block"] == 1100 and int(row["eval_seed"]) == big
        # never overwritten once persisted
        row = store.record_eval_seed(0, eval_seed_block=5, eval_seed_block_hash="0x00", eval_seed=7)
        assert row["eval_seed_block"] == 1100 and int(row["eval_seed"]) == big
    finally:
        store.close()
    # reopening (restart) is idempotent and keeps the persisted seed
    store2 = ValidatorStateStore(db)
    try:
        row = store2.get_epoch(0)
        assert int(row["eval_seed"]) == 2**64 - 12345 and row["eval_seed_block"] == 1100
        assert store2.count("upload_authorizations") == 256
    finally:
        store2.close()
