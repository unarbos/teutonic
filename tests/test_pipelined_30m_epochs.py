"""Tests for the 30-minute (150-block) pipelined Mechanism 1 epoch architecture."""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from teutonic_m1.chain.finney import (
    FinneyChainLedger,
    MetagraphSnapshot,
    OnChainCommitment,
    weights_to_u16,
)
from teutonic_m1.cli import run_continuous_eval_rounds
from teutonic_m1.dashboard.live import build_live_dashboard
from teutonic_m1.data.teutonic_dataset import EpochSampler, SimpleByteTokenizer
from teutonic_m1.protocol.loo_lcb import compute_rolling_weights, should_submit_weights
from teutonic_m1.storage.r2 import (
    CHAIN_INDEX_KEY,
    R2ArtifactStore,
    R2Config,
    published_live_scores_key,
    published_submission_key,
    published_submissions_manifest_key,
)
from teutonic_m1.storage.state_db import ValidatorStateStore


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kw: Any) -> dict[str, Any]:
        self.objects[Key] = bytes(Body)
        return {"ETag": "fake"}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            class _NotFound(Exception):
                response = {"Error": {"Code": "404"}}
            raise _NotFound(Key)
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            class _NoSuchKey(Exception):
                response = {"Error": {"Code": "NoSuchKey"}}
            raise _NoSuchKey(Key)
        raw = self.objects[Key]
        return {"Body": SimpleNamespace(read=lambda: raw)}


class _FakeLedger(FinneyChainLedger):
    def __init__(self, commits: list[OnChainCommitment], **kw: Any) -> None:
        super().__init__(**kw)
        self._fake_commits = commits
        self._now = 1000

    def current_block(self) -> int:
        return self._now

    def fetch_metagraph(self) -> MetagraphSnapshot:
        hks = {c.uid: c.hotkey for c in self._fake_commits}
        return MetagraphSnapshot(
            netuid=3,
            block=self._now,
            n=len(hks),
            uids=sorted(hks.keys()),
            hotkeys=hks,
            hotkey_to_uid={v: k for k, v in hks.items()},
            stakes_rao={},
            validator_permits={},
        )

    def fetch_channel_commitments(
        self,
        *,
        metagraph: Any = None,
        epoch: int | None = None,
        min_block: int | None = None,
    ) -> list[OnChainCommitment]:
        out = []
        for c in self._fake_commits:
            if epoch is not None and c.epoch != epoch:
                continue
            if min_block is not None and c.block < min_block:
                continue
            out.append(c)
        return sorted(out, key=lambda x: (x.block, x.uid))


def _mk_commit(uid: int, epoch: int, block: int) -> OnChainCommitment:
    hk = f"5FakeHotkey{uid:04d}"
    return OnChainCommitment(
        uid=uid,
        hotkey=hk,
        epoch=epoch,
        sha256_prefix="ab" * 8,
        url=f"submissions/epoch_{epoch:04d}/uid_{uid:04d}_{hk}.safetensors",
        block=block,
        channel=1,
        raw_payload=f"t1:{epoch}:{'ab'*8}:submissions/epoch_{epoch:04d}/uid_{uid:04d}_{hk}.safetensors",
    )


def test_fixed_window_no_early_close_and_chained_boundaries(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "state.db")
    # 10 commitments (> target 8 and > k=4) all inside epoch 0 window [1000, 1150]
    commits_e0 = [_mk_commit(uid, 0, 1005 + uid) for uid in range(1, 11)]
    # Epoch 1 commitments inside (1150, 1300], plus one at 1150 (excluded) and one at 1301 (excluded)
    commits_e1 = [
        _mk_commit(99, 1, 1150),  # on prev_close_block -> excluded
        _mk_commit(11, 1, 1151),
        _mk_commit(12, 1, 1300),  # on deadline -> included
        _mk_commit(13, 1, 1301),  # after deadline -> excluded
    ]
    ledger = _FakeLedger(
        commits_e0 + commits_e1,
        k=4,
        max_wait_blocks=150,
        window_mode="fixed-window",
        epoch_duration_blocks=150,
        state_db=db,
    )
    ledger._now = 1000
    sb0 = ledger.open_epoch(0)
    assert sb0 == 1000

    # At block 1050, even though 10 >= k=4 commitments arrived, fixed-window must NOT early-close!
    ledger._now = 1050
    c0 = ledger.poll_commitments(0)
    assert len(c0) == 10
    assert not ledger.is_closed(0)

    # At block 1150, window closes cleanly with all 10 commitments
    ledger._now = 1150
    c0_done = ledger.poll_commitments(0)
    assert len(c0_done) == 10
    assert ledger.is_closed(0)
    assert ledger.close_block(0) == 1150
    assert ledger.close_reason(0) == "fixed_window"

    # Epoch 1 chains start_block = epoch 0's close_block (1150), window (1150, 1300]
    # (opened on time at block 1150; opening it late would extend the cutoff, see
    # tests/test_submission_window_drift.py)
    ledger._now = 1150
    sb1 = ledger.open_epoch(1)
    ledger._now = 1305
    assert sb1 == 1150
    c1 = ledger.poll_commitments(1)
    assert ledger.is_closed(1)
    assert ledger.close_block(1) == 1300
    assert [c.uid for c in c1] == [11, 12]
    db.close()


def test_immediate_public_submissions_and_active_eval_pointers(tmp_path: Path) -> None:
    fake_s3 = _FakeS3()
    cfg = R2Config(
        bucket="teutonic-mech1",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        access_key_id="k",
        secret_access_key="s",
        public_base_url="https://pub.example.r2.dev",
    )
    store = R2ArtifactStore(cfg, s3_client=fake_s3)
    # Seed existing latest.json & chain_index.json
    store.upload_json("latest.json", {"current_epoch": 2, "checkpoint_sha256": "aaa"})
    store.upload_json(CHAIN_INDEX_KEY, {"schema_version": 1, "current_epoch": 2, "epochs": []})

    f1 = tmp_path / "uid1.safetensors"
    f2 = tmp_path / "uid2.safetensors"
    f1.write_bytes(b"weights-uid-1")
    f2.write_bytes(b"weights-uid-2")

    pub = store.publish_epoch_submissions(
        epoch=2,
        submissions=[
            {"uid": 181, "hotkey": "5Hk181", "local_path": str(f1), "commit_block": 9767001},
            {"uid": 45, "hotkey": "5Hk45", "local_path": str(f2), "commit_block": 9767005},
        ],
        close_block=9767100,
        base_checkpoint_sha256="aaa",
    )
    assert pub["manifest_key"] == published_submissions_manifest_key(2)
    assert published_submission_key(2, 45) in fake_s3.objects
    assert published_submission_key(2, 181) in fake_s3.objects
    manifest = json.loads(fake_s3.objects[published_submissions_manifest_key(2)].decode())
    assert manifest["epoch"] == 2
    assert manifest["count"] == 2
    assert [r["uid"] for r in manifest["submissions"]] == [45, 181]

    live_pub = store.publish_live_scores(2, {"epoch": 2, "round": 0, "coalition_loss": 7.5, "miners": []})
    assert live_pub["live_scores_key"] == published_live_scores_key(2)

    store.update_active_eval_pointers(
        evaluating_epoch=2,
        submission_epoch=3,
        submissions_manifest_url=pub["manifest_url"],
        live_scores_url=live_pub["live_scores_url"],
    )
    latest = store.get_json("latest.json")
    assert latest is not None
    assert latest["current_epoch"] == 2  # checkpoint epoch preserved
    assert latest["evaluating_epoch"] == 2
    assert latest["submission_epoch"] == 3  # async next submission epoch!
    assert latest["submissions_manifest_url"] == pub["manifest_url"]
    assert latest["live_scores_url"] == live_pub["live_scores_url"]

    ci = store.get_json(CHAIN_INDEX_KEY)
    assert ci is not None
    assert ci["submission_epoch"] == 3
    assert ci["active_eval"]["submissions_manifest_url"] == pub["manifest_url"]


def test_sample_eval_round_non_overlapping_and_deterministic() -> None:
    tok = SimpleByteTokenizer()
    docs = [f"document number {i} with distinct payload text {i*17} " * 8 for i in range(400)]
    s1 = EpochSampler(seed=999, offline=True, offline_texts=docs, tokenizer=tok)
    s2 = EpochSampler(seed=999, offline=True, offline_texts=docs, tokenizer=tok)

    seen1: set = set()
    seen2: set = set()
    all_ids: list[str] = []
    for r in range(3):
        seqs1, ids1 = s1.sample_eval_round(epoch=4, round_index=r, eval_tokens=128, seq_len=32, used_docs=seen1)
        seqs2, ids2 = s2.sample_eval_round(epoch=4, round_index=r, eval_tokens=128, seq_len=32, used_docs=seen2)
        assert seqs1 == seqs2
        assert ids1 == ids2
        assert len(seqs1) == 4 and all(2 <= len(row) <= 32 for row in seqs1)  # whole-doc packed
        assert not (set(ids1) & set(all_ids))  # strictly non-overlapping across rounds
        all_ids.extend(ids1)


def test_continuous_eval_rounds_tightens_lcb_and_respects_budget() -> None:
    # Fake pool: uid 1 helps (LOO loss higher than coalition), uid 2 is poisoned (LOO loss lower than coalition)
    class _FakePool:
        def __len__(self) -> int:
            return 2

        def loss_coalition(self, seqs: list[list[int]], weighted: list[Any], **kw: Any) -> Any:
            paths = {str(p) for p, _ in weighted}
            n = len(seqs)
            if len(paths) == 2:
                # Coalition (uid1 + uid2): per-doc losses around 5.0
                losses = [5.0 + (0.02 if i % 2 == 0 else -0.02) for i in range(n)]
            elif "uid1" in paths:
                # LOO(uid2) = only uid1 -> much LOWER loss (uid2 was poisoned!)
                losses = [4.7 + (0.02 if i % 2 == 0 else -0.02) for i in range(n)]
            elif not paths:
                # Bare base: standalone solos are uid1 alone (4.7) and uid2 alone (5.15 - 0.05),
                # both below base, so both pass the standalone gate and enter the coalition.
                losses = [5.15 + (0.02 if i % 2 == 0 else -0.02) for i in range(n)]
            else:
                # LOO(uid1) = only uid2 -> HIGHER loss (uid1 was helpful!)
                losses = [5.10 + (0.02 if i % 2 == 0 else -0.02) for i in range(n)]
            return SimpleNamespace(mean_nll=sum(losses) / len(losses), per_seq_nll=losses)

    # Injectable fake clock: each round takes 400s; budget is 1000s -> should run rounds 0 and 1 (800s),
    # then remaining=200s < max(400*1.15=460s, 60s) -> stop cleanly after 2 rounds!
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def sample_round(r: int) -> list[list[int]]:
        now[0] += 400.0
        return [[1, 2, 3, 4]] * 8

    refs = [
        SimpleNamespace(uid=1, path="uid1", sha256="a" * 64),
        SimpleNamespace(uid=2, path="uid2", sha256="b" * 64),
    ]
    round_snapshots: list[dict[str, Any]] = []

    epoch_res, final_live, cum_coal, cum_loo = run_continuous_eval_rounds(
        pool=_FakePool(),
        valid_refs=refs,
        sample_round_fn=sample_round,
        eval_budget_seconds=1000.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=4,
        epoch=5,
        hotkeys_by_uid={1: "5Hk1", 2: "5Hk2"},
        on_round_complete=lambda ls, _er: round_snapshots.append(ls),
        clock=fake_clock,
    )

    assert len(round_snapshots) == 2
    assert round_snapshots[0]["round"] == 0 and round_snapshots[0]["n_docs"] == 8
    assert round_snapshots[1]["round"] == 1 and round_snapshots[1]["n_docs"] == 16
    assert final_live["rounds_completed"] == 2
    assert final_live["n_tokens"] == 16 * 4
    assert len(cum_coal) == 16
    # uid 1 is helpful -> positive LCB & projected_merge=True; uid 2 is poisoned -> LCB=0 & projected_merge=False
    by_uid = {m["uid"]: m for m in final_live["miners"]}
    assert by_uid[1]["marginal_lcb"] > 0.0 and by_uid[1]["projected_merge"] is True
    assert by_uid[2]["marginal_lcb"] == 0.0 and by_uid[2]["projected_merge"] is False
    assert epoch_res.reward_weights[1] > 0.0
    assert epoch_res.reward_weights[2] == 0.0


def test_rolling_10_epoch_weights_and_hourly_cadence(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "state.db")
    # Populate 12 epochs (0..11):
    # - Epoch 0..1: uid 10 got 1.0 (should fall out of 10-epoch window [2..11])
    # - Epochs 2..11 (10 epochs): uid 20 got 1.0 in 8 epochs, uid 30 got 1.0 in 2 epochs
    for ep in range(12):
        db.record_epoch_open(ep, 1000 + ep * 150)
        db.update_epoch(ep, status="published")
        if ep < 2:
            db.upsert_score(ep, 10, normalized_weight=1.0, marginal_lcb=0.1, raw_delta=0.1)
        elif ep < 10:
            db.upsert_score(ep, 20, normalized_weight=1.0, marginal_lcb=0.1, raw_delta=0.1)
        else:
            db.upsert_score(ep, 30, normalized_weight=1.0, marginal_lcb=0.1, raw_delta=0.1)

    rw = compute_rolling_weights(db, current_epoch=11, window_epochs=10)
    assert rw["window_epochs"] == list(range(2, 12))
    assert rw["window_size"] == 10
    assert 10 not in rw["normalized_weights"]
    assert pytest.approx(rw["raw_averages"][20], abs=1e-9) == 0.8
    assert pytest.approx(rw["raw_averages"][30], abs=1e-9) == 0.2
    assert pytest.approx(rw["normalized_weights"][20], abs=1e-9) == 0.8
    assert pytest.approx(rw["normalized_weights"][30], abs=1e-9) == 0.2

    dests, u16 = weights_to_u16(rw["normalized_weights"])
    assert dests == [20, 30]
    assert sum(u16) == 65535

    # Hourly cadence checks
    t0 = _dt.datetime(2026, 12, 20, 22, 0, 0, tzinfo=_dt.timezone.utc)
    due0, reason0, _ = should_submit_weights(db, current_epoch=11, interval_seconds=3600, interval_epochs=2, now_utc=t0)
    assert due0 is True and reason0 == "initial_submission"

    db.record_weight_submission(
        epoch=11,
        window_start_epoch=2,
        window_end_epoch=11,
        window_size=10,
        normalized_weights=rw["normalized_weights"],
        dests=dests,
        weights_u16=u16,
        status="submitted",
        tx_hash="0xabc",
        submitted_block=5000,
        submitted_at=t0.isoformat().replace("+00:00", "Z"),
    )

    # 30 minutes later, 1 epoch later -> NOT due yet
    t1 = t0 + _dt.timedelta(minutes=30)
    due1, _, next_due = should_submit_weights(db, current_epoch=12, interval_seconds=3600, interval_epochs=2, now_utc=t1)
    assert due1 is False
    assert next_due is not None

    # 60 minutes later -> DUE
    t2 = t0 + _dt.timedelta(minutes=60)
    due2, _, _ = should_submit_weights(db, current_epoch=12, interval_seconds=3600, interval_epochs=2, now_utc=t2)
    assert due2 is True

    # Or 2 epochs later (even if 55m elapsed) -> DUE
    t3 = t0 + _dt.timedelta(minutes=55)
    due3, _, _ = should_submit_weights(db, current_epoch=13, interval_seconds=3600, interval_epochs=2, now_utc=t3)
    assert due3 is True

    # Dashboard surfaces rolling_weights + live_eval + target_commitments=8
    dash = build_live_dashboard(
        epoch=12,
        k=8,
        max_wait_blocks=150,
        start_block=3000,
        current_block=3050,
        status="evaluating",
        state_db=db,
        window_mode="fixed-window",
        epoch_duration_blocks=150,
        target_commitments=8,
        live_eval={"epoch": 12, "round": 1, "rounds_completed": 2, "coalition_loss": 7.42, "miners": []},
        submissions_manifest_url="https://pub.example.r2.dev/published/epoch_0012/submissions_manifest.json",
        live_scores_url="https://pub.example.r2.dev/published/epoch_0012/live_scores.json",
    )
    assert dash["network"]["window_mode"] == "fixed-window"
    assert dash["network"]["target_commitments"] == 8
    assert dash["network"]["epoch_duration_blocks"] == 150
    assert dash["network"]["live_coalition_loss"] == 7.42
    assert dash["live_eval"]["rounds_completed"] == 2
    assert dash["rolling_weights"]["window_size"] == 10
    assert dash["rolling_weights"]["last_tx_hash"] == "0xabc"
    db.close()
