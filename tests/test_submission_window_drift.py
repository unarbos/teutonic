"""Submission-window cutoff drift: miners must always get a full 150-block window after
latest.json advertises submission_epoch = E, even when the previous epoch overran."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from teutonic_m1.chain.finney import FinneyChainLedger
from teutonic_m1.storage.r2 import CHAIN_INDEX_KEY, R2ArtifactStore, R2Config
from teutonic_m1.storage.state_db import ValidatorStateStore

from test_pipelined_30m_epochs import _FakeLedger, _FakeS3, _mk_commit

PREV_CLOSE = 9767578  # epoch 6 close_block on finney
DURATION = 150


def _ledger(tmp_path: Path, commits=None, name: str = "state.db") -> tuple[_FakeLedger, ValidatorStateStore]:
    db = ValidatorStateStore(tmp_path / name)
    led = _FakeLedger(
        list(commits or []),
        k=4,
        max_wait_blocks=150,
        window_mode="fixed-window",
        epoch_duration_blocks=DURATION,
        state_db=db,
    )
    return led, db


def _close_epoch(led: _FakeLedger, epoch: int, start: int, close: int) -> None:
    led._now = start
    led.open_epoch(epoch, start_block=start)
    led._now = close
    led.poll_commitments(epoch)
    assert led.is_closed(epoch)
    assert led.close_block(epoch) == close


def _epoch6_closed(tmp_path: Path, commits=None, name: str = "state.db"):
    led, db = _ledger(tmp_path, commits, name)
    _close_epoch(led, 6, PREV_CLOSE - DURATION, PREV_CLOSE)
    return led, db


def test_on_time_advertisement_keeps_exact_prev_close_plus_150(tmp_path: Path) -> None:
    led, db = _epoch6_closed(tmp_path)
    # Epoch 6 closes and epoch 7 is advertised right at the cutoff block.
    win = led.plan_submission_window(7, current_block=PREV_CLOSE, advertised=True)
    assert win["start_block"] == PREV_CLOSE
    assert win["open_block"] == PREV_CLOSE + 1
    assert win["close_block"] == PREV_CLOSE + DURATION
    row = db.get_epoch(7)
    assert row["start_block"] == PREV_CLOSE
    assert row["close_block"] == PREV_CLOSE + DURATION
    assert row["close_reason"] is None and row["status"] == "open"

    # run-epoch 7 starts a little later (eval-server reload), still inside the window: plan kept.
    led._now = PREV_CLOSE + 12
    assert led.open_epoch(7) == PREV_CLOSE
    led.poll_commitments(7)
    assert not led.is_closed(7)
    led._now = PREV_CLOSE + DURATION - 1
    led.poll_commitments(7)
    assert not led.is_closed(7)
    led._now = PREV_CLOSE + DURATION
    led.poll_commitments(7)
    assert led.is_closed(7)
    assert led.close_block(7) == PREV_CLOSE + DURATION
    db.close()


def test_slightly_late_advertisement_guarantees_full_150_after_current_block(tmp_path: Path) -> None:
    led, db = _epoch6_closed(tmp_path)
    late = PREV_CLOSE + 40  # advertised 40 blocks after the previous cutoff
    win = led.plan_submission_window(7, current_block=late, advertised=True)
    assert win["open_block"] == PREV_CLOSE + 1  # nothing dropped
    assert win["close_block"] == late + DURATION
    assert win["close_block"] - late == DURATION

    led._now = late + 5
    led.open_epoch(7)
    led._now = PREV_CLOSE + DURATION + 1  # old cutoff passed, extended window still open
    led.poll_commitments(7)
    assert not led.is_closed(7)
    led._now = late + DURATION
    led.poll_commitments(7)
    assert led.is_closed(7)
    assert led.close_block(7) == late + DURATION
    db.close()


def test_overrun_past_scheduled_close_extends_and_keeps_gap_commitments(tmp_path: Path) -> None:
    # Reproduces epoch 7: latest.json switched to submission_epoch=7 ~6 blocks AFTER the
    # scheduled epoch-7 cutoff (prev_close + 150).
    advertised_at = PREV_CLOSE + DURATION + 6
    commits = [
        _mk_commit(46, 7, PREV_CLOSE + DURATION),  # UID 46 committed exactly at the old cutoff
        _mk_commit(50, 7, PREV_CLOSE),  # on prev close block -> excluded (belongs to epoch 6)
        _mk_commit(51, 7, advertised_at + 100),  # inside the extended window
        _mk_commit(52, 7, advertised_at + DURATION + 1),  # after extended cutoff -> excluded
        _mk_commit(53, 8, advertised_at + 10),  # different epoch -> excluded
    ]
    led, db = _epoch6_closed(tmp_path, commits)
    win = led.plan_submission_window(7, current_block=advertised_at, advertised=True)
    assert win["open_block"] == PREV_CLOSE + 1
    assert win["close_block"] == advertised_at + DURATION

    # Validator process restart between advertisement and run-epoch 7: plan survives via state DB.
    led2 = _FakeLedger(
        commits, k=4, max_wait_blocks=150, window_mode="fixed-window",
        epoch_duration_blocks=DURATION, state_db=db,
    )
    led2._now = advertised_at + 15
    assert led2.open_epoch(7) == PREV_CLOSE
    got = led2.poll_commitments(7)
    assert not led2.is_closed(7)
    assert sorted(c.uid for c in got) == [46, 51]
    led2._now = advertised_at + DURATION - 1
    led2.poll_commitments(7)
    assert not led2.is_closed(7)
    led2._now = advertised_at + DURATION
    got = led2.poll_commitments(7)
    assert led2.is_closed(7)
    assert led2.close_block(7) == advertised_at + DURATION
    assert sorted(c.uid for c in got) == [46, 51]
    db.close()


def test_epoch_opened_late_without_plan_gets_full_window_from_open(tmp_path: Path) -> None:
    # Epoch 7 as left by the old code: advertised late, never planned, not yet opened.
    led, db = _epoch6_closed(tmp_path)
    db.ensure_epoch(7, status="open")
    open_at = PREV_CLOSE + DURATION + 90
    led._now = open_at
    assert led.open_epoch(7) == PREV_CLOSE
    led.poll_commitments(7)
    assert not led.is_closed(7)  # old code would have closed immediately here
    assert db.get_epoch(7)["close_block"] == open_at + DURATION
    led._now = open_at + DURATION
    led.poll_commitments(7)
    assert led.is_closed(7)
    assert led.close_block(7) == open_at + DURATION
    db.close()


def test_is_closed_with_now_block_respects_extended_plan(tmp_path: Path) -> None:
    led, db = _epoch6_closed(tmp_path)
    led._now = PREV_CLOSE + DURATION + 20
    led.open_epoch(7)
    assert not led.is_closed(7, now_block=PREV_CLOSE + DURATION + 100)
    assert led.is_closed(7, now_block=PREV_CLOSE + DURATION + 20 + DURATION)
    assert led.close_block(7) == PREV_CLOSE + DURATION + 20 + DURATION
    db.close()


def test_planned_window_is_published_in_latest_json(tmp_path: Path) -> None:
    fake = _FakeS3()
    cfg = R2Config(
        bucket="teutonic-mech1",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        access_key_id="k",
        secret_access_key="s",
        public_base_url="https://pub.example.r2.dev",
    )
    store = R2ArtifactStore(cfg, s3_client=fake)
    store.upload_json("latest.json", {"current_epoch": 6})
    store.upload_json(CHAIN_INDEX_KEY, {"schema_version": 1, "current_epoch": 6, "epochs": []})
    adv = PREV_CLOSE + DURATION + 6
    store.update_active_eval_pointers(
        evaluating_epoch=6,
        submission_epoch=7,
        submissions_manifest_url="https://pub.example.r2.dev/published/epoch_0006/submissions_manifest.json",
        live_scores_url="https://pub.example.r2.dev/published/epoch_0006/live_scores.json",
        submission_window={"start_block": PREV_CLOSE, "open_block": PREV_CLOSE + 1, "close_block": adv + DURATION},
        epoch_duration_blocks=DURATION,
    )
    latest = json.loads(fake.objects["latest.json"])
    assert latest["submission_epoch"] == 7
    assert latest["submission_open_block"] == PREV_CLOSE + 1
    assert latest["submission_close_block"] == adv + DURATION
    assert latest["active_eval"]["submission_close_block"] == adv + DURATION
    assert json.loads(fake.objects["published/latest.json"])["submission_close_block"] == adv + DURATION

    # Final latest.json rewrite at epoch finalization carries the window forward.
    store.publish_latest_pointer(current_epoch=7, checkpoint_sha256="abc", extra={"submission_epoch": 7})
    assert json.loads(fake.objects["latest.json"])["submission_close_block"] == adv + DURATION

    # Stale writer for another epoch does not overwrite.
    store.publish_submission_window(submission_epoch=6, open_block=1, close_block=2)
    assert json.loads(fake.objects["latest.json"])["submission_close_block"] == adv + DURATION
    # Same epoch may update (e.g. extended at open).
    store.publish_submission_window(submission_epoch=7, open_block=PREV_CLOSE + 1, close_block=adv + DURATION + 9)
    assert json.loads(fake.objects["latest.json"])["submission_close_block"] == adv + DURATION + 9

    # Next epoch advertised on time replaces the window.
    store.update_active_eval_pointers(
        evaluating_epoch=7,
        submission_epoch=8,
        submissions_manifest_url="u",
        live_scores_url="v",
        submission_window={"start_block": 1, "open_block": 2, "close_block": 151},
        epoch_duration_blocks=DURATION,
    )
    latest = json.loads(fake.objects["latest.json"])
    assert latest["submission_window_epoch"] == 8 and latest["submission_close_block"] == 151
