"""publish-presigned auto-detection must not drift onto phantom epochs.

Regression test for the runaway phantom-epoch bug: publishing pre-signed URLs for an epoch
calls ensure_epoch(), which inserts an "open" row with start_block IS NULL. The old
_target_epochs() used max(epoch) over all rows, so every refresh tick advanced the
target by one (3, 4, 5, ... 12, ...).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.crypto.presigned import generate_ed25519_hotkey
from teutonic_m1.storage.r2 import R2ArtifactStore, R2Config, R2SubmissionsStore
from teutonic_m1.storage.state_db import ValidatorStateStore


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": '"fake"'}

    def generate_presigned_url(
        self, ClientMethod: str, Params: dict[str, Any], ExpiresIn: int = 3600
    ) -> str:
        return (
            f"https://private-r2.example/{Params['Bucket']}/{Params['Key']}"
            f"?X-Amz-Expires={ExpiresIn}&method={ClientMethod}"
        )


def _published_epochs(out: str) -> list[int]:
    dec = json.JSONDecoder()
    eps: list[int] = []
    i = 0
    while True:
        j = out.find("{", i)
        if j < 0:
            break
        obj, end = dec.raw_decode(out, j)
        eps.append(int(obj["epoch"]))
        i = end
    return eps


def _rows(db_path: Path) -> list[tuple[int, str, Any]]:
    db = ValidatorStateStore(db_path)
    try:
        return [(int(r["epoch"]), r["status"], r["start_block"]) for r in db.list_epochs()]
    finally:
        db.close()


@pytest.fixture
def offline_presigned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from teutonic_m1 import cli as cli_mod

    pub_store = R2ArtifactStore(
        R2Config(bucket="teutonic-mech1", public_base_url="https://pub.example"), s3_client=_FakeS3()
    )
    sub_store = R2SubmissionsStore(
        R2Config(bucket="teutonic-mech1-submissions", public_base_url=""), s3_client=_FakeS3()
    )
    monkeypatch.setattr(cli_mod, "R2ArtifactStore", lambda cfg: pub_store)
    monkeypatch.setattr(cli_mod, "R2SubmissionsStore", lambda cfg: sub_store)
    _, hk = generate_ed25519_hotkey()
    hk_file = tmp_path / "hotkeys.json"
    hk_file.write_text(json.dumps({"5": hk}), encoding="utf-8")
    return hk_file


def _run(db_path: Path, hk_file: Path, capsys: Any) -> list[int]:
    from teutonic_m1 import cli as cli_mod

    capsys.readouterr()
    rc = cli_mod.validator_main(
        [
            "--state-db", str(db_path),
            "publish-presigned",
            "--hotkeys-json", str(hk_file),
            "--expires-in", "900",
        ]
    )
    assert rc == 0
    return _published_epochs(capsys.readouterr().out)


def test_publish_presigned_targets_stay_pinned_with_unstarted_open_rows(
    tmp_path: Path, offline_presigned: Path, capsys: Any
) -> None:
    db_path = tmp_path / "state.db"
    db = ValidatorStateStore(db_path)
    try:
        # Live shape: epochs 0,1 published; epoch 2 started and evaluating.
        for e in (0, 1):
            db.record_epoch_open(e, 1000 + e)
            db.update_epoch(e, status="published")
        db.record_epoch_open(2, 1010)
        db.update_epoch(2, status="evaluating")
    finally:
        db.close()

    active = 2
    for _ in range(6):
        assert _run(db_path, offline_presigned, capsys) == [active, active + 1]
        rows = _rows(db_path)
        assert [r[0] for r in rows] == [0, 1, 2, 3]
        # The row publish-presigned created for active+1 is an unstarted "open" placeholder.
        assert rows[3] == (3, "open", None)
    assert not any(e >= active + 2 for e, _, _ in _rows(db_path))

    # Existing phantom rows (as left by the bug) must not move the target either.
    db = ValidatorStateStore(db_path)
    try:
        for e in range(4, 13):
            db.ensure_epoch(e)
    finally:
        db.close()
    for _ in range(3):
        assert _run(db_path, offline_presigned, capsys) == [active, active + 1]
    assert max(e for e, _, _ in _rows(db_path)) == 12  # nothing new beyond the pre-existing phantoms

    # Once epoch 2 is published, the target advances exactly once, to [3, 4], and stays there.
    db = ValidatorStateStore(db_path)
    try:
        db.update_epoch(2, status="published")
    finally:
        db.close()
    for _ in range(3):
        assert _run(db_path, offline_presigned, capsys) == [3, 4]


def test_publish_presigned_targets_from_empty_state_db(
    tmp_path: Path, offline_presigned: Path, capsys: Any
) -> None:
    db_path = tmp_path / "state.db"
    for _ in range(3):
        assert _run(db_path, offline_presigned, capsys) == [0, 1]
    assert [r[0] for r in _rows(db_path)] == [0, 1]
