"""Parallel R2 adapter downloads in FinneyChainLedger.close_and_publish (--download-workers)."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.chain.finney import FinneyChainLedger, encode_commitment_payload
from teutonic_m1.protocol.quorum import QuorumError
from teutonic_m1.crypto.presigned import generate_ed25519_hotkey
from teutonic_m1.storage import ValidatorStateStore
from teutonic_m1.storage.r2 import R2Config, R2SubmissionsStore, submission_object_key


class _Val:
    def __init__(self, v: Any) -> None:
        self.value = v


class _Body(io.BytesIO):
    pass


class _SlowS3:
    """Thread-safe fake S3 with artificial per-download latency and concurrency tracking."""

    def __init__(self, delay: float = 0.0) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.delay = delay
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if (Bucket, Key) not in self.objects:
                raise KeyError(Key)
            data = self.objects[(Bucket, Key)]
            return {"ContentLength": len(data), "Body": _Body(data)}
        finally:
            with self._lock:
                self.active -= 1


class _FakeSub:
    def __init__(self, hotkeys: dict[int, str], commits: dict) -> None:
        self._hotkeys = hotkeys
        self._commits = commits

    def get_block_number(self, _: Any) -> int:
        return 200

    def query(self, module: str, storage: str, params: list[Any]) -> _Val:
        if (module, storage) == ("SubtensorModule", "SubnetworkN"):
            return _Val(len(self._hotkeys))
        if (module, storage) == ("Commitments", "ChannelCommitmentOf"):
            return _Val(self._commits.get((int(params[0]), str(params[1]), int(params[2]))))
        return _Val(None)

    def query_map(self, module: str, storage: str, params: list[Any], page_size: int = 256) -> list[Any]:
        if (module, storage) == ("SubtensorModule", "Keys"):
            return [(_Val(uid), _Val(hk)) for uid, hk in self._hotkeys.items()]
        return []


BUCKET = "teutonic-mech1-submissions"


def _build(tmp_path: Path, n: int, *, delay: float = 0.0, bad: dict[int, str] | None = None,
           state_db: Any = None, tag: str = "a"):
    bad = bad or {}
    hks = {u: generate_ed25519_hotkey()[1] for u in range(n)}
    s3 = _SlowS3(delay)
    store = R2SubmissionsStore(R2Config(bucket=BUCKET, public_base_url=""), s3_client=s3)
    commits = {}
    for uid in range(n):
        body = f"adapter-body-{uid}".encode() * 10
        key = submission_object_key(0, uid, hks[uid])
        sha = hashlib.sha256(body).hexdigest()
        kind = bad.get(uid)
        if kind != "missing":
            s3.put_object(BUCKET, key, body)
        if kind == "mismatch":
            sha = "e" * 64
        commit_key = key
        if kind == "wrong_key":
            commit_key = f"submissions/epoch_0000/uid_{uid:04d}_other.safetensors"
        # distinct commit blocks, reverse uid order so commitment order != uid order
        commits[(3, hks[uid], 1)] = {"block": 100 + (n - uid), "info": encode_commitment_payload(0, sha, commit_key)}
    sub = _FakeSub(hks, commits)
    ledger = FinneyChainLedger(
        netuid=3, channel=1, k=n, max_wait_blocks=500,
        download_dir=tmp_path / tag / "dl", public_dir=tmp_path / tag / "pub",
        substrate=sub, state_db=state_db,
    )
    ledger.open_epoch(0, start_block=100)
    ledger.poll_commitments(0)
    assert ledger.is_closed(0)
    return ledger, store, s3


def test_parallel_downloads_match_sequential_and_speed_up(tmp_path: Path) -> None:
    n = 12
    bad = {2: "mismatch", 5: "missing", 9: "wrong_key"}
    led_s, store_s, _ = _build(tmp_path, n, delay=0.1, bad=bad, tag="seq")
    rej_s: dict[int, str] = {}
    t0 = time.perf_counter()
    refs_s = led_s.close_and_publish(0, submissions_store=store_s, rejected=rej_s, download_workers=1)
    t_seq = time.perf_counter() - t0

    led_p, store_p, s3_p = _build(tmp_path, n, delay=0.1, bad=bad, tag="par")
    rej_p: dict[int, str] = {}
    t0 = time.perf_counter()
    refs_p = led_p.close_and_publish(0, submissions_store=store_p, rejected=rej_p, download_workers=16)
    t_par = time.perf_counter() - t0

    order = [c.uid for c in led_s.get_commitments(0)]
    assert [r.uid for r in refs_s] == [u for u in order if u not in bad]
    assert [(r.uid, r.sha256) for r in refs_p] == [(r.uid, r.sha256) for r in refs_s]
    assert list(rej_p) == list(rej_s)  # same uids, same insertion (commitment) order
    assert {u: v.split(':')[0] for u, v in rej_p.items()} == {u: v.split(':')[0] for u, v in rej_s.items()}
    assert set(rej_p) == set(bad)
    for r in refs_p:
        assert (Path(r.path) / "adapter_model.safetensors").read_bytes() == (f"adapter-body-{r.uid}".encode() * 10)
    man_s = (tmp_path / "seq" / "pub" / "epoch_0" / "published_manifest.json").read_text()
    man_p = (tmp_path / "par" / "pub" / "epoch_0" / "published_manifest.json").read_text()
    import json
    js, jp = json.loads(man_s), json.loads(man_p)
    assert [x["uid"] for x in js["published"]] == [x["uid"] for x in jp["published"]]
    assert sorted(js["rejected"]) == sorted(jp["rejected"])
    assert s3_p.max_active > 1
    assert t_par < t_seq / 2, (t_seq, t_par)


def test_parallel_download_failures_recorded_in_state_db(tmp_path: Path) -> None:
    n = 8
    bad = {1: "mismatch", 3: "missing", 6: "wrong_key"}
    db = ValidatorStateStore(tmp_path / "state.db")
    try:
        led, store, _ = _build(tmp_path, n, bad=bad, state_db=db, tag="db")
        rej: dict[int, str] = {}
        refs = led.close_and_publish(0, submissions_store=store, rejected=rej, download_workers=4)
        assert [r.uid for r in refs] == [u for u in [c.uid for c in led.get_commitments(0)] if u not in bad]
        subs = {r["uid"]: r for r in db.list_submissions(0)}
        assert subs[1]["verification_status"] == "rejected"
        assert subs[1]["rejection_reason"].startswith("commitment_mismatch")
        assert subs[3]["verification_status"] == "download_failed"
        assert subs[6]["verification_status"] == "rejected"
        assert subs[6]["rejection_reason"].startswith("invalid_object_key")
        for uid in (0, 2, 4, 5, 7):
            assert subs[uid]["verification_status"] == "verified"
        assert db.journal_mode().lower() == "wal"
    finally:
        db.close()


def test_parallel_strict_raises_first_error_in_commitment_order(tmp_path: Path) -> None:
    n = 6
    # commitment order is reverse uid; uid 4 comes before uid 1 in commitment order
    bad = {1: "missing", 4: "mismatch"}
    led, store, _ = _build(tmp_path, n, bad=bad, tag="strict")
    order = [c.uid for c in led.get_commitments(0)]
    assert order.index(4) < order.index(1)
    with pytest.raises(QuorumError, match="uid=4 commitment_mismatch"):
        led.close_and_publish(0, submissions_store=store, strict=True, download_workers=8)

    led2, store2, _ = _build(tmp_path, n, bad={1: "missing"}, tag="strict2")
    with pytest.raises(KeyError):
        led2.close_and_publish(0, submissions_store=store2, strict=True, download_workers=8)
    # sequential strict gives the same error type
    led3, store3, _ = _build(tmp_path, n, bad={1: "missing"}, tag="strict3")
    with pytest.raises(KeyError):
        led3.close_and_publish(0, submissions_store=store3, strict=True, download_workers=1)


def test_download_workers_clamped_and_default(tmp_path: Path) -> None:
    led, store, s3 = _build(tmp_path, 3, delay=0.02, tag="clamp")
    refs = led.close_and_publish(0, submissions_store=store, download_workers=0)
    assert len(refs) == 3 and s3.max_active == 1
    import inspect
    assert inspect.signature(FinneyChainLedger.close_and_publish).parameters["download_workers"].default == 16

    import teutonic_m1.cli as cli
    a = cli._build_validator_parser().parse_args(
        ["run-epoch", "--epoch", "0", "--base-checkpoint", "x", "--eval-server-url", "u"]
    )
    assert a.download_workers == 16
    a = cli._build_validator_parser().parse_args(
        ["run-epoch", "--epoch", "0", "--base-checkpoint", "x", "--eval-server-url", "u", "--download-workers", "4"]
    )
    assert a.download_workers == 4
