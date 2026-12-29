"""Run 10 early merge manifests: public submission copies at close, weights at LOO end."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import pytest
import torch

from teutonic_m1.sync.early_manifests import EarlyManifestPublisher, public_submission_key
from tests.test_run10 import (
    _FakePublicStore,
    _TINY_2D_SHAPE,
    _make_run10_validator,
    _write_lora_safetensors,
)

PROV = "sync/run-0010/epochs/epoch_0000_provisional.json"
WEIGHTS = "sync/run-0010/epochs/epoch_0000_weights.json"


class _Pool:
    def __init__(self, candidate_nan=False):
        self.candidate_nan = candidate_nan
        self.events = []

    def eval_base_parallel(self, seqs_a, seqs_b):
        return {
            "loss_a": 4.0, "per_seq_a": [4.0] * len(seqs_a), "per_tok_a": [],
            "loss_b": 4.1, "per_seq_b": [4.1] * len(seqs_b),
            "tokens_b": len(seqs_b) * 3, "seconds": 1.0,
        }

    def eval_subsets_parallel(self, jobs, alpha, seqs_a):
        self.events.append("loo")
        return [[3.85] * len(seqs_a), [3.93] * len(seqs_a), [3.87] * len(seqs_a)]

    eval_loo_parallel = eval_subsets_parallel

    def _cand(self, n, loss):
        if self.candidate_nan:
            return [float("nan")] * n, float("nan")
        return [loss] * n, loss

    def eval_candidate_parallel(self, weighted_paths, seqs_a, seqs_b):
        self.events.append("candidate")
        a, la = self._cand(len(seqs_a), 3.82)
        b, lb = self._cand(len(seqs_b), 3.95)
        return {"per_seq_a": a, "loss_a": la, "per_seq_b": b, "loss_b": lb}

    def eval_merged_trials_parallel(self, weighted_paths, alphas, seqs_b):
        self.events.append("candidate")
        b, lb = self._cand(len(seqs_b), 3.95)
        return [(1.0, {"gpu_id": 0, "mean_loss": lb, "per_seq": b})]

    def eval_loaded(self, gpu_id, seqs_a):
        a, la = self._cand(len(seqs_a), 3.82)
        return {"gpu_id": gpu_id, "mean_loss": la, "per_seq": a}

    def commit_merged_all(self, weighted_paths, alpha):
        pass

    def save_checkpoint(self, out_dir, **kwargs):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"checkpoint_sha256": "deadbeef" * 8}


def _setup(tmp_path, pool, monkeypatch):
    monkeypatch.setenv("TEUTONIC_RUN10_SHARD_CANDIDATE", "1")
    torch.manual_seed(99)
    a10 = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b10 = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    files = {
        10: _write_lora_safetensors(tmp_path / "m10.safetensors", a_mat=a10, b_mat=b10, lora_alpha=4.0, rank=4),
        20: _write_lora_safetensors(
            tmp_path / "m20.safetensors",
            a_mat=torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1,
            b_mat=torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1,
            lora_alpha=4.0, rank=4,
        ),
        30: _write_lora_safetensors(tmp_path / "m30.safetensors", a_mat=a10 * 0.25, b_mat=b10 * 4.0, lora_alpha=4.0, rank=4),
    }
    v = _make_run10_validator(tmp_path, pool)
    ep = v.db.open_epoch(
        epoch=0, open_block=9829850, close_block=9830000,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    rows = [(10, "hk10", 9829900), (20, "hk20", 9829910), (30, "hk30", 9829920)]
    shas = {}
    for uid, hk, blk in rows:
        sha = f"{uid:02x}" * 32
        shas[uid] = sha
        v.db.insert_submission(
            epoch=0, block_number=blk, extrinsic_index=1, uid=uid, hotkey=hk,
            sha256_hex=sha, object_key=f"submissions/stream/u{uid}.teu",
            commit_timestamp_utc="2026-12-29T00:00:00Z",
        )
        v.db.update_submission(0, blk, 1, status="valid", local_path=str(files[uid]))
    # A rejected commit must never be copied.
    v.db.insert_submission(
        epoch=0, block_number=9829930, extrinsic_index=2, uid=20, hotkey="hk20",
        sha256_hex="ee" * 32, object_key="submissions/stream/u20_bad.teu",
        commit_timestamp_utc="2026-12-29T00:00:00Z",
    )
    v.db.update_submission(0, 9829930, 2, status="rejected", reject_reason="invalid_lora")
    originals = {uid: Path(f).read_bytes() for uid, f in files.items()}
    return v, ep, originals, shas


def _join(v):
    if getattr(v, "_early", None) is not None:
        v._early.join(30)


def test_early_manifests_normal_epoch(tmp_path: Path, monkeypatch):
    pool = _Pool()
    v, ep, files, shas = _setup(tmp_path, pool, monkeypatch)
    v._evaluate_and_close_epoch(ep, 9830001)
    _join(v)
    js = v.r2_pub.public_store.jsons
    prov = js[PROV]
    assert prov["epoch"] == 0 and prov["close_block"] == 9830000
    assert prov["base_checkpoint_prefix"] == "checkpoints/mech1/epoch_0000"
    assert prov["n_valid"] == 2
    assert math.isclose(prov["provisional_coefficient"], 0.5)
    assert "W_next = W_base" in prov["merge_formula"]
    by_uid = {r["uid"]: r for r in prov["submissions"]}
    assert set(by_uid) == {10, 20}  # screened-out 30 and rejected 20 excluded
    for uid in (10, 20):
        key = public_submission_key("run-0010", 0, uid, shas[uid])
        assert key == f"sync/run-0010/epochs/epoch_0000/submissions/{uid:04d}_{shas[uid][:12]}.teu"
        assert by_uid[uid]["public_url"] == "https://data.teutonic.ai/" + key
        assert v.r2_pub.public_store.files[key] == files[uid]
        assert by_uid[uid]["coefficient"] == 0.5
        assert by_uid[uid]["scale"] == 1.0
        assert by_uid[uid]["format"] == "lora_safetensors"
    copied = [k for k in v.r2_pub.public_store.files if "/submissions/" in k]
    assert len(copied) == 2

    w = js[WEIGHTS]
    assert w["status"] == "loo_complete"
    assert "authoritative" in w["note"]
    ww = {r["uid"]: r for r in w["submissions"] if r["status"] != "rejected"}
    rej = [r for r in w["submissions"] if r["status"] == "rejected"]
    assert len(rej) == 1 and rej[0]["w"] == 0.0 and rej[0]["public_url"] is None
    assert math.isclose(ww[10]["w"], 0.8, abs_tol=1e-9)
    assert math.isclose(ww[20]["w"], 0.2, abs_tol=1e-9)
    assert ww[30]["w"] == 0.0 and ww[30]["status"] == "screened_out"
    assert ww[30]["public_url"] is None

    for latest in ("sync/run-0010/latest.json", "sync/latest.json"):
        assert js[latest]["provisional_manifest_url"].endswith("epoch_0000_provisional.json")
        assert js[latest]["weights_manifest_url"].endswith("epoch_0000_weights.json")
        assert js[latest]["early_manifests_epoch"] == 0
    # local snapshots cleaned up
    assert not (v.work_dir / "early_publish" / "epoch_0000").exists() or not any(
        (v.work_dir / "early_publish" / "epoch_0000").iterdir()
    )


def test_weights_published_before_candidate_eval(tmp_path: Path, monkeypatch):
    pool = _Pool()
    v, ep, files, shas = _setup(tmp_path, pool, monkeypatch)
    order = []
    orig = v.r2_pub.publish_json

    def spy(key, payload):
        if key == WEIGHTS:
            order.append(("weights", list(pool.events)))
        return orig(key, payload)

    v.r2_pub.publish_json = spy
    v._evaluate_and_close_epoch(ep, 9830001)
    _join(v)
    assert order, "weights manifest never published"
    assert "candidate" not in order[0][1]


def test_weights_marked_hold_when_candidate_nonfinite(tmp_path: Path, monkeypatch):
    pool = _Pool(candidate_nan=True)
    v, ep, files, shas = _setup(tmp_path, pool, monkeypatch)
    v._evaluate_and_close_epoch(ep, 9830001)
    _join(v)
    w = v.r2_pub.public_store.jsons[WEIGHTS]
    assert w["status"] == "hold"
    assert w["hold_reason"] == "nonfinite_candidate_loss"
    assert all(r["w"] == 0.0 for r in w["submissions"])


def test_publish_failure_never_breaks_epoch(tmp_path: Path, monkeypatch):
    pool = _Pool()
    v, ep, files, shas = _setup(tmp_path, pool, monkeypatch)

    orig_up = v.r2_pub.public_store.upload_file

    def boom(path, key, **k):
        if "/submissions/" in key:
            raise RuntimeError("r2 down")
        return orig_up(path, key, **k)

    v.r2_pub.public_store.upload_file = boom
    orig = v.r2_pub.publish_json

    def pub(key, payload):
        if key.endswith(("_provisional.json", "_weights.json")):
            raise RuntimeError("r2 down")
        return orig(key, payload)

    v.r2_pub.publish_json = pub
    nxt = v._evaluate_and_close_epoch(ep, 9830001)
    _join(v)
    assert nxt["epoch"] == 1
    rec = json.loads(v.r2_pub.public_store.files["sync/run-0010/epochs.jsonl"].decode().splitlines()[0])
    assert rec["accepted_submissions"] == 2


def test_provisional_copy_does_not_block_validator(tmp_path: Path):
    release = threading.Event()
    store = _FakePublicStore()
    orig = store.upload_file

    def slow(path, key, **kw):
        release.wait(10)
        orig(path, key, **kw)

    store.upload_file = slow

    class Pub:
        public_store = store

        def publish_json(self, key, payload):
            store.jsons[key] = payload

    class DB:
        def __init__(self):
            self.m = {}

        def get_meta(self, k, default=None):
            return self.m.get(k, default)

        def set_meta(self, k, val):
            self.m[k] = val

    f = tmp_path / "a.teu"
    f.write_bytes(b"abc")
    pub = EarlyManifestPublisher(run_id="run-0010", work_dir=tmp_path, r2_pub=Pub(), db=DB())
    t0 = time.monotonic()
    pub.start_provisional(
        epoch=3, close_block=1, base_checkpoint_prefix="b",
        valid_subs=[{"uid": 1, "hotkey": "h", "sha256_hex": "ab" * 32, "object_key": "k",
                     "block_number": 1, "extrinsic_index": 0, "local_path": str(f)}],
    )
    assert time.monotonic() - t0 < 2.0
    assert PROV.replace("0000", "0003") not in store.jsons
    f.unlink()  # epoch cleanup may delete the original while the copy is pending
    release.set()
    pub.join(10)
    prov = store.jsons["sync/run-0010/epochs/epoch_0003_provisional.json"]
    assert prov["submissions"][0]["public_url"] is not None
