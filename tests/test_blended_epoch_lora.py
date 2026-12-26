"""Tests for thin-QR SVD blended epoch LoRAs, 2-step provisional+correction sync, and 4-epoch privacy embargo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from teutonic_m1 import config
from teutonic_m1.protocol.adapter import parse_adapter_dir, validate_adapter
from teutonic_m1.protocol.blended_lora import blend_loras
from teutonic_m1.protocol.direct_optimal_merge import optimize_merge_weights_direct
from teutonic_m1.protocol.merge import checkpoint_sha256, merge_loras
from teutonic_m1.storage.publication import build_epoch_publication
from teutonic_m1.storage.r2 import (
    CHAIN_INDEX_KEY,
    R2ArtifactStore,
    R2Config,
    published_correction_lora_key,
    published_merge_manifest_key,
    published_prefix,
    published_provisional_lora_key,
    published_submission_key,
    published_submissions_manifest_key,
    release_embargoed_submissions,
    sha256_file,
    submission_object_key,
    sync_checkpoint,
)
from teutonic_m1.storage.state_db import ValidatorStateStore


def _make_base_checkpoint(base_dir: Path, seed: int = 0) -> Path:
    g = torch.Generator().manual_seed(seed)
    base_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn((32, 24), generator=g, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn((16, 24), generator=g, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((24,), dtype=torch.bfloat16),
    }
    save_file(tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "config.json").write_text(json.dumps({"model_type": "test"}), encoding="utf-8")
    return base_dir


def _make_adapter(
    adapter_dir: Path,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    seed: int = 1,
    scale_std: float = 0.05,
    include_delta: bool = True,
) -> Path:
    g = torch.Generator().manual_seed(seed)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": (
            torch.randn((rank, 24), generator=g, dtype=torch.float32) * scale_std
        ).to(torch.bfloat16),
        "model.layers.0.self_attn.q_proj.lora_B.weight": (
            torch.randn((32, rank), generator=g, dtype=torch.float32) * scale_std
        ).to(torch.bfloat16),
        "model.layers.0.self_attn.k_proj.lora_A.weight": (
            torch.randn((rank, 24), generator=g, dtype=torch.float32) * scale_std
        ).to(torch.bfloat16),
        "model.layers.0.self_attn.k_proj.lora_B.weight": (
            torch.randn((16, rank), generator=g, dtype=torch.float32) * scale_std
        ).to(torch.bfloat16),
    }
    if include_delta:
        tensors["delta.model.layers.0.input_layernorm.weight"] = (
            torch.randn((24,), generator=g, dtype=torch.float32) * 0.01
        ).to(torch.bfloat16)
    meta = {
        "r": str(rank),
        "lora_alpha": str(float(alpha)),
        "format_version": "2",
        "adapter_type": config.ADAPTER_TYPE_FULL_LAYER,
    }
    save_file(tensors, str(adapter_dir / config.ADAPTER_WEIGHTS_FILE), metadata=meta)
    return adapter_dir


def _dense_delta(adapter_dir: Path, weight: float = 1.0) -> dict[str, torch.Tensor]:
    parsed = parse_adapter_dir(adapter_dir, device="cpu")
    out: dict[str, torch.Tensor] = {}
    for k, (a, b, tr) in parsed.lora_pairs.items():
        d = torch.matmul(b.float(), a.float())
        if tr:
            d = d.T
        out[k] = d * (float(weight) * parsed.scale)
    for k, d in parsed.additive_deltas.items():
        out[k] = d.float() * float(weight)
    return out


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.uploads: list[str] = []

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[Key] = Body if isinstance(Body, bytes) else bytes(Body)
        self.uploads.append(Key)
        return {}

    def upload_file(self, Filename: str, Bucket: str, Key: str, **kwargs: Any) -> None:
        self.objects[Key] = Path(Filename).read_bytes()
        self.uploads.append(Key)

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        from botocore.exceptions import ClientError

        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        from botocore.exceptions import ClientError

        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "Not Found"}}, "GetObject")

        class _Body:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

        return {"Body": _Body(self.objects[Key])}


class _FakeSubmissionsStore:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def put(self, key: str, path: Path) -> None:
        self.files[key] = path.read_bytes()

    def download_submission(
        self,
        object_key: str,
        dest_path: Path,
        *,
        expected_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        if object_key not in self.files:
            raise FileNotFoundError(object_key)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(self.files[object_key])
        got = sha256_file(dest_path)
        if expected_sha256 and got != expected_sha256:
            raise ValueError(f"sha mismatch: {got} != {expected_sha256}")
        return {"sha256": got, "size_bytes": len(self.files[object_key])}


def test_blend_loras_exact_reconstruction_and_1d_deltas(tmp_path: Path) -> None:
    a1 = _make_adapter(tmp_path / "a1", rank=4, alpha=8.0, seed=11)
    a2 = _make_adapter(tmp_path / "a2", rank=4, alpha=4.0, seed=22)

    res = blend_loras([(a1, 0.7), (a2, 0.3)], tmp_path / "blended", target_rank=16, device="cpu")
    assert not res.empty
    assert res.path is not None and res.path.is_file()
    assert res.rank == 8
    assert res.num_lora_pairs == 2
    assert res.num_deltas == 1

    # Check safetensors metadata has scale == 1.0 (lora_alpha == r)
    with safe_open(str(res.path), framework="pt", device="cpu") as f:
        meta = f.metadata()
    assert int(meta["r"]) == 8
    assert float(meta["lora_alpha"]) == 8.0

    # Passes strict validate_adapter!
    vres = validate_adapter(res.dir)
    assert vres.valid, vres.errors

    # Reconstructs exact weighted sum within bf16 rounding
    d1 = _dense_delta(a1, 0.7)
    d2 = _dense_delta(a2, 0.3)
    db = _dense_delta(res.dir, 1.0)
    for k in d1:
        expected = d1[k] + d2[k]
        err = (db[k] - expected).abs().max().item()
        assert err < 2e-3, f"{k} max abs error {err}"


def test_blend_loras_truncation_and_basis_rotation(tmp_path: Path) -> None:
    a1 = _make_adapter(tmp_path / "a1", rank=6, alpha=6.0, seed=101)
    a2 = _make_adapter(tmp_path / "a2", rank=6, alpha=6.0, seed=202)

    res = blend_loras([(a1, 0.5), (a2, 0.5)], tmp_path / "trunc", target_rank=4, device="cpu")
    assert not res.empty
    assert res.rank == 4

    # Matches dense best rank-4 SVD approximation
    d_sum = _dense_delta(a1, 0.5)["model.layers.0.self_attn.q_proj.weight"] + _dense_delta(a2, 0.5)[
        "model.layers.0.self_attn.q_proj.weight"
    ]
    U, S, Vh = torch.linalg.svd(d_sum, full_matrices=False)
    best_r4 = (U[:, :4] * S[:4].unsqueeze(0)) @ Vh[:4, :]
    got = _dense_delta(res.dir, 1.0)["model.layers.0.self_attn.q_proj.weight"]
    assert (got - best_r4).abs().max().item() < 2e-3


def test_blend_loras_negative_subtraction_and_zero_residual(tmp_path: Path) -> None:
    a1 = _make_adapter(tmp_path / "a1", rank=4, alpha=8.0, seed=31)
    a2 = _make_adapter(tmp_path / "a2", rank=4, alpha=8.0, seed=32)

    prov = blend_loras([(a1, 0.5), (a2, 0.5)], tmp_path / "prov", target_rank=32, device="cpu")
    assert not prov.empty and prov.dir is not None

    # Optimal weights differ -> correction = Delta_opt - Delta_prov
    corr = blend_loras(
        [(a1, 0.8), (a2, 0.2), (prov.dir, -1.0)],
        tmp_path / "corr",
        target_rank=32,
        device="cpu",
    )
    assert not corr.empty and corr.dir is not None

    # Delta_prov + Delta_corr == Delta_opt
    d_opt = {k: _dense_delta(a1, 0.8)[k] + _dense_delta(a2, 0.2)[k] for k in _dense_delta(a1, 1.0)}
    d_prov = _dense_delta(prov.dir, 1.0)
    d_corr = _dense_delta(corr.dir, 1.0)
    for k in d_opt:
        err = ((d_prov[k] + d_corr[k]) - d_opt[k]).abs().max().item()
        assert err < 2e-3, f"prov+corr vs opt error on {k}: {err}"

    # When Delta_opt == Delta_prov (subtracting prov from itself), residual is empty!
    zero_corr = blend_loras(
        [(prov.dir, 1.0), (prov.dir, -1.0)],
        tmp_path / "zero_corr",
        target_rank=32,
        device="cpu",
    )
    assert zero_corr.empty
    assert zero_corr.path is None


def test_two_step_blended_sync_and_historical_backward_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sync_checkpoint replays historical winning_deltas (epoch 0) AND new blended_loras (epoch 1),
    reproducing exact merged_checkpoint_sha256 bit-for-bit, plus --include-provisional on epoch 2."""
    fake_s3 = _FakeS3()
    store = R2ArtifactStore(
        R2Config(
            endpoint_url="https://acct.r2.cloudflarestorage.com",
            access_key_id="ak",
            secret_access_key="sk",
            bucket="bucket",
            public_base_url="https://r2.example",
        ),
        s3_client=fake_s3,
    )

    ep0_dir = _make_base_checkpoint(tmp_path / "ep0", seed=7)
    ep0_sha = checkpoint_sha256(ep0_dir)

    # Historical epoch 0 -> 1 using raw winning_deltas (legacy format)
    a0 = _make_adapter(tmp_path / "a0", rank=4, alpha=4.0, seed=70)
    ep1_dir = tmp_path / "ep1"
    m0 = merge_loras(ep0_dir, [(str(a0), 1.0)], ep1_dir, epoch=0, device="cpu")
    store.publish_lora_chain_epoch(
        epoch=0,
        next_epoch=1,
        parent_epoch=0,
        parent_checkpoint_sha256=ep0_sha,
        merged_checkpoint_sha256=m0.base_sha256_after,
        winning_deltas=[
            {"uid": 1, "hotkey": "hk1", "local_path": str(a0 / config.ADAPTER_WEIGHTS_FILE), "weight": 1.0}
        ],
        upload_winning_deltas=True,
    )

    # New blended epoch 1 -> 2 using provisional_lora + correction_lora (embargoed: no raw deltas uploaded!)
    a1 = _make_adapter(tmp_path / "a1", rank=4, alpha=4.0, seed=71)
    a2 = _make_adapter(tmp_path / "a2", rank=4, alpha=4.0, seed=72)
    prov = blend_loras([(a1, 0.5), (a2, 0.5)], tmp_path / "b1_prov", target_rank=16, device="cpu")
    corr = blend_loras([(a1, 0.9), (a2, 0.1), (prov.dir, -1.0)], tmp_path / "b1_corr", target_rank=16, device="cpu")
    assert prov.dir and prov.path and corr.dir and corr.path

    ep2_dir = tmp_path / "ep2"
    m1 = merge_loras(ep1_dir, [(str(prov.dir), 1.0), (str(corr.dir), 1.0)], ep2_dir, epoch=1, device="cpu")

    uploads_before = set(fake_s3.uploads)
    store.publish_lora_chain_epoch(
        epoch=1,
        next_epoch=2,
        parent_epoch=1,
        parent_checkpoint_sha256=m0.base_sha256_after,
        merged_checkpoint_sha256=m1.base_sha256_after,
        winning_deltas=[
            {"uid": 10, "hotkey": "hk10", "local_path": str(a1 / config.ADAPTER_WEIGHTS_FILE), "weight": 0.9},
            {"uid": 11, "hotkey": "hk11", "local_path": str(a2 / config.ADAPTER_WEIGHTS_FILE), "weight": 0.1},
        ],
        blended_loras=[
            {
                "role": "provisional",
                "object_key": published_provisional_lora_key(1),
                "local_path": str(prov.path),
                "sha256": prov.sha256,
                "bytes": prov.size_bytes,
                "rank": prov.rank,
                "weight": 1.0,
            },
            {
                "role": "correction",
                "object_key": published_correction_lora_key(1),
                "local_path": str(corr.path),
                "sha256": corr.sha256,
                "bytes": corr.size_bytes,
                "rank": corr.rank,
                "weight": 1.0,
            },
        ],
        upload_winning_deltas=False,
    )
    new_uploads = set(fake_s3.uploads) - uploads_before
    # Individual raw deltas for epoch 1 MUST NOT be uploaded while embargoed
    assert not any("epoch_0001/uid_" in k or "epoch_0001/submissions/" in k for k in new_uploads)
    assert published_provisional_lora_key(1) in fake_s3.objects
    assert published_correction_lora_key(1) in fake_s3.objects

    # Also publish a live provisional LoRA for epoch 2 on latest.json
    store.publish_latest_pointer(current_epoch=2, checkpoint_sha256=m1.base_sha256_after)
    prov2 = blend_loras([(a1, 0.6)], tmp_path / "b2_prov", target_rank=16, device="cpu")
    assert prov2.dir and prov2.path
    store.publish_provisional_lora(
        epoch=2,
        local_path=prov2.path,
        sha256=prov2.sha256,
        size_bytes=prov2.size_bytes,
        rank=prov2.rank,
        provisional_loss=2.15,
    )
    latest = json.loads(fake_s3.objects["latest.json"].decode("utf-8"))
    # Finalized pointer must NOT be overwritten by provisional publish
    assert latest["current_epoch"] == 2
    assert latest["checkpoint_sha256"] == m1.base_sha256_after
    assert latest["provisional_epoch"] == 2
    assert latest["provisional_lora_sha256"] == prov2.sha256

    # Monkeypatch HTTP fetches in r2.py to serve directly from fake_s3
    import teutonic_m1.storage.r2 as r2_mod

    monkeypatch.setattr(
        r2_mod,
        "fetch_chain_index",
        lambda base_url, timeout=30: json.loads(fake_s3.objects[CHAIN_INDEX_KEY].decode("utf-8")),
    )
    monkeypatch.setattr(
        r2_mod,
        "fetch_merge_manifest",
        lambda base_url, ep, timeout=60: json.loads(
            fake_s3.objects[published_merge_manifest_key(ep)].decode("utf-8")
        ),
    )
    monkeypatch.setattr(
        r2_mod,
        "fetch_latest_manifest",
        lambda base_url, timeout=30: json.loads(fake_s3.objects["latest.json"].decode("utf-8")),
    )

    def _fake_dl(url: str, dest: Path, expected_sha256: Optional[str] = None, timeout: int = 120) -> Path:
        key = url.split("https://r2.example/", 1)[1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fake_s3.objects[key])
        if expected_sha256:
            assert sha256_file(dest) == expected_sha256
        return dest

    monkeypatch.setattr(r2_mod, "download_file_with_resume", _fake_dl)

    # 1) Miner syncs from ep0 -> ep2 (replaying legacy ep0 AND blended ep1)
    synced_dir = tmp_path / "miner_ep2"
    sync_res = sync_checkpoint(
        "https://r2.example",
        synced_dir,
        target_epoch=2,
        local_checkpoint_dir=ep0_dir,
        merge_device="cpu",
    )
    assert sync_res["replayed_epochs"] == [0, 1]
    assert sync_res["checkpoint_sha256"] == m1.base_sha256_after
    assert checkpoint_sha256(synced_dir) == m1.base_sha256_after

    # 2) Miner optionally applies live provisional LoRA for epoch 2 via include_provisional=True
    synced_prov_dir = tmp_path / "miner_ep2_prov"
    sync_prov_res = sync_checkpoint(
        "https://r2.example",
        synced_prov_dir,
        target_epoch=2,
        local_checkpoint_dir=synced_dir,
        merge_device="cpu",
        include_provisional=True,
    )
    expected_prov_dir = tmp_path / "expected_ep2_prov"
    m_prov = merge_loras(ep2_dir, [(str(prov2.dir), 1.0)], expected_prov_dir, epoch=2, device="cpu")
    assert sync_prov_res["provisional_applied"] is True
    assert sync_prov_res["checkpoint_sha256"] == m_prov.base_sha256_after
    assert checkpoint_sha256(synced_prov_dir) == m_prov.base_sha256_after


def test_four_epoch_privacy_embargo_and_delayed_release(tmp_path: Path) -> None:
    assert config.DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS == 4
    fake_s3 = _FakeS3()
    store = R2ArtifactStore(
        R2Config(
            endpoint_url="https://acct.r2.cloudflarestorage.com",
            access_key_id="ak",
            secret_access_key="sk",
            bucket="bucket",
            public_base_url="https://r2.example",
        ),
        s3_client=fake_s3,
    )
    priv_store = _FakeSubmissionsStore()
    db = ValidatorStateStore(tmp_path / "state.db")

    ep = 60
    a1 = _make_adapter(tmp_path / "sub_u1", rank=4, alpha=4.0, seed=91)
    a1_file = a1 / config.ADAPTER_WEIGHTS_FILE
    a1_sha = sha256_file(a1_file)
    priv_key = submission_object_key(ep, 1, "hk1")
    priv_store.put(priv_key, a1_file)

    db.ensure_epoch(ep)
    db.update_epoch(ep, status="published")
    db.upsert_submission(
        ep,
        1,
        hotkey="hk1",
        object_key=priv_key,
        committed_sha256=a1_sha,
        actual_sha256=a1_sha,
        verification_status="verified",
        size_bytes=a1_file.stat().st_size,
    )

    # Publish with 4-epoch embargo -> NO raw safetensors uploaded to public R2!
    sub_pub = store.publish_epoch_submissions(
        epoch=ep,
        submissions=[
            {
                "uid": 1,
                "hotkey": "hk1",
                "local_path": str(a1_file),
                "sha256": a1_sha,
                "commit_block": 100,
            }
        ],
        embargo_epochs=4,
    )
    assert published_submission_key(ep, 1) not in fake_s3.objects
    manifest = sub_pub["manifest"]
    assert manifest["submissions_public"] is False
    assert manifest["submissions_embargo_epochs"] == 4
    assert manifest["submissions_public_after_epoch"] == 64
    assert manifest["submissions"][0]["public_url"] is None
    assert manifest["submissions"][0]["sha256"] == a1_sha

    # eval_results.json also keeps lora_url=None while embargoed
    pub_docs = build_epoch_publication(db, store, ep)
    eval_res = pub_docs["eval_results"]
    assert eval_res["submissions_public"] is False
    assert eval_res["submissions_public_after_epoch"] == 64
    assert eval_res["miners"][0]["lora_url"] is None
    store.upload_json(f"{published_prefix(ep)}/eval_results.json", eval_res)

    # Remove local file to prove delayed release fetches from private submissions bucket!
    a1_file.unlink()

    # At epoch 63 (before ep + 4), release sweep must NOT release epoch 60
    r63 = release_embargoed_submissions(
        current_epoch=63,
        embargo_epochs=4,
        public_store=store,
        submissions_store=priv_store,
        state_db=db,
        candidate_epochs=[60],
    )
    assert r63["released_epochs"] == []
    assert published_submission_key(ep, 1) not in fake_s3.objects

    # At epoch 64 (ep + 4), release sweep automatically releases epoch 60 to public R2!
    r64 = release_embargoed_submissions(
        current_epoch=64,
        embargo_epochs=4,
        public_store=store,
        submissions_store=priv_store,
        state_db=db,
        candidate_epochs=[60],
    )
    assert r64["released_epochs"] == [60]
    assert r64["errors"] == {}
    assert published_submission_key(ep, 1) in fake_s3.objects

    updated_manifest = json.loads(fake_s3.objects[published_submissions_manifest_key(ep)].decode("utf-8"))
    assert updated_manifest["submissions_public"] is True
    assert updated_manifest["submissions_released_at_epoch"] == 64
    assert updated_manifest["submissions"][0]["public_url"] == store.public_url(published_submission_key(ep, 1))

    updated_eval = json.loads(fake_s3.objects[f"{published_prefix(ep)}/eval_results.json"].decode("utf-8"))
    assert updated_eval["submissions_public"] is True
    assert updated_eval["submissions_released_at_epoch"] == 64
    assert updated_eval["miners"][0]["lora_url"] == store.public_url(published_submission_key(ep, 1))


def test_on_provisional_ready_fires_after_warm_start_and_isolates_errors() -> None:
    class _Ref:
        def __init__(self, uid: int) -> None:
            self.uid = uid
            self.path = f"/fake/u{uid}"

    class _Res:
        def __init__(self, loss: float) -> None:
            self.mean_nll = loss
            self.per_seq_nll = [loss, loss]

    class _Pool:
        def __len__(self) -> int:
            return 4

        def loss_coalition(self, seqs: Any, weighted: list[tuple[Any, float]]) -> _Res:
            w = {p: float(v) for p, v in weighted}
            w1 = w.get("/fake/u1", 0.0)
            w2 = w.get("/fake/u2", 0.0)
            # Quadratic with minimum at (0.8, 0.2)
            loss = 2.5 - 0.3 + 0.5 * ((w1 - 0.8) ** 2 + (w2 - 0.2) ** 2)
            return _Res(loss)

    events: list[tuple[dict[int, float], float]] = []

    def _cb(weights: dict[int, float], loss: float) -> None:
        events.append((dict(weights), float(loss)))

    opt = optimize_merge_weights_direct(
        pool=_Pool(),
        valid_refs=[_Ref(1), _Ref(2)],
        eval_seqs=[[1, 2], [3, 4]],
        base_per_seq=[2.5, 2.5],
        standalone={"miners": {"1": {"solo_delta": 0.1}, "2": {"solo_delta": 0.05}}},
        on_provisional_ready=_cb,
    )
    assert len(events) == 1
    prov_w, prov_loss = events[0]
    assert prov_loss < 2.5
    assert any(v > 0.0 for v in prov_w.values())
    # Coordinate descent improved further or matched warm-start
    assert opt.optimal_loss <= prov_loss + 1e-9

    # Callback exceptions must never crash optimization
    def _bad_cb(_w: dict[int, float], _l: float) -> None:
        raise RuntimeError("transient R2 error")

    opt2 = optimize_merge_weights_direct(
        pool=_Pool(),
        valid_refs=[_Ref(1), _Ref(2)],
        eval_seqs=[[1, 2], [3, 4]],
        base_per_seq=[2.5, 2.5],
        standalone={"miners": {"1": {"solo_delta": 0.1}, "2": {"solo_delta": 0.05}}},
        on_provisional_ready=_bad_cb,
    )
    assert opt2.optimal_loss <= 2.5
