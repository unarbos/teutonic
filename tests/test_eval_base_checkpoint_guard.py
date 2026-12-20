"""Eval workers must report their loaded base checkpoint, and prepare_workers must reject a stale one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from teutonic_m1.eval_server.client import EvalClientPool, EvalPoolError
from teutonic_m1.eval_server.vllm_weight_swap import TeutonicWeightSwapExtension


class _Cfg:
    def __init__(self, model: str) -> None:
        self.model = model


class _Worker(TeutonicWeightSwapExtension):
    def __init__(self, model: Optional[str]) -> None:
        if model is not None:
            self.model_config = _Cfg(model)


def _ckpt(root: Path, name: str, *, merge_sha: Optional[str] = None, ckpt_sha: Optional[str] = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    if ckpt_sha:
        (d / "checkpoint_manifest.json").write_text(json.dumps({"checkpoint_sha256": ckpt_sha}))
    if merge_sha:
        (d / "merge_manifest.json").write_text(json.dumps({"base_sha256_after": merge_sha}))
    return d


def test_status_reports_model_path_and_merge_manifest_sha(tmp_path: Path) -> None:
    e1 = _ckpt(tmp_path, "epoch_0001", merge_sha="a" * 64, ckpt_sha="b" * 64)
    st = _Worker(str(e1)).get_weight_swap_status()
    assert st["model_path"] == str(e1)
    assert st["model_path_resolved"] == str(e1.resolve())
    assert st["base_sha256"] == "a" * 64  # merge_manifest wins over a stale checkpoint_manifest
    assert st["shadow_ready"] is False


def test_status_reports_checkpoint_manifest_sha_for_genesis(tmp_path: Path) -> None:
    e0 = _ckpt(tmp_path, "epoch_0000", ckpt_sha="c" * 64)
    st = _Worker(str(e0)).get_weight_swap_status()
    assert st["base_sha256"] == "c" * 64
    st_none = _Worker(None).get_weight_swap_status()
    assert st_none["model_path"] is None and st_none["base_sha256"] is None


class FakeWorker:
    def __init__(self, url: str, model_path: Optional[str], sha: Optional[str], **kw: Any) -> None:
        self.base_url = url
        self.model_path = model_path
        self.sha = sha
        self.snapshots = 0

    def health(self) -> bool:
        return True

    def collective_rpc(self, method: str, **kw: Any) -> list[Any]:
        assert method == "get_weight_swap_status"
        info: dict[str, Any] = {"shadow_ready": True, "active_coalition_sha256": "base"}
        if self.model_path is not None:
            info["model_path"] = self.model_path
            info["base_sha256"] = self.sha
        return [info]

    def snapshot_base_weights(self) -> list[Any]:
        self.snapshots += 1
        return []

    def reset_to_base(self) -> list[Any]:
        return []

    def close(self) -> None:
        pass


def _pool(models: dict[str, tuple[Optional[str], Optional[str]]]) -> EvalClientPool:
    return EvalClientPool(list(models), client_factory=lambda u: FakeWorker(u, *models[u]))


def test_prepare_workers_accepts_matching_base(tmp_path: Path) -> None:
    e1 = _ckpt(tmp_path, "epoch_0001", merge_sha="a" * 64)
    pool = _pool({"http://w0": (str(e1), "a" * 64), "http://w1": (str(e1) + "/", "a" * 64)})
    st = pool.prepare_workers(expected_base_path=e1, expected_base_sha="a" * 64)
    assert len(st) == 2
    # No expectation -> legacy behaviour unchanged.
    assert len(pool.prepare_workers()) == 2


def test_prepare_workers_rejects_stale_base(tmp_path: Path) -> None:
    e0 = _ckpt(tmp_path, "epoch_0000", ckpt_sha="c" * 64)
    e1 = _ckpt(tmp_path, "epoch_0001", merge_sha="a" * 64)
    pool = _pool({"http://w0": (str(e1), "a" * 64), "http://w1": (str(e0), "c" * 64)})
    with pytest.raises(EvalPoolError, match="has base checkpoint .*epoch_0000 loaded"):
        pool.prepare_workers(expected_base_path=e1, expected_base_sha="a" * 64)


def test_prepare_workers_rejects_sha_mismatch_same_path(tmp_path: Path) -> None:
    e1 = _ckpt(tmp_path, "epoch_0001", merge_sha="a" * 64)
    pool = _pool({"http://w0": (str(e1), "d" * 64)})
    with pytest.raises(EvalPoolError, match="sha256"):
        pool.prepare_workers(expected_base_path=e1, expected_base_sha="a" * 64)


def test_prepare_workers_rejects_worker_not_reporting_model(tmp_path: Path) -> None:
    e1 = _ckpt(tmp_path, "epoch_0001", merge_sha="a" * 64)
    pool = _pool({"http://w0": (None, None)})
    with pytest.raises(EvalPoolError, match="does not report its loaded model_path"):
        pool.prepare_workers(expected_base_path=e1)
    # Without an expectation an old server is still tolerated.
    assert len(pool.prepare_workers()) == 1
