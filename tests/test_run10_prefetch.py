"""Opportunistic CPU cache fills must never affect the set of scoring jobs."""
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, call

import pytest
import torch

from teutonic_m1.sync import gpu_worker
from teutonic_m1.sync.validator import SyncResidualValidator


@pytest.mark.parametrize("enabled,block,status,expected", [
    ("0", 108, "open", False),
    ("1", 108, "evaluating", False),
    ("1", 118, "open", False),
    ("1", 117, "open", True),
    ("1", 121, "open", False),
])
def test_warm_only_valid_latest_before_close(monkeypatch, enabled, block, status, expected):
    monkeypatch.setenv("TEUTONIC_RUN10_PREFETCH", enabled)
    v = SyncResidualValidator.__new__(SyncResidualValidator)
    v.run_id = "run-0010"
    v.db = Mock()
    v.db.get_meta.return_value = "120"
    v.db.list_submissions.return_value = [{"hotkey": k} for k in ("x", "y", "x", "x")]
    v._download_and_validate_one = Mock(side_effect=[Path("old"), None, Path("latest"), None])
    v.gpu_pool = Mock()
    v._scan_and_stage_commits(
        dict(epoch=5, open_block=100, close_block=120, status=status), block
    )
    assert v._download_and_validate_one.call_count == 4
    if expected:
        assert v.gpu_pool.prefetch_lora.call_count == 1
        assert v.gpu_pool.prefetch_lora.call_args.args[:2] == (5, Path("latest"))
    else:
        v.gpu_pool.prefetch_lora.assert_not_called()


def test_expiry_errors_and_queue_isolation(monkeypatch, caplog):
    pool = gpu_worker.SyncGpuPool.__new__(gpu_worker.SyncGpuPool)
    q, out = Queue(), Queue()
    pool._cmd_qs = [q]
    pool.prefetch_lora(5, Path("expired"), 0)
    pool.prefetch_lora(5, Path("bad"), float("inf"))
    pool.prefetch_lora(5, Path("valid"), float("inf"))
    q.put(dict(op="eval_base_shard", req_id=11, seqs_a=[], seqs_b=[]))
    q.put(None)
    cfg = object()
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    threads = Mock()
    monkeypatch.setattr(torch, "set_num_threads", threads)
    monkeypatch.setattr(gpu_worker, "get_config", lambda _: cfg)
    monkeypatch.setattr(gpu_worker, "load_safetensors_as_fp32", Mock(return_value={}))
    evaluator = Mock()
    monkeypatch.setattr(gpu_worker, "PyTorchLoopedQwenEvaluator", Mock(return_value=evaluator))
    load = Mock(side_effect=[OSError("missing"), {}])
    monkeypatch.setattr(gpu_worker, "_cached_lora_plan", load)
    gpu_worker._worker_main(0, "tiny", "base", q, out)
    threads.assert_called_once()
    assert threads.call_args.args[0] >= 1
    assert load.call_args_list == [call("bad", cfg), call("valid", cfg)]
    assert evaluator.sync_from_fp32.call_count == 2  # Startup and normal baseline only.
    assert sum("LoRA prefetch cached" in r.message for r in caplog.records) == 1
    assert [out.get_nowait()["op"] for _ in range(3)] == ["ready", "eval_base_shard", "shutdown"]
    assert out.empty()
