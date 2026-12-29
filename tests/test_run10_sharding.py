"""CPU tests for Run 10 scheduling, using the production pool and simulated worker queues."""
from collections import Counter
from queue import Queue

import pytest

from teutonic_m1.sync.gpu_worker import SyncGpuPool


def make_pool(workers, respond):
    pool = SyncGpuPool.__new__(SyncGpuPool)
    pool.num_gpus = workers
    pool._req_counter = 0
    pool._res_qs = [Queue() for _ in range(workers)]

    class Worker:
        def __init__(self, gid):
            self.gid = gid

        def put(self, cmd):
            reply = {"req_id": cmd["req_id"], "gpu_id": self.gid, "ok": True}
            reply.update(respond(self.gid, cmd))
            pool._res_qs[self.gid].put(reply)

    pool._cmd_qs = [Worker(gid) for gid in range(workers)]
    return pool


@pytest.mark.parametrize("workers,jobs,n", [
    (1, 3, 8), (8, 1, 1024), (8, 8, 1024), (8, 10, 1024), (8, 11, 1024),
    (8, 15, 11), (3, 13, 19), (8, 2, 3), (4, 5, 17),
])
def test_loo_roundtrip(workers, jobs, n):
    seen = Counter()
    chunks = []
    subsets = [[(str(i), .25), ("z", .75)] for i in range(jobs)]

    def reply(gid, cmd):
        assert cmd["op"] == "eval_merged_trial"
        idx = int(cmd["weighted_paths"][0][0])
        assert cmd["weighted_paths"] == subsets[idx] and cmd["alpha"] == 1
        values = [idx * n + row[0] for row in cmd["seqs"]]
        seen.update(values)
        chunks.append(len(values))
        return {"per_seq": values}

    pool = make_pool(workers, reply)
    pool._res_qs[0].put({"req_id": -1, "ok": True, "per_seq": [-1.]})
    got = pool.eval_loo_parallel(subsets, 1., [[i] for i in range(n)])
    assert got == [list(range(i * n, (i + 1) * n)) for i in range(jobs)]
    assert seen == Counter(range(n * jobs))
    if workers == 8 and jobs == 10 and n == 1024:
        assert sorted(chunks) == [256] * 8 + [1024] * 8


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_candidate_shards_keep_pairing_and_weight_by_tokens(workers):
    sizes = []
    def reply(gid, cmd):
        assert cmd["op"] == "eval_candidate_shard"
        assert cmd["weighted_paths"] == [("m2", .4), ("m1", .6)]
        sizes.append((len(cmd["seqs_a"]), len(cmd["seqs_b"])))
        out = {}
        for key in ("a", "b"):
            seqs = cmd["seqs_" + key]
            tokens = sum(len(seq) - 1 for seq in seqs)
            out["tokens_" + key] = tokens
            out["per_seq_" + key] = [seq[0] for seq in seqs]
            out["seq_sums_" + key] = [seq[0] * (len(seq) - 1) for seq in seqs]
            out["loss_" + key] = sum(seq[0] * (len(seq) - 1) for seq in seqs) / max(1, tokens)
        return out

    a = [[i] * (2 + i % 7) for i in range(1024)]
    b = [[i+100] * (2 + i % 3) for i in range(64)]
    pool = make_pool(workers, reply)
    res = pool.eval_candidate_parallel([("m2", .4), ("unused", 0.), ("m1", .6)], a, b)
    for key, seqs in [("a", a), ("b", b)]:
        assert res["per_seq_" + key] == [seq[0] for seq in seqs]
        tokens = sum(len(seq) - 1 for seq in seqs)
        assert res["tokens_" + key] == tokens
        assert res["loss_" + key] == pytest.approx(
            sum(seq[0] * (len(seq)-1) for seq in seqs) / tokens
        )
    if workers == 8:
        assert sizes == [(128, 8)] * 8


def test_incomplete_shards_never_become_scores():
    pool = make_pool(2, lambda gid, cmd: {"per_seq": []})
    with pytest.raises(RuntimeError, match="incomplete LOO"):
        pool.eval_loo_parallel([[("p", 1.)]], 1., [[1, 2]] * 4)
    with pytest.raises(RuntimeError, match="incomplete sequence"):
        pool.eval_candidate_parallel([("p", 1.)], [[1, 2]] * 4, [[2, 3]])
    assert all(q.empty() for q in pool._res_qs)


def test_candidate_worker_matches_serial_trial(tmp_path, monkeypatch):
    """Execute both worker commands on a real CPU LoRA, with a tiny readout."""
    import torch
    from teutonic_m1.sync import gpu_worker
    from test_run10 import _TINY_2D_NAME, _TINY_2D_SHAPE, _write_lora_safetensors

    weights = torch.zeros(_TINY_2D_SHAPE, dtype=torch.float32)
    adapter = _write_lora_safetensors(
        tmp_path / "adapter.safetensors",
        a_mat=torch.ones(1, weights.shape[1]), b_mat=torch.ones(weights.shape[0], 1),
    )

    class Readout:
        def __init__(self, *args, **kwargs):
            self._param_map = {_TINY_2D_NAME: torch.empty_like(weights, dtype=torch.bfloat16)}

        def sync_from_fp32(self, state):
            self._param_map[_TINY_2D_NAME].copy_(state[_TINY_2D_NAME])

        def evaluate_sequences(self, seqs):
            vals = [float(self._param_map[_TINY_2D_NAME][0, 0]) + seq[0] for seq in seqs]
            return sum(vals) / len(vals), vals, len(vals)

    monkeypatch.setattr(torch.cuda, "set_device", lambda gid: None)
    monkeypatch.setattr(gpu_worker, "load_safetensors_as_fp32",
                        lambda *args, **kwargs: {_TINY_2D_NAME: weights})
    monkeypatch.setattr(gpu_worker, "PyTorchLoopedQwenEvaluator", Readout)
    q, out = Queue(), Queue()
    paths = [(str(adapter), .5)]
    a, b = [[1, 2], [2, 3]], [[3, 4]]
    q.put(dict(op="eval_merged_trial", req_id=1, weighted_paths=paths, alpha=1., seqs=b))
    q.put(dict(op="eval_loaded", req_id=2, seqs=a))
    q.put(dict(op="eval_candidate_shard", req_id=3, weighted_paths=paths, seqs_a=a, seqs_b=b))
    q.put(None)
    gpu_worker._worker_main(0, "tiny", str(tmp_path), q, out)
    ready, old_b, old_a, new, done = [out.get_nowait() for _ in range(5)]
    assert all(r["ok"] for r in [ready, old_b, old_a, new, done])
    assert new["per_seq_a"] == old_a["per_seq"] == [1.5, 2.5]
    assert new["per_seq_b"] == old_b["per_seq"] == [3.5]
    assert weights.count_nonzero().item() == 0
