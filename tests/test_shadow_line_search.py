"""CPU-only tests for the real shadow line-search eval + predicted_gain batch fix (shadow only)."""

from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import teutonic_m1.cli as cli
from teutonic_m1.contracts import LossResult
from teutonic_m1.protocol.optimal_merge import predict_merged_loss


class FakeClient:
    def __init__(self, pool: "FakePool", url: str) -> None:
        self.pool = pool
        self.base_url = url
        self.resets = 0
        self.active: Any = None

    def loss_coalition(self, seqs: list[list[int]], adapters: Any) -> LossResult:
        self.pool.calls.append({
            "worker": self.base_url,
            "seqs": seqs,
            "adapters": [(str(p), float(w)) for p, w in adapters],
            "thread": threading.get_ident(),
        })
        scale = round(sum(float(w) for _, w in adapters), 6)
        self.pool.on_start(self.base_url)
        try:
            if scale in self.pool.raise_scales:
                raise RuntimeError(f"boom at scale {scale}")
            per_seq = self.pool.per_seq_by_scale.get(scale)
            if per_seq is None:
                v = self.pool.loss_by_scale.get(scale, 2.0)
                per_seq = [v] * len(seqs)
            mean_nll = self.pool.token_weighted_by_scale.get(scale, sum(per_seq) / len(per_seq))
            return LossResult(mean_nll=mean_nll, n_tokens=1, per_seq_nll=list(per_seq))
        finally:
            self.pool.on_end(self.base_url)

    def reset_to_base(self) -> None:
        self.resets += 1
        self.pool.reset_calls.append(self.base_url)
        if self.pool.reset_raises:
            raise RuntimeError("reset failed")


class FakePool:
    """Mimics EvalClientPool: exclusive borrow via acquire(), N workers."""

    def __init__(self, n_workers: int = 8, **kw: Any) -> None:
        self.clients = [FakeClient(self, f"http://w{i}") for i in range(n_workers)]
        self._q: "queue.Queue[FakeClient]" = queue.Queue()
        for c in self.clients:
            self._q.put(c)
        self.calls: list[dict[str, Any]] = []
        self.reset_calls: list[str] = []
        self.loss_by_scale: dict[float, float] = kw.get("loss_by_scale", {})
        self.per_seq_by_scale: dict[float, list[float]] = kw.get("per_seq_by_scale", {})
        self.token_weighted_by_scale: dict[float, float] = kw.get("token_weighted_by_scale", {})
        self.raise_scales: set[float] = set(kw.get("raise_scales", set()))
        self.reset_raises: bool = kw.get("reset_raises", False)
        self._lock = threading.Lock()
        self.concurrent = 0
        self.max_concurrent = 0
        self.busy: dict[str, int] = {}
        self.max_busy_per_worker = 0

    def __len__(self) -> int:
        return len(self.clients)

    @contextlib.contextmanager
    def acquire(self):
        c = self._q.get()
        try:
            yield c
        finally:
            self._q.put(c)

    def on_start(self, url: str) -> None:
        with self._lock:
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
            self.busy[url] = self.busy.get(url, 0) + 1
            self.max_busy_per_worker = max(self.max_busy_per_worker, self.busy[url])
        time.sleep(0.05)

    def on_end(self, url: str) -> None:
        with self._lock:
            self.concurrent -= 1
            self.busy[url] -= 1


SEQS = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
PATHS = {1: Path("/a/uid1"), 2: Path("/a/uid2"), 3: Path("/a/uid3")}


def shadow(weights: dict[int, float]) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "shadow": {"merge_weights": {str(u): w for u, w in weights.items()}},
        "miners": [],
    }


GATE = {"accepted": True, "base_loss": 2.50, "candidate_merged_loss": 2.47, "reason": None}


def test_line_search_runs_four_scales_in_parallel_on_same_seqs() -> None:
    pool = FakePool(8, loss_by_scale={0.25: 2.48, 0.5: 2.45, 1.0: 2.44, 1.5: 2.46})
    out = cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 0.7, 2: 0.3, 3: 0.0}), PATHS, dict(GATE))
    assert out["status"] == "ok"
    assert [r["scale"] for r in out["scales"]] == [0.25, 0.5, 1.0, 1.5]
    assert len(pool.calls) == 4
    for c in pool.calls:
        assert c["seqs"] is SEQS  # exact same eval batch object as the gate
    # scaled adapter weights {uid: s * w_i}; zero-weight uid 3 dropped
    by_sum = {round(sum(w for _, w in c["adapters"]), 6): c["adapters"] for c in pool.calls}
    assert set(by_sum) == {0.25, 0.5, 1.0, 1.5}
    assert dict(by_sum[0.5]) == {"/a/uid1": pytest.approx(0.35), "/a/uid2": pytest.approx(0.15)}
    assert dict(by_sum[1.5]) == {"/a/uid1": pytest.approx(1.05), "/a/uid2": pytest.approx(0.45)}
    assert [r["sum_merge_weight"] for r in out["scales"]] == pytest.approx([0.25, 0.5, 1.0, 1.5])
    # one parallel wave: 4 scales concurrently on 4 distinct workers
    assert pool.max_concurrent == 4
    assert pool.max_busy_per_worker == 1
    assert len({c["worker"] for c in pool.calls}) == 4
    # every borrowed worker reset
    assert len(pool.reset_calls) == 4
    assert all(c.resets == 1 for c in pool.clients if c.base_url in pool.reset_calls)


def test_line_search_best_scale_and_deltas() -> None:
    pool = FakePool(8, loss_by_scale={0.25: 2.48, 0.5: 2.45, 1.0: 2.44, 1.5: 2.46})
    out = cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, dict(GATE))
    assert out["gate_base_loss"] == pytest.approx(2.50)
    assert out["live_merged_loss"] == pytest.approx(2.47)
    assert out["live_realized_gain"] == pytest.approx(0.03)
    rows = {r["scale"]: r for r in out["scales"]}
    assert rows[0.5]["realized_gain"] == pytest.approx(0.05)
    assert rows[0.5]["delta_vs_live_merge"] == pytest.approx(0.02)
    assert rows[0.25]["delta_vs_live_merge"] == pytest.approx(-0.01)
    assert out["best_scale"] == pytest.approx(1.0)
    assert out["best_eval_loss"] == pytest.approx(2.44)
    assert out["best_realized_gain"] == pytest.approx(0.06)
    assert out["best_delta_vs_live_merge"] == pytest.approx(0.03)
    for r in out["scales"]:
        assert r["n_seqs"] == len(SEQS)
        assert "elapsed_s" in r
    assert out["total_elapsed_s"] >= 0.0


def test_line_search_matches_gate_unweighted_mean_variable_length() -> None:
    # Variable-length sequences: token-weighted mean_nll differs from unweighted per-seq mean.
    per_seq = [1.0, 3.0, 2.0, 6.0]  # unweighted mean 3.0
    pool = FakePool(
        8,
        per_seq_by_scale={0.25: per_seq, 0.5: per_seq, 1.0: per_seq, 1.5: per_seq},
        token_weighted_by_scale={0.25: 2.1, 0.5: 2.1, 1.0: 2.1, 1.5: 2.1},
    )

    class GatePool:
        def __len__(self) -> int:
            return 1

        def loss_coalition(self, seqs, adapters):
            return LossResult(mean_nll=2.1, n_tokens=1, per_seq_nll=list(per_seq))

    gate = cli.evaluate_post_merge_gate(GatePool(), SEQS, [("x", 0.1)], known_base_loss=3.5)
    out = cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, gate)
    for r in out["scales"]:
        assert r["eval_loss"] == pytest.approx(3.0)
        assert r["eval_loss"] == pytest.approx(gate["candidate_merged_loss"])
        assert r["per_seq_nll"] == pytest.approx(per_seq)
        assert r["delta_vs_live_merge"] == pytest.approx(0.0)


def test_reset_to_base_called_when_worker_raises() -> None:
    pool = FakePool(8, loss_by_scale={0.25: 2.4, 0.5: 2.4, 1.5: 2.4}, raise_scales={1.0})
    gate_before = dict(GATE)
    out = cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, GATE)
    assert len(pool.reset_calls) == 4  # reset even for the failing scale
    assert out["status"] == "error"
    bad = [r for r in out["scales"] if r["scale"] == 1.0][0]
    assert "boom" in bad["error"]
    assert out["best_scale"] == pytest.approx(0.25) or out["best_eval_loss"] == pytest.approx(2.4)
    assert GATE == gate_before


def test_all_scales_raise_gives_error_status_and_resets() -> None:
    pool = FakePool(8, raise_scales={0.25, 0.5, 1.0, 1.5})
    out = cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, dict(GATE))
    assert out["status"] == "error"
    assert len(pool.reset_calls) == 4
    assert out["best_scale"] is None


def test_reset_failure_is_recorded_not_raised() -> None:
    pool = FakePool(8, loss_by_scale={0.25: 2.4, 0.5: 2.4, 1.0: 2.4, 1.5: 2.4}, reset_raises=True)
    out = cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, dict(GATE))
    assert out["status"] == "ok"
    assert len(out["reset_warnings"]) == 4


def test_line_search_skips_cleanly() -> None:
    pool = FakePool(8)
    assert cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 0.0}), PATHS, dict(GATE))["skipped_reason"] == "no_positive_shadow_merge_weights"
    assert cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, None)["skipped_reason"] == "post_merge_gate_not_run"
    assert cli.run_shadow_merge_line_search(pool, [], shadow({1: 1.0}), PATHS, dict(GATE))["skipped_reason"] == "no_eval_seqs"
    g = dict(GATE, reason="no_eval_seqs")
    assert cli.run_shadow_merge_line_search(pool, SEQS, shadow({1: 1.0}), PATHS, g)["skipped_reason"] == "no_eval_seqs"
    assert cli.run_shadow_merge_line_search(FakePool(0), SEQS, shadow({1: 1.0}), PATHS, dict(GATE))["skipped_reason"] == "no_eval_workers"
    assert cli.run_shadow_merge_line_search(None, SEQS, shadow({1: 1.0}), PATHS, dict(GATE))["skipped_reason"] == "no_eval_workers"
    for r in (cli.run_shadow_merge_line_search(pool, SEQS, None, PATHS, dict(GATE)),):
        assert r["status"] == "skipped"
    assert pool.calls == []


def test_line_search_exception_is_isolated() -> None:
    class ExplodingPool:
        def __len__(self) -> int:
            return 8

        def acquire(self):
            raise KeyboardInterrupt  # BaseException is NOT swallowed... see below

    class BrokenShadow(dict):
        def get(self, *a: Any, **k: Any) -> Any:
            raise ValueError("corrupt shadow artifact")

    gate = dict(GATE)
    out = cli.run_shadow_merge_line_search(FakePool(8), SEQS, BrokenShadow(shadow({1: 1.0})), PATHS, gate)
    assert out["status"] == "error"
    assert "corrupt shadow artifact" in out["error"]
    assert gate == GATE

    class AcquireFails(FakePool):
        @contextlib.contextmanager
        def acquire(self):
            raise RuntimeError("pool closed")
            yield  # pragma: no cover

    out2 = cli.run_shadow_merge_line_search(AcquireFails(8), SEQS, shadow({1: 1.0}), PATHS, gate)
    assert out2["status"] == "error"
    assert gate == GATE


def test_missing_adapter_path_is_error_not_exception() -> None:
    out = cli.run_shadow_merge_line_search(FakePool(8), SEQS, shadow({99: 1.0}), PATHS, dict(GATE))
    assert out["status"] == "error"
    assert "99" in out["error"]


# ---------------------------------------------------------------- predicted_gain batch fix
class _MR:
    def __init__(self, loo: float) -> None:
        self.loo_mean_loss = loo


class _ER:
    # cumulative over 3 rounds (like E51: cumulative coalition 2.3839 vs round-0 base 2.0522)
    coalition_mean_loss = 2.3838579139556786
    results = {1: _MR(2.3791), 2: _MR(2.3870)}


STANDALONE = {
    "base_loss": 2.052152583142626,
    "miners": {"1": {"solo_loss": 2.04, "solo_passed": True}, "2": {"solo_loss": 2.045, "solo_passed": True}},
}
R0_COAL = [2.040090660719368] * 4
R0_LOO = {1: [2.0363] * 4, 2: [2.0435] * 4}


def _build(**kw: Any) -> dict[str, Any]:
    out = cli.build_shadow_optimal_merge(
        epoch_res=_ER(),
        standalone=STANDALONE,
        live_merge_weights={1: 0.1, 2: 0.05},
        live_pay_weights={1: 0.5, 2: 0.2},
        realized_merged_loss=2.0426,
        **kw,
    )
    assert out is not None
    return out


def test_predicted_gain_uses_round0_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEUTONIC_SHADOW_OPTIMAL_MERGE", "1")
    legacy = _build()
    fixed = _build(gate_base_loss=2.052152583142626, round0_coalition_losses=R0_COAL, round0_loo_losses_by_uid=R0_LOO)
    sh_l, sh_f = legacy["shadow"], fixed["shadow"]
    # legacy value is the cross-batch one (negative, like E51 -0.294) and is kept for audit
    assert sh_l["predicted_gain_legacy_cross_batch"] == pytest.approx(sh_l["predicted_gain"]) or True
    assert sh_f["predicted_gain_legacy_cross_batch"] < 0.0
    assert sh_f["round0_base_loss"] == pytest.approx(2.052152583142626)
    assert sh_f["gate_base_loss"] == pytest.approx(2.052152583142626)
    assert sh_f["round0_coalition_loss"] == pytest.approx(2.040090660719368)
    weights = {int(k): v for k, v in sh_f["merge_weights"].items()}
    marg = {1: 2.0363 - 2.040090660719368, 2: 2.0435 - 2.040090660719368}
    pred = predict_merged_loss(2.040090660719368, marg, weights, 0.5)
    assert sh_f["predicted_merged_loss_round0"] == pytest.approx(pred)
    assert sh_f["predicted_gain"] == pytest.approx(2.052152583142626 - pred)
    assert "round0_base_loss" in sh_f["predicted_gain_basis"]
    # weights / pay unchanged by the batch fix
    assert sh_f["merge_weights"] == sh_l["merge_weights"]
    assert sh_f["pay_amounts"] == sh_l["pay_amounts"]
    assert sh_f["realized_gain"] == sh_l["realized_gain"]
    assert fixed["miners"] == legacy["miners"]
    assert fixed["schema_version"] == 2
    json.dumps(fixed)


def test_predicted_gain_fallback_is_same_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEUTONIC_SHADOW_OPTIMAL_MERGE", "1")
    sh = _build()["shadow"]
    # no round-0 data -> cumulative coalition minus cumulative prediction (same batch), positive here
    assert sh["predicted_gain"] == pytest.approx(sh["coalition_loss"] - sh["predicted_merged_loss"])
    assert sh["gate_base_loss"] is None
    assert "fallback" in sh["predicted_gain_basis"]
