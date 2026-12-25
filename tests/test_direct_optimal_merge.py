"""Tests for live Direct Optimal-Weight Merge scoring (min_{alpha >= 0} L(W + sum alpha_i dW_i))."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.contracts import LossResult
from teutonic_m1.dashboard.live import build_live_dashboard
from teutonic_m1.eval_server.client import EvalClientPool
from teutonic_m1.protocol.direct_optimal_merge import (
    SCORING_MODE_DIRECT_OPTIMAL_MERGE,
    build_coordinate_grid,
    optimize_merge_weights_direct,
    run_direct_optimal_merge_epoch,
    score_direct_optimal_merge,
)
from teutonic_m1.storage import ValidatorStateStore


@dataclass
class _Ref:
    uid: int
    path: str
    sha256: str = "0" * 64


class _QuadraticPool:
    """Mock multi-GPU pool with a convex quadratic loss landscape L(w) = base + ||sum w_i v_i - target||^2."""

    def __init__(
        self,
        vectors: dict[str, tuple[float, ...]],
        target: tuple[float, ...],
        *,
        base_offset: float = 1.5,
        n_workers: int = 8,
        fail_on_call: int | None = None,
    ) -> None:
        self.vectors = vectors
        self.target = target
        self.base_offset = base_offset
        self._n_workers = n_workers
        self.fail_on_call = fail_on_call
        self.calls: list[tuple[tuple[str, float], ...]] = []
        self.resets: int = 0

    def __len__(self) -> int:
        return self._n_workers

    def loss_coalition(self, token_ids: list[list[int]], weighted: Any) -> LossResult:
        call_idx = len(self.calls)
        self.calls.append(tuple(sorted((str(p), round(float(w), 8)) for p, w in weighted)))
        try:
            if self.fail_on_call is not None and call_idx == self.fail_on_call:
                raise RuntimeError("injected eval worker failure")
            dim = len(self.target)
            acc = [0.0] * dim
            for p, w in weighted:
                vec = self.vectors[str(p)]
                for d in range(dim):
                    acc[d] += float(w) * float(vec[d])
            sq_err = sum((acc[d] - self.target[d]) ** 2 for d in range(dim))
            mean_loss = self.base_offset + sq_err
            per_seq = [mean_loss + 1e-4 * ((i % 5) - 2) for i in range(len(token_ids))]
            return LossResult(mean_nll=sum(per_seq) / len(per_seq), n_tokens=len(per_seq) * 8, per_seq_nll=per_seq)
        finally:
            self.resets += 1


def _seqs(n: int = 8, offset: int = 0) -> list[list[int]]:
    return [[1, 2, 3, 4, 5, 6, 7, offset + i] for i in range(n)]


def test_direct_optimal_merge_beats_uniform_on_heterogeneous_adapters() -> None:
    # Target is (1.0, 1.0).
    # uid 1 moves strongly along dim 0: (1.0, 0.0) -> optimal alpha_1 ~ 1.0
    # uid 2 moves along dim 1: (0.0, 2.0) -> optimal alpha_2 ~ 0.5
    # uid 3 is harmful/orthogonal noise: (-0.3, -0.3) -> optimal alpha_3 = 0.0
    vecs = {
        "a1": (1.0, 0.0),
        "a2": (0.0, 2.0),
        "a3": (-0.3, -0.3),
    }
    pool = _QuadraticPool(vecs, target=(1.0, 1.0))
    refs = [_Ref(1, "a1"), _Ref(2, "a2"), _Ref(3, "a3")]
    seqs = _seqs(10)
    base_res = pool.loss_coalition(seqs, [])
    unif_res = pool.loss_coalition(seqs, [("a1", 1 / 3), ("a2", 1 / 3), ("a3", 1 / 3)])

    opt = optimize_merge_weights_direct(
        pool=pool,
        valid_refs=refs,
        eval_seqs=seqs,
        base_per_seq=base_res.per_seq_nll,
        max_alpha=2.0,
        max_sweeps=2,
        eval_budget_seconds=0.0,
    )
    assert opt.optimal_loss < unif_res.mean_nll
    assert opt.optimal_loss < base_res.mean_nll
    assert opt.weights[1] == pytest.approx(1.0, abs=0.25)
    assert opt.weights[2] == pytest.approx(0.5, abs=0.15)
    assert opt.weights[3] == 0.0


def test_negation_griefing_neutralized_without_cancellation_screen() -> None:
    # Honest uid 624 improves loss along target (1.0, 0.0); attacker uid 1289 submits exact -dW.
    vecs = {"honest": (1.0, 0.0), "negated": (-1.0, 0.0)}
    pool = _QuadraticPool(vecs, target=(1.0, 0.0))
    refs = [_Ref(624, "honest"), _Ref(1289, "negated")]

    epoch_res, live_scores, _, _ = run_direct_optimal_merge_epoch(
        pool=pool,
        valid_refs=refs,
        sample_round_fn=lambda r: _seqs(8, offset=r * 100),
        eval_budget_seconds=0.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=8,
        epoch=59,
    )
    # Negated attacker is dropped at Stage 1 standalone gate; honest miner keeps full weight & score.
    assert [r.uid for r in refs] == [624]
    assert epoch_res.merge_weights[624] == pytest.approx(1.0, abs=0.1)
    assert 1289 not in epoch_res.merge_weights
    assert epoch_res.results[624].marginal_gain > 0.5
    assert epoch_res.reward_weights[624] == pytest.approx(1.0)
    assert live_scores["scoring_mode"] == SCORING_MODE_DIRECT_OPTIMAL_MERGE

    # Even if a negated/opposing adapter bypassed Stage 1 directly into Stage 2, alpha >= 0 sets its weight to 0.
    seqs = _seqs(8)
    base_res = pool.loss_coalition(seqs, [])
    opt = optimize_merge_weights_direct(
        pool=pool,
        valid_refs=[_Ref(624, "honest"), _Ref(1289, "negated")],
        eval_seqs=seqs,
        base_per_seq=base_res.per_seq_nll,
        max_alpha=2.0,
        max_sweeps=2,
        eval_budget_seconds=0.0,
    )
    assert opt.weights[624] > 0.5
    assert opt.weights[1289] == 0.0


def test_colluding_cancelling_pair_gets_zero_fake_gain() -> None:
    # Colluding pair (+dW, -dW) orthogonal to target (1.0, 0.0): both hurt loss individually.
    vecs = {"c1": (0.0, 1.0), "c2": (0.0, -1.0)}
    pool = _QuadraticPool(vecs, target=(1.0, 0.0))
    refs = [_Ref(10, "c1"), _Ref(11, "c2")]

    epoch_res, live_scores, _, _ = run_direct_optimal_merge_epoch(
        pool=pool,
        valid_refs=refs,
        sample_round_fn=lambda r: _seqs(8, offset=r * 100),
        eval_budget_seconds=0.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=8,
        epoch=59,
    )
    assert refs == []
    assert epoch_res.active_uids == []
    assert epoch_res.merge_weights == {}
    assert epoch_res.burn_weight == pytest.approx(1.0)
    assert live_scores["miners"] == []

    # Even if forced directly into Stage 2, alpha >= 0 yields alpha=(0, 0) and 0 gain.
    seqs = _seqs(8)
    base_res = pool.loss_coalition(seqs, [])
    opt = optimize_merge_weights_direct(
        pool=pool,
        valid_refs=[_Ref(10, "c1"), _Ref(11, "c2")],
        eval_seqs=seqs,
        base_per_seq=base_res.per_seq_nll,
        eval_budget_seconds=0.0,
    )
    assert opt.weights == {10: 0.0, 11: 0.0}
    assert opt.optimal_loss == pytest.approx(base_res.mean_nll)


def test_single_active_miner_skips_extra_loo_and_zero_miners_graceful() -> None:
    vecs = {"only": (1.0, 0.0)}
    pool = _QuadraticPool(vecs, target=(1.0, 0.0))
    refs = [_Ref(42, "only")]

    epoch_res, live_scores, opt_losses, loo_by_uid = run_direct_optimal_merge_epoch(
        pool=pool,
        valid_refs=refs,
        sample_round_fn=lambda r: _seqs(6, offset=r * 100),
        eval_budget_seconds=0.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=8,
        epoch=60,
    )
    assert epoch_res.active_uids == [42]
    assert epoch_res.merge_weights[42] == pytest.approx(1.0)
    assert epoch_res.results[42].marginal_gain == pytest.approx(
        epoch_res.base_mean_loss - epoch_res.optimal_mean_loss, abs=1e-9
    )
    assert 42 in loo_by_uid
    # Stage 1 ran 2 calls (base + solo), Stage 2 ran 8 scale probes, Stage 3 ran 0 extra LOO calls.
    assert len(pool.calls) == 10
    assert live_scores["optimal_merge_weights"]["42"] == pytest.approx(1.0)

    # Zero valid refs returns empty gracefully with 0 pool calls.
    empty_pool = _QuadraticPool({}, target=(1.0, 0.0))
    empty_refs: list[_Ref] = []
    res0, live0, opt0, loo0 = run_direct_optimal_merge_epoch(
        pool=empty_pool,
        valid_refs=empty_refs,
        sample_round_fn=lambda r: _seqs(6),
        eval_budget_seconds=0.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=8,
        epoch=60,
    )
    assert res0.active_uids == []
    assert res0.burn_weight == pytest.approx(1.0)
    assert opt0 == [] and loo0 == {}
    assert len(empty_pool.calls) == 0
    assert live0["scoring_mode"] == SCORING_MODE_DIRECT_OPTIMAL_MERGE


def test_eval_pool_resets_worker_to_base_on_exception() -> None:
    class _StubClient:
        def __init__(self) -> None:
            self.base_url = "http://stub:8000"
            self.reset_calls = 0

        def loss_coalition(self, token_ids: Any, weighted: Any) -> LossResult:
            raise RuntimeError("boom during scoring")

        def reset_to_base(self) -> None:
            self.reset_calls += 1

        def close(self) -> None:
            pass

    stub = _StubClient()
    pool = EvalClientPool(["http://stub:8000"], weight_swap=True, client_factory=lambda _u: stub)

    with pytest.raises(RuntimeError, match="boom during scoring"):
        optimize_merge_weights_direct(
            pool=pool,
            valid_refs=[_Ref(1, "a1")],
            eval_seqs=_seqs(4),
            base_per_seq=[2.0] * 4,
            eval_budget_seconds=0.0,
        )
    assert stub.reset_calls >= 1


def test_coordinate_grid_invariants() -> None:
    g0 = build_coordinate_grid(0.0, max_alpha=2.0, n_points=8)
    assert all(0.0 < v <= 2.0 for v in g0)
    assert g0 == sorted(set(g0))
    g1 = build_coordinate_grid(0.5, max_alpha=2.0, n_points=8)
    assert g1[0] == 0.0
    assert 0.5 not in g1
    assert all(0.0 <= v <= 2.0 for v in g1)


def test_cli_run_epoch_end_to_end_direct_optimal_merge_no_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end run-epoch verifies cancellation.py is NOT called, merge uses alpha*,
    post-merge gate uses fresh round-1 docs, and marginal_gain feeds state_db + set_weights."""
    import torch
    from safetensors.torch import load_file, save_file
    import teutonic_m1.protocol.cancellation as cancel_mod
    from tests.test_parallel_eval_pool import URLS8, FakeWorker, _install_mocks, _run

    # Fail loudly if cancelling_adapters is ever called during run-epoch!
    def _forbid_cancellation(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cancelling_adapters must NOT be called in direct optimal-weight merge")

    monkeypatch.setattr(cancel_mod, "cancelling_adapters", _forbid_cancellation)

    _install_mocks(monkeypatch, 3, tmp_path)

    # Write 3 adapters: uid 1 strong (+1, 0), uid 2 moderate (0, 2), uid 3 negated (-1, 0)
    vecs = {1: [1.0, 0.0], 2: [0.0, 2.0], 3: [-1.0, 0.0]}
    for uid, vec in vecs.items():
        save_file(
            {"delta.model.norm.weight": torch.tensor(vec, dtype=torch.float32)},
            tmp_path / "adapters" / f"uid_{uid}" / "adapter_model.safetensors",
            metadata={"format_version": "2", "r": "16", "lora_alpha": "32"},
        )

    seen_token_ids_by_call: list[tuple[list[list[int]], list[tuple[str, float]]]] = []

    def _loss_coalition(self: Any, token_ids: list[list[int]], weighted: Any) -> LossResult:
        acc = [0.0, 0.0]
        for p, w in weighted:
            pp = Path(str(p))
            if pp.is_dir():
                pp = pp / "adapter_model.safetensors"
            v = load_file(str(pp))["delta.model.norm.weight"].tolist()
            acc[0] += float(w) * float(v[0])
            acc[1] += float(w) * float(v[1])
        target = [1.0, 1.0]
        sq = (acc[0] - target[0]) ** 2 + (acc[1] - target[1]) ** 2
        base = 1.5 + sq
        per = [base + 1e-4 * ((i % 5) - 2) for i in range(len(token_ids))]
        seen_token_ids_by_call.append((list(token_ids), [(str(p), float(w)) for p, w in weighted]))
        self.calls.append(tuple(sorted((str(p), round(float(w), 8)) for p, w in weighted)))
        return LossResult(mean_nll=sum(per) / len(per), n_tokens=len(per) * 8, per_seq_nll=per)

    monkeypatch.setattr(FakeWorker, "loss_coalition", _loss_coalition)

    captured_merge: list[list[tuple[Any, float]]] = []
    import teutonic_m1.protocol.merge as merge_mod
    from teutonic_m1.contracts import MergeManifest

    def _fake_merge(base_dir: Any, weighted_winners: Any, out_dir: Any, **kwargs: Any) -> MergeManifest:
        captured_merge.append(list(weighted_winners))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return MergeManifest(
            epoch=int(kwargs.get("epoch", 59)),
            base_sha256_before="a" * 64,
            base_sha256_after="b" * 64,
            merged_lora_sha256="c" * 64,
            entries=[],
        )

    monkeypatch.setattr(merge_mod, "merge_loras", _fake_merge)

    res = _run(tmp_path, "opt", ["--eval-server-url", ",".join(URLS8[:4])])
    db_path = res["db"]

    out = capsys.readouterr().out
    json_start = out.rfind("\n{")
    record = json.loads(out[json_start:])
    assert record["scoring_mode"] == SCORING_MODE_DIRECT_OPTIMAL_MERGE
    opt_w = record["optimal_merge"]["optimal_merge_weights"]
    assert float(opt_w["1"]) == pytest.approx(1.0, abs=0.25)
    assert float(opt_w["2"]) == pytest.approx(0.5, abs=0.15)
    assert "3" not in opt_w

    # Verify merge_loras received blended epoch LoRAs (provisional + optional correction) at weight 1.0
    assert record["optimal_merge"]["blended_lora_mode"] is True
    assert len(captured_merge) == 1
    assert len(captured_merge[0]) >= 1
    assert all(float(w) == pytest.approx(1.0) for _, w in captured_merge[0])
    assert all(Path(str(p)).name in ("provisional", "correction", "merged") for p, _ in captured_merge[0])

    # Verify state_db scores & dashboard rendering
    with ValidatorStateStore(db_path) as db:
        scores = {int(r["uid"]): r for r in db.list_scores(0)}
        assert scores[1]["marginal_lcb"] > 0.0
        assert scores[2]["marginal_lcb"] > 0.0
        assert scores[3]["normalized_weight"] == 0.0
        dash = build_live_dashboard(
            epoch=0, k=8, max_wait_blocks=150, start_block=100, current_block=250,
            commitments=[], status="published", close_block=250, closed_by="window",
            base_sha256="a" * 64, state_db=db,
        )
        assert dash["network"]["scoring_mode"] == SCORING_MODE_DIRECT_OPTIMAL_MERGE
        ep_rows = [e for e in dash["epochs"] if e["epoch"] == 0]
        assert ep_rows and ep_rows[0]["scoring_mode"] == SCORING_MODE_DIRECT_OPTIMAL_MERGE


def test_optimize_merge_weights_direct_records_per_sweep_trace() -> None:
    """optimize_merge_weights_direct records warm-start and per-sweep (uid, alpha, loss) traces for m>=2 and m==1."""
    vecs = {"a1": (1.0, 0.0), "a2": (0.0, 2.0), "a3": (-0.3, -0.3)}
    pool = _QuadraticPool(vecs, target=(1.0, 1.0))
    refs = [_Ref(10, "a1"), _Ref(20, "a2"), _Ref(30, "a3")]
    seqs = _seqs(10)
    base_res = pool.loss_coalition(seqs, [])

    opt = optimize_merge_weights_direct(
        pool=pool,
        valid_refs=refs,
        eval_seqs=seqs,
        base_per_seq=base_res.per_seq_nll,
        standalone={"miners": {"10": {"solo_delta": 0.4}, "20": {"solo_delta": 0.2}, "30": {"solo_delta": 0.01}}},
        max_alpha=2.0,
        max_sweeps=2,
        eval_budget_seconds=0.0,
    )
    assert opt.trace is not None
    assert opt.trace["schema_version"] == 1
    assert opt.trace["ordered_uids"] == [10, 20, 30]
    ws = opt.trace["warm_start"]
    assert ws is not None
    assert ws["selected"] is not None
    assert len(ws["candidates"]) >= 2
    assert all("name" in c and "loss" in c and "weights" in c for c in ws["candidates"])
    assert len(opt.trace["sweeps"]) == opt.sweeps_completed
    first_sweep = opt.trace["sweeps"][0]
    assert first_sweep["sweep"] == 0
    assert first_sweep["budget_exhausted"] is False
    assert [s["uid"] for s in first_sweep["steps"]] == [10, 20, 30]
    for step in first_sweep["steps"]:
        assert len(step["candidates"]) >= 1
        assert all("alpha" in c and "loss" in c for c in step["candidates"])
        assert isinstance(step["updated"], bool)

    # Single-miner (m == 1) trace
    opt1 = optimize_merge_weights_direct(
        pool=pool,
        valid_refs=[_Ref(10, "a1")],
        eval_seqs=seqs,
        base_per_seq=base_res.per_seq_nll,
        standalone={"miners": {"10": {"solo_delta": 0.4}}},
        max_alpha=2.0,
        eval_budget_seconds=0.0,
    )
    assert opt1.trace is not None
    assert opt1.trace["warm_start"] is None
    assert len(opt1.trace["sweeps"]) == 1
    assert opt1.trace["sweeps"][0]["steps"][0]["uid"] == 10
    assert len(opt1.trace["sweeps"][0]["steps"][0]["candidates"]) >= 1

    # Full epoch runner propagates optimization_trace
    epoch_res, _, _, _ = run_direct_optimal_merge_epoch(
        pool=pool,
        valid_refs=refs,
        sample_round_fn=lambda r: _seqs(10, offset=r * 10),
        eval_budget_seconds=0.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=8,
        epoch=99,
    )
    assert epoch_res.optimization_trace is not None
    assert epoch_res.optimization_trace["schema_version"] == 1
    assert len(epoch_res.optimization_trace["sweeps"]) >= 1
