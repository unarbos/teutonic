"""Fixed 1/N leave-one-out weights and the standalone per-file eval gate at coalition scale 1/N."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import teutonic_m1.cli as cli
from teutonic_m1.contracts import LossResult
from teutonic_m1.storage import ValidatorStateStore
from tests.test_parallel_eval_pool import URLS8, FakeWorker, _install_mocks, _run


def _calls() -> list[tuple[tuple[str, float], ...]]:
    return [c for w in FakeWorker.registry.values() for c in w.calls]


def test_loo_keeps_remaining_adapters_at_one_over_n(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, 4, tmp_path)
    result = _run(tmp_path, "loo", ["--eval-server-url", URLS8[0]])
    loo_jobs = [j for j in result["jobs"] if j["job_type"] == "loo"]
    assert len(loo_jobs) == 4
    assert all(j["coalition_key"].endswith("|loo_weight=1/N") for j in loo_jobs)
    # Every LOO pass carries exactly 3 adapters, each at weight 1/4 (not 1/3).
    loo_calls = [c for c in _calls() if len(c) == 3]
    assert loo_calls
    for c in loo_calls:
        assert all(w == pytest.approx(0.25) for _, w in c)
    assert not any(w == pytest.approx(1.0 / 3.0) for c in _calls() for _, w in c)


def test_loo_n1_compares_against_bare_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, 1, tmp_path)
    result = _run(tmp_path, "one", ["--eval-server-url", URLS8[0]])
    loo_jobs = [j for j in result["jobs"] if j["job_type"] == "loo"]
    assert len(loo_jobs) == 1
    # N == 1: coalition is base + 1*dW, LOO is the bare base (empty adapter list).
    assert any(len(c) == 0 for c in _calls())
    assert any(len(c) == 1 and c[0][1] == pytest.approx(1.0) for c in _calls())


def test_standalone_summary_and_apply_gate() -> None:
    st = cli.summarize_standalone_gate(
        [3.0, 3.0],
        {1: [2.9, 2.9], 2: [3.0, 3.0], 3: [3.2, 3.1], 4: [float("nan"), 3.0]},
    )
    assert st["base_loss"] == pytest.approx(3.0)
    assert st["miners"]["1"]["solo_passed"] is True
    assert st["miners"]["1"]["solo_delta"] == pytest.approx(0.1)
    assert st["miners"]["2"]["solo_passed"] is False  # tie fails
    assert st["miners"]["3"]["solo_passed"] is False  # hurts
    assert st["miners"]["4"]["solo_passed"] is False  # non-finite
    gated = cli.apply_standalone_gate({1: 0.5, 2: 0.3, 3: 0.2, 4: 0.0}, st)
    assert gated == {1: 0.5, 2: 0.0, 3: 0.0, 4: 0.0}
    # No standalone data -> unchanged
    assert cli.apply_standalone_gate({1: 0.7}, {}) == {1: 0.7}


def test_standalone_gate_zeroes_pay_even_with_positive_loo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, 4, tmp_path)
    real = cli.summarize_standalone_gate

    def fail_uid_1(base: Any, solos: Any) -> dict[str, Any]:
        out = real(base, solos)
        out["miners"]["1"] = {"solo_loss": 9.0, "solo_delta": -7.0, "solo_passed": False}
        return out

    monkeypatch.setattr(cli, "summarize_standalone_gate", fail_uid_1)
    result = _run(tmp_path, "gate", ["--eval-server-url", URLS8[0]])
    scores = {row["uid"]: row for row in result["scores"]}
    assert scores[1]["marginal_lcb"] >= 0.0
    assert scores[1]["normalized_weight"] == 0.0
    assert any(scores[u]["normalized_weight"] > 0.0 for u in (2, 3, 4))


def test_crash_resume_skips_completed_solo_and_base_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    _install_mocks(monkeypatch, 3, tmp_path)
    first = _run(tmp_path, "r", ["--eval-server-url", URLS8[0]])
    kinds = sorted(j["job_type"] for j in first["jobs"])
    assert kinds.count("solo") == 3 and kinds.count("base") == 1
    capsys.readouterr()
    _run(tmp_path, "r", ["--eval-server-url", URLS8[0]])
    out = capsys.readouterr().out
    assert "Resumed completed base eval" in out
    assert out.count("Resumed completed standalone eval") == 3


def test_post_merge_gate_reuses_known_base_loss() -> None:
    class Pool:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def __len__(self) -> int:
            return 2

        def loss_coalition(self, seqs: Any, weighted: Any) -> LossResult:
            items = list(weighted)
            self.calls.append(len(items))
            val = 3.5 if not items else 3.1
            return LossResult(mean_nll=val, n_tokens=1, per_seq_nll=[val])

    pool = Pool()
    gate = cli.evaluate_post_merge_gate(pool, [[1, 2]], [("p", 0.25)], known_base_loss=3.5)
    assert pool.calls == [1]  # base pass skipped
    assert gate["accepted"] is True and gate["base_loss"] == pytest.approx(3.5)
    assert gate["base_per_seq_nll"] is None
    assert gate["candidate_per_seq_nll"] == pytest.approx([3.1])
    pool2 = Pool()
    gate2 = cli.evaluate_post_merge_gate(pool2, [[1, 2]], [("p", 0.25)], known_base_loss=3.0)
    assert gate2["accepted"] is False and gate2["reason"] == "post_merge_eval_worse_than_base"
    assert gate2["candidate_per_seq_nll"] == pytest.approx([3.1])
    pool3 = Pool()
    gate3 = cli.evaluate_post_merge_gate(pool3, [[1, 2]], [("p", 0.25)], known_base_loss=math.nan)
    assert gate3["accepted"] is False and gate3["reason"] == "post_merge_eval_non_finite"
    assert gate3["candidate_per_seq_nll"] is not None


def test_persist_post_merge_gate_losses_stores_candidate(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "s.db")
    db.ensure_epoch(1, start_block=1, status="evaluating")
    cli.persist_post_merge_gate_losses(
        db,
        1,
        {
            "accepted": True,
            "base_loss": 3.0,
            "candidate_merged_loss": 2.8,
            "reason": None,
            "base_per_seq_nll": None,
            "candidate_per_seq_nll": [2.5, 3.1],
        },
    )
    row = db.get_eval_job(1, "post_merge", "candidate")
    assert row is not None and row["status"] == "completed"
    assert json.loads(row["per_doc_losses_json"]) == [2.5, 3.1]
    assert db.get_eval_job(1, "post_merge", "base") is None
    db.close()


def test_post_merge_gate_matches_per_seq_mean_on_variable_length_sequences() -> None:
    """Variable-length packed sequences must not cause false reject/accept when reusing known_base_loss."""
    seqs = [[1] * 100, [2] * 4000]

    class VarLenPool:
        def __init__(self, per_seq: list[float], mean_nll: float) -> None:
            self._per_seq = per_seq
            self._mean_nll = mean_nll

        def __len__(self) -> int:
            return 1

        def loss_coalition(self, eval_seqs: Any, weighted: Any) -> LossResult:
            return LossResult(mean_nll=self._mean_nll, n_tokens=4100, per_seq_nll=list(self._per_seq))

    # Case 1: every sequence improves by 0.1 (base [2.0, 4.0] -> mean 3.0; cand [1.9, 3.9] -> mean 2.9),
    # while token-weighted mean_nll (3.8512) > 3.0 would falsely reject.
    base_mean_1 = cli.summarize_standalone_gate([2.0, 4.0], {})["base_loss"]
    gate_improve = cli.evaluate_post_merge_gate(
        VarLenPool([1.9, 3.9], mean_nll=(100 * 1.9 + 4000 * 3.9) / 4100),
        seqs,
        [("p", 0.25)],
        known_base_loss=base_mean_1,
    )
    assert gate_improve["accepted"] is True
    assert gate_improve["base_loss"] == pytest.approx(3.0)
    assert gate_improve["candidate_merged_loss"] == pytest.approx(2.9)

    # Case 2: every sequence regresses by 0.1 (base [4.0, 2.0] -> mean 3.0; cand [4.1, 2.1] -> mean 3.1),
    # while token-weighted mean_nll (2.1488) < 3.0 would falsely accept.
    base_mean_2 = cli.summarize_standalone_gate([4.0, 2.0], {})["base_loss"]
    gate_regress = cli.evaluate_post_merge_gate(
        VarLenPool([4.1, 2.1], mean_nll=(100 * 4.1 + 4000 * 2.1) / 4100),
        seqs,
        [("p", 0.25)],
        known_base_loss=base_mean_2,
    )
    assert gate_regress["accepted"] is False
    assert gate_regress["reason"] == "post_merge_eval_worse_than_base"
    assert gate_regress["base_loss"] == pytest.approx(3.0)
    assert gate_regress["candidate_merged_loss"] == pytest.approx(3.1)
