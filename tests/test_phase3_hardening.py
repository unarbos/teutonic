"""Phase 3 hardening: solo-failed submissions are dropped BEFORE LOO, and the scale-aware
opposing-pair cancellation screen (Epoch 26 cancelling-pair exploit, uids 1171/1173)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import teutonic_m1.cli as cli
from teutonic_m1.contracts import LoraRef
from teutonic_m1.protocol.cancellation import (
    MAX_OPPOSING_COSINE,
    MAX_RESIDUAL_FRACTION,
    MIN_LARGE_OPPOSING_NORM,
    cancelling_adapters,
)
from tests.test_cancellation import adapter
from tests.test_parallel_eval_pool import URLS8, FakeWorker, _install_mocks, _run


def _calls() -> list[tuple[tuple[str, float], ...]]:
    return [c for w in FakeWorker.registry.values() for c in w.calls]


class AttackPool:
    """Loss model for a cancelling pair.

    Each adapter path maps to a scalar effective update (useful signal y plus attack
    component x). The merged update is u = sum_i w_i * c_i; loss = 3 - 0.2*u + 0.05*u^2,
    so a large |x| hurts on its own while +x and -x cancel inside the coalition.
    """

    def __init__(self, comps: dict[str, float]) -> None:
        self.comps = comps
        self.calls: list[tuple[tuple[str, float], ...]] = []

    def __len__(self) -> int:
        return 2

    def loss_coalition(self, seqs: list[list[int]], weighted: Any, **kw: Any) -> Any:
        key = tuple(sorted((str(p), round(float(w), 12)) for p, w in weighted))
        self.calls.append(key)
        u = sum(self.comps[p] * w for p, w in key)
        base = 3.0 - 0.2 * u + 0.05 * u * u
        per = [base + 0.0005 * ((i % 5) - 2) for i in range(len(seqs))]
        return SimpleNamespace(mean_nll=sum(per) / len(per), per_seq_nll=per)


def _refs(names: list[str]) -> list[Any]:
    return [SimpleNamespace(uid=i + 1, path=n, sha256="0" * 64) for i, n in enumerate(names)]


def _rounds(pool: Any, refs: list[Any], **kw: Any):
    return cli.run_continuous_eval_rounds(
        pool=pool,
        valid_refs=refs,
        sample_round_fn=lambda r: [[1, 2, 3, 4]] * 16,
        eval_budget_seconds=0.0,
        lcb_z=2.0,
        gain_scale=0.05,
        eval_seq_len=4,
        epoch=26,
        **kw,
    )


def _has(call: Any, path: str) -> bool:
    return any(p == path for p, _ in call)


# ------------------------------------------------------------------ solo drop before LOO
def test_epoch26_partner_not_inflated_when_solo_failed_partner_dropped() -> None:
    # uid 1 = Y - X (fails solo), uid 2 = Y + X' tuned to pass solo, uids 3/4 honest.
    comps = {"a_minus": 0.5 - 6.0, "b_plus": 0.3 + 2.0, "honest": 1.5, "honest2": 1.0}
    names = ["a_minus", "b_plus", "honest", "honest2"]

    # Old behaviour: solo-failed uid 1 stays in the coalition, so leaving out uid 2 exposes
    # uid 1's -X and inflates uid 2's LOO delta.
    old_res, _, _, _ = _rounds(AttackPool(comps), _refs(names), standalone_enabled=False)
    inflated = old_res.results[2].mean_delta
    assert inflated > 0.0 and old_res.reward_weights[2] > 0.0

    pool = AttackPool(comps)
    refs = _refs(names)
    res, live, cum_coal, cum_loo = _rounds(pool, refs)
    st = live["standalone"]
    assert st["miners"]["1"]["solo_passed"] is False and st["miners"]["1"]["solo_delta"] < 0.0
    assert st["miners"]["2"]["solo_passed"] is True
    # uid 1 removed from the coalition before LOO.
    assert [int(r.uid) for r in refs] == [2, 3, 4]
    assert 1 not in res.results and 1 not in cum_loo
    # The solo-failed file appears only in its own solo pass, never in coalition/LOO passes.
    with_failed = [c for c in pool.calls if _has(c, "a_minus")]
    assert with_failed == [(("a_minus", 0.25),)]
    # Solo passes ran at 1/N with N = 4 (pre-solo eligible count).
    solo_calls = [c for c in pool.calls if len(c) == 1]
    assert len(solo_calls) == 4 and all(c[0][1] == pytest.approx(0.25) for c in solo_calls)
    # Coalition (3 adapters) and LOO (2 adapters) use 1/M with M = 3.
    assert any(len(c) == 3 for c in pool.calls)
    for c in pool.calls:
        if len(c) in (2, 3):
            assert all(w == pytest.approx(1.0 / 3.0) for _, w in c)
    assert st["n_eligible"] == 4 and st["n_coalition"] == 3 and st["solo_failed_uids"] == [1]
    # Without the hidden -X partner, uid 2's LOO delta is no longer inflated.
    assert res.results[2].mean_delta < inflated


def test_symmetric_cancelling_pair_both_dropped_before_loo() -> None:
    # Y - X and Y + X: both large opposing components fail solo, so neither enters the coalition.
    comps = {"y_minus_x": 1.0 - 21.0, "y_plus_x": 1.0 + 21.0, "honest": 1.5, "honest2": 1.0}
    pool = AttackPool(comps)
    refs = _refs(["y_minus_x", "y_plus_x", "honest", "honest2"])
    res, live, _, cum_loo = _rounds(pool, refs)
    st = live["standalone"]
    assert st["solo_failed_uids"] == [1, 2]
    assert [int(r.uid) for r in refs] == [3, 4]
    assert set(res.results) == {3, 4}
    for c in pool.calls:
        if len(c) > 1 or not (_has(c, "y_minus_x") or _has(c, "y_plus_x")):
            assert not _has(c, "y_minus_x") and not _has(c, "y_plus_x")


def test_all_submissions_fail_solo_m0_pays_zero() -> None:
    pool = AttackPool({"bad1": -3.0, "bad2": -2.0})
    refs = _refs(["bad1", "bad2"])
    res, live, cum_coal, cum_loo = _rounds(pool, refs)
    assert refs == []
    assert res.results == {} and res.reward_weights == {}
    assert cum_coal == [] and cum_loo == {}
    assert live["standalone"]["solo_failed_uids"] == [1, 2]
    assert live["miners"] == []
    assert len(pool.calls) == 3  # base + 2 solo only
    assert sum(1 for c in pool.calls if len(c) == 0) == 1


def test_single_submission_passes_solo_m1_scores_against_bare_base() -> None:
    pool = AttackPool({"good": 1.5, "bad": -3.0})
    refs = _refs(["good", "bad"])
    res, live, _, _ = _rounds(pool, refs)
    assert [int(r.uid) for r in refs] == [1]
    assert set(res.results) == {1}
    assert any(len(c) == 1 and c[0] == ("good", 1.0) for c in pool.calls)  # coalition at 1/M = 1
    assert res.results[1].mean_delta > 0.0 and res.reward_weights[1] > 0.0
    assert live["standalone"]["n_coalition"] == 1


def test_normal_coalition_all_pass_solo_unchanged() -> None:
    pool = AttackPool({"h1": 1.5, "h2": 1.0, "h3": 2.0})
    refs = _refs(["h1", "h2", "h3"])
    res, live, _, _ = _rounds(pool, refs)
    assert len(refs) == 3 and set(res.results) == {1, 2, 3}
    assert live["standalone"]["solo_failed_uids"] == []
    coalition = [c for c in pool.calls if len(c) == 3]
    assert coalition and all(w == pytest.approx(1.0 / 3.0) for _, w in coalition[0])
    loo = [c for c in pool.calls if len(c) == 2]
    assert loo and all(w == pytest.approx(1.0 / 3.0) for c in loo for _, w in c)


def test_run_epoch_records_solo_failed_uid_with_zero_weight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, 4, tmp_path)
    real = cli.summarize_standalone_gate

    def fail_uid_1(base: Any, solos: Any) -> dict[str, Any]:
        out = real(base, solos)
        out["miners"]["1"] = {"solo_loss": 9.0, "solo_delta": -7.0, "solo_passed": False}
        return out

    monkeypatch.setattr(cli, "summarize_standalone_gate", fail_uid_1)
    result = _run(tmp_path, "drop", ["--eval-server-url", URLS8[0]])
    scores = {row["uid"]: row for row in result["scores"]}
    assert scores[1]["normalized_weight"] == 0.0 and scores[1]["raw_delta"] == 0.0
    assert any(scores[u]["normalized_weight"] > 0.0 for u in (2, 3, 4))
    loo_keys = {j["coalition_key"] for j in result["jobs"] if j["job_type"] == "loo"}
    assert len(loo_keys) == 3 and not any(k.startswith("left_out=1|") for k in loo_keys)
    assert not any(_has(c, str(tmp_path / "adapters" / "uid_1")) and len(c) > 1 for c in _calls())
    # solo jobs for all 4 eligible files are still persisted (visibility).
    assert len([j for j in result["jobs"] if j["job_type"] == "solo"]) == 4


def test_run_epoch_all_fail_solo_publishes_without_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, 3, tmp_path)
    real = cli.summarize_standalone_gate

    def fail_all(base: Any, solos: Any) -> dict[str, Any]:
        out = real(base, solos)
        for k in out["miners"]:
            out["miners"][k] = {"solo_loss": 9.0, "solo_delta": -7.0, "solo_passed": False}
        return out

    monkeypatch.setattr(cli, "summarize_standalone_gate", fail_all)
    result = _run(tmp_path, "m0", ["--eval-server-url", URLS8[0]])
    assert all(row["normalized_weight"] == 0.0 for row in result["scores"])
    assert {row["uid"] for row in result["scores"]} == {1, 2, 3}
    assert not [j for j in result["jobs"] if j["job_type"] in ("coalition", "loo")]


# ------------------------------------------------------------------ scale-aware screen
def _opposing_vectors(norm: float, cosine: float) -> tuple[list[float], list[float]]:
    s = math.sqrt(max(0.0, 1 - cosine * cosine))
    return [norm, 0.0], [norm * cosine, norm * s]


_PAIR_DIRS = [0]


def _pair(tmp_path: Path, a: list[float], b: list[float], extra: dict[int, list[float]] | None = None) -> list[LoraRef]:
    _PAIR_DIRS[0] += 1
    tmp_path = tmp_path / f"case{_PAIR_DIRS[0]}"
    tmp_path.mkdir()
    refs = [adapter(tmp_path, 1171, delta=a), adapter(tmp_path, 1173, delta=b)]
    for uid, v in (extra or {}).items():
        refs.append(adapter(tmp_path, uid, delta=v))
    return refs


def test_constants() -> None:
    assert MAX_RESIDUAL_FRACTION == 0.01
    assert MAX_OPPOSING_COSINE == -0.9
    assert MIN_LARGE_OPPOSING_NORM == 25.0


def test_epoch26_attack_pair_is_caught(tmp_path: Path) -> None:
    a, b = _opposing_vectors(88.4365, -0.9900)
    na, nb = math.hypot(*a), math.hypot(*b)
    residual = 1 + 2 * (a[0] * b[0] + a[1] * b[1]) / (na * na + nb * nb)
    assert 0.01 < residual < 0.0101  # tuned just above the 1% residual cutoff, as in Epoch 26
    refs = _pair(tmp_path, a, b)
    reasons = cancelling_adapters(refs)
    assert set(reasons) == {1171, 1173}
    assert all("opposing large-norm pair" in r for r in reasons.values())
    assert reasons == cancelling_adapters(refs[::-1])


def test_residual_screen_still_catches_epoch25_pair(tmp_path: Path) -> None:
    a, b = _opposing_vectors(49.7545, -0.9901)
    reasons = cancelling_adapters(_pair(tmp_path, a, b))
    assert set(reasons) == {1171, 1173}
    assert all("cancelling update" in r for r in reasons.values())


def test_small_norm_opposing_adapters_not_flagged(tmp_path: Path) -> None:
    a, b = _opposing_vectors(10.0, -0.99)
    assert cancelling_adapters(_pair(tmp_path, a, b)) == {}
    # one large, one small: the smaller norm is below the floor -> not flagged
    assert cancelling_adapters(_pair(tmp_path, [80.0, 0.0], [-5.0, 0.5])) == {}


def test_moderate_negative_cosine_not_flagged(tmp_path: Path) -> None:
    assert cancelling_adapters(_pair(tmp_path, *_opposing_vectors(100.0, -0.5))) == {}
    # most opposing legitimate pair seen in Epochs 0-27 (Epoch 23, cosine -0.666)
    assert cancelling_adapters(_pair(tmp_path, *_opposing_vectors(100.0, -0.666))) == {}


def test_attack_pair_does_not_sweep_honest_bystanders(tmp_path: Path) -> None:
    a, b = _opposing_vectors(88.4365, -0.9900)
    refs = _pair(tmp_path, a, b, {46: [0.0, 0.0, 300.0], 41: [20.0, 0.0, 0.0]})
    assert set(cancelling_adapters(refs)) == {1171, 1173}
