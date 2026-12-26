"""CPU-only tests for shadow optimal-merge weights + pay-on-merged split."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from teutonic_m1.cli import build_shadow_optimal_merge, validator_main
from teutonic_m1.protocol.loo_lcb import score_epoch_loo_lcb
from teutonic_m1.protocol.optimal_merge import (
    fit_nonnegative_merge_weights,
    line_search_merge_strength,
    predict_merged_loss,
    score_optimal_merge,
    shadow_optimal_merge_enabled,
    split_merge_gain,
)


def test_shadow_flag_defaults_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEUTONIC_SHADOW_OPTIMAL_MERGE", raising=False)
    assert shadow_optimal_merge_enabled() is True
    assert shadow_optimal_merge_enabled({"TEUTONIC_SHADOW_OPTIMAL_MERGE": "0"}) is False
    assert shadow_optimal_merge_enabled({"TEUTONIC_SHADOW_OPTIMAL_MERGE": "false"}) is False
    assert shadow_optimal_merge_enabled({"TEUTONIC_SHADOW_OPTIMAL_MERGE": "1"}) is True


def test_fit_nonnegative_zeros_harmful_and_redundant() -> None:
    # Unique helpful, exact clone (m=0), harmful (m<0)
    w, rel = fit_nonnegative_merge_weights(
        {1: 0.04, 2: 0.0, 3: -0.02},
        strength=1.0,
    )
    assert w[1] == pytest.approx(1.0)
    assert w[2] == 0.0
    assert w[3] == 0.0
    assert rel[1] == pytest.approx(1.0)
    assert sum(rel.values()) == pytest.approx(1.0)


def test_fit_nonnegative_solo_failed_zeroed() -> None:
    w, rel = fit_nonnegative_merge_weights(
        {1: 0.03, 2: 0.03},
        solo_passed={1: True, 2: False},
        strength=2.0,
    )
    assert w[1] == pytest.approx(2.0)
    assert w[2] == 0.0
    assert rel[2] == 0.0


def test_fit_clones_share_when_both_unique() -> None:
    # Two near-substitutes with equal unique mass share the merge mass.
    w, rel = fit_nonnegative_merge_weights({10: 0.02, 11: 0.02}, strength=1.0)
    assert w[10] == pytest.approx(0.5)
    assert w[11] == pytest.approx(0.5)
    assert rel[10] == pytest.approx(0.5)


def test_pay_split_sums_to_gain_and_zeros_absorbed() -> None:
    # w=0 absorbed file gets 0 pay; positive weights share the gain.
    amounts, shares, contribs = split_merge_gain(
        gain=0.10,
        unique_marginals={1: 0.04, 2: 0.01, 3: 0.0},
        merge_weights={1: 0.8, 2: 0.2, 3: 0.0},
        eval_scale=0.25,
    )
    assert amounts[3] == 0.0
    assert contribs[3] == 0.0
    assert sum(amounts.values()) == pytest.approx(0.10)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert amounts[1] > amounts[2] > 0.0


def test_pay_split_nonpositive_gain_is_zero() -> None:
    amounts, shares, _ = split_merge_gain(
        gain=-0.01,
        unique_marginals={1: 0.05},
        merge_weights={1: 1.0},
        eval_scale=0.5,
    )
    assert amounts == {1: 0.0}
    assert shares == {1: 0.0}


def test_score_optimal_merge_end_to_end() -> None:
    # Synthetic epoch: honest unique, clone (loo≈coalition), poison (loo < coalition).
    base = 3.50
    coal = 3.40
    res = score_optimal_merge(
        base_loss=base,
        coalition_loss=coal,
        solo_losses={1: 3.42, 2: 3.42, 3: 3.60},
        loo_losses={1: 3.48, 2: 3.40, 3: 3.35},  # m: +0.08, 0.0, -0.05
        eval_scale=1.0 / 3.0,
        strength=1.0,
        realized_merged_loss=3.38,
    )
    assert res.merge_weights[1] == pytest.approx(1.0)
    assert res.merge_weights[2] == 0.0  # redundant / clone
    assert res.merge_weights[3] == 0.0  # harmful
    assert res.realized_gain == pytest.approx(0.12)
    assert sum(res.pay_amounts.values()) == pytest.approx(0.12)
    assert res.pay_amounts[1] == pytest.approx(0.12)
    assert res.pay_amounts[2] == 0.0
    assert res.pay_amounts[3] == 0.0
    # Predicted loss should beat equal-weight coalition when mass concentrates on unique helper.
    assert res.predicted_merged_loss < coal


def test_predict_merged_loss_recovers_equal_weight_point() -> None:
    # At w_i = α for all i, prediction equals coalition_loss.
    alpha = 0.25
    marginals = {1: 0.04, 2: 0.02, 3: 0.01, 4: -0.005}
    equal = {u: alpha for u in marginals}
    pred = predict_merged_loss(3.40, marginals, equal, alpha)
    assert pred == pytest.approx(3.40)


def test_line_search_picks_best_strength() -> None:
    rel = {1: 0.7, 2: 0.3}
    # Fake oracle: loss minimized at strength 1.0
    table = {0.5: 3.45, 1.0: 3.30, 1.5: 3.35}

    def loss_fn(w: dict[int, float]) -> float:
        s = sum(w.values())
        return float(table[min(table, key=lambda k: abs(k - s))])

    search = line_search_merge_strength(rel, loss_fn, base_loss=3.50, strengths=(0.5, 1.0, 1.5))
    assert search.best_strength == pytest.approx(1.0)
    assert search.best_merged_loss == pytest.approx(3.30)
    assert search.best_gain == pytest.approx(0.20)
    assert len(search.points) == 3


def test_shadow_does_not_alter_live_loo_lcb_weights() -> None:
    """Sanity: LOO-LCB reward weights are independent of the shadow module."""
    coalition = [2.5] * 8
    loo = {
        1: [c + 0.02 for c in coalition],
        2: list(coalition),
        3: [c - 0.01 for c in coalition],
    }
    live = score_epoch_loo_lcb([1, 2, 3], coalition, loo, z=2.0, gain_scale=0.05)
    shadow = score_optimal_merge(
        base_loss=2.6,
        coalition_loss=live.coalition_mean_loss,
        solo_losses={1: 2.55, 2: 2.55, 3: 2.7},
        loo_losses={u: float(sum(xs) / len(xs)) for u, xs in loo.items()},
        eval_scale=1.0 / 3.0,
        strength=1.0,
    )
    # Live pay still from LCB; shadow has its own merge proposal.
    assert live.reward_weights[1] > 0.0
    assert live.reward_weights[2] == 0.0
    assert shadow.merge_weights[1] > 0.0
    assert shadow.merge_weights[2] == 0.0
    assert set(live.reward_weights) == {1, 2, 3}


def test_build_shadow_optimal_merge_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MR:
        def __init__(self, loo: float) -> None:
            self.loo_mean_loss = loo

    class _ER:
        coalition_mean_loss = 3.40
        results = {1: _MR(3.48), 2: _MR(3.40)}

    standalone = {
        "base_loss": 3.50,
        "miners": {
            "1": {"solo_loss": 3.42, "solo_passed": True},
            "2": {"solo_loss": 3.42, "solo_passed": True},
        },
    }
    monkeypatch.setenv("TEUTONIC_SHADOW_OPTIMAL_MERGE", "0")
    assert build_shadow_optimal_merge(
        epoch_res=_ER(),
        standalone=standalone,
        live_merge_weights={1: 0.1},
        live_pay_weights={1: 0.5},
    ) is None

    monkeypatch.setenv("TEUTONIC_SHADOW_OPTIMAL_MERGE", "1")
    out = build_shadow_optimal_merge(
        epoch_res=_ER(),
        standalone=standalone,
        live_merge_weights={1: 0.1, 2: 0.0},
        live_pay_weights={1: 0.5, 2: 0.0},
        strength=1.0,
        realized_merged_loss=3.39,
    )
    assert out is not None
    assert out["live_rule"].startswith("loo_lcb")
    assert out["shadow"]["live_unchanged"] is True
    assert out["shadow"]["merge_weights"]["1"] == pytest.approx(1.0)
    assert out["shadow"]["merge_weights"]["2"] == pytest.approx(0.0)


def test_cli_shadow_optimal_merge_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    losses = {
        "base_loss": 3.5,
        "coalition_loss": 3.4,
        "n_coalition": 2,
        "solo_losses": {"1": 3.42, "2": 3.45},
        "loo_losses": {"1": 3.48, "2": 3.41},
        "live_merge_weights": {"1": 0.25, "2": 0.1},
        "live_pay_weights": {"1": 0.6, "2": 0.2},
        "realized_merged_loss": 3.38,
    }
    path = tmp_path / "losses.json"
    path.write_text(json.dumps(losses), encoding="utf-8")
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"0.5": 3.42, "1.0": 3.35, "1.5": 3.37}), encoding="utf-8")
    rc = validator_main(
        [
            "shadow-optimal-merge",
            "--losses-json", str(path),
            "--strength", "1.0",
            "--strengths", "0.5,1.0,1.5",
            "--heldout-losses-json", str(held),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["shadow"]["merge_weights"]["1"] > out["shadow"]["merge_weights"]["2"]
    assert abs(sum(float(v) for v in out["shadow"]["pay_amounts"].values()) - 0.12) < 1e-9
    assert out["strength_line_search"]["best_strength"] == pytest.approx(1.0)
