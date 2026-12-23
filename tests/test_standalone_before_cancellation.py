"""Standalone per-file gate runs BEFORE the cancelling/opposing-pair screen (Epoch 57 negation griefing).

Epoch 57: honest UIDs 624/46 committed early; brand-new UIDs 1289/1290 committed negated copies
(cosine -0.952 / -0.946) right before close. The symmetric opposing-pair screen ran first and
knocked out both the attacker and the honest miner. Now the standalone gate runs first: the
negated adapter hurts loss on its own and is dropped alone, while the honest miner survives.
A colluding opposing pair whose members BOTH pass standalone is still rejected symmetrically.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.storage import ValidatorStateStore
from tests.test_parallel_eval_pool import URLS8, FakeWorker, _install_mocks, _run


def _write_vec(directory: Path, vec: list[float]) -> None:
    import torch
    from safetensors.torch import save_file

    save_file(
        {"delta.model.norm.weight": torch.tensor(vec, dtype=torch.float32)},
        directory / "adapter_model.safetensors",
        metadata={"format_version": "2", "r": "16", "lora_alpha": "32"},
    )


def _read_vec(path: str) -> list[float]:
    from safetensors.torch import load_file

    p = Path(path)
    if p.is_dir():
        p = p / "adapter_model.safetensors"
    t = load_file(str(p))["delta.model.norm.weight"]
    return [float(x) for x in t.reshape(-1).tolist()]


def _install_signed_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loss model: an update improves loss in proportion to its first component (the useful
    direction); a negated update (negative first component) hurts."""

    def loss_coalition(self: Any, token_ids: list[list[int]], weighted: Any) -> LossResult:
        from teutonic_m1.contracts import LossResult as _LR

        u = 0.0
        for p, w in weighted:
            u += _read_vec(str(p))[0] * float(w)
        base = 2.0 - 0.002 * u + 0.00002 * u * u
        per = [base + 0.0001 * (sum(seq) % 7) + 0.00001 * i for i, seq in enumerate(token_ids)]
        self.calls.append(tuple(sorted((str(p), round(float(w), 12)) for p, w in weighted)))
        return _LR(mean_nll=sum(per) / len(per), n_tokens=len(per), per_seq_nll=per)

    monkeypatch.setattr(FakeWorker, "loss_coalition", loss_coalition)


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vectors: dict[int, list[float]]) -> None:
    _install_mocks(monkeypatch, len(vectors), tmp_path)
    for uid, vec in vectors.items():
        _write_vec(tmp_path / "adapters" / f"uid_{uid}", vec)
    _install_signed_loss(monkeypatch)


def _opposing(norm: float, cosine: float) -> list[float]:
    return [norm * cosine, norm * math.sqrt(max(0.0, 1.0 - cosine * cosine))]


def _calls() -> list[tuple[tuple[str, float], ...]]:
    return [c for w in FakeWorker.registry.values() for c in w.calls]


def _submission(db_path: Path, uid: int) -> Any:
    with ValidatorStateStore(db_path) as db:
        return db.get_submission(0, uid)


def test_epoch57_negation_griefing_drops_only_the_attacker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # uid 1 = honest +D (norm 60); uid 2 = negated copy, cosine -0.952, norm 60 (Epoch 57 style);
    # uids 3, 4 = other honest miners.
    honest = [60.0, 0.0]
    attacker = _opposing(60.0, -0.952)
    cos = (honest[0] * attacker[0] + honest[1] * attacker[1]) / (60.0 * math.hypot(*attacker))
    assert cos == pytest.approx(-0.952, abs=1e-6) and min(60.0, math.hypot(*attacker)) >= 25.0
    _setup(monkeypatch, tmp_path, {1: honest, 2: attacker, 3: [45.0, 5.0], 4: [50.0, -3.0]})
    result = _run(tmp_path, "grief", ["--eval-server-url", ",".join(URLS8[:4])])

    # Attacker fails standalone on its own -> never reaches the symmetric screen.
    atk = _submission(result["db"], 2)
    assert atk is None or "opposing large-norm pair" not in str(atk["rejection_reason"] or "")
    # Honest miner is NOT knocked out by the attacker.
    hon = _submission(result["db"], 1)
    assert hon is None or hon["verification_status"] != "rejected", hon
    scores = {row["uid"]: row for row in result["scores"]}
    assert 1 in scores and scores[1]["normalized_weight"] > 0.0
    assert scores.get(2, {"normalized_weight": 0.0})["normalized_weight"] == 0.0
    # Honest uid 1 entered coalition/LOO; attacker uid 2 only appeared in its own solo pass.
    loo_keys = {j["coalition_key"] for j in result["jobs"] if j["job_type"] == "loo"}
    assert any(k.startswith("left_out=1|") for k in loo_keys)
    assert not any(k.startswith("left_out=2|") for k in loo_keys)
    atk_path = str(tmp_path / "adapters" / "uid_2")
    for c in _calls():
        if any(atk_path in p for p, _ in c):
            assert len(c) == 1


def test_colluding_opposing_pair_both_passing_standalone_still_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both members carry a useful positive component plus a large opposing component, and both
    # pass standalone; cosine < -0.9 with both norms >= 25 -> cancellation.py rejects both.
    a = [8.0, 60.0]
    b = [8.0, -60.0]
    cos = (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b))
    assert cos < -0.9 and min(math.hypot(*a), math.hypot(*b)) >= 25.0
    _setup(monkeypatch, tmp_path, {1: a, 2: b, 3: [40.0, 0.0], 4: [35.0, 2.0]})
    result = _run(tmp_path, "collude", ["--eval-server-url", ",".join(URLS8[:4])])
    # Both were standalone-evaluated (the gate ran first, on all structurally valid files) ...
    assert len([j for j in result["jobs"] if j["job_type"] == "solo"]) == 4
    # ... and the post-standalone screen still rejects both symmetrically.
    for uid, peer in ((1, 2), (2, 1)):
        row = _submission(result["db"], uid)
        assert row["verification_status"] == "rejected"
        assert f"opposing large-norm pair with uid={peer}" in row["rejection_reason"]
    scores = {row["uid"]: row for row in result["scores"]}
    # Screened-out uids carry no pay (either no score row, as before, or a zeroed one).
    assert all(scores.get(u, {"normalized_weight": 0.0})["normalized_weight"] == 0.0 for u in (1, 2))
    assert scores[3]["normalized_weight"] > 0.0
    loo_keys = {j["coalition_key"] for j in result["jobs"] if j["job_type"] == "loo"}
    assert loo_keys and not any(k.startswith(("left_out=1|", "left_out=2|")) for k in loo_keys)
    assert any(k.startswith("left_out=3|") for k in loo_keys)
