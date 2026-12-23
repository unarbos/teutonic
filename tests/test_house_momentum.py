"""CPU-only tests for shadow-mode house momentum (EMA LoRA, shadow eval, burn share, isolation)."""

from __future__ import annotations

import contextlib
import inspect
import json
import queue
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import teutonic_m1.cli as cli
from teutonic_m1 import config
from teutonic_m1.contracts import LossResult
from teutonic_m1.protocol import house_momentum as hm
from teutonic_m1.protocol.adapter import parse_adapter_dir


def _make_adapter(d: Path, seed: int, rank: int = 4) -> Path:
    g = torch.Generator().manual_seed(seed)
    d.mkdir(parents=True, exist_ok=True)
    t = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": (torch.randn((rank, 24), generator=g) * 0.05).to(torch.bfloat16),
        "model.layers.0.self_attn.q_proj.lora_B.weight": (torch.randn((32, rank), generator=g) * 0.05).to(torch.bfloat16),
        "delta.model.layers.0.input_layernorm.weight": (torch.randn((24,), generator=g) * 0.01).to(torch.bfloat16),
    }
    meta = {"r": str(rank), "lora_alpha": str(float(rank)), "format_version": "2",
            "adapter_type": config.ADAPTER_TYPE_FULL_LAYER}
    save_file(t, str(d / config.ADAPTER_WEIGHTS_FILE), metadata=meta)
    return d


def _dense(root: Path) -> dict:
    parsed = parse_adapter_dir(root, device="cpu")
    out: dict = {}
    for k, (a, b, tr) in parsed.lora_pairs.items():
        d = torch.matmul(b.float(), a.float())
        out[k] = (d.T if tr else d) * parsed.scale
    for k, d in parsed.additive_deltas.items():
        out[k] = d.float()
    return out


def _close(a: dict, b: dict, tol: float = 2e-2) -> bool:
    if set(a) != set(b):
        return False
    return all(torch.allclose(a[k], b[k], atol=tol, rtol=tol) for k in a)


def test_ema_initialization_and_update(tmp_path: Path) -> None:
    a1 = _make_adapter(tmp_path / "e1a", 1)
    a2 = _make_adapter(tmp_path / "e1b", 2)
    a3 = _make_adapter(tmp_path / "e2", 3)
    work = tmp_path / "work"
    r1 = hm.update_house_momentum(work, epoch=59, merged_components=[(a1, 0.7), (a2, 0.3)], beta=0.5)
    assert r1["status"] == "initialized"
    wp = hm.momentum_weights_path(work)
    assert wp.is_file() and (wp.parent / "adapter_model.safetensors").is_file()
    st = hm.load_momentum_state(work)
    assert st["last_epoch"] == 59 and st["beta"] == 0.5 and st["source_epochs"] == [59]
    assert st["sha256"] == r1["sha256"] and st["rank"] >= 1
    d1, d2 = _dense(a1), _dense(a2)
    exp1 = {k: 0.7 * d1[k] + 0.3 * d2[k] for k in d1}
    assert _close(_dense(wp.parent), exp1)
    m60 = hm.load_momentum_for_epoch(work, 60)
    assert m60 is not None and Path(m60["path"]) == wp.parent
    assert hm.load_momentum_for_epoch(work, 59) is None
    assert hm.update_house_momentum(work, epoch=59, merged_components=[(a1, 1.0)])["status"] == "already_updated"
    r2 = hm.update_house_momentum(work, epoch=60, merged_components=[(a3, 1.0)], beta=0.5)
    assert r2["status"] == "updated"
    d3 = _dense(a3)
    exp2 = {k: 0.5 * exp1[k] + 0.5 * d3[k] for k in d3}
    assert _close(_dense(wp.parent), exp2)
    st = hm.load_momentum_state(work)
    assert st["last_epoch"] == 60 and st["source_epochs"] == [59, 60]
    before = wp.read_bytes()
    r3 = hm.update_house_momentum(work, epoch=61, merged_components=[(a3, 1.0)], applied=False)
    assert r3["status"] == "carried_forward" and wp.read_bytes() == before
    assert hm.load_momentum_state(work)["carried_forward_epochs"] == [61]


def test_momentum_rank_cap(tmp_path: Path) -> None:
    ads = [(_make_adapter(tmp_path / f"a{i}", 10 + i, rank=4), 0.5) for i in range(4)]
    r = hm.update_house_momentum(tmp_path / "w", epoch=1, merged_components=ads, rank=3)
    assert r["rank"] <= 3


def _name(p) -> str:
    s = str(p)
    return "M" if "momentum" in s else Path(s).name


class FakeClient:
    def __init__(self, pool):
        self.pool = pool

    def loss_coalition(self, seqs, adapters):
        key = tuple(sorted((_name(p), round(float(w), 6)) for p, w in adapters))
        self.pool.calls.append((key, seqs))
        if self.pool.raise_all:
            raise RuntimeError("gpu boom")
        v = self.pool.losses.get(key, 2.0)
        return LossResult(mean_nll=v, n_tokens=1, per_seq_nll=[v] * len(seqs))

    def reset_to_base(self):
        self.pool.resets += 1


class FakePool:
    def __init__(self, losses=None, n=8, raise_all=False):
        self.losses = losses or {}
        self.clients = [FakeClient(self) for _ in range(n)]
        self._q: queue.Queue = queue.Queue()
        for c in self.clients:
            self._q.put(c)
        self.calls: list = []
        self.resets = 0
        self.raise_all = raise_all

    def __len__(self):
        return len(self.clients)

    @contextlib.contextmanager
    def acquire(self):
        c = self._q.get()
        try:
            yield c
        finally:
            self._q.put(c)


SEQS = [[1, 2, 3], [4, 5]]
MOM = {"path": "/w/momentum", "last_epoch": 59, "beta": 0.5, "rank": 256, "source_epochs": [59]}
LIVE = [("/a/u1", 1, 1.0), ("/a/u2", 2, 0.5)]


def _k(*pairs):
    return tuple(sorted(pairs))


def _losses():
    L = {(): 2.10}
    for a, v in zip(hm.HOUSE_ALPHA_GRID[1:], [2.09, 2.08, 2.07, 2.075, 2.08, 2.09, 2.11]):
        L[_k(("M", a))] = v
    for a, v in zip(hm.HOUSE_ALPHA_GRID, [2.05, 2.048, 2.046, 2.047, 2.049, 2.05, 2.052, 2.06]):
        L[_k(*(([("M", a)] if a else []) + [("u1", 1.0), ("u2", 0.5)]))] = v
    L[_k(("M", 0.25), ("u2", 0.5))] = 2.050
    L[_k(("M", 0.25), ("u1", 1.0))] = 2.046
    return L


def test_shadow_house_joint_and_loo() -> None:
    pool = FakePool(_losses())
    out = hm.run_shadow_house_momentum(
        pool, SEQS, epoch=60, momentum=MOM, live_weighted=LIVE,
        base_loss=2.10, live_optimal_loss=2.05, live_marginal_gains={1: 0.03, 2: 0.01},
    )
    assert out["status"] == "ok" and out["live_unchanged"] is True
    assert out["house_alpha_0"] == 0.5 and out["house_loss"] == pytest.approx(2.07)
    assert out["house_gain"] == pytest.approx(0.03)
    assert len(out["house_curve"]) == 8 and len(out["joint_curve"]) == 8
    assert out["joint_alpha_0"] == 0.25 and out["joint_loss"] == pytest.approx(2.046)
    assert out["joint_gain_over_live"] == pytest.approx(0.004)
    assert out["house_marginal_gain"] == pytest.approx(0.004)
    loo = out["shadow_loo"]
    rows = {r["uid"]: r for r in loo["miners"]}
    assert rows[1]["shadow_marginal_gain_with_house"] == pytest.approx(0.004)
    assert rows[2]["shadow_marginal_gain_with_house"] == pytest.approx(0.0)
    assert rows[1]["live_marginal_gain"] == 0.03
    assert loo["n_live_paid_zeroed_by_house"] == 1
    assert loo["synth_house_burn_share"] == pytest.approx(0.5)
    assert all(seqs is SEQS for _k2, seqs in pool.calls)
    assert pool.resets == len(pool.calls) == 18
    json.dumps(out)


def test_shadow_skips_loo_when_house_alpha_zero() -> None:
    L = {(): 2.10}
    for a in hm.HOUSE_ALPHA_GRID[1:]:
        L[_k(("M", a))] = 2.11
        L[_k(("M", a), ("u1", 1.0), ("u2", 0.5))] = 2.06
    L[_k(("u1", 1.0), ("u2", 0.5))] = 2.05
    pool = FakePool(L)
    out = hm.run_shadow_house_momentum(pool, SEQS, epoch=60, momentum=MOM, live_weighted=LIVE,
                                       base_loss=2.10, live_optimal_loss=2.05)
    assert out["house_alpha_0"] == 0.0 and out["joint_alpha_0"] == 0.0
    assert out["shadow_loo"]["skipped_reason"] == "house_alpha_0_zero"
    assert len(pool.calls) == 16


def test_shadow_error_isolation() -> None:
    assert hm.run_shadow_house_momentum(FakePool(), SEQS, epoch=60, momentum=None, live_weighted=LIVE,
                                        base_loss=2.1, live_optimal_loss=2.0)["skipped_reason"] == "no_momentum_lora"
    out = hm.run_shadow_house_momentum(FakePool(raise_all=True), SEQS, epoch=60, momentum=MOM, live_weighted=LIVE,
                                       base_loss=2.1, live_optimal_loss=2.0)
    assert out["status"] == "error" and out["errors"]

    class Broken:
        def __len__(self):
            raise RuntimeError("no pool")

    out = hm.run_shadow_house_momentum(Broken(), SEQS, epoch=60, momentum=MOM, live_weighted=LIVE,
                                       base_loss=2.1, live_optimal_loss=2.0)
    assert out["status"] in ("skipped", "error")
    out = hm.run_shadow_house_momentum(FakePool(), None, epoch=60, momentum=MOM, live_weighted=LIVE,
                                       base_loss=2.1, live_optimal_loss=2.0)
    assert out["skipped_reason"] == "no_eval_seqs"


def test_house_burn_share_math() -> None:
    assert hm.house_burn_share(0.006, {1: 0.003, 2: 0.001}) == pytest.approx(0.6)
    assert hm.house_burn_share(0.0, {1: 0.0}) is None
    assert hm.house_burn_share(None, {1: 1.0}) is None
    assert hm.house_burn_share(-1.0, {1: 0.5}) == pytest.approx(0.0)


def test_persist_and_dashboard_attach(tmp_path: Path) -> None:
    work = tmp_path / "work"
    hm.persist_shadow_result(work, 60, {"status": "ok", "epoch": 60})
    assert (work / "published" / "epoch_0060" / "shadow_house_momentum.json").is_file()
    payload = {"epochs": [{"epoch": 59}, {"epoch": 60}], "history": []}
    hm.attach_shadow_results_to_dashboard(payload, work)
    assert payload["shadow_house_momentum"]["60"]["status"] == "ok"
    assert "shadow_house_momentum" not in payload["epochs"][0]
    assert payload["epochs"][1]["shadow_house_momentum"]["epoch"] == 60
    p2 = {"epochs": []}
    assert hm.attach_shadow_results_to_dashboard(p2, tmp_path / "none") == {"epochs": []}


def test_cli_flags_default_enabled() -> None:
    parser = cli._build_validator_parser()
    base = ["run-epoch", "--epoch", "1", "--base-checkpoint", "/b", "--work-dir", "/w",
            "--eval-server-url", "http://x"]
    ns = parser.parse_args(base)
    assert ns.shadow_house_momentum is True and ns.house_momentum_beta == 0.5 and ns.house_momentum_rank == 256
    assert parser.parse_args(base + ["--no-shadow-house-momentum"]).shadow_house_momentum is False
    assert hm.shadow_house_momentum_enabled({"TEUTONIC_SHADOW_HOUSE_MOMENTUM": "0"}) is False
    assert hm.shadow_house_momentum_enabled({}) is True


def test_cli_wires_shadow_failure_isolated_and_publication() -> None:
    src = Path(cli.__file__).read_text(encoding="utf-8")
    assert "run_shadow_house_momentum(" in src
    assert "shadow house-momentum eval failed" in src
    assert "house momentum update failed" in src
    assert 'shadow_house_momentum=locals().get("shadow_house_momentum")' in src
    from teutonic_m1.storage import publication
    assert "shadow_house_momentum" in inspect.signature(publication.build_epoch_publication).parameters
    i_shadow = src.index("Shadow-only house momentum pass")
    i_close = src.index("pool.close()", i_shadow)
    assert i_shadow < i_close  # shadow eval runs while the eval pool is still open
