"""Comprehensive tests for SN3 Teutonic Run 10 (Exact Paired LOO Contribution-Weighted Merge)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1.sync import loo
from teutonic_m1.sync.llms_run6 import render_run6_llms_txt
from teutonic_m1.sync.state_db import SyncStateDB, compute_credit
from teutonic_m1.sync.updates import apply_merged_updates_from_fp32_base, apply_update
from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.sync.validator import SyncResidualValidator, compute_sync_decayed_weights


def _tiny_cfg():
    return get_config("tiny")

_TINY_SPECS = [(n, tuple(s)) for n, s, _ in _iter_parameter_specs(get_config("tiny"))]
_TINY_2D_NAME, _TINY_2D_SHAPE = next((n, s) for n, s in _TINY_SPECS if n.endswith("down_proj.weight") and len(s) == 2)
_TINY_2D_PREFIX = _TINY_2D_NAME.removesuffix(".weight")
_TINY_1D_NAME, _TINY_1D_SHAPE = next((n, s) for n, s in _TINY_SPECS if n.endswith("input_layernorm.weight") and len(s) == 1)


def _write_lora_safetensors(
    path: Path,
    *,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    direct: torch.Tensor | None = None,
    lora_alpha: float = 1.0,
    rank: int | None = None,
    target_prefix: str = _TINY_2D_PREFIX,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    r = int(rank if rank is not None else a_mat.shape[0])
    tensors = {
        f"base_model.model.{target_prefix}.lora_A.weight": a_mat.to(dtype=dtype).contiguous(),
        f"base_model.model.{target_prefix}.lora_B.weight": b_mat.to(dtype=dtype).contiguous(),
    }
    if direct is not None:
        tensors[_TINY_1D_NAME] = direct.to(dtype=dtype).contiguous()
    save_file(
        tensors,
        str(path),
        metadata={"r": str(r), "lora_alpha": str(lora_alpha)},
    )
    return path


# ---------------------------------------------------------------------------
# 1. Pure LOO scoring tests: single, zero, weak vs strong, duplicate, all-zero, nonfinite
# ---------------------------------------------------------------------------


def test_run10_single_miner():
    base = np.full(16, 4.0, dtype=np.float64)
    full = np.full(16, 3.90, dtype=np.float64)  # constant gain +0.10, SE=0

    def fake_eval(jobs, alpha):
        assert alpha == 1.0
        # For N=1, only full mask (1) is evaluated; without_0 == base!
        assert len(jobs) == 1
        assert jobs[0] == [("p0.safetensors", 1.0)]
        return [full.tolist()]

    res = loo.evaluate_run10_loo(
        ["p0.safetensors"],
        seed=42,
        base_loss_a=base,
        eval_subsets=fake_eval,
        uids=[101],
        seq_ids_a=list(range(16)),
    )
    assert math.isclose(res.mean_g[0], 0.10, abs_tol=1e-12)
    assert math.isclose(res.se_g[0], 0.0, abs_tol=1e-12)
    assert math.isclose(res.s[0], 0.10, abs_tol=1e-12)
    # sum(s) = 0.10 >= 0.05 -> w_0 = 0.10 / 0.10 = 1.0
    assert math.isclose(res.w[0], 1.0, abs_tol=1e-12)
    assert res.audit["schema"] == "run10_split_a_loo_v2"
    assert res.audit["coalition_rule"] == "fixed_denominator_1_over_n"
    assert res.audit["seq_ids_a"] == list(range(16))


def test_run10_zero_and_all_zero_hold():
    # Zero / noisy miner whose mean - 2*SE <= 0 gets s=0, w=0.
    rng = np.random.default_rng(7)
    full = np.full(64, 3.5, dtype=np.float64)
    # Miner 0: zero mean, noisy
    without_0 = full + rng.normal(0.0, 0.02, size=64)
    without_0 -= (without_0.mean() - full.mean())
    # Miner 1: strictly harmful (without_1 has lower loss than full)
    without_1 = full - 0.05

    res = loo.score_run10_loo(full, [without_0, without_1], uids=[10, 20], base_loss_a=full + 0.01)
    assert np.all(res.s == 0.0)
    assert np.all(res.w == 0.0)


def test_run10_weak_vs_strong_floor_and_normalization():
    n_seqs = 64
    full = np.full(n_seqs, 3.0, dtype=np.float64)
    # Case A: sum(s) < 0.05 -> floor 0.05 applies, sum(w) < 1.0
    res_floor = loo.score_run10_loo(
        full,
        [full + 0.005, full + 0.020],
        uids=[1, 2],
    )
    assert math.isclose(res_floor.s[0], 0.005, abs_tol=1e-12)
    assert math.isclose(res_floor.s[1], 0.020, abs_tol=1e-12)
    assert math.isclose(res_floor.w[0], 0.005 / 0.05, abs_tol=1e-12)
    assert math.isclose(res_floor.w[1], 0.020 / 0.05, abs_tol=1e-12)
    assert res_floor.w.sum() < 1.0

    # Case B: sum(s) >= 0.05 -> normalized to sum(w) == 1.0, strong > weak
    res_norm = loo.score_run10_loo(
        full,
        [full + 0.02, full + 0.08],
        uids=[1, 2],
    )
    assert math.isclose(res_norm.w[0], 0.2, abs_tol=1e-12)
    assert math.isclose(res_norm.w[1], 0.8, abs_tol=1e-12)
    assert math.isclose(float(res_norm.w.sum()), 1.0, abs_tol=1e-12)


def test_run10_duplicate_redundant_pure_loo_math():
    # If two identical updates both entered LOO (identical average when removing either),
    # without_0 == full and without_1 == full, so both get g=0, s=0, w=0.
    full = np.full(32, 3.2, dtype=np.float64)
    res = loo.score_run10_loo(full, [full.copy(), full.copy()], uids=[11, 12])
    assert np.allclose(res.mean_g, 0.0)
    assert np.all(res.w == 0.0)


def test_run10_nonfinite_raises_deterministic_error():
    base = np.full(16, 3.5, dtype=np.float64)
    bad = base.copy()
    bad[3] = float("nan")

    def fake_eval(jobs, alpha):
        return [bad.tolist()]

    with pytest.raises(loo.NonFiniteLooLossError):
        loo.evaluate_run10_loo(["p0.safetensors"], seed=1, base_loss_a=base, eval_subsets=fake_eval, uids=[5])


# ---------------------------------------------------------------------------
# 2. Pre-LOO screening: effective duplicates (incl. LoRA rescaling) & opposing/cancelling updates
# ---------------------------------------------------------------------------


def test_run10_screen_effective_duplicate_rescaled_lora(tmp_path: Path):
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    a = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    # Miner 10 commits first at (block=100, idx=1)
    p1 = _write_lora_safetensors(tmp_path / "u10.safetensors", a_mat=a, b_mat=b, lora_alpha=4.0, rank=4)
    # Miner 20 rescales (2*B, 0.5*A) -> different bytes & sha256, identical effective dW = B @ A!
    p2 = _write_lora_safetensors(tmp_path / "u20.safetensors", a_mat=a * 0.5, b_mat=b * 2.0, lora_alpha=4.0, rank=4)
    # Miner 30 submits genuinely distinct update
    a3 = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b3 = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    p3 = _write_lora_safetensors(tmp_path / "u30.safetensors", a_mat=a3, b_mat=b3, lora_alpha=4.0, rank=4)

    # Pass in reverse order to confirm commit_orders enforces earliest-commit-wins!
    rejected = loo.screen_run10_submissions(
        [p2, p1, p3],
        [20, 10, 30],
        cfg,
        commit_orders=[(100, 5), (100, 1), (100, 9)],
    )
    assert set(rejected.keys()) == {0}
    assert "duplicate_effective_update" in rejected[0]
    assert "uid=10" in rejected[0]


def test_run10_screen_scaled_copy_is_duplicate(tmp_path: Path):
    cfg = _tiny_cfg()
    torch.manual_seed(3)
    a = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    p1 = _write_lora_safetensors(tmp_path / "s10.safetensors", a_mat=a, b_mat=b, lora_alpha=4.0, rank=4)
    # 0.93x and 0.5x copies of the same dW: far apart in L2, identical direction.
    p2 = _write_lora_safetensors(tmp_path / "s20.safetensors", a_mat=a, b_mat=b * 0.93, lora_alpha=4.0, rank=4)
    p3 = _write_lora_safetensors(tmp_path / "s30.safetensors", a_mat=a * 0.5, b_mat=b, lora_alpha=4.0, rank=4)
    a4 = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b4 = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    p4 = _write_lora_safetensors(tmp_path / "s40.safetensors", a_mat=a4, b_mat=b4, lora_alpha=4.0, rank=4)
    rejected = loo.screen_run10_submissions(
        [p3, p2, p1, p4],
        [30, 20, 10, 40],
        cfg,
        commit_orders=[(100, 9), (100, 5), (100, 1), (100, 12)],
    )
    assert set(rejected.keys()) == {0, 1}
    assert all("duplicate_effective_update" in r and "uid=10" in r for r in rejected.values())


def test_run10_screen_partial_copy_is_duplicate(tmp_path: Path):
    cfg = _tiny_cfg()
    torch.manual_seed(5)
    a = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    p1 = _write_lora_safetensors(tmp_path / "c10.safetensors", a_mat=a, b_mat=b, lora_alpha=4.0, rank=4)
    # Copy plus a smaller independent component: cosine between 0.9 and 0.99.
    a2 = torch.cat([a, torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1], dim=0)
    b2 = torch.cat([b, torch.randn(_TINY_2D_SHAPE[0], 4) * 0.03], dim=1)
    p2 = _write_lora_safetensors(tmp_path / "c20.safetensors", a_mat=a2, b_mat=b2, lora_alpha=8.0, rank=8)
    a3 = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b3 = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    p3 = _write_lora_safetensors(tmp_path / "c30.safetensors", a_mat=a3, b_mat=b3, lora_alpha=4.0, rank=4)
    gram = loo.compute_effective_gram([p1, p2, p3], cfg)
    cos12 = gram[0, 1] / math.sqrt(gram[0, 0] * gram[1, 1])
    assert 0.9 <= cos12 < 0.99
    rejected = loo.screen_run10_submissions(
        [p2, p1, p3], [20, 10, 30], cfg, commit_orders=[(100, 5), (100, 1), (100, 9)]
    )
    assert set(rejected.keys()) == {0}
    assert "duplicate_effective_update" in rejected[0] and "uid=10" in rejected[0]


def test_run10_screen_opposing_pairs_and_groups(tmp_path: Path):
    cfg = _tiny_cfg()
    torch.manual_seed(1)
    a = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.2
    b = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.2
    # 1. Exact cancelling pair: dW_1 = -dW_0 -> both rejected
    p0 = _write_lora_safetensors(tmp_path / "c0.safetensors", a_mat=a, b_mat=b, lora_alpha=4.0, rank=4)
    p1 = _write_lora_safetensors(tmp_path / "c1.safetensors", a_mat=a, b_mat=-b, lora_alpha=4.0, rank=4)
    # Legitimate bystander
    a_legit = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.2
    b_legit = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.2
    p2 = _write_lora_safetensors(tmp_path / "legit.safetensors", a_mat=a_legit, b_mat=b_legit, lora_alpha=4.0, rank=4)

    rej_pair = loo.screen_run10_submissions([p0, p1, p2], [1, 2, 3], cfg)
    assert set(rej_pair.keys()) == {0, 1}
    assert "cancelling update" in rej_pair[0]
    assert "cancelling update" in rej_pair[1]

    # 2. Scale-aware opposing large-norm pair (residual > 0.01, cosine < -0.9, min_norm >= 25.0) -> both rejected
    u = torch.zeros(4, _TINY_2D_SHAPE[1])
    u[0, 0] = 1.0
    v = torch.zeros(_TINY_2D_SHAPE[0], 4)
    v[0, 0] = 40.0  # norm = 40
    v_opp = torch.zeros(_TINY_2D_SHAPE[0], 4)
    v_opp[0, 0] = -30.0  # norm = 30, cosine = -1.0, residual = (40-30)^2/(40^2+30^2) = 100/2500 = 0.04 > 0.01!
    pl0 = _write_lora_safetensors(tmp_path / "l0.safetensors", a_mat=u, b_mat=v, lora_alpha=4.0, rank=4)
    pl1 = _write_lora_safetensors(tmp_path / "l1.safetensors", a_mat=u, b_mat=v_opp, lora_alpha=4.0, rank=4)
    rej_large = loo.screen_run10_submissions([pl0, pl1], [10, 11], cfg)
    assert set(rej_large.keys()) == {0, 1}
    assert "opposing large-norm pair" in rej_large[0]

    # 3. Small-norm opposing pair with residual > 0.01 (min_norm < 25.0) -> NOT rejected (prevents griefing)
    v_small = torch.zeros(_TINY_2D_SHAPE[0], 4)
    v_small[0, 0] = 5.0
    v_small_opp = torch.zeros(_TINY_2D_SHAPE[0], 4)
    v_small_opp[0, 0] = -3.0  # residual = 4/34 = 0.117 > 0.01, min_norm = 3 < 25
    ps0 = _write_lora_safetensors(tmp_path / "s0.safetensors", a_mat=u, b_mat=v_small, lora_alpha=4.0, rank=4)
    ps1 = _write_lora_safetensors(tmp_path / "s1.safetensors", a_mat=u, b_mat=v_small_opp, lora_alpha=4.0, rank=4)
    assert loo.screen_run10_submissions([ps0, ps1], [20, 21], cfg) == {}

    # 4. Cancelling group of 3: dW_a + dW_b + dW_c == 0 (pairwise residual > 0.01) -> all 3 rejected
    a_g = torch.zeros(4, _TINY_2D_SHAPE[1])
    a_g[0, 0] = 1.0
    a_g[1, 1] = 1.0
    b_g0 = torch.zeros(_TINY_2D_SHAPE[0], 4)
    b_g0[0, 0] = 2.0
    b_g1 = torch.zeros(_TINY_2D_SHAPE[0], 4)
    b_g1[0, 0] = -1.0
    b_g1[0, 1] = math.sqrt(3.0)
    b_g2 = torch.zeros(_TINY_2D_SHAPE[0], 4)
    b_g2[0, 0] = -1.0
    b_g2[0, 1] = -math.sqrt(3.0)
    pg0 = _write_lora_safetensors(tmp_path / "g0.safetensors", a_mat=a_g, b_mat=b_g0, lora_alpha=4.0, rank=4)
    pg1 = _write_lora_safetensors(tmp_path / "g1.safetensors", a_mat=a_g, b_mat=b_g1, lora_alpha=4.0, rank=4)
    pg2 = _write_lora_safetensors(tmp_path / "g2.safetensors", a_mat=a_g, b_mat=b_g2, lora_alpha=4.0, rank=4)
    rej_grp = loo.screen_run10_submissions([pg0, pg1, pg2, p2], [30, 31, 32, 33], cfg)
    assert set(rej_grp.keys()) == {0, 1, 2}
    assert all("cancelling group" in rej_grp[i] for i in (0, 1, 2))


# ---------------------------------------------------------------------------
# 3. Trial / commit FP32->BF16 bit-identity (both LoRA & direct weights)
# ---------------------------------------------------------------------------


def test_run10_trial_commit_bit_identity(tmp_path: Path):
    cfg = _tiny_cfg()
    # Reproduce Codex's 1.0 + 0.003 + 0.003 -> 1.0078125 case on BOTH LoRA and direct weights!
    a1 = torch.zeros(1, _TINY_2D_SHAPE[1])
    a1[0, 0] = 1.0
    b1 = torch.zeros(_TINY_2D_SHAPE[0], 1)
    b1[0, 0] = 0.003
    d1 = torch.full((_TINY_1D_SHAPE[0],), 0.003)

    p1 = _write_lora_safetensors(tmp_path / "t1.safetensors", a_mat=a1, b_mat=b1, direct=d1, lora_alpha=1.0, rank=1)
    p2 = _write_lora_safetensors(tmp_path / "t2.safetensors", a_mat=a1, b_mat=b1, direct=d1, lora_alpha=1.0, rank=1)

    fp32_base_trial = {
        _TINY_2D_NAME: torch.ones(_TINY_2D_SHAPE[0], _TINY_2D_SHAPE[1], dtype=torch.float32),
        _TINY_1D_NAME: torch.ones(_TINY_1D_SHAPE[0], dtype=torch.float32),
    }
    bf16_trial = {k: v.to(torch.bfloat16) for k, v in fp32_base_trial.items()}
    apply_merged_updates_from_fp32_base(
        [(p1, 1.0), (p2, 1.0)],
        fp32_base_trial,
        bf16_trial,
        cfg,
        alpha=1.0,
    )

    # Commit path: accumulate into fp32_base, then cast once to bf16
    fp32_base_commit = {k: v.clone() for k, v in fp32_base_trial.items()}
    apply_update(p1, fp32_base_commit, cfg, alpha=1.0)
    apply_update(p2, fp32_base_commit, cfg, alpha=1.0)
    bf16_commit = {k: v.to(torch.bfloat16) for k, v in fp32_base_commit.items()}

    for name in bf16_trial:
        assert torch.equal(bf16_trial[name].view(torch.uint16), bf16_commit[name].view(torch.uint16)), (
            f"Bit mismatch on {name}"
        )
    # Verify the combined +0.006 delta actually moved BF16 past 1.0 (to 1.0078125), unlike sequential BF16 rounding!
    assert float(bf16_trial[_TINY_2D_NAME][0, 0]) == pytest.approx(1.0078125)
    assert float(bf16_trial[_TINY_1D_NAME][0]) == pytest.approx(1.0078125)


# ---------------------------------------------------------------------------
# 4. Runs 5-9 carryover into Run 10
# ---------------------------------------------------------------------------


def test_run10_carryover_from_run9(tmp_path: Path):
    run9_db_path = tmp_path / "run9.db"
    run10_db_path = tmp_path / "run10.db"
    db9 = SyncStateDB(run9_db_path)
    # Seed Run 5-8 carryover + a published Run 9 epoch
    db9.open_epoch(
        epoch=0,
        open_block=9825000,
        close_block=9825150,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir="/tmp/gen",
    )
    db9.insert_submission(
        epoch=0,
        block_number=9825050,
        extrinsic_index=1,
        uid=1289,
        hotkey="hk_1289",
        sha256_hex="aa" * 32,
        object_key="submissions/u1289.safetensors",
        commit_timestamp_utc="2026-12-29T00:00:00Z",
    )
    db9.update_submission(0, 9825050, 1, status="accepted", credit=0.6, delta_loss_b=0.05, se_b=0.002)
    db9.update_epoch(0, status="published")
    db9.close()

    db10 = SyncStateDB(run10_db_path)
    n_imp = db10.import_sync_carryover(run9_db_path)
    assert n_imp >= 1
    events = db10.get_all_pay_events()
    assert any(e["hotkey"] == "hk_1289" and math.isclose(e["credit"], 0.6) for e in events)
    scores, weights = compute_sync_decayed_weights(events, {"hk_1289": 1289}, current_block=9825150)
    assert math.isclose(scores["hk_1289"], 0.6, rel_tol=1e-6)
    assert math.isclose(weights[1289], 1.0, rel_tol=1e-6)
    db10.close()


# ---------------------------------------------------------------------------
# 5. llms.txt renderer for Run 10
# ---------------------------------------------------------------------------


def test_run10_llms_txt():
    txt = render_run6_llms_txt(updated_utc="2026-12-29T14:00:00Z", current_epoch=0, open_block=9829000, close_block=9829150, base_checkpoint_prefix="checkpoints/mech1/epoch_0000", run_id="run-0010")
    assert "run-0010" in txt
    assert "Exact Paired LOO" in txt
    assert "1024" in txt
    assert "64" in txt
    assert "2048" in txt
    assert "removing Banzhaf, Fisher" in txt
    assert "Runs 5-9" in txt
    assert "seq_ids_a" in txt
    assert "cancelling pairs" in txt.lower()
    assert "duplicate" in txt.lower()


# ---------------------------------------------------------------------------
# 6. End-to-end SyncResidualValidator Run 10 epoch (normal, all-zero hold, nonfinite, check_loo.py)
# ---------------------------------------------------------------------------


class _FakeEvalPool:
    def sample_batch(self, *, seed, epoch, batch_idx, n_seqs, seq_len):
        rows = [[1, 2, 3, 4] for _ in range(n_seqs)]
        ids = [batch_idx * 100000 + i for i in range(n_seqs)]
        return rows, ids


class _FakeChain:
    def __init__(self, block=9830000):
        self._block = block

    def current_block(self):
        return self._block

    def get_block_hash(self, blk):
        return "0x" + f"{blk:064x}"

    def fetch_metagraph(self, force=False):
        return SimpleNamespace(hotkeys={10: "hk10", 20: "hk20", 30: "hk30"}, hotkey_to_uid={"hk10": 10, "hk20": 20, "hk30": 30})


class _FakePublicStore:
    def __init__(self):
        self.jsons = {}
        self.files = {}

    def get_json(self, key):
        return self.jsons.get(key)

    def upload_file(self, path, key, **kwargs):
        self.files[key] = Path(path).read_bytes()


class _FakeR2Pub:
    def __init__(self):
        self.public_store = _FakePublicStore()

    def publish_json(self, key, payload):
        self.public_store.jsons[key] = payload


def _make_run10_validator(tmp_path: Path, gpu_pool):
    gen_dir = tmp_path / "genesis"
    gen_dir.mkdir(exist_ok=True)
    with patch("teutonic_m1.sync.validator.EvalPoolReader", return_value=_FakeEvalPool()), \
         patch("teutonic_m1.sync.validator._load_tokenizer", return_value=None):
        v = SyncResidualValidator(
            work_dir=tmp_path / "work",
            scale="tiny",
            genesis_dir=gen_dir,
            eval_pool_dir=tmp_path / "pool",
            chain_client=_FakeChain(),
            r2_pub=_FakeR2Pub(),
            site_pub=None,
            keypair=None,
            run_id="run-0010",
            genesis_checkpoint_prefix="checkpoints/mech1/epoch_0000",
            submission_window_blocks=150,
            num_gpus=2,
            enable_live_weights=False,
        )
    v.gpu_pool = gpu_pool
    v._upload_checkpoint_dir = lambda local_dir, prefix: "deadbeef" * 8
    return v


def _shard_env(monkeypatch, flags):
    for name in ("TEUTONIC_RUN10_SHARD_EVAL", "TEUTONIC_RUN10_SHARD_CANDIDATE", "TEUTONIC_RUN10_SHARD_LOO"):
        monkeypatch.delenv(name, raising=False)
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    both = flags.get("TEUTONIC_RUN10_SHARD_EVAL") == "1"
    return (
        both or flags.get("TEUTONIC_RUN10_SHARD_CANDIDATE") == "1",
        both or flags.get("TEUTONIC_RUN10_SHARD_LOO") == "1",
    )


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"TEUTONIC_RUN10_SHARD_EVAL": "1"},
        {"TEUTONIC_RUN10_SHARD_CANDIDATE": "1"},
        {"TEUTONIC_RUN10_SHARD_LOO": "1"},
        {"TEUTONIC_RUN10_SHARD_CANDIDATE": "1", "TEUTONIC_RUN10_SHARD_LOO": "1"},
        {"TEUTONIC_RUN10_SHARD_EVAL": "0", "TEUTONIC_RUN10_SHARD_CANDIDATE": "0", "TEUTONIC_RUN10_SHARD_LOO": "0"},
    ],
    ids=["default_off", "fallback_both", "candidate_only", "loo_only", "candidate_and_loo", "explicit_off"],
)
def test_run10_validator_end_to_end_and_checker(tmp_path: Path, monkeypatch, flags):
    want_candidate, want_loo = _shard_env(monkeypatch, flags)
    torch.manual_seed(99)
    a10 = torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1
    b10 = torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1
    p10 = _write_lora_safetensors(tmp_path / "m10.safetensors", a_mat=a10, b_mat=b10, lora_alpha=4.0, rank=4)
    p20 = _write_lora_safetensors(
        tmp_path / "m20.safetensors",
        a_mat=torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1,
        lora_alpha=4.0,
        rank=4,
    )
    # Rescaled duplicate of p10 -> must be screened out before LOO!
    p30 = _write_lora_safetensors(tmp_path / "m30.safetensors", a_mat=a10 * 0.25, b_mat=b10 * 4.0, lora_alpha=4.0, rank=4)

    class _MockGpuPool:
        def __init__(self):
            self.committed = None

        def eval_base_parallel(self, seqs_a, seqs_b):
            assert len(seqs_a) == loo.RUN10_EVAL_SEQS
            assert len(seqs_b) == loo.RUN10_SPLIT_B_SEQS
            return {
                "loss_a": 4.0,
                "per_seq_a": [4.0] * len(seqs_a),
                "per_tok_a": [],
                "loss_b": 4.1,
                "per_seq_b": [4.1] * len(seqs_b),
                "tokens_b": len(seqs_b) * 3,
                "seconds": 1.0,
            }

        def eval_subsets_parallel(self, jobs, alpha, seqs_a):
            assert alpha == 1.0
            assert len(jobs) == 3
            # jobs[0] = full (u10, u20), jobs[1] = without u10 (u20 only), jobs[2] = without u20 (u10 only)
            return [
                [3.85] * len(seqs_a),
                [3.93] * len(seqs_a),
                [3.87] * len(seqs_a),
            ]

        def eval_loo_parallel(self, jobs, alpha, seqs_a):
            assert want_loo
            return self.eval_subsets_parallel(jobs, alpha, seqs_a)

        def eval_candidate_parallel(self, weighted_paths, seqs_a, seqs_b):
            assert want_candidate
            assert [w for _, w in weighted_paths] == pytest.approx([.8, .2])
            return {"per_seq_a": [3.82] * len(seqs_a), "loss_a": 3.82,
                    "per_seq_b": [3.95] * len(seqs_b), "loss_b": 3.95}

        def eval_merged_trials_parallel(self, weighted_paths, alphas, seqs_b):
            assert not want_candidate
            vec = [3.95] * len(seqs_b)
            return [(1.0, {"gpu_id": 0, "mean_loss": 3.95, "per_seq": vec})]

        def eval_loaded(self, gpu_id, seqs_a):
            vec = [3.82] * len(seqs_a)
            return {"gpu_id": gpu_id, "mean_loss": 3.82, "per_seq": vec}

        def commit_merged_all(self, weighted_paths, alpha):
            self.committed = (list(weighted_paths), float(alpha))

        def save_checkpoint(self, out_dir, **kwargs):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            return {"checkpoint_sha256": "deadbeef" * 8}

    pool = _MockGpuPool()
    v = _make_run10_validator(tmp_path, pool)
    ep = v.db.open_epoch(
        epoch=0,
        open_block=9829850,
        close_block=9830000,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    for uid, hk, blk, idx, path in [
        (10, "hk10", 9829900, 1, p10),
        (20, "hk20", 9829910, 1, p20),
        (30, "hk30", 9829920, 1, p30),
    ]:
        v.db.insert_submission(
            epoch=0,
            block_number=blk,
            extrinsic_index=idx,
            uid=uid,
            hotkey=hk,
            sha256_hex=f"{uid:064x}",
            object_key=f"submissions/u{uid}.safetensors",
            commit_timestamp_utc="2026-12-29T00:00:00Z",
        )
        v.db.update_submission(0, blk, idx, status="valid", local_path=str(path))

    v._publish_runs_index(9829850, "2026-12-29T00:00:00Z")
    v._publish_latest_manifest(ep, 9829850)
    v._evaluate_and_close_epoch(ep, 9830001)

    assert pool.committed is not None
    latest = v.r2_pub.public_store.jsons["sync/run-0010/latest.json"]
    assert latest["run_id"] == "run-0010"
    assert latest["eval"]["method"] == "loo_contribution_weighted_lora_merge"
    assert latest["eval"]["split_a_seqs"] == 1024
    assert latest["eval"]["split_a_seq_len"] == 1024
    assert latest["eval"]["split_b_seqs"] == 64
    assert latest["eval"]["split_b_seq_len"] == 2048
    assert latest["eval"]["banzhaf"] is False
    assert latest["eval"]["fisher"] is False

    jsonl_bytes = v.r2_pub.public_store.files["sync/run-0010/epochs.jsonl"]
    rec = json.loads(jsonl_bytes.decode("utf-8").splitlines()[0])
    assert "loo" in rec
    assert "banzhaf" not in rec
    assert rec["loo"]["schema"] == "run10_split_a_loo_v2"
    assert rec["loo"]["coalition_rule"] == "fixed_denominator_1_over_n"
    assert latest["eval"]["coalition_rule"] == "fixed_denominator_1_over_n"
    assert latest["eval"]["loo_schema"] == "run10_split_a_loo_v2"
    assert v.db.get_meta("loo_v2:0") is not None
    assert v.db.get_meta("loo:0") is None
    assert len(rec["loo"]["seq_ids_a"]) == 1024
    assert len(rec["loo"]["seq_ids_b"]) == 64
    assert "30" in rec["loo"]["screened_out"]
    subs_by_uid = {s["uid"]: s for s in rec["submissions"]}
    assert subs_by_uid[30]["status"] == "screened_out"
    assert subs_by_uid[30]["credit"] == 0.0
    assert math.isclose(subs_by_uid[10]["credit"], 0.8, abs_tol=1e-9)
    assert math.isclose(subs_by_uid[20]["credit"], 0.2, abs_tol=1e-9)

    assert p10.is_file() and p20.is_file()
    assert not p30.exists()
    assert {(u, path) for _, u, path in v._previous_duplicate_references(1)} == {
        (10, str(p10)), (20, str(p20))
    }

    dash_dir = Path("/workspace/teutonic-dashboard-v4")
    if (dash_dir / "check_loo.py").is_file():
        sys.path.insert(0, str(dash_dir))
        import check_loo
        msg = check_loo.verify_run10(rec)
        assert "verified" in msg


def test_run10_validator_nonfinite_coalition_advances_epoch(tmp_path: Path):
    p10 = _write_lora_safetensors(
        tmp_path / "nf10.safetensors",
        a_mat=torch.randn(4, _TINY_2D_SHAPE[1]) * 0.1,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], 4) * 0.1,
        lora_alpha=4.0,
        rank=4,
    )

    class _NaNGpuPool:
        def eval_base_parallel(self, seqs_a, seqs_b):
            return {
                "loss_a": 4.0,
                "per_seq_a": [4.0] * len(seqs_a),
                "per_tok_a": [],
                "loss_b": 4.1,
                "per_seq_b": [4.1] * len(seqs_b),
                "tokens_b": len(seqs_b) * 3,
                "seconds": 1.0,
            }

        def eval_subsets_parallel(self, jobs, alpha, seqs_a):
            return [[float("nan")] * len(seqs_a)]

        eval_loo_parallel = eval_subsets_parallel

    v = _make_run10_validator(tmp_path, _NaNGpuPool())
    ep = v.db.open_epoch(
        epoch=0,
        open_block=9829850,
        close_block=9830000,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    v.db.insert_submission(
        epoch=0,
        block_number=9829900,
        extrinsic_index=1,
        uid=10,
        hotkey="hk10",
        sha256_hex="11" * 32,
        object_key="submissions/u10.safetensors",
        commit_timestamp_utc="2026-12-29T00:00:00Z",
    )
    v.db.update_submission(0, 9829900, 1, status="valid", local_path=str(p10))

    next_ep = v._evaluate_and_close_epoch(ep, 9830001)
    assert next_ep["epoch"] == 1
    rec = json.loads(v.r2_pub.public_store.files["sync/run-0010/epochs.jsonl"].decode("utf-8").splitlines()[0])
    assert rec["hold_reason"] == "nonfinite_coalition_loss"
    assert rec["accepted_submissions"] == 0
    assert rec["submissions"][0]["credit"] == 0.0


def test_run10_fixed_denominator_job_weights():
    """Verify evaluate_run10_loo uses fixed 1/N on full and all without_i survivors."""
    base = np.full(16, 4.0, dtype=np.float64)
    seen_jobs = []

    def fake_eval(jobs, alpha):
        assert alpha == 1.0
        seen_jobs.extend(jobs)
        return [[3.5] * 16] + [[3.6] * 16 for _ in range(len(jobs) - 1)]

    paths = ["p0.safetensors", "p1.safetensors", "p2.safetensors", "p3.safetensors"]
    res = loo.evaluate_run10_loo(
        paths,
        seed=7,
        base_loss_a=base,
        eval_subsets=fake_eval,
        uids=[1, 2, 3, 4],
    )
    assert len(seen_jobs) == 5
    assert seen_jobs[0] == [(p, 0.25) for p in paths]
    for i in range(4):
        expected = [(paths[j], 0.25) for j in range(4) if j != i]
        assert seen_jobs[1 + i] == expected
    assert res.audit["schema"] == "run10_split_a_loo_v2"
    assert res.audit["coalition_rule"] == "fixed_denominator_1_over_n"
    assert np.allclose(res.w, 0.25)


def test_run10_diverse_directions_old_rule_all_negative_new_rule_positive():
    """Diverse orthogonal updates: old 1/(N-1) LOO gives all g_i < 0 (s=0, w=0),
    whereas fixed 1/N LOO gives all g_i > 0 (positive s and w).
    """
    n = 7
    n_seqs = 64
    # For N orthogonal updates of norm a:
    #   ||full||_2           = a / sqrt(N)
    #   ||without_i (1/(N-1))||_2 = a / sqrt(N - 1) > ||full||_2  (larger step!)
    #   ||without_i (1/N)||_2     = a * sqrt(N - 1) / N < ||full||_2
    # On a loss decreasing with ||x||_2 (as in early-epoch descent from genesis),
    # old 1/(N-1) makes every omission beat full (all g_i < 0), while fixed 1/N
    # scores every miner positive (all g_i > 0).
    rng = np.random.default_rng(123)
    offsets = 10.0 + rng.normal(0.0, 0.1, size=n_seqs)
    slopes = 4.0 + rng.normal(0.0, 0.05, size=n_seqs)
    deltas = np.eye(n, dtype=np.float64) * 1.5

    def eval_point(x: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(x))
        return offsets - slopes * norm + 0.5 * (norm * norm)

    base_vec = eval_point(np.zeros(n))
    full_x = np.sum(deltas, axis=0) / n
    full_vec = eval_point(full_x)

    # Old 1/(N-1) rule:
    old_without = [eval_point((np.sum(deltas, axis=0) - deltas[i]) / (n - 1)) for i in range(n)]
    old_res = loo.score_run10_loo(full_vec, old_without, uids=list(range(n)), base_loss_a=base_vec)
    assert np.all(old_res.mean_g < 0.0), f"expected all negative under old rule, got {old_res.mean_g}"
    assert np.all(old_res.s == 0.0)
    assert np.all(old_res.w == 0.0)

    # New fixed 1/N rule via evaluate_run10_loo:
    paths = [f"m{i}.safetensors" for i in range(n)]
    delta_by_path = {paths[i]: deltas[i] for i in range(n)}

    def eval_jobs(jobs, alpha):
        out = []
        for job in jobs:
            x = np.zeros(n, dtype=np.float64)
            for p, coef in job:
                x += (alpha * coef) * delta_by_path[p]
            out.append(eval_point(x).tolist())
        return out

    new_res = loo.evaluate_run10_loo(
        paths,
        seed=99,
        base_loss_a=base_vec,
        eval_subsets=eval_jobs,
        uids=list(range(n)),
    )
    assert np.all(new_res.mean_g > 0.0), f"expected all positive under fixed 1/N rule, got {new_res.mean_g}"
    assert np.all(new_res.s > 0.0)
    assert np.all(new_res.w > 0.0)
    assert math.isclose(float(new_res.w.sum()), 1.0, abs_tol=1e-12)


def test_run10_historical_v1_epoch_keeps_v1_credit_rule(tmp_path: Path):
    """Historical epochs with only an archived v1 audit keep the v1 credit_rule label."""
    v = _make_run10_validator(tmp_path, gpu_pool=None)
    v.db.open_epoch(
        epoch=0,
        open_block=9829000,
        close_block=9829150,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    v.db.update_epoch(0, status="published")
    v.db.set_meta(
        "loo:0",
        json.dumps({"schema": "run10_split_a_loo_v1", "coalition_rule": "uniform_average_1_over_size"}),
    )

    v.db.open_epoch(
        epoch=1,
        open_block=9829150,
        close_block=9829300,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    v.db.update_epoch(1, status="published")
    v.db.set_meta(
        "loo_v2:1",
        json.dumps({"schema": "run10_split_a_loo_v2", "coalition_rule": "fixed_denominator_1_over_n"}),
    )

    v._publish_epochs_jsonl()
    lines = [
        json.loads(line)
        for line in v.r2_pub.public_store.files["sync/run-0010/epochs.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    by_ep = {rec["epoch"]: rec for rec in lines}
    assert by_ep[0]["loo"]["schema"] == "run10_split_a_loo_v1"
    assert by_ep[0]["credit_rule"] == loo.RUN10_CREDIT_RULE_V1
    assert by_ep[1]["loo"]["schema"] == "run10_split_a_loo_v2"
    assert by_ep[1]["credit_rule"] == loo.RUN10_CREDIT_RULE


def test_run10_fp32_overflow_lora_rejected_like_uid1355(tmp_path: Path):
    """UID 1355-style constant ~1e19 BF16 LoRA: finite tensors, but B.float() @ A.float() overflows FP32."""
    from teutonic_m1.sync.updates import validate_sync_update

    cfg = _tiny_cfg()
    r = 4
    bad = _write_lora_safetensors(
        tmp_path / "bad.safetensors",
        a_mat=torch.full((r, _TINY_2D_SHAPE[1]), 1.0016e19),
        b_mat=torch.full((_TINY_2D_SHAPE[0], r), 1.0016e19),
        rank=r,
        lora_alpha=float(r),
    )
    ok, reason, _ = validate_sync_update(bad, cfg, max_lora_rank=64, bf16_only=True)
    assert not ok
    assert "fp32_overflow" in str(reason)

    good = _write_lora_safetensors(
        tmp_path / "good.safetensors",
        a_mat=torch.randn(r, _TINY_2D_SHAPE[1]) * 0.1,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], r) * 0.1,
        rank=r,
    )
    ok_g, reason_g, _ = validate_sync_update(good, cfg, max_lora_rank=64, bf16_only=True)
    assert ok_g, reason_g


def test_run10_fp32_overflow_rejected_when_scale_below_one(tmp_path: Path):
    """Unscaled B.float() @ A.float() overflows FP32 even though scale 0.01 would shrink it."""
    from teutonic_m1.sync.updates import validate_sync_update

    cfg = _tiny_cfg()
    r = 4
    bad = _write_lora_safetensors(
        tmp_path / "bad_small_scale.safetensors",
        a_mat=torch.full((r, _TINY_2D_SHAPE[1]), 1.0016e19),
        b_mat=torch.full((_TINY_2D_SHAPE[0], r), 1.0016e19),
        rank=r,
        lora_alpha=0.01 * r,
    )
    ok, reason, _ = validate_sync_update(bad, cfg, max_lora_rank=64, bf16_only=True)
    assert not ok
    assert "fp32_overflow" in str(reason)



def test_run10_direct_delta_fp32_overflow_rejected_like_uid1357(tmp_path: Path):
    """UID 1357-style direct-delta small param (model.norm.weight ~3e38 BF16): finite tensor, but square overflows FP32."""
    from teutonic_m1.sync.updates import validate_sync_update

    cfg = _tiny_cfg()
    r = 4
    p = tmp_path / "uid1357_like.safetensors"
    save_file(
        {
            f"{_TINY_2D_NAME}.lora_A": (torch.randn(r, _TINY_2D_SHAPE[1]) * 0.05).to(torch.bfloat16),
            f"{_TINY_2D_NAME}.lora_B": (torch.randn(_TINY_2D_SHAPE[0], r) * 0.05).to(torch.bfloat16),
            "model.norm.weight": torch.full((cfg.hidden_size,), 3.004e38, dtype=torch.bfloat16),
        },
        str(p),
        metadata={"r": str(r), "lora_alpha": str(r)},
    )
    ok, reason, _ = validate_sync_update(p, cfg, max_lora_rank=64, bf16_only=True)
    assert not ok
    assert "fp32_overflow:model.norm.weight" in str(reason)

    p_ok = tmp_path / "uid1357_clean.safetensors"
    save_file(
        {
            f"{_TINY_2D_NAME}.lora_A": (torch.randn(r, _TINY_2D_SHAPE[1]) * 0.05).to(torch.bfloat16),
            f"{_TINY_2D_NAME}.lora_B": (torch.randn(_TINY_2D_SHAPE[0], r) * 0.05).to(torch.bfloat16),
            "model.norm.weight": torch.full((cfg.hidden_size,), 0.05, dtype=torch.bfloat16),
        },
        str(p_ok),
        metadata={"r": str(r), "lora_alpha": str(r)},
    )
    ok2, reason2, _ = validate_sync_update(p_ok, cfg, max_lora_rank=64, bf16_only=True)
    assert ok2, reason2


def test_run10_nonfinite_single_culprit_isolated_and_recovered(tmp_path: Path):
    """If full coalition is NaN and exactly one omission is finite, reject that sole culprit and rerun LOO on survivors."""
    r = 4
    p_bad = _write_lora_safetensors(
        tmp_path / "bad_forward.safetensors",
        a_mat=torch.randn(r, _TINY_2D_SHAPE[1]) * 0.05,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], r) * 0.05,
        rank=r,
    )
    p_ok1 = _write_lora_safetensors(
        tmp_path / "ok1.safetensors",
        a_mat=torch.randn(r, _TINY_2D_SHAPE[1]) * 0.05,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], r) * 0.05,
        rank=r,
    )
    p_ok2 = _write_lora_safetensors(
        tmp_path / "ok2.safetensors",
        a_mat=torch.randn(r, _TINY_2D_SHAPE[1]) * 0.05,
        b_mat=torch.randn(_TINY_2D_SHAPE[0], r) * 0.05,
        rank=r,
    )
    bad_str = str(p_bad)
    ok1_str = str(p_ok1)

    class _CulpritGpuPool:
        def __init__(self):
            self.calls = 0

        def eval_base_parallel(self, seqs_a, seqs_b):
            return {
                "loss_a": 4.0,
                "per_seq_a": [4.0] * len(seqs_a),
                "per_tok_a": [],
                "loss_b": 4.1,
                "per_seq_b": [4.1] * len(seqs_b),
                "tokens_b": len(seqs_b) * 3,
                "seconds": 0.1,
            }

        def eval_subsets_parallel(self, jobs, alpha, seqs_a):
            self.calls += 1
            out = []
            for job in jobs:
                paths_in_job = {p for p, _ in job}
                if bad_str in paths_in_job:
                    out.append([float("nan")] * len(seqs_a))
                elif ok1_str in paths_in_job and len(paths_in_job) == 2:
                    out.append([3.5] * len(seqs_a))
                elif ok1_str in paths_in_job:
                    out.append([3.8] * len(seqs_a))
                else:
                    out.append([3.9] * len(seqs_a))
            return out

        eval_loo_parallel = eval_subsets_parallel

        def eval_merged_trials_parallel(self, weighted_paths, alphas, seqs):
            return [(float(a), {"gpu_id": 0, "mean_loss": 3.55, "per_seq": [3.55] * len(seqs), "total_tokens": len(seqs) * 3}) for a in alphas]

        def eval_loaded(self, gpu_id, seqs):
            return {"gpu_id": gpu_id, "mean_loss": 3.5, "per_seq": [3.5] * len(seqs), "total_tokens": len(seqs) * 3}

        def eval_candidate_parallel(self, weighted_paths, seqs_a, seqs_b):
            return {
                "loss_a": 3.5,
                "per_seq_a": [3.5] * len(seqs_a),
                "tokens_a": len(seqs_a) * 3,
                "loss_b": 3.6,
                "per_seq_b": [3.6] * len(seqs_b),
                "tokens_b": len(seqs_b) * 3,
                "seconds": 0.1,
            }

        def commit_merged_all(self, weighted_paths, alpha):
            pass

        def save_checkpoint(self, out_dir, tokenizer_dir, epoch, prefix):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "checkpoint_manifest.json").write_text(json.dumps({"epoch": epoch, "prefix": prefix, "sha256": "deadbeef"}))
            return {"epoch": epoch, "prefix": prefix, "sha256": "deadbeef", "files": []}

    pool = _CulpritGpuPool()
    v = _make_run10_validator(tmp_path, pool)
    ep = v.db.open_epoch(
        epoch=0,
        open_block=9829850,
        close_block=9830000,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    for idx, (uid, p) in enumerate([(1357, p_bad), (1352, p_ok1), (1289, p_ok2)]):
        v.db.insert_submission(
            epoch=0,
            block_number=9829900 + idx,
            extrinsic_index=1,
            uid=uid,
            hotkey=f"hk_{uid}",
            sha256_hex=f"{uid:064x}",
            object_key=f"sub_{uid}.teu",
            commit_timestamp_utc="2026-12-29T18:00:00Z",
        )
        v.db.update_submission(0, 9829900 + idx, 1, status="valid", local_path=str(p))

    next_ep = v._evaluate_and_close_epoch(ep, 9830001)
    assert next_ep["epoch"] == 1
    assert pool.calls == 2
    subs = {int(s["uid"]): s for s in v.db.list_submissions(0)}
    assert subs[1357]["status"] == "rejected"
    assert subs[1357]["reject_reason"] == "nonfinite_contribution"
    assert float(subs[1357]["credit"] or 0.0) == 0.0
    assert subs[1352]["status"] == "accepted"
    assert subs[1289]["status"] == "accepted"
    assert float(subs[1352]["credit"]) > 0.0
    assert float(subs[1289]["credit"]) > 0.0
    meta_loo = json.loads(v.db.get_meta("loo_v2:0"))
    assert meta_loo["screened_out"]["1357"] == "nonfinite_contribution"
    assert meta_loo["nonfinite_culprit_recovery"]["rejected_uid"] == 1357
    init_diag = meta_loo["nonfinite_culprit_recovery"]["initial_diagnostics"]
    assert init_diag["nonfinite_kind"] == "single_culprit"
    assert init_diag["finite_omission_uids"] == [1357]
    assert init_diag["full"]["finite"] is False
    assert init_diag["full"]["first_bad_index"] == 0


def test_run10_nonfinite_multi_omission_holds_base_with_diagnostics(tmp_path: Path):
    """If multiple omissions restore finiteness (summed overflow), do NOT blame an individual; hold base and record diagnostics."""
    r = 4
    paths = [
        _write_lora_safetensors(
            tmp_path / f"sum_{i}.safetensors",
            a_mat=torch.randn(r, _TINY_2D_SHAPE[1]) * 0.05,
            b_mat=torch.randn(_TINY_2D_SHAPE[0], r) * 0.05,
            rank=r,
        )
        for i in range(3)
    ]

    class _SumOverflowPool:
        def eval_base_parallel(self, seqs_a, seqs_b):
            return {
                "loss_a": 4.0,
                "per_seq_a": [4.0] * len(seqs_a),
                "per_tok_a": [],
                "loss_b": 4.1,
                "per_seq_b": [4.1] * len(seqs_b),
                "tokens_b": len(seqs_b) * 3,
                "seconds": 0.1,
            }

        def eval_subsets_parallel(self, jobs, alpha, seqs_a):
            out = []
            for job in jobs:
                if len(job) == 3:
                    v = [4.0] * len(seqs_a)
                    v[2] = float("inf")
                    out.append(v)
                else:
                    out.append([3.9] * len(seqs_a))
            return out

        eval_loo_parallel = eval_subsets_parallel

    v = _make_run10_validator(tmp_path, _SumOverflowPool())
    ep = v.db.open_epoch(
        epoch=0,
        open_block=9829850,
        close_block=9830000,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path / "genesis"),
    )
    for idx, p in enumerate(paths):
        uid = 100 + idx
        v.db.insert_submission(
            epoch=0,
            block_number=9829900 + idx,
            extrinsic_index=1,
            uid=uid,
            hotkey=f"hk_{uid}",
            sha256_hex=f"{uid:064x}",
            object_key=f"sub_{uid}.teu",
            commit_timestamp_utc="2026-12-29T18:00:00Z",
        )
        v.db.update_submission(0, 9829900 + idx, 1, status="valid", local_path=str(p))

    next_ep = v._evaluate_and_close_epoch(ep, 9830001)
    assert next_ep["epoch"] == 1
    subs = {int(s["uid"]): s for s in v.db.list_submissions(0)}
    for uid in (100, 101, 102):
        assert subs[uid]["status"] == "discarded"
        assert subs[uid]["reject_reason"] == "nonfinite_coalition_loss"
    meta_loo = json.loads(v.db.get_meta("loo_v2:0"))
    assert meta_loo["status"] == "nonfinite_coalition_loss"
    diag = meta_loo["nonfinite_diagnostics"]
    assert diag["nonfinite_kind"] == "multi_omission_finite"
    assert diag["full"]["finite"] is False
    assert diag["full"]["first_bad_index"] == 2
    assert diag["finite_omission_uids"] == [100, 101, 102]
    assert len(diag["omissions"]) == 3
    assert all(o["finite"] is True and o["first_bad_index"] is None for o in diag["omissions"])


def test_run10_fail_fast_probe_reuses_head_and_stops_on_nonfinite():
    """Fail-fast probe evaluates head once, stops immediately if nonfinite, and reuses head when finite."""
    from teutonic_m1.sync.gpu_worker import _evaluate_sequences_fail_fast

    class _FakeEval:
        def __init__(self, losses):
            self.losses = losses
            self.calls = []

        def evaluate_sequences(self, seqs):
            self.calls.append(len(seqs))
            vals = [self.losses[s[0]] for s in seqs]
            toks = len(seqs) * 10
            mean = sum(vals) / len(vals)
            return mean, vals, toks

    seqs = [[i, i + 1] for i in range(12)]

    bad_losses = [3.5, float("nan")] + [3.5] * 10
    ev_bad = _FakeEval(bad_losses)
    mean_b, per_b, tok_b, early_b = _evaluate_sequences_fail_fast(ev_bad, seqs, probe_seqs=4)
    assert early_b is True
    assert ev_bad.calls == [4]
    assert len(per_b) == 12
    assert math.isfinite(per_b[0]) and not math.isfinite(per_b[1])
    assert not math.isfinite(mean_b)
    assert tok_b == 40

    ok_losses = [3.0 + 0.1 * i for i in range(12)]
    ev_ok = _FakeEval(ok_losses)
    mean_o, per_o, tok_o, early_o = _evaluate_sequences_fail_fast(ev_ok, seqs, probe_seqs=4)
    assert early_o is False
    assert ev_ok.calls == [4, 8]
    assert per_o == ok_losses
    assert tok_o == 120
    assert abs(mean_o - sum(ok_losses) / 12.0) < 1e-12
