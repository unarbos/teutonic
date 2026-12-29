"""SN3 Run 9 tests: paired per-sequence Split-A Banzhaf contribution-weighted LoRA merge."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.sync import banzhaf as bz
from teutonic_m1.sync.llms_run6 import render_run6_llms_txt
from teutonic_m1.sync.state_db import SyncStateDB
from teutonic_m1.sync.updates import (
    apply_merged_updates_from_fp32_base,
    apply_update,
    clear_lora_cache,
)
from teutonic_m1.sync.validator import SyncResidualValidator

CFG = get_config("tiny")
SPECS = [(n, tuple(s)) for n, s, _ in _iter_parameter_specs(CFG)]
SPECS_MAP = dict(SPECS)


def _q(suffix: str) -> str:
    return next(n for n, s in SPECS if n.endswith(suffix) and len(s) == 2)


def _small_norm() -> str:
    return next(n for n, s in SPECS if n.endswith("input_layernorm.weight") and len(s) == 1)


# ---------------------------------------------------------------------------
# 1. Single miner, zero, weak vs strong, duplicate, opposing (exact n <= 4)
# ---------------------------------------------------------------------------


def test_run9_single_miner_weak_strong_and_zero():
    base = np.full(64, 5.0)
    # Weak single miner: constant drop 0.02 < 0.05 floor -> attenuated to 0.02 / 0.05 = 0.4
    res_weak = bz.score_run9_banzhaf(1, [0, 1], {0: base, 1: base - 0.02}, seed=11, uids=[7])
    assert res_weak.audit["method"] == "exact"
    assert res_weak.audit["empty_row_correction"]["applied"] is False
    assert math.isclose(res_weak.mean_g[0], 0.02, abs_tol=1e-12)
    assert math.isclose(res_weak.s[0], 0.02, abs_tol=1e-12)
    assert math.isclose(res_weak.w[0], 0.4, abs_tol=1e-12)

    # Strong single miner: constant drop 0.20 >= 0.05 -> w = 1.0
    res_strong = bz.score_run9_banzhaf(1, [0, 1], {0: base, 1: base - 0.20}, seed=12, uids=[7])
    assert math.isclose(res_strong.s[0], 0.20, abs_tol=1e-12)
    assert math.isclose(res_strong.w[0], 1.0, abs_tol=1e-12)

    # Noisy / harmful single miner -> s = 0, w = 0
    rng = np.random.default_rng(42)
    noisy = base - rng.normal(0.001, 0.05, size=64)
    res_zero = bz.score_run9_banzhaf(1, [0, 1], {0: base, 1: noisy}, seed=13, uids=[7])
    assert res_zero.s[0] == 0.0
    assert res_zero.w[0] == 0.0


def test_run9_all_zero_and_harmful_miners():
    base = np.full(64, 4.0)
    masks = bz.masks_for(3, seed=5)
    # Every nonempty subset worsens loss by +0.1
    losses = {m: (base if m == 0 else base + 0.1) for m in masks}
    res = bz.score_run9_banzhaf(3, masks, losses, seed=5, uids=[1, 2, 3])
    assert np.all(res.s == 0.0)
    assert np.all(res.w == 0.0)


def test_run9_weak_vs_strong_miners():
    base = np.full(64, 5.0)
    # Additive effects on average: miner 0 reduces loss by 0.40, miner 1 reduces by 0.10.
    # For average coalition S: loss(S) = base - mean_{i in S}(effect_i).
    eff = [0.40, 0.10]
    losses = {
        0: base,
        1: base - eff[0],
        2: base - eff[1],
        3: base - 0.5 * (eff[0] + eff[1]),
    }
    res = bz.score_run9_banzhaf(2, [0, 1, 2, 3], losses, seed=7, uids=[10, 20])
    # Exact Banzhaf:
    # g_0 = 0.5 * ((L(0)-L(1)) + (L(2)-L(3))) = 0.5 * (0.40 + (0.25 - 0.10)) = 0.275
    # g_1 = 0.5 * ((L(0)-L(2)) + (L(1)-L(3))) = 0.5 * (0.10 + (0.25 - 0.40)) = -0.025
    assert math.isclose(res.mean_g[0], 0.275, abs_tol=1e-12)
    assert math.isclose(res.mean_g[1], -0.025, abs_tol=1e-12)
    assert res.s[0] > 0.0 and res.s[1] == 0.0
    assert math.isclose(res.w[0], 1.0, abs_tol=1e-12)
    assert res.w[1] == 0.0

    # Two complementary miners whose average is synergistic: both positive, strong > weak
    losses2 = {
        0: base,
        1: base - 0.30,
        2: base - 0.10,
        3: base - 0.35,
    }
    res2 = bz.score_run9_banzhaf(2, [0, 1, 2, 3], losses2, seed=8, uids=[10, 20])
    # g_0 = 0.5 * (0.30 + 0.25) = 0.275; g_1 = 0.5 * (0.10 + 0.05) = 0.075
    assert math.isclose(res2.s[0], 0.275, abs_tol=1e-12)
    assert math.isclose(res2.s[1], 0.075, abs_tol=1e-12)
    assert math.isclose(res2.w[0], 0.275 / 0.35, abs_tol=1e-12)
    assert math.isclose(res2.w[1], 0.075 / 0.35, abs_tol=1e-12)
    assert math.isclose(float(res2.w.sum()), 1.0, abs_tol=1e-12)


def test_run9_duplicate_miners_exact_split():
    base = np.full(64, 5.0)
    # Two identical miners: every nonempty subset has loss base - 0.2
    losses = {0: base, 1: base - 0.2, 2: base - 0.2, 3: base - 0.2}
    res = bz.score_run9_banzhaf(2, [0, 1, 2, 3], losses, seed=9, uids=[1, 2])
    # Exact Banzhaf = 0.2 / 2 = 0.1 each -> sum_s = 0.2 >= 0.05 -> w = [0.5, 0.5]
    assert np.allclose(res.mean_g, [0.1, 0.1], atol=1e-12)
    assert np.allclose(res.w, [0.5, 0.5], atol=1e-12)


def test_run9_opposing_miners():
    base = np.full(64, 5.0)
    # Miner 0 improves loss by 0.20 (+dW), miner 1 hurts loss by 0.20 (-dW), pair cancels to base.
    losses = {
        0: base,
        1: base - 0.20,
        2: base + 0.20,
        3: base,
    }
    res = bz.score_run9_banzhaf(2, [0, 1, 2, 3], losses, seed=10, uids=[1, 2])
    # g_0 = 0.5 * ((L(0)-L(1)) + (L(2)-L(3))) = 0.5 * (0.20 + 0.20) = +0.20
    # g_1 = 0.5 * ((L(0)-L(2)) + (L(1)-L(3))) = 0.5 * (-0.20 - 0.20) = -0.20
    assert math.isclose(res.mean_g[0], 0.20, abs_tol=1e-12)
    assert math.isclose(res.mean_g[1], -0.20, abs_tol=1e-12)
    assert math.isclose(res.w[0], 1.0, abs_tol=1e-12)
    assert res.w[1] == 0.0


# ---------------------------------------------------------------------------
# 2. Sampled n > 4 & empty-row control-variate correction
# ---------------------------------------------------------------------------


def test_run9_sampled_equal_effect_recovers_exact_1_over_128_when_empty_missed():
    """8 equal-effect submissions: every nonempty average reduces loss by 1, empty unchanged.

    Without the empty-row correction, seeds whose masks miss m=0 yield 0 credit.
    With the correction L'(empty)=L(full) + (L(empty)-L(full))/2^(n-1), EVERY seed
    (including those where 0 not in masks and those where 0 in masks) recovers exact 1/128.
    """
    n = 8
    base = np.full(64, 10.0)
    full = (1 << n) - 1
    expected_g = 1.0 / (1 << (n - 1))  # 1/128
    assert math.isclose(expected_g, 1.0 / 128.0)

    saw_missed_empty = 0
    saw_hit_empty = 0
    for seed in range(64):
        masks = bz.masks_for(n, seed)
        if 0 in masks:
            saw_hit_empty += 1
        else:
            saw_missed_empty += 1
        losses = {m: (base if m == 0 else base - 1.0) for m in set(masks) | {0, full}}
        res = bz.score_run9_banzhaf(n, masks, losses, seed=seed, uids=list(range(1, n + 1)))
        assert res.audit["method"] == "sampled"
        assert res.audit["empty_row_correction"]["applied"] is True
        assert math.isclose(res.audit["empty_row_correction"]["scale"], 1.0 / 128.0)
        assert np.allclose(res.g, expected_g, atol=1e-12)
        assert np.allclose(res.mean_g, expected_g, atol=1e-12)
        assert np.allclose(res.se_g, 0.0, atol=1e-12)
        assert np.allclose(res.s, expected_g, atol=1e-12)
        # sum_s = 8 / 128 = 0.0625 >= 0.05 -> w_i = 1/8 each
        assert np.allclose(res.w, np.full(n, 1.0 / n), atol=1e-12)
        assert "base_loss_a" in res.audit and "full_loss_a" in res.audit
        assert "masks" in res.audit and "per_seq_contrasts" in res.audit

    assert saw_missed_empty > 40, f"Expected most seeds to miss empty set, got {saw_missed_empty}/64"
    assert saw_hit_empty >= 1, "Expected at least one seed to hit empty set to verify no double-counting"


def test_run9_sampled_12_miners_heterogeneous_and_audit():
    n = 12
    D = 64
    rng = np.random.default_rng(123)
    base = rng.uniform(3.0, 5.0, size=D)
    # Linear additive contributions on subsets: miner 0 strong (+0.5), miners 1..5 medium (+0.1), rest 0
    contrib = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def fake_eval(jobs, alpha):
        assert alpha == 1.0
        out = []
        for job in jobs:
            # Each path is "p_{idx}"
            idxs = [int(p.split("_")[1]) for p, _ in job]
            for _, w in job:
                assert math.isclose(w, 1.0 / len(idxs), abs_tol=1e-12)
            # Synergistic-ish loss drop proportional to sum of contributions in S
            drop = float(sum(contrib[i] for i in idxs))
            out.append((base - drop).tolist())
        return out

    paths = [f"p_{i}" for i in range(n)]
    # Test both a seed missing the empty set (seed=999) and a seed containing it.
    seed_miss = 999
    assert 0 not in bz.masks_for(n, seed_miss)
    res = bz.evaluate_run9_banzhaf(paths, seed=seed_miss, base_loss_a=base, evaluate=fake_eval, uids=list(range(100, 100 + n)))
    assert res.audit["method"] == "sampled"
    assert len(res.audit["masks"]) == 32
    assert res.w[0] > res.w[1] > 0.0
    # Exact correction formula when 0 not in masks: dummy gets (L(0)-L(full))/2^(n-1) = 1.0 / 2048.
    expected_dummy = 1.0 / float(1 << (n - 1))
    assert np.allclose(res.mean_g[6:], expected_dummy, atol=1e-12)
    assert np.allclose(res.s[6:], expected_dummy, atol=1e-12)
    assert float(res.w.sum()) <= 1.0 + 1e-12

    seed_hit = next(s for s in range(2000) if 0 in bz.masks_for(n, s))
    res_hit = bz.evaluate_run9_banzhaf(paths, seed=seed_hit, base_loss_a=base, evaluate=fake_eval, uids=list(range(100, 100 + n)))
    # When 0 is in masks, L'(0)=L(full) contributes -1/(len(masks)/2) = -1/16 to dummy, plus +1/2048.
    expected_dummy_hit = expected_dummy - 1.0 / (len(res_hit.audit["masks"]) // 2)
    assert np.allclose(res_hit.mean_g[6:], expected_dummy_hit, atol=1e-12)
    assert np.all(res_hit.s[6:] == 0.0)
    assert np.all(res_hit.w[6:] == 0.0)


# ---------------------------------------------------------------------------
# 3. Bit-identical FP32->BF16 trial vs committed checkpoint weights
# ---------------------------------------------------------------------------


def test_trial_weights_bit_identical_to_committed_checkpoint(tmp_path):
    """Base 1.0 + two 0.003 contributions must land at 1.0078125 (not 1.0) and match commit_merged bit-for-bit."""
    clear_lora_cache()
    q = _q("q_proj.weight")
    out_f, in_f = SPECS_MAP[q]
    mod = q[: -len(".weight")]
    norm_key = _small_norm()
    norm_shape = SPECS_MAP[norm_key]

    # Create two BF16 LoRA + small-param updates whose rank-1 product B@A is ~0.003 everywhere
    # Choose A = [1, 1, ..., 1] * a_val, B = [1, 1, ..., 1] * b_val with r=1, scale=1.0
    # So (B @ A)[i, j] = b_val * a_val = 0.003 (in BF16: 0.0625 * 0.048095703125 = 0.0030059814453125)
    a_val = torch.tensor(0.0625, dtype=torch.bfloat16)
    b_val = torch.tensor(0.048095703125, dtype=torch.bfloat16)
    norm_val = torch.tensor(0.003, dtype=torch.bfloat16)

    paths = []
    for k in range(2):
        p = tmp_path / f"u{k}.safetensors"
        save_file(
            {
                f"base_model.model.{mod}.lora_A.weight": torch.full((1, in_f), float(a_val), dtype=torch.bfloat16),
                f"base_model.model.{mod}.lora_B.weight": torch.full((out_f, 1), float(b_val), dtype=torch.bfloat16),
                norm_key: torch.full(norm_shape, float(norm_val), dtype=torch.bfloat16),
            },
            str(p),
        )
        paths.append((str(p), 1.0))

    fp32_base = {
        q: torch.ones((out_f, in_f), dtype=torch.float32),
        norm_key: torch.ones(norm_shape, dtype=torch.float32),
    }

    # Naive sequential BF16 apply (the old bug) rounds 1.0 + 0.003 back to 1.0 each step
    naive_bf16 = {k: v.to(torch.bfloat16).clone() for k, v in fp32_base.items()}
    for p, w in paths:
        apply_update(p, naive_bf16, CFG, alpha=w)
    assert torch.all(naive_bf16[q] == torch.tensor(1.0, dtype=torch.bfloat16))
    assert torch.all(naive_bf16[norm_key] == torch.tensor(1.0, dtype=torch.bfloat16))

    # Trial path: apply_merged_updates_from_fp32_base (FP32 sum, single BF16 cast)
    trial_bf16 = {k: v.to(torch.bfloat16).clone() for k, v in fp32_base.items()}
    apply_merged_updates_from_fp32_base(paths, fp32_base, trial_bf16, CFG, alpha=1.0)

    # Committed checkpoint path: commit_merged into FP32 master, then cast to BF16 once
    committed_fp32 = {k: v.clone() for k, v in fp32_base.items()}
    for p, w in paths:
        apply_update(p, committed_fp32, CFG, alpha=w)
    committed_bf16 = {k: v.to(torch.bfloat16) for k, v in committed_fp32.items()}

    expected_bf16 = torch.tensor(1.0078125, dtype=torch.bfloat16)
    assert torch.all(trial_bf16[q] == expected_bf16)
    assert torch.all(trial_bf16[norm_key] == expected_bf16)
    for k in fp32_base:
        assert torch.equal(trial_bf16[k], committed_bf16[k]), f"Bit mismatch on {k}"


# ---------------------------------------------------------------------------
# 4. End-to-end SyncResidualValidator Run 9 tests (normal, zero, nonfinite, infra error)
# ---------------------------------------------------------------------------


def _make_run9_validator(tmp_path, *, pool, carryover_db=None):
    work = tmp_path / "work"
    genesis = tmp_path / "genesis"
    genesis.mkdir(exist_ok=True)
    eval_dir = tmp_path / "eval_pool"
    eval_dir.mkdir(exist_ok=True)

    chain = Mock()
    chain.current_block.return_value = 9826000
    chain.get_block_hash.return_value = "0x" + "ab" * 32
    mg = Mock()
    mg.hotkeys = ["hk0", "hk1", "hk2"]
    mg.hotkey_to_uid = {"hk0": 10, "hk1": 20, "hk2": 30}
    chain.fetch_metagraph.return_value = mg

    pub_store = Mock()
    pub_store.get_json.return_value = {"schema_version": 1, "runs": []}
    published_json: dict[str, dict] = {}

    def _pub_json(key, payload):
        published_json[key] = payload

    r2_pub = Mock()
    r2_pub.public_store = pub_store
    r2_pub.publish_json.side_effect = _pub_json

    site_pub = Mock()
    with patch("teutonic_m1.sync.validator.EvalPoolReader", return_value=Mock()), patch("teutonic_m1.sync.validator._load_tokenizer", return_value=None):
        v = SyncResidualValidator(
            work_dir=work,
            scale="tiny",
            genesis_dir=genesis,
            eval_pool_dir=eval_dir,
            chain_client=chain,
            r2_pub=r2_pub,
            site_pub=site_pub,
            keypair=None,
            run_id="run-0009",
            genesis_checkpoint_prefix="checkpoints/mech1/epoch_0000",
            carryover_stream_db=carryover_db,
            submission_window_blocks=150,
            num_gpus=2,
            enable_live_weights=False,
        )
    v.gpu_pool = pool
    v.eval_pool = Mock()
    v.eval_pool.sample_batch.return_value = ([[1, 2, 3, 4]] * 128, None)
    v.tokenizer = None
    v._upload_checkpoint_dir = Mock(return_value="ckpt_sha_run9")  # type: ignore[method-assign]
    return v, published_json


def _stage_valid_sub(v: SyncResidualValidator, tmp_path: Path, epoch: int, block: int, ext: int, uid: int, hk: str):
    p = tmp_path / f"sub_e{epoch}_u{uid}.safetensors"
    p.write_bytes(b"stub")
    v.db.insert_submission(
        epoch=epoch,
        block_number=block,
        extrinsic_index=ext,
        uid=uid,
        hotkey=hk,
        sha256_hex=f"{uid:064x}",
        object_key=f"submissions/stream/slot_u{uid}_s0_x.safetensors",
        commit_timestamp_utc="2026-12-28T20:00:00Z",
    )
    v.db.update_submission(epoch, block, ext, status="valid", local_path=str(p), update_bytes=4)
    return str(p)


def test_run9_validator_epoch_end_to_end_and_check_banzhaf(tmp_path):
    base_a = np.full(64, 5.0)
    base_b = np.full(64, 5.2)

    pool = Mock()
    pool.num_gpus = 2
    pool.eval_base.return_value = {
        "loss_a": 5.0,
        "loss_b": 5.2,
        "per_seq_a": base_a.tolist(),
        "per_tok_a": np.full(64 * 3, 5.0),
        "per_seq_b": base_b.tolist(),
        "tokens_b": 64 * 3,
        "seconds": 1.0,
    }

    # Two valid miners: miner 0 strong (-0.30), miner 1 medium (-0.10), average (-0.35)
    def eval_subsets(jobs, alpha, seqs):
        assert alpha == 1.0
        out = []
        for job in jobs:
            uids_in = {int(Path(p).stem.split("_u")[1]) for p, _ in job}
            for _, w in job:
                assert math.isclose(w, 1.0 / len(uids_in), abs_tol=1e-12)
            if uids_in == {10}:
                out.append((base_a - 0.30).tolist())
            elif uids_in == {20}:
                out.append((base_a - 0.10).tolist())
            elif uids_in == {10, 20}:
                out.append((base_a - 0.35).tolist())
            else:
                raise AssertionError(f"Unexpected subset {uids_in}")
        return out

    pool.eval_subsets_parallel.side_effect = eval_subsets
    # Actual weighted candidate on Split B has loss 4.81 (distinct from average coalition 4.65!)
    pool.eval_merged_trials_parallel.return_value = [
        (1.0, {"gpu_id": 0, "mean_loss": 4.81, "per_seq": np.full(64, 4.81).tolist(), "total_tokens": 192, "seconds": 0.5})
    ]
    pool.eval_loaded.return_value = {
        "gpu_id": 0,
        "mean_loss": 4.62,
        "per_seq": np.full(64, 4.62).tolist(),
        "total_tokens": 192,
        "seconds": 0.5,
    }

    v, pub = _make_run9_validator(tmp_path, pool=pool)
    ep0 = v._ensure_epoch_initialized()
    v._publish_runs_index(ep0["open_block"], "2026-12-28T20:00:00Z")
    _stage_valid_sub(v, tmp_path, 0, 9826010, 1, 10, "hk0")
    _stage_valid_sub(v, tmp_path, 0, 9826020, 2, 20, "hk1")

    next_ep = v._evaluate_and_close_epoch(ep0, current_block=9826151)
    assert next_ep["epoch"] == 1

    # Verify commit_merged_all called with alpha=1.0 and exact Run 9 weights [0.275/0.35, 0.075/0.35]
    pool.commit_merged_all.assert_called_once()
    wp_committed, alpha_committed = pool.commit_merged_all.call_args.args
    assert alpha_committed == 1.0
    assert math.isclose(wp_committed[0][1], 0.275 / 0.35, abs_tol=1e-12)
    assert math.isclose(wp_committed[1][1], 0.075 / 0.35, abs_tol=1e-12)

    # Verify checkpoint loss is the ACTUAL weighted candidate's Split B loss (4.81), never average coalition
    ep0_done = v.db.get_epoch(0)
    assert ep0_done is not None
    assert ep0_done["status"] == "published"
    assert math.isclose(ep0_done["final_loss_b"], 4.81, abs_tol=1e-12)
    assert math.isclose(ep0_done["final_loss_a"], 4.62, abs_tol=1e-12)
    assert ep0_done["accepted_submissions"] == 2

    # Verify latest.json and runs/index.json report Run 9
    assert pub["sync/run-0009/latest.json"]["run_id"] == "run-0009"
    assert pub["sync/run-0009/latest.json"]["eval"]["method"] == "banzhaf_contribution_weighted_lora_merge"
    assert pub["sync/run-0009/latest.json"]["eval"]["fisher"] is False
    assert pub["stream/runs/index.json"]["current"] == "run-0009"

    # Verify check_banzhaf.py verifies the published Run 9 epochs.jsonl record!
    jsonl_lines = (v.work_dir / "epochs.jsonl").read_text().strip().splitlines()
    rec0 = json.loads(jsonl_lines[0])
    chk_path = Path("/workspace/teutonic-dashboard-v4/check_banzhaf.py")
    if chk_path.is_file():
        spec = importlib.util.spec_from_file_location("check_banzhaf", str(chk_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        msg = mod.verify(rec0)
        assert "Run 9 exact" in msg


def test_run9_nonfinite_coalition_loss_holds_base_and_advances_epoch(tmp_path):
    """Nonfinite Split-A coalition loss must NOT retry forever: hold base, zero credit, publish reason, advance."""
    base_a = np.full(64, 5.0)
    base_b = np.full(64, 5.2)
    pool = Mock()
    pool.num_gpus = 2
    pool.eval_base.return_value = {
        "loss_a": 5.0,
        "loss_b": 5.2,
        "per_seq_a": base_a.tolist(),
        "per_tok_a": np.full(64 * 3, 5.0),
        "per_seq_b": base_b.tolist(),
        "tokens_b": 64 * 3,
        "seconds": 1.0,
    }
    bad = base_a.tolist()
    bad[5] = float("nan")
    pool.eval_subsets_parallel.return_value = [bad]

    v, pub = _make_run9_validator(tmp_path, pool=pool)
    ep0 = v._ensure_epoch_initialized()
    _stage_valid_sub(v, tmp_path, 0, 9826010, 1, 10, "hk0")

    next_ep = v._evaluate_and_close_epoch(ep0, current_block=9826151)
    assert next_ep["epoch"] == 1
    pool.commit_merged_all.assert_not_called()
    pool.save_checkpoint.assert_not_called()

    ep0_done = v.db.get_epoch(0)
    assert ep0_done is not None
    assert ep0_done["status"] == "published"
    assert ep0_done["accepted_submissions"] == 0
    assert ep0_done["merged_checkpoint_prefix"] == "checkpoints/mech1/epoch_0000"

    subs = v.db.list_submissions(epoch=0)
    assert len(subs) == 1
    assert subs[0]["status"] == "discarded"
    assert subs[0]["reject_reason"] == "nonfinite_coalition_loss"
    assert subs[0]["credit"] == 0.0

    ep_pub = pub["sync/run-0009/epochs/epoch_0000.json"]
    assert ep_pub["hold_reason"] == "nonfinite_coalition_loss"
    assert ep_pub["banzhaf"]["status"] == "nonfinite_coalition_loss"
    assert ep_pub["banzhaf"]["candidate_split_b"]["committed"] is False


def test_run9_transient_worker_error_still_raises(tmp_path):
    """Transient CUDA/worker errors must still raise so run_forever retries them."""
    base_a = np.full(64, 5.0)
    base_b = np.full(64, 5.2)
    pool = Mock()
    pool.num_gpus = 2
    pool.eval_base.return_value = {
        "loss_a": 5.0,
        "loss_b": 5.2,
        "per_seq_a": base_a.tolist(),
        "per_tok_a": np.full(64 * 3, 5.0),
        "per_seq_b": base_b.tolist(),
        "tokens_b": 64 * 3,
        "seconds": 1.0,
    }
    pool.eval_subsets_parallel.side_effect = RuntimeError("CUDA worker crashed")

    v, _ = _make_run9_validator(tmp_path, pool=pool)
    ep0 = v._ensure_epoch_initialized()
    _stage_valid_sub(v, tmp_path, 0, 9826010, 1, 10, "hk0")

    with pytest.raises(RuntimeError, match="CUDA worker crashed"):
        v._evaluate_and_close_epoch(ep0, current_block=9826151)


def test_run9_llms_txt_and_carryover(tmp_path):
    # Create a mock Run 8 DB with carryover + Run 8 credits
    prev_db_path = tmp_path / "run8.db"
    prev_db = SyncStateDB(prev_db_path)
    prev_db.set_meta("run_id", "run-0008")
    prev_db.open_epoch(
        epoch=0,
        open_block=9824233,
        close_block=9824383,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir="/tmp/g",
    )
    prev_db.insert_submission(
        epoch=0,
        block_number=9824300,
        extrinsic_index=1,
        uid=31,
        hotkey="hk31",
        sha256_hex="a" * 64,
        object_key="k",
        commit_timestamp_utc="2026-12-28T21:00:00Z",
    )
    prev_db.update_submission(0, 9824300, 1, status="accepted", credit=7.392, delta_loss_b=7.5, se_b=0.05)

    v, _ = _make_run9_validator(tmp_path, pool=Mock(), carryover_db=prev_db_path)
    events = v.db.get_all_pay_events()
    assert any(e["hotkey"] == "hk31" and math.isclose(e["credit"], 7.392) for e in events)

    txt = render_run6_llms_txt(
        updated_utc="2026-12-28 20:00:00 UTC",
        current_epoch=0,
        open_block=9826000,
        close_block=9826150,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        run_id="run-0009",
    )
    assert "Run 9" in txt
    assert "No Fisher anywhere" in txt
    assert "0.05" in txt
    assert "2^(n-1)" in txt
    assert "sync/run-0009/latest.json" in txt
