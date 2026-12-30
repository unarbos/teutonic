"""SN3 Run 8 tests: LoRA-64 BF16 policy, Fisher without screen/veto, alpha=0 ties, Banzhaf, carryover."""

from __future__ import annotations

import json
import math
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.teu2 import encode_teu2
from teutonic_m1.sync import banzhaf as bz
from teutonic_m1.sync.state_db import SyncStateDB
from teutonic_m1.sync.updates import (
    RUN8_MAX_LORA_RANK,
    RUN8_MAX_UPDATE_BYTES,
    apply_update,
    is_small_direct_delta_param,
    validate_sync_update,
)
from teutonic_m1.sync.validator import SyncResidualValidator, compute_sync_decayed_weights

CFG = get_config("tiny")
SPECS = [(n, tuple(s)) for n, s, _ in _iter_parameter_specs(CFG)]
SPECS_MAP = dict(SPECS)


def _q(suffix: str) -> str:
    return next(n for n, s in SPECS if n.endswith(suffix) and len(s) == 2)


def test_run8_byte_cap_fits_full_35b_max_rank_bf16():
    cfg35 = get_config("35b")
    total_elems = 0
    large_count = 0
    small_count = 0
    for name, shape, _ in _iter_parameter_specs(cfg35):
        if is_small_direct_delta_param(name):
            small_count += 1
            total_elems += math.prod(shape)
        else:
            assert len(shape) == 2, f"Unexpected non-2D large param: {name} {shape}"
            large_count += 1
            out_f, in_f = shape
            total_elems += (out_f + in_f) * RUN8_MAX_LORA_RANK
    assert large_count == 240
    assert small_count == 141
    bf16_bytes = total_elems * 2
    # Must fit comfortably under the byte cap with header headroom.
    assert bf16_bytes + 5 * 1024 * 1024 < RUN8_MAX_UPDATE_BYTES


def test_lora_ranks_through_128_accepted_and_rank129_rejected(tmp_path):
    q = _q("q_proj.weight")
    out_f, in_f = SPECS_MAP[q]
    mod = q[: -len(".weight")]

    # Rank 64 accepted
    p64 = tmp_path / "r64.safetensors"
    save_file(
        {
            f"base_model.model.{mod}.lora_A.weight": torch.ones(64, in_f, dtype=torch.bfloat16) * 0.01,
            f"base_model.model.{mod}.lora_B.weight": torch.ones(out_f, 64, dtype=torch.bfloat16) * 0.01,
        },
        str(p64),
    )
    ok, reason, stats = validate_sync_update(p64, CFG)
    assert ok, reason
    assert stats["format"] == "lora_safetensors"

    # Lower rank (e.g. rank 8) accepted
    p8 = tmp_path / "r8.safetensors"
    save_file(
        {
            f"{q}.lora_A": torch.ones(8, in_f, dtype=torch.bfloat16) * 0.01,
            f"{q}.lora_B": torch.ones(out_f, 8, dtype=torch.bfloat16) * 0.01,
        },
        str(p8),
    )
    ok8, reason8, _ = validate_sync_update(p8, CFG)
    assert ok8, reason8

    # Ranks 65 and 128 accepted; rank 129 rejected.
    for rank in (65, 128, 129):
        p = tmp_path / f"r{rank}.safetensors"
        save_file(
            {
                f"base_model.model.{mod}.lora_A.weight": torch.ones(rank, in_f, dtype=torch.bfloat16) * 0.01,
                f"base_model.model.{mod}.lora_B.weight": torch.ones(out_f, rank, dtype=torch.bfloat16) * 0.01,
            },
            str(p),
        )
        accepted, reason, _ = validate_sync_update(p, CFG)
        if rank <= 128:
            assert accepted, reason
        else:
            assert not accepted
            assert "lora_rank_exceeds_max" in (reason or "")


def test_teu2_dense_large_and_non_bf16_rejected(tmp_path):
    q = _q("q_proj.weight")
    out_f, in_f = SPECS_MAP[q]

    # 1. TEU2 rejected
    teu_path = tmp_path / "update.teu"
    deltas = {
        n: (torch.ones(s) * 0.01 if n == q else torch.zeros(s))
        for n, s in SPECS
    }
    encode_teu2(deltas, CFG, teu_path, dtype="bf16")
    ok, reason, _ = validate_sync_update(teu_path, CFG)
    assert not ok
    assert "teu2_not_allowed" in (reason or "")

    # 2. Dense large-matrix BF16 delta rejected
    dense_path = tmp_path / "dense_q.safetensors"
    save_file({f"delta.{q}": torch.ones(out_f, in_f, dtype=torch.bfloat16) * 0.01}, str(dense_path))
    ok_d, reason_d, _ = validate_sync_update(dense_path, CFG)
    assert not ok_d
    assert "dense_delta_not_allowed" in (reason_d or "")

    # 3. Dense embed_tokens BF16 delta rejected
    emb_path = tmp_path / "dense_emb.safetensors"
    e_shape = SPECS_MAP["model.embed_tokens.weight"]
    save_file({"model.embed_tokens.weight": torch.ones(e_shape, dtype=torch.bfloat16) * 0.01}, str(emb_path))
    ok_e, reason_e, _ = validate_sync_update(emb_path, CFG)
    assert not ok_e
    assert "dense_delta_not_allowed" in (reason_e or "")

    # 4. Non-BF16 (FP32 and FP16) rejected
    for dtype, tag in ((torch.float32, "fp32"), (torch.float16, "fp16")):
        p = tmp_path / f"bad_{tag}.safetensors"
        save_file(
            {
                f"{q}.lora_A": torch.ones(4, in_f, dtype=dtype) * 0.01,
                f"{q}.lora_B": torch.ones(out_f, 4, dtype=dtype) * 0.01,
            },
            str(p),
        )
        ok_dt, reason_dt, _ = validate_sync_update(p, CFG)
        assert not ok_dt, tag
        assert "unsupported_dtype" in (reason_dt or "")


def test_small_param_direct_bf16_deltas_allowed(tmp_path):
    small_names = [n for n, _ in SPECS if is_small_direct_delta_param(n)]
    # Ensure all categories are present: layernorms, model.norm, adaln, reinjection
    assert "model.norm.weight" in small_names
    assert "model.loop_adaln_norm.weight" in small_names
    assert "model.loop_adaln_scale" in small_names
    assert "model.loop_adaln_shift" in small_names
    assert "model.prelude_reinjection_gate" in small_names
    assert any(n.endswith(".input_layernorm.weight") for n in small_names)
    assert any(n.endswith(".post_self_attn_layernorm.weight") for n in small_names)

    tensors = {
        f"delta.{n}": torch.ones(SPECS_MAP[n], dtype=torch.bfloat16) * 0.01
        for n in small_names
    }
    p = tmp_path / "small.safetensors"
    save_file(tensors, str(p))
    ok, reason, stats = validate_sync_update(p, CFG)
    assert ok, reason
    assert stats["nonzero_tensors"] == len(small_names)


def test_aggregate_merge_not_truncated_to_rank64(tmp_path):
    q = _q("q_proj.weight")
    out_f, in_f = SPECS_MAP[q]
    assert min(out_f, in_f) >= 128
    # Two orthogonal rank-64 updates merge to rank 128 in FP32 master state.
    eye = torch.eye(out_f, in_f, dtype=torch.float32)
    p1 = tmp_path / "u1.safetensors"
    p2 = tmp_path / "u2.safetensors"
    save_file(
        {
            f"{q}.lora_A": eye[:64, :].to(torch.bfloat16).contiguous(),
            f"{q}.lora_B": eye[:, :64].to(torch.bfloat16).contiguous(),
        },
        str(p1),
    )
    save_file(
        {
            f"{q}.lora_A": eye[64:128, :].to(torch.bfloat16).contiguous(),
            f"{q}.lora_B": eye[:, 64:128].to(torch.bfloat16).contiguous(),
        },
        str(p2),
    )
    state = {n: torch.zeros(s, dtype=torch.float32) for n, s in SPECS}
    apply_update(p1, state, CFG, alpha=0.5)
    apply_update(p2, state, CFG, alpha=0.5)
    rank = int(torch.linalg.matrix_rank(state[q]).item())
    assert rank == 128


def _make_mock_validator(tmp_path, *, n_subs=2, line_losses=None, full_b=9.0, per_seq_a_subs=None):
    v = SyncResidualValidator.__new__(SyncResidualValidator)
    v.run_id = "run-0008"
    v.genesis_checkpoint_prefix = "checkpoints/mech1/epoch_0000"
    v.max_update_bytes = RUN8_MAX_UPDATE_BYTES
    v.max_lora_rank = RUN8_MAX_LORA_RANK
    v.db = SyncStateDB(tmp_path / "sync_state.db")
    v.db.set_meta("run_id", "run-0008")
    ep = v.db.open_epoch(
        epoch=0,
        open_block=100,
        close_block=250,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path),
    )
    for i in range(n_subs):
        v.db.insert_submission(
            epoch=0,
            block_number=110 + i,
            extrinsic_index=0,
            uid=201 + i,
            hotkey=f"hk{i}",
            sha256_hex=f"{i:064d}",
            object_key=f"submissions/u{201 + i}_s0.safetensors",
            commit_timestamp_utc="2026-12-28T00:00:00Z",
        )
        v.db.update_submission(0, 110 + i, 0, status="valid", local_path=str(tmp_path / f"sub{i}.safetensors"))
    v.chain = Mock()
    v.chain.get_block_hash.return_value = "0xdeadbeef"
    v.chain.current_block.return_value = 260
    v.eval_pool = Mock()
    v.eval_pool.sample_batch.return_value = ([[i] for i in range(128)], None)
    v.tokenizer = None
    v.gpu_pool = g = Mock(num_gpus=8)
    g.eval_base.return_value = dict(
        loss_a=10.0,
        loss_b=10.0,
        per_seq_a=[10.0] * 64,
        per_seq_b=[10.0] * 64,
        per_tok_a=[10.0] * 128,
        tokens_b=128,
    )
    if per_seq_a_subs is None:
        g.eval_trials_parallel.return_value = [
            (i, dict(mean_loss=9.5, per_seq=[9.5] * 64, per_tok=([9.0, 10.0] if i == 0 else [10.0, 9.0]) * 64))
            for i in range(n_subs)
        ]
    else:
        g.eval_trials_parallel.return_value = per_seq_a_subs
    if line_losses is None:
        line_losses = [(1.0, dict(mean_loss=9.0, gpu_id=1))]
    g.eval_merged_trials_parallel.return_value = line_losses
    g.eval_loaded.return_value = dict(per_seq=[full_b] * 64, mean_loss=full_b)
    g.eval_subsets_parallel.return_value = [[9.25] * 64, [9.75] * 64]
    v.work_dir = v.checkpoints_dir = v.genesis_dir = tmp_path
    v.submission_window_blocks = 150
    v.public_base_url = "https://data.teutonic.ai"
    v.r2_pub = Mock()
    v._publish_dashboard = Mock()
    v._maybe_submit_weights = Mock()
    v._upload_checkpoint_dir = Mock(return_value="ckptsha")
    v._prune_old_local_checkpoints = Mock()
    return v, ep


def test_no_split_a_standalone_screen(tmp_path):
    # Candidate has noisy Split-A per-seq losses (vbar=0.05 < 2*SE) so Run 7 would have screened it out.
    # In Run 8, it still enters Fisher NNLS and advances the checkpoint.
    noisy_seq = [9.0 if i % 2 == 0 else 10.9 for i in range(64)]  # mean=9.95, vbar=0.05, SE~0.12
    noisy_tok = [9.0 if i % 2 == 0 else 10.9 for i in range(128)]
    v, ep = _make_mock_validator(
        tmp_path,
        n_subs=1,
        per_seq_a_subs=[(0, dict(mean_loss=9.95, per_seq=noisy_seq, per_tok=noisy_tok))],
        line_losses=[(0.5, dict(mean_loss=9.8, gpu_id=0))],
        full_b=9.5,
    )
    next_ep = v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.commit_merged_all.assert_called_once()
    assert next_ep["base_checkpoint_prefix"] == "checkpoints/run-0008/epoch_0000"
    subs = v.db.list_submissions(epoch=0)
    assert subs[0]["status"] == "accepted"
    assert subs[0]["credit"] == pytest.approx(0.5)


def test_line_search_alpha_zero_wins_ties(tmp_path):
    # Best nonzero alpha ties L_A0 = 10.0 -> alpha=0 wins, no step, zero credit.
    v, ep = _make_mock_validator(
        tmp_path,
        line_losses=[
            (0.25, dict(mean_loss=10.0, gpu_id=0)),
            (0.5, dict(mean_loss=10.2, gpu_id=1)),
            (1.0, dict(mean_loss=10.5, gpu_id=2)),
        ],
    )
    next_ep = v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.commit_merged_all.assert_not_called()
    v.gpu_pool.save_checkpoint.assert_not_called()
    v.gpu_pool.eval_loaded.assert_not_called()
    assert next_ep["base_checkpoint_prefix"] == "checkpoints/mech1/epoch_0000"
    for s in v.db.list_submissions(epoch=0):
        assert s["status"] == "discarded"
        assert s["line_alpha"] == 0.0
        assert s["credit"] == 0.0


def test_positive_step_with_zero_split_b_credit_advances_checkpoint(tmp_path):
    # Split A improves (10.0 -> 9.0 at alpha=1.0), but Split B worsens (10.0 -> 10.4, credit=0).
    # Run 8 MUST still commit the merge and advance the checkpoint!
    v, ep = _make_mock_validator(
        tmp_path,
        line_losses=[(1.0, dict(mean_loss=9.0, gpu_id=1))],
        full_b=10.4,
    )
    next_ep = v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.commit_merged_all.assert_called_once()
    v.gpu_pool.save_checkpoint.assert_called_once()
    v.gpu_pool.eval_subsets_parallel.assert_not_called()
    assert next_ep["base_checkpoint_prefix"] == "checkpoints/run-0008/epoch_0000"
    ep0 = v.db.get_epoch(0)
    assert ep0["accepted_submissions"] == 2
    assert ep0["merged_checkpoint_prefix"] == "checkpoints/run-0008/epoch_0000"
    assert ep0["final_loss_a"] == pytest.approx(9.0)
    assert ep0["final_loss_b"] == pytest.approx(10.4)
    for s in v.db.list_submissions(epoch=0):
        assert s["status"] == "accepted"
        assert s["line_alpha"] > 0.0
        assert s["credit"] == 0.0


def test_no_valid_direction_means_no_step(tmp_path):
    # Both candidates worsen every token on Split A -> NNLS returns w=0 (valid=False) -> no step.
    v, ep = _make_mock_validator(
        tmp_path,
        n_subs=2,
        per_seq_a_subs=[
            (0, dict(mean_loss=11.0, per_seq=[11.0] * 64, per_tok=[11.0] * 128)),
            (1, dict(mean_loss=12.0, per_seq=[12.0] * 64, per_tok=[12.0] * 128)),
        ],
    )
    next_ep = v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.eval_merged_trials_parallel.assert_not_called()
    v.gpu_pool.commit_merged_all.assert_not_called()
    v.gpu_pool.save_checkpoint.assert_not_called()
    assert next_ep["base_checkpoint_prefix"] == "checkpoints/mech1/epoch_0000"
    for s in v.db.list_submissions(epoch=0):
        assert s["status"] == "discarded"
        assert s["credit"] == 0.0


def test_banzhaf_pool_and_audit_math(tmp_path):
    v, ep = _make_mock_validator(tmp_path, full_b=9.0)
    v._evaluate_and_close_epoch(ep, 251)
    rec = json.loads((tmp_path / "epochs.jsonl").read_text())
    assert rec["credit_rule"] == bz.credit_rule(0)
    assert rec["banzhaf"]["method"] == "exact"
    assert rec["banzhaf"]["uids"] == [201, 202]
    assert rec["banzhaf"]["mean_loss_b"] == {"0": 10.0, "1": 9.25, "2": 9.75, "3": 9.0}
    # Verify exact Banzhaf shares: uid 201 marginal = 0.75, uid 202 marginal = 0.25
    subs = rec["submissions"]
    assert subs[0]["banzhaf_raw"] == pytest.approx(0.75)
    assert subs[0]["banzhaf_share"] == pytest.approx(0.75)
    assert subs[0]["credit"] == pytest.approx(0.75)
    assert subs[1]["banzhaf_raw"] == pytest.approx(0.25)
    assert subs[1]["banzhaf_share"] == pytest.approx(0.25)
    assert subs[1]["credit"] == pytest.approx(0.25)


def test_stacked_run6_and_run7_carryover_preserved_with_decay(tmp_path):
    # Simulate Run 7 DB that already holds Run 6 carryover + its own Run 7 accepted credits.
    r7_path = tmp_path / "run7_state.db"
    r7 = SyncStateDB(r7_path)
    r7.set_meta("run_id", "run-0007")
    # Insert a Run 6 carryover row into Run 7's sync_carryover_scores
    r7._conn.execute(
        """
        INSERT INTO sync_carryover_scores
            (source_run, seq, uid, hotkey, block_number, delta_loss, se, credit)
        VALUES ('run-0006', 1, 10, 'hk_r6', 9820000, 1.0, 0.0, 4.0)
        """
    )
    # Insert a Run 7 epoch & accepted submission (rowid=1, same seq=1 as Run 6 row!)
    r7.open_epoch(
        epoch=0,
        open_block=9820900,
        close_block=9821050,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir="/root/genesis/epoch_0000",
    )
    r7.insert_submission(
        epoch=0,
        block_number=9820950,
        extrinsic_index=0,
        uid=20,
        hotkey="hk_r7",
        sha256_hex="a" * 64,
        object_key="k",
        commit_timestamp_utc="2026-12-28T00:00:00Z",
    )
    r7.update_submission(0, 9820950, 0, status="accepted", delta_loss_b=2.0, se_b=0.1, credit=1.8)
    r7.close()

    # Import into Run 8 DB
    r8 = SyncStateDB(tmp_path / "run8_state.db")
    r8.set_meta("run_id", "run-0008")
    n_imp = r8.import_sync_carryover(r7_path)
    assert n_imp == 2  # Both Run 6 carryover AND Run 7 credit imported without collision!
    # Idempotent re-import
    assert r8.import_sync_carryover(r7_path) == 0

    events = r8.get_all_pay_events()
    assert len(events) == 2
    # Check 900-block half-life decay at block 9821950:
    # hk_r6 age = 1950 -> 4.0 * 2^(-1950/900)
    # hk_r7 age = 900  -> 1.8 * 2^(-900/900) = 0.9
    scores, weights = compute_sync_decayed_weights(
        events,
        {"hk_r6": 10, "hk_r7": 20},
        current_block=9821950,
    )
    exp_r6 = 4.0 * (2.0 ** (-1950.0 / 900.0))
    exp_r7 = 1.8 * 0.5
    assert scores["hk_r6"] == pytest.approx(exp_r6)
    assert scores["hk_r7"] == pytest.approx(exp_r7)
    assert weights[10] == pytest.approx(exp_r6 / (exp_r6 + exp_r7))
    assert weights[20] == pytest.approx(exp_r7 / (exp_r6 + exp_r7))
    r8.close()


def test_run8_epoch_credit_cap_and_all_valid_manifest(tmp_path):
    """From ALL_VALID_FIRST_EPOCH, epoch credit is capped at 1.0 and manifest advertises activation."""
    v, ep = _make_mock_validator(tmp_path, n_subs=2, full_b=3.0)  # dLB = 7.0 -> capped at 1.0
    ep = v.db.open_epoch(
        epoch=bz.ALL_VALID_FIRST_EPOCH,
        open_block=500,
        close_block=650,
        base_checkpoint_prefix="checkpoints/mech1/epoch_0000",
        base_checkpoint_local_dir=str(tmp_path),
    )
    for i in range(2):
        v.db.insert_submission(
            epoch=bz.ALL_VALID_FIRST_EPOCH,
            block_number=510 + i,
            extrinsic_index=0,
            uid=301 + i,
            hotkey=f"hk_cap_{i}",
            sha256_hex=f"a{i:063d}",
            object_key=f"submissions/u{301 + i}_s0.safetensors",
            commit_timestamp_utc="2026-12-28T00:00:00Z",
        )
        v.db.update_submission(
            bz.ALL_VALID_FIRST_EPOCH,
            510 + i,
            0,
            status="valid",
            local_path=str(tmp_path / f"sub_cap_{i}.safetensors"),
        )
    v.gpu_pool.eval_subsets_parallel.return_value = [[5.0] * 64, [8.0] * 64]
    new_ep = v._evaluate_and_close_epoch(ep, 651)
    subs = v.db.list_submissions(epoch=bz.ALL_VALID_FIRST_EPOCH)
    assert sum(s["credit"] for s in subs) == pytest.approx(bz.EPOCH_CREDIT_CAP)
    v._publish_latest_manifest(new_ep, 660)
    ev = v.r2_pub.publish_json.call_args.args[1]["eval"]
    assert ev["credit_rule"] == bz.CREDIT_RULE
    assert ev["banzhaf_all_valid_from_epoch"] == bz.ALL_VALID_FIRST_EPOCH
    assert ev["epoch_credit_cap"] == bz.EPOCH_CREDIT_CAP
