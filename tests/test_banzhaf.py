"""Split B attribution and validator integration, without a chain, R2 or CUDA."""

import json
from queue import Queue
from unittest.mock import Mock

import numpy as np
import pytest

from teutonic_m1.sync import banzhaf as bz
from teutonic_m1.sync.gpu_worker import SyncGpuPool
from teutonic_m1.sync.state_db import SyncStateDB
from teutonic_m1.sync.validator import SyncResidualValidator, compute_sync_decayed_weights


def game(n, gain):
    paths = [(str(i), (i + 1) / 20) for i in range(n)]

    def evaluate(jobs, alpha):
        assert alpha == 1.5
        assert all(p in paths for job in jobs for p in job)
        return [[100 - gain({int(p) for p, w in job})] * 2 for job in jobs]

    return bz.attribute(paths, 1.5, 123, [100] * 2, [100 - gain(set(range(n)))] * 2, evaluate)


def test_exact_interaction_negative_dummy():
    out = game(4, lambda s: 8 * ({0, 1, 2} <= s) - 3 * (1 in s))
    np.testing.assert_allclose(out.raw, [2, -1, 2, 0])
    np.testing.assert_allclose(out.share, [.5, 0, .5, 0])
    assert out.audit["method"] == "exact"
    assert len(out.audit["mean_loss_b"]) == 16
    assert not game(3, lambda s: int(len(s) in [1, 3])).share.any()


def test_single_no_extra_trials():
    ev = Mock(side_effect=AssertionError("endpoints should be reused"))
    out = bz.attribute([("x", 1)], 1, 8, [3, 4], [1, 2], ev)
    np.testing.assert_allclose(out.share, [1])
    np.testing.assert_allclose(out.raw, [2])


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 9, 16, 17, 55])
def test_bounded_masks(n):
    masks = bz.masks_for(n, 123)
    assert masks == bz.masks_for(n, 123)
    assert len(masks) == (2 ** n if n <= 4 else 16 if n <= 8 else 32)
    assert all(((1 << n) - 1) ^ m in masks for m in masks)
    assert all(sum(m >> i & 1 for m in masks) * 2 == len(masks) for i in range(n))
    out = game(n, lambda s: sum(i + 1 for i in s))
    assert out.share.sum() == pytest.approx(1)
    if n <= 16:
        np.testing.assert_allclose(out.raw, np.arange(1, n + 1))


@pytest.mark.parametrize("bad", [[], [[1], [1, 2]], [[np.nan], [0]]])
def test_bad_trial_rejected(bad):
    with pytest.raises(ValueError):
        bz.attribute([("a", .25), ("b", .75)], 1, 1, [3], [1], lambda *_: bad)


def test_pool_preserves_job_weights_and_order():
    pool = SyncGpuPool.__new__(SyncGpuPool)
    pool._req_counter = 0
    pool.num_gpus = 2
    pool._cmd_qs = [Queue(), Queue()]
    pool._res_qs = [Queue(), Queue()]
    pool._res_qs[0].put(dict(req_id=-1))
    for req in (1, 2, 3):
        gid = 0 if req == 1 else 1
        pool._res_qs[gid].put(dict(req_id=req, ok=True, per_seq=[req]))
    jobs = [[("a", .2)], [("b", .3)], [("c", .5)]]
    assert pool.eval_subsets_parallel(jobs, 2, [[1]]) == [[1], [2], [3]]
    cmds = [pool._cmd_qs[gid].get_nowait() for gid in (0, 1, 1)]
    assert [c["weighted_paths"] for c in cmds] == jobs
    assert all(c["alpha"] == 2 and c["seqs"] == [[1]] for c in cmds)


def validator(tmp_path, epoch, full=9.0):
    v = SyncResidualValidator.__new__(SyncResidualValidator)
    v.db = SyncStateDB(tmp_path / "db")
    ep = v.db.open_epoch(epoch=epoch, open_block=100, close_block=250,
                         base_checkpoint_prefix="base", base_checkpoint_local_dir=str(tmp_path))
    for i in range(2):
        v.db.insert_submission(epoch=epoch, block_number=110 + i, extrinsic_index=0,
                               uid=101 + i, hotkey=f"h{i}", sha256_hex=str(i) * 64,
                               object_key=f"update{i}", commit_timestamp_utc="2026-12-28T00:00:00Z")
        v.db.update_submission(epoch, 110 + i, 0, status="valid", local_path=str(tmp_path / str(i)))
    v.chain = Mock()
    v.chain.get_block_hash.return_value = "0xab"
    v.chain.current_block.return_value = 260
    v.eval_pool = Mock()
    v.eval_pool.sample_batch.return_value = ([[i] for i in range(128)], None)
    v.tokenizer = None
    v.gpu_pool = g = Mock(num_gpus=8)
    g.eval_base.return_value = dict(loss_a=10, loss_b=10, per_seq_a=[10]*64, per_seq_b=[10]*64,
                                    per_tok_a=[10]*128, tokens_b=128)
    g.eval_trials_parallel.return_value = [
        (i, dict(mean_loss=9.5, per_seq=[9.5]*64, per_tok=([9, 10] if i == 0 else [10, 9])*64))
        for i in range(2)
    ]
    g.eval_merged_trials_parallel.return_value = [(1, dict(mean_loss=9, gpu_id=1))]
    g.eval_loaded.return_value = dict(per_seq=[full]*64, mean_loss=full)
    g.eval_subsets_parallel.return_value = [[9.25]*64, [9.75]*64]
    v.work_dir = v.checkpoints_dir = v.genesis_dir = tmp_path
    v.submission_window_blocks = 150
    v.public_base_url = "https://example.org"
    v.r2_pub = Mock()
    v._publish_dashboard = Mock()
    v._maybe_submit_weights = Mock()
    v._upload_checkpoint_dir = Mock(return_value="digest")
    v._prune_old_local_checkpoints = Mock()
    return v, ep


def test_epoch_credit_publishing_and_decay(tmp_path):
    v, ep = validator(tmp_path, bz.FIRST_EPOCH)
    new_ep = v._evaluate_and_close_epoch(ep, 251)
    assert new_ep["epoch"] == bz.FIRST_EPOCH + 1
    jobs, a, seqs = v.gpu_pool.eval_subsets_parallel.call_args.args
    assert seqs == [[i] for i in range(64, 128)]
    # Symmetric candidates get equal Fisher coefficients, applied directly (not normalized to sum 1).
    w_jobs = [job[0][1] for job in jobs]
    assert w_jobs[0] == pytest.approx(w_jobs[1]) and w_jobs[0] > 0
    v.gpu_pool.commit_merged_all.assert_called_once_with(jobs[0] + jobs[1], a)
    ep = json.loads((tmp_path / "epochs.jsonl").read_text())
    assert ep["banzhaf"]["uids"] == [101, 102]
    assert ep["banzhaf"]["mean_loss_b"] == {"0": 10, "1": 9.25, "2": 9.75, "3": 9}
    for s, share in zip(ep["submissions"], [.75, .25]):
        assert s["fisher_share"] == pytest.approx(.5)
        assert s["banzhaf_raw"] == s["banzhaf_share"] == s["credit"] == share
    events = v.db.get_all_pay_events()
    scores, weights = compute_sync_decayed_weights(events, {"h0": 101, "h1": 102}, current_block=1150)
    assert scores == pytest.approx({"h0": .375, "h1": .125})
    assert weights == pytest.approx({101: .75, 102: .25})
    v._publish_latest_manifest(new_ep, 260)
    assert v.r2_pub.publish_json.call_args.args[1]["eval"]["credit_rule"] == bz.credit_rule(new_ep["epoch"])


def test_merged_but_harmful_gets_zero(tmp_path):
    v, ep = validator(tmp_path, bz.FIRST_EPOCH)
    v.gpu_pool.eval_subsets_parallel.return_value = [[8]*64, [9.5]*64]
    v._evaluate_and_close_epoch(ep, 251)
    a, b = v.db.list_submissions(epoch=ep["epoch"])
    assert a["credit"] == 1
    assert b["banzhaf_raw"] == -.25 and b["credit"] == 0
    assert b["status"] == "accepted" and b["line_alpha"] > 0


def test_positive_step_zero_split_b_credit_still_commits(tmp_path):
    v, ep = validator(tmp_path, bz.FIRST_EPOCH, full=11)
    v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.eval_subsets_parallel.assert_not_called()
    assert v.gpu_pool.commit_merged_all.called
    for s in v.db.list_submissions(epoch=bz.FIRST_EPOCH):
        assert s["status"] == "accepted"
        assert s["line_alpha"] > 0
        assert s["banzhaf_raw"] is None
        assert s["credit"] == pytest.approx(0.0)


def test_missing_trial_stops_before_commit(tmp_path):
    v, ep = validator(tmp_path, bz.FIRST_EPOCH)
    v.gpu_pool.eval_subsets_parallel.return_value = []
    with pytest.raises(ValueError, match="Incomplete"):
        v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.commit_merged_all.assert_not_called()
    assert v.db.get_all_pay_events() == []


def test_upgrade_is_additive_and_idempotent(tmp_path):
    v, ep = validator(tmp_path, 0, full=11)
    v._evaluate_and_close_epoch(ep, 251)
    before = v.db.get_all_pay_events()
    for field in ("banzhaf_share", "banzhaf_raw"):
        v.db._conn.execute(f"ALTER TABLE sync_submissions DROP COLUMN {field}")
    v.db.close()
    for _ in range(2):
        db = SyncStateDB(tmp_path / "db")
        assert db.get_all_pay_events() == before
        assert db.get_latest_epoch()["epoch"] == 1
        assert all(s["banzhaf_raw"] is None for s in db.list_submissions(epoch=ep["epoch"]))
        db.close()


def test_excluded_update_is_dummy(tmp_path, monkeypatch):
    v, ep = validator(tmp_path, bz.FIRST_EPOCH)
    monkeypatch.setattr("teutonic_m1.sync.validator.solve_fisher_merge", lambda *a, **kw: Mock(
        valid=True, w_norm=np.array([0., 1.]), share=np.array([0., 1.]), eps=1e-6))
    v._evaluate_and_close_epoch(ep, 251)
    v.gpu_pool.eval_subsets_parallel.assert_not_called()
    a, b = v.db.list_submissions(epoch=ep["epoch"])
    assert a["banzhaf_share"] == a["credit"] == 0 and a["status"] == "discarded"
    assert b["banzhaf_share"] == b["credit"] == 1
    assert json.loads((tmp_path / "epochs.jsonl").read_text())["banzhaf"]["uids"] == [102]


def test_all_valid_banzhaf_splits_collinear_and_caps_credit(tmp_path):
    """From ALL_VALID_FIRST_EPOCH, NNLS-dropped collinear files share Banzhaf credit and pool is capped at 1.0."""
    ep_num = bz.ALL_VALID_FIRST_EPOCH
    v, ep = validator(tmp_path, ep_num, full=2.0)  # dLB = 8.0 -> capped at 1.0
    # Candidate 0 drops [2.0, 0.5] across tokens; candidate 1 drops [2.0, 0.0] (overlapping).
    # Full NNLS gives candidate 0 positive weight and drops candidate 1 (w=0).
    v.gpu_pool.eval_trials_parallel.return_value = [
        (0, dict(mean_loss=8.75, per_seq=[8.75] * 64, per_tok=[8.0, 9.5] * 64)),
        (1, dict(mean_loss=9.0, per_seq=[9.0] * 64, per_tok=[8.0, 10.0] * 64)),
    ]
    # Only mask=2 ({1}) needs a GPU eval; mask=1 ({0}) matches full_job and reuses full loss (2.0)!
    v.gpu_pool.eval_subsets_parallel.return_value = [[2.8] * 64]
    new_ep = v._evaluate_and_close_epoch(ep, 251)
    assert new_ep["epoch"] == ep_num + 1

    # Exactly 1 GPU subset job (mask=2), because mask=1 reused the full merge!
    jobs, a, _ = v.gpu_pool.eval_subsets_parallel.call_args.args
    assert len(jobs) == 1 and jobs[0][0][0].endswith("/1")
    assert a == 1

    subs = v.db.list_submissions(epoch=ep_num)
    assert subs[0]["status"] == "accepted" and subs[0]["fisher_weight"] > 0
    assert subs[1]["status"] == "discarded" and subs[1]["fisher_weight"] == 0.0
    # raw[0] = 0.5 * ((10 - 2) + (2.8 - 2)) = 4.4; raw[1] = 0.5 * ((10 - 2.8) + (2 - 2)) = 3.6
    assert subs[0]["banzhaf_raw"] == pytest.approx(4.4)
    assert subs[1]["banzhaf_raw"] == pytest.approx(3.6)
    assert subs[0]["banzhaf_share"] == pytest.approx(4.4 / 8.0)
    assert subs[1]["banzhaf_share"] == pytest.approx(3.6 / 8.0)
    # Pool capped at EPOCH_CREDIT_CAP = 1.0 (not 8.0)!
    assert subs[0]["credit"] + subs[1]["credit"] == pytest.approx(bz.EPOCH_CREDIT_CAP)
    assert subs[0]["credit"] == pytest.approx(4.4 / 8.0)
    assert subs[1]["credit"] == pytest.approx(3.6 / 8.0)

    # Dropped-but-credited submission is included in pay events AND sync carryover.
    events = v.db.get_all_pay_events()
    assert len(events) == 2
    assert {e["uid"]: e["credit"] for e in events} == pytest.approx({101: 4.4 / 8.0, 102: 3.6 / 8.0})
    db2 = SyncStateDB(tmp_path / "next_run.db")
    assert db2.import_sync_carryover(tmp_path / "db") == 2
    db2.close()

    rec = json.loads((tmp_path / "epochs.jsonl").read_text())
    assert rec["credit_rule"] == bz.CREDIT_RULE
    assert rec["banzhaf"]["scope"] == "all_valid"
    assert rec["banzhaf"]["credit_cap"] == bz.EPOCH_CREDIT_CAP
    assert rec["banzhaf"]["uids"] == [101, 102]
    assert rec["banzhaf"]["mean_loss_b"] == pytest.approx({"0": 10.0, "1": 2.0, "2": 2.8, "3": 2.0})


def test_all_valid_harmful_file_gets_zero_and_zero_extra_evals(tmp_path):
    """A harmful file (negative vbar) gets 0 Banzhaf credit and incurs 0 extra GPU trials."""
    ep_num = bz.ALL_VALID_FIRST_EPOCH
    v, ep = validator(tmp_path, ep_num, full=9.2)
    v.gpu_pool.eval_trials_parallel.return_value = [
        (0, dict(mean_loss=9.2, per_seq=[9.2] * 64, per_tok=[9.2] * 128)),
        (1, dict(mean_loss=11.0, per_seq=[11.0] * 64, per_tok=[11.0] * 128)),
    ]
    v._evaluate_and_close_epoch(ep, 251)
    # mask=1 ({0}) matches full_job; mask=2 ({1}) has invalid NNLS -> empty -> base loss!
    v.gpu_pool.eval_subsets_parallel.assert_not_called()
    a, b = v.db.list_submissions(epoch=ep_num)
    assert a["credit"] == pytest.approx(0.8)
    assert b["banzhaf_raw"] == pytest.approx(0.0)
    assert b["banzhaf_share"] == pytest.approx(0.0)
    assert b["credit"] == pytest.approx(0.0)
