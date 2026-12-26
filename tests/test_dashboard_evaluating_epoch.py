"""An epoch that is still evaluating must show EVALUATING + provisional live scores, never ZERO REWARD."""

import json

from teutonic_m1.dashboard.live import build_live_dashboard
from teutonic_m1.storage.state_db import ValidatorStateStore


def _db(tmp_path, epoch3_status="evaluating", scored=True):
    db = ValidatorStateStore(tmp_path / "s.db")
    # Epoch 2: published, UID 259 merged, UID 46 zero reward.
    db.record_epoch_open(2, 9766828)
    db.upsert_submission(2, 259, hotkey="5C", committed_sha256="c2", commit_block=9766949)
    db.upsert_submission(2, 46, hotkey="5E", committed_sha256="e2", commit_block=9766866)
    db.upsert_score(2, 259, raw_delta=0.034, marginal_lcb=0.0338, normalized_weight=0.601)
    db.upsert_score(2, 46, raw_delta=-0.018, marginal_lcb=0.0, normalized_weight=0.0)
    db.update_epoch(2, status="published")
    # Epoch 3: closed for the fixed window and now evaluating.
    db.record_epoch_open(3, 9766978)
    for uid in (41, 46, 235, 259, 291):
        db.upsert_submission(3, uid, hotkey=f"5{uid}", committed_sha256=f"s{uid}", commit_block=9767100 + uid % 10)
    if scored:
        db.start_eval_job(3, "coalition", "41,46,235,259,291")
        db.complete_eval_job(3, "coalition", "41,46,235,259,291", mean_loss=4.0585, per_doc_losses=[4.0] * 8)
    db.update_epoch(3, status=epoch3_status)
    db.record_epoch_open(4, 9767128)
    return db


def _live_eval(epoch=3):
    return {
        "schema_version": 1, "epoch": epoch, "round": 1, "rounds_completed": 2,
        "coalition_loss": 4.0603, "n_docs": 2048,
        "miners": [
            {"uid": 41, "loo_loss": 4.0816, "raw_delta": 0.0214, "marginal_lcb": 0.0211,
             "provisional_weight": 0.4228, "projected_merge": True},
            {"uid": 46, "loo_loss": 4.0474, "raw_delta": -0.0129, "marginal_lcb": 0.0,
             "provisional_weight": 0.0, "projected_merge": False},
            {"uid": 235, "loo_loss": 4.0527, "raw_delta": -0.0075, "marginal_lcb": 0.0,
             "provisional_weight": 0.0, "projected_merge": False},
            {"uid": 259, "loo_loss": 4.0881, "raw_delta": 0.0279, "marginal_lcb": 0.0275,
             "provisional_weight": 0.5506, "projected_merge": True},
            {"uid": 291, "loo_loss": 4.0509, "raw_delta": -0.0094, "marginal_lcb": 0.0,
             "provisional_weight": 0.0, "projected_merge": False},
        ],
    }


def _build(db, live_eval=None):
    return build_live_dashboard(epoch=3, k=8, max_wait_blocks=150, start_block=9766978,
                                current_block=9767168, status="evaluating", base_sha256="b3",
                                state_db=db, live_eval=live_eval, eval_seq_len=1024)


def _epoch(d, e):
    return next(r for r in d["epochs"] if r["epoch"] == e)


def test_evaluating_epoch_before_round_0_is_evaluating_not_zero_reward(tmp_path):
    db = _db(tmp_path, scored=False)
    d = _build(db, live_eval=None)
    rows = [h for h in d["history"] if h["epoch"] == 3]
    assert len(rows) == 5
    assert {h["status"] for h in rows} == {"evaluating"}
    assert all(h["merged"] is False and h["provisional"] is True for h in rows)
    assert all(h["reward_weight"] is None and h["reward_pct"] is None for h in rows)
    assert all(h["projected_merge"] is None for h in rows)
    ep = _epoch(d, 3)
    assert ep["status"] == "evaluating" and ep["finalized"] is False
    assert ep["n_merged"] is None and ep["n_projected_merge"] is None
    assert not any(h["status"] == "zero_reward" and h["epoch"] == 3 for h in d["history"])
    json.dumps(d, allow_nan=False)
    db.close()


def test_evaluating_epoch_with_live_eval_gets_provisional_weights(tmp_path):
    db = _db(tmp_path)
    d = _build(db, live_eval=_live_eval())
    rows = {h["uid"]: h for h in d["history"] if h["epoch"] == 3}
    assert set(rows) == {41, 46, 235, 259, 291}
    assert all(h["status"] == "evaluating" for h in rows.values())
    assert rows[259]["marginal_lcb"] == 0.0275
    assert rows[259]["delta_vs_base"] == 0.0279
    assert rows[259]["reward_weight"] == 0.5506
    assert abs(rows[259]["reward_pct"] - 55.06) < 1e-9
    assert rows[259]["projected_merge"] is True and rows[41]["projected_merge"] is True
    assert rows[46]["projected_merge"] is False and rows[46]["reward_pct"] == 0.0
    assert rows[259]["loo_loss"] == 4.0881
    assert all(h["merged"] is False and h["provisional"] is True for h in rows.values())
    ep = _epoch(d, 3)
    assert ep["status"] == "evaluating" and ep["n_merged"] is None
    assert ep["n_projected_merge"] == 2
    assert "zero_reward" not in {h["status"] for h in d["history"] if h["epoch"] == 3}
    json.dumps(d, allow_nan=False)
    db.close()


def test_live_eval_for_other_epoch_is_not_applied(tmp_path):
    db = _db(tmp_path)
    d = _build(db, live_eval=_live_eval(epoch=2))
    rows = [h for h in d["history"] if h["epoch"] == 3]
    assert all(h["status"] == "evaluating" and h["reward_weight"] is None for h in rows)
    assert _epoch(d, 3)["n_projected_merge"] is None
    db.close()


def test_published_epochs_keep_final_statuses(tmp_path):
    db = _db(tmp_path)
    d = _build(db, live_eval=_live_eval())
    rows = {h["uid"]: h for h in d["history"] if h["epoch"] == 2}
    assert rows[259]["status"] == "merged" and rows[259]["merged"] is True
    assert rows[46]["status"] == "zero_reward"
    assert rows[259]["provisional"] is False
    ep = _epoch(d, 2)
    assert ep["status"] == "published" and ep["n_merged"] == 1
    # Only published epochs count as completed / merged.
    assert d["network"]["epochs_completed"] == 1
    assert d["network"]["merged_loras"] == 1
    db.close()


def test_closed_unpublished_epoch_is_not_zero_reward(tmp_path):
    db = _db(tmp_path, epoch3_status="closed")
    d = _build(db, live_eval=_live_eval())
    rows = [h for h in d["history"] if h["epoch"] == 3]
    assert rows and {h["status"] for h in rows} == {"closed"}
    assert _epoch(d, 3)["n_merged"] is None
    db.close()


def test_index_html_renders_evaluating_badge():
    from pathlib import Path
    import teutonic_m1.dashboard as dash

    html = (Path(dash.__file__).parent / "template.html").read_text()
    assert 'value="evaluating">EVALUATING<' in html
    assert "mergedCell(r)" in html and "prov." in html


def test_total_delta_uses_initial_and_latest_coalition(tmp_path):
    db = _db(tmp_path)
    db.start_eval_job(2, "coalition", "46,259")
    db.complete_eval_job(2, "coalition", "46,259", mean_loss=4.0419, per_doc_losses=[4.0] * 8)
    d = _build(db, live_eval=_live_eval())
    # initial = first published coalition (epoch 2 here), latest = live coalition of epoch 3
    assert abs(d["network"]["total_delta"] - (4.0603 - 4.0419)) < 1e-9
    assert _epoch(d, 3)["coalition_loss"] == 4.0603
    db.close()


def test_index_html_uses_loo_columns_and_gain_colors():
    from pathlib import Path
    import teutonic_m1.dashboard as dash

    html = (Path(dash.__file__).parent / "template.html").read_text()
    assert "LOO LOSS" in html and "MARGINAL LCB" in html and "LOO GAIN (Δ)" in html
    assert "INDIVIDUAL LOSS" not in html and "SHAPLEY" not in html and "Δ VS BASE" not in html
    assert 'const gainTone = value => value > 0 ? "good" : value < 0 ? "bad" : "";' in html
    assert "gainTone(r.delta_vs_base)" in html
    assert "fixed(r.loo_loss ?? r.individual_loss)" in html
    assert "fixed(r.marginal_lcb ?? r.shapley)" in html


def test_published_multi_round_epoch_uses_cumulative_losses(tmp_path):
    db = _db(tmp_path)
    key = "41,46,235,259,291"
    db.update_epoch(3, status="published")
    db.start_eval_job(3, "coalition", key)
    db.complete_eval_job(3, "coalition", key, mean_loss=4.0288, per_doc_losses=[4.0] * 32)
    db.start_eval_job(3, "loo", "left_out=259|41,46,235,291")
    db.complete_eval_job(3, "loo", "left_out=259|41,46,235,291", mean_loss=4.0572, per_doc_losses=[4.0] * 32)
    for rnd, loss in ((1, 4.0585), (2, 3.9817), (3, 4.0131)):
        db.start_eval_job(3, "coalition", f"round={rnd}|{key}")
        db.complete_eval_job(3, "coalition", f"round={rnd}|{key}", mean_loss=loss, per_doc_losses=[4.0] * 8)
        db.start_eval_job(3, "loo", f"round={rnd}|left_out=259|41,46,235,291")
        db.complete_eval_job(3, "loo", f"round={rnd}|left_out=259|41,46,235,291", mean_loss=4.04, per_doc_losses=[4.0] * 8)
    d = _build(db, live_eval=None)
    ep = _epoch(d, 3)
    assert ep["coalition_loss"] == 4.0288 and ep["eval_sequences"] == 32
    row = next(h for h in d["history"] if h["epoch"] == 3 and h["uid"] == 259)
    assert row["loo_loss"] == 4.0572
    db.close()
