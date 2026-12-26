"""Regression: validator run-epoch samples an eval-only slice (n_miners=0, train_tokens_per_miner=0)."""

import numpy as np
import pytest

from teutonic_m1.data.teutonic_dataset import EpochSampler


def test_eval_only_sampling_matches_eval_slice_of_full_sampling(tmp_path):
    full = EpochSampler(seed=123, cache_dir=tmp_path / "a", offline=True).sample_epoch(
        epoch=0, n_miners=3, train_tokens_per_miner=256, eval_tokens=512, seq_len=32
    )
    only = EpochSampler(seed=123, cache_dir=tmp_path / "b", offline=True).sample_epoch(
        epoch=0, n_miners=0, train_tokens_per_miner=0, eval_tokens=512, seq_len=32
    )
    assert only.miner_train == {}
    assert only.eval_tokens.shape == (16, 32)
    # Eval slice is drawn first, so eval-only sampling yields the identical eval set.
    assert np.array_equal(only.eval_tokens, full.eval_tokens)
    assert only.doc_ids["eval"] == full.doc_ids["eval"]
    assert len(only.eval_token_lists()) == 16


def test_eval_only_sampling_is_cached_and_deterministic(tmp_path):
    s = EpochSampler(seed=5, cache_dir=tmp_path / "c", offline=True)
    a = s.sample_epoch(epoch=2, n_miners=0, train_tokens_per_miner=0, eval_tokens=1024 * 4, seq_len=64)
    b = s.sample_epoch(epoch=2, n_miners=0, train_tokens_per_miner=0, eval_tokens=1024 * 4, seq_len=64)
    assert np.array_equal(a.eval_tokens, b.eval_tokens)


@pytest.mark.parametrize("n_miners,train", [(2, 0), (0, -1), (1, -5)])
def test_zero_train_tokens_still_rejected_when_miners_requested(tmp_path, n_miners, train):
    s = EpochSampler(seed=1, cache_dir=tmp_path / "d", offline=True)
    with pytest.raises(ValueError):
        s.sample_epoch(epoch=0, n_miners=n_miners, train_tokens_per_miner=train, eval_tokens=64, seq_len=16)


def test_zero_eval_tokens_rejected(tmp_path):
    s = EpochSampler(seed=1, cache_dir=tmp_path / "e", offline=True)
    with pytest.raises(ValueError):
        s.sample_epoch(epoch=0, n_miners=0, train_tokens_per_miner=0, eval_tokens=0, seq_len=16)


def test_validator_run_epoch_uses_eval_only_sampling():
    import inspect

    from teutonic_m1 import cli

    src = inspect.getsource(cli.validator_main)
    assert "n_miners=0" in src and "train_tokens_per_miner=0" in src
    assert "eval_seqs = ep_data.eval_token_lists()" in src
