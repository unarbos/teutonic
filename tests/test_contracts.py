from teutonic_m1 import config
from teutonic_m1.contracts import LoraRef, LossResult, positive_shapley_weights


def test_constants():
    assert config.VOCAB_SIZE == 152576
    assert config.DEFAULT_QUORUM_K == 16


def test_positive_shapley_weights():
    w = positive_shapley_weights({1: 0.3, 2: -0.1, 3: 0.1})
    assert abs(w[1] - 0.75) < 1e-12 and w[2] == 0.0 and abs(w[3] - 0.25) < 1e-12
    assert positive_shapley_weights({1: -1.0}) == {1: 0.0}


def test_dataclasses():
    assert LoraRef(1, 0, "/x", "ab").uid == 1
    assert LossResult(1.0, 10).per_seq_nll == []
