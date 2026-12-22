"""Whole-document packing for Mechanism 1 eval rounds (4096-token sequences x 256 per round)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from teutonic_m1.data.teutonic_dataset import EpochSampler, SimpleByteTokenizer, pack_whole_documents

EOS = 256  # SimpleByteTokenizer default eos id


def _doc(tag: int, n: int) -> list[int]:
    """A synthetic tokenized doc of n tokens (including trailing EOS); body tokens encode tag."""
    return [1 + (tag % 200)] * (n - 1) + [EOS]


def test_short_docs_stay_whole_and_start_new_row_when_not_fitting() -> None:
    docs = [(f"d{i}", _doc(i, n)) for i, n in enumerate([10, 12, 15, 7, 20])]
    rows, ids = pack_whole_documents(docs, n_seqs=10, seq_len=32)
    # 10+12 = 22, +15 > 32 -> new row; 15+7 = 22, +20 > 32 -> new row; 20 alone.
    assert [len(r) for r in rows] == [22, 22, 20]
    assert ids == [["d0", "d1"], ["d2", "d3"], ["d4"]]
    # Every doc appears intact and in order.
    flat = [t for r in rows for t in r]
    assert flat == [t for _, d in docs for t in d]
    for r in rows:
        assert r.count(EOS) >= 1 and r[-1] == EOS


def test_long_docs_split_into_consecutive_chunks() -> None:
    long = _doc(5, 75)
    docs = [("a", _doc(1, 6)), ("L", long), ("b", _doc(2, 4))]
    rows, ids = pack_whole_documents(docs, n_seqs=10, seq_len=32)
    assert ids[0] == ["a"] and len(rows[0]) == 6  # partial row closed before the long doc
    assert rows[1] == long[:32] and rows[2] == long[32:64]
    assert rows[3] == long[64:] + _doc(2, 4)  # remainder starts a row that later docs may fill
    assert ids[1] == ["L"] and ids[2] == ["L"] and ids[3] == ["L", "b"]
    assert all(len(r) <= 32 for r in rows)


def test_rows_are_not_padded_and_capped_at_n_seqs() -> None:
    docs = [(f"d{i}", _doc(i, 9)) for i in range(100)]
    rows, ids = pack_whole_documents(docs, n_seqs=5, seq_len=32)
    assert len(rows) == 5 and len(ids) == 5
    # 3 docs of 9 fit per row (27), the 4th would exceed 32.
    assert all(len(r) == 27 for r in rows)
    # No padding: concatenating rows reproduces the consumed docs exactly.
    flat = [t for r in rows for t in r]
    assert flat == [t for _, d in docs[:15] for t in d]


def test_exact_fit_closes_row() -> None:
    docs = [("a", _doc(1, 16)), ("b", _doc(2, 16)), ("c", _doc(3, 3))]
    rows, ids = pack_whole_documents(docs, n_seqs=5, seq_len=32)
    assert [len(r) for r in rows] == [32, 3]
    assert ids == [["a", "b"], ["c"]]


def _sampler(seed: int, n_docs: int = 3000) -> EpochSampler:
    rng = np.random.default_rng(123)
    docs = []
    for i in range(n_docs):
        n = int(rng.integers(20, 400)) if i % 50 else int(rng.integers(1500, 3000))
        docs.append(f"doc {i} " + "word " * n)
    return EpochSampler(seed=seed, offline=True, offline_texts=docs, tokenizer=SimpleByteTokenizer())


def test_defaults_return_256_sequences_of_at_most_4096_deterministic() -> None:
    import teutonic_m1.cli as cli

    a = cli._build_validator_parser().parse_args(
        ["run-epoch", "--epoch", "0", "--base-checkpoint", "x", "--eval-server-url", "u"]
    )
    assert (a.eval_seqs, a.eval_seq_len) == (256, 4096)
    s1, s2, s3 = _sampler(42), _sampler(42), _sampler(43)
    kw = dict(epoch=47, round_index=0, eval_tokens=a.eval_seqs * a.eval_seq_len, seq_len=a.eval_seq_len)
    r1, id1 = s1.sample_eval_round(**kw, used_docs=set())
    r2, id2 = s2.sample_eval_round(**kw, used_docs=set())
    r3, _ = s3.sample_eval_round(**kw, used_docs=set())
    assert r1 == r2 and id1 == id2
    assert r1 != r3
    assert len(r1) == 256
    assert all(2 <= len(row) <= 4096 for row in r1)
    assert len(id1) == 256  # one doc-id entry per sequence (paired per-sequence losses)
    total = sum(len(r) for r in r1)
    assert total <= 256 * 4096


def test_rounds_do_not_share_documents() -> None:
    s = _sampler(7)
    seen: set = set()
    sets = []
    for r in range(3):
        _, ids = s.sample_eval_round(epoch=3, round_index=r, eval_tokens=64 * 256, seq_len=256, used_docs=seen)
        docs = {d for entry in ids for d in entry.split(",")}
        for prev in sets:
            assert not (docs & prev)
        sets.append(docs)


def test_miner_training_slices_unchanged_concatenation() -> None:
    # sample_epoch (miner train + legacy eval slice) keeps the flat concatenation behaviour.
    s = _sampler(1, n_docs=400)
    ep = s.sample_epoch(epoch=0, n_miners=2, train_tokens_per_miner=128, eval_tokens=128, seq_len=32)
    assert ep.eval_tokens.shape == (4, 32)
    assert ep.miner_train[0].shape == (4, 32)


def test_publication_description_mentions_packing() -> None:
    from teutonic_m1.storage import publication

    assert "whole" in publication.EVAL_SAMPLING_DESCRIPTION.lower()
