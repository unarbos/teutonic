"""Regression cases for opposing epoch 20 submissions, using tiny local tensors."""

import torch
from safetensors.torch import save_file

from teutonic_m1.contracts import LoraRef
from teutonic_m1.protocol.cancellation import cancelling_adapters


def adapter(root, uid, a=None, b=None, *, alpha=1, delta=None, embedding=False):
    path = root / str(uid)
    path.mkdir()
    tensors = {}
    if a is not None:
        for side, tensor in (("A", a), ("B", b)):
            suffix = f"lora_embedding_{side}" if embedding else f"lora_{side}.weight"
            tensors[f"base_model.model.model.embed_tokens.{suffix}"] = tensor.contiguous()
    if delta is not None:
        tensors["delta.model.norm.weight"] = torch.tensor(delta, dtype=torch.float32)
    save_file(tensors, path / "adapter_model.safetensors", metadata={
        "format_version": "2", "r": str(len(a) if a is not None else 1), "lora_alpha": str(alpha)
    })
    return LoraRef(uid=uid, epoch=20, path=str(path), sha256="0" * 64)


def test_opposing_effective_loras_different_factorizations(tmp_path):
    a = torch.tensor([[1., 2., 3.], [2., 1., 0.]])
    b = torch.eye(2)
    first = adapter(tmp_path, 668, a, b * 50, alpha=2)
    # Different rank, alpha and basis, with a small rounding difference.
    second = adapter(tmp_path, 669, torch.cat([a.flip(0), a[:1]]),
                     torch.cat([-24.99 * b.flip(1), torch.zeros(2, 1)], dim=1), alpha=6)
    normal = adapter(tmp_path, 46, a, b)
    rejected = cancelling_adapters([first, second, normal])
    assert set(rejected) == {668, 669}
    assert rejected == cancelling_adapters([normal, second, first])


def test_transposed_embedding_and_direct_deltas(tmp_path):
    a, b = torch.ones(1, 3), torch.ones(2, 1)
    first = adapter(tmp_path, 1, a, b, delta=[1, 2])
    second = adapter(tmp_path, 2, b.T, -a.T, delta=[-1, -2], embedding=True)
    third = adapter(tmp_path, 3, a, -b, delta=[1, 2])
    assert set(cancelling_adapters([first, second])) == {1, 2}
    assert not cancelling_adapters([first, third])


def test_delta_only_all_matching_peers_and_zero(tmp_path):
    refs = [adapter(tmp_path, uid, delta=[v, 0]) for uid, v in
            [(271, 1), (273, -1), (300, 1), (301, 0), (302, 0)]]
    assert set(cancelling_adapters(refs)) == {271, 273, 300}
    assert not cancelling_adapters(refs[2:])


def test_distinct_targets_and_unbalanced_updates_are_retained(tmp_path):
    a, b = torch.ones(1, 3), torch.ones(2, 1)
    refs = [adapter(tmp_path, 1, a, b), adapter(tmp_path, 2, a, -b * 3),
            adapter(tmp_path, 3, a, -b, delta=[5]), adapter(tmp_path, 4, delta=[0, 3])]
    assert not cancelling_adapters(refs)


def test_residual_energy_threshold(tmp_path):
    positive = adapter(tmp_path, 1, delta=[1])
    near_inverse = adapter(tmp_path, 2, delta=[-0.9])
    outside = adapter(tmp_path, 3, delta=[-0.8])
    # Residual fractions 0.01 / 1.81 and 0.04 / 1.64 straddle the 1% cutoff.
    assert set(cancelling_adapters([positive, near_inverse, outside])) == {1, 2}


def test_three_way_lora_cancellation_keeps_unrelated_updates(tmp_path):
    a = torch.ones(1, 3)
    refs = [
        adapter(tmp_path, uid, a, torch.tensor([vector]).T)
        for uid, vector in [
            (11, [1., 0., 0.]), (12, [0., 1., 0.]), (13, [-1., -1., 0.]),
            (14, [0., 0., 0.001]), (15, [0., 0., 5.]),
        ]
    ]
    reasons = cancelling_adapters(refs)
    assert set(reasons) == {11, 12, 13}
    assert all("uids=[11, 12, 13]" in reason for reason in reasons.values())
    assert reasons == cancelling_adapters(refs[::-1])


def test_group_and_pair_in_same_epoch_with_bystander(tmp_path):
    refs = [adapter(tmp_path, uid, delta=vector) for uid, vector in [
        (1, [50, 0]), (2, [-30, 0]), (3, [-15, 0]),
        (4, [0, 100]), (5, [0, -100]), (6, [0, 1]),
    ]]
    rejected = cancelling_adapters(refs)
    assert set(rejected) == {1, 2, 3, 4, 5}
    assert "uids=[1, 2, 3]" in rejected[1]
    assert "with uid=5" in rejected[4]


def test_no_near_cancellation_or_zero_energy_false_positives(tmp_path):
    refs = [adapter(tmp_path, i, delta=[v]) for i, v in enumerate([50, -30, -10, 0, 0])]
    assert cancelling_adapters(refs) == {}


def test_large_cancelling_group_has_no_small_cancelling_subset(tmp_path):
    # The vertices of a regular simplex sum to zero. Even omitting one
    # vertex leaves a residual ratio of 1/23, above the 1% threshold.
    n = 24
    vectors = torch.eye(n) - 1 / n
    refs = [adapter(tmp_path, i, delta=v.tolist()) for i, v in enumerate(vectors)]
    assert set(cancelling_adapters(refs)) == set(range(n))


def test_group_does_not_absorb_two_unrelated_bystanders(tmp_path):
    # The last two together leave a residual small enough to pass if pooled
    # with the first three, but neither alone does. They are not a cancelling pair.
    refs = [adapter(tmp_path, uid, delta=v) for uid, v in enumerate([
        [5, 0, 0], [0, 1, 0], [-5, -1, 0], [0, 0, 2], [0, 0, -1.6]
    ])]
    assert set(cancelling_adapters(refs)) == {0, 1, 2}


def test_group_search_limit_preserves_pair_screen(tmp_path, monkeypatch, caplog):
    from teutonic_m1.protocol import cancellation

    refs = [adapter(tmp_path, uid, delta=v) for uid, v in enumerate([
        [1, 0], [-1, 0], [0, 50], [0, -30], [0, -20]
    ])]
    monkeypatch.setattr(cancellation, "MAX_SEARCH_NODES", 1)
    assert set(cancelling_adapters(refs)) == {0, 1}
    assert "group screening incomplete" in caplog.text


def test_group_pruning_matches_exhaustive_search():
    from itertools import combinations

    import numpy as np

    from teutonic_m1.protocol.cancellation import MAX_RESIDUAL_FRACTION, _cancelling_groups

    rng = np.random.default_rng(42)
    for trial in range(80):
        updates = rng.normal(size=(8, 1 + trial % 4))
        if trial % 2:
            updates[0] = -updates[1:4].sum(axis=0) + 0.04 * rng.normal(size=updates.shape[1])

        def cancels(group):
            members = updates[list(group)]
            return (members.sum(axis=0) ** 2).sum() <= MAX_RESIDUAL_FRACTION * (members ** 2).sum()

        paired = {uid for pair in combinations(range(8), 2) if cancels(pair) for uid in pair}
        remaining = sorted(set(range(8)) - paired)
        if len(remaining) < 3:
            continue
        minimal = []
        for size in range(3, len(remaining) + 1):
            for group in combinations(remaining, size):
                if not any(prev.issubset(group) for prev in minimal) and cancels(group):
                    minimal.append(set(group))
        vectors = updates[remaining]
        actual = _cancelling_groups(remaining, vectors @ vectors.T)
        assert set(actual) == set().union(*minimal)
