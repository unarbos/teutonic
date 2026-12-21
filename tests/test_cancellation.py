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
