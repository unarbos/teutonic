"""Gradient checkpointing must actually run for LoopedQwen and not change results."""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint as _checkpoint

from teutonic_m1.model.config import LoopedQwenConfig
from teutonic_m1.model.modeling import LoopedQwenForCausalLM


def _model() -> LoopedQwenForCausalLM:
    torch.manual_seed(0)
    cfg = LoopedQwenConfig(
        vocab_size=257,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_loops=3,
    )
    return LoopedQwenForCausalLM(cfg)


def test_gradient_checkpointing_matches_and_is_used(monkeypatch) -> None:
    model = _model().train()
    ids = torch.randint(0, 257, (2, 16))

    out = model(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    calls = {"n": 0}

    def counting_checkpoint(*args, **kwargs):
        calls["n"] += 1
        return _checkpoint(*args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counting_checkpoint)
    model.gradient_checkpointing_enable()
    assert model.model.gradient_checkpointing
    out_ckpt = model(input_ids=ids, labels=ids, use_cache=False)
    out_ckpt.loss.backward()

    # prelude 1 + core 2 x 3 loops + coda 1 = 8 decoder-layer calls
    assert calls["n"] == 8
    torch.testing.assert_close(out_ckpt.loss, out.loss)
    for n, p in model.named_parameters():
        if n in ref_grads:
            torch.testing.assert_close(p.grad, ref_grads[n], rtol=1e-5, atol=1e-6)


def test_gradient_checkpointing_disabled_or_eval_does_not_checkpoint(monkeypatch) -> None:
    model = _model()
    ids = torch.randint(0, 257, (2, 16))
    calls = {"n": 0}

    def counting_checkpoint(*args, **kwargs):
        calls["n"] += 1
        return _checkpoint(*args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counting_checkpoint)
    model.train()
    model(input_ids=ids, use_cache=False)
    model.gradient_checkpointing_enable()
    model.eval()
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    assert calls["n"] == 0
