"""Run 6 unrestricted updates: any valid TEU2 or a plain LoRA .safetensors."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.teu2 import (
    apply_teu2_to_state,
    encode_sparse_bitmap_teu2,
    encode_teu2,
    validate_teu2_sparse_full_model,
)
from teutonic_m1.sync.updates import apply_update, validate_sync_update

CFG = get_config("tiny")
SPECS = [(n, tuple(s)) for n, s, _ in _iter_parameter_specs(CFG)]


def _state(dtype=torch.float32):
    g = torch.Generator().manual_seed(7)
    return {n: (torch.randn(s, generator=g) * 0.1).to(dtype) for n, s in SPECS}


def _delta(scale=0.01, names=None):
    g = torch.Generator().manual_seed(11)
    return {
        n: (torch.randn(s, generator=g) * scale if (names is None or n in names) else torch.zeros(s))
        for n, s in SPECS
    }


def _clone(st):
    return {k: v.clone() for k, v in st.items()}


def _maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def _q(name):
    return next(n for n, s in SPECS if n.endswith(name) and len(s) == 2)


def test_sparse_10pct_teu2_unchanged(tmp_path):
    path = tmp_path / "s.teu"
    encode_sparse_bitmap_teu2(_delta(), CFG, path)
    ok_old, _, _ = validate_teu2_sparse_full_model(path, CFG)
    ok, reason, stats = validate_sync_update(path, CFG, allow_teu2=True)
    assert ok_old and ok, reason
    assert stats["format"] == "teu2"
    for alpha in (0.35, 1.0):
        base = _state()
        a, b = _clone(base), _clone(base)
        apply_teu2_to_state(path, a, CFG, global_scale=alpha, fast_cache=True)
        apply_update(path, b, CFG, alpha=alpha)
        assert _maxdiff(a, b) == 0.0
        assert _maxdiff(a, base) > 0.0


@pytest.mark.parametrize("dtype", ["bf16", "fp16", "int8"])
def test_unrestricted_teu2_partial_layers(tmp_path, dtype):
    names = {_q("q_proj.weight")}
    path = tmp_path / f"d_{dtype}.teu"
    encode_teu2(_delta(names=names), CFG, path, dtype=dtype)
    ok_old, _, _ = validate_teu2_sparse_full_model(path, CFG)
    assert not ok_old  # old policy rejected partial / non-bitmap layouts
    ok, reason, stats = validate_sync_update(path, CFG, allow_teu2=True)
    assert ok, reason
    base = _state()
    snap = _clone(base)
    apply_update(path, base, CFG, alpha=0.5)
    assert _maxdiff(base, snap) > 0.0
    untouched = [n for n, _ in SPECS if n not in names]
    assert all(torch.equal(base[n], snap[n]) for n in untouched)
    base2 = _clone(snap)
    apply_update(path, base2, CFG, alpha=0.5)  # merge path == eval path
    assert _maxdiff(base, base2) == 0.0
    restored = _clone(snap)  # revert = restore base snapshot
    assert _maxdiff(restored, snap) == 0.0


def test_dense_k_above_10pct_accepted(tmp_path):
    path = tmp_path / "dense.teu"
    encode_sparse_bitmap_teu2(_delta(), CFG, path, max_k_per_chunk=4096)
    ok, reason, _ = validate_sync_update(path, CFG, allow_teu2=True)
    assert ok, reason
    st = _state()
    apply_update(path, st, CFG, alpha=1.0)


def _lora_file(tmp_path, name, extra=None, metadata=None, plain=False):
    q = _q("q_proj.weight")
    out, inf = dict(SPECS)[q]
    r = 4
    g = torch.Generator().manual_seed(3)
    a = (torch.randn(r, inf, generator=g) * 0.05).to(torch.bfloat16)
    b = (torch.randn(out, r, generator=g) * 0.05).to(torch.bfloat16)
    norm = next(n for n, s in SPECS if len(s) == 1)
    d = (torch.randn(dict(SPECS)[norm], generator=g) * 0.01).to(torch.bfloat16)
    if plain:
        tensors = {f"{q}.lora_A": a, f"{q}.lora_B": b, f"{norm}.delta": d}
    else:
        mod = q[: -len(".weight")]
        tensors = {
            f"base_model.model.{mod}.lora_A.weight": a,
            f"base_model.model.{mod}.lora_B.weight": b,
            f"delta.{norm}": d,
        }
    if extra:
        tensors.update(extra)
    path = tmp_path / name
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)
    return path, q, a, b, norm, d


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("metadata", [None, {"lora_alpha": "8", "r": "4"}])
def test_lora_apply_revert_merge(tmp_path, plain, metadata):
    path, q, a, b, norm, d = _lora_file(tmp_path, f"l_{plain}_{metadata is None}.safetensors", plain=plain, metadata=metadata)
    ok, reason, stats = validate_sync_update(path, CFG)
    assert ok, reason
    assert stats["format"] == "lora_safetensors"
    scale = 2.0 if metadata else 1.0
    alpha = 0.35
    base = _state()
    snap = _clone(base)
    merged = _clone(base)
    apply_update(path, base, CFG, alpha=alpha)
    exp_q = snap[q] + alpha * scale * (b.float() @ a.float())
    exp_n = snap[norm] + alpha * d.float()
    assert torch.allclose(base[q], exp_q, atol=1e-6)
    assert torch.allclose(base[norm], exp_n, atol=1e-6)
    others = [n for n, _ in SPECS if n not in (q, norm)]
    assert all(torch.equal(base[n], snap[n]) for n in others)
    apply_update(path, merged, CFG, alpha=alpha)
    assert _maxdiff(base, merged) == 0.0
    # bf16 eval weights: apply then restore snapshot exactly
    bf = _state(torch.bfloat16)
    bf_snap = _clone(bf)
    apply_update(path, bf, CFG, alpha=alpha)
    assert _maxdiff(bf, bf_snap) > 0.0
    bf = _clone(bf_snap)
    assert _maxdiff(bf, bf_snap) == 0.0


def test_lora_embedding_layout(tmp_path):
    e = "model.embed_tokens.weight"
    v, h = dict(SPECS)[e]
    r = 2
    g = torch.Generator().manual_seed(5)
    ea = (torch.randn(r, v, generator=g) * 0.05).to(torch.bfloat16)  # lora_embedding_A [r, V]
    eb = (torch.randn(h, r, generator=g) * 0.05).to(torch.bfloat16)  # lora_embedding_B [H, r]
    path = tmp_path / "emb.safetensors"
    save_file({"base_model.model.model.embed_tokens.lora_embedding_A": ea,
               "base_model.model.model.embed_tokens.lora_embedding_B": eb}, str(path))
    ok, reason, _ = validate_sync_update(path, CFG)
    assert ok, reason
    st = _state()
    snap = _clone(st)
    apply_update(path, st, CFG, alpha=1.0)
    assert torch.allclose(st[e], snap[e] + (eb.float() @ ea.float()).T, atol=1e-6)


def test_invalid_files_rejected(tmp_path):
    q = _q("q_proj.weight")
    out, inf = dict(SPECS)[q]
    mod = q[: -len(".weight")]
    cases = {}
    p = tmp_path / "corrupt.safetensors"
    p.write_bytes(b"\x10\x00not a safetensors file at all")
    cases["corrupt"] = p
    p = tmp_path / "garbage.bin"
    p.write_bytes(b"garbage" * 10)
    cases["garbage"] = p
    p = tmp_path / "nan.safetensors"
    save_file({f"{q}.lora_A": torch.full((2, inf), float("nan")), f"{q}.lora_B": torch.ones(out, 2)}, str(p))
    cases["nan"] = p
    p = tmp_path / "unknown.safetensors"
    save_file({"not.a.param": torch.ones(3)}, str(p))
    cases["unknown"] = p
    p = tmp_path / "badshape.safetensors"
    save_file({f"{mod}.lora_A.weight": torch.ones(2, inf + 1), f"{mod}.lora_B.weight": torch.ones(out, 2)}, str(p))
    cases["badshape"] = p
    p = tmp_path / "incomplete.safetensors"
    save_file({f"{mod}.lora_A.weight": torch.ones(2, inf)}, str(p))
    cases["incomplete"] = p
    p = tmp_path / "zero.safetensors"
    save_file({f"{mod}.lora_A.weight": torch.zeros(2, inf), f"{mod}.lora_B.weight": torch.zeros(out, 2)}, str(p))
    cases["zero"] = p
    p = tmp_path / "empty.safetensors"
    save_file({}, str(p))
    cases["empty"] = p
    p = tmp_path / "baddelta.safetensors"
    norm = next(n for n, s in SPECS if len(s) == 1)
    save_file({f"delta.{norm}": torch.ones(dict(SPECS)[norm][0] + 1)}, str(p))
    cases["baddelta"] = p
    p = tmp_path / "badteu2.teu"
    p.write_bytes(b"\x28\xb5\x2f\xfd" + b"\x00" * 64)
    cases["badteu2"] = p
    for name, path in cases.items():
        ok, reason, _ = validate_sync_update(path, CFG)
        assert not ok, name
        assert reason, name
