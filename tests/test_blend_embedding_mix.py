from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from teutonic_m1.protocol.blended_lora import blend_loras

V, H, R = 40, 12, 4

def linear_adapter(d: Path, seed: int) -> Path:
    g = torch.Generator().manual_seed(seed)
    d.mkdir(parents=True)
    a = torch.randn((R, H), generator=g)
    b = torch.randn((V, R), generator=g)
    qa = torch.randn((R, H), generator=g)
    qb = torch.randn((H, R), generator=g)
    save_file({
        "base_model.model.model.embed_tokens.lora_A.weight": a,
        "base_model.model.model.embed_tokens.lora_B.weight": b,
        "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": qa,
        "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight": qb,
    }, str(d / "adapter_model.safetensors"), metadata={"r": str(R), "lora_alpha": str(float(R)), "format_version": "2"})
    return d

def emb_adapter(d: Path, seed: int, canon_a, canon_b) -> Path:
    # emb_A [r, V] = canon_B.T ; emb_B [H, r] = canon_A.T
    g = torch.Generator().manual_seed(seed)
    d.mkdir(parents=True)
    qa = torch.randn((R, H), generator=g)
    qb = torch.randn((H, R), generator=g)
    save_file({
        "base_model.model.model.embed_tokens.lora_embedding_A.default": canon_b.T.contiguous(),
        "base_model.model.model.embed_tokens.lora_embedding_B.default": canon_a.T.contiguous(),
        "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": qa,
        "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight": qb,
    }, str(d / "adapter_model.safetensors"), metadata={"r": str(R), "lora_alpha": str(float(R)), "format_version": "2"})
    return d

def test_mixed_embedding_matches_canonical(tmp_path: Path) -> None:
    lin = linear_adapter(tmp_path / "lin", 1)
    lt = load_file(str(lin / "adapter_model.safetensors"))
    ca = lt["base_model.model.model.embed_tokens.lora_A.weight"]
    cb = lt["base_model.model.model.embed_tokens.lora_B.weight"]
    # second linear adapter that is exactly the canonical form of the embedding one
    same = tmp_path / "same"
    same.mkdir()
    save_file(lt, str(same / "adapter_model.safetensors"), metadata={"r": str(R), "lora_alpha": str(float(R)), "format_version": "2"})
    emb = emb_adapter(tmp_path / "emb", 1, ca, cb)
    et = load_file(str(emb / "adapter_model.safetensors"))
    for k in list(et):
        if "embed_tokens" not in k:
            et[k] = lt[k]
    save_file(et, str(emb / "adapter_model.safetensors"), metadata={"r": str(R), "lora_alpha": str(float(R)), "format_version": "2"})

    ref = blend_loras([(lin, 0.6), (same, 0.4)], tmp_path / "ref", target_rank=16, device="cpu")
    mix = blend_loras([(lin, 0.6), (emb, 0.4)], tmp_path / "mix", target_rank=16, device="cpu")
    rt = load_file(str(ref.path))
    mt = load_file(str(mix.path))
    assert set(rt) == set(mt), (sorted(rt), sorted(mt))
    for k in rt:
        assert torch.allclose(rt[k].float(), mt[k].float(), atol=1e-4), k
    # embedding delta equals canonical B @ A
    key_b = "base_model.model.model.embed_tokens.lora_B.weight"
    key_a = "base_model.model.model.embed_tokens.lora_A.weight"
    delta = mt[key_b].float() @ mt[key_a].float()
    expected = cb.float() @ ca.float()
    assert torch.allclose(delta, expected, atol=2e-3)
