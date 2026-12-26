"""Configuration for the Looped Qwen-style model (SPEC.md section 4)."""

from __future__ import annotations

import copy
from typing import Any, Optional

from transformers import AutoConfig, PretrainedConfig

from teutonic_m1.config import EOS_TOKEN_ID, VOCAB_SIZE


class LoopedQwenConfig(PretrainedConfig):
    """HuggingFace configuration for LoopedQwenForCausalLM.

    Architecture:
        Prelude (num_prelude_layers)
        -> Core (num_core_layers, weight-tied, repeated num_loops times)
        -> Coda (num_coda_layers)

    Each decoder layer is a dense GQA Qwen-style transformer block with:
    - RMSNorm pre-norm + optional sandwich RMSNorm before residual adds
    - SwiGLU MLP (gate_proj, up_proj, down_proj)
    - RoPE positional embeddings
    - Optional prelude reinjection (learned per-loop sigmoid convex gate)
    - Optional per-loop AdaLN modulation (RMSNorm + per-loop scale/shift)
    """

    model_type = "looped_qwen"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        hidden_size: int = 8192,
        intermediate_size: int = 32768,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        num_prelude_layers: int = 2,
        num_core_layers: int = 30,
        num_coda_layers: int = 2,
        num_loops: int = 2,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        tie_word_embeddings: bool = False,
        max_position_embeddings: int = 32768,
        sandwich_norm: bool = True,
        prelude_reinjection: bool = True,
        loop_modulation: str = "adaln",
        initializer_range: float = 0.02,
        scale: str = "35b",
        use_cache: bool = True,
        eos_token_id: int = EOS_TOKEN_ID,
        bos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        architectures: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if loop_modulation not in ("adaln", "none"):
            raise ValueError(
                f"loop_modulation must be 'adaln' or 'none', got {loop_modulation!r}"
            )
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads})"
            )

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.num_prelude_layers = int(num_prelude_layers)
        self.num_core_layers = int(num_core_layers)
        self.num_coda_layers = int(num_coda_layers)
        self.num_loops = int(num_loops)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.max_position_embeddings = int(max_position_embeddings)
        self.sandwich_norm = bool(sandwich_norm)
        self.prelude_reinjection = bool(prelude_reinjection)
        self.loop_modulation = str(loop_modulation)
        self.initializer_range = float(initializer_range)
        self.scale = str(scale)
        self.use_cache = bool(use_cache)

        # Effective layer count equals the number of distinct KV-cache slots.
        # Setting num_hidden_layers lets HF DynamicCache and vLLM allocate the
        # exact number of KV-cache slots (Prelude + R * Core + Coda).
        self.num_hidden_layers = (
            self.num_prelude_layers
            + self.num_loops * self.num_core_layers
            + self.num_coda_layers
        )

        # Remove num_hidden_layers from kwargs if passed during from_pretrained
        kwargs.pop("num_hidden_layers", None)

        if architectures is None:
            architectures = ["LoopedQwenForCausalLM"]

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            pad_token_id=pad_token_id,
            architectures=architectures,
            **kwargs,
        )

    @property
    def physical_num_layers(self) -> int:
        return self.num_prelude_layers + self.num_core_layers + self.num_coda_layers

    @property
    def effective_num_layers(self) -> int:
        return (
            self.num_prelude_layers
            + self.num_loops * self.num_core_layers
            + self.num_coda_layers
        )

    def kv_slot_prelude(self, prelude_idx: int) -> int:
        return prelude_idx

    def kv_slot_core(self, loop_idx: int, core_idx: int) -> int:
        return self.num_prelude_layers + loop_idx * self.num_core_layers + core_idx

    def kv_slot_coda(self, coda_idx: int) -> int:
        return (
            self.num_prelude_layers
            + self.num_loops * self.num_core_layers
            + coda_idx
        )

    def estimate_num_parameters(self) -> int:
        """Exact physical parameter count matching LoopedQwenForCausalLM."""
        return count_parameters(self)


def count_parameters(config: LoopedQwenConfig) -> int:
    """Compute the exact number of physical trainable parameters for a config."""
    h = config.hidden_size
    inter = config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim

    embed = config.vocab_size * h
    lm_head = 0 if config.tie_word_embeddings else config.vocab_size * h

    # Attention: q_proj, k_proj, v_proj, o_proj (bias=False)
    attn_per_layer = h * q_dim + 2 * h * kv_dim + q_dim * h
    # SwiGLU MLP: gate_proj, up_proj, down_proj (bias=False)
    mlp_per_layer = 3 * h * inter
    # RMSNorms: pre-attn + pre-mlp (+ post-attn + post-mlp if sandwich_norm)
    norms_per_layer = (4 if config.sandwich_norm else 2) * h
    per_layer = attn_per_layer + mlp_per_layer + norms_per_layer

    layers_total = config.physical_num_layers * per_layer
    final_norm = h
    reinjection = config.num_loops * h if config.prelude_reinjection else 0
    adaln = (2 * config.num_loops + 1) * h if config.loop_modulation == "adaln" else 0

    return embed + lm_head + layers_total + final_norm + reinjection + adaln


# 35B physical (~35.015B params, bf16 ~70.0 GB, 34 physical / 64 effective layers)
# Tiny (~42.9M params, CPU-fast, 4 physical / 6 effective layers)
CONFIGS: dict[str, LoopedQwenConfig] = {
    "35b": LoopedQwenConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=8192,
        intermediate_size=32768,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        num_prelude_layers=2,
        num_core_layers=30,
        num_coda_layers=2,
        num_loops=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        max_position_embeddings=32768,
        sandwich_norm=True,
        prelude_reinjection=True,
        loop_modulation="adaln",
        initializer_range=0.02,
        scale="35b",
    ),
    "tiny": LoopedQwenConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=256,
        intermediate_size=1024,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_loops=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
        max_position_embeddings=4096,
        sandwich_norm=True,
        prelude_reinjection=True,
        loop_modulation="adaln",
        initializer_range=0.02,
        scale="tiny",
    ),
}


def get_config(scale: str) -> LoopedQwenConfig:
    """Return a fresh copy of the named LoopedQwenConfig ('35b' or 'tiny')."""
    if scale not in CONFIGS:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {sorted(CONFIGS)}")
    return copy.deepcopy(CONFIGS[scale])


AutoConfig.register("looped_qwen", LoopedQwenConfig, exist_ok=True)
