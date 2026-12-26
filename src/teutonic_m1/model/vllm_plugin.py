"""vLLM plugin for LoopedQwenForCausalLM with Punica multi-LoRA support (SPEC.md section 4).

This module imports cleanly even when vLLM is not installed.

Registration hooks:
1. Direct call (used by `teutonic_m1.eval_server.server`):
       from teutonic_m1.model.vllm_plugin import register
       register()
2. Setuptools entry point (for automatic discovery by vLLM):
       [project.entry-points."vllm.general_plugins"]
       teutonic_looped_qwen = "teutonic_m1.model.vllm_plugin:register_vllm_plugin"
   Can be selected via `VLLM_PLUGINS=teutonic_looped_qwen`.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Set, Tuple

PACKED_MODULES_MAPPING: dict[str, list[str]] = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}

EMBEDDING_MODULES: dict[str, str] = {
    "embed_tokens": "input_embeddings",
    "lm_head": "output_embeddings",
}

EMBEDDING_PADDING_MODULES: list[str] = ["lm_head"]

SUPPORTED_LORA_MODULES: list[str] = [
    "qkv_proj",
    "o_proj",
    "gate_up_proj",
    "down_proj",
]

try:
    import vllm  # noqa: F401
    import torch
    import torch.nn as nn
    try:
        from vllm.model_executor.layers.attention import Attention
    except ImportError:
        from vllm.attention import Attention
    from vllm.config import CacheConfig, VllmConfig
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.quantization import QuantizationConfig
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.model_executor.models.interfaces import SupportsLoRA
    from vllm.model_executor.models.utils import is_pp_missing_parameter
    from vllm.sequence import IntermediateTensors

    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False


if VLLM_AVAILABLE:

    class _VllmLoopedQwenMLP(nn.Module):
        def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
        ) -> None:
            super().__init__()
            self.gate_up_proj = MergedColumnParallelLinear(
                hidden_size,
                [intermediate_size] * 2,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.gate_up_proj",
            )
            self.down_proj = RowParallelLinear(
                intermediate_size,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.down_proj",
            )
            self.act_fn = SiluAndMul()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)
            x, _ = self.down_proj(x)
            return x

    class _VllmLoopedQwenAttention(nn.Module):
        """GQA attention with `num_cache_slots` distinct vLLM Attention/KV-cache instances.

        For prelude and coda layers, num_cache_slots=1. For physical core layers,
        num_cache_slots=num_loops so each loop iteration reads/writes its own KV cache
        slot while sharing the exact same physical qkv_proj / o_proj (and LoRA weights).
        """

        def __init__(
            self,
            config: Any,
            num_cache_slots: int = 1,
            cache_config: Optional[CacheConfig] = None,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
        ) -> None:
            super().__init__()
            self.hidden_size = config.hidden_size
            tp_size = get_tensor_model_parallel_world_size()
            self.total_num_heads = config.num_attention_heads
            assert self.total_num_heads % tp_size == 0
            self.num_heads = self.total_num_heads // tp_size

            self.total_num_kv_heads = config.num_key_value_heads
            if self.total_num_kv_heads >= tp_size:
                assert self.total_num_kv_heads % tp_size == 0
                self.num_kv_heads = self.total_num_kv_heads // tp_size
            else:
                assert tp_size % self.total_num_kv_heads == 0
                self.num_kv_heads = 1

            self.head_dim = config.head_dim
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim
            self.scaling = self.head_dim**-0.5

            self.qkv_proj = QKVParallelLinear(
                self.hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.o_proj = RowParallelLinear(
                self.total_num_heads * self.head_dim,
                self.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
            import inspect as _inspect

            _rope_params = _inspect.signature(get_rope).parameters
            if "rope_parameters" in _rope_params:
                _rp = getattr(config, "rope_parameters", None) or {
                    "rope_theta": float(config.rope_theta),
                    "rope_type": "default",
                }
                self.rotary_emb = get_rope(
                    self.head_dim,
                    max_position=config.max_position_embeddings,
                    is_neox_style=True,
                    rope_parameters=_rp,
                )
            else:
                self.rotary_emb = get_rope(
                    self.head_dim,
                    rotary_dim=self.head_dim,
                    max_position=config.max_position_embeddings,
                    base=int(config.rope_theta),
                    is_neox_style=True,
                )
            self.attns = nn.ModuleList(
                [
                    Attention(
                        self.num_heads,
                        self.head_dim,
                        self.scaling,
                        num_kv_heads=self.num_kv_heads,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.attn_slot_{slot}",
                    )
                    for slot in range(num_cache_slots)
                ]
            )

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            slot_idx: int = 0,
        ) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q, k = self.rotary_emb(positions, q, k)
            attn_output = self.attns[slot_idx](q, k, v)
            output, _ = self.o_proj(attn_output)
            return output

    class _VllmLoopedQwenDecoderLayer(nn.Module):
        def __init__(
            self,
            config: Any,
            num_cache_slots: int = 1,
            cache_config: Optional[CacheConfig] = None,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
        ) -> None:
            super().__init__()
            self.sandwich_norm = config.sandwich_norm
            self.self_attn = _VllmLoopedQwenAttention(
                config=config,
                num_cache_slots=num_cache_slots,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
            self.mlp = _VllmLoopedQwenMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.sandwich_norm:
                self.post_self_attn_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                self.post_mlp_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            slot_idx: int = 0,
        ) -> torch.Tensor:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = self.self_attn(positions, hidden_states, slot_idx=slot_idx)
            if self.sandwich_norm:
                hidden_states = self.post_self_attn_layernorm(hidden_states)
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            if self.sandwich_norm:
                hidden_states = self.post_mlp_layernorm(hidden_states)
            hidden_states = residual + hidden_states
            return hidden_states

    class _VllmLoopedQwenModel(nn.Module):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__()
            config = vllm_config.model_config.hf_config
            cache_config = vllm_config.cache_config
            quant_config = vllm_config.quant_config
            self.config = config

            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
            self.prelude = nn.ModuleList(
                [
                    _VllmLoopedQwenDecoderLayer(
                        config=config,
                        num_cache_slots=1,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.prelude.{i}",
                    )
                    for i in range(config.num_prelude_layers)
                ]
            )
            self.core = nn.ModuleList(
                [
                    _VllmLoopedQwenDecoderLayer(
                        config=config,
                        num_cache_slots=config.num_loops,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.core.{i}",
                    )
                    for i in range(config.num_core_layers)
                ]
            )
            self.coda = nn.ModuleList(
                [
                    _VllmLoopedQwenDecoderLayer(
                        config=config,
                        num_cache_slots=1,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.coda.{i}",
                    )
                    for i in range(config.num_coda_layers)
                ]
            )
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

            if config.prelude_reinjection:
                self.prelude_reinjection_gate = nn.Parameter(
                    torch.full((config.num_loops, config.hidden_size), -2.0)
                )
            else:
                self.register_parameter("prelude_reinjection_gate", None)

            if config.loop_modulation == "adaln":
                self.loop_adaln_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                self.loop_adaln_scale = nn.Parameter(
                    torch.zeros(config.num_loops, config.hidden_size)
                )
                self.loop_adaln_shift = nn.Parameter(
                    torch.zeros(config.num_loops, config.hidden_size)
                )
            else:
                self.loop_adaln_norm = None
                self.register_parameter("loop_adaln_scale", None)
                self.register_parameter("loop_adaln_shift", None)

        def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_tokens(input_ids)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_tokens(input_ids)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.get_input_embeddings(input_ids)

            for layer in self.prelude:
                hidden_states = layer(positions, hidden_states, slot_idx=0)

            prelude_states = hidden_states

            for loop_idx in range(self.config.num_loops):
                if self.prelude_reinjection_gate is not None:
                    gate = torch.sigmoid(self.prelude_reinjection_gate[loop_idx]).to(
                        hidden_states.dtype
                    )
                    hidden_states = (1.0 - gate) * hidden_states + gate * prelude_states

                if self.loop_adaln_norm is not None:
                    scale = self.loop_adaln_scale[loop_idx].to(hidden_states.dtype)
                    shift = self.loop_adaln_shift[loop_idx].to(hidden_states.dtype)
                    hidden_states = (
                        self.loop_adaln_norm(hidden_states) * (1.0 + scale) + shift
                    )

                for layer in self.core:
                    hidden_states = layer(positions, hidden_states, slot_idx=loop_idx)

            for layer in self.coda:
                hidden_states = layer(positions, hidden_states, slot_idx=0)

            return self.norm(hidden_states)

    class VllmLoopedQwenForCausalLM(nn.Module, SupportsLoRA):
        """vLLM-compatible LoopedQwenForCausalLM with Punica multi-LoRA support."""

        packed_modules_mapping = PACKED_MODULES_MAPPING
        embedding_modules = EMBEDDING_MODULES
        embedding_padding_modules = EMBEDDING_PADDING_MODULES
        supported_lora_modules = SUPPORTED_LORA_MODULES

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__()
            config = vllm_config.model_config.hf_config
            quant_config = vllm_config.quant_config
            self.config = config
            self.quant_config = quant_config

            self.model = _VllmLoopedQwenModel(
                vllm_config=vllm_config,
                prefix=f"{prefix}.model" if prefix else "model",
            )
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=f"{prefix}.lm_head" if prefix else "lm_head",
                )
            self.logits_processor = LogitsProcessor(config.vocab_size)

        def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.model.get_input_embeddings(input_ids)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.model.embed_input_ids(input_ids)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            intermediate_tensors: Optional[IntermediateTensors] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

        def compute_logits(
            self,
            hidden_states: torch.Tensor,
            sampling_metadata: Any = None,
        ) -> Optional[torch.Tensor]:
            if sampling_metadata is not None:
                return self.logits_processor(self.lm_head, hidden_states, sampling_metadata)
            return self.logits_processor(self.lm_head, hidden_states)

        def load_weights(
            self, weights: Iterable[Tuple[str, torch.Tensor]]
        ) -> Set[str]:
            stacked_params_mapping = [
                (".qkv_proj", ".q_proj", "q"),
                (".qkv_proj", ".k_proj", "k"),
                (".qkv_proj", ".v_proj", "v"),
                (".gate_up_proj", ".gate_proj", 0),
                (".gate_up_proj", ".up_proj", 1),
            ]
            params_dict = dict(self.named_parameters(remove_duplicate=False))
            loaded_params: Set[str] = set()

            for name, loaded_weight in weights:
                if "rotary_emb.inv_freq" in name:
                    continue
                if self.config.tie_word_embeddings and name == "lm_head.weight":
                    continue

                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in name:
                        continue
                    mapped_name = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(mapped_name, self):
                        break
                    param = params_dict[mapped_name]
                    weight_loader = param.weight_loader
                    weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(mapped_name)
                    break
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)

            return loaded_params

else:

    class VllmLoopedQwenForCausalLM:  # type: ignore[no-redef]
        """Placeholder when vLLM is not installed; exposes LoRA metadata for inspection."""

        packed_modules_mapping = PACKED_MODULES_MAPPING
        embedding_modules = EMBEDDING_MODULES
        embedding_padding_modules = EMBEDDING_PADDING_MODULES
        supported_lora_modules = SUPPORTED_LORA_MODULES

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "vllm is required to instantiate VllmLoopedQwenForCausalLM. "
                "Install vLLM in your GPU environment."
            )


def register() -> None:
    """Register LoopedQwenConfig with HF AutoConfig and VllmLoopedQwenForCausalLM with vLLM."""
    # Always register HF AutoConfig so vLLM can load config.json with model_type='looped_qwen'.
    from teutonic_m1.model import config as _cfg  # noqa: F401

    if not VLLM_AVAILABLE:
        raise ImportError(
            "vllm is not installed; cannot register VllmLoopedQwenForCausalLM with vLLM ModelRegistry."
        )

    from vllm import ModelRegistry

    ModelRegistry.register_model("LoopedQwenForCausalLM", VllmLoopedQwenForCausalLM)


def register_vllm_plugin() -> None:
    """Entry point callable for `vllm.general_plugins`."""
    register()
