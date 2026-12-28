"""HuggingFace PyTorch implementation of LoopedQwenForCausalLM (SPEC.md section 4)."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import AutoModelForCausalLM, DynamicCache, GenerationMixin, PreTrainedModel
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from teutonic_m1.model.config import LoopedQwenConfig


class LoopedQwenRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for stability)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LoopedQwenRotaryEmbedding(nn.Module):
    """Neox-style Rotary Position Embedding (RoPE)."""

    def __init__(self, config: LoopedQwenConfig, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.register_buffer("inv_freq", self._compute_inv_freq(device), persistent=False)

    def _compute_inv_freq(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=device).float() / self.head_dim)
        )

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Recompute inv_freq from (rope_theta, head_dim) so meta-device materialization
        # in transformers 5.x from_pretrained can never leave uninitialized buffer values.
        inv_freq = self._compute_inv_freq(device=position_ids.device)
        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=x.dtype)
        sin = emb.sin().to(dtype=x.dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [batch, heads, seq_len, head_dim]; cos, sin: [batch, seq_len, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _build_causal_mask(
    batch_size: int,
    q_len: int,
    past_len: int,
    attention_mask: Optional[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build additive 4D attention mask [batch, 1, q_len, kv_len] (0=attend, -inf=mask)."""
    kv_len = past_len + q_len
    min_val = torch.finfo(dtype).min

    if q_len == 1 and attention_mask is None:
        return None

    # Causal mask: query i (at absolute position past_len + i) attends to key j <= past_len + i
    q_pos = torch.arange(past_len, past_len + q_len, device=device)[:, None]
    k_pos = torch.arange(0, kv_len, device=device)[None, :]
    causal_blocked = k_pos > q_pos  # [q_len, kv_len]

    mask = torch.zeros((1, 1, q_len, kv_len), dtype=dtype, device=device)
    mask = mask.masked_fill(causal_blocked[None, None, :, :], min_val)

    if attention_mask is not None:
        if attention_mask.dim() == 2:
            # attention_mask: [batch, kv_len] with 1=attend, 0=pad
            pad_blocked = (attention_mask == 0)[:, None, None, :]  # [batch, 1, 1, kv_len]
            mask = mask.expand(batch_size, 1, q_len, kv_len).clone()
            mask = mask.masked_fill(pad_blocked, min_val)
        elif attention_mask.dim() == 4:
            mask = mask + attention_mask.to(dtype=dtype, device=device)
        else:
            raise ValueError(f"Unsupported attention_mask dim: {attention_mask.dim()}")

    return mask


class LoopedQwenAttention(nn.Module):
    """Grouped-Query Attention with RoPE and explicit per-slot KV cache indexing."""

    def __init__(self, config: LoopedQwenConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_slot_idx: int = 0,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, cache_slot_idx)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class LoopedQwenMLP(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, config: LoopedQwenConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LoopedQwenDecoderLayer(nn.Module):
    """Qwen-style dense GQA decoder block with optional sandwich RMSNorm."""

    def __init__(self, config: LoopedQwenConfig) -> None:
        super().__init__()
        self.sandwich_norm = config.sandwich_norm
        self.self_attn = LoopedQwenAttention(config)
        self.mlp = LoopedQwenMLP(config)
        self.input_layernorm = LoopedQwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LoopedQwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.sandwich_norm:
            self.post_self_attn_layernorm = LoopedQwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_mlp_layernorm = LoopedQwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_slot_idx: int = 0,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_slot_idx=cache_slot_idx,
        )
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


class LoopedQwenPreTrainedModel(PreTrainedModel):
    config_class = LoopedQwenConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LoopedQwenDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, LoopedQwenRMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, LoopedQwenRotaryEmbedding):
            if module.inv_freq.device.type != "meta":
                module.inv_freq.copy_(module._compute_inv_freq(module.inv_freq.device))


class LoopedQwenModel(LoopedQwenPreTrainedModel):
    """Looped transformer backbone: Prelude -> Core (x R) -> Coda.

    Prelude reinjection uses a learned per-loop sigmoid convex gate:
        g_r = sigmoid(prelude_reinjection_gate[r])
        h = (1 - g_r) * h + g_r * prelude_states
    (At loop 0, h == prelude_states so this is an exact identity; for r >= 1 it
    preserves activation variance while reinjecting prelude representations.)

    Per-loop AdaLN modulation applies RMSNorm followed by loop-indexed scale and shift:
        h = loop_adaln_norm(h) * (1 + loop_adaln_scale[r]) + loop_adaln_shift[r]
    """

    def __init__(self, config: LoopedQwenConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList(
            [LoopedQwenDecoderLayer(config) for _ in range(config.num_prelude_layers)]
        )
        self.core = nn.ModuleList(
            [LoopedQwenDecoderLayer(config) for _ in range(config.num_core_layers)]
        )
        self.coda = nn.ModuleList(
            [LoopedQwenDecoderLayer(config) for _ in range(config.num_coda_layers)]
        )
        self.norm = LoopedQwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LoopedQwenRotaryEmbedding(config)

        if config.prelude_reinjection:
            # Initialized to -2.0 -> sigmoid(-2.0) ~= 0.119 so reinjection is active at init.
            self.prelude_reinjection_gate = nn.Parameter(
                torch.full((config.num_loops, config.hidden_size), -2.0)
            )
        else:
            self.register_parameter("prelude_reinjection_gate", None)

        if config.loop_modulation == "adaln":
            self.loop_adaln_norm = LoopedQwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.loop_adaln_scale = nn.Parameter(torch.zeros(config.num_loops, config.hidden_size))
            self.loop_adaln_shift = nn.Parameter(torch.zeros(config.num_loops, config.hidden_size))
        else:
            self.loop_adaln_norm = None
            self.register_parameter("loop_adaln_scale", None)
            self.register_parameter("loop_adaln_shift", None)

        self.gradient_checkpointing = False
        self.post_init()

    def _run_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        slot: int,
    ) -> torch.Tensor:
        """Apply one decoder layer, recomputing it in backward when gradient checkpointing is on."""
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                layer,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values,
                slot,
                use_reentrant=False,
            )
        return layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_slot_idx=slot,
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[tuple, BaseModelOutputWithPast]:
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0

        if position_ids is None:
            position_ids = torch.arange(
                past_seen_tokens, past_seen_tokens + seq_len, dtype=torch.long, device=device
            ).unsqueeze(0).expand(bsz, -1)

        causal_mask = _build_causal_mask(
            batch_size=bsz,
            q_len=seq_len,
            past_len=past_seen_tokens,
            attention_mask=attention_mask,
            dtype=inputs_embeds.dtype,
            device=device,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None

        # 1. Prelude layers
        for i, layer in enumerate(self.prelude):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            slot = self.config.kv_slot_prelude(i)
            hidden_states = self._run_layer(
                layer,
                hidden_states,
                position_embeddings,
                causal_mask,
                past_key_values,
                slot,
            )

        prelude_states = hidden_states

        # 2. Core layers repeated num_loops times (weight-tied, distinct KV cache slots)
        for loop_idx in range(self.config.num_loops):
            if self.prelude_reinjection_gate is not None:
                gate = torch.sigmoid(self.prelude_reinjection_gate[loop_idx]).to(hidden_states.dtype)
                hidden_states = (1.0 - gate) * hidden_states + gate * prelude_states

            if self.loop_adaln_norm is not None:
                scale = self.loop_adaln_scale[loop_idx].to(hidden_states.dtype)
                shift = self.loop_adaln_shift[loop_idx].to(hidden_states.dtype)
                hidden_states = self.loop_adaln_norm(hidden_states) * (1.0 + scale) + shift

            for core_idx, layer in enumerate(self.core):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                slot = self.config.kv_slot_core(loop_idx, core_idx)
                hidden_states = self._run_layer(
                    layer,
                    hidden_states,
                    position_embeddings,
                    causal_mask,
                    past_key_values,
                    slot,
                )

        # 3. Coda layers
        for i, layer in enumerate(self.coda):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            slot = self.config.kv_slot_coda(i)
            hidden_states = self._run_layer(
                layer,
                hidden_states,
                position_embeddings,
                causal_mask,
                past_key_values,
                slot,
            )

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, past_key_values, all_hidden_states] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
        )


class LoopedQwenForCausalLM(LoopedQwenPreTrainedModel, GenerationMixin):
    """Causal LM head on top of LoopedQwenModel (HF Trainer & PEFT compatible)."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: LoopedQwenConfig) -> None:
        super().__init__(config)
        self.model = LoopedQwenModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def get_decoder(self) -> LoopedQwenModel:
        return self.model

    def apply_takase_init(self, seed: Optional[int] = None) -> None:
        """Apply Takase depth-scaled initialization in-place.

        Standard projections use N(0, initializer_range); residual output projections
        (self_attn.o_proj and mlp.down_proj) are scaled by 1 / sqrt(2 * effective_depth).
        """
        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator()
            gen.manual_seed(int(seed))

        base_std = self.config.initializer_range
        residual_std = base_std / math.sqrt(2.0 * self.config.effective_num_layers)

        with torch.no_grad():
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if name.endswith("prelude_reinjection_gate"):
                    param.fill_(-2.0)
                elif name.endswith("loop_adaln_scale") or name.endswith("loop_adaln_shift"):
                    param.zero_()
                elif "layernorm" in name or name.endswith(".norm.weight") or name.endswith("loop_adaln_norm.weight"):
                    param.fill_(1.0)
                elif name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                    param.normal_(mean=0.0, std=residual_std, generator=gen)
                else:
                    param.normal_(mean=0.0, std=base_std, generator=gen)

        if self.config.tie_word_embeddings:
            self.tie_weights()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )


AutoModelForCausalLM.register(LoopedQwenConfig, LoopedQwenForCausalLM, exist_ok=True)
