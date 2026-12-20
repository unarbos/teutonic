"""Module A: Looped Qwen-style ~35B model, vLLM plugin, and checkpoint initializer.

Top-level imports are kept lazy so importing `teutonic_m1.model` stays fast and
does not require torch, transformers, or vllm unless accessed.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CONFIGS",
    "LoopedQwenConfig",
    "LoopedQwenModel",
    "LoopedQwenForCausalLM",
    "VllmLoopedQwenForCausalLM",
    "count_parameters",
    "get_config",
    "register_vllm_model",
]


def __getattr__(name: str) -> Any:
    if name in ("CONFIGS", "LoopedQwenConfig", "count_parameters", "get_config"):
        from teutonic_m1.model import config as _cfg

        return getattr(_cfg, name)
    if name in ("LoopedQwenModel", "LoopedQwenForCausalLM"):
        from teutonic_m1.model import modeling as _mod

        return getattr(_mod, name)
    if name == "VllmLoopedQwenForCausalLM":
        from teutonic_m1.model.vllm_plugin import VllmLoopedQwenForCausalLM

        return VllmLoopedQwenForCausalLM
    if name == "register_vllm_model":
        from teutonic_m1.model.vllm_plugin import register

        return register
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
