"""Module B: Eval server (vLLM multi-LoRA server, client, coalitions, benchmark).

Top-level imports are intentionally light (no torch / transformers / vllm).
"""

from teutonic_m1.eval_server.client import EvalClient, LocalHFScorer
from teutonic_m1.eval_server.coalition import CoalitionInfo, build_coalition, build_coalition_with_info
from teutonic_m1.eval_server.server import ServerConfig, build_vllm_args, build_vllm_command, build_vllm_env

__all__ = [
    "CoalitionInfo",
    "EvalClient",
    "LocalHFScorer",
    "ServerConfig",
    "build_coalition",
    "build_coalition_with_info",
    "build_vllm_args",
    "build_vllm_command",
    "build_vllm_env",
]
