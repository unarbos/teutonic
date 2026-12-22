"""vLLM OpenAI eval server launcher with dense weight-swap (collective_rpc) and multi-LoRA modes.

Dense weight-swap mode (recommended for Mechanism 1, 100% parameter trainability):
    python -m teutonic_m1.eval_server.server --model <dir> --port 8000 --weight-swap

Legacy multi-LoRA mode:
    python -m teutonic_m1.eval_server.server --model <dir> --port 8000 --enable-lora
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import requests

from teutonic_m1 import config

logger = logging.getLogger(__name__)


@dataclass
class ServerConfig:
    model: str
    host: str = "0.0.0.0"
    port: int = 8000
    served_model_name: Optional[str] = None
    dtype: str = "bfloat16"
    max_model_len: int = 8192  # Must exceed eval_seq_len + max_tokens (4096 + 1 = 4097)
    enable_lora: bool = True
    max_loras: int = 16
    max_lora_rank: int = 256
    max_cpu_loras: int = 64
    max_num_batched_tokens: int = 32768
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = False  # CUDA graphs enabled by default
    enable_prefix_caching: bool = False  # --no-enable-prefix-caching by default
    tensor_parallel_size: int = 1
    trust_remote_code: bool = False
    weight_swap: bool = False
    worker_extension_cls: Optional[str] = None
    dev_mode: bool = False
    extra_args: list[str] = field(default_factory=list)

    @classmethod
    def dense_weight_swap(
        cls,
        model: str,
        *,
        host: str = "0.0.0.0",
        port: int = 8000,
        served_model_name: Optional[str] = None,
        dtype: str = "bfloat16",
        max_model_len: int = 8192,
        max_num_batched_tokens: int = 32768,
        gpu_memory_utilization: float = 0.55,
        enforce_eager: bool = False,
        enable_prefix_caching: bool = False,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = False,
        worker_extension_cls: str = config.VLLM_WEIGHT_SWAP_EXTENSION_CLS,
        extra_args: Optional[list[str]] = None,
    ) -> ServerConfig:
        """Build a dense vLLM ServerConfig wired for in-VRAM collective_rpc weight-swapping.

        Note: gpu_memory_utilization defaults to 0.55 on a 288 GB B300 so ~69 GB is used for
        live weights, ~69 GB for the base shadow copy in HBM3e, and ~90 GB for KV cache/activations.
        """
        return cls(
            model=model,
            host=host,
            port=port,
            served_model_name=served_model_name,
            dtype=dtype,
            max_model_len=max_model_len,
            enable_lora=False,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            enable_prefix_caching=enable_prefix_caching,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=trust_remote_code,
            weight_swap=True,
            worker_extension_cls=worker_extension_cls,
            dev_mode=True,
            extra_args=list(extra_args or []),
        )


def build_vllm_env(
    base_env: Optional[Mapping[str, str]] = None,
    *,
    cfg: Optional[ServerConfig] = None,
) -> dict[str, str]:
    """Return environment dict for vLLM server (dev mode for weight-swap / runtime LoRA updating)."""
    env = dict(os.environ if base_env is None else base_env)
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    if cfg is not None and (cfg.weight_swap or cfg.dev_mode):
        env["VLLM_SERVER_DEV_MODE"] = "1"
    return env


def build_vllm_args(cfg: ServerConfig) -> list[str]:
    """Build vLLM OpenAI API server CLI arguments from ServerConfig."""
    args: list[str] = [
        "--model",
        str(cfg.model),
        "--host",
        str(cfg.host),
        "--port",
        str(cfg.port),
        "--dtype",
        str(cfg.dtype),
        "--max-model-len",
        str(cfg.max_model_len),
        "--max-num-batched-tokens",
        str(cfg.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(cfg.tensor_parallel_size),
    ]

    if cfg.served_model_name:
        args.extend(["--served-model-name", str(cfg.served_model_name)])

    if cfg.enable_lora and not cfg.weight_swap:
        args.append("--enable-lora")
        args.extend(["--max-loras", str(cfg.max_loras)])
        args.extend(["--max-lora-rank", str(cfg.max_lora_rank)])
        args.extend(["--max-cpu-loras", str(cfg.max_cpu_loras)])

    ext_cls = cfg.worker_extension_cls
    if cfg.weight_swap and not ext_cls:
        ext_cls = config.VLLM_WEIGHT_SWAP_EXTENSION_CLS
    if ext_cls:
        args.extend(["--worker-extension-cls", str(ext_cls)])

    if cfg.enforce_eager:
        args.append("--enforce-eager")

    if cfg.enable_prefix_caching:
        args.append("--enable-prefix-caching")
    else:
        args.append("--no-enable-prefix-caching")

    if cfg.trust_remote_code:
        args.append("--trust-remote-code")

    if cfg.extra_args:
        args.extend(str(a) for a in cfg.extra_args)

    return args


def build_vllm_command(
    cfg: ServerConfig,
    *,
    python_executable: Optional[str] = None,
    use_wrapper: bool = False,
) -> list[str]:
    """Build the full command to launch the vLLM eval server."""
    py = python_executable or sys.executable
    if use_wrapper:
        extra = ["--weight-swap"] if cfg.weight_swap else []
        return [py, "-m", "teutonic_m1.eval_server.server", *extra, *build_vllm_args(cfg)]
    return [py, "-m", "vllm.entrypoints.openai.api_server", *build_vllm_args(cfg)]


def register_looped_model_plugin() -> bool:
    """Lazily register Module A's VllmLoopedQwenForCausalLM with vLLM if available."""
    try:
        from teutonic_m1.model import vllm_plugin
    except ImportError:
        logger.debug("teutonic_m1.model.vllm_plugin not available; skipping registration")
        return False

    register_fn = getattr(vllm_plugin, "register", None)
    if register_fn is None:
        logger.warning("teutonic_m1.model.vllm_plugin has no register() function")
        return False

    try:
        register_fn()
        logger.info("Registered LoopedQwenForCausalLM with vLLM ModelRegistry")
        return True
    except Exception as exc:
        logger.warning("Failed to register looped model plugin: %s", exc)
        return False


def wait_for_server(
    base_url: str,
    *,
    timeout: float = 300.0,
    poll_interval: float = 1.0,
    process: Optional[subprocess.Popen[Any]] = None,
) -> bool:
    """Poll {base_url}/health until the server responds 200 or timeout elapses."""
    url = f"{base_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Eval server process exited early with code {process.returncode}"
            )
        try:
            resp = requests.get(url, timeout=min(5.0, poll_interval + 1.0))
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(poll_interval)
    return False


def launch_server(
    cfg: ServerConfig,
    *,
    python_executable: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    stdout: Any = None,
    stderr: Any = None,
) -> subprocess.Popen[Any]:
    """Launch the eval server in a subprocess via this module's wrapper so the plugin registers."""
    cmd = build_vllm_command(
        cfg, python_executable=python_executable, use_wrapper=True
    )
    full_env = build_vllm_env(env, cfg=cfg)
    return subprocess.Popen(cmd, env=full_env, stdout=stdout, stderr=stderr)


def run_server_in_process(cfg: ServerConfig) -> None:
    """Register the looped-model plugin and start vLLM's OpenAI API server in-process."""
    os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    if cfg.weight_swap or cfg.dev_mode:
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    register_looped_model_plugin()

    try:
        import runpy
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Failed to import runpy") from exc

    vllm_args = build_vllm_args(cfg)
    old_argv = sys.argv
    try:
        sys.argv = ["vllm.entrypoints.openai.api_server", *vllm_args]
        runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
    finally:
        sys.argv = old_argv


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch vLLM OpenAI eval server (dense weight-swap or multi-LoRA) for Teutonic Mechanism 1."
    )
    parser.add_argument("--model", required=True, help="Path or HF repo of base model")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=8192)

    lora_grp = parser.add_mutually_exclusive_group()
    lora_grp.add_argument("--enable-lora", dest="enable_lora", action="store_true", default=True)
    lora_grp.add_argument("--no-enable-lora", dest="enable_lora", action="store_false")

    parser.add_argument("--max-loras", type=int, default=16)
    parser.add_argument("--max-lora-rank", type=int, default=256)
    parser.add_argument("--max-cpu-loras", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        default=False,
        help="Disable CUDA graphs (off by default for B300 throughput)",
    )

    pc_grp = parser.add_mutually_exclusive_group()
    pc_grp.add_argument(
        "--enable-prefix-caching",
        dest="enable_prefix_caching",
        action="store_true",
        default=False,
    )
    pc_grp.add_argument(
        "--no-enable-prefix-caching",
        dest="enable_prefix_caching",
        action="store_false",
    )

    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument(
        "--weight-swap",
        action="store_true",
        default=False,
        help="Run vLLM in dense mode (enable_lora=False) with in-VRAM collective_rpc weight-swap extension",
    )
    parser.add_argument(
        "--worker-extension-cls",
        default=None,
        help="Custom vLLM worker extension qualname (auto-set when --weight-swap is passed)",
    )
    parser.add_argument(
        "--dev-mode",
        action="store_true",
        default=False,
        help="Set VLLM_SERVER_DEV_MODE=1 (auto-set when --weight-swap is passed)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print resolved vLLM command and env as JSON and exit without starting vLLM",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> tuple[ServerConfig, bool]:
    parser = build_arg_parser()
    ns, unknown = parser.parse_known_args(argv)
    weight_swap = bool(ns.weight_swap)
    enable_lora = False if weight_swap else bool(ns.enable_lora)
    worker_ext = ns.worker_extension_cls
    if weight_swap and not worker_ext:
        worker_ext = config.VLLM_WEIGHT_SWAP_EXTENSION_CLS
    dev_mode = bool(ns.dev_mode or weight_swap)
    cfg = ServerConfig(
        model=ns.model,
        host=ns.host,
        port=ns.port,
        served_model_name=ns.served_model_name,
        dtype=ns.dtype,
        max_model_len=ns.max_model_len,
        enable_lora=enable_lora,
        max_loras=ns.max_loras,
        max_lora_rank=ns.max_lora_rank,
        max_cpu_loras=ns.max_cpu_loras,
        max_num_batched_tokens=ns.max_num_batched_tokens,
        gpu_memory_utilization=ns.gpu_memory_utilization,
        enforce_eager=ns.enforce_eager,
        enable_prefix_caching=ns.enable_prefix_caching,
        tensor_parallel_size=ns.tensor_parallel_size,
        trust_remote_code=ns.trust_remote_code,
        weight_swap=weight_swap,
        worker_extension_cls=worker_ext,
        dev_mode=dev_mode,
        extra_args=list(unknown),
    )
    return cfg, bool(ns.dry_run)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg, dry_run = parse_args(argv)
    if dry_run:
        resolved_env = build_vllm_env(cfg=cfg)
        env_out = {
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": resolved_env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"],
        }
        if "VLLM_SERVER_DEV_MODE" in resolved_env:
            env_out["VLLM_SERVER_DEV_MODE"] = resolved_env["VLLM_SERVER_DEV_MODE"]
        info = {
            "command": build_vllm_command(cfg),
            "env": env_out,
        }
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    run_server_in_process(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
