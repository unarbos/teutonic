"""Throughput sweep benchmark CLI for the Teutonic Mechanism 1 eval server.

Sweeps concurrency, batch sizes, max_loras, and prefix caching; reports
tokens/s, sequences/s, and loss-eval throughput; writes JSON.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from teutonic_m1.contracts import Scorer
from teutonic_m1.eval_server.client import EvalClient, LocalHFScorer
from teutonic_m1.eval_server.server import ServerConfig, launch_server, wait_for_server


def generate_synthetic_prompts(
    n_sequences: int,
    seq_len: int,
    *,
    vocab_size: int = 1000,
    seed: int = 0,
) -> list[list[int]]:
    """Generate deterministic random token-id prompts for benchmarking."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, vocab_size, size=(n_sequences, seq_len), dtype=np.int64)
    return arr.tolist()


def benchmark_scorer(
    scorer: Scorer,
    prompts: list[list[int]],
    *,
    lora_paths: Sequence[Optional[str]] = (None,),
    repeats: int = 1,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Measure throughput and latency of a Scorer over prompts and LoRA list."""
    latencies: list[float] = []
    total_tokens = 0
    total_sequences = 0
    total_evals = 0
    nlls: list[float] = []

    t0 = time.perf_counter()
    for _ in range(repeats):
        for lora in lora_paths:
            call_t0 = time.perf_counter()
            res = scorer.loss(prompts, lora_path=lora)
            latencies.append(time.perf_counter() - call_t0)
            total_tokens += res.n_tokens
            total_sequences += len(prompts)
            total_evals += 1
            nlls.append(res.mean_nll)
    elapsed_s = max(time.perf_counter() - t0, 1e-9)

    sorted_lat = sorted(latencies)
    p50 = statistics.median(sorted_lat) if sorted_lat else 0.0
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0
    p95 = sorted_lat[p95_idx] if sorted_lat else 0.0

    result: dict[str, Any] = {
        "elapsed_s": elapsed_s,
        "evals_per_sec": total_evals / elapsed_s,
        "mean_nll": float(statistics.fmean(nlls)) if nlls else 0.0,
        "n_evals": total_evals,
        "n_scored_tokens": total_tokens,
        "n_sequences": total_sequences,
        "p50_latency_s": p50,
        "p95_latency_s": p95,
        "sequences_per_sec": total_sequences / elapsed_s,
        "tokens_per_sec": total_tokens / elapsed_s,
    }
    if metadata:
        result.update(metadata)
    return result


def run_sweep(
    *,
    base_url: Optional[str] = None,
    model_dir: Optional[str] = None,
    scorer_mode: str = "http",
    concurrencies: Sequence[int] = (1, 4, 8),
    batch_sizes: Sequence[int] = (4, 16),
    max_loras_list: Sequence[int] = (16,),
    prefix_caching_list: Sequence[bool] = (False,),
    lora_paths: Sequence[Optional[str]] = (None,),
    n_sequences: int = 32,
    seq_len: int = 128,
    vocab_size: int = 1000,
    repeats: int = 1,
    seed: int = 0,
    port: int = 8000,
    max_lora_rank: int = 256,
    server_timeout: float = 300.0,
    scorer_factory: Optional[Callable[[int, int], Scorer]] = None,
) -> dict[str, Any]:
    """Run a parameter sweep and return a JSON-serializable report dict."""
    prompts = generate_synthetic_prompts(
        n_sequences=n_sequences, seq_len=seq_len, vocab_size=vocab_size, seed=seed
    )
    results: list[dict[str, Any]] = []

    if scorer_factory is not None:
        for max_loras in max_loras_list:
            for pc in prefix_caching_list:
                for bs in batch_sizes:
                    for conc in concurrencies:
                        scorer = scorer_factory(bs, conc)
                        rec = benchmark_scorer(
                            scorer,
                            prompts,
                            lora_paths=lora_paths,
                            repeats=repeats,
                            metadata={
                                "batch_size": bs,
                                "concurrency": conc,
                                "max_loras": max_loras,
                                "prefix_caching": pc,
                                "seq_len": seq_len,
                            },
                        )
                        results.append(rec)
    elif scorer_mode == "local-hf":
        if not model_dir:
            raise ValueError("model_dir is required when scorer_mode='local-hf'")
        for bs in batch_sizes:
            scorer = LocalHFScorer(model_dir, batch_size=bs)
            rec = benchmark_scorer(
                scorer,
                prompts,
                lora_paths=lora_paths,
                repeats=repeats,
                metadata={
                    "batch_size": bs,
                    "concurrency": 1,
                    "max_loras": max_loras_list[0] if max_loras_list else 1,
                    "prefix_caching": False,
                    "seq_len": seq_len,
                },
            )
            results.append(rec)
    elif base_url is not None:
        for bs in batch_sizes:
            for conc in concurrencies:
                with EvalClient(
                    base_url, batch_size=bs, max_concurrency=conc
                ) as client:
                    rec = benchmark_scorer(
                        client,
                        prompts,
                        lora_paths=lora_paths,
                        repeats=repeats,
                        metadata={
                            "batch_size": bs,
                            "concurrency": conc,
                            "max_loras": max_loras_list[0] if max_loras_list else None,
                            "prefix_caching": (
                                prefix_caching_list[0] if prefix_caching_list else None
                            ),
                            "seq_len": seq_len,
                        },
                    )
                    results.append(rec)
    elif model_dir is not None:
        # Launch/stop vLLM server for each (max_loras, prefix_caching) configuration
        for max_loras in max_loras_list:
            for pc in prefix_caching_list:
                cfg = ServerConfig(
                    model=model_dir,
                    host="127.0.0.1",
                    port=port,
                    max_loras=max_loras,
                    max_lora_rank=max_lora_rank,
                    enable_prefix_caching=pc,
                )
                url = f"http://127.0.0.1:{port}"
                proc = launch_server(cfg)
                try:
                    if not wait_for_server(url, timeout=server_timeout, process=proc):
                        raise TimeoutError(
                            f"Eval server at {url} did not become healthy within {server_timeout}s"
                        )
                    for bs in batch_sizes:
                        for conc in concurrencies:
                            with EvalClient(
                                url, batch_size=bs, max_concurrency=conc
                            ) as client:
                                rec = benchmark_scorer(
                                    client,
                                    prompts,
                                    lora_paths=lora_paths,
                                    repeats=repeats,
                                    metadata={
                                        "batch_size": bs,
                                        "concurrency": conc,
                                        "max_loras": max_loras,
                                        "prefix_caching": pc,
                                        "seq_len": seq_len,
                                    },
                                )
                                results.append(rec)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except Exception:
                        proc.kill()
    else:
        raise ValueError("Provide --base-url or --model")

    best = max(results, key=lambda r: r["tokens_per_sec"]) if results else None
    return {
        "best": best,
        "config": {
            "batch_sizes": list(batch_sizes),
            "concurrencies": list(concurrencies),
            "lora_paths": list(lora_paths),
            "max_loras_list": list(max_loras_list),
            "n_sequences": n_sequences,
            "prefix_caching_list": list(prefix_caching_list),
            "repeats": repeats,
            "scorer_mode": scorer_mode,
            "seq_len": seq_len,
        },
        "results": results,
    }


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_bool_list(raw: str) -> list[bool]:
    out: list[bool] = []
    for item in raw.split(","):
        s = item.strip().lower()
        if not s:
            continue
        if s in ("1", "true", "yes", "on"):
            out.append(True)
        elif s in ("0", "false", "no", "off"):
            out.append(False)
        else:
            raise argparse.ArgumentTypeError(f"Invalid boolean value: {item!r}")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Teutonic Mechanism 1 eval server throughput."
    )
    parser.add_argument("--base-url", default=None, help="URL of an already-running eval server")
    parser.add_argument("--model", default=None, help="Base model dir (for managed server or local-hf)")
    parser.add_argument(
        "--scorer",
        choices=("http", "local-hf"),
        default="http",
        help="Scoring backend (http or local-hf)",
    )
    parser.add_argument("--concurrencies", default="1,4,8", help="Comma-separated concurrency levels")
    parser.add_argument("--batch-sizes", default="4,16", help="Comma-separated batch sizes")
    parser.add_argument("--max-loras-list", default="16", help="Comma-separated max_loras values")
    parser.add_argument(
        "--prefix-caching-list",
        default="false",
        help="Comma-separated booleans (e.g. false,true)",
    )
    parser.add_argument("--lora-paths", nargs="*", default=None, help="Optional LoRA paths to evaluate")
    parser.add_argument("--n-sequences", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-lora-rank", type=int, default=256)
    parser.add_argument("--out", required=True, help="Output JSON report path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    ns = parser.parse_args(argv)

    loras: list[Optional[str]] = list(ns.lora_paths) if ns.lora_paths else [None]
    report = run_sweep(
        base_url=ns.base_url,
        model_dir=ns.model,
        scorer_mode=ns.scorer,
        concurrencies=_parse_int_list(ns.concurrencies),
        batch_sizes=_parse_int_list(ns.batch_sizes),
        max_loras_list=_parse_int_list(ns.max_loras_list),
        prefix_caching_list=_parse_bool_list(ns.prefix_caching_list),
        lora_paths=loras,
        n_sequences=ns.n_sequences,
        seq_len=ns.seq_len,
        vocab_size=ns.vocab_size,
        repeats=ns.repeats,
        seed=ns.seed,
        port=ns.port,
        max_lora_rank=ns.max_lora_rank,
    )

    out_path = Path(ns.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if report["best"]:
        b = report["best"]
        print(
            f"Best: {b['tokens_per_sec']:.1f} tok/s, {b['sequences_per_sec']:.2f} seq/s, "
            f"{b['evals_per_sec']:.2f} eval/s (batch={b['batch_size']}, conc={b['concurrency']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
