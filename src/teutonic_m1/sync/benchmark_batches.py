"""Read-only microbatch benchmark. No validator, chain client, uploads, or credential access.

Run on an available device with a completed Run 10 epoch record, its exported
checkpoint and local evaluation pool. Reports parity against batch size 1.
A sample is a check for regressions, not a decision to change scoring.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import median
from typing import Any, Sequence

import torch

from teutonic_m1.data.eval_pool import EvalPoolReader
from teutonic_m1.model.config import get_config
from teutonic_m1.stream.master import load_safetensors_as_fp32
from teutonic_m1.stream.scorer import PyTorchLoopedQwenEvaluator


@torch.inference_mode()
def benchmark(
    evaluator: PyTorchLoopedQwenEvaluator,
    rows: Sequence[Sequence[int]],
    sizes: Sequence[int] = (1, 2, 4),
    repeats: int = 3,
) -> list[dict[str, Any]]:
    """Measure equal workloads with aligned sequence indices and a warmed model."""
    if not rows or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected nonempty equal-length sequences")
    if not sizes or sizes[0] != 1 or any(n < 1 or len(rows) % n for n in sizes) or repeats < 1:
        raise ValueError("start at batch 1, use exact batches and positive repeats")
    old = evaluator.batch_size
    gpu = evaluator.device.type == "cuda"
    expected = sum(len(row) - 1 for row in rows)
    reports = []
    ref = None
    try:
        for n in sizes:
            evaluator.batch_size = n
            timings = []
            peak = None
            max_diff, max_mean_diff = 0.0, 0.0
            try:
                evaluator.evaluate_sequences(rows[:n])
                if gpu:
                    torch.cuda.synchronize(evaluator.device)
                    torch.cuda.reset_peak_memory_stats(evaluator.device)
                for _ in range(repeats):
                    start = time.perf_counter()
                    mean, vec, tokens = evaluator.evaluate_sequences(rows)
                    if gpu:
                        torch.cuda.synchronize(evaluator.device)
                    timings.append(time.perf_counter() - start)
                    if (tokens != expected or len(vec) != len(rows) or not math.isfinite(mean)
                            or not all(math.isfinite(x) for x in vec)):
                        raise RuntimeError("invalid loss output or token counts")
                    if ref is None:
                        ref = (mean, list(vec))
                    max_diff = max(max_diff, max(abs(x-y) for x, y in zip(vec, ref[1])))
                    max_mean_diff = max(max_mean_diff, abs(mean - ref[0]))
                if gpu:
                    peak = torch.cuda.max_memory_allocated(evaluator.device)
            except torch.cuda.OutOfMemoryError:
                if n == 1:
                    raise
                reports.append({"batch_size": n, "error": "out_of_memory"})
                break
            seconds = median(timings)
            reports.append({
                "batch_size": n, "seconds": seconds, "tokens": tokens,
                "tokens_per_second": tokens / seconds, "peak_bytes": peak,
                "max_abs_seq_loss_diff": max_diff, "abs_mean_loss_diff": max_mean_diff,
                "speedup": reports[0]["seconds"] / seconds if reports else 1.0,
            })
    finally:
        evaluator.batch_size = old
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch-json", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-pool", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--scale", choices=("tiny", "35b"), default="35b")
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4])
    args = p.parse_args()
    record = json.loads(args.epoch_json.read_text())
    manifest = json.loads((args.checkpoint / "checkpoint_manifest.json").read_text())
    if (record["status"] != "published" or record["loo"]["schema"] != "run10_split_a_loo_v2"
            or not record["merged_checkpoint_sha256"]
            or record["merged_checkpoint_sha256"] != manifest["checkpoint_sha256"]):
        p.error("expected a matching published Run 10 v2 checkpoint")
    splits = {}
    source = EvalPoolReader(args.eval_pool)
    try:
        for label, length in [("a", 1024), ("b", 2048)]:
            ids = record["loo"]["seq_ids_" + label]
            if not 0 < args.count <= len(ids):
                p.error("invalid sequence count")
            splits[label] = [source.read_sequence(i, seq_len=length) for i in ids[:args.count]]
    finally:
        source.close()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        free, _ = torch.cuda.mem_get_info(device)
        if free < manifest["total_bytes"] + 24 * 1024**3:
            p.error("insufficient spare memory for a separate BF16 model plus workspace")
    cfg = get_config(args.scale)
    evaluator = PyTorchLoopedQwenEvaluator(cfg, device=args.device, dtype=torch.bfloat16, batch_size=1)
    # Keep the extra FP32 copy off the GPU and release it before measurements.
    evaluator.sync_from_fp32(load_safetensors_as_fp32(args.checkpoint, cfg, device="cpu"))
    for label, rows in splits.items():
        print(json.dumps({
            "epoch": record["epoch"], "checkpoint": manifest["checkpoint_sha256"],
            "split": label, "sequences": len(rows), "device": str(device),
            "results": benchmark(evaluator, rows, args.sizes, args.repeats),
        }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
