"""8-GPU parallel worker pool for SN3 Run 6 Greedy Sequential Residual evaluation."""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import queue
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

from teutonic_m1.model.config import get_config
from teutonic_m1.stream.master import (
    FP32MasterState,
    load_safetensors_as_fp32,
)
from teutonic_m1.stream.scorer import PyTorchLoopedQwenEvaluator
from teutonic_m1.stream.teu2 import clear_fast_delta_cache
from teutonic_m1.sync.updates import (
    _cached_lora_plan,
    apply_merged_updates_from_fp32_base,
    apply_update,
    clear_lora_cache,
)

logger = logging.getLogger(__name__)

_FAIL_FAST_PROBE_SEQS = 4


def _evaluate_sequences_fail_fast(
    evaluator: Any,
    seqs: Sequence[Sequence[int]],
    probe_seqs: int = _FAIL_FAST_PROBE_SEQS,
) -> tuple[float, list[float], int, bool]:
    """Evaluate first probe_seqs sequences first; stop immediately if any is nonfinite, else reuse them."""
    n = len(seqs)
    if n <= probe_seqs or probe_seqs <= 0:
        mean_loss, per_seq, total_tok = evaluator.evaluate_sequences(seqs)
        return mean_loss, list(per_seq), int(total_tok), False
    head_loss, head_per_seq, head_tok = evaluator.evaluate_sequences(seqs[:probe_seqs])
    if not all(math.isfinite(float(x)) for x in head_per_seq):
        padded = list(head_per_seq) + [float("nan")] * (n - len(head_per_seq))
        return float("nan"), padded, int(head_tok), True
    tail_loss, tail_per_seq, tail_tok = evaluator.evaluate_sequences(seqs[probe_seqs:])
    per_seq = list(head_per_seq) + list(tail_per_seq)
    total_tok = int(head_tok) + int(tail_tok)
    mean_loss = (
        (float(head_loss) * int(head_tok) + float(tail_loss) * int(tail_tok)) / total_tok
        if total_tok > 0
        else 0.0
    )
    return mean_loss, per_seq, total_tok, False


def _worker_main(
    gpu_id: int,
    scale: str,
    checkpoint_dir: str,
    cmd_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"
        model_cfg = get_config(scale)
        t0 = time.monotonic()
        fp32_base = load_safetensors_as_fp32(checkpoint_dir, model_cfg, device=device)
        evaluator = PyTorchLoopedQwenEvaluator(
            model_cfg,
            device=device,
            dtype=torch.bfloat16,
            batch_size=1,
        )
        evaluator.sync_from_fp32(fp32_base)
        res_q.put({"gpu_id": gpu_id, "ok": True, "op": "ready", "seconds": round(time.monotonic() - t0, 2)})
    except Exception as exc:
        res_q.put({"gpu_id": gpu_id, "ok": False, "op": "ready", "error": f"{type(exc).__name__}: {exc}"})
        return

    prefetch_epoch = None
    while True:
        msg = cmd_q.get()
        if msg is None or msg.get("op") == "shutdown":
            res_q.put({"gpu_id": gpu_id, "ok": True, "op": "shutdown"})
            break

        op = msg["op"]
        if op == "prefetch_lora":
            # No model access, reply or changes to eligibility. Drop queued work if
            # it has aged out. The regular load path retries any failed cache fill.
            if time.monotonic() < msg["deadline"]:
                try:
                    if msg["epoch"] != prefetch_epoch:
                        clear_lora_cache()
                        prefetch_epoch = msg["epoch"]
                    _cached_lora_plan(msg["path"], model_cfg)
                except Exception:
                    logger.warning("GPU %d LoRA prefetch failed, loading on demand", gpu_id, exc_info=True)
            continue
        req_id = msg.get("req_id")
        ts = time.monotonic()
        try:
            if op == "eval_base":
                evaluator.sync_from_fp32(fp32_base)
                seqs_a = msg["seqs_a"]
                seqs_b = msg["seqs_b"]
                la, per_a, tok_a, per_tok_a = evaluator.evaluate_sequences_with_tokens(seqs_a)
                lb, per_b, tok_b = evaluator.evaluate_sequences(seqs_b)
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "loss_a": la,
                        "per_seq_a": per_a,
                        "per_tok_a": per_tok_a,
                        "tokens_a": tok_a,
                        "loss_b": lb,
                        "per_seq_b": per_b,
                        "tokens_b": tok_b,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op in ("eval_base_shard", "eval_candidate_shard"):
                evaluator.sync_from_fp32(fp32_base)
                if op == "eval_candidate_shard":
                    # Score from the same FP32 state and in the same addition order
                    # as eval_merged_trial. Keep the master untouched until commit.
                    apply_merged_updates_from_fp32_base(
                        msg["weighted_paths"], fp32_base, evaluator._param_map, model_cfg, alpha=1.0
                    )
                seqs_a = msg["seqs_a"]
                seqs_b = msg["seqs_b"]
                la, per_a, tok_a = evaluator.evaluate_sequences(seqs_a) if seqs_a else (0.0, [], 0)
                sums_a = list(getattr(evaluator, "last_seq_loss_sums", [])) if seqs_a else []
                lb, per_b, tok_b = evaluator.evaluate_sequences(seqs_b) if seqs_b else (0.0, [], 0)
                sums_b = list(getattr(evaluator, "last_seq_loss_sums", [])) if seqs_b else []
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "seq_sums_a": sums_a if op == "eval_candidate_shard" else None,
                        "seq_sums_b": sums_b if op == "eval_candidate_shard" else None,
                        "loss_a": la,
                        "per_seq_a": per_a,
                        "tokens_a": tok_a,
                        "loss_b": lb,
                        "per_seq_b": per_b,
                        "tokens_b": tok_b,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op == "eval_trial":
                path = msg["path"]
                alpha = float(msg["alpha"])
                seqs = msg["seqs"]
                return_per_token = bool(msg.get("return_per_token", False))
                evaluator.sync_from_fp32(fp32_base)
                apply_update(path, evaluator._param_map, model_cfg, alpha=alpha)
                if return_per_token:
                    mean_loss, per_seq, total_tok, per_tok = evaluator.evaluate_sequences_with_tokens(seqs)
                else:
                    mean_loss, per_seq, total_tok = evaluator.evaluate_sequences(seqs)
                    per_tok = None
                out_msg: dict[str, Any] = {
                    "gpu_id": gpu_id,
                    "req_id": req_id,
                    "ok": True,
                    "op": op,
                    "alpha": alpha,
                    "mean_loss": mean_loss,
                    "per_seq": per_seq,
                    "total_tokens": total_tok,
                    "seconds": round(time.monotonic() - ts, 2),
                }
                if per_tok is not None:
                    out_msg["per_tok"] = per_tok
                res_q.put(out_msg)
            elif op == "eval_merged_trial":
                weighted_paths = msg["weighted_paths"]
                alpha = float(msg["alpha"])
                seqs = msg["seqs"]
                evaluator.sync_from_fp32(fp32_base)
                apply_merged_updates_from_fp32_base(
                    weighted_paths,
                    fp32_base,
                    evaluator._param_map,
                    model_cfg,
                    alpha=alpha,
                )
                mean_loss, per_seq, total_tok, early_stopped = _evaluate_sequences_fail_fast(
                    evaluator, seqs
                )
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "alpha": alpha,
                        "mean_loss": mean_loss,
                        "per_seq": per_seq,
                        "total_tokens": total_tok,
                        "early_stopped_nonfinite": early_stopped,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op == "commit_merged":
                weighted_paths = msg["weighted_paths"]
                alpha = float(msg["alpha"])
                modified = 0
                for p, w in weighted_paths:
                    wf = float(w)
                    if wf != 0.0:
                        modified += apply_update(p, fp32_base, model_cfg, alpha=alpha * wf)
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "modified": modified,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op == "eval_loaded":
                seqs = msg["seqs"]
                mean_loss, per_seq, total_tok = evaluator.evaluate_sequences(seqs)
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "mean_loss": mean_loss,
                        "per_seq": per_seq,
                        "total_tokens": total_tok,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op == "commit_delta":
                path = msg["path"]
                alpha = float(msg["alpha"])
                modified = apply_update(path, fp32_base, model_cfg, alpha=alpha)
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "modified": modified,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op == "save_checkpoint":
                clear_fast_delta_cache()
                clear_lora_cache()
                torch.cuda.empty_cache()
                out_dir = Path(msg["out_dir"])
                tokenizer_dir = Path(msg["tokenizer_dir"])
                epoch = int(msg["epoch"])
                prefix = str(msg["prefix"])
                master = FP32MasterState(
                    model_config=model_cfg,
                    state=fp32_base,
                    source_checkpoint_dir=tokenizer_dir,
                    head_seq=epoch,
                )
                def notify_shard(name: str) -> None:
                    res_q.put({"op": "shard_ready", "req_id": req_id, "name": name})

                manifest = master.export_bf16_checkpoint(
                    out_dir,
                    seq=epoch,
                    prefix=prefix,
                    tokenizer_dir=tokenizer_dir,
                    state_snapshot=fp32_base,
                    on_shard=notify_shard if msg.get("notify_shards") else None,
                )
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "manifest": manifest,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            elif op == "reload_base":
                clear_fast_delta_cache()
                clear_lora_cache()
                new_dir = str(msg["checkpoint_dir"])
                del fp32_base
                torch.cuda.empty_cache()
                fp32_base = load_safetensors_as_fp32(new_dir, model_cfg, device=device)
                evaluator.sync_from_fp32(fp32_base)
                res_q.put(
                    {
                        "gpu_id": gpu_id,
                        "req_id": req_id,
                        "ok": True,
                        "op": op,
                        "seconds": round(time.monotonic() - ts, 2),
                    }
                )
            else:
                res_q.put({"gpu_id": gpu_id, "req_id": req_id, "ok": False, "error": f"Unknown op {op}"})
        except Exception as exc:
            res_q.put(
                {
                    "gpu_id": gpu_id,
                    "req_id": req_id,
                    "ok": False,
                    "op": op,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )


class SyncGpuPool:
    """Manages 8 persistent GPU workers (1 per B300) for parallel Greedy Residual eval."""

    def __init__(self, scale: str, checkpoint_dir: str | Path, num_gpus: int = 8) -> None:
        self.scale = scale
        self.checkpoint_dir = str(checkpoint_dir)
        self.num_gpus = max(1, min(int(num_gpus), torch.cuda.device_count() or 1))
        self._ctx = mp.get_context("spawn")
        self._cmd_qs: list[mp.Queue] = []
        self._res_qs: list[mp.Queue] = []
        self._procs: list[mp.Process] = []
        self._req_counter = 0

    def start(self) -> None:
        logger.warning(
            "Starting SyncGpuPool with %d GPUs from %s", self.num_gpus, self.checkpoint_dir
        )
        t0 = time.monotonic()
        for gid in range(self.num_gpus):
            cq = self._ctx.Queue()
            rq = self._ctx.Queue()
            p = self._ctx.Process(
                target=_worker_main,
                args=(gid, self.scale, self.checkpoint_dir, cq, rq),
                daemon=True,
            )
            p.start()
            self._cmd_qs.append(cq)
            self._res_qs.append(rq)
            self._procs.append(p)
        for gid in range(self.num_gpus):
            r = self._res_qs[gid].get(timeout=600)
            if not r.get("ok"):
                raise RuntimeError(f"GPU {gid} failed to start: {r}")
            logger.warning("GPU %d ready in %.1fs", gid, r.get("seconds", 0.0))
        logger.warning("All %d GPUs ready in %.1fs", self.num_gpus, time.monotonic() - t0)

    def stop(self) -> None:
        for cq in self._cmd_qs:
            try:
                cq.put({"op": "shutdown"})
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
        self._cmd_qs.clear()
        self._res_qs.clear()
        self._procs.clear()

    def _next_id(self) -> int:
        self._req_counter += 1
        return self._req_counter

    def _get_response(self, gid: int, expected_req_id: int, timeout: float = 600.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.01, deadline - time.monotonic())
            res = self._res_qs[gid].get(timeout=rem)
            if res.get("req_id") == expected_req_id:
                return res
            logger.warning(
                "Discarding stale GPU %d response req_id=%s (expected %s, op=%s)",
                gid,
                res.get("req_id"),
                expected_req_id,
                res.get("op"),
            )

    def prefetch_lora(self, epoch: int, path: Path, deadline: float) -> None:
        """Best-effort cache warming in idle workers, without waiting in the scanner."""
        for cq in self._cmd_qs:
            try:
                cq.put_nowait({"op": "prefetch_lora", "epoch": epoch, "path": str(path), "deadline": deadline})
            except (queue.Full, OSError, ValueError):
                logger.warning("Skipping LoRA prefetch on unavailable worker", exc_info=True)

    def eval_base(
        self, seqs_a: Sequence[Sequence[int]], seqs_b: Sequence[Sequence[int]]
    ) -> dict[str, Any]:
        req_id = self._next_id()
        self._cmd_qs[0].put(
            {"op": "eval_base", "req_id": req_id, "seqs_a": list(seqs_a), "seqs_b": list(seqs_b)}
        )
        res = self._get_response(0, req_id, timeout=600)
        if not res.get("ok"):
            raise RuntimeError(f"eval_base failed: {res}")
        return res

    def eval_base_parallel(
        self, seqs_a: Sequence[Sequence[int]], seqs_b: Sequence[Sequence[int]]
    ) -> dict[str, Any]:
        return self._eval_splits_parallel(seqs_a, seqs_b, None)

    def eval_candidate_parallel(
        self,
        weighted_paths: Sequence[tuple[str, float]],
        seqs_a: Sequence[Sequence[int]],
        seqs_b: Sequence[Sequence[int]],
    ) -> dict[str, Any]:
        """Score the weighted Run 10 model across GPUs before committing it."""
        paths = [(str(p), float(w)) for p, w in weighted_paths if w != 0.0]
        if not paths:
            raise ValueError("candidate requires at least one nonzero weight")
        return self._eval_splits_parallel(seqs_a, seqs_b, paths)

    def _eval_splits_parallel(
        self,
        seqs_a: Sequence[Sequence[int]],
        seqs_b: Sequence[Sequence[int]],
        paths: Optional[list[tuple[str, float]]],
    ) -> dict[str, Any]:
        """Order each split by the input sequence index, never by completion time."""
        op = "eval_candidate_shard" if paths is not None else "eval_base_shard"
        t0 = time.monotonic()
        sa = list(seqs_a)
        sb = list(seqs_b)
        if paths is None:
            # Unchanged baseline scheduling, including the single-worker small-split path.
            g = self.num_gpus
            if g <= 1 or (len(sa) < g and len(sb) < g):
                req_id = self._next_id()
                self._cmd_qs[0].put({"op": "eval_base_shard", "req_id": req_id, "seqs_a": sa, "seqs_b": sb})
                res = self._get_response(0, req_id, timeout=1200)
                if not res.get("ok"):
                    raise RuntimeError(f"eval_base_parallel failed: {res}")
                res["per_tok_a"] = []
                return res
        g = min(self.num_gpus, max(1, len(sa), len(sb)))

        def _split(items: list[Any], parts: int) -> list[list[Any]]:
            n = len(items)
            base, rem = divmod(n, parts)
            out: list[list[Any]] = []
            pos = 0
            for i in range(parts):
                sz = base + (1 if i < rem else 0)
                out.append(items[pos : pos + sz])
                pos += sz
            return out

        shards_a = _split(sa, g)
        shards_b = _split(sb, g)
        req_ids: dict[int, int] = {}
        for gid in range(g):
            rid = self._next_id()
            req_ids[gid] = rid
            self._cmd_qs[gid].put(
                {
                    "op": op,
                    "req_id": rid,
                    "weighted_paths": paths,
                    "seqs_a": shards_a[gid],
                    "seqs_b": shards_b[gid],
                }
            )

        per_a_all: list[float] = []
        per_b_all: list[float] = []
        tok_a_total = 0
        tok_b_total = 0
        loss_a_num = 0.0
        loss_b_num = 0.0
        sums_a_all: list[float] = []
        sums_b_all: list[float] = []
        first_err: Optional[RuntimeError] = None
        for gid in range(g):
            res = self._get_response(gid, req_ids[gid], timeout=1200)
            if not res.get("ok"):
                if first_err is None:
                    first_err = RuntimeError(f"{op} failed on GPU {gid}: {res}")
                continue
            if (
                len(res.get("per_seq_a", ())) != len(shards_a[gid])
                or len(res.get("per_seq_b", ())) != len(shards_b[gid])
            ):
                if first_err is None:
                    first_err = RuntimeError(f"{op}: incomplete sequence results on GPU {gid}")
                continue
            ta = int(res.get("tokens_a", 0))
            tb = int(res.get("tokens_b", 0))
            tok_a_total += ta
            tok_b_total += tb
            loss_a_num += float(res.get("loss_a", 0.0)) * ta
            loss_b_num += float(res.get("loss_b", 0.0)) * tb
            per_a_all.extend(res.get("per_seq_a", []))
            per_b_all.extend(res.get("per_seq_b", []))
            if paths is not None:
                sa_sums = list(res.get("seq_sums_a") or [])
                sb_sums = list(res.get("seq_sums_b") or [])
                if len(sa_sums) != len(shards_a[gid]) or len(sb_sums) != len(shards_b[gid]):
                    if first_err is None:
                        first_err = RuntimeError(f"{op}: missing per-sequence loss sums on GPU {gid}")
                    continue
                sums_a_all.extend(sa_sums)
                sums_b_all.extend(sb_sums)
        if first_err is not None:
            raise first_err
        if paths is not None:
            # Same accumulation as one serial evaluate_sequences call: add each
            # sequence's loss sum in input order, then divide by total tokens once.
            loss_a_seq = 0.0
            for x in sums_a_all:
                loss_a_seq += float(x)
            loss_b_seq = 0.0
            for x in sums_b_all:
                loss_b_seq += float(x)
            loss_a_num, loss_b_num = loss_a_seq, loss_b_seq
            tok_a_den, tok_b_den = max(1, tok_a_total), max(1, tok_b_total)
        else:
            tok_a_den, tok_b_den = max(1, tok_a_total), max(1, tok_b_total)
        return {
            "gpu_id": 0,
            "ok": True,
            "op": "eval_candidate_parallel" if paths is not None else "eval_base_parallel",
            "loss_a": loss_a_num / tok_a_den,
            "per_seq_a": per_a_all,
            "per_tok_a": [],
            "tokens_a": tok_a_total,
            "loss_b": loss_b_num / tok_b_den,
            "per_seq_b": per_b_all,
            "tokens_b": tok_b_total,
            "seconds": round(time.monotonic() - t0, 2),
        }

    def eval_loaded(self, gpu_id: int, seqs: Sequence[Sequence[int]]) -> dict[str, Any]:
        req_id = self._next_id()
        self._cmd_qs[gpu_id].put({"op": "eval_loaded", "req_id": req_id, "seqs": list(seqs)})
        res = self._get_response(gpu_id, req_id, timeout=600)
        if not res.get("ok"):
            raise RuntimeError(f"eval_loaded failed on GPU {gpu_id}: {res}")
        return res

    def eval_trials_parallel(
        self,
        trials: Sequence[tuple[str, float, Any]],
        seqs: Sequence[Sequence[int]],
        *,
        return_per_token: bool = False,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """Run (path, alpha, tag) trials across all GPUs in parallel.

        Returns list of (tag, result_dict) in the same order as trials.
        Each result_dict includes 'gpu_id' so the caller can immediately run eval_loaded()
        on the winning GPU without re-applying the TEU2 file!
        """
        seqs_list = list(seqs)
        results: list[Optional[tuple[Any, dict[str, Any]]]] = [None] * len(trials)
        # Static assignment that keeps each submission's trials together on one GPU
        # so that worker's decoded-delta cache is reused across alphas.
        gpu_queues: dict[int, list[int]] = {g: [] for g in range(self.num_gpus)}
        path_order: dict[str, int] = {}
        for path, _alpha, _tag in trials:
            path_order.setdefault(str(path), len(path_order))
        if len(path_order) <= 1:
            # One submission (line search): spread its alphas across all GPUs. Every
            # trial is the same file, so each GPU still reuses its decoded delta.
            for i in range(len(trials)):
                gpu_queues[i % self.num_gpus].append(i)
        else:
            # Several submissions (screening): give each submission to one GPU so all
            # of its alphas reuse that worker's decoded delta, whatever the count.
            for i, (path, _alpha, _tag) in enumerate(trials):
                gpu_queues[path_order[str(path)] % self.num_gpus].append(i)
            for g in gpu_queues:
                gpu_queues[g].sort(key=lambda i: path_order[str(trials[i][0])])
        gpu_pos: dict[int, int] = {g: 0 for g in range(self.num_gpus)}
        in_flight: dict[int, tuple[int, Any, int]] = {}
        first_error: Optional[RuntimeError] = None

        def _remaining() -> bool:
            return any(gpu_pos[g] < len(gpu_queues[g]) for g in range(self.num_gpus))

        while (_remaining() and first_error is None) or in_flight:
            # Dispatch to idle GPUs (stop dispatching if any trial failed)
            if first_error is None:
                for gid in range(self.num_gpus):
                    if gid not in in_flight and gpu_pos[gid] < len(gpu_queues[gid]):
                        pending_idx = gpu_queues[gid][gpu_pos[gid]]
                        gpu_pos[gid] += 1
                        path, alpha, tag = trials[pending_idx]
                        req_id = self._next_id()
                        self._cmd_qs[gid].put(
                            {
                                "op": "eval_trial",
                                "req_id": req_id,
                                "path": str(path),
                                "alpha": float(alpha),
                                "seqs": seqs_list,
                                "return_per_token": bool(return_per_token),
                            }
                        )
                        in_flight[gid] = (pending_idx, tag, req_id)

            # Poll any finished GPU (always drain in_flight even after error)
            progressed = False
            for gid in list(in_flight.keys()):
                try:
                    res = self._res_qs[gid].get(timeout=0.05)
                except queue.Empty:
                    continue
                idx, tag, expected_req_id = in_flight[gid]
                if res.get("req_id") != expected_req_id:
                    logger.warning(
                        "Discarding stale GPU %d response req_id=%s (expected %s, op=%s)",
                        gid,
                        res.get("req_id"),
                        expected_req_id,
                        res.get("op"),
                    )
                    progressed = True
                    continue
                in_flight.pop(gid)
                if not res.get("ok"):
                    if first_error is None:
                        first_error = RuntimeError(f"eval_trial failed on GPU {gid} ({tag}): {res}")
                else:
                    results[idx] = (tag, res)
                progressed = True
            if not progressed:
                time.sleep(0.05)

        if first_error is not None:
            raise first_error

        return [r for r in results if r is not None]

    def eval_merged_trials_parallel(
        self,
        weighted_paths: Sequence[tuple[str, float]],
        alphas: Sequence[float],
        seqs: Sequence[Sequence[int]],
    ) -> list[tuple[float, dict[str, Any]]]:
        """Run 1D line search over alphas for a joint weighted merge across all GPUs in parallel."""
        paths = [(str(p), float(w)) for p, w in weighted_paths if float(w) != 0.0]
        return self._eval_weighted_jobs([(paths, float(a)) for a in alphas], seqs)

    def eval_subsets_parallel(
        self,
        subsets: Sequence[Sequence[tuple[str, float]]],
        alpha: float,
        seqs: Sequence[Sequence[int]],
    ) -> list[list[float]]:
        """Evaluate each subset from the same unmodified FP32 base."""
        trials = self._eval_weighted_jobs([(paths, alpha) for paths in subsets], seqs)
        return [result["per_seq"] for _, result in trials]

    def eval_loo_parallel(
        self,
        subsets: Sequence[Sequence[tuple[str, float]]],
        alpha: float,
        seqs: Sequence[Sequence[int]],
    ) -> list[list[float]]:
        """Schedule full waves intact, then distribute the last wave by sequence."""
        n = len(seqs)
        tail = len(subsets) % self.num_gpus
        if not tail or n < self.num_gpus:
            return self.eval_subsets_parallel(subsets, alpha, seqs)

        # Cut a flattened tail of (coalition, sequence) pairs into equal spans.
        # A span crossing a model boundary requires two separate merge jobs.
        full = len(subsets) - tail
        parts = [(job, 0, n) for job in range(full)]
        width = (tail * n + self.num_gpus - 1) // self.num_gpus
        for job in range(tail):
            start = 0
            while start < n:
                stop = min(n, start + width - (job * n + start) % width)
                parts.append((full + job, start, stop))
                start = stop

        # Dispatch large chunks first. The existing scheduler feeds free workers.
        parts.sort(key=lambda part: part[2] - part[1], reverse=True)
        results = self._eval_weighted_jobs(
            [(subsets[job], alpha) for job, _, _ in parts], seqs,
            spans=[(start, stop) for _, start, stop in parts],
        )
        if len(parts) != len(results):
            raise RuntimeError("missing LOO shard results")
        vectors: list[list[float]] = [[0.0] * n for _ in subsets]
        for (job, start, stop), (_, result) in zip(parts, results):
            if len(result["per_seq"]) != stop - start:
                raise RuntimeError(f"incomplete LOO shard for job {job} at {start}:{stop}")
            vectors[job][start:stop] = result["per_seq"]
        return vectors

    def _eval_weighted_jobs(
        self,
        jobs: Sequence[tuple[Sequence[tuple[str, float]], float]],
        seqs: Sequence[Sequence[int]],
        *,
        spans: Optional[Sequence[tuple[int, int]]] = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        seqs_list = list(seqs)
        results: list[Optional[tuple[float, dict[str, Any]]]] = [None] * len(jobs)
        next_idx = 0
        in_flight: dict[int, tuple[int, float, int]] = {}
        first_error: Optional[RuntimeError] = None

        while (next_idx < len(jobs) and first_error is None) or in_flight:
            if first_error is None:
                for gid in range(self.num_gpus):
                    if gid not in in_flight and next_idx < len(jobs):
                        idx = next_idx
                        next_idx += 1
                        wp_list, a = jobs[idx]
                        req_id = self._next_id()
                        self._cmd_qs[gid].put(
                            {
                                "op": "eval_merged_trial",
                                "req_id": req_id,
                                "weighted_paths": wp_list,
                                "alpha": a,
                                "seqs": seqs_list if spans is None else seqs_list[slice(*spans[idx])],
                            }
                        )
                        in_flight[gid] = (idx, a, req_id)

            progressed = False
            for gid in list(in_flight.keys()):
                try:
                    res = self._res_qs[gid].get(timeout=0.05)
                except queue.Empty:
                    continue
                idx, a, expected_req_id = in_flight[gid]
                if res.get("req_id") != expected_req_id:
                    logger.warning(
                        "Discarding stale GPU %d response req_id=%s (expected %s, op=%s)",
                        gid,
                        res.get("req_id"),
                        expected_req_id,
                        res.get("op"),
                    )
                    progressed = True
                    continue
                in_flight.pop(gid)
                if not res.get("ok"):
                    if first_error is None:
                        first_error = RuntimeError(f"eval_merged_trial failed on GPU {gid} (alpha={a}): {res}")
                else:
                    results[idx] = (a, res)
                progressed = True
            if not progressed:
                time.sleep(0.05)

        if first_error is not None:
            raise first_error

        return [r for r in results if r is not None]

    def commit_merged_all(self, weighted_paths: Sequence[tuple[str, float]], alpha: float) -> None:
        wp_list = [(str(p), float(w)) for p, w in weighted_paths if float(w) != 0.0]
        req_id = self._next_id()
        for gid in range(self.num_gpus):
            self._cmd_qs[gid].put(
                {
                    "op": "commit_merged",
                    "req_id": req_id,
                    "weighted_paths": wp_list,
                    "alpha": float(alpha),
                }
            )
        first_error: Optional[RuntimeError] = None
        for gid in range(self.num_gpus):
            res = self._get_response(gid, req_id, timeout=600)
            if not res.get("ok") and first_error is None:
                first_error = RuntimeError(f"commit_merged failed on GPU {gid}: {res}")
        if first_error is not None:
            raise first_error

    def commit_delta_all(self, path: str | Path, alpha: float) -> None:
        req_id = self._next_id()
        for gid in range(self.num_gpus):
            self._cmd_qs[gid].put(
                {"op": "commit_delta", "req_id": req_id, "path": str(path), "alpha": float(alpha)}
            )
        first_error: Optional[RuntimeError] = None
        for gid in range(self.num_gpus):
            res = self._get_response(gid, req_id, timeout=600)
            if not res.get("ok") and first_error is None:
                first_error = RuntimeError(f"commit_delta failed on GPU {gid}: {res}")
        if first_error is not None:
            raise first_error

    def save_checkpoint(
        self, out_dir: str | Path, *, tokenizer_dir: str | Path, epoch: int, prefix: str,
        on_shard: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        req_id = self._next_id()
        self._cmd_qs[0].put(
            {
                "op": "save_checkpoint",
                "req_id": req_id,
                "out_dir": str(out_dir),
                "tokenizer_dir": str(tokenizer_dir),
                "epoch": int(epoch),
                "prefix": str(prefix),
                "notify_shards": on_shard is not None,
            }
        )
        deadline = time.monotonic() + 1200
        while True:
            res = self._get_response(0, req_id, timeout=max(0.01, deadline - time.monotonic()))
            if res.get("op") != "shard_ready":
                if not res.get("ok"):
                    raise RuntimeError(f"save_checkpoint failed: {res}")
                return res["manifest"]
            if on_shard is not None:
                try:
                    on_shard(res["name"])
                except Exception:
                    # Still drain this request. The parent reconciles all missing
                    # uploads against the completed manifest before publication.
                    logger.exception("Cannot queue early upload for %s", res.get("name"))
