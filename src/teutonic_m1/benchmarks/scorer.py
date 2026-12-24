"""Log-likelihood benchmark scoring engines (vLLM 8-GPU pool + safe one-off HF multi-GPU)."""

from __future__ import annotations

import concurrent.futures
import math
import queue
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import requests
from requests.adapters import HTTPAdapter

from teutonic_m1.eval_server.client import (
    _extract_choice_prompt_logprobs,
    _lookup_token_logprob,
)


class BenchmarkAbortedError(RuntimeError):
    """Raised when the submission window is nearing close or validator activity resumes."""


def compute_continuation_start(ctx_ids: Sequence[int], full_ids: Sequence[int]) -> int:
    """Find the token index in `full_ids` where the choice continuation begins.

    Handles BPE boundary merges where the last token of `ctx_ids` merges with the
    first characters of the continuation. Guarantees `1 <= start < len(full_ids)`
    whenever `len(full_ids) >= 2`.
    """
    n_full = len(full_ids)
    if n_full < 2:
        raise ValueError(f"full_ids must have >= 2 tokens, got {n_full}")
    lcp = 0
    lim = min(len(ctx_ids), n_full)
    while lcp < lim and int(ctx_ids[lcp]) == int(full_ids[lcp]):
        lcp += 1
    if lcp >= n_full:
        # Choice did not add a distinct token (rare edge case); score the final token.
        return n_full - 1
    return max(1, lcp)


def prepare_mc_requests(
    examples: Sequence[dict[str, Any]],
    encode_fn: Callable[[str], list[int]],
    *,
    max_seq_len: int = 8192,
) -> tuple[list[list[int]], list[int], list[tuple[int, int, int]]]:
    """Tokenize multiple-choice examples into flat prompt sequences.

    Returns:
      sequences: list of token ID lists to score
      start_indices: list of continuation start token index per sequence
      index_map: list of (example_idx, choice_idx, choice_char_len)
    """
    sequences: list[list[int]] = []
    start_indices: list[int] = []
    index_map: list[tuple[int, int, int]] = []

    for ex_idx, ex in enumerate(examples):
        ctx = str(ex["context"])
        ctx_ids = encode_fn(ctx)
        for ch_idx, ch in enumerate(ex["choices"]):
            ch_str = str(ch)
            full_ids = encode_fn(ctx + ch_str)
            if len(full_ids) > max_seq_len:
                # Truncate from the left of context, preserving continuation.
                excess = len(full_ids) - max_seq_len
                full_ids = full_ids[excess:]
                ctx_ids_adj = ctx_ids[excess:] if excess < len(ctx_ids) else []
                start = compute_continuation_start(ctx_ids_adj, full_ids)
            else:
                start = compute_continuation_start(ctx_ids, full_ids)
            sequences.append(full_ids)
            start_indices.append(start)
            index_map.append((ex_idx, ch_idx, max(1, len(ch_str))))
    return sequences, start_indices, index_map


def aggregate_mc_scores(
    examples: Sequence[dict[str, Any]],
    logliks: Sequence[float],
    index_map: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    """Compute `acc` and `acc_norm` from per-choice log-likelihoods."""
    n = len(examples)
    per_ex: list[dict[int, tuple[float, int]]] = [{} for _ in range(n)]
    for ll, (ex_idx, ch_idx, ch_len) in zip(logliks, index_map):
        per_ex[ex_idx][ch_idx] = (float(ll), int(ch_len))

    correct = 0
    correct_norm = 0
    for ex_idx, ex in enumerate(examples):
        gold = int(ex["gold"])
        ch_map = per_ex[ex_idx]
        if not ch_map:
            raise ValueError(f"Missing choice scores for example {ex_idx}")
        pred_raw = max(ch_map.keys(), key=lambda c: ch_map[c][0])
        pred_norm = max(ch_map.keys(), key=lambda c: ch_map[c][0] / float(ch_map[c][1]))
        if pred_raw == gold:
            correct += 1
        if pred_norm == gold:
            correct_norm += 1

    return {
        "acc": round(correct / n, 6) if n > 0 else 0.0,
        "acc_norm": round(correct_norm / n, 6) if n > 0 else 0.0,
        "correct": correct,
        "correct_norm": correct_norm,
        "n": n,
    }


def score_ppl_from_logliks(
    sequences: Sequence[Sequence[int]],
    logliks: Sequence[float],
) -> dict[str, Any]:
    """Compute mean NLL and perplexity from sequence sum-logprobs (start_idx=1)."""
    total_nll = 0.0
    total_tokens = 0
    for seq, ll in zip(sequences, logliks):
        n_tok = max(0, len(seq) - 1)
        total_nll += -float(ll)
        total_tokens += n_tok
    if total_tokens <= 0:
        raise ValueError("No tokens scored for perplexity")
    mean_nll = total_nll / total_tokens
    ppl = math.exp(min(mean_nll, 80.0))
    return {
        "ppl": round(ppl, 6),
        "mean_nll": round(mean_nll, 6),
        "n_tokens": total_tokens,
        "n_sequences": len(sequences),
    }


class VLLMPoolScorer:
    """Distributes prompt-logprob scoring across the running vLLM eval servers.

    Strictly read-only: never swaps weights, never resets caches, and checks the
    abort callback before every batch so it never delays validator epochs.
    """

    def __init__(
        self,
        base_urls: Sequence[str],
        *,
        model_name: str = "teutonic-looped-qwen-35b",
        batch_size: int = 16,
        workers_per_url: int = 2,
        timeout: float = 120.0,
        abort_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        if not base_urls:
            raise ValueError("base_urls must be non-empty")
        self.base_urls = [u.rstrip("/") for u in base_urls]
        self.model_name = model_name
        self.batch_size = max(1, int(batch_size))
        self.workers_per_url = max(1, int(workers_per_url))
        self.timeout = float(timeout)
        self.abort_check = abort_check

        self._sessions: dict[str, requests.Session] = {}
        for u in self.base_urls:
            s = requests.Session()
            adapter = HTTPAdapter(pool_connections=self.workers_per_url + 2, pool_maxsize=self.workers_per_url + 2)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            self._sessions[u] = s

    def close(self) -> None:
        for s in self._sessions.values():
            s.close()

    def _check_abort(self) -> None:
        if self.abort_check is not None:
            reason = self.abort_check()
            if reason:
                raise BenchmarkAbortedError(reason)

    def _score_batch_on_url(
        self,
        url: str,
        seqs: Sequence[Sequence[int]],
        starts: Sequence[int],
    ) -> list[float]:
        self._check_abort()
        payload = {
            "model": self.model_name,
            "prompt": [list(map(int, s)) for s in seqs],
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 1,
        }
        resp = self._sessions[url].post(
            f"{url}/v1/completions",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        if len(choices) != len(seqs):
            raise RuntimeError(f"Expected {len(seqs)} choices from {url}, got {len(choices)}")
        # Sort by choice index just in case server returns out of order.
        choices = sorted(choices, key=lambda c: int(c.get("index", 0)))
        out: list[float] = []
        for seq, start, ch in zip(seqs, starts, choices):
            plp = _extract_choice_prompt_logprobs(ch)
            if len(plp) != len(seq):
                raise ValueError(f"prompt_logprobs len {len(plp)} != seq len {len(seq)}")
            ll = 0.0
            for pos in range(int(start), len(seq)):
                ll += _lookup_token_logprob(plp[pos], int(seq[pos]))
            out.append(ll)
        return out

    def score_spans(
        self,
        sequences: Sequence[Sequence[int]],
        start_indices: Sequence[int],
        *,
        batch_size: Optional[int] = None,
    ) -> list[float]:
        """Score sum of logprobs over `seq[start:]` for each sequence."""
        n = len(sequences)
        if n == 0:
            return []
        bs = max(1, int(batch_size or self.batch_size))
        batches: list[tuple[int, Sequence[Sequence[int]], Sequence[int]]] = []
        for i in range(0, n, bs):
            batches.append((i, sequences[i : i + bs], start_indices[i : i + bs]))

        results: list[Optional[float]] = [None] * n
        url_q: queue.Queue[str] = queue.Queue()
        for _ in range(self.workers_per_url):
            for u in self.base_urls:
                url_q.put(u)

        max_workers = len(self.base_urls) * self.workers_per_url

        def run_one(item: tuple[int, Sequence[Sequence[int]], Sequence[int]]) -> tuple[int, list[float]]:
            offset, b_seqs, b_starts = item
            u = url_q.get()
            try:
                vals = self._score_batch_on_url(u, b_seqs, b_starts)
                return offset, vals
            finally:
                url_q.put(u)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(run_one, b) for b in batches]
            for fut in concurrent.futures.as_completed(futs):
                offset, vals = fut.result()
                for j, v in enumerate(vals):
                    results[offset + j] = v

        return [float(v) for v in results]


class LocalHFMultiGPUScorer:
    """One-off local HF scorer for Epoch 0 baseline without touching live vLLM servers.

    Shards the checkpoint across GPUs 1..7 with a strict per-GPU memory cap
    (default 16 GiB/GPU, leaving >27 GiB free on every B300 and GPU 0 untouched).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        gpu_ids: Sequence[int] = (1, 2, 3, 4, 5, 6, 7),
        max_memory_gib_per_gpu: int = 16,
        cpu_memory_gib: int = 128,
        batch_size: int = 4,
        abort_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        import torch
        import teutonic_m1.model.modeling  # noqa: F401 - register looped_qwen AutoModel
        from transformers import AutoModelForCausalLM

        self.checkpoint_dir = Path(checkpoint_dir)
        self.batch_size = max(1, int(batch_size))
        self.abort_check = abort_check
        self._torch = torch

        max_mem: dict[Any, str] = {int(g): f"{int(max_memory_gib_per_gpu)}GiB" for g in gpu_ids}
        max_mem["cpu"] = f"{int(cpu_memory_gib)}GiB"

        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.checkpoint_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_mem,
            trust_remote_code=True,
            use_kernels=False,
        )
        self.model.eval()
        # First parameter device is where input_ids should land.
        self._input_device = next(self.model.parameters()).device

    def close(self) -> None:
        import gc

        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def score_spans(
        self,
        sequences: Sequence[Sequence[int]],
        start_indices: Sequence[int],
        *,
        batch_size: Optional[int] = None,
    ) -> list[float]:
        import torch
        import torch.nn.functional as F

        n = len(sequences)
        if n == 0:
            return []
        bs = max(1, int(batch_size or self.batch_size))
        # Sort by length for minimal padding, then unsort.
        order = sorted(range(n), key=lambda i: len(sequences[i]))
        out = [0.0] * n

        with torch.no_grad():
            for chunk_start in range(0, n, bs):
                if self.abort_check is not None:
                    reason = self.abort_check()
                    if reason:
                        raise BenchmarkAbortedError(reason)
                idxs = order[chunk_start : chunk_start + bs]
                b_seqs = [sequences[i] for i in idxs]
                max_len = max(len(s) for s in b_seqs)
                input_ids = torch.zeros((len(b_seqs), max_len), dtype=torch.long, device=self._input_device)
                attn_mask = torch.zeros((len(b_seqs), max_len), dtype=torch.long, device=self._input_device)
                for row, s in enumerate(b_seqs):
                    L = len(s)
                    input_ids[row, :L] = torch.tensor(s, dtype=torch.long, device=self._input_device)
                    attn_mask[row, :L] = 1

                logits = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                for row, orig_idx in enumerate(idxs):
                    seq = sequences[orig_idx]
                    st = int(start_indices[orig_idx])
                    # Position pos is predicted by logits at pos-1.
                    shift_logits = logits[row, st - 1 : len(seq) - 1, :].float()
                    targets = input_ids[row, st : len(seq)].to(shift_logits.device)
                    log_probs = F.log_softmax(shift_logits, dim=-1)
                    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    out[orig_idx] = float(tok_lp.sum().item())
                del input_ids, attn_mask, logits
        return out
