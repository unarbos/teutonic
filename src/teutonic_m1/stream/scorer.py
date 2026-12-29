"""Detached 8-GPU continuous scoring engine for Teutonic Mechanism 1 Async Streaming.

Implements Section 7 of docs/ASYNC_STREAM_SPEC.md:
- Completely decoupled from the apply loop; never blocks training.
- 100% GPU utilization: any GPU immediately claims and scores newly applied updates
  (batch_idx=0) first; when no new updates are waiting, all GPUs continuously refine
  existing updates (batch_idx=1, 2, ...) prioritized by decayed pay-weight uncertainty
  (se_i * 2^(-age_i / half_life)).
- Sub-second preemption: refinement batches check for incoming ready updates between
  forward passes and immediately yield to score new updates first.
- Multi-GPU coordination via SQLite lease claims (stream_score_claims) with zero
  duplicate work and atomic aggregation into stream_scores + stream_score_batches.
- Bit-exact bidirectional model state stepping via host-RAM sparse patch cache
  (~25ms per step, zero extra GPU VRAM).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import fcntl
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from teutonic_m1.data.eval_pool import EvalPoolReader
from teutonic_m1.data.teutonic_dataset import EpochSampler
from teutonic_m1.model.config import get_config
from teutonic_m1.model.modeling import LoopedQwenForCausalLM
from teutonic_m1.storage.r2 import sha256_file
from teutonic_m1.stream.config import StreamConfig, resolve_eval_pool_dir
from teutonic_m1.stream.master import FP32MasterState, HashChainError
from teutonic_m1.stream.r2_stream import StreamR2Publisher
from teutonic_m1.stream.state_db import StreamStateDB

logger = logging.getLogger(__name__)


class PreemptedError(Exception):
    """Raised mid-refinement when an incoming unscored update preempts this GPU."""


def derive_stream_eval_seed(
    seq: int,
    update_sha256: str,
    later_block_hash: str,
    batch_idx: int = 0,
) -> int:
    """Derive deterministic unpredictable 64-bit eval seed per Section 7.2.

    batch_idx=0 preserves the exact legacy v1 seed formula so existing base scores
    remain bit-for-bit reproducible. batch_idx>=1 appends ':batch:{batch_idx}'.
    """
    if int(batch_idx) == 0:
        msg = f"teutonic-m1-stream-v1:{int(seq)}:{update_sha256.lower()}:{later_block_hash}"
    else:
        msg = (
            f"teutonic-m1-stream-v1:{int(seq)}:{update_sha256.lower()}"
            f":{later_block_hash}:batch:{int(batch_idx)}"
        )
    digest = hashlib.sha256(msg.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


@dataclasses.dataclass
class _CachedSeqPatch:
    seq: int
    prev_head_hash: str
    head_hash: str
    patch: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclasses.dataclass
class _CachedPairPatch:
    low_seq: int
    high_seq: int
    low_hash: str
    high_hash: str
    patch: dict[str, tuple[Optional[np.ndarray], np.ndarray, np.ndarray]]


class StreamLossEvaluator(Protocol):
    """Protocol for pluggable loss evaluation backends (default: Direct PyTorch)."""

    def sync_from_fp32(self, fp32_state: Mapping[str, torch.Tensor]) -> None: ...

    def evaluate_sequences(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        should_preempt: Optional[Callable[[], bool]] = None,
    ) -> tuple[float, list[float], int]: ...


class PyTorchLoopedQwenEvaluator:
    """Direct PyTorch bf16 evaluator for LoopedQwenForCausalLM (zero vLLM IPC overhead)."""

    def __init__(
        self,
        model_config: Any,
        *,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        batch_size: int = 1,
    ) -> None:
        self.model_config = model_config
        self.device = torch.device(device)
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        orig_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        try:
            with torch.device(self.device):
                self.model = LoopedQwenForCausalLM(model_config)
        finally:
            torch.set_default_dtype(orig_dtype)
        self.model.eval()
        self.model.requires_grad_(False)
        self._param_map = dict(self.model.named_parameters())

    def sync_from_fp32(self, fp32_state: Mapping[str, torch.Tensor]) -> None:
        """Copy fp32 master tensors into the bf16 eval model weights."""
        with torch.no_grad():
            for name, param in self._param_map.items():
                src = fp32_state[name]
                param.data.copy_(src.to(device=self.device, dtype=self.dtype))

    @torch.no_grad()
    def evaluate_sequences(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        should_preempt: Optional[Callable[[], bool]] = None,
    ) -> tuple[float, list[float], int]:
        """Compute token-weighted mean NLL (nats/token) and per-sequence NLLs."""
        per_seq: list[float] = []
        seq_sums: list[float] = []
        total_loss_sum = 0.0
        total_tokens = 0

        seqs = list(token_sequences)
        for start in range(0, len(seqs), self.batch_size):
            if should_preempt is not None and should_preempt():
                raise PreemptedError("Preempted before mini-batch")
            batch = seqs[start : start + self.batch_size]
            same_len = all(len(s) == len(batch[0]) for s in batch)
            if same_len and len(batch) > 1:
                input_ids = torch.tensor(batch, dtype=torch.long, device=self.device)
                out = self.model(input_ids=input_ids, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape(targets.shape)
                for i in range(nll.size(0)):
                    seq_n = int(nll.size(1))
                    seq_sum = float(nll[i].sum().item())
                    per_seq.append(seq_sum / max(1, seq_n))
                    seq_sums.append(seq_sum)
                    total_loss_sum += seq_sum
                    total_tokens += seq_n
            else:
                for seq in batch:
                    if should_preempt is not None and should_preempt():
                        raise PreemptedError("Preempted before sequence")
                    if len(seq) < 2:
                        per_seq.append(0.0)
                        seq_sums.append(0.0)
                        continue
                    input_ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=input_ids, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    targets = input_ids[:, 1:]
                    loss_sum = float(
                        F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            targets.reshape(-1),
                            reduction="sum",
                        ).item()
                    )
                    n_tok = int(targets.numel())
                    per_seq.append(loss_sum / max(1, n_tok))
                    seq_sums.append(loss_sum)
                    total_loss_sum += loss_sum
                    total_tokens += n_tok

        mean_loss = total_loss_sum / max(1, total_tokens)
        # Read-only record of the un-divided per-sequence loss sums, so a sharded
        # caller can rebuild the serial token-weighted mean in sequence order.
        self.last_seq_loss_sums = seq_sums
        return mean_loss, per_seq, total_tokens

    @torch.no_grad()
    def evaluate_sequences_with_tokens(
        self,
        token_sequences: Sequence[Sequence[int]],
        *,
        should_preempt: Optional[Callable[[], bool]] = None,
    ) -> tuple[float, list[float], int, np.ndarray]:
        """Compute token-weighted mean NLL, per-sequence NLLs, and concatenated float32 per-token NLLs."""
        per_seq: list[float] = []
        tok_chunks: list[np.ndarray] = []
        total_loss_sum = 0.0
        total_tokens = 0

        seqs = list(token_sequences)
        for start in range(0, len(seqs), self.batch_size):
            if should_preempt is not None and should_preempt():
                raise PreemptedError("Preempted before mini-batch")
            batch = seqs[start : start + self.batch_size]
            same_len = all(len(s) == len(batch[0]) for s in batch)
            if same_len and len(batch) > 1:
                input_ids = torch.tensor(batch, dtype=torch.long, device=self.device)
                out = self.model(input_ids=input_ids, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape(targets.shape)
                nll_np = nll.cpu().numpy().astype(np.float32, copy=False)
                for i in range(nll.size(0)):
                    seq_n = int(nll.size(1))
                    seq_sum = float(nll[i].sum().item())
                    per_seq.append(seq_sum / max(1, seq_n))
                    tok_chunks.append(nll_np[i])
                    total_loss_sum += seq_sum
                    total_tokens += seq_n
            else:
                for seq in batch:
                    if should_preempt is not None and should_preempt():
                        raise PreemptedError("Preempted before sequence")
                    if len(seq) < 2:
                        per_seq.append(0.0)
                        continue
                    input_ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=input_ids, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    targets = input_ids[:, 1:]
                    nll = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                        reduction="none",
                    )
                    nll_np = nll.cpu().numpy().astype(np.float32, copy=False)
                    loss_sum = float(nll.sum().item())
                    n_tok = int(targets.numel())
                    per_seq.append(loss_sum / max(1, n_tok))
                    tok_chunks.append(nll_np)
                    total_loss_sum += loss_sum
                    total_tokens += n_tok

        mean_loss = total_loss_sum / max(1, total_tokens)
        per_tok = (
            np.concatenate(tok_chunks, axis=0).astype(np.float32, copy=False)
            if tok_chunks
            else np.zeros((0,), dtype=np.float32)
        )
        return mean_loss, per_seq, total_tokens, per_tok


class StreamScorerWorker:
    """Detached GPU scorer worker with immediate preemption and continuous refinement."""

    def __init__(
        self,
        cfg: StreamConfig,
        db: StreamStateDB,
        *,
        gpu_id: int = 0,
        num_scorers: Optional[int] = None,
        evaluator: Optional[StreamLossEvaluator] = None,
        chain_client: Optional[Any] = None,
        r2_publisher: Optional[StreamR2Publisher] = None,
        sample_tokens_fn: Optional[Callable[[int, int, int, int], list[list[int]]]] = None,
        tokenizer: Any = None,
        offline: bool = False,
        offline_texts: Optional[list[str]] = None,
        device: str = "cpu",
        eval_dtype: torch.dtype = torch.bfloat16,
        eval_batch_size: int = 1,
        data_cache_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.gpu_id = int(gpu_id)
        self.num_scorers = int(num_scorers if num_scorers is not None else cfg.num_scorers)
        if not (0 <= self.gpu_id < self.num_scorers):
            raise ValueError(f"gpu_id ({self.gpu_id}) must be in 0..{self.num_scorers - 1}")

        self.chain_client = chain_client
        self.r2_publisher = r2_publisher
        self._sample_tokens_fn = sample_tokens_fn
        self.tokenizer = tokenizer
        self.offline = bool(offline)
        self.offline_texts = offline_texts
        resolved_pool = (
            Path(cfg.eval_pool_dir)
            if cfg.eval_pool_dir is not None
            else (None if self.offline else resolve_eval_pool_dir(None))
        )
        self._eval_pool: Optional[EvalPoolReader] = (
            EvalPoolReader(resolved_pool) if resolved_pool is not None else None
        )
        self.data_cache_dir = Path(data_cache_dir) if data_cache_dir else (cfg.work_dir / "data_cache")
        self._master_device = "cpu" if cfg.fp32_on_cpu else device

        self.model_config = get_config(cfg.model_scale)
        self.evaluator: StreamLossEvaluator = evaluator or PyTorchLoopedQwenEvaluator(
            self.model_config,
            device=device,
            dtype=eval_dtype,
            batch_size=eval_batch_size,
        )
        # Check if evaluator.evaluate_sequences accepts should_preempt
        try:
            sig = inspect.signature(self.evaluator.evaluate_sequences)
            self._eval_supports_preempt = "should_preempt" in sig.parameters
        except (TypeError, ValueError):
            self._eval_supports_preempt = False

        # Bounded host-RAM cache of exact sparse (old_f32, new_f32) patches for fast bidirectional stepping
        self._patch_cache: dict[int, _CachedSeqPatch] = {}
        self._max_patch_cache = max(0, int(cfg.scorer_patch_cache_size))
        self._max_patch_cache_bytes = max(0, int(cfg.scorer_patch_cache_max_bytes))
        self._patch_cache_bytes: dict[int, int] = {}
        self._patch_cache_total_bytes: int = 0
        # Collapsed dense patch for the active (king_seq, target_seq) pair so stepping
        # back and forth across many stacked dense fragment updates never thrashes cache.
        self._pair_patch: Optional[_CachedPairPatch] = None
        self._max_pair_patch_bytes: int = self._max_patch_cache_bytes

        # Cached chain head block to keep should_preempt() sub-millisecond
        self._cached_block: Optional[int] = None
        self._cached_block_ts: float = 0.0

        # 1-slot background token prefetcher so corpus fetching overlaps with GPU compute
        self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"scorer-prefetch-{self.gpu_id}"
        )
        self._prefetched: Optional[
            tuple[dict[str, Any], int, int, str, int, concurrent.futures.Future[list[list[int]]]]
        ] = None
        # Update currently being evaluated (for FIFO slot preemption checks)
        self._active_seq: Optional[int] = None

        # Background R2 publisher so network I/O never stalls GPU evaluation
        self._publish_pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"scorer-pub-{self.gpu_id}")
            if r2_publisher is not None
            else None
        )
        self._publish_future: Optional[concurrent.futures.Future[None]] = None

        # Clear any stale leases left behind by a previous crashed instance of this gpu_id
        self.db.release_all_claims_for_gpu(self.gpu_id)

        # Initialize scorer's fp32 master from genesis (or latest local checkpoint)
        self.master = self._init_master(device=self._master_device)
        self.last_scored_seq = 0
        self.db.update_scorer_heartbeat(
            self.gpu_id,
            current_seq=self.master.head_seq,
            last_scored_seq=self.last_scored_seq,
        )

    def _cancel_prefetch(self) -> None:
        if self._prefetched is not None:
            u, bidx, _, _, _, fut = self._prefetched
            self._prefetched = None
            fut.cancel()
            self.db.release_score_claim(int(u["seq"]), bidx, gpu_id=self.gpu_id)

    def _start_refinement_prefetch(self) -> None:
        if self._prefetched is not None:
            return
        ref = self.db.claim_slot_batch(
            self.gpu_id,
            self.num_scorers,
            lease_seconds=self.cfg.scorer_claim_lease_seconds,
            max_block_number=self._max_ready_block(),
        )
        if ref is None:
            return
        ref_update, batch_idx = ref
        seq = int(ref_update["seq"])
        if self._active_seq is not None and seq != self._active_seq:
            # Slot changed; leave the new update to the main loop.
            self.db.release_score_claim(seq, batch_idx, gpu_id=self.gpu_id)
            return
        seed_info = self._get_seed_block_hash(ref_update, batch_idx=batch_idx)
        if seed_info is None:
            self.db.release_score_claim(seq, batch_idx, gpu_id=self.gpu_id)
            return
        seed_block, seed_block_hash = seed_info
        seed = derive_stream_eval_seed(
            seq, str(ref_update["update_sha256"]), seed_block_hash, batch_idx=batch_idx
        )
        fut = self._prefetch_pool.submit(self._sample_tokens, seq, seed, batch_idx)
        self._prefetched = (ref_update, batch_idx, seed_block, seed_block_hash, seed, fut)

    def close(self) -> None:
        self._cancel_prefetch()
        self.db.release_all_claims_for_gpu(self.gpu_id)
        self._prefetch_pool.shutdown(wait=False)
        if self._publish_pool is not None:
            self._publish_pool.shutdown(wait=True)
            self._publish_pool = None

    def _init_master(self, *, device: str = "cpu", max_seq: Optional[int] = None) -> FP32MasterState:
        genesis = self.db.get_genesis()
        if genesis is None:
            raise RuntimeError("No genesis found in state DB; run stream-init-genesis first.")
        if max_seq is None:
            nxt = self.db.next_unscored_for_gpu(self.gpu_id, self.num_scorers)
            max_ckpt_seq = (int(nxt["seq"]) - 1) if nxt is not None else self.db.get_head_seq()
        else:
            max_ckpt_seq = int(max_seq)
        last_ckpt_seq = self.db.get_meta_int("last_checkpoint_seq", 0)
        if last_ckpt_seq > 0 and last_ckpt_seq <= max_ckpt_seq:
            cand_dir = self.db.get_meta("last_checkpoint_local_dir") or str(
                self.cfg.checkpoints_dir / f"seq_{last_ckpt_seq:08d}"
            )
            u = self.db.get_update(last_ckpt_seq)
            if u is not None and Path(cand_dir).is_dir():
                return FP32MasterState.from_checkpoint(
                    cand_dir,
                    self.model_config,
                    head_seq=last_ckpt_seq,
                    head_hash=str(u["head_hash"]),
                    chunk_size=self.cfg.chunk_size,
                    k=self.cfg.k,
                    max_update_bytes=self.cfg.max_update_bytes,
                    max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
                    max_total_entries=self.cfg.max_total_entries,
                    device=device,
                )
        last_reset_seq = self.db.get_last_reset_seq() or 0
        if last_reset_seq > 0 and last_reset_seq <= max_ckpt_seq:
            u_reset = self.db.get_update(last_reset_seq)
            cand_reset = (
                Path(str(u_reset["local_path"]))
                if (u_reset is not None and u_reset.get("local_path") and Path(str(u_reset["local_path"])).is_dir())
                else (self.cfg.checkpoints_dir / f"seq_{last_reset_seq:08d}")
            )
            if not cand_reset.is_dir():
                g_dir = self.db.get_meta("genesis_local_dir")
                if g_dir and Path(g_dir).is_dir():
                    cand_reset = Path(g_dir)
            if u_reset is not None and cand_reset.is_dir():
                return FP32MasterState.from_checkpoint(
                    cand_reset,
                    self.model_config,
                    head_seq=last_reset_seq,
                    head_hash=str(u_reset["head_hash"]),
                    chunk_size=self.cfg.chunk_size,
                    k=self.cfg.k,
                    max_update_bytes=self.cfg.max_update_bytes,
                    max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
                    max_total_entries=self.cfg.max_total_entries,
                    device=device,
                )
        ckpt_dir = self.db.get_meta("genesis_local_dir") or str(
            self.cfg.checkpoints_dir / "seq_00000000"
        )
        return FP32MasterState.from_checkpoint(
            ckpt_dir,
            self.model_config,
            head_seq=0,
            head_hash=str(genesis["head_hash"]),
            chunk_size=self.cfg.chunk_size,
            k=self.cfg.k,
            max_update_bytes=self.cfg.max_update_bytes,
            max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
            max_total_entries=self.cfg.max_total_entries,
            device=device,
        )

    def _resolve_teu_path(self, update: Mapping[str, Any]) -> Path:
        lp = update.get("local_path")
        if lp and Path(lp).is_file():
            return Path(lp)
        fname = f"{int(update['seq']):08d}_{str(update['update_sha256'])[:16]}.teu"
        return self.cfg.updates_dir / fname

    def _get_current_block_cached(self, *, ttl_seconds: float = 2.0) -> Optional[int]:
        if self.chain_client is None:
            return None
        now = time.monotonic()
        if self._cached_block is not None and (now - self._cached_block_ts) < ttl_seconds:
            return self._cached_block
        try:
            blk = int(self.chain_client.current_block())
            self._cached_block = blk
            self._cached_block_ts = now
            return blk
        except Exception as exc:  # noqa: BLE001
            logger.warning("[scorer gpu=%d] current_block() failed: %s", self.gpu_id, exc)
            return self._cached_block

    def _max_ready_block(self) -> Optional[int]:
        cur = self._get_current_block_cached()
        if cur is None:
            return None
        return cur - int(self.cfg.seed_delay_blocks)

    def _should_preempt(self) -> bool:
        """Preempt the running batch when this GPU's FIFO slot no longer holds the update being scored."""
        if self._active_seq is None:
            return False
        self.db.sync_scorer_slots(self.num_scorers, max_block_number=self._max_ready_block())
        return self.db.get_scorer_slot(self.gpu_id) != self._active_seq

    def _get_seed_block_hash(
        self, update: Mapping[str, Any], *, batch_idx: int = 0
    ) -> Optional[tuple[int, str]]:
        # For refinement batches, reuse the persisted seed_block/hash from batch 0 (zero chain RPC)
        if int(batch_idx) > 0:
            existing = self.db.get_score(int(update["seq"]))
            if existing is not None:
                return int(existing["seed_block"]), str(existing["seed_block_hash"])

        seed_block = int(update["block_number"]) + int(self.cfg.seed_delay_blocks)
        if self.chain_client is None:
            synth = hashlib.sha256(
                f"offline-block:{seed_block}:{update['update_sha256']}".encode("utf-8")
            ).hexdigest()
            return seed_block, f"0x{synth}"
        cur_block = self._get_current_block_cached(ttl_seconds=1.0)
        if cur_block is None or cur_block < seed_block:
            return None
        bh = str(self.chain_client.get_block_hash(seed_block))
        return seed_block, bh

    def _sample_tokens(self, seq: int, seed: int, batch_idx: int = 0) -> list[list[int]]:
        n_seqs = int(self.cfg.eval_seqs)
        seq_len = int(self.cfg.eval_seq_len)
        if self._sample_tokens_fn is not None:
            return self._sample_tokens_fn(seq, seed, n_seqs, seq_len)

        if self._eval_pool is not None:
            rows, _ = self._eval_pool.sample_batch(
                seed=seed,
                epoch=seq,
                batch_idx=int(batch_idx),
                n_seqs=n_seqs,
                seq_len=seq_len,
            )
            return rows

        sampler = EpochSampler(
            cache_dir=self.data_cache_dir,
            seed=seed,
            tokenizer=self.tokenizer,
            offline=self.offline,
            offline_texts=self.offline_texts,
            cache_epochs=False,
        )
        rows, _ = sampler.sample_eval_round(
            epoch=seq,
            round_index=int(batch_idx),
            eval_tokens=n_seqs * seq_len,
            seq_len=seq_len,
        )
        if self.tokenizer is None and not self.offline:
            try:
                self.tokenizer = sampler._get_tokenizer()
            except Exception:  # noqa: BLE001
                pass
        return rows

    def _store_patch(self, cached: _CachedSeqPatch) -> None:
        if self._max_patch_cache <= 0 or self._max_patch_cache_bytes <= 0:
            return
        nbytes = sum(
            (arr[0].nbytes if arr[0] is not None else 0) + arr[1].nbytes + arr[2].nbytes
            for arr in cached.patch.values()
        )
        if nbytes > self._max_patch_cache_bytes:
            return
        prev_bytes = self._patch_cache_bytes.pop(cached.seq, 0)
        self._patch_cache_total_bytes -= prev_bytes
        self._patch_cache[cached.seq] = cached
        self._patch_cache_bytes[cached.seq] = nbytes
        self._patch_cache_total_bytes += nbytes
        # Evict lowest seqs to keep a contiguous window bounded by count and total bytes
        while self._patch_cache and (
            len(self._patch_cache) > self._max_patch_cache
            or self._patch_cache_total_bytes > self._max_patch_cache_bytes
        ):
            oldest_seq = min(self._patch_cache.keys())
            del self._patch_cache[oldest_seq]
            self._patch_cache_total_bytes -= self._patch_cache_bytes.pop(oldest_seq, 0)

    def _apply_single_update_with_cache(
        self,
        entry: Mapping[str, Any],
        *,
        store_in_cache: bool = True,
        want_patch: bool = False,
    ) -> Optional[dict[str, tuple[Optional[np.ndarray], np.ndarray, np.ndarray]]]:
        seq = int(entry["seq"])
        if seq != self.master.head_seq + 1:
            raise HashChainError(
                f"Non-contiguous step: expected {self.master.head_seq + 1}, got {seq}"
            )
        prev_expected = str(entry["prev_head_hash"])
        if self.master.head_hash != prev_expected:
            raise HashChainError(
                f"prev_head_hash mismatch at seq={seq}: master={self.master.head_hash} != log={prev_expected}"
            )
        snap = bool(entry.get("checkpoint_snap", False))
        expected_hash = str(entry["head_hash"])

        cached = self._patch_cache.get(seq)
        if (
            not snap
            and cached is not None
            and cached.prev_head_hash == self.master.head_hash
            and cached.head_hash == expected_hash
        ):
            self.master.step_with_cached_patch(
                cached.patch,
                direction="forward",
                new_head_seq=seq,
                new_head_hash=expected_hash,
            )
            return cached.patch if want_patch else None

        teu_path = self._resolve_teu_path(entry)
        update_sha = str(entry["update_sha256"]).lower()
        actual_sha = sha256_file(teu_path)
        if actual_sha != update_sha:
            raise HashChainError(
                f"SHA-256 mismatch for seq={seq} ({teu_path}): {actual_sha} != {update_sha}"
            )
        scales_hex = entry.get("tensor_scales_hex") or {}
        need_patch = (not snap) and (want_patch or (store_in_cache and self._max_patch_cache > 0))
        patch_out: Optional[dict[str, tuple[Any, np.ndarray, np.ndarray]]] = {} if need_patch else None
        t_apply = time.monotonic()
        _, new_hash = self.master.apply_update(
            teu_path,
            update_sha,
            recorded_tensor_scales_hex=scales_hex,
            checkpoint_snap=snap,
            patch_out=patch_out,
        )
        logger.warning(
            "[scorer gpu=%d] replayed seq=%d in %.1fs",
            self.gpu_id,
            seq,
            time.monotonic() - t_apply,
        )
        if new_hash != expected_hash:
            raise HashChainError(
                f"head_hash mismatch at seq={seq}: computed={new_hash} != log={expected_hash}"
            )
        if patch_out is not None and store_in_cache:
            self._store_patch(
                _CachedSeqPatch(
                    seq=seq,
                    prev_head_hash=prev_expected,
                    head_hash=new_hash,
                    patch=patch_out,
                )
            )
        return patch_out if want_patch else None

    def _preseek_idle_master(self) -> None:
        try:
            king = int(self.db.get_current_king_seq())
            if self.master is not None and self.master.head_seq < king:
                self._seek_master_to(king, build_patch=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[scorer gpu=%d] idle pre-seek failed: %s", self.gpu_id, exc)

    def _seek_master_to(self, target_seq: int, *, build_patch: bool = True) -> None:
        """Move self.master bit-for-bit to head_{target_seq} (forward or backward)."""
        target_seq = int(target_seq)
        last_reset_seq = self.db.get_last_reset_seq() or 0
        if last_reset_seq > 0 and target_seq < last_reset_seq:
            raise HashChainError(
                f"Refusing to seek master back across reset seq={last_reset_seq} to target_seq={target_seq}"
            )
        if self.master is None:
            # Previous checkpoint reload failed after the old master was released; retry it.
            self.master = self._init_master(device=self._master_device, max_seq=target_seq)
        if self.master.head_seq == target_seq:
            return

        # Fast path: single-shot collapsed dense pair patch for (king_seq <-> target_seq)
        pair = self._pair_patch
        if pair is not None:
            if (
                self.master.head_seq == pair.low_seq
                and target_seq == pair.high_seq
                and self.master.head_hash == pair.low_hash
            ):
                self.master.step_with_cached_patch(
                    pair.patch,
                    direction="forward",
                    new_head_seq=pair.high_seq,
                    new_head_hash=pair.high_hash,
                )
                return
            if (
                self.master.head_seq == pair.high_seq
                and target_seq == pair.low_seq
                and self.master.head_hash == pair.high_hash
            ):
                self.master.step_with_cached_patch(
                    pair.patch,
                    direction="backward",
                    new_head_seq=pair.low_seq,
                    new_head_hash=pair.low_hash,
                )
                return

        if target_seq > self.master.head_seq:
            if last_reset_seq > 0 and self.master.head_seq < last_reset_seq <= target_seq:
                self._patch_cache.clear()
                self._patch_cache_bytes.clear()
                self._patch_cache_total_bytes = 0
                self._pair_patch = None
                self.master = None  # type: ignore[assignment]
                gc.collect()
                if str(self._master_device).startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.master = self._init_master(device=self._master_device, max_seq=target_seq)
                if self.master.head_seq == target_seq:
                    return
            # Jump ahead to the latest completed local checkpoint when it lies between the
            # master and the target, instead of replaying every update since the reset.
            ckpt_seq = self.db.get_meta_int("last_checkpoint_seq", 0)
            if self.master.head_seq < ckpt_seq <= target_seq:
                ckpt_dir = self.db.get_meta("last_checkpoint_local_dir") or str(
                    self.cfg.checkpoints_dir / f"seq_{ckpt_seq:08d}"
                )
                if self.db.get_update(ckpt_seq) is not None and Path(ckpt_dir).is_dir():
                    logger.info(
                        "[scorer gpu=%d] Loading checkpoint seq=%d to reach seq=%d (from %d)",
                        self.gpu_id,
                        ckpt_seq,
                        target_seq,
                        self.master.head_seq,
                    )
                    self._reload_master_from_checkpoint(target_seq)
                    if self.master.head_seq == target_seq:
                        return
            inter = self.db.list_updates(after_seq=self.master.head_seq, up_to_seq=target_seq)
            start_seq = self.master.head_seq
            start_hash = self.master.head_hash
            if not build_patch:
                for u in inter:
                    self._apply_single_update_with_cache(u, store_in_cache=False, want_patch=False)
            elif len(inter) >= 2 and self._max_patch_cache > 0:
                self._pair_patch = None
                self._patch_cache.clear()
                self._patch_cache_bytes.clear()
                self._patch_cache_total_bytes = 0
                collapsed: dict[str, tuple[Optional[np.ndarray], np.ndarray, np.ndarray]] = {}
                collapsed_bytes = 0
                can_collapse = True
                for u in inter:
                    if bool(u.get("checkpoint_snap", False)):
                        can_collapse = False
                        collapsed.clear()
                        collapsed_bytes = 0
                    step_patch = self._apply_single_update_with_cache(
                        u,
                        store_in_cache=False,
                        want_patch=can_collapse,
                    )
                    if can_collapse:
                        if step_patch is None:
                            can_collapse = False
                            collapsed.clear()
                            collapsed_bytes = 0
                        else:
                            for pname, (ppos, pold, pnew) in step_patch.items():
                                if ppos is not None:
                                    can_collapse = False
                                    collapsed.clear()
                                    collapsed_bytes = 0
                                    break
                                if pname in collapsed:
                                    collapsed[pname] = (None, collapsed[pname][1], pnew)
                                else:
                                    collapsed[pname] = (None, pold, pnew)
                                    collapsed_bytes += pold.nbytes + pnew.nbytes
                            if collapsed_bytes > self._max_pair_patch_bytes:
                                can_collapse = False
                                collapsed.clear()
                                collapsed_bytes = 0
                if can_collapse and collapsed:
                    self._pair_patch = _CachedPairPatch(
                        low_seq=start_seq,
                        high_seq=self.master.head_seq,
                        low_hash=start_hash,
                        high_hash=self.master.head_hash,
                        patch=collapsed,
                    )
            else:
                for u in inter:
                    self._apply_single_update_with_cache(u)
            if self.master.head_seq != target_seq:
                raise HashChainError(
                    f"Failed to advance master to seq={target_seq} (reached {self.master.head_seq})"
                )
            return

        # Moving backward: use exact cached sparse undo patches if contiguous range is cached
        needed = range(target_seq + 1, self.master.head_seq + 1)
        if all(s in self._patch_cache for s in needed):
            for s in range(self.master.head_seq, target_seq, -1):
                cached = self._patch_cache[s]
                if cached.head_hash != self.master.head_hash:
                    raise HashChainError(
                        f"Backward patch head_hash mismatch at seq={s}: "
                        f"master={self.master.head_hash} != cached={cached.head_hash}"
                    )
                self.master.step_with_cached_patch(
                    cached.patch,
                    direction="backward",
                    new_head_seq=s - 1,
                    new_head_hash=cached.prev_head_hash,
                )
            return

        # Fallback: reload from nearest local checkpoint <= target_seq (or genesis) and replay forward
        logger.info(
            "[scorer gpu=%d] Reloading master from checkpoint to reach seq=%d (from %d)",
            self.gpu_id,
            target_seq,
            self.master.head_seq,
        )
        self._reload_master_from_checkpoint(target_seq)
        if self.master.head_seq < target_seq:
            self._seek_master_to(target_seq, build_patch=build_patch)

    def _reload_master_from_checkpoint(self, target_seq: int) -> None:
        # Drop the live master and reload the nearest local checkpoint <= target_seq.
        self._patch_cache.clear()
        self._patch_cache_bytes.clear()
        self._patch_cache_total_bytes = 0
        self._pair_patch = None
        # Drop the live fp32 master BEFORE loading the checkpoint. Evaluating the RHS first
        # would keep the old ~140 GB fp32 master alive while the new one is materialized,
        # which OOMs a B300 that also holds the bf16 eval copy (seen after the first
        # hourly checkpoint, seq 24).
        self.master = None  # type: ignore[assignment]
        gc.collect()
        if str(self._master_device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.master = self._init_master(device=self._master_device, max_seq=target_seq)

    def _publish_logs(self, batch_rec: dict[str, Any]) -> None:
        """Persist scores.jsonl (aggregated) and score_batches.jsonl (append-only) and push to R2."""
        all_scores = self.db.list_all_scores()
        lock_path = self.cfg.scores_log_path.with_suffix(".lock")
        with open(lock_path, "a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                tmp_scores = self.cfg.scores_log_path.with_suffix(".jsonl.tmp")
                with open(tmp_scores, "w", encoding="utf-8") as sf:
                    for rec in all_scores:
                        sf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                os.replace(tmp_scores, self.cfg.scores_log_path)

                with open(self.cfg.score_batches_log_path, "a", encoding="utf-8") as bf:
                    bf.write(json.dumps(batch_rec, separators=(",", ":")) + "\n")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        if self.r2_publisher is not None and self._publish_pool is not None:
            if self._publish_future is None or self._publish_future.done():
                self._publish_future = self._publish_pool.submit(self._upload_logs_r2)

    def _upload_logs_r2(self) -> None:
        if self.r2_publisher is None:
            return
        lock_path = self.cfg.scores_log_path.with_suffix(".lock")
        with open(lock_path, "a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                try:
                    self.r2_publisher.publish_scores_log(self.cfg.scores_log_path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to publish stream/scores.jsonl: %s", exc)
                if self.cfg.score_batches_log_path.is_file():
                    try:
                        self.r2_publisher.publish_score_batches_log(self.cfg.score_batches_log_path)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to publish stream/score_batches.jsonl: %s", exc)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _eval_with_optional_preempt(
        self,
        token_seqs: list[list[int]],
        preempt_cb: Optional[Callable[[], bool]],
    ) -> tuple[float, list[float], int]:
        if preempt_cb is not None and self._eval_supports_preempt:
            return self.evaluator.evaluate_sequences(token_seqs, should_preempt=preempt_cb)
        return self.evaluator.evaluate_sequences(token_seqs)

    def _score_claimed(
        self,
        update: Mapping[str, Any],
        *,
        batch_idx: int,
        preemptible: bool,
        token_seqs_override: Optional[list[list[int]]] = None,
        seed_info_override: Optional[tuple[int, str]] = None,
        prefetch_next: bool = False,
    ) -> Optional[dict[str, Any]]:
        target_seq = int(update["seq"])
        king_seq: Optional[int] = None
        if int(batch_idx) > 0:
            existing = self.db.get_score(target_seq)
            if existing is not None and existing.get("king_seq") is not None:
                king_seq = int(existing["king_seq"])
        if king_seq is None:
            king_seq = self.db.resolve_king_for_seq(target_seq)
        if king_seq is None:
            self.db.release_score_claim(target_seq, batch_idx, gpu_id=self.gpu_id)
            return None

        seed_info = seed_info_override or self._get_seed_block_hash(update, batch_idx=batch_idx)
        if seed_info is None:
            self.db.release_score_claim(target_seq, batch_idx, gpu_id=self.gpu_id)
            return None
        seed_block, seed_block_hash = seed_info

        preempt_cb: Optional[Callable[[], bool]] = self._should_preempt if preemptible else None
        t0 = time.monotonic()

        # 1. Position master at king K_i (usually target_seq - 1; backward sparse patches otherwise)
        self._seek_master_to(king_seq, build_patch=False)
        if preempt_cb is not None and preempt_cb():
            raise PreemptedError("Preempted before sampling")

        # 2. Sample deterministic unpredictable public-corpus tokens for (seq, batch_idx)
        seed = derive_stream_eval_seed(
            target_seq, str(update["update_sha256"]), seed_block_hash, batch_idx=batch_idx
        )
        token_seqs = (
            token_seqs_override
            if token_seqs_override is not None
            else self._sample_tokens(target_seq, seed, batch_idx=batch_idx)
        )
        if preempt_cb is not None and preempt_cb():
            raise PreemptedError("Preempted before loss_before eval")

        # Overlap next refinement batch token fetch with this batch's GPU forward passes
        if prefetch_next:
            try:
                self._start_refinement_prefetch()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[scorer gpu=%d] prefetch start failed: %s", self.gpu_id, exc)

        # 3. Evaluate king K_i
        self.evaluator.sync_from_fp32(self.master.state)
        loss_before, per_seq_before, total_tokens = self._eval_with_optional_preempt(
            token_seqs, preempt_cb
        )

        # 4. Step master forward from king K_i to head_seq (using cached patches or .teu replay).
        # During a first-score backlog (more unscored heads than GPUs), skip building an undo
        # patch on batch 0 since this slot will immediately roll to the next unscored head.
        want_pair_patch = True
        if int(batch_idx) == 0:
            last_reset = self.db.get_last_reset_seq() or 0
            with self.db._lock:
                unscored_cnt = int(
                    self.db._conn.execute(
                        "SELECT COUNT(*) FROM stream_updates u LEFT JOIN stream_scores s ON s.seq = u.seq "
                        "WHERE COALESCE(u.entry_type, 'update') = 'update' AND u.seq > ? AND s.seq IS NULL",
                        (int(last_reset),),
                    ).fetchone()[0]
                )
            if unscored_cnt > self.num_scorers or (target_seq - king_seq) > 2:
                want_pair_patch = False
        self._seek_master_to(target_seq, build_patch=want_pair_patch)
        if preempt_cb is not None and preempt_cb():
            raise PreemptedError("Preempted before loss_after eval")

        # 5. Evaluate head_seq on the EXACT SAME token sequences
        self.evaluator.sync_from_fp32(self.master.state)
        loss_after, per_seq_after, _ = self._eval_with_optional_preempt(
            token_seqs, preempt_cb
        )

        eval_seconds = time.monotonic() - t0
        delta_loss = float(loss_before - loss_after)
        diffs = [float(b - a) for b, a in zip(per_seq_before, per_seq_after)]
        if len(diffs) > 1:
            se = float(np.std(np.asarray(diffs, dtype=np.float64), ddof=1) / math.sqrt(len(diffs)))
        else:
            se = 0.0
        crowned = bool(delta_loss > 0.0)

        batch_rec, agg_rec = self.db.record_score_batch(
            seq=target_seq,
            batch_idx=batch_idx,
            uid=int(update["uid"]),
            hotkey=str(update["hotkey"]),
            gpu_id=self.gpu_id,
            seed=seed,
            seed_block=seed_block,
            seed_block_hash=seed_block_hash,
            n_seqs=len(token_seqs),
            total_tokens=total_tokens,
            loss_before=loss_before,
            loss_after=loss_after,
            delta_loss=delta_loss,
            se=se,
            per_seq_before=per_seq_before,
            per_seq_after=per_seq_after,
            eval_seconds=eval_seconds,
            king_seq=king_seq,
            crowned=crowned,
        )

        self.last_scored_seq = max(self.last_scored_seq, target_seq)
        self.db.update_scorer_heartbeat(
            self.gpu_id,
            current_seq=max(self.master.head_seq, self.last_scored_seq),
            last_scored_seq=self.last_scored_seq,
        )

        self._publish_logs(batch_rec)

        logger.info(
            "[scorer gpu=%d] seq=%d vs king=%d batch=%d uid=%d crowned=%s "
            "batch_delta=%+.6f agg_delta=%+.6f agg_se=%.6f credit=%.6f "
            "(n_seqs=%d batches=%d) in %.1fs",
            self.gpu_id,
            target_seq,
            king_seq,
            batch_idx,
            int(update["uid"]),
            agg_rec["crowned"],
            delta_loss,
            float(agg_rec["delta_loss"]),
            float(agg_rec["se"]),
            float(agg_rec["credit"]),
            int(agg_rec["n_seqs"]),
            int(agg_rec["eval_batches"]),
            eval_seconds,
        )
        return agg_rec

    def score_next_once(
        self, *, allow_refinement: bool = True, prefetch_next: bool = False
    ) -> Optional[dict[str, Any]]:
        """Evaluate the next deterministic batch of the update in this GPU's FIFO slot.

        Each GPU owns one slot. The slots hold the most recent applied updates; a newly
        applied update takes a free slot or evicts the oldest slotted update, and the GPU
        whose slot changed abandons its in-flight batch and switches to the new update.
        """
        while True:
            token_seqs_override: Optional[list[list[int]]] = None
            seed_info_override: Optional[tuple[int, str]] = None
            if self._prefetched is not None:
                ref_update, batch_idx, s_blk, s_hash, _seed, fut = self._prefetched
                self._prefetched = None
                self.db.sync_scorer_slots(self.num_scorers, max_block_number=self._max_ready_block())
                if self.db.get_scorer_slot(self.gpu_id) != int(ref_update["seq"]):
                    fut.cancel()
                    self.db.release_score_claim(int(ref_update["seq"]), batch_idx, gpu_id=self.gpu_id)
                    continue
                try:
                    token_seqs_override = fut.result()
                    seed_info_override = (s_blk, s_hash)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[scorer gpu=%d] prefetched token fetch failed: %s", self.gpu_id, exc)
                    self.db.release_score_claim(int(ref_update["seq"]), batch_idx, gpu_id=self.gpu_id)
                    continue
            else:
                claimed = self.db.claim_slot_batch(
                    self.gpu_id,
                    self.num_scorers,
                    lease_seconds=self.cfg.scorer_claim_lease_seconds,
                    max_block_number=self._max_ready_block(),
                )
                if claimed is None:
                    self._preseek_idle_master()
                    self.db.update_scorer_heartbeat(
                        self.gpu_id,
                        current_seq=max(self.master.head_seq, self.last_scored_seq),
                        last_scored_seq=self.last_scored_seq,
                    )
                    return None
                ref_update, batch_idx = claimed

            self._active_seq = int(ref_update["seq"])
            t_start = time.monotonic()
            try:
                return self._score_claimed(
                    ref_update,
                    batch_idx=batch_idx,
                    preemptible=True,
                    token_seqs_override=token_seqs_override,
                    seed_info_override=seed_info_override,
                    prefetch_next=prefetch_next,
                )
            except PreemptedError:
                self._cancel_prefetch()
                self.db.release_score_claim(int(ref_update["seq"]), batch_idx, gpu_id=self.gpu_id)
                logger.info(
                    "[scorer gpu=%d] slot changed; dropped seq=%d batch=%d after %.2fs",
                    self.gpu_id,
                    int(ref_update["seq"]),
                    batch_idx,
                    time.monotonic() - t_start,
                )
                continue
            except Exception:
                self._cancel_prefetch()
                self.db.release_score_claim(int(ref_update["seq"]), batch_idx, gpu_id=self.gpu_id)
                raise
            finally:
                self._active_seq = None

    def run_forever(
        self,
        *,
        poll_interval_seconds: float = 2.0,
        stop_event: Optional[Any] = None,
    ) -> None:
        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    res = self.score_next_once(allow_refinement=True, prefetch_next=True)
                    if res is None:
                        time.sleep(poll_interval_seconds)
                except KeyboardInterrupt:
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.exception("[scorer gpu=%d] Error in scoring loop: %s", self.gpu_id, exc)
                    time.sleep(max(2.0, poll_interval_seconds))
        finally:
            self.close()


