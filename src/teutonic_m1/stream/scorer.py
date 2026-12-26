"""Detached 8-GPU scoring engine for Teutonic Mechanism 1 Async Streaming.

Implements Section 7 of docs/ASYNC_STREAM_SPEC.md:
- Completely decoupled from the apply loop; never blocks training.
- Worker gpu_id scores updates where (seq - 1) % num_scorers == gpu_id.
- Derives an unpredictable seed from (seq, update_sha256, later_block_hash).
- Evaluates paired loss_before (head_{seq-1}) vs loss_after (head_seq) on the
  EXACT SAME public-corpus token sequences using direct PyTorch LoopedQwenForCausalLM.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from teutonic_m1.data.teutonic_dataset import EpochSampler
from teutonic_m1.model.config import get_config
from teutonic_m1.model.modeling import LoopedQwenForCausalLM
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.master import FP32MasterState
from teutonic_m1.stream.r2_stream import StreamR2Publisher
from teutonic_m1.stream.state_db import StreamStateDB

logger = logging.getLogger(__name__)


def derive_stream_eval_seed(
    seq: int,
    update_sha256: str,
    later_block_hash: str,
) -> int:
    """Derive deterministic unpredictable 64-bit eval seed per Section 7.2."""
    msg = f"teutonic-m1-stream-v1:{int(seq)}:{update_sha256.lower()}:{later_block_hash}"
    digest = hashlib.sha256(msg.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


class StreamLossEvaluator(Protocol):
    """Protocol for pluggable loss evaluation backends (default: Direct PyTorch)."""

    def sync_from_fp32(self, fp32_state: Mapping[str, torch.Tensor]) -> None: ...

    def evaluate_sequences(
        self, token_sequences: Sequence[Sequence[int]]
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
        self._param_map = dict(self.model.named_parameters())

    def sync_from_fp32(self, fp32_state: Mapping[str, torch.Tensor]) -> None:
        """Copy fp32 master tensors into the bf16 eval model weights."""
        with torch.no_grad():
            for name, param in self._param_map.items():
                src = fp32_state[name]
                param.data.copy_(src.to(device=self.device, dtype=self.dtype))

    @torch.no_grad()
    def evaluate_sequences(
        self, token_sequences: Sequence[Sequence[int]]
    ) -> tuple[float, list[float], int]:
        """Compute token-weighted mean NLL (nats/token) and per-sequence NLLs."""
        per_seq: list[float] = []
        total_loss_sum = 0.0
        total_tokens = 0

        seqs = list(token_sequences)
        for start in range(0, len(seqs), self.batch_size):
            batch = seqs[start : start + self.batch_size]
            # Process individually if lengths differ, otherwise batched
            same_len = all(len(s) == len(batch[0]) for s in batch)
            if same_len and len(batch) > 1:
                input_ids = torch.tensor(batch, dtype=torch.long, device=self.device)
                out = self.model(input_ids=input_ids, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                # Per-token NLL: [B, T-1]
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape(targets.shape)
                for i in range(nll.size(0)):
                    seq_n = int(nll.size(1))
                    seq_sum = float(nll[i].sum().item())
                    per_seq.append(seq_sum / max(1, seq_n))
                    total_loss_sum += seq_sum
                    total_tokens += seq_n
            else:
                for seq in batch:
                    if len(seq) < 2:
                        per_seq.append(0.0)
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
                    total_loss_sum += loss_sum
                    total_tokens += n_tok

        mean_loss = total_loss_sum / max(1, total_tokens)
        return mean_loss, per_seq, total_tokens


class StreamScorerWorker:
    """Detached scorer worker for GPU partition `gpu_id` of `num_scorers`."""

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
        self.data_cache_dir = Path(data_cache_dir) if data_cache_dir else (cfg.work_dir / "data_cache")

        self.model_config = get_config(cfg.model_scale)
        self.evaluator: StreamLossEvaluator = evaluator or PyTorchLoopedQwenEvaluator(
            self.model_config,
            device=device,
            dtype=eval_dtype,
            batch_size=eval_batch_size,
        )

        # Initialize scorer's fp32 master from genesis (or latest checkpoint <= first unscored seq)
        self.master = self._init_master(device="cpu" if cfg.fp32_on_cpu else device)
        self.last_scored_seq = 0
        self.db.update_scorer_heartbeat(
            self.gpu_id,
            current_seq=self.master.head_seq,
            last_scored_seq=self.last_scored_seq,
        )

    def _init_master(self, *, device: str = "cpu") -> FP32MasterState:
        genesis = self.db.get_genesis()
        if genesis is None:
            raise RuntimeError("No genesis found in state DB; run stream-init-genesis first.")
        # Start from the latest local checkpoint <= (next_unscored_seq - 1) if available
        nxt = self.db.next_unscored_update_for_gpu(self.gpu_id, self.num_scorers)
        max_ckpt_seq = (int(nxt["seq"]) - 1) if nxt is not None else self.db.get_head_seq()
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
            device=device,
        )

    def _resolve_teu_path(self, update: Mapping[str, Any]) -> Path:
        lp = update.get("local_path")
        if lp and Path(lp).is_file():
            return Path(lp)
        fname = f"{int(update['seq']):08d}_{str(update['update_sha256'])[:16]}.teu"
        return self.cfg.updates_dir / fname

    def _get_seed_block_hash(self, update: Mapping[str, Any]) -> Optional[tuple[int, str]]:
        seed_block = int(update["block_number"]) + int(self.cfg.seed_delay_blocks)
        if self.chain_client is None:
            # Offline/test fallback: deterministic synthetic hash from (seed_block, update_sha256)
            synth = hashlib.sha256(
                f"offline-block:{seed_block}:{update['update_sha256']}".encode("utf-8")
            ).hexdigest()
            return seed_block, f"0x{synth}"
        cur_block = int(self.chain_client.current_block())
        if cur_block < seed_block:
            return None
        bh = str(self.chain_client.get_block_hash(seed_block))
        return seed_block, bh

    def _sample_tokens(self, seq: int, seed: int) -> list[list[int]]:
        n_seqs = int(self.cfg.eval_seqs)
        seq_len = int(self.cfg.eval_seq_len)
        if self._sample_tokens_fn is not None:
            return self._sample_tokens_fn(seq, seed, n_seqs, seq_len)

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
            round_index=0,
            eval_tokens=n_seqs * seq_len,
            seq_len=seq_len,
        )
        return rows

    def score_next_once(self) -> Optional[dict[str, Any]]:
        """Attempt to score the next unscored update assigned to this GPU worker.

        Returns the persisted score dict, or None if no assigned update is ready yet.
        """
        update = self.db.next_unscored_for_gpu(
            self.gpu_id, self.num_scorers, after_seq=self.master.head_seq
        )
        if update is None:
            self.db.update_scorer_heartbeat(
                self.gpu_id,
                current_seq=self.master.head_seq,
                last_scored_seq=self.last_scored_seq,
            )
            return None

        target_seq = int(update["seq"])
        seed_info = self._get_seed_block_hash(update)
        if seed_info is None:
            # Later seed block not mined yet; wait
            return None
        seed_block, seed_block_hash = seed_info

        t0 = time.monotonic()

        # 1. Replay intermediate updates (current_seq + 1 .. target_seq - 1)
        if target_seq - 1 > self.master.head_seq:
            inter = self.db.list_updates(
                after_seq=self.master.head_seq, up_to_seq=target_seq - 1
            )
            self.master.replay_updates(inter, self._resolve_teu_path, verify_sha256=True)

        # 2. Sample deterministic unpredictable public-corpus tokens
        seed = derive_stream_eval_seed(
            target_seq, str(update["update_sha256"]), seed_block_hash
        )
        token_seqs = self._sample_tokens(target_seq, seed)

        # 3. Evaluate head_{seq-1}
        self.evaluator.sync_from_fp32(self.master.state)
        loss_before, per_seq_before, total_tokens = self.evaluator.evaluate_sequences(token_seqs)

        # 4. Apply update `seq` (exact recorded scales + snap) to reach head_seq
        self.master.replay_updates([update], self._resolve_teu_path, verify_sha256=True)

        # 5. Evaluate head_seq on the EXACT SAME token sequences
        self.evaluator.sync_from_fp32(self.master.state)
        loss_after, per_seq_after, _ = self.evaluator.evaluate_sequences(token_seqs)

        eval_seconds = time.monotonic() - t0
        delta_loss = float(loss_before - loss_after)
        diffs = [float(b - a) for b, a in zip(per_seq_before, per_seq_after)]
        if len(diffs) > 1:
            se = float(np.std(np.asarray(diffs, dtype=np.float64), ddof=1) / math.sqrt(len(diffs)))
        else:
            se = 0.0

        score_rec = self.db.record_score(
            seq=target_seq,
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
        )

        self.last_scored_seq = target_seq
        self.db.update_scorer_heartbeat(
            self.gpu_id,
            current_seq=self.master.head_seq,
            last_scored_seq=self.last_scored_seq,
        )

        # Append to scores.jsonl and optionally upload to R2 under cross-process flock
        lock_path = self.cfg.scores_log_path.with_suffix(".lock")
        with open(lock_path, "a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                with open(self.cfg.scores_log_path, "a", encoding="utf-8") as sf:
                    sf.write(json.dumps(score_rec, separators=(",", ":")) + "\n")
                if self.r2_publisher is not None:
                    try:
                        self.r2_publisher.publish_scores_log(self.cfg.scores_log_path)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to publish stream/scores.jsonl: %s", exc)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        logger.info(
            "[scorer gpu=%d] seq=%d uid=%d delta=%+.6f (se=%.6f) before=%.4f after=%.4f in %.1fs",
            self.gpu_id,
            target_seq,
            int(update["uid"]),
            delta_loss,
            se,
            loss_before,
            loss_after,
            eval_seconds,
        )
        return score_rec

    def run_forever(
        self,
        *,
        poll_interval_seconds: float = 2.0,
        stop_event: Optional[Any] = None,
    ) -> None:
        while stop_event is None or not stop_event.is_set():
            try:
                res = self.score_next_once()
                if res is None:
                    time.sleep(poll_interval_seconds)
            except KeyboardInterrupt:
                break
            except Exception as exc:  # noqa: BLE001
                logger.exception("[scorer gpu=%d] Error in scoring loop: %s", self.gpu_id, exc)
                time.sleep(max(2.0, poll_interval_seconds))
