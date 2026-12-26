"""Streaming-DiLoCo Reference Miner and Local Evaluator for SN3 Teutonic (Run 2+).

- DilocoMiner:
    1. Syncs latest head from data.teutonic.ai (checkpoint + log.jsonl replay).
    2. Picks a fragment from fragments_v1 (default: stalest from stream/fragments_stats.json).
    3. Runs H inner AdamW steps with full forward/backward pass, updating ONLY that fragment's tensors.
    4. Computes pseudo-gradient Delta = theta_local - theta_head, optionally applies a miner-side
       outer step (outer_lr + local per-fragment Nesterov momentum).
    5. GPU-quantizes to int4-block TEU2 (encode_fragment_teu2), uploads via presigned slot, commits on-chain.

- run_local_eval:
    Reproduces the validator's exact seeded 32x2048 evaluation batch from the public teutonic-text
    corpus so miners can test candidate deltas & tune hyperparameters before paying to commit.

Hardware notes (35B scale):
    A single 8x80GB+ GPU node (8xH100/H200/B200/B300) holds the 70 GB bf16 model across GPUs via
    device_map="auto" plus fp32 master/optimizer states for one 4.8B fragment (~57 GB for AdamW).
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch

from teutonic_m1.data.teutonic_dataset import EpochSampler
from teutonic_m1.model.config import get_config
from teutonic_m1.model.modeling import LoopedQwenForCausalLM
from teutonic_m1.stream.config import (
    DEFAULT_EVAL_SEQ_LEN,
    DEFAULT_EVAL_SEQS,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_MINER_INTERVAL_SECONDS,
    DEFAULT_MIN_HOTKEY_SPACING_BLOCKS,
    DEFAULT_TEU2_INT4_SCALE_BLOCK,
    DEFAULT_ZSTD_LEVEL,
)
from teutonic_m1.stream.fragments import FragmentSpec, get_fragments
from teutonic_m1.stream.master import FP32MasterState
from teutonic_m1.stream.miner import StreamMiner
from teutonic_m1.stream.r2_stream import StreamR2Client
from teutonic_m1.stream.scorer import PyTorchLoopedQwenEvaluator
from teutonic_m1.stream.teu2 import encode_fragment_teu2

logger = logging.getLogger(__name__)


def pick_fragment(
    model_config: Any,
    *,
    fragment: str = "auto",
    r2_client: Optional[StreamR2Client] = None,
) -> FragmentSpec:
    """Resolve fragment by id/name, or pick the stalest fragment from stream/fragments_stats.json."""
    partition = get_fragments(model_config)
    sel = str(fragment).strip()
    if sel.lower() not in ("auto", "stalest", ""):
        return partition.get(sel)

    if r2_client is not None:
        try:
            stats = r2_client.fetch_json("stream/fragments_stats.json")
            order = stats.get("stalest_order") or []
            if order:
                return partition.get(int(order[0]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fetch fragments_stats.json (%s); falling back to fragment 0", exc)
    return partition.get(0)


def _load_sharded_model(model_config: Any, state_fp32: dict[str, torch.Tensor], device: str) -> LoopedQwenForCausalLM:
    """Instantiate LoopedQwenForCausalLM in bf16 from fp32 state (single GPU or multi-GPU balanced)."""
    n_gpus = torch.cuda.device_count() if str(device).startswith("cuda") and torch.cuda.is_available() else 0
    if n_gpus >= 2 and getattr(model_config, "scale", "") == "35b":
        # Place layers evenly across visible GPUs so 70 GB bf16 fits comfortably on 8x80GB+
        model = LoopedQwenForCausalLM(model_config)
        bf16_state = {k: v.to(dtype=torch.bfloat16) for k, v in state_fp32.items()}
        model.load_state_dict(bf16_state, strict=True)
        del bf16_state
        try:
            from accelerate import dispatch_model, infer_auto_device_map

            dmap = infer_auto_device_map(
                model,
                no_split_module_classes=["LoopedQwenDecoderLayer"],
                dtype=torch.bfloat16,
            )
            return dispatch_model(model, device_map=dmap)
        except Exception as exc:  # noqa: BLE001
            logger.warning("accelerate multi-GPU dispatch unavailable (%s); placing on %s", exc, device)
            return model.to(device=device, dtype=torch.bfloat16)

    model = LoopedQwenForCausalLM(model_config).to(dtype=torch.bfloat16)
    bf16_state = {k: v.to(dtype=torch.bfloat16) for k, v in state_fp32.items()}
    model.load_state_dict(bf16_state, strict=True)
    del bf16_state
    return model.to(device=device)


class DilocoMiner(StreamMiner):
    """Streaming-DiLoCo reference miner: trains one fragment per round and emits dense int4-block TEU2."""

    def __init__(
        self,
        *args: Any,
        fragment: str = "auto",
        teu2_dtype: str = "int4-block",
        scale_block: int = DEFAULT_TEU2_INT4_SCALE_BLOCK,
        inner_steps: int = 100,
        inner_lr: float = 1.5e-4,
        warmup_steps: int = 10,
        weight_decay: float = 0.1,
        grad_clip: float = 1.0,
        grad_accum: int = 1,
        outer_lr: float = 1.0,
        outer_momentum: float = 0.0,
        encode_device: Optional[str] = None,
        zstd_threads: int = -1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.fragment_choice = str(fragment)
        self.diloco_dtype = str(teu2_dtype)
        self.scale_block = int(scale_block)
        self.inner_steps = int(inner_steps)
        self.inner_lr = float(inner_lr)
        self.warmup_steps = int(warmup_steps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.grad_accum = max(1, int(grad_accum))
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.encode_device = encode_device
        self.zstd_threads = int(zstd_threads)
        self.outer_mom_dir = self.work_dir / "outer_momentum"
        self.outer_mom_dir.mkdir(parents=True, exist_ok=True)

    def _apply_outer_step(self, frag: FragmentSpec, raw_delta: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply optional miner-side DiLoCo outer step (outer_lr + per-fragment Nesterov momentum)."""
        if self.outer_lr == 1.0 and self.outer_momentum == 0.0:
            return raw_delta
        mom_path = self.outer_mom_dir / f"frag_{frag.fragment_id}.pt"
        buf: dict[str, torch.Tensor] = {}
        if self.outer_momentum > 0.0 and mom_path.is_file():
            try:
                buf = torch.load(mom_path, map_location="cpu", weights_only=True)
            except Exception:  # noqa: BLE001
                buf = {}

        out: dict[str, torch.Tensor] = {}
        mu = self.outer_momentum
        olr = self.outer_lr
        new_buf: dict[str, torch.Tensor] = {}
        for name, d in raw_delta.items():
            if mu > 0.0:
                v_prev = buf.get(name)
                v = (mu * v_prev.to(dtype=torch.float32) + d) if v_prev is not None else d.clone()
                new_buf[name] = v
                out[name] = olr * (mu * v + d)
            else:
                out[name] = olr * d
        if mu > 0.0:
            torch.save(new_buf, mom_path)
        return out

    def train_fragment_and_encode(
        self,
        master: FP32MasterState,
        *,
        round_idx: int = 0,
    ) -> dict[str, Any]:
        """Train a single fragment for H inner AdamW steps and encode as dense int4-block TEU2."""
        t0 = time.monotonic()
        frag = pick_fragment(
            self.model_config,
            fragment=self.fragment_choice,
            r2_client=self.r2_client,
        )
        frag_set = set(frag.tensor_names)
        base_head_seq = int(master.head_seq)
        logger.info(
            "[diloco] round=%d head_seq=%d fragment=%d (%s, %d tensors, %s params) H=%d lr=%.2e",
            round_idx,
            base_head_seq,
            frag.fragment_id,
            frag.name,
            frag.num_tensors,
            f"{frag.num_params:,}",
            self.inner_steps,
            self.inner_lr,
        )

        # Snapshot fragment fp32 base weights before training
        base_frag = {nm: master.state[nm].detach().cpu().clone() for nm in frag.tensor_names}

        model = _load_sharded_model(self.model_config, master.state, self.device)
        if self.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()

        trainable_params: list[torch.nn.Parameter] = []
        for name, param in model.named_parameters():
            if name in frag_set:
                param.requires_grad_(True)
                trainable_params.append(param)
            else:
                param.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.inner_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=self.weight_decay,
        )

        # Sample training tokens from teutonic-text (or deterministic synthetic in --offline mode)
        n_seqs_needed = max(1, self.inner_steps * self.batch_size * self.grad_accum)
        if self.offline:
            gen = torch.Generator().manual_seed(10_000 + base_head_seq * 97 + round_idx)
            seqs = torch.randint(
                1,
                self.model_config.vocab_size,
                (n_seqs_needed, self.seq_len),
                generator=gen,
                dtype=torch.long,
            ).tolist()
        else:
            sampler = EpochSampler(
                cache_dir=self.work_dir / "data_cache",
                seed=int(time.time()) ^ (base_head_seq * 1009 + round_idx),
                offline=False,
                cache_epochs=False,
            )
            seqs, _ = sampler.sample_eval_round(
                epoch=base_head_seq + 1000 + round_idx,
                round_index=0,
                eval_tokens=n_seqs_needed * self.seq_len,
                seq_len=self.seq_len,
            )

        input_dev = next(model.parameters()).device
        losses: list[float] = []
        cursor = 0
        for step in range(self.inner_steps):
            if self.warmup_steps > 0 and step < self.warmup_steps:
                cur_lr = self.inner_lr * float(step + 1) / float(self.warmup_steps)
            else:
                prog = float(step - self.warmup_steps) / float(max(1, self.inner_steps - self.warmup_steps))
                cur_lr = self.inner_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(self.grad_accum):
                batch_rows = [seqs[(cursor + j) % len(seqs)] for j in range(self.batch_size)]
                cursor += self.batch_size
                input_ids = torch.tensor(batch_rows, dtype=torch.long, device=input_dev)
                out = model(input_ids=input_ids, labels=input_ids)
                loss = out.loss / float(self.grad_accum)
                loss.backward()
                step_loss += float(out.loss.detach().cpu().item()) / float(self.grad_accum)
            if self.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, self.grad_clip)
            optimizer.step()
            losses.append(step_loss)
            if (step + 1) % max(1, self.inner_steps // 5) == 0 or step == 0:
                logger.info(
                    "[diloco] step=%d/%d lr=%.2e loss=%.4f",
                    step + 1,
                    self.inner_steps,
                    cur_lr,
                    step_loss,
                )

        # Compute pseudo-gradient Delta = theta_local - theta_head (fp32)
        raw_delta: dict[str, torch.Tensor] = {}
        param_map = dict(model.named_parameters())
        for nm in frag.tensor_names:
            raw_delta[nm] = param_map[nm].detach().to(device="cpu", dtype=torch.float32) - base_frag[nm]
        del model, optimizer, trainable_params, param_map, base_frag
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        delta_out = self._apply_outer_step(frag, raw_delta)
        teu_path = self.work_dir / f"diloco_frag{frag.fragment_id}_seq{base_head_seq}_r{round_idx}.teu"
        t_enc0 = time.monotonic()
        enc_info = encode_fragment_teu2(
            delta_out,
            frag.fragment_id,
            self.model_config,
            teu_path,
            base_head_seq=base_head_seq,
            dtype=self.diloco_dtype,
            scale_block=self.scale_block,
            zstd_level=self.zstd_level,
            zstd_threads=self.zstd_threads,
            encode_device=self.encode_device or (self.device if str(self.device).startswith("cuda") else None),
            max_update_bytes=self.max_update_bytes,
        )
        enc_s = time.monotonic() - t_enc0
        total_s = time.monotonic() - t0
        enc_info["teu_path"] = str(teu_path)
        enc_info["base_head_seq"] = base_head_seq
        enc_info["mean_train_loss"] = sum(losses) / max(1, len(losses))
        enc_info["first_loss"] = losses[0] if losses else None
        enc_info["last_loss"] = losses[-1] if losses else None
        enc_info["encode_seconds"] = round(enc_s, 2)
        enc_info["total_seconds"] = round(total_s, 2)
        logger.info(
            "[diloco] encoded frag=%d (%s) bytes=%s in %.2fs (train+enc=%.1fs, loss %.4f->%.4f)",
            frag.fragment_id,
            frag.name,
            f"{enc_info['file_bytes']:,}",
            enc_s,
            total_s,
            losses[0] if losses else 0.0,
            losses[-1] if losses else 0.0,
        )
        return enc_info

    def run_diloco_loop(
        self,
        *,
        max_rounds: Optional[int] = None,
        dry_run: bool = False,
        stop_event: Optional[Any] = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        round_idx = 0
        while max_rounds is None or round_idx < max_rounds:
            if stop_event is not None and stop_event.is_set():
                break
            self.check_llms_version()
            master = self.sync_from_r2()
            enc = self.train_fragment_and_encode(master, round_idx=round_idx)
            commit_res: dict[str, Any] = {"dry_run": True}
            if self.chain_client is not None and self.keypair is not None:
                commit_res = self.upload_and_commit(
                    Path(enc["teu_path"]),
                    str(enc["sha256_hex"]),
                    dry_run=dry_run,
                )
            rec = {"round": round_idx, "encode": enc, "commit": commit_res}
            results.append(rec)
            print(json.dumps(rec, indent=2, sort_keys=True), flush=True)
            round_idx += 1
            if max_rounds is not None and round_idx >= max_rounds:
                break
            self._wait_for_schedule(stop_event)
        return results


def run_local_eval(
    *,
    work_dir: Path,
    model_scale: str = "35b",
    r2_public_url: str = "https://data.teutonic.ai",
    candidate_teu: Optional[Path] = None,
    seed: int = 42,
    seq: int = 1,
    batch_idx: int = 0,
    eval_seqs: int = DEFAULT_EVAL_SEQS,
    eval_seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    eval_batch_size: int = 1,
    device: str = "cuda",
    offline: bool = False,
) -> dict[str, Any]:
    """Evaluate current head (and optional candidate .teu) on validator-matching seeded batches."""
    t0 = time.monotonic()
    model_cfg = get_config(model_scale)
    r2_client = StreamR2Client(r2_public_url)
    miner = StreamMiner(work_dir=work_dir, model_scale=model_scale, r2_client=r2_client)
    master = miner.sync_from_r2()

    if offline:
        gen = torch.Generator().manual_seed(int(seed))
        rows = torch.randint(1, model_cfg.vocab_size, (int(eval_seqs), int(eval_seq_len)), generator=gen).tolist()
    else:
        sampler = EpochSampler(
            cache_dir=work_dir / "data_cache",
            seed=int(seed),
            offline=False,
            cache_epochs=False,
        )
        rows, _ = sampler.sample_eval_round(
            epoch=int(seq),
            round_index=int(batch_idx),
            eval_tokens=int(eval_seqs) * int(eval_seq_len),
            seq_len=int(eval_seq_len),
        )

    evaluator = PyTorchLoopedQwenEvaluator(
        model_cfg,
        device=device,
        batch_size=int(eval_batch_size),
    )
    evaluator.sync_from_fp32(master.state)
    loss_before, per_seq_before, total_tokens = evaluator.evaluate_sequences(rows)

    result: dict[str, Any] = {
        "head_seq": master.head_seq,
        "head_hash": master.head_hash,
        "seed": int(seed),
        "seq": int(seq),
        "batch_idx": int(batch_idx),
        "eval_seqs": len(rows),
        "eval_seq_len": int(eval_seq_len),
        "total_tokens": int(total_tokens),
        "loss_before": float(loss_before),
    }

    if candidate_teu is not None:
        scales_hex, new_hash = master.apply_update(
            Path(candidate_teu),
            "local-eval-candidate",
            checkpoint_snap=False,
        )
        evaluator.sync_from_fp32(master.state)
        loss_after, per_seq_after, _ = evaluator.evaluate_sequences(rows)
        delta_loss = float(loss_before - loss_after)
        diffs = [float(b - a) for b, a in zip(per_seq_before, per_seq_after)]
        se = float(np.std(np.asarray(diffs, dtype=np.float64), ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
        credit = max(0.0, delta_loss - 2.0 * se)
        result.update(
            {
                "candidate_teu": str(candidate_teu),
                "norm_capped_tensors": len(scales_hex),
                "loss_after": float(loss_after),
                "delta_loss": delta_loss,
                "se": se,
                "credit": credit,
                "would_crown": bool(delta_loss > 0.0),
                "candidate_head_hash": new_hash,
            }
        )

    result["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    return result
