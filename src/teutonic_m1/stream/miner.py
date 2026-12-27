"""Reference Miner for Teutonic Mechanism 1 Async Streaming Protocol.

Implements Section 10 of docs/ASYNC_STREAM_SPEC.md:
1. Sync: fetch stream/checkpoints/latest.json + stream/log.jsonl, download checkpoint
   shards into bf16 -> fp32, replay log entries seq > checkpoint_seq, verify head_hash.
2. Train locally: snapshot W_base, sample fresh public teutonic-text documents via
   EpochSampler, run local AdamW steps (bf16 forward/backward, fp32 master weights,
   optional gradient checkpointing).
3. Delta + Error Feedback:
   raw_delta = (W_trained - W_base) + error_feedback
   encode raw_delta -> .teu with return_reconstructed=True
   error_feedback = raw_delta - reconstructed_delta
4. Upload & Commit:
   Unseal own UID's presigned slots from stream/presigned/manifest.json,
   pick unused slot with >= 15m remaining TTL, HTTP PUT .teu, check burn config,
   submit Commitments.set_commitment_to with m1s:1:<sha256>:<object_key>.
5. Pace: sleep until min_interval_seconds has elapsed, re-sync, repeat.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from teutonic_m1.data.teutonic_dataset import EpochSampler
from teutonic_m1.model.config import get_config
from teutonic_m1.model.modeling import LoopedQwenForCausalLM
from teutonic_m1.stream.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_MIN_HOTKEY_SPACING_BLOCKS,
    DEFAULT_MINER_INTERVAL_SECONDS,
    DEFAULT_TEU2_DTYPE,
    DEFAULT_TEU2_SCALE_BLOCK,
    DEFAULT_TOP_K,
    DEFAULT_ZSTD_LEVEL,
)
from teutonic_m1.stream.llms import DEFAULT_LLMS_URL, fetch_llms_txt, parse_llms_version
from teutonic_m1.stream.master import FP32MasterState, is_reset_entry
from teutonic_m1.stream.r2_stream import (
    StreamR2Client,
    unseal_stream_slots,
    upload_teu_via_presigned_url,
)
from teutonic_m1.stream.wire import encode_sparse_bitmap_teu2, encode_sparse_delta, encode_teu2

logger = logging.getLogger(__name__)


def _parse_iso_utc(ts: str) -> _dt.datetime:
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = _dt.datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt


def pick_unused_presigned_slot(
    slots: Sequence[dict[str, Any]],
    used_object_keys: set[str],
    *,
    min_remaining_seconds: float = 900.0,
    now_utc: Optional[_dt.datetime] = None,
) -> Optional[dict[str, Any]]:
    """Select an unused presigned PUT slot with at least min_remaining_seconds TTL."""
    now = now_utc or _dt.datetime.now(_dt.timezone.utc)
    for slot in slots:
        obj_key = str(slot.get("object_key") or "")
        if not obj_key or obj_key in used_object_keys:
            continue
        exp_str = slot.get("expires_at")
        if exp_str:
            rem = (_parse_iso_utc(str(exp_str)) - now).total_seconds()
            if rem < min_remaining_seconds:
                continue
        return slot
    return None


class StreamMiner:
    """Reference async streaming miner with local error feedback."""

    def __init__(
        self,
        *,
        work_dir: Union[str, Path],
        model_scale: str = "35b",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        k: int = DEFAULT_TOP_K,
        update_format: str = "teu2",
        max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES,
        teu2_dtype: str = DEFAULT_TEU2_DTYPE,
        zstd_level: int = DEFAULT_ZSTD_LEVEL,
        teu2_scale_block: int = DEFAULT_TEU2_SCALE_BLOCK,
        r2_client: Optional[StreamR2Client] = None,
        chain_client: Optional[Any] = None,
        keypair: Optional[Any] = None,
        commit_keypair: Optional[Any] = None,
        hotkey_ss58: Optional[str] = None,
        ed25519_key: Optional[Any] = None,
        uid: Optional[int] = None,
        device: str = "cpu",
        train_dtype: torch.dtype = torch.bfloat16,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        local_steps: int = 8,
        seq_len: int = 2048,
        batch_size: int = 1,
        gradient_checkpointing: bool = False,
        max_burn_tao: float = 1.0,
        min_interval_seconds: float = DEFAULT_MINER_INTERVAL_SECONDS,
        min_hotkey_spacing_blocks: int = DEFAULT_MIN_HOTKEY_SPACING_BLOCKS,
        persist_error_feedback: bool = True,
        tokenizer: Any = None,
        offline: bool = False,
        offline_texts: Optional[list[str]] = None,
        llms_url: Optional[str] = DEFAULT_LLMS_URL,
        fetch_llms_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = self.work_dir / "checkpoints"
        self.updates_dir = self.work_dir / "updates"
        self.out_dir = self.work_dir / "out"
        self.data_cache_dir = self.work_dir / "data_cache"
        for d in (self.checkpoints_dir, self.updates_dir, self.out_dir, self.data_cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.model_scale = str(model_scale)
        self.model_config = get_config(self.model_scale)
        self.chunk_size = int(chunk_size)
        self.k = int(k)
        fmt = str(update_format).strip().lower()
        if fmt not in ("sparse-10pct", "teu2", "teu1"):
            raise ValueError(
                f"Unsupported update_format {update_format!r}; expected 'sparse-10pct', 'teu2', or 'teu1'"
            )
        self.update_format = fmt
        self.max_update_bytes = int(max_update_bytes)
        self.teu2_dtype = str(teu2_dtype)
        self.zstd_level = int(zstd_level)
        self.teu2_scale_block = int(teu2_scale_block)
        self.r2_client = r2_client
        self.chain_client = chain_client
        self.keypair = keypair
        self.commit_keypair = commit_keypair
        self.hotkey_ss58 = hotkey_ss58 or (keypair.ss58_address if keypair is not None else None)
        self.ed25519_key = ed25519_key or keypair
        self.uid = uid
        self.device = torch.device(device)
        self.train_dtype = train_dtype
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.local_steps = int(local_steps)
        self.seq_len = int(seq_len)
        self.batch_size = max(1, int(batch_size))
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.max_burn_tao = float(max_burn_tao)
        self.min_interval_seconds = float(min_interval_seconds)
        self.min_hotkey_spacing_blocks = max(0, int(min_hotkey_spacing_blocks))
        self.persist_error_feedback = bool(persist_error_feedback)
        self.tokenizer = tokenizer
        self.offline = bool(offline)
        self.offline_texts = offline_texts
        self.llms_url = llms_url
        self._fetch_llms_fn = fetch_llms_fn

        self.master: Optional[FP32MasterState] = None
        self._error_feedback_path = self.work_dir / "error_feedback.safetensors"
        self.error_feedback: dict[str, torch.Tensor] = self._load_error_feedback()
        self._used_slots_path = self.work_dir / "used_slots.json"
        self._used_object_keys: set[str] = self._load_used_slots()
        self._sync_state_path = self.work_dir / "miner_sync_state.json"
        sync_state = self._load_sync_state()
        self._last_reset_seq: Optional[int] = sync_state.get("last_reset_seq")
        self._last_llms_version: Optional[str] = sync_state.get("last_llms_version")
        self._round_idx = 0

    def _load_error_feedback(self) -> dict[str, torch.Tensor]:
        if not self.persist_error_feedback or not self._error_feedback_path.is_file():
            return {}
        try:
            loaded = safetensors_load_file(str(self._error_feedback_path), device="cpu")
            out = {k: v.to(dtype=torch.float32).contiguous() for k, v in loaded.items()}
            logger.info(
                "[miner] restored error feedback (%d tensors) from %s",
                len(out),
                self._error_feedback_path,
            )
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[miner] failed to load error feedback from %s (starting fresh): %s",
                self._error_feedback_path,
                exc,
            )
            return {}

    def _save_error_feedback(self) -> None:
        if not self.persist_error_feedback or not self.error_feedback:
            return
        tmp_path = self._error_feedback_path.with_suffix(".safetensors.tmp")
        tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in self.error_feedback.items()}
        safetensors_save_file(tensors, str(tmp_path))
        os.replace(tmp_path, self._error_feedback_path)

    def reset_error_feedback(self) -> None:
        """Clear in-memory and on-disk error-feedback buffer (called on stream reset)."""
        self.error_feedback = {}
        try:
            self._error_feedback_path.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[miner] failed removing %s on reset: %s", self._error_feedback_path, exc)

    def _load_sync_state(self) -> dict[str, Any]:
        if self._sync_state_path.is_file():
            try:
                data = json.loads(self._sync_state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:  # noqa: BLE001
                pass
        return {}

    def _save_sync_state(self) -> None:
        payload = {
            "last_reset_seq": self._last_reset_seq,
            "last_llms_version": self._last_llms_version,
        }
        tmp_path = self._sync_state_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, self._sync_state_path)

    def check_llms_version(self) -> Optional[dict[str, Any]]:
        """Re-fetch llms.txt and warn whenever its llms_version changes."""
        if self.offline and self._fetch_llms_fn is None:
            return None
        if not self.llms_url and self._fetch_llms_fn is None:
            return None
        try:
            fetcher = self._fetch_llms_fn or fetch_llms_txt
            text = fetcher(self.llms_url or DEFAULT_LLMS_URL)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[miner] failed fetching llms.txt (%s): %s", self.llms_url, exc)
            return None
        info = parse_llms_version(text)
        if info is None or not info.get("sha256"):
            return None
        ver = str(info["sha256"])
        changed = self._last_llms_version is not None and self._last_llms_version != ver
        if changed:
            logger.warning(
                "[miner] teutonic.ai/llms.txt CHANGED: old=%s new=%s (updated_at_utc=%s) — review %s immediately",
                str(self._last_llms_version)[:16],
                ver[:16],
                info.get("updated_at_utc"),
                self.llms_url or DEFAULT_LLMS_URL,
            )
        if self._last_llms_version != ver:
            self._last_llms_version = ver
            self._save_sync_state()
        return {
            "sha256": ver,
            "updated_at_utc": info.get("updated_at_utc"),
            "changed": changed,
        }

    def _load_used_slots(self) -> set[str]:
        if self._used_slots_path.is_file():
            try:
                return set(json.loads(self._used_slots_path.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                return set()
        return set()

    def _mark_slot_used(self, object_key: str) -> None:
        self._used_object_keys.add(object_key)
        # Keep bounded history
        recent = sorted(self._used_object_keys)[-500:]
        self._used_slots_path.write_text(json.dumps(recent, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ sync
    def sync_from_local(
        self,
        checkpoint_dir: Union[str, Path],
        *,
        checkpoint_seq: int = 0,
        checkpoint_head_hash: Optional[str] = None,
        log_entries: Sequence[dict[str, Any]] = (),
        resolve_teu_path: Optional[Callable[[dict[str, Any]], Union[str, Path]]] = None,
        resolve_checkpoint_dir: Optional[Callable[[dict[str, Any]], Union[str, Path]]] = None,
    ) -> FP32MasterState:
        """Sync local FP32MasterState from a local checkpoint directory + log entries."""
        reset_entries = [e for e in log_entries if is_reset_entry(e)]
        latest_reset = max(reset_entries, key=lambda e: int(e["seq"])) if reset_entries else None
        last_reset_seq = int(latest_reset["seq"]) if latest_reset is not None else None

        reset_triggered = (
            last_reset_seq is not None
            and (
                (self.master is not None and self.master.head_seq < last_reset_seq)
                or (
                    self._last_reset_seq != last_reset_seq
                    and (self.master is not None or bool(self.error_feedback))
                )
            )
        )
        if reset_triggered and latest_reset is not None:
            logger.warning(
                "[miner] Detected stream reset at seq=%d (block=%s, reason=%s); resetting local state and error feedback",
                last_reset_seq,
                latest_reset.get("reset_block"),
                latest_reset.get("reason", ""),
            )
            self.reset_error_feedback()
            self.master = None

        if last_reset_seq is not None and checkpoint_seq < last_reset_seq and latest_reset is not None:
            ckpt_dir_use = (
                Path(resolve_checkpoint_dir(latest_reset))
                if resolve_checkpoint_dir is not None
                else Path(checkpoint_dir)
            )
            ckpt_seq_use = last_reset_seq
            ckpt_hash_use = str(latest_reset["head_hash"])
        else:
            ckpt_dir_use = Path(checkpoint_dir)
            ckpt_seq_use = int(checkpoint_seq)
            ckpt_hash_use = checkpoint_head_hash

        if self.master is None or self.master.head_seq < ckpt_seq_use:
            self.master = FP32MasterState.from_checkpoint(
                ckpt_dir_use,
                self.model_config,
                head_seq=ckpt_seq_use,
                head_hash=ckpt_hash_use,
                chunk_size=self.chunk_size,
                k=self.k,
                max_update_bytes=self.max_update_bytes,
                device="cpu",
            )
        if last_reset_seq is not None and self._last_reset_seq != last_reset_seq:
            self._last_reset_seq = last_reset_seq
            self._save_sync_state()

        if log_entries and resolve_teu_path is not None:
            pending = [
                e for e in log_entries
                if e.get("kind") == "update" and int(e["seq"]) > self.master.head_seq
            ]
            if pending:
                self.master.replay_updates(pending, resolve_teu_path, verify_sha256=True)
        return self.master

    def sync_from_r2(self) -> FP32MasterState:
        """Sync from public R2 `stream/log_head.json`, `stream/checkpoints/latest.json`, and `stream/log.jsonl`."""
        if self.r2_client is None:
            raise RuntimeError("No r2_client configured for sync_from_r2")

        log_head: dict[str, Any] = {}
        try:
            log_head = self.r2_client.fetch_log_head()
        except Exception as exc:  # noqa: BLE001
            logger.debug("[miner] could not fetch log_head.json (falling back to log.jsonl): %s", exc)

        entries = self.r2_client.fetch_log_entries()
        if not entries:
            raise RuntimeError("Empty stream/log.jsonl on R2")

        genesis = entries[0]
        reset_entries = [e for e in entries if is_reset_entry(e)]
        latest_reset_entry = max(reset_entries, key=lambda e: int(e["seq"])) if reset_entries else None

        head_reset_seq_raw = log_head.get("last_reset_seq")
        last_reset_seq: Optional[int] = (
            int(head_reset_seq_raw)
            if head_reset_seq_raw is not None
            else (int(latest_reset_entry["seq"]) if latest_reset_entry is not None else None)
        )

        # Detect if a reset occurred after the seq we last synced to
        reset_triggered = (
            last_reset_seq is not None
            and (
                (self.master is not None and self.master.head_seq < last_reset_seq)
                or (
                    self._last_reset_seq != last_reset_seq
                    and (self.master is not None or bool(self.error_feedback) or self._error_feedback_path.is_file())
                )
            )
        )
        if reset_triggered:
            reset_blk = log_head.get("last_reset_block") or (
                latest_reset_entry.get("reset_block") if latest_reset_entry else None
            )
            reset_reason = latest_reset_entry.get("reason", "") if latest_reset_entry else ""
            logger.warning(
                "[miner] Detected stream reset at seq=%d (block=%s, reason=%s); "
                "discarding local state, resetting error-feedback buffer, and resyncing from reset checkpoint.",
                last_reset_seq,
                reset_blk,
                reset_reason,
            )
            self.reset_error_feedback()
            self.master = None

        try:
            latest_ckpt = self.r2_client.fetch_latest_checkpoint()
            ckpt_seq = int(latest_ckpt["seq"])
            ckpt_prefix = str(latest_ckpt["prefix"])
            ckpt_head_hash = str(latest_ckpt["head_hash"])
        except Exception:  # noqa: BLE001
            ckpt_seq = 0
            ckpt_prefix = str(genesis["checkpoint_prefix"])
            ckpt_head_hash = str(genesis["head_hash"])

        # If a reset happened after latest.json's seq, load directly from the reset checkpoint
        if last_reset_seq is not None and ckpt_seq < last_reset_seq:
            if latest_reset_entry is not None and int(latest_reset_entry["seq"]) == last_reset_seq:
                ckpt_seq = last_reset_seq
                ckpt_prefix = str(latest_reset_entry["checkpoint_prefix"])
                ckpt_head_hash = str(latest_reset_entry["head_hash"])
            elif isinstance(log_head.get("base_checkpoint"), dict):
                bc = log_head["base_checkpoint"]
                ckpt_seq = last_reset_seq
                ckpt_prefix = str(bc["prefix"])
                ckpt_head_hash = str(
                    latest_reset_entry["head_hash"]
                    if latest_reset_entry is not None
                    else log_head.get("head_hash", "")
                )

        if self.master is None or self.master.head_seq < ckpt_seq:
            local_ckpt = self.checkpoints_dir / f"seq_{ckpt_seq:08d}"
            if not (local_ckpt / "checkpoint_manifest.json").is_file():
                self.r2_client.download_checkpoint(ckpt_prefix, local_ckpt)
            self.master = FP32MasterState.from_checkpoint(
                local_ckpt,
                self.model_config,
                head_seq=ckpt_seq,
                head_hash=ckpt_head_hash,
                chunk_size=self.chunk_size,
                k=self.k,
                max_update_bytes=self.max_update_bytes,
                device="cpu",
            )

        if last_reset_seq is not None and self._last_reset_seq != last_reset_seq:
            self._last_reset_seq = last_reset_seq
            self._save_sync_state()

        update_entries = [
            e for e in entries
            if e.get("kind") == "update" and int(e["seq"]) > self.master.head_seq
        ]

        def _download_teu(entry: dict[str, Any]) -> Path:
            seq = int(entry["seq"])
            sha = str(entry["update_sha256"]).lower()
            pub_key = str(entry["public_key"])
            dest = self.updates_dir / f"{seq:08d}_{sha[:16]}.teu"
            if not dest.is_file():
                assert self.r2_client is not None
                self.r2_client.download_key(pub_key, dest, expected_sha256=sha)
            return dest

        if update_entries:
            self.master.replay_updates(update_entries, _download_teu, verify_sha256=True)

        return self.master

    # --------------------------------------------------------- local training
    def train_and_encode(
        self,
        *,
        train_sequences: Optional[Sequence[Sequence[int]]] = None,
        seed: Optional[int] = None,
        out_path: Optional[Union[str, Path]] = None,
    ) -> tuple[Path, str, int, float]:
        """Run local AdamW training, apply error feedback, and encode sparse delta to .teu.

        Returns:
            (teu_path, sha256_hex, base_head_seq, mean_train_loss)
        """
        if self.master is None:
            raise RuntimeError("Miner must sync before calling train_and_encode")

        base_head_seq = self.master.head_seq
        # Snapshot W_base (fp32 on CPU)
        w_base = {name: t.clone() for name, t in self.master.state.items()}

        # Build training sequences if not provided
        if train_sequences is None:
            self._round_idx += 1
            sample_seed = seed if seed is not None else (int(time.time()) ^ (self._round_idx * 2654435761))
            sampler = EpochSampler(
                cache_dir=self.data_cache_dir,
                seed=sample_seed,
                tokenizer=self.tokenizer,
                offline=self.offline,
                offline_texts=self.offline_texts,
                cache_epochs=False,
            )
            n_seqs = max(1, self.local_steps * self.batch_size)
            train_sequences, _ = sampler.sample_eval_round(
                epoch=base_head_seq,
                round_index=self._round_idx,
                eval_tokens=n_seqs * self.seq_len,
                seq_len=self.seq_len,
            )

        # Load model in fp32 (or autocast bf16 forward/backward)
        model = LoopedQwenForCausalLM(self.model_config)
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.data.copy_(w_base[name])
        model.to(device=self.device, dtype=torch.float32)
        if self.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        losses: list[float] = []
        seqs = list(train_sequences)
        use_autocast = self.train_dtype == torch.bfloat16 and self.device.type in ("cuda", "cpu")

        for step in range(self.local_steps):
            start = (step * self.batch_size) % len(seqs)
            batch = [seqs[(start + i) % len(seqs)] for i in range(self.batch_size)]
            input_ids = torch.tensor(batch, dtype=torch.long, device=self.device)
            optimizer.zero_grad(set_to_none=True)

            if use_autocast:
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    out = model(input_ids=input_ids, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    targets = input_ids[:, 1:]
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
                    )
            else:
                out = model(input_ids=input_ids, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        # Compute raw_delta = (W_trained - W_base) + error_feedback
        raw_delta: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                trained_cpu = param.detach().to(device="cpu", dtype=torch.float32)
                d = trained_cpu - w_base[name]
                if name in self.error_feedback:
                    d = d + self.error_feedback[name]
                raw_delta[name] = d

        del model, optimizer

        teu_path = (
            Path(out_path)
            if out_path is not None
            else (self.out_dir / f"delta_base{base_head_seq:08d}_r{self._round_idx:04d}.teu")
        )
        if self.update_format == "sparse-10pct":
            sha256_hex, reconstructed, _ = encode_sparse_bitmap_teu2(
                raw_delta,
                self.model_config,
                teu_path,
                chunk_size=self.chunk_size,
                zstd_level=min(self.zstd_level, 3),
                base_head_seq=base_head_seq,
                max_update_bytes=self.max_update_bytes,
                return_reconstructed=True,
            )
        elif self.update_format == "teu2":
            sha256_hex, reconstructed = encode_teu2(
                raw_delta,
                self.model_config,
                teu_path,
                max_update_bytes=self.max_update_bytes,
                dtype=self.teu2_dtype,
                zstd_level=self.zstd_level,
                scale_block=self.teu2_scale_block,
                base_head_seq=base_head_seq,
                return_reconstructed=True,
            )
        else:
            sha256_hex, reconstructed = encode_sparse_delta(
                raw_delta,
                self.model_config,
                teu_path,
                chunk_size=self.chunk_size,
                k=self.k,
                base_head_seq=base_head_seq,
                return_reconstructed=True,
            )
        assert reconstructed is not None

        # Update persistent error feedback: error_feedback = raw_delta - reconstructed_delta
        for name, d in raw_delta.items():
            self.error_feedback[name] = (d - reconstructed[name]).contiguous()
        self._save_error_feedback()

        mean_loss = sum(losses) / max(1, len(losses))
        return teu_path, sha256_hex, base_head_seq, mean_loss

    # ------------------------------------------------------- upload & commit
    def upload_and_commit(
        self,
        teu_path: Union[str, Path],
        sha256_hex: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Unseal a presigned slot, PUT the .teu file, check burn, and commit on-chain."""
        if self.r2_client is None:
            raise RuntimeError("No r2_client configured for upload_and_commit")
        if self.chain_client is None or self.keypair is None:
            raise RuntimeError("No chain_client/keypair configured for upload_and_commit")

        uid = self.uid
        if uid is None:
            mg = self.chain_client.fetch_metagraph(force=True)
            uid = mg.hotkey_to_uid.get(self.keypair.ss58_address)
            if uid is None:
                raise RuntimeError(
                    f"Hotkey {self.keypair.ss58_address} is not registered on netuid={self.chain_client.netuid}"
                )
            self.uid = int(uid)

        manifest = self.r2_client.fetch_presigned_manifest()
        entry = (manifest.get("entries") or {}).get(str(int(uid)))
        if not entry:
            raise RuntimeError(f"No presigned entry found for UID {uid} in stream/presigned/manifest.json")

        unsealed = unseal_stream_slots(self.ed25519_key, entry["ciphertext_b64"])
        slot = pick_unused_presigned_slot(unsealed["slots"], self._used_object_keys)
        if slot is None:
            raise RuntimeError(f"No fresh unused presigned slot available for UID {uid}")

        now_blk = int(self.chain_client.current_block())
        burn = self.chain_client.fetch_commit_burn_config()
        live_burn_rao = burn.live_burn_rao(now_blk)
        live_burn_tao = live_burn_rao / 1e9
        if burn.enabled and live_burn_tao > self.max_burn_tao:
            return {
                "skipped_burn": True,
                "burn_tao": live_burn_tao,
                "stored_burn_tao": burn.burn_tao,
                "max_burn_tao": self.max_burn_tao,
                "current_block": now_blk,
            }

        if not dry_run:
            upload_teu_via_presigned_url(slot["put_url"], teu_path)
            self._mark_slot_used(str(slot["object_key"]))

        max_burn_rao = min(
            int(self.max_burn_tao * 1e9),
            int(live_burn_rao * 1.25) + 10_000_000,
        )
        res = self.chain_client.commit_stream_update(
            keypair=self.commit_keypair or self.keypair,
            hotkey_ss58=self.hotkey_ss58,
            sha256_hex=sha256_hex,
            object_key=str(slot["object_key"]),
            max_burn_rao=max_burn_rao,
            dry_run=dry_run,
        )
        res["object_key"] = str(slot["object_key"])
        res["sha256_hex"] = sha256_hex
        res["live_burn_tao"] = live_burn_tao
        if not dry_run:
            if not res.get("is_success"):
                err = res.get("error_message") or "unknown extrinsic error"
                logger.error(
                    "[miner] commit extrinsic FAILED: tx=%s block=%s err=%s",
                    res.get("extrinsic_hash"),
                    res.get("block_number"),
                    err,
                )
                raise RuntimeError(
                    f"Commitment extrinsic failed (tx={res.get('extrinsic_hash')}): {err}"
                )
            logger.info(
                "[miner] committed block=%s tx=%s object_key=%s sha=%s live_burn=%.6f TAO",
                res.get("block_number"),
                res.get("extrinsic_hash"),
                res["object_key"],
                sha256_hex[:16],
                live_burn_tao,
            )
        return res

    def _sleep_interruptible(self, seconds: float, stop_event: Optional[Any]) -> None:
        if seconds <= 0:
            return
        if stop_event is not None:
            stop_event.wait(seconds)
        else:
            time.sleep(seconds)

    def _wait_for_schedule(
        self,
        *,
        last_commit_t: float,
        last_commit_block: Optional[int],
        stop_event: Optional[Any],
    ) -> None:
        """Pace before syncing/training so commits fire immediately after encode/upload
        while respecting both min_interval_seconds and the 25-block per-hotkey spacing rule.
        """
        while stop_event is None or not stop_event.is_set():
            wait_s = 0.0
            if last_commit_t > 0 and self.min_interval_seconds > 0:
                rem_t = self.min_interval_seconds - (time.monotonic() - last_commit_t)
                if rem_t > wait_s:
                    wait_s = rem_t
            if (
                last_commit_block is not None
                and self.min_hotkey_spacing_blocks > 0
                and self.chain_client is not None
            ):
                cur_blk = int(self.chain_client.current_block())
                blocks_left = (last_commit_block + self.min_hotkey_spacing_blocks) - cur_blk
                if blocks_left > 0:
                    # Bittensor blocks are ~12 s; re-check chain before starting sync/train
                    wait_s = max(wait_s, min(blocks_left * 12.0, 12.0))
            if wait_s <= 0:
                return
            self._sleep_interruptible(min(wait_s, 12.0), stop_event)

    def run_loop(
        self,
        *,
        max_rounds: Optional[int] = None,
        dry_run: bool = False,
        stop_event: Optional[Any] = None,
    ) -> None:
        """Continuous reference miner loop: pace -> sync -> train & encode -> immediate upload & commit."""
        rounds = 0
        last_commit_t = 0.0
        last_commit_block: Optional[int] = None
        while stop_event is None or not stop_event.is_set():
            if max_rounds is not None and rounds >= max_rounds:
                break
            try:
                self._wait_for_schedule(
                    last_commit_t=last_commit_t,
                    last_commit_block=last_commit_block,
                    stop_event=stop_event,
                )
                if stop_event is not None and stop_event.is_set():
                    break

                # Re-fetch llms.txt to detect any rule/setting/format updates, then sync head
                self.check_llms_version()
                self.sync_from_r2()
                teu_path, sha_hex, base_seq, mean_loss = self.train_and_encode()
                logger.info(
                    "[miner] trained base_seq=%d mean_loss=%.4f sha=%s path=%s",
                    base_seq,
                    mean_loss,
                    sha_hex[:16],
                    teu_path.name,
                )

                # Commit immediately after encode and upload (no post-training sleep)
                res = self.upload_and_commit(teu_path, sha_hex, dry_run=dry_run)
                if not res.get("skipped_burn"):
                    last_commit_t = time.monotonic()
                    blk = res.get("block_number")
                    if blk is not None:
                        last_commit_block = int(blk)
                    elif self.chain_client is not None and not dry_run:
                        try:
                            last_commit_block = int(self.chain_client.current_block())
                        except Exception:  # noqa: BLE001
                            pass
                    rounds += 1
                else:
                    logger.info(
                        "[miner] skipped commit: live_burn=%.6f TAO > max=%.4f TAO",
                        res["burn_tao"],
                        res["max_burn_tao"],
                    )
                    self._sleep_interruptible(30.0, stop_event)
            except KeyboardInterrupt:
                break
            except Exception as exc:  # noqa: BLE001
                logger.exception("[miner] error in stream-run loop: %s", exc)
                self._sleep_interruptible(15.0, stop_event)
