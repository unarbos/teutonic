"""Validator Apply Loop: Genesis init, crash recovery, parallel prefetcher, serial applier.

Implements Section 6 of docs/ASYNC_STREAM_SPEC.md:
- Never blocked by scoring.
- Processes commitments strictly in (block_number, extrinsic_index) order.
- Prefetches and validates submissions in parallel via ThreadPoolExecutor.
- Applies updates in-place to FP32MasterState with per-tensor norm capping.
- Performs deterministic hourly bf16 checkpoint snap + background R2 upload.
- Publishes verified .teu and updated log.jsonl / log_head.json immediately.
"""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

from teutonic_m1.model.config import get_config
from teutonic_m1.model.init_checkpoint import init_checkpoint
from teutonic_m1.storage.r2 import canonical_checkpoint_sha256, sha256_file
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.master import (
    FP32MasterState,
    HashChainError,
    compute_reset_head_hash,
)
from teutonic_m1.stream.r2_stream import (
    StreamR2Publisher,
    stream_checkpoint_prefix,
    stream_update_public_key,
)
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.fragments import build_fragments_stats, get_fragments
from teutonic_m1.stream.wire import (
    TEUValidationError,
    build_canonical_schema,
    detect_teu2_fragment,
    validate_teu2_sparse_full_model,
    read_update_header,
    validate_update_file,
)

logger = logging.getLogger(__name__)


def _parse_utc_timestamp(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    try:
        s = str(ts).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = _dt.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return float(dt.timestamp())
    except Exception:  # noqa: BLE001
        return None


def _compute_local_checkpoint_sha256(ckpt_dir: Path) -> str:
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("checkpoint_sha256"):
            return str(m["checkpoint_sha256"])
    entries = []
    for p in sorted(ckpt_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ckpt_dir).as_posix()
        if rel == "checkpoint_manifest.json" or any(
            part.startswith(".") for part in p.relative_to(ckpt_dir).parts
        ):
            continue
        entries.append({"path": rel, "size": p.stat().st_size, "sha256": sha256_file(p)})
    return canonical_checkpoint_sha256(entries)


def init_stream_genesis(
    cfg: StreamConfig,
    *,
    genesis_checkpoint_dir: Optional[Union[str, Path]] = None,
    expected_checkpoint_sha256: Optional[str] = None,
    start_block: Optional[int] = None,
    r2_publisher: Optional[StreamR2Publisher] = None,
    offline: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap seq=0 genesis checkpoint, SQLite state DB, and stream/log.jsonl.

    If genesis_checkpoint_dir does not exist and model_scale == 'tiny', initializes a
    fresh tiny checkpoint automatically via init_checkpoint().
    """
    cfg.ensure_dirs()
    ckpt_dir = (
        Path(genesis_checkpoint_dir)
        if genesis_checkpoint_dir is not None
        else (cfg.checkpoints_dir / "seq_00000000")
    )
    if not ckpt_dir.is_dir() or not (
        (ckpt_dir / "model.safetensors").is_file()
        or (ckpt_dir / "model.safetensors.index.json").is_file()
    ):
        if cfg.model_scale == "tiny":
            init_checkpoint(
                scale="tiny",
                out_dir=ckpt_dir,
                seed=seed,
                dtype="bfloat16",
                offline=offline,
            )
        else:
            raise FileNotFoundError(
                f"Genesis checkpoint directory missing or incomplete: {ckpt_dir}. "
                f"Download {cfg.genesis_checkpoint_prefix} first."
            )

    actual_sha = _compute_local_checkpoint_sha256(ckpt_dir)
    if expected_checkpoint_sha256 and actual_sha != expected_checkpoint_sha256:
        raise ValueError(
            f"Genesis checkpoint SHA-256 mismatch: got {actual_sha}, "
            f"expected {expected_checkpoint_sha256}"
        )

    # Ensure checkpoint_manifest.json exists in genesis dir
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        model_cfg = get_config(cfg.model_scale)
        master = FP32MasterState.from_checkpoint(
            ckpt_dir,
            model_cfg,
            head_seq=0,
            head_hash=actual_sha,
            chunk_size=cfg.chunk_size,
            k=cfg.k,
        )
        entries = []
        total_bytes = 0
        for p in sorted(ckpt_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ckpt_dir).as_posix()
            if rel == "checkpoint_manifest.json":
                continue
            sz = p.stat().st_size
            entries.append({"path": rel, "size": sz, "sha256": sha256_file(p)})
            total_bytes += sz
        manifest = {
            "schema_version": 1,
            "seq": 0,
            "head_hash": actual_sha,
            "prefix": cfg.genesis_checkpoint_prefix,
            "checkpoint_sha256": actual_sha,
            "total_bytes": total_bytes,
            "file_count": len(entries),
            "files": entries,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        del master

    with StreamStateDB(cfg.state_db_path) as db:
        genesis = db.init_genesis(
            head_hash=actual_sha,
            checkpoint_prefix=cfg.genesis_checkpoint_prefix,
            checkpoint_sha256=actual_sha,
            model_scale=cfg.model_scale,
            chunk_size=cfg.chunk_size,
            k=cfg.k,
            start_block=start_block,
            local_checkpoint_dir=str(ckpt_dir.resolve()),
        )

    cfg.log_path.write_text(
        json.dumps(genesis, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    if r2_publisher is not None:
        r2_publisher.publish_latest_checkpoint(
            seq=0,
            prefix=cfg.genesis_checkpoint_prefix,
            checkpoint_sha256=actual_sha,
            head_hash=actual_sha,
        )
        prefix = cfg.genesis_checkpoint_prefix.rstrip("/")
        base_url = f"{cfg.r2_public_url.rstrip('/')}/{prefix}"
        r2_publisher.publish_log_and_head(
            cfg.log_path,
            head_seq=0,
            head_hash=actual_sha,
            latest_checkpoint_seq=0,
            last_reset_seq=None,
            last_reset_block=None,
            base_checkpoint={
                "prefix": prefix,
                "checkpoint_sha256": actual_sha,
                "manifest_url": f"{base_url}/checkpoint_manifest.json",
                "base_url": base_url,
            },
        )

    return genesis


def perform_stream_reset(
    cfg: StreamConfig,
    *,
    checkpoint_prefix: str,
    checkpoint_dir: Union[str, Path],
    reset_block: int,
    reason: str = "operator reset",
    expected_checkpoint_sha256: Optional[str] = None,
    r2_publisher: Optional[StreamR2Publisher] = None,
) -> dict[str, Any]:
    """Append a deterministic type='reset' entry to the hash-chained log and update R2 pointers.

    The validator process should be stopped before invoking this so the on-disk DB/log and
    in-memory FP32MasterState cannot diverge. On restart, recover_master_state() loads
    the reset checkpoint at the new seq and continues normally, dropping all commitments
    with block_number < reset_block.
    """
    cfg.ensure_dirs()
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir() or not (
        (ckpt_dir / "model.safetensors").is_file()
        or (ckpt_dir / "model.safetensors.index.json").is_file()
    ):
        raise FileNotFoundError(
            f"Reset checkpoint directory missing or incomplete: {ckpt_dir}"
        )

    actual_sha = _compute_local_checkpoint_sha256(ckpt_dir).lower()
    if expected_checkpoint_sha256 and actual_sha != str(expected_checkpoint_sha256).lower():
        raise ValueError(
            f"Reset checkpoint SHA-256 mismatch: got {actual_sha}, "
            f"expected {expected_checkpoint_sha256}"
        )

    with StreamStateDB(cfg.state_db_path) as db:
        prev_seq = db.get_head_seq()
        prev_head_hash = db.get_head_hash()
        if not prev_head_hash:
            raise RuntimeError(
                "State DB has no genesis head_hash; run stream-init-genesis first."
            )
        new_seq = prev_seq + 1
        new_head_hash = compute_reset_head_hash(prev_head_hash, actual_sha, int(reset_block))
        entry = db.record_reset(
            seq=new_seq,
            prev_head_hash=prev_head_hash,
            head_hash=new_head_hash,
            reset_block=int(reset_block),
            reason=str(reason),
            checkpoint_prefix=str(checkpoint_prefix),
            checkpoint_sha256=actual_sha,
            local_checkpoint_dir=str(ckpt_dir.resolve()),
            r2_public_url=cfg.r2_public_url,
        )
        reset_fields = db.get_log_head_reset_fields(r2_public_url=cfg.r2_public_url)

    with open(cfg.log_path, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(entry, separators=(",", ":")) + "\n")

    if r2_publisher is not None:
        r2_publisher.publish_latest_checkpoint(
            seq=new_seq,
            prefix=str(checkpoint_prefix),
            checkpoint_sha256=actual_sha,
            head_hash=new_head_hash,
        )
        r2_publisher.publish_log_and_head(
            cfg.log_path,
            head_seq=new_seq,
            head_hash=new_head_hash,
            latest_checkpoint_seq=new_seq,
            last_reset_seq=reset_fields["last_reset_seq"],
            last_reset_block=reset_fields["last_reset_block"],
            base_checkpoint=reset_fields["base_checkpoint"],
        )

    logger.info(
        "Recorded stream reset seq=%d reset_block=%d checkpoint=%s head=%s reason=%r",
        new_seq,
        int(reset_block),
        str(checkpoint_prefix).rstrip("/"),
        new_head_hash[:12],
        str(reason),
    )
    return entry


def recover_master_state(
    cfg: StreamConfig,
    db: StreamStateDB,
    *,
    device: str = "cpu",
) -> FP32MasterState:
    """Crash recovery per Section 6.4: load latest checkpoint C, replay C+1..head_seq, verify head_hash."""
    model_cfg = get_config(cfg.model_scale)
    head_seq = db.get_head_seq()
    expected_head_hash = db.get_head_hash()
    if not expected_head_hash:
        raise RuntimeError("State DB has no genesis head_hash; run stream-init-genesis first.")

    ckpt_seq = db.get_meta_int("last_checkpoint_seq", 0)
    ckpt_dir_str = db.get_meta("last_checkpoint_local_dir") or db.get_meta("genesis_local_dir")
    if not ckpt_dir_str or not Path(ckpt_dir_str).is_dir():
        ckpt_dir_str = str(cfg.checkpoints_dir / f"seq_{ckpt_seq:08d}")
    ckpt_dir = Path(ckpt_dir_str)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Recovery checkpoint directory not found: {ckpt_dir}")

    if ckpt_seq == 0:
        genesis = db.get_genesis()
        assert genesis is not None
        ckpt_head_hash = str(genesis["head_hash"])
    else:
        u = db.get_update(ckpt_seq)
        if u is None:
            raise RuntimeError(f"Checkpoint update row seq={ckpt_seq} missing from state DB")
        ckpt_head_hash = str(u["head_hash"])

    master = FP32MasterState.from_checkpoint(
        ckpt_dir,
        model_cfg,
        head_seq=ckpt_seq,
        head_hash=ckpt_head_hash,
        chunk_size=cfg.chunk_size,
        k=cfg.k,
        max_update_bytes=cfg.max_update_bytes,
        max_decompressed_bytes=cfg.effective_max_decompressed_bytes,
        max_total_entries=cfg.max_total_entries,
        device=device,
    )

    updates = db.list_updates(after_seq=ckpt_seq, up_to_seq=head_seq)
    if updates:
        def _resolve(entry: dict[str, Any]) -> Path:
            lp = entry.get("local_path")
            if lp and Path(lp).is_file():
                return Path(lp)
            fname = f"{int(entry['seq']):08d}_{str(entry['update_sha256'])[:16]}.teu"
            return cfg.updates_dir / fname

        def _resolve_ckpt(entry: dict[str, Any]) -> Path:
            lp = entry.get("local_path")
            if lp and Path(str(lp)).is_dir():
                return Path(str(lp))
            return cfg.checkpoints_dir / f"seq_{int(entry['seq']):08d}"

        master.replay_updates(
            updates,
            _resolve,
            verify_sha256=True,
            resolve_checkpoint_dir=_resolve_ckpt,
        )

    if master.head_seq != head_seq or master.head_hash != expected_head_hash:
        raise HashChainError(
            f"Recovery hash mismatch: master=(seq={master.head_seq}, hash={master.head_hash}) "
            f"!= db=(seq={head_seq}, hash={expected_head_hash})"
        )
    return master


class StreamApplyEngine:
    """Runs chain watching, parallel prefetching, serial apply, and bg checkpoint upload."""

    def __init__(
        self,
        cfg: StreamConfig,
        db: StreamStateDB,
        master: FP32MasterState,
        *,
        r2_publisher: Optional[StreamR2Publisher] = None,
        chain_client: Optional[Any] = None,
        download_fn: Optional[Callable[[str, Path, int], Path]] = None,
        max_download_attempts: int = 3,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.master = master
        self.r2_publisher = r2_publisher
        self.chain_client = chain_client
        self._download_fn = download_fn
        self.max_download_attempts = int(max_download_attempts)

        self.model_config = get_config(cfg.model_scale)
        self.schema = build_canonical_schema(
            self.model_config, chunk_size=cfg.chunk_size, k=cfg.k
        )
        self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(cfg.prefetch_workers)),
            thread_name_prefix="teu-prefetch",
        )
        self._ckpt_upload_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ckpt-upload",
        )
        # Single-worker ordered background publisher so R2 uploads never block the serial apply path
        # while strictly preserving update-before-log ordering.
        self._publish_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="r2-publish",
        )
        self._inflight_prefetch: set[tuple[int, int]] = set()
        self._prefetch_lock = threading.Lock()
        # Use persisted wall-clock timestamp so validator restarts never postpone hourly checkpoints
        last_ckpt_iso = db.get_meta("last_checkpoint_at_utc")
        if not last_ckpt_iso:
            gen = db.get_genesis()
            if gen is not None:
                last_ckpt_iso = gen.get("created_at_utc")
        parsed_ts = _parse_utc_timestamp(last_ckpt_iso)
        self._last_checkpoint_wall_ts = parsed_ts if parsed_ts is not None else time.time()
        self._last_checkpoint_seq = db.get_meta_int("last_checkpoint_seq", 0)
        # Latest checkpoint whose files are fully written locally (published in head metadata).
        self._completed_checkpoint_seq = self._last_checkpoint_seq
        self._bg_futures: list[concurrent.futures.Future] = []
        self.fragments = get_fragments(self.model_config)
        self.publish_fragments_metadata()

    def publish_fragments_metadata(self) -> None:
        if self.r2_publisher is None:
            return
        try:
            self.r2_publisher.publish_fragments_json(
                self.fragments.to_dict(
                    fragment_norm_cap_ratio=self.cfg.fragment_norm_cap_ratio,
                    fragment_enforce_block=self.cfg.fragment_enforce_block,
                )
            )
            self.publish_fragments_stats()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed publishing fragments metadata: %s", exc)

    def publish_fragments_stats(self) -> None:
        if self.r2_publisher is None:
            return
        try:
            after_seq = int(self.db.get_last_reset_seq() or 0)
            updates = self.db.list_updates(after_seq=after_seq)
            scores_by_seq = {int(s["seq"]): s for s in self.db.list_all_scores()}
            stats = build_fragments_stats(
                self.fragments,
                updates,
                scores_by_seq,
                after_seq=after_seq,
            )
            self.r2_publisher.publish_fragments_stats(stats)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed publishing fragments_stats.json: %s", exc)

    def _validate_fragment_policy(self, path: Path, block_number: int) -> tuple[Optional[Any], Optional[str]]:
        sparse_blk = self.cfg.sparse_enforce_block
        if sparse_blk is not None and int(block_number) >= int(sparse_blk):
            ok, reason, _stats = validate_teu2_sparse_full_model(
                path,
                self.model_config,
                chunk_size=self.cfg.sparse_chunk_size,
                max_k_per_chunk=self.cfg.sparse_max_k_per_chunk,
                min_tensor_coverage=self.cfg.sparse_min_tensor_coverage,
                max_update_bytes=self.cfg.max_update_bytes,
                max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
                max_total_entries=self.cfg.max_total_entries,
            )
            if not ok:
                return None, reason or "sparse_full_model_required_invalid_layout"
            return None, None

        frag = None
        try:
            frag = detect_teu2_fragment(
                path,
                self.model_config,
                max_update_bytes=self.cfg.max_update_bytes,
                max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
                max_total_entries=self.cfg.max_total_entries,
            )
        except Exception:  # noqa: BLE001
            frag = None
        enforce_blk = self.cfg.fragment_enforce_block
        if enforce_blk is not None and int(block_number) >= int(enforce_blk):
            if frag is None:
                with path.open("rb") as fh:
                    magic = fh.read(4)
                if magic == b"TEU1":
                    return None, "fragment_required_teu1_rejected"
                return None, "fragment_required_invalid_layout"
        return frag, None

    def shutdown(self, wait: bool = True) -> None:
        self._prefetch_pool.shutdown(wait=wait)
        self._publish_pool.shutdown(wait=wait)
        self._ckpt_upload_pool.shutdown(wait=wait)

    def _publish_applied_bg(
        self,
        archive_path: Path,
        public_key: str,
        log_bytes: bytes,
        head_seq: int,
        head_hash: str,
        latest_checkpoint_seq: int,
        last_reset_seq: Optional[int] = None,
        last_reset_block: Optional[int] = None,
        base_checkpoint: Optional[dict[str, Any]] = None,
        llms_version: Optional[str] = None,
        breaking_change_at: Optional[str] = None,
        current_run: Optional[str] = None,
    ) -> None:
        try:
            if self.r2_publisher is None:
                return
            t0 = time.monotonic()
            self.r2_publisher.publish_update_file(archive_path, public_key)
            self.r2_publisher.publish_log_bytes_and_head(
                log_bytes,
                head_seq=head_seq,
                head_hash=head_hash,
                latest_checkpoint_seq=latest_checkpoint_seq,
                last_reset_seq=last_reset_seq,
                last_reset_block=last_reset_block,
                base_checkpoint=base_checkpoint,
                llms_version=llms_version,
                breaking_change_at=breaking_change_at,
                current_run=current_run,
            )
            self.publish_fragments_stats()
            logger.info(
                "Published seq=%d to R2 in %.2fs", head_seq, time.monotonic() - t0
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background R2 publish failed for seq=%d: %s", head_seq, exc)

    def _publish_skips_bg(self, skips_log_path: Path) -> None:
        try:
            if self.r2_publisher is not None:
                self.r2_publisher.publish_skips_log(skips_log_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background R2 skips.jsonl publish failed: %s", exc)

    # --------------------------------------------------------- chain watcher
    def scan_chain_once(self) -> int:
        """Scan all finalized blocks from last_scanned_block + 1 to best_block - finality_lag."""
        if self.chain_client is None:
            return 0
        best_block = int(self.chain_client.current_block())
        target_block = best_block - int(self.cfg.finality_lag_blocks)
        last_scanned = self.db.get_last_scanned_block()
        if last_scanned is None:
            self.db.set_last_scanned_block(target_block)
            return 0
        if target_block <= last_scanned:
            return 0

        last_reset_block = self.db.get_last_reset_block()
        total_new = 0
        for blk in range(last_scanned + 1, target_block + 1):
            if last_reset_block is not None and blk < last_reset_block:
                # Drop commitments before the last reset_block while advancing scan cursor
                self.db.record_block_commitments(blk, [])
                continue
            commits = self.chain_client.scan_block(blk)
            rows = [
                {
                    "block_number": c.block_number,
                    "extrinsic_index": c.extrinsic_index,
                    "uid": c.uid,
                    "hotkey": c.hotkey,
                    "sha256_hex": c.sha256_hex,
                    "object_key": c.object_key,
                    "commit_timestamp_utc": c.commit_timestamp_utc,
                    "raw_payload": c.raw_payload,
                }
                for c in commits
                if last_reset_block is None or int(c.block_number) >= last_reset_block
            ]
            total_new += self.db.record_block_commitments(blk, rows)
        return total_new

    # ---------------------------------------------------- parallel prefetcher
    def _download_and_validate_one(self, row: dict[str, Any]) -> None:
        blk = int(row["block_number"])
        ext_idx = int(row["extrinsic_index"])
        key = (blk, ext_idx)
        staged = self.cfg.staging_dir / f"{blk}_{ext_idx}.teu"
        try:
            self.db.update_commitment_status(
                blk, ext_idx, "downloading", increment_attempts=True
            )
            download_max_bytes = max(self.schema.expected_file_size, int(self.cfg.max_update_bytes))
            if self._download_fn is not None:
                self._download_fn(str(row["object_key"]), staged, download_max_bytes)
            elif self.r2_publisher is not None:
                self.r2_publisher.download_submission(
                    str(row["object_key"]),
                    staged,
                    max_bytes=download_max_bytes,
                )
            else:
                # Local path fallback for offline/testing when object_key is a local path
                src = Path(str(row["object_key"]))
                if not src.is_file():
                    raise FileNotFoundError(f"Submission file not found: {src}")
                shutil.copy2(src, staged)

            actual_sha = sha256_file(staged)
            expected_sha = str(row["sha256_hex"]).lower()
            if actual_sha != expected_sha:
                staged.unlink(missing_ok=True)
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "rejected",
                    reject_reason=f"sha256_mismatch:{actual_sha[:16]}!={expected_sha[:16]}",
                )
                return

            try:
                validate_update_file(
                    staged,
                    self.model_config,
                    expected_chunk_size=self.cfg.chunk_size,
                    expected_k=self.cfg.k,
                    max_update_bytes=self.cfg.max_update_bytes,
                    max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
                    max_total_entries=self.cfg.max_total_entries,
                )
            except TEUValidationError as exc:
                staged.unlink(missing_ok=True)
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "rejected",
                    reject_reason=f"invalid_teu:{exc}",
                )
                return

            _frag, frag_reject = self._validate_fragment_policy(staged, blk)
            if frag_reject is not None:
                staged.unlink(missing_ok=True)
                self.db.record_skipped_commitment(
                    block_number=blk,
                    extrinsic_index=ext_idx,
                    uid=int(row["uid"]),
                    hotkey=str(row["hotkey"]),
                    sha256_hex=str(row["sha256_hex"]),
                    commit_timestamp_utc=str(row["commit_timestamp_utc"]),
                    reason=frag_reject,
                )
                return

            self.db.update_commitment_status(
                blk, ext_idx, "ready", staged_path=str(staged)
            )
        except ValueError as exc:
            # Oversized submission download (exceeds max_bytes): reject immediately without retrying
            if "max_bytes" in str(exc):
                staged.unlink(missing_ok=True)
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "rejected",
                    reject_reason=f"invalid_teu:{exc}",
                )
                return
            attempts = int(row.get("attempts", 0)) + 1
            if attempts >= self.max_download_attempts:
                staged.unlink(missing_ok=True)
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "rejected",
                    reject_reason=f"download_failed:{type(exc).__name__}:{exc}",
                )
            else:
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "pending",
                    reject_reason=f"retry:{type(exc).__name__}:{exc}",
                )
        except Exception as exc:  # noqa: BLE001
            attempts = int(row.get("attempts", 0)) + 1
            if attempts >= self.max_download_attempts:
                staged.unlink(missing_ok=True)
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "rejected",
                    reject_reason=f"download_failed:{type(exc).__name__}:{exc}",
                )
            else:
                self.db.update_commitment_status(
                    blk,
                    ext_idx,
                    "pending",
                    reject_reason=f"retry:{type(exc).__name__}:{exc}",
                )
        finally:
            with self._prefetch_lock:
                self._inflight_prefetch.discard(key)

    def dispatch_prefetch(self, *, wait: bool = False) -> int:
        """Schedule pending commitments for parallel download & validation.

        Skips prefetching commitments that violate per-hotkey spacing against the hotkey's
        last APPLIED block, and defers commitments shadowed by an earlier unapplied commitment
        from the same hotkey within min_hotkey_spacing_blocks until that earlier one resolves.
        """
        min_spacing = int(self.cfg.min_hotkey_spacing_blocks)
        last_reset_block = self.db.get_last_reset_block()
        unapplied = self.db.list_unapplied_commitments(limit=64)
        last_applied_cache: dict[str, Optional[int]] = {}
        earliest_pending_blk: dict[str, int] = {}
        futures: list[concurrent.futures.Future] = []

        for row in unapplied:
            blk = int(row["block_number"])
            ext_idx = int(row["extrinsic_index"])
            hk = str(row["hotkey"])
            status = str(row["status"])

            if last_reset_block is not None and blk < last_reset_block:
                # Guaranteed skip in apply_next_ready(): never download pre-reset commits
                continue

            if min_spacing > 0:
                if hk not in last_applied_cache:
                    last_applied_cache[hk] = self.db.get_last_applied_block_for_hotkey(hk)
                prev_applied = last_applied_cache[hk]
                if prev_applied is not None and (blk - prev_applied) < min_spacing:
                    # Guaranteed skip in apply_next_ready(): never download
                    continue
                prev_unapplied = earliest_pending_blk.get(hk)
                if prev_unapplied is not None and (blk - prev_unapplied) < min_spacing:
                    # Wait for earlier unapplied commit from this hotkey to apply or reject
                    continue
                earliest_pending_blk[hk] = blk

            if status != "pending":
                continue

            key = (blk, ext_idx)
            with self._prefetch_lock:
                if key in self._inflight_prefetch:
                    continue
                self._inflight_prefetch.add(key)
            futures.append(self._prefetch_pool.submit(self._download_and_validate_one, row))
        if wait and futures:
            concurrent.futures.wait(futures)
        return len(futures)

    # --------------------------------------------------------- serial applier
    def _should_checkpoint_snap(self, next_seq: int) -> bool:
        elapsed = time.time() - self._last_checkpoint_wall_ts
        if self.cfg.checkpoint_interval_seconds > 0 and elapsed >= self.cfg.checkpoint_interval_seconds:
            return True
        if (
            self.cfg.checkpoint_max_updates is not None
            and (next_seq - self._last_checkpoint_seq) >= int(self.cfg.checkpoint_max_updates)
        ):
            return True
        return False

    def _write_checkpoint_bg(
        self,
        snapshot: dict[str, Any],
        ckpt_dir: Path,
        seq: int,
        head_hash: str,
        prefix: str,
    ) -> None:
        """Write a checkpoint from a host-memory snapshot, then upload it. Runs off the apply path."""
        tmp_dir = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
        try:
            t0 = time.monotonic()
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            manifest = self.master.export_bf16_checkpoint(
                tmp_dir,
                seq=seq,
                prefix=prefix,
                max_shard_size=self.cfg.max_shard_size,
                state_snapshot=snapshot,
                head_hash=head_hash,
            )
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
            self.db.update_checkpoint_info(
                seq,
                checkpoint_prefix=prefix,
                checkpoint_sha256=str(manifest["checkpoint_sha256"]),
                local_dir=str(ckpt_dir.resolve()),
            )
            self._completed_checkpoint_seq = max(int(self._completed_checkpoint_seq), int(seq))
            logger.info(
                "Background checkpoint seq=%d written in %.1fs sha=%s",
                seq,
                time.monotonic() - t0,
                str(manifest["checkpoint_sha256"])[:12],
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Background checkpoint write failed for seq=%d: %s", seq, exc)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return
        finally:
            snapshot.clear()
        self._upload_checkpoint_bg(ckpt_dir, seq, head_hash)

    def _upload_checkpoint_bg(self, ckpt_dir: Path, seq: int, head_hash: str) -> None:
        try:
            if self.r2_publisher is not None:
                self.r2_publisher.publish_checkpoint_dir(
                    ckpt_dir, seq=seq, head_hash=head_hash
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background checkpoint upload failed for seq=%d: %s", seq, exc)

    def apply_next_ready(self, *, force_checkpoint_snap: bool = False) -> Optional[dict[str, Any]]:
        """Process the next commitment in strict (block_number, extrinsic_index) order.

        Returns the applied log entry dict, or None if the head of the queue is not ready yet.
        """
        while True:
            nxt = self.db.get_next_unapplied_commitment()
            if nxt is None:
                return None

            blk = int(nxt["block_number"])
            ext_idx = int(nxt["extrinsic_index"])
            status = str(nxt["status"])

            if status == "rejected":
                # Mark as skipped so cursor advances without incrementing head_seq
                self.db.update_commitment_status(blk, ext_idx, "skipped")
                continue

            last_reset_block = self.db.get_last_reset_block()
            if last_reset_block is not None and blk < last_reset_block:
                staged_str = nxt.get("staged_path")
                if staged_str:
                    Path(str(staged_str)).unlink(missing_ok=True)
                hotkey = str(nxt["hotkey"])
                skip_rec = self.db.record_skipped_commitment(
                    block_number=blk,
                    extrinsic_index=ext_idx,
                    uid=int(nxt["uid"]),
                    hotkey=hotkey,
                    commit_timestamp_utc=str(nxt["commit_timestamp_utc"]),
                    sha256_hex=str(nxt["sha256_hex"]).lower(),
                    reason="before_reset_block",
                )
                with open(self.cfg.skips_log_path, "a", encoding="utf-8") as sf:
                    sf.write(json.dumps(skip_rec, separators=(",", ":")) + "\n")
                if self.r2_publisher is not None:
                    self._publish_pool.submit(self._publish_skips_bg, self.cfg.skips_log_path)
                logger.info(
                    "Skipped uid=%d hotkey=%s block=%d:%d reason=before_reset_block last_reset_block=%d",
                    skip_rec["uid"],
                    hotkey[:8],
                    blk,
                    ext_idx,
                    last_reset_block,
                )
                continue

            min_spacing = int(self.cfg.min_hotkey_spacing_blocks)
            if min_spacing > 0:
                hotkey = str(nxt["hotkey"])
                prev_applied = self.db.get_last_applied_block_for_hotkey(hotkey)
                if prev_applied is not None and (blk - prev_applied) < min_spacing:
                    staged_str = nxt.get("staged_path")
                    if staged_str:
                        Path(str(staged_str)).unlink(missing_ok=True)
                    skip_rec = self.db.record_skipped_commitment(
                        block_number=blk,
                        extrinsic_index=ext_idx,
                        uid=int(nxt["uid"]),
                        hotkey=hotkey,
                        commit_timestamp_utc=str(nxt["commit_timestamp_utc"]),
                        sha256_hex=str(nxt["sha256_hex"]).lower(),
                        reason="hotkey_spacing",
                        prev_applied_block=prev_applied,
                        min_spacing_blocks=min_spacing,
                    )
                    with open(self.cfg.skips_log_path, "a", encoding="utf-8") as sf:
                        sf.write(json.dumps(skip_rec, separators=(",", ":")) + "\n")
                    if self.r2_publisher is not None:
                        self._publish_pool.submit(self._publish_skips_bg, self.cfg.skips_log_path)
                    logger.info(
                        "Skipped uid=%d hotkey=%s block=%d:%d reason=hotkey_spacing prev_applied=%d min_spacing=%d",
                        skip_rec["uid"],
                        hotkey[:8],
                        blk,
                        ext_idx,
                        prev_applied,
                        min_spacing,
                    )
                    continue

            if status != "ready":
                # Still pending or downloading — strict ordering requires waiting
                return None

            staged = Path(str(nxt["staged_path"]))
            if not staged.is_file():
                logger.warning(
                    "Staged file missing for commitment (%d, %d) (%s); re-queuing for R2 re-download and SHA-256 verification",
                    blk,
                    ext_idx,
                    staged,
                )
                self.db.requeue_missing_staged_commitment(blk, ext_idx)
                return None

            t_start = time.monotonic()
            next_seq = self.master.head_seq + 1
            prev_head_hash = self.master.head_hash
            update_sha = str(nxt["sha256_hex"]).lower()
            do_snap = bool(force_checkpoint_snap or self._should_checkpoint_snap(next_seq))

            # Read base_head_seq hint from header (works for TEU1 and TEU2)
            hdr = read_update_header(
                staged,
                max_update_bytes=self.cfg.max_update_bytes,
                max_decompressed_bytes=self.cfg.effective_max_decompressed_bytes,
            )
            base_head_seq = int(hdr.base_head_seq)

            applied_frag, frag_reject = self._validate_fragment_policy(staged, blk)
            if frag_reject is not None:
                staged.unlink(missing_ok=True)
                self.db.record_skipped_commitment(
                    block_number=blk,
                    extrinsic_index=ext_idx,
                    uid=int(nxt["uid"]),
                    hotkey=str(nxt["hotkey"]),
                    sha256_hex=str(nxt["sha256_hex"]),
                    commit_timestamp_utc=str(nxt["commit_timestamp_utc"]),
                    reason=frag_reject,
                )
                return None

            t_apply0 = time.monotonic()
            tensor_scales_hex, new_head_hash = self.master.apply_update(
                staged,
                update_sha,
                norm_cap_ratio=self.cfg.norm_cap_ratio,
                norm_cap_floor=self.cfg.norm_cap_floor,
                fragment_norm_cap_ratio=self.cfg.fragment_norm_cap_ratio,
                checkpoint_snap=do_snap,
            )
            apply_s = time.monotonic() - t_apply0

            public_key = stream_update_public_key(next_seq, update_sha)
            archive_path = self.cfg.updates_dir / f"{next_seq:08d}_{update_sha[:16]}.teu"
            if archive_path.exists():
                archive_path.unlink()
            try:
                os.link(str(staged), str(archive_path))
            except OSError:
                shutil.copy2(str(staged), str(archive_path))

            ckpt_prefix: Optional[str] = None
            ckpt_sha: Optional[str] = None
            ckpt_local_dir: Optional[str] = None

            snap_job: Optional[tuple[dict[str, Any], Path, str]] = None
            if do_snap:
                # Copy the snapped master to host memory now; the bf16 shard write (~70 GB)
                # and hashing happen in the background so the next update can be applied.
                ckpt_prefix = stream_checkpoint_prefix(next_seq)
                ckpt_dir = self.cfg.checkpoints_dir / f"seq_{next_seq:08d}"
                snapshot = self.master.snapshot_state_for_checkpoint()
                ckpt_sha = None
                ckpt_local_dir = None
                self._last_checkpoint_wall_ts = time.time()
                self._last_checkpoint_seq = next_seq
                snap_job = (snapshot, ckpt_dir, ckpt_prefix)

            entry = self.db.record_applied_update(
                seq=next_seq,
                prev_head_hash=prev_head_hash,
                head_hash=new_head_hash,
                uid=int(nxt["uid"]),
                hotkey=str(nxt["hotkey"]),
                block_number=blk,
                extrinsic_index=ext_idx,
                commit_timestamp_utc=str(nxt["commit_timestamp_utc"]),
                update_sha256=update_sha,
                public_key=public_key,
                local_path=str(archive_path.resolve()),
                base_head_seq=base_head_seq,
                norm_cap_ratio=(
                    self.cfg.fragment_norm_cap_ratio
                    if applied_frag is not None
                    else self.cfg.norm_cap_ratio
                ),
                tensor_scales_hex=tensor_scales_hex,
                checkpoint_snap=do_snap,
                checkpoint_prefix=ckpt_prefix,
                checkpoint_sha256=ckpt_sha,
                checkpoint_local_dir=ckpt_local_dir,
                fragment_id=applied_frag.fragment_id if applied_frag is not None else None,
                fragment_name=applied_frag.name if applied_frag is not None else None,
                defer_checkpoint_meta=snap_job is not None,
            )

            staged.unlink(missing_ok=True)

            if snap_job is not None:
                snapshot, ckpt_dir, ckpt_prefix = snap_job
                fut = self._ckpt_upload_pool.submit(
                    self._write_checkpoint_bg, snapshot, ckpt_dir, next_seq, new_head_hash, ckpt_prefix
                )
                self._bg_futures.append(fut)

            with open(self.cfg.log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(entry, separators=(",", ":")) + "\n")

            # Upload verified .teu BEFORE updating public log.jsonl in ordered background worker
            # so R2 latency never blocks the next serial apply.
            if self.r2_publisher is not None:
                log_snapshot = self.cfg.log_path.read_bytes()
                reset_fields = self.db.get_log_head_reset_fields(
                    r2_public_url=self.cfg.r2_public_url
                )
                self._publish_pool.submit(
                    self._publish_applied_bg,
                    archive_path,
                    public_key,
                    log_snapshot,
                    next_seq,
                    new_head_hash,
                    self._completed_checkpoint_seq,
                    reset_fields["last_reset_seq"],
                    reset_fields["last_reset_block"],
                    reset_fields["base_checkpoint"],
                    reset_fields.get("llms_version"),
                    reset_fields.get("breaking_change_at"),
                    reset_fields.get("current_run"),
                )

            total_s = time.monotonic() - t_start
            logger.info(
                "Applied seq=%d uid=%d block=%d:%d capped=%d snap=%s apply_s=%.2f total_s=%.2f head=%s",
                next_seq,
                entry["uid"],
                blk,
                ext_idx,
                entry["norm_capped_count"],
                do_snap,
                apply_s,
                total_s,
                new_head_hash[:12],
            )
            return entry

    def step_once(
        self, *, wait_prefetch: bool = False, max_apply: Optional[int] = None
    ) -> list[dict[str, Any]]:
        """Run one scan -> prefetch -> apply cycle (optionally bounded to max_apply updates)."""
        self.scan_chain_once()
        self.dispatch_prefetch(wait=wait_prefetch)
        applied: list[dict[str, Any]] = []
        while True:
            if max_apply is not None and len(applied) >= int(max_apply):
                break
            entry = self.apply_next_ready()
            if entry is None:
                break
            applied.append(entry)
        # Re-dispatch in case a rejected or skipped commit unblocked a deferred same-hotkey commit
        self.dispatch_prefetch(wait=wait_prefetch)
        return applied
