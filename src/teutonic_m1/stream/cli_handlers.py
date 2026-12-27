"""CLI subparser registration and handlers for `stream-*` commands."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from teutonic_m1.dashboard.live import SiteDashboardPublisher
from teutonic_m1.model.config import get_config
from teutonic_m1.storage.r2 import (
    DEFAULT_R2_PUBLIC_URL,
    R2ArtifactStore,
    R2Config,
    R2SubmissionsStore,
)
from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    perform_stream_reset,
    recover_master_state,
)
from teutonic_m1.stream.chain import StreamChainClient
from teutonic_m1.stream.config import (
    DEFAULT_CHECKPOINT_INTERVAL_SECONDS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CUTOVER_GUARD_BLOCKS,
    DEFAULT_DASHBOARD_INTERVAL_SECONDS,
    DEFAULT_EVAL_SEQ_LEN,
    DEFAULT_EVAL_SEQS,
    DEFAULT_FINALITY_LAG_BLOCKS,
    DEFAULT_HALF_LIFE_HOURS,
    DEFAULT_PAY_HALF_LIFE_BLOCKS,
    DEFAULT_MAX_TOTAL_ENTRIES,
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_MIN_HOTKEY_SPACING_BLOCKS,
    DEFAULT_MINER_INTERVAL_SECONDS,
    DEFAULT_NORM_CAP_FLOOR,
    DEFAULT_NORM_CAP_RATIO,
    DEFAULT_NUM_SCORERS,
    DEFAULT_PRESIGNED_REFRESH_SECONDS,
    DEFAULT_SEED_DELAY_BLOCKS,
    DEFAULT_TEU2_DTYPE,
    DEFAULT_TOP_K,
    DEFAULT_WEIGHTS_ACCUM_INTERVAL_SECONDS,
    DEFAULT_WEIGHTS_CLOSE_MARGIN_BLOCKS,
    DEFAULT_WEIGHTS_INTERVAL_SECONDS,
    DEFAULT_WEIGHTS_RETRY_SECONDS,
    DEFAULT_ZSTD_LEVEL,
    GENESIS_CHECKPOINT_PREFIX,
    GENESIS_CHECKPOINT_SHA256,
    StreamConfig,
)
from teutonic_m1.stream.dashboard import StreamDashboardPublisher
from teutonic_m1.stream.llms import SiteLlmsPublisher, render_llms_txt
from teutonic_m1.stream.master import load_safetensors_as_fp32
from teutonic_m1.stream.miner import StreamMiner
from teutonic_m1.stream.r2_stream import StreamR2Client, StreamR2Publisher
from teutonic_m1.stream.scorer import StreamScorerWorker
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import SingleSignerGuard, StreamWeightSetter
from teutonic_m1.stream.wire import build_canonical_schema, encode_sparse_delta, encode_teu2

logger = logging.getLogger(__name__)


def _build_r2_publisher(args: argparse.Namespace) -> Optional[StreamR2Publisher]:
    pub_store: Optional[R2ArtifactStore] = None
    sub_store: Optional[R2SubmissionsStore] = None
    r2_env = getattr(args, "r2_env", None)
    sub_env = getattr(args, "submissions_r2_env", None)

    pub_cfg = R2Config.from_env(r2_env)
    if pub_cfg.endpoint_url and pub_cfg.access_key_id and pub_cfg.secret_access_key:
        pub_store = R2ArtifactStore(pub_cfg)

    sub_cfg = R2Config.from_submissions_env(sub_env or r2_env)
    if sub_cfg.endpoint_url and sub_cfg.access_key_id and sub_cfg.secret_access_key:
        sub_store = R2SubmissionsStore(sub_cfg)

    if pub_store is None and sub_store is None:
        return None
    return StreamR2Publisher(public_store=pub_store, submissions_store=sub_store)


# ---------------------------------------------------------------------------
# Miner `stream-*` subcommands
# ---------------------------------------------------------------------------

def register_miner_stream_subparsers(sub: Any) -> None:
    p_sync = sub.add_parser(
        "stream-sync",
        help="Sync local checkpoint + replay stream/log.jsonl to current head",
    )
    p_sync.add_argument("--work-dir", type=Path, default=Path("./stream_miner_work"))
    p_sync.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_sync.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_sync.add_argument("--k", type=int, default=DEFAULT_TOP_K)

    p_run = sub.add_parser(
        "stream-run",
        help="Run the continuous async streaming reference miner loop",
    )
    p_run.add_argument("--work-dir", type=Path, default=Path("./stream_miner_work"))
    p_run.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_run.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_run.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_run.add_argument("--format", dest="update_format", default="teu2", choices=["teu2", "teu1"])
    p_run.add_argument("--max-update-bytes", type=int, default=DEFAULT_MAX_UPDATE_BYTES)
    p_run.add_argument(
        "--teu2-dtype",
        default=DEFAULT_TEU2_DTYPE,
        choices=["auto", "int8", "fp16", "bf16", "int8-block", "int4-block"],
    )
    p_run.add_argument("--zstd-level", type=int, default=DEFAULT_ZSTD_LEVEL)
    p_run.add_argument("--uid", type=int, default=None)
    p_run.add_argument("--key-uri", default=None, help="Ed25519 hotkey seed/mnemonic/URI")
    p_run.add_argument("--keyfile", default=None, help="Path to Bittensor Ed25519 hotkey JSON")
    p_run.add_argument("--commit-key-uri", default=None, help="Optional coldkey/funding URI for set_commitment_to")
    p_run.add_argument("--commit-keyfile", default=None, help="Optional coldkey/funding keyfile for set_commitment_to")
    p_run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_run.add_argument("--lr", type=float, default=1e-4)
    p_run.add_argument("--weight-decay", type=float, default=0.01)
    p_run.add_argument("--local-steps", type=int, default=8)
    p_run.add_argument("--seq-len", type=int, default=DEFAULT_EVAL_SEQ_LEN)
    p_run.add_argument("--batch-size", type=int, default=1)
    p_run.add_argument("--gradient-checkpointing", action="store_true")
    p_run.add_argument("--max-burn-tao", type=float, default=1.0)
    p_run.add_argument("--min-interval-seconds", type=float, default=DEFAULT_MINER_INTERVAL_SECONDS)
    p_run.add_argument(
        "--min-hotkey-spacing-blocks",
        type=int,
        default=DEFAULT_MIN_HOTKEY_SPACING_BLOCKS,
        help="Minimum blocks to wait after own previous commit before starting the next round (default: 25)",
    )
    p_run.add_argument("--max-rounds", type=int, default=None)
    p_run.add_argument("--offline", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_enc = sub.add_parser(
        "stream-encode",
        help="Encode a delta checkpoint directory (or trained - base) into a .teu sparse delta file",
    )
    p_enc.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_enc.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_enc.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_enc.add_argument("--format", dest="update_format", default="sparse-10pct", choices=["sparse-10pct", "teu2", "teu1"])
    p_enc.add_argument("--max-k-per-chunk", type=int, default=408, help="Max active entries per 4096-element chunk for sparse-10pct")
    p_enc.add_argument("--max-update-bytes", type=int, default=DEFAULT_MAX_UPDATE_BYTES)
    p_enc.add_argument(
        "--teu2-dtype",
        default=DEFAULT_TEU2_DTYPE,
        choices=["auto", "int8", "fp16", "bf16", "int8-block", "int4-block"],
    )
    p_enc.add_argument("--zstd-level", type=int, default=DEFAULT_ZSTD_LEVEL)
    p_enc.add_argument("--delta-dir", type=Path, default=None, help="Safetensors dir containing delta tensors directly")
    p_enc.add_argument("--base-dir", type=Path, default=None, help="Base checkpoint dir (for trained - base)")
    p_enc.add_argument("--trained-dir", type=Path, default=None, help="Trained checkpoint dir (for trained - base)")
    p_enc.add_argument("--base-head-seq", type=int, default=0)
    p_enc.add_argument("--out", type=Path, required=True, help="Output .teu file path")
    p_enc.add_argument("--fragment", default=None, help="Fragment id or name from fragments_v1 (produces dense single-fragment TEU2)")
    p_enc.add_argument("--scale-block", type=int, default=None, help="Quantization block size (default: 64 for int4-block)")
    p_enc.add_argument("--encode-device", default=None, help="Device for GPU int4 quantization (default: cuda if available)")

    p_diloco = sub.add_parser(
        "stream-diloco",
        help="Run the GPU-accelerated Streaming-DiLoCo fragment reference miner loop (Run 2+)",
    )
    p_diloco.add_argument("--work-dir", type=Path, default=Path("./stream_miner_work"))
    p_diloco.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_diloco.add_argument("--fragment", default="auto", help="Fragment id/name or auto (stalest from fragments_stats.json)")
    p_diloco.add_argument("--teu2-dtype", default="int4-block", choices=["int4-block", "int8-block", "int8", "fp16", "bf16"])
    p_diloco.add_argument("--scale-block", type=int, default=64)
    p_diloco.add_argument("--zstd-level", type=int, default=DEFAULT_ZSTD_LEVEL)
    p_diloco.add_argument("--zstd-threads", type=int, default=-1)
    p_diloco.add_argument("--max-update-bytes", type=int, default=DEFAULT_MAX_UPDATE_BYTES)
    p_diloco.add_argument("--uid", type=int, default=None)
    p_diloco.add_argument("--key-uri", default=None, help="Ed25519 hotkey seed/mnemonic/URI")
    p_diloco.add_argument("--keyfile", default=None, help="Path to Bittensor Ed25519 hotkey JSON")
    p_diloco.add_argument("--commit-key-uri", default=None, help="Coldkey URI for set_commitment_to")
    p_diloco.add_argument("--commit-keyfile", default=None, help="Coldkey keyfile for set_commitment_to")
    p_diloco.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_diloco.add_argument("--encode-device", default=None, help="Device for GPU int4 quantization (default: cuda)")
    p_diloco.add_argument("--inner-steps", type=int, default=100, help="H inner AdamW steps per round")
    p_diloco.add_argument("--inner-lr", type=float, default=1.5e-4)
    p_diloco.add_argument("--warmup-steps", type=int, default=10)
    p_diloco.add_argument("--weight-decay", type=float, default=0.1)
    p_diloco.add_argument("--grad-clip", type=float, default=1.0)
    p_diloco.add_argument("--batch-size", type=int, default=1)
    p_diloco.add_argument("--grad-accum", type=int, default=1)
    p_diloco.add_argument("--seq-len", type=int, default=DEFAULT_EVAL_SEQ_LEN)
    p_diloco.add_argument("--gradient-checkpointing", action="store_true")
    p_diloco.add_argument("--outer-lr", type=float, default=1.0, help="Miner-side DiLoCo outer learning rate")
    p_diloco.add_argument("--outer-momentum", type=float, default=0.0, help="Miner-side Nesterov outer momentum (per fragment)")
    p_diloco.add_argument("--max-burn-tao", type=float, default=1.0)
    p_diloco.add_argument("--min-interval-seconds", type=float, default=DEFAULT_MINER_INTERVAL_SECONDS)
    p_diloco.add_argument("--min-hotkey-spacing-blocks", type=int, default=DEFAULT_MIN_HOTKEY_SPACING_BLOCKS)
    p_diloco.add_argument("--max-rounds", type=int, default=None)
    p_diloco.add_argument("--offline", action="store_true")
    p_diloco.add_argument("--dry-run", action="store_true")

    p_leval = sub.add_parser(
        "local-eval",
        help="Evaluate current head (and optional candidate .teu) on validator-matching seeded 32x2048 batches",
    )
    p_leval.add_argument("--work-dir", type=Path, default=Path("./stream_miner_work"))
    p_leval.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_leval.add_argument("--candidate-teu", type=Path, default=None, help="Optional candidate .teu update to score against head")
    p_leval.add_argument("--seed", type=int, default=42)
    p_leval.add_argument("--seq", type=int, default=1)
    p_leval.add_argument("--batch-idx", type=int, default=0)
    p_leval.add_argument("--eval-seqs", type=int, default=DEFAULT_EVAL_SEQS)
    p_leval.add_argument("--eval-seq-len", type=int, default=DEFAULT_EVAL_SEQ_LEN)
    p_leval.add_argument("--eval-batch-size", type=int, default=1)
    p_leval.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_leval.add_argument("--offline", action="store_true")


def handle_miner_stream_cmd(
    args: argparse.Namespace,
    *,
    load_keypair_fn: Callable[..., Any],
    load_ed25519_fn: Callable[..., Any],
) -> Optional[int]:
    if args.cmd == "local-eval":
        from teutonic_m1.stream.diloco_miner import run_local_eval
        res = run_local_eval(
            work_dir=args.work_dir,
            model_scale=args.scale,
            r2_public_url=getattr(args, "r2_base_url", DEFAULT_R2_PUBLIC_URL),
            candidate_teu=args.candidate_teu,
            seed=args.seed,
            seq=args.seq,
            batch_idx=args.batch_idx,
            eval_seqs=args.eval_seqs,
            eval_seq_len=args.eval_seq_len,
            eval_batch_size=args.eval_batch_size,
            device=args.device,
            offline=args.offline,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "stream-diloco":
        from teutonic_m1.stream.diloco_miner import DilocoMiner
        r2_client = StreamR2Client(getattr(args, "r2_base_url", DEFAULT_R2_PUBLIC_URL))
        keypair = None
        ed_key = None
        commit_kp = None
        chain_client = None
        if args.key_uri or args.keyfile:
            keypair = load_keypair_fn(key_uri=args.key_uri, keyfile=args.keyfile)
            ed_key = load_ed25519_fn(key_uri=args.key_uri, keyfile=args.keyfile)
        if args.commit_key_uri or args.commit_keyfile:
            commit_kp = load_keypair_fn(key_uri=args.commit_key_uri, keyfile=args.commit_keyfile)
        if keypair is not None and not args.offline:
            chain_client = StreamChainClient(
                ws_url=args.ws_url,
                netuid=args.netuid,
                mecid=args.mecid,
                channel=args.channel,
            )
        miner = DilocoMiner(
            work_dir=args.work_dir,
            model_scale=args.scale,
            r2_client=r2_client,
            chain_client=chain_client,
            keypair=keypair,
            ed25519_key=ed_key,
            commit_keypair=commit_kp,
            uid=args.uid,
            device=args.device,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            gradient_checkpointing=args.gradient_checkpointing,
            max_burn_tao=args.max_burn_tao,
            min_interval_seconds=args.min_interval_seconds,
            min_hotkey_spacing_blocks=args.min_hotkey_spacing_blocks,
            max_update_bytes=args.max_update_bytes,
            zstd_level=args.zstd_level,
            offline=args.offline,
            fragment=args.fragment,
            teu2_dtype=args.teu2_dtype,
            scale_block=args.scale_block,
            inner_steps=args.inner_steps,
            inner_lr=args.inner_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            grad_accum=args.grad_accum,
            outer_lr=args.outer_lr,
            outer_momentum=args.outer_momentum,
            encode_device=args.encode_device,
            zstd_threads=args.zstd_threads,
        )
        try:
            miner.run_diloco_loop(max_rounds=args.max_rounds, dry_run=args.dry_run)
        finally:
            if chain_client is not None:
                chain_client.close()
        return 0

    if args.cmd == "stream-sync":
        r2_client = StreamR2Client(getattr(args, "r2_base_url", DEFAULT_R2_PUBLIC_URL))
        miner = StreamMiner(
            work_dir=args.work_dir,
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            r2_client=r2_client,
        )
        master = miner.sync_from_r2()
        print(
            json.dumps(
                {
                    "head_seq": master.head_seq,
                    "head_hash": master.head_hash,
                    "work_dir": str(args.work_dir.resolve()),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "stream-encode":
        model_cfg = get_config(args.scale)
        if args.delta_dir is not None:
            delta_state = load_safetensors_as_fp32(args.delta_dir, model_cfg)
        elif args.base_dir is not None and args.trained_dir is not None:
            base_state = load_safetensors_as_fp32(args.base_dir, model_cfg)
            trained_state = load_safetensors_as_fp32(args.trained_dir, model_cfg)
            delta_state = {name: trained_state[name] - base_state[name] for name in base_state}
            del base_state, trained_state
        else:
            raise SystemExit("Provide either --delta-dir OR both --base-dir and --trained-dir")

        if args.update_format == "sparse-10pct":
            from teutonic_m1.stream.teu2 import encode_sparse_bitmap_teu2
            sha_hex, _, stats = encode_sparse_bitmap_teu2(
                delta_state,
                model_cfg,
                args.out,
                chunk_size=args.chunk_size,
                max_k_per_chunk=getattr(args, "max_k_per_chunk", 408),
                zstd_level=min(args.zstd_level, 3),
                base_head_seq=args.base_head_seq,
                max_update_bytes=args.max_update_bytes,
                return_reconstructed=False,
            )
            out_info = dict(stats)
            out_info["out"] = str(args.out.resolve())
            out_info["sha256"] = sha_hex
            out_info["bytes"] = args.out.stat().st_size
            out_info["base_head_seq"] = args.base_head_seq
        elif args.update_format == "teu2" and getattr(args, "fragment", None) is not None:
            from teutonic_m1.stream.teu2 import encode_fragment_teu2
            out_info = encode_fragment_teu2(
                delta_state,
                args.fragment,
                model_cfg,
                args.out,
                base_head_seq=args.base_head_seq,
                dtype=args.teu2_dtype if args.teu2_dtype != "auto" else "int4-block",
                scale_block=getattr(args, "scale_block", None),
                zstd_level=args.zstd_level,
                encode_device=getattr(args, "encode_device", None),
                max_update_bytes=args.max_update_bytes,
            )
            out_info["out"] = str(args.out.resolve())
        elif args.update_format == "teu2":
            sha_hex, _ = encode_teu2(
                delta_state,
                model_cfg,
                args.out,
                max_update_bytes=args.max_update_bytes,
                dtype=args.teu2_dtype,
                zstd_level=args.zstd_level,
                base_head_seq=args.base_head_seq,
                return_reconstructed=False,
            )
            out_info = {
                "format": "teu2",
                "out": str(args.out.resolve()),
                "sha256": sha_hex,
                "bytes": args.out.stat().st_size,
                "max_update_bytes": int(args.max_update_bytes),
                "teu2_dtype": args.teu2_dtype,
                "zstd_level": int(args.zstd_level),
                "base_head_seq": args.base_head_seq,
            }
        else:
            sha_hex, _ = encode_sparse_delta(
                delta_state,
                model_cfg,
                args.out,
                chunk_size=args.chunk_size,
                k=args.k,
                base_head_seq=args.base_head_seq,
                return_reconstructed=False,
            )
            schema = build_canonical_schema(model_cfg, chunk_size=args.chunk_size, k=args.k)
            out_info = {
                "format": "teu1",
                "out": str(args.out.resolve()),
                "sha256": sha_hex,
                "bytes": args.out.stat().st_size,
                "expected_bytes": schema.expected_file_size,
                "base_head_seq": args.base_head_seq,
            }
        print(json.dumps(out_info, indent=2, sort_keys=True))
        return 0

    if args.cmd == "stream-run":
        r2_client = StreamR2Client(getattr(args, "r2_base_url", DEFAULT_R2_PUBLIC_URL))
        chain_client = StreamChainClient(
            ws_url=args.ws_url,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
        )
        kp = load_keypair_fn(args.key_uri, args.keyfile, ed25519=True) if (args.key_uri or args.keyfile) else None
        commit_kp = (
            load_keypair_fn(args.commit_key_uri, args.commit_keyfile, ed25519=False)
            if (args.commit_key_uri or args.commit_keyfile)
            else None
        )
        ed_key = load_ed25519_fn(args.key_uri, args.keyfile) if (args.key_uri or args.keyfile) else None
        miner = StreamMiner(
            work_dir=args.work_dir,
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            update_format=args.update_format,
            max_update_bytes=args.max_update_bytes,
            teu2_dtype=args.teu2_dtype,
            zstd_level=args.zstd_level,
            r2_client=r2_client,
            chain_client=chain_client,
            keypair=kp,
            commit_keypair=commit_kp,
            ed25519_key=ed_key,
            uid=args.uid,
            device=args.device,
            lr=args.lr,
            weight_decay=args.weight_decay,
            local_steps=args.local_steps,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            gradient_checkpointing=args.gradient_checkpointing,
            max_burn_tao=args.max_burn_tao,
            min_interval_seconds=args.min_interval_seconds,
            min_hotkey_spacing_blocks=args.min_hotkey_spacing_blocks,
            offline=args.offline,
        )
        try:
            miner.run_loop(max_rounds=args.max_rounds, dry_run=args.dry_run)
        finally:
            chain_client.close()
        return 0

    return None


# ---------------------------------------------------------------------------
# Validator `stream-*` subcommands
# ---------------------------------------------------------------------------

def register_validator_stream_subparsers(sub: Any) -> None:
    p_gen = sub.add_parser(
        "stream-init-genesis",
        help="Bootstrap seq=0 genesis checkpoint, SQLite state DB, and stream/log.jsonl",
    )
    p_gen.add_argument("--work-dir", type=Path, default=Path("runs/stream"))
    p_gen.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_gen.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_gen.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_gen.add_argument("--genesis-dir", type=Path, default=None, help="Local Epoch 0 checkpoint directory")
    p_gen.add_argument("--genesis-prefix", default=GENESIS_CHECKPOINT_PREFIX)
    p_gen.add_argument("--expected-sha256", default=None, help="Optional expected checkpoint_sha256 to verify")
    p_gen.add_argument("--start-block", type=int, default=None, help="Initial last_scanned_block")
    p_gen.add_argument("--offline", action="store_true")
    p_gen.add_argument("--seed", type=int, default=0)

    p_run = sub.add_parser(
        "stream-run",
        help="Run the async streaming validator (watcher, prefetcher, applier, checkpoints, weights, dashboard)",
    )
    p_run.add_argument("--work-dir", type=Path, default=Path("runs/stream"))
    p_run.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_run.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_run.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_run.add_argument("--max-update-bytes", type=int, default=DEFAULT_MAX_UPDATE_BYTES)
    p_run.add_argument("--max-decompressed-bytes", type=int, default=None)
    p_run.add_argument("--max-total-entries", type=int, default=DEFAULT_MAX_TOTAL_ENTRIES)
    p_run.add_argument("--norm-cap-ratio", type=float, default=DEFAULT_NORM_CAP_RATIO)
    p_run.add_argument("--norm-cap-floor", type=float, default=DEFAULT_NORM_CAP_FLOOR)
    p_run.add_argument("--fragment-enforce-block", type=int, default=None, help="Block at/after which only dense single-fragment TEU2 updates are accepted (defaults to DB meta if set)")
    p_run.add_argument("--sparse-enforce-block", type=int, default=None, help="Block at/after which only Run 5 full-model 10% sparse chunk-bitmap TEU2 updates are accepted (defaults to DB meta if set)")
    p_run.add_argument("--active-run-id", default=None, help="Active run id (defaults to DB meta or run-0002)")
    p_run.add_argument("--checkpoint-interval-seconds", type=float, default=DEFAULT_CHECKPOINT_INTERVAL_SECONDS)
    p_run.add_argument("--checkpoint-max-updates", type=int, default=None)
    p_run.add_argument("--half-life-hours", type=float, default=DEFAULT_HALF_LIFE_HOURS, help="Legacy wall-clock half-life (no longer used for pay)")
    p_run.add_argument("--pay-half-life-blocks", type=float, default=DEFAULT_PAY_HALF_LIFE_BLOCKS, help="Pay decay half-life in blocks (default 900 = 3 hours at 12 s/block)")
    p_run.add_argument("--pay-half-life-updates", type=float, default=None, help=argparse.SUPPRESS)  # deprecated, ignored
    p_run.add_argument("--num-scorers", type=int, default=DEFAULT_NUM_SCORERS)
    p_run.add_argument("--finality-lag-blocks", type=int, default=DEFAULT_FINALITY_LAG_BLOCKS)
    p_run.add_argument("--min-hotkey-spacing-blocks", type=int, default=DEFAULT_MIN_HOTKEY_SPACING_BLOCKS, help="Minimum blocks between applied updates from the same hotkey (0 disables)")
    p_run.add_argument("--presigned-refresh-seconds", type=float, default=DEFAULT_PRESIGNED_REFRESH_SECONDS)
    p_run.add_argument("--dashboard-interval-seconds", type=float, default=DEFAULT_DASHBOARD_INTERVAL_SECONDS)
    p_run.add_argument("--weights-interval-seconds", type=float, default=DEFAULT_WEIGHTS_INTERVAL_SECONDS)
    p_run.add_argument("--weights-close-margin-blocks", type=int, default=DEFAULT_WEIGHTS_CLOSE_MARGIN_BLOCKS, help="Submit tempo-integrated weights this many blocks before tempo close")
    p_run.add_argument("--mechanism-weights", action="store_true")
    p_run.add_argument("--version-key", type=int, default=1)
    p_run.add_argument("--key-uri", default=None, help="Validator hotkey seed/mnemonic/URI")
    p_run.add_argument("--keyfile", default=None, help="Validator hotkey JSON keyfile")
    p_run.add_argument("--enable-live-weights", action="store_true", help="Explicitly opt-in to live set_weights")
    p_run.add_argument("--confirm-cutover", action="store_true", help="Confirm old validator is stopped")
    p_run.add_argument("--cutover-guard-blocks", type=int, default=DEFAULT_CUTOVER_GUARD_BLOCKS)
    p_run.add_argument("--force-takeover", action="store_true", help="Force takeover of active R2 signer lease")
    p_run.add_argument("--spawn-scorers", action="store_true", help="Spawn detached stream-scorer subprocesses")
    p_run.add_argument("--fp32-on-cpu", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--eval-pool-dir", type=Path, default=None, help="Optional local pre-tokenized eval pool directory (default: off; also TEUTONIC_EVAL_POOL_DIR)")
    p_run.add_argument("--poll-seconds", type=float, default=3.0)

    p_sc = sub.add_parser(
        "stream-scorer",
        help="Run one detached GPU scorer worker for partition gpu_id of num_scorers",
    )
    p_sc.add_argument("--work-dir", type=Path, default=Path("runs/stream"))
    p_sc.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_sc.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_sc.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_sc.add_argument("--gpu-id", type=int, required=True)
    p_sc.add_argument("--num-scorers", type=int, default=DEFAULT_NUM_SCORERS)
    p_sc.add_argument("--seed-delay-blocks", type=int, default=DEFAULT_SEED_DELAY_BLOCKS)
    p_sc.add_argument("--eval-seqs", type=int, default=DEFAULT_EVAL_SEQS)
    p_sc.add_argument("--eval-seq-len", type=int, default=DEFAULT_EVAL_SEQ_LEN)
    p_sc.add_argument("--eval-batch-size", type=int, default=1)
    p_sc.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_sc.add_argument("--fp32-on-cpu", action=argparse.BooleanOptionalAction, default=False)
    p_sc.add_argument("--eval-pool-dir", type=Path, default=None, help="Optional local pre-tokenized eval pool directory (default: off; also TEUTONIC_EVAL_POOL_DIR)")
    p_sc.add_argument("--offline", action="store_true")
    p_sc.add_argument("--poll-seconds", type=float, default=2.0)

    p_srun = sub.add_parser(
        "stream-start-run",
        help="Archive current run, reset head from run config JSON, publish runs/index.json, fragments.json, and llms.txt",
    )
    p_srun.add_argument("--work-dir", type=Path, default=Path("runs/stream"))
    p_srun.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_srun.add_argument("--run-config", type=Path, required=True, help="Path to run config JSON file")
    p_srun.add_argument("--reset-block", type=int, default=None)
    p_srun.add_argument("--block-margin", type=int, default=5)
    p_srun.add_argument("--frozen-live-json", type=Path, default=None, help="Optional frozen live.json snapshot for archived run")
    p_srun.add_argument("--publish-llms", action=argparse.BooleanOptionalAction, default=True)
    p_srun.add_argument("--dry-run", action="store_true")
    p_srun.add_argument("--r2-public-url", default=DEFAULT_R2_PUBLIC_URL)

    p_rst = sub.add_parser(
        "stream-reset",
        help="Append a type='reset' entry to the hash-chained log from genesis or any published checkpoint",
    )
    p_rst.add_argument("--work-dir", type=Path, default=Path("runs/stream"))
    p_rst.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_rst.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_rst.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_rst.add_argument(
        "--checkpoint-prefix",
        default=GENESIS_CHECKPOINT_PREFIX,
        help="R2 prefix of the reset base checkpoint (default: genesis checkpoints/mech1/epoch_0000)",
    )
    p_rst.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Local checkpoint directory (downloaded from R2 if absent)",
    )
    p_rst.add_argument("--expected-sha256", default=None, help="Optional expected checkpoint_sha256")
    p_rst.add_argument(
        "--reset-block",
        type=int,
        default=None,
        help="Block threshold; commitments with block < reset_block are dropped (default: current_block + --block-margin)",
    )
    p_rst.add_argument("--block-margin", type=int, default=5, help="Blocks ahead of current block when --reset-block is omitted")
    p_rst.add_argument("--reason", default="operator reset", help="Human-readable reset reason recorded in log.jsonl")
    p_rst.add_argument("--r2-public-url", default=DEFAULT_R2_PUBLIC_URL)
    p_rst.add_argument("--publish-llms", action=argparse.BooleanOptionalAction, default=True)

    p_llms = sub.add_parser(
        "stream-publish-llms",
        help="Render llms.txt from template + live validator config and optionally upload ONLY llms.txt to teutonic-site",
    )
    p_llms.add_argument("--work-dir", type=Path, default=Path("runs/stream"))
    p_llms.add_argument("--scale", default="35b", choices=["35b", "tiny"])
    p_llms.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_llms.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    p_llms.add_argument("--norm-cap-ratio", type=float, default=DEFAULT_NORM_CAP_RATIO)
    p_llms.add_argument("--norm-cap-floor", type=float, default=DEFAULT_NORM_CAP_FLOOR)
    p_llms.add_argument("--half-life-hours", type=float, default=DEFAULT_HALF_LIFE_HOURS)
    p_llms.add_argument("--pay-half-life-blocks", type=float, default=DEFAULT_PAY_HALF_LIFE_BLOCKS, help="Pay decay half-life in blocks shown in llms.txt (default 900 = 3 hours)")
    p_llms.add_argument("--pay-half-life-updates", type=float, default=None, help=argparse.SUPPRESS)  # deprecated, ignored
    p_llms.add_argument("--num-scorers", type=int, default=DEFAULT_NUM_SCORERS)
    p_llms.add_argument("--min-hotkey-spacing-blocks", type=int, default=DEFAULT_MIN_HOTKEY_SPACING_BLOCKS)
    p_llms.add_argument("--template", type=Path, default=None)
    p_llms.add_argument("--out", type=Path, default=None, help="Optional path to write rendered llms.txt locally")
    p_llms.add_argument("--reset-deployed", action=argparse.BooleanOptionalAction, default=True)
    p_llms.add_argument("--dry-run", action="store_true", help="Render and print hash without uploading to R2")


def handle_validator_stream_cmd(
    args: argparse.Namespace,
    *,
    load_keypair_fn: Callable[..., Any],
) -> Optional[int]:
    if args.cmd == "stream-init-genesis":
        cfg = StreamConfig(
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            ws_url=args.ws_url,
            work_dir=args.work_dir,
            genesis_checkpoint_prefix=args.genesis_prefix,
            genesis_checkpoint_sha256=args.expected_sha256 or GENESIS_CHECKPOINT_SHA256,
        )
        r2_pub = _build_r2_publisher(args)
        genesis = init_stream_genesis(
            cfg,
            genesis_checkpoint_dir=args.genesis_dir,
            expected_checkpoint_sha256=args.expected_sha256,
            start_block=args.start_block,
            r2_publisher=r2_pub,
            offline=args.offline,
            seed=args.seed,
        )
        print(json.dumps(genesis, indent=2, sort_keys=True))
        return 0

    if args.cmd == "stream-scorer":
        cfg = StreamConfig(
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            ws_url=args.ws_url,
            work_dir=args.work_dir,
            num_scorers=args.num_scorers,
            seed_delay_blocks=args.seed_delay_blocks,
            eval_seqs=args.eval_seqs,
            eval_seq_len=args.eval_seq_len,
            fp32_on_cpu=args.fp32_on_cpu,
            eval_pool_dir=args.eval_pool_dir,
        )
        r2_pub = _build_r2_publisher(args)
        chain_client = None if args.offline else StreamChainClient(
            ws_url=args.ws_url,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
        )
        with StreamStateDB(cfg.state_db_path) as db:
            if cfg.fragment_enforce_block is None:
                meta_feb = db.get_meta("fragment_enforce_block")
                if meta_feb is not None and str(meta_feb).strip().isdigit():
                    cfg.fragment_enforce_block = int(str(meta_feb).strip())
            else:
                db.set_meta("fragment_enforce_block", str(int(cfg.fragment_enforce_block)))
            if getattr(args, "active_run_id", None):
                cfg.active_run_id = str(args.active_run_id)
                db.set_meta("active_run_id", cfg.active_run_id)
            elif db.get_meta("active_run_id"):
                cfg.active_run_id = str(db.get_meta("active_run_id"))
            worker = StreamScorerWorker(
                cfg,
                db,
                gpu_id=args.gpu_id,
                num_scorers=args.num_scorers,
                chain_client=chain_client,
                r2_publisher=r2_pub,
                offline=args.offline,
                device=args.device,
                eval_batch_size=args.eval_batch_size,
            )
            try:
                worker.run_forever(poll_interval_seconds=args.poll_seconds)
            finally:
                if chain_client is not None:
                    chain_client.close()
        return 0

    if args.cmd == "stream-run":
        cfg = StreamConfig(
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            max_update_bytes=args.max_update_bytes,
            max_decompressed_bytes=args.max_decompressed_bytes,
            max_total_entries=args.max_total_entries,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            ws_url=args.ws_url,
            work_dir=args.work_dir,
            norm_cap_ratio=args.norm_cap_ratio,
            norm_cap_floor=args.norm_cap_floor,
            fragment_enforce_block=getattr(args, "fragment_enforce_block", None),
            sparse_enforce_block=getattr(args, "sparse_enforce_block", None),
            checkpoint_interval_seconds=args.checkpoint_interval_seconds,
            checkpoint_max_updates=args.checkpoint_max_updates,
            half_life_hours=args.half_life_hours,
            pay_half_life_blocks=args.pay_half_life_blocks,
            num_scorers=args.num_scorers,
            finality_lag_blocks=args.finality_lag_blocks,
            min_hotkey_spacing_blocks=args.min_hotkey_spacing_blocks,
            presigned_refresh_seconds=args.presigned_refresh_seconds,
            dashboard_interval_seconds=args.dashboard_interval_seconds,
            weights_interval_seconds=args.weights_interval_seconds,
            weights_close_margin_blocks=args.weights_close_margin_blocks,
            use_mechanism_weights=args.mechanism_weights,
            version_key=args.version_key,
            enable_live_weights=args.enable_live_weights,
            confirm_cutover=args.confirm_cutover,
            cutover_guard_blocks=args.cutover_guard_blocks,
            force_takeover=args.force_takeover,
            fp32_on_cpu=args.fp32_on_cpu,
            eval_pool_dir=args.eval_pool_dir,
        )
        cfg.ensure_dirs()
        r2_pub = _build_r2_publisher(args)
        chain_client = StreamChainClient(
            ws_url=args.ws_url,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
        )
        kp = load_keypair_fn(args.key_uri, args.keyfile, ed25519=False) if (args.key_uri or args.keyfile) else None
        hotkey_ss58 = kp.ss58_address if kp is not None else ""

        guard = SingleSignerGuard(
            lock_path=cfg.signer_lock_path,
            hotkey_ss58=hotkey_ss58,
            enable_live_weights=cfg.enable_live_weights,
            confirm_cutover=cfg.confirm_cutover,
            cutover_guard_blocks=cfg.cutover_guard_blocks,
            force_takeover=cfg.force_takeover,
            lease_ttl_seconds=cfg.signer_lease_ttl_seconds,
            r2_publisher=r2_pub,
            chain_client=chain_client,
        )
        guard.acquire()

        site_pub = SiteDashboardPublisher.from_env(
            getattr(args, "site_r2_env", None),
            local_copy=cfg.work_dir / "mech1-dashboard.json",
        )
        llms_pub = SiteLlmsPublisher.from_env(
            getattr(args, "site_r2_env", None),
            local_copy=cfg.work_dir / "llms.txt",
        )
        scorer_procs: list[subprocess.Popen] = []

        try:
            with StreamStateDB(cfg.state_db_path) as db:
                if cfg.sparse_enforce_block is None:
                    meta_seb = db.get_meta("sparse_enforce_block")
                    if meta_seb is not None and str(meta_seb).strip().isdigit():
                        cfg.sparse_enforce_block = int(str(meta_seb).strip())
                else:
                    db.set_meta("sparse_enforce_block", str(int(cfg.sparse_enforce_block)))
                if cfg.fragment_enforce_block is None:
                    meta_feb = db.get_meta("fragment_enforce_block")
                    if meta_feb is not None and str(meta_feb).strip().isdigit():
                        cfg.fragment_enforce_block = int(str(meta_feb).strip())
                else:
                    db.set_meta("fragment_enforce_block", str(int(cfg.fragment_enforce_block)))
                if db.get_meta("active_run_id"):
                    cfg.active_run_id = str(db.get_meta("active_run_id"))
                master = recover_master_state(cfg, db, device="cpu")
                requeued = db.reset_orphaned_downloading_commitments()
                if requeued:
                    logger.info("Startup: reset %d orphaned downloading commitment(s) to pending", requeued)
                if llms_pub is not None:
                    try:
                        now_blk_init = int(chain_client.current_block())
                        burn_init = chain_client.fetch_commit_burn_config()
                        llms_text, llms_sha = render_llms_txt(
                            cfg,
                            db=db,
                            burn_config=burn_init,
                            current_block=now_blk_init,
                            reset_deployed=True,
                        )
                        if llms_pub.publish_text(llms_text):
                            logger.info("Published llms.txt to teutonic-site (sha256=%s)", llms_sha[:16])
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Startup llms.txt publish failed (continuing): %s", exc)
                engine = StreamApplyEngine(
                    cfg, db, master, r2_publisher=r2_pub, chain_client=chain_client
                )
                weight_setter = StreamWeightSetter(
                    cfg, db, chain_client=chain_client, keypair=kp, signer_guard=guard
                )
                dash_pub = StreamDashboardPublisher(site_pub, cfg, db, chain_client=chain_client)
                schema = build_canonical_schema(
                    get_config(cfg.model_scale), chunk_size=cfg.chunk_size, k=cfg.k
                )

                if args.spawn_scorers:
                    for g in range(cfg.num_scorers):
                        env = dict(os.environ)
                        env["CUDA_VISIBLE_DEVICES"] = str(g)
                        cmd = [
                            sys.executable,
                            "-c",
                            "import sys; from teutonic_m1.cli import validator_main; sys.exit(validator_main())",
                            "--ws-url",
                            str(args.ws_url),
                            "--netuid",
                            str(args.netuid),
                            "--mecid",
                            str(args.mecid),
                            "--channel",
                            str(args.channel),
                        ]
                        if getattr(args, "r2_env", None):
                            cmd.extend(["--r2-env", str(args.r2_env)])
                        if getattr(args, "submissions_r2_env", None):
                            cmd.extend(["--submissions-r2-env", str(args.submissions_r2_env)])
                        cmd.extend([
                            "stream-scorer",
                            "--work-dir",
                            str(cfg.work_dir),
                            "--scale",
                            cfg.model_scale,
                            "--chunk-size",
                            str(cfg.chunk_size),
                            "--k",
                            str(cfg.k),
                            "--gpu-id",
                            str(g),
                            "--num-scorers",
                            str(cfg.num_scorers),
                            "--device",
                            "cuda" if torch.cuda.is_available() else "cpu",
                            "--no-fp32-on-cpu",
                        ])
                        if cfg.eval_pool_dir is not None:
                            cmd.extend(["--eval-pool-dir", str(cfg.eval_pool_dir)])
                        scorer_procs.append(subprocess.Popen(cmd, env=env))

                last_presigned_t = 0.0
                last_dash_t = 0.0
                last_accum_t = 0.0
                last_weights_retry_t = 0.0
                last_scores_watermark = None
                last_tempo_status = None
                stop_event = threading.Event()
                dash_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="dash-publish"
                )
                dash_future: Optional[concurrent.futures.Future] = None

                def _publish_dash_bg(
                    hk_map: dict[str, int], cur_blk: int, burn_tao: float, next_due_iso: str
                ) -> None:
                    try:
                        dash_pub.publish_once(
                            hotkey_to_uid=hk_map,
                            current_block=cur_blk,
                            commit_burn_tao=burn_tao,
                            next_weights_due_utc=next_due_iso,
                        )
                        guard.heartbeat()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Dashboard publish error: %s", exc)

                try:
                    while not stop_event.is_set():
                        now_m = time.monotonic()

                        # 1. Refresh rolling presigned URLs every 15m
                        if r2_pub is not None and (now_m - last_presigned_t) >= cfg.presigned_refresh_seconds:
                            try:
                                mg = chain_client.fetch_metagraph(force=True)
                                r2_pub.publish_presigned_manifest(
                                    mg.hotkeys,
                                    slots_per_uid=cfg.presigned_slots_per_uid,
                                    ttl_seconds=cfg.presigned_ttl_seconds,
                                    max_bytes=max(schema.expected_file_size, int(cfg.max_update_bytes)),
                                )
                                last_presigned_t = now_m
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("Presigned manifest refresh failed: %s", exc)

                        # 2. Tempo-integrated weight accumulation & close-aligned submission
                        # Run BEFORE applying backlog updates so missed/closing tempo windows
                        # and dashboard updates are never starved by queued dense updates.
                        cur_watermark = db.get_scores_watermark()
                        should_tick_weights = (
                            last_tempo_status is None
                            or cur_watermark != last_scores_watermark
                            or (now_m - last_accum_t) >= cfg.weights_accum_interval_seconds
                            or (
                                last_tempo_status is not None
                                and last_tempo_status.blocks_until_next_epoch <= cfg.weights_close_margin_blocks
                                and (now_m - last_weights_retry_t) >= DEFAULT_WEIGHTS_RETRY_SECONDS
                            )
                        )
                        if should_tick_weights:
                            try:
                                wres = weight_setter.step_tempo_weights(r2_publisher=r2_pub)
                                last_accum_t = now_m
                                last_scores_watermark = cur_watermark
                                if isinstance(wres, dict) and wres.get("tempo_status") is not None:
                                    last_tempo_status = wres["tempo_status"]
                                if isinstance(wres, dict) and (
                                    wres.get("submitted")
                                    or wres.get("skipped_rate_limit")
                                    or wres.get("is_success") is False
                                ):
                                    last_weights_retry_t = now_m
                            except Exception as exc:  # noqa: BLE001
                                last_weights_retry_t = now_m
                                logger.warning("Tempo weight step error: %s", exc)

                        # 3. Chain scan + parallel prefetch + serial apply (at most 1 update per tick
                        # so weights, chain scan, and dashboard publish run between every update)
                        applied_batch: list[dict[str, Any]] = []
                        try:
                            applied_batch = engine.step_once(wait_prefetch=False, max_apply=1)
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("Apply loop step error: %s", exc)

                        # 4. Periodic schema-v3 dashboard publish (non-blocking, every 15s)
                        if (now_m - last_dash_t) >= cfg.dashboard_interval_seconds and (
                            dash_future is None or dash_future.done()
                        ):
                            try:
                                mg = chain_client.fetch_metagraph()
                                now_blk = int(chain_client.current_block())
                                burn = chain_client.fetch_commit_burn_config()
                                live_burn_tao = float(burn.live_burn_tao(now_blk))
                                win_now = db.get_latest_weight_window()
                                if last_tempo_status is not None and last_tempo_status.tempo > 0:
                                    rem_blks = max(0, last_tempo_status.next_epoch_block - now_blk)
                                    if win_now is not None and win_now["submitted_block"] is not None:
                                        blks_to_submit = rem_blks + max(
                                            0, last_tempo_status.tempo - cfg.weights_close_margin_blocks
                                        )
                                    else:
                                        blks_to_submit = max(0, rem_blks - cfg.weights_close_margin_blocks)
                                    next_due_dt = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(
                                        seconds=blks_to_submit * 12.0
                                    )
                                else:
                                    next_due_dt = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(
                                        seconds=float(cfg.weights_interval_seconds)
                                    )
                                dash_future = dash_pool.submit(
                                    _publish_dash_bg,
                                    dict(mg.hotkey_to_uid),
                                    now_blk,
                                    live_burn_tao,
                                    next_due_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
                                )
                                last_dash_t = now_m
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("Dashboard publish error: %s", exc)

                        if applied_batch or db.count_queue_depth() > 0:
                            time.sleep(min(0.25, float(args.poll_seconds)))
                        else:
                            time.sleep(args.poll_seconds)
                except KeyboardInterrupt:
                    pass
                finally:
                    dash_pool.shutdown(wait=True)
                    engine.shutdown(wait=True)
        finally:
            for p in scorer_procs:
                try:
                    p.terminate()
                except Exception:  # noqa: BLE001
                    pass
            guard.release()
            chain_client.close()
        return 0

    if args.cmd == "stream-start-run":
        from teutonic_m1.stream.fragments import build_fragments_stats, get_fragments
        from teutonic_m1.stream.runs import (
            build_run_archive_artifacts,
            build_runs_index,
            load_run_config,
            run_data_prefix,
        )
        run_cfg = load_run_config(args.run_config)
        cfg = StreamConfig(
            model_scale=args.scale,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            ws_url=args.ws_url,
            work_dir=args.work_dir,
            r2_public_url=args.r2_public_url,
            max_update_bytes=run_cfg["max_update_bytes"],
            norm_cap_ratio=run_cfg["norm_cap_ratio"],
            fragment_norm_cap_ratio=run_cfg["fragment_norm_cap_ratio"],
            active_run_id=run_cfg["run_id"],
            breaking_change_at=run_cfg["breaking_change_at"],
        )
        cfg.ensure_dirs()
        r2_pub = _build_r2_publisher(args)
        reset_block = args.reset_block
        chain_client = None
        burn_cfg = None
        if reset_block is None:
            chain_client = StreamChainClient(
                ws_url=args.ws_url,
                netuid=args.netuid,
                mecid=args.mecid,
                channel=args.channel,
            )
            cur_blk = int(chain_client.current_block())
            reset_block = cur_blk + max(0, int(args.block_margin))
            try:
                burn_cfg = chain_client.fetch_commit_burn_config()
            except Exception:  # noqa: BLE001
                burn_cfg = None
        is_sparse_run = str(run_cfg.get("format", "")).startswith("teu2-sparse") or (
            run_cfg.get("sparse_enforce_block") is not None
        )
        sparse_enforce_block: Optional[int] = None
        enforce_block: Optional[int] = None
        if is_sparse_run:
            sparse_enforce_block = (
                int(run_cfg["sparse_enforce_block"])
                if run_cfg.get("sparse_enforce_block") is not None
                else int(reset_block)
            )
            cfg.sparse_enforce_block = sparse_enforce_block
            cfg.fragment_enforce_block = None
            cfg.sparse_chunk_size = int(run_cfg.get("sparse_chunk_size", cfg.sparse_chunk_size))
            cfg.sparse_max_k_per_chunk = int(run_cfg.get("sparse_max_k_per_chunk", cfg.sparse_max_k_per_chunk))
            cfg.sparse_min_tensor_coverage = float(run_cfg.get("sparse_min_tensor_coverage", cfg.sparse_min_tensor_coverage))
            cfg.eval_seqs = int(run_cfg.get("eval_seqs", cfg.eval_seqs))
        else:
            enforce_block = (
                int(run_cfg["fragment_enforce_block"])
                if run_cfg.get("fragment_enforce_block") is not None
                else int(reset_block)
            )
            cfg.fragment_enforce_block = enforce_block
        try:
            now_utc = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            prefix = str(run_cfg["checkpoint_prefix"]).rstrip("/")
            if run_cfg.get("checkpoint_dir"):
                ckpt_dir = Path(str(run_cfg["checkpoint_dir"]))
            else:
                slug = prefix.replace("/", "_")
                ckpt_dir = cfg.checkpoints_dir / f"reset_{slug}"
                if not ckpt_dir.is_dir() or not (
                    (ckpt_dir / "model.safetensors").is_file()
                    or (ckpt_dir / "model.safetensors.index.json").is_file()
                ):
                    if not args.dry_run:
                        r2_cli = StreamR2Client(public_url=cfg.r2_public_url)
                        r2_cli.download_checkpoint(prefix, ckpt_dir)

            with StreamStateDB(cfg.state_db_path) as db:
                prev_reset_seq = int(db.get_last_reset_seq() or 0)
                head_seq = int(db.get_head_seq())
                all_updates = db.list_updates(after_seq=prev_reset_seq)
                scores_by_seq = {int(s["seq"]): s for s in db.list_all_scores()}
                gen = db.get_genesis() or {}
                prev_run_id = run_cfg.get("prev_run_id") or db.get_meta("active_run_id") or "run-0001"
                prev_updates = [u for u in all_updates if str(u.get("entry_type", "update")) == "update"]
                prev_start_block = int(prev_updates[0]["block_number"]) if prev_updates else int(gen.get("start_block") or 0)
                prev_end_block = int(prev_updates[-1]["block_number"]) if prev_updates else int(reset_block)
                prev_start_time = str(prev_updates[0]["applied_at_utc"]) if prev_updates else str(gen.get("created_at_utc") or now_utc)
                prev_end_time = str(prev_updates[-1]["applied_at_utc"]) if prev_updates else now_utc
                prev_ckpt = {
                    "seq": db.get_meta_int("last_checkpoint_seq", 0),
                    "prefix": db.get_meta("last_checkpoint_prefix"),
                    "sha256": db.get_meta("last_checkpoint_sha256"),
                }
                existing_runs_raw = db.get_meta("runs_history_json")
                runs_list = json.loads(existing_runs_raw) if existing_runs_raw else []

            if args.dry_run:
                print(json.dumps({
                    "dry_run": True,
                    "archive_run_id": prev_run_id,
                    "archive_updates": len(prev_updates),
                    "new_run_id": run_cfg["run_id"],
                    "reset_block": int(reset_block),
                    "fragment_enforce_block": int(enforce_block) if enforce_block is not None else None,
                    "sparse_enforce_block": int(sparse_enforce_block) if sparse_enforce_block is not None else None,
                    "checkpoint_prefix": prefix,
                    "checkpoint_dir": str(ckpt_dir),
                    "breaking_change_at": cfg.breaking_change_at,
                }, indent=2, sort_keys=True))
                return 0

            frozen_live = None
            if args.frozen_live_json and Path(args.frozen_live_json).is_file():
                frozen_live = json.loads(Path(args.frozen_live_json).read_text(encoding="utf-8"))

            artifacts = build_run_archive_artifacts(
                run_id=prev_run_id,
                updates=all_updates,
                scores_by_seq=scores_by_seq,
                start_seq=prev_reset_seq,
                end_seq=head_seq,
                start_block=prev_start_block,
                end_block=prev_end_block,
                start_time=prev_start_time,
                end_time=prev_end_time,
                config=run_cfg.get("prev_run_config") or {"format": "teu1+teu2-sparse", "norm_cap_ratio": 0.01},
                final_checkpoint=prev_ckpt,
                frozen_live_json=frozen_live,
            )
            archive_dir = cfg.work_dir / "runs" / prev_run_id
            archive_dir.mkdir(parents=True, exist_ok=True)
            for fname, body in artifacts.items():
                (archive_dir / fname).write_bytes(body)
                if r2_pub is not None:
                    r2_pub.publish_run_artifact(prev_run_id, fname, body)

            entry = perform_stream_reset(
                cfg,
                checkpoint_prefix=prefix,
                checkpoint_dir=ckpt_dir,
                reset_block=int(reset_block),
                reason=str(run_cfg["reason"]),
                r2_publisher=r2_pub,
            )

            runs_list = [r for r in runs_list if r.get("id") not in (prev_run_id, run_cfg["run_id"])]
            runs_list.append({
                "id": prev_run_id,
                "status": "archived",
                "start_block": prev_start_block,
                "end_block": prev_end_block,
                "start_time": prev_start_time,
                "end_time": prev_end_time,
                "config": run_cfg.get("prev_run_config") or {"format": "teu1+teu2-sparse", "norm_cap_ratio": 0.01},
                "data_prefix": run_data_prefix(prev_run_id),
            })
            runs_list.append({
                "id": run_cfg["run_id"],
                "status": "live",
                "start_block": int(reset_block),
                "end_block": None,
                "start_time": now_utc,
                "end_time": None,
                "config": (
                    {
                        "format": "teu2-sparse-10pct",
                        "update_policy": run_cfg.get("update_policy", "sparse_10pct_v1"),
                        "sparse_enforce_block": int(sparse_enforce_block) if sparse_enforce_block is not None else int(reset_block),
                        "chunk_size": int(cfg.sparse_chunk_size),
                        "max_k_per_chunk": int(cfg.sparse_max_k_per_chunk),
                        "min_tensor_coverage": float(cfg.sparse_min_tensor_coverage),
                        "norm_cap_ratio": float(run_cfg["norm_cap_ratio"]),
                        "eval_seqs": int(cfg.eval_seqs),
                        "eval_seq_len": int(cfg.eval_seq_len),
                        "max_update_bytes": int(run_cfg["max_update_bytes"]),
                        "checkpoint_prefix": prefix,
                        "scoring": run_cfg.get("scoring") or {"rule": "king", "crown": "batch0_delta>0", "credit": "max(0,mean-2*SE)", "pay_carryover": True},
                    }
                    if is_sparse_run
                    else {
                        "format": "teu2-fragment-only",
                        "fragments_version": run_cfg["fragments_version"],
                        "fragment_enforce_block": int(enforce_block) if enforce_block is not None else int(reset_block),
                        "fragment_norm_cap_ratio": float(run_cfg["fragment_norm_cap_ratio"]),
                        "max_update_bytes": int(run_cfg["max_update_bytes"]),
                        "checkpoint_prefix": prefix,
                        "scoring": run_cfg.get("scoring") or {"rule": "king", "crown": "batch0_delta>0", "credit": "max(0,mean-2*SE)", "pay_carryover": True},
                    }
                ),
                "data_prefix": run_data_prefix(run_cfg["run_id"]),
            })
            runs_index = build_runs_index(runs_list, current_run_id=run_cfg["run_id"])

            model_cfg = get_config(cfg.model_scale)
            partition = get_fragments(model_cfg)
            frag_json = partition.to_dict(
                fragment_norm_cap_ratio=cfg.fragment_norm_cap_ratio,
                fragment_enforce_block=enforce_block,
            )
            frag_stats = build_fragments_stats(
                partition, [], {}, after_seq=int(entry["seq"])
            )

            llms_sha = None
            with StreamStateDB(cfg.state_db_path) as db:
                db.set_meta("active_run_id", run_cfg["run_id"])
                if is_sparse_run:
                    db.set_meta("sparse_enforce_block", str(int(sparse_enforce_block) if sparse_enforce_block is not None else int(reset_block)))
                    db.set_meta("fragment_enforce_block", "")
                else:
                    db.set_meta("fragment_enforce_block", str(int(enforce_block) if enforce_block is not None else int(reset_block)))
                    db.set_meta("sparse_enforce_block", "")
                db.set_meta("breaking_change_at", str(cfg.breaking_change_at))
                db.set_meta("runs_history_json", json.dumps(runs_list, separators=(",", ":")))
                if args.publish_llms and getattr(args, "site_r2_env", None):
                    llms_pub = SiteLlmsPublisher.from_env(
                        args.site_r2_env,
                        local_copy=cfg.work_dir / "llms.txt",
                    )
                    if llms_pub is not None:
                        llms_text, llms_sha = render_llms_txt(
                            cfg,
                            db=db,
                            burn_config=burn_cfg,
                            current_block=int(reset_block),
                            reset_deployed=True,
                        )
                        db.set_meta("llms_version", f"sha256:{llms_sha}")
                        llms_pub.publish_text(llms_text)
                reset_fields = db.get_log_head_reset_fields(r2_public_url=cfg.r2_public_url)

            (cfg.work_dir / "runs").mkdir(parents=True, exist_ok=True)
            (cfg.work_dir / "runs" / "index.json").write_text(json.dumps(runs_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if r2_pub is not None:
                r2_pub.publish_runs_index(runs_index)
                r2_pub.publish_fragments_json(frag_json)
                r2_pub.publish_fragments_stats(frag_stats)
                r2_pub.publish_log_and_head(
                    cfg.log_path,
                    head_seq=int(entry["seq"]),
                    head_hash=str(entry["head_hash"]),
                    latest_checkpoint_seq=int(entry["seq"]),
                    **reset_fields,
                )

            print(json.dumps({
                "reset_entry": entry,
                "runs_index": runs_index,
                "fragment_enforce_block": int(enforce_block) if enforce_block is not None else None,
                "sparse_enforce_block": int(sparse_enforce_block) if sparse_enforce_block is not None else None,
                "llms_version": f"sha256:{llms_sha}" if llms_sha else None,
            }, indent=2, sort_keys=True))
            return 0
        finally:
            if chain_client is not None:
                chain_client.close()

    if args.cmd == "stream-reset":
        cfg = StreamConfig(
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            ws_url=args.ws_url,
            work_dir=args.work_dir,
            r2_public_url=args.r2_public_url,
        )
        cfg.ensure_dirs()
        r2_pub = _build_r2_publisher(args)
        reset_block = args.reset_block
        chain_client = None
        burn_cfg = None
        if reset_block is None:
            chain_client = StreamChainClient(
                ws_url=args.ws_url,
                netuid=args.netuid,
                mecid=args.mecid,
                channel=args.channel,
            )
            cur_blk = int(chain_client.current_block())
            reset_block = cur_blk + max(0, int(args.block_margin))
            try:
                burn_cfg = chain_client.fetch_commit_burn_config()
            except Exception:  # noqa: BLE001
                burn_cfg = None
        try:
            prefix = str(args.checkpoint_prefix).rstrip("/")
            if args.checkpoint_dir is not None:
                ckpt_dir = Path(args.checkpoint_dir)
            else:
                slug = prefix.replace("/", "_")
                ckpt_dir = cfg.checkpoints_dir / f"reset_{slug}"
                if not ckpt_dir.is_dir() or not (
                    (ckpt_dir / "model.safetensors").is_file()
                    or (ckpt_dir / "model.safetensors.index.json").is_file()
                ):
                    r2_cli = StreamR2Client(public_url=cfg.r2_public_url)
                    r2_cli.download_checkpoint(prefix, ckpt_dir)

            entry = perform_stream_reset(
                cfg,
                checkpoint_prefix=prefix,
                checkpoint_dir=ckpt_dir,
                reset_block=int(reset_block),
                reason=str(args.reason),
                expected_checkpoint_sha256=args.expected_sha256,
                r2_publisher=r2_pub,
            )

            if args.publish_llms and getattr(args, "site_r2_env", None):
                llms_pub = SiteLlmsPublisher.from_env(
                    args.site_r2_env,
                    local_copy=cfg.work_dir / "llms.txt",
                )
                if llms_pub is not None:
                    with StreamStateDB(cfg.state_db_path) as db:
                        llms_text, llms_sha = render_llms_txt(
                            cfg,
                            db=db,
                            burn_config=burn_cfg,
                            current_block=int(reset_block),
                            reset_deployed=True,
                        )
                    llms_pub.publish_text(llms_text)
                    logger.info("Published updated llms.txt (sha256=%s)", llms_sha[:16])

            print(json.dumps(entry, indent=2, sort_keys=True))
            return 0
        finally:
            if chain_client is not None:
                chain_client.close()

    if args.cmd == "stream-publish-llms":
        cfg = StreamConfig(
            model_scale=args.scale,
            chunk_size=args.chunk_size,
            k=args.k,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            ws_url=args.ws_url,
            work_dir=args.work_dir,
            norm_cap_ratio=args.norm_cap_ratio,
            norm_cap_floor=args.norm_cap_floor,
            half_life_hours=args.half_life_hours,
            pay_half_life_blocks=args.pay_half_life_blocks,
            num_scorers=args.num_scorers,
            min_hotkey_spacing_blocks=args.min_hotkey_spacing_blocks,
        )
        db_obj: Optional[StreamStateDB] = None
        if cfg.state_db_path.is_file():
            db_obj = StreamStateDB(cfg.state_db_path)
        burn_cfg = None
        now_blk = None
        try:
            chain_client = StreamChainClient(
                ws_url=args.ws_url,
                netuid=args.netuid,
                mecid=args.mecid,
                channel=args.channel,
            )
            burn_cfg = chain_client.fetch_commit_burn_config()
            now_blk = int(chain_client.current_block())
        except Exception as exc:  # noqa: BLE001
            logger.warning("stream-publish-llms: live CommitBurnConfig read failed (%s); using last known", exc)
        try:
            llms_text, llms_sha = render_llms_txt(
                cfg,
                template_path=args.template,
                db=db_obj,
                burn_config=burn_cfg,
                current_block=now_blk,
                reset_deployed=args.reset_deployed,
            )
        finally:
            if db_obj is not None:
                db_obj.close()
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(llms_text, encoding="utf-8")
        uploaded = False
        if not args.dry_run:
            llms_pub = SiteLlmsPublisher.from_env(
                getattr(args, "site_r2_env", None),
                local_copy=cfg.work_dir / "llms.txt" if cfg.work_dir.exists() else None,
            )
            if llms_pub is None:
                raise RuntimeError("SiteLlmsPublisher could not initialize; pass --site-r2-env or --dry-run")
            uploaded = llms_pub.publish_text(llms_text)
            if not uploaded:
                return 1
        print(json.dumps({"sha256": llms_sha, "bytes": len(llms_text.encode("utf-8")), "uploaded": uploaded}, indent=2))
        return 0

    return None

