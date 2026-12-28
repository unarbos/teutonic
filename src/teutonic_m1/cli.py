"""Public CLI entrypoints for Teutonic Mechanism 1: teutonic-miner and teutonic-validator."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from teutonic_m1 import config
from teutonic_m1.chain.finney import (
    BURN_UID,
    DEFAULT_CHANNEL,
    DEFAULT_MECID,
    DEFAULT_NETUID,
    FINNEY_WS_URL,
    FinneyChainLedger,
    derive_eval_seed,
)
from teutonic_m1.crypto.presigned import (
    decrypt_presigned_url,
    encode_ss58_public_key,
    load_ed25519_signing_key,
)
from teutonic_m1.protocol.loo_lcb import compute_rolling_weights, score_epoch_loo_lcb, should_submit_weights
from teutonic_m1.protocol.optimal_merge import (
    compare_live_vs_shadow,
    line_search_merge_strength,
    predict_merged_loss,
    score_optimal_merge,
    shadow_optimal_merge_enabled,
)
from teutonic_m1.storage.state_db import ValidatorStateStore, coalition_key_for
from teutonic_m1.storage.r2 import (
    CHAIN_INDEX_KEY,
    DEFAULT_MAX_SUBMISSION_BYTES,
    DEFAULT_R2_PUBLIC_URL,
    R2ArtifactStore,
    R2Config,
    R2SubmissionsStore,
    download_checkpoint,
    fetch_latest_manifest,
    fetch_presigned_envelope,
    publish_epoch_presigned_urls,
    published_correction_lora_key,
    published_delta_key,
    published_live_scores_key,
    published_merged_lora_key,
    published_provisional_lora_key,
    published_submissions_manifest_key,
    release_embargoed_submissions,
    sha256_file,
    submission_object_key,
    sync_checkpoint,
    upload_adapter_via_presigned_url,
)


def _wait_for_weights_rate_limit(ledger: Any, keypair: Any, poll_s: float = 12.0) -> None:
    """Sleep until the signing hotkey is past the subnet WeightsSetRateLimit window."""
    hotkey = getattr(keypair, "ss58_address", None)
    if not hotkey or not hasattr(ledger, "weights_rate_limit_wait_blocks"):
        return
    announced = False
    while True:
        wait, earliest = ledger.weights_rate_limit_wait_blocks(hotkey)
        if wait <= 0:
            if announced:
                print("[validator] weights rate limit window passed; submitting set_weights", flush=True)
            return
        if not announced:
            print(
                f"[validator] weights rate limit: waiting {wait} block(s) until block {earliest} before set_weights",
                flush=True,
            )
            announced = True
        time.sleep(poll_s)


def compute_bounded_merge_weights(
    reward_weights: dict[int, float],
    n_coalition: int,
) -> dict[int, float]:
    '''Bound per-miner merge weights to the 1/N coalition eval scale.

    Incentive pay weights (reward_weights) remain normalized for rolling on-chain
    weights, while merge weights never exceed 1 / max(1, n_coalition) so a single
    winner cannot overshoot by ~N x on merge relative to its evaluated scale.
    '''
    cap = 1.0 / float(max(1, int(n_coalition)))
    return {
        int(uid): min(float(w), cap)
        for uid, w in reward_weights.items()
        if float(w) > 0.0
    }


def evaluate_post_merge_gate(
    pool: Any,
    eval_seqs: list[list[int]],
    weighted_winners: Sequence[tuple[Any, float]],
    known_base_loss: Optional[float] = None,
) -> dict[str, Any]:
    '''Evaluate base vs merged candidate on the exact same eval slice before committing a merge.

    Returns a dict with accepted, base_loss, candidate_merged_loss, reason, and the
    per-sequence NLL lists used for those means (``candidate_per_seq_nll`` always when
    eval ran; ``base_per_seq_nll`` only when base was re-evaluated — when
    ``known_base_loss`` is set the gate reuses the standalone round-0 base mean and
    leaves ``base_per_seq_nll`` as None so callers publish ``standalone.base`` instead).
    Accepts iff both losses are finite and candidate_merged_loss < base_loss.
    '''
    import math as _math
    from concurrent.futures import ThreadPoolExecutor

    if not eval_seqs:
        return {
            "accepted": True,
            "base_loss": None,
            "candidate_merged_loss": None,
            "reason": "no_eval_seqs",
            "base_per_seq_nll": None,
            "candidate_per_seq_nll": None,
        }

    def _split_chunks(seqs: list[list[int]], n_chunks: int) -> list[list[list[int]]]:
        n = len(seqs)
        k = max(1, min(int(n_chunks), n))
        if k == 1:
            return [seqs]
        base_sz, rem = divmod(n, k)
        out: list[list[list[int]]] = []
        idx = 0
        for i in range(k):
            sz = base_sz + (1 if i < rem else 0)
            out.append(seqs[idx : idx + sz])
            idx += sz
        return out

    def _eval_chunk(chunk: list[list[int]], adapters: Sequence[tuple[Any, float]]) -> list[float]:
        res = pool.loss_coalition(chunk, adapters)
        per_seq = getattr(res, "per_seq_nll", None)
        if per_seq:
            return [float(x) for x in per_seq]
        mean = float(res.mean_nll)
        return [mean] * len(chunk)

    def _mean_from_chunks(chunk_vals: list[list[float]]) -> tuple[float, list[float]]:
        # Use the unweighted arithmetic mean of per-sequence NLLs so candidate_merged_loss
        # matches known_base_loss (computed by summarize_standalone_gate over per_seq_nll)
        # even when variable-length packed eval sequences have unequal token counts.
        vals: list[float] = []
        for cv in chunk_vals:
            vals.extend(cv)
        return sum(vals) / len(vals), vals

    n_workers = max(1, len(pool))
    cand_adapters = list(weighted_winners)
    base_per_seq: Optional[list[float]] = None
    if known_base_loss is not None:
        # Reuse the base loss already evaluated on these same round-0 docs by the standalone gate.
        base_loss = float(known_base_loss)
        chunks = _split_chunks(eval_seqs, n_workers)
        if len(chunks) == 1:
            cand_loss, cand_per_seq = _mean_from_chunks([_eval_chunk(chunks[0], cand_adapters)])
        else:
            with ThreadPoolExecutor(max_workers=len(chunks), thread_name_prefix="merge-gate") as ex:
                futs = [ex.submit(_eval_chunk, ch, cand_adapters) for ch in chunks]
                cand_loss, cand_per_seq = _mean_from_chunks([f.result() for f in futs])
    elif n_workers >= 2:
        # Shard eval_seqs across all workers (half for base, half for candidate) in parallel.
        workers_per_eval = max(1, n_workers // 2)
        chunks = _split_chunks(eval_seqs, workers_per_eval)
        with ThreadPoolExecutor(max_workers=min(n_workers, 2 * len(chunks)), thread_name_prefix="merge-gate") as ex:
            f_base = [ex.submit(_eval_chunk, ch, []) for ch in chunks]
            f_cand = [ex.submit(_eval_chunk, ch, cand_adapters) for ch in chunks]
            base_loss, base_per_seq = _mean_from_chunks([f.result() for f in f_base])
            cand_loss, cand_per_seq = _mean_from_chunks([f.result() for f in f_cand])
    else:
        base_loss, base_per_seq = _mean_from_chunks([_eval_chunk(eval_seqs, [])])
        cand_loss, cand_per_seq = _mean_from_chunks([_eval_chunk(eval_seqs, cand_adapters)])

    if not (_math.isfinite(base_loss) and _math.isfinite(cand_loss)):
        return {
            "accepted": False,
            "base_loss": base_loss if _math.isfinite(base_loss) else None,
            "candidate_merged_loss": cand_loss if _math.isfinite(cand_loss) else None,
            "reason": "post_merge_eval_non_finite",
            "base_per_seq_nll": base_per_seq,
            "candidate_per_seq_nll": cand_per_seq,
        }
    if cand_loss >= base_loss:
        return {
            "accepted": False,
            "base_loss": base_loss,
            "candidate_merged_loss": cand_loss,
            "reason": "post_merge_eval_worse_than_base",
            "base_per_seq_nll": base_per_seq,
            "candidate_per_seq_nll": cand_per_seq,
        }
    return {
        "accepted": True,
        "base_loss": base_loss,
        "candidate_merged_loss": cand_loss,
        "reason": None,
        "base_per_seq_nll": base_per_seq,
        "candidate_per_seq_nll": cand_per_seq,
    }


def persist_post_merge_gate_losses(
    state_db: Any,
    epoch: int,
    post_merge_gate: dict[str, Any],
) -> None:
    """Store post-merge gate per-sequence NLLs in ``eval_jobs`` for public publication.

    Job type ``post_merge`` / key ``candidate`` holds the merged-candidate eval.
    Key ``base`` is written only when the gate re-evaluated base (no ``known_base_loss``);
    the usual path reuses standalone round-0 base, already stored as job type ``base``.
    """
    cand = post_merge_gate.get("candidate_per_seq_nll")
    if cand:
        mean = post_merge_gate.get("candidate_merged_loss")
        if mean is None:
            mean = sum(float(x) for x in cand) / len(cand)
        state_db.start_eval_job(int(epoch), "post_merge", "candidate")
        state_db.complete_eval_job(
            int(epoch),
            "post_merge",
            "candidate",
            mean_loss=float(mean),
            per_doc_losses=[float(x) for x in cand],
        )
    base = post_merge_gate.get("base_per_seq_nll")
    if base:
        mean = post_merge_gate.get("base_loss")
        if mean is None:
            mean = sum(float(x) for x in base) / len(base)
        state_db.start_eval_job(int(epoch), "post_merge", "base")
        state_db.complete_eval_job(
            int(epoch),
            "post_merge",
            "base",
            mean_loss=float(mean),
            per_doc_losses=[float(x) for x in base],
        )


def _existing_merge_matches(next_ckpt: Path, weighted_winners: list, epoch: int) -> bool:
    """True if next_ckpt already holds a complete merge of exactly these (adapter_dir, weight) winners."""
    try:
        from teutonic_m1.protocol.crypto import lora_weights_sha256

        mm_path = Path(next_ckpt) / "merge_manifest.json"
        if not mm_path.is_file() or not (Path(next_ckpt) / "model.safetensors.index.json").is_file():
            return False
        mm = json.loads(mm_path.read_text(encoding="utf-8"))
        if int(mm.get("epoch", -1)) != int(epoch):
            return False
        want = sorted(
            (lora_weights_sha256(d), round(float(w), 12))
            for d, w in weighted_winners if float(w) != 0.0
        )
        got = sorted(
            (e.get("adapter_sha256"), round(float(e.get("weight", 0.0)), 12))
            for e in mm.get("entries", []) if float(e.get("weight", 0.0)) != 0.0
        )
        if not want or want != got:
            return False
        idx = json.loads((Path(next_ckpt) / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(idx.get("weight_map", {}).values())
        if not shards or any(not (Path(next_ckpt) / sh).is_file() for sh in shards):
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _published_checkpoint_matches(public_store: Any, next_ckpt: Path, epoch: int, recorded_sha: Any) -> Optional[dict]:
    """Return the remote checkpoint manifest if epoch's checkpoint is already fully published to R2."""
    try:
        if not recorded_sha:
            return None
        from teutonic_m1.storage.r2 import checkpoint_prefix

        prefix = checkpoint_prefix(epoch)
        raw = public_store._s3.get_object(
            Bucket=public_store.config.bucket, Key=f"{prefix}/checkpoint_manifest.json"
        )["Body"].read()
        m = json.loads(raw)
        if m.get("checkpoint_sha256") != recorded_sha:
            return None
        for e in m.get("files", []):
            lp = Path(next_ckpt) / e["path"]
            if not lp.is_file() or lp.stat().st_size != int(e["size"]):
                return None
        return m
    except Exception:  # noqa: BLE001
        return None


def _load_keypair(
    mnemonic_or_uri: Optional[str],
    keyfile: Optional[str],
    *,
    ed25519: bool = False,
) -> Any:
    from substrateinterface import Keypair, KeypairType

    ctype = KeypairType.ED25519 if ed25519 else KeypairType.SR25519

    if mnemonic_or_uri:
        if mnemonic_or_uri.startswith("//"):
            return Keypair.create_from_uri(mnemonic_or_uri, crypto_type=ctype)
        return Keypair.create_from_mnemonic(mnemonic_or_uri, crypto_type=ctype)
    if keyfile:
        raw = Path(keyfile).read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            if "secretSeed" in data:
                return Keypair.create_from_seed(data["secretSeed"], crypto_type=ctype)
            if "secretPhrase" in data:
                return Keypair.create_from_mnemonic(data["secretPhrase"], crypto_type=ctype)
        if raw.startswith("//"):
            return Keypair.create_from_uri(raw, crypto_type=ctype)
        return Keypair.create_from_mnemonic(raw, crypto_type=ctype)
    raise ValueError("Provide --key-uri / --keyfile (or use --dry-run)")


def _load_miner_ed25519_key(key_uri: Optional[str], keyfile: Optional[str]) -> Any:
    if keyfile:
        return load_ed25519_signing_key(Path(keyfile))
    if key_uri:
        return load_ed25519_signing_key(key_uri)
    raise ValueError("Provide --keyfile or --key-uri for your Ed25519 miner hotkey")


def _resolve_adapter_safetensors(adapter_path: Path) -> Path:
    p = adapter_path.resolve()
    if p.is_dir():
        candidate = p / "adapter_model.safetensors"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"No adapter_model.safetensors found in directory {p}")
    if not p.is_file():
        raise FileNotFoundError(f"Adapter file not found: {p}")
    return p


def _build_miner_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="teutonic-miner",
        description="Teutonic Mechanism 1 (SN3) public miner CLI (Ed25519 pre-signed private R2 flow)",
    )
    p.add_argument("--r2-base-url", default=DEFAULT_R2_PUBLIC_URL, help="Public R2 model bucket base URL")
    p.add_argument("--ws-url", default=FINNEY_WS_URL, help="Bittensor finney WebSocket RPC URL")
    p.add_argument("--netuid", type=int, default=DEFAULT_NETUID)
    p.add_argument("--mecid", type=int, default=DEFAULT_MECID)
    p.add_argument("--channel", type=int, default=DEFAULT_CHANNEL)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show latest R2 epoch manifest and SN3 commit burn info")

    p_dl = sub.add_parser(
        "download",
        help="Sync an epoch checkpoint via LoRA-chain replay (or full snapshot when starting fresh)",
    )
    p_dl.add_argument("--epoch", type=int, default=None, help="Target epoch (default: latest)")
    p_dl.add_argument("--dest", type=Path, required=True, help="Destination checkpoint directory")
    p_dl.add_argument("--base-checkpoint", type=Path, default=None, help="Optional existing local base checkpoint directory")
    p_dl.add_argument("--full-snapshot", action="store_true", help="Force downloading a full checkpoint snapshot instead of LoRA-chain replay")
    p_dl.add_argument("--include-provisional", action="store_true", help="Also apply latest provisional_lora.safetensors if available for the synced epoch")
    p_dl.add_argument("--workers", type=int, default=4)

    p_sync = sub.add_parser(
        "sync",
        help="Sync to the latest (or target) epoch by replaying published LoRA deltas over a local base checkpoint",
    )
    p_sync.add_argument("--epoch", type=int, default=None, help="Target epoch (default: latest)")
    p_sync.add_argument("--dest", type=Path, required=True, help="Destination checkpoint directory")
    p_sync.add_argument("--base-checkpoint", type=Path, default=None, help="Optional existing local base checkpoint directory")
    p_sync.add_argument("--include-provisional", action="store_true", help="Also apply latest provisional_lora.safetensors if available for the synced epoch")
    p_sync.add_argument("--workers", type=int, default=4)

    p_fp = sub.add_parser(
        "fetch-presigned",
        help="Fetch and decrypt your epoch's Ed25519-sealed pre-signed R2 PUT URL",
    )
    p_fp.add_argument("--epoch", type=int, default=None, help="Epoch (default: latest.json)")
    p_fp.add_argument("--hotkey", default=None, help="Miner Ed25519 hotkey SS58 (inferred from key if omitted)")
    p_fp.add_argument("--key-uri", default=None, help="Ed25519 hotkey seed hex, mnemonic, or //URI")
    p_fp.add_argument("--keyfile", default=None, help="Path to Bittensor Ed25519 hotkey JSON file")

    p_up = sub.add_parser(
        "upload",
        help="Decrypt pre-signed R2 PUT URL, upload unencrypted .safetensors, and commit SHA-256 on SN3",
    )
    p_up.add_argument("--epoch", type=int, default=None, help="Epoch (default: latest.json)")
    p_up.add_argument(
        "--adapter",
        type=Path,
        required=True,
        help="Path to unencrypted adapter .safetensors file or adapter directory",
    )
    p_up.add_argument("--hotkey", default=None, help="Miner Ed25519 hotkey SS58 (inferred from key if omitted)")
    p_up.add_argument("--key-uri", default=None, help="Ed25519 hotkey seed hex, mnemonic, or //URI")
    p_up.add_argument("--keyfile", default=None, help="Path to Bittensor Ed25519 hotkey JSON file")
    p_up.add_argument("--commit-key-uri", default=None, help="Optional coldkey/signer URI for set_commitment_to")
    p_up.add_argument("--commit-keyfile", default=None, help="Optional coldkey/signer keyfile for set_commitment_to")
    p_up.add_argument("--max-burn-rao", type=int, default=None)
    p_up.add_argument("--skip-commit", action="store_true", help="Upload to private R2 only; skip on-chain commit")
    p_up.add_argument("--dry-run", action="store_true", help="Compose on-chain commit without submitting")

    p_commit = sub.add_parser(
        "commit",
        help="Submit on-chain SHA-256 commitment for an uploaded unencrypted adapter on finney SN3",
    )
    p_commit.add_argument("--epoch", type=int, required=True)
    p_commit.add_argument(
        "--adapter",
        type=Path,
        required=True,
        help="Path to unencrypted adapter .safetensors file or adapter directory",
    )
    p_commit.add_argument("--hotkey", required=True, help="Miner Ed25519 hotkey SS58 address")
    p_commit.add_argument(
        "--object-key",
        default=None,
        help="Private R2 object key (default: submissions/epoch_XXXX/uid_YYYY_<hotkey>.safetensors)",
    )
    p_commit.add_argument("--uid", type=int, default=None, help="Miner UID (used if --object-key is omitted)")
    p_commit.add_argument("--key-uri", default=None, help="Signing mnemonic or //URI (coldkey/hotkey)")
    p_commit.add_argument("--keyfile", default=None, help="Path to keyfile JSON or mnemonic")
    p_commit.add_argument("--ed25519-signer", action="store_true", help="Load signing key as Ed25519")
    p_commit.add_argument("--max-burn-rao", type=int, default=None)
    p_commit.add_argument("--dry-run", action="store_true", help="Compose and verify call without submitting")

    p_run = sub.add_parser(
        "run",
        help="End-to-end: download latest -> train LoRA -> pre-signed R2 upload -> commit SHA-256 on SN3",
    )
    p_run.add_argument("--work-dir", type=Path, default=Path("./miner_work"))
    p_run.add_argument("--uid", type=int, required=True)
    p_run.add_argument("--hotkey", default=None, help="Miner Ed25519 hotkey SS58 (inferred from key if omitted)")
    p_run.add_argument("--steps", type=int, default=50)
    p_run.add_argument("--lr", type=float, default=1e-4)
    p_run.add_argument("--seq-len", type=int, default=2048)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument(
        "--rank",
        type=int,
        default=config.DEFAULT_LORA_RANK,
        help=f"LoRA rank (default {config.DEFAULT_LORA_RANK}; validator accepts 1..{config.MAX_LORA_RANK})",
    )
    p_run.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="LoRA alpha (default: 2 * --rank, matching the default r=16 / alpha=32 scaling of 2)",
    )
    p_run.add_argument("--data-cache", type=Path, default=Path("./r2_cache"))
    p_run.add_argument("--key-uri", default=None, help="Ed25519 hotkey seed/mnemonic/URI")
    p_run.add_argument("--keyfile", default=None, help="Path to Bittensor Ed25519 hotkey JSON")
    p_run.add_argument("--commit-key-uri", default=None, help="Optional coldkey URI for set_commitment_to")
    p_run.add_argument("--commit-keyfile", default=None, help="Optional coldkey keyfile for set_commitment_to")
    p_run.add_argument("--max-burn-rao", type=int, default=None)
    p_run.add_argument("--dry-run", action="store_true")

    from teutonic_m1.stream.cli_handlers import register_miner_stream_subparsers

    register_miner_stream_subparsers(sub)
    return p


def miner_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_miner_parser()
    args = parser.parse_args(argv)

    if str(args.cmd).startswith("stream-"):
        from teutonic_m1.stream.cli_handlers import handle_miner_stream_cmd

        rc = handle_miner_stream_cmd(
            args,
            load_keypair_fn=_load_keypair,
            load_ed25519_fn=_load_miner_ed25519_key,
        )
        if rc is not None:
            return rc

    if args.cmd == "status":
        latest = fetch_latest_manifest(args.r2_base_url)
        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
        try:
            block = ledger.current_block()
            burn = ledger.fetch_commit_burn_config()
        finally:
            ledger.close()
        out = {
            "r2_latest": latest,
            "finney_block": block,
            "commit_burn": {
                "netuid": burn.netuid,
                "channel": burn.channel,
                "enabled": burn.enabled,
                "burn_tao": burn.burn_tao,
                "min_burn_tao": burn.min_burn_tao,
                "half_life": burn.half_life,
            },
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.cmd in ("download", "sync"):
        if args.cmd == "download" and getattr(args, "full_snapshot", False):
            epoch = args.epoch
            if epoch is None:
                latest = fetch_latest_manifest(args.r2_base_url)
                epoch = int(latest["current_epoch"])
            manifest = download_checkpoint(
                args.r2_base_url, epoch, args.dest, max_workers=args.workers, verify_sha256=True
            )
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "dest": str(args.dest.resolve()),
                        "checkpoint_sha256": manifest["checkpoint_sha256"],
                        "file_count": manifest["file_count"],
                        "sync_mode": "full-checkpoint",
                    },
                    indent=2,
                )
            )
            return 0

        res = sync_checkpoint(
            args.r2_base_url,
            args.dest,
            target_epoch=args.epoch,
            local_checkpoint_dir=getattr(args, "base_checkpoint", None),
            max_workers=args.workers,
            verify_sha256=True,
            include_provisional=bool(getattr(args, "include_provisional", False)),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "fetch-presigned":
        epoch = args.epoch
        if epoch is None:
            latest = fetch_latest_manifest(args.r2_base_url)
            epoch = int(latest.get("submission_epoch", latest["current_epoch"]))
        sk = _load_miner_ed25519_key(args.key_uri, args.keyfile)
        hotkey = args.hotkey or encode_ss58_public_key(bytes(sk.verify_key))
        envelope = fetch_presigned_envelope(args.r2_base_url, epoch, hotkey)
        payload = decrypt_presigned_url(sk, envelope)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.cmd == "upload":
        epoch = args.epoch
        if epoch is None:
            latest = fetch_latest_manifest(args.r2_base_url)
            epoch = int(latest.get("submission_epoch", latest["current_epoch"]))
        sk = _load_miner_ed25519_key(args.key_uri, args.keyfile)
        hotkey = args.hotkey or encode_ss58_public_key(bytes(sk.verify_key))
        adapter_file = _resolve_adapter_safetensors(args.adapter)

        envelope = fetch_presigned_envelope(args.r2_base_url, epoch, hotkey)
        payload = decrypt_presigned_url(sk, envelope)
        adapter_sha = upload_adapter_via_presigned_url(
            payload["put_url"],
            adapter_file,
            content_type=payload.get("content_type", "application/octet-stream"),
            max_bytes=int(payload["max_bytes"]),
        )

        result: dict[str, Any] = {
            "epoch": epoch,
            "uid": payload["uid"],
            "hotkey": hotkey,
            "object_key": payload["object_key"],
            "adapter_sha256": adapter_sha,
            "uploaded": True,
        }
        if not args.skip_commit:
            ledger = FinneyChainLedger(
                ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
            )
            try:
                if args.dry_run:
                    kp = None
                elif args.commit_key_uri or args.commit_keyfile:
                    kp = _load_keypair(args.commit_key_uri, args.commit_keyfile, ed25519=False)
                else:
                    kp = _load_keypair(args.key_uri, args.keyfile, ed25519=True)
                result["commit_tx"] = ledger.commit_lora(
                    keypair=kp,
                    hotkey_ss58=hotkey,
                    epoch=epoch,
                    commitment_hex=adapter_sha,
                    object_key=payload["object_key"],
                    max_burn_rao=args.max_burn_rao,
                    dry_run=args.dry_run,
                )
            finally:
                ledger.close()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.cmd == "commit":
        adapter_file = _resolve_adapter_safetensors(args.adapter)
        adapter_sha = sha256_file(adapter_file)
        if args.object_key:
            object_key = args.object_key
        elif args.uid is not None:
            object_key = submission_object_key(args.epoch, args.uid, args.hotkey)
        else:
            raise ValueError("Provide --object-key or --uid to derive the private R2 submission key")

        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
        try:
            kp = (
                None
                if args.dry_run
                else _load_keypair(args.key_uri, args.keyfile, ed25519=args.ed25519_signer)
            )
            res = ledger.commit_lora(
                keypair=kp,
                hotkey_ss58=args.hotkey,
                epoch=args.epoch,
                commitment_hex=adapter_sha,
                object_key=object_key,
                max_burn_rao=args.max_burn_rao,
                dry_run=args.dry_run,
            )
        finally:
            ledger.close()
        res["adapter_sha256"] = adapter_sha
        res["object_key"] = object_key
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "run":
        from transformers import AutoTokenizer
        from teutonic_m1.data.teutonic_dataset import EpochSampler
        from teutonic_m1.trainer.train_lora import train_full_layer

        latest = fetch_latest_manifest(args.r2_base_url)
        ckpt_epoch = int(latest["current_epoch"])
        epoch = int(latest.get("submission_epoch", ckpt_epoch))
        sk = _load_miner_ed25519_key(args.key_uri, args.keyfile)
        hotkey = args.hotkey or encode_ss58_public_key(bytes(sk.verify_key))

        work = args.work_dir.resolve()
        ckpt_dir = work / "checkpoints" / f"epoch_{ckpt_epoch:04d}"
        lora_dir = work / "loras" / f"epoch_{epoch:04d}_uid_{args.uid}"

        sync_checkpoint(
            args.r2_base_url,
            ckpt_dir,
            target_epoch=ckpt_epoch,
            search_dirs=[work / "checkpoints"],
            verify_sha256=True,
        )

        tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
        sampler = EpochSampler(seed=args.seed, cache_dir=str(args.data_cache), tokenizer=tok)
        ep_data = sampler.sample_epoch(
            epoch=epoch,
            n_miners=1,
            train_tokens_per_miner=args.steps * args.seq_len,
            eval_tokens=args.seq_len,
            seq_len=args.seq_len,
        )
        batch = ep_data.miner_train[0]

        if not (1 <= int(args.rank) <= config.MAX_LORA_RANK):
            raise SystemExit(f"--rank must be in [1, {config.MAX_LORA_RANK}], got {args.rank}")
        lora_alpha = (
            float(args.alpha)
            if args.alpha is not None
            else float(config.DEFAULT_LORA_ALPHA) * int(args.rank) / config.DEFAULT_LORA_RANK
        )
        print(f"[miner] Training rank-{args.rank} (alpha={lora_alpha:g}) full-layer adapter ({args.steps} steps)...", flush=True)
        train_full_layer(
            base_dir=str(ckpt_dir),
            tokens=batch,
            out_dir=str(lora_dir),
            rank=int(args.rank),
            alpha=lora_alpha,
            lr=args.lr,
            steps=args.steps,
            seed=args.seed,
            uid=args.uid,
            epoch=epoch,
            save_dtype="bfloat16",
        )
        adapter_file = _resolve_adapter_safetensors(lora_dir)

        envelope = fetch_presigned_envelope(args.r2_base_url, epoch, hotkey)
        payload = decrypt_presigned_url(sk, envelope)
        adapter_sha = upload_adapter_via_presigned_url(
            payload["put_url"],
            adapter_file,
            content_type=payload.get("content_type", "application/octet-stream"),
            max_bytes=int(payload["max_bytes"]),
        )

        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
        try:
            if args.dry_run:
                kp = None
            elif args.commit_key_uri or args.commit_keyfile:
                kp = _load_keypair(args.commit_key_uri, args.commit_keyfile, ed25519=False)
            else:
                kp = _load_keypair(args.key_uri, args.keyfile, ed25519=True)
            commit_res = ledger.commit_lora(
                keypair=kp,
                hotkey_ss58=hotkey,
                epoch=epoch,
                commitment_hex=adapter_sha,
                object_key=payload["object_key"],
                max_burn_rao=args.max_burn_rao,
                dry_run=args.dry_run,
            )
        finally:
            ledger.close()

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "uid": args.uid,
                    "hotkey": hotkey,
                    "lora_dir": str(lora_dir),
                    "object_key": payload["object_key"],
                    "adapter_sha256": adapter_sha,
                    "commit": commit_res,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    return 2


def _build_validator_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="teutonic-validator",
        description="Teutonic Mechanism 1 (SN3) validator daemon & publishing CLI",
    )
    p.add_argument("--ws-url", default=FINNEY_WS_URL, help="Bittensor finney WebSocket RPC URL")
    p.add_argument("--netuid", type=int, default=DEFAULT_NETUID)
    p.add_argument("--mecid", type=int, default=DEFAULT_MECID)
    p.add_argument("--channel", type=int, default=DEFAULT_CHANNEL)
    p.add_argument("--r2-env", type=Path, default=None, help="Public R2 .env file (TEUTONIC_R2_*)")
    p.add_argument(
        "--submissions-r2-env",
        type=Path,
        default=None,
        help="Private submissions R2 .env file (TEUTONIC_R2_SUBMISSIONS_*)",
    )
    p.add_argument(
        "--site-r2-env",
        type=Path,
        default=os.environ.get("TEUTONIC_SITE_R2_ENV") or None,
        help=(
            "teutonic.ai site R2 .env file (TEUTONIC_SITE_R2_*). When set, run-epoch publishes the live "
            "/mech1-dashboard.json (pending commitments + LOO eval progress) to the site bucket. "
            "Default: $TEUTONIC_SITE_R2_ENV. Upload failures are warnings and never fail the epoch."
        ),
    )
    p.add_argument(
        "--state-db",
        type=Path,
        default=None,
        help=(
            "SQLite (WAL) validator state DB path (default: $TEUTONIC_STATE_DB, else "
            "/root/state/validator_state.db as root or ~/.teutonic_m1/validator_state.db)"
        ),
    )
    p.add_argument(
        "--no-state-db",
        action="store_true",
        help="Disable SQLite validator state persistence",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show live SN3 metagraph, commit burn configs, and active channel commitments")

    p_pub = sub.add_parser("publish-checkpoint", help="Publish a checkpoint directory and latest.json to R2")
    p_pub.add_argument("--checkpoint-dir", type=Path, required=True)
    p_pub.add_argument("--epoch", type=int, required=True)
    p_pub.add_argument("--workers", type=int, default=4)

    p_snap = sub.add_parser(
        "publish-snapshot",
        help="Upload a full checkpoint snapshot to R2 (with non-blocking lockfile) and update chain_index.json",
    )
    p_snap.add_argument("--checkpoint-dir", type=Path, required=True)
    p_snap.add_argument("--epoch", type=int, required=True)
    p_snap.add_argument("--workers", type=int, default=4)
    p_snap.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help=(
            "flock path serializing snapshot uploads (blocking: waits for any running upload). "
            "Default: /root/validator_work/snapshot-upload.lock if /root/validator_work exists, "
            "else ./snapshot-upload.lock"
        ),
    )
    p_snap.add_argument(
        "--keep-full-snapshots",
        type=int,
        default=2,
        help=(
            "After publishing, prune older intermediate full snapshots on R2, keeping Epoch 0 plus the "
            "newest N non-zero snapshots (default 2; 0 disables pruning)"
        ),
    )

    p_pre = sub.add_parser(
        "publish-presigned",
        help="Publish Ed25519-encrypted per-epoch pre-signed R2 PUT URLs for registered SN3 miners",
    )
    p_pre.add_argument(
        "--epoch", type=int, default=None,
        help="Epoch to publish pre-signed URLs for (omit to auto-detect active + next epoch from --state-db)",
    )
    p_pre.add_argument(
        "--also-next", action="store_true",
        help="Also publish pre-signed PUT URLs for epoch + 1 (async 1-epoch pipeline)",
    )
    p_pre.add_argument("--expires-in", type=int, default=3600, help="Pre-signed PUT URL TTL in seconds")
    p_pre.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_SUBMISSION_BYTES)
    p_pre.add_argument("--cutoff-utc", default=None, help="Optional ISO-8601 UTC cutoff recorded in manifest.json")
    p_pre.add_argument(
        "--refresh-interval",
        type=float,
        default=0.0,
        help="If > 0, continuously poll metagraph and refresh URLs as new UIDs register or URLs near expiry",
    )
    p_pre.add_argument("--workers", type=int, default=8)
    p_pre.add_argument(
        "--hotkeys-json",
        type=Path,
        default=None,
        help="Optional JSON map {uid: hotkey_ss58} (skips live finney metagraph query)",
    )

    p_w = sub.add_parser("set-weights", help="Convert LOO+LCB scores JSON to u16 weights (burn surplus to UID 0)")
    p_w.add_argument("--scores-json", type=Path, required=True, help="JSON map of {uid: lcb_score}")
    p_w.add_argument("--epoch", type=int, default=None, help="Epoch to record the weight submission under in --state-db")
    p_w.add_argument("--gain-scale", type=float, default=0.05)
    p_w.add_argument("--burn-uid", type=int, default=BURN_UID)
    p_w.add_argument("--version-key", type=int, default=1)
    p_w.add_argument("--mechanism-weights", action="store_true", help="Use set_mechanism_weights instead of set_weights")
    p_w.add_argument("--key-uri", default=None)
    p_w.add_argument("--keyfile", default=None)
    p_w.add_argument("--dry-run", action="store_true")

    p_shadow = sub.add_parser(
        "shadow-optimal-merge",
        help=(
            "Offline / post-publish shadow optimal-merge: fit non-negative merge weights + pay-on-merged "
            "split from measured losses JSON. Optional strength line-search grid (no GPU required for fit; "
            "line-search needs a separate eval oracle — see --strengths docs). Live pay/merge unchanged."
        ),
    )
    p_shadow.add_argument(
        "--losses-json",
        type=Path,
        required=True,
        help=(
            "JSON with base_loss, coalition_loss, eval_scale (or n_coalition), "
            "solo_losses/{uid: float}, loo_losses/{uid: float}, optional solo_passed/{uid: bool}, "
            "optional live_merge_weights, live_pay_weights, realized_merged_loss"
        ),
    )
    p_shadow.add_argument(
        "--strength",
        type=float,
        default=config.DEFAULT_SHADOW_MERGE_STRENGTH,
        help="L1 merge mass for the shadow proposal (default 1.0)",
    )
    p_shadow.add_argument(
        "--strengths",
        default=None,
        help=(
            "Comma-separated strength grid for post-publish line search, e.g. '0.5,1.0,1.5'. "
            "Requires --heldout-losses-json mapping strength->merged_loss (precomputed oracle results); "
            "does not run GPU eval itself."
        ),
    )
    p_shadow.add_argument(
        "--heldout-losses-json",
        type=Path,
        default=None,
        help=(
            "JSON map {strength_str: merged_loss} from a post-publish held-out eval oracle. "
            "Used with --strengths so the validator can line-search AFTER publish without blocking cadence."
        ),
    )

    p_ep = sub.add_parser(
        "run-epoch",
        help="Publish pre-signed URLs, poll SN3 commitments, ingest private R2 submissions, score & merge",
    )
    p_ep.add_argument("--epoch", type=int, required=True)
    p_ep.add_argument("--base-checkpoint", type=Path, required=True)
    p_ep.add_argument("--work-dir", type=Path, default=Path("./validator_work"))
    p_ep.add_argument(
        "--eval-server-url", "--eval-server-urls", dest="eval_server_url", action="append", required=True,
        metavar="URL[,URL...]",
        help=(
            "vLLM eval server URL(s): a single URL, a comma-separated list "
            "(http://127.0.0.1:8000,http://127.0.0.1:8001,...), and/or repeated flags. "
            "Coalition + leave-one-out passes are dispatched in parallel across all listed GPU workers."
        ),
    )
    p_ep.add_argument(
        "--download-workers", type=int, default=16,
        help="Parallel R2 adapter download/verify threads in close_and_publish (default 16)",
    )
    p_ep.add_argument("--k", type=int, default=config.DEFAULT_QUORUM_K)
    p_ep.add_argument("--max-wait-blocks", type=int, default=360)
    p_ep.add_argument(
        "--window-mode",
        choices=("fixed-window", "quorum"),
        default=config.DEFAULT_WINDOW_MODE,
        help="Epoch collection mode: fixed-window (30m/150-block pipelined) or legacy quorum",
    )
    p_ep.add_argument(
        "--epoch-duration-blocks",
        type=int,
        default=config.DEFAULT_EPOCH_DURATION_BLOCKS,
        help="Fixed window duration in finney blocks (default 150 = ~30m at 12s/block)",
    )
    p_ep.add_argument(
        "--epoch-duration-seconds",
        type=int,
        default=config.DEFAULT_EPOCH_DURATION_SECONDS,
        help="Target wall-clock epoch duration in seconds (default 1800 = 30m)",
    )
    p_ep.add_argument(
        "--eval-budget-seconds",
        type=float,
        default=None,
        help="Continuous multi-round eval time budget in seconds (default 1620 = ~27m live, 0 in --dry-run)",
    )
    p_ep.add_argument(
        "--target-commitments",
        type=int,
        default=config.DEFAULT_TARGET_COMMITMENTS,
        help="Target commitments per 30m window via Channel 1 burn curve (default 8)",
    )
    p_ep.add_argument(
        "--weights-window-epochs",
        type=int,
        default=config.DEFAULT_WEIGHTS_WINDOW_EPOCHS,
        help="Rolling epoch window for set_weights averaging (default 10)",
    )
    p_ep.add_argument(
        "--weights-interval-seconds",
        type=float,
        default=float(config.DEFAULT_WEIGHTS_INTERVAL_SECONDS),
        help="Minimum interval in seconds between set_weights calls (default 3600 = 1h; 0 = every epoch)",
    )
    p_ep.add_argument(
        "--weights-interval-epochs",
        type=int,
        default=config.DEFAULT_WEIGHTS_INTERVAL_EPOCHS,
        help="Submit weights if at least this many epochs elapsed since last submission (default 2 = 1h)",
    )
    p_ep.add_argument("--poll-seconds", type=float, default=12.0)
    p_ep.add_argument("--presigned-expires-in", type=int, default=3600)
    p_ep.add_argument("--max-submission-bytes", type=int, default=DEFAULT_MAX_SUBMISSION_BYTES)
    p_ep.add_argument("--lcb-z", type=float, default=2.0)
    p_ep.add_argument("--gain-scale", type=float, default=0.05)
    p_ep.add_argument(
        "--shadow-merge-strength",
        type=float,
        default=config.DEFAULT_SHADOW_MERGE_STRENGTH,
        help=(
            "L1 mass (sum of weights) for the shadow optimal-merge proposal logged alongside "
            "live LOO-LCB weights. Does not change live pay or merge acceptance. "
            f"Disable logging with env {config.SHADOW_OPTIMAL_MERGE_ENV}=0."
        ),
    )
    p_ep.add_argument(
        "--max-lora-layer-norm",
        type=float,
        default=config.MAX_LORA_LAYER_NORM,
        help=(
            "Maximum allowed per-layer effective LoRA Frobenius norm ||(alpha/r) * B @ A||_F "
            f"(default {config.MAX_LORA_LAYER_NORM})"
        ),
    )
    p_ep.add_argument(
        "--max-lora-total-norm",
        type=float,
        default=config.MAX_LORA_TOTAL_NORM,
        help=(
            "Maximum allowed total effective adapter Frobenius norm across LoRA + delta.* tensors "
            f"(default {config.MAX_LORA_TOTAL_NORM})"
        ),
    )
    p_ep.add_argument(
        "--opposing-cosine-threshold",
        type=float,
        default=config.DEFAULT_OPPOSING_PAIR_COSINE_THRESHOLD,
        help=(
            "Deprecated (no-op): magnitude-blind pairwise cosine screen removed to prevent DoS; "
            "cancelling-group residual-energy screen remains active."
        ),
    )
    p_ep.add_argument(
        "--eval-max-attempts", type=int, default=3,
        help="Max attempts per coalition/LOO eval job (counted across restarts) before failing",
    )
    p_ep.add_argument("--key-uri", default=None)
    p_ep.add_argument("--keyfile", default=None)
    p_ep.add_argument("--dry-run", action="store_true", help="Dry-run set_weights & skip R2 upload")
    p_ep.add_argument(
        "--eval-seqs", type=int, default=256,
        help=(
            "Number of eval sequences (default 256; with --eval-seq-len 4096 = 1,048,576 tokens). "
            "Eval sequences are whole-document packed."
        ),
    )
    p_ep.add_argument(
        "--eval-seq-len", type=int, default=4096,
        help="Eval sequence length (default 4096; whole-document packed, rows may be shorter)",
    )
    p_ep.add_argument(
        "--eval-seed-block", type=int, default=None,
        help=(
            "Pin the finney block whose hash seeds the eval set (default: the epoch close_block, "
            "after the commit cutoff). Must be >= close_block."
        ),
    )
    p_ep.add_argument(
        "--eval-seed", type=int, default=None,
        help="Explicit eval seed for OFFLINE/DRY-RUN testing only (requires --dry-run; never used on live runs)",
    )
    p_ep.add_argument(
        "--submission-privacy-embargo-epochs",
        type=int,
        default=config.DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS,
        help=(
            "Keep individual miner submissions private for N epochs before automatic public archival release "
            f"(default {config.DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS}; 0 disables embargo)"
        ),
    )
    p_ep.add_argument(
        "--blended-lora-rank",
        type=int,
        default=config.DEFAULT_BLENDED_LORA_RANK,
        help=(
            "Target rank R for thin-QR SVD blended epoch LoRAs (provisional_lora + correction_lora) "
            f"(default {config.DEFAULT_BLENDED_LORA_RANK})"
        ),
    )
    p_ep.add_argument(
        "--shadow-house-momentum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Shadow-only house-momentum evaluation (EMA of past merged epoch updates as candidate 0) on the "
            "round-0 docs after Direct Optimal-Weight Merge; never changes live merge/checkpoint/weights "
            "(default enabled; env TEUTONIC_SHADOW_HOUSE_MOMENTUM=0 also disables)"
        ),
    )
    p_ep.add_argument(
        "--house-momentum-beta",
        type=float,
        default=0.5,
        help="EMA decay beta for the house momentum LoRA M <- beta*M + (1-beta)*Delta_merged (default 0.5)",
    )
    p_ep.add_argument(
        "--house-momentum-rank",
        type=int,
        default=256,
        help="Target rank of the house momentum LoRA (default 256)",
    )
    p_ep.add_argument(
        "--snapshot-every-epochs", type=int, default=4,
        help="Spawn a detached background full-checkpoint R2 snapshot every N epochs (default 4; 0 disables)",
    )
    p_ep.add_argument(
        "--keep-full-snapshots", type=int, default=2,
        help=(
            "Background snapshots prune older intermediate full snapshots on R2, keeping Epoch 0 plus the "
            "newest N non-zero snapshots (default 2; 0 disables pruning)"
        ),
    )
    p_ep.add_argument(
        "--snapshot-log-dir", type=Path, default=None,
        help="Directory for background snapshot upload logs (default: /root/logs if writable, else <work-dir>/logs)",
    )

    p_hm_upd = sub.add_parser(
        "update-house-momentum",
        help="Background/standalone CPU EMA update of the shadow house-momentum LoRA",
    )
    p_hm_upd.add_argument("--work-dir", type=Path, required=True, help="Validator work directory")
    p_hm_upd.add_argument("--epoch", type=int, required=True, help="Epoch index whose merged update to fold into EMA")
    p_hm_upd.add_argument("--components-json", type=Path, required=True, help="JSON file of [[adapter_path, weight], ...]")
    p_hm_upd.add_argument("--beta", type=float, default=0.5, help="EMA decay beta (default 0.5)")
    p_hm_upd.add_argument("--rank", type=int, default=256, help="Target rank (default 256)")
    p_hm_upd.add_argument(
        "--applied",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether the epoch merge was applied (false carries forward M_t unchanged)",
    )
    p_hm_upd.add_argument("--lock-file", type=Path, default=None, help="Optional lockfile path")

    from teutonic_m1.stream.cli_handlers import register_validator_stream_subparsers

    register_validator_stream_subparsers(sub)

    p_sync = sub.add_parser("sync-run", help="Run SN3 Sync Fisher Merge + Banzhaf validator")
    p_sync.add_argument("--run-id", type=str, default="run-0008")
    p_sync.add_argument("--work-dir", type=Path, required=True)
    p_sync.add_argument("--scale", type=str, default="35b")
    p_sync.add_argument("--genesis-dir", type=Path, default=Path("/root/genesis/epoch_0000"))
    p_sync.add_argument("--genesis-prefix", type=str, default="checkpoints/mech1/epoch_0000")
    p_sync.add_argument("--eval-pool-dir", type=Path, default=Path("/root/eval_pool"))
    p_sync.add_argument("--carryover-stream-db", type=Path, default=Path("/root/sync_work/sync_state.db"))
    p_sync.add_argument("--window-blocks", type=int, default=150)
    p_sync.add_argument("--num-gpus", type=int, default=8)
    p_sync.add_argument("--max-update-bytes", type=int, default=None)
    p_sync.add_argument("--max-lora-rank", type=int, default=None)
    p_sync.add_argument("--keyfile", type=Path, required=True)
    p_sync.add_argument("--enable-live-weights", action="store_true")
    p_sync.add_argument("--ws-url", type=str, default=FINNEY_WS_URL)
    return p


def _fetch_hotkeys_by_uid(args: argparse.Namespace, ledger: Optional[FinneyChainLedger] = None) -> dict[int, str]:
    if getattr(args, "hotkeys_json", None) is not None:
        raw = json.loads(args.hotkeys_json.read_text(encoding="utf-8"))
        return {int(k): str(v) for k, v in raw.items()}
    owns_ledger = ledger is None
    if ledger is None:
        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
    try:
        mg = ledger.fetch_metagraph()
        return dict(mg.hotkeys)
    finally:
        if owns_ledger:
            ledger.close()


def _open_state_db(args: argparse.Namespace) -> Optional[ValidatorStateStore]:
    if getattr(args, "no_state_db", False):
        return None
    return ValidatorStateStore(getattr(args, "state_db", None))


def _resolve_eval_seed(
    args: argparse.Namespace,
    ledger: FinneyChainLedger,
    state_db: Optional[ValidatorStateStore],
) -> dict[str, Any]:
    """Resolve the epoch eval seed from the post-cutoff finney block hash, persisting it for restarts.

    Precedence: a seed already persisted in the SQLite ``epochs`` row (restart) > explicit
    ``--eval-seed`` (dry-run only) > ``derive_eval_seed`` from the hash of ``--eval-seed-block``
    (if pinned) or the epoch ``close_block``.
    """
    epoch = int(args.epoch)
    if state_db is not None:
        row = state_db.get_epoch(epoch)
        if row is not None and row.get("eval_seed") is not None:
            return {
                "eval_seed": int(row["eval_seed"]),
                "eval_seed_block": row.get("eval_seed_block"),
                "eval_seed_block_hash": row.get("eval_seed_block_hash"),
                "eval_seed_source": "persisted",
            }
    close_block = ledger.close_block(epoch)
    if close_block is None:
        raise RuntimeError(f"epoch {epoch} has no close_block; cannot derive eval seed")
    close_block = int(close_block)

    if getattr(args, "eval_seed", None) is not None:
        if not args.dry_run:
            raise SystemExit("--eval-seed is only allowed with --dry-run (offline testing)")
        info = {
            "eval_seed": int(args.eval_seed),
            "eval_seed_block": None,
            "eval_seed_block_hash": None,
            "eval_seed_source": "explicit_dry_run",
        }
    else:
        seed_block = close_block
        if getattr(args, "eval_seed_block", None) is not None:
            seed_block = int(args.eval_seed_block)
            if seed_block < close_block:
                raise SystemExit(
                    f"--eval-seed-block {seed_block} is before the epoch close_block {close_block} "
                    "(commit cutoff); refusing a seed miners could have known before committing"
                )
        now = ledger.current_block()
        if seed_block > now:
            raise RuntimeError(f"eval seed block {seed_block} is not produced yet (current block {now})")
        block_hash = ledger.get_block_hash(seed_block)
        info = {
            "eval_seed": derive_eval_seed(ledger.netuid, epoch, seed_block, block_hash),
            "eval_seed_block": seed_block,
            "eval_seed_block_hash": block_hash,
            "eval_seed_source": "close_block_hash" if seed_block == close_block else "pinned_block_hash",
        }
    info["close_block"] = close_block
    if state_db is not None:
        row = state_db.record_eval_seed(
            epoch,
            eval_seed_block=info["eval_seed_block"],
            eval_seed_block_hash=info["eval_seed_block_hash"],
            eval_seed=info["eval_seed"],
        )
        info["eval_seed"] = int(row["eval_seed"])
    return info


def _write_eval_audit(
    args: argparse.Namespace,
    ledger: FinneyChainLedger,
    public_store: Any,
    seed_info: dict[str, Any],
) -> Path:
    """Record eval seed provenance in the epoch's published_manifest.json and eval_audit.json."""
    pub_epoch_dir = ledger.public_dir / f"epoch_{args.epoch:04d}"
    pub_epoch_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "epoch": int(args.epoch),
        "netuid": int(ledger.netuid),
        "close_block": ledger.close_block(args.epoch),
        "close_reason": ledger.close_reason(args.epoch),
        "eval_seed_block": seed_info.get("eval_seed_block"),
        "eval_seed_block_hash": seed_info.get("eval_seed_block_hash"),
        "eval_seed": int(seed_info["eval_seed"]),
        "eval_seed_source": seed_info.get("eval_seed_source"),
        "eval_seed_formula": (
            'int.from_bytes(sha256("teutonic-m1-eval:{netuid}:{epoch}:{eval_seed_block}:"'
            ' + eval_seed_block_hash.lower())[:8], "big")'
        ),
        "eval_seqs": int(args.eval_seqs),
        "eval_seq_len": int(args.eval_seq_len),
        "eval_tokens": int(args.eval_seqs) * int(args.eval_seq_len),
    }
    (pub_epoch_dir / "eval_audit.json").write_text(
        json.dumps(audit, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    manifest_path = pub_epoch_dir / "published_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["eval_audit"] = audit
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if not args.dry_run:
        from teutonic_m1.storage.r2 import loras_prefix

        prefix = loras_prefix(args.epoch)
        public_store.upload_json(f"{prefix}/eval_audit.json", audit, cache_control="no-cache")
        public_store.upload_json(f"{prefix}/published_manifest.json", manifest, cache_control="no-cache")
    return pub_epoch_dir / "eval_audit.json"


def run_eval_passes_parallel(
    pool: Any,
    jobs: Sequence[tuple[Any, str, str, Any]],
    eval_seqs: list[list[int]],
    *,
    epoch: int,
    state_db: Optional[ValidatorStateStore],
    max_attempts: int = 3,
    progress: Any = None,
    on_progress: Optional[Any] = None,
) -> dict[Any, list[float]]:
    """Run independent eval passes ``(job_id, job_type, coalition_key, weighted_adapters)`` across a pool.

    All passes (full coalition + every leave-one-out) are submitted at once to a
    ``ThreadPoolExecutor`` with one thread per pool worker; the pool guarantees each GPU
    worker runs at most one pass at a time. Results are collected on the calling thread keyed
    by ``job_id``. With ``state_db`` each pass goes through ``run_eval_job`` (crash-resume skips
    completed jobs, failures are persisted and retried up to ``max_attempts``). If any pass
    fails, in-flight passes finish (and persist) before the first error is re-raised.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _label(job: tuple[Any, str, str, Any]) -> str:
        if job[1] == "coalition":
            return "coalition"
        if job[1] == "base":
            return "base"
        if job[1] == "solo":
            return f"solo:uid={job[0][1]}"
        return f"loo:uid={job[0]}"

    def _one(job: tuple[Any, str, str, Any]) -> tuple[Any, list[float]]:
        job_id, job_type, key, weighted = job
        if progress is not None:
            progress.job_started(_label(job))
        if state_db is not None:
            _, per_doc, resumed = state_db.run_eval_job(
                epoch, job_type, key,
                lambda: pool.loss_coalition(eval_seqs, weighted),
                max_attempts=max_attempts,
            )
            if resumed and progress is not None:
                progress.job_resumed(_label(job))
            if resumed:
                if job_type == "coalition":
                    print(f"[validator] Resumed completed coalition eval {key} from state_db", flush=True)
                elif job_type == "base":
                    print("[validator] Resumed completed base eval from state_db", flush=True)
                elif job_type == "solo":
                    print(f"[validator] Resumed completed standalone eval for uid={job_id[1]} from state_db", flush=True)
                else:
                    print(f"[validator] Resumed completed LOO eval for uid={job_id} from state_db", flush=True)
            return job_id, per_doc
        return job_id, pool.loss_coalition(eval_seqs, weighted).per_seq_nll

    results: dict[Any, list[float]] = {}
    errors: list[tuple[Any, BaseException]] = []
    n_threads = max(1, min(len(pool), len(jobs)))
    with ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="eval-pass") as ex:
        futs = {ex.submit(_one, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                job_id, per_doc = fut.result()
                results[job_id] = per_doc
                if progress is not None:
                    progress.job_finished(_label(job))
                if on_progress is not None:
                    try:
                        on_progress()
                    except Exception as exc:  # noqa: BLE001 - progress reporting never fails eval
                        print(f"[dashboard] WARNING: progress publish failed: {exc}", flush=True)
            except BaseException as exc:  # noqa: BLE001 - surfaced after all passes settle
                errors.append((job, exc))
                print(
                    f"[validator] ERROR: eval pass {job[1]}:{job[2]} failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
    if errors:
        raise errors[0][1]
    return results


class _EmptyEpochResult:
    """Epoch result when no submission passes the standalone gate (M == 0): nothing is scored or paid."""

    coalition_uids: list[int] = []
    coalition_mean_loss: float = 0.0
    burn_weight: float = 1.0
    results: dict[int, Any] = {}

    def __init__(self) -> None:
        self.coalition_uids = []
        self.results = {}

    @property
    def lcb_scores(self) -> dict[int, float]:
        return {}

    @property
    def reward_weights(self) -> dict[int, float]:
        return {}


def run_standalone_prefilter(
    *,
    pool: Any,
    valid_refs: list[Any],
    eval_seqs: list[list[int]],
    epoch: int,
    state_db: Any = None,
    max_attempts: int = 3,
    progress: Any = None,
    on_progress: Optional[Any] = None,
    eval_seq_len: int = 0,
    out_base_losses: Optional[list[float]] = None,
) -> dict[str, Any]:
    """Standalone per-file gate run BEFORE coalition/LOO scoring.

    Evaluates the bare base and ``base + (1/N) * dW_i`` for every eligible submission on the
    round-0 docs, with ``N`` = the pre-solo eligible count, so each solo result depends only on
    that file and the base. Every submission with ``solo_passed == False`` (solo_delta <= 0) is
    removed from ``valid_refs`` in place, so the LOO coalition is formed only by the M
    solo-passing files. Returns the standalone summary (all eligible files, including failures).
    """
    n_eligible = len(valid_refs)
    jobs: list[tuple[Any, str, str, Any]] = [("base", "base", "base", [])]
    for r in valid_refs:
        jobs.append((("solo", int(r.uid)), "solo", f"solo={int(r.uid)}", [(r.path, 1.0 / n_eligible)]))
    if progress is not None:
        progress.start(
            epoch,
            len(jobs),
            total_workers=len(pool),
            eval_seqs=len(eval_seqs),
            eval_seq_len=eval_seq_len,
        )
        if on_progress is not None:
            on_progress()
    res = run_eval_passes_parallel(
        pool,
        jobs,
        eval_seqs,
        epoch=epoch,
        state_db=state_db,
        max_attempts=max_attempts,
        progress=progress,
        on_progress=on_progress,
    )
    if out_base_losses is not None:
        out_base_losses[:] = [float(x) for x in res["base"]]
    standalone = summarize_standalone_gate(
        res["base"],
        {int(r.uid): res[("solo", int(r.uid))] for r in valid_refs},
    )
    rows = standalone["miners"]
    passed = [r for r in valid_refs if rows[str(int(r.uid))]["solo_passed"]]
    failed = sorted(int(r.uid) for r in valid_refs if not rows[str(int(r.uid))]["solo_passed"])
    standalone.update({
        "n_eligible": int(n_eligible),
        "solo_scale": "1/N",
        "n_coalition": len(passed),
        "coalition_scale": "1/M",
        "solo_failed_uids": failed,
        "coalition_uids": [int(r.uid) for r in passed],
    })
    if failed:
        print(
            f"[validator] Standalone gate (1/N={1.0 / n_eligible:.6f}, round-0 docs) epoch {epoch}: "
            f"dropping solo-failed uids={failed} before coalition/LOO; "
            f"coalition M={len(passed)} of N={n_eligible}",
            flush=True,
        )
    valid_refs[:] = passed
    return standalone


def run_continuous_eval_rounds(
    *,
    pool: Any,
    valid_refs: list[Any],
    sample_round_fn: Any,
    eval_budget_seconds: float,
    lcb_z: float,
    gain_scale: float,
    eval_seq_len: int,
    epoch: int,
    hotkeys_by_uid: Optional[dict[int, str]] = None,
    on_round_complete: Optional[Any] = None,
    state_db: Any = None,
    max_attempts: int = 3,
    progress: Any = None,
    on_progress: Optional[Any] = None,
    max_rounds: Optional[int] = None,
    clock: Any = time.monotonic,
    standalone_enabled: bool = True,
    post_standalone_screen: Optional[Any] = None,
) -> tuple[Any, dict[str, Any], list[float], dict[int, list[float]]]:
    """Run continuous multi-round coalition + LOO eval passes until the time budget is reached.

    ``post_standalone_screen(valid_refs)``, when given, runs right after the standalone per-file
    gate and before the coalition is formed. It may remove refs from ``valid_refs`` in place.
    Used by run-epoch for the cancelling/opposing-pair screen, so an adapter that fails
    standalone (e.g. a negated griefing copy, Epoch 57) is dropped alone and can no longer
    drag an opposing honest miner out with it.

    Always completes at least round 0. After each round r, appends per-doc losses, recomputes
    cumulative LCB + provisional weights, and invokes on_round_complete(live_scores, epoch_res).
    Stops before round r + 1 when remaining_s < max(round_elapsed_s * 1.15, 60.0).
    """
    import datetime as _dt

    hk_map = hotkeys_by_uid or {}
    standalone: dict[str, Any] = {}
    round0_seqs: Optional[list[list[int]]] = None
    t_start = float(clock())
    if standalone_enabled and valid_refs:
        # Phase A: standalone per-file gate BEFORE coalition/LOO scoring. base and every
        # base + (1/N) * dW_i run on the round-0 docs, where N is the pre-solo eligible count,
        # so each solo result depends only on that file and the base. Files that fail
        # (solo_loss >= base_loss) are removed from ``valid_refs`` in place, so the coalition
        # and every leave-one-out pass below only contain the M solo-passing files, at 1/M.
        round0_seqs = sample_round_fn(0)
        standalone = run_standalone_prefilter(
            pool=pool,
            valid_refs=valid_refs,
            eval_seqs=round0_seqs,
            epoch=epoch,
            state_db=state_db,
            max_attempts=max_attempts,
            progress=progress,
            on_progress=on_progress,
            eval_seq_len=eval_seq_len,
        )

    if post_standalone_screen is not None and valid_refs:
        post_standalone_screen(valid_refs)

    uids = [int(r.uid) for r in valid_refs]
    n_coal = len(valid_refs)
    full_weighted = [(r.path, 1.0 / n_coal) for r in valid_refs] if n_coal else []
    full_key = coalition_key_for(r.uid for r in valid_refs)

    cum_coal_losses: list[float] = []
    cum_loo_losses: dict[int, list[float]] = {u: [] for u in uids}
    round_idx = 0
    epoch_res: Any = None
    live_scores: dict[str, Any] = {}

    while n_coal > 0:
        # Round 0 includes the standalone gate that ran on the same docs.
        t_round = t_start if round_idx == 0 else float(clock())
        if round_idx == 0 and round0_seqs is not None:
            eval_seqs = round0_seqs  # same round-0 docs as the standalone gate
        else:
            eval_seqs = sample_round_fn(round_idx)
        key_prefix = "" if round_idx == 0 else f"round={round_idx}|"
        jobs: list[tuple[Any, str, str, Any]] = [
            ("coalition", "coalition", f"{key_prefix}{full_key}", full_weighted)
        ]
        for r in valid_refs:
            others = [o for o in valid_refs if o.uid != r.uid]
            # Fixed 1/N LOO: the remaining N-1 adapters keep their coalition weight 1/N
            # (W_loo(i) = W_base + sum_{j != i} (1/N) * dW_j); N == 1 leaves the bare base.
            loo_weighted = [(o.path, 1.0 / n_coal) for o in others] if others else []
            jobs.append((
                r.uid,
                "loo",
                f"{key_prefix}left_out={r.uid}|{coalition_key_for(o.uid for o in others)}|loo_weight=1/N",
                loo_weighted,
            ))
        if progress is not None:
            progress.start(
                epoch,
                len(jobs),
                total_workers=len(pool),
                eval_seqs=len(eval_seqs),
                eval_seq_len=eval_seq_len,
            )
            if on_progress is not None:
                on_progress()

        pass_results = run_eval_passes_parallel(
            pool,
            jobs,
            eval_seqs,
            epoch=epoch,
            state_db=state_db,
            max_attempts=max_attempts,
            progress=progress,
            on_progress=on_progress,
        )

        cum_coal_losses.extend(float(x) for x in pass_results["coalition"])
        for u in uids:
            cum_loo_losses[u].extend(float(x) for x in pass_results[u])
        epoch_res = score_epoch_loo_lcb(
            uids,
            cum_coal_losses,
            cum_loo_losses,
            z=lcb_z,
            gain_scale=gain_scale,
        )

        now = float(clock())
        round_elapsed_s = max(0.0, now - t_round)
        elapsed_s = max(0.0, now - t_start)
        budget_s = max(0.0, float(eval_budget_seconds))
        remaining_s = max(0.0, budget_s - elapsed_s)
        n_docs = len(cum_coal_losses)
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        miners_rows = []
        solo_rows = standalone.get("miners", {}) if standalone else {}
        for u in sorted(uids):
            mr = epoch_res.results[u]
            solo = solo_rows.get(str(u)) or solo_rows.get(u)
            passed = True if solo is None else bool(solo["solo_passed"])
            pay = float(mr.reward_weight) if passed else 0.0
            row = {
                    "uid": int(u),
                    "hotkey": str(hk_map.get(int(u), "")),
                    "loo_loss": float(mr.loo_mean_loss),
                    "raw_delta": float(mr.mean_delta),
                    "se": float(mr.se),
                    "t_stat": float(mr.t_stat),
                    "marginal_lcb": float(mr.lcb),
                    "provisional_weight": pay,
                    "provisional_merge_weight": float(min(pay, 1.0 / max(1, n_coal))) if pay > 0.0 else 0.0,
                    "projected_merge": bool(mr.lcb > 0.0) and passed,
            }
            if solo is not None:
                row.update({
                    "solo_loss": solo["solo_loss"],
                    "solo_delta": solo["solo_delta"],
                    "solo_passed": passed,
                })
            miners_rows.append(row)

        live_scores = {
            "schema_version": 1,
            "epoch": int(epoch),
            "round": int(round_idx),
            "rounds_completed": int(round_idx + 1),
            "round_elapsed_s": round(round_elapsed_s, 1),
            "elapsed_s": round(elapsed_s, 1),
            "budget_s": round(budget_s, 1),
            "remaining_s": round(remaining_s, 1),
            "coalition_loss": float(epoch_res.coalition_mean_loss),
            "standalone_gate": None if not standalone else {
                "round": 0,
                "scale": "1/N",
                "base_loss": standalone["base_loss"],
                "rule": "solo_loss < base_loss (mean over round-0 docs)",
                "coalition_scale": "1/M",
                "n_eligible": int(standalone.get("n_eligible", n_coal)),
                "n_coalition": int(n_coal),
                "solo_failed_uids": list(standalone.get("solo_failed_uids", [])),
            },
            "n_docs": int(n_docs),
            "n_tokens": int(n_docs * int(eval_seq_len)),
            "updated_at_utc": now_utc,
            "miners": miners_rows,
        }

        if on_round_complete is not None:
            on_round_complete(live_scores, epoch_res)

        round_idx += 1
        if max_rounds is not None and round_idx >= int(max_rounds):
            break
        if budget_s <= 0.0:
            break
        est_next_s = max(round_elapsed_s * 1.15, 60.0)
        if remaining_s < est_next_s:
            break

    if n_coal == 0:
        import datetime as _dt

        epoch_res = _EmptyEpochResult()
        elapsed = max(0.0, float(clock()) - t_start)
        base_loss = standalone.get("base_loss") if standalone else None
        live_scores = {
            "schema_version": 1,
            "epoch": int(epoch),
            "round": 0,
            "rounds_completed": 0,
            "round_elapsed_s": round(elapsed, 1),
            "elapsed_s": round(elapsed, 1),
            "budget_s": round(max(0.0, float(eval_budget_seconds)), 1),
            "remaining_s": 0.0,
            "coalition_loss": None if base_loss is None else float(base_loss),
            "standalone_gate": None if not standalone else {
                "round": 0,
                "scale": "1/N",
                "base_loss": standalone["base_loss"],
                "rule": "solo_loss < base_loss (mean over round-0 docs)",
                "coalition_scale": "1/M",
                "n_eligible": int(standalone.get("n_eligible", 0)),
                "n_coalition": 0,
                "solo_failed_uids": list(standalone.get("solo_failed_uids", [])),
            },
            "n_docs": 0,
            "n_tokens": 0,
            "updated_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "miners": [],
        }
        if on_round_complete is not None:
            on_round_complete(live_scores, epoch_res)

    if standalone:
        live_scores["standalone"] = standalone
    return epoch_res, live_scores, cum_coal_losses, cum_loo_losses


def summarize_standalone_gate(
    base_losses: Sequence[float],
    solo_losses_by_uid: dict[int, Sequence[float]],
) -> dict[str, Any]:
    """Standalone per-file gate at coalition scale 1/N on the round-0 eval docs.

    solo_delta_i = base_loss - solo_loss_i; passes iff both means are finite and solo_loss_i < base_loss.
    """
    import math as _m

    def _mean(xs: Sequence[float]) -> float:
        xs = [float(x) for x in xs]
        return (sum(xs) / len(xs)) if xs else float("nan")

    base_loss = _mean(base_losses)
    miners: dict[str, Any] = {}
    for uid, losses in solo_losses_by_uid.items():
        solo = _mean(losses)
        passed = bool(_m.isfinite(base_loss) and _m.isfinite(solo) and solo < base_loss)
        miners[str(int(uid))] = {
            "solo_loss": solo if _m.isfinite(solo) else None,
            "solo_delta": (base_loss - solo) if (_m.isfinite(base_loss) and _m.isfinite(solo)) else None,
            "solo_passed": passed,
        }
    return {"base_loss": base_loss if _m.isfinite(base_loss) else None, "miners": miners}


def apply_standalone_gate(reward_weights: dict[int, float], standalone: dict[str, Any]) -> dict[int, float]:
    """Zero the pay weight of every submission that fails the standalone per-file gate (no renormalization)."""
    rows = (standalone or {}).get("miners", {})
    out: dict[int, float] = {}
    for uid, w in reward_weights.items():
        row = rows.get(str(int(uid)))
        out[int(uid)] = float(w) if (row is None or row.get("solo_passed")) else 0.0
    return out


SHADOW_LINE_SEARCH_SCALES: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5)


def _unweighted_seq_mean(res: Any, n_seqs: int) -> tuple[float, list[float]]:
    """Unweighted arithmetic mean of per-sequence NLLs (same rule as evaluate_post_merge_gate)."""
    per_seq = getattr(res, "per_seq_nll", None)
    if per_seq:
        vals = [float(x) for x in per_seq]
        return sum(vals) / len(vals), vals
    mean = float(res.mean_nll)
    return mean, [mean] * int(n_seqs)


def _shadow_line_search_skip(reason: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema_version": 2,
        "status": "skipped",
        "skipped_reason": reason,
        "scales": [],
        "best_scale": None,
        "best_eval_loss": None,
        "best_realized_gain": None,
        "best_delta_vs_live_merge": None,
    }
    out.update(extra)
    return out


def run_shadow_merge_line_search(
    pool: Any,
    eval_seqs: Optional[list[list[int]]],
    shadow_compare: Optional[dict[str, Any]],
    adapter_paths_by_uid: dict[int, Any],
    post_merge_gate: Optional[dict[str, Any]],
    scales: Sequence[float] = SHADOW_LINE_SEARCH_SCALES,
) -> dict[str, Any]:
    """Shadow-only: score the shadow optimal-merge direction at several step scales.

    Uses the exact post-merge gate batch (``eval_seqs`` = round-0 docs) and the gate's
    ``base_loss`` / live ``candidate_merged_loss``, with the same unweighted arithmetic mean
    of ``per_seq_nll`` as ``evaluate_post_merge_gate``. All scales run in parallel, one eval
    worker each. Never raises; never mutates live weights, the gate result, or worker state
    (every borrowed worker is reset to base in a ``finally`` block).
    """
    import math as _math
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    t_all = _time.monotonic()
    try:
        if not shadow_compare or not isinstance(shadow_compare.get("shadow"), dict):
            return _shadow_line_search_skip("no_shadow_optimal_merge")
        raw_w = shadow_compare["shadow"].get("merge_weights") or {}
        weights = {int(u): float(w) for u, w in raw_w.items() if float(w) > 0.0}
        if not weights:
            return _shadow_line_search_skip("no_positive_shadow_merge_weights")
        if post_merge_gate is None:
            return _shadow_line_search_skip("post_merge_gate_not_run")
        if not eval_seqs or post_merge_gate.get("reason") == "no_eval_seqs":
            return _shadow_line_search_skip("no_eval_seqs")
        try:
            n_workers = len(pool) if pool is not None else 0
        except Exception:  # noqa: BLE001
            n_workers = 0
        if n_workers <= 0:
            return _shadow_line_search_skip("no_eval_workers")
        missing = sorted(u for u in weights if u not in adapter_paths_by_uid)
        if missing:
            return {
                "schema_version": 2,
                "status": "error",
                "error": f"missing adapter path for uids {missing}",
                "scales": [],
            }

        gate_base = post_merge_gate.get("base_loss")
        live_merged = post_merge_gate.get("candidate_merged_loss")
        gate_base_f = None if gate_base is None else float(gate_base)
        live_merged_f = None if live_merged is None else float(live_merged)
        live_gain = (
            gate_base_f - live_merged_f
            if gate_base_f is not None
            and live_merged_f is not None
            and _math.isfinite(gate_base_f)
            and _math.isfinite(live_merged_f)
            else None
        )
        direction_sum = sum(weights.values())
        reset_warnings: list[str] = []

        def _score_scale(scale: float) -> dict[str, Any]:
            t0 = _time.monotonic()
            adapters = [
                (adapter_paths_by_uid[u], float(scale) * w) for u, w in sorted(weights.items())
            ]
            row: dict[str, Any] = {
                "scale": float(scale),
                "sum_merge_weight": float(scale) * direction_sum,
                "merge_weights": {str(u): float(scale) * w for u, w in sorted(weights.items())},
            }
            if hasattr(pool, "acquire"):
                with pool.acquire() as client:
                    try:
                        res = client.loss_coalition(eval_seqs, adapters)
                        loss, per_seq = _unweighted_seq_mean(res, len(eval_seqs))
                        row["worker"] = str(getattr(client, "base_url", "")) or None
                    finally:
                        try:
                            client.reset_to_base()
                        except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                            reset_warnings.append(
                                f"scale={scale}: reset_to_base failed: {type(exc).__name__}: {exc}"
                            )
            else:
                # Pool without explicit borrow: its loss_coalition resets the worker itself.
                res = pool.loss_coalition(eval_seqs, adapters)
                loss, per_seq = _unweighted_seq_mean(res, len(eval_seqs))
            finite = _math.isfinite(loss)
            row.update({
                "eval_loss": float(loss) if finite else None,
                "realized_gain": (gate_base_f - loss) if (finite and gate_base_f is not None) else None,
                "delta_vs_live_merge": (
                    (live_merged_f - loss) if (finite and live_merged_f is not None) else None
                ),
                "n_seqs": len(per_seq),
                "per_seq_nll": [float(x) for x in per_seq],
                "elapsed_s": round(_time.monotonic() - t0, 2),
            })
            return row

        scale_list = [float(s) for s in scales]
        errors: dict[float, str] = {}
        rows: dict[float, dict[str, Any]] = {}
        with ThreadPoolExecutor(
            max_workers=max(1, min(len(scale_list), n_workers)), thread_name_prefix="shadow-ls"
        ) as ex:
            futs = {s: ex.submit(_score_scale, s) for s in scale_list}
            for s, f in futs.items():
                try:
                    rows[s] = f.result()
                except Exception as exc:  # noqa: BLE001
                    errors[s] = f"{type(exc).__name__}: {exc}"
                    rows[s] = {
                        "scale": s,
                        "sum_merge_weight": s * direction_sum,
                        "eval_loss": None,
                        "realized_gain": None,
                        "delta_vs_live_merge": None,
                        "n_seqs": 0,
                        "error": errors[s],
                    }
        ordered = [rows[s] for s in scale_list]
        finite_rows = [r for r in ordered if r.get("eval_loss") is not None]
        best = min(finite_rows, key=lambda r: r["eval_loss"]) if finite_rows else None
        out: dict[str, Any] = {
            "schema_version": 2,
            "status": "ok" if (len(finite_rows) == len(ordered) and not errors) else "error",
            "mode": "shadow_line_search",
            "live_unchanged": True,
            "eval_batch": "post_merge_gate (round-0 docs)",
            "loss_rule": "unweighted arithmetic mean of per_seq_nll",
            "direction": "shadow merge_weights (sum=%.6f)" % direction_sum,
            "n_workers": int(n_workers),
            "scales": ordered,
            "gate_base_loss": gate_base_f,
            "live_merged_loss": live_merged_f,
            "live_realized_gain": live_gain,
            "live_gate_accepted": post_merge_gate.get("accepted"),
            "best_scale": None if best is None else best["scale"],
            "best_eval_loss": None if best is None else best["eval_loss"],
            "best_realized_gain": None if best is None else best["realized_gain"],
            "best_delta_vs_live_merge": None if best is None else best["delta_vs_live_merge"],
            "total_elapsed_s": round(_time.monotonic() - t_all, 2),
        }
        if errors:
            out["errors"] = {str(k): v for k, v in sorted(errors.items())}
            if not finite_rows:
                out["error"] = "; ".join(f"scale={k}: {v}" for k, v in sorted(errors.items()))
        if reset_warnings:
            out["reset_warnings"] = list(reset_warnings)
        return out
    except Exception as exc:  # noqa: BLE001 - shadow must never fail the epoch
        print(
            f"[validator] WARNING: shadow line-search failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return {
            "schema_version": 2,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "scales": [],
            "total_elapsed_s": round(_time.monotonic() - t_all, 2),
        }


def build_shadow_optimal_merge(
    *,
    epoch_res: Any,
    standalone: dict[str, Any],
    live_merge_weights: dict[int, float],
    live_pay_weights: dict[int, float],
    strength: float = 1.0,
    realized_merged_loss: Optional[float] = None,
    gate_base_loss: Optional[float] = None,
    round0_coalition_losses: Optional[Sequence[float]] = None,
    round0_loo_losses_by_uid: Optional[dict[int, Sequence[float]]] = None,
) -> Optional[dict[str, Any]]:
    """Compute shadow optimal-merge weights + pay-on-merged split (log/publish only).

    Batch bookkeeping (schema_version 2): the standalone base and the post-merge gate base
    are round-0 means, while the epoch coalition / LOO means are cumulative over ALL eval
    rounds. predicted_gain used to subtract the cumulative-batch first-order prediction
    from the round-0 base (cross-batch subtraction; e.g. -0.294 in epoch 51). Now the shadow
    merge weights (still fitted on the cumulative marginals, hence unchanged) are re-scored
    with the first-order model on the round-0 docs only, and predicted_gain =
    round0_base_loss - round-0 predicted merged loss. round0_base_loss and gate_base_loss
    are recorded explicitly. When round-0 per-doc losses are not supplied, predicted_gain
    falls back to the same-batch cumulative improvement over the coalition (never a
    cross-batch subtraction).

    Returns None when shadow mode is disabled or inputs are insufficient. Never mutates
    live pay or merge acceptance — caller must keep using ``compute_bounded_merge_weights``.
    """
    if not shadow_optimal_merge_enabled():
        return None
    miners = (standalone or {}).get("miners") or {}
    base_loss = (standalone or {}).get("base_loss")
    if base_loss is None or not getattr(epoch_res, "results", None):
        return None
    uids = [int(u) for u in epoch_res.results]
    if not uids:
        return None
    n = len(uids)
    eval_scale = 1.0 / float(max(1, n))
    solo_losses: dict[int, float] = {}
    solo_passed: dict[int, bool] = {}
    loo_losses: dict[int, float] = {}
    for u in uids:
        row = miners.get(str(u)) or miners.get(u) or {}
        solo = row.get("solo_loss")
        solo_losses[u] = float(solo) if solo is not None else float("nan")
        if "solo_passed" in row:
            solo_passed[u] = bool(row["solo_passed"])
        else:
            solo_passed[u] = True
        loo_losses[u] = float(epoch_res.results[u].loo_mean_loss)
    shadow = score_optimal_merge(
        base_loss=float(base_loss),
        coalition_loss=float(epoch_res.coalition_mean_loss),
        solo_losses=solo_losses,
        loo_losses=loo_losses,
        eval_scale=eval_scale,
        strength=float(strength),
        solo_passed=solo_passed,
        realized_merged_loss=realized_merged_loss,
    )
    out = compare_live_vs_shadow(
        live_merge_weights=live_merge_weights,
        live_pay_weights=live_pay_weights,
        shadow=shadow,
    )
    _annotate_shadow_batches(
        out,
        shadow=shadow,
        round0_base_loss=float(base_loss),
        gate_base_loss=gate_base_loss,
        round0_coalition_losses=round0_coalition_losses,
        round0_loo_losses_by_uid=round0_loo_losses_by_uid,
    )
    return out


def _mean_or_none(xs: Optional[Sequence[float]]) -> Optional[float]:
    if not xs:
        return None
    import math as _m

    vals = [float(x) for x in xs]
    m = sum(vals) / len(vals)
    return m if _m.isfinite(m) else None


def _annotate_shadow_batches(
    out: dict[str, Any],
    *,
    shadow: Any,
    round0_base_loss: float,
    gate_base_loss: Optional[float],
    round0_coalition_losses: Optional[Sequence[float]],
    round0_loo_losses_by_uid: Optional[dict[int, Sequence[float]]],
) -> None:
    """Add explicit batch labels and a same-batch predicted_gain (shadow artifact only)."""
    import math as _m

    sh = out["shadow"]
    sh["predicted_gain_legacy_cross_batch"] = sh.get("predicted_gain")
    sh["round0_base_loss"] = float(round0_base_loss)
    sh["gate_base_loss"] = None if gate_base_loss is None else float(gate_base_loss)
    sh["cumulative_coalition_loss"] = float(shadow.coalition_loss)
    sh["cumulative_predicted_merged_loss"] = sh.get("predicted_merged_loss")

    r0_coal = _mean_or_none(round0_coalition_losses)
    if r0_coal is not None and round0_loo_losses_by_uid:
        r0_marg: dict[int, float] = {}
        for u in [int(u) for u in shadow.uids]:
            loo = _mean_or_none(round0_loo_losses_by_uid.get(u))
            r0_marg[u] = (loo - r0_coal) if loo is not None else 0.0
        # Shadow weights reused as fitted (cumulative marginals); only the prediction batch changes.
        weights = {int(u): float(w) for u, w in shadow.merge_weights.items()}
        pred_r0 = predict_merged_loss(r0_coal, r0_marg, weights, float(shadow.eval_scale))
        sh["round0_coalition_loss"] = float(r0_coal)
        sh["round0_unique_marginals"] = {str(u): float(v) for u, v in sorted(r0_marg.items())}
        if _m.isfinite(pred_r0):
            sh["predicted_merged_loss_round0"] = float(pred_r0)
            sh["predicted_gain"] = float(round0_base_loss) - float(pred_r0)
            sh["predicted_gain_basis"] = (
                "round0_base_loss - first-order predicted merged loss on round-0 docs "
                "(shadow weights fitted on cumulative multi-round marginals)"
            )
            return
    # Fallback: same cumulative batch, improvement relative to the equal-weight coalition.
    sh["predicted_merged_loss_round0"] = None
    pred_cum = float(shadow.predicted_merged_loss)
    if _m.isfinite(pred_cum) and _m.isfinite(float(shadow.coalition_loss)):
        sh["predicted_gain"] = float(shadow.coalition_loss) - pred_cum
    else:
        sh["predicted_gain"] = 0.0
    sh["predicted_gain_basis"] = (
        "cumulative_coalition_loss - cumulative first-order predicted merged loss "
        "(round-0 per-doc losses unavailable; same-batch fallback)"
    )


def _make_live_dashboard(args: argparse.Namespace, state_db: Any, start_block: int) -> Optional[Any]:
    """Create the live teutonic.ai dashboard publisher for run-epoch (None when disabled)."""
    env = getattr(args, 'site_r2_env', None)
    if env is None:
        return None
    try:
        from teutonic_m1.dashboard.live import LiveDashboard, SiteDashboardPublisher, base_checkpoint_sha256

        log = lambda msg: print(msg, flush=True)  # noqa: E731
        pub = SiteDashboardPublisher.from_env(env, log=log, local_copy=args.work_dir / 'mech1-dashboard.json')
        if pub is None:
            return None
        base_sha = base_checkpoint_sha256(args.base_checkpoint)
        window_mode = getattr(args, "window_mode", config.DEFAULT_WINDOW_MODE)
        epoch_dur = getattr(args, "epoch_duration_blocks", config.DEFAULT_EPOCH_DURATION_BLOCKS)
        target_n = getattr(args, "target_commitments", config.DEFAULT_TARGET_COMMITMENTS)
        dash = LiveDashboard(
            pub,
            epoch=args.epoch,
            k=target_n if window_mode == "fixed-window" else args.k,
            max_wait_blocks=epoch_dur if window_mode == "fixed-window" else args.max_wait_blocks,
            base_sha256=base_sha,
            state_db=state_db,
            log=log,
            window_mode=window_mode,
            epoch_duration_blocks=epoch_dur,
            target_commitments=target_n,
        )
        try:
            from teutonic_m1.eval_server.client import parse_eval_server_urls

            dash.set_eval_defaults(
                workers=len(parse_eval_server_urls(args.eval_server_url)),
                eval_seqs=args.eval_seqs, eval_seq_len=args.eval_seq_len,
            )
        except Exception:  # noqa: BLE001
            pass
        print(f'[dashboard] Live /mech1-dashboard.json publishing enabled (site bucket {pub.bucket})', flush=True)
        return dash
    except Exception as exc:  # noqa: BLE001 - dashboard must never fail the epoch
        print(f'[dashboard] WARNING: live dashboard disabled: {type(exc).__name__}: {exc}', flush=True)
        return None


def should_trigger_snapshot(next_epoch: int, snapshot_every_epochs: int) -> bool:
    """Return True when `next_epoch` should trigger a background full-checkpoint snapshot."""
    if snapshot_every_epochs <= 0:
        return False
    return next_epoch > 0 and (next_epoch % snapshot_every_epochs == 0)


def _default_snapshot_log_dir(work_dir: Path, explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    root_logs = Path("/root/logs")
    if root_logs.is_dir() and os.access(str(root_logs), os.W_OK):
        return root_logs
    return work_dir / "logs"


def spawn_background_snapshot(
    *,
    epoch: int,
    checkpoint_dir: Path,
    work_dir: Path,
    r2_env: Optional[Path] = None,
    netuid: int = DEFAULT_NETUID,
    mecid: int = DEFAULT_MECID,
    channel: int = DEFAULT_CHANNEL,
    workers: int = 4,
    log_dir: Optional[Path] = None,
    lock_file: Optional[Path] = None,
    keep_full_snapshots: int = 2,
) -> dict[str, Any]:
    """Launch a detached background `publish-snapshot` process with lockfile protection."""
    resolved_log_dir = _default_snapshot_log_dir(work_dir, log_dir)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    log_path = resolved_log_dir / f"snapshot-upload-epoch-{epoch:04d}.log"
    lock_path = lock_file if lock_file is not None else (work_dir / "snapshot-upload.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        sys.executable,
        "-c",
        "import sys; from teutonic_m1.cli import validator_main; sys.exit(validator_main())",
        "--netuid", str(netuid),
        "--mecid", str(mecid),
        "--channel", str(channel),
    ]
    if r2_env is not None:
        cmd.extend(["--r2-env", str(r2_env)])
    cmd.extend([
        "publish-snapshot",
        "--epoch", str(epoch),
        "--checkpoint-dir", str(checkpoint_dir),
        "--workers", str(workers),
        "--lock-file", str(lock_path),
        "--keep-full-snapshots", str(int(keep_full_snapshots)),
    ])

    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    return {
        "pid": proc.pid,
        "epoch": int(epoch),
        "log_path": str(log_path),
        "lock_path": str(lock_path),
        "cmd": cmd,
    }


def spawn_background_momentum_update(
    *,
    work_dir: Path,
    epoch: int,
    merged_components: Sequence[tuple[Any, float]],
    beta: float = 0.5,
    rank: int = 256,
    applied: bool = True,
    log_dir: Optional[Path] = None,
    lock_file: Optional[Path] = None,
) -> dict[str, Any]:
    """Launch a detached background `update-house-momentum` CPU process with lockfile protection."""
    mom_dir = Path(work_dir) / "momentum"
    mom_dir.mkdir(parents=True, exist_ok=True)
    comp_path = mom_dir / f".components_epoch_{int(epoch):04d}.json"
    comp_payload = [[str(p), float(w)] for p, w in merged_components]
    comp_path.write_text(json.dumps(comp_payload), encoding="utf-8")

    resolved_log_dir = _default_snapshot_log_dir(Path(work_dir), log_dir)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    log_path = resolved_log_dir / f"house-momentum-update-epoch-{int(epoch):04d}.log"
    lock_path = lock_file if lock_file is not None else (mom_dir / ".update.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        sys.executable,
        "-c",
        "import sys; from teutonic_m1.cli import validator_main; sys.exit(validator_main())",
        "update-house-momentum",
        "--work-dir", str(work_dir),
        "--epoch", str(int(epoch)),
        "--components-json", str(comp_path),
        "--beta", str(float(beta)),
        "--rank", str(max(1, int(rank))),
        "--applied" if applied else "--no-applied",
        "--lock-file", str(lock_path),
    ]

    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    return {
        "pid": proc.pid,
        "epoch": int(epoch),
        "log_path": str(log_path),
        "lock_path": str(lock_path),
        "components_json": str(comp_path),
        "cmd": cmd,
    }


def validator_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_validator_parser()
    args = parser.parse_args(argv)

    if str(args.cmd).startswith("stream-"):
        from teutonic_m1.stream.cli_handlers import handle_validator_stream_cmd

        rc = handle_validator_stream_cmd(args, load_keypair_fn=_load_keypair)
        if rc is not None:
            return rc

    if str(args.cmd) == "sync-run":
        import logging
        from teutonic_m1.dashboard.live import SiteDashboardPublisher
        from teutonic_m1.stream.chain import StreamChainClient
        from teutonic_m1.stream.r2_stream import StreamR2Publisher
        from teutonic_m1.sync.validator import SyncResidualValidator

        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        r2_cfg = R2Config.from_env(args.r2_env) if getattr(args, "r2_env", None) else R2Config.from_env()
        sub_cfg = (
            R2Config.from_submissions_env(args.submissions_r2_env)
            if getattr(args, "submissions_r2_env", None)
            else R2Config.from_submissions_env()
        )
        pub_store = R2ArtifactStore(r2_cfg)
        sub_store = R2SubmissionsStore(sub_cfg)
        r2_pub = StreamR2Publisher(public_store=pub_store, submissions_store=sub_store)
        site_pub = (
            SiteDashboardPublisher.from_env(args.site_r2_env)
            if getattr(args, "site_r2_env", None)
            else None
        )
        keypair = _load_keypair(None, args.keyfile)
        chain_client = StreamChainClient(
            ws_url=args.ws_url,
            netuid=DEFAULT_NETUID,
            mecid=DEFAULT_MECID,
            channel=DEFAULT_CHANNEL,
        )
        val_kwargs = {}
        if args.max_update_bytes is not None:
            val_kwargs["max_update_bytes"] = int(args.max_update_bytes)
        if args.max_lora_rank is not None:
            val_kwargs["max_lora_rank"] = int(args.max_lora_rank)
        val = SyncResidualValidator(
            run_id=args.run_id,
            work_dir=args.work_dir,
            scale=args.scale,
            genesis_dir=args.genesis_dir,
            genesis_checkpoint_prefix=args.genesis_prefix,
            eval_pool_dir=args.eval_pool_dir,
            chain_client=chain_client,
            r2_pub=r2_pub,
            site_pub=site_pub,
            keypair=keypair,
            carryover_stream_db=args.carryover_stream_db,
            submission_window_blocks=args.window_blocks,
            num_gpus=args.num_gpus,
            enable_live_weights=bool(args.enable_live_weights),
            public_base_url=r2_cfg.public_base_url or DEFAULT_R2_PUBLIC_URL,
            **val_kwargs,
        )
        val.run_forever()
        return 0

    if args.cmd == "update-house-momentum":
        from teutonic_m1.protocol import house_momentum as _hm

        work_dir = Path(args.work_dir)
        lock_path = args.lock_file if args.lock_file is not None else (work_dir / "momentum" / ".update.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        comp_path = Path(args.components_json)
        try:
            raw_comps = json.loads(comp_path.read_text(encoding="utf-8"))
            comps = [(str(p), float(w)) for p, w in raw_comps]
        finally:
            try:
                comp_path.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass

        with open(lock_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                upd = _hm.update_house_momentum(
                    work_dir,
                    epoch=int(args.epoch),
                    merged_components=comps,
                    beta=float(args.beta),
                    rank=max(1, int(args.rank)),
                    device="cpu",
                    applied=bool(args.applied),
                )
                shm_path = work_dir / "momentum" / f"{_hm.SHADOW_RESULT_PREFIX}{int(args.epoch):04d}.json"
                shm_doc: Optional[dict[str, Any]] = None
                if shm_path.is_file():
                    try:
                        shm_doc = json.loads(shm_path.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        shm_doc = None
                if isinstance(shm_doc, dict):
                    shm_doc["merge_applied"] = bool(args.applied)
                    shm_doc["momentum_update_after_epoch"] = upd
                    _hm.persist_shadow_result(work_dir, int(args.epoch), shm_doc)
                print(_hm.summary_line(int(args.epoch), shm_doc, upd), flush=True)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return 0

    if args.cmd == "status":
        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
        try:
            mg = ledger.fetch_metagraph()
            burns = {}
            for ch in range(5):
                try:
                    b = ledger.fetch_commit_burn_config(ch)
                    burns[str(ch)] = {
                        "enabled": b.enabled,
                        "burn_tao": b.burn_tao,
                        "min_burn_tao": b.min_burn_tao,
                        "half_life": b.half_life,
                    }
                except Exception:
                    pass
            commits = ledger.fetch_channel_commitments(metagraph=mg)
        finally:
            ledger.close()
        print(
            json.dumps(
                {
                    "netuid": mg.netuid,
                    "block": mg.block,
                    "subnetwork_n": mg.n,
                    "channel": args.channel,
                    "commit_burn_configs": burns,
                    "active_m1_commitments": len(commits),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "publish-checkpoint":
        cfg = R2Config.from_env(args.r2_env)
        store = R2ArtifactStore(cfg)
        manifest = store.publish_checkpoint(args.checkpoint_dir, args.epoch, max_workers=args.workers)
        latest = store.publish_latest_pointer(
            current_epoch=args.epoch,
            checkpoint_sha256=manifest["checkpoint_sha256"],
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
        )
        print(json.dumps({"manifest_url": manifest["manifest_url"], "latest": latest}, indent=2, sort_keys=True))
        return 0

    if args.cmd == "publish-snapshot":
        lock_path = args.lock_file
        if lock_path is None:
            root_work = Path("/root/validator_work")
            try:
                root_work_ok = root_work.is_dir()
            except OSError:
                root_work_ok = False
            lock_path = (root_work / "snapshot-upload.lock") if root_work_ok else Path("snapshot-upload.lock")
        lock_path = Path(lock_path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = open(lock_path, "a+", encoding="utf-8")
        try:
            # Blocking exclusive lock: queued snapshot uploads serialize instead of overlapping.
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"[snapshot] waiting for snapshot_upload.lock ({lock_path}) before epoch {args.epoch}", flush=True)
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            print(f"[snapshot] Acquired {lock_path} for epoch {args.epoch}", flush=True)
            cfg = R2Config.from_env(args.r2_env)
            store = R2ArtifactStore(cfg)
            # Skip stale uploads: never let an older queued snapshot supersede a newer published one.
            try:
                cur_idx = store.get_json(CHAIN_INDEX_KEY) or {}
                latest_snap = int(cur_idx.get("latest_full_snapshot_epoch", 0) or 0)
            except Exception as exc:  # noqa: BLE001
                print(f"[snapshot] WARNING: could not read chain_index.json: {type(exc).__name__}: {exc}", flush=True)
                latest_snap = 0
            if int(args.epoch) < latest_snap:
                print(
                    f"[snapshot] Skipping epoch {args.epoch}: a newer full snapshot (epoch {latest_snap}) "
                    f"is already published",
                    flush=True,
                )
                return 0
            print(f"[snapshot] Starting full checkpoint upload for epoch {args.epoch} from {args.checkpoint_dir}", flush=True)
            manifest = store.publish_checkpoint(args.checkpoint_dir, args.epoch, max_workers=args.workers)
            idx = store.mark_snapshot_available(args.epoch, checkpoint_sha256=manifest["checkpoint_sha256"])
            keep = int(getattr(args, "keep_full_snapshots", 2))
            prune_info: Optional[dict[str, Any]] = None
            if keep > 0:
                try:
                    prune_info = store.prune_full_snapshots(keep_full_snapshots=keep)
                    for err in prune_info.get("errors", []):
                        print(f"[snapshot] WARNING: prune: {err}", flush=True)
                    if prune_info.get("pruned"):
                        print(
                            f"[snapshot] Pruned old full snapshots {prune_info['pruned']} (kept {prune_info.get('kept')})",
                            flush=True,
                        )
                        idx = store.get_json(CHAIN_INDEX_KEY) or idx
                except Exception as exc:  # noqa: BLE001 - pruning must never fail a published snapshot
                    print(f"[snapshot] WARNING: snapshot pruning failed: {type(exc).__name__}: {exc}", flush=True)
            print(
                json.dumps(
                    {
                        "epoch": args.epoch,
                        "manifest_url": manifest["manifest_url"],
                        "checkpoint_sha256": manifest["checkpoint_sha256"],
                        "latest_full_snapshot_epoch": idx.get("latest_full_snapshot_epoch"),
                        "full_snapshots": idx.get("full_snapshots"),
                        "pruned_full_snapshots": (prune_info or {}).get("pruned", []),
                    },
                    indent=2,
                    sort_keys=True,
                ),
                flush=True,
            )
            return 0
        finally:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fd.close()

    if args.cmd == "publish-presigned":
        public_store = R2ArtifactStore(R2Config.from_env(args.r2_env))
        submissions_store = R2SubmissionsStore(R2Config.from_submissions_env(args.submissions_r2_env))
        state_db = _open_state_db(args)

        def _target_epochs() -> list[int]:
            if args.epoch is not None:
                return [args.epoch, args.epoch + 1] if args.also_next else [args.epoch]
            # Active epoch = lowest epoch not yet "published", exactly like validator-loop.sh
            # (epoch=0; while status == published: epoch++). Do NOT use max(epoch) over all rows:
            # publishing epoch N+1 calls ensure_epoch(), which inserts an "open" row with
            # start_block NULL for N+1, so max(rows) would advance by one on every refresh tick
            # and create runaway phantom epochs.
            active = 0
            if state_db is not None:
                status_by_epoch = {int(r["epoch"]): r.get("status") for r in state_db.list_epochs()}
                while status_by_epoch.get(active) == "published":
                    active += 1
            return [active, active + 1]

        last_hotkeys: dict[int, str] = {}
        last_epochs: list[int] = []
        last_publish_ts = 0.0
        refresh_threshold = max(60.0, args.expires_in * (2.0 / 3.0))

        while True:
            hotkeys = _fetch_hotkeys_by_uid(args)
            epochs_to_pub = _target_epochs()
            now = time.monotonic()
            needs_publish = (
                last_publish_ts == 0.0
                or hotkeys != last_hotkeys
                or epochs_to_pub != last_epochs
                or (now - last_publish_ts) >= refresh_threshold
            )
            if needs_publish:
                for ep_num in epochs_to_pub:
                    if state_db is not None:
                        state_db.ensure_epoch(ep_num)
                    manifest = publish_epoch_presigned_urls(
                        public_store,
                        submissions_store,
                        epoch=ep_num,
                        hotkeys_by_uid=hotkeys,
                        expires_in=args.expires_in,
                        cutoff_utc=args.cutoff_utc,
                        max_bytes=args.max_bytes,
                        max_workers=args.workers,
                        state_db=state_db,
                    )
                    print(
                        json.dumps(
                            {
                                "epoch": manifest["epoch"],
                                "manifest_url": manifest["manifest_url"],
                                "available_count": manifest["available_count"],
                                "skipped_count": manifest["skipped_count"],
                                "expires_at_utc": manifest["expires_at_utc"],
                            },
                            indent=2,
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                last_hotkeys = dict(hotkeys)
                last_epochs = list(epochs_to_pub)
                last_publish_ts = now
            if args.refresh_interval <= 0.0:
                break
            time.sleep(args.refresh_interval)
        if state_db is not None:
            state_db.close()
        return 0

    if args.cmd == "set-weights":
        raw_scores = json.loads(args.scores_json.read_text(encoding="utf-8"))
        lcb_scores = {int(k): float(v) for k, v in raw_scores.items()}
        state_db = _open_state_db(args) if args.epoch is not None else None
        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel,
            state_db=state_db,
        )
        try:
            kp = None if args.dry_run else _load_keypair(args.key_uri, args.keyfile)
            res = ledger.set_epoch_weights(
                keypair=kp,
                lcb_scores=lcb_scores,
                gain_scale=args.gain_scale,
                burn_uid=args.burn_uid,
                version_key=args.version_key,
                use_mechanism_weights=args.mechanism_weights,
                dry_run=args.dry_run,
                epoch=args.epoch,
            )
        finally:
            if locals().get("pool") is not None:
                try:
                    locals()["pool"].close()
                except Exception:  # noqa: BLE001
                    pass
            ledger.close()
            if state_db is not None:
                state_db.close()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "shadow-optimal-merge":
        payload = json.loads(Path(args.losses_json).read_text(encoding="utf-8"))
        solo_losses = {int(k): float(v) for k, v in (payload.get("solo_losses") or {}).items()}
        loo_losses = {int(k): float(v) for k, v in (payload.get("loo_losses") or {}).items()}
        solo_passed_raw = payload.get("solo_passed")
        solo_passed = (
            None
            if solo_passed_raw is None
            else {int(k): bool(v) for k, v in solo_passed_raw.items()}
        )
        if "eval_scale" in payload:
            eval_scale = float(payload["eval_scale"])
        else:
            n = int(payload.get("n_coalition") or max(len(solo_losses), len(loo_losses), 1))
            eval_scale = 1.0 / float(max(1, n))
        shadow = score_optimal_merge(
            base_loss=float(payload["base_loss"]),
            coalition_loss=float(payload["coalition_loss"]),
            solo_losses=solo_losses,
            loo_losses=loo_losses,
            eval_scale=eval_scale,
            strength=float(args.strength),
            solo_passed=solo_passed,
            realized_merged_loss=(
                None
                if payload.get("realized_merged_loss") is None
                else float(payload["realized_merged_loss"])
            ),
        )
        live_mw = {int(k): float(v) for k, v in (payload.get("live_merge_weights") or {}).items()}
        live_pw = {int(k): float(v) for k, v in (payload.get("live_pay_weights") or {}).items()}
        out: dict[str, Any] = compare_live_vs_shadow(
            live_merge_weights=live_mw,
            live_pay_weights=live_pw,
            shadow=shadow,
        )
        if args.strengths:
            grid = [float(x.strip()) for x in str(args.strengths).split(",") if x.strip()]
            if args.heldout_losses_json is None:
                raise SystemExit("--strengths requires --heldout-losses-json with precomputed merged losses")
            held = {
                float(k): float(v)
                for k, v in json.loads(Path(args.heldout_losses_json).read_text(encoding="utf-8")).items()
            }

            def _oracle(weights: Any) -> float:
                s = sum(float(w) for w in weights.values())
                best_key = min(held, key=lambda k: abs(float(k) - s))
                return float(held[best_key])

            search = line_search_merge_strength(
                shadow.relative_weights,
                _oracle,
                base_loss=float(payload["base_loss"]),
                strengths=grid,
            )
            out["strength_line_search"] = search.to_public_dict()
            out["note_heldout"] = (
                "Post-publish hook: run 2–3 merged-model evals on held-out docs at "
                "w = strength * relative_weights, write {strength: merged_loss} JSON, then re-run "
                "this command with --strengths and --heldout-losses-json. Does not change live pay/merge."
            )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.cmd == "run-epoch":
        from transformers import AutoTokenizer
        from teutonic_m1.data.teutonic_dataset import EpochSampler
        from teutonic_m1.eval_server.client import EvalClientPool, parse_eval_server_urls
        from teutonic_m1.protocol.adapter import validate_adapter
        from teutonic_m1.protocol.direct_optimal_merge import (
            SCORING_MODE_DIRECT_OPTIMAL_MERGE,
            run_direct_optimal_merge_epoch,
        )
        from teutonic_m1.protocol.merge import merge_loras

        if args.eval_seqs < 1 or args.eval_seq_len < 2:
            raise SystemExit("--eval-seqs must be >= 1 and --eval-seq-len must be >= 2")
        try:
            eval_urls = parse_eval_server_urls(args.eval_server_url)
        except ValueError as exc:
            raise SystemExit(f"--eval-server-url: {exc}") from exc
        if args.download_workers < 1:
            raise SystemExit("--download-workers must be >= 1")
        if args.eval_seed is not None and not args.dry_run:
            raise SystemExit("--eval-seed is only allowed with --dry-run (offline testing)")
        work = args.work_dir.resolve()
        public_store = R2ArtifactStore(R2Config.from_env(args.r2_env))
        submissions_store = R2SubmissionsStore(R2Config.from_submissions_env(args.submissions_r2_env))
        state_db = _open_state_db(args)
        ledger = FinneyChainLedger(
            ws_url=args.ws_url,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            k=args.k,
            max_wait_blocks=args.max_wait_blocks,
            window_mode=args.window_mode,
            epoch_duration_blocks=args.epoch_duration_blocks,
            download_dir=work / "downloads",
            public_dir=work / "published",
            state_db=state_db,
        )
        base_sha: Optional[str] = None
        dash = None
        try:
            resumed = args.epoch in ledger._epochs
            sb = ledger.open_epoch(args.epoch)
            if state_db is not None:
                base_manifest = args.base_checkpoint / "manifest.json"
                if base_manifest.is_file():
                    base_sha = sha256_file(base_manifest)
                    state_db.ensure_epoch(args.epoch, base_checkpoint_sha256=base_sha)
            print(
                f"[validator] {'Resumed' if resumed else 'Opened'} epoch {args.epoch} at block {sb} "
                f"(k={args.k}, ch={args.channel})"
                + (f" [state_db={state_db.path}, journal_mode={state_db.journal_mode()}]" if state_db else ""),
                flush=True,
            )

            dash = _make_live_dashboard(args, state_db, sb)
            if dash is not None:
                try:
                    dash.collecting(
                        start_block=sb, current_block=ledger.current_block(),
                        commitments=ledger.get_commitments(args.epoch), force=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[dashboard] WARNING: initial publish failed: {exc}", flush=True)

            last_hotkeys: dict[int, str] = {}
            last_presigned_ts = 0.0
            refresh_threshold = max(60.0, args.presigned_expires_in * (2.0 / 3.0))

            if args.window_mode == "fixed-window" and not ledger.is_closed(args.epoch):
                # Surface this epoch's (possibly extended) submission window in latest.json so
                # miners can see the real cutoff even if the epoch was advertised late.
                try:
                    _win = ledger.plan_submission_window(args.epoch, advertised=False)
                    print(
                        f"[validator] Epoch {args.epoch} submission window: blocks {_win['open_block']}.."
                        f"{_win['close_block']} (current block {_win['current_block']})",
                        flush=True,
                    )
                    _ready = ledger.ensure_ready_submission_window(args.epoch)
                    if _ready is not None and _ready.get("applied"):
                        if _ready.get("extended"):
                            print(
                                f"[validator] Epoch {args.epoch} submission window extended for readiness: "
                                f"close_block {_ready['previous_close_block']} -> {_ready['close_block']} "
                                f"(ready block {_ready['ready_block']} + {_ready['duration_blocks']}; guarantees "
                                f">= {_ready['duration_blocks']} blocks after the base checkpoint was published "
                                f"and pre-signed upload URLs are available)",
                                flush=True,
                            )
                        else:
                            print(
                                f"[validator] Epoch {args.epoch} submission window readiness guarantee satisfied: "
                                f"close_block {_ready['close_block']} >= ready block {_ready['ready_block']} + "
                                f"{_ready['duration_blocks']}",
                                flush=True,
                            )
                        _win = dict(_win, close_block=_ready["close_block"])
                    if not args.dry_run and _win.get("close_block") is not None:
                        public_store.publish_submission_window(
                            submission_epoch=args.epoch,
                            open_block=_win["open_block"],
                            close_block=_win["close_block"],
                            start_block=_win["start_block"],
                            epoch_duration_blocks=args.epoch_duration_blocks,
                        )
                except Exception as exc:  # noqa: BLE001
                    print(f"[validator] WARNING: failed to publish submission window: {exc}", flush=True)

            while not ledger.is_closed(args.epoch):
                mg = ledger.fetch_metagraph()
                now = time.monotonic()
                if (
                    not args.dry_run
                    and (
                        last_presigned_ts == 0.0
                        or mg.hotkeys != last_hotkeys
                        or (now - last_presigned_ts) >= refresh_threshold
                    )
                ):
                    pm = publish_epoch_presigned_urls(
                        public_store,
                        submissions_store,
                        epoch=args.epoch,
                        hotkeys_by_uid=mg.hotkeys,
                        expires_in=args.presigned_expires_in,
                        max_bytes=args.max_submission_bytes,
                        state_db=state_db,
                    )
                    last_hotkeys = dict(mg.hotkeys)
                    last_presigned_ts = now
                    print(
                        f"[validator] Published pre-signed PUT URLs for epoch {args.epoch}: "
                        f"{pm['available_count']} available, {pm['skipped_count']} skipped",
                        flush=True,
                    )

                commits = ledger.poll_commitments(args.epoch, metagraph=mg)
                if ledger.is_closed(args.epoch):
                    break
                _target_disp = args.target_commitments if args.window_mode == "fixed-window" else args.k
                print(f"[validator] Epoch {args.epoch}: {len(commits)}/~{_target_disp} commitments (mode={args.window_mode})...", flush=True)
                if dash is not None:
                    dash.collecting(start_block=sb, current_block=mg.block, commitments=commits)
                time.sleep(args.poll_seconds)

            rejected: dict[int, str] = {}
            refs = ledger.close_and_publish(
                args.epoch,
                submissions_store=submissions_store,
                rejected=rejected,
                max_bytes=args.max_submission_bytes,
                download_workers=args.download_workers,
            )
            print(
                f"[validator] Epoch {args.epoch} closed ({ledger.close_reason(args.epoch)}): "
                f"{len(refs)} published, {len(rejected)} rejected",
                flush=True,
            )

            if state_db is not None:
                state_db.update_epoch(args.epoch, status="evaluating")
            if dash is not None:
                dash.closed(
                    close_block=ledger.close_block(args.epoch),
                    closed_by=ledger.close_reason(args.epoch),
                    commitments=ledger.get_commitments(args.epoch),
                )
                dash.progress.preparing(
                    args.epoch, total_workers=len(eval_urls),
                    eval_seqs=args.eval_seqs, eval_seq_len=args.eval_seq_len,
                )
                dash.set_status("evaluating")

            # Immediately publish pre-signed PUT URLs for epoch + 1 (1-epoch async pipeline)
            # and immediately release all verified submitted LoRAs for this epoch to public R2!
            commit_by_uid = {int(c.uid): c for c in ledger.get_commitments(args.epoch)}
            submissions_manifest_url: Optional[str] = None
            live_scores_url: Optional[str] = (
                public_store.public_url(published_live_scores_key(args.epoch))
                if hasattr(public_store, "public_url")
                else None
            )
            if not args.dry_run:
                try:
                    sub_payload = [
                        {
                            "uid": int(r.uid),
                            "hotkey": str(commit_by_uid[int(r.uid)].hotkey) if int(r.uid) in commit_by_uid else "",
                            "local_path": str(_resolve_adapter_safetensors(Path(r.path))),
                            "sha256": str(r.sha256),
                            "commit_block": (
                                int(commit_by_uid[int(r.uid)].block) if int(r.uid) in commit_by_uid else None
                            ),
                        }
                        for r in refs
                    ]
                    _embargo = max(0, int(getattr(args, "submission_privacy_embargo_epochs", config.DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS)))
                    sub_pub = public_store.publish_epoch_submissions(
                        epoch=args.epoch,
                        submissions=sub_payload,
                        close_block=ledger.close_block(args.epoch),
                        base_checkpoint_sha256=base_sha,
                        max_workers=min(8, max(1, args.download_workers)),
                        embargo_epochs=_embargo,
                    )
                    submissions_manifest_url = sub_pub["manifest_url"]
                    if _embargo > 0:
                        print(
                            f"[validator] Published embargoed submissions manifest for epoch {args.epoch} "
                            f"({len(sub_payload)} submission(s) private until epoch {args.epoch + _embargo}): "
                            f"{submissions_manifest_url}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[validator] Immediately published {len(sub_payload)} verified LoRA(s) for epoch {args.epoch}: "
                            f"{submissions_manifest_url}",
                            flush=True,
                        )
                except Exception as exc:  # noqa: BLE001
                    print(f"[validator] WARNING: failed to publish epoch submissions manifest: {exc}", flush=True)

                next_window: Optional[dict[str, Any]] = None
                _mg_next_hotkeys: Optional[dict[int, str]] = None
                try:
                    mg_next = ledger.fetch_metagraph()
                    _mg_next_hotkeys = dict(mg_next.hotkeys)
                except Exception as exc:  # noqa: BLE001
                    print(f"[validator] WARNING: failed to fetch metagraph for next-epoch presigned URLs: {exc}", flush=True)

                if args.window_mode == "fixed-window":
                    # Plan epoch+1's window BEFORE advertising it: close = max(prev_close + duration,
                    # current_block + duration), so miners always get a full window after
                    # latest.json switches to submission_epoch = epoch + 1.
                    try:
                        next_window = ledger.plan_submission_window(args.epoch + 1, advertised=True)
                        print(
                            f"[validator] Submission window for epoch {args.epoch + 1}: blocks "
                            f"{next_window['open_block']}..{next_window['close_block']} "
                            f"(current block {next_window['current_block']})",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[validator] WARNING: failed to plan next submission window: {exc}", flush=True)

                _next_pub_box: dict[str, Any] = {}

                def _bg_publish_next_epoch_setup() -> None:
                    if _mg_next_hotkeys is not None:
                        try:
                            pm_next = publish_epoch_presigned_urls(
                                public_store,
                                submissions_store,
                                epoch=args.epoch + 1,
                                hotkeys_by_uid=_mg_next_hotkeys,
                                expires_in=args.presigned_expires_in,
                                max_bytes=args.max_submission_bytes,
                                max_workers=32,
                                state_db=None,
                            )
                            _next_pub_box["pm_next"] = pm_next
                            print(
                                f"[validator] Published async pre-signed PUT URLs for next epoch {args.epoch + 1}: "
                                f"{pm_next['available_count']} available, {pm_next['skipped_count']} skipped",
                                flush=True,
                            )
                        except Exception as exc:  # noqa: BLE001
                            print(f"[validator] WARNING: failed to publish next-epoch presigned URLs: {exc}", flush=True)
                    try:
                        public_store.update_active_eval_pointers(
                            evaluating_epoch=args.epoch,
                            submission_epoch=args.epoch + 1,
                            submissions_manifest_url=submissions_manifest_url or public_store.public_url(
                                published_submissions_manifest_key(args.epoch)
                            ),
                            live_scores_url=live_scores_url,
                            submission_window=next_window,
                            epoch_duration_blocks=args.epoch_duration_blocks,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[validator] WARNING: failed to update active eval pointers: {exc}", flush=True)

                import threading as _threading
                _next_pub_thread: Optional[_threading.Thread] = _threading.Thread(
                    target=_bg_publish_next_epoch_setup,
                    name=f"next-epoch-pub-{args.epoch + 1}",
                    daemon=True,
                )
                _next_pub_thread.start()

            if dash is not None:
                dash.submissions_manifest_url = submissions_manifest_url
                dash.live_scores_url = live_scores_url

            # Eval seed from the finney block hash at/after the commit cutoff (close_block).
            seed_info = _resolve_eval_seed(args, ledger, state_db)
            eval_seed = int(seed_info["eval_seed"])
            audit_path = _write_eval_audit(args, ledger, public_store, seed_info)
            if not args.dry_run:
                try:
                    from teutonic_m1.storage.publication import publish_eval_audit_start

                    _audit_doc = json.loads(Path(audit_path).read_text(encoding="utf-8"))
                    publish_eval_audit_start(public_store, args.epoch, _audit_doc)
                except Exception as exc:  # noqa: BLE001
                    print(f"[validator] WARNING: published eval_audit.json upload failed: {exc}", flush=True)
            print(
                f"[validator] Epoch {args.epoch} eval seed {eval_seed} "
                f"(source={seed_info.get('eval_seed_source')}, seed_block={seed_info.get('eval_seed_block')}, "
                f"block_hash={seed_info.get('eval_seed_block_hash')}); eval slice "
                f"{args.eval_seqs}x{args.eval_seq_len}={args.eval_seqs * args.eval_seq_len} tokens/round "
                f"(budget={(0.0 if (args.eval_budget_seconds is None and args.dry_run) else (float(config.DEFAULT_EVAL_BUDGET_SECONDS) if args.eval_budget_seconds is None else float(args.eval_budget_seconds))):.0f}s); audit={audit_path}",
                flush=True,
            )

            lcb_scores: dict[int, float] = {}
            live_scores_final: Optional[dict[str, Any]] = None
            shadow_compare: Optional[dict[str, Any]] = None
            pool: Optional[EvalClientPool] = None
            _hm_shadow_thread: Optional[Any] = None
            _hm_shadow_box: dict[str, Any] = {}
            shadow_house_momentum: Optional[dict[str, Any]] = None
            if not refs:
                print(
                    f"[validator] Epoch {args.epoch} closed with 0 verified submissions; advancing cleanly.",
                    flush=True,
                )
                if state_db is not None and base_sha:
                    state_db.update_epoch(args.epoch, next_checkpoint_sha256=base_sha)
            else:
                tok = AutoTokenizer.from_pretrained(str(args.base_checkpoint), trust_remote_code=True)
                sampler = EpochSampler(seed=eval_seed, cache_dir=str(work / "r2_cache"), tokenizer=tok)
                used_eval_docs: set = set()
                eval_doc_ids_by_round: dict[int, list[str]] = {}
                round0_eval_seqs: list[list[int]] = []

                def _sample_round(round_idx: int) -> list[list[int]]:
                    if hasattr(sampler, "sample_eval_round"):
                        seqs, _picked = sampler.sample_eval_round(
                            epoch=args.epoch,
                            round_index=round_idx,
                            eval_tokens=args.eval_seqs * args.eval_seq_len,
                            seq_len=args.eval_seq_len,
                            used_docs=used_eval_docs,
                        )
                        eval_doc_ids_by_round[int(round_idx)] = [str(x) for x in (_picked or [])]
                        if int(round_idx) == 0 and not round0_eval_seqs:
                            round0_eval_seqs.extend(seqs)
                        return seqs
                    ep_data = sampler.sample_epoch(
                        epoch=args.epoch,
                        n_miners=0,
                        train_tokens_per_miner=0,
                        eval_tokens=args.eval_seqs * args.eval_seq_len,
                        seq_len=args.eval_seq_len,
                    )
                    eval_seqs = ep_data.eval_token_lists()
                    _ids = getattr(ep_data, "eval_doc_ids", None)
                    if _ids:
                        eval_doc_ids_by_round[int(round_idx)] = [str(x) for x in _ids]
                    if int(round_idx) == 0 and not round0_eval_seqs:
                        round0_eval_seqs.extend(eval_seqs)
                    return eval_seqs

                # Strict full-layer adapter schema & numerical validation (including effective LoRA norm caps)
                _val_kwargs = {
                    "max_lora_layer_norm": getattr(args, "max_lora_layer_norm", config.MAX_LORA_LAYER_NORM),
                    "max_lora_total_norm": getattr(args, "max_lora_total_norm", config.MAX_LORA_TOTAL_NORM),
                }
                valid_refs = []
                if len(refs) > 1 and args.download_workers > 1:
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=max(1, min(args.download_workers, len(refs)))) as _vex:
                        validation_results = list(
                            _vex.map(lambda rr: validate_adapter(rr.path, **_val_kwargs), refs)
                        )
                else:
                    validation_results = [validate_adapter(r.path, **_val_kwargs) for r in refs]
                for r, vres in zip(refs, validation_results):
                    if not vres.valid:
                        rejected[r.uid] = f"invalid_adapter: {'; '.join(vres.errors[:3])}"
                        print(f"[validator] Rejected uid={r.uid}: {rejected[r.uid]}", flush=True)
                    else:
                        valid_refs.append(r)
                # Direct Optimal-Weight Merge (min_{alpha >= 0} L(W + sum alpha_i dW_i)) replaces
                # uniform-coalition LOO and removes the symmetric opposing-pair/cancellation screen.

                hk_by_uid = {c.uid: c.hotkey for c in ledger.get_commitments(args.epoch)}
                if state_db is not None:
                    for uid, reason in rejected.items():
                        if str(reason).startswith("invalid_adapter"):
                            state_db.upsert_submission(
                                args.epoch, uid, hotkey=hk_by_uid.get(uid, ""),
                                verification_status="rejected", rejection_reason=reason,
                            )

                if not valid_refs:
                    print(
                        f"[validator] Epoch {args.epoch}: 0 valid adapters after pre-eval validation/screening.",
                        flush=True,
                    )
                    if state_db is not None and base_sha:
                        state_db.update_epoch(args.epoch, next_checkpoint_sha256=base_sha)
                else:
                    pool = EvalClientPool(eval_urls, weight_swap=True)
                    try:
                        from teutonic_m1.dashboard.live import base_checkpoint_sha256 as _base_ckpt_sha

                        _expected_base = Path(args.base_checkpoint).resolve()
                        _expected_base_sha = _base_ckpt_sha(_expected_base)
                        # Refuse to score if any eval worker still has a stale base checkpoint loaded.
                        worker_status = pool.prepare_workers(
                            expected_base_path=_expected_base,
                            expected_base_sha=_expected_base_sha,
                        )
                        print(
                            f"[validator] Eval pool: {len(pool)} worker(s) {', '.join(pool.urls)} "
                            f"(shadow_ready={[bool(v.get('shadow_ready') or v.get('snapshotted')) for v in worker_status.values()]}) "
                            f"base={_expected_base} base_sha256={_expected_base_sha} "
                            f"worker_models={sorted({str(v.get('model_path')) for v in worker_status.values()})}",
                            flush=True,
                        )
                        t_eval = time.monotonic()

                        def _on_round_complete(live_payload: dict[str, Any], _res: Any) -> None:
                            print(
                                f"[validator] Epoch {args.epoch} round {live_payload['round']} done "
                                f"({live_payload['n_docs']} docs, {live_payload['n_tokens']} tok, "
                                f"coalition_loss={'n/a' if live_payload['coalition_loss'] is None else format(live_payload['coalition_loss'], '.6f')}, "
                                f"elapsed={live_payload['elapsed_s']:.1f}s/{live_payload['budget_s']:.0f}s)",
                                flush=True,
                            )
                            if not args.dry_run:
                                try:
                                    public_store.publish_live_scores(args.epoch, live_payload)
                                except Exception as exc:  # noqa: BLE001
                                    print(f"[validator] WARNING: live_scores.json upload failed: {exc}", flush=True)
                            if dash is not None:
                                dash.update_live_eval(
                                    live_payload,
                                    submissions_manifest_url=submissions_manifest_url,
                                    live_scores_url=live_scores_url,
                                )

                        eligible_refs = list(valid_refs)
                        _blended_rank = max(1, int(getattr(args, "blended_lora_rank", config.DEFAULT_BLENDED_LORA_RANK)))
                        _embargo_epochs = max(0, int(getattr(args, "submission_privacy_embargo_epochs", config.DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS)))
                        _blended_dir = work / "blended" / f"epoch_{args.epoch:04d}"
                        _ref_path_by_uid = {int(r.uid): r.path for r in eligible_refs}
                        provisional_state: dict[str, Any] = {"result": None, "published": None}

                        def _on_provisional_ready(prov_weights: dict[int, float], prov_loss: float) -> None:
                            from teutonic_m1.protocol.blended_lora import blend_loras

                            prov_weighted = [
                                (_ref_path_by_uid[int(uid)], float(w))
                                for uid, w in sorted(prov_weights.items())
                                if int(uid) in _ref_path_by_uid and float(w) > 0.0
                            ]
                            if not prov_weighted:
                                return
                            bres = blend_loras(
                                prov_weighted,
                                _blended_dir / "provisional",
                                target_rank=_blended_rank,
                                metadata_extra={"role": "provisional", "epoch": str(int(args.epoch))},
                            )
                            if bres.empty or bres.path is None:
                                return
                            provisional_state["result"] = bres
                            print(
                                f"[validator] Blended provisional_lora for epoch {args.epoch}: "
                                f"rank={bres.rank}, pairs={bres.num_lora_pairs}, deltas={bres.num_deltas}, "
                                f"bytes={bres.size_bytes}, loss={prov_loss:.6f} in {bres.elapsed_s:.1f}s",
                                flush=True,
                            )
                            if not args.dry_run:
                                pub_info = public_store.publish_provisional_lora(
                                    epoch=args.epoch,
                                    local_path=bres.path,
                                    sha256=bres.sha256,
                                    size_bytes=bres.size_bytes,
                                    rank=bres.rank,
                                    provisional_loss=prov_loss,
                                )
                                provisional_state["published"] = pub_info
                                print(
                                    f"[validator] Published provisional_lora.safetensors for epoch {args.epoch}: "
                                    f"{pub_info['url']}",
                                    flush=True,
                                )

                        epoch_res, live_scores_final, cum_coal_losses, cum_loo_losses = run_direct_optimal_merge_epoch(
                            pool=pool,
                            valid_refs=valid_refs,
                            sample_round_fn=_sample_round,
                            eval_budget_seconds=(
                                (0.0 if args.dry_run else float(config.DEFAULT_EVAL_BUDGET_SECONDS))
                                if args.eval_budget_seconds is None
                                else (float(args.eval_budget_seconds) if args.window_mode == "fixed-window" else 0.0)
                            ),
                            lcb_z=args.lcb_z,
                            gain_scale=args.gain_scale,
                            eval_seq_len=args.eval_seq_len,
                            epoch=args.epoch,
                            hotkeys_by_uid=hk_by_uid,
                            on_round_complete=_on_round_complete,
                            state_db=state_db,
                            max_attempts=args.eval_max_attempts,
                            progress=None if dash is None else dash.progress,
                            on_progress=None if dash is None else (lambda: dash.publish(force=True)),
                            on_provisional_ready=_on_provisional_ready,
                        )
                        if dash is not None:
                            dash.progress.finish("scoring")
                            dash.publish(force=True)
                        print(
                            f"[validator] Finished direct optimal-weight merge for epoch {args.epoch} "
                            f"({live_scores_final['n_docs']} docs, sweeps={epoch_res.sweeps_completed}, "
                            f"passes={epoch_res.eval_passes}, base_loss={epoch_res.base_mean_loss:.6f}, "
                            f"optimal_loss={epoch_res.optimal_mean_loss:.6f}, "
                            f"active_uids={epoch_res.active_uids}) on {len(pool)} GPU worker(s) "
                            f"in {time.monotonic() - t_eval:.1f}s",
                            flush=True,
                        )
                        standalone_final = live_scores_final.pop("standalone", None) or {}
                        solo_dropped_refs = [r for r in eligible_refs if r.uid not in {v.uid for v in valid_refs}]
                        gated_reward_weights = dict(epoch_res.reward_weights)
                        solo_failed = sorted(
                            int(u) for u, row in (standalone_final.get("miners") or {}).items()
                            if not row.get("solo_passed")
                        )
                        if standalone_final:
                            print(
                                f"[validator] Standalone per-file gate (1/N, round-0 docs) epoch {args.epoch}: "
                                f"base_loss={standalone_final.get('base_loss')} failed={solo_failed}",
                                flush=True,
                            )
                        merge_weights = dict(epoch_res.merge_weights)
                        merge_weight_cap = max(merge_weights.values()) if merge_weights else 0.0
                        winners = [r for r in valid_refs if merge_weights.get(int(r.uid), 0.0) > 0.0]
                        weighted_winners = [(r.path, merge_weights[int(r.uid)]) for r in winners]
                        blended_adapters: list[tuple[str, float]] = []
                        blended_specs: list[dict[str, Any]] = []
                        if winners:
                            from teutonic_m1.protocol.blended_lora import blend_loras

                            prov_res = provisional_state.get("result")
                            if prov_res is not None and not prov_res.empty and prov_res.dir is not None and prov_res.path is not None:
                                blended_adapters.append((str(prov_res.dir), 1.0))
                                blended_specs.append(
                                    {
                                        "role": "provisional",
                                        "object_key": published_provisional_lora_key(args.epoch),
                                        "local_path": str(prov_res.path),
                                        "sha256": str(prov_res.sha256),
                                        "bytes": int(prov_res.size_bytes),
                                        "rank": int(prov_res.rank),
                                        "weight": 1.0,
                                    }
                                )
                                corr_res = blend_loras(
                                    list(weighted_winners) + [(str(prov_res.dir), -1.0)],
                                    _blended_dir / "correction",
                                    target_rank=_blended_rank,
                                    metadata_extra={"role": "correction", "epoch": str(int(args.epoch))},
                                )
                                if not corr_res.empty and corr_res.dir is not None and corr_res.path is not None:
                                    blended_adapters.append((str(corr_res.dir), 1.0))
                                    blended_specs.append(
                                        {
                                            "role": "correction",
                                            "object_key": published_correction_lora_key(args.epoch),
                                            "local_path": str(corr_res.path),
                                            "sha256": str(corr_res.sha256),
                                            "bytes": int(corr_res.size_bytes),
                                            "rank": int(corr_res.rank),
                                            "weight": 1.0,
                                        }
                                    )
                                    print(
                                        f"[validator] Blended correction_lora for epoch {args.epoch}: "
                                        f"rank={corr_res.rank}, pairs={corr_res.num_lora_pairs}, "
                                        f"deltas={corr_res.num_deltas}, bytes={corr_res.size_bytes} "
                                        f"in {corr_res.elapsed_s:.1f}s",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        f"[validator] Provisional LoRA already matched optimal merge for epoch {args.epoch} "
                                        "(correction_lora empty/omitted).",
                                        flush=True,
                                    )
                            else:
                                merged_blend = blend_loras(
                                    weighted_winners,
                                    _blended_dir / "merged",
                                    target_rank=_blended_rank,
                                    metadata_extra={"role": "merged", "epoch": str(int(args.epoch))},
                                )
                                if not merged_blend.empty and merged_blend.dir is not None and merged_blend.path is not None:
                                    blended_adapters.append((str(merged_blend.dir), 1.0))
                                    blended_specs.append(
                                        {
                                            "role": "merged",
                                            "object_key": published_merged_lora_key(args.epoch),
                                            "local_path": str(merged_blend.path),
                                            "sha256": str(merged_blend.sha256),
                                            "bytes": int(merged_blend.size_bytes),
                                            "rank": int(merged_blend.rank),
                                            "weight": 1.0,
                                        }
                                    )
                        merge_inputs = blended_adapters if blended_adapters else weighted_winners
                        optimal_merge_summary: dict[str, Any] = {
                            "scoring_mode": SCORING_MODE_DIRECT_OPTIMAL_MERGE,
                            "base_loss": epoch_res.base_mean_loss,
                            "optimal_merge_loss": epoch_res.optimal_mean_loss,
                            "optimal_merge_gain": epoch_res.base_mean_loss - epoch_res.optimal_mean_loss,
                            "optimal_merge_weights": {str(int(u)): float(w) for u, w in sorted(merge_weights.items())},
                            "active_uids": [int(u) for u in epoch_res.active_uids],
                            "sweeps_completed": int(epoch_res.sweeps_completed),
                            "eval_passes": int(epoch_res.eval_passes),
                            "converged": bool(epoch_res.converged),
                            "blended_lora_mode": bool(blended_specs),
                        }
                        optimal_merge_trace = getattr(epoch_res, "optimization_trace", None)
                        post_merge_gate: Optional[dict[str, Any]] = None
                        if winners:
                            t_gate = time.monotonic()
                            # Fresh held-out batch (round 1) so post-merge gate verifies out-of-sample gain
                            # on the EXACT blended update W_t + Delta_prov + Delta_corr!
                            gate_eval_seqs = _sample_round(1)
                            post_merge_gate = evaluate_post_merge_gate(
                                pool, gate_eval_seqs, merge_inputs,
                                known_base_loss=None,
                            )
                            print(
                                f"[validator] Post-merge eval gate (fresh held-out batch) for epoch {args.epoch}: "
                                f"accepted={post_merge_gate['accepted']} "
                                f"base_loss={post_merge_gate['base_loss']} "
                                f"candidate_merged_loss={post_merge_gate['candidate_merged_loss']} "
                                f"max_alpha={merge_weight_cap:.6f} "
                                f"reason={post_merge_gate['reason']} "
                                f"in {time.monotonic() - t_gate:.1f}s",
                                flush=True,
                            )
                            if state_db is not None:
                                persist_post_merge_gate_losses(state_db, args.epoch, post_merge_gate)
                            if live_scores_final is not None:
                                live_scores_final["post_merge_gate"] = {
                                    "accepted": post_merge_gate["accepted"],
                                    "base_loss": post_merge_gate["base_loss"],
                                    "candidate_merged_loss": post_merge_gate["candidate_merged_loss"],
                                    "reason": post_merge_gate["reason"],
                                }
                                if not args.dry_run:
                                    try:
                                        public_store.publish_live_scores(args.epoch, live_scores_final)
                                    except Exception as exc:  # noqa: BLE001
                                        print(
                                            f"[validator] WARNING: live_scores gate upload failed: {exc}",
                                            flush=True,
                                        )
                        # Shadow-only house momentum pass (off critical path: runs in background thread
                        # overlapping checkpoint write, publish, set_weights, and audit; never blocks publish/weights).
                        _hm_enabled = bool(getattr(args, "shadow_house_momentum", True))
                        try:
                            from teutonic_m1.protocol import house_momentum as _hm
                            import threading as _hm_threading

                            _hm_enabled = _hm_enabled and _hm.shadow_house_momentum_enabled()
                            if _hm_enabled:
                                _mom = _hm.load_momentum_for_epoch(work, args.epoch)
                                if _mom is None:
                                    shadow_house_momentum = {
                                        "schema_version": 1,
                                        "mode": "shadow_house_momentum",
                                        "status": "skipped",
                                        "skipped_reason": "no_momentum_lora",
                                        "live_unchanged": True,
                                        "epoch": int(args.epoch),
                                    }
                                    print(_hm.summary_line(args.epoch, shadow_house_momentum), flush=True)
                                else:
                                    _live_weighted = [
                                        (r.path, int(r.uid), float(merge_weights.get(int(r.uid), 0.0)))
                                        for r in valid_refs
                                        if float(merge_weights.get(int(r.uid), 0.0)) > 0.0
                                    ]
                                    _live_gains = {
                                        int(u): float(mr.marginal_gain)
                                        for u, mr in (epoch_res.results or {}).items()
                                    }
                                    _hm_eval_seqs = list(round0_eval_seqs)
                                    _hm_live_inputs = list(merge_inputs) if merge_inputs else None
                                    _hm_base_loss = epoch_res.base_mean_loss
                                    _hm_opt_loss = epoch_res.optimal_mean_loss

                                    def _run_hm_shadow_bg() -> None:
                                        try:
                                            _hm_shadow_box["result"] = _hm.run_shadow_house_momentum(
                                                pool,
                                                _hm_eval_seqs,
                                                epoch=args.epoch,
                                                momentum=_mom,
                                                live_weighted=_live_weighted,
                                                live_merge_inputs=_hm_live_inputs,
                                                base_loss=_hm_base_loss,
                                                live_optimal_loss=_hm_opt_loss,
                                                live_marginal_gains=_live_gains,
                                            )
                                        except Exception as _exc:  # noqa: BLE001 - shadow must never fail the epoch
                                            print(
                                                f"[validator] WARNING: shadow house-momentum eval failed for epoch {args.epoch}: "
                                                f"{type(_exc).__name__}: {_exc}",
                                                flush=True,
                                            )
                                            _hm_shadow_box["result"] = {
                                                "schema_version": 1,
                                                "mode": "shadow_house_momentum",
                                                "status": "error",
                                                "live_unchanged": True,
                                                "epoch": int(args.epoch),
                                                "error": f"{type(_exc).__name__}: {_exc}",
                                            }

                                    if args.dry_run:
                                        _run_hm_shadow_bg()
                                        shadow_house_momentum = _hm_shadow_box.get("result")
                                    else:
                                        _hm_shadow_thread = _hm_threading.Thread(
                                            target=_run_hm_shadow_bg,
                                            name=f"shadow-hm-{args.epoch}",
                                            daemon=True,
                                        )
                                        _hm_shadow_thread.start()
                        except Exception as exc:  # noqa: BLE001 - shadow must never fail the epoch
                            print(
                                f"[validator] WARNING: shadow house-momentum eval failed for epoch {args.epoch}: "
                                f"{type(exc).__name__}: {exc}",
                                flush=True,
                            )
                            shadow_house_momentum = {
                                "schema_version": 1,
                                "mode": "shadow_house_momentum",
                                "status": "error",
                                "live_unchanged": True,
                                "epoch": int(args.epoch),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                    finally:
                        if _hm_shadow_thread is None and pool is not None:
                            pool.close()
                            pool = None

                    lcb_scores = epoch_res.lcb_scores
                    if state_db is not None:
                        full_key = coalition_key_for(r.uid for r in valid_refs)
                        if valid_refs:
                            if state_db.get_eval_job(args.epoch, "coalition", full_key) is None:
                                state_db.start_eval_job(args.epoch, "coalition", full_key)
                            state_db.complete_eval_job(
                                args.epoch, "coalition", full_key,
                                mean_loss=float(epoch_res.coalition_mean_loss),
                                per_doc_losses=cum_coal_losses,
                            )
                        for r in valid_refs:
                            if int(r.uid) in cum_loo_losses:
                                others = [o for o in winners if int(o.uid) != int(r.uid)]
                                loo_key = f"left_out={int(r.uid)}|opt_merge|{coalition_key_for(o.uid for o in others)}"
                                if state_db.get_eval_job(args.epoch, "loo", loo_key) is None:
                                    state_db.start_eval_job(args.epoch, "loo", loo_key)
                                state_db.complete_eval_job(
                                    args.epoch, "loo", loo_key,
                                    mean_loss=float(epoch_res.results[int(r.uid)].loo_mean_loss),
                                    per_doc_losses=cum_loo_losses[int(r.uid)],
                                )
                        for uid, mr in epoch_res.results.items():
                            state_db.upsert_score(
                                args.epoch, uid, hotkey=hk_by_uid.get(int(uid)),
                                raw_delta=float(mr.marginal_gain), marginal_lcb=float(mr.marginal_gain),
                                normalized_weight=float(gated_reward_weights.get(int(uid), 0.0)),
                                status="computed",
                            )
                        # Solo-failed files never entered the coalition: keep them visible with
                        # zero pay (their solo_loss/solo_delta/solo_passed stay in the published
                        # standalone_gate, rebuilt from the base/solo eval_jobs).
                        for r in solo_dropped_refs:
                            state_db.upsert_score(
                                args.epoch, int(r.uid), hotkey=hk_by_uid.get(int(r.uid)),
                                raw_delta=0.0, marginal_lcb=0.0, normalized_weight=0.0,
                                status="computed",
                            )

                    if winners and post_merge_gate is not None and not post_merge_gate["accepted"]:
                        from teutonic_m1.protocol.merge import read_local_checkpoint_sha256

                        next_epoch = args.epoch + 1
                        kept_base_sha = base_sha or read_local_checkpoint_sha256(args.base_checkpoint) or ""
                        print(
                            f"[validator] Skipping merge for epoch {args.epoch} "
                            f"({post_merge_gate['reason']}); keeping base checkpoint {args.base_checkpoint}",
                            flush=True,
                        )
                        if state_db is not None and kept_base_sha:
                            state_db.update_epoch(args.epoch, next_checkpoint_sha256=kept_base_sha)
                        if not args.dry_run:
                            chain_pub = public_store.publish_lora_chain_epoch(
                                epoch=args.epoch,
                                next_epoch=next_epoch,
                                parent_epoch=args.epoch,
                                parent_checkpoint_sha256=kept_base_sha,
                                merged_checkpoint_sha256=kept_base_sha,
                                merged_lora_sha256=None,
                                winning_deltas=[],
                                full_snapshot_available=False,
                                extra_manifest={
                                    "merge_skipped": True,
                                    "merge_skipped_reason": post_merge_gate["reason"],
                                    "base_loss": post_merge_gate["base_loss"],
                                    "candidate_merged_loss": post_merge_gate["candidate_merged_loss"],
                                    "merge_weight_cap": merge_weight_cap,
                                    "skipped_candidate_uids": [int(r.uid) for r in sorted(winners, key=lambda x: int(x.uid))],
                                },
                            )
                            public_store.publish_latest_pointer(
                                current_epoch=next_epoch,
                                checkpoint_sha256=kept_base_sha,
                                netuid=args.netuid,
                                mecid=args.mecid,
                                channel=args.channel,
                                extra={
                                    "sync_mode": "lora-chain",
                                    "submission_epoch": next_epoch,
                                    "merged_checkpoint_sha256": kept_base_sha,
                                    "parent_checkpoint_sha256": kept_base_sha,
                                    "merge_skipped": True,
                                    "merge_skipped_reason": post_merge_gate["reason"],
                                    "chain_index_key": CHAIN_INDEX_KEY,
                                    "chain_index_url": chain_pub["chain_index_url"],
                                    "merge_manifest_url": chain_pub["merge_manifest_url"],
                                    "latest_full_snapshot_epoch": chain_pub["chain_index"]["latest_full_snapshot_epoch"],
                                    "full_snapshot_available": False,
                                },
                                clear_provisional=True,
                            )
                    elif winners:
                        from teutonic_m1.protocol.merge import read_local_checkpoint_sha256

                        next_epoch = args.epoch + 1
                        next_ckpt = work / "checkpoints" / f"epoch_{next_epoch:04d}"
                        merged_before = _existing_merge_matches(next_ckpt, merge_inputs, args.epoch)
                        if merged_before:
                            print(
                                f"[validator] Reusing existing merged checkpoint {next_ckpt} (merge_manifest matches winners)",
                                flush=True,
                            )
                            _mm_data = json.loads((next_ckpt / "merge_manifest.json").read_text(encoding="utf-8"))
                            from teutonic_m1.contracts import MergeManifest

                            merged_manifest = MergeManifest(
                                epoch=args.epoch,
                                base_sha256_before=str(_mm_data.get("parent_checkpoint_sha256") or _mm_data["base_sha256_before"]),
                                base_sha256_after=str(_mm_data.get("merged_checkpoint_sha256") or _mm_data["base_sha256_after"]),
                                merged_lora_sha256=_mm_data.get("merged_lora_sha256"),
                                entries=_mm_data.get("entries", []),
                            )
                        else:
                            cached_base_sha = read_local_checkpoint_sha256(args.base_checkpoint)
                            merged_manifest = merge_loras(
                                args.base_checkpoint,
                                merge_inputs,
                                next_ckpt,
                                epoch=args.epoch,
                                base_sha256_before=cached_base_sha,
                            )
                        if not args.dry_run:
                            winning_deltas_payload = [
                                {
                                    "uid": int(r.uid),
                                    "hotkey": hk_by_uid.get(int(r.uid), ""),
                                    "local_path": str(_resolve_adapter_safetensors(Path(r.path))),
                                    "object_key": published_delta_key(args.epoch, int(r.uid)),
                                    "sha256": str(r.sha256),
                                    "weight": float(merge_weights[r.uid]),
                                    "pay_weight": float(gated_reward_weights.get(int(r.uid), 0.0)),
                                }
                                for r in sorted(winners, key=lambda x: int(x.uid))
                            ]
                            chain_pub = public_store.publish_lora_chain_epoch(
                                epoch=args.epoch,
                                next_epoch=next_epoch,
                                parent_epoch=args.epoch,
                                parent_checkpoint_sha256=merged_manifest.base_sha256_before,
                                merged_checkpoint_sha256=merged_manifest.base_sha256_after,
                                merged_lora_sha256=merged_manifest.merged_lora_sha256,
                                winning_deltas=winning_deltas_payload,
                                blended_loras=blended_specs or None,
                                upload_winning_deltas=(_embargo_epochs <= 0),
                                full_snapshot_available=False,
                                extra_manifest={
                                    "scoring_mode": SCORING_MODE_DIRECT_OPTIMAL_MERGE,
                                    "merge_skipped": False,
                                    "base_loss": None if post_merge_gate is None else post_merge_gate["base_loss"],
                                    "candidate_merged_loss": None if post_merge_gate is None else post_merge_gate["candidate_merged_loss"],
                                    "optimal_merge_loss": epoch_res.optimal_mean_loss,
                                    "optimal_merge_weights": {str(int(u)): float(w) for u, w in sorted(merge_weights.items())},
                                    "merge_weight_cap": merge_weight_cap,
                                    "submissions_public": (_embargo_epochs <= 0),
                                    "submissions_embargo_epochs": _embargo_epochs,
                                    "submissions_public_after_epoch": int(args.epoch + _embargo_epochs),
                                },
                            )
                            if state_db is not None:
                                state_db.update_epoch(
                                    args.epoch,
                                    next_checkpoint_sha256=merged_manifest.base_sha256_after,
                                )
                            public_store.publish_latest_pointer(
                                current_epoch=next_epoch,
                                checkpoint_sha256=merged_manifest.base_sha256_after,
                                netuid=args.netuid,
                                mecid=args.mecid,
                                channel=args.channel,
                                extra={
                                    "sync_mode": "lora-chain",
                                    "submission_epoch": next_epoch,
                                    "merged_checkpoint_sha256": merged_manifest.base_sha256_after,
                                    "parent_checkpoint_sha256": merged_manifest.base_sha256_before,
                                    "chain_index_key": CHAIN_INDEX_KEY,
                                    "chain_index_url": chain_pub["chain_index_url"],
                                    "merge_manifest_url": chain_pub["merge_manifest_url"],
                                    "blended_loras": chain_pub["merge_manifest"].get("blended_loras") or [],
                                    "latest_full_snapshot_epoch": chain_pub["chain_index"]["latest_full_snapshot_epoch"],
                                    "full_snapshot_available": False,
                                },
                                clear_provisional=True,
                            )
                            if should_trigger_snapshot(next_epoch, args.snapshot_every_epochs):
                                snap_info = spawn_background_snapshot(
                                    epoch=next_epoch,
                                    checkpoint_dir=next_ckpt,
                                    work_dir=work,
                                    r2_env=args.r2_env,
                                    netuid=args.netuid,
                                    mecid=args.mecid,
                                    channel=args.channel,
                                    log_dir=args.snapshot_log_dir,
                                    keep_full_snapshots=args.keep_full_snapshots,
                                )
                                print(
                                    f"[validator] Spawned background full-checkpoint snapshot for epoch {next_epoch} "
                                    f"(pid={snap_info['pid']}, log={snap_info['log_path']})",
                                    flush=True,
                                )

            # Ensure async next-epoch presigned URL publication thread finished and record in state_db on main thread.
            _npt = locals().get("_next_pub_thread")
            if _npt is not None:
                _npt.join(timeout=60.0)
                _pm_next = locals().get("_next_pub_box", {}).get("pm_next")
                if _pm_next is not None and state_db is not None:
                    try:
                        from teutonic_m1.storage.r2 import presigned_manifest_key
                        state_db.ensure_epoch(int(args.epoch + 1))
                        state_db.record_presigned_manifest(
                            int(args.epoch + 1),
                            _pm_next,
                            manifest_key=presigned_manifest_key(args.epoch + 1),
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[validator] WARNING: failed to record next-epoch presigned manifest in state_db: {exc}", flush=True)

            # Collect background shadow house-momentum result if already done (non-blocking) so audit can include it.
            if _hm_shadow_thread is not None and not _hm_shadow_thread.is_alive():
                _hm_shadow_thread.join(timeout=0.0)
                _hm_shadow_thread = None
                shadow_house_momentum = _hm_shadow_box.get("result")

            # Rolling 10-epoch weights & hourly set_weights cadence
            rolling_info: Optional[dict[str, Any]] = None
            if state_db is not None:
                rolling_info = compute_rolling_weights(
                    state_db,
                    current_epoch=args.epoch,
                    window_epochs=args.weights_window_epochs,
                )
            weights_due, weights_reason, next_weights_utc = should_submit_weights(
                state_db,
                current_epoch=args.epoch,
                interval_seconds=args.weights_interval_seconds,
                interval_epochs=args.weights_interval_epochs,
            )

            wres: dict[str, Any]
            if not lcb_scores and (not rolling_info or not rolling_info["normalized_weights"]):
                wres = {
                    "skipped": True,
                    "reason": "empty_epoch_no_rolling_weights",
                    "next_due_utc": next_weights_utc,
                }
                print(f"[validator] Skipping set_weights for empty epoch {args.epoch}", flush=True)
            elif not weights_due and not args.dry_run:
                wres = {
                    "skipped": True,
                    "reason": weights_reason,
                    "next_due_utc": next_weights_utc,
                    "rolling_window_epochs": rolling_info["window_epochs"] if rolling_info else [],
                    "rolling_weights": rolling_info["normalized_weights"] if rolling_info else {},
                }
                print(
                    f"[validator] Skipping hourly set_weights for epoch {args.epoch}: {weights_reason} "
                    f"(next due {next_weights_utc})",
                    flush=True,
                )
            else:
                kp = None if args.dry_run else _load_keypair(args.key_uri, args.keyfile)
                if kp is not None:
                    _wait_for_weights_rate_limit(ledger, kp)
                if rolling_info is not None and rolling_info["window_size"] > 0 and hasattr(ledger, "set_normalized_weights"):
                    wres = ledger.set_normalized_weights(
                        keypair=kp,
                        normalized_weights=rolling_info["normalized_weights"],
                        burn_uid=BURN_UID,
                        dry_run=args.dry_run,
                        epoch=args.epoch,
                        window_epochs=rolling_info["window_epochs"],
                    )
                else:
                    wres = ledger.set_epoch_weights(
                        keypair=kp,
                        lcb_scores=lcb_scores,
                        gain_scale=args.gain_scale,
                        burn_uid=BURN_UID,
                        dry_run=args.dry_run,
                        epoch=args.epoch,
                        hotkeys_by_uid={c.uid: c.hotkey for c in ledger.get_commitments(args.epoch)},
                    )
                if state_db is not None and args.dry_run:
                    dests, ws = wres["dests"], wres["weights"]
                    for uid, w in zip(dests, ws):
                        state_db.upsert_score(args.epoch, int(uid), weight_u16=int(w))

            if state_db is not None and not args.dry_run:
                # Full public audit record: eval_results.json, eval_audit.json (+ eval doc ids),
                # per_doc_losses.json, weights.json, and artifact links in latest.json / chain_index.json.
                try:
                    from teutonic_m1.dashboard.live import base_checkpoint_sha256 as _pub_base_sha
                    from teutonic_m1.storage.publication import db_epoch_list, publish_epoch_artifacts

                    try:
                        _audit_final = json.loads(Path(audit_path).read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        _audit_final = None
                    _pub = publish_epoch_artifacts(
                        state_db,
                        public_store,
                        args.epoch,
                        local_dir=work / "published" / f"epoch_{args.epoch:04d}",
                        index_epochs=sorted(set(db_epoch_list(state_db)) | {int(args.epoch)}),
                        audit=_audit_final,
                        eval_docs=locals().get("eval_doc_ids_by_round") or {},
                        base_checkpoint_sha256=_pub_base_sha(args.base_checkpoint),
                        rolling_info=rolling_info,
                        weights_result=wres,
                        rejected=rejected,
                        lcb_z=args.lcb_z,
                        gain_scale=args.gain_scale,
                        eval_seq_len=args.eval_seq_len,
                        status="published",
                        scoring_mode=SCORING_MODE_DIRECT_OPTIMAL_MERGE,
                        optimal_merge=locals().get("optimal_merge_summary"),
                        optimal_merge_trace=locals().get("optimal_merge_trace"),
                        shadow_house_momentum=locals().get("shadow_house_momentum"),
                    )
                    print(
                        f"[validator] Published epoch {args.epoch} audit artifacts: "
                        + ", ".join(sorted(_pub["uploaded"])),
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 - publication must never fail the epoch
                    print(f"[validator] WARNING: epoch audit artifact publication failed: {exc}", flush=True)

                _embargo_release = max(0, int(getattr(args, "submission_privacy_embargo_epochs", config.DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS)))
                if _embargo_release > 0:
                    try:
                        _rel = release_embargoed_submissions(
                            current_epoch=args.epoch,
                            embargo_epochs=_embargo_release,
                            public_store=public_store,
                            submissions_store=submissions_store,
                            state_db=state_db,
                            work_dir=work,
                            max_workers=min(8, max(1, args.download_workers)),
                        )
                        if _rel["released_epochs"] or _rel["errors"]:
                            print(
                                f"[validator] Embargoed submissions release sweep at epoch {args.epoch}: "
                                f"released={_rel['released_epochs']} errors={_rel['errors']}",
                                flush=True,
                            )
                    except Exception as exc:  # noqa: BLE001 - archival release must never fail the epoch
                        print(f"[validator] WARNING: embargoed submissions release sweep failed: {exc}", flush=True)
                state_db.update_epoch(args.epoch, status="published")

            if dash is not None:
                if dash.progress.snapshot()["status"] != "done":
                    dash.progress.finish("done")
                dash.set_status("published" if state_db is None or not args.dry_run else "scored")

            # Post-publish house-momentum shadow finalization & detached CPU EMA update (never blocks publish/weights).
            try:
                from teutonic_m1.protocol import house_momentum as _hm

                if _hm_shadow_thread is not None:
                    _hm_shadow_thread.join(timeout=300.0)
                    if _hm_shadow_thread.is_alive():
                        print(
                            f"[validator] WARNING: shadow house-momentum thread still running after post-publish wait "
                            f"for epoch {args.epoch}; proceeding without blocking restart",
                            flush=True,
                        )
                    else:
                        shadow_house_momentum = _hm_shadow_box.get("result")
                    _hm_shadow_thread = None

                if pool is not None:
                    pool.close()
                    pool = None

                if bool(getattr(args, "shadow_house_momentum", True)) and _hm.shadow_house_momentum_enabled():
                    _gate = locals().get("post_merge_gate")
                    _applied = bool(locals().get("winners")) and (_gate is None or bool(_gate.get("accepted")))
                    _comps = _hm.merged_epoch_components(
                        blended_adapters=locals().get("blended_adapters"),
                        weighted_winners=locals().get("weighted_winners"),
                    )
                    _shm = shadow_house_momentum
                    if isinstance(_shm, dict):
                        _shm = dict(_shm)
                        _shm["merge_applied"] = _applied
                        _hm.persist_shadow_result(work, args.epoch, _shm)
                        shadow_house_momentum = _shm
                    if args.dry_run:
                        _hm_update = _hm.update_house_momentum(
                            work,
                            epoch=args.epoch,
                            merged_components=_comps,
                            beta=float(getattr(args, "house_momentum_beta", 0.5)),
                            rank=max(1, int(getattr(args, "house_momentum_rank", 256))),
                            device="cpu",
                            applied=_applied,
                        )
                        if isinstance(_shm, dict):
                            _shm = dict(_shm)
                            _shm["momentum_update_after_epoch"] = _hm_update
                            _hm.persist_shadow_result(work, args.epoch, _shm)
                        print(_hm.summary_line(args.epoch, _shm, _hm_update), flush=True)
                    else:
                        if isinstance(_shm, dict):
                            print(_hm.summary_line(args.epoch, _shm, None), flush=True)
                        _hm_bg = spawn_background_momentum_update(
                            work_dir=work,
                            epoch=args.epoch,
                            merged_components=_comps,
                            beta=float(getattr(args, "house_momentum_beta", 0.5)),
                            rank=max(1, int(getattr(args, "house_momentum_rank", 256))),
                            applied=_applied,
                            log_dir=getattr(args, "snapshot_log_dir", None),
                        )
                        print(
                            f"[validator] Spawned background house-momentum EMA update for epoch {args.epoch} "
                            f"(pid={_hm_bg['pid']}, log={_hm_bg['log_path']})",
                            flush=True,
                        )
                    if dash is not None:
                        try:
                            dash.publish(force=True)
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as exc:  # noqa: BLE001 - momentum bookkeeping must never fail the epoch
                print(
                    f"[validator] WARNING: house momentum update failed for epoch {args.epoch}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

            print(
                json.dumps(
                    {
                        "epoch": args.epoch,
                        "window_mode": args.window_mode,
                        "lcb_scores": lcb_scores,
                        "rolling_weights": rolling_info,
                        "weights_tx": wres,
                        "submissions_manifest_url": submissions_manifest_url,
                        "live_scores_url": live_scores_url,
                        "scoring_mode": SCORING_MODE_DIRECT_OPTIMAL_MERGE,
                        "optimal_merge": locals().get("optimal_merge_summary"),
                        "rounds_completed": None if live_scores_final is None else live_scores_final["rounds_completed"],
                        "eval_audit": {
                            k: seed_info.get(k)
                            for k in ("eval_seed", "eval_seed_block", "eval_seed_block_hash", "eval_seed_source")
                        },
                    },
                    indent=2,
                )
            )
        except BaseException:
            if dash is not None:
                try:
                    dash.progress.finish("failed")
                    dash.set_status("failed" if ledger.is_closed(args.epoch) else "collecting")
                except Exception:  # noqa: BLE001
                    pass
            if state_db is not None:
                cur = state_db.get_epoch(args.epoch)
                if (
                    cur is not None
                    and cur["status"] != "published"
                    and ledger.is_closed(args.epoch)
                ):
                    # Only a failure after the epoch closed (ingest/eval/publish) marks it failed;
                    # an interruption while still collecting commitments leaves it resumable as open.
                    state_db.update_epoch(args.epoch, status="failed")
            raise
        finally:
            ledger.close()
            if state_db is not None:
                state_db.close()
        return 0

    return 2
