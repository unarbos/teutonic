"""Public CLI entrypoints for Teutonic Mechanism 1: teutonic-miner and teutonic-validator."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from teutonic_m1 import config
from teutonic_m1.chain.finney import (
    BURN_UID,
    DEFAULT_CHANNEL,
    DEFAULT_MECID,
    DEFAULT_NETUID,
    FINNEY_WS_URL,
    FinneyChainLedger,
    scores_to_u16_weights,
)
from teutonic_m1.protocol.crypto import commitment_hash, encrypt_lora, generate_keypair
from teutonic_m1.protocol.loo_lcb import score_epoch_loo_lcb
from teutonic_m1.storage.r2 import (
    DEFAULT_R2_PUBLIC_URL,
    R2ArtifactStore,
    R2Config,
    download_checkpoint,
    fetch_latest_manifest,
)


def _load_keypair(mnemonic_or_uri: Optional[str], keyfile: Optional[str]) -> object:
    from substrateinterface import Keypair

    if mnemonic_or_uri:
        if mnemonic_or_uri.startswith("//"):
            return Keypair.create_from_uri(mnemonic_or_uri)
        return Keypair.create_from_mnemonic(mnemonic_or_uri)
    if keyfile:
        raw = Path(keyfile).read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            if "secretPhrase" in data:
                return Keypair.create_from_mnemonic(data["secretPhrase"])
            if "secretSeed" in data:
                return Keypair.create_from_seed(data["secretSeed"])
        if raw.startswith("//"):
            return Keypair.create_from_uri(raw)
        return Keypair.create_from_mnemonic(raw)
    raise ValueError("Provide --key-uri / --keyfile (or use --dry-run)")


def _build_miner_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="teutonic-miner",
        description="Teutonic Mechanism 1 (SN3) public miner CLI",
    )
    p.add_argument("--r2-base-url", default=DEFAULT_R2_PUBLIC_URL, help="Public R2 model bucket base URL")
    p.add_argument("--ws-url", default=FINNEY_WS_URL, help="Bittensor finney WebSocket RPC URL")
    p.add_argument("--netuid", type=int, default=DEFAULT_NETUID)
    p.add_argument("--mecid", type=int, default=DEFAULT_MECID)
    p.add_argument("--channel", type=int, default=DEFAULT_CHANNEL)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show latest R2 epoch manifest and SN3 commit burn info")

    p_dl = sub.add_parser("download", help="Download and SHA-256 verify an epoch checkpoint from R2")
    p_dl.add_argument("--epoch", type=int, default=None, help="Epoch to download (default: latest.json)")
    p_dl.add_argument("--dest", type=Path, required=True, help="Destination checkpoint directory")
    p_dl.add_argument("--workers", type=int, default=4)

    p_commit = sub.add_parser("commit", help="Commit an encrypted LoRA URL on finney SN3")
    p_commit.add_argument("--epoch", type=int, required=True)
    p_commit.add_argument("--ciphertext", type=Path, required=True, help="Path to encrypted .enc file")
    p_commit.add_argument("--url", required=True, help="Public HTTPS URL where ciphertext is hosted")
    p_commit.add_argument("--hotkey", required=True, help="Miner hotkey SS58 address")
    p_commit.add_argument("--key-uri", default=None, help="Signing mnemonic or //URI (coldkey/hotkey)")
    p_commit.add_argument("--keyfile", default=None, help="Path to keyfile JSON or mnemonic")
    p_commit.add_argument("--max-burn-rao", type=int, default=None)
    p_commit.add_argument("--dry-run", action="store_true", help="Compose and verify call without submitting")

    p_run = sub.add_parser("run", help="End-to-end: download latest -> train LoRA -> encrypt -> commit on SN3")
    p_run.add_argument("--work-dir", type=Path, default=Path("./miner_work"))
    p_run.add_argument("--uid", type=int, required=True)
    p_run.add_argument("--hotkey", required=True, help="Miner hotkey SS58 address")
    p_run.add_argument("--public-url", required=True, help="Public HTTPS URL where .enc will be reachable")
    p_run.add_argument("--upload-cmd", default=None, help="Shell command template with {file} to upload .enc")
    p_run.add_argument("--steps", type=int, default=50)
    p_run.add_argument("--lr", type=float, default=1e-4)
    p_run.add_argument("--seq-len", type=int, default=2048)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--data-cache", type=Path, default=Path("./r2_cache"))
    p_run.add_argument("--validator-pubkey", default=None, help="Override validator X25519 pubkey hex")
    p_run.add_argument("--key-uri", default=None)
    p_run.add_argument("--keyfile", default=None)
    p_run.add_argument("--max-burn-rao", type=int, default=None)
    p_run.add_argument("--dry-run", action="store_true")
    return p


def miner_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_miner_parser()
    args = parser.parse_args(argv)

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

    if args.cmd == "download":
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
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "commit":
        chash = commitment_hash(args.ciphertext)
        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
        try:
            kp = None if args.dry_run else _load_keypair(args.key_uri, args.keyfile)
            res = ledger.commit_lora(
                keypair=kp,
                hotkey_ss58=args.hotkey,
                epoch=args.epoch,
                commitment_hex=chash,
                url=args.url,
                max_burn_rao=args.max_burn_rao,
                dry_run=args.dry_run,
            )
        finally:
            ledger.close()
        res["commitment_sha256"] = chash
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "run":
        from transformers import AutoTokenizer
        from teutonic_m1.data.teutonic_dataset import EpochSampler
        from teutonic_m1.trainer.train_lora import train_full_layer

        latest = fetch_latest_manifest(args.r2_base_url)
        epoch = int(latest["current_epoch"])
        vpub = args.validator_pubkey or latest["validator_x25519_pubkey"]

        work = args.work_dir.resolve()
        ckpt_dir = work / "checkpoints" / f"epoch_{epoch:04d}"
        lora_dir = work / "loras" / f"epoch_{epoch:04d}_uid_{args.uid}"
        enc_path = work / "encrypted" / f"epoch_{epoch:04d}_uid_{args.uid}.enc"
        enc_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"[miner] Downloading & verifying epoch {epoch} checkpoint from {args.r2_base_url}...", flush=True)
        download_checkpoint(args.r2_base_url, epoch, ckpt_dir, verify_sha256=True)

        tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
        sampler = EpochSampler(seed=args.seed, cache_dir=str(args.data_cache), tokenizer=tok)
        batch = sampler.sample_training_batch(
            epoch=epoch, uid=args.uid, n_sequences=args.steps, seq_len=args.seq_len
        )

        print(f"[miner] Training rank-{config.DEFAULT_LORA_RANK} full-layer adapter ({args.steps} steps)...", flush=True)
        train_full_layer(
            base_dir=str(ckpt_dir),
            tokens=batch,
            out_dir=str(lora_dir),
            rank=config.DEFAULT_LORA_RANK,
            alpha=config.DEFAULT_LORA_ALPHA,
            lr=args.lr,
            steps=args.steps,
            seed=args.seed,
            uid=args.uid,
            epoch=epoch,
            save_dtype="bfloat16",
        )

        print(f"[miner] Encrypting LoRA to validator pubkey {vpub[:16]}...", flush=True)
        encrypt_lora(lora_dir, vpub, enc_path)
        chash = commitment_hash(enc_path)

        if args.upload_cmd:
            cmd = args.upload_cmd.format(file=str(enc_path))
            subprocess.run(cmd, shell=True, check=True)

        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
        )
        try:
            kp = None if args.dry_run else _load_keypair(args.key_uri, args.keyfile)
            res = ledger.commit_lora(
                keypair=kp,
                hotkey_ss58=args.hotkey,
                epoch=epoch,
                commitment_hex=chash,
                url=args.public_url,
                max_burn_rao=args.max_burn_rao,
                dry_run=args.dry_run,
            )
        finally:
            ledger.close()
        res["epoch"] = epoch
        res["commitment_sha256"] = chash
        print(json.dumps(res, indent=2, sort_keys=True))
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
    p.add_argument("--r2-env", type=Path, default=None, help="Optional .env file with TEUTONIC_R2_* credentials")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show live SN3 metagraph, commit burn configs, and active channel commitments")

    p_kg = sub.add_parser("keygen", help="Generate a new X25519 validator keypair")
    p_kg.add_argument("--private-key-out", type=Path, required=True, help="Output file for private key hex (chmod 600)")

    p_pub = sub.add_parser("publish-checkpoint", help="Publish a checkpoint directory and latest.json to R2")
    p_pub.add_argument("--checkpoint-dir", type=Path, required=True)
    p_pub.add_argument("--epoch", type=int, required=True)
    p_pub.add_argument("--validator-pubkey", required=True, help="Validator X25519 public key hex")
    p_pub.add_argument("--workers", type=int, default=4)

    p_w = sub.add_parser("set-weights", help="Convert LOO+LCB scores JSON to u16 weights (burn surplus to UID 0)")
    p_w.add_argument("--scores-json", type=Path, required=True, help="JSON map of {uid: lcb_score}")
    p_w.add_argument("--gain-scale", type=float, default=0.05)
    p_w.add_argument("--burn-uid", type=int, default=BURN_UID)
    p_w.add_argument("--version-key", type=int, default=1)
    p_w.add_argument("--mechanism-weights", action="store_true", help="Use set_mechanism_weights instead of set_weights")
    p_w.add_argument("--key-uri", default=None)
    p_w.add_argument("--keyfile", default=None)
    p_w.add_argument("--dry-run", action="store_true")

    p_ep = sub.add_parser("run-epoch", help="Poll SN3 commitments, score via Pure LOO+LCB, merge, publish to R2")
    p_ep.add_argument("--epoch", type=int, required=True)
    p_ep.add_argument("--base-checkpoint", type=Path, required=True)
    p_ep.add_argument("--work-dir", type=Path, default=Path("./validator_work"))
    p_ep.add_argument("--eval-server-url", required=True, help="vLLM Punica eval server URL")
    p_ep.add_argument("--private-key-file", type=Path, required=True)
    p_ep.add_argument("--validator-pubkey", required=True)
    p_ep.add_argument("--k", type=int, default=config.DEFAULT_QUORUM_K)
    p_ep.add_argument("--max-wait-blocks", type=int, default=360)
    p_ep.add_argument("--poll-seconds", type=float, default=12.0)
    p_ep.add_argument("--lcb-z", type=float, default=2.0)
    p_ep.add_argument("--gain-scale", type=float, default=0.05)
    p_ep.add_argument("--key-uri", default=None)
    p_ep.add_argument("--keyfile", default=None)
    p_ep.add_argument("--dry-run", action="store_true", help="Dry-run set_weights & skip R2 upload")
    return p


def validator_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_validator_parser()
    args = parser.parse_args(argv)

    if args.cmd == "keygen":
        pub, priv = generate_keypair()
        args.private_key_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_key_out.write_text(priv + "\n", encoding="utf-8")
        os.chmod(args.private_key_out, 0o600)
        print(json.dumps({"validator_x25519_pubkey": pub, "private_key_file": str(args.private_key_out)}, indent=2))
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
            validator_x25519_pubkey=args.validator_pubkey,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
        )
        print(json.dumps({"manifest_url": manifest["manifest_url"], "latest": latest}, indent=2, sort_keys=True))
        return 0

    if args.cmd == "set-weights":
        raw_scores = json.loads(args.scores_json.read_text(encoding="utf-8"))
        lcb_scores = {int(k): float(v) for k, v in raw_scores.items()}
        ledger = FinneyChainLedger(
            ws_url=args.ws_url, netuid=args.netuid, mecid=args.mecid, channel=args.channel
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
            )
        finally:
            ledger.close()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "run-epoch":
        from transformers import AutoTokenizer
        from teutonic_m1.data.teutonic_dataset import EpochSampler
        from teutonic_m1.eval_server.client import EvalClient
        from teutonic_m1.protocol.adapter import validate_adapter
        from teutonic_m1.protocol.merge import merge_loras

        work = args.work_dir.resolve()
        priv_hex = args.private_key_file.read_text(encoding="utf-8").strip()
        ledger = FinneyChainLedger(
            ws_url=args.ws_url,
            netuid=args.netuid,
            mecid=args.mecid,
            channel=args.channel,
            k=args.k,
            max_wait_blocks=args.max_wait_blocks,
            download_dir=work / "downloads",
            public_dir=work / "published",
        )
        try:
            sb = ledger.open_epoch(args.epoch)
            print(f"[validator] Opened epoch {args.epoch} at block {sb} (k={args.k}, ch={args.channel})", flush=True)
            while not ledger.is_closed(args.epoch):
                commits = ledger.poll_commitments(args.epoch)
                if ledger.is_closed(args.epoch):
                    break
                print(f"[validator] Epoch {args.epoch}: {len(commits)}/{args.k} commitments...", flush=True)
                time.sleep(args.poll_seconds)

            rejected: dict[int, str] = {}
            refs = ledger.close_and_publish(args.epoch, priv_hex, rejected=rejected)
            print(
                f"[validator] Epoch {args.epoch} closed ({ledger.close_reason(args.epoch)}): "
                f"{len(refs)} published, {len(rejected)} rejected",
                flush=True,
            )

            if not refs:
                lcb_scores: dict[int, float] = {}
            else:
                tok = AutoTokenizer.from_pretrained(str(args.base_checkpoint))
                sampler = EpochSampler(seed=9000 + args.epoch, cache_dir=str(work / "r2_cache"), tokenizer=tok)
                eval_seqs = sampler.sample_eval_slice(epoch=args.epoch, n_sequences=64, seq_len=512)
                # Strict full-layer adapter schema & numerical validation before scoring
                valid_refs = []
                for r in refs:
                    vres = validate_adapter(r.path)
                    if not vres.valid:
                        rejected[r.uid] = f"invalid_adapter: {'; '.join(vres.errors[:3])}"
                        print(f"[validator] Rejected uid={r.uid}: {rejected[r.uid]}", flush=True)
                    else:
                        valid_refs.append(r)

                if not valid_refs:
                    lcb_scores = {}
                else:
                    client = EvalClient(args.eval_server_url, weight_swap=True)
                    n_coal = len(valid_refs)
                    full_weighted = [(r.path, 1.0 / n_coal) for r in valid_refs]
                    coal_loss = client.loss_coalition(eval_seqs, full_weighted)

                    loo_by_uid: dict[int, list[float]] = {}
                    for r in valid_refs:
                        others = [o for o in valid_refs if o.uid != r.uid]
                        if others:
                            loo_weighted = [(o.path, 1.0 / len(others)) for o in others]
                            loo_res = client.loss_coalition(eval_seqs, loo_weighted)
                        else:
                            loo_res = client.loss_coalition(eval_seqs, [])
                        loo_by_uid[r.uid] = loo_res.per_seq_nll

                    epoch_res = score_epoch_loo_lcb(
                        [r.uid for r in valid_refs],
                        coal_loss.per_seq_nll,
                        loo_by_uid,
                        z=args.lcb_z,
                        gain_scale=args.gain_scale,
                    )
                    lcb_scores = epoch_res.lcb_scores

                    winners = [r for r in valid_refs if epoch_res.reward_weights.get(r.uid, 0.0) > 0.0]
                    if winners:
                        next_ckpt = work / "checkpoints" / f"epoch_{args.epoch + 1:04d}"
                        weighted_winners = [
                            (r.path, epoch_res.reward_weights[r.uid]) for r in winners
                        ]
                        merge_loras(
                            args.base_checkpoint,
                            weighted_winners,
                            next_ckpt,
                            epoch=args.epoch,
                        )
                        if not args.dry_run:
                            store = R2ArtifactStore(R2Config.from_env(args.r2_env))
                            m = store.publish_checkpoint(next_ckpt, args.epoch + 1)
                            store.publish_loras(work / "published" / f"epoch_{args.epoch}", args.epoch)
                            store.publish_latest_pointer(
                                current_epoch=args.epoch + 1,
                                checkpoint_sha256=m["checkpoint_sha256"],
                                validator_x25519_pubkey=args.validator_pubkey,
                                netuid=args.netuid,
                                mecid=args.mecid,
                                channel=args.channel,
                            )

            kp = None if args.dry_run else _load_keypair(args.key_uri, args.keyfile)
            wres = ledger.set_epoch_weights(
                keypair=kp,
                lcb_scores=lcb_scores,
                gain_scale=args.gain_scale,
                burn_uid=BURN_UID,
                dry_run=args.dry_run,
            )
            print(json.dumps({"epoch": args.epoch, "lcb_scores": lcb_scores, "weights_tx": wres}, indent=2))
        finally:
            ledger.close()
        return 0

    return 2
