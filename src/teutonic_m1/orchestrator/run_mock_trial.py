"""End-to-end multi-epoch mock network driver for Teutonic Mechanism 1 (SPEC.md §8)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from teutonic_m1 import config as m1_config
from teutonic_m1.contracts import (
    LoraRef,
    MergeManifest,
    MinerScore,
    positive_shapley_weights,
)
from teutonic_m1.orchestrator.backend import (
    DefaultBackend,
    TrialBackend,
    normalize_closed_commitments,
)
from teutonic_m1.orchestrator.reporting import (
    EpochReport,
    TrialReport,
    VerificationChecks,
    write_trial_report,
)


@dataclass
class TrialConfig:
    mode: str = "cpu-smoke"  # "cpu-smoke" | "live-b300"
    epochs: int = 2
    miners: int = 4
    k: Optional[int] = None
    out_dir: str = "trial_out"
    base_dir: Optional[str] = None
    tokenizer_dir: Optional[str] = None
    seed: int = 42
    train_tokens_per_miner: Optional[int] = None
    eval_tokens: Optional[int] = None
    seq_len: Optional[int] = None
    lora_rank: int = m1_config.DEFAULT_LORA_RANK
    lora_alpha: int = m1_config.DEFAULT_LORA_ALPHA
    max_lora_rank: int = 64
    train_steps: Optional[int] = None
    lr: float = 1e-3
    batch_size: int = 2
    n_permutations: Optional[int] = None
    max_wait_blocks: int = 10
    n_poison_ascent: int = 1
    n_poison_noise: Optional[int] = None
    eval_url: Optional[str] = None
    eval_port: int = 8000
    manage_eval_server: Optional[bool] = None
    eval_server_args: list[str] = field(default_factory=list)
    verify_merge_determinism: bool = True
    device: Optional[str] = None
    screen_cfg: Optional[dict] = None

    def resolved(self) -> dict:
        if self.mode not in ("cpu-smoke", "live-b300"):
            raise ValueError(
                f"Invalid mode {self.mode!r}; expected 'cpu-smoke' or 'live-b300'."
            )
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.miners < 1:
            raise ValueError(f"miners must be >= 1, got {self.miners}")

        is_smoke = self.mode == "cpu-smoke"
        k = (
            self.k
            if self.k is not None
            else (min(self.miners, m1_config.DEFAULT_QUORUM_K) if is_smoke else m1_config.DEFAULT_QUORUM_K)
        )
        if k < 1:
            raise ValueError(f"quorum k must be >= 1, got {k}")

        active_window = min(self.miners, k)
        n_poison_noise = (
            self.n_poison_noise
            if self.n_poison_noise is not None
            else (1 if active_window >= 4 else 0)
        )

        manage_server = (
            self.manage_eval_server
            if self.manage_eval_server is not None
            else (not is_smoke and self.eval_url is None)
        )

        return {
            "mode": self.mode,
            "scale": "tiny" if is_smoke else "35b",
            "dtype": "float32" if is_smoke else "bfloat16",
            "epochs": self.epochs,
            "miners": self.miners,
            "k": k,
            "out_dir": str(self.out_dir),
            "base_dir": self.base_dir,
            "tokenizer_dir": self.tokenizer_dir,
            "seed": self.seed,
            "train_tokens_per_miner": (
                self.train_tokens_per_miner
                if self.train_tokens_per_miner is not None
                else (256 if is_smoke else 8192)
            ),
            "eval_tokens": (
                self.eval_tokens
                if self.eval_tokens is not None
                else (256 if is_smoke else 4096)
            ),
            "seq_len": (
                self.seq_len if self.seq_len is not None else (64 if is_smoke else 512)
            ),
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "max_lora_rank": self.max_lora_rank,
            "train_steps": (
                self.train_steps if self.train_steps is not None else (5 if is_smoke else 20)
            ),
            "lr": self.lr,
            "batch_size": self.batch_size,
            "n_permutations": (
                self.n_permutations
                if self.n_permutations is not None
                else (8 if is_smoke else 16)
            ),
            "max_wait_blocks": self.max_wait_blocks,
            "n_poison_ascent": self.n_poison_ascent,
            "n_poison_noise": n_poison_noise,
            "eval_url": self.eval_url,
            "eval_port": self.eval_port,
            "manage_eval_server": manage_server,
            "eval_server_args": list(self.eval_server_args),
            "verify_merge_determinism": self.verify_merge_determinism,
            "device": self.device if self.device is not None else ("cpu" if is_smoke else "cuda"),
            "screen_cfg": self.screen_cfg,
        }


def build_poison_map(
    n_miners: int, quorum_k: int, n_ascent: int, n_noise: int
) -> dict[int, str]:
    """Assign poison roles within the first min(n_miners, quorum_k) UIDs.

    Always reserves at least one honest miner when active_window >= 2 so the
    trial can make forward progress while exercising poison rejection.
    """
    active = min(n_miners, quorum_k)
    if active <= 1:
        return {}
    max_poison = active - 1
    ascent = max(0, min(n_ascent, max_poison))
    noise = max(0, min(n_noise, max_poison - ascent))
    poison: dict[int, str] = {}
    uid = active - 1
    for _ in range(noise):
        poison[uid] = "noise"
        uid -= 1
    for _ in range(ascent):
        poison[uid] = "ascent"
        uid -= 1
    return dict(sorted(poison.items()))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_shapley_weights(scores: list[MinerScore], tol: float = 1e-5) -> bool:
    """Verify reward_weight == positive_shapley_weights for survivors and 0 for rejected."""
    phis: dict[int, float] = {}
    for s in scores:
        if s.reward_weight < -tol:
            return False
        if not s.passed_screen:
            if abs(s.reward_weight) > tol:
                return False
        elif s.shapley is not None:
            phis[s.uid] = float(s.shapley)

    expected = positive_shapley_weights(phis)
    for s in scores:
        if s.passed_screen and s.uid in expected:
            if abs(s.reward_weight - expected[s.uid]) > tol:
                return False

    total_w = sum(s.reward_weight for s in scores)
    any_pos = any(v > 0.0 for v in phis.values())
    if any_pos:
        return abs(total_w - 1.0) <= tol
    return abs(total_w) <= tol


def _serialize_miner_score(s: MinerScore) -> dict:
    return dataclasses.asdict(s)


def _serialize_manifest(m: Optional[MergeManifest]) -> Optional[dict]:
    if m is None:
        return None
    return dataclasses.asdict(m)


def run_trial(cfg: TrialConfig, backend: Optional[TrialBackend] = None) -> TrialReport:
    """Execute a full multi-epoch Mechanism 1 mock trial and write reports."""
    be: TrialBackend = backend if backend is not None else DefaultBackend()
    rc = cfg.resolved()

    out_path = Path(rc["out_dir"])
    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir = out_path / "data_cache"
    bucket_dir = out_path / "bucket"
    published_dir = out_path / "published"
    miners_root = out_path / "miners"
    checkpoints_root = out_path / "checkpoints"
    for d in (cache_dir, bucket_dir, published_dir, miners_root, checkpoints_root):
        d.mkdir(parents=True, exist_ok=True)

    started_dt = datetime.now(timezone.utc)
    t0 = time.monotonic()

    # 1. Resolve or initialize base checkpoint
    if rc["base_dir"]:
        initial_base_dir = str(rc["base_dir"])
    else:
        init_dir = checkpoints_root / "epoch_0"
        initial_base_dir = be.init_base_checkpoint(
            scale=rc["scale"],
            out_dir=str(init_dir),
            seed=rc["seed"],
            dtype=rc["dtype"],
            tokenizer_dir=rc["tokenizer_dir"],
        )

    current_base_dir = initial_base_dir

    # 2. Initialize validator keypair, data sampler, ledger, and coalition builder
    val_pub_hex, val_priv_hex = be.generate_keypair()
    sampler = be.create_sampler(seed=rc["seed"], cache_dir=str(cache_dir))
    ledger = be.create_ledger(
        k=rc["k"],
        max_wait_blocks=rc["max_wait_blocks"],
        bucket_dir=str(bucket_dir),
    )
    coalition_builder = be.get_coalition_builder()

    eval_loss_trajectory: list[float] = []
    epoch_reports: list[EpochReport] = []
    block_cursor = 1

    # 3. Multi-epoch loop
    for epoch in range(rc["epochs"]):
        ep_t0 = time.monotonic()
        base_dir_before = current_base_dir

        # 3a. Sample fresh disjoint train slices + fresh eval slice
        epoch_data = be.sample_epoch(
            sampler=sampler,
            epoch=epoch,
            n_miners=rc["miners"],
            train_tokens_per_miner=rc["train_tokens_per_miner"],
            eval_tokens=rc["eval_tokens"],
            seq_len=rc["seq_len"],
        )
        eval_token_ids = epoch_data.eval_token_ids

        # 3b. Poison schedule for this epoch
        poison_map = build_poison_map(
            n_miners=rc["miners"],
            quorum_k=rc["k"],
            n_ascent=rc["n_poison_ascent"],
            n_noise=rc["n_poison_noise"],
        )

        # 3c. Open scorer for current base, measure base loss, train miners, score
        with be.create_scorer(
            mode=rc["mode"],
            base_dir=current_base_dir,
            eval_url=rc["eval_url"],
            eval_port=rc["eval_port"],
            manage_eval_server=rc["manage_eval_server"],
            server_args=rc["eval_server_args"],
        ) as scorer:
            base_loss_res = scorer.loss(eval_token_ids, lora_path=None)
            eval_loss_before = float(base_loss_res.mean_nll)
            eval_tokens_count = int(base_loss_res.n_tokens)
            eval_loss_trajectory.append(eval_loss_before)

            # Train mock miners on disjoint slices
            ep_miners_dir = miners_root / f"epoch_{epoch}"
            ep_miners_dir.mkdir(parents=True, exist_ok=True)
            lora_refs: list[LoraRef] = be.train_mock_miners(
                base_dir=current_base_dir,
                epoch_data=epoch_data.raw,
                n_miners=rc["miners"],
                out_dir=str(ep_miners_dir),
                poison=poison_map,
                epoch=epoch,
                rank=rc["lora_rank"],
                alpha=rc["lora_alpha"],
                steps=rc["train_steps"],
                lr=rc["lr"],
                batch_size=rc["batch_size"],
                seq_len=rc["seq_len"],
                device=rc["device"],
                seed=rc["seed"] + epoch * 1000,
            )
            ref_by_uid: dict[int, LoraRef] = {r.uid: r for r in lora_refs}

            # Encrypt each miner's LoRA to validator pubkey and upload to bucket
            ep_bucket_dir = bucket_dir / f"epoch_{epoch}"
            ep_bucket_dir.mkdir(parents=True, exist_ok=True)

            start_block = block_cursor
            ledger.open_epoch(epoch, start_block)

            commitment_verified_ok = True
            rejected_late_uids: list[int] = []
            quorum_closed_by = "quorum"

            for ref in lora_refs:
                enc_path = ep_bucket_dir / f"uid_{ref.uid}.enc"
                commitment_hex = be.encrypt_lora(
                    ref.path, val_pub_hex, str(enc_path)
                )
                if be.commitment_hash(str(enc_path)) != commitment_hex:
                    commitment_verified_ok = False

                bucket_key = str(enc_path.relative_to(bucket_dir))
                try:
                    res = ledger.commit(
                        ref.uid, epoch, commitment_hex, bucket_key, block_cursor
                    )
                    if res is False:
                        rejected_late_uids.append(ref.uid)
                except Exception:
                    rejected_late_uids.append(ref.uid)
                block_cursor += 1

            # Close by timeout if fewer than K miners committed
            if not ledger.is_closed(epoch, block_cursor):
                block_cursor = start_block + rc["max_wait_blocks"] + 1
                quorum_closed_by = "timeout"

            closed_raw = ledger.closed_commitments(epoch)
            closed_subs = normalize_closed_commitments(closed_raw, epoch, bucket_dir)
            committed_uids = [s.uid for s in closed_subs]

            expected_committed = min(len(lora_refs), rc["k"])
            expected_late = max(0, len(lora_refs) - rc["k"])
            quorum_enforced_ok = (
                bool(ledger.is_closed(epoch, block_cursor))
                and len(committed_uids) == expected_committed
                and len(rejected_late_uids) == expected_late
            )

            # Decrypt, verify commitment & roundtrip sha256, and publish plaintext LoRAs
            ep_pub_dir = published_dir / f"epoch_{epoch}"
            ep_pub_dir.mkdir(parents=True, exist_ok=True)
            published_submissions: dict[int, str] = {}
            crypto_roundtrip_ok = True

            for sub in closed_subs:
                actual_commit = be.commitment_hash(sub.ciphertext_path)
                if actual_commit != sub.commitment:
                    commitment_verified_ok = False

                dec_out = ep_pub_dir / f"uid_{sub.uid}"
                dec_dir = Path(be.decrypt_lora(sub.ciphertext_path, val_priv_hex, str(dec_out)))
                weights_file = dec_dir / m1_config.ADAPTER_WEIGHTS_FILE
                cfg_file = dec_dir / m1_config.ADAPTER_CONFIG_FILE
                if not weights_file.exists() or not cfg_file.exists():
                    crypto_roundtrip_ok = False
                elif sub.uid in ref_by_uid:
                    dec_sha = _sha256_file(weights_file)
                    if dec_sha != ref_by_uid[sub.uid].sha256:
                        crypto_roundtrip_ok = False
                published_submissions[sub.uid] = str(dec_dir)

            # Screen + Monte-Carlo Shapley scoring
            scores: list[MinerScore] = be.score_epoch(
                scorer=scorer.scorer,
                eval_token_ids=eval_token_ids,
                submissions=published_submissions,
                n_permutations=rc["n_permutations"],
                max_lora_rank=rc["max_lora_rank"],
                coalition_builder=coalition_builder,
                seed=rc["seed"] + epoch * 1000,
                screen_cfg=rc["screen_cfg"],
            )

        # 3d. Verify Shapley weights & poison rejection
        shapley_weights_ok = _verify_shapley_weights(scores)
        score_by_uid = {s.uid: s for s in scores}
        poison_uids_committed = [u for u in committed_uids if u in poison_map]
        poison_uids_rejected = [
            u
            for u in poison_uids_committed
            if u in score_by_uid and not score_by_uid[u].passed_screen
        ]
        poison_uids_zero_reward = [
            u
            for u in poison_uids_committed
            if u in score_by_uid and score_by_uid[u].reward_weight == 0.0
        ]
        poison_rejected_ok = (
            len(poison_uids_rejected) == len(poison_uids_committed)
            and len(poison_uids_zero_reward) == len(poison_uids_committed)
        )

        # 3e. Deterministic FP32 merge
        weighted: list[tuple[str, float]] = [
            (published_submissions[s.uid], float(s.reward_weight))
            for s in scores
            if s.reward_weight > 0.0 and s.uid in published_submissions
        ]
        merge_manifest: Optional[MergeManifest] = None
        merge_deterministic_ok = True

        if weighted:
            next_base_dir = str(checkpoints_root / f"epoch_{epoch + 1}")
            merge_manifest = be.merge_loras(
                current_base_dir, weighted, next_base_dir, epoch
            )
            if rc["verify_merge_determinism"]:
                verify_dir = out_path / "tmp_merge_verify" / f"epoch_{epoch}"
                try:
                    verify_manifest = be.merge_loras(
                        current_base_dir, weighted, str(verify_dir), epoch
                    )
                    merge_deterministic_ok = (
                        merge_manifest.base_sha256_after
                        == verify_manifest.base_sha256_after
                        and merge_manifest.merged_lora_sha256
                        == verify_manifest.merged_lora_sha256
                    )
                finally:
                    shutil.rmtree(verify_dir, ignore_errors=True)
            current_base_dir = next_base_dir

        # 3f. Optional diagnostic: post-merge loss on same slice (fast in cpu-smoke)
        eval_loss_after_same: Optional[float] = None
        if rc["mode"] == "cpu-smoke" and current_base_dir != base_dir_before:
            with be.create_scorer(
                mode=rc["mode"],
                base_dir=current_base_dir,
                eval_url=rc["eval_url"],
                eval_port=rc["eval_port"],
                manage_eval_server=False,
            ) as post_scorer:
                eval_loss_after_same = float(
                    post_scorer.loss(eval_token_ids, lora_path=None).mean_nll
                )

        epoch_reports.append(
            EpochReport(
                epoch=epoch,
                base_dir_before=base_dir_before,
                base_dir_after=current_base_dir,
                eval_loss_before=eval_loss_before,
                eval_tokens_count=eval_tokens_count,
                eval_loss_after_same_slice=eval_loss_after_same,
                n_miners_trained=len(lora_refs),
                poison_map=poison_map,
                quorum_k=rc["k"],
                quorum_closed_by=quorum_closed_by,
                committed_uids=committed_uids,
                rejected_late_uids=rejected_late_uids,
                crypto_roundtrip_ok=crypto_roundtrip_ok,
                commitment_verified_ok=commitment_verified_ok,
                quorum_enforced_ok=quorum_enforced_ok,
                miner_scores=[_serialize_miner_score(s) for s in scores],
                poison_uids_committed=poison_uids_committed,
                poison_uids_rejected=poison_uids_rejected,
                poison_uids_zero_reward=poison_uids_zero_reward,
                poison_rejected_ok=poison_rejected_ok,
                shapley_weights_ok=shapley_weights_ok,
                merge_manifest=_serialize_manifest(merge_manifest),
                merge_deterministic_ok=merge_deterministic_ok,
                duration_sec=round(time.monotonic() - ep_t0, 4),
            )
        )

    # 4. Evaluate final merged base on a fresh post-trial eval slice (epoch = cfg.epochs)
    final_epoch_data = be.sample_epoch(
        sampler=sampler,
        epoch=rc["epochs"],
        n_miners=1,
        train_tokens_per_miner=rc["train_tokens_per_miner"],
        eval_tokens=rc["eval_tokens"],
        seq_len=rc["seq_len"],
    )
    with be.create_scorer(
        mode=rc["mode"],
        base_dir=current_base_dir,
        eval_url=rc["eval_url"],
        eval_port=rc["eval_port"],
        manage_eval_server=rc["manage_eval_server"],
        server_args=rc["eval_server_args"],
    ) as final_scorer:
        final_eval_loss = float(
            final_scorer.loss(final_epoch_data.eval_token_ids, lora_path=None).mean_nll
        )
    eval_loss_trajectory.append(final_eval_loss)

    initial_eval_loss = eval_loss_trajectory[0]
    eval_loss_delta = final_eval_loss - initial_eval_loss

    checks = VerificationChecks(
        crypto_roundtrip_ok=all(e.crypto_roundtrip_ok for e in epoch_reports),
        commitment_verified_ok=all(e.commitment_verified_ok for e in epoch_reports),
        quorum_enforced_ok=all(e.quorum_enforced_ok for e in epoch_reports),
        poison_rejected_ok=all(e.poison_rejected_ok for e in epoch_reports),
        shapley_weights_ok=all(e.shapley_weights_ok for e in epoch_reports),
        merge_deterministic_ok=all(e.merge_deterministic_ok for e in epoch_reports),
        eval_loss_reduced=final_eval_loss < initial_eval_loss,
    )

    finished_dt = datetime.now(timezone.utc)
    report = TrialReport(
        mode=rc["mode"],
        config=rc,
        started_at=started_dt.isoformat(),
        finished_at=finished_dt.isoformat(),
        duration_sec=time.monotonic() - t0,
        initial_base_dir=initial_base_dir,
        final_base_dir=current_base_dir,
        eval_loss_trajectory=eval_loss_trajectory,
        initial_eval_loss=initial_eval_loss,
        final_eval_loss=final_eval_loss,
        eval_loss_delta=eval_loss_delta,
        epochs=epoch_reports,
        checks=checks,
    )
    write_trial_report(report, out_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m teutonic_m1.orchestrator.run_mock_trial",
        description="Run end-to-end Teutonic Mechanism 1 mock trial.",
    )
    p.add_argument(
        "--mode",
        choices=("cpu-smoke", "live-b300"),
        default="cpu-smoke",
        help="Execution mode (cpu-smoke: tiny + LocalHFScorer; live-b300: 35B + vLLM server).",
    )
    p.add_argument("--epochs", type=int, default=2, help="Number of mock epochs.")
    p.add_argument("--miners", type=int, default=4, help="Number of mock miners per epoch.")
    p.add_argument(
        "--k",
        type=int,
        default=None,
        help="Quorum size K (default: min(miners, 16) in cpu-smoke, 16 in live-b300).",
    )
    p.add_argument("--out", required=True, help="Output directory for artifacts and reports.")
    p.add_argument("--base-dir", default=None, help="Existing base checkpoint dir (skips init).")
    p.add_argument("--tokenizer-dir", default=None, help="Local tokenizer dir for init_checkpoint.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p.add_argument("--train-tokens-per-miner", type=int, default=None)
    p.add_argument("--eval-tokens", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--lora-rank", type=int, default=m1_config.DEFAULT_LORA_RANK)
    p.add_argument("--lora-alpha", type=int, default=m1_config.DEFAULT_LORA_ALPHA)
    p.add_argument("--max-lora-rank", type=int, default=64)
    p.add_argument("--train-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--n-permutations", type=int, default=None)
    p.add_argument("--max-wait-blocks", type=int, default=10)
    p.add_argument("--n-poison-ascent", type=int, default=1)
    p.add_argument("--n-poison-noise", type=int, default=None)
    p.add_argument("--eval-url", default=None, help="Existing vLLM eval server URL (live-b300).")
    p.add_argument("--eval-port", type=int, default=8000, help="Managed vLLM eval server port.")
    p.add_argument(
        "--manage-eval-server",
        action="store_true",
        default=None,
        help="Spawn and restart vLLM eval server per epoch (auto-enabled in live-b300 if --eval-url unset).",
    )
    p.add_argument(
        "--no-verify-merge-determinism",
        action="store_true",
        help="Skip re-merge determinism verification.",
    )
    p.add_argument("--device", default=None, help="Trainer device (cpu|cuda).")
    p.add_argument(
        "--no-strict",
        action="store_true",
        help="Exit 0 even if one or more verification checks fail.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = TrialConfig(
        mode=args.mode,
        epochs=args.epochs,
        miners=args.miners,
        k=args.k,
        out_dir=args.out,
        base_dir=args.base_dir,
        tokenizer_dir=args.tokenizer_dir,
        seed=args.seed,
        train_tokens_per_miner=args.train_tokens_per_miner,
        eval_tokens=args.eval_tokens,
        seq_len=args.seq_len,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_lora_rank=args.max_lora_rank,
        train_steps=args.train_steps,
        lr=args.lr,
        batch_size=args.batch_size,
        n_permutations=args.n_permutations,
        max_wait_blocks=args.max_wait_blocks,
        n_poison_ascent=args.n_poison_ascent,
        n_poison_noise=args.n_poison_noise,
        eval_url=args.eval_url,
        eval_port=args.eval_port,
        manage_eval_server=args.manage_eval_server,
        verify_merge_determinism=not args.no_verify_merge_determinism,
        device=args.device,
    )
    report = run_trial(cfg)
    status = "PASS" if report.checks.all_passed else "FAIL"
    print(
        f"[{status}] mode={report.mode} epochs={len(report.epochs)} "
        f"eval_loss={report.initial_eval_loss:.6f}->{report.final_eval_loss:.6f} "
        f"(delta={report.eval_loss_delta:+.6f}) out={cfg.out_dir}"
    )
    if args.no_strict or report.checks.all_passed:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
