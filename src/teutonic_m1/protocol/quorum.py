"""Mock on-chain commitment ledger, K-quorum cutoff, shared bucket, and public release."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from teutonic_m1 import config
from teutonic_m1.contracts import EncryptedSubmission, LoraRef
from teutonic_m1.protocol.crypto import (
    CryptoError,
    commitment_hash,
    decrypt_lora,
    lora_weights_sha256,
)


class QuorumError(ValueError):
    """Raised on invalid ledger operations (duplicates, closed epoch, unknown epoch)."""


@dataclass
class _CommitmentRecord:
    uid: int
    epoch: int
    commitment: str
    bucket_key: str
    block: int


@dataclass
class _EpochState:
    epoch: int
    start_block: int
    closed: bool = False
    close_block: Optional[int] = None
    close_reason: Optional[str] = None  # "quorum" | "timeout"
    commitments: dict[int, _CommitmentRecord] = field(default_factory=dict)


class MockLedger:
    """Mock on-chain commitment ledger with K-quorum lock and max-wait timeout.

    - Configurable K (default 16; works for 8, 32, or any positive integer).
    - Enforces at most 1 commitment per UID per epoch.
    - Strictly locks the epoch as soon as K distinct commitments arrive OR
      ``now_block - start_block >= max_wait_blocks``.
    - Uses a local directory as the shared ciphertext bucket.
    - Immediately decrypts and publishes plaintext LoRAs to a public directory
      once the epoch closes.
    """

    def __init__(
        self,
        k: int = config.DEFAULT_QUORUM_K,
        max_wait_blocks: int = 100,
        bucket_dir: Optional[Union[str, Path]] = None,
        public_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        if not isinstance(k, int) or k < 1:
            raise ValueError(f"Quorum k must be a positive integer, got {k!r}")
        if not isinstance(max_wait_blocks, int) or max_wait_blocks < 0:
            raise ValueError(f"max_wait_blocks must be >= 0, got {max_wait_blocks!r}")

        self.k = k
        self.max_wait_blocks = max_wait_blocks
        self.bucket_dir: Optional[Path] = Path(bucket_dir).resolve() if bucket_dir is not None else None
        self.public_dir: Optional[Path] = Path(public_dir).resolve() if public_dir is not None else None
        if self.bucket_dir is not None:
            self.bucket_dir.mkdir(parents=True, exist_ok=True)
        if self.public_dir is not None:
            self.public_dir.mkdir(parents=True, exist_ok=True)

        self._epochs: dict[int, _EpochState] = {}

    def open_epoch(self, epoch: int, start_block: int = 0) -> None:
        """Open a new epoch for commitments."""
        if epoch in self._epochs:
            raise QuorumError(f"Epoch {epoch} is already open")
        self._epochs[epoch] = _EpochState(epoch=epoch, start_block=start_block)

    def _get_epoch(self, epoch: int) -> _EpochState:
        if epoch not in self._epochs:
            raise QuorumError(f"Unknown epoch {epoch}")
        return self._epochs[epoch]

    def _check_timeout(self, state: _EpochState, now_block: Optional[int]) -> None:
        if state.closed or now_block is None:
            return
        if now_block - state.start_block >= self.max_wait_blocks:
            state.closed = True
            state.close_block = state.start_block + self.max_wait_blocks
            state.close_reason = "timeout"

    def upload_to_bucket(
        self,
        src_path: Union[str, Path],
        epoch: int,
        uid: int,
        filename: Optional[str] = None,
    ) -> str:
        """Store an encrypted submission in the local shared bucket and return its bucket_key."""
        if self.bucket_dir is None:
            raise QuorumError("bucket_dir is not configured on MockLedger")
        src = Path(src_path)
        if not src.is_file():
            raise FileNotFoundError(f"Encrypted submission file not found: {src}")
        rel = Path(f"epoch_{epoch}") / (filename or f"uid_{uid}.enc")
        dest = (self.bucket_dir / rel).resolve()
        dest.relative_to(self.bucket_dir)  # guard against path traversal
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dest:
            shutil.copy2(src, dest)
        return rel.as_posix()

    def resolve_bucket_path(self, bucket_key: str) -> Path:
        """Resolve a bucket_key to a local filesystem path."""
        key_path = Path(bucket_key)
        if self.bucket_dir is None:
            return key_path
        if key_path.is_absolute():
            return key_path
        resolved = (self.bucket_dir / key_path).resolve()
        try:
            resolved.relative_to(self.bucket_dir)
        except ValueError as exc:
            raise QuorumError(f"Unsafe bucket_key escapes bucket_dir: {bucket_key}") from exc
        return resolved

    def commit(
        self,
        uid: int,
        epoch: int,
        commitment_hex: str,
        bucket_key: str,
        block: int,
    ) -> EncryptedSubmission:
        """Record a miner's commitment for an epoch.

        Enforces:
        - epoch must be open and not past timeout/quorum cutoff
        - at most one commitment per UID per epoch
        - locks the epoch immediately upon reaching K distinct commitments
        """
        state = self._get_epoch(epoch)
        if block < state.start_block:
            raise QuorumError(
                f"Block {block} precedes epoch {epoch} start_block {state.start_block}"
            )

        self._check_timeout(state, block)
        if state.closed:
            raise QuorumError(
                f"Epoch {epoch} is closed ({state.close_reason} at block {state.close_block})"
            )

        if uid in state.commitments:
            raise QuorumError(f"Duplicate commitment for uid {uid} in epoch {epoch}")

        if not isinstance(commitment_hex, str) or len(commitment_hex) != 64:
            raise QuorumError("commitment_hex must be a 64-char SHA-256 hex string")
        try:
            bytes.fromhex(commitment_hex)
        except ValueError as exc:
            raise QuorumError("commitment_hex is not valid hex") from exc

        rec = _CommitmentRecord(
            uid=uid,
            epoch=epoch,
            commitment=commitment_hex.lower(),
            bucket_key=bucket_key,
            block=block,
        )
        state.commitments[uid] = rec

        if len(state.commitments) >= self.k:
            state.closed = True
            state.close_block = block
            state.close_reason = "quorum"

        return EncryptedSubmission(
            uid=rec.uid,
            epoch=rec.epoch,
            ciphertext_path=str(self.resolve_bucket_path(rec.bucket_key)),
            commitment=rec.commitment,
        )

    def is_closed(self, epoch: int, now_block: Optional[int] = None) -> bool:
        """Return True if the epoch has reached K commitments or timed out."""
        state = self._get_epoch(epoch)
        self._check_timeout(state, now_block)
        return state.closed

    def close_reason(self, epoch: int) -> Optional[str]:
        """Return 'quorum', 'timeout', or None if still open."""
        return self._get_epoch(epoch).close_reason

    def close_block(self, epoch: int) -> Optional[int]:
        """Return the block at which the epoch closed, or None if still open."""
        return self._get_epoch(epoch).close_block

    def closed_commitments(
        self,
        epoch: int,
        now_block: Optional[int] = None,
    ) -> list[EncryptedSubmission]:
        """Return all locked commitments for a closed epoch, sorted by UID."""
        state = self._get_epoch(epoch)
        self._check_timeout(state, now_block)
        if not state.closed:
            raise QuorumError(f"Epoch {epoch} is not closed yet")

        return [
            EncryptedSubmission(
                uid=rec.uid,
                epoch=rec.epoch,
                ciphertext_path=str(self.resolve_bucket_path(rec.bucket_key)),
                commitment=rec.commitment,
            )
            for rec in sorted(state.commitments.values(), key=lambda r: r.uid)
        ]

    def decrypt_and_publish(
        self,
        epoch: int,
        private_hex: str,
        public_dir: Optional[Union[str, Path]] = None,
        *,
        now_block: Optional[int] = None,
        strict: bool = False,
        rejected: Optional[dict[int, str]] = None,
    ) -> list[LoraRef]:
        """Decrypt all committed LoRAs for a closed epoch and immediately publish them.

        Verifies each ciphertext's SHA-256 against the on-chain commitment before
        decrypting and publishing to ``<public_dir>/epoch_<epoch>/uid_<uid>/``.

        Args:
            epoch: Closed epoch index.
            private_hex: Validator X25519 private key hex.
            public_dir: Destination public release directory (overrides constructor default).
            now_block: Optional current block to trigger timeout close if elapsed.
            strict: If True, raise on the first invalid/tampered submission instead of skipping.
            rejected: Optional dict populated with ``{uid: reason}`` for skipped submissions.

        Returns:
            List of published ``LoraRef`` sorted by UID.
        """
        submissions = self.closed_commitments(epoch, now_block=now_block)
        base_pub = Path(public_dir).resolve() if public_dir is not None else self.public_dir
        if base_pub is None:
            raise QuorumError("public_dir must be provided to decrypt_and_publish")

        epoch_pub_dir = base_pub / f"epoch_{epoch}"
        epoch_pub_dir.mkdir(parents=True, exist_ok=True)

        published: list[LoraRef] = []
        local_rejected: dict[int, str] = {}

        for sub in submissions:
            cpath = Path(sub.ciphertext_path)
            if not cpath.is_file():
                reason = "missing_ciphertext"
                if strict:
                    raise FileNotFoundError(f"UID {sub.uid}: {reason}: {cpath}")
                local_rejected[sub.uid] = reason
                continue

            actual_hash = commitment_hash(cpath)
            if actual_hash != sub.commitment:
                reason = "commitment_mismatch"
                if strict:
                    raise CryptoError(
                        f"UID {sub.uid}: commitment mismatch ({actual_hash} != {sub.commitment})"
                    )
                local_rejected[sub.uid] = reason
                continue

            dest_dir = epoch_pub_dir / f"uid_{sub.uid}"
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            try:
                adapter_dir = decrypt_lora(cpath, private_hex, dest_dir)
            except CryptoError as exc:
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                if strict:
                    raise
                local_rejected[sub.uid] = f"decrypt_failed: {exc}"
                continue

            try:
                weights_sha = lora_weights_sha256(adapter_dir)
            except FileNotFoundError as exc:
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                if strict:
                    raise
                local_rejected[sub.uid] = f"missing_weights: {exc}"
                continue

            published.append(
                LoraRef(
                    uid=sub.uid,
                    epoch=epoch,
                    path=adapter_dir,
                    sha256=weights_sha,
                )
            )

        if rejected is not None:
            rejected.update(local_rejected)

        manifest = {
            "epoch": epoch,
            "close_reason": self.close_reason(epoch),
            "close_block": self.close_block(epoch),
            "published": [
                {
                    "uid": ref.uid,
                    "epoch": ref.epoch,
                    "path": ref.path,
                    "sha256": ref.sha256,
                }
                for ref in published
            ],
            "rejected": {str(u): r for u, r in sorted(local_rejected.items())},
        }
        (epoch_pub_dir / "published_manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return published
