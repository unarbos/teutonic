"""R2 storage layout, rolling Ed25519-sealed presigned manifests, and log publishers.

Implements Section 5 of docs/ASYNC_STREAM_SPEC.md, reusing teutonic_m1.storage.r2
and teutonic_m1.crypto.presigned.
"""

from __future__ import annotations

import base64
import datetime as _dt
import json
import secrets
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import requests
from nacl.exceptions import CryptoError as NaClCryptoError
from nacl.public import SealedBox

from teutonic_m1.crypto.presigned import (
    PresignedCryptoError,
    ed25519_public_to_curve25519,
    is_valid_ed25519_ss58,
    load_ed25519_signing_key,
)
from teutonic_m1.storage.r2 import (
    DEFAULT_R2_PUBLIC_URL,
    USER_AGENT,
    R2ArtifactStore,
    R2SubmissionsStore,
    download_file_with_resume,
)
from teutonic_m1.stream.config import (
    DEFAULT_MAX_UPDATE_BYTES,
    DEFAULT_PRESIGNED_SLOTS_PER_UID,
    DEFAULT_PRESIGNED_TTL_SECONDS,
    EXPECTED_35B_UPDATE_BYTES,
)

DEFAULT_SUBMISSION_MAX_BYTES = max(EXPECTED_35B_UPDATE_BYTES, DEFAULT_MAX_UPDATE_BYTES)

# Public bucket keys (teutonic-mech1)
STREAM_PRESIGNED_MANIFEST_KEY = "stream/presigned/manifest.json"
STREAM_LOG_KEY = "stream/log.jsonl"
STREAM_LOG_HEAD_KEY = "stream/log_head.json"
STREAM_SCORES_KEY = "stream/scores.jsonl"
STREAM_SCORE_BATCHES_KEY = "stream/score_batches.jsonl"
STREAM_SKIPS_KEY = "stream/skips.jsonl"
STREAM_LATEST_CHECKPOINT_KEY = "stream/checkpoints/latest.json"
STREAM_SIGNER_LEASE_KEY = "stream/signer_lease.json"
STREAM_WEIGHTS_WINDOW_KEY = "stream/weights_window.json"


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _utc_iso(dt: Optional[_dt.datetime] = None) -> str:
    d = dt or _utc_now()
    return d.astimezone(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stream_submission_object_key(
    uid: int,
    slot: int,
    *,
    nonce: Optional[str] = None,
    ts: Optional[_dt.datetime] = None,
) -> str:
    """Private submissions bucket key: submissions/stream/<ts>_u<uid:04d>_s<slot:02d>_<nonce>.teu"""
    t = (ts or _utc_now()).astimezone(_dt.timezone.utc).strftime("%Y%m%dT%H%MZ")
    tok = nonce or secrets.token_hex(4)
    return f"submissions/stream/{t}_u{int(uid):04d}_s{int(slot):02d}_{tok}.teu"


def stream_update_public_key(seq: int, sha256_hex: str) -> str:
    """Public bucket key: stream/updates/<seq:08d>_<sha256_16>.teu"""
    return f"stream/updates/{int(seq):08d}_{sha256_hex[:16].lower()}.teu"


def stream_checkpoint_prefix(seq: int) -> str:
    """Public bucket checkpoint prefix: stream/checkpoints/seq_<seq:08d>"""
    return f"stream/checkpoints/seq_{int(seq):08d}"


def seal_stream_slots(hotkey_ss58: str, payload: Mapping[str, Any]) -> str:
    """Encrypt a stream presigned slots payload to a miner's Ed25519 hotkey (base64 SealedBox)."""
    curve_pk = ed25519_public_to_curve25519(hotkey_ss58)
    plaintext = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ct = bytes(SealedBox(curve_pk).encrypt(plaintext))
    return base64.b64encode(ct).decode("ascii")


def unseal_stream_slots(ed25519_key: Any, ciphertext_b64: str) -> dict[str, Any]:
    """Decrypt a base64 SealedBox stream slots payload using the miner's Ed25519 hotkey."""
    sk = load_ed25519_signing_key(ed25519_key)
    curve_sk = sk.to_curve25519_private_key()
    try:
        raw_ct = base64.b64decode(ciphertext_b64.strip(), validate=True)
    except Exception as exc:
        raise PresignedCryptoError(f"Invalid base64 ciphertext: {exc}") from exc
    try:
        pt = SealedBox(curve_sk).decrypt(raw_ct)
    except NaClCryptoError as exc:
        raise PresignedCryptoError(
            "SealedBox decryption failed (wrong Ed25519 hotkey or corrupted ciphertext)"
        ) from exc
    decoded = json.loads(pt.decode("utf-8"))
    if not isinstance(decoded, dict) or not isinstance(decoded.get("slots"), list):
        raise PresignedCryptoError("Decrypted stream slots payload missing 'slots' list")
    return decoded


def build_stream_presigned_manifest(
    submissions_store: R2SubmissionsStore,
    hotkeys_by_uid: Mapping[int, str],
    *,
    slots_per_uid: int = DEFAULT_PRESIGNED_SLOTS_PER_UID,
    ttl_seconds: int = DEFAULT_PRESIGNED_TTL_SECONDS,
    max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES,
) -> dict[str, Any]:
    """Generate a rolling per-UID SealedBox-encrypted manifest of presigned PUT slots."""
    now = _utc_now()
    expires_at = _utc_iso(now + _dt.timedelta(seconds=int(ttl_seconds)))

    entries: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []

    for uid in sorted(hotkeys_by_uid.keys()):
        hotkey = str(hotkeys_by_uid[uid]).strip()
        if not is_valid_ed25519_ss58(hotkey):
            skipped.append({"uid": int(uid), "hotkey": hotkey, "reason": "not_ed25519"})
            continue

        slots: list[dict[str, Any]] = []
        for slot_idx in range(int(slots_per_uid)):
            obj_key = stream_submission_object_key(uid, slot_idx, ts=now)
            s3_client = getattr(submissions_store, "_s3", None) or getattr(submissions_store, "client", None)
            if s3_client is not None and hasattr(submissions_store, "config"):
                put_url = s3_client.generate_presigned_url(
                    "put_object",
                    Params={
                        "Bucket": submissions_store.config.bucket,
                        "Key": obj_key,
                        "ContentType": "application/octet-stream",
                    },
                    ExpiresIn=int(ttl_seconds),
                )
            else:
                put_url = submissions_store.generate_presigned_put(
                    obj_key,
                    expires_in=int(ttl_seconds),
                    content_type="application/octet-stream",
                )
            slots.append(
                {
                    "slot": slot_idx,
                    "put_url": put_url,
                    "object_key": obj_key,
                    "expires_at": expires_at,
                    "max_bytes": int(max_bytes),
                }
            )

        payload = {
            "schema_version": 1,
            "uid": int(uid),
            "hotkey": hotkey,
            "slots": slots,
        }
        ct_b64 = seal_stream_slots(hotkey, payload)
        entries[str(int(uid))] = {
            "uid": int(uid),
            "hotkey": hotkey,
            "ciphertext_b64": ct_b64,
            "expires_at": expires_at,
            "slot_count": len(slots),
        }

    return {
        "schema_version": 1,
        "mode": "async_stream",
        "generated_at_utc": _utc_iso(now),
        "expires_at": expires_at,
        "ttl_seconds": int(ttl_seconds),
        "slots_per_uid": int(slots_per_uid),
        "max_bytes": int(max_bytes),
        "entries": entries,
        "skipped_count": len(skipped),
    }


class StreamR2Publisher:
    """Publishes async-stream artifacts (updates, log.jsonl, checkpoints, scores, lease) to R2."""

    def __init__(
        self,
        public_store: Optional[R2ArtifactStore] = None,
        submissions_store: Optional[R2SubmissionsStore] = None,
    ) -> None:
        self.public_store = public_store
        self.submissions_store = submissions_store

    def publish_presigned_manifest(
        self,
        hotkeys_by_uid: Mapping[int, str],
        *,
        slots_per_uid: int = DEFAULT_PRESIGNED_SLOTS_PER_UID,
        ttl_seconds: int = DEFAULT_PRESIGNED_TTL_SECONDS,
        max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES,
    ) -> Optional[dict[str, Any]]:
        if self.public_store is None or self.submissions_store is None:
            return None
        manifest = build_stream_presigned_manifest(
            self.submissions_store,
            hotkeys_by_uid,
            slots_per_uid=slots_per_uid,
            ttl_seconds=ttl_seconds,
            max_bytes=max_bytes,
        )
        self.public_store.upload_json(
            STREAM_PRESIGNED_MANIFEST_KEY,
            manifest,
            cache_control="no-cache, must-revalidate",
        )
        return manifest

    def download_submission(
        self,
        object_key: str,
        dest_path: Union[str, Path],
        *,
        max_bytes: int = DEFAULT_SUBMISSION_MAX_BYTES,
    ) -> Path:
        if self.submissions_store is None:
            raise RuntimeError("No submissions_store configured to download submission")
        return self.submissions_store.download_submission(
            object_key,
            dest_path,
            max_bytes=max_bytes,
        )

    def publish_update_file(self, local_path: Union[str, Path], public_key: str) -> Optional[str]:
        if self.public_store is None:
            return None
        self.public_store.upload_file(
            local_path,
            public_key,
            content_type="application/octet-stream",
            cache_control="public, max-age=31536000, immutable",
        )
        return self.public_store.public_url(public_key)

    def publish_log_and_head(
        self,
        log_path: Union[str, Path],
        *,
        head_seq: int,
        head_hash: str,
        latest_checkpoint_seq: int,
        last_reset_seq: Optional[int] = None,
        last_reset_block: Optional[int] = None,
        base_checkpoint: Optional[Mapping[str, Any]] = None,
        llms_version: Optional[str] = None,
        breaking_change_at: Optional[str] = None,
        current_run: Optional[str] = None,
    ) -> None:
        if self.public_store is None:
            return
        self.public_store.upload_file(
            log_path,
            STREAM_LOG_KEY,
            content_type="application/x-ndjson",
            cache_control="no-cache, must-revalidate",
        )
        head_obj: dict[str, Any] = {
            "head_seq": int(head_seq),
            "head_hash": head_hash,
            "latest_checkpoint_seq": int(latest_checkpoint_seq),
            "last_reset_seq": int(last_reset_seq) if last_reset_seq is not None else None,
            "last_reset_block": int(last_reset_block) if last_reset_block is not None else None,
            "base_checkpoint": dict(base_checkpoint) if base_checkpoint is not None else None,
            "llms_version": llms_version,
            "breaking_change_at": breaking_change_at,
            "current_run": current_run,
            "updated_at_utc": _utc_iso(),
        }
        self.public_store.upload_json(
            STREAM_LOG_HEAD_KEY,
            head_obj,
            cache_control="no-cache, must-revalidate",
        )

    def publish_latest_checkpoint(
        self,
        *,
        seq: int,
        prefix: str,
        checkpoint_sha256: str,
        head_hash: str,
    ) -> Optional[dict[str, Any]]:
        if self.public_store is None:
            return None
        latest = {
            "schema_version": 1,
            "seq": int(seq),
            "prefix": str(prefix).rstrip("/"),
            "checkpoint_sha256": str(checkpoint_sha256),
            "head_hash": str(head_hash),
            "updated_at_utc": _utc_iso(),
        }
        self.public_store.upload_json(
            STREAM_LATEST_CHECKPOINT_KEY,
            latest,
            cache_control="no-cache, must-revalidate",
        )
        return latest

    def publish_log_bytes_and_head(
        self,
        log_bytes: bytes,
        *,
        head_seq: int,
        head_hash: str,
        latest_checkpoint_seq: int,
        last_reset_seq: Optional[int] = None,
        last_reset_block: Optional[int] = None,
        base_checkpoint: Optional[Mapping[str, Any]] = None,
        llms_version: Optional[str] = None,
        breaking_change_at: Optional[str] = None,
        current_run: Optional[str] = None,
    ) -> None:
        if self.public_store is None:
            return
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="stream_log_", suffix=".jsonl", delete=False
            ) as tf:
                tf.write(log_bytes)
                tmp_path = Path(tf.name)
            self.publish_log_and_head(
                tmp_path,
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
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def publish_scores_log(self, scores_log_path: Union[str, Path]) -> None:
        if self.public_store is None:
            return
        self.public_store.upload_file(
            scores_log_path,
            STREAM_SCORES_KEY,
            content_type="application/x-ndjson",
            cache_control="no-cache, must-revalidate",
        )

    def publish_score_batches_log(self, score_batches_log_path: Union[str, Path]) -> None:
        if self.public_store is None:
            return
        self.public_store.upload_file(
            score_batches_log_path,
            STREAM_SCORE_BATCHES_KEY,
            content_type="application/x-ndjson",
            cache_control="no-cache, must-revalidate",
        )

    def publish_skips_log(self, skips_log_path: Union[str, Path]) -> None:
        if self.public_store is None:
            return
        self.public_store.upload_file(
            skips_log_path,
            STREAM_SKIPS_KEY,
            content_type="application/x-ndjson",
            cache_control="no-cache, must-revalidate",
        )

    def publish_checkpoint_dir(
        self,
        ckpt_dir: Union[str, Path],
        *,
        seq: int,
        head_hash: str,
    ) -> Optional[dict[str, Any]]:
        if self.public_store is None:
            return None
        root = Path(ckpt_dir)
        manifest_path = root / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prefix = str(manifest.get("prefix") or stream_checkpoint_prefix(seq)).rstrip("/")
        for entry in manifest["files"]:
            rel = entry["path"]
            self.public_store.upload_file(
                root / rel,
                f"{prefix}/{rel}",
                cache_control="public, max-age=31536000, immutable",
            )
        self.public_store.upload_json(
            f"{prefix}/checkpoint_manifest.json",
            manifest,
            cache_control="public, max-age=31536000, immutable",
        )
        latest = {
            "schema_version": 1,
            "seq": int(seq),
            "head_hash": head_hash,
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "prefix": prefix,
            "updated_at_utc": _utc_iso(),
        }
        self.public_store.upload_json(
            STREAM_LATEST_CHECKPOINT_KEY,
            latest,
            cache_control="no-cache, must-revalidate",
        )
        return latest

    def read_signer_lease(self) -> Optional[dict[str, Any]]:
        if self.public_store is None:
            return None
        return self.public_store.get_json(STREAM_SIGNER_LEASE_KEY)

    def write_signer_lease(self, lease: Mapping[str, Any]) -> None:
        if self.public_store is None:
            return
        self.public_store.upload_json(
            STREAM_SIGNER_LEASE_KEY,
            dict(lease),
            cache_control="no-cache, must-revalidate",
        )

    def publish_json(self, key: str, payload: Mapping[str, Any], *, cache_control: str = "no-cache, must-revalidate") -> None:
        if self.public_store is None:
            return
        self.public_store.upload_json(
            key,
            dict(payload),
            cache_control=cache_control,
        )

    def publish_bytes(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        cache_control: str = "no-cache, must-revalidate",
    ) -> None:
        if self.public_store is None:
            return
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(prefix="stream_pub_", delete=False) as tf:
                tf.write(body)
                tmp_path = Path(tf.name)
            self.public_store.upload_file(
                tmp_path,
                key,
                content_type=content_type,
                cache_control=cache_control,
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def publish_fragments_json(self, payload: Mapping[str, Any]) -> None:
        self.publish_json("stream/fragments.json", payload, cache_control="no-cache")

    def publish_fragments_stats(self, payload: Mapping[str, Any]) -> None:
        self.publish_json("stream/fragments_stats.json", payload, cache_control="no-cache")

    def publish_runs_index(self, payload: Mapping[str, Any]) -> None:
        self.publish_json("stream/runs/index.json", payload, cache_control="no-cache")

    def publish_run_artifact(self, run_id: str, filename: str, body: bytes) -> None:
        ct = "application/json" if filename.endswith(".json") else "application/x-ndjson"
        cc = "public, max-age=3600" if filename != "index.json" else "no-cache"
        self.publish_bytes(f"stream/runs/{run_id}/{filename}", body, content_type=ct, cache_control=cc)

    def publish_weights_window(self, payload: Mapping[str, Any]) -> None:
        if self.public_store is None:
            return
        self.public_store.upload_json(
            STREAM_WEIGHTS_WINDOW_KEY,
            dict(payload),
            cache_control="no-cache, must-revalidate",
        )


class StreamR2Client:
    """Public HTTPS reader for miners syncing checkpoints, log.jsonl, updates, and presigned slots."""

    def __init__(
        self,
        public_base_url: str = DEFAULT_R2_PUBLIC_URL,
        *,
        timeout: float = 30.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.public_base_url = public_base_url.rstrip("/")
        self.timeout = float(timeout)
        self._session = session or requests.Session()
        self._session.headers.setdefault("User-Agent", USER_AGENT)

    def url(self, key: str) -> str:
        return f"{self.public_base_url}/{key.lstrip('/')}"

    def fetch_json(self, key: str) -> dict[str, Any]:
        resp = self._session.get(self.url(key), timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def fetch_latest_checkpoint(self) -> dict[str, Any]:
        return self.fetch_json(STREAM_LATEST_CHECKPOINT_KEY)

    def fetch_log_head(self) -> dict[str, Any]:
        return self.fetch_json(STREAM_LOG_HEAD_KEY)

    def fetch_presigned_manifest(self) -> dict[str, Any]:
        return self.fetch_json(STREAM_PRESIGNED_MANIFEST_KEY)

    def fetch_log_entries(self) -> list[dict[str, Any]]:
        resp = self._session.get(self.url(STREAM_LOG_KEY), timeout=self.timeout)
        resp.raise_for_status()
        entries: list[dict[str, Any]] = []
        for line in resp.text.splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def download_key(
        self,
        key: str,
        dest_path: Union[str, Path],
        *,
        expected_sha256: Optional[str] = None,
    ) -> Path:
        return download_file_with_resume(
            self.url(key),
            dest_path,
            expected_sha256=expected_sha256,
            session=self._session,
        )

    def download_checkpoint(
        self,
        prefix: str,
        dest_dir: Union[str, Path],
    ) -> dict[str, Any]:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        clean_prefix = prefix.strip("/")
        manifest = self.fetch_json(f"{clean_prefix}/checkpoint_manifest.json")
        for entry in manifest["files"]:
            rel = entry["path"]
            self.download_key(
                f"{clean_prefix}/{rel}",
                dest / rel,
                expected_sha256=entry.get("sha256"),
            )
        (dest / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest


def upload_teu_via_presigned_url(
    put_url: str,
    teu_path: Union[str, Path],
    *,
    timeout: float = 300.0,
) -> None:
    """HTTP PUT a .teu file to a presigned R2 URL."""
    path = Path(teu_path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        resp = requests.put(
            put_url,
            data=f,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(size),
                "User-Agent": USER_AGENT,
            },
            timeout=timeout,
        )
    resp.raise_for_status()
