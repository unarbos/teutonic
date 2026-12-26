"""Cloudflare R2 artifact store (S3-compatible) and public HTTPS miner downloader."""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import hashlib
import json
import mimetypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import requests

DEFAULT_R2_BUCKET = "teutonic-mech1"
DEFAULT_R2_SUBMISSIONS_BUCKET = "teutonic-mech1-submissions"
# Preferred public URL: custom domain on the teutonic-mech1 bucket (not r2.dev rate-limited).
# Fallback: https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev
DEFAULT_R2_PUBLIC_URL = "https://data.teutonic.ai"
R2_DEV_PUBLIC_URL = "https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev"
DEFAULT_MAX_SUBMISSION_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB (fits r=256 bf16 full-layer adapters, ~3.2 GB; under R2 5 GiB single-PUT limit)
USER_AGENT = "teutonic-m1/0.1"

# Keys that belong to the dashboard/site and must never be overwritten by model publishing helpers.
PROTECTED_SITE_KEYS = frozenset(
    {
        "dashboard.json",
        "mech1-dashboard.json",
        "index.html",
        "llms.txt",
        "favicon.png",
    }
)


def checkpoint_prefix(epoch: int) -> str:
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    return f"checkpoints/mech1/epoch_{epoch:04d}"


def loras_prefix(epoch: int) -> str:
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    return f"loras/mech1/epoch_{epoch:04d}"


CHAIN_INDEX_KEY = "published/chain_index.json"

# Never deleted by full-snapshot pruning (audit artifacts, LoRA deltas, pointers).
_PRUNE_PROTECTED_NAMES = frozenset(
    {
        "merge_manifest.json",
        "eval_results.json",
        "eval_audit.json",
        "per_doc_losses.json",
        "weights.json",
        "live_scores.json",
        "submissions_manifest.json",
        "chain_index.json",
        "latest.json",
        "dashboard.json",
    }
)


def published_prefix(epoch: int) -> str:
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    return f"published/epoch_{epoch:04d}"


def published_merge_manifest_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/merge_manifest.json"


def published_delta_key(epoch: int, uid: int) -> str:
    if uid < 0:
        raise ValueError(f"uid must be >= 0, got {uid}")
    return f"{published_prefix(epoch)}/uid_{uid:04d}.safetensors"


def published_submission_key(epoch: int, uid: int) -> str:
    if uid < 0:
        raise ValueError(f"uid must be >= 0, got {uid}")
    return f"{published_prefix(epoch)}/submissions/uid_{uid:04d}.safetensors"


def published_submissions_manifest_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/submissions_manifest.json"


def published_live_scores_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/live_scores.json"


def published_provisional_lora_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/provisional_lora.safetensors"


def published_correction_lora_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/correction_lora.safetensors"


def published_merged_lora_key(epoch: int) -> str:
    return f"{published_prefix(epoch)}/merged_lora.safetensors"


PROVISIONAL_LORA_KEYS = (
    "provisional_epoch",
    "provisional_base_epoch",
    "provisional_lora_key",
    "provisional_lora_url",
    "provisional_lora_sha256",
    "provisional_lora_bytes",
    "provisional_lora_rank",
    "provisional_loss",
    "provisional_updated_at_utc",
)


def presigned_prefix(epoch: int) -> str:
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    return f"presigned/epoch_{epoch:04d}"


def presigned_hotkey_key(epoch: int, hotkey: str) -> str:
    clean_hk = hotkey.strip()
    if not clean_hk or "/" in clean_hk or ".." in clean_hk:
        raise ValueError(f"Invalid hotkey for presigned mailbox key: {hotkey!r}")
    return f"{presigned_prefix(epoch)}/{clean_hk}.json"


def presigned_manifest_key(epoch: int) -> str:
    return f"{presigned_prefix(epoch)}/manifest.json"


def submission_prefix(epoch: int) -> str:
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    return f"submissions/epoch_{epoch:04d}"


def submission_object_key(epoch: int, uid: int, hotkey: str) -> str:
    if uid < 0:
        raise ValueError(f"uid must be >= 0, got {uid}")
    clean_hk = hotkey.strip()
    if not clean_hk or "/" in clean_hk or ".." in clean_hk:
        raise ValueError(f"Invalid hotkey for submission object key: {hotkey!r}")
    return f"{submission_prefix(epoch)}/uid_{uid:04d}_{clean_hk}.safetensors"


def sha256_file(path: Union[str, Path], chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_checkpoint_sha256(files: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over sorted (path, size, sha256) manifest entries."""
    h = hashlib.sha256()
    for entry in sorted(files, key=lambda e: e["path"]):
        line = f"{entry['path']}:{entry['size']}:{entry['sha256']}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def build_checkpoint_manifest(
    checkpoint_dir: Union[str, Path],
    epoch: int,
    *,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Scan a checkpoint directory and build checkpoint_manifest.json."""
    root = Path(checkpoint_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")

    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        rel = p.relative_to(root).as_posix()
        if rel == "checkpoint_manifest.json":
            continue
        size = p.stat().st_size
        digest = sha256_file(p)
        entries.append({"path": rel, "size": size, "sha256": digest})
        total_bytes += size

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "epoch": int(epoch),
        "prefix": checkpoint_prefix(epoch),
        "checkpoint_sha256": canonical_checkpoint_sha256(entries),
        "total_bytes": total_bytes,
        "file_count": len(entries),
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": entries,
    }
    if extra:
        manifest.update(extra)
    return manifest


@dataclass(frozen=True)
class R2Config:
    bucket: str = DEFAULT_R2_BUCKET
    endpoint_url: str = ""
    public_base_url: str = DEFAULT_R2_PUBLIC_URL
    access_key_id: str = ""
    secret_access_key: str = ""
    region_name: str = "auto"

    @classmethod
    def from_env(cls, env_file: Optional[Union[str, Path]] = None) -> "R2Config":
        vals: dict[str, str] = {}
        if env_file is not None:
            p = Path(env_file)
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    vals[k.strip()] = v.strip().strip('"').strip("'")

        def _get(name: str, default: str = "") -> str:
            return os.environ.get(name) or vals.get(name) or default

        acct = _get("TEUTONIC_R2_ACCOUNT_ID")
        endpoint = _get("TEUTONIC_R2_ENDPOINT")
        if not endpoint and acct:
            endpoint = f"https://{acct}.r2.cloudflarestorage.com"

        return cls(
            bucket=_get("TEUTONIC_R2_BUCKET", DEFAULT_R2_BUCKET),
            endpoint_url=endpoint,
            public_base_url=_get("TEUTONIC_R2_PUBLIC_URL", DEFAULT_R2_PUBLIC_URL).rstrip("/"),
            access_key_id=_get("TEUTONIC_R2_ACCESS_KEY_ID"),
            secret_access_key=_get("TEUTONIC_R2_SECRET_ACCESS_KEY"),
            region_name=_get("TEUTONIC_R2_REGION", "auto"),
        )

    @classmethod
    def from_submissions_env(cls, env_file: Optional[Union[str, Path]] = None) -> "R2Config":
        """Load private submissions bucket config (TEUTONIC_R2_SUBMISSIONS_*)."""
        vals: dict[str, str] = {}
        if env_file is not None:
            p = Path(env_file)
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    vals[k.strip()] = v.strip().strip('"').strip("'")

        def _get(name: str, fallback: str = "", default: str = "") -> str:
            return (
                os.environ.get(name)
                or vals.get(name)
                or (os.environ.get(fallback) if fallback else "")
                or (vals.get(fallback) if fallback else "")
                or default
            )

        acct = _get("TEUTONIC_R2_SUBMISSIONS_ACCOUNT_ID", "TEUTONIC_R2_ACCOUNT_ID")
        endpoint = _get("TEUTONIC_R2_SUBMISSIONS_ENDPOINT", "TEUTONIC_R2_ENDPOINT")
        if not endpoint and acct:
            endpoint = f"https://{acct}.r2.cloudflarestorage.com"

        return cls(
            bucket=_get(
                "TEUTONIC_R2_SUBMISSIONS_BUCKET",
                "TEUTONIC_R2_BUCKET",
                DEFAULT_R2_SUBMISSIONS_BUCKET,
            ),
            endpoint_url=endpoint,
            public_base_url="",  # Private bucket: MUST NOT have a public URL
            access_key_id=_get("TEUTONIC_R2_SUBMISSIONS_ACCESS_KEY_ID", "TEUTONIC_R2_ACCESS_KEY_ID"),
            secret_access_key=_get(
                "TEUTONIC_R2_SUBMISSIONS_SECRET_ACCESS_KEY", "TEUTONIC_R2_SECRET_ACCESS_KEY"
            ),
            region_name=_get("TEUTONIC_R2_SUBMISSIONS_REGION", "TEUTONIC_R2_REGION", "auto"),
        )


def _guess_content_type(path_or_key: str) -> str:
    if path_or_key.endswith(".safetensors"):
        return "application/octet-stream"
    if path_or_key.endswith(".json"):
        return "application/json; charset=utf-8"
    if path_or_key.endswith(".enc"):
        return "application/octet-stream"
    ct, _ = mimetypes.guess_type(path_or_key)
    return ct or "application/octet-stream"


SUBMISSION_WINDOW_KEYS = (
    "submission_window_epoch",
    "submission_open_block",
    "submission_close_block",
    "submission_start_block",
    "submission_window_blocks",
)


def _submission_window_fields(
    submission_epoch: int,
    window: Optional[dict[str, Any]],
    epoch_duration_blocks: Optional[int] = None,
) -> dict[str, Any]:
    if not window or window.get("close_block") is None:
        return {}
    out: dict[str, Any] = {
        "submission_window_epoch": int(submission_epoch),
        "submission_close_block": int(window["close_block"]),
    }
    if window.get("open_block") is not None:
        out["submission_open_block"] = int(window["open_block"])
    if window.get("start_block") is not None:
        out["submission_start_block"] = int(window["start_block"])
    if epoch_duration_blocks is not None:
        out["submission_window_blocks"] = int(epoch_duration_blocks)
    return out


class R2ArtifactStore:
    """S3-compatible Cloudflare R2 publisher for Mechanism 1 checkpoints, LoRAs, and pointers."""

    def __init__(
        self,
        config: R2Config,
        *,
        s3_client: Any = None,
        multipart_chunksize: int = 64 * 1024 * 1024,
        multipart_concurrency: int = 8,
    ) -> None:
        self.config = config
        self.multipart_chunksize = multipart_chunksize
        self.multipart_concurrency = multipart_concurrency
        if s3_client is not None:
            self._s3 = s3_client
        else:
            import boto3
            from botocore.config import Config

            if not config.endpoint_url:
                raise ValueError("R2Config.endpoint_url is required")
            if not config.access_key_id or not config.secret_access_key:
                raise ValueError("R2Config access_key_id and secret_access_key are required")
            self._s3 = boto3.client(
                "s3",
                endpoint_url=config.endpoint_url,
                aws_access_key_id=config.access_key_id,
                aws_secret_access_key=config.secret_access_key,
                region_name=config.region_name,
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 5, "mode": "standard"},
                    max_pool_connections=64,
                ),
            )

    def public_url(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.config.public_base_url.rstrip('/')}/{clean}"

    def _guard_key(self, key: str) -> str:
        clean = key.lstrip("/")
        if clean in PROTECTED_SITE_KEYS:
            raise ValueError(f"Refusing to overwrite protected site key: {clean}")
        return clean

    def head_object(self, key: str) -> Optional[dict[str, Any]]:
        clean = key.lstrip("/")
        try:
            return self._s3.head_object(Bucket=self.config.bucket, Key=clean)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def upload_file(
        self,
        local_path: Union[str, Path],
        key: str,
        *,
        content_type: Optional[str] = None,
        cache_control: Optional[str] = None,
        skip_if_same_size: bool = False,
    ) -> str:
        clean = self._guard_key(key)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"File not found for upload: {src}")

        size = src.stat().st_size
        if skip_if_same_size:
            existing = self.head_object(clean)
            if existing is not None and int(existing.get("ContentLength", -1)) == size:
                return self.public_url(clean)

        extra_args: dict[str, str] = {
            "ContentType": content_type or _guess_content_type(clean),
        }
        if cache_control:
            extra_args["CacheControl"] = cache_control

        if hasattr(self._s3, "upload_file"):
            try:
                from boto3.s3.transfer import TransferConfig

                tcfg = TransferConfig(
                    multipart_threshold=self.multipart_chunksize,
                    multipart_chunksize=self.multipart_chunksize,
                    max_concurrency=self.multipart_concurrency,
                    use_threads=True,
                )
                self._s3.upload_file(
                    str(src),
                    self.config.bucket,
                    clean,
                    ExtraArgs=extra_args,
                    Config=tcfg,
                )
            except ImportError:
                self._s3.put_object(
                    Bucket=self.config.bucket,
                    Key=clean,
                    Body=src.read_bytes(),
                    **extra_args,
                )
        else:
            self._s3.put_object(
                Bucket=self.config.bucket,
                Key=clean,
                Body=src.read_bytes(),
                **extra_args,
            )
        return self.public_url(clean)

    def upload_json(
        self,
        key: str,
        payload: dict[str, Any],
        *,
        cache_control: str = "no-cache, must-revalidate",
    ) -> str:
        clean = self._guard_key(key)
        body = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
        self._s3.put_object(
            Bucket=self.config.bucket,
            Key=clean,
            Body=body,
            ContentType="application/json; charset=utf-8",
            CacheControl=cache_control,
        )
        return self.public_url(clean)

    def get_json(self, key: str) -> Optional[dict[str, Any]]:
        """Read and parse a JSON object from R2, returning None if not found."""
        clean = key.lstrip("/")
        try:
            resp = self._s3.get_object(Bucket=self.config.bucket, Key=clean)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        body = resp["Body"]
        raw = body.read() if hasattr(body, "read") else bytes(body)
        return json.loads(raw.decode("utf-8"))

    def publish_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        epoch: int,
        *,
        max_workers: int = 4,
        skip_existing: bool = True,
        extra_manifest: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Publish all files of a checkpoint directory and its checkpoint_manifest.json to R2."""
        root = Path(checkpoint_dir).resolve()
        manifest = build_checkpoint_manifest(root, epoch, extra=extra_manifest)
        prefix = checkpoint_prefix(epoch)

        def _upload_one(entry: dict[str, Any]) -> None:
            rel = entry["path"]
            key = f"{prefix}/{rel}"
            cache = "public, max-age=31536000, immutable" if rel.endswith(".safetensors") else "no-cache"
            self.upload_file(
                root / rel,
                key,
                cache_control=cache,
                skip_if_same_size=skip_existing,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            futs = [ex.submit(_upload_one, e) for e in manifest["files"]]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        manifest_url = self.upload_json(f"{prefix}/checkpoint_manifest.json", manifest)
        manifest["manifest_url"] = manifest_url
        return manifest

    def publish_loras(
        self,
        epoch_pub_dir: Union[str, Path],
        epoch: int,
        *,
        max_workers: int = 4,
    ) -> list[str]:
        """Publish decrypted winning LoRAs for an epoch under loras/mech1/epoch_{e:04d}/."""
        root = Path(epoch_pub_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Epoch publication directory not found: {root}")
        prefix = loras_prefix(epoch)
        files = [p for p in sorted(root.rglob("*")) if p.is_file()]
        urls: list[str] = []

        def _up(p: Path) -> str:
            rel = p.relative_to(root).as_posix()
            return self.upload_file(p, f"{prefix}/{rel}", skip_if_same_size=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            for url in ex.map(_up, files):
                urls.append(url)
        return urls

    def delete_object(self, key: str) -> None:
        clean = self._guard_key(key)
        self._s3.delete_object(Bucket=self.config.bucket, Key=clean)

    def publish_lora_chain_epoch(
        self,
        *,
        epoch: int,
        parent_checkpoint_sha256: str,
        merged_checkpoint_sha256: str,
        winning_deltas: list[dict[str, Any]],
        next_epoch: Optional[int] = None,
        parent_epoch: Optional[int] = None,
        merged_lora_sha256: Optional[str] = None,
        full_snapshot_available: bool = False,
        max_workers: int = 4,
        extra_manifest: Optional[dict[str, Any]] = None,
        blended_loras: Optional[list[dict[str, Any]]] = None,
        upload_winning_deltas: bool = True,
    ) -> dict[str, Any]:
        """Publish lightweight LoRA-chain artifacts for an epoch (winning deltas, merge_manifest.json,
        and updated published/chain_index.json) without uploading the full base checkpoint."""
        ep = int(epoch)
        nxt = int(next_epoch if next_epoch is not None else ep + 1)
        par = int(parent_epoch if parent_epoch is not None else ep)

        # Normalize & sort winning deltas deterministically by uid
        ordered_inputs = sorted(winning_deltas, key=lambda d: int(d["uid"]))
        manifest_deltas: list[dict[str, Any]] = []
        upload_tasks: list[tuple[Path, str]] = []

        for d in ordered_inputs:
            uid = int(d["uid"])
            hotkey = str(d.get("hotkey") or "")
            weight = float(d["weight"])
            obj_key: Optional[str] = (
                str(d.get("object_key") or published_delta_key(ep, uid))
                if upload_winning_deltas
                else None
            )
            local_path = d.get("local_path")
            sha = d.get("sha256")
            if local_path is not None:
                lp = Path(local_path)
                if not lp.is_file():
                    raise FileNotFoundError(f"Winning delta file not found: {lp}")
                if not sha:
                    sha = sha256_file(lp)
                if upload_winning_deltas and obj_key is not None:
                    upload_tasks.append((lp, obj_key))
            if not sha:
                raise ValueError(f"sha256 is required for winning delta uid={uid}")
            entry: dict[str, Any] = {
                "uid": uid,
                "hotkey": hotkey,
                "object_key": obj_key,
                "public_url": self.public_url(obj_key) if obj_key is not None else None,
                "sha256": str(sha),
                "weight": weight,
            }
            if d.get("pay_weight") is not None:
                entry["pay_weight"] = float(d["pay_weight"])
            manifest_deltas.append(entry)

        manifest_blended: list[dict[str, Any]] = []
        if blended_loras:
            for b in blended_loras:
                role = str(b.get("role") or "merged")
                b_key = str(b["object_key"])
                b_local = b.get("local_path")
                b_sha = b.get("sha256")
                b_bytes = b.get("bytes")
                if b_local is not None:
                    blp = Path(b_local)
                    if not blp.is_file():
                        raise FileNotFoundError(f"Blended LoRA file not found ({role}): {blp}")
                    if not b_sha:
                        b_sha = sha256_file(blp)
                    if b_bytes is None:
                        b_bytes = int(blp.stat().st_size)
                    upload_tasks.append((blp, b_key))
                if not b_sha:
                    raise ValueError(f"sha256 is required for blended LoRA role={role}")
                manifest_blended.append(
                    {
                        "role": role,
                        "object_key": b_key,
                        "url": self.public_url(b_key),
                        "sha256": str(b_sha),
                        "bytes": None if b_bytes is None else int(b_bytes),
                        "rank": None if b.get("rank") is None else int(b["rank"]),
                        "weight": float(b.get("weight", 1.0)),
                    }
                )

        if upload_tasks:
            def _up_delta(item: tuple[Path, str]) -> str:
                lp, key = item
                return self.upload_file(
                    lp,
                    key,
                    content_type="application/octet-stream",
                    cache_control="public, max-age=31536000, immutable",
                    skip_if_same_size=True,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
                futs = [ex.submit(_up_delta, item) for item in upload_tasks]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        merge_manifest: dict[str, Any] = {
            "schema_version": 1,
            "epoch": ep,
            "parent_epoch": par,
            "next_epoch": nxt,
            "parent_checkpoint_sha256": str(parent_checkpoint_sha256),
            "merged_checkpoint_sha256": str(merged_checkpoint_sha256),
            "base_sha256_before": str(parent_checkpoint_sha256),
            "base_sha256_after": str(merged_checkpoint_sha256),
            "merged_lora_sha256": merged_lora_sha256,
            "winning_deltas": manifest_deltas,
            "blended_loras": manifest_blended,
            "blended_lora_mode": bool(manifest_blended),
            "full_snapshot_available": bool(full_snapshot_available),
            "updated_at_utc": now_utc,
        }
        if extra_manifest:
            merge_manifest.update(extra_manifest)
        mm_key = published_merge_manifest_key(ep)
        mm_url = self.upload_json(mm_key, merge_manifest, cache_control="no-cache, must-revalidate")

        # Update published/chain_index.json idempotently
        existing_idx = self.get_json(CHAIN_INDEX_KEY) or {}
        epochs_by_num: dict[int, dict[str, Any]] = {}
        for row in existing_idx.get("epochs", []):
            if isinstance(row, dict) and "epoch" in row:
                epochs_by_num[int(row["epoch"])] = dict(row)

        # Keep audit-artifact links previously added to this row (storage.publication.annotate_indexes)
        _prev_links = {k: v for k, v in epochs_by_num.get(ep, {}).items() if k.endswith("_url") or k.endswith("_key")}
        epochs_by_num[ep] = {
            "epoch": ep,
            "parent_epoch": par,
            "next_epoch": nxt,
            "parent_checkpoint_sha256": str(parent_checkpoint_sha256),
            "merged_checkpoint_sha256": str(merged_checkpoint_sha256),
            "merge_manifest_key": mm_key,
            "merge_manifest_url": mm_url,
            "winning_uids": [d["uid"] for d in manifest_deltas],
            "blended_lora_mode": bool(manifest_blended),
            "full_snapshot_available": bool(full_snapshot_available),
        }
        for _k, _v in _prev_links.items():
            epochs_by_num[ep].setdefault(_k, _v)

        full_snapshots = {0}
        for s in existing_idx.get("full_snapshots", []):
            try:
                full_snapshots.add(int(s))
            except (TypeError, ValueError):
                pass
        if full_snapshot_available:
            full_snapshots.add(nxt)
        sorted_snaps = sorted(full_snapshots)
        latest_snap = sorted_snaps[-1]
        snap_prefix = checkpoint_prefix(latest_snap)

        ordered_epochs = [epochs_by_num[k] for k in sorted(epochs_by_num.keys())]
        latest_ep_row = ordered_epochs[-1]
        chain_index: dict[str, Any] = {
            "schema_version": 1,
            "current_epoch": int(latest_ep_row["next_epoch"]),
            "current_checkpoint_sha256": str(latest_ep_row["merged_checkpoint_sha256"]),
            "latest_full_snapshot_epoch": latest_snap,
            "latest_full_snapshot_prefix": snap_prefix,
            "latest_full_snapshot_manifest_url": self.public_url(f"{snap_prefix}/checkpoint_manifest.json"),
            "full_snapshots": sorted_snaps,
            "epochs": ordered_epochs,
            "updated_at_utc": now_utc,
        }
        if "epoch_artifacts" in existing_idx:
            chain_index["epoch_artifacts"] = existing_idx["epoch_artifacts"]
        if "latest_url" in existing_idx:
            chain_index["latest_url"] = existing_idx["latest_url"]
        ci_url = self.upload_json(CHAIN_INDEX_KEY, chain_index, cache_control="no-cache, must-revalidate")
        return {
            "merge_manifest": merge_manifest,
            "chain_index": chain_index,
            "merge_manifest_key": mm_key,
            "merge_manifest_url": mm_url,
            "chain_index_key": CHAIN_INDEX_KEY,
            "chain_index_url": ci_url,
        }

    def mark_snapshot_available(
        self,
        epoch: int,
        *,
        checkpoint_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record that a full checkpoint snapshot for `epoch` has finished uploading to R2."""
        ep = int(epoch)
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Update published/epoch_{ep-1:04d}/merge_manifest.json if present
        if ep > 0:
            mm_key = published_merge_manifest_key(ep - 1)
            mm = self.get_json(mm_key)
            if mm is not None:
                mm["full_snapshot_available"] = True
                mm["updated_at_utc"] = now_utc
                self.upload_json(mm_key, mm, cache_control="no-cache, must-revalidate")

        # 2. Update published/chain_index.json
        idx = self.get_json(CHAIN_INDEX_KEY) or {
            "schema_version": 1,
            "current_epoch": ep,
            "current_checkpoint_sha256": checkpoint_sha256 or "",
            "full_snapshots": [0],
            "epochs": [],
        }
        snaps = {0, ep}
        for s in idx.get("full_snapshots", []):
            try:
                snaps.add(int(s))
            except (TypeError, ValueError):
                pass
        sorted_snaps = sorted(snaps)
        latest_snap = sorted_snaps[-1]
        snap_prefix = checkpoint_prefix(latest_snap)

        for row in idx.get("epochs", []):
            if isinstance(row, dict) and int(row.get("next_epoch", -1)) == ep:
                row["full_snapshot_available"] = True

        idx["full_snapshots"] = sorted_snaps
        idx["latest_full_snapshot_epoch"] = latest_snap
        idx["latest_full_snapshot_prefix"] = snap_prefix
        idx["latest_full_snapshot_manifest_url"] = self.public_url(f"{snap_prefix}/checkpoint_manifest.json")
        idx["updated_at_utc"] = now_utc
        self.upload_json(CHAIN_INDEX_KEY, idx, cache_control="no-cache, must-revalidate")

        # 3. Update latest.json snapshot pointer without clobbering a newer current_epoch
        latest = self.get_json("latest.json")
        if latest is not None:
            prev_snap = int(latest.get("latest_full_snapshot_epoch", 0) or 0)
            latest["latest_full_snapshot_epoch"] = max(prev_snap, latest_snap)
            if int(latest.get("current_epoch", -1)) == ep:
                latest["full_snapshot_available"] = True
            latest["updated_at_utc"] = now_utc
            self.upload_json("latest.json", latest, cache_control="no-cache, must-revalidate")

        return idx

    def prune_full_snapshots(self, *, keep_full_snapshots: int = 2) -> dict[str, Any]:
        """Delete old intermediate full-checkpoint snapshots from R2 (best-effort).

        Always keeps Epoch 0 (genesis) plus the newest keep_full_snapshots non-zero full
        snapshots. For every other snapshot epoch e only the files listed in
        checkpoints/mech1/epoch_{e:04d}/checkpoint_manifest.json (plus that manifest) are
        deleted; audit artifacts and LoRA files under published/ or loras/ are never
        touched. published/epoch_{e-1:04d}/merge_manifest.json (the merge that produced
        checkpoint e) and the matching chain_index.json row get
        full_snapshot_available: false, and e is removed from full_snapshots.
        keep_full_snapshots <= 0 disables pruning.
        """
        keep = int(keep_full_snapshots)
        result: dict[str, Any] = {"keep_full_snapshots": keep, "pruned": [], "kept": [], "errors": []}
        if keep <= 0:
            result["disabled"] = True
            return result

        idx = self.get_json(CHAIN_INDEX_KEY)
        if not idx:
            return result
        snaps: set[int] = {0}
        for s in idx.get("full_snapshots", []):
            try:
                snaps.add(int(s))
            except (TypeError, ValueError):
                pass
        non_zero = sorted(s for s in snaps if s > 0)
        kept = {0} | set(non_zero[-keep:])
        candidates = [s for s in non_zero if s not in kept]
        result["kept"] = sorted(kept)
        if not candidates:
            return result

        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pruned: list[int] = []
        for e in candidates:
            prefix = checkpoint_prefix(e) + "/"
            manifest_key = f"{prefix}checkpoint_manifest.json"
            try:
                manifest = self.get_json(manifest_key)
            except Exception as exc:  # noqa: BLE001
                result["errors"].append(f"epoch {e}: read {manifest_key}: {type(exc).__name__}: {exc}")
                continue
            deleted: list[str] = []
            failed = False
            if manifest is not None:
                for entry in manifest.get("files", []) or []:
                    rel = str(entry.get("path", "")) if isinstance(entry, dict) else str(entry)
                    if not rel or rel.startswith("/") or ".." in rel.split("/"):
                        continue
                    name = rel.rsplit("/", 1)[-1]
                    if name in _PRUNE_PROTECTED_NAMES or rel.startswith("submissions/"):
                        continue
                    key = f"{prefix}{rel}"
                    try:
                        self.delete_object(key)
                        deleted.append(key)
                    except Exception as exc:  # noqa: BLE001
                        failed = True
                        result["errors"].append(f"epoch {e}: delete {key}: {type(exc).__name__}: {exc}")
                if not failed:
                    try:
                        self.delete_object(manifest_key)
                        deleted.append(manifest_key)
                    except Exception as exc:  # noqa: BLE001
                        failed = True
                        result["errors"].append(f"epoch {e}: delete {manifest_key}: {type(exc).__name__}: {exc}")
            if failed:
                continue

            # The merge manifest describing checkpoint e is published/epoch_{e-1}/merge_manifest.json.
            try:
                mm_key = published_merge_manifest_key(e - 1)
                mm = self.get_json(mm_key)
                if mm is not None and int(mm.get("next_epoch", e)) == e:
                    mm["full_snapshot_available"] = False
                    mm["updated_at_utc"] = now_utc
                    self.upload_json(mm_key, mm, cache_control="no-cache, must-revalidate")
            except Exception as exc:  # noqa: BLE001
                result["errors"].append(f"epoch {e}: merge_manifest update: {type(exc).__name__}: {exc}")
            pruned.append(e)
            result.setdefault("deleted_keys", {})[str(e)] = deleted

        if pruned:
            try:
                idx = self.get_json(CHAIN_INDEX_KEY) or idx
                pruned_set = set(pruned)
                remaining = sorted(s for s in snaps if s not in pruned_set)
                idx["full_snapshots"] = remaining
                for row in idx.get("epochs", []):
                    if isinstance(row, dict):
                        try:
                            if int(row.get("next_epoch", -1)) in pruned_set:
                                row["full_snapshot_available"] = False
                        except (TypeError, ValueError):
                            pass
                prev_latest = int(idx.get("latest_full_snapshot_epoch", 0) or 0)
                latest_snap = prev_latest if prev_latest not in pruned_set else (remaining[-1] if remaining else 0)
                idx["latest_full_snapshot_epoch"] = latest_snap
                idx["latest_full_snapshot_prefix"] = checkpoint_prefix(latest_snap)
                idx["latest_full_snapshot_manifest_url"] = self.public_url(
                    f"{checkpoint_prefix(latest_snap)}/checkpoint_manifest.json"
                )
                idx["updated_at_utc"] = now_utc
                self.upload_json(CHAIN_INDEX_KEY, idx, cache_control="no-cache, must-revalidate")
            except Exception as exc:  # noqa: BLE001
                result["errors"].append(f"chain_index update: {type(exc).__name__}: {exc}")
        result["pruned"] = pruned
        return result

    def publish_epoch_submissions(
        self,
        *,
        epoch: int,
        submissions: list[dict[str, Any]],
        close_block: Optional[int] = None,
        base_checkpoint_sha256: Optional[str] = None,
        max_workers: int = 8,
        embargo_epochs: int = 0,
        released_at_epoch: Optional[int] = None,
        original_embargo_epochs: Optional[int] = None,
        original_public_after_epoch: Optional[int] = None,
    ) -> dict[str, Any]:
        """Publish epoch submissions metadata (and raw files when embargo_epochs <= 0) to public R2.

        When embargo_epochs > 0, individual miner safetensors remain private in the submissions
        bucket for embargo_epochs epochs; only metadata + SHA-256 hashes are written to
        published/epoch_{e:04d}/submissions_manifest.json with submissions_public: False
        and public_url: None until delayed archival release at epoch e + embargo_epochs.
        """
        ep = int(epoch)
        embargo = max(0, int(embargo_epochs))
        is_embargoed = embargo > 0
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ordered = sorted(submissions, key=lambda d: int(d["uid"]))
        upload_tasks: list[tuple[Path, str]] = []
        manifest_rows: list[dict[str, Any]] = []

        for item in ordered:
            uid = int(item["uid"])
            obj_key: Optional[str] = None if is_embargoed else published_submission_key(ep, uid)
            local_path = item.get("local_path")
            sha = item.get("sha256")
            if local_path is not None:
                lp = Path(local_path)
                if not lp.is_file():
                    raise FileNotFoundError(f"Submission file not found for uid={uid}: {lp}")
                if not sha:
                    sha = sha256_file(lp)
                if not is_embargoed and obj_key is not None:
                    upload_tasks.append((lp, obj_key))
            size_bytes = item.get("size_bytes")
            if size_bytes is None and local_path is not None and Path(local_path).is_file():
                size_bytes = Path(local_path).stat().st_size
            manifest_rows.append(
                {
                    "uid": uid,
                    "hotkey": str(item.get("hotkey") or ""),
                    "object_key": obj_key,
                    "public_url": None if obj_key is None else self.public_url(obj_key),
                    "sha256": str(sha or ""),
                    "commit_block": None if item.get("commit_block") is None else int(item["commit_block"]),
                    "size_bytes": None if size_bytes is None else int(size_bytes),
                }
            )

        if upload_tasks:
            def _up(pair: tuple[Path, str]) -> str:
                lp, key = pair
                return self.upload_file(
                    lp,
                    key,
                    content_type="application/octet-stream",
                    cache_control="public, max-age=31536000, immutable",
                    skip_if_same_size=True,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(upload_tasks)))) as ex:
                list(ex.map(_up, upload_tasks))

        eff_embargo = embargo if is_embargoed else (
            int(original_embargo_epochs) if original_embargo_epochs is not None else 0
        )
        eff_public_after = (ep + embargo) if is_embargoed else (
            int(original_public_after_epoch) if original_public_after_epoch is not None else ep
        )
        manifest: dict[str, Any] = {
            "schema_version": 2,
            "epoch": ep,
            "close_block": None if close_block is None else int(close_block),
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "submissions_public": not is_embargoed,
            "submissions_embargo_epochs": eff_embargo,
            "submissions_public_after_epoch": eff_public_after,
            "published_at_utc": now_utc,
            "count": len(manifest_rows),
            "submissions": manifest_rows,
        }
        if released_at_epoch is not None:
            manifest["submissions_released_at_epoch"] = int(released_at_epoch)
            manifest["submissions_released_at_utc"] = now_utc
        m_key = published_submissions_manifest_key(ep)
        m_url = self.upload_json(m_key, manifest, cache_control="no-cache, must-revalidate")
        return {
            "manifest": manifest,
            "manifest_key": m_key,
            "manifest_url": m_url,
        }

    def publish_live_scores(
        self,
        epoch: int,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Publish real-time intermediate eval scores to published/epoch_{e:04d}/live_scores.json."""
        ep = int(epoch)
        key = published_live_scores_key(ep)
        url = self.upload_json(key, payload, cache_control="no-cache, must-revalidate")
        return {"live_scores_key": key, "live_scores_url": url}

    def publish_provisional_lora(
        self,
        *,
        epoch: int,
        local_path: Union[str, Path],
        sha256: Optional[str] = None,
        size_bytes: Optional[int] = None,
        rank: Optional[int] = None,
        provisional_loss: Optional[float] = None,
    ) -> dict[str, Any]:
        """Upload provisional_lora.safetensors and advertise it on latest.json without
        overwriting the finalized current_epoch or checkpoint_sha256."""
        ep = int(epoch)
        lp = Path(local_path)
        if not lp.is_file():
            raise FileNotFoundError(f"Provisional LoRA file not found: {lp}")
        sha = str(sha256 or sha256_file(lp))
        nbytes = int(size_bytes if size_bytes is not None else lp.stat().st_size)
        obj_key = published_provisional_lora_key(ep)
        url = self.upload_file(
            lp,
            obj_key,
            content_type="application/octet-stream",
            cache_control="public, max-age=31536000, immutable",
            skip_if_same_size=True,
        )
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing = self.get_json("latest.json") or {}
        existing.update(
            {
                "provisional_epoch": ep,
                "provisional_base_epoch": ep,
                "provisional_lora_key": obj_key,
                "provisional_lora_url": url,
                "provisional_lora_sha256": sha,
                "provisional_lora_bytes": nbytes,
                "provisional_lora_rank": None if rank is None else int(rank),
                "provisional_loss": None if provisional_loss is None else float(provisional_loss),
                "provisional_updated_at_utc": now_utc,
                "updated_at_utc": now_utc,
            }
        )
        self.upload_json("latest.json", existing, cache_control="no-cache, must-revalidate")
        try:
            self.upload_json("published/latest.json", existing, cache_control="no-cache, must-revalidate")
        except Exception:
            pass
        return {
            "role": "provisional",
            "provisional_epoch": ep,
            "provisional_base_epoch": ep,
            "object_key": obj_key,
            "url": url,
            "sha256": sha,
            "bytes": nbytes,
            "rank": None if rank is None else int(rank),
            "provisional_loss": None if provisional_loss is None else float(provisional_loss),
        }

    def publish_submission_window(
        self,
        *,
        submission_epoch: int,
        open_block: Optional[int],
        close_block: Optional[int],
        start_block: Optional[int] = None,
        epoch_duration_blocks: Optional[int] = None,
    ) -> dict[str, Any]:
        """Publish the submission window of an epoch into latest.json (read-modify-write).

        Skips if latest.json advertises a different submission_epoch, so a stale writer never
        overwrites a newer epoch's window.
        """
        fields = _submission_window_fields(
            submission_epoch,
            {"open_block": open_block, "close_block": close_block, "start_block": start_block},
            epoch_duration_blocks,
        )
        latest = self.get_json("latest.json") or {}
        adv = latest.get("submission_epoch")
        if adv is not None and int(adv) != int(submission_epoch):
            return latest
        latest.update(fields)
        if isinstance(latest.get("active_eval"), dict):
            latest["active_eval"].update(fields)
        self.upload_json("latest.json", latest, cache_control="no-cache, must-revalidate")
        try:
            self.upload_json("published/latest.json", latest, cache_control="no-cache, must-revalidate")
        except Exception:
            pass
        idx = self.get_json(CHAIN_INDEX_KEY)
        if idx is not None:
            idx.update(fields)
            self.upload_json(CHAIN_INDEX_KEY, idx, cache_control="no-cache, must-revalidate")
        return latest

    def update_active_eval_pointers(
        self,
        *,
        evaluating_epoch: int,
        submission_epoch: int,
        submissions_manifest_url: str,
        live_scores_url: str,
        submission_window: Optional[dict[str, Any]] = None,
        epoch_duration_blocks: Optional[int] = None,
    ) -> dict[str, Any]:
        """Update latest.json and published/chain_index.json with active eval & next submission epoch pointers."""
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        window_fields = _submission_window_fields(submission_epoch, submission_window, epoch_duration_blocks)
        active_eval = {
            "epoch": int(evaluating_epoch),
            "submission_epoch": int(submission_epoch),
            "submissions_manifest_key": published_submissions_manifest_key(evaluating_epoch),
            "submissions_manifest_url": str(submissions_manifest_url),
            "live_scores_key": published_live_scores_key(evaluating_epoch),
            "live_scores_url": str(live_scores_url),
            "updated_at_utc": now_utc,
        }
        latest = self.get_json("latest.json") or {}
        latest.update(
            {
                "evaluating_epoch": int(evaluating_epoch),
                "submission_epoch": int(submission_epoch),
                "submissions_manifest_url": str(submissions_manifest_url),
                "live_scores_url": str(live_scores_url),
                "active_eval": active_eval,
                "updated_at_utc": now_utc,
            }
        )
        for _k in SUBMISSION_WINDOW_KEYS:
            latest.pop(_k, None)
        latest.update(window_fields)
        if window_fields:
            active_eval.update(window_fields)
        self.upload_json("latest.json", latest, cache_control="no-cache, must-revalidate")
        try:
            self.upload_json("published/latest.json", latest, cache_control="no-cache, must-revalidate")
        except Exception:
            pass

        idx = self.get_json(CHAIN_INDEX_KEY)
        if idx is not None:
            idx["active_eval"] = active_eval
            idx["submission_epoch"] = int(submission_epoch)
            for _k in SUBMISSION_WINDOW_KEYS:
                idx.pop(_k, None)
            idx.update(window_fields)
            idx["updated_at_utc"] = now_utc
            self.upload_json(CHAIN_INDEX_KEY, idx, cache_control="no-cache, must-revalidate")

        return active_eval

    def publish_latest_pointer(
        self,
        *,
        current_epoch: int,
        checkpoint_sha256: str,
        validator_x25519_pubkey: Optional[str] = None,
        netuid: int = 3,
        mecid: int = 0,
        channel: int = 1,
        extra: Optional[dict[str, Any]] = None,
        clear_provisional: bool = False,
    ) -> dict[str, Any]:
        """Write latest.json pointer at the root of the R2 model bucket."""
        prefix = checkpoint_prefix(current_epoch)
        p_prefix = presigned_prefix(current_epoch)
        payload: dict[str, Any] = {
            "schema_version": 2,
            "netuid": int(netuid),
            "mecid": int(mecid),
            "channel": int(channel),
            "current_epoch": int(current_epoch),
            "checkpoint_prefix": prefix,
            "checkpoint_manifest_url": self.public_url(f"{prefix}/checkpoint_manifest.json"),
            "checkpoint_sha256": checkpoint_sha256,
            "submission_mode": "ed25519-presigned-r2",
            "presigned_prefix": p_prefix,
            "presigned_manifest_url": self.public_url(f"{p_prefix}/manifest.json"),
            "updated_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if validator_x25519_pubkey:
            payload["validator_x25519_pubkey"] = validator_x25519_pubkey
        if extra:
            payload.update(extra)
        # Carry over the per-epoch audit-artifact links (storage.publication.annotate_indexes)
        # so publishing a new pointer does not drop them from latest.json.
        try:
            _prev = self.get_json("latest.json") or {}
        except Exception:
            _prev = {}
        for _k in (
            "epoch_artifacts",
            "eval_results_url",
            "eval_audit_url",
            "chain_index_url",
            "published_latest_mirror_url",
            "artifacts_updated_at_utc",
            "active_eval",
            "evaluating_epoch",
        ) + SUBMISSION_WINDOW_KEYS:
            if _k in _prev and _k not in payload:
                payload[_k] = _prev[_k]
        # Carry provisional pointer only if it is for current_epoch or newer and not explicitly cleared.
        if not clear_provisional:
            _pe = _prev.get("provisional_epoch")
            if _pe is not None and int(_pe) >= int(current_epoch):
                for _k in PROVISIONAL_LORA_KEYS:
                    if _k in _prev and _k not in payload:
                        payload[_k] = _prev[_k]
        else:
            for _k in PROVISIONAL_LORA_KEYS:
                payload.pop(_k, None)
        # Never carry a window that belongs to a different submission epoch.
        _se = payload.get("submission_epoch")
        _we = payload.get("submission_window_epoch")
        if _se is not None and _we is not None and int(_se) != int(_we):
            for _k in SUBMISSION_WINDOW_KEYS:
                if _k not in (extra or {}):
                    payload.pop(_k, None)
        self.upload_json("latest.json", payload, cache_control="no-cache, must-revalidate")
        try:
            self.upload_json("published/latest.json", payload, cache_control="no-cache, must-revalidate")
        except Exception:
            pass
        return payload

    # --- Presigned multipart upload helpers (for remote GPU pods without R2 credentials) ---

    def create_presigned_multipart(
        self,
        key: str,
        total_size: int,
        *,
        part_size: int = 100 * 1024 * 1024,
        expires_in: int = 3600,
        content_type: Optional[str] = None,
    ) -> dict[str, Any]:
        clean = self._guard_key(key)
        ct = content_type or _guess_content_type(clean)
        if total_size <= part_size:
            url = self._s3.generate_presigned_url(
                "put_object",
                Params={"Bucket": self.config.bucket, "Key": clean, "ContentType": ct},
                ExpiresIn=expires_in,
            )
            return {
                "mode": "single",
                "key": clean,
                "content_type": ct,
                "url": url,
                "total_size": total_size,
            }

        resp = self._s3.create_multipart_upload(
            Bucket=self.config.bucket,
            Key=clean,
            ContentType=ct,
        )
        upload_id = resp["UploadId"]
        parts = []
        offset = 0
        part_number = 1
        while offset < total_size:
            length = min(part_size, total_size - offset)
            url = self._s3.generate_presigned_url(
                "upload_part",
                Params={
                    "Bucket": self.config.bucket,
                    "Key": clean,
                    "UploadId": upload_id,
                    "PartNumber": part_number,
                },
                ExpiresIn=expires_in,
            )
            parts.append(
                {
                    "part_number": part_number,
                    "offset": offset,
                    "length": length,
                    "url": url,
                }
            )
            offset += length
            part_number += 1
        return {
            "mode": "multipart",
            "key": clean,
            "upload_id": upload_id,
            "total_size": total_size,
            "part_size": part_size,
            "parts": parts,
        }

    def complete_presigned_multipart(
        self,
        key: str,
        upload_id: str,
        parts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        clean = self._guard_key(key)
        formatted = sorted(
            [{"PartNumber": int(p["part_number"]), "ETag": str(p["etag"])} for p in parts],
            key=lambda x: x["PartNumber"],
        )
        return self._s3.complete_multipart_upload(
            Bucket=self.config.bucket,
            Key=clean,
            UploadId=upload_id,
            MultipartUpload={"Parts": formatted},
        )

    def abort_presigned_multipart(self, key: str, upload_id: str) -> None:
        clean = self._guard_key(key)
        self._s3.abort_multipart_upload(
            Bucket=self.config.bucket,
            Key=clean,
            UploadId=upload_id,
        )


# --- Public HTTP/HTTPS miner downloader ---


def _http_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def fetch_latest_manifest(
    base_url: str = DEFAULT_R2_PUBLIC_URL,
    *,
    timeout: int = 30,
    session: Optional[requests.Session] = None,
) -> dict[str, Any]:
    sess = session or _http_session()
    url = f"{base_url.rstrip('/')}/latest.json"
    r = sess.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_checkpoint_manifest(
    base_url: str = DEFAULT_R2_PUBLIC_URL,
    epoch: int = 0,
    *,
    timeout: int = 30,
    session: Optional[requests.Session] = None,
) -> dict[str, Any]:
    sess = session or _http_session()
    url = f"{base_url.rstrip('/')}/{checkpoint_prefix(epoch)}/checkpoint_manifest.json"
    r = sess.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_chain_index(
    base_url: str = DEFAULT_R2_PUBLIC_URL,
    *,
    timeout: int = 30,
    session: Optional[requests.Session] = None,
) -> Optional[dict[str, Any]]:
    """Fetch published/chain_index.json from R2 public HTTP(S), returning None on 404."""
    sess = session or _http_session()
    url = f"{base_url.rstrip('/')}/{CHAIN_INDEX_KEY}"
    r = sess.get(url, timeout=timeout)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def fetch_merge_manifest(
    base_url: str = DEFAULT_R2_PUBLIC_URL,
    epoch: int = 0,
    *,
    timeout: int = 30,
    session: Optional[requests.Session] = None,
) -> dict[str, Any]:
    """Fetch published/epoch_{epoch:04d}/merge_manifest.json from R2 public HTTP(S)."""
    sess = session or _http_session()
    url = f"{base_url.rstrip('/')}/{published_merge_manifest_key(epoch)}"
    r = sess.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def download_file_with_resume(
    url: str,
    dest_path: Union[str, Path],
    *,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    timeout: int = 120,
    max_retries: int = 4,
    chunk_size: int = 4 * 1024 * 1024,
    session: Optional[requests.Session] = None,
) -> Path:
    """Download a file via HTTP(S) with Range-resume support and strict SHA-256 verification."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Fast path: destination already exists and matches expected size + sha256.
    if dest.is_file():
        size_ok = expected_size is None or dest.stat().st_size == expected_size
        sha_ok = expected_sha256 is None or sha256_file(dest) == expected_sha256
        if size_ok and sha_ok:
            return dest

    part = dest.with_name(dest.name + ".part")
    sess = session or _http_session()

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            existing_bytes = part.stat().st_size if part.is_file() else 0
            if expected_size is not None and existing_bytes > expected_size:
                part.unlink(missing_ok=True)
                existing_bytes = 0

            headers: dict[str, str] = {}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"

            with sess.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416 and expected_size is not None and existing_bytes == expected_size:
                    pass
                else:
                    resp.raise_for_status()
                    mode = "ab" if (existing_bytes > 0 and resp.status_code == 206) else "wb"
                    with open(part, mode) as f:
                        for chunk in resp.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)

            if expected_size is not None and part.stat().st_size != expected_size:
                raise IOError(
                    f"Size mismatch for {url}: got {part.stat().st_size}, expected {expected_size}"
                )
            if expected_sha256 is not None:
                got_sha = sha256_file(part)
                if got_sha != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {url}: got {got_sha}, expected {expected_sha256}"
                    )

            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 ** attempt, 10.0))

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}") from last_err


def download_checkpoint(
    base_url: str,
    epoch: int,
    dest_dir: Union[str, Path],
    *,
    max_workers: int = 4,
    verify_sha256: bool = True,
    timeout: int = 120,
) -> dict[str, Any]:
    """Download and verify a full epoch checkpoint from R2 public HTTP(S)."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    manifest = fetch_checkpoint_manifest(base_url, epoch, timeout=timeout)

    prefix = manifest.get("prefix") or checkpoint_prefix(epoch)
    files = manifest.get("files", [])
    if not files:
        raise ValueError(f"Empty checkpoint manifest for epoch {epoch}")

    if verify_sha256:
        expected_canon = canonical_checkpoint_sha256(files)
        if manifest.get("checkpoint_sha256") and manifest["checkpoint_sha256"] != expected_canon:
            raise ValueError(
                f"Manifest canonical checkpoint_sha256 mismatch: "
                f"{manifest['checkpoint_sha256']} != {expected_canon}"
            )

    base = base_url.rstrip("/")

    def _fetch_one(entry: dict[str, Any]) -> None:
        rel = entry["path"]
        target = (dest / rel).resolve()
        target.relative_to(dest)  # guard against path traversal
        url = f"{base}/{prefix.strip('/')}/{rel}"
        download_file_with_resume(
            url,
            target,
            expected_size=int(entry["size"]),
            expected_sha256=entry["sha256"] if verify_sha256 else None,
            timeout=timeout,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(_fetch_one, e) for e in files]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    (dest / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _expected_epoch_weight_sha(chain_index: dict[str, Any], epoch: int) -> Optional[str]:
    """Return expected checkpoint_sha256 (weight hash) for `epoch` from chain_index, if known."""
    for row in chain_index.get("epochs", []):
        if not isinstance(row, dict):
            continue
        if epoch == 0 and int(row.get("parent_epoch", -1)) == 0:
            sha = row.get("parent_checkpoint_sha256")
            if isinstance(sha, str) and sha:
                return sha
        if int(row.get("next_epoch", -1)) == epoch:
            sha = row.get("merged_checkpoint_sha256")
            if isinstance(sha, str) and sha:
                return sha
    return None


def sync_checkpoint(
    base_url: str,
    dest_dir: Union[str, Path],
    *,
    target_epoch: Optional[int] = None,
    local_checkpoint_dir: Optional[Union[str, Path]] = None,
    search_dirs: Optional[list[Union[str, Path]]] = None,
    max_workers: int = 4,
    verify_sha256: bool = True,
    timeout: int = 120,
    merge_device: str = "auto",
    include_provisional: bool = False,
) -> dict[str, Any]:
    """Sync a miner to `target_epoch` (default: latest) using LoRA-chain replay when possible.

    1. Fetches `published/chain_index.json` (falls back to `download_checkpoint` if absent).
    2. If `dest_dir` already matches the target weight SHA-256, returns immediately.
    3. Searches `local_checkpoint_dir`, `dest_dir`, and `search_dirs` for the highest locally
       verified `epoch_K` (K <= target_epoch) matching its expected weight SHA-256.
    4. If no local checkpoint matches, downloads the latest available full snapshot S <= target_epoch.
    5. Downloads ONLY the winning LoRA deltas + `merge_manifest.json` for epochs K..target_epoch-1,
       deterministically replays `merge_loras`, and verifies `merged_checkpoint_sha256` at every step.
    """
    import shutil
    import tempfile
    from teutonic_m1.protocol.merge import checkpoint_sha256 as weight_sha256, merge_loras

    dest = Path(dest_dir).resolve()
    chain_index = fetch_chain_index(base_url, timeout=min(timeout, 30))

    if chain_index is None:
        ep = target_epoch
        if ep is None:
            latest = fetch_latest_manifest(base_url, timeout=min(timeout, 30))
            ep = int(latest["current_epoch"])
        manifest = download_checkpoint(
            base_url, ep, dest, max_workers=max_workers, verify_sha256=verify_sha256, timeout=timeout
        )
        return {
            "epoch": ep,
            "dest": str(dest),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "sync_mode": "full-checkpoint",
            "start_epoch": ep,
            "replayed_epochs": [],
        }

    ep = int(target_epoch if target_epoch is not None else chain_index["current_epoch"])
    target_sha = _expected_epoch_weight_sha(chain_index, ep)

    def _maybe_apply_provisional(sync_result: dict[str, Any]) -> dict[str, Any]:
        if not include_provisional:
            return sync_result
        latest = fetch_latest_manifest(base_url, timeout=min(timeout, 30))
        prov_ep = latest.get("provisional_epoch")
        prov_key = latest.get("provisional_lora_key")
        if prov_ep is None or not prov_key or int(prov_ep) != int(ep):
            sync_result["provisional_applied"] = False
            return sync_result
        prov_sha = latest.get("provisional_lora_sha256")
        prov_tmp = Path(tempfile.mkdtemp(prefix=f".prov_ep{ep:04d}_", dir=str(dest.parent)))
        try:
            prov_dir = prov_tmp / "provisional"
            prov_file = prov_dir / "adapter_model.safetensors"
            download_file_with_resume(
                f"{base_url.rstrip('/')}/{str(prov_key).lstrip('/')}",
                prov_file,
                expected_sha256=str(prov_sha) if (verify_sha256 and prov_sha) else None,
                timeout=timeout,
            )
            merged_out = prov_tmp / "merged_provisional"
            merged_prov = merge_loras(
                dest,
                [(str(prov_dir), 1.0)],
                merged_out,
                epoch=ep,
                device=merge_device,
                base_sha256_before=sync_result["checkpoint_sha256"],
            )
            shutil.rmtree(dest)
            shutil.move(str(merged_out), str(dest))
            sync_result = dict(sync_result)
            sync_result["provisional_applied"] = True
            sync_result["provisional_epoch"] = int(prov_ep)
            sync_result["provisional_lora_sha256"] = str(prov_sha or "")
            sync_result["base_checkpoint_sha256"] = sync_result["checkpoint_sha256"]
            sync_result["checkpoint_sha256"] = merged_prov.base_sha256_after
            return sync_result
        finally:
            shutil.rmtree(prov_tmp, ignore_errors=True)

    # Fast path: dest already contains verified target checkpoint
    if dest.is_dir() and list(dest.glob("*.safetensors")) and target_sha is not None:
        if weight_sha256(dest) == target_sha:
            return _maybe_apply_provisional(
                {
                    "epoch": ep,
                    "dest": str(dest),
                    "checkpoint_sha256": target_sha,
                    "sync_mode": "already-synced",
                    "start_epoch": ep,
                    "replayed_epochs": [],
                }
            )

    # Build candidate local directories from highest epoch k <= ep downwards
    cand_by_epoch: dict[int, list[Path]] = {}
    roots_to_scan: list[Path] = [dest.parent]
    if search_dirs:
        roots_to_scan.extend(Path(p).resolve() for p in search_dirs)
    for root in roots_to_scan:
        if not root.is_dir():
            continue
        for k in range(ep, -1, -1):
            p = root / f"epoch_{k:04d}"
            if p.is_dir() and list(p.glob("*.safetensors")):
                cand_by_epoch.setdefault(k, []).append(p)

    # Explicit local_checkpoint_dir (can be any epoch <= ep)
    explicit_dir = Path(local_checkpoint_dir).resolve() if local_checkpoint_dir is not None else None
    explicit_sha: Optional[str] = None
    if explicit_dir is not None and explicit_dir.is_dir() and list(explicit_dir.glob("*.safetensors")):
        explicit_sha = weight_sha256(explicit_dir)

    start_epoch: Optional[int] = None
    current_dir: Optional[Path] = None
    current_sha: Optional[str] = None

    for k in range(ep, -1, -1):
        exp_sha = _expected_epoch_weight_sha(chain_index, k)
        if exp_sha is None:
            continue
        if explicit_sha is not None and explicit_sha == exp_sha and explicit_dir is not None:
            start_epoch, current_dir, current_sha = k, explicit_dir, explicit_sha
            break
        for cand in cand_by_epoch.get(k, []):
            if weight_sha256(cand) == exp_sha:
                start_epoch, current_dir, current_sha = k, cand, exp_sha
                break
        if start_epoch is not None:
            break

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f".lorachain_sync_ep{ep:04d}_", dir=str(dest.parent)))
    try:
        used_snapshot_download = False
        if start_epoch is None or current_dir is None or current_sha is None:
            snaps = sorted({0, *(int(s) for s in chain_index.get("full_snapshots", [0]))})
            eligible = [s for s in snaps if s <= ep]
            snap_epoch = eligible[-1] if eligible else 0
            used_snapshot_download = True

            if snap_epoch == ep:
                manifest = download_checkpoint(
                    base_url,
                    snap_epoch,
                    dest,
                    max_workers=max_workers,
                    verify_sha256=verify_sha256,
                    timeout=timeout,
                )
                got_sha = weight_sha256(dest)
                if target_sha is not None and got_sha != target_sha:
                    raise ValueError(
                        f"Downloaded snapshot epoch {snap_epoch} weight SHA-256 mismatch: "
                        f"{got_sha} != {target_sha}"
                    )
                return {
                    "epoch": ep,
                    "dest": str(dest),
                    "checkpoint_sha256": got_sha,
                    "canonical_manifest_sha256": manifest["checkpoint_sha256"],
                    "sync_mode": "full-snapshot",
                    "start_epoch": snap_epoch,
                    "replayed_epochs": [],
                }

            snap_dir = tmp_root / f"snapshot_epoch_{snap_epoch:04d}"
            download_checkpoint(
                base_url,
                snap_epoch,
                snap_dir,
                max_workers=max_workers,
                verify_sha256=verify_sha256,
                timeout=timeout,
            )
            start_epoch = snap_epoch
            current_dir = snap_dir
            current_sha = weight_sha256(snap_dir)
            exp_snap_sha = _expected_epoch_weight_sha(chain_index, snap_epoch)
            if exp_snap_sha is not None and current_sha != exp_snap_sha:
                raise ValueError(
                    f"Downloaded snapshot epoch {snap_epoch} weight SHA-256 mismatch: "
                    f"{current_sha} != {exp_snap_sha}"
                )

        if start_epoch == ep:
            if current_dir != dest:
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(current_dir, dest)
            return _maybe_apply_provisional(
                {
                    "epoch": ep,
                    "dest": str(dest),
                    "checkpoint_sha256": current_sha,
                    "sync_mode": "already-synced",
                    "start_epoch": start_epoch,
                    "replayed_epochs": [],
                }
            )

        # Replay LoRA-chain for epochs start_epoch .. ep - 1
        replayed: list[int] = []
        base_clean = base_url.rstrip("/")
        for step_ep in range(start_epoch, ep):
            mm = fetch_merge_manifest(base_url, step_ep, timeout=min(timeout, 60))
            exp_parent = mm.get("parent_checkpoint_sha256") or mm.get("base_sha256_before")
            if exp_parent and current_sha != exp_parent:
                raise ValueError(
                    f"Epoch {step_ep} parent_checkpoint_sha256 mismatch: "
                    f"local={current_sha} != manifest={exp_parent}"
                )

            blended_entries = mm.get("blended_loras") or []
            weighted_adapters: list[tuple[str, float]] = []
            if blended_entries:
                for idx_b, b in enumerate(blended_entries):
                    role = str(b.get("role") or f"blended_{idx_b}")
                    obj_key = str(b["object_key"]).lstrip("/")
                    exp_b_sha = str(b["sha256"]) if verify_sha256 else None
                    adapter_dir = tmp_root / "loras" / f"epoch_{step_ep:04d}" / f"blended_{idx_b:02d}_{role}"
                    adapter_file = adapter_dir / "adapter_model.safetensors"
                    download_file_with_resume(
                        f"{base_clean}/{obj_key}",
                        adapter_file,
                        expected_sha256=exp_b_sha,
                        timeout=timeout,
                    )
                    weighted_adapters.append((str(adapter_dir), float(b.get("weight", 1.0))))
            else:
                deltas = sorted(mm.get("winning_deltas", []), key=lambda d: int(d["uid"]))
                for d in deltas:
                    uid = int(d["uid"])
                    obj_key = str(d["object_key"]).lstrip("/")
                    exp_delta_sha = str(d["sha256"]) if verify_sha256 else None
                    adapter_dir = tmp_root / "loras" / f"epoch_{step_ep:04d}" / f"uid_{uid:04d}"
                    adapter_file = adapter_dir / "adapter_model.safetensors"
                    download_file_with_resume(
                        f"{base_clean}/{obj_key}",
                        adapter_file,
                        expected_sha256=exp_delta_sha,
                        timeout=timeout,
                    )
                    weighted_adapters.append((str(adapter_dir), float(d["weight"])))

            is_final = (step_ep + 1) == ep
            step_out = (tmp_root / f"final_epoch_{ep:04d}") if (is_final and current_dir == dest) else (
                dest if is_final else (tmp_root / f"replay_epoch_{step_ep + 1:04d}")
            )
            merged = merge_loras(
                current_dir,
                weighted_adapters,
                step_out,
                epoch=step_ep,
                device=merge_device,
                base_sha256_before=current_sha,
            )
            exp_after = mm.get("merged_checkpoint_sha256") or mm.get("base_sha256_after")
            if verify_sha256 and exp_after and merged.base_sha256_after != exp_after:
                raise ValueError(
                    f"Epoch {step_ep} replay merged_checkpoint_sha256 mismatch: "
                    f"got={merged.base_sha256_after} != expected={exp_after}"
                )

            prev_dir = current_dir
            current_dir = step_out
            current_sha = merged.base_sha256_after
            replayed.append(step_ep)

            # Free intermediate replay checkpoint inside tmp_root immediately
            if prev_dir != dest and tmp_root in prev_dir.parents:
                shutil.rmtree(prev_dir, ignore_errors=True)

        if current_dir != dest:
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(current_dir), str(dest))

        return _maybe_apply_provisional(
            {
                "epoch": ep,
                "dest": str(dest),
                "checkpoint_sha256": current_sha,
                "sync_mode": "snapshot+lora-chain" if used_snapshot_download else "lora-chain",
                "start_epoch": start_epoch,
                "replayed_epochs": replayed,
            }
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def download_encrypted_lora(
    url: str,
    dest_path: Union[str, Path],
    *,
    expected_commitment: Optional[str] = None,
    timeout: int = 120,
) -> Path:
    """Download an encrypted LoRA submission from a public HTTP(S) URL and verify commitment hash."""
    return download_file_with_resume(
        url,
        dest_path,
        expected_sha256=expected_commitment,
        timeout=timeout,
    )


class R2SubmissionsStore:
    """Private Cloudflare R2 store for miner adapter submissions (no public access)."""

    def __init__(self, config: R2Config, *, s3_client: Any = None) -> None:
        self.config = config
        if s3_client is not None:
            self._s3 = s3_client
        else:
            import boto3
            from botocore.config import Config as BotoConfig

            if not (config.endpoint_url and config.access_key_id and config.secret_access_key):
                raise ValueError(
                    "R2SubmissionsStore requires endpoint_url, access_key_id, and secret_access_key"
                )
            self._s3 = boto3.client(
                "s3",
                endpoint_url=config.endpoint_url,
                aws_access_key_id=config.access_key_id,
                aws_secret_access_key=config.secret_access_key,
                region_name=config.region_name,
                config=BotoConfig(
                    signature_version="s3v4",
                    # botocore clients are thread-safe once created; size the urllib3 pool for
                    # concurrent close_and_publish downloads (default download_workers=16).
                    max_pool_connections=32,
                    retries={"max_attempts": 5, "mode": "standard"},
                ),
            )

    @staticmethod
    def _validate_submission_key(object_key: str) -> str:
        clean = object_key.lstrip("/")
        if not clean.startswith("submissions/") or ".." in clean.split("/"):
            raise ValueError(f"Invalid submission object key: {object_key!r}")
        return clean

    def generate_presigned_put(
        self,
        *,
        epoch: int,
        uid: int,
        hotkey: str,
        expires_in: int = 3600,
        max_bytes: int = DEFAULT_MAX_SUBMISSION_BYTES,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        """Generate a time-bounded S3/R2 pre-signed PUT URL payload for a single miner submission."""
        from teutonic_m1.crypto.presigned import build_presigned_payload

        if expires_in < 60:
            raise ValueError(f"expires_in must be >= 60 seconds, got {expires_in}")
        object_key = submission_object_key(epoch, uid, hotkey)
        expires_dt = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(seconds=int(expires_in))
        put_url = self._s3.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.config.bucket,
                "Key": object_key,
                "ContentType": content_type,
            },
            ExpiresIn=int(expires_in),
        )
        return build_presigned_payload(
            put_url=put_url,
            object_key=object_key,
            epoch=epoch,
            uid=uid,
            hotkey=hotkey,
            expires_at=expires_dt,
            max_bytes=max_bytes,
            content_type=content_type,
            bucket=self.config.bucket,
        )

    def head_submission(self, object_key: str) -> Optional[dict[str, Any]]:
        clean = self._validate_submission_key(object_key)
        try:
            return self._s3.head_object(Bucket=self.config.bucket, Key=clean)
        except Exception as exc:
            resp = getattr(exc, "response", None)
            if isinstance(resp, dict):
                code = str(resp.get("Error", {}).get("Code", ""))
                if code in {"404", "NoSuchKey", "NotFound"}:
                    return None
            raise

    def download_submission(
        self,
        object_key: str,
        dest_path: Union[str, Path],
        *,
        expected_sha256: Optional[str] = None,
        max_bytes: Optional[int] = DEFAULT_MAX_SUBMISSION_BYTES,
        chunk_size: int = 8 * 1024 * 1024,
    ) -> Path:
        """Download a miner's unencrypted adapter from private R2 using validator S3 credentials."""
        clean = self._validate_submission_key(object_key)
        dest = Path(dest_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")

        resp = self._s3.get_object(Bucket=self.config.bucket, Key=clean)
        content_length = resp.get("ContentLength")
        if max_bytes is not None and content_length is not None and int(content_length) > max_bytes:
            raise ValueError(
                f"Submission {clean} size {content_length} exceeds max_bytes={max_bytes}"
            )

        body = resp["Body"]
        h = hashlib.sha256()
        total = 0
        try:
            with open(part, "wb") as f:
                while True:
                    chunk = body.read(chunk_size)
                    if not chunk:
                        break
                    total += len(chunk)
                    if max_bytes is not None and total > max_bytes:
                        raise ValueError(
                            f"Submission {clean} exceeded max_bytes={max_bytes} during download"
                        )
                    h.update(chunk)
                    f.write(chunk)
        except Exception:
            if part.exists():
                part.unlink()
            raise
        finally:
            if hasattr(body, "close"):
                body.close()

        actual_sha = h.hexdigest()
        if expected_sha256 is not None:
            exp = expected_sha256.strip().lower()
            if not actual_sha.startswith(exp):
                part.unlink(missing_ok=True)
                raise ValueError(
                    f"Submission SHA-256 mismatch for {clean}: expected prefix {exp}, got {actual_sha}"
                )

        part.replace(dest)
        return dest

    def delete_submission(self, object_key: str) -> None:
        clean = self._validate_submission_key(object_key)
        self._s3.delete_object(Bucket=self.config.bucket, Key=clean)


def publish_epoch_presigned_urls(
    public_store: R2ArtifactStore,
    submissions_store: R2SubmissionsStore,
    *,
    epoch: int,
    hotkeys_by_uid: dict[int, str],
    expires_in: int = 3600,
    cutoff_utc: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_SUBMISSION_BYTES,
    content_type: str = "application/octet-stream",
    max_workers: int = 32,
    state_db: Any = None,
) -> dict[str, Any]:
    """Generate, Ed25519-seal, and publish per-miner pre-signed PUT URLs and epoch manifest.

    If `state_db` (a ValidatorStateStore) is given, every issued/refreshed and skipped UID
    authorization of this publish pass is appended to upload_authorizations.
    """
    from teutonic_m1.crypto.presigned import PresignedCryptoError, encrypt_presigned_url

    generated_at = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)
    expires_at_str = (
        (generated_at + _dt.timedelta(seconds=int(expires_in)))
        .isoformat()
        .replace("+00:00", "Z")
    )
    generated_at_str = generated_at.isoformat().replace("+00:00", "Z")

    available: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    def _publish_one(item: tuple[int, str]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        uid, hotkey = int(item[0]), str(item[1]).strip()
        try:
            payload = submissions_store.generate_presigned_put(
                epoch=epoch,
                uid=uid,
                hotkey=hotkey,
                expires_in=expires_in,
                max_bytes=max_bytes,
                content_type=content_type,
            )
            ciphertext_b64 = encrypt_presigned_url(hotkey, payload, as_base64=True)
        except (PresignedCryptoError, ValueError) as exc:
            return None, {"uid": uid, "hotkey": hotkey, "reason": str(exc)}

        mailbox_key = presigned_hotkey_key(epoch, hotkey)
        envelope = {
            "schema_version": 1,
            "encryption": "ed25519-sealedbox-v1",
            "epoch": int(epoch),
            "uid": uid,
            "hotkey": hotkey,
            "object_key": payload["object_key"],
            "expires_at": payload["expires_at"],
            "max_bytes": int(max_bytes),
            "ciphertext_b64": ciphertext_b64,
        }
        mailbox_url = public_store.upload_json(
            mailbox_key,
            envelope,
            cache_control="no-cache, must-revalidate",
        )
        return (
            {
                "uid": uid,
                "hotkey": hotkey,
                "object_key": payload["object_key"],
                "mailbox_key": mailbox_key,
                "mailbox_url": mailbox_url,
                "expires_at": payload["expires_at"],
            },
            None,
        )

    items = sorted(hotkeys_by_uid.items(), key=lambda kv: int(kv[0]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        for ok_entry, skip_entry in ex.map(_publish_one, items):
            if ok_entry is not None:
                available.append(ok_entry)
            if skip_entry is not None:
                skipped.append(skip_entry)

    available.sort(key=lambda e: (e["uid"], e["hotkey"]))
    skipped.sort(key=lambda e: (e["uid"], e["hotkey"]))

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "encryption": "ed25519-sealedbox-v1",
        "epoch": int(epoch),
        "presigned_prefix": presigned_prefix(epoch),
        "submissions_bucket": submissions_store.config.bucket,
        "generated_at_utc": generated_at_str,
        "expires_at_utc": expires_at_str,
        "cutoff_utc": cutoff_utc,
        "max_bytes": int(max_bytes),
        "available_count": len(available),
        "skipped_count": len(skipped),
        "available_hotkeys": available,
        "skipped_hotkeys": skipped,
    }
    manifest_key = presigned_manifest_key(epoch)
    manifest_url = public_store.upload_json(
        manifest_key,
        manifest,
        cache_control="no-cache, must-revalidate",
    )
    manifest["manifest_url"] = manifest_url
    if state_db is not None:
        state_db.ensure_epoch(int(epoch))
        state_db.record_presigned_manifest(int(epoch), manifest, manifest_key=manifest_key)
    return manifest


def fetch_presigned_manifest(
    base_url: str = DEFAULT_R2_PUBLIC_URL,
    epoch: int = 0,
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch presigned/epoch_{epoch:04d}/manifest.json from the public R2 bucket."""
    url = f"{base_url.rstrip('/')}/{presigned_manifest_key(epoch)}"
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_presigned_envelope(
    base_url: str = DEFAULT_R2_PUBLIC_URL,
    epoch: int = 0,
    hotkey: str = "",
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch presigned/epoch_{epoch:04d}/{hotkey}.json from the public R2 bucket."""
    url = f"{base_url.rstrip('/')}/{presigned_hotkey_key(epoch, hotkey)}"
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def upload_adapter_via_presigned_url(
    put_url: str,
    adapter_path: Union[str, Path],
    *,
    content_type: str = "application/octet-stream",
    max_bytes: Optional[int] = DEFAULT_MAX_SUBMISSION_BYTES,
    timeout: int = 600,
) -> str:
    """Upload an unencrypted adapter .safetensors via HTTP PUT to a pre-signed R2 URL.

    Returns the lowercase hex SHA-256 of the uploaded file.
    """
    src = Path(adapter_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Adapter file not found: {src}")
    size = src.stat().st_size
    if size <= 0:
        raise ValueError(f"Adapter file is empty: {src}")
    if max_bytes is not None and size > max_bytes:
        raise ValueError(f"Adapter file ({size} bytes) exceeds max_bytes={max_bytes}")

    digest = sha256_file(src)
    with open(src, "rb") as f:
        resp = requests.put(
            put_url,
            data=f,
            headers={
                "Content-Type": content_type,
                "Content-Length": str(size),
                "User-Agent": USER_AGENT,
            },
            timeout=timeout,
        )
    if not (200 <= resp.status_code < 300):
        raise RuntimeError(
            f"Pre-signed R2 PUT failed with HTTP {resp.status_code}: {resp.text[:300]}"
        )
    return digest


def release_embargoed_submissions(
    *,
    current_epoch: int,
    embargo_epochs: int,
    public_store: Any,
    submissions_store: Any = None,
    state_db: Any = None,
    work_dir: Optional[Union[str, Path]] = None,
    candidate_epochs: Optional[list[int]] = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Automatically release individual miner submissions whose privacy embargo has expired."""
    import shutil
    import tempfile

    cur_ep = int(current_epoch)
    emb = max(0, int(embargo_epochs))
    cutoff = cur_ep - emb

    epochs_to_check: set[int] = set()
    if candidate_epochs is not None:
        for e in candidate_epochs:
            if int(e) <= cutoff and int(e) >= 0:
                epochs_to_check.add(int(e))
    elif state_db is not None:
        try:
            from teutonic_m1.storage.publication import db_epoch_list

            for e in db_epoch_list(state_db):
                if int(e) <= cutoff and int(e) >= 0:
                    epochs_to_check.add(int(e))
        except Exception:  # noqa: BLE001
            pass
    if cutoff >= 0:
        epochs_to_check.add(cutoff)

    released: list[int] = []
    skipped: list[int] = []
    errors: dict[int, str] = {}

    for ep in sorted(epochs_to_check):
        try:
            manifest = public_store.get_json(published_submissions_manifest_key(ep))
            if not isinstance(manifest, dict):
                skipped.append(ep)
                continue
            if manifest.get("submissions_public") is not False:
                skipped.append(ep)
                continue
            pub_after = manifest.get("submissions_public_after_epoch")
            if pub_after is not None and int(pub_after) > cur_ep:
                skipped.append(ep)
                continue

            db_subs: dict[int, dict[str, Any]] = {}
            if state_db is not None:
                try:
                    for row in state_db.list_submissions(ep):
                        db_subs[int(row["uid"])] = dict(row)
                except Exception:  # noqa: BLE001
                    pass

            manifest_rows = list(manifest.get("submissions") or [])
            tmp_dir = Path(tempfile.mkdtemp(prefix=f".release_embargo_ep{ep:04d}_"))
            try:
                release_payload: list[dict[str, Any]] = []
                for row in manifest_rows:
                    uid = int(row["uid"])
                    hotkey = str(row.get("hotkey") or "")
                    exp_sha = str(row.get("sha256") or "")
                    db_row = db_subs.get(uid) or {}
                    if not hotkey and db_row.get("hotkey"):
                        hotkey = str(db_row["hotkey"])

                    resolved_path: Optional[Path] = None
                    cand_paths: list[Path] = []
                    if db_row.get("local_path"):
                        lp = Path(str(db_row["local_path"]))
                        cand_paths.append(lp if lp.is_file() else (lp / "adapter_model.safetensors"))
                    if work_dir is not None:
                        wroot = Path(work_dir)
                        cand_paths.append(wroot / "submissions" / f"epoch_{ep:04d}" / f"uid_{uid:04d}" / "adapter_model.safetensors")
                        cand_paths.append(wroot / "submissions" / f"epoch_{ep:04d}" / f"uid_{uid:04d}.safetensors")
                    for cp in cand_paths:
                        if cp.is_file():
                            if not exp_sha or sha256_file(cp) == exp_sha:
                                resolved_path = cp
                                break

                    if resolved_path is None and submissions_store is not None:
                        priv_key = db_row.get("object_key") or (
                            submission_object_key(ep, uid, hotkey) if hotkey else None
                        )
                        if priv_key:
                            dl_path = tmp_dir / f"uid_{uid:04d}.safetensors"
                            submissions_store.download_submission(
                                str(priv_key),
                                dl_path,
                                expected_sha256=exp_sha or None,
                            )
                            resolved_path = dl_path

                    if resolved_path is None:
                        raise FileNotFoundError(
                            f"Could not locate private submission for epoch={ep} uid={uid}"
                        )

                    release_payload.append(
                        {
                            "uid": uid,
                            "hotkey": hotkey,
                            "local_path": str(resolved_path),
                            "sha256": exp_sha or sha256_file(resolved_path),
                            "commit_block": row.get("commit_block"),
                            "size_bytes": int(resolved_path.stat().st_size),
                        }
                    )

                public_store.publish_epoch_submissions(
                    epoch=ep,
                    submissions=release_payload,
                    close_block=manifest.get("close_block"),
                    base_checkpoint_sha256=manifest.get("base_checkpoint_sha256"),
                    max_workers=max_workers,
                    embargo_epochs=0,
                    released_at_epoch=cur_ep,
                    original_embargo_epochs=manifest.get("submissions_embargo_epochs"),
                    original_public_after_epoch=manifest.get("submissions_public_after_epoch"),
                )

                eval_res_key = f"{published_prefix(ep)}/eval_results.json"
                eval_res = public_store.get_json(eval_res_key)
                if isinstance(eval_res, dict):
                    eval_res["submissions_public"] = True
                    eval_res["submissions_released_at_epoch"] = cur_ep
                    eval_res["submissions_released_at_utc"] = _dt.datetime.now(_dt.timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                    for m in eval_res.get("miners") or []:
                        if isinstance(m, dict) and "uid" in m:
                            m_uid = int(m["uid"])
                            m["lora_url"] = public_store.public_url(published_submission_key(ep, m_uid))
                    public_store.upload_json(
                        eval_res_key,
                        eval_res,
                        cache_control="no-cache, must-revalidate",
                    )

                released.append(ep)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            errors[ep] = str(exc)

    return {
        "released_epochs": released,
        "skipped_epochs": skipped,
        "errors": errors,
    }
