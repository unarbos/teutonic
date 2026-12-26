"""Authenticated S3/R2 reads for the teutonic-text corpus (bypasses public r2.dev rate limits).

Enabled automatically when read credentials are available, from (in order):
  1. the env file TEUTONIC_TEXT_R2_ENV (default /root/.secrets/r2-teutonic-text.env)
  2. TEXT_R2_* environment variables
  3. R2_* environment variables, only if R2_BUCKET is the corpus bucket ("dataset")
Keys: *_ACCOUNT_ID, *_ENDPOINT, *_ACCESS_KEY_ID, *_SECRET_ACCESS_KEY, *_BUCKET.
Returns None when disabled or when the URL is not a corpus object, so callers fall back to public HTTP.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

DEFAULT_ENV_FILE = "/root/.secrets/r2-teutonic-text.env"
DEFAULT_BUCKET = "dataset"
CORPUS_PREFIX = "teutonic-text/"

_lock = threading.Lock()
_loaded = False
_client: Any = None
_bucket = DEFAULT_BUCKET


class S3Response:
    """Minimal requests.Response stand-in for the dataset fetch paths."""

    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = int(status_code)
        self.content = content
        self.headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"S3 GET failed with HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 1024 * 1024):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i : i + chunk_size]

    def close(self) -> None:
        pass


def _read_env_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return vals


def _pick(vals: dict[str, str], prefix: str, name: str) -> str:
    key = prefix + name
    return (vals.get(key) or os.environ.get(key) or "").strip()


def _config() -> Optional[dict[str, str]]:
    path = Path(os.environ.get("TEUTONIC_TEXT_R2_ENV", DEFAULT_ENV_FILE))
    candidates: list[tuple[dict[str, str], str]] = []
    if path.is_file():
        candidates.append((_read_env_file(path), "R2_"))
    candidates.append(({}, "TEXT_R2_"))
    candidates.append(({}, "R2_"))
    for vals, prefix in candidates:
        ak = _pick(vals, prefix, "ACCESS_KEY_ID")
        sk = _pick(vals, prefix, "SECRET_ACCESS_KEY")
        endpoint = _pick(vals, prefix, "ENDPOINT") or _pick(vals, prefix, "ENDPOINT_URL")
        acct = _pick(vals, prefix, "ACCOUNT_ID")
        bucket = _pick(vals, prefix, "BUCKET")
        if not endpoint and acct:
            endpoint = f"https://{acct}.r2.cloudflarestorage.com"
        if not (ak and sk and endpoint):
            continue
        if prefix == "R2_" and not vals and bucket != DEFAULT_BUCKET:
            continue  # bare R2_* env vars must name the corpus bucket
        return {"ak": ak, "sk": sk, "endpoint": endpoint, "bucket": bucket or DEFAULT_BUCKET}
    return None


def _get_client() -> Any:
    global _loaded, _client, _bucket
    if not _loaded:
        with _lock:
            if not _loaded:
                cfg = _config()
                if cfg is not None:
                    try:
                        import boto3
                        from botocore.config import Config

                        _client = boto3.client(
                            "s3",
                            endpoint_url=cfg["endpoint"],
                            aws_access_key_id=cfg["ak"],
                            aws_secret_access_key=cfg["sk"],
                            region_name="auto",
                            config=Config(
                                signature_version="s3v4",
                                retries={"max_attempts": 5, "mode": "standard"},
                                max_pool_connections=64,
                                connect_timeout=10,
                                read_timeout=120,
                            ),
                        )
                        _bucket = cfg["bucket"]
                        print(
                            f"[text_r2_auth] authenticated S3 reads enabled for {_bucket}/{CORPUS_PREFIX}",
                            file=sys.stderr,
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[text_r2_auth] disabled: {type(exc).__name__}: {exc}", file=sys.stderr)
                        _client = None
                _loaded = True
    return _client


def key_for_url(url: str) -> Optional[str]:
    try:
        path = unquote(urlparse(url).path).lstrip("/")
    except Exception:  # noqa: BLE001
        return None
    return path if path.startswith(CORPUS_PREFIX) else None


def enabled() -> bool:
    return _get_client() is not None


def try_get(url: str, headers: Optional[dict[str, str]] = None) -> Optional[S3Response]:
    """Authenticated GET (optionally ranged). None => caller should use public HTTP."""
    key = key_for_url(url)
    if key is None:
        return None
    client = _get_client()
    if client is None:
        return None
    kwargs: dict[str, Any] = {"Bucket": _bucket, "Key": key}
    rng = (headers or {}).get("Range") or (headers or {}).get("range")
    if rng:
        kwargs["Range"] = rng
    try:
        obj = client.get_object(**kwargs)
        body = obj["Body"].read()
        status = int(obj.get("ResponseMetadata", {}).get("HTTPStatusCode", 206 if rng else 200))
        return S3Response(status, body)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[text_r2_auth] S3 GET failed for {key}: {type(exc).__name__}: {exc}; falling back to public HTTP",
            file=sys.stderr,
            flush=True,
        )
        return None


def try_get_bytes(url: str) -> Optional[bytes]:
    resp = try_get(url)
    if resp is None or resp.status_code != 200:
        return None
    return resp.content
