from __future__ import annotations

import base64
import hashlib
import uuid
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from botocore.exceptions import ClientError

from teutonic.evaluation.sample_receipts import verify_receipt

DASHBOARD_KEY = "dashboard.json"
DATASET_MANIFEST_KEY = "datasets/manifest.json"


@dataclass(frozen=True, slots=True)
class PublicationResult:
    state: str
    sha256: str
    size_bytes: int


class DashboardObjectStore:
    def __init__(
        self,
        client,
        *,
        bucket: str,
        maximum_bytes: int = 10 * 1024 * 1024,
        cache_control: str = "public, max-age=15, must-revalidate",
        prefix: str = "",
    ) -> None:
        if not bucket:
            raise ValueError("dashboard bucket is required")
        if maximum_bytes < 1024:
            raise ValueError("dashboard maximum object size is too small")
        if prefix and not re.fullmatch(r"competitions/(main2|main3|main4|mini[1-4]|math|code|text|mix(?:0[1-9]|[1-9][0-9]))/", prefix):
            raise ValueError("invalid competition publication prefix")
        self.prefix = prefix
        self.client = client
        self.bucket = bucket
        self.maximum_bytes = maximum_bytes
        self.cache_control = cache_control

    def previous_payload(self) -> dict[str, Any] | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.prefix + DASHBOARD_KEY)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise
        body = response["Body"].read(self.maximum_bytes + 1)
        if len(body) > self.maximum_bytes:
            return None
        try:
            payload = json.loads(body.decode("utf-8", errors="strict"))
        except (UnicodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) and payload.get("schema_version") == 1 else None

    def publish(self, body: bytes, *, source_watermark: int) -> PublicationResult:
        if len(body) > self.maximum_bytes:
            raise ValueError(
                f"complete dashboard object is {len(body)} bytes; limit is {self.maximum_bytes}"
            )
        digest = hashlib.sha256(body).hexdigest()
        existing = self._head()
        if existing is not None:
            metadata = existing.get("Metadata", {})
            try:
                previous_watermark = int(metadata.get("source-watermark", "-1"))
            except ValueError:
                previous_watermark = -1
            if previous_watermark > source_watermark:
                return PublicationResult("stale_skipped", digest, len(body))
            if (
                previous_watermark == source_watermark
                and metadata.get("content-sha256") == digest
            ):
                return PublicationResult("unchanged", digest, len(body))
        self.client.put_object(
            Bucket=self.bucket,
            Key=self.prefix + DASHBOARD_KEY,
            Body=body,
            ContentType="application/json; charset=utf-8",
            CacheControl=self.cache_control,
            Metadata={
                "schema-version": "1",
                "source-watermark": str(source_watermark),
                "content-sha256": digest,
            },
        )
        confirmed = self._head()
        if confirmed is None or int(confirmed.get("ContentLength", -1)) != len(body):
            raise RuntimeError("dashboard object verification failed")
        metadata = confirmed.get("Metadata", {})
        if metadata.get("content-sha256") != digest:
            raise RuntimeError("dashboard content hash metadata verification failed")
        return PublicationResult("published", digest, len(body))

    def publish_sample_receipt(self, receipt, read_payload):
        evaluation_id = str(uuid.UUID(receipt["evaluation_id"]))
        sha = receipt["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("invalid receipt digest")
        key = f"evaluations/{evaluation_id}/samples/{sha}.jsonl.gz"
        current = self._head(key)
        if current is None:
            raw = base64.b64decode(read_payload(evaluation_id), validate=True)
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("sample receipt digest mismatch")
            verify_receipt(raw, receipt)
            try:
                self.client.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=raw,
                                       ContentType="application/gzip", IfNoneMatch="*",
                                       CacheControl="public, max-age=31536000, immutable",
                                       Metadata={"content-sha256": sha})
            except ClientError as exc:
                if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                    raise
            current = self._head(key)
        if not current or current.get("Metadata", {}).get("content-sha256") != sha:
            raise ValueError("stored sample receipt digest mismatch")
        return "/" + self.prefix + key

    def publish_dataset_manifest(
        self, body: bytes, *, config_version: str
    ) -> PublicationResult:
        if len(body) > self.maximum_bytes:
            raise ValueError(
                f"global dataset manifest is {len(body)} bytes; limit is {self.maximum_bytes}"
            )
        digest = hashlib.sha256(body).hexdigest()
        existing = self._head(DATASET_MANIFEST_KEY)
        if existing is not None and existing.get("Metadata", {}).get(
            "content-sha256"
        ) == digest:
            return PublicationResult("unchanged", digest, len(body))
        self.client.put_object(
            Bucket=self.bucket,
            Key=self.prefix + DATASET_MANIFEST_KEY,
            Body=body,
            ContentType="application/json; charset=utf-8",
            CacheControl=self.cache_control,
            Metadata={
                "schema-version": "1",
                "config-version": config_version,
                "content-sha256": digest,
            },
        )
        confirmed = self._head(DATASET_MANIFEST_KEY)
        if confirmed is None or int(confirmed.get("ContentLength", -1)) != len(body):
            raise RuntimeError("global dataset manifest verification failed")
        if confirmed.get("Metadata", {}).get("content-sha256") != digest:
            raise RuntimeError("global dataset manifest hash metadata verification failed")
        return PublicationResult("published", digest, len(body))

    def _head(self, key: str = DASHBOARD_KEY) -> Mapping[str, Any] | None:
        try:
            return self.client.head_object(Bucket=self.bucket, Key=self.prefix + key)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise
