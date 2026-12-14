from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from teutonic.evaluation.categories import DEFAULT_RULES_PATH, load_rules, plan_source_shards
from teutonic.evaluation.long_documents import validate_long_documents

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_COMPRESSED_SHARDS = "_shards_zlib_base64"


class EvaluationConfigurationError(RuntimeError):
    pass


def canonical_manifest_bytes(manifest: object) -> bytes:
    return json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def manifest_for_storage(manifest):
    """Keep flat mix inventories below PostgreSQL's 256 MiB JSONB container limit.

    This is only a database encoding. The original public manifest and its
    canonical checksum are reconstructed and verified when loading a snapshot.
    Dashboard views omit the compressed field and use the inventory summaries.
    """
    if manifest.get("format") != "teutonic-category-mix-v1":
        return manifest
    return {
        **{k: v for k, v in manifest.items() if k != "shards"},
        _COMPRESSED_SHARDS: base64.b64encode(
            zlib.compress(canonical_manifest_bytes(manifest["shards"]), level=1)
        ).decode("ascii"),
    }


def manifest_from_storage(manifest):
    if _COMPRESSED_SHARDS not in manifest:
        return manifest
    if manifest.get("format") != "teutonic-category-mix-v1" or "shards" in manifest:
        raise ValueError("invalid compressed manifest storage")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(manifest[_COMPRESSED_SHARDS], validate=True), 1024**3)
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("compressed manifest is invalid or exceeds 1 GiB")
    return {**{k: v for k, v in manifest.items() if k != _COMPRESSED_SHARDS},
            "shards": json.loads(raw)}


def validate_dataset_manifest(manifest: object) -> Mapping[str, Any]:
    from .mini_channels import DOCUMENT_FORMATS, validate_document_mix
    if isinstance(manifest, Mapping) and manifest.get("format") in DOCUMENT_FORMATS:
        return validate_document_mix(dict(manifest))
    if isinstance(manifest, Mapping):
        shards = manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise EvaluationConfigurationError("dataset manifest must contain non-empty shards")
        value = dict(manifest)
    else:
        raise EvaluationConfigurationError("dataset manifest must be an object")

    for index, shard in enumerate(shards):
        if isinstance(shard, Mapping):
            reference = next(
                (
                    str(shard[key]).strip()
                    for key in ("url", "href", "uri", "key", "path", "name")
                    if shard.get(key)
                ),
                "",
            )
            digest = shard.get("sha256")
            if not isinstance(digest, str) or not _DIGEST.fullmatch(digest.lower()):
                raise EvaluationConfigurationError(
                    f"dataset manifest shard {index} has an invalid SHA-256"
                )
            for field in ("n_tokens", "size_bytes"):
                number = shard.get(field)
                if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
                    raise EvaluationConfigurationError(
                        f"dataset manifest shard {index} has invalid {field}"
                    )
        else:
            raise EvaluationConfigurationError(f"dataset manifest shard {index} must be an object")
        if not reference.endswith(".npy"):
            raise EvaluationConfigurationError(
                f"dataset manifest shard {index} does not reference an .npy file"
            )
    weights = value.get("category_weights")
    if value.get("format") in {"teutonic-split-v1", "teutonic-category-mix-v1"} and weights is None:
        raise EvaluationConfigurationError("split manifest requires category weights")
    if weights is not None:
        if (
            not isinstance(weights, dict)
            or not weights
            or any(not isinstance(k, str) or not _NAME.fullmatch(k) for k in weights)
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v <= 0
                for v in weights.values()
            )
            or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9, rel_tol=0)
        ):
            raise EvaluationConfigurationError("category weights must be positive and sum to one")
        if {s.get("category") for s in shards} != set(weights):
            raise EvaluationConfigurationError("shards must cover exactly the declared categories")
        references = [s.get("url") or s.get("key") for s in shards]
        if len(set(references)) != len(references):
            raise EvaluationConfigurationError("split manifest contains duplicate shards")
    if value.get("format") == "teutonic-category-mix-v1":
        sources = value.get("category_sources")
        if not isinstance(sources, dict) or set(sources) != set(weights):
            raise EvaluationConfigurationError("category mix requires original dataset identities")
        if any(not isinstance(v, str) or not _NAME.fullmatch(v) for v in sources.values()):
            raise EvaluationConfigurationError("invalid category dataset identity")
        if any(s.get("dataset") != sources[s["category"]] for s in shards):
            raise EvaluationConfigurationError("shard dataset differs from category identity")
        pins = value.get("source_manifests", [])
        if not isinstance(pins, list) or any(
            not isinstance(p, dict)
            or set(p) != {"name", "url", "sha256"}
            or not isinstance(p["name"], str)
            or not isinstance(p["url"], str)
            or urlparse(p["url"]).scheme != "https"
            or not urlparse(p["url"]).netloc
            or not isinstance(p["sha256"], str)
            or not _DIGEST.fullmatch(p["sha256"])
            for p in pins
        ):
            raise EvaluationConfigurationError("invalid category mix source pins")
        if {p.get("name") for p in pins} != set(sources.values()) or len(pins) != len(set(sources.values())):
            raise EvaluationConfigurationError("category mix requires unique original source pins")
    return value


@dataclass(frozen=True, slots=True)
class DatasetManifestSnapshot:
    name: str
    manifest_url: str
    manifest_sha256: str
    proportion: float
    manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "manifest", manifest_from_storage(self.manifest))
        if not _NAME.fullmatch(self.name):
            raise ValueError("dataset manifest name is invalid")
        parsed = urlparse(self.manifest_url)
        from .mini_channels import DOCUMENT_FORMATS
        from .packed_text import validate_pin
        if self.manifest.get("format") in DOCUMENT_FORMATS:
            validate_pin({"bucket": parsed.netloc, "key": parsed.path.lstrip("/"), "sha256": self.manifest_sha256})
            if parsed.scheme != "s3":
                raise ValueError("packed-text manifest must use an authenticated S3 pin")
        elif parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("dataset manifest URL must be public HTTPS")
        if not _DIGEST.fullmatch(self.manifest_sha256):
            raise ValueError("dataset manifest SHA-256 is invalid")
        if not math.isfinite(self.proportion) or not 0 < self.proportion <= 1:
            raise ValueError("dataset sample proportion must be in (0, 1]")
        validated = validate_dataset_manifest(self.manifest)
        observed = hashlib.sha256(canonical_manifest_bytes(validated)).hexdigest()
        if observed != self.manifest_sha256:
            raise ValueError("dataset manifest content does not match its SHA-256")

    def request_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "manifest_url": self.manifest_url,
            "manifest_sha256": self.manifest_sha256,
            "proportion": self.proportion,
            "manifest": self.manifest,
        }


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    config_version: str
    dataset_label: str
    n: int
    delta_threshold: float
    manifests: tuple[DatasetManifestSnapshot, ...]
    shards_per_dataset: int
    long_documents: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not _DIGEST.fullmatch(self.config_version):
            raise ValueError("evaluation config version must be a SHA-256 digest")
        if not self.dataset_label:
            raise ValueError("dataset label is required")
        if type(self.n) is not int or self.n < 0:
            raise ValueError("evaluation window count must be a non-negative integer")
        if self.n == 0 and self.long_documents is None:
            raise ValueError("zero windows requires document evaluation")
        if not math.isfinite(self.delta_threshold) or self.delta_threshold < 0:
            raise ValueError("evaluation delta threshold must be finite")
        if not self.manifests:
            raise ValueError("evaluation configuration needs dataset manifests")
        if self.shards_per_dataset < 1:
            raise ValueError("evaluation shards_per_dataset must be positive")
        from .mini_channels import DOCUMENT_FORMATS, validate_document_mix
        if self.long_documents and self.long_documents.get("format") in DOCUMENT_FORMATS:
            validate_document_mix(dict(self.long_documents))
            if self.n != 0 or len(self.manifests) != 1 or self.manifests[0].manifest != self.long_documents:
                raise ValueError("packed-text settings must contain one matching document-only mix")
        else:
            validate_long_documents(self.long_documents)
        total = sum(item.proportion for item in self.manifests)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("dataset sample proportions must sum to 1")


def _source_targets(total: int, proportions: Sequence[float]) -> list[int]:
    raw = [total * value for value in proportions]
    targets = [int(value) for value in raw]
    remainder = total - sum(targets)
    order = sorted(range(len(raw)), key=lambda index: (-(raw[index] - targets[index]), index))
    for index in order[:remainder]:
        targets[index] += 1
    return targets


def _dataset_seed(*, block_hash: str, hotkey: str) -> int:
    material = f"block_hash={block_hash}|hotkey={hotkey}"
    digest = hashlib.blake2b(material.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _shard_url(manifest_url: str, reference: str) -> str:
    parsed = urlparse(reference)
    if parsed.scheme:
        if parsed.scheme != "https" or not parsed.netloc:
            raise EvaluationConfigurationError("dataset shard URL must be public HTTPS")
        return reference
    manifest = urlparse(manifest_url)
    key = reference.lstrip("/")
    parent = manifest.path.rsplit("/", 1)[0].strip("/")
    if parent and key.startswith(f"{parent}/"):
        return f"{manifest.scheme}://{manifest.netloc}/{key}"
    return urljoin(manifest_url, key)


def pretokenized_dataset_request(
    settings: EvaluationSettings,
    *,
    block_hash: str,
    hotkey: str,
    seq_len: int,
    category_rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if seq_len < 2:
        raise ValueError("evaluation sequence length must be at least 2")
    if category_rules is None:
        category_rules = load_rules(DEFAULT_RULES_PATH)
    targets = _source_targets(settings.n, [item.proportion for item in settings.manifests])
    seed = _dataset_seed(block_hash=block_hash, hotkey=hotkey)
    sources: list[dict[str, Any]] = []
    for target, snapshot in zip(targets, settings.manifests, strict=True):
        shards = list(snapshot.manifest["shards"])

        def reference_of(shard: Mapping[str, Any]) -> str:
            return next(
                str(shard[key]).strip()
                for key in ("url", "href", "uri", "key", "path", "name")
                if shard.get(key)
            )

        # Split the source target across its categories first, then across
        # several shards inside each category. Categories carry real content
        # differences, so a source evaluated on whichever categories its shuffle
        # surfaced moves between runs for reasons unrelated to model quality.
        planned = plan_source_shards(
            shards,
            target=target,
            shard_budget=settings.shards_per_dataset,
            seed=seed,
            source_name=snapshot.name,
            rule=(category_rules or {}).get(snapshot.name),
            reference_of=lambda shard: str(shard.get("source_file") or reference_of(shard)),
            capacity_of=lambda shard: int(shard["n_tokens"]) // seq_len,
            category_weights=snapshot.manifest.get("category_weights"),
            category_of_shard=(lambda shard: shard["category"])
            if "category_weights" in snapshot.manifest
            else None,
        )
        planned_sequences = sum(count for _shard, count in planned)
        if planned_sequences < target:
            raise EvaluationConfigurationError(
                f"dataset {snapshot.name!r} cannot provide {target} sequences of length {seq_len}"
            )
        selected = [
            {
                "url": _shard_url(snapshot.manifest_url, reference_of(shard)),
                "sha256": str(shard["sha256"]).lower(),
                "size_bytes": int(shard["size_bytes"]),
                "n_tokens": int(shard["n_tokens"]),
                "target_sequences": int(count),
            }
            for shard, count in planned
        ]
        sources.append(
            {
                "name": snapshot.name,
                "proportion": snapshot.proportion,
                "target_sequences": target,
                "shards": selected,
            }
        )
    return {
        "source": "pretokenized_npy",
        "label": settings.dataset_label,
        "sources": sources,
        **({"long_documents": settings.long_documents} if settings.long_documents else {}),
    }


def fetch_dataset_manifest(
    *,
    name: str,
    manifest_url: str,
    proportion: float,
    opener: Callable[..., Any] = urlopen,
) -> DatasetManifestSnapshot:
    parsed = urlparse(manifest_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise EvaluationConfigurationError("dataset manifest URL must be public HTTPS")
    request = Request(manifest_url, headers={"User-Agent": "teutonic-config/1.0"})
    try:
        with opener(request, timeout=120) as response:
            raw = response.read()
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise EvaluationConfigurationError(
            f"failed to fetch dataset manifest {manifest_url}"
        ) from exc
    validated = validate_dataset_manifest(manifest)
    digest = hashlib.sha256(canonical_manifest_bytes(validated)).hexdigest()
    return DatasetManifestSnapshot(
        name=name,
        manifest_url=manifest_url,
        manifest_sha256=digest,
        proportion=float(proportion),
        manifest=validated,
    )


def evaluation_config_version(
    *,
    dataset_label: str,
    n: int,
    delta_threshold: float,
    manifests: Sequence[DatasetManifestSnapshot],
    shards_per_dataset: int,
    long_documents: Mapping[str, Any] | None = None,
) -> str:
    value = {
        "dataset_label": dataset_label,
        "delta_threshold": float(delta_threshold),
        "manifests": [
            {
                "manifest_sha256": item.manifest_sha256,
                "manifest_url": item.manifest_url,
                "name": item.name,
                "proportion": float(item.proportion),
            }
            for item in manifests
        ],
        "n": int(n),
        "shards_per_dataset": int(shards_per_dataset),
        "protocol_version": 2,
        "sampling_policy": "category-stratified-v1",
        "category_rules": {
            name: rule["raw"] for name, rule in sorted(load_rules(DEFAULT_RULES_PATH).items())
        },
    }
    if long_documents is not None:
        from .mini_channels import DOCUMENT_FORMATS, validate_document_mix
        if long_documents.get("format") in DOCUMENT_FORMATS:
            value["long_documents"] = validate_document_mix(dict(long_documents))
            value["protocol_version"] = 3
            value["sampling_policy"] = "packed-document-buckets"
        else:
            value["long_documents"] = validate_long_documents(long_documents)
    return hashlib.sha256(canonical_manifest_bytes(value)).hexdigest()


@dataclass(frozen=True, slots=True)
class StoredEvaluationConfiguration:
    evaluation_config_id: str
    config_version: str
    created: bool


def store_evaluation_configuration(
    connection: Any,
    *,
    netuid: int,
    chain_generation: str,
    competition: str,
    dataset_label: str,
    n: int,
    delta_threshold: float,
    manifests: Sequence[DatasetManifestSnapshot],
    shards_per_dataset: int,
    long_documents: Mapping[str, Any] | None = None,
) -> StoredEvaluationConfiguration:
    snapshots = tuple(manifests)
    config_version = evaluation_config_version(
        dataset_label=dataset_label,
        n=n,
        delta_threshold=delta_threshold,
        manifests=snapshots,
        shards_per_dataset=shards_per_dataset,
        long_documents=long_documents,
    )
    settings = EvaluationSettings(
        config_version=config_version,
        dataset_label=dataset_label,
        n=n,
        delta_threshold=delta_threshold,
        manifests=snapshots,
        shards_per_dataset=shards_per_dataset,
        long_documents=long_documents,
    )
    with connection.transaction():
        row = connection.execute(
            """
            SELECT competition_id
              FROM control_plane.competitions
             WHERE netuid = %s AND chain_generation = %s AND name = %s
             FOR UPDATE
            """,
            (netuid, chain_generation, competition),
        ).fetchone()
        if row is None:
            raise EvaluationConfigurationError("competition must exist before evaluation setup")
        competition_id = row["competition_id"]
        existing = connection.execute(
            """
            SELECT evaluation_config_id
              FROM control_plane.evaluation_configs
             WHERE competition_id = %s AND config_version = %s
            """,
            (competition_id, settings.config_version),
        ).fetchone()
        created = existing is None
        if created:
            evaluation_config_id = connection.execute(
                """
                INSERT INTO control_plane.evaluation_configs (
                    competition_id, config_version, dataset_label, eval_n,
                    delta_threshold, shards_per_dataset, long_documents, active
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, false)
                RETURNING evaluation_config_id
                """,
                (
                    competition_id,
                    settings.config_version,
                    settings.dataset_label,
                    settings.n,
                    settings.delta_threshold,
                    settings.shards_per_dataset,
                    json.dumps(settings.long_documents),
                ),
            ).fetchone()["evaluation_config_id"]
            for position, snapshot in enumerate(settings.manifests):
                connection.execute(
                    """
                    INSERT INTO control_plane.dataset_manifests (
                        evaluation_config_id, position, name, manifest_url,
                        manifest_sha256, manifest_json, sample_proportion
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        evaluation_config_id,
                        position,
                        snapshot.name,
                        snapshot.manifest_url,
                        snapshot.manifest_sha256,
                        json.dumps(manifest_for_storage(snapshot.manifest), sort_keys=True, separators=(",", ":")),
                        snapshot.proportion,
                    ),
                )
        else:
            evaluation_config_id = existing["evaluation_config_id"]
        connection.execute(
            """
            UPDATE control_plane.evaluation_configs
               SET active = false
             WHERE competition_id = %s AND active
            """,
            (competition_id,),
        )
        connection.execute(
            """
            UPDATE control_plane.evaluation_configs
               SET active = true
             WHERE evaluation_config_id = %s AND NOT active
            """,
            (evaluation_config_id,),
        )
    return StoredEvaluationConfiguration(
        str(evaluation_config_id), settings.config_version, created
    )
