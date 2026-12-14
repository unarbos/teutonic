"""Review the mini mix, publish its immutable R2 object, or stage its Postgres definition."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teutonic.evaluation.categories import apportion
from teutonic.evaluation.mini_channels import SHARED_SHA256, validate_document_mix
from teutonic.evaluator.mini_sampling import shared_targets

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "deployment/mini-shared"


def checked_bytes(raw, pin):
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {pin['key']}")
    return raw


def verify_object(client, pin):
    with client.get_object(Bucket=pin["bucket"], Key=pin["key"])["Body"] as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError(f"R2 object differs from pin: {pin['key']}")


def review(mix, parent):
    code = next(group for group in mix["groups"] if group["name"] == "code")
    shares = code["dataset_quota_basis_points"]
    weights = [
        sum(row["weight"] for row in parent["categories"] if row["dataset"] == source)
        for source in shares
    ]
    if list(shares.values()) != apportion(10000, len(shares), weights):
        raise ValueError("Code quotas must follow MAIN4 source token weights")
    groups = {
        source: group["name"]
        for group in mix["groups"]
        for source in group["dataset_quota_basis_points"]
    }
    quotas = {}
    for category, targets in shared_targets(mix, parent, mix["token_budget"]):
        source = category["dataset"]
        for bucket, tokens in zip(mix["length_buckets"], targets, strict=True):
            label = bucket["label"]
            row = quotas.setdefault(
                (source, label),
                {
                    "group": groups[source],
                    "dataset": source,
                    "bucket": label,
                    "nominal": 0,
                    "discarded": 0,
                    "effective": 0,
                },
            )
            row["nominal"] += tokens
            skipped = label in category["empty_buckets"] + category["small_buckets"]
            row["discarded" if skipped else "effective"] += tokens
    return list(quotas.values())


def stage_db(connection, mix, pin, netuid, generation):
    with connection.transaction():
        for name, value in (
            ("manifest", json.dumps(mix)),
            ("sha", pin["sha256"]),
            ("netuid", str(netuid)),
            ("generation", generation),
        ):
            connection.execute("SELECT set_config(%s,%s,true)", ("teutonic_stage." + name, value))
        connection.execute((BUNDLE / "stage.sql").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("check-r2", "publish", "stage-db"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--main4-bundle", type=Path, default=ROOT / "artifacts/main4-rollout")
    parser.add_argument("--netuid", type=int)
    parser.add_argument("--chain-generation")
    args = parser.parse_args()
    if args.stage_db and (args.netuid is None or not args.chain_generation):
        parser.error("--stage-db requires --netuid and --chain-generation")
    pin = json.loads((BUNDLE / "pin.json").read_bytes())
    raw = checked_bytes((BUNDLE / "manifest.json").read_bytes(), pin)
    if pin != {
        "bucket": "dataset",
        "key": f"teutonic-text/splits/mini-shared/{pin['sha256']}.json",
        "sha256": SHARED_SHA256,
    }:
        raise ValueError("invalid mini publication pin")
    mix = validate_document_mix(json.loads(raw))
    if args.check_r2 or args.publish or args.stage_db:
        from teutonic.evaluation.packed_text import DatasetReader, read_client

        client = read_client()
        parent = DatasetReader(client).json(mix["parent_mix"])
        for k in ("dataset", "sampling"):
            verify_object(client, mix[k])
    else:
        for name in ("collection", "sampling"):
            source = mix["dataset" if name == "collection" else name]
            with (args.main4_bundle / f"{name}.json").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
                    raise ValueError(f"local {name} differs from MAIN4 pin")
        parent = json.loads(
            checked_bytes((args.main4_bundle / "main4.json").read_bytes(), mix["parent_mix"])
        )
    quotas = review(mix, parent)
    if args.publish:
        from scripts.publish_category_artifacts import publish_immutable

        publish_immutable(client, pin["bucket"], pin["key"], raw, pin["sha256"])
    if args.stage_db:
        import psycopg

        verify_object(client, pin)
        with psycopg.connect(os.environ["TEUTONIC_DATABASE_URL"]) as connection:
            stage_db(connection, mix, pin, args.netuid, args.chain_generation)
    print(
        json.dumps(
            {"pin": pin, "quotas": quotas, "effective_tokens": sum(r["effective"] for r in quotas)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
