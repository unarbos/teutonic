"""Preview or activate the four seeded MINI channels and their reward transition."""

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from teutonic.bootstrap import GenesisIdentity, HuggingFaceSeed, PublicSeedStore, bootstrap_genesis
from teutonic.evaluation.configuration import DatasetManifestSnapshot, store_evaluation_configuration
from teutonic.evaluation.mini_channels import MINI_BPB_THRESHOLD, SEEDS, SHARED_SHA256
from teutonic.weights.policy import CHANNEL_POLICY, begin_channel_rewards, replacement_rewards
from teutonic.weights.transition import lock_drained_services


def publish_seeds(directory):
    import chain_config
    from scripts.bootstrap_seed import r2_client, required
    from teutonic.config import BucketNames
    from teutonic.validator import BittensorFinalizedMetagraphReader

    chain = BittensorFinalizedMetagraphReader(
        network=required("TEUTONIC_NETWORK"), netuid=int(required("TEUTONIC_NETUID"))
    ).snapshot()
    identity = GenesisIdentity(chain_config.SEED_HOTKEY, chain.uid_by_hotkey[chain_config.SEED_HOTKEY], chain.block)
    bucket = BucketNames.from_env().public_models
    store = PublicSeedStore(r2_client(max_pool_connections=64), bucket=bucket)
    source = HuggingFaceSeed(token=os.environ.get("HF_TOKEN") or os.environ.get("HF_API_TOKEN"))
    artifacts = {}
    for key, spec in SEEDS.items():
        artifact = source.materialize(repo_id=spec["repo"], seed_digest="hf:" + spec["revision"], local_dir=directory)
        files = {f.path: f.sha256 for f in artifact.files}
        if any(files.get(path) != digest for path, digest in spec["files"].items()):
            raise ValueError(f"{key} seed differs from the reviewed submission contract")
        store.publish(artifact)
        artifacts[key] = artifact
    return bucket, identity, artifacts


def cutover(db, scope, *, seeds=None):
    rows = db.execute(
        """SELECT * FROM control_plane.competitions WHERE netuid=%s AND chain_generation=%s
           ORDER BY competition_key""" + (" FOR UPDATE" if seeds else ""), scope
    ).fetchall()
    roster = {r["competition_key"]: r for r in rows}
    root = roster["main"]
    active = {k for k, row in roster.items() if row["active"]}
    expected = {"main4", *SEEDS}
    if root["reward_transition"]["version"] == CHANNEL_POLICY:
        if active != expected or any(not roster[k]["current_reign_id"] for k in SEEDS):
            raise ValueError("incomplete active channel roster")
        return {"active": sorted(active), "already_active": True}
    if active != {"main4", "mix08", "mix10"} or any(
        roster[k]["main_competition_id"] != root["competition_id"] for k in active
    ):
        raise ValueError("expected MAIN4, MIX08 and MIX10 under MAIN")
    if set(roster) & set(SEEDS):
        raise ValueError("unexpected pre-existing MINI competitions")
    staged = db.execute(
        """SELECT d.* FROM control_plane.mini_dataset_definitions d
           JOIN control_plane.evaluation_configs c ON c.competition_id=d.competition_id AND c.active
           JOIN control_plane.dataset_manifests m ON m.evaluation_config_id=c.evaluation_config_id
             AND m.manifest_sha256=d.manifest_json->'parent_mix'->>'sha256'
           WHERE d.competition_id=%s AND d.manifest_sha256=%s""",
        (roster["main4"]["competition_id"], SHARED_SHA256),
    ).fetchone()
    if not staged:
        raise ValueError("stage the reviewed shared manifest against the active MAIN4 config first")
    snapshot = DatasetManifestSnapshot("mini-shared", staged["manifest_url"], SHARED_SHA256, 1.0, staged["manifest_json"])
    transition = begin_channel_rewards(root["reward_transition"])
    hotkeys, shares = replacement_rewards(transition)
    preview = {"active": sorted(expected), "seeds": {k: v["revision"] for k, v in SEEDS.items()},
               "cutover_rewards": dict(zip(hotkeys, shares, strict=True))}
    if seeds is None:
        return preview
    lock_drained_services(db, root)
    pending = db.execute(
        """SELECT 1 FROM control_plane.weight_submission_attempts a
           JOIN control_plane.weight_publications p USING(weight_publication_id)
           WHERE p.source_reign_id=COALESCE(%s::uuid,%s::uuid)
             AND a.state IN ('claimed','submitting','submitted','included','retry_pending') LIMIT 1""",
        (root["reward_reign_id"], root["current_reign_id"]),
    ).fetchone()
    if pending:
        raise ValueError("resolve the current weight submission before channel cutover")
    bucket, identity, artifacts = seeds
    for key in SEEDS:
        competition_id = db.execute(
            """INSERT INTO control_plane.competitions
               (netuid,chain_generation,name,competition_key,main_competition_id,active)
               VALUES (%s,%s,%s,%s,%s,true) RETURNING competition_id""",
            (*scope, key, key, root["competition_id"]),
        ).fetchone()["competition_id"]
        genesis = bootstrap_genesis(db, netuid=scope[0], chain_generation=scope[1], competition=key,
                          public_bucket=bucket, artifact=artifacts[key], identity=identity)
        db.execute("UPDATE control_plane.competitions SET starting_reign_id=%s WHERE competition_id=%s",
                   (genesis.reign_id, competition_id))
        db.execute("""UPDATE control_plane.evaluation_early_stopping_policies SET enabled=false
                      WHERE competition_id=%s""", (competition_id,))
        store_evaluation_configuration(
            db, netuid=scope[0], chain_generation=scope[1], competition=key, dataset_label=key,
            n=0, delta_threshold=MINI_BPB_THRESHOLD, manifests=[snapshot], shards_per_dataset=1,
            long_documents=snapshot.manifest,
        )
    db.execute("""UPDATE control_plane.competitions SET active=false
                  WHERE competition_id=ANY(%s)""", ([roster[k]["competition_id"] for k in ("mix08", "mix10")],))
    db.execute("""UPDATE control_plane.competitions SET reward_transition=%s WHERE competition_id=%s""",
               (Jsonb(transition), root["competition_id"]))
    return preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--seed-cache", type=Path)
    args = parser.parse_args()
    if args.apply and args.seed_cache is None:
        parser.error("--apply requires --seed-cache for the four immutable checkpoints")
    scope = int(os.environ["TEUTONIC_NETUID"]), os.environ["TEUTONIC_CHAIN_GENERATION"]
    url = os.environ["TEUTONIC_DATABASE_URL"]
    with psycopg.connect(url, row_factory=dict_row) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        preview = cutover(db, scope)
    print(json.dumps(preview, indent=2))
    if args.apply and not preview.get("already_active"):
        seeds = publish_seeds(args.seed_cache)
        with psycopg.connect(url, row_factory=dict_row) as db:
            print(json.dumps(cutover(db, scope, seeds=seeds), indent=2))


if __name__ == "__main__":
    main()
