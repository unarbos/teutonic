#!/usr/bin/env python3
"""Preview the MAIN2 to MAIN3 transition; --apply changes PostgreSQL atomically."""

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

from scripts.activate_refinecode_competitions import configurations
from teutonic.evaluation.configuration import store_evaluation_configuration
from teutonic.evaluation.packed_text import DatasetReader, read_client
from teutonic.weights.policy import begin_main3, replacement_rewards
from teutonic.weights.transition import lock_drained_services


def plan_cutover(rows, *, source="main2", destination="main3", transition_policy=begin_main3):
    by_key = {row["competition_key"]: row for row in rows}
    active = {key for key, row in by_key.items() if row["active"]}
    if active != {source, "mix07", "mix08", "mix09"} or destination in by_key or (destination == "main4" and "mix10" in by_key):
        raise ValueError(f"expected the four {source.upper()}-era competitions and no existing {destination.upper()}")
    root, previous = by_key["main"], by_key[source]
    if any(by_key[k]["main_competition_id"] != root["competition_id"] for k in active):
        raise ValueError("active competitions must share the control-plane parent")
    old = root["reward_transition"]
    new = transition_policy(old)
    if not previous["baseline"] or previous["king_hotkey"] != old["kings"][source]:
        raise ValueError(f"{source.upper()} baseline differs from its reward recipient")
    if replacement_rewards(old) != replacement_rewards(new):
        raise ValueError("cutover would change current published incentives")
    return root, previous, new


def run(source, destination, transition_policy, collection_path):
    parser = argparse.ArgumentParser(description=f"Preview {source} to {destination}; --apply activates it.")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new preview/before-state file")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    destinations = (destination, "mix10") if destination == "main4" else (destination,)
    artifacts, configs = configurations(args.bundle_dir, set(destinations))
    collection = Path(__file__).resolve().parents[1] / collection_path
    reviewed_sources = json.loads(collection.read_bytes())
    mix = configs[destination]["long_documents"]
    if not any({k: entry[k] for k in ("bucket", "key", "sha256")} == mix["dataset"]
               and json.loads(raw) == reviewed_sources for entry, raw in artifacts):
        raise ValueError("reviewed collection must be included in the bundle")
    if any(config["long_documents"]["dataset"] != mix["dataset"] for config in configs.values()):
        raise ValueError("all new mixes must use the reviewed collection")
    if args.apply:
        reader = DatasetReader(read_client())
        for entry, _ in artifacts:
            reader.json({k: entry[k] for k in ("bucket", "key", "sha256")})
    scope = (int(os.environ["TEUTONIC_NETUID"]), os.environ["TEUTONIC_CHAIN_GENERATION"])
    with psycopg.connect(os.environ["TEUTONIC_DATABASE_URL"], row_factory=dict_row) as db:
        if not args.apply:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        rows = db.execute(
            """SELECT c.*, k.reign_id AS baseline, k.hotkey AS king_hotkey
               FROM control_plane.competitions c LEFT JOIN control_plane.king_reigns k
               ON k.reign_id=coalesce(c.current_reign_id,c.starting_reign_id)
               WHERE c.netuid=%s AND c.chain_generation=%s ORDER BY c.competition_key"""
            + (" FOR UPDATE OF c" if args.apply else ""), scope).fetchall()
        root, previous, transition = plan_cutover(rows, source=source, destination=destination, transition_policy=transition_policy)
        if args.apply:
            lock_drained_services(db, root)
            pending = db.execute(
                """SELECT 1 FROM control_plane.weight_submission_attempts a
                   JOIN control_plane.weight_publications p USING(weight_publication_id)
                   WHERE p.source_reign_id=%s AND a.state IN
                   ('claimed','submitting','submitted','included','retry_pending') LIMIT 1""",
                (root["reward_reign_id"],)).fetchone()
            if pending:
                raise ValueError("resolve the outstanding weight submission before activation")
        with args.output.open("x") as stream:
            json.dump({"before": rows, "starting_reign": previous["baseline"],
                       "transition": transition, "apply_requested": args.apply}, stream, indent=2, default=str)
        if args.apply:
            for key in destinations:
                params = (*scope, key, key, root["competition_id"], previous["baseline"])
                row = db.execute(
                    """INSERT INTO control_plane.competitions
                       (netuid,chain_generation,name,competition_key,main_competition_id,starting_reign_id,active)
                       VALUES (%s,%s,%s,%s,%s,%s,true) RETURNING competition_id""", params).fetchone()
                policies = db.execute(
                    """INSERT INTO control_plane.evaluation_early_stopping_policies
                       (competition_id,enabled,min_fraction,advantage_quantile,margin,check_interval)
                       SELECT %s,enabled,min_fraction,advantage_quantile,margin,check_interval
                       FROM control_plane.evaluation_early_stopping_policies WHERE competition_id=%s""",
                    (row["competition_id"], previous["competition_id"]))
                if policies.rowcount != 1:
                    raise ValueError(f"missing {source} early-stopping policy")
                store_evaluation_configuration(db, netuid=scope[0], chain_generation=scope[1],
                                               competition=key, **configs[key])
            retired = [source, "mix07", "mix09"] if destination == "main4" else [source]
            db.execute("""UPDATE control_plane.competitions SET active=false
                       WHERE netuid=%s AND chain_generation=%s AND competition_key=ANY(%s)""",
                       (*scope, retired))
            db.execute("UPDATE control_plane.competitions SET reward_transition=%s WHERE competition_id=%s",
                       (Jsonb(transition), root["competition_id"]))
    print(f"{destination.upper()} activated." if args.apply else "Read-only preview saved.")


def main():
    run("main2", "main3", begin_main3, "deployment/stack-edu-main3/collection.json")


if __name__ == "__main__":
    main()
