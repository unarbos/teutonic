"""Switch existing MINI channels to the staged token-weighted Code mix."""

import argparse
import json
import os
import sys
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teutonic.evaluation.configuration import (
    DatasetManifestSnapshot,
    evaluation_config_version,
    store_evaluation_configuration,
)
from teutonic.evaluation.mini_channels import CHANNELS, EQUAL_CODE_SHA256, SHARED_SHA256
from teutonic.validator.repository import scheduler_lock_key


def update(db, scope, *, apply=False):
    """Use one transaction for all four channels, retaining historical configs."""
    with db.transaction():
        if apply:
            lock = scheduler_lock_key(*scope, "main")
            if not db.execute("SELECT pg_try_advisory_xact_lock(%s) AS ok", (lock,)).fetchone()[
                "ok"
            ]:
                raise ValueError("pause the validator before switching datasets")
            if db.execute(
                """SELECT 1 FROM control_plane.uploads u
                   JOIN control_plane.registrations r USING (registration_id)
                   WHERE r.netuid=%s AND r.chain_generation=%s AND u.competition_key=ANY(%s)
                     AND u.state IN ('ready_signaled','verifying','immutable_snapshot_created',
                          'ready_for_evaluation','evaluation_claimed','evaluating','retry_pending',
                          'accepted_pending_promotion','promoted') LIMIT 1""",
                (*scope, list(CHANNELS)),
            ).fetchone():
                raise ValueError("drain queued MINI submissions and retries first")

        staged = db.execute(
            """SELECT d.manifest_json, d.manifest_url, c.main_competition_id
               FROM control_plane.mini_dataset_definitions d
               JOIN control_plane.competitions c USING (competition_id)
               JOIN control_plane.evaluation_configs ec USING (competition_id)
               JOIN control_plane.dataset_manifests dm USING (evaluation_config_id)
               WHERE c.netuid=%s AND c.chain_generation=%s AND c.competition_key='main4'
                 AND c.active AND ec.active AND d.manifest_sha256=%s
                 AND dm.manifest_sha256=d.manifest_json->'parent_mix'->>'sha256'""",
            (*scope, SHARED_SHA256),
        ).fetchone()
        if not staged:
            raise ValueError("stage the reviewed MINI mix against active MAIN4 first")
        mix = staged["manifest_json"]
        snapshot = DatasetManifestSnapshot(
            "mini-shared", staged["manifest_url"], SHARED_SHA256, 1.0, mix
        )
        rows = db.execute(
            """SELECT c.name, c.competition_key, ec.dataset_label, ec.eval_n, ec.delta_threshold,
                      ec.shards_per_dataset, ec.config_version, dm.manifest_sha256
               FROM control_plane.competitions c
               JOIN control_plane.evaluation_configs ec USING (competition_id)
               JOIN control_plane.dataset_manifests dm USING (evaluation_config_id)
               WHERE c.netuid=%s AND c.chain_generation=%s AND c.competition_key=ANY(%s)
                 AND c.main_competition_id=%s AND c.active AND ec.active
                 AND ec.long_documents=dm.manifest_json
               ORDER BY c.competition_key"""
            + (" FOR UPDATE OF c, ec" if apply else ""),
            (*scope, list(CHANNELS), staged["main_competition_id"]),
        ).fetchall()
        if [r["competition_key"] for r in rows] != sorted(CHANNELS):
            raise ValueError("expected four active MINI channels with one manifest each")
        report = {}
        for row in rows:
            key = row["competition_key"]
            if row["manifest_sha256"] not in (EQUAL_CODE_SHA256, SHARED_SHA256):
                raise ValueError(f"{key} has an unexpected source manifest")
            settings = {
                "dataset_label": row["dataset_label"],
                "n": row["eval_n"],
                "delta_threshold": float(row["delta_threshold"]),
                "shards_per_dataset": row["shards_per_dataset"],
                "manifests": [snapshot],
                "long_documents": mix,
            }
            version = evaluation_config_version(**settings)
            report[key] = {"previous": row["config_version"], "target": version}
            if apply and row["config_version"] != version:
                store_evaluation_configuration(
                    db,
                    netuid=scope[0],
                    chain_generation=scope[1],
                    competition=row["name"],
                    **settings,
                )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    scope = int(os.environ["TEUTONIC_NETUID"]), os.environ["TEUTONIC_CHAIN_GENERATION"]
    with psycopg.connect(os.environ["TEUTONIC_DATABASE_URL"], row_factory=dict_row) as db:
        db.read_only = not args.apply
        print(json.dumps(update(db, scope, apply=args.apply), indent=2))
