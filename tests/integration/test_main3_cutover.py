"""Rehearse the normal MAIN3 activation command against disposable PostgreSQL."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from psycopg.types.json import Jsonb

import chain_config
from scripts.activate_main3 import main
from scripts.prepare_packed_evaluation import prepare
from teutonic.evaluation.packed_text import BUCKETS, CATALOG_FORMAT, PRIVATE_CATALOGS, digest
from teutonic.weights.policy import REFINECODE_REPLACEMENT_POLICY


@pytest.mark.skipif(not os.environ.get("TEUTONIC_TEST_DATABASE_URL"), reason="disposable PostgreSQL required")
def test_main3_activation(tmp_path, monkeypatch):
    url = os.environ["TEUTONIC_TEST_DATABASE_URL"]
    collection = json.loads(Path("deployment/stack-edu-main3/collection.json").read_text())
    sha = digest(collection)
    pin = dict(bucket="dataset", key=f"teutonic-text/collections/{sha}/manifest.json", sha256=sha)
    dataset = SimpleNamespace(manifest=collection, pin=pin)
    spec = chain_config.COMPETITION_DEFAULTS["main3"]
    partitions = [{"category": cat, "dataset": chain_config.CATEGORY_REGISTRY[cat]["dataset"],
                   "bucket": name, "lo": 0, "hi": 1, "path": f"fixture/{cat}"}
                  for cat in spec["categories"] for name, *_ in BUCKETS]
    name = "nemotron-cc-math-v1"
    public = [r for r in partitions if r["dataset"] != name]
    private = dict(format=CATALOG_FORMAT, dataset=collection["sources"][name],
                   buckets=list(map(list, BUCKETS)), partitions=[r for r in partitions if r["dataset"] == name])
    dataset.sources = {name: SimpleNamespace(pin=private["dataset"])}
    dataset.reader = SimpleNamespace(json=lambda pin: private)
    prepare(dataset, {"main3": spec}, chain_config.CATEGORY_REGISTRY, tmp_path,
            catalog=dict(format=CATALOG_FORMAT, dataset=pin, buckets=list(map(list, BUCKETS)),
                         partitions=public, private_catalogs=PRIVATE_CATALOGS))
    monkeypatch.setattr("scripts.activate_main3.read_client", lambda: None)
    monkeypatch.setattr("teutonic.evaluation.packed_text.DatasetReader.json", lambda self, pin: {})
    monkeypatch.setenv("TEUTONIC_DATABASE_URL", url)
    monkeypatch.setenv("TEUTONIC_NETUID", "999")
    monkeypatch.setenv("TEUTONIC_CHAIN_GENERATION", "main3-fixture")
    state = {"version": REFINECODE_REPLACEMENT_POLICY, "kings": {"main2": "incumbent", "mix07": "seven"},
             "legacy": [{"id": k, "hotkey": k, "reign_id": k, "crowned_block": i}
                        for i, k in enumerate(("mix01", "mix06"))], "evictions": []}
    with psycopg.connect(url, autocommit=True) as db:
        assert db.execute("SELECT current_database()").fetchone()[0] == "teutonic_test"
        db.execute("TRUNCATE control_plane.competitions CASCADE")
        root = db.execute("""INSERT INTO control_plane.competitions
            (netuid,chain_generation,name,active,reward_transition)
            VALUES (999,'main3-fixture','Teutonic-II-110B',false,%s) RETURNING competition_id""",
                          (Jsonb(state),)).fetchone()[0]
        for k in ("main2", "mix07", "mix08", "mix09"):
            cid = db.execute("""INSERT INTO control_plane.competitions
                (netuid,chain_generation,name,competition_key,main_competition_id)
                VALUES (999,'main3-fixture',%s,%s,%s) RETURNING competition_id""", (k, k, root)).fetchone()[0]
            if k == "main2":
                reign = db.execute("""INSERT INTO control_plane.king_reigns
                    (competition_id,reign_number,model_digest,public_bucket,public_prefix,hotkey,uid,
                     crowned_at,crowned_finalized_block,operator_provenance)
                    VALUES (%s,0,%s,'fixture',%s,'incumbent',1,now(),123,'fixture') RETURNING reign_id""",
                                   (cid, sha, f"models/sha256/{sha}/")).fetchone()[0]
                db.execute("UPDATE control_plane.competitions SET current_reign_id=%s WHERE competition_id=%s",
                           (reign, cid))
                db.execute("INSERT INTO control_plane.evaluation_early_stopping_policies(competition_id,enabled) VALUES (%s,false)", (cid,))
        def invoke(name, *args):
            monkeypatch.setattr(sys, "argv", ["activate_main3", "--bundle-dir", str(tmp_path),
                                             "--output", str(tmp_path/name), *args])
            main()
        invoke("preview")
        assert db.execute("SELECT count(*) FROM control_plane.competitions WHERE competition_key='main3'").fetchone()[0] == 0
        invoke("apply", "--apply")
        assert db.execute("SELECT starting_reign_id,active FROM control_plane.competitions WHERE competition_key='main3'").fetchone() == (reign, True)
        assert not db.execute("SELECT active FROM control_plane.competitions WHERE competition_key='main2'").fetchone()[0]
        assert db.execute("SELECT count(*) FROM control_plane.king_reigns").fetchone()[0] == 1
        assert db.execute("SELECT delta_threshold, long_documents->>'token_budget' FROM control_plane.evaluation_configs WHERE active AND dataset_label='main3'").fetchone() == (.0005, '60000000')
        with pytest.raises(ValueError, match="existing MAIN3"):
            invoke("second-apply", "--apply")
