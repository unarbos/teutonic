# MAIN3 cutover

MAIN3 takes over MAIN2's 40% reward slot and pins its incumbent reign. The
original MAIN control-plane parent continues to scope service locks and weight
publication. The cutover preserves the current recipients and the existing
durable weight publication. Future promotions use the versioned MAIN3 policy.

## Prepare and verify

Run from the repository root with read credentials. The optional previous
bundle must contain MAIN2's verified collection, sampling catalog, split files
and pending-publication inventory. Omit the reuse option to rebuild all sources.

```bash
.venv/bin/python scripts/prepare_packed_evaluation.py \
  --collection deployment/stack-edu-main3/collection.json \
  --reuse-bundle artifacts/refinecode-rollout \
  --competition main3 --output-dir artifacts/main3-rollout --workers 64
.venv/bin/python scripts/publish_packed_evaluation.py \
  --bundle-dir artifacts/main3-rollout --dry-run
```

Stack-Edu contributes 72,565,437,502 estimated tokens to the inventory. Keep
the pinned root and its objects accessible for replay. If the producer replaces
the root at the same key, the evaluator rejects its changed hash. Before
activation, verify that the pinned version will remain retrievable or publish
and pin an immutable copy under the same approved object base.

Nemotron CC Math contributes 80,463,172,605 estimated tokens from split 3 and
53,820,832,106 from split 4plus. Its detailed catalog and sidecars are read
with evaluator credentials. The public catalog carries the private catalog pin.
Estimated lengths choose buckets and actual encoded MiMo input lengths fill them.
New completed packed duels in every competition carry a gzip JSONL verification
receipt. The dashboard publisher copies it from the saved verdict to its own
bucket before exposing the download. Each private sample identifies the upstream
revision, Parquet file, zero-based row, text column and UTF-8 SHA-256. Public
samples include the public text shard URL, zero-based byte offset and byte length.
The checksum shown on the download link hashes the compressed file.

Run a 60M acceptance duel on the bundle, verify its actual Stack-Edu token
totals and test the website and miner client against the new competition.

## Activate

1. Publish the verified bundle with the packed publisher after acceptance.
2. Back up PostgreSQL, drain submissions and promotions, and stop the access
   controller, validator, promotion worker, and weight publisher in PM2.
3. Deploy matching evaluator, control-plane, website, and benchmark proxy code.
   Apply `scripts/db/allow_main3_competition.sql` with psql. Keep the existing
   MAIN service scope.
4. Preview the transition with the command below. Verify the starting reign,
   recipient and source pins. Repeat with a fresh output path and `--apply`
   to activate MAIN3 and retire MAIN2 in the same PostgreSQL transaction.
5. Restart the services and verify admission, first duel, published competition
   index, incentives, and both MAIN history tabs.

```bash
.venv/bin/python scripts/activate_main3.py \
  --bundle-dir artifacts/main3-rollout --output /tmp/main3-preview.json
```
