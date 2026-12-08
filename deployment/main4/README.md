# MAIN4 cutover

MAIN4 retains the four MAIN3 collection pins and adds seven private releases.
The category quotas in `category-quotas.csv` use the packed MAIN3 inventory
and the added manifests' `original_mimo_tokens`. The fitted MiMo counts are
estimates for the Nemotron releases. Sampling uses whole documents.

From the repo root, with evaluator read credentials, build and validate locally:

```bash
.venv/bin/python scripts/prepare_packed_evaluation.py \
  --collection deployment/main4/collection.json --reuse-bundle artifacts/main3-rollout \
  --competition main4 --competition mix10 --output-dir artifacts/main4-rollout
.venv/bin/python scripts/publish_packed_evaluation.py --bundle-dir artifacts/main4-rollout --dry-run
```

Before activation, run an acceptance duel for each new competition. Verify
the sample receipt and compare the actual token counts with the effective
targets in `category-quotas.csv` (MAIN4) and `mix10-category-quotas.csv`.
Short and long quotas with fewer than a million documents in their category
are discarded. MIX08 keeps its current sampling settings.

After acceptance, publish the immutable bundle. Apply
`scripts/db/allow_main4_competition.sql`, drain and stop the services listed
in the MAIN3 cutover, and deploy the matching code. Run
`scripts/activate_main4.py --bundle-dir artifacts/main4-rollout --output /tmp/main4-preview.json`
with the project Python. Compare the preview's reign and reward recipients
with MAIN3. Use a fresh output file and `--apply` for the transactional cutover.
Restart the services and verify MAIN4 admission, the first duel, rewards,
dashboard history and MIX08. Confirm MAIN4 and MIX10 both pin the incumbent MAIN3 reign,
and that MIX07 and MIX09 are closed to new submissions.

At activation, every current recipient keeps earning. Each crown transfers its
own allocation, regardless of which competition crowns first.

| New king | Reward transferred |
| --- | --- |
| MAIN4 | 40 percentage points from the MAIN3 slot and 10 from MIX07 |
| MIX10 | 20 percentage points from the MIX09 slot and 10 from MIX07 |
| MIX08 | Its existing 20 percentage points |

The former MIX07 holder earns 20% while both new competitions have seeds,
10% after one crowns, and zero from that slot after both crown. Where a
legacy recipient still holds a specialist slot, it pays that recipient until
the corresponding challenger wins. Later crowns transfer only their own slot.
