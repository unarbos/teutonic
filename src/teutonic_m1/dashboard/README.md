# Mechanism dashboard

From an editable installation, run

```sh
python -m teutonic_m1.dashboard.builder --trial-dir trial --out public --mech-id 1 --poll-seconds 15
```

Serve the contents of `public/1/` at `/1/` over HTTP. Each build writes
`index.html`, `favicon.png` and `dashboard.json`. Rebuild and publish the JSON
when telemetry changes. The browser polls its sibling JSON with caching disabled.

The builder reads `trial_report.json` and any checkpoint and publication
manifests or bucket uploads in the trial directory. Pass `--ledger-snapshot path.json`
for on-chain values. The input is a list of records like

```json
[{"epoch":3,"uid":7,"commitment":"abc123","block":825,"submitted_at":"2026-12-20T12:00:00Z","status":"pending"}]
```

The timestamp and status are optional. The list can include completed epochs.
An object with a `commitments` list can additionally supply `epoch`, `k`,
`start_block`, `current_block`, `close_block`, `closed_by`, `max_wait_blocks`
and `base_sha256` for the pending epoch.

## dashboard.json v1

The top level contains integer `schema_version` (1), integer `mech_id`, UTC ISO
8601 `generated_at` and the four fields below. Keys are sorted. Missing readings
and non-finite losses are null. Hashes are full strings. Epochs, UIDs, counts,
block heights and K are integers. Losses, weights and deltas are numbers.
A negative loss delta indicates improvement.

| Field | Contents |
| --- | --- |
| `network` | `mode`, `started_at`, `finished_at` from the trial, `current_epoch`, `k`, `epochs_completed`, latest checkpoint `base_sha256`, fresh-slice `initial_loss` and `latest_loss`, `total_delta` (latest minus initial), cumulative `merged_loras` and `poison_rejected`. |
| `epochs[]` | In ascending `epoch` order, `eval_tokens_count`, `eval_loss_before`, `eval_loss_after_same_slice`, `delta` (after minus before), `next_eval_loss` (next fresh slice including the final trial evaluation), `n_committed`, `n_merged`, `n_rejected` (screening, publication and late rejections), `closed_by`, `close_block`, `base_sha256_before`, `base_sha256_after`, `merged_lora_sha256`. |
| `pending` | `epoch`, `k`, `n_pending`, `closed_by` (quorum or timeout), `start_block`, `close_block`, `max_wait_blocks`, `base_sha256`, boolean `bucket_only` and `commitments[]` ordered by `uid` with `uid`, `commitment`, `block`, `submitted_at`, `status`. |
| `history[]` | Ordered by `epoch` then `uid`. Each row has `epoch`, `uid`, `commitment`, `block`, `status`, `reject_reason`, `individual_loss`, `base_loss`, `delta_vs_base` (individual minus base), `shapley`, `reward_weight`, `reward_pct` (100 × reward weight), booleans `merged` and `rejected`, `merge_weight` and `lora_sha256`. |

The pending epoch defaults to the next zero-based epoch after the report.
A later observed epoch takes precedence. With only bucket files, `n_pending`
counts observed uploads and `bucket_only` is true. Uploads alone cannot
establish closure. A commitment uses the ledger hash first, then the
adapter hash from the merge or publication manifest, otherwise null.

History statuses are `merged`, `screened_out`, `poison`, `rejected_late` and
`zero_reward`. Poison identifies a scheduled poison UID. The rejection flag
records the actual outcome. A miner who passed screening with zero weight
does not count as rejected. Reward percentages use the reported weights
without renormalization.
