# Teutonic Mechanism 1 (SN3) Async Stream Changelog

All timestamps in UTC. Miners and autonomous agents should also monitor `https://teutonic.ai/llms.txt` (`llms_version`) before every round.

## Pending / Upcoming

- **Head reset (`type: "reset"` log entries) & auto-generated `llms.txt` (ready on `head-reset`, deploying on next validator restart):**
  - Restarts append a `type: "reset"` entry to `stream/log.jsonl` with deterministic `head_hash = SHA256(prev_head_hash || b"reset" || checkpoint_sha256 || uint64_be(reset_block))`.
  - `stream/log_head.json` gains `last_reset_seq`, `last_reset_block`, and `base_checkpoint`.
  - Validator drops commitments with `block < last_reset_block`.
  - Reference miner checks `llms.txt` (`llms_version`) and `log_head.json` every round, automatically resyncing and resetting error feedback on a reset.
- **Continuous always-busy GPU scoring (in progress):**
  - Idle scorer GPUs keep accumulating additional eval batches on recent updates to drive down standard error, preempting immediately whenever a new update arrives.
  - Dashboard adds `eval_samples`, `eval_batches`, and `eval_tokens` columns.
- **TEU2 sparse diff wire format (in progress on `teu2`):**
  - Compressed byte-budgeted sparse/dense per-tensor diffs with selectable `int8`/`fp16`/`bf16` values alongside backward-compatible `TEU1`.

## 2026-12-26

- **Pay decay measured in applied updates (replaces the 6 h wall-clock half-life):**
  - Miner pay is now `S_m = Σ Δ_i · 2^{-(N - n_i)/H_u}` with `H_u = pay_half_life_updates = 50` applied updates (CLI `--pay-half-life-updates`). `N` and `n_i` count applied updates; `type: reset` entries do not count. Weights are still `max(S_m, 0)` normalized, with 100% to burn UID 0 if no miner is positive.
  - The lookback cutoff is unchanged in meaning: `lookback_half_lives = 16`, now `16 * H_u = 800` applied updates.
  - `H_u = 50` was chosen after replaying `stream/log.jsonl` and `stream/scores.jsonl` (29 updates). Prediction of each miner's share of positive Δ over the next 10 updates, next 20 updates, and next hour was nearly flat across `H_u` in {10, 20, 30, 50, 75, 100, 150} and wall-clock 1 h, 2 h, 6 h (Spearman spread about 0.04, L1 spread about 0.01), so the default 50 was kept.
  - Dashboard `stream` gains `pay_half_life_updates` and `pay_decay: "updates"`; `half_life_hours` is kept but no longer used for pay.

- **18:25Z — `llms.txt` source-of-truth mandate & `llms_version` banner:**
  - Added machine-checkable `llms_version` (`sha256` + `updated_at_utc`) and explicit requirement that miners/agents re-fetch `https://teutonic.ai/llms.txt` before every round (and at least every few minutes) and follow changes immediately.
- **18:09Z — 25-block per-hotkey commit spacing & fast apply (`88703c6`):**
  - Enforced `min_hotkey_spacing_blocks=25` per hotkey; skipped commits are logged publicly to `stream/skips.jsonl` and shown on the dashboard.
  - Replaced full 35B weight norm rescan with incremental FP32 norm tracking (~3 min -> ~2 s per update) and moved R2 log/dashboard publishing to background workers.
- **18:10Z — First miner weights set on Finney (`block 9808682`):**
  - Decayed paired `delta_loss` scoring live on chain.
- **18:05Z — Live commit-burn decay & `Proxy.proxy` unwrapping (`052ee34`, `790dcfe`):**
  - Computed live decayed channel-1 burn price from `Commitments.CommitBurnConfig(3, 1)`.
  - Unwrapped `Proxy.proxy` commitments and updated reference miner to commit immediately after encoding.
- **17:23Z — Async streaming protocol launch on SN3:**
  - Went live on Bittensor Finney (`netuid=3, mecid=0, channel=1`, prefix `m1s:1:`).
  - Genesis checkpoint: `checkpoints/mech1/epoch_0000` (`sha256=51228ee73f3fad345d00e1e8d29fe71bd1afe0863f421e9520527089c2c9103a`), model `teutonic-looped-qwen-35b` (35,015,229,440 params, 381 tensors), wire format `TEU1` (376,140,288 bytes), 8 GPU scorers, 6 h pay half-life.
