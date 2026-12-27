# Teutonic Mechanism 1 (SN3) Async Stream Changelog

All timestamps in UTC. Miners and autonomous agents should also monitor `https://teutonic.ai/llms.txt` (`llms_version`) before every round.

## 2026-12-27

- **Pay decay switched to 3-hour block-height decay (replaces update-count `H_u`):**
  - Miner pay is now `S_m = sum_i credit_i * 2^(-(b_now - b_i) / H_blocks)` with `H_blocks = pay_half_life_blocks = 900` (3 hours at 12 s/block, 2.5 tempos). `b_i` is update `i`'s commitment block (`stream_updates.block_number`) and `b_now` is the current chain block (fallback: latest of `last_scanned_block` and the newest scored block). Credit is unchanged: `credit_i = max(0, mean_delta_i - 2 * SE_i)`.
  - Previously `H_u = 5` applied updates, derived from the leftover channel-1 commit-burn config; fast committers could accelerate everyone else's decay. Block-height decay fixes each update's payback horizon in emitted TAO regardless of submission rate.
  - `lookback_half_lives = 12` (10,800 blocks = 36 hours), so quiet stretches never zero out scores.
  - Forward-only: past credit is carried over unchanged and simply decays by block age.
  - `--pay-half-life-blocks` sets the half-life (default 900). `--pay-half-life-updates` is accepted but ignored.
  - Dashboard `stream` gains `pay_half_life_blocks`, `pay_half_life_hours`, `pay_decay: "blocks"`, `pay_decay_block` and `lookback_half_lives`; `pay_half_life_updates` / `pay_half_life_source` are removed.

- **King resolution restored to the documented rule (forward-only):** since `7af6812`, a head's batch 0 was resolved against the latest *already-scored* crowned king, so when consecutive heads were first-scored in parallel a later head could be compared to an older king and its Δ also counted the previous crowned update's gain (seen at seqs 117, 136, 138; reported by khersd). `resolve_king_for_seq` again returns `K_{i+1} = i` if `i` won batch 0, else `K_i`, and waits for seq-1's batch-0 verdict; scorer slots only pick unscored heads whose predecessor has a verdict (refinement batches still run in parallel). Applies to heads first-scored after the deploy; past scores and pay are not rewritten.

- **llms.txt norm-cap docs rendered from live constants:** the static per-fragment norm cap line still said `0.25` while Run 4 enforces `c_f = 0.01`. All norm-cap values in llms.txt now use `{{NORM_*}}` placeholders filled at render time from the validator config, overridden by the active run's config in `runs_history_json`. The section 6 and section 9 "per tensor" cap lines now state that dense single-fragment TEU2 updates use the per-fragment cap and only legacy sparse updates use the per-tensor cap. No cap value changed.

- **llms.txt tracks the live channel-1 commit-burn config:** SN3 channel 1 `CommitBurnConfig` changed at Finney block 9811039 (2026-12-27 02:02 UTC) to match SN120: `min_burn` 0.01 TAO, `max_burn` 10 TAO, `half_life` 300 blocks (1 hour), `increase_mult` 1.15. The static llms.txt prose (burn table, `H_u`, target commits/hour, per-commit price multiplier, lookback) now uses `{{BURN_*}}` placeholders filled at render time from the live `Commitments.CommitBurnConfig(3, 1)` (then the validator's last-known stored config, then the block 9811039 values), so `H_u = 5` and `16 * H_u = 80` are shown instead of the old `23` / `368`.
  - Fixed the generated `stored_current_burn=0.000000 TAO` display bug (renderer read a nonexistent `current_burn_tao` attribute instead of `burn_tao`).
  - `stream-publish-llms` now reads the live commit-burn config so manual republishes include the live burn line and derived values.
  - Reference miner default `--max-burn-tao` raised from 0.25 to 1.0 TAO so commits are not skipped when the price floats in the expected ~0.1-0.4 TAO range.

## 2026-12-26 (continued)

- **TEU2 byte budget raised 10x:** default `max_update_bytes` 384 MiB (402,653,184) -> **3840 MiB (4,026,531,840)** compressed bytes. Decompressed cap scales with it: `min(4 * max_update_bytes, 20 GiB)` = 16,106,127,360 bytes (was capped at 2 GiB). `max_total_entries` 268,435,456 -> 2,684,354,560. Presigned manifest `max_bytes` and validator download limit follow `max_update_bytes`. Norm cap unchanged at 1e-2; TEU1 unchanged.

- **King-based scoring & `stream_voids`:**
  - Replaced parent-only scoring with king-based scoring: every head `i` is evaluated against its fixed comparison model `K_i` (the current king, starting at genesis or `last_reset_seq`), with `delta_i = loss(K_i) - loss(head_i)`.
  - Crown verdict is decided deterministically on batch 0 (`crowned = delta_0 > 0`), setting `K_{i+1} = i` if crowned else `K_i`. Refinement batches keep evaluating against `K_i` without flipping `crowned`.
  - FIFO slots admit update `i` as soon as `i - 1` has its batch-0 verdict, keeping all 8 GPUs busy with zero idle wait. Scorers step back to `K_i` via cached sparse undo patches and never step back across a head reset.
  - Pay credit is `credit_i = max(0, mean_delta_i - 2 * SE_i)`, decayed by `2^(-(N - n_i) / H_u)`. Negation and duplicate attacks earn ~0 credit.
  - Recomputed crown verdicts and credits strictly from genesis (no grandfathering with `K = parent`): legacy heads where `K_i == parent` keep their stored batches, heads where `K_i != parent` are cleared and re-scored against their true king, and any head without a valid king comparison earns `0` credit. Preserved seq 28 in `stream_voids` as a harmless backstop.
  - Hardened `apply_loop` staging durability: staged `.teu` files are linked/copied to `updates/` and unlinked only after `record_applied_update` commits; any `ready` commitment with a missing staged file is automatically re-queued to `pending` for R2 re-download and SHA-256 verification instead of being skipped.
  - Exposed `stream.king_seq` and per-update `king_seq`, `crowned`, `credit` in `mech1-dashboard.json` and `stream/scores.jsonl`; updated `llms.txt` and `ASYNC_STREAM_SPEC.md`.

## Pending / Upcoming

- **Head reset (`type: "reset"` log entries) & auto-generated `llms.txt` (ready on `head-reset`, deploying on next validator restart):**
  - Restarts append a `type: "reset"` entry to `stream/log.jsonl` with deterministic `head_hash = SHA256(prev_head_hash || b"reset" || checkpoint_sha256 || uint64_be(reset_block))`.
  - `stream/log_head.json` gains `last_reset_seq`, `last_reset_block`, and `base_checkpoint`.
  - Validator drops commitments with `block < last_reset_block`.
  - Reference miner checks `llms.txt` (`llms_version`) and `log_head.json` every round, automatically resyncing and resetting error feedback on a reset.
- **Continuous always-busy GPU scoring (in progress):**
  - Idle scorer GPUs keep accumulating additional eval batches on recent updates to drive down standard error, preempting immediately whenever a new update arrives.
  - Dashboard adds `eval_samples`, `eval_batches`, and `eval_tokens` columns.

## 2026-12-26

- **TEU2 byte-budget update format:**
  - New `.teu` format: one zstd frame containing a 64-byte `TEU2` header and per-tensor sections. Each section picks dense or sparse indices (fixed-width `u16`/`u32` gaps) and a value type (`int8` with one scale or per-sub-block scales, `fp16`, `bf16`).
  - Limits: compressed size `<= max_update_bytes` (default 384 MiB = 402,653,184), decompressed size `<= min(4 * max_update_bytes, 2 GiB)`, `total_entries <= 268,435,456`. Zstd dictionaries, windows over 128 MiB, extra frames, and trailing bytes are rejected.
  - TEU1 files are still accepted and decoded exactly as before. Commitment format, hash chain, ordering, spacing, scoring, and pay are unchanged.
  - Per-tensor norm cap default raised from `1e-3` to `1e-2` of `max(||W||, 1)`.
  - Reference miner `stream-run` / `stream-encode` default to TEU2: `--format teu2|teu1`, `--max-update-bytes`, `--teu2-dtype auto|int8|fp16|bf16|int8-block`, `--zstd-level`.
  - New dependency: `zstandard`.

- **Pay decay measured in applied updates (replaces the 6 h wall-clock half-life):**
  - Miner pay is now `S_m = Σ Δ_i · 2^{-(N - n_i)/H_u}` with `H_u` = one hour of target submissions: `H_u = max(1, round(300 / (half_life_blocks · log2(increase_mult))))` from the live `Commitments.CommitBurnConfig` (netuid 3, channel 1), read from chain each time weights are computed, with the last known value as fallback (23 applied updates at `half_life = 50` blocks, `increase_mult = 1.2`). `--pay-half-life-updates` overrides it when set. `N` and `n_i` count applied updates; `type: reset` entries do not count. Weights are still `max(S_m, 0)` normalized, with 100% to burn UID 0 if no miner is positive.
  - The lookback cutoff is unchanged in meaning: `lookback_half_lives = 16`, now `16 * H_u` applied updates (368 at `H_u = 23`).
  - Tying `H_u` to the burn target rate means retuning the commit burn retunes pay automatically.
  - Dashboard `stream` gains `pay_half_life_updates`, `pay_half_life_source` (`chain`, `last_known`, `default`, or `override`) and `pay_decay: "updates"`; `half_life_hours` is kept but no longer used for pay.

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
