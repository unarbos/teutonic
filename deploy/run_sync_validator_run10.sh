#!/usr/bin/env bash
set -euo pipefail

# SN3 Run 10 (run-0010) Sync LoRA-64 BF16 + Exact Paired LOO Contribution-Weighted Merge Validator
# Restores early Dec 20 Mechanism 1 LOO design (1024x1024 Split-A LOO, 64x2048 Split-B reporting),
# fresh from verified genesis checkpoints/mech1/epoch_0000, separate storage, Runs 5-9 credit carryover.

exec /opt/teutonic-venv/bin/python /opt/teutonic-venv/bin/teutonic-validator \
  --r2-env /root/.secrets/r2-teutonic-mech1.env \
  --submissions-r2-env /root/.secrets/r2-teutonic-mech1-submissions.env \
  --site-r2-env /root/.secrets/r2-teutonic-site.env \
  sync-run \
  --run-id run-0010 \
  --work-dir /root/sync_work_run10 \
  --scale 35b \
  --genesis-dir /root/genesis/epoch_0000 \
  --genesis-prefix checkpoints/mech1/epoch_0000 \
  --eval-pool-dir /root/eval_pool \
  --carryover-stream-db /root/sync_work_run9/sync_state.db \
  --window-blocks 150 \
  --num-gpus 8 \
  --keyfile /root/.bittensor/wallets/teutonic/hotkeys/default \
  --enable-live-weights
