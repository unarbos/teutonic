#!/usr/bin/env bash
set -euo pipefail

# SN3 Run 8 (run-0008) Sync LoRA-64 BF16 + Fisher Merge + Split-B Banzhaf Validator
# Fresh from genesis checkpoints/mech1/epoch_0000, separate storage, Run 7 credit carryover.

exec /opt/teutonic-venv/bin/python /opt/teutonic-venv/bin/teutonic-validator \
  --r2-env /root/.secrets/r2-teutonic-mech1.env \
  --submissions-r2-env /root/.secrets/r2-teutonic-mech1-submissions.env \
  --site-r2-env /root/.secrets/r2-teutonic-site.env \
  sync-run \
  --run-id run-0008 \
  --work-dir /root/sync_work_run8 \
  --scale 35b \
  --genesis-dir /root/genesis/epoch_0000 \
  --genesis-prefix checkpoints/mech1/epoch_0000 \
  --eval-pool-dir /root/eval_pool \
  --carryover-stream-db /root/sync_work/sync_state.db \
  --window-blocks 150 \
  --num-gpus 8 \
  --keyfile /root/.bittensor/wallets/teutonic/hotkeys/default \
  --enable-live-weights
