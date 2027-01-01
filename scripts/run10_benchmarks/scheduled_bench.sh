#!/usr/bin/env bash
# Twice-daily Run 10 benchmark on the latest published checkpoint. Monitoring only; never used for rewards.
# Runs on the benchmark pod (no keys here). The shared box pulls /root/bench/results and publishes to teutonic.ai.
set -uo pipefail
cd /root/bench
mkdir -p logs results
# Don't overlap the initial comparison chain.
while pgrep -f '^bash .*/serve_and_cheap.sh|^bash ./serve_and_cheap.sh' >/dev/null; do
  echo "$(date -u +%FT%TZ) waiting for initial benchmark chain"; sleep 60
done
exec 9>/root/bench/.bench.lock
flock -n 9 || { echo "$(date -u +%FT%TZ) another benchmark run holds the lock; skipping"; exit 0; }
echo "=== scheduled run start $(date -u +%FT%TZ)"

# Latest published checkpoint = merged checkpoint of the newest published epoch; walk back if that epoch was held.
read -r EP PREFIX < <(curl -sf https://data.teutonic.ai/sync/run-0010/epochs.jsonl | python3 -c '
import sys, json
rows = [json.loads(l) for l in sys.stdin if l.strip()]
rows = [r for r in rows if r.get("status") == "published"]
for r in reversed(rows):
    p = r.get("merged_checkpoint_prefix") or ""
    if p.startswith("checkpoints/run-0010/"):
        print(r["epoch"], p); break
')
[ -n "${EP:-}" ] || { echo "could not resolve latest checkpoint"; exit 1; }
CK=$(basename "$PREFIX")
echo "latest published epoch $EP -> $PREFIX"
if [ -s "results/cheap_epoch_$(printf %04d "$EP").json" ] && [ -s "results/ue_epoch_$(printf %04d "$EP").json" ]; then
  echo "epoch $EP already fully scored; skipping"; exit 0
fi
./fetch_ckpt.sh "$PREFIX" "ckpts/$CK" > "logs/dl_$CK.log" 2>&1 || { echo "download failed"; exit 1; }
grep -q "bad 0" "logs/dl_$CK.log" || { echo "download verification failed"; cat "logs/dl_$CK.log"; exit 1; }

start_server() {
  pkill -f "teutonic_m1.eval_server.server" || true
  sleep 8
  pkill -9 -f "VLLM::EngineCore" || true
  for i in $(seq 1 30); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] && break; sleep 2; done
  (setsid nohup venv/bin/python -m teutonic_m1.eval_server.server --no-enable-lora --model "/root/bench/ckpts/$CK" --served-model-name teutonic-looped-qwen-35b --host 127.0.0.1 --port 8099 --dtype bfloat16 --max-model-len 8192 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 --trust-remote-code > "logs/vllm_$CK.log" 2>&1 9>&- &)
  for i in $(seq 1 90); do curl -sf 127.0.0.1:8099/health >/dev/null && return 0; sleep 10; done
  return 1
}
start_server || { echo "server failed for $CK"; exit 1; }

[ -s "results/cheap_epoch_$(printf %04d "$EP").json" ] || venv/bin/python score_cheap.py --epoch "$EP" --checkpoint "$CK" --prefix "$PREFIX"
[ -s "results/ue_epoch_$(printf %04d "$EP").json" ] || venv/bin/python score_ue.py --epoch "$EP" --checkpoint "$CK" --prefix "$PREFIX" || echo "UE failed for epoch $EP"
rm -rf "lmeval/e$(printf %04d "$EP")"
./run_lmeval.sh "e$(printf %04d "$EP")" "/root/bench/ckpts/$CK" > "logs/lmeval_e$EP.log" 2>&1 || echo "lm-eval failed for epoch $EP"

# Keep disk bounded: keep epoch_0000 and the two newest downloaded checkpoints.
ls -1d ckpts/epoch_* | grep -v epoch_0000 | sort | head -n -2 | xargs -r rm -rf
echo "=== scheduled run end $(date -u +%FT%TZ)"
