#!/usr/bin/env bash
# usage: serve_and_cheap.sh <epoch_label> <ckpt_dir_name> <prefix> [note]
set -uo pipefail
EP="$1"; CK="$2"; PREFIX="$3"; NOTE="${4:-}"
cd /root/bench
pkill -f "teutonic_m1.eval_server.server" || true
sleep 8
pkill -9 -f "VLLM::EngineCore" || true
for i in $(seq 1 30); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] && break; sleep 2; done
(setsid nohup venv/bin/python -m teutonic_m1.eval_server.server --no-enable-lora --model /root/bench/ckpts/$CK --served-model-name teutonic-looped-qwen-35b --host 127.0.0.1 --port 8099 --dtype bfloat16 --max-model-len 8192 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 --trust-remote-code > logs/vllm_$CK.log 2>&1 &)
for i in $(seq 1 90); do curl -sf 127.0.0.1:8099/health >/dev/null && break; sleep 10; done
curl -sf 127.0.0.1:8099/health >/dev/null || { echo "server failed for $CK"; exit 1; }
echo "server up for $CK $(date -u +%T)"
extra=(); [ -n "$NOTE" ] && extra=(--label "$NOTE")
venv/bin/python score_cheap.py --epoch "$EP" --checkpoint "$CK" --prefix "$PREFIX" "${extra[@]}"
