#!/usr/bin/env bash
set -uo pipefail
cd /root/bench
while pgrep -f '^bash ./serve_and_cheap.sh|^bash -c ./serve_and_cheap.sh' >/dev/null; do sleep 30; done
exec 9>/root/bench/.bench.lock
flock 9
mkdir -p results_extra
cp -n results/cheap_epoch_0000.json results_extra/run10_epoch_0000_after_merge.json || exit 1
./fetch_ckpt.sh checkpoints/mech1/epoch_0000 ckpts/genesis_mech1 > logs/dl_genesis.log 2>&1
grep -q "bad 0" logs/dl_genesis.log || { echo "genesis download failed"; exit 1; }
# Save into a temporary result by reusing the scorer; move into place atomically afterwards.
python3 - <<'EOF'
from pathlib import Path
s = Path("/root/bench/score_cheap.py").read_text()
assert s.count('out = Path("/root/bench/results")') == 1
Path("/root/bench/score_cheap_genesis.py").write_text(s.replace('out = Path("/root/bench/results")', 'out = Path("/root/bench/results_extra")'))
s = Path("/root/bench/serve_and_cheap.sh").read_text()
s = s.replace("venv/bin/python score_cheap.py", "venv/bin/python score_cheap_genesis.py")
s = s.replace(">> logs/vllm_", ">> logs/vllm_")
s = s.replace('> logs/vllm_$CK.log 2>&1 &', '> logs/vllm_$CK.log 2>&1 9>&- &')
Path("/root/bench/serve_genesis.sh").write_text(s)
EOF
bash ./serve_genesis.sh 0 genesis_mech1 checkpoints/mech1/epoch_0000 "true genesis: checkpoints/mech1/epoch_0000, the base before Run 10"
if [ -s results_extra/cheap_epoch_0000.json ]; then
  mv results_extra/cheap_epoch_0000.json /root/bench/genesis_ready.json
  mv /root/bench/genesis_ready.json results/cheap_epoch_0000.json
  echo "published-ready true genesis $(date -u +%FT%TZ)"
fi
