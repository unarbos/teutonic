"""UncheatableEval BPB only, via the local vLLM server. Monitoring only."""
import argparse, json, sys, time, datetime as dt
from pathlib import Path
sys.path.insert(0, "/root/bench/src")
from teutonic_m1.benchmarks.scorer import VLLMPoolScorer
from teutonic_m1.benchmarks.uncheatable import score_uncheatable
ap = argparse.ArgumentParser()
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--prefix", required=True)
a = ap.parse_args()
scorer = VLLMPoolScorer(["http://127.0.0.1:8099"], batch_size=16, workers_per_url=4, timeout=600)
t0 = time.monotonic()
res = score_uncheatable(scorer, Path("/root/bench/holdout"), batch_size=4)
out = Path("/root/bench/results"); out.mkdir(exist_ok=True)
p = out / f"ue_epoch_{a.epoch:04d}.json"
p.write_text(json.dumps({"epoch": a.epoch, "checkpoint": a.checkpoint, "checkpoint_prefix": a.prefix,
    "scored_at": dt.datetime.now(dt.timezone.utc).isoformat(), "duration_s": round(time.monotonic()-t0, 1),
    "uncheatable_bpb": res}, indent=1, sort_keys=True) + "\n")
print(f"[ue] epoch {a.epoch} done -> {p}")
