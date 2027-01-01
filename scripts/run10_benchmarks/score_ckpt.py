"""Run 10 holdout benchmarks on one checkpoint via a local vLLM server (monitoring only, never used for rewards)."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, "/root/bench/src")
from teutonic_m1.benchmarks.scorer import VLLMPoolScorer
from teutonic_m1.benchmarks.runner import evaluate_all_benchmarks
from teutonic_m1.benchmarks.datasets import load_pinned_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--epoch", type=int, required=True, help="run-10 epoch label")
ap.add_argument("--checkpoint", required=True, help="checkpoint dir name, e.g. epoch_0029")
ap.add_argument("--prefix", required=True)
ap.add_argument("--label", default=None, help="optional note, e.g. held epoch")
ap.add_argument("--url", default="http://127.0.0.1:8099")
ap.add_argument("--holdout-dir", default="/root/bench/holdout")
ap.add_argument("--out-dir", default="/root/bench/results")
ap.add_argument("--ppl-batch-size", type=int, default=8)
ap.add_argument("--mc-batch-size", type=int, default=16)
a = ap.parse_args()

hold = Path(a.holdout_dir)
tok = load_pinned_tokenizer(Path("/root/bench/ckpts") / a.checkpoint)
manifest = json.loads((Path("/root/bench/ckpts") / a.checkpoint / "checkpoint_manifest.json").read_text())
scorer = VLLMPoolScorer([a.url], batch_size=a.mc_batch_size, workers_per_url=4, timeout=600)
t0 = time.monotonic()
scores = evaluate_all_benchmarks(scorer, hold, tok, ppl_batch_size=a.ppl_batch_size, mc_batch_size=a.mc_batch_size)
dur = round(time.monotonic() - t0, 1)
import datetime as dt
entry = {
    "epoch": a.epoch,
    "checkpoint": a.checkpoint,
    "checkpoint_prefix": a.prefix,
    "checkpoint_sha256": manifest.get("checkpoint_sha256"),
    "scored_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "duration_s": dur,
    "scorer": "vllm_1x_rtxpro6000",
    "scores": scores,
}
if a.label:
    entry["note"] = a.label
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
p = out / f"epoch_{a.epoch:04d}.json"
p.write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n")
print(f"[run10-bench] epoch {a.epoch} ({a.checkpoint}) done in {dur}s -> {p}")
