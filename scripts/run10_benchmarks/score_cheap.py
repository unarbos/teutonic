"""Cheap holdout sets only (private holdout BPB, HellaSwag, ARC-C, MMLU 5-shot) via local vLLM. Monitoring only."""
import argparse, json, sys, time, datetime as dt
from pathlib import Path
sys.path.insert(0, "/root/bench/src")
from teutonic_m1.benchmarks.scorer import VLLMPoolScorer, aggregate_mc_scores, prepare_mc_requests, score_ppl_from_logliks
from teutonic_m1.benchmarks.runner import add_private_ppl_bpb
from teutonic_m1.benchmarks.datasets import load_pinned_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--label", default=None)
ap.add_argument("--url", default="http://127.0.0.1:8099")
a = ap.parse_args()
hold = Path("/root/bench/holdout")
ck = Path("/root/bench/ckpts") / a.checkpoint
tok = load_pinned_tokenizer(ck)
manifest = json.loads((ck / "checkpoint_manifest.json").read_text())
scorer = VLLMPoolScorer([a.url], batch_size=16, workers_per_url=4, timeout=600)
scores = {}
t0 = time.monotonic()
ppl_data = json.loads((hold / "private_ppl_v1.tokens.json").read_text())
seqs = ppl_data["sequences"]
lls = scorer.score_spans(seqs, [1] * len(seqs), batch_size=8)
scores["private_ppl"] = score_ppl_from_logliks(seqs, lls)
add_private_ppl_bpb(scores["private_ppl"], hold)
print(f"[cheap] private_ppl bpb={scores['private_ppl'].get('bpb')} ppl={scores['private_ppl']['ppl']:.4f} in {time.monotonic()-t0:.1f}s", flush=True)
enc = lambda text: tok.encode(text, add_special_tokens=False)
for key, fn in [("hellaswag", "hellaswag_val_1000.json"), ("arc_challenge", "arc_challenge_test_full.json"), ("mmlu_5shot", "mmlu_5shot_1140.json")]:
    tb = time.monotonic()
    ex = json.loads((hold / "benchmarks" / fn).read_text())["examples"]
    s, st, idx = prepare_mc_requests(ex, enc, max_seq_len=8192)
    scores[key] = aggregate_mc_scores(ex, scorer.score_spans(s, st, batch_size=16), idx)
    r = scores[key]
    print(f"[cheap] {key}: acc_norm={r['acc_norm']*100:.2f}% acc={r['acc']*100:.2f}% n={r['n']} in {time.monotonic()-tb:.1f}s", flush=True)
dur = round(time.monotonic() - t0, 1)
entry = {"epoch": a.epoch, "checkpoint": a.checkpoint, "checkpoint_prefix": a.prefix,
         "checkpoint_sha256": manifest.get("checkpoint_sha256"),
         "scored_at": dt.datetime.now(dt.timezone.utc).isoformat(), "duration_s": dur,
         "scorer": "vllm_1x_rtxpro6000", "scores": scores}
if a.label: entry["note"] = a.label
out = Path("/root/bench/results"); out.mkdir(parents=True, exist_ok=True)
p = out / f"cheap_epoch_{a.epoch:04d}.json"
p.write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n")
print(f"[cheap] epoch {a.epoch} ({a.checkpoint}) done in {dur}s -> {p}", flush=True)
