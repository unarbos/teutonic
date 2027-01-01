#!/usr/bin/env python3
"""Build run10-benchmarks.json from result files pulled off the benchmark pod.

results/cheap_epoch_XXXX.json  - holdout checks (private holdout BPB, HellaSwag, ARC-C, MMLU 5-shot)
results/ue_epoch_XXXX.json     - UncheatableEval BPB (merged into the same epoch)
results/lmeval/<label>/...     - shared lm-eval suite outputs (lm-eval 0.4.13 @ ddd67220)
Monitoring only; never used for rewards.
"""
import json, sys, glob, os, datetime as dt
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/teu109-holdout/pod_results")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "/workspace/teu109-holdout/run10-benchmarks.json")

entries: dict[int, dict] = {}
for p in sorted(root.glob("cheap_epoch_*.json")):
    e = json.loads(p.read_text())
    entries[int(e["epoch"])] = e
for p in sorted(root.glob("epoch_*.json")):  # full runs from score_ckpt.py (includes UE)
    e = json.loads(p.read_text())
    cur = entries.setdefault(int(e["epoch"]), e)
    for k, v in e["scores"].items():
        cur["scores"].setdefault(k, v)
for p in sorted(root.glob("ue_epoch_*.json")):
    e = json.loads(p.read_text())
    cur = entries.get(int(e["epoch"]))
    if cur is not None:
        cur["scores"]["uncheatable_bpb"] = e["scores"]["uncheatable_bpb"] if "scores" in e else e["uncheatable_bpb"]

for d in sorted((root / "lmeval").glob("*")) if (root / "lmeval").is_dir() else []:
    files = sorted(d.glob("**/results_*.json"))
    if not files:
        continue
    ep = int(d.name.lstrip("e"))
    if ep in entries:
        r = json.loads(files[-1].read_text())
        entries[ep]["lmeval"] = {"results": r.get("results", {}), "n-shot": r.get("n-shot", {}),
                                 "config": {k: r.get("config", {}).get(k) for k in ("model", "batch_size", "seeds")},
                                 "lm_eval_version": r.get("lm_eval_version")}

if not entries:
    sys.exit("no results")
base_ep = min(entries)
base = entries[base_ep]
hist = []
for ep in sorted(entries):
    e = dict(entries[ep])
    e["is_baseline"] = ep == base_ep
    deltas = {}
    for key, metric in [("private_ppl", "bpb"), ("hellaswag", "acc_norm"), ("arc_challenge", "acc_norm"), ("mmlu_5shot", "acc"), ("uncheatable_bpb", "bpb")]:
        a = (e.get("scores") or {}).get(key, {}).get(metric)
        b = (base.get("scores") or {}).get(key, {}).get(metric)
        deltas[key] = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
    e["deltas_vs_baseline"] = deltas
    hist.append(e)
latest = hist[-1]
payload = {
    "schema_version": 1,
    "run": "run-0010",
    "monitoring_only": True,
    "used_for_rewards": False,
    "schedule": "2x/day (00:00 and 12:00 UTC) on the latest published Run 10 checkpoint",
    "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "baseline": base,
    "latest": latest,
    "history": hist,
    "benchmarks": {
        "private_ppl": {"name": "Private Holdout BPB", "metric": "bpb", "sha256": "00c696da960795a88c8e8727bfbea989f4e1fc02b52f68660d6165336c085b04"},
        "hellaswag": {"name": "HellaSwag", "metric": "acc_norm", "sha256": "8b86fadefb928d3680b4905c56528c60423b0929369171f672fc61bf27e6b5a7"},
        "arc_challenge": {"name": "ARC-Challenge", "metric": "acc_norm", "sha256": "87b47a1184a2bda2da5b718d2d67c948291cf8bbf84806aaee7b320f4c6aab63"},
        "mmlu_5shot": {"name": "MMLU (5-shot)", "metric": "acc", "sha256": "489f412dce29bdc2038b387d7edcacb7aaed74c626a3bc95abe0745c5911775e"},
        "uncheatable_bpb": {"name": "UncheatableEval BPB", "metric": "bpb", "source_dataset": "Jellyfish042/UncheatableEval-2026-10"},
    },
    "lmeval_config": "docs/benchmark_eval_config.yaml (lm-eval v0.4.13 @ ddd67220, batch_size 8, seeds 0,1234,1234,1234)",
    "bpb_script": "teutonic_m1.benchmarks (December holdout harness: private holdout BPB + UncheatableEval BPB); the shared config's BPB script is still TBD",
    "notes": "Monitoring only, never used for rewards. Holdout checks reuse the December harness and frozen sets (hashes match the published mech1 values). Epoch 30 was held, so E30 is checkpoint epoch_0029. Scored on one RTX PRO 6000 with vLLM, bf16.",
}
out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
print("wrote", out, "epochs", [h["epoch"] for h in hist])
