# Run 10 benchmarks (monitoring only, never used for rewards)

Runs on a separate Lium benchmark pod (1x RTX PRO 6000 96 GB, eager-eagle-ef), never on the live eval pod. The pod holds no keys.

- `fetch_ckpt.sh <prefix> <dir>` downloads a public checkpoint from data.teutonic.ai and checks file sizes against its manifest.
- `score_cheap.py` scores the quick holdout set: private holdout BPB, HellaSwag, ARC-Challenge, MMLU 5-shot. It reuses the December harness (`teutonic_m1.benchmarks`) and its frozen sets.
- `score_ue.py` scores UncheatableEval BPB (7,500 docs) with the same harness.
- `run_lmeval.sh` runs the shared SN3 config in `docs/benchmark_eval_config.yaml` (lm-eval v0.4.13 @ ddd67220, batch size 8, seeds 0,1234,1234,1234, log_samples, stderr) through the local vLLM server using `local-completions`. The config's BPB script is still TBD, so the BPB numbers come from the December harness.
- `scheduled_bench.sh` runs twice a day from cron on the pod (00:00 and 12:00 UTC) on the latest published Run 10 checkpoint.
- `build_payload.py` (shared box) builds `run10-benchmarks.json`; `publish_site.py` uploads it and the dashboard `index.html` to the teutonic-site bucket.

Published: https://teutonic.ai/ (strip at the top) and https://teutonic.ai/run10-benchmarks.json. The dashboard source as published is `website/run10_benchmarks/index.html`.

## Automatic publishing
The pod keeps no credentials. PM2 app `teutonic-run10-benchmarks-publisher` on the shared box runs `/workspace/teu109-holdout/sync_publish.py --loop`, pulls results every 2 minutes and republishes `run10-benchmarks.json` when they change. The dashboard reads that JSON, so new epochs appear without changing index.html.
