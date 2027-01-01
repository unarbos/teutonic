#!/usr/bin/env bash
# Run the shared SN3 benchmark config (docs/benchmark_eval_config.yaml, lm-eval v0.4.13 @ ddd67220)
# against the local vLLM server on this benchmark box. Monitoring only; never used for rewards.
# usage: run_lmeval.sh <label e.g. e0030> <tokenizer_dir>
set -euo pipefail
LABEL="$1"; TOK="$2"
OUT=/root/bench/lmeval/$LABEL
mkdir -p "$OUT"
cd /root/bench
export HF_DATASETS_TRUST_REMOTE_CODE=0
export OPENAI_API_KEY=none
/root/bench/lmeval-venv/bin/lm_eval \
  --model local-completions \
  --model_args "model=teutonic-looped-qwen-35b,base_url=http://127.0.0.1:8099/v1/completions,tokenizer=$TOK,tokenizer_backend=huggingface,tokenized_requests=True,num_concurrent=8,max_retries=5,timeout=1200,max_length=8192" \
  --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,mmlu,mmlu_continuation,lambada_openai,wikitext \
  --batch_size 8 \
  --seed 0,1234,1234,1234 \
  --log_samples \
  --output_path "$OUT" \
  2>&1 | tee "$OUT/run.log"
