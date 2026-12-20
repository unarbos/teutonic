# teutonic-mech1

Teutonic Mechanism 1 (Bittensor SN3) — full-layer (100% parameter trainability) collaborative pretraining pipeline for `teutonic-looped-qwen-35b`.

## Architecture Highlights
- **100% Parameter Trainability (`teutonic_full_layer_v2`):**
  - Low-rank 2D LoRA pairs (`lora_A`, `lora_B`) on all 240 2D matrices (`q/k/v/o_proj`, `gate/up/down_proj` across 34 physical layers + `embed_tokens` + `lm_head`).
  - Direct additive deltas (`delta.<param_name>`, ~2.25 MB in bf16) on all 141 non-LoRA parameters (138 `RMSNorm` weights + `prelude_reinjection_gate`, `loop_adaln_scale`, `loop_adaln_shift`).
  - Strict validator schema + numerical checks in `teutonic_m1.protocol.adapter.validate_adapter`.
- **vLLM Dense (`enable_lora=False`) + In-VRAM `collective_rpc` Weight-Swap:**
  - Launch vLLM once per epoch in dense mode with `--weight-swap` (`VLLM_SERVER_DEV_MODE=1`, `--worker-extension-cls teutonic_m1.eval_server.vllm_weight_swap.TeutonicWeightSwapExtension`).
  - Keeps a read-only bf16 base shadow copy in HBM3e and swaps coalition weights in-VRAM via `POST /collective_rpc` + `POST /reset_prefix_cache` (~50–100 ms/swap), scoring at full dense throughput with bit-exact parity against `protocol/merge.py`.
- **Fast GPU FP32 Merge (`teutonic_m1.protocol.merge.merge_loras`):**
  - Merges both 2D LoRA pairs and additive deltas in canonical FP32 order on CUDA (with CPU fallback) into deterministic safetensors shards + canonical JSON manifest.

See [SPEC.md](SPEC.md) for the interface contract and [docs/llms.txt](docs/llms.txt) for the live miner/validator guide.
