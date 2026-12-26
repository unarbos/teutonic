"""Shared constants for Mechanism 1 (see SPEC.md section 2)."""

TOKENIZER_REPO = "dendriteholdings/teutonic-II-110B-genesis"
TOKENIZER_REVISION = "8f971f030f5d801f812540007b396058f69cc08a"
VOCAB_SIZE = 152576
EOS_TOKEN_ID = 151645

# Public r2.dev URL of the teutonic-text corpus (fallback; r2.dev enforces HTTP 429 limits).
DATASET_MANIFEST_URL_R2_DEV = (
    "https://pub-41c7413282854bc5816ba78e1e21eec8.r2.dev/teutonic-text/manifest.json"
)
# Preferred: custom hostname text.teutonic.ai, a read-only streaming mirror of the same bytes.
DATASET_MANIFEST_URL_CUSTOM = "https://text.teutonic.ai/teutonic-text/manifest.json"
DATASET_MANIFEST_URL = DATASET_MANIFEST_URL_CUSTOM

DEFAULT_QUORUM_K = 16
ALLOWED_QUORUM_K = (8, 16, 32)  # any positive K is accepted; these are the planned settings

DEFAULT_LORA_RANK = 16
DEFAULT_LORA_ALPHA = 32
MAX_LORA_RANK = 256

# Legacy 7-module projection LoRA targets (format_version=1).
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Full-layer 2D LoRA targets (format_version=2): all 2D matrices including
# input/output embeddings and reinjection projections (when present).
FULL_LAYER_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "reinjection_proj",
    "embed_tokens",
    "lm_head",
)

# Prefix for direct additive parameter deltas (w_trained - w_base) stored inside
# adapter_model.safetensors alongside 2D LoRA (A, B) pairs. Covers all 1D
# RMSNorm weights, loop_adaln scales/shifts, prelude_reinjection_gate, and biases.
DELTA_KEY_PREFIX = "delta."

# Adapter schema version:
#   1 = legacy 7-module PEFT LoRA only
#   2 = unified full-layer 2D LoRA + direct additive deltas (100% parameter coverage)
ADAPTER_FORMAT_VERSION = 2
ADAPTER_TYPE_FULL_LAYER = "teutonic_full_layer_v2"

# Validation bounds for untrusted miner submissions.
MAX_ADAPTER_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB (fits r=256 bf16 full-layer adapters, ~3.2 GB)
MAX_DELTA_L2_NORM = 1e4
# Effective LoRA update Frobenius norm caps: ||(alpha/r) * B @ A||_F per layer and
# sqrt(sum ||dW_l||_F^2) total across all LoRA layers and additive delta.* tensors.
# Calibrated against Epochs 18-21 honest submissions (max honest ~233 layer / ~235 total;
# attackers ~29,408 layer / ~36,656 total), giving ~6.4x-8.5x headroom for honest miners.
MAX_LORA_LAYER_NORM = 1500.0
MAX_LORA_TOTAL_NORM = 2000.0
# Deprecated: magnitude-blind pairwise cosine screen removed from run-epoch to prevent DoS.
DEFAULT_OPPOSING_PAIR_COSINE_THRESHOLD = -0.5

# Default vLLM worker extension class for in-VRAM collective_rpc weight swapping.
VLLM_WEIGHT_SWAP_EXTENSION_CLS = (
    "teutonic_m1.eval_server.vllm_weight_swap.TeutonicWeightSwapExtension"
)

ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"

# 30-minute pipelined epoch defaults (Mechanism 1)
DEFAULT_WINDOW_MODE = "fixed-window"  # "fixed-window" or legacy "quorum"
DEFAULT_EPOCH_DURATION_BLOCKS = 150   # ~30 minutes at 12s/block
DEFAULT_EPOCH_DURATION_SECONDS = 1800
DEFAULT_EVAL_BUDGET_SECONDS = 1620    # ~27 minutes (3m headroom for merge + LoRA-chain publish)
DEFAULT_TARGET_COMMITMENTS = 8        # target ~8 verified commitments per 30m via Channel 1 burn curve
DEFAULT_WEIGHTS_WINDOW_EPOCHS = 10    # rolling 10-epoch average for set_weights
DEFAULT_WEIGHTS_INTERVAL_SECONDS = 3600
DEFAULT_WEIGHTS_INTERVAL_EPOCHS = 2

# Shadow-mode optimal merge + pay-on-merged (log/publish only; never changes live pay or merge).
# Toggle with env TEUTONIC_SHADOW_OPTIMAL_MERGE=0|1 (default 1 = log shadow artifacts).
SHADOW_OPTIMAL_MERGE_ENV = "TEUTONIC_SHADOW_OPTIMAL_MERGE"
DEFAULT_SHADOW_OPTIMAL_MERGE = True
DEFAULT_SHADOW_MERGE_STRENGTH = 1.0
DEFAULT_SHADOW_STRENGTH_GRID = (0.5, 1.0, 1.5)

# Submission privacy embargo + 2-step thin-QR SVD blended epoch LoRA publishing
DEFAULT_SUBMISSION_PRIVACY_EMBARGO_EPOCHS = 4
DEFAULT_BLENDED_LORA_RANK = 256
