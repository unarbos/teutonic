"""Shared constants for Mechanism 1 (see SPEC.md section 2)."""

TOKENIZER_REPO = "dendriteholdings/teutonic-II-110B-genesis"
TOKENIZER_REVISION = "8f971f030f5d801f812540007b396058f69cc08a"
VOCAB_SIZE = 152576
EOS_TOKEN_ID = 151645

DATASET_MANIFEST_URL = (
    "https://pub-41c7413282854bc5816ba78e1e21eec8.r2.dev/teutonic-text/manifest.json"
)

DEFAULT_QUORUM_K = 16
ALLOWED_QUORUM_K = (8, 16, 32)  # any positive K is accepted; these are the planned settings

DEFAULT_LORA_RANK = 16
DEFAULT_LORA_ALPHA = 32
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
