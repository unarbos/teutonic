"""Protocol module (Module C): crypto, quorum, Shapley & Pure LOO+LCB scoring, deterministic merge."""

from teutonic_m1.protocol.crypto import (
    CryptoError,
    commitment_hash,
    decrypt_lora,
    encrypt_lora,
    generate_keypair,
    lora_weights_sha256,
)
from teutonic_m1.protocol.loo_lcb import (
    LooLcbEpochResult,
    LooLcbMinerResult,
    paired_doc_lcb,
    score_epoch_loo_lcb,
)
from teutonic_m1.protocol.merge import (
    canonical_json_dumps,
    checkpoint_sha256,
    merge_loras,
)
from teutonic_m1.protocol.quorum import MockLedger, QuorumError
from teutonic_m1.protocol.shapley import (
    ScreenConfig,
    fallback_build_coalition,
    inspect_adapter_weights,
    score_epoch,
)

__all__ = [
    "CryptoError",
    "LooLcbEpochResult",
    "LooLcbMinerResult",
    "MockLedger",
    "QuorumError",
    "ScreenConfig",
    "canonical_json_dumps",
    "checkpoint_sha256",
    "commitment_hash",
    "decrypt_lora",
    "encrypt_lora",
    "fallback_build_coalition",
    "generate_keypair",
    "inspect_adapter_weights",
    "lora_weights_sha256",
    "merge_loras",
    "paired_doc_lcb",
    "score_epoch",
    "score_epoch_loo_lcb",
]
