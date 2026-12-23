"""Protocol module (Module C): adapter contract, crypto, quorum, Shapley & Pure LOO+LCB scoring, deterministic merge."""

from teutonic_m1.protocol.adapter import (
    AdapterValidationResult,
    ParameterCoverageReport,
    ParsedAdapter,
    VllmParamSlice,
    classify_model_parameters,
    compute_lora_delta,
    is_allowed_delta_param_name,
    parse_adapter_dir,
    resolve_hf_param_to_vllm_slice,
    validate_adapter,
)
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
from teutonic_m1.protocol.direct_optimal_merge import (
    DirectOptimalEpochResult,
    DirectOptimalMinerResult,
    OptimalMergeOptimizationResult,
    SCORING_MODE_DIRECT_OPTIMAL_MERGE,
    optimize_merge_weights_direct,
    run_direct_optimal_merge_epoch,
    score_direct_optimal_merge,
)
from teutonic_m1.protocol.optimal_merge import (
    OptimalMergeResult,
    compare_live_vs_shadow,
    line_search_merge_strength,
    score_optimal_merge,
    shadow_optimal_merge_enabled,
)
from teutonic_m1.protocol.opposing_screen import (
    OpposingPairMatch,
    OpposingScreenResult,
    compute_effective_delta_inner_product,
    screen_opposing_pairs,
)
from teutonic_m1.protocol.quorum import MockLedger, QuorumError
from teutonic_m1.protocol.shapley import (
    ScreenConfig,
    fallback_build_coalition,
    inspect_adapter_weights,
    score_epoch,
)

__all__ = [
    "AdapterValidationResult",
    "CryptoError",
    "LooLcbEpochResult",
    "LooLcbMinerResult",
    "MockLedger",
    "OpposingPairMatch",
    "OpposingScreenResult",
    "OptimalMergeResult",
    "ParameterCoverageReport",
    "ParsedAdapter",
    "QuorumError",
    "ScreenConfig",
    "VllmParamSlice",
    "canonical_json_dumps",
    "checkpoint_sha256",
    "classify_model_parameters",
    "commitment_hash",
    "compare_live_vs_shadow",
    "compute_effective_delta_inner_product",
    "compute_lora_delta",
    "decrypt_lora",
    "encrypt_lora",
    "fallback_build_coalition",
    "generate_keypair",
    "inspect_adapter_weights",
    "is_allowed_delta_param_name",
    "line_search_merge_strength",
    "lora_weights_sha256",
    "merge_loras",
    "paired_doc_lcb",
    "parse_adapter_dir",
    "resolve_hf_param_to_vllm_slice",
    "score_epoch",
    "score_epoch_loo_lcb",
    "score_optimal_merge",
    "screen_opposing_pairs",
    "shadow_optimal_merge_enabled",
    "validate_adapter",
]
