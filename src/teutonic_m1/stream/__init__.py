"""Teutonic Mechanism 1 Async Streaming Protocol package."""

from teutonic_m1.stream.apply_loop import (
    StreamApplyEngine,
    init_stream_genesis,
    recover_master_state,
)
from teutonic_m1.stream.chain import (
    StreamChainClient,
    StreamChainCommitment,
    StreamCommitmentPayload,
    decode_stream_commitment_fields,
    encode_stream_commitment_payload,
    parse_block_stream_commitments,
)
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.dashboard import StreamDashboardPublisher, build_stream_dashboard
from teutonic_m1.stream.master import FP32MasterState, HashChainError, compute_head_hash
from teutonic_m1.stream.miner import StreamMiner
from teutonic_m1.stream.r2_stream import (
    StreamR2Client,
    StreamR2Publisher,
    build_stream_presigned_manifest,
    seal_stream_slots,
    unseal_stream_slots,
)
from teutonic_m1.stream.scorer import (
    PyTorchLoopedQwenEvaluator,
    StreamLossEvaluator,
    StreamScorerWorker,
    derive_stream_eval_seed,
)
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import (
    SingleSignerError,
    SingleSignerGuard,
    StreamWeightSetter,
    compute_decayed_scores,
    compute_stream_weights,
)
from teutonic_m1.stream.wire import (
    CanonicalSchema,
    TEUHeader,
    TEUValidationError,
    apply_teu_to_state,
    build_canonical_schema,
    compute_tensor_delta_norms,
    encode_sparse_delta,
    float32_to_hex,
    hex_to_float32,
    validate_teu_file,
)

__all__ = [
    "CanonicalSchema",
    "FP32MasterState",
    "HashChainError",
    "PyTorchLoopedQwenEvaluator",
    "SingleSignerError",
    "SingleSignerGuard",
    "StreamApplyEngine",
    "StreamChainClient",
    "StreamChainCommitment",
    "StreamCommitmentPayload",
    "StreamConfig",
    "StreamDashboardPublisher",
    "StreamLossEvaluator",
    "StreamMiner",
    "StreamR2Client",
    "StreamR2Publisher",
    "StreamScorerWorker",
    "StreamStateDB",
    "StreamWeightSetter",
    "TEUHeader",
    "TEUValidationError",
    "apply_teu_to_state",
    "build_canonical_schema",
    "build_stream_dashboard",
    "build_stream_presigned_manifest",
    "compute_decayed_scores",
    "compute_head_hash",
    "compute_stream_weights",
    "compute_tensor_delta_norms",
    "decode_stream_commitment_fields",
    "derive_stream_eval_seed",
    "encode_sparse_delta",
    "encode_stream_commitment_payload",
    "float32_to_hex",
    "hex_to_float32",
    "init_stream_genesis",
    "parse_block_stream_commitments",
    "recover_master_state",
    "seal_stream_slots",
    "unseal_stream_slots",
    "validate_teu_file",
]
