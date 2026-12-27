"""Configuration and constants for Teutonic Mechanism 1 Async Streaming Protocol."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

from teutonic_m1.chain.finney import (
    BURN_UID,
    DEFAULT_CHANNEL,
    DEFAULT_MECID,
    DEFAULT_NETUID,
    FINNEY_WS_URL,
)
from teutonic_m1.storage.r2 import (
    DEFAULT_R2_BUCKET,
    DEFAULT_R2_PUBLIC_URL,
    DEFAULT_R2_SUBMISSIONS_BUCKET,
)

# Genesis Epoch 0 checkpoint constants for teutonic-looped-qwen-35b
GENESIS_CHECKPOINT_PREFIX = "checkpoints/mech1/epoch_0000"
GENESIS_CHECKPOINT_SHA256 = (
    "51228ee73f3fad345d00e1e8d29fe71bd1afe0863f421e9520527089c2c9103a"
)

# Wire format (.teu) defaults
DEFAULT_CHUNK_SIZE = 4096
DEFAULT_TOP_K = 16
TEU_MAGIC = b"TEU1"
TEU_VERSION = 1
TEU_HEADER_SIZE = 128

# TEU2 byte-budget sparse update wire format defaults
TEU2_MAGIC = b"TEU2"
TEU2_VERSION = 2
TEU2_HEADER_SIZE = 64
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
TEU2_MAX_WINDOW_BYTES = 128 * 1024 * 1024  # 128 MiB (windowLog <= 27)
DEFAULT_MAX_UPDATE_BYTES = 4800 * 1024 * 1024  # 4800 MiB = 5,033,164,800 bytes (fits safely under R2 5 GiB single-PUT limit)
DEFAULT_MAX_DECOMPRESSED_BYTES_CAP = 20 * 1024 * 1024 * 1024  # 20 GiB (10x the original 2 GiB)
DEFAULT_MAX_TOTAL_ENTRIES = 8_053_063_680  # 2 * 3840 MiB (supports dense int4 5B-param fragments)
DEFAULT_SCORER_PATCH_CACHE_MAX_BYTES = 48 * 1024 * 1024 * 1024  # 48 GiB: fits one 10%-sparse 35B undo patch (~39.1 GiB) per scorer
DEFAULT_TEU2_DTYPE = "auto"
DEFAULT_ZSTD_LEVEL = 3
DEFAULT_TEU2_SCALE_BLOCK = 4096

TEU2_DTYPE_INT8 = 0
TEU2_DTYPE_FP16 = 1
TEU2_DTYPE_BF16 = 2
TEU2_DTYPE_INT8_BLOCK = 3
TEU2_DTYPE_INT4_BLOCK = 4
DEFAULT_TEU2_INT4_SCALE_BLOCK = 64
FRAGMENTS_VERSION = "fragments_v1"
DEFAULT_FRAGMENT_NORM_CAP_RATIO = 0.01

TEU2_INDEX_DENSE = 0
TEU2_INDEX_SPARSE_U16 = 1
TEU2_INDEX_SPARSE_U32 = 2
TEU2_INDEX_CHUNK_BITMAP = 3

# Run 5 full-model 10% sparse update policy defaults
SPARSE_FULL_MODEL_VERSION = "sparse_10pct_v1"
DEFAULT_SPARSE_CHUNK_SIZE = 4096
DEFAULT_SPARSE_MAX_K_PER_CHUNK = 408
DEFAULT_SPARSE_MIN_TENSOR_COVERAGE = 0.95


def default_max_decompressed_bytes(max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES) -> int:
    """Default streaming decompression limit: min(4 * max_update_bytes, 2 GiB)."""
    return min(4 * int(max_update_bytes), DEFAULT_MAX_DECOMPRESSED_BYTES_CAP)


# Expected 35B wire geometry
EXPECTED_35B_TENSORS = 381
EXPECTED_35B_PARAMS = 35_015_229_440
EXPECTED_35B_CHUNKS = 8_548_640
EXPECTED_35B_UPDATE_BYTES = 376_140_288

# Commitment payload prefix (distinct from legacy "m1:")
STREAM_COMMIT_PREFIX = "m1s:1:"

# Scoring & norm-cap defaults
DEFAULT_NORM_CAP_RATIO = 0.03
DEFAULT_NORM_CAP_FLOOR = 1.0
DEFAULT_HALF_LIFE_HOURS = 6.0  # legacy wall-clock half-life; no longer used for pay
# Fallback pay half-life (applied updates), used only when the chain burn config
# cannot be read and no last-known value is stored: 300 / (50 * log2(1.2)) = 22.8 -> 23.
DEFAULT_PAY_HALF_LIFE_UPDATES = 23.0
DEFAULT_LOOKBACK_HALF_LIVES = 16.0
DEFAULT_SEED_DELAY_BLOCKS = 2
DEFAULT_EVAL_SEQS = 64
DEFAULT_EVAL_SEQ_LEN = 2048
DEFAULT_NUM_SCORERS = 8

# Cadence & operational defaults
DEFAULT_FINALITY_LAG_BLOCKS = 1
DEFAULT_MIN_HOTKEY_SPACING_BLOCKS = 25
DEFAULT_CHECKPOINT_INTERVAL_SECONDS = 3600.0
DEFAULT_PRESIGNED_REFRESH_SECONDS = 900.0
DEFAULT_PRESIGNED_TTL_SECONDS = 7200
DEFAULT_PRESIGNED_SLOTS_PER_UID = 6
DEFAULT_DASHBOARD_INTERVAL_SECONDS = 15.0
DEFAULT_WEIGHTS_INTERVAL_SECONDS = 3600.0
DEFAULT_WEIGHTS_CLOSE_MARGIN_BLOCKS = 15
DEFAULT_WEIGHTS_ACCUM_INTERVAL_SECONDS = 15.0
DEFAULT_WEIGHTS_RETRY_SECONDS = 15.0
DEFAULT_CUTOVER_GUARD_BLOCKS = 600
DEFAULT_SIGNER_LEASE_TTL_SECONDS = 300.0
DEFAULT_MINER_INTERVAL_SECONDS = 300.0
DEFAULT_PREFETCH_WORKERS = 6



EVAL_POOL_DIR_ENV = "TEUTONIC_EVAL_POOL_DIR"


def resolve_eval_pool_dir(cfg_dir: Optional[Path] = None) -> Optional[Path]:
    """Resolve optional local eval pool directory (default: None / disabled)."""
    if cfg_dir is not None:
        return Path(cfg_dir)
    env_val = os.environ.get(EVAL_POOL_DIR_ENV, "").strip()
    if env_val:
        return Path(env_val)
    return None


@dataclass
class StreamConfig:
    """Runtime configuration for the async streaming validator, scorer, and miner."""

    # Model & wire format
    model_scale: str = "35b"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    k: int = DEFAULT_TOP_K
    max_update_bytes: int = DEFAULT_MAX_UPDATE_BYTES
    max_decompressed_bytes: Optional[int] = None
    max_total_entries: int = DEFAULT_MAX_TOTAL_ENTRIES

    # Chain
    ws_url: str = FINNEY_WS_URL
    netuid: int = DEFAULT_NETUID
    mecid: int = DEFAULT_MECID
    channel: int = DEFAULT_CHANNEL
    burn_uid: int = BURN_UID
    finality_lag_blocks: int = DEFAULT_FINALITY_LAG_BLOCKS
    min_blocks_between_commits: int = 0
    min_hotkey_spacing_blocks: int = DEFAULT_MIN_HOTKEY_SPACING_BLOCKS

    # Norm cap & fragments & checkpoints
    norm_cap_ratio: float = DEFAULT_NORM_CAP_RATIO
    norm_cap_floor: float = DEFAULT_NORM_CAP_FLOOR
    fragment_norm_cap_ratio: float = DEFAULT_FRAGMENT_NORM_CAP_RATIO
    fragment_enforce_block: Optional[int] = None
    fragments_version: str = FRAGMENTS_VERSION
    sparse_enforce_block: Optional[int] = None
    sparse_chunk_size: int = DEFAULT_SPARSE_CHUNK_SIZE
    sparse_max_k_per_chunk: int = DEFAULT_SPARSE_MAX_K_PER_CHUNK
    sparse_min_tensor_coverage: float = DEFAULT_SPARSE_MIN_TENSOR_COVERAGE
    active_run_id: str = "run-0002"
    breaking_change_at: Optional[str] = None
    checkpoint_interval_seconds: float = DEFAULT_CHECKPOINT_INTERVAL_SECONDS
    checkpoint_max_updates: Optional[int] = None
    max_shard_size: str = "5GB"

    # Scoring
    num_scorers: int = DEFAULT_NUM_SCORERS
    seed_delay_blocks: int = DEFAULT_SEED_DELAY_BLOCKS
    eval_seqs: int = DEFAULT_EVAL_SEQS
    eval_seq_len: int = DEFAULT_EVAL_SEQ_LEN
    half_life_hours: float = DEFAULT_HALF_LIFE_HOURS
    # None = derive from the live channel-1 commit-burn config (default); a value overrides it.
    pay_half_life_updates: Optional[float] = None
    lookback_half_lives: float = DEFAULT_LOOKBACK_HALF_LIVES
    max_refinement_batches: int = 0
    scorer_claim_lease_seconds: float = 300.0
    scorer_patch_cache_size: int = 16
    scorer_patch_cache_max_bytes: int = DEFAULT_SCORER_PATCH_CACHE_MAX_BYTES

    # Weights & safety
    weights_interval_seconds: float = DEFAULT_WEIGHTS_INTERVAL_SECONDS
    weights_close_margin_blocks: int = DEFAULT_WEIGHTS_CLOSE_MARGIN_BLOCKS
    weights_accum_interval_seconds: float = DEFAULT_WEIGHTS_ACCUM_INTERVAL_SECONDS
    use_mechanism_weights: bool = False
    version_key: int = 1
    enable_live_weights: bool = False
    confirm_cutover: bool = False
    cutover_guard_blocks: int = DEFAULT_CUTOVER_GUARD_BLOCKS
    force_takeover: bool = False
    signer_lease_ttl_seconds: float = DEFAULT_SIGNER_LEASE_TTL_SECONDS

    # R2 & dashboard
    r2_bucket: str = DEFAULT_R2_BUCKET
    r2_submissions_bucket: str = DEFAULT_R2_SUBMISSIONS_BUCKET
    r2_public_url: str = DEFAULT_R2_PUBLIC_URL
    presigned_refresh_seconds: float = DEFAULT_PRESIGNED_REFRESH_SECONDS
    presigned_ttl_seconds: int = DEFAULT_PRESIGNED_TTL_SECONDS
    presigned_slots_per_uid: int = DEFAULT_PRESIGNED_SLOTS_PER_UID
    dashboard_interval_seconds: float = DEFAULT_DASHBOARD_INTERVAL_SECONDS
    prefetch_workers: int = DEFAULT_PREFETCH_WORKERS

    # Local paths
    work_dir: Path = Path("runs/stream")
    genesis_checkpoint_prefix: str = GENESIS_CHECKPOINT_PREFIX
    genesis_checkpoint_sha256: str = GENESIS_CHECKPOINT_SHA256
    fp32_on_cpu: bool = True
    eval_pool_dir: Optional[Path] = None

    @property
    def effective_max_decompressed_bytes(self) -> int:
        if self.max_decompressed_bytes is not None:
            return int(self.max_decompressed_bytes)
        return default_max_decompressed_bytes(self.max_update_bytes)

    @property
    def state_db_path(self) -> Path:
        return self.work_dir / "stream_state.db"

    @property
    def staging_dir(self) -> Path:
        return self.work_dir / "staging"

    @property
    def updates_dir(self) -> Path:
        return self.work_dir / "updates"

    @property
    def checkpoints_dir(self) -> Path:
        return self.work_dir / "checkpoints"

    @property
    def log_path(self) -> Path:
        return self.work_dir / "log.jsonl"

    @property
    def scores_log_path(self) -> Path:
        return self.work_dir / "scores.jsonl"

    @property
    def score_batches_log_path(self) -> Path:
        return self.work_dir / "score_batches.jsonl"

    @property
    def skips_log_path(self) -> Path:
        return self.work_dir / "skips.jsonl"

    @property
    def signer_lock_path(self) -> Path:
        return self.work_dir / "signer.lock"

    def ensure_dirs(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.updates_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

