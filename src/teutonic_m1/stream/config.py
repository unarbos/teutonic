"""Configuration and constants for Teutonic Mechanism 1 Async Streaming Protocol."""

from __future__ import annotations

from dataclasses import dataclass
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

# Expected 35B wire geometry
EXPECTED_35B_TENSORS = 381
EXPECTED_35B_PARAMS = 35_015_229_440
EXPECTED_35B_CHUNKS = 8_548_640
EXPECTED_35B_UPDATE_BYTES = 376_140_288

# Commitment payload prefix (distinct from legacy "m1:")
STREAM_COMMIT_PREFIX = "m1s:1:"

# Scoring & norm-cap defaults
DEFAULT_NORM_CAP_RATIO = 1e-3
DEFAULT_NORM_CAP_FLOOR = 1.0
DEFAULT_HALF_LIFE_HOURS = 6.0  # legacy wall-clock half-life; no longer used for pay
# Fallback pay half-life (applied updates), used only when the chain burn config
# cannot be read and no last-known value is stored: 300 / (50 * log2(1.2)) = 22.8 -> 23.
DEFAULT_PAY_HALF_LIFE_UPDATES = 23.0
DEFAULT_LOOKBACK_HALF_LIVES = 16.0
DEFAULT_SEED_DELAY_BLOCKS = 2
DEFAULT_EVAL_SEQS = 32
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
DEFAULT_CUTOVER_GUARD_BLOCKS = 600
DEFAULT_SIGNER_LEASE_TTL_SECONDS = 300.0
DEFAULT_MINER_INTERVAL_SECONDS = 300.0
DEFAULT_PREFETCH_WORKERS = 6


@dataclass
class StreamConfig:
    """Runtime configuration for the async streaming validator, scorer, and miner."""

    # Model & wire format
    model_scale: str = "35b"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    k: int = DEFAULT_TOP_K

    # Chain
    ws_url: str = FINNEY_WS_URL
    netuid: int = DEFAULT_NETUID
    mecid: int = DEFAULT_MECID
    channel: int = DEFAULT_CHANNEL
    burn_uid: int = BURN_UID
    finality_lag_blocks: int = DEFAULT_FINALITY_LAG_BLOCKS
    min_blocks_between_commits: int = 0
    min_hotkey_spacing_blocks: int = DEFAULT_MIN_HOTKEY_SPACING_BLOCKS

    # Norm cap & checkpoints
    norm_cap_ratio: float = DEFAULT_NORM_CAP_RATIO
    norm_cap_floor: float = DEFAULT_NORM_CAP_FLOOR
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

    # Weights & safety
    weights_interval_seconds: float = DEFAULT_WEIGHTS_INTERVAL_SECONDS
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
