# Teutonic Mechanism 1 — Async Streaming Validator & Reference Miner Specification

**Status:** Approved design (Jacob Steeves, 2026-12-26) — Ready for implementation  
**Target Repository:** `github.com/unarbos/teutonic`  
**Base Branch:** `mechanism-1`  
**Implementation Branch:** `async-stream` (branched off `mechanism-1`)  
**Package:** `src/teutonic_m1/`  

---

## 1. Executive Summary & Design Goals

This specification replaces Mechanism 1's batched 30-minute epochs, LoRA submissions, and combinatorial optimal-weight merge with an **asynchronous streaming training protocol**:

1. **No epochs, no merge optimization:** Miners continuously train locally and submit sparse parameter-space weight **deltas** (`W_trained - W_base`). They upload to R2 and publish an on-chain commitment on Bittensor finney SN3 (`netuid=3, channel=1`). Submissions become public immediately upon validation.
2. **Commitment burn paces volume:** SN3's existing on-chain `Commitments.CommitBurnConfig` burn curve paces submissions to roughly **1 update per miner every 5 minutes** (~2 updates/min at 10 miners, ~4 updates/min at 20 miners).
3. **Deterministic chunked top-k wire format (`.teu`):** Parameter-space chunked top-k (`chunk_size=4096`, `k=16`, 12-bit in-chunk indices, `int8` values, per-chunk `fp32` scale). Elementwise-only decode (`val * scale`) guarantees bit-exact determinism across every CPU and GPU. Fixed size of **376,140,288 bytes (~376.1 MB)** per update for the 35B model. No DCT on the wire (miners may use DCT, top-k, and error feedback locally).
4. **Fast serial apply loop, no pre-apply gate, no rollback:** Updates are ordered strictly by `(block_number, extrinsic_index)`, prefetched in parallel, norm-capped per tensor (with the exact scale factors recorded in the log), applied immediately to an `fp32` master copy (`W += scale * Δ`), and published to the ordered log. Bad updates simply cost the miner their commitment fee and negative score.
5. **Hourly bf16 checkpoints + exact replay:** Every ~1 hour, the master snaps cleanly to `bf16` (`W_bf16 = W_fp32.to(bf16); W_fp32 = W_bf16.to(fp32)`), publishes the full checkpoint to R2 in the background, and marks the checkpoint boundary in the log. Any miner or crashed validator syncing from `checkpoint_C + replay(C+1..N)` reproduces the live `fp32` master **bit-for-bit**.
6. **Detached 8-GPU scoring:** 8 independent GPU workers (8×B300, 288 GB VRAM each) trail behind the apply loop without ever blocking training. Worker `g` scores updates `(seq - 1) % 8 == g` using paired loss difference `Δ_i = loss(head_{i-1}) - loss(head_i)` on the exact same unpredictable public-corpus tokens (seed derived from commitment + a later block hash).
7. **Decaying-sum payout:** Each miner's score is `S_m = Σ Δ_i · 2^{-(N - n_i)/H_u}` with half-life `H_u` = one hour of target submissions, `H_u = round(300 / (half_life_blocks · log2(increase_mult)))` from the live channel-1 commit-burn config (23 applied updates at `half_life = 50` blocks, `increase_mult = 1.2`) (`N` = applied-update count at the current head, `n_i` = applied-update count at update `i`; `type: reset` entries do not count). Negative `Δ_i` count against `S_m`. Tempo weights are `w_m = max(S_m, 0) / Σ_k max(S_k, 0)`, burning 100% to UID 0 if no miner is positive. Existing on-chain miner emission share / burn split is preserved unchanged.
8. **Fresh genesis start:** Training reinitializes from the original Epoch 0 initialization of `teutonic-looped-qwen-35b` (`checkpoints/mech1/epoch_0000`, `checkpoint_sha256 = 51228ee73f3fad345d00e1e8d29fe71bd1afe0863f421e9520527089c2c9103a`).

---

## 2. Model Geometry & Bandwidth Budget

### 2.1 Canonical Model Parameters (`teutonic-looped-qwen-35b`)
Defined by `teutonic_m1.model.config.get_config("35b")` and `teutonic_m1.model.init_checkpoint._iter_parameter_specs(config)`:
- Architecture: 2 prelude + 30 core (×2 loops = 60 effective) + 2 coda = **34 physical / 64 effective layers**.
- Dimensions: `vocab_size=152576`, `hidden_size=8192`, `intermediate_size=32768`, `num_attention_heads=64`, `num_key_value_heads=8`, `head_dim=128`, `tie_word_embeddings=False`, `sandwich_norm=True`, `prelude_reinjection=True`, `loop_modulation="adaln"`.
- Canonical tensor count: **381 tensors**.
- Exact physical parameter count: **35,015,229,440** parameters.
- **Exact chunk alignment:** Every single one of the 381 tensors has an element count evenly divisible by `4096`.
  - Total chunks at `chunk_size = 4096`: **8,548,640 chunks**.
  - Active density at `k = 16 / 4096`: **0.390625%** (136,778,240 non-zero entries per update).

### 2.2 Wire Size & Network Bandwidth
| Metric | Value (`35b`, `chunk_size=4096`, `k=16`, `int8`) |
|---|---|
| Per-chunk layout | 4 B (`fp32` scale) + 24 B (16 × 12-bit packed indices) + 16 B (16 × `int8` values) = **44 bytes** |
| Binary header | **128 bytes** |
| Exact file size per update | `128 + 8,548,640 × 44` = **376,140,288 bytes (376.14 MB / 358.72 MiB)** |
| Downstream per miner @ 10 miners (2 updates/min) | **100.3 Mbps** (12.54 MB/s) |
| Downstream per miner @ 20 miners (4 updates/min) | **200.6 Mbps** (25.08 MB/s) |
| Validator ingress @ 20 miners (4 updates/min) | **200.6 Mbps** (from private R2; egress to miners served by R2 CDN) |
| Hourly full checkpoint (bf16) | **~70.0 GB** (14 safetensors shards, background upload) |

---

## 3. Binary Wire Format (`.teu` — Chunked Top-K Sparse Delta)

Module: `src/teutonic_m1/stream/wire.py`

### 3.1 Canonical Tensor Schema
The schema is strictly ordered by `list(_iter_parameter_specs(model_config))`, yielding `[(name, tuple(shape)), ...]` (381 entries for `35b`, matching `LoopedQwenForCausalLM.state_dict()` keys).
- `model_schema_sha256` = `SHA256(json.dumps([[name, list(shape)] for name, shape in specs], separators=(",", ":")).encode("utf-8"))` (32 raw bytes in header).
- Each tensor is flattened in C-contiguous (row-major) order and partitioned into `n_chunks = ceil(numel / chunk_size)` chunks.
- For `35b`, all chunks have full length `4096`. For `tiny` scale (used in CPU tests), the final chunk of a small 1D tensor has `chunk_len = numel - (n_chunks - 1) * chunk_size < 4096`.

### 3.2 File Layout (Little-Endian)
1. **Header (128 bytes, `struct` format `"<4sHHIHHQ32sQ64s"`):**
   - `magic`: `b"TEU1"` (4 bytes)
   - `version`: `uint16 = 1` (2 bytes)
   - `flags`: `uint16 = 0` (2 bytes, reserved)
   - `chunk_size`: `uint32 = 4096` (4 bytes, must be `1 <= chunk_size <= 4096` so indices fit in 12 bits)
   - `k`: `uint16 = 16` (2 bytes, must be even and `2 <= k <= chunk_size`, so `12 * k / 8` is an exact integer)
   - `num_tensors`: `uint16` (2 bytes; 381 for `35b`)
   - `total_chunks`: `uint64` (8 bytes; 8,548,640 for `35b`)
   - `model_schema_sha256`: `bytes[32]` (32 bytes)
   - `base_head_seq`: `uint64` (8 bytes; informational hint of which head the miner trained from)
   - `reserved`: `bytes[64]` (64 zero bytes)
2. **Body (`total_chunks × bytes_per_chunk` bytes, contiguous in canonical tensor order):**
   - `bytes_per_chunk = 4 + (k * 12) // 8 + k` (44 bytes for `k=16`).
   - Within each chunk:
     - `scale`: `float32` LE (4 bytes). Must be finite and `>= 0.0`.
     - `packed_indices`: `(k * 12) // 8` bytes. Pairs of 12-bit unsigned ints `(i0, i1)` packed into 3 bytes LE:
       - `b0 = i0 & 0xFF`
       - `b1 = ((i0 >> 8) & 0x0F) | ((i1 & 0x0F) << 4)`
       - `b2 = (i1 >> 4) & 0xFF`
     - `values`: `k` signed `int8` bytes (`-127 .. +127`; `-128` is accepted on decode as `-128.0` or rejected — **spec choice: reject `-128` during encode, accept all `int8` `-128..127` on decode** so decoders have no extra branch).

### 3.3 Encoding Algorithm (Reference Miner / `encode_sparse_delta`)
For each tensor `Δ_t` (cast to `float32`, flattened, padded with zeros to `n_chunks * chunk_size` if needed):
1. Reshape to `[n_chunks, chunk_size]`.
2. For each chunk, select the top-`k` positions by `abs(x)` (for partial chunks with `chunk_len < chunk_size`, mask positions `>= chunk_len` to `-inf` before top-k; if `chunk_len < k`, fill remaining slots with `index=0, value=0`).
3. **Sort the selected active indices in strictly ascending order** within each chunk.
4. Compute `max_abs = max(|x_selected|)`.
   - If `max_abs == 0` or non-finite: set `scale = float32(0.0)`, `values = zeros(k, int8)`, `indices = arange(min(k, chunk_len))` (padded with 0).
   - Otherwise: `scale = float32(max_abs / 127.0)`, `q = round(x_selected / scale).clamp(-127, 127).to(int8)`.
5. Pack into the fixed binary format.
6. Optional error-feedback helper: return `reconstructed_delta_fp32` (using the exact decode formula below) so the miner computes `error_buf = full_delta - reconstructed_delta_fp32`.

### 3.4 Validation Rules (`validate_teu_file`)
Reject (do not apply) if ANY check fails:
1. Exact file size `== 128 + expected_total_chunks * expected_bytes_per_chunk`.
2. `magic == b"TEU1"`, `version == 1`, `flags == 0`.
3. `chunk_size`, `k`, `num_tensors`, `total_chunks`, and `model_schema_sha256` match the active model config.
4. Every chunk's `scale` is finite (`np.isfinite(scale)`) and `scale >= 0.0`.
5. Every chunk's active indices (slots where `value != 0`) satisfy `0 <= idx < chunk_len` and are **strictly unique** within the chunk (when `scale > 0`, checking `indices[:, 1:] > indices[:, :-1]` for all `k` slots on full chunks is an `O(total_chunks * k)` vectorized NumPy check taking <100 ms!).

### 3.5 Deterministic Decode & Apply (`apply_teu_to_state`)
Bit-exact rule (identical on CPU NumPy/PyTorch and CUDA PyTorch):
- For each tensor `t` with recorded `tensor_scale_t: float32` (default `1.0`):
  - For each chunk `c`, for each entry `j in 0..k-1`:
    - `pos = c * chunk_size + uint32(idx[c, j])`
    - `raw_val = float32(int8_val[c, j]) * float32(chunk_scale[c])`
    - `scaled_val = float32(raw_val) * float32(tensor_scale_t)`
    - `W_fp32[pos] = float32(W_fp32[pos] + scaled_val)`
- Because active indices within every chunk are strictly unique and chunks are disjoint, every `pos` is written at most once per update! Therefore scatter-add has **zero race conditions and zero summation-order dependence** — `W_fp32` is bit-for-bit identical across single-threaded CPU, multi-threaded CPU, and CUDA!
- Implementation note for 35B speed: decode and apply tensor-by-tensor using memory-mapped (`mmap`) reads of the `.teu` file so peak extra RAM is only ~1 tensor (~500 MB), not the whole file. On a multi-core CPU, applying all 381 tensors takes ~0.5–1.5s; on GPU, <50ms.

---

### 3.6 TEU2 — Byte-Budget Sparse Update Wire Format (`.teu`, v2)

Modules: `src/teutonic_m1/stream/teu2.py`, version-dispatching wrappers in `src/teutonic_m1/stream/wire.py`.

TEU2 replaces TEU1's fixed per-chunk sparsity with a flexible byte-budget sparse/dense signed diff format. Miners choose which tensors, positions, sparsity pattern, value precision (`int8`, `fp16`, `bf16`, or sub-block `int8`), and dense vs sparse per tensor, subject only to the compressed byte budget and structural limits. TEU1 remains accepted unchanged.

#### 3.6.1 Version Dispatch
- Leading 4 bytes == `b"TEU1"`: TEU1 path, validation, decode, zero-skipping, and norm math unchanged.
- Leading 4 bytes == `28 B5 2F FD` (zstd magic): TEU2 path (bounded streaming decompression, inner magic `b"TEU2"`, version `2`).
- Anything else: rejected (`TEUValidationError`).

#### 3.6.2 Container (RFC 8878 Single Zstd Frame)
The uploaded TEU2 file is **exactly ONE zstd frame** whose decompressed payload is:

```
[64-byte TEU2 header][section 0][section 1]...[section S-1]
```

Container & zstd hardening rules:
- No bytes before or after the frame (reject concatenated frames, trailing data, and skippable frames anywhere).
- The frame MUST NOT reference a dictionary (`Dictionary_ID == 0` / absent).
- `Window_Size <= 128 MiB` (`windowLog <= 27`; encoders must not use `--long`).
- Frame content size MAY be omitted; decoders enforce `max_decompressed_bytes` incrementally while streaming and reject immediately if declared content size or streamed output exceeds the limit.
- Decompressed payloads are streamed to an unlinked temp file and read via `mmap` (never held in full in parallel prefetch worker RAM).

#### 3.6.3 Header (64 bytes, little-endian, `struct` format `"<4sHHIIQ32sQ"`)
| Offset | Size | Field | Value |
|---|---|---|---|
| 0 | 4 | `magic` | `b"TEU2"` |
| 4 | 2 | `version` | `uint16 = 2` |
| 6 | 2 | `flags` | `uint16 = 0` (reserved; nonzero rejected) |
| 8 | 4 | `num_tensors` | `uint32`, canonical tensor count (381 for `35b`) |
| 12 | 4 | `num_sections` | `uint32`, `S` (`0 <= S <= num_tensors`; `S == 0` is a valid no-op update) |
| 16 | 8 | `total_entries` | `uint64`, sum of `n_entries` over all sections (dense counts `numel`) |
| 24 | 32 | `model_schema_sha256` | same SHA-256 definition as TEU1 |
| 56 | 8 | `base_head_seq` | `uint64`, informational hint |

#### 3.6.4 Section (repeated `S` times in strictly increasing `tensor_id` order)
| Size | Field | Description |
|---|---|---|
| 4 | `tensor_id` | `uint32` (`0 <= tensor_id < num_tensors`, strictly increasing) |
| 1 | `dtype` | `uint8`: `0` = `int8` + per-section `fp32` scale; `1` = `fp16` (IEEE binary16 LE); `2` = `bf16` (LE); `3` = `int8` + per-sub-block `fp32` scales |
| 1 | `index_mode` | `uint8`: `0` = dense (all `0..numel-1`, no index bytes); `1` = sparse `uint16` LE gaps; `2` = sparse `uint32` LE gaps |
| 2 | `reserved` | `uint16 = 0` (nonzero rejected) |
| 8 | `n_entries` | `uint64` (`>= 1`; `<= numel`; for dense must equal `numel`) |
| 4 | `scale_block` | `uint32` (**only if `dtype == 3`**): entries per sub-block scale, `>= 1` (`scale_block > n_entries` is valid -> 1 scale) |
| `4` or `4 * n_scales` | `scales` | `fp32` LE (`dtype == 0`: 1 scale; `dtype == 3`: `ceil(n_entries / scale_block)` scales; `dtype 1/2`: none). Must be finite with sign bit 0 (`+0.0` valid; negative and `-0.0` rejected). Sub-block scale `j` applies to section entries `[j*scale_block, (j+1)*scale_block)` in entry order. |
| var | `indices` | **sparse only**: `n_entries` fixed-width LE unsigned gaps (`u16` for mode 1, `u32` for mode 2). `idx_0 = g_0`; `idx_i = idx_{i-1} + g_i` accumulated in `uint64`; require `g_i >= 1` for `i >= 1` and `idx_{n-1} < numel`. Encoders should pick `u16` when every gap `<= 65535`, else `u32`. |
| var | `values` | `n_entries ×` (1 byte `int8` including `-128`, or 2 bytes `fp16`/`bf16`). |

#### 3.6.5 Limits
- `max_update_bytes` (default `3840 MiB = 4,026,531,840` bytes): compressed TEU2 size must be `<= max_update_bytes`. Download and presigned manifest `max_bytes` use `max(TEU1 expected_file_size, max_update_bytes)`.
- `max_decompressed_bytes` (default `min(4 * max_update_bytes, 20 GiB)`): streaming decompression abort cap.
- `max_total_entries` (default `2,684,354,560`): header `total_entries` and actual sum of `n_entries` must be `<= max_total_entries` (and `<= decompressed_body_bytes`).
- Large sections are validated, normed, and applied in bounded chunks (`8,388,608` entries). Scorer patch cache is additionally bounded by `scorer_patch_cache_max_bytes` (default `8 GiB`, evicting oldest first).

#### 3.6.6 Deterministic Decode & Validation Rules
- Arithmetic: **IEEE-754 binary32, round-to-nearest-even, subnormals preserved (no FTZ/DAZ)**.
- Per entry: `int8` -> `float32(int8_val) * float32(scale)`; `fp16` -> `float32(fp16_val)`; `bf16` -> `uint32(bits) << 16` viewed as `float32`; if `tensor_scale != 1.0`: `v = float32(v * float32(tensor_scale))`; `W[idx] = float32(W[idx] + v)`.
- **Zero-valued entries are always applied** (including `+0.0` and `-0.0`; unlike TEU1, TEU2 does not skip zeros, because `(-0.0) + (+0.0) = +0.0` can affect bf16 checkpoint bytes).
- TEU2 tensor delta norm is the `fp64` L2 norm of the decoded pre-cap `fp32` values (`TEU1` norm math is unchanged).
- Reject (`TEUValidationError`, logged as `invalid_teu:<msg>`) on any violation of: compressed/decompressed/entry limits; zstd dictionary/window/skippable/concatenated/trailing/truncated/corrupt frame; header magic/version/flags/`num_tensors`/`model_schema_sha256`/`num_sections > num_tensors`; `tensor_id` out of range or not strictly increasing; unknown `dtype`/`index_mode`; nonzero `reserved`; `n_entries == 0`, `> numel`, or dense `!= numel`; `dtype == 3` with `scale_block == 0`; non-finite or sign-bit-set (`< 0` or `-0.0`) scale; sparse gap `0` after first index or `idx >= numel`; any decoded `NaN`/`Inf` (including `int8 * scale` overflow); `sum(n_entries) != total_entries`; truncated or leftover bytes.

---

## 4. On-Chain Commitments & Burn Rate Control

Module: `src/teutonic_m1/stream/chain.py` (extends `teutonic_m1.chain.finney.FinneyChainLedger`)

### 4.1 Commitment Payload Format
Reuses SN3 finney `Commitments.set_commitment_to` on `netuid=3, mecid=0, channel=1`, splitting UTF-8 bytes across up to 3 `RawN` fields (<= 128 bytes each, 384 bytes max):
- Format: `m1s:1:<sha256_hex_64>:<object_key>`
  - Example: `m1s:1:a3f9...c812:submissions/stream/20261226T1800Z_u0042_s01_9f2a.teu` (~130 bytes, 2 fields).
- Distinct prefix `m1s:1:` cleanly separates async streaming submissions from legacy epoch `m1:<epoch>:` commitments on the same channel.
- Decoder `decode_stream_commitment_fields(fields)` returns `StreamCommitmentPayload(version, sha256_hex, object_key, raw_text)` or `None`.

### 4.2 Exact Block & Extrinsic-Index Ordering (Chain Watcher)
Unlike the epoch validator (which polled `ChannelCommitmentOf` storage once per epoch), the async streaming validator **scans blocks sequentially** from `last_scanned_block + 1` to `finalized_block` (or `best_block - finality_lag`, default `finality_lag = 1` block for fast finality safety):
1. For each block `b`, fetch block hash, block timestamp (from `Timestamp.Now` extrinsic or UTC wall time fallback), extrinsics, and events (`substrate.get_block(block_hash)` + `substrate.get_events(block_hash)`).
2. Identify every extrinsic `idx` that succeeded (`System.ExtrinsicSuccess` event for `extrinsic_idx == idx`) AND called `Commitments.set_commitment_to` (or wrapped in `Utility.batch`/`Proxy` if applicable — decode direct calls first) with `netuid == 3` and `channel == 1`.
3. Decode `info.fields` with `decode_stream_commitment_fields`. Ignore non-`m1s:1:` commitments.
4. Resolve `hotkey` to `uid` via the cached metagraph snapshot (refreshing metagraph when an unknown hotkey appears or every ~25 blocks). Ignore unregistered hotkeys.
5. Record each valid commitment in SQLite `stream_commitments` with primary key `(block_number, extrinsic_index)`.
6. Persist `last_scanned_block = b` atomically in SQLite. Across restarts, scanning resumes from `last_scanned_block + 1` so **zero submissions are ever missed or reordered**.

### 4.3 Commitment Fee / Burn Hyperparameters (~1 Submission / Miner / 5 Minutes)
SN3 enforces per-commitment cost on-chain via `Commitments.CommitBurnConfig(netuid=3, channel=1)`:
- Parameters: `enabled: bool`, `burn_rao: int`, `min_burn_rao: int`, `max_burn_rao: int`, `half_life: int` (blocks).
- Mechanism: Each `set_commitment_to` burns the current `burn_rao` TAO and steps the burn upward; between commits, `burn_rao` decays exponentially toward `min_burn_rao` with half-life `half_life` blocks (12 s/block).
- **Target cadence:** 1 submission per miner every 5 minutes = **25 blocks/miner**.
  - With 10–20 active miners, aggregate submission rate is **2–4 updates/min** (0.4–0.8 updates/block).
  - Recommended starting `CommitBurnConfig` on SN3 Channel 1:
    - `half_life = 25` blocks (~5 minutes)
    - `min_burn_rao` tuned to ~`0.01–0.05 TAO` (vs legacy 0.20 TAO for 30-min epochs; exact value calibrated against live SN3 alpha emission per 5 min so rational miners submit every ~5 min).
    - `max_burn_rao = 5_000_000_000` (5.0 TAO spike ceiling).
  - Miner CLI sets `max_burn = int(current_burn_rao * 1.25) + 10_000_000` (or user's `--max-burn-tao` cap) to prevent slippage failures.
  - **Deterministic per-hotkey commit spacing (`--min-hotkey-spacing-blocks`, default `25` blocks / ~5 minutes):**
    - When processing commitments in strict `(block_number, extrinsic_index)` order, any commitment whose `block_number - prev_applied_block < min_hotkey_spacing_blocks` (where `prev_applied_block` is that same hotkey's most recently **applied** update block) is skipped.
    - Skipped commitments are never downloaded, never applied, receive no head `seq`, and are never scored. If an earlier commitment is rejected (bad SHA-256 or invalid `.teu`), it does not advance `prev_applied_block`.
    - Every skip is recorded publicly and deterministically in SQLite (`stream_skips`), appended to `stream/skips.jsonl`, and published in `mech1-dashboard.json` under `skipped` (with `uid`, `hotkey`, `block`, `extrinsic_index`, `reason: "hotkey_spacing"`, and `prev_applied_block`).
    - Setting `--min-hotkey-spacing-blocks 0` disables the rule.

---

## 5. R2 Storage Layout & Presigned Upload Flow

Module: `src/teutonic_m1/stream/r2_stream.py` (extends `teutonic_m1.storage.r2`)

### 5.1 Buckets
- **Private submissions bucket:** `teutonic-mech1-submissions` (miners write via Ed25519-sealed presigned PUT URLs; validator reads with S3 creds).
- **Public model & stream bucket:** `teutonic-mech1` (`https://data.teutonic.ai`).
- **Site / dashboard bucket:** `teutonic-site` (ONLY `mech1-dashboard.json` is written; `PROTECTED_SITE_KEYS` guard preserved).

### 5.2 Key Layout
| Bucket | Key | Writer | Description |
|---|---|---|---|
| `teutonic-mech1` | `stream/presigned/manifest.json` | Validator (every 15m) | Rolling per-UID SealedBox-encrypted pools of 6 presigned PUT URLs (2h TTL, `max_bytes=4026531840`) |
| `teutonic-mech1-submissions` | `submissions/stream/<ts>_u<uid:04d>_s<slot:02d>_<nonce>.teu` | Miner (via PUT) | Raw uploaded `.teu` delta |
| `teutonic-mech1` | `stream/updates/<seq:08d>_<sha256_16>.teu` | Validator (immediate) | Publicly readable verified `.teu` delta |
| `teutonic-mech1` | `stream/log.jsonl` | Validator (every apply) | Append-only JSONL ordered update log (one line per `seq >= 1`, plus genesis line `seq == 0`) |
| `teutonic-mech1` | `stream/log_head.json` | Validator (every apply) | Small JSON pointer: `head_seq`, `head_hash`, `latest_checkpoint_seq`, `updated_at_utc` |
| `teutonic-mech1` | `stream/checkpoints/seq_<seq:08d>/` | Validator (hourly, bg) | Full `bf16` safetensors checkpoint shards + `checkpoint_manifest.json` |
| `teutonic-mech1` | `stream/checkpoints/latest.json` | Validator (hourly, bg) | Pointer to latest full checkpoint (`seq`, `checkpoint_sha256`, `prefix`, `head_hash`) |
| `teutonic-mech1` | `stream/scores.jsonl` | Scorers (as scored/refined) | Latest aggregated paired evaluation score `Δ_i` per `seq` (one line per seq) |
| `teutonic-mech1` | `stream/score_batches.jsonl` | Scorers (as scored/refined) | Append-only JSONL of every per-batch evaluation `(seq, batch_idx)` for full reproducibility |
| `teutonic-mech1` | `stream/signer_lease.json` | Validator (on start/hb) | Active signer heartbeat for single-signer safety |
| `teutonic-mech1` | `stream/weights_window.json` | Validator (every tick/15s) | Live tempo-integrated weights accumulator state (`tempo_start_block`, `tempo_end_block`, `blocks_covered`, `average_shares`) |
| `teutonic-site` | `mech1-dashboard.json` | Validator (every 15s) | Live streaming dashboard JSON (schema v3) |

### 5.3 Rolling Presigned URL Refresh
- Background thread refreshes `stream/presigned/manifest.json` every 15 minutes (and whenever metagraph changes).
- For each registered UID, seals a JSON payload with `teutonic_m1.crypto.presigned.seal_for_ss58` containing `slots: [{slot, put_url, object_key, expires_at, max_bytes}, ...]` (6 slots per UID, 2-hour TTL).
- Miners decrypt with their Ed25519 hotkey, track used `object_key`s locally, pick a fresh slot with `>= 15m` remaining TTL, HTTP PUT the `.teu` file, and commit on-chain.

---

## 6. Validator Architecture: Apply Loop, Norm Cap, Checkpoints & Hash Chain

Modules:
- `src/teutonic_m1/stream/state_db.py` (SQLite WAL state store)
- `src/teutonic_m1/stream/master.py` (`fp32` master state, norm cap, hash chain, checkpoint writer)
- `src/teutonic_m1/stream/apply_loop.py` (chain watcher + parallel prefetcher + serial applier)

### 6.1 Parallel Download Prefetcher
- As `stream_commitments` receives new rows in `(block_number, extrinsic_index)` order, a `ThreadPoolExecutor(max_workers=6)` downloads each submission from `teutonic-mech1-submissions` to `<work_dir>/staging/<block>_<ext_idx>.teu`, verifies:
  1. `SHA256(file) == commitment.sha256_hex`
  2. `validate_update_file(path, model_config)` passes (dispatches TEU1 or TEU2 by magic)
- Download/validation failures are marked `status="rejected"` with `reject_reason` in SQLite (retried up to 3 times on transient HTTP/S3 errors before marking rejected).

### 6.2 Serial Apply Worker (Never Blocked by Scoring)
Processes ready commitments strictly in `(block_number, extrinsic_index)` order:
1. **Skip rejected:** If the next commitment in order is `rejected`, advance cursor without incrementing `head_seq`.
2. **Assign sequence number:** `seq = head_seq + 1`.
3. **Compute per-tensor norm cap:**
   - Configurable `norm_cap_ratio = 1e-2` (`--norm-cap-ratio`), `norm_cap_floor = 1.0` (`--norm-cap-floor`).
   - For each tensor `t` in canonical order:
     - Compute `delta_norm = sqrt(sum((float64(int8_val) * float64(chunk_scale))^2))` over the sparse entries of tensor `t`.
     - Compute `w_norm = ||W_fp32[t]||_2` (in `float64`).
     - `effective_w_norm = max(w_norm, norm_cap_floor)` (ensures zero-initialized tensors like `loop_adaln_scale`/`shift` are not permanently frozen at 0).
     - `cap = norm_cap_ratio * effective_w_norm`.
     - If `delta_norm > cap`: `scale_t = float32(cap / delta_norm)`, else `scale_t = float32(1.0)`.
   - Record `tensor_scales`: a compact dict `{str(tensor_idx): float32_to_hex(scale_t)}` containing ONLY tensors where `scale_t != 1.0` (using exact 8-char IEEE-754 big-endian hex `struct.pack(">f", scale_t).hex()` so JSON serialization is 100% bit-exact!).
4. **Apply in-place to `fp32` master:**
   - `W_fp32[t] += float32(scale_t) * (float32(int8_val) * float32(chunk_scale))` using `apply_teu_to_state`.
5. **Hourly checkpoint snap (deterministic boundary):**
   - If `(now - last_checkpoint_time) >= checkpoint_interval_seconds` (default 3600s, configurable) OR `(seq - last_checkpoint_seq) >= checkpoint_max_updates` (optional):
     - Set `checkpoint_snap = True`.
     - Snap master in-place: for each tensor `t`, `W_bf16[t] = W_fp32[t].to(torch.bfloat16)` and `W_fp32[t] = W_bf16[t].to(torch.float32)`.
     - Hand the immutable `W_bf16` snapshot (written to local NVMe `<work_dir>/checkpoints/seq_<seq:08d>/` as 14 safetensors shards + `checkpoint_manifest.json`) to a background uploader thread that uploads to R2 and updates `stream/checkpoints/latest.json`.
   - Otherwise `checkpoint_snap = False`.
   - **Why snap `W_fp32` at the checkpoint boundary?** Because miners and crash recovery load the `bf16` checkpoint and cast to `fp32` before replaying `seq > checkpoint_seq`. Snapping at the boundary guarantees **100% bit-exact equality** between the live master, crash recovery, all 8 GPU scorers, and every syncing miner!
6. **Hash chain:**
   - `scales_canonical = json.dumps(tensor_scales, sort_keys=True, separators=(",", ":")).encode("utf-8")`
   - `head_hash_i = SHA256(bytes.fromhex(head_hash_{i-1}) + bytes.fromhex(update_sha256) + scales_canonical + (b"\x01" if checkpoint_snap else b"\x00")).hexdigest()`
   - Genesis `seq = 0`: `head_hash_0 = epoch0_checkpoint_sha256`.
7. **Publish immediately:**
   - Upload verified `.teu` to public R2 at `stream/updates/<seq:08d>_<sha256_16>.teu` (async/concurrent upload queue with ordered log publish so public log never references an un-uploaded file).
   - Append log entry to local `log.jsonl` + SQLite `stream_updates`, upload `stream/log.jsonl` and `stream/log_head.json` to R2.
   - Move staged `.teu` to local archive `<work_dir>/updates/<seq:08d>_<sha256_16>.teu` (pruning files older than `last_checkpoint_seq - 2` checkpoints once all 8 scorers have passed them).

### 6.3 Update Log Schema (`stream/log.jsonl`)
Line 0 (genesis):
```json
{"seq":0,"kind":"genesis","head_hash":"51228ee73f3fad345d00e1e8d29fe71bd1afe0863f421e9520527089c2c9103a","checkpoint_prefix":"checkpoints/mech1/epoch_0000","checkpoint_sha256":"51228ee73f3fad345d00e1e8d29fe71bd1afe0863f421e9520527089c2c9103a","model_scale":"35b","chunk_size":4096,"k":16,"created_at_utc":"2026-12-26T18:00:00Z"}
```
Each subsequent line (`seq >= 1`):
```json
{
  "seq": 1,
  "kind": "update",
  "prev_head_hash": "51228ee7...",
  "head_hash": "9c41e0ab...",
  "uid": 42,
  "hotkey": "5F...",
  "block_number": 7123456,
  "extrinsic_index": 3,
  "commit_timestamp_utc": "2026-12-26T18:05:12Z",
  "update_sha256": "a3f9...",
  "public_key": "stream/updates/00000001_a3f9...teu",
  "base_head_seq": 0,
  "norm_cap_ratio": 0.01,
  "tensor_scales_hex": {"12": "3f4ccccd"},
  "norm_capped_count": 1,
  "checkpoint_snap": false,
  "applied_at_utc": "2026-12-26T18:05:18Z"
}
```

### 6.4 Crash Recovery
On startup:
1. Read SQLite `stream_updates` and locate the latest completed local (or R2) checkpoint `C`.
2. Load `checkpoint_C` safetensors into `W_fp32`.
3. Replay all log entries `seq = C+1 .. head_seq` using their recorded `tensor_scales_hex` and `checkpoint_snap` flags.
4. Verify the final `head_hash` matches SQLite `head_hash`. Abort with a clear error if mismatch (never silently diverge).
5. Resume chain scanning from `last_scanned_block + 1`.

---

## 7. Detached 8-GPU Scoring Engine

Module: `src/teutonic_m1/stream/scorer.py`

### 7.1 Architecture (8 Independent Processes, 1 per B300 GPU)
- Scoring is completely decoupled from the apply loop. If scoring falls behind during a burst, updates keep applying and publishing; credit simply arrives when the scorers catch up.
- 8 worker processes (`gpu_id = 0 .. 7`, `CUDA_VISIBLE_DEVICES = str(gpu_id)`), each holding a full `LoopedQwenForCausalLM` (~70 GB `bf16` VRAM) plus an `fp32` shadow copy (~140 GB VRAM on 288 GB B300, or pinned CPU RAM via `--fp32-on-cpu` for smaller GPUs/testing).
- **Default backend: Direct PyTorch (`torch.no_grad()`, `bfloat16`, Flash/SDPA attention).**
  - Why direct PyTorch over vLLM? On a B300, evaluating 32 sequences × 2048 tokens takes ~10–15s per pass (~20–30s per paired update), easily keeping pace with 4 updates/min across 8 GPUs (8 GPUs × 2 updates/min/GPU = **16 updates/min capacity**, 4× headroom!). Direct PyTorch avoids vLLM server lifecycle/IPC complexity, enables sub-50ms in-place GPU sparse delta application, guarantees exact token-level `F.cross_entropy` NLL, and runs identically on CPU for `tiny` unit tests.
  - Design keeps a clean `StreamLossEvaluator` protocol interface so a vLLM backend can be swapped in later if desired.

### 7.2 Partitioning & Replay Loop
Each scorer `gpu_id` (of `num_scorers = 8`) maintains its own `current_seq` (starting from latest checkpoint `<= next_unscored_seq`):
1. Poll SQLite `stream_updates` for the smallest `seq > current_seq` where `(seq - 1) % num_scorers == gpu_id` and no row exists in `stream_scores` for `seq`.
2. **Wait for seed block:** Wait until `chain.current_block() >= update.block_number + seed_delay_blocks` (default `seed_delay_blocks = 2`, ~24s) and fetch `later_block_hash = chain.block_hash(update.block_number + seed_delay_blocks)`.
3. **Replay to `head_{seq-1}`:** Apply every log entry `k in (current_seq + 1) .. (seq - 1)` to the scorer's `fp32` master (honoring `tensor_scales_hex` and `checkpoint_snap`). Sync `bf16` GPU model weights for all modified tensors.
4. **Deterministic unpredictable token sample:**
   - `seed = int.from_bytes(SHA256(f"teutonic-m1-stream-v1:{seq}:{update.update_sha256}:{later_block_hash}".encode()).digest()[:8], "little")`
   - Sample `n_eval_seqs` (default `32`, configurable `--eval-seqs`) sequences of `seq_len = 2048` from the public `teutonic-text` corpus using `EpochSampler` / `pack_whole_documents` (reusing `teutonic_m1.data.teutonic_dataset`). No private holdout.
5. **Paired evaluation:**
   - Evaluate `per_seq_before` and `loss_before` (token-weighted mean NLL in nats/token) on `head_{seq-1}`.
   - Apply update `seq` (with its recorded `tensor_scales_hex` and `checkpoint_snap`) to advance to `head_seq`; sync `bf16` GPU weights.
   - Evaluate `per_seq_after` and `loss_after` on the **EXACT SAME token sequences**.
   - Compute:
     - `delta_loss = loss_before - loss_after` (positive = loss decreased = improvement)
     - Per-sequence paired diffs `d_j = loss_before_j - loss_after_j`, paired standard error `se = std(d, ddof=1) / sqrt(n_seqs)`.
6. **Persist score:** Insert into SQLite `stream_scores` (`seq, uid, hotkey, gpu_id, seed, seed_block, seed_block_hash, n_seqs, total_tokens, loss_before, loss_after, delta_loss, se, per_seq_json, eval_seconds, scored_at_utc`) and append to `stream/scores.jsonl` on R2.
7. Update `current_seq = seq` and repeat. (Per-sequence losses and `se` are persisted now so adaptive sample-size extension can be added later without changing the schema.)

### 7.3 Continuous 100%-Utilization Refinement & Preemption
To eliminate idle GPU cycles and drive down evaluation standard error (`se`) on recent updates:
1. **Slot changes (Preemption):**
   - Slots are kept in the SQLite table `stream_scorer_slots` (one row per GPU). Only updates whose seed block is mined (`current_block >= block_number + seed_delay_blocks`) and that come after the last reset are eligible.
   - A GPU checks between mini-batches / sequences (~0.5-1s granularity) whether its slot still holds the update it is scoring. If a newer update took its slot, it raises `PreemptedError`, drops the unfinished batch, and starts on its new slot update at that update's next `batch_idx`.
2. **Continuous evaluation of slotted updates:**
   - Every GPU continuously evaluates the next deterministic batch (`batch_idx = 0, 1, 2, ...`) of the update in its own slot.
   - **Deterministic batch seeds:**
     - `batch_idx = 0`: `SHA256("teutonic-m1-stream-v1:{seq}:{update_sha256}:{later_block_hash}")[:8]` (exact legacy formula).
     - `batch_idx >= 1`: `SHA256("teutonic-m1-stream-v1:{seq}:{update_sha256}:{later_block_hash}:batch:{batch_idx}")[:8]` with `round_index = batch_idx`.
   - **FIFO slots:** Each of the 8 scorer GPUs owns one slot holding one update and keeps evaluating that update batch after batch (`batch_idx = 0, 1, 2, ...`) for as long as it stays in the slot. When a newly applied update is ready it takes a free slot, or, if all slots are full, evicts the oldest update in any slot, and that GPU switches to the new update; an evicted update's score is frozen at whatever it accumulated, so the 8 most recent updates are always the ones being evaluated.
3. **Bit-exact bidirectional state stepping:**
   - Each scorer caches exact sparse `(pos, old_fp32, new_fp32)` patches in host RAM for the most recent `scorer_patch_cache_size` (default 16) non-snap updates (~1.6 GB host RAM/seq, 0 extra VRAM). Stepping forward or backward between recent heads is bit-exact and takes ~25ms per step; stepping across a `checkpoint_snap` or older seq falls back to the nearest local checkpoint + replay.
4. **Atomic aggregation & publishing:**
   - Each completed batch is persisted to `stream_score_batches (seq, batch_idx)` and atomically aggregated into the single `stream_scores` row for `seq` (token-weighted mean `loss_before`/`loss_after`, `delta_loss = loss_before - loss_after`, combined per-sequence `se`, total `n_seqs`, `total_tokens`). Validator weight computation (`weights.py`) reads `stream_scores` unchanged.
   - Per-batch records are appended to `stream/score_batches.jsonl` and aggregated summaries are published to `stream/scores.jsonl` on R2 in a background thread so network I/O never stalls GPU compute.

---

## 8. Scoring Rule & Weight Setting

> **Live protocol update (2026-12-26 — King-Based Scoring):**
> Each applied update `i` is evaluated against a fixed comparison model `K_i` (the current **king**, starting at genesis `0` or `last_reset_seq`) rather than unconditionally against `head_{i-1}`:
> - **Paired loss delta:** `delta_i = loss(K_i) - loss(head_i)` on the same block-hash-seeded batch of real tokens.
> - **Crown rule (batch 0):** On `batch_idx = 0`, if `delta_i > 0`, head `i` is crowned (`crowned = true`) and becomes `K_{i+1} = i`; otherwise `crowned = false` and `K_{i+1} = K_i`. Subsequent refinement batches (`batch_idx >= 1`) continue refining against the same `K_i` and never flip `crowned`.
> - **FIFO slot eligibility:** Update `i` becomes eligible for a FIFO scorer slot as soon as `i - 1` has its batch-0 crown verdict (or immediately if `i = last_reset_seq + 1`), so GPUs keep refining their current slots with zero idle time. Scorers never step back across a head reset.
> - **Pay credit & decay:** `credit_i = max(0, mean_delta_i - 2 * SE_i)`. Miner score `S_m = sum_i credit_i * 2^(-(N - n_i) / H_u)`, with `H_u` derived live from `Commitments.CommitBurnConfig`. Persisted `stream_voids` exclude voided seqs from pay. Legacy parent-scored rows prior to cutover are backfilled with `king_seq = seq - 1` and `crowned = (batch0_delta > 0)`.


Module: `src/teutonic_m1/stream/weights.py`

### 8.1 Decaying Sum Formula
Given all scored updates `i` with `delta_i = delta_loss_i` and log seq `seq_i`, evaluated at the current head with half-life `H_u` measured in **applied updates** tied to the network target rate implied by the on-chain commit-burn config: `H_u = max(1, round(300 / (half_life_blocks · log2(increase_mult))))`, where 300 is the number of 12 s blocks per hour. Each commit multiplies the channel-1 burn by `increase_mult` and the burn halves every `half_life_blocks`, so `H_u` is the number of commits per hour at which the burn is stationary, i.e. one hour of target submissions. The validator reads `Commitments.CommitBurnConfig` for netuid 3, channel 1 live from chain each time weights are computed and stores it as the last known value; if the read fails it uses the last known value, and if none is stored it falls back to `23`. At today's `half_life = 50` blocks and `increase_mult = 1.2`, `H_u = 22.8 → 23`. Retuning the burn therefore retunes pay automatically. `--pay-half-life-updates` (config `pay_half_life_updates`) overrides the derived value when set. Let `N` be the number of applied updates at the current head seq and `n_i` the number of applied updates with seq `<= seq_i`. Log seqs are contiguous, and `type: reset` entries occupy a seq without being updates, so both counts subtract the reset entries at or before that seq. Wall-clock time does not enter the formula: credit fades as later updates are applied, so it turns over faster when the stream is busy and lasts longer when it is quiet. (Before this change pay used a 6-hour wall-clock half-life.)
- For each miner `m` (keyed by `hotkey`, mapped to current metagraph `uid`; contributions from deregistered hotkeys are ignored):
  $$S_m = \sum_{i \in m} \text{credit}_i \cdot 2^{-(N - n_i) / H_u}, \quad \text{credit}_i = \max(0, \bar{\Delta}_i - 2\,\text{SE}_i)$$
- **Sum, not average:** More positive updates always increase `S_m`; splitting across Sybil hotkeys preserves `Σ S_m`.
- **Non-improving updates earn 0 credit:** Updates that do not beat their king `K_i` by more than `2 * SE` earn `credit_i = 0`.
- **Instantaneous share vector `p(b)`:**
  - `P_m = max(S_m, 0.0)`
  - If `Σ_k P_k > 0`: `p_m(b) = P_m / Σ_k P_k`
  - Else: `p_0(b) = 1.0` (100% burn to `BURN_UID = 0`).
- Lookback cutoff: ignore updates older than `lookback_half_lives * H_u` applied updates (`16 * 23 = 368` updates at `H_u = 23`; decay factor `< 2^{-16} ≈ 1.5e-5`).

### 8.2 On-Chain Weight Submission
- Reuses `FinneyChainLedger.set_normalized_weights` and `weights_to_u16(..., burn_uid=BURN_UID)` from `teutonic_m1.chain.finney`.
- **Emission share / burn split:** Preserved **exactly** as in the existing codebase (SN3's 25% Mechanism 1 emission share is controlled on-chain; the validator submits normalized weights summing to 1.0, or 100% to UID 0 if no miner has positive score, using `--mechanism-weights` / `--mecid` flags identically to the existing CLI).
- **Tempo-integrated block-weighted accumulator:** Because on-chain emission for a full SN3 tempo is distributed according to the weights in place when the tempo closes, the validator integrates the instantaneous share vector `p(b)` over every block of the tempo:
  - Whenever `p(b)` changes (new score/rescore, newly applied update decay step, void) and at least every 15s (well under 1 minute), it adds `p_prev * (current_block - last_accumulated_block)` to a SQLite-persisted accumulator (`stream_weight_windows` + idempotent `stream_weight_intervals` keyed by `(tempo_start_block, start_block, end_block)`).
  - The validator reads `SubtensorModule.Tempo`, `BlocksSinceLastStep`, and `LastEpochBlock` for netuid 3 atomically at chain head.
  - Once `blocks_until_next_epoch <= weights_close_margin_blocks` (default `15` blocks ≈ 3 minutes before tempo close) and weights have not yet been submitted for the current `tempo_start_block`, it submits `accumulator / total_blocks` (normalized, including burn UID 0 share), respecting `WeightsSetRateLimit`.
  - On submission failure, it keeps accumulating and retries every 15s while in the close window. After the tempo boundary (`LastEpochBlock` advances), a fresh accumulator window opens automatically.
  - Restarts load the persisted window and never trigger an immediate weight set unless no weights have been submitted for the current tempo and close is within `weights_close_margin_blocks`.
  - Live accumulator state is published to `stream/weights_window.json` and summarized in `mech1-dashboard.json` under `weights.window`.

---

## 9. Dashboard & Holdout Benchmark Compatibility

Modules:
- `src/teutonic_m1/stream/dashboard.py`
- `src/teutonic_m1/dashboard/template.html` (updated to render `mode == "async_stream"`)

### 9.1 `mech1-dashboard.json` (Schema v3)
Published every 15s to `teutonic-site` R2 bucket under key `mech1-dashboard.json` ONLY (enforcing `PROTECTED_SITE_KEYS`):
```json
{
  "schema_version": 3,
  "mode": "async_stream",
  "updated_at_utc": "...",
  "network": { "netuid": 3, "mecid": 0, "channel": 1, "current_block": 7123500, "commit_burn_tao": 0.042 },
  "stream": {
    "head_seq": 148,
    "head_hash": "...",
    "updates_applied": 148,
    "updates_rejected": 3,
    "updates_scored": 142,
    "queue_depth": 2,
    "scorer_lag_max": 6,
    "scorer_lag_by_gpu": {"0": 0, "1": 1, "...": "..."},
    "last_checkpoint_seq": 120,
    "last_checkpoint_sha256": "...",
    "last_checkpoint_at_utc": "...",
    "half_life_hours": 6.0,
    "pay_half_life_updates": 23.0,
    "pay_half_life_source": "chain",
    "pay_decay": "updates",
    "norm_cap_ratio": 0.01,
    "chunk_size": 4096,
    "k": 16,
    "update_bytes": 376140288,
    "max_update_bytes": 4026531840
  },
  "miners": [
    {
      "uid": 42, "hotkey": "5F...", "decayed_score": 0.0184, "weight": 0.312,
      "submissions_applied": 24, "submissions_scored": 23, "last_delta": 0.0011, "last_submit_at_utc": "..."
    }
  ],
  "recent_updates": [
    {
      "seq": 148, "uid": 42, "hotkey": "5F...", "block": 7123495, "extrinsic_index": 2,
      "status": "scored", "delta_loss": 0.0011, "se": 0.0003, "loss_before": 2.841, "loss_after": 2.840,
      "eval_samples": 128, "eval_tokens": 212400, "eval_batches": 4,
      "norm_capped_count": 0, "checkpoint_snap": false, "applied_at_utc": "...", "scored_at_utc": "..."
    }
  ],
  "weights": {
    "last_submitted_at_utc": "...",
    "last_tx_hash": "...",
    "next_due_at_utc": "...",
    "dests": [42, 7],
    "weights_u16": [40000, 25535]
  }
}
```

### 9.2 Holdout Benchmark Daemon Compatibility
- `stream/checkpoints/latest.json` uses the same checkpoint directory layout (`checkpoint_manifest.json` + safetensors shards) as epoch checkpoints, plus `seq` and `checkpoint_sha256`.
- `benchmarks/runner.py` can point at `stream/checkpoints/latest.json` (documenting the one-flag switch in the cutover runbook; no breaking changes to existing `benchmarks/` modules).

---

## 10. Reference Miner & Protocol Documentation

Module: `src/teutonic_m1/stream/miner.py`  
Docs: `docs/async_stream_llms.txt` (ready to append/publish to `teutonic.ai/llms.txt`)

### 10.1 Reference Miner Loop (`teutonic-miner stream-run`)
1. **Sync:** Fetch `stream/checkpoints/latest.json` and `stream/log.jsonl` from public R2. Download checkpoint shards (if newer than local) into `bf16`, cast to `fp32`, and replay all log entries `seq > checkpoint_seq` applying recorded `tensor_scales_hex` and `checkpoint_snap`, verifying `head_hash`.
2. **Train locally:** Snapshot `W_base = W_fp32.clone()`. Sample fresh documents from the public `teutonic-text` corpus (`EpochSampler`), run `--local-steps` (default 8) of AdamW (bf16 forward/backward, fp32 master weights, gradient checkpointing).
3. **Compute delta + error feedback:**
   - `raw_delta = (W_trained - W_base) + error_feedback`
   - Encode `raw_delta` to `.teu` via `encode_teu2(..., return_reconstructed=True)` (default `--format teu2`; legacy `--format teu1` remains available via `encode_sparse_delta`).
   - Update `error_feedback = raw_delta - reconstructed_delta` (persisted across rounds).
4. **Upload & Commit:**
   - Fetch `stream/presigned/manifest.json`, unseal own UID's slot list with Ed25519 hotkey, pick unused slot, HTTP PUT the `.teu` file.
   - Check `CommitBurnConfig`; if `burn_tao <= --max-burn-tao`, submit `Commitments.set_commitment_to` with `m1s:1:<sha256>:<object_key>`.
5. **Pace:** Sleep until `--min-interval-seconds` (default 300s) has elapsed since last commit, re-sync latest log entries, and repeat.

### 10.2 CLI Entry Points
Extend `src/teutonic_m1/cli.py` (preserving all existing legacy subcommands untouched):
- `teutonic-validator stream-init-genesis` — bootstrap `seq=0` from Epoch 0 R2 checkpoint (or local `init_checkpoint` for `tiny`) and initialize SQLite + `stream/log.jsonl`.
- `teutonic-validator stream-run` — run the full async streaming validator (chain watcher + prefetcher + serial apply loop + hourly checkpoint uploader + presigned refresher + weight setter + dashboard publisher + optional embedded or external 8-GPU scorer launcher).
- `teutonic-validator stream-scorer --gpu-id <0..7> --num-scorers 8` — run one detached GPU scorer worker.
- `teutonic-miner stream-sync` — sync local checkpoint + replay log to current head.
- `teutonic-miner stream-run` — run the continuous reference miner loop.
- `teutonic-miner stream-encode` — standalone CLI to encode a delta checkpoint dir into a `.teu` file.

---

## 11. Single-Signer Safety & Cutover Runbook

### 11.1 Single-Signer Guards (Enforced in Code)
`teutonic-validator stream-run` MUST NOT submit on-chain weights unless ALL checks pass:
1. **Explicit opt-in flag:** `--enable-live-weights` is required (default is dry-run weight setting).
2. **Exclusive local file lock:** Acquires `fcntl.flock(LOCK_EX | LOCK_NB)` on `<state_dir>/signer.lock`.
3. **Process check:** Scans `/proc` (on Linux) for any running `teutonic-validator` process invoking `run-epoch` or `auto-run`; aborts if found.
4. **On-chain recency check:** Queries `LastUpdate` for the signing hotkey (UID 204 on SN3). If weights were set within the last `--cutover-guard-blocks` (default 600 blocks ≈ 2 hours) AND `--confirm-cutover` was NOT passed, aborts with a clear message instructing the operator to verify the old pod is stopped before passing `--confirm-cutover`.
5. **R2 signer lease:** Writes `stream/signer_lease.json` with `{instance_id, hostname, pid, hotkey, started_at_utc, heartbeat_at_utc}` and refuses to take over an active lease (< 5 min old from another host) without `--force-takeover`.

### 11.2 Cutover Runbook (For Operator After Coding Completes)
1. **Keep old pod live** while setting up the new 8×B300 pod.
2. On the new 8×B300 pod:
   - Clone `unarbos/teutonic` branch `async-stream`, install package in pod venv.
   - Download Epoch 0 genesis checkpoint (`checkpoints/mech1/epoch_0000`, verify `checkpoint_sha256 = 51228ee73f3fad345d00e1e8d29fe71bd1afe0863f421e9520527089c2c9103a`).
   - Run `teutonic-validator stream-init-genesis`.
   - Start `teutonic-validator stream-run` in **dry-run** mode (no `--enable-live-weights`) + 8 `stream-scorer` workers; verify presigned manifest, dashboard JSON, and a test submission end-to-end.
3. **Cutover (zero dual-signing):**
   - Stop the old epoch validator on the old pod (`pm2 stop` / kill) and verify no `run-epoch` process is running and no in-flight `set_weights` transaction is pending.
   - Restart `teutonic-validator stream-run` on the new pod with `--enable-live-weights --confirm-cutover`.
   - Post the #3 Discord announcement with the new `llms.txt` / reference miner instructions.
   - Confirm first live `set_weights` succeeds on SN3, then terminate the old pod.

---

## 12. Proposed Module Layout

```
src/teutonic_m1/stream/
  __init__.py
  config.py          # StreamConfig dataclass + defaults (max_update_bytes=384MiB, H=6h, c=1e-2, etc.)
  teu2.py            # TEU2 byte-budget sparse/dense zstd binary format encode/validate/decode/apply
  wire.py            # TEU1 codec + version-dispatching wrappers (validate_update_file, apply_update_to_state, etc.)
  chain.py           # m1s:1: commitment codec, sequential block/extrinsic watcher, StreamChainClient
  state_db.py        # SQLite WAL schema (commitments, updates, scores, weights, metadata)
  master.py          # FP32 master weights, per-tensor norm cap, hash chain, checkpoint snap & export
  r2_stream.py       # Public/private R2 helpers, rolling presigned manifest, log.jsonl publisher
  apply_loop.py      # Parallel download prefetcher + serial apply worker + bg checkpoint uploader
  scorer.py          # Detached GPU scorer (direct PyTorch LoopedQwenForCausalLM, unpredictable seed)
  weights.py         # Decaying-sum S_m(t), normalization, tempo weight-setter loop, single-signer guard
  dashboard.py       # Schema-v3 mech1-dashboard.json builder & site R2 publisher
  miner.py           # Reference miner (sync, local train, error feedback, encode, upload, commit)
docs/
  async_stream_llms.txt  # Miner & protocol specification for teutonic.ai/llms.txt
tests/
  test_stream_wire.py         # Roundtrip, bit-determinism, validation rejections, partial chunks
  test_stream_norm_cap.py     # Norm cap math, zero-tensor floor, recorded scale replay determinism
  test_stream_master_replay.py # Hash chain, checkpoint snap boundary, replay == live master bit-exact
  test_stream_weights.py      # Decaying sum, half-life, negatives, Sybil invariance, UID 0 burn
  test_stream_chain.py        # m1s:1: codec, (block, extrinsic_index) ordering, legacy m1: ignored
  test_stream_e2e.py          # Full tiny-model E2E: genesis -> 2 miners -> apply -> scorer -> weights -> dashboard
```

---

## 13. Required Test Coverage (Must All Pass via `pytest`)

All tests must run cleanly on CPU without network or GPU using `scale="tiny"` and `SimpleByteTokenizer` / offline texts:
1. **Wire format (`test_stream_wire.py`):**
   - Encode/decode roundtrip preserves top-k entries exactly.
   - Bit-exact determinism: applying the same `.teu` twice to identical `fp32` copies produces bit-identical bytes (`torch.equal`).
   - Validation rejects: wrong file size, bad magic/version, mismatched `model_schema_sha256`, `NaN`/`Inf`/negative `scale`, out-of-range index (`>= chunk_len`), duplicate indices within a chunk.
   - Handles partial final chunks cleanly (`tiny` scale).
   - Verifies exact 35B size calculation (`376,140,288` bytes, `8,548,640` chunks, `381` tensors).
2. **Norm cap & replay (`test_stream_norm_cap.py`):**
   - Oversized tensor delta is scaled down to `c * max(||W_t||_2, floor)`; within-cap tensor has `scale = 1.0` (omitted from `tensor_scales_hex`).
   - Zero-initialized tensor (`loop_adaln_scale`) uses `norm_cap_floor` and is not frozen at 0.
   - Replaying recorded `tensor_scales_hex` produces bit-identical `fp32` tensors to live application.
3. **Hash chain & checkpoint replay (`test_stream_master_replay.py`):**
   - Multi-update sequence including an intermediate `checkpoint_snap=True` boundary:
     - Replaying from `genesis` matches live master bit-for-bit.
     - Loading `checkpoint_C` (bf16 -> fp32) + replaying `C+1..N` matches live master bit-for-bit.
   - Tampering with any update hash, scale, or `checkpoint_snap` flag breaks hash chain verification.
4. **Scoring math (`test_stream_weights.py`):**
   - Decaying sum `S_m = Σ Δ_i · 2^{-(N - n_i)/H_u}` matches hand-calculated values.
   - Half-life decay: contribution from `H_u` applied updates ago has exact weight `0.5`; wall-clock time does not change it.
   - `type: reset` entries do not count as applied updates.
   - Negative `Δ_i` reduces miner's score; floored at 0 before normalization.
   - Sybil invariance: splitting a miner's updates across 3 hotkeys yields the exact same combined weight share.
   - All scores `<= 0` produces `dests=[0], weights=[65535]` (100% burn to UID 0).
5. **Chain & ordering (`test_stream_chain.py`):**
   - `m1s:1:` encode/decode roundtrip; legacy `m1:12:...` returns `None`.
   - Same-block commitments sort strictly by `(block_number, extrinsic_index)`.
6. **End-to-end integration (`test_stream_e2e.py`):**
   - Init tiny genesis -> 2 simulated miners sync, train locally, encode `.teu` with error feedback -> serial apply loop applies both (one norm-capped) -> detached scorer scores both with unpredictable seed -> decaying-sum weights computed -> schema-v3 dashboard JSON generated and validated.

---

## 14. Open Risks & Operational Notes

1. **Host RAM for 35B `fp32` master:** 35B × 4 bytes = 140 GB host RAM in the apply process, plus 70 GB transient `bf16` during hourly checkpoint snap (210 GB peak). Standard 8×B300 nodes have 1–2 TB host RAM, so this is comfortable; ensure the apply process runs with `--fp32-on-cpu` and streams safetensors shards sequentially during checkpoint export to keep peak RAM <= 220 GB.
2. **Parameter-space top-k vs DCT convergence:** We start with `k=16 / 4096` (0.39% density, 376 MB/update) and local miner error feedback. `chunk_size` and `k` are header-encoded and configurable if empirical training curves warrant adjusting density later.
3. **Scorer memory layout on B300:** Holding `fp32` (140 GB) + `bf16` (70 GB) = 210 GB on a 288 GB B300 leaves ~78 GB for `no_grad()` eval activations (batch size 1–2 × 2048 tokens uses < 8 GB). Provide `--fp32-on-cpu` flag as an escape hatch if VRAM pressure ever arises.
4. **R2 `log.jsonl` growth:** At 4 updates/min, `log.jsonl` grows by ~5,760 lines/day (~2.5 MB/day). Completely fine for weeks; future log compaction at daily checkpoint boundaries is trivial.

## 11. Head Resets (`type: "reset"`) & Auto-Generated `llms.txt`

The network can restart training from genesis or any published checkpoint at any time without breaking the append-only hash chain:

1. **Reset log entry (`stream/log.jsonl`):** Appends an entry at `seq = prev_seq + 1` with `"type": "reset"`, `"kind": "reset"`, `prev_head_hash`, `head_hash`, `reset_block`, `reason`, `checkpoint_prefix`, `checkpoint_sha256`, `checkpoint_manifest_url`, `checkpoint_base_url`, and `applied_at_utc`.
2. **Deterministic reset `head_hash`:**
   ```python
   head_hash = sha256(
       bytes.fromhex(prev_head_hash)
       + b"reset"
       + bytes.fromhex(checkpoint_sha256)
       + int(reset_block).to_bytes(8, "big", signed=False)
   ).hexdigest()
   ```
3. **Pointers (`stream/log_head.json` & `stream/checkpoints/latest.json`):** `log_head.json` includes `last_reset_seq`, `last_reset_block`, and `base_checkpoint`. `checkpoints/latest.json` is updated to point to the reset checkpoint at `seq = last_reset_seq` until the next hourly snapshot.
4. **Commitment filtering:** The validator drops any commitment with `block_number < last_reset_block` (at scan time and as defense-in-depth in the apply loop, recording pre-reset queued commits as `before_reset_block` in `stream/skips.jsonl`). Scorers skip `type: "reset"` entries and reload from the reset checkpoint when replaying across a reset.
5. **Miner auto-resync:** Before every round, the reference miner re-fetches `https://teutonic.ai/llms.txt` (warning on `llms_version` changes) and reads `stream/log_head.json`. Whenever `last_reset_seq` advances past its synced `head_seq`, it discards local state, clears its error-feedback buffer, loads the reset checkpoint (or a newer hourly checkpoint), and replays subsequent updates.
