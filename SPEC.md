# Teutonic Mechanism 1 — shared interface contract

Status: initial skeleton (commit 1 on \`main\`). Every module thread MUST follow this contract so the
5 parallel worktrees merge cleanly. If you believe the contract must change, change only YOUR module's
internals; do NOT rename shared dataclasses/functions here. Note any needed change in your final report.

## 0. Goal

Mock (not live) end-to-end test of Teutonic Mechanism 1: miners train LoRA adapters on a ~35B-physical-param
looped Qwen-style base; adapters are encrypted to the validator, committed (K-quorum), decrypted, scored by
a two-stage poison-resistant Monte-Carlo Shapley procedure on a vLLM Punica multi-LoRA eval server, rewarded
strictly proportional to positive Shapley value, and merged (deterministic FP32) into the base. Across mock
epochs, eval loss must actually go down.

Decisions locked by Jacob:
- Quorum K = 16 commitments by default; configurable to 8, 32, or any K.
- Rewards strictly proportional to positive Shapley value: w_i = max(0, phi_i) / sum_j max(0, phi_j) (all-zero -> all zero).
- No private holdout. Eval slices are fresh random samples each epoch from the same large PUBLIC corpus
  Mechanism 0 uses (teutonic-text on R2). Miners can see all data, but not which slice is sampled.
- Miner train slices and eval slices are disjoint within an epoch.

## 1. Repo layout & ownership (one parallel thread per row)

| Module | Path | Thread |
|---|---|---|
| A Model | \`src/teutonic_m1/model/\` | looped ~35B model, vLLM plugin, init_checkpoint |
| B Eval server | \`src/teutonic_m1/eval_server/\` | vLLM multi-LoRA server, client, coalitions, benchmark |
| C Protocol | \`src/teutonic_m1/protocol/\` | crypto, quorum, shapley, merge |
| D Data+Trainer | \`src/teutonic_m1/data/\`, \`src/teutonic_m1/trainer/\` | R2 sampler, LoRA trainer |
| E Orchestrator | \`src/teutonic_m1/orchestrator/\` | end-to-end mock trial driver |

Shared: \`src/teutonic_m1/contracts.py\` (dataclasses + protocols), \`src/teutonic_m1/config.py\` (constants).
Only create/modify files in your own module path(s) plus \`tests/test_<yourmodule>*.py\`. Do not edit
\`contracts.py\`, \`config.py\`, \`pyproject.toml\`, or other modules.

Rules for all threads:
- Top-level imports must be light: no torch / vllm / transformers imports at module top level unless the module
  genuinely needs them for every call; import heavy deps lazily inside functions so CPU tests stay fast and
  modules import on a CPU-only box without vLLM.
- Another module may not exist yet in your worktree. Depend on other modules ONLY through \`contracts.py\`
  types, and resolve implementations lazily by import inside functions. For tests, use fakes.
- Unit tests: pytest, CPU-only, no network required (mock HTTP), finish in < 2 minutes. Use the \`tiny\` scale.
- Setup on bb-server: \`uv venv .venv && uv pip install -e '.[dev]'\` (torch CPU is fine).
- Commit on your worktree branch with clear messages. Final message: what you built, test results
  (\`pytest -q tests/test_<yourmodule>...\`), and any deviations from this contract.

## 2. Constants (config.py)

- Tokenizer/base family: \`dendriteholdings/teutonic-II-110B-genesis\`, revision
  \`8f971f030f5d801f812540007b396058f69cc08a\`, vocab_size 152576, eos_token_id 151645.
- Dataset: \`https://pub-41c7413282854bc5816ba78e1e21eec8.r2.dev/teutonic-text/manifest.json\`.
- Default quorum K=16; allowed 8/16/32/any positive int. Default LoRA rank 16, alpha 32.

## 3. Shared types (contracts.py)

\`\`\`python
LoraRef            # uid:int, epoch:int, path:str (dir with adapter_config.json + adapter_model.safetensors), sha256:str
EncryptedSubmission# uid, epoch, ciphertext_path, commitment:str (sha256 hex of ciphertext)
EvalRequest        # token_ids: list[list[int]], lora: Optional[str] (adapter dir or name; None = base)
LossResult         # mean_nll: float (nats/token), n_tokens: int, per_seq_nll: list[float]
Scorer (Protocol)  # loss(token_ids: list[list[int]], lora_path: Optional[str]) -> LossResult
MinerScore         # uid, individual_loss, passed_screen, reject_reason, shapley (Optional[float]), reward_weight
MergeManifest      # epoch, base_sha256_before, base_sha256_after, merged_lora_sha256, entries[list of dict]
\`\`\`

LoRA file format (produced by D, consumed by B and C): standard PEFT layout —
\`adapter_config.json\` (\`peft_type: LORA\`, \`r\`, \`lora_alpha\`, \`target_modules\`, \`lora_dropout: 0\`,
\`bias: none\`) and \`adapter_model.safetensors\` with keys
\`base_model.model.<module path>.lora_A.weight\` [r, in] and \`...lora_B.weight\` [out, r].
Effective delta = (alpha / r) * B @ A. Target modules: \`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj\`
on the physical layers (Prelude, Core, Coda). Because the core is weight-tied across loops, one LoRA per physical
core layer applies at every loop iteration (identical to how vLLM addresses the physical layer index).
\`sha256\` of a LoRA = sha256 of the bytes of \`adapter_model.safetensors\`.

## 4. Module A — Model (\`teutonic_m1.model\`)

- \`config.py\`: \`LoopedQwenConfig\` (HF \`PretrainedConfig\`, \`model_type = "looped_qwen"\`) with fields:
  vocab_size, hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, head_dim,
  num_prelude_layers, num_core_layers, num_coda_layers, num_loops (R), rms_norm_eps, rope_theta,
  tie_word_embeddings, max_position_embeddings, sandwich_norm (bool), prelude_reinjection (bool),
  loop_modulation ("adaln" | "none"), initializer_range, scale ("35b"|"tiny").
  \`CONFIGS = {"35b": ..., "tiny": ...}\`; \`get_config(scale)\`.
- Architecture: Prelude -> Core repeated R times (weight-tied) -> Coda. Dense GQA Qwen2/Qwen3-style blocks
  (RMSNorm pre-norm, SwiGLU, RoPE; Qwen3-style optional QK-norm is allowed). Sandwich RMSNorm = extra RMSNorm on
  attention and MLP outputs before the residual add. Prelude reinjection = mix the Prelude output back into the
  hidden state at each loop iteration (e.g. learned gate or concat+linear projection; document choice).
  Per-loop AdaLN/modulation = loop-index-conditioned scale/shift (small parameters).
- Size target: **~35B PHYSICAL parameters** (so the B300 trial genuinely serves a 35B checkpoint; bf16 ≈ 70 GB,
  fits in 1×B300 269 GB). Suggested starting point: hidden 8192, 64 Q / 8 KV heads, head_dim 128,
  Prelude 2 + Core 20 + Coda 2 = 24 physical layers, R=3 (64 effective layers). NOTE: with
  intermediate_size=22016 that is only ~18B; compute the real count
  (per layer ≈ 2*h*h + 2*h*kv_dim + 3*h*intermediate) and tune intermediate_size / layer counts so total is
  33–37B. Choose the fastest config that vLLM Punica multi-LoRA supports with zero hacks — dense GQA is
  guaranteed to work with SGMV/BGMV; only choose MoE if FusedMoE LoRA is verified clean on the installed vLLM.
  \`tiny\`: ~50M params (e.g. hidden 512, 8Q/2KV, Prelude 1 + Core 2 + Coda 1, R=2) for CPU tests.
- \`modeling.py\`: \`LoopedQwenForCausalLM\` (HF \`PreTrainedModel\`, registered with AutoConfig/AutoModelForCausalLM)
  with a training forward returning \`CausalLMOutputWithPast(loss=...)\` when labels given; HF Trainer /
  PEFT compatible (linear modules named like Qwen: \`model.prelude.{i}\`, \`model.core.{i}\`, \`model.coda.{i}\`
  with \`.self_attn.{q,k,v,o}_proj\` and \`.mlp.{gate,up,down}_proj\`). Must support \`save_pretrained\` /
  \`from_pretrained\` safetensors.
- KV cache across loops: each loop iteration of a physical core layer is a distinct cache slot
  (slot = prelude offset + loop*num_core + core index), as in vLLM's looped-model pattern.
- \`vllm_plugin.py\`: \`VllmLoopedQwenForCausalLM\` implementing vLLM's model interface + \`SupportsLoRA\`
  (packed_modules_mapping for qkv_proj/gate_up_proj, embedding_modules, supported_lora_modules), and
  \`register()\` that calls \`vllm.ModelRegistry.register_model("LoopedQwenForCausalLM", ...)\`. Also expose a
  setuptools entry point / documented env hook so the vLLM server loads it. Must import cleanly when vLLM is absent
  (guard imports).
- Correctness test: HF forward logits == manual computation on tiny; HF vs PyTorch loss agreement; PEFT LoRA
  attaches to the target modules of the tiny model.
- \`init_checkpoint.py\`: CLI \`python -m teutonic_m1.model.init_checkpoint --scale 35b|tiny --out <dir>
  [--seed 0] [--dtype bfloat16]\`. Fast random init with Takase depth-scaled init (residual output projections
  scaled by 1/sqrt(2 * effective_depth)); writes sharded safetensors, \`config.json\` (architectures =
  ["LoopedQwenForCausalLM"], model_type "looped_qwen"), and tokenizer files copied from the tokenizer repo at the
  pinned revision (allow \`--tokenizer-dir\` to use a local copy; tiny may fall back to a stub only if offline,
  but record it). Print total parameter count.
- Tests: \`tests/test_model*.py\`.

## 5. Module B — Eval server (\`teutonic_m1.eval_server\`)

- \`server.py\`: launcher CLI \`python -m teutonic_m1.eval_server.server --model <dir> --port 8000 [...tuning]\`
  starting vLLM OpenAI server with \`--enable-lora\`, \`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True\`, registers the
  looped model plugin, and B300 tuning flags: \`--max-loras\`, \`--max-lora-rank\`, \`--max-cpu-loras\`,
  \`--max-num-batched-tokens\`, \`--gpu-memory-utilization\`, CUDA graphs (\`--enforce-eager\` off by default),
  \`--no-enable-prefix-caching\` by default (or LoRA-safe prefix caching), dtype bf16, \`--max-model-len\`.
- \`client.py\`: \`EvalClient(base_url)\` implementing \`contracts.Scorer\`:
  - \`loss(token_ids, lora_path=None) -> LossResult\`: exact token-level cross entropy using
    \`/v1/completions\` with \`prompt=<token id list>\`, \`max_tokens=1\` (or 0), \`prompt_logprobs=0/1\`,
    \`add_special_tokens=False\`; NLL = -logprob of each actual next token; supports batched prompt lists and
    concurrent requests (thread pool / asyncio), \`lora_path\` mapped to a served LoRA name.
  - \`load_lora(name, path)\`, \`unload_lora(name)\` via \`/v1/load_lora_adapter\` / \`/v1/unload_lora_adapter\`.
  - Also provide \`LocalHFScorer(model_dir)\` (CPU/GPU HF fallback implementing the same Scorer) so the
    orchestrator's cpu-smoke mode and tests work without vLLM.
- \`coalition.py\`: \`build_coalition(members: list[tuple[str, float]], out_dir, max_lora_rank) -> str\` where
  members are (adapter_dir, coefficient). Exact rank concatenation per target module:
  \`B_sum = [c1*(a1/r1)*B1, c2*(a2/r2)*B2, ...]\`, \`A_sum = [A1; A2; ...]\`, output adapter with
  r = sum(r_i), alpha = r (scale 1). If sum(r_i) > max_lora_rank, compress: thin QR on B_sum and A_sum^T,
  SVD of the small core, truncate to max_lora_rank (report approximation error). Deterministic output.
  Hash of output recorded.
- \`benchmark.py\`: CLI sweeping concurrency / max_loras / batch sizes / prefix caching; reports tokens/s and
  sequences/s and loss-eval throughput; writes JSON.
- Tests: \`tests/test_eval_server*.py\` using a fake HTTP server or LocalHFScorer on tiny; coalition math
  verified against explicitly summed deltas.

## 6. Module C — Protocol (\`teutonic_m1.protocol\`)

- \`crypto.py\`: validator keypair \`generate_keypair() -> (public_hex, private_hex)\` (X25519).
  \`encrypt_lora(adapter_dir, recipient_public_hex, out_path) -> commitment_hex\` (pack dir to a deterministic
  tar, encrypt with ephemeral X25519 + HKDF-SHA256 + AES-256-GCM, or NaCl SealedBox);
  \`decrypt_lora(enc_path, private_hex, out_dir) -> adapter_dir\`; \`commitment_hash(enc_path) -> sha256 hex\`.
  Tampering must fail authentication.
- \`quorum.py\`: \`MockLedger(k=16, max_wait_blocks=..., bucket_dir=...)\`: \`open_epoch(epoch, start_block)\`,
  \`commit(uid, epoch, commitment_hex, bucket_key, block)\` (1 commitment per UID per epoch; reject duplicates and
  commits after cutoff), cutoff lock when K distinct commitments reached OR max-wait timeout elapses,
  \`is_closed(epoch, now_block)\`, \`closed_commitments(epoch)\`. Shared bucket = local directory (S3-compatible
  optional). After close, validator decrypts and immediately publishes plaintext LoRAs to a public dir.
- \`shapley.py\`: \`score_epoch(scorer, base_loss_tokens, submissions: dict[uid, adapter_dir], *, n_permutations,
  max_lora_rank, coalition_builder, seed, screen_cfg) -> list[MinerScore]\`.
  Pass 1 individual screen vs base loss: drop NaN/inf losses, non-finite or norm-violating LoRAs
  (max Frobenius norm of delta / adapter norm threshold), and LoRAs worse than base (individual loss >= base).
  Pass 2 Monte-Carlo permutation prefixes over survivors; each prefix evaluated as a coalition LoRA via the
  scorer; marginal contribution = loss(prefix) - loss(prefix + i) (positive = improvement).
  Then reward weights w_i = max(0, phi_i)/sum max(0, phi_j).
- \`merge.py\`: \`merge_loras(base_dir, weighted: list[tuple[adapter_dir, weight]], out_dir, epoch) -> MergeManifest\`:
  deterministic FP32 merge W += sum_i w_i * (alpha_i/r_i) * B_i @ A_i into base weights, save bf16 safetensors,
  write canonical JSON manifest (sorted keys, fixed float formatting): rankings, Shapley scores, exact merge
  weights, merged LoRA hashes, base hash before/after.
- Tests: \`tests/test_protocol*.py\`: crypto roundtrip + tamper detection; quorum K/timeout/duplicate rules;
  Shapley on additive toy game equals exact Shapley; poison rejection; merge determinism.

## 7. Module D — Data & Trainer (\`teutonic_m1.data\`, \`teutonic_m1.trainer\`)

- \`teutonic_dataset.py\`: read manifest.json; read \`*.documents.npy\` index; HTTP Range GET on \`.utf8\`
  shards; verify SHA256 where manifest provides it; strict UTF-8 decode; tokenize with the pinned tokenizer
  (cache tokenizer locally). \`EpochSampler(seed, cache_dir)\` with
  \`sample_epoch(epoch, n_miners, train_tokens_per_miner, eval_tokens, seq_len) -> EpochData\` returning disjoint
  miner train token arrays and an eval token array, deterministic given (seed, epoch), eval slice different each
  epoch. Local cache so repeated access is fast. Provide an offline fallback (small local text fixture) for tests.
- \`train_lora.py\`: CLI \`python -m teutonic_m1.trainer.train_lora --base <dir> --tokens <npy> --out <dir>
  [--rank 16 --alpha 32 --steps N --lr .. --batch .. --seq-len .. --device cuda|cpu --mode sft|ascent|noise --seed]\`
  bf16 (CPU: fp32) PyTorch LoRA trainer on the target modules above, writing PEFT-format adapter dir.
  \`train_mock_miners(base_dir, epoch_data, n_miners, out_dir, poison: dict[uid, "ascent"|"noise"]) -> list[LoraRef]\`
  trains N miners on disjoint slices plus optional adversarial LoRAs (gradient ascent or high-noise) to exercise
  the poison filter.
- Tests: \`tests/test_data*.py\`, \`tests/test_trainer*.py\` (tiny model, a few steps; loss decreases on the tiny model).

## 8. Module E — Orchestrator (\`teutonic_m1.orchestrator\`)

- \`run_mock_trial.py\`: CLI \`python -m teutonic_m1.orchestrator.run_mock_trial --mode cpu-smoke|live-b300
  --epochs N --miners M --k K --out <dir> [...]\`.
  Per epoch: sample data -> train mock miners (incl. poison) -> miners encrypt to validator pubkey -> upload to
  bucket + commit -> quorum close -> decrypt + verify commitment -> publish -> screen + Shapley via scorer ->
  reward weights -> deterministic FP32 merge -> record eval loss of new base on next epoch's eval slice.
  cpu-smoke: tiny model, LocalHFScorer, CPU. live-b300: 35B base served by the eval server on the B300, trainer on
  a GPU. Verifies: encryption/decryption roundtrip, poison rejection, Shapley scoring, merge determinism (re-merge
  and compare hashes), and eval loss reduction across epochs. Writes \`trial_report.json\` + \`summary.md\`.
  Resolve modules lazily; tolerate missing optional pieces with a clear error.
- Tests: \`tests/test_orchestrator*.py\` running cpu-smoke for 2 epochs with fakes if modules are missing.

## 9. Merge order

Threads commit on their own worktree branches. Integration (merge all branches into main, run the full
cpu-smoke, then live B300) happens afterwards by the coordinator.
