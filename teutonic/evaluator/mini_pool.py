"""One independent TP1 engine per active role on each of eight GPUs."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from teutonic.evaluator.mini_policy import TOKENIZERS
from teutonic.evaluator.mimo_pool import balanced_groups
from teutonic.evaluator.vllm_runtime import Worker, wait_for_gpu_release

# On H200 the three shared roles peaked at ~83 GiB excluding their KV caches
# with 8192-token prefill. Keep headroom for weights, logits and CUDA workspaces.
SHARED_NON_KV_BYTES_PER_ROLE = 32 * 1024**3
PREFILL_TOKENS = 8192
MINI_ENV = {"PYTORCH_ALLOC_CONF": "expandable_segments:True", "OMP_NUM_THREADS": "2"}


def free_gpu_bytes(gpu_ids):
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id=" + ",".join(map(str, gpu_ids)),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    free_mib = [int(value) for value in result.stdout.splitlines()]
    if len(free_mib) != len(gpu_ids):
        raise RuntimeError("could not measure free memory for every mini replica")
    return min(free_mib) * 1024**2


def cache_bytes(role, context):
    # BF16 keys and values, 8 KV heads of width 128. For mini, use its wider
    # attention across 24 padded layers to bound both full and sliding attention.
    layers = 36 if role == "horizon" else 24
    chunks = (context + PREFILL_TOKENS - 1) // PREFILL_TOKENS
    return (chunks + 1) * PREFILL_TOKENS * layers * 8 * 128 * 2 * 2


def shared_cache_bytes(role, context):
    return max(6 * 1024**3, cache_bytes(role, context))


def mini_settings(role, context, *, exclusive=False):
    options = dict(
        trust_remote_code=True,
        model_impl="vllm",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=context,
        kv_cache_memory_bytes=shared_cache_bytes(role, context),
        gpu_memory_utilization=0.26,
        seed=42,
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_num_seqs=32,
        max_num_batched_tokens=PREFILL_TOKENS,
    )
    if exclusive:
        options["kv_cache_memory_bytes"] = cache_bytes(role, context)
        options["max_num_seqs"] = 1
        options["gpu_memory_utilization"] = 0.9
    if role != "horizon":
        options.update(
            attention_config={"backend": "TRITON_ATTN_DIFFKV"}, enable_expert_parallel=True
        )
    return options


class MiniWorker(Worker):
    def __init__(self, *args, eos_token_id, exclusive=False, **kwargs):
        self.eos_token_id = eos_token_id
        self.exclusive = exclusive
        super().__init__(*args, **kwargs)
        self.report["exclusive"] = exclusive

    def _settings(self, role, gpu_ids, max_model_len):
        if len(gpu_ids) != 1:
            raise ValueError("mini replicas require exactly one GPU")
        return mini_settings(role, max_model_len, exclusive=self.exclusive)

    def _command(self, role, snapshot, write_fd, gpu_ids):
        args = [
            *super()._command(role, snapshot, write_fd, gpu_ids),
            "--mini",
            "--document-eos",
            str(self.eos_token_id),
        ]
        if self.exclusive:
            args.append("--mini-exclusive")
        return args

    def _environment(self, role, gpu_ids):
        env = super()._environment(role, gpu_ids)
        env.update(MINI_ENV)
        return env


@contextmanager
def mini_pool(snapshots, gpu_ids, directory, identity, on_phase, limits, channel_id):
    if len(set(gpu_ids)) != 8 or len(gpu_ids) != 8:
        raise ValueError("mini channels require eight distinct GPUs")
    shared_budget = free_gpu_bytes(gpu_ids) - len(snapshots) * SHARED_NON_KV_BYTES_PER_ROLE
    reports = {role: [] for role in snapshots}
    with ExitStack() as lifetime:
        executor = lifetime.enter_context(ThreadPoolExecutor(max_workers=8 * len(snapshots)))
        workers = lifetime.enter_context(ExitStack())
        engines = {}
        capacities = {}
        generation = 0

        def configure(contexts, exclusive):
            nonlocal generation
            if contexts.keys() == engines.keys() and all(
                capacities[r] >= n for r, n in contexts.items()
            ):
                return
            if engines:
                workers.close()
                engines.clear()
                wait_for_gpu_release(gpu_ids)
            generation += 1
            capacities.update(contexts)
            for role, context in contexts.items():
                replicas = [
                    workers.enter_context(
                        MiniWorker(
                            role,
                            snapshots[role],
                            [gpu],
                            directory,
                            identity,
                            on_phase,
                            worker_id=f"{role}-{gpu}-generation{generation}",
                            max_model_len=context,
                            exclusive=exclusive,
                            eos_token_id=1 if role == "horizon" else TOKENIZERS[channel_id].eos,
                        )
                    )
                    for gpu in gpu_ids
                ]
                engines[role] = replicas
                reports[role].extend(w.report for w in replicas)
            for replicas in engines.values():
                for worker in replicas:
                    worker.wait_ready()

        def dispatch(indices, docs, tokens, results):
            pending = []
            for role, replicas in engines.items():
                rows = tokens[role]
                for worker, group in zip(replicas, balanced_groups(indices, rows, 8), strict=True):
                    if group:
                        future = executor.submit(
                            worker.score, [docs[i] for i in group], [rows[i] for i in group]
                        )
                        pending.append((role, group, future))
            for role, group, future in pending:
                for i, row in zip(group, future.result(), strict=True):
                    results[role][i] = row["nll"]

        def score(docs, tokens):
            if (
                tokens.keys() != snapshots.keys()
                or not docs
                or any(len(rows) != len(docs) for rows in tokens.values())
            ):
                raise ValueError("unaligned mini document batch")
            contexts = {}
            for role, rows in tokens.items():
                if any(not 2 <= len(row) < limits[role] for row in rows):
                    raise ValueError(
                        "document outside checkpoint context; whole documents required"
                    )
                # Include one generation slot, as in channel 0. Round up to prefill
                # chunks so slightly longer batches can reuse the loaded workers.
                required = max(map(len, rows)) + 1
                chunks = (required + PREFILL_TOKENS - 1) // PREFILL_TOKENS
                contexts[role] = min(limits[role], chunks * PREFILL_TOKENS)
            results = {role: [None] * len(docs) for role in snapshots}
            indices = range(len(docs))
            if sum(shared_cache_bytes(r, n) for r, n in contexts.items()) <= shared_budget:
                configure(contexts, False)
                dispatch(indices, docs, tokens, results)
            else:
                for role, context in contexts.items():
                    configure({role: context}, True)
                    dispatch(indices, docs, tokens, results)
            return results

        yield score, reports
