"""MAIN4 document sampling and independent TP1 replicas for mini channels."""

import json
import logging
import math
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from teutonic.evaluation.packed_text import (
    DatasetReader,
    PackedDataset,
    effective_target_tokens,
    effective_token_budget,
    read_client,
    resolve_catalog,
)
from teutonic.evaluation.sample_receipts import sample_receipt
from teutonic.evaluator.horizon import file_hash
from teutonic.evaluator.mini_policy import (
    HORIZON_REPO,
    HORIZON_REVISION,
    TOKENIZERS,
    mini_verdict,
)
from teutonic.evaluator.mini_pool import mini_pool
from teutonic.evaluator.mini_sampling import shared_targets
from teutonic.evaluator.text_pipeline import TextTokenizer
from teutonic.evaluator.text_prefetch import prefetched_text_batches
from teutonic.evaluator.text_sampling import (
    MAX_DOCUMENT_BYTES,
    sample_document_batches,
    sampling_metadata,
)
from teutonic.evaluator.vllm_runtime import runtime_identity, wait_for_gpu_release

KIMI_TOKENIZER_FILES = {
    "encoding_k3.py": "12f5e7ef583339f0bf489a37072d535fa86ec4da1e9fbd2f159cd7ab3cf739a2",
    "tokenization_kimi.py": "204ee39fbf13a6d6608b0d3ca1b4b04a14ac5f0a062a7fdee02e61f5d936f9c6",
    "tokenizer_config.json": "9fc322181b8ec44236e148916aea4b6c2467b66ded7bfaff0efe623ad750b852",
}


# Gigatoken 0.11.0 and tiktoken 0.14.0 disagree on the character classes
# of these Unicode ranges. Recheck the ranges when changing either pin.
_KIMI_REFERENCE_CHARS = re.compile(
    r"[\u088f\u0c5c\u0cdc\u1acf-\u1add\u1ae0-\u1aeb\ua7ce-\ua7cf\ua7d2\ua7d4\ua7f1"
    r"\U00010940-\U00010959\U00010ec5-\U00010ec7\U00010efa-\U00010efb"
    r"\U00011b60-\U00011b67\U00011db0-\U00011ddb\U00011de0-\U00011de9"
    r"\U00016ea0-\U00016eb8\U00016ebb-\U00016ed3\U00016ff2-\U00016ff6"
    r"\U000187f8-\U000187ff\U00018d09-\U00018d1e\U00018d80-\U00018df2"
    r"\U0001e6c0-\U0001e6de\U0001e6e0-\U0001e6f5\U0001e6fe-\U0001e6ff"
    r"\U0002b73a-\U0002b73f\U0002cea2-\U0002cead\U000323b0-\U00033479]"
)
_KIMI_CHUNK = 400_000
_KIMI_RUN = 25_000
# Match only at run starts so a long run is scanned once.
_KIMI_LONG_RUN = re.compile(rf"(?<!\S)\S{{{_KIMI_RUN + 1},}}|(?<!\s)\s{{{_KIMI_RUN + 1},}}")


def _kimi_pieces(text):
    """Mirror the pinned Kimi split before BPE, including splits inside special tokens."""
    if len(text) <= _KIMI_RUN:
        yield text
        return
    for offset in range(0, len(text), _KIMI_CHUNK):
        chunk = text[offset : offset + _KIMI_CHUNK]
        start = 0
        for run in _KIMI_LONG_RUN.finditer(chunk):
            for end in range(run.start() + _KIMI_RUN, run.end(), _KIMI_RUN):
                yield chunk[start:end]
                start = end
        yield chunk[start:]


class KimiDocumentTokenizer:
    def __init__(self, snapshot, *, backend="gigatoken"):
        if backend not in ("gigatoken", "reference"):
            raise ValueError("unknown tokenizer backend")
        os.environ.setdefault("RAYON_NUM_THREADS", os.environ.get("TEUTONIC_TOKENIZER_THREADS", "8"))
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        # The snapshot's executable tokenizer and config are pinned by admission.
        cls = get_class_from_dynamic_module(
            "tokenization_kimi.TikTokenTokenizer",
            str(Path(snapshot).resolve()),
            local_files_only=True,
        )
        self.tokenizer = cls.from_pretrained(snapshot, local_files_only=True)
        if self.tokenizer.eos_id != TOKENIZERS[3].eos:
            raise ValueError("unexpected Kimi end-of-document token")
        self.fast = None
        self.lock = Lock()
        if backend == "gigatoken":
            import gigatoken

            self.fast = gigatoken.Tokenizer.from_tiktoken(
                Path(snapshot) / TOKENIZERS[3].filename,
                pretokenizer="kimi",
                special_tokens=self.tokenizer.special_tokens,
            )

    def encode(self, texts):
        # Sampling and scoring share this instance. Keep the document order
        # across mixed batches and append EOS only after rejoining all pieces.
        with self.lock:
            rows, pieces, owners = [], [], []
            for index, text in enumerate(texts):
                if self.fast is None or (not text.isascii() and _KIMI_REFERENCE_CHARS.search(text)):
                    rows.append(self.tokenizer.encode(text))
                else:
                    rows.append([])
                    for piece in _kimi_pieces(text):
                        pieces.append(piece)
                        owners.append(index)
            if pieces:
                encoded = self.fast.encode_batch_list(pieces)
                for index, tokens in zip(owners, encoded, strict=True):
                    rows[index].extend(tokens)
            for row in rows:
                row.append(self.tokenizer.eos_id)
            return rows


def mini_tokenizer(snapshot, channel_id, backend):
    if channel_id == 3:
        return KimiDocumentTokenizer(snapshot, backend=backend)
    return TextTokenizer(snapshot, backend=backend, eos_token_id=TOKENIZERS[channel_id].eos)


def validate_mini_snapshot(snapshot, channel_id):
    path = Path(snapshot)
    config = json.loads((path / "config.json").read_text())
    expected = {
        "model_type": "mimo_v2",
        "hidden_size": 1536,
        "num_hidden_layers": 23,
        "num_attention_heads": 24,
        "n_routed_experts": 80,
        "sliding_window": 1024,
        "sliding_window_size": 1024,
        "add_swa_attention_sink_bias": False,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("mini channel expects the Teutonic-mini architecture")
    files = {
        TOKENIZERS[channel_id].filename: TOKENIZERS[channel_id].sha256,
        "configuration_mimo_v2.py": "4ecf7496d022aeca24e58d523302d3ea1ad78784e8bc50b3af7134526c623d80",
        "modeling_mimo_v2.py": "08ee07cc45353e4bf01c7e2d207764f561f24c14d2bc258497928cd81f0c3f37",
    }
    if channel_id == 3:
        files.update(KIMI_TOKENIZER_FILES)
    if any(file_hash(path / name) != wanted for name, wanted in files.items()):
        raise ValueError(
            "snapshot does not match the channel tokenizer or supported MiMo implementation"
        )
    if config.get("auto_map") != {
        "AutoConfig": "configuration_mimo_v2.MiMoV2Config",
        "AutoModel": "modeling_mimo_v2.MiMoV2Model",
        "AutoModelForCausalLM": "modeling_mimo_v2.MiMoV2ForCausalLM",
    }:
        raise ValueError("mini snapshot has an unexpected custom code mapping")
    return {
        "architecture": "MiMoV2ForCausalLM",
        "sliding_window": config["sliding_window"],
        "learned_swa_sink_bias": config["add_swa_attention_sink_bias"],
        "n_layers": config["num_hidden_layers"],
    }


def mini_snapshots(channel_id, king, challenger):
    """Use the request-resolved competitors; only the reference model is fixed."""
    snapshots = {"king": king, "challenger": challenger}
    if channel_id in (1, 4):
        from huggingface_hub import snapshot_download

        snapshots["horizon"] = snapshot_download(HORIZON_REPO, revision=HORIZON_REVISION)
    return snapshots


def _bpb_progress(verdict, n_bootstrap):
    """Public metrics for one frozen prefix of the paired document stream."""
    rules = verdict["rules"]
    metrics = {}
    for key, prefix in (("horizon_deficit", "horizon"), ("raw_bpb", "raw")):
        if key in rules:
            rule = rules[key]
            metrics.update(
                checkpoint_documents=verdict["n_sequences"],
                bootstraps=n_bootstrap,
                threshold=rule["delta_threshold"],
            )
            metrics[f"{prefix}_mu_hat"] = rule["mu_hat"]
            metrics[f"{prefix}_lcb"] = rule["lcb"]
            if prefix == "horizon":
                metrics["horizon_documents"] = rule["n_scoring_sequences"]
    return metrics


def run_mini_duel(base, req, channel_id, king, challenger, on_phase, check):
    snapshots = mini_snapshots(channel_id, king, challenger)
    backend = os.environ.get("TEUTONIC_TOKENIZER_BACKEND", "gigatoken")
    tokenizer = mini_tokenizer(king, channel_id, backend)
    horizon = (
        TextTokenizer(snapshots["horizon"], backend=backend) if "horizon" in snapshots else None
    )
    limits = {"king": req.max_document_tokens, "challenger": req.max_document_tokens}
    if horizon:
        config = json.loads((Path(snapshots["horizon"]) / "config.json").read_text())
        limits["horizon"] = config["max_position_embeddings"]
    mix = req.packed_dataset
    reader = DatasetReader(read_client(max_pool_connections=208))
    targets = None
    if mix.get("format") == "teutonic-mini-shared-mix-v1":
        parent = reader.json(mix["parent_mix"])
        targets = shared_targets(mix, parent, mix["token_budget"])
        mix = parent
    target_tokens = (
        effective_target_tokens(targets) if targets is not None else effective_token_budget(mix)
    )
    summaries, documents = [], []
    paired_tokens = 0
    metrics = {}
    checkpoint = None
    next_decile = 1

    def report_progress(info, *, finished=False):
        # A worker's counters cover a single replica. Keep the last paired batch
        # progress during scoring and context reloads. Whole documents can overshoot.
        percent = min(99.9, 100 * paired_tokens / target_tokens) if target_tokens else 0.0
        on_phase(
            {
                **info,
                "channel_id": channel_id,
                "completed_sequences": len(documents),
                "mini_progress": {
                    **metrics, "paired_tokens": paired_tokens, "target_tokens": target_tokens,
                },
                "percent": 100.0 if finished else percent,
            }
        )

    losses = {role: [] for role in snapshots}
    counts = {role: [] for role in snapshots}
    sizes = []

    def compare(n):
        # Lists only grow. Take the same immutable prefix for every role, even
        # when the next batch has already finished on the GPUs.
        return mini_verdict(
            channel_id, losses["king"][:n], losses["challenger"][:n], sizes[:n],
            reference_nll=losses["horizon"][:n] if horizon else None,
            bootstrap_seed=req.bootstrap_seed, alpha=req.alpha, n_bootstrap=req.n_bootstrap,
        )

    wait_for_gpu_release(base._gpu_ids)
    runtime = runtime_identity()
    with tempfile.TemporaryDirectory(dir=base.SHARD_CACHE_DIR) as directory, ExitStack() as stack:
        dataset = PackedDataset(reader, mix["dataset"], text_cache=Path(directory))
        catalog = resolve_catalog(dataset, reader.json(mix["sampling"]))

        def measure(doc):
            if doc.byte_length > MAX_DOCUMENT_BYTES:
                return None
            text = dataset.text(doc)
            size = len(tokenizer.encode([text])[0])
            if not 2 <= size < limits["king"] or (
                horizon and not 2 <= len(horizon.encode([text])[0]) < limits["horizon"]
            ):
                return None
            return size - 1

        batches = sample_document_batches(
            dataset,
            catalog,
            mix,
            base.dataset_seed(req),
            summaries=summaries,
            mini=True,
            targets=targets,
            measure_tokens=measure,
            candidate_text_workers=128,
            batch_documents=128,
        )
        groups = stack.enter_context(prefetched_text_batches(dataset, batches))
        reads = stack.enter_context(ThreadPoolExecutor(16))
        previews = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="mini-preview"))
        score, reports = stack.enter_context(
            mini_pool(snapshots, base._gpu_ids, directory, runtime, report_progress, limits, channel_id)
        )
        for group in groups:
            check()
            texts = list(reads.map(dataset.text, group))
            mini = tokenizer.encode(texts)
            tokens = {"king": mini, "challenger": mini}
            if horizon:
                tokens["horizon"] = horizon.encode(texts)
            batch = score(group, tokens)
            for role, result in batch.items():
                losses[role].extend(result)
                counts[role].extend(len(row) - 1 for row in tokens[role])
            documents.extend(group)
            sizes.extend(d.byte_length for d in group)
            # Both competitors scored the same tokens. Count each target once,
            # excluding the first token and any separate Horizon tokenization.
            paired_tokens += sum(len(row) - 1 for row in mini)
            if channel_id in (3, 4):
                for k, c in zip(batch["king"], batch["challenger"], strict=True):
                    metrics["wins"] = metrics.get("wins", 0) + int(c < k)
                    metrics["ties"] = metrics.get("ties", 0) + int(c == k)
            # At most one CPU bootstrap in flight. Never queue stale checkpoints
            # or let an optional preview failure decide the duel.
            if checkpoint is not None and checkpoint.done():
                try:
                    metrics.update(_bpb_progress(checkpoint.result(), req.n_bootstrap))
                except Exception:
                    logging.getLogger(__name__).exception("MINI preview unavailable")
                checkpoint = None
            if (channel_id != 3 and checkpoint is None and paired_tokens < target_tokens
                    and paired_tokens * 10 >= next_decile * target_tokens):
                checkpoint = previews.submit(compare, len(documents))
                next_decile = paired_tokens * 10 // target_tokens + 1
            report_progress({"phase": "mini_scoring"})
        report_progress({"phase": "mini_finalizing"}, finished=True)
        metadata = sampling_metadata(documents, summaries)
        receipt = sample_receipt(dataset, documents)
    scored_targets = {
        role: sum(row["scored_tokens"] for row in reports[role]) for role in snapshots
    }
    if scored_targets != {role: sum(values) for role, values in counts.items()}:
        raise ValueError("GPU scored-target counts disagree with the role tokenizers")
    verdict = compare(len(documents))
    if channel_id != 3:
        metrics.update(_bpb_progress(verdict, req.n_bootstrap))
        report_progress({"phase": "mini_finalizing"}, finished=True)
    samples = {
        "documents": [asdict(d) for d in documents],
        "king_nll": losses["king"],
        "challenger_nll": losses["challenger"],
        "scored_tokens": counts["king"],
    }
    if horizon:
        samples.update(
            reference_nll=losses["horizon"],
            reference_scored_tokens=counts["horizon"],
            reference_model={"repository": HORIZON_REPO, "revision": HORIZON_REVISION},
        )
    verdict.update(
        sample_receipt=receipt,
        sample_results=samples,
        avg_king_token_loss=math.fsum(losses["king"]) / sum(counts["king"]),
        avg_challenger_token_loss=math.fsum(losses["challenger"]) / sum(counts["challenger"]),
    )
    metadata.update(
        scored_targets=scored_targets,
        max_seq_len=max(counts["king"]) + 1,
        tokenizer_sha256=TOKENIZERS[channel_id].sha256,
    )
    return verdict, metadata, {"roles": reports, "runtime": runtime}
