"""MAIN4 whole-document sampling and paired MiMo scoring."""

import math
import os
import shutil
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby, islice
from pathlib import Path
from threading import Lock

from teutonic.evaluation.masking import DOCUMENT_EOS_TOKEN_ID
from teutonic.evaluation.packed_text import (
    ESTIMATED_DATASETS, DatasetReader, PackedDataset, digest, effective_token_budget, read_client, resolve_catalog,
)
from teutonic.evaluation.sample_receipts import sample_receipt
from teutonic.evaluation.reference_policy import raw_bpb_verdict
from teutonic.evaluator.document_progress import DocumentProgress
from teutonic.evaluator.gpu_profile import parallel_strategy
from teutonic.evaluator.horizon import REVISION, file_hash
from teutonic.evaluator.horizon_pipeline import BACKEND as REFERENCE_BACKEND
from teutonic.evaluator.horizon_pipeline import MAX_REQUEST_DOCUMENTS, MAX_REQUEST_TOKENS
from teutonic.evaluator.mimo_pool import MiMoPool
from teutonic.evaluator.text_pipeline import TextTokenizer, prepared_batches
from teutonic.evaluator.text_prefetch import prefetched_text_batches
from teutonic.evaluator.text_sampling import (
    MAX_CANDIDATE_TEXT_WORKERS,
    MAX_DOCUMENT_BYTES,
    prefetched_document_batches,
    sample_document_batches,
    sampling_metadata,
)
from teutonic.evaluator.vllm_runtime import runtime_identity, wait_for_gpu_release
from teutonic.evaluator.vllm_score import BACKEND as MIMO_BACKEND

# Canonical text plus native EOS; first raw token unscored, EOS scored.
TEXT_POLICY = "raw-text-native-eos-no-bos-first-unscored"


def reference_batches(dataset, documents, tokenizer):
    """Enough micro-batches to fill eight stages, bounded by text and token sizes."""
    with closing(prepared_batches(dataset, documents, tokenizer,
                                  batch_documents=MAX_REQUEST_DOCUMENTS, max_tokens=524287)) as batches:
        for group, sequences in batches:
            chunk_docs, chunk_tokens, total = [], [], 0
            for doc, tokens in zip(group, sequences, strict=True):
                if chunk_docs and total + len(tokens) > MAX_REQUEST_TOKENS:
                    yield chunk_docs, chunk_tokens
                    chunk_docs, chunk_tokens, total = [], [], 0
                if len(tokens) > MAX_REQUEST_TOKENS:
                    raise ValueError("Horizon document exceeds request bound; no truncation")
                chunk_docs.append(doc)
                chunk_tokens.append(tokens)
                total += len(tokens)
            if chunk_docs:
                yield chunk_docs, chunk_tokens


def paired_batches(dataset, documents, tokenizer, cached, max_tokens):
    """Use the pretokenized document IDs directly, preserving selected document order."""
    for measured, group in groupby(documents, key=lambda doc: doc.doc_id in cached):
        if measured:
            while batch := list(islice(group, 128)):
                yield batch, [cached.pop(doc.doc_id) for doc in batch]
        else:
            with closing(prepared_batches(dataset, group, tokenizer, batch_documents=128,
                                          max_tokens=max_tokens)) as batches:
                yield from batches


class ReferenceCache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, nll REAL NOT NULL, tokens INTEGER NOT NULL)")

    def get(self, key):
        row = self.db.execute("SELECT nll,tokens FROM scores WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        if not math.isfinite(row[0]) or row[0] < 0 or row[1] < 1:
            raise ValueError("invalid cached reference score")
        return row

    def put(self, key, nll, tokens):
        if not math.isfinite(nll) or nll < 0 or type(tokens) is not int or tokens < 1:
            raise ValueError("invalid reference score")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?)", (key, nll, tokens))

    def close(self):
        self.db.close()


@lru_cache(maxsize=1)
def backend_versions():
    versions = {}
    for package in ("torch", "transformers", "accelerate", "tokenizers", "gigatoken"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def reference_key(doc, tokenizer_hash, code_hash, runtime=None):
    return digest({"checkpoint": REVISION, "tokenizer": tokenizer_hash, "text": doc.text_sha256,
                   "bytes": doc.byte_length, "text_policy": TEXT_POLICY,
                   "backend": REFERENCE_BACKEND, "scorer_code": code_hash,
                   "dependencies": backend_versions(), "runtime": runtime})


def validate_tokenizers(king_snapshot, challenger_snapshot):
    if file_hash(Path(king_snapshot) / "tokenizer.json") != file_hash(Path(challenger_snapshot) / "tokenizer.json"):
        raise ValueError("king/challenger tokenizer mismatch")


def run_document_duel(base, req, king_snapshot, challenger_snapshot, on_phase, *,
                      prepare_models=None, prepare_sampling_tokenizer=None, check_preparation=None):
    if prepare_models is None:
        validate_tokenizers(king_snapshot, challenger_snapshot)
    base.SHARD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Automatic cleanup also applies when preparation or inference fails.
    with tempfile.TemporaryDirectory(prefix="duel-text-", dir=base.SHARD_CACHE_DIR) as cache_dir:
        try:
            return _run_document_duel(base, req, king_snapshot, challenger_snapshot, on_phase, cache_dir,
                                      prepare_models=prepare_models, prepare_sampling_tokenizer=prepare_sampling_tokenizer,
                                      check_preparation=check_preparation)
        except BaseException:
            # Preserve diagnostic logs, but never retain corpus text after a duel.
            destination = base.SHARD_CACHE_DIR / "failed-workers" / Path(cache_dir).name
            for log in Path(cache_dir).glob("*.log"):
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, destination / log.name)
            raise


def _run_document_duel(base, req, king_snapshot, challenger_snapshot, on_phase, cache_dir, *,
                       prepare_models=None, prepare_sampling_tokenizer=None, check_preparation=None):
    def check():
        if check_preparation is not None:
            check_preparation()

    check()
    if len(base._gpu_ids) != 8 or len(set(base._gpu_ids)) != 8:
        raise ValueError("document evaluation requires eight distinct GPUs")
    if base._model_worker_pool is not None:
        base._model_worker_pool.close()
        base._model_worker_pool = None

    mix = req.packed_dataset
    budget = max(1, effective_token_budget(mix))
    progress = DocumentProgress(0, on_phase, token_budget=budget)
    documents, summaries = [], []
    sampling_timing = {"seconds": 0.0}
    measured_sequences = {}
    dataset = None
    tokenizer = None
    sampling_inputs = None
    tokenizer_lock = Lock()

    def verified_models():
        if prepare_models is None:
            return king_snapshot, challenger_snapshot
        snapshots = prepare_models()
        validate_tokenizers(*snapshots)
        return snapshots

    def get_tokenizer():
        # The sampler can start with pinned tokenizer files during a weight download.
        # Both readers share one tokenizer and one snapshot verification future.
        nonlocal tokenizer, sampling_inputs
        with tokenizer_lock:
            if tokenizer is None:
                if not models.done() and prepare_sampling_tokenizer is not None:
                    sampling_inputs = prepare_sampling_tokenizer(Path(cache_dir) / "sampling-tokenizer")
                snapshot = sampling_inputs[0] if sampling_inputs is not None else models.result()[0]
                tokenizer = TextTokenizer(
                    snapshot, eos_token_id=DOCUMENT_EOS_TOKEN_ID,
                    backend=os.environ.get("TEUTONIC_TOKENIZER_BACKEND", "gigatoken"),
                )
            return tokenizer

    def measure_tokens(doc):
        if doc.byte_length > MAX_DOCUMENT_BYTES:
            return None
        tokens = get_tokenizer().encode([dataset.text(doc)])[0]
        context_limit = sampling_inputs[1] if sampling_inputs is not None else req.max_document_tokens
        if not 2 <= len(tokens) < context_limit:
            return None
        measured_sequences[doc.doc_id] = tokens
        return len(tokens)

    def staged_batches():
        nonlocal dataset
        progress({"phase": "dataset_loading"})
        reader = DatasetReader(read_client(max_pool_connections=64 + MAX_CANDIDATE_TEXT_WORKERS + 16))
        dataset = PackedDataset(reader, mix["dataset"], text_cache=cache_dir)
        catalog = resolve_catalog(dataset, reader.json(mix["sampling"]))
        check()
        progress({"phase": "sampling_documents"})
        candidate_workers = int(os.environ.get("TEUTONIC_CANDIDATE_TEXT_WORKERS", MAX_CANDIDATE_TEXT_WORKERS))
        batches = sample_document_batches(
            dataset, catalog, mix, base.dataset_seed(req), summaries=summaries,
            measure_tokens=measure_tokens, candidate_text_workers=candidate_workers, batch_documents=128,
        )
        selected = 0
        with prefetched_document_batches(batches, timing=sampling_timing) as groups:
            with prefetched_text_batches(dataset, groups) as staged:
                for batch in staged:
                    check()
                    selected += len(batch)
                    progress.selected(selected)
                    yield batch
        progress({"phase": "documents_selected"})

    def token_batches(staged):
        verified_tokenizer = get_tokenizer()
        if sampling_inputs is not None:
            tokenizer_snapshot, context_limit = sampling_inputs
            if (context_limit != req.max_document_tokens
                    or file_hash(Path(king_snapshot) / "tokenizer.json") != file_hash(tokenizer_snapshot / "tokenizer.json")):
                raise ValueError("sampling tokenizer or context limit disagrees with the verified MiMo snapshots")
        for batch in staged:
            check()
            with closing(paired_batches(dataset, batch, verified_tokenizer, measured_sequences,
                                        req.max_document_tokens - 1)) as prepared:
                yield from prepared

    king, challenger, counts = [], [], []
    maximum_length = input_tokens = 0
    next_checkpoint = 1
    verdict = None

    def checkpoint():
        return raw_bpb_verdict(
            king, challenger, [d.byte_length for d in documents],
            bootstrap_seed=req.bootstrap_seed, n_bootstrap=req.n_bootstrap,
            alpha=req.alpha, delta_threshold=req.delta_threshold,
        )

    def provisional(result):
        return {
            "provisional_mu_hat": result["mu_hat"],
            "provisional_lcb": result["lcb"],
            "provisional_n_sequences": result["n_sequences"],
            "provisional_n_bootstrap": req.n_bootstrap,
        }

    # Stage descriptors and verified text during downloads. Once the snapshots are
    # ready, preload all replicas concurrently with tokenizing the first batches.
    with ExitStack() as resources:
        executor = resources.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="main4-models"))
        waiting = time.monotonic()
        models = executor.submit(verified_models)
        staged = resources.enter_context(prefetched_document_batches(staged_batches(), depth=16))
        king_snapshot, challenger_snapshot = models.result()
        preparation_wait = time.monotonic() - waiting
        check()
        runtime = runtime_identity()
        wait_for_gpu_release(base._gpu_ids)
        progress.begin_paired()
        started = time.monotonic()
        pool = resources.enter_context(MiMoPool(
            king_snapshot, challenger_snapshot, base._gpu_ids, cache_dir, runtime, progress,
        ))
        ready = resources.enter_context(prefetched_document_batches(token_batches(staged)))
        pool.preload()
        for group, sequences in ready:
            check()
            maximum_length = max(maximum_length, max(map(len, sequences)))
            k, c = pool.score(group, sequences)
            if len(k) != len(group) or len(c) != len(group):
                raise ValueError("incomplete paired document scores")
            documents.extend(group)
            king.extend(row["nll"] for row in k)
            challenger.extend(row["nll"] for row in c)
            counts.extend(len(t) - 1 for t in sequences)
            input_tokens += sum(
                len(tokens) if doc.dataset in ESTIMATED_DATASETS else doc.original_mimo_token_count
                for doc, tokens in zip(group, sequences, strict=True)
            )
            update = {}
            if input_tokens * 10 >= next_checkpoint * budget:
                verdict = checkpoint()
                update = provisional(verdict)
                next_checkpoint = input_tokens * 10 // budget + 1
            progress.paired_scored(len(king), update, input_tokens=input_tokens)
        if not documents or len(documents) != progress.total:
            raise ValueError("empty or incomplete MAIN4 document stream")
        if verdict is None or verdict["n_sequences"] != len(documents):
            verdict = checkpoint()
        progress.paired_scored(len(king), provisional(verdict), complete=True)

    metadata = sampling_metadata(documents, summaries)
    metadata["sampling_seconds"] = sampling_timing["seconds"]
    metadata["model_preparation_wait_seconds"] = preparation_wait
    workers = {"backend": {"mimo": MIMO_BACKEND}, "runtime": {"mimo": runtime},
               "roles": {"mimo_replicas": pool.reports},
               "model_parallel_strategy": parallel_strategy(), "scored_tokens": counts}
    # The 100% checkpoint uses all selected documents and is the final verdict.
    # Earlier checkpoints are display-only; they never stop or promote a duel.
    # Preserve ordinary token-weighted NLL for the historical loss chart.
    verdict.update(avg_king_token_loss=math.fsum(king) / sum(counts),
                   avg_challenger_token_loss=math.fsum(challenger) / sum(counts))
    metadata.update(dependencies=backend_versions(), scorer_runtime=workers["runtime"],
                    tokenization={"mimo": tokenizer.status()},
                    text_policy=TEXT_POLICY, max_seq_len=maximum_length, paired_scoring_seconds=time.monotonic()-started)
    verdict["sample_results"] = {"format": "packed-document-losses", "documents": [asdict(d) for d in documents],
                                 "scoring_policy": verdict["scoring_policy"],
                                 "sample_filter": verdict["sample_filter"],
                                 "scoring_included": [True] * len(documents),
                                 "king_nll": king, "challenger_nll": challenger,
                                 "scored_tokens": counts,
                                 "units": {"nll": "nats", "token_loss": "nats/token",
                                           "bits_per_byte": "bits/byte"}}
    samples = verdict["sample_results"]
    for role, losses in (("king", king), ("challenger", challenger)):
        samples[f"{role}_token_loss"] = [loss / count for loss, count in zip(losses, counts, strict=True)]
        samples[f"{role}_bits_per_byte"] = [
            loss / (math.log(2) * doc.byte_length)
            for loss, doc in zip(losses, documents, strict=True)
        ]
    verdict["sample_receipt"] = sample_receipt(dataset, documents, on_progress=progress.receipt_written)
    return verdict, metadata, workers
