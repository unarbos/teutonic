"""Document-only orchestration with disk-cached reference losses and bounded inputs."""

import math
import os
import shutil
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby, islice
from pathlib import Path

from teutonic.evaluation.masking import DOCUMENT_EOS_TOKEN_ID
from teutonic.evaluation.packed_text import DatasetReader, PackedDataset, ESTIMATED_DATASETS, digest, effective_token_budget, read_client, resolve_catalog
from teutonic.evaluation.sample_receipts import sample_receipt
from teutonic.evaluation.reference_policy import reference_verdict
from teutonic.evaluator.document_progress import DocumentProgress
from teutonic.evaluator.gpu_profile import parallel_strategy
from teutonic.evaluator.horizon import REPO, REVISION, file_hash
from teutonic.evaluator.horizon_pipeline import BACKEND as REFERENCE_BACKEND
from teutonic.evaluator.horizon_pipeline import MAX_REQUEST_DOCUMENTS, MAX_REQUEST_TOKENS
from teutonic.evaluator.horizon_pipeline_runtime import HorizonWorker
from teutonic.evaluator.horizon_pipeline_runtime import (
    runtime_identity as reference_runtime_identity,
)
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
                yield batch, [cached[doc.doc_id] for doc in batch]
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
    # One selected corpus on local disk: range-fetch once across the two GPU phases.
    # Automatic cleanup also applies when preparation or inference fails.
    with tempfile.TemporaryDirectory(prefix="duel-text-", dir=base._horizon_downloader.root) as cache_dir:
        try:
            return _run_document_duel(base, req, king_snapshot, challenger_snapshot, on_phase, cache_dir,
                                      prepare_models=prepare_models, prepare_sampling_tokenizer=prepare_sampling_tokenizer,
                                      check_preparation=check_preparation)
        except BaseException:
            # Preserve diagnostic logs, but never retain corpus text after a duel.
            destination = base._horizon_downloader.root / "failed-workers" / Path(cache_dir).name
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
    progress = DocumentProgress(0, on_phase, token_budget=effective_token_budget(req.packed_dataset))
    on_phase = progress
    on_phase({"phase": "dataset_loading"})
    # Retain connections for up to 64 index, 128 candidate and 16 selected-text readers.
    reader = DatasetReader(read_client(max_pool_connections=64 + MAX_CANDIDATE_TEXT_WORKERS + 16))
    mix = req.packed_dataset
    dataset = PackedDataset(reader, mix["dataset"], text_cache=cache_dir)
    catalog = resolve_catalog(dataset, reader.json(mix["sampling"]))
    documents, summaries, keys = [], [], []
    sampling_timing = {"seconds": 0.0}
    on_phase({"phase": "sampling_documents"})
    check()
    horizon = base._horizon_downloader.wait_ready(on_phase)
    tokenizer_hash = file_hash(horizon / "tokenizer.json")
    measured_sequences = {}
    sampling_tokenizer = None
    sampling_inputs = None
    horizon_tokenizer = None

    preparation_wait = 0.0

    def ensure_models():
        nonlocal prepare_models, king_snapshot, challenger_snapshot, preparation_wait
        if prepare_models is not None:
            started = time.monotonic()
            king_snapshot, challenger_snapshot = prepare_models()
            validate_tokenizers(king_snapshot, challenger_snapshot)
            preparation_wait += time.monotonic() - started
            prepare_models = None

    def measure_tokens(doc):
        nonlocal sampling_tokenizer, sampling_inputs, horizon_tokenizer
        if sampling_tokenizer is None:
            if prepare_sampling_tokenizer is not None:
                sampling_inputs = prepare_sampling_tokenizer(Path(cache_dir) / "sampling-tokenizer")
            if sampling_inputs is None:
                ensure_models()
            tokenizer_snapshot = sampling_inputs[0] if sampling_inputs is not None else king_snapshot
            sampling_tokenizer = TextTokenizer(
                tokenizer_snapshot, eos_token_id=DOCUMENT_EOS_TOKEN_ID,
                backend=os.environ.get("TEUTONIC_TOKENIZER_BACKEND", "gigatoken"),
            )
            horizon_tokenizer = TextTokenizer(horizon, backend=os.environ.get("TEUTONIC_REFERENCE_TOKENIZER_BACKEND", "gigatoken"))
        if doc.byte_length > MAX_DOCUMENT_BYTES:
            return None
        text = dataset.text(doc)
        tokens = sampling_tokenizer.encode([text])[0]
        context_limit = sampling_inputs[1] if sampling_inputs is not None else req.max_document_tokens
        if not 2 <= len(tokens) < context_limit:
            return None
        if not 2 <= len(horizon_tokenizer.encode([text])[0]) <= min(524287, MAX_REQUEST_TOKENS):
            return None
        measured_sequences[doc.doc_id] = tokens
        return len(tokens)

    candidate_workers = int(os.environ.get("TEUTONIC_CANDIDATE_TEXT_WORKERS", MAX_CANDIDATE_TEXT_WORKERS))
    batches = sample_document_batches(dataset, catalog, mix, base.dataset_seed(req), summaries=summaries,
                                      measure_tokens=measure_tokens, candidate_text_workers=candidate_workers)
    runtime = runtime_identity()
    reference_runtime = reference_runtime_identity()
    if len(base._gpu_ids) != 8 or len(set(base._gpu_ids)) != 8:
        raise ValueError("document evaluation requires eight distinct GPUs")
    scorer_hash = digest({"runtime": reference_runtime,
                          "tokenization": file_hash(Path(__file__).with_name("text_pipeline.py"))})
    runtime_hash = digest(reference_runtime)
    # Retire any baseline workers before allocating the vLLM engines.
    if base._model_worker_pool is not None:
        base._model_worker_pool.close()
        base._model_worker_pool = None
    resident = getattr(base, "_idle_horizon", None)
    if resident is None:
        wait_for_gpu_release(base._gpu_ids)
    cache = ReferenceCache(base._horizon_downloader.root / "reference-losses.sqlite")
    reports = {}
    tok = None
    reference_started = time.monotonic()
    try:
        # Score accepted batches while the bounded producer selects later documents.
        # Duplicate text is scored once, retaining every occurrence in the verdict.
        missing = {}
        reference_done = reference_tokens = 0
        worker = None
        with ExitStack() as resources:
            groups = resources.enter_context(prefetched_document_batches(batches, timing=sampling_timing))
            groups = resources.enter_context(prefetched_text_batches(dataset, groups))
            for batch in groups:
                check()
                documents.extend(batch)
                batch_keys = [reference_key(d, tokenizer_hash, scorer_hash, runtime_hash) for d in batch]
                keys.extend(batch_keys)
                progress.selected(len(documents))
                on_phase({"phase": "sampling_documents"})
                key_counts = Counter(batch_keys)
                key_tokens = Counter()
                pending = {}
                for doc, key in zip(batch, batch_keys, strict=True):
                    input_tokens = (len(measured_sequences[doc.doc_id]) if doc.dataset in ESTIMATED_DATASETS
                                    else doc.original_mimo_token_count)
                    key_tokens[key] += input_tokens
                    if cache.get(key) is None:
                        pending.setdefault(key, doc)
                    else:
                        reference_done += 1
                        reference_tokens += input_tokens
                if pending:
                    missing.update(pending)
                    if worker is None:
                        on_phase({"phase": "reference_prepare", "missing_documents": len(pending)})
                        tok = TextTokenizer(horizon, backend=os.environ.get("TEUTONIC_REFERENCE_TOKENIZER_BACKEND", "gigatoken"))
                        lease = (nullcontext(resident.acquire(horizon, reference_runtime, on_phase)) if resident is not None
                                 else HorizonWorker("horizon", horizon, base._gpu_ids, cache_dir, reference_runtime, on_phase))
                        worker = resources.enter_context(lease)
                    on_phase({"phase": "reference_scoring", "missing_documents": len(pending)})
                    key_by_id = {doc.doc_id: key for key, doc in pending.items()}
                    with closing(reference_batches(dataset, list(pending.values()), tok)) as prepared:
                        for group, sequences in prepared:
                            check()
                            for row in worker.score(group, sequences):
                                key = key_by_id[row["id"]]
                                cache.put(key, row["nll"], row["scored_tokens"])
                                reference_done += key_counts[key]
                                reference_tokens += key_tokens[key]
                            progress.reference_scored(reference_done, input_tokens=reference_tokens)
                            check()
                else:
                    progress.reference_scored(reference_done, input_tokens=reference_tokens)
            if worker is not None:
                reports["horizon"] = dict(worker.report)
        metadata = sampling_metadata(documents, summaries)
        metadata["sampling_seconds"] = sampling_timing["seconds"]
        if reference_done != len(documents):
            raise ValueError("incomplete streamed reference scores")
        progress.finish_sampling(len(documents))
        on_phase({"phase": "documents_selected", "total": len(documents), "digest": metadata["digest"]})
        progress.reference_scored(reference_done, input_tokens=reference_tokens)
        reference_scores = [cache.get(key) for key in keys]
        reference = [score[0] for score in reference_scores]
        reference_counts = [score[1] for score in reference_scores]
    except BaseException:
        if resident is not None:
            log_path = resident.directory / "horizon.log"
            if log_path.exists():
                shutil.copyfile(log_path, Path(cache_dir) / "horizon.log")
        raise
    finally:
        cache.close()
        # Also unload a preloaded Horizon when all reference scores were cached.
        if resident is not None:
            resident.release()
        wait_for_gpu_release(base._gpu_ids)
    metadata["reference_phase_seconds"] = time.monotonic() - reference_started
    progress.begin_paired()
    # Horizon has released every GPU. Only now may the verified MiMo snapshots
    # and their config/tokenizer/duplicate-policy checks open the paired phase.
    check()
    if prepare_models is not None:
        on_phase({"phase": "waiting_for_models"})
        ensure_models()
    if sampling_inputs is not None:
        tokenizer_snapshot, context_limit = sampling_inputs
        if (context_limit != req.max_document_tokens
                or file_hash(Path(king_snapshot) / "tokenizer.json") != file_hash(tokenizer_snapshot / "tokenizer.json")):
            raise ValueError("sampling tokenizer or context limit disagrees with the verified MiMo snapshots")
    metadata["model_preparation_wait_seconds"] = preparation_wait
    tokenizer = sampling_tokenizer or TextTokenizer(king_snapshot, eos_token_id=DOCUMENT_EOS_TOKEN_ID,
                              backend=os.environ.get("TEUTONIC_TOKENIZER_BACKEND", "gigatoken"))
    king, challenger, counts = [], [], []
    maximum_length = 0
    next_checkpoint = 1
    checkpoint_verdict = None
    byte_counts = [d.byte_length for d in documents]
    started = time.monotonic()
    with MiMoPool(king_snapshot, challenger_snapshot, base._gpu_ids,
                  cache_dir, runtime, on_phase) as pool:
        with closing(paired_batches(dataset, documents, tokenizer, measured_sequences,
                                    req.max_document_tokens - 1)) as batches:
            for group, sequences in batches:
                maximum_length = max(maximum_length, max(map(len, sequences)))
                k, c = pool.score(group, sequences)
                king.extend(row["nll"] for row in k)
                challenger.extend(row["nll"] for row in c)
                counts.extend(len(t) - 1 for t in sequences)
                provisional = {}
                if len(king) * 10 >= next_checkpoint * len(documents):
                    checkpoint_verdict = reference_verdict(
                        king, challenger, reference[:len(king)], byte_counts[:len(king)],
                        bootstrap_seed=req.bootstrap_seed, n_bootstrap=req.n_bootstrap,
                        alpha=req.alpha, delta_threshold=req.delta_threshold,
                    )
                    provisional = {
                        "provisional_mu_hat": checkpoint_verdict["mu_hat"],
                        "provisional_lcb": checkpoint_verdict["lcb"],
                        "provisional_n_sequences": len(king),
                        "provisional_n_bootstrap": req.n_bootstrap,
                    }
                    next_checkpoint = len(king) * 10 // len(documents) + 1
                progress.paired_scored(len(king), provisional)
    reports["mimo_replicas"] = pool.reports
    combined_runtime = {"horizon": reference_runtime, "mimo": runtime}
    workers = {"backend": {"horizon": REFERENCE_BACKEND, "mimo": MIMO_BACKEND}, "runtime": combined_runtime, "roles": reports,
               "model_parallel_strategy": parallel_strategy(),
               "scored_tokens": counts}
    # The 100% checkpoint uses all selected documents and is the final verdict.
    # Earlier checkpoints are display-only; they never stop or promote a duel.
    verdict = checkpoint_verdict
    # Preserve ordinary token-weighted NLL for the historical loss chart.
    # These diagnostics never enter the Horizon-deficit reward/bootstrap.
    verdict.update(avg_king_token_loss=math.fsum(king) / sum(counts),
                   avg_challenger_token_loss=math.fsum(challenger) / sum(counts))
    metadata.update(reference_revision=REVISION, reference_misses=len(missing),
                    reference_backend=REFERENCE_BACKEND, dependencies=backend_versions(), scorer_runtime=combined_runtime,
                    tokenization={"mimo": tokenizer.status(), "horizon": tok.status() if tok else {"cached": True}},
                    text_policy=TEXT_POLICY, max_seq_len=maximum_length, paired_scoring_seconds=time.monotonic()-started)
    verdict["sample_results"] = {"format": "packed-document-losses", "documents": [asdict(d) for d in documents],
                                 "scoring_policy": verdict["scoring_policy"],
                                 "sample_filter": verdict["sample_filter"],
                                 "scoring_included": [k > r or c > r for k, c, r in
                                                      zip(king, challenger, reference, strict=True)],
                                 "king_nll": king, "challenger_nll": challenger,
                                 "reference_nll": reference, "scored_tokens": counts,
                                 "reference_scored_tokens": reference_counts,
                                 "reference_model": {"repository": REPO, "revision": REVISION},
                                 "units": {"nll": "nats", "token_loss": "nats/token",
                                           "bits_per_byte": "bits/byte"}}
    # Keep every column aligned with documents, including repeated text and cache
    # hits. Each tokenizer has its own scored-token denominator; bytes are shared.
    samples = verdict["sample_results"]
    for role, losses, tokens in (("king", king, counts), ("challenger", challenger, counts),
                                ("reference", reference, reference_counts)):
        samples[f"{role}_token_loss"] = [loss / count for loss, count in zip(losses, tokens, strict=True)]
        samples[f"{role}_bits_per_byte"] = [
            loss / (math.log(2) * doc.byte_length)
            for loss, doc in zip(losses, documents, strict=True)
        ]
    verdict["sample_receipt"] = sample_receipt(dataset, documents, on_progress=progress.receipt_written)
    return verdict, metadata, workers
