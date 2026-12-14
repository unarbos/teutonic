"""Whole-document sampling, independent of shard sizes and fetch completion order."""

import bisect
import copy
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np

from teutonic.evaluation.categories import category_seed
from teutonic.evaluation.packed_text import (
    BUCKETS,
    MIN_BUCKET_DOCUMENTS,
    category_targets,
    check_empty_categories,
    ESTIMATED_DATASETS,
    CATALOG_FORMAT,
    digest,
    sampling_category,
    validate_mix,
)


MAX_CANDIDATE_TEXT_WORKERS = 128
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024


def _prefetch_candidates(dataset, documents, pool, workers):
    """Stage verified text on disk. Deliver read errors only for consumed draws."""
    def fetch(doc):
        if 0 < doc.byte_length <= MAX_DOCUMENT_BYTES:
            dataset.text(doc)
        return doc

    batch = []
    batch_bytes = 0
    for doc in documents:
        if batch and (len(batch) == workers or batch_bytes + doc.byte_length > MAX_DOCUMENT_BYTES):
            yield from pool.map(fetch, batch)
            batch = []
            batch_bytes = 0
        batch.append(doc)
        batch_bytes += doc.byte_length
    yield from pool.map(fetch, batch)


def sample_document_batches(dataset, catalog, mix, seed, *, summaries, batch_documents=256,
                            candidate_batch_size=None, index_workers=64, measure_tokens=None,
                            candidate_text_workers=0, mini=False, targets=None):
    """Yield accepted documents in category/bucket/draw order, without a final shuffle."""
    if batch_documents < 1 or (candidate_batch_size is not None and candidate_batch_size < 1) or not 1 <= index_workers <= 64:
        raise ValueError("invalid sampling read bounds")
    if not 0 <= candidate_text_workers <= MAX_CANDIDATE_TEXT_WORKERS:
        raise ValueError(f"candidate text workers must be between 0 and {MAX_CANDIDATE_TEXT_WORKERS}")
    if candidate_text_workers and dataset.text_cache is None:
        raise ValueError("candidate text prefetch requires a disk cache")
    validate_mix(mix)
    if mix["dataset"] != dataset.pin or catalog.get("dataset") != dataset.pin:
        raise ValueError("dataset/catalog/mix pins differ")
    if catalog.get("format") != CATALOG_FORMAT or catalog.get("buckets") != [list(x) for x in BUCKETS]:
        raise ValueError("unsupported sampling catalog")
    intervals = {}
    seen = set()
    for row in catalog["partitions"]:
        identity = (row["dataset"], row["category"], row["bucket"])
        key = (*identity, row["path"])
        obj = dataset.objects.get(row["path"], {})
        if key in seen or obj.get("role") != "index":
            raise ValueError("duplicate or invalid catalog partition")
        if (obj["dataset"], obj["category"]) != identity[:2]:
            raise ValueError("catalog category mismatch")
        if any(type(row[x]) is not int for x in ("lo", "hi")) or not 0 <= row["lo"] < row["hi"] <= obj["document_count"]:
            raise ValueError("catalog row range out of bounds")
        seen.add(key)
        dataset_name, physical_category, bucket = identity
        intervals.setdefault((dataset_name, sampling_category(dataset_name, physical_category), bucket), []).append(row)
    check_empty_categories(dataset, mix["categories"])

    def sample_category(item):
        category, targets = item
        document_ids = set()
        measured = mini or category["dataset"] in ESTIMATED_DATASETS
        draw_limit = candidate_batch_size
        if draw_limit is None:
            draw_limit = max(64, candidate_text_workers) if measured else 64
        if measured and measure_tokens is None:
            raise ValueError("Estimated-length sampling requires actual MiMo tokenization")
        rng = np.random.default_rng(category_seed(seed, f"documents|{category['dataset']}|{category['category']}"))
        for (name, minimum, maximum, _weight), target in zip(BUCKETS, targets, strict=True):
            rows = sorted(intervals.get((category["dataset"], category["category"], name), []), key=lambda x: x["path"])
            ends, population = [], 0
            for row in rows:
                population += row["hi"] - row["lo"]
                ends.append(population)
            small = 0 < population < MIN_BUCKET_DOCUMENTS
            pinned = "small_buckets" in category
            if pinned and small != (name in category["small_buckets"]):
                raise ValueError("catalog population differs from pinned small buckets")
            if (small and (mini or pinned)) or (mini and not population and not pinned):
                summaries.append({**category, "bucket": name, "population": population, "target_tokens": 0,
                                  "discarded_tokens": target, "sampled_tokens": 0, "documents": 0})
                continue
            if name in category.get("empty_buckets", []):
                if population:
                    raise ValueError(f"reviewed empty bucket contains documents: {category}/{name}")
                summaries.append({**category, "bucket": name, "population": 0, "target_tokens": 0,
                                  "discarded_tokens": target, "sampled_tokens": 0, "documents": 0})
                continue
            if not population:
                raise ValueError(f"empty required bucket: {category}/{name}")
            if target == 0 and "empty_buckets" in category:
                summaries.append({**category, "bucket": name, "population": population,
                                  "target_tokens": 0, "sampled_tokens": 0, "documents": 0})
                continue
            used, tokens, count = set(), 0, 0
            estimated = rejected = 0
            while count == 0 or tokens < target:
                if len(used) == population:
                    raise ValueError("not enough documents to meet token quota")
                # Look ahead without changing consumed RNG draws. The checkpoint
                # after the final considered candidate seeds the next length bucket.
                # Keep lookahead small: sparse MIX categories can finish after a
                # handful of rows scattered across a very large partition set.
                references, states = [], []
                batch_size = min(draw_limit, population - len(used),
                                 max(1, (target - tokens) // minimum + 1))
                while len(references) < batch_size:
                    ordinal = int(rng.integers(population))
                    if ordinal in used:
                        continue
                    used.add(ordinal)
                    part = bisect.bisect_right(ends, ordinal)
                    before = ends[part - 1] if part else 0
                    row = rows[part]
                    references.append((row["path"], row["lo"] + ordinal - before))
                    states.append(copy.deepcopy(rng.bit_generator.state))
                finished = False
                candidates = dataset.documents(references, reads)
                if measured and candidate_text_workers:
                    candidates = _prefetch_candidates(dataset, candidates, text_reads, candidate_text_workers)
                for doc, state in zip(candidates, states, strict=True):
                    length = doc.original_mimo_token_count
                    if not minimum <= length <= maximum:
                        raise ValueError("catalog does not match index length bucket")
                    if not doc.byte_length:
                        raise ValueError("sampled empty text cannot be scored in bits/byte")
                    estimate = length
                    if measured:
                        length = measure_tokens(doc)
                        if length is None:
                            rejected += 1
                            continue
                    if not measured and count and abs(length - (target - tokens)) >= target - tokens:
                        finished = True
                    else:
                        if doc.doc_id in document_ids:
                            raise ValueError("duplicate document ID in exported population")
                        document_ids.add(doc.doc_id)
                        count += 1
                        tokens += length
                        estimated += estimate
                        finished = tokens >= target
                        yield doc
                    if finished:
                        rng.bit_generator.state = state
                        break
                if finished:
                    break
            summary = {**category, "bucket": name, "population": population,
                       "target_tokens": target, "sampled_tokens": tokens, "documents": count}
            if measured:
                summary.update(estimated_tokens=estimated, context_rejections=rejected)
            summaries.append(summary)

    # One category at a time keeps streaming order independent of request timing.
    # Its candidate reads still share the full bounded index executor.
    group, document_ids = [], set()
    with (
        ThreadPoolExecutor(max_workers=index_workers) as reads,
        ThreadPoolExecutor(max_workers=max(1, candidate_text_workers), thread_name_prefix="candidate-text") as text_reads,
    ):
        for item in (category_targets(mix) if targets is None else targets):
            for doc in sample_category(item):
                if doc.doc_id in document_ids:
                    raise ValueError("duplicate document ID across categories")
                document_ids.add(doc.doc_id)
                group.append(doc)
                if len(group) == batch_documents:
                    yield group
                    group = []
    if group:
        yield group


def sampling_metadata(documents, summaries):
    budgets = {}
    if any("empty_buckets" in row or "discarded_tokens" in row for row in summaries):
        effective = sum(row["target_tokens"] for row in summaries)
        discarded = sum(row.get("discarded_tokens", 0) for row in summaries)
        budgets = {"nominal_tokens": effective + discarded, "effective_tokens": effective,
                   "discarded_tokens": discarded}
    return {**budgets, "digest": digest([asdict(d) for d in documents]), "categories": summaries,
            "n_documents": len(documents),
            "input_tokens": sum(row["sampled_tokens"] for row in summaries),
            "sampling_order": "category-bucket-draw"}


def sample_documents(dataset, catalog, mix, seed, *, candidate_batch_size=64, index_workers=64, measure_tokens=None):
    """Collect the same streaming selection for callers needing a complete list."""
    summaries = []
    documents = [doc for group in sample_document_batches(
        dataset, catalog, mix, seed, summaries=summaries,
        candidate_batch_size=candidate_batch_size, index_workers=index_workers, measure_tokens=measure_tokens) for doc in group]
    return documents, sampling_metadata(documents, summaries)


@contextmanager
def prefetched_document_batches(batches, depth=2, *, timing=None):
    """Sample ahead on one producer; join/close it before dataset cleanup on errors."""
    if depth < 1:
        raise ValueError("prefetch depth must be positive")
    iterator = iter(batches)
    pending = deque()
    end = object()
    def advance():
        started = time.monotonic()
        try:
            return next(iterator, end)
        finally:
            if timing is not None:
                timing["seconds"] += time.monotonic() - started
    def consume():
        while pending:
            group = pending.popleft().result()
            if group is end:
                return
            pending.append(pool.submit(advance))
            yield group
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-sampling") as pool:
            for _ in range(depth):
                pending.append(pool.submit(advance))
            try:
                yield consume()
            finally:
                for future in pending:
                    future.cancel()
    finally:
        iterator.close()
