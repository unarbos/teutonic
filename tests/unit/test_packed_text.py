import hashlib
import io
import random
import threading
from dataclasses import asdict, replace

import numpy as np
import pytest

from teutonic.evaluation.categories import category_seed
from teutonic.evaluation.packed_text import (
    BUCKET,
    CATALOG_FORMAT,
    DTYPE,
    FORMAT,
    INDEX_PAGE_BYTES,
    MIX_FORMAT,
    PREFIX,
    DatasetReader,
    IndexPages,
    PackedDataset,
    build_catalog,
    canonical,
    digest,
    validate_mix,
    validate_pin,
)
from teutonic.evaluation.reference_policy import reference_verdict
from teutonic.evaluator.text_pipeline import prepared_batches
from teutonic.evaluator.text_sampling import (
    prefetched_document_batches,
    sample_document_batches,
    sample_documents,
    sampling_metadata,
)


class ReadOnlyR2:
    def __init__(self):
        self.objects, self.calls = {}, []

    def get_object(self, *, Bucket, Key, Range=None, IfMatch=None):
        assert Bucket == "dataset", "legacy bucket access"
        self.calls.append((Key, Range))
        raw = self.objects[Key]
        etag = '"' + hashlib.md5(raw).hexdigest() + '"'
        if IfMatch is not None:
            assert IfMatch == etag
        if Range is None:
            return {"Body": io.BytesIO(raw)}
        start, end = map(int, Range.removeprefix("bytes=").split("-"))
        return {"Body": io.BytesIO(raw[start:end+1]), "ETag": etag,
                "ContentRange": f"bytes {start}-{end}/{len(raw)}"}

    def add(self, path, raw, **metadata):
        self.objects[PREFIX + path] = raw
        return {"path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw), "etag": '"' + hashlib.md5(raw).hexdigest() + '"', **metadata}


def fixture():
    client, objects = ReadOnlyR2(), []
    # Unequal partitions containing both bucket edges. Physical order differs from index order.
    for shard, lengths in enumerate(([4097, 2, 4096, 16384], [4097]*36 + [4096]*36)):
        blob, rows = b"", []
        for i, length in enumerate(lengths):
            text = f"żółw {shard} {i}\n".encode()
            identity = hashlib.sha256(f"{shard}:{i}".encode()).digest()
            rows.append((identity, shard, len(blob), len(text), length, hashlib.sha256(text).digest()))
            blob += text
        common = {"dataset": "test", "category": "a", "shard_id": shard, "document_count": len(rows)}
        objects.append(client.add(f"text/test/a/part-{shard}.utf8", blob, role="text", **common))
        rows.sort(key=lambda row: (row[4], row[0]))
        stream = io.BytesIO()
        np.save(stream, np.array(rows, dtype=DTYPE), allow_pickle=False)
        objects.append(client.add(f"index/test/a/part-{shard}.documents.npy", stream.getvalue(),
                                  role="index", min_tokens=min(lengths), max_tokens=max(lengths), **common))
    raw = canonical({"format": FORMAT, "objects": objects})
    client.add("manifest.json", raw)
    pin = {"bucket": BUCKET, "key": PREFIX + "manifest.json", "sha256": hashlib.sha256(raw).hexdigest()}
    dataset = PackedDataset(DatasetReader(client), pin)
    catalog = build_catalog(dataset)
    mix = {"format": MIX_FORMAT, "competition": "main", "dataset": pin,
           "sampling": {"bucket": BUCKET, "key": PREFIX + "sampling/test.json", "sha256": "a"*64},
           "token_budget": 40000, "categories": [{"dataset": "test", "category": "a", "weight": 1}]}
    return client, dataset, catalog, mix


def test_manifest_ranges_and_utf8_hash():
    client, dataset, catalog, _ = fixture()
    assert DTYPE.itemsize == 92
    assert catalog["format"] == CATALOG_FORMAT
    assert not any(key.endswith(".utf8") for key, _ in client.calls)
    for obj in dataset.objects.values():
        if obj["role"] == "index":
            for i in range(obj["document_count"]):
                doc = dataset.document(obj["path"], i)
                assert dataset.text(doc).startswith("żółw")
                with pytest.raises(ValueError, match="hash"):
                    dataset.text(replace(doc, text_sha256="0"*64))


def test_deterministic_partition_sampling_and_population():
    _, dataset, catalog, mix = fixture()
    docs, meta = sample_documents(dataset, catalog, mix, 123)
    assert (docs, meta) == sample_documents(dataset, catalog, mix, 123)
    assert len({d.doc_id for d in docs}) == len(docs)
    assert [x["population"] for x in meta["categories"]] == [38, 38]
    # One draw from each bucket at tiny budgets: partitions selected by document count.
    mix["token_budget"] = 1
    large = 0
    for seed in range(200):
        docs, _ = sample_documents(dataset, catalog, mix, seed)
        large += sum(d.shard_id == 1 for d in docs)
    assert 350 < large < 400  # expected ~379, not 200 from uniform shard sampling


@pytest.mark.parametrize("seed,budget,expected", [
    (0, 1, "7c0a43a443a92a3ae55ab9683df4fe4752e326cebaa057d7575e557e93dfe04d"),
    (123, 40000, "34e91b95f30cf44a47a13ed2414a9d026a67ba67db76fd02593b6dd2d9dad725"),
    (731, 120000, "c4a553fe92c7db497d752af95aa5a8bd130067a491d06c58e85c8983fa57ac8a"),
    (999, 190000, "3fd5a8bfd4ccb7f1c4e0fe99e542e263c32f7916196913e94e47e3ec23f7577d"),
])
@pytest.mark.parametrize("batch_size", [1, 3, 64, 2048])
@pytest.mark.parametrize("index_workers", [8, 64])
def test_parallel_sampling_preserves_previous_membership(seed, budget, expected, batch_size, index_workers):
    # Apply the retired shuffle only in this test to compare old golden selections.
    _, dataset, catalog, mix = fixture()
    mix["token_budget"] = budget
    docs, meta = sample_documents(dataset, catalog, mix, seed, candidate_batch_size=batch_size,
                                  index_workers=index_workers)
    assert (docs, meta) == sample_documents(dataset, catalog, mix, seed)
    legacy_order = list(docs)
    random.Random(category_seed(seed, "packed-document-order")).shuffle(legacy_order)
    assert digest([asdict(d) for d in legacy_order]) == expected


def test_small_quota_does_not_prefetch_thousands_of_unused_index_rows(monkeypatch, tmp_path):
    _, dataset, catalog, mix = fixture()
    template = dataset.document(catalog['partitions'][0]['path'], 0)
    for row in catalog['partitions']:
        row['lo'], row['hi'] = (0, 100000) if row['bucket'] == '2-4096' else (100000, 200000)
        dataset.objects[row['path']]['document_count'] = 200000
    mix['token_budget'] = 10000
    requested = []

    def documents(references, executor):
        requested.append(len(references))
        return [replace(template, doc_id=hashlib.sha256(f'{path}:{number}'.encode()).hexdigest(),
                        row=number,
                        original_mimo_token_count=2000 if number < 100000 else 8000)
                for path, number in references]

    monkeypatch.setattr(dataset, 'documents', documents)
    selected = sample_documents(dataset, catalog, mix, 123)
    assert sum(requested) < 100
    requested.clear()
    assert sample_documents(dataset, catalog, mix, 123, candidate_batch_size=2048) == selected
    assert sum(requested) > 1000

    # Estimated lengths need enough candidate descriptors to feed all text readers.
    monkeypatch.setattr("teutonic.evaluator.text_sampling.ESTIMATED_DATASETS", {"test"})
    monkeypatch.setattr(dataset, "text", lambda doc: "cached candidate")
    dataset.text_cache = tmp_path
    expected = sample_documents(dataset, catalog, mix, 123, measure_tokens=lambda doc: doc.original_mimo_token_count)
    for workers in (64, 128):
        requested.clear()
        summaries = []
        batches = sample_document_batches(dataset, catalog, mix, 123, summaries=summaries,
                                          measure_tokens=lambda doc: doc.original_mimo_token_count,
                                          candidate_text_workers=workers)
        docs = [doc for batch in batches for doc in batch]
        assert max(requested) == workers
        assert (docs, sampling_metadata(docs, summaries)) == expected


def test_grouped_index_reads_overlap_and_restore_request_order(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    client, original, _, _ = fixture()
    dataset = PackedDataset(DatasetReader(client), original.pin)
    references = [(path, number) for number in (1, 0) for path, obj in dataset.objects.items()
                  if obj["role"] == "index"]
    expected = [original.document(*ref) for ref in references]
    get = client.get_object
    barrier = threading.Barrier(2)
    def blocked_get(**kwargs):
        if kwargs.get("Range"):
            barrier.wait(timeout=5)  # Serial reads would fail this check.
        return get(**kwargs)
    monkeypatch.setattr(client, "get_object", blocked_get)
    client.calls.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert dataset.documents(references, pool) == expected
    assert len(client.calls) == 2  # Both tiny indexes fit in their cached header pages.
    monkeypatch.setattr(client, "get_object", get)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert dataset.documents(references[::-1], pool) == expected[::-1]
    assert len(client.calls) == 2


def test_stream_yields_before_finishing_selection():
    _, dataset, catalog, mix = fixture()
    summaries = []
    stream = sample_document_batches(dataset, catalog, mix, 123, summaries=summaries, batch_documents=2)
    first = next(stream)
    assert len(first) == 2
    assert summaries == []  # First bucket is still being sampled.
    documents = first + [doc for group in stream for doc in group]
    expected, metadata = sample_documents(dataset, catalog, mix, 123)
    assert documents == expected
    assert summaries == metadata['categories']


@pytest.mark.parametrize("workers", [8, 64, 128])
def test_candidate_prefetch_overlaps_reads_and_replays_serial_draws(tmp_path, monkeypatch, workers):
    from teutonic.evaluator import text_sampling

    _, dataset, catalog, mix = fixture()
    monkeypatch.setattr(text_sampling, "ESTIMATED_DATASETS", {"test"})
    considered = []

    def measure(doc):
        considered.append(doc.doc_id)
        dataset.text(doc)
        # Reject the first draw, then fill each quota with one whole document.
        return None if len(considered) == 1 else mix["token_budget"]

    expected = sample_documents(dataset, catalog, mix, 123, measure_tokens=measure)
    serial_order = considered.copy()
    considered.clear()
    dataset.text_cache = tmp_path
    read = dataset.text
    second_finished = threading.Event()

    def delayed_read(doc):
        if doc.doc_id == serial_order[0]:
            assert second_finished.wait(5), "candidate reads ran serially"
        if doc.doc_id not in serial_order:
            raise ValueError("unneeded speculative read failed")
        text = read(doc)
        if doc.doc_id == serial_order[1]:
            second_finished.set()
        return text

    monkeypatch.setattr(dataset, "text", delayed_read)
    summaries = []
    batches = sample_document_batches(dataset, catalog, mix, 123, summaries=summaries,
                                      measure_tokens=measure, candidate_text_workers=workers)
    documents = [doc for batch in batches for doc in batch]
    assert considered == serial_order
    assert (documents, sampling_metadata(documents, summaries)) == expected


def test_candidate_prefetch_bounds_large_reads_before_tokenization(monkeypatch):
    from types import SimpleNamespace
    from teutonic.evaluator import text_sampling

    monkeypatch.setattr(text_sampling, "MAX_DOCUMENT_BYTES", 10)
    docs = [SimpleNamespace(byte_length=n) for n in (4, 5, 6, 11, 2)]
    groups, fetched = [], []

    class Pool:
        def map(self, fetch, batch):
            groups.append([doc.byte_length for doc in batch])
            return map(fetch, batch)

    dataset = SimpleNamespace(text=fetched.append)
    assert list(text_sampling._prefetch_candidates(dataset, docs, Pool(), 64)) == docs
    assert groups == [[4, 5], [6], [11], [2]]
    assert fetched == [doc for doc in docs if doc.byte_length <= 10]


def test_prefetch_bounds_work_and_closes_producer_on_consumer_failure():
    produced, closed = [], []
    def batches():
        try:
            for i in range(100):
                produced.append(i)
                yield [i]
        finally:
            closed.append(True)
    with pytest.raises(RuntimeError, match='scorer failed'), prefetched_document_batches(batches()) as groups:
        assert next(groups) == [0]
        raise RuntimeError('scorer failed')
    assert len(produced) <= 3  # Current batch plus two batches of lookahead.
    assert closed == [True]


def test_prefetch_propagates_sampling_failure():
    def batches():
        yield ['first']
        raise ValueError('corrupt later index')
    with pytest.raises(ValueError, match='corrupt later index'), prefetched_document_batches(batches()) as groups:
        assert next(groups) == ['first']
        next(groups)


def test_shared_index_cache_coalesces_ranges_and_bounds_memory():
    client = ReadOnlyR2()
    raw = bytes(range(256)) * (INDEX_PAGE_BYTES * 6 // 256)
    obj = client.add("index/test/pages.npy", raw)
    pages = IndexPages(DatasetReader(client), max_bytes=2 * INDEX_PAGE_BYTES)
    result = pages.read(obj, [1, 2, 3])
    assert [result[i] for i in (1, 2, 3)] == [raw[:INDEX_PAGE_BYTES]] * 3
    assert len(client.calls) == 1
    assert client.calls[0][1] == f"bytes={INDEX_PAGE_BYTES}-{4 * INDEX_PAGE_BYTES - 1}"
    assert pages.bytes <= pages.max_bytes
    pages.read(obj, [2, 3])
    assert len(client.calls) == 1
    pages.read(obj, [0, 5])
    assert len(client.calls) == 3  # Gaps are not downloaded.
    assert pages.bytes <= pages.max_bytes


def test_grouped_rows_cross_page_boundaries():
    from teutonic.evaluation.packed_text import Partition

    client = ReadOnlyR2()
    rows = np.zeros(1600, dtype=DTYPE)
    rows["original_mimo_token_count"] = np.arange(len(rows)) + 2
    stream = io.BytesIO()
    np.save(stream, rows, allow_pickle=False)
    obj = client.add("index/test/crossing.npy", stream.getvalue(), document_count=len(rows))
    partition = Partition(DatasetReader(client), obj)
    crossing = (INDEX_PAGE_BYTES - partition.offset) // DTYPE.itemsize
    assert (partition.offset + crossing * DTYPE.itemsize) % INDEX_PAGE_BYTES + DTYPE.itemsize > INDEX_PAGE_BYTES
    selected = [crossing + 1, 1599, crossing, 0, crossing]
    assert [int(row["original_mimo_token_count"]) for row in partition.rows(selected)] == [i + 2 for i in selected]


def test_corrupt_catalog_and_legacy_bucket_fail_closed():
    _, dataset, catalog, mix = fixture()
    bad = {**dataset.pin, "bucket": "datasets"}
    with pytest.raises(ValueError):
        validate_pin(bad)
    with pytest.raises(ValueError):
        validate_mix({**mix, "shards": []})
    catalog["partitions"][0]["hi"] = 9999
    with pytest.raises(ValueError):
        sample_documents(dataset, catalog, mix, 1)


def test_pipeline_order_bounds_and_no_truncation():
    _, dataset, catalog, mix = fixture()
    docs, _ = sample_documents(dataset, catalog, mix, 123)
    class Tokenizer:
        def encode(self, texts):
            return [[ord(c) for c in t] for t in texts]
    batches = list(prepared_batches(dataset, docs, Tokenizer(), batch_documents=2))
    assert [d for group, _ in batches for d in group] == docs
    with pytest.raises(ValueError, match="no truncation"):
        list(prepared_batches(dataset, docs, Tokenizer(), max_tokens=2))
    with pytest.raises(ValueError, match="byte bound"):
        list(prepared_batches(dataset, docs, Tokenizer(), max_document_bytes=1))


def verdict(k, c, r, sizes):
    scale = np.log(2) * np.asarray(sizes)
    return reference_verdict(np.asarray(k)*scale, np.asarray(c)*scale, np.asarray(r)*scale, sizes,
                             bootstrap_seed=3, n_bootstrap=100, alpha=.05, delta_threshold=.0015)


def test_deficit_reward_and_no_retention_veto():
    result = verdict([.7, 1.3], [.95, 1.1], [1., 1.], [10, 100])
    assert result["mu_hat"] == pytest.approx(.2)
    assert result["n_skipped_sequences"] == 1
    assert not result["retention_gates"]
    assert verdict([1.3]*10, [.8]*10, [1.]*10, [100]*10)["mu_hat"] == pytest.approx(.3)
    assert verdict([.9], [1.1], [1.], [100])["mu_hat"] == pytest.approx(-.1)
    assert verdict([.7], [.95], [1.], [100])["mu_hat"] == 0
    assert verdict([1.01]*10, [1.008]*10, [1.]*10, [100]*10)["accepted"]
    assert not verdict([1.01]*10, [1.009]*10, [1.]*10, [100]*10)["accepted"]


@pytest.mark.parametrize("sizes", [[0], [-1], [float("nan")]])
def test_invalid_loss_weights(sizes):
    with pytest.raises(ValueError):
        verdict([1.], [1.], [1.], sizes)


@pytest.mark.parametrize("empty,discarded", [
    ([], 0), (["4097-16384"], 24_000), (["2-4096"], 16_000),
    (["2-4096", "4097-16384"], 40_000),
])
def test_main4_discards_only_reviewed_empty_bucket_targets(empty, discarded):
    _, dataset, catalog, mix = fixture()
    mix.update(competition="main4", empty_bucket_policy="discard-v1")
    mix["categories"][0]["empty_buckets"] = empty
    if empty:
        with pytest.raises(ValueError, match="contains documents"):
            sample_documents(dataset, catalog, mix, 17)
    catalog["partitions"] = [r for r in catalog["partitions"] if r["bucket"] not in empty]
    docs, summary = sample_documents(dataset, catalog, mix, 17)
    assert summary["nominal_tokens"] == 40_000
    assert summary["discarded_tokens"] == discarded
    assert summary["effective_tokens"] == 40_000 - discarded
    assert summary["input_tokens"] == sum(d.original_mimo_token_count for d in docs)
    assert [r["target_tokens"] for r in summary["categories"]] == [
        0 if "2-4096" in empty else 16_000, 0 if "4097-16384" in empty else 24_000]
    if empty:
        mix["categories"][0]["empty_buckets"] = []
        with pytest.raises(ValueError, match="empty required bucket"):
            sample_documents(dataset, catalog, mix, 17)


def test_minimum_population_is_inclusive_and_per_category():
    from teutonic.evaluation.packed_text import catalog_populations, small_buckets
    rows = [{"dataset": "test", "category": cat, "bucket": "2-4096", "lo": 10, "hi": 10 + n}
            for cat, n in [("a", 999_999), ("b", 500_000), ("b", 500_000)]]
    populations = catalog_populations(rows)
    assert small_buckets(populations, {"dataset": "test", "category": "a"}) == ["2-4096"]
    assert small_buckets(populations, {"dataset": "test", "category": "b"}) == []


def test_small_nonempty_bucket_is_reported_without_sampling():
    _, dataset, catalog, mix = fixture()
    mix.update(competition="mix10", empty_bucket_policy="discard-under-1m-v1")
    mix["categories"][0].update(empty_buckets=[], small_buckets=["2-4096", "4097-16384"])
    docs, summary = sample_documents(dataset, catalog, mix, 17)
    assert not docs and summary["effective_tokens"] == 0
    assert summary["discarded_tokens"] == summary["nominal_tokens"] == 40_000
    assert all(r["population"] > 0 for r in summary["categories"])
    mix["categories"][0]["small_buckets"] = []
    with pytest.raises(ValueError, match="population differs"):
        sample_documents(dataset, catalog, mix, 17)


def test_mini_discards_small_buckets_even_without_pinned_annotations():
    from teutonic.evaluator.text_sampling import sample_document_batches, sampling_metadata

    _, dataset, catalog, mix = fixture()
    summaries = []
    batches = sample_document_batches(dataset, catalog, mix, 17, summaries=summaries,
                                      mini=True, measure_tokens=lambda doc: pytest.fail("unexpected draw"))
    assert list(batches) == []
    metadata = sampling_metadata([], summaries)
    assert metadata["discarded_tokens"] == metadata["nominal_tokens"] == mix["token_budget"]
    assert metadata["effective_tokens"] == 0
