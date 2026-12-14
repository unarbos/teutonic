import hashlib
import json
import math
import threading
from types import SimpleNamespace

import pytest
from test_packed_text import fixture

from teutonic.evaluation.packed_text import canonical
from teutonic.evaluator import document_duel as duel
from teutonic.evaluator import mimo_pool
from teutonic.evaluator.model_downloads import ModelDownloads


@pytest.mark.parametrize("failure", [None, "king", "challenger", "sampler"])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("profile,tp", [("b300", 1), ("h200", 2)])
def test_main4_paired_only_with_read_only_r2(
        tmp_path, monkeypatch, failure, deferred, profile, tp):
    monkeypatch.setenv('TEUTONIC_EVALUATOR_GPU_PROFILE', profile)
    sampling_gate, download_started, prepared = threading.Event(), threading.Event(), threading.Event()
    workers_ready = threading.Event()
    first_pair_scored = threading.Event()
    client, _, catalog, mix = fixture()
    mix.update(competition="main4", empty_bucket_policy="discard-v1")
    mix["categories"][0]["empty_buckets"] = []
    raw = canonical(catalog)
    client.objects[mix['sampling']['key']] = raw
    mix['sampling']['sha256'] = hashlib.sha256(raw).hexdigest()
    snapshot = tmp_path / 'model'
    snapshot.mkdir()
    (snapshot / 'tokenizer.json').write_text('{}')
    def read_client(**kwargs):
        assert kwargs['max_pool_connections'] >= 64 + 16
        return client
    monkeypatch.setattr(duel, 'read_client', read_client)
    original_batches = duel.prepared_batches
    batch_generators = []
    def small_batches(*args, **kwargs):
        generator = original_batches(*args, **{**kwargs, 'batch_documents': 2})
        batch_generators.append(generator)
        return generator
    monkeypatch.setattr(duel, 'prepared_batches', small_batches)
    original_sampling = duel.sample_document_batches
    def streaming_sampling(*args, **kwargs):
        if deferred:
            assert download_started.wait(5)
            sampling_gate.set()
        # Block each side in turn: loading must not wait for a sample, then
        # scoring must not wait for the rest of the corpus.
        assert workers_ready.wait(5), "GPU load waited for document selection"
        for index, batch in enumerate(original_sampling(*args, **{**kwargs, 'batch_documents': 2})):
            if index == 1 and failure in (None, "sampler"):
                assert first_pair_scored.wait(5), "scoring waited for full selection"
                if failure == "sampler":
                    raise RuntimeError("fixture sampling failure")
            yield batch
    monkeypatch.setattr(duel, 'sample_document_batches', streaming_sampling)
    events = []
    tokenizer_options = []
    class Tokenizer:
        def __init__(self, *args, **kwargs):
            tokenizer_options.append(kwargs)
            assert kwargs['eos_token_id'] == 151645
        def status(self):
            return {"backend": "fixture"}
        def encode(self, texts):
            return [[3, 4, 5] for text in texts]
    monkeypatch.setattr(duel, 'TextTokenizer', Tokenizer)
    closed = []
    mimo_identity = {'backend': 'fixture-vllm'}
    monkeypatch.setattr(duel, 'runtime_identity', lambda: mimo_identity)
    monkeypatch.setattr(duel, 'wait_for_gpu_release', lambda ids: None)
    class ModelWorker:
        def __init__(self, role, snapshot, ids, directory, identity, on_phase, **kwargs):
            assert role in ("king", "challenger")
            assert len(ids) == tp
            assert all(i in (range(4) if role == 'king' else range(4, 8)) for i in ids)
            assert identity == mimo_identity
            assert old_pool.closed
            if deferred:
                assert prepared.is_set()
            self.role = role
            self.identity = identity
            self.closed = False
            self.process = SimpleNamespace(poll=lambda: 0 if self.closed else None)
            self.report = {'role': role}
            if role == failure:
                from pathlib import Path
                (Path(directory) / f"{role}.log").write_text("fixture scorer failure")
        def score(self, documents, sequences):
            if self.role == failure:
                raise RuntimeError("fixture scorer failure")
            return [{'id': d.doc_id, 'nll': 4.0 if self.role == 'king' else 2.0,
                     'scored_tokens': len(t) - 1} for d, t in zip(documents, sequences, strict=True)]
        def wait_ready(self):
            workers_ready.set()
        def close(self):
            self.closed = True
            closed.append(self.role)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            closed.append(self.role)
    monkeypatch.setattr(mimo_pool, 'Worker', ModelWorker)
    monkeypatch.setattr(mimo_pool, 'wait_for_gpu_release', lambda ids: None)
    class Pool:
        closed = False
        def close(self):
            self.closed = True
    old_pool = Pool()
    base = SimpleNamespace(_model_worker_pool=old_pool, _gpu_ids=list(range(8)),
                           SHARD_CACHE_DIR=tmp_path, dataset_seed=lambda req: 123)
    req = SimpleNamespace(packed_dataset=mix, batch_size=4, max_document_tokens=16384,
                          bootstrap_seed=0, n_bootstrap=100, alpha=.05, delta_threshold=.0015)
    def on_phase(event):
        events.append(event)
        if event["phase"] == "paired_scoring" and event["done"] == 2:
            assert event["percent"] < 100
            first_pair_scored.set()

    def run():
        events.clear()
        workers_ready.clear()
        first_pair_scored.clear()
        sampling_gate.clear()
        download_started.clear()
        if not deferred:
            return duel.run_document_duel(base, req, snapshot, snapshot, on_phase)
        prepared.clear()
        def resolve(artifact):
            download_started.set()
            assert sampling_gate.wait(5), "sampling did not overlap downloads"
            return snapshot
        with ModelDownloads(SimpleNamespace(resolve=resolve), "king", "challenger") as downloads:
            assert download_started.wait(5)
            def ready():
                paths = downloads.result()
                prepared.set()
                return paths["king"], paths["challenger"]
            return duel.run_document_duel(base, req, None, None, on_phase,
                                          prepare_models=ready, check_preparation=downloads.check)

    if failure:
        message = "fixture sampling failure" if failure == "sampler" else "fixture scorer failure"
        with pytest.raises(RuntimeError, match=message):
            run()
        # Do not rely on garbage collection to close thread-owning generators.
        assert all(generator.gi_frame is None for generator in batch_generators)
        assert not list(tmp_path.glob('duel-text-*'))
        assert closed.count("king") == closed.count("challenger") == 4 // tp
        assert not any(e["percent"] == 100 for e in events)
        if failure == "sampler":
            assert first_pair_scored.is_set()
            return
        logs = list((tmp_path / "failed-workers").rglob("*.log"))
        assert len(logs) == 1 and logs[0].read_text() == "fixture scorer failure"
        return
    previous_samples = None
    for _ in range(2):
        client.calls.clear()
        verdict, metadata, workers = run()
        assert all(generator.gi_frame is None for generator in batch_generators)
        assert verdict['accepted']
        # Fixture documents have two scored targets: raw NLL stays separate from BPB.
        assert verdict['avg_king_token_loss'] == 2.0
        assert verdict['avg_challenger_token_loss'] == 1.0
        assert verdict['loss_unit'] == 'bits/byte'
        samples = verdict['sample_results']
        size = len(samples['documents'])
        assert size == metadata['n_documents']
        assert samples['scoring_policy'] == verdict['scoring_policy'] == 'main4-raw-bpb'
        assert samples['sample_filter'] == 'none'
        assert samples['scoring_included'] == [True] * size
        assert verdict['n_scoring_sequences'] == size
        assert verdict['n_skipped_sequences'] == verdict['skipped_bytes'] == 0
        assert "avg_reference_loss" not in verdict
        assert not any(key.startswith("reference_") for key in samples)
        assert set(workers["roles"]) == {"mimo_replicas"}
        assert set(metadata["tokenization"]) == {"mimo"}
        assert [e['percent'] for e in events] == sorted(e['percent'] for e in events)
        assert not any(e["phase"].startswith("reference") for e in events)
        checkpoints = [e for e in events if e['phase'] == 'paired_scoring' and 'provisional_lcb' in e]
        assert len(checkpoints) > 1
        assert first_pair_scored.is_set()
        assert next(i for i, e in enumerate(events) if e["phase"] == "paired_scoring") < next(
            i for i, e in enumerate(events) if e["phase"] == "documents_selected"
        )
        assert all(e["done"] == size for e in events if e["phase"] == "paired_scoring" and e["percent"] == 100)
        assert checkpoints[-1]['percent'] == 100
        receipt_events = [e for e in events if e['phase'] == 'building_receipt']
        assert [(e['done'], e['total']) for e in receipt_events] == [(0, size), (size, size)]
        assert checkpoints[-1]['provisional_lcb'] == verdict['lcb']
        assert checkpoints[-1]['provisional_mu_hat'] == verdict['mu_hat']
        for event in checkpoints:
            n = event['provisional_n_sequences']
            expected = duel.raw_bpb_verdict(
                samples['king_nll'][:n], samples['challenger_nll'][:n],
                [d['byte_length'] for d in samples['documents'][:n]],
                bootstrap_seed=req.bootstrap_seed, n_bootstrap=req.n_bootstrap,
                alpha=req.alpha, delta_threshold=req.delta_threshold,
            )
            assert event['provisional_lcb'] == expected['lcb']
            assert event['provisional_n_bootstrap'] == req.n_bootstrap
        assert samples['scored_tokens'] == [2] * size
        assert samples['units'] == {'nll': 'nats', 'token_loss': 'nats/token', 'bits_per_byte': 'bits/byte'}
        for role, nll, token_loss in [('king', 4.0, 2.0), ('challenger', 2.0, 1.0)]:
            assert samples[f'{role}_nll'] == [nll] * size
            assert samples[f'{role}_token_loss'] == [token_loss] * size
            assert samples[f'{role}_bits_per_byte'] == pytest.approx([
                nll / (math.log(2) * doc['byte_length']) for doc in samples['documents']
            ])
            # The byte-weighted sample diagnostics reproduce the verdict's BPB.
            total_bytes = sum(doc['byte_length'] for doc in samples['documents'])
            weighted = math.fsum(bpb * doc['byte_length'] for bpb, doc in
                                 zip(samples[f'{role}_bits_per_byte'], samples['documents'], strict=True))
            assert weighted / total_bytes == pytest.approx(verdict[f'avg_{role}_loss'])
        assert json.loads(json.dumps(samples, allow_nan=False)) == samples
        if previous_samples is not None:
            assert samples == previous_samples
        previous_samples = samples
        assert len([call for call in client.calls if call[0].endswith('.utf8')]) == metadata['n_documents']
        assert not list(tmp_path.glob('duel-text-*'))
    assert old_pool.closed
    assert closed.count("king") == closed.count("challenger") == 8 // tp
    assert len(tokenizer_options) == 2


def test_mismatched_tokenizers_rejected_before_dataset_reads(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    a.mkdir(); b.mkdir()
    (a/'tokenizer.json').write_text('a')
    (b/'tokenizer.json').write_text('b')
    with pytest.raises(ValueError, match='tokenizer mismatch'):
        duel.run_document_duel(None, None, a, b, None)


@pytest.mark.parametrize("tokenizer_only", [False, True])
def test_main4_duel_measures_then_reuses_mimo_tokens(tmp_path, monkeypatch, tokenizer_only):
    from test_refinecode_competitions import collection_fixture

    from teutonic.evaluation.packed_text import MIX_FORMAT, build_catalog

    client, dataset = collection_fixture(include_stack=True)
    catalog = build_catalog(dataset)
    pin = client.add("dataset", "teutonic-text/sampling/fixture.json", canonical(catalog))
    mix = dict(format=MIX_FORMAT, competition="main4", empty_bucket_policy="discard-v1", dataset=dataset.pin, sampling=pin,
               token_budget=30, categories=[dict(dataset="stack-edu", category="stack-edu", weight=1., empty_buckets=[])])
    req = SimpleNamespace(packed_dataset=mix, max_document_tokens=64, bootstrap_seed=0,
                          n_bootstrap=100, alpha=.05, delta_threshold=.0005)
    (tmp_path / "tokenizer.json").write_text("{}")
    encoded = []
    first_encoded = threading.Event()
    class Tokenizer:
        def __init__(self, path, *, backend, eos_token_id=None):
            assert eos_token_id == 151645

        def encode(self, texts):
            encoded.extend(texts)
            first_encoded.set()
            return [[2, 3, 151645] for _ in texts]

        def status(self):
            return {}

    class Worker:
        report = {}

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def score(self, docs, sequences):
            return [{"id": d.doc_id, "nll": 1., "scored_tokens": len(t)-1}
                    for d, t in zip(docs, sequences, strict=True)]

    class Pair(Worker):
        reports = {}

        def preload(self):
            pass

        def score(self, docs, sequences):
            rows = super().score(docs, sequences)
            return [{**r, "nll": 2.} for r in rows], rows

    monkeypatch.setattr(duel, "read_client", lambda **kw: client)
    monkeypatch.setattr(duel, "runtime_identity", lambda: {})
    monkeypatch.setattr(duel, "TextTokenizer", Tokenizer)
    monkeypatch.setattr(duel, "MiMoPool", Pair)
    monkeypatch.setattr(duel, "wait_for_gpu_release", lambda ids: None)
    prepared = []
    def models():
        if tokenizer_only:
            assert first_encoded.wait(5)
        else:
            assert not encoded
        prepared.append(True)
        return tmp_path, tmp_path

    def sampling_inputs(directory):
        if not tokenizer_only:
            return None
        directory.mkdir()
        (directory / "tokenizer.json").write_text("{}")
        return directory, 64

    base = SimpleNamespace(_model_worker_pool=None, _gpu_ids=list(range(8)),
                           SHARD_CACHE_DIR=tmp_path,
                           dataset_seed=lambda req: 2)
    result, metadata, _ = duel.run_document_duel(base, req, None, None, lambda e: None,
                                                 prepare_models=models, prepare_sampling_tokenizer=sampling_inputs)
    assert prepared == [True]
    assert len(set(encoded)) == len(encoded) == metadata["n_documents"] == 10
    assert metadata["input_tokens"] == 30
    assert result["sample_results"]["scored_tokens"] == [2] * 10
    import base64
    import gzip
    import hashlib
    import json
    receipt = result["sample_receipt"]
    body = base64.b64decode(receipt["gzip_base64"])
    assert hashlib.sha256(body).hexdigest() == receipt["metadata"]["sha256"]
    records = list(map(json.loads, gzip.decompress(body).splitlines()))
    assert [r["doc_id"] for r in records] == [d["doc_id"] for d in result["sample_results"]["documents"]]
    assert receipt["metadata"]["sources"] == {"stack-edu": 10}
    assert [r["sample"] for r in records] == list(range(1, 11))
    assert all(r["packed"]["url"].startswith("https://pub-64e3f687d8a2411ca8595bc760d31654.r2.dev/stack-edu/")
               for r in records)
