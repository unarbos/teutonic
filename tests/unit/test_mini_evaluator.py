"""Channel selection and paired document verdicts for the mini evaluator."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_document_lifecycle import engine_function
from test_document_protocol import request
from test_packed_text import fixture

from teutonic.evaluation.packed_text import canonical
from teutonic.evaluation.protocol_v3 import EvaluationRequestV3, ProtocolValidationError
from teutonic.evaluation.reference_policy import RAW_BPB_POLICY_VERSION
from teutonic.evaluator import mini_duel
from teutonic.evaluator.mini_policy import POLICIES, mini_verdict


@pytest.mark.parametrize("channel_id", range(5))
def test_request_policy_binding(channel_id):
    ns = dict(
        EvaluationRequestV3=EvaluationRequestV3,
        MINI_POLICIES=POLICIES,
        EVALUATION_POLICY_VERSION=RAW_BPB_POLICY_VERSION,
        ProtocolValidationError=ProtocolValidationError,
        replace=replace,
    )
    parse = engine_function("parse_evaluator_request", ns)
    select = engine_function("request_channel_id", ns)
    payload = request()
    payload["versions"]["evaluation_policy"] = POLICIES.get(channel_id, RAW_BPB_POLICY_VERSION)
    assert select(parse(payload)) == channel_id
    original = parse(payload).request_sha256
    payload["channel_id"] = channel_id
    assert select(parse(payload)) == channel_id
    assert parse(payload).request_sha256 != original
    payload["channel_id"] = (channel_id + 1) % 5
    with pytest.raises(ProtocolValidationError):
        parse(payload)

    del payload["channel_id"]
    payload["mechid"] = channel_id
    if channel_id:
        payload["versions"]["evaluation_policy"] = f"teutonic-mini-mech{channel_id}-v1"
    legacy = parse(payload)
    assert select(legacy) == channel_id
    assert legacy.request_payload["versions"] == payload["versions"]
    assert legacy.request_payload["mechid"] == channel_id
    payload["channel_id"] = channel_id
    with pytest.raises(ProtocolValidationError):
        parse(payload)


@pytest.mark.parametrize("rule", ["horizon_deficit", "raw_bpb", "document_wins", None])
def test_each_independent_path_to_channel4_win(rule):
    k = np.full(100, 2.0)
    c, h = k.copy(), np.full(100, 20.0)
    if rule == "horizon_deficit":
        c[:40], h[:40], c[40:] = 1.0, 1.0, 4.0
    elif rule == "raw_bpb":
        c[:40] = 1.0
    elif rule == "document_wins":
        c[:60], c[60:] = 1.99, 5.0
    kwargs = dict(
        reference_nll=h, bootstrap_seed=42, n_bootstrap=100, alpha=0.05
    )
    results = [mini_verdict(m, k, c, [10] * 100, **kwargs) for m in POLICIES]
    combined = results[-1]
    for name in ("horizon_deficit", "raw_bpb"):
        assert combined["rules"][name]["delta_threshold"] == 0.01
    assert combined["rules"] == {k: v for r in results[:3] for k, v in r["rules"].items()}
    assert [name for name, stats in combined["rules"].items() if stats["accepted"]] == (
        [rule] if rule else []
    )
    assert combined["accepted"] == (rule is not None)


@pytest.mark.parametrize("channel_id", POLICIES)
def test_mini_competitors_follow_each_request(monkeypatch, tmp_path, channel_id):
    from unittest.mock import Mock, call

    from teutonic.evaluator.mini_policy import HORIZON_REPO, HORIZON_REVISION

    download = Mock(return_value=tmp_path / "reference")
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    king, challenger, next_challenger = (
        tmp_path / digest for digest in ("a" * 64, "b" * 64, "c" * 64)
    )
    for incumbent, candidate in ((king, challenger), (challenger, next_challenger)):
        snapshots = mini_duel.mini_snapshots(channel_id, incumbent, candidate)
        expected = {"king": incumbent, "challenger": candidate}
        if channel_id in (1, 4):
            expected["horizon"] = tmp_path / "reference"
        assert snapshots == expected
    expected_calls = [call(HORIZON_REPO, revision=HORIZON_REVISION)] * 2 if channel_id in (1, 4) else []
    assert download.call_args_list == expected_calls


@pytest.mark.parametrize("channel_id", POLICIES)
def test_mini_duel_samples_scores_and_returns_receipt(tmp_path, monkeypatch, channel_id):
    monkeypatch.setattr("teutonic.evaluator.text_sampling.MIN_BUCKET_DOCUMENTS", 1)
    client, _, catalog, mix = fixture()
    mix["token_budget"] = 100_000
    pin = client.add("sampling/test.json", canonical(catalog))
    mix["sampling"]["sha256"] = pin["sha256"]
    monkeypatch.setattr(mini_duel, "read_client", lambda **kw: client)
    monkeypatch.setattr(mini_duel, "wait_for_gpu_release", lambda ids: None)
    monkeypatch.setattr(mini_duel, "runtime_identity", dict)
    roles = {"king": "k", "challenger": "c"}
    if channel_id in (1, 4):
        (tmp_path / "config.json").write_text('{"max_position_embeddings": 524288}')
        roles["horizon"] = tmp_path
    monkeypatch.setattr(mini_duel, "mini_snapshots", lambda *args: roles)
    # Finish the background preview before the next batch without sleeps.
    from concurrent.futures import ThreadPoolExecutor

    class FixtureExecutor(ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            if fn.__name__ == "compare":
                future.result()
            return future

    monkeypatch.setattr(mini_duel, "ThreadPoolExecutor", FixtureExecutor)

    def tokenizer(snapshot, **kwargs):
        length = 40000 if snapshot == "k" else 60000
        return SimpleNamespace(encode=lambda texts: [range(length) for _ in texts])

    monkeypatch.setattr(mini_duel, "TextTokenizer", tokenizer)
    monkeypatch.setattr(mini_duel, "mini_tokenizer", lambda snapshot, *_: tokenizer(snapshot))
    sample_batches = mini_duel.sample_document_batches

    def measured_batches(*args, **kwargs):
        kwargs["batch_documents"] = 1
        for group in sample_batches(*args, **kwargs):
            assert kwargs["measure_tokens"](group[0]) == 39999
            yield group

    monkeypatch.setattr(mini_duel, "sample_document_batches", measured_batches)

    @contextmanager
    def pool(snapshots, gpu_ids, directory, runtime, on_phase, limits, channel):
        reports = {role: [{"scored_tokens": 0}] for role in snapshots}

        def score(docs, tokens):
            on_phase({"phase": "model_loading"})
            on_phase({"phase": "scoring", "scored_tokens": 999999})
            assert tokens.keys() == snapshots.keys()
            assert all(len(row) == 40000 for row in tokens["king"])
            if "horizon" in snapshots:
                assert all(len(row) == 60000 for row in tokens["horizon"])
            for role, rows in tokens.items():
                reports[role][0]["scored_tokens"] += sum(len(row) - 1 for row in rows)
            result = {role: [2.0] * len(docs) for role in snapshots}
            if reports["king"][0]["scored_tokens"] == 39999:
                result["challenger"] = [1.0]
            return result

        yield score, reports

    monkeypatch.setattr(mini_duel, "mini_pool", pool)
    req = SimpleNamespace(
        max_document_tokens=50000,
        packed_dataset=mix,
        bootstrap_seed=1,
        alpha=0.05,
        n_bootstrap=20,
        delta_threshold=0.0015,
    )
    base = SimpleNamespace(
        _gpu_ids=list(range(8)),
        _idle_horizon=None,
        dataset_seed=lambda _: 123,
        SHARD_CACHE_DIR=tmp_path,
    )
    progress = []
    verdict, meta, _ = mini_duel.run_mini_duel(
        base, req, channel_id, "k", "c", progress.append, lambda: None
    )
    paired = [event for event in progress if event["phase"] == "mini_scoring"]
    assert paired[0]["percent"] == pytest.approx(39.999)
    assert paired[-1]["percent"] == 99.9
    assert all(event["mini_progress"]["target_tokens"] == 100_000 for event in progress)
    for event in progress:
        p = event["mini_progress"]
        n = event["completed_sequences"]
        assert p["paired_tokens"] == 39999 * n
        if channel_id in (3, 4) and n:
            assert (p["wins"], p["ties"]) == (1, n - 1)
        else:
            assert "wins" not in p and "ties" not in p
        if channel_id == 3:
            assert "bootstraps" not in p
        assert "accepted" not in p and "verdict" not in p
    preview = paired[1]["mini_progress"]
    if channel_id != 3:
        assert preview["checkpoint_documents"] == 1
        assert preview["bootstraps"] == 20
        assert preview["threshold"] == 0.01
        assert ("horizon_lcb" in preview) == (channel_id in (1, 4))
        assert ("raw_lcb" in preview) == (channel_id in (2, 4))
        if channel_id in (1, 4):
            assert preview["horizon_documents"] == 0
        if channel_id in (2, 4):
            assert preview["raw_lcb"] == preview["raw_mu_hat"] > 0
        assert progress[-1]["mini_progress"]["checkpoint_documents"] == len(paired)
    percentages = [event["percent"] for event in progress]
    assert percentages == sorted(percentages)
    assert progress[-1]["phase"] == "mini_finalizing"
    assert percentages[-1] == 100.0
    assert progress[-1]["mini_progress"]["paired_tokens"] == meta["scored_targets"]["king"]
    samples = verdict["sample_results"]
    expected = mini_verdict(
        channel_id, samples["king_nll"], samples["challenger_nll"],
        [d["byte_length"] for d in samples["documents"]],
        reference_nll=samples.get("reference_nll"), bootstrap_seed=req.bootstrap_seed,
        n_bootstrap=req.n_bootstrap, alpha=req.alpha,
    )
    assert verdict["rules"] == expected["rules"]
    assert verdict["verdict"] == expected["verdict"]
    assert meta["n_documents"] == verdict["n_sequences"] > 0
    assert (
        meta["scored_targets"]["king"]
        == meta["scored_targets"]["challenger"]
        == 39999 * meta["n_documents"]
    )
    assert verdict["sample_receipt"]
    assert ("reference_nll" in verdict["sample_results"]) == (channel_id in (1, 4))


@pytest.mark.parametrize("free_gib,exclusive", [(140, False), (116, True)])
def test_mixed_contexts_preserve_entire_documents_and_order(
    tmp_path, monkeypatch, free_gib, exclusive
):
    from teutonic.evaluator import mini_pool

    live = []
    calls = []

    class Worker:
        def __init__(
            self,
            role,
            snapshot,
            gpu_ids,
            directory,
            identity,
            on_phase,
            *,
            worker_id,
            max_model_len,
            exclusive,
            eos_token_id,
        ):
            self.role = role
            self.capacity = max_model_len
            self.exclusive = exclusive
            self.report = {"worker_id": worker_id}

        def __enter__(self):
            if self.exclusive:
                assert all(w.role == self.role for w in live)
            live.append(self)
            return self

        def __exit__(self, *exc):
            live.remove(self)

        def wait_ready(self):
            pass

        def score(self, docs, rows):
            for d, row in zip(docs, rows, strict=True):
                calls.append((self.role, d, self.capacity, self.exclusive, len(row)))
                assert len(row) < self.capacity
            return [{"nll": len(row)} for row in rows]

    monkeypatch.setattr(mini_pool, "MiniWorker", Worker)
    monkeypatch.setattr(mini_pool, "free_gpu_bytes", lambda _: free_gib * 1024**3)
    monkeypatch.setattr(mini_pool, "wait_for_gpu_release", lambda _: None)
    roles = {"king": "k", "challenger": "c", "horizon": "h"}
    limits = {"king": 1000000, "challenger": 1000000, "horizon": 524288}
    lengths = {
        "king": [35000, 2, 32767, 70000],
        "challenger": [35000, 2, 32767, 70000],
        "horizon": [9, 3, 30000, 100000],
    }
    rows = {r: [range(n) for n in group] for r, group in lengths.items()}
    with mini_pool.mini_pool(roles, range(8), tmp_path, {}, lambda _: None, limits, 4) as (
        score,
        _,
    ):
        assert score(range(4), rows) == lengths
        if not exclusive:
            # Crossing the former 32K boundary within the loaded capacity
            # requires neither a reload nor a layout change.
            before = len(live)
            workers = list(live)
            again = {r: [range(32768)] for r in roles}
            assert score([0], again) == {r: [32768] for r in roles}
            assert before == 24 and live == workers
        with pytest.raises(ValueError, match="checkpoint context"):
            score([0], {"king": [range(3)], "challenger": [range(3)], "horizon": [range(524288)]})
    assert not live
    assert len(calls) == (12 if exclusive else 15)
    assert all(call[3] == exclusive for call in calls)
    assert max(cap for role, i, cap, exclusive, n in calls if role == "king") == 9 * 8192
    assert max(cap for role, i, cap, exclusive, n in calls if role == "horizon") == 13 * 8192


@pytest.mark.parametrize("role,layers", [("king", 24), ("challenger", 24), ("horizon", 36)])
def test_dedicated_cache_tracks_one_document(role, layers):
    from teutonic.evaluator.mini_pool import mini_settings

    short = mini_settings(role, 32768)
    assert short["kv_cache_memory_bytes"] == 6 * 1024**3
    assert short["max_num_seqs"] == 32
    settings = mini_settings(role, 100001, exclusive=True)
    bytes_per_token = layers * 8 * 128 * 2 * 2
    assert settings["max_num_seqs"] == 1
    assert settings["max_model_len"] == 100001
    assert settings["kv_cache_memory_bytes"] == 14 * 8192 * bytes_per_token
    larger = mini_settings(role, 200001, exclusive=True)
    assert larger["kv_cache_memory_bytes"] > settings["kv_cache_memory_bytes"]
