"""Multi-URL parallel leave-one-out eval dispatch: URL parsing, EvalClientPool, run-epoch parity."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pytest

import teutonic_m1.cli as cli
import teutonic_m1.eval_server.client as client_mod
from teutonic_m1.contracts import LossResult, LoraRef
from teutonic_m1.eval_server.client import EvalClientPool, EvalPoolError, parse_eval_server_urls
from teutonic_m1.storage import ValidatorStateStore

URLS8 = [f"http://127.0.0.1:{p}" for p in range(8000, 8008)]


# ------------------------------------------------------------------ URL parsing
def test_parse_single_comma_repeated_and_dedupe() -> None:
    assert parse_eval_server_urls("http://127.0.0.1:8000") == ["http://127.0.0.1:8000"]
    assert parse_eval_server_urls(",".join(URLS8)) == URLS8
    assert parse_eval_server_urls([URLS8[0], URLS8[1]]) == URLS8[:2]
    assert parse_eval_server_urls([f"{URLS8[0]},{URLS8[1]}", URLS8[2], f"{URLS8[1]}/"]) == URLS8[:3]
    assert parse_eval_server_urls(" a , ,b, a ") == ["a", "b"]
    with pytest.raises(ValueError):
        parse_eval_server_urls(" , ")


def test_cli_eval_server_url_forms() -> None:
    parser = cli._build_validator_parser()
    base = ["run-epoch", "--epoch", "0", "--base-checkpoint", "x"]
    a = parser.parse_args(base + ["--eval-server-url", "http://127.0.0.1:8000"])
    assert parse_eval_server_urls(a.eval_server_url) == [URLS8[0]]
    a = parser.parse_args(base + ["--eval-server-url", ",".join(URLS8)])
    assert parse_eval_server_urls(a.eval_server_url) == URLS8
    rep: list[str] = []
    for u in URLS8:
        rep += ["--eval-server-url", u]
    a = parser.parse_args(base + rep)
    assert parse_eval_server_urls(a.eval_server_url) == URLS8
    a = parser.parse_args(base + ["--eval-server-urls", ",".join(URLS8[:4]), "--eval-server-url", URLS8[4]])
    assert parse_eval_server_urls(a.eval_server_url) == URLS8[:5]
    with pytest.raises(SystemExit):
        parser.parse_args(base)


# ------------------------------------------------------------------ fake worker
class FakeWorker:
    """Simulates one weight-swap GPU worker: exclusive passes, deterministic losses."""

    registry: dict[str, "FakeWorker"] = {}
    loaded_model: Optional[str] = None
    lock = threading.Lock()

    def __init__(self, url: str, *, weight_swap: bool = True, delay: float = 0.0,
                 shadow_ready: bool = True, fail_on: Optional[str] = None, **kw: Any) -> None:
        self.base_url = url.rstrip("/")
        self.weight_swap = weight_swap
        self.delay = delay
        self.shadow_ready = shadow_ready
        self.fail_on = fail_on
        self.active = 0
        self.max_active = 0
        self.calls: list[tuple[tuple[str, float], ...]] = []
        self.snapshots = 0
        self.resets = 0
        self.active_sha = "base"
        self._lk = threading.Lock()
        FakeWorker.registry[self.base_url] = self

    def close(self) -> None:
        pass

    def health(self) -> bool:
        return True

    def collective_rpc(self, method: str, **kw: Any) -> list[Any]:
        assert method == "get_weight_swap_status"
        info: dict[str, Any] = {"shadow_ready": self.shadow_ready, "active_coalition_sha256": self.active_sha}
        if FakeWorker.loaded_model is not None:
            # Mimic a real worker reporting the base checkpoint it was launched with.
            info["model_path"] = FakeWorker.loaded_model
        return [info]

    def snapshot_base_weights(self) -> list[Any]:
        self.snapshots += 1
        self.shadow_ready = True
        return []

    def reset_to_base(self) -> list[Any]:
        self.resets += 1
        self.active_sha = "base"
        return []

    def loss_coalition(self, token_ids: list[list[int]], weighted: Any) -> LossResult:
        with self._lk:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            key = tuple(sorted((str(p), round(float(w), 12)) for p, w in weighted))
            with self._lk:
                self.calls.append(key)
            if self.delay:
                time.sleep(self.delay)
            if self.fail_on is not None and any(self.fail_on in str(p) for p, _ in weighted) is False and weighted:
                pass
            if self.fail_on == self.base_url:
                raise ConnectionError(f"worker {self.base_url} down")
            self.active_sha = hashlib.sha256(repr(key).encode()).hexdigest() if key else "base"
            # deterministic loss depending on coalition membership and eval tokens
            acc = 0.0
            for p, w in key:
                acc -= (int(hashlib.sha256(p.encode()).hexdigest()[:6], 16) % 1000) / 1000.0 * w  # adapters improve loss
            per = [2.0 + acc + 0.001 * (sum(seq) % 7) + 0.0001 * i for i, seq in enumerate(token_ids)]
            return LossResult(mean_nll=sum(per) / len(per), n_tokens=len(per), per_seq_nll=per)
        finally:
            with self._lk:
                self.active -= 1


@pytest.fixture(autouse=True)
def _reset_registry():
    FakeWorker.registry = {}
    FakeWorker.loaded_model = None
    yield


def _pool(urls: Any, **kw: Any) -> EvalClientPool:
    return EvalClientPool(urls, client_factory=lambda u: FakeWorker(u, **kw))


def test_pool_mutual_exclusion_and_parallel_speedup() -> None:
    pool = _pool(URLS8, delay=0.05)
    seqs = [[1, 2, 3, 4]] * 4
    jobs = [[(f"/a/{i}", 1.0)] for i in range(16)]
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda w: pool.loss_coalition(seqs, w), jobs))
    dt = time.perf_counter() - t0
    assert len(res) == 16
    workers = list(FakeWorker.registry.values())
    assert len(workers) == 8
    assert all(w.max_active == 1 for w in workers)
    assert all(v == 1 for v in pool.max_active_by_url.values())
    assert sum(len(w.calls) for w in workers) == 16
    assert dt < 16 * 0.05 / 3  # ~2 waves of 8 => ~0.1s vs 0.8s serial
    # every pass ends with the worker reset to base
    assert all(w.active_sha == "base" and w.resets == len(w.calls) for w in workers)
    assert pool._available.qsize() == 8


def test_pool_single_worker_serializes() -> None:
    pool = _pool(URLS8[0], delay=0.01)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda i: pool.loss_coalition([[1, 2]], [(f"/a/{i}", 1.0)]), range(4)))
    assert FakeWorker.registry[URLS8[0]].max_active == 1


def test_pool_error_propagation_does_not_leak_workers() -> None:
    pool = _pool(URLS8[:2])
    FakeWorker.registry[URLS8[0]].fail_on = URLS8[0]
    FakeWorker.registry[URLS8[1]].fail_on = URLS8[1]
    for _ in range(5):
        with pytest.raises(ConnectionError):
            pool.loss_coalition([[1, 2]], [("/a/1", 1.0)])
    assert pool._available.qsize() == 2
    for w in FakeWorker.registry.values():
        assert w.resets >= 1 and w.active_sha == "base"


def test_pool_prepare_workers_snapshots_only_when_needed() -> None:
    pool = _pool(URLS8[:3])
    FakeWorker.registry[URLS8[1]].shadow_ready = False
    FakeWorker.registry[URLS8[2]].active_sha = "deadbeef"
    st = pool.prepare_workers()
    assert set(st) == set(URLS8[:3])
    assert FakeWorker.registry[URLS8[0]].snapshots == 0
    assert FakeWorker.registry[URLS8[1]].snapshots == 1
    assert FakeWorker.registry[URLS8[2]].snapshots == 0
    assert FakeWorker.registry[URLS8[2]].active_sha == "base"

    pool2 = _pool(URLS8[3:5])
    FakeWorker.registry[URLS8[4]].health = lambda: False  # type: ignore[method-assign]
    with pytest.raises(EvalPoolError, match="8004"):
        pool2.prepare_workers()


# ---------------------------------------------------------- mocked run-epoch
class _FakeLedger:
    instances: list["_FakeLedger"] = []

    def __init__(self, *a: Any, state_db: Any = None, public_dir: Any = None, download_dir: Any = None, **kw: Any) -> None:
        self.state_db = state_db
        self.public_dir = Path(public_dir)
        self.download_dir = Path(download_dir)
        self.netuid, self.mecid, self.channel = 3, 1, 1
        self._epochs: dict[int, Any] = {}
        self.refs: list[LoraRef] = []
        self.download_workers_seen: list[int] = []
        _FakeLedger.instances.append(self)

    def open_epoch(self, epoch: int, **kw: Any) -> int:
        return 100

    def is_closed(self, epoch: int, **kw: Any) -> bool:
        return True

    def close_reason(self, epoch: int) -> str:
        return "quorum"

    def close_block(self, epoch: int) -> int:
        return 110

    def current_block(self) -> int:
        return 120

    def get_block_hash(self, b: int) -> str:
        return "0x" + hashlib.sha256(str(b).encode()).hexdigest()

    def fetch_metagraph(self) -> Any:
        raise AssertionError("not needed")

    def close_and_publish(self, epoch: int, *, submissions_store: Any, rejected: Any, max_bytes: Any,
                          download_workers: int = 16) -> list[LoraRef]:
        self.download_workers_seen.append(download_workers)
        return list(self.refs)

    def get_commitments(self, epoch: int) -> list[Any]:
        return []

    def set_epoch_weights(self, **kw: Any) -> dict[str, Any]:
        scores = kw["lcb_scores"]
        uids = sorted(scores)
        return {"dests": uids, "weights": [int(scores[u] * 1000) for u in uids], "dry_run": True}

    def close(self) -> None:
        pass


class _Store:
    def __init__(self, *a: Any, **kw: Any) -> None:
        pass


class _Tok:
    pass


class _Sampler:
    def __init__(self, *a: Any, **kw: Any) -> None:
        pass

    def sample_epoch(self, **kw: Any) -> Any:
        n = kw["eval_tokens"] // kw["seq_len"]

        class _D:
            def eval_token_lists(self_inner) -> list[list[int]]:
                return [[(i * 7 + j) % 250 for j in range(kw["seq_len"])] for i in range(n)]

        return _D()


def _write_delta(directory: Path, value: float) -> None:
    import torch
    from safetensors.torch import save_file

    save_file({"delta.model.norm.weight": torch.tensor([value])}, directory / "adapter_model.safetensors",
              metadata={"format_version": "2", "r": "16", "lora_alpha": "32"})


def _install_mocks(monkeypatch: pytest.MonkeyPatch, n_miners: int, tmp_path: Path, *, delay: float = 0.0) -> None:
    import transformers
    import teutonic_m1.data.teutonic_dataset as ds

    refs = []
    for uid in range(1, n_miners + 1):
        d = tmp_path / "adapters" / f"uid_{uid}"
        d.mkdir(parents=True, exist_ok=True)
        _write_delta(d, float(uid))
        refs.append(LoraRef(uid=uid, epoch=0, path=str(d), sha256="0" * 64))

    made: list[_FakeLedger] = []

    def ledger_factory(*a: Any, **kw: Any) -> _FakeLedger:
        led = _FakeLedger(*a, **kw)
        led.refs = refs
        made.append(led)
        return led

    monkeypatch.setattr(cli, "FinneyChainLedger", ledger_factory)
    monkeypatch.setattr(cli, "R2ArtifactStore", _Store)
    monkeypatch.setattr(cli, "R2SubmissionsStore", _Store)
    monkeypatch.setattr(cli.R2Config, "from_env", classmethod(lambda cls, *a, **k: None))
    monkeypatch.setattr(cli.R2Config, "from_submissions_env", classmethod(lambda cls, *a, **k: None))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: _Tok()))
    monkeypatch.setattr(ds, "EpochSampler", _Sampler)
    import teutonic_m1.protocol.merge as merge_mod

    def fake_merge(base: Any, weighted: Any, out: Any, **kw: Any) -> None:
        Path(out).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(merge_mod, "merge_loras", fake_merge)
    monkeypatch.setattr(client_mod, "EvalClient", lambda url, **kw: FakeWorker(url, delay=delay))


def _run(tmp_path: Path, tag: str, url_args: list[str], *, state: bool = True, extra: list[str] | None = None) -> dict[str, Any]:
    FakeWorker.loaded_model = str(tmp_path / "base")
    work = tmp_path / tag
    argv = (["--state-db", str(work / "state.db")] if state else ["--no-state-db"]) + [
        "run-epoch", "--epoch", "0", "--base-checkpoint", str(tmp_path / "base"),
        "--work-dir", str(work / "w"), "--dry-run", "--eval-seed", "12345",
        "--eval-seqs", "8", "--eval-seq-len", "16",
    ] + url_args + (extra or [])
    db = work / "state.db"
    rc = cli.validator_main(argv)
    assert rc == 0
    out: dict[str, Any] = {"db": db, "work": work}
    if state:
        st = ValidatorStateStore(db)
        out["jobs"] = sorted(
            [{k: v for k, v in j.items() if k not in ("id", "updated_at")} for j in st.list_eval_jobs(0)],
            key=lambda j: (j["job_type"], j["coalition_key"]),
        )
        out["scores"] = sorted(
            [{k: v for k, v in s.items() if k not in ("updated_at",)} for s in st.list_scores(0)],
            key=lambda s: s["uid"],
        )
        st.close()
    audits = list((work / "w").rglob("eval_audit.json"))
    out["audit"] = audits[0].read_text() if audits else None
    return out


def test_run_epoch_multi_url_matches_single_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    _install_mocks(monkeypatch, 6, tmp_path, delay=0.03)
    single = _run(tmp_path, "single", ["--eval-server-url", URLS8[0]])
    single_calls = dict(FakeWorker.registry)
    FakeWorker.registry = {}
    capsys.readouterr()
    multi = _run(tmp_path, "multi", ["--eval-server-url", ",".join(URLS8)])
    out = capsys.readouterr().out
    multi_calls = dict(FakeWorker.registry)

    assert single["jobs"] == multi["jobs"]
    coal_loo = [j for j in multi["jobs"] if j["job_type"] in ("coalition", "loo")]
    assert len(coal_loo) == 7  # coalition + 6 LOO
    assert len([j for j in multi["jobs"] if j["job_type"] == "solo"]) == 6
    assert len([j for j in multi["jobs"] if j["job_type"] == "base"]) == 1
    assert single["scores"] == multi["scores"]
    assert single["audit"] == multi["audit"] and multi["audit"] is not None
    assert "Eval pool: 8 worker(s)" in out
    assert "lcb_scores" in out
    # coalition sha / losses identical
    assert [j["per_doc_losses_json"] for j in single["jobs"]] == [j["per_doc_losses_json"] for j in multi["jobs"]]
    used = [u for u, w in multi_calls.items() if w.calls]
    assert len(used) > 1
    assert all(w.max_active <= 1 for w in multi_calls.values())
    assert len(single_calls[URLS8[0]].calls) == 19  # 7 coalition+LOO + 1 base + 6 solo + 1 post-merge candidate (base reused) + 4 shadow line-search scales


def test_run_epoch_repeated_flag_and_no_state_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    _install_mocks(monkeypatch, 4, tmp_path)
    _run(tmp_path, "a", ["--eval-server-url", URLS8[0]], state=False)
    out_a = capsys.readouterr().out
    FakeWorker.registry = {}
    args: list[str] = []
    for u in URLS8[:3]:
        args += ["--eval-server-url", u]
    _run(tmp_path, "b", args, state=False)
    out_b = capsys.readouterr().out
    ja = json.loads(out_a[out_a.index("{"):])
    jb = json.loads(out_b[out_b.index("{"):])
    assert ja["lcb_scores"] == jb["lcb_scores"]
    assert len([w for w in FakeWorker.registry.values() if w.calls]) >= 2


def test_run_epoch_crash_resume_skips_completed_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    _install_mocks(monkeypatch, 5, tmp_path)
    first = _run(tmp_path, "r", ["--eval-server-url", ",".join(URLS8[:4])])
    assert all(j["status"] == "completed" for j in first["jobs"])
    calls_before = sum(len(w.calls) for w in FakeWorker.registry.values())
    assert calls_before == 17  # 6 coalition+LOO + 1 base + 5 solo + 1 post-merge candidate (base reused) + 4 shadow line-search scales
    # Simulate restart: epoch failed previously, rerun same work dir/state db
    capsys.readouterr()
    second = _run(tmp_path, "r", ["--eval-server-url", ",".join(URLS8[:4])])
    out = capsys.readouterr().out
    calls_after = sum(len(w.calls) for w in FakeWorker.registry.values())
    assert calls_after == 5  # 0 coalition/LOO/base/solo GPU passes re-run; only the post-merge candidate pass + 4 shadow line-search scales
    assert out.count("Resumed completed") == 12  # 6 coalition+LOO + base + 5 solo
    assert first["jobs"] == second["jobs"] and first["scores"] == second["scores"]


def test_run_epoch_worker_failure_surfaces_and_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, 5, tmp_path)
    orig = client_mod.EvalClient

    def factory(url: str, **kw: Any) -> FakeWorker:
        w = orig(url, **kw)
        if url == URLS8[2]:
            w.fail_on = url
        return w

    monkeypatch.setattr(client_mod, "EvalClient", factory)
    with pytest.raises(ConnectionError):
        _run(tmp_path, "f", ["--eval-server-url", ",".join(URLS8[:4])], extra=["--eval-max-attempts", "1"])
    st = ValidatorStateStore(tmp_path / "f" / "state.db")
    try:
        jobs = st.list_eval_jobs(0)
        assert jobs and all(j["status"] in ("completed", "failed") for j in jobs)
        assert any(j["status"] == "failed" for j in jobs)
        assert st.get_epoch(0)["status"] == "failed"
    finally:
        st.close()


@pytest.mark.parametrize("count", [2, 4])
def test_run_epoch_screens_cancelling_updates_before_eval(tmp_path, monkeypatch, count):
    _install_mocks(monkeypatch, count, tmp_path)
    _write_delta(tmp_path / "adapters" / "uid_2", -1.0)
    result = _run(tmp_path, "screen", ["--eval-server-url", URLS8[0]])
    with ValidatorStateStore(result["db"]) as db:
        for uid in (1, 2):
            row = db.get_submission(0, uid)
            assert row["verification_status"] == "rejected"
            assert f"cancelling update with uid={3 - uid}" in row["rejection_reason"]
    assert {row["uid"] for row in result["scores"]} == set(range(3, count + 1))
    jobs_cl = [j for j in result["jobs"] if j["job_type"] in ("coalition", "loo")]
    assert len(jobs_cl) == (3 if count == 4 else 0)


def test_rescreen_neutralizes_stale_scores_from_same_epoch(tmp_path, monkeypatch):
    _install_mocks(monkeypatch, 2, tmp_path)
    _write_delta(tmp_path / "adapters" / "uid_2", -1.0)
    with ValidatorStateStore(tmp_path / "retry" / "state.db") as db:
        db.ensure_epoch(0)
        db.upsert_score(0, 1, normalized_weight=0.55, marginal_lcb=15.0)
        db.upsert_score(0, 2, normalized_weight=0.45, marginal_lcb=12.0)
    result = _run(tmp_path, "retry", ["--eval-server-url", URLS8[0]])
    assert len(result["scores"]) == 2
    for row in result["scores"]:
        assert row["normalized_weight"] == row["marginal_lcb"] == 0.0


def test_group_screen_excludes_only_participating_uids(tmp_path, monkeypatch):
    _install_mocks(monkeypatch, 5, tmp_path)
    # Scaled by 0.1 so every norm is below MIN_LARGE_OPPOSING_NORM and the k-way group screen is exercised.
    for uid, value in enumerate([5., -3., -2., 0.1, 0.2], start=1):
        _write_delta(tmp_path / "adapters" / f"uid_{uid}", value)
    result = _run(tmp_path, "group", ["--eval-server-url", URLS8[0]])
    with ValidatorStateStore(result["db"]) as db:
        for uid in (1, 2, 3):
            row = db.get_submission(0, uid)
            assert row["verification_status"] == "rejected"
            assert "uids=[1, 2, 3]" in row["rejection_reason"]
    assert {row["uid"] for row in result["scores"]} == {4, 5}
    assert len([j for j in result["jobs"] if j["job_type"] in ("coalition", "loo")]) == 3


def test_cancellation_group_screen_keeps_non_cancelling_negative_dos_victim(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    _install_mocks(monkeypatch, 7, tmp_path)
    vectors = {
        # 3-way cancelling group: residual = 25 / 3625 = 0.0069 <= 0.01 (caught by cancelling_adapters)
        1: [5.0, 0.0, 0.0],
        2: [-3.0, 0.0, 0.0],
        3: [-1.5, 0.0, 0.0],
        # Mismatched negative pair (residual = 0.615 > 0.01): NOT rejected pre-eval (no magnitude-blind -0.5 DoS)
        4: [0.0, 50.0, 0.0],
        5: [0.0, -10.0, 0.0],
        # Honest miners on orthogonal direction
        6: [0.0, 0.0, 1.0],
        7: [0.0, 0.0, 2.0],
    }
    for uid, vec in vectors.items():
        save_file(
            {"delta.model.norm.weight": torch.tensor(vec, dtype=torch.float32)},
            tmp_path / "adapters" / f"uid_{uid}" / "adapter_model.safetensors",
            metadata={"format_version": "2", "r": "16", "lora_alpha": "32"},
        )
    with ValidatorStateStore(tmp_path / "combined" / "state.db") as db:
        db.ensure_epoch(0)
        db.upsert_score(0, 1, normalized_weight=0.5, marginal_lcb=10.0)
        db.upsert_score(0, 2, normalized_weight=0.5, marginal_lcb=10.0)
    result = _run(tmp_path, "combined", ["--eval-server-url", URLS8[0]])
    with ValidatorStateStore(result["db"]) as db:
        for uid in (1, 2, 3):
            row = db.get_submission(0, uid)
            assert row["verification_status"] == "rejected"
            assert "uids=[1, 2, 3]" in row["rejection_reason"]
        for uid in (4, 5, 6, 7):
            row = db.get_submission(0, uid)
            assert row is None or row["verification_status"] != "rejected"
    scores_by_uid = {row["uid"]: row for row in result["scores"]}
    assert scores_by_uid[1]["normalized_weight"] == 0.0
    assert scores_by_uid[2]["normalized_weight"] == 0.0
    assert {4, 5, 6, 7}.issubset(scores_by_uid.keys())
    assert len([j for j in result["jobs"] if j["job_type"] in ("coalition", "loo")]) == 5  # coalition + 4 LOO
