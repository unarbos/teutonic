"""Unit and end-to-end mock trial tests for Module E (teutonic_m1.orchestrator)."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from teutonic_m1.contracts import EncryptedSubmission
from teutonic_m1.orchestrator import (
    DefaultBackend,
    MissingModuleError,
    TrialConfig,
    run_trial,
)
from teutonic_m1.orchestrator.backend import (
    normalize_closed_commitments,
    normalize_epoch_data,
    normalize_token_sequences,
)
from teutonic_m1.orchestrator.run_mock_trial import (
    build_parser,
    build_poison_map,
    main,
)
from test_orchestrator_fakes import FakeBackend


def test_top_level_imports_are_light():
    """Importing teutonic_m1.orchestrator must not pull in torch, transformers, or vllm."""
    code = (
        "import sys, teutonic_m1.orchestrator, teutonic_m1.orchestrator.run_mock_trial; "
        "heavy = [m for m in ('torch', 'transformers', 'vllm', 'peft') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cpu_smoke_two_epochs_end_to_end(tmp_path: Path):
    """Run full 2-epoch cpu-smoke trial with fakes and verify all protocol checks pass."""
    out_dir = tmp_path / "smoke_out"
    cfg = TrialConfig(
        mode="cpu-smoke",
        epochs=2,
        miners=4,
        k=4,
        out_dir=str(out_dir),
        seed=42,
        n_permutations=8,
        train_steps=4,
    )
    backend = FakeBackend()
    report = run_trial(cfg, backend=backend)

    assert report.mode == "cpu-smoke"
    assert len(report.epochs) == 2
    assert len(report.eval_loss_trajectory) == 3  # epoch 0, epoch 1, final fresh eval

    # All verification checks must pass
    assert report.checks.crypto_roundtrip_ok is True
    assert report.checks.commitment_verified_ok is True
    assert report.checks.quorum_enforced_ok is True
    assert report.checks.poison_rejected_ok is True
    assert report.checks.shapley_weights_ok is True
    assert report.checks.merge_deterministic_ok is True
    assert report.checks.eval_loss_reduced is True
    assert report.checks.all_passed is True

    # Eval loss actually went down across epochs on fresh eval slices
    assert report.final_eval_loss < report.initial_eval_loss
    assert report.eval_loss_delta < 0.0

    # Poison miners were committed and rejected in every epoch
    for ep in report.epochs:
        assert ep.poison_map == {2: "ascent", 3: "noise"}
        assert ep.poison_uids_committed == [2, 3]
        assert ep.poison_uids_rejected == [2, 3]
        assert ep.poison_uids_zero_reward == [2, 3]
        assert ep.merge_manifest is not None
        assert ep.merge_manifest["base_sha256_before"] != ep.merge_manifest["base_sha256_after"]
        assert ep.eval_loss_after_same_slice is not None
        assert ep.eval_loss_after_same_slice < ep.eval_loss_before

    # Verify trial_report.json and summary.md outputs
    json_path = out_dir / "trial_report.json"
    md_path = out_dir / "summary.md"
    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["checks"]["all_passed"] is True
    assert len(parsed["epochs"]) == 2
    assert parsed["final_eval_loss"] < parsed["initial_eval_loss"]

    md_text = md_path.read_text(encoding="utf-8")
    assert "PASS" in md_text
    assert "## Verification Checks" in md_text
    assert "### Epoch 0 Miner Scores" in md_text
    assert "### Epoch 1 Miner Scores" in md_text


def test_quorum_cutoff_when_miners_exceed_k(tmp_path: Path):
    """When miners > K, exactly K commit, M-K are rejected as late, and poison is still tested."""
    cfg = TrialConfig(
        mode="cpu-smoke",
        epochs=1,
        miners=6,
        k=4,
        out_dir=str(tmp_path / "quorum_cut"),
        seed=7,
    )
    report = run_trial(cfg, backend=FakeBackend())

    ep = report.epochs[0]
    assert ep.quorum_closed_by == "quorum"
    assert len(ep.committed_uids) == 4
    assert ep.rejected_late_uids == [4, 5]
    assert ep.quorum_enforced_ok is True
    # Poison UIDs placed inside the first K=4 window so screening exercises them
    assert set(ep.poison_uids_committed) == {2, 3}
    assert ep.poison_rejected_ok is True
    assert report.checks.all_passed is True


def test_quorum_timeout_when_miners_below_k(tmp_path: Path):
    """When miners < K, quorum closes via timeout after max_wait_blocks."""
    cfg = TrialConfig(
        mode="cpu-smoke",
        epochs=1,
        miners=3,
        k=8,
        out_dir=str(tmp_path / "quorum_timeout"),
        max_wait_blocks=5,
        seed=11,
    )
    report = run_trial(cfg, backend=FakeBackend())

    ep = report.epochs[0]
    assert ep.quorum_closed_by == "timeout"
    assert ep.committed_uids == [0, 1, 2]
    assert ep.rejected_late_uids == []
    assert ep.quorum_enforced_ok is True
    assert report.checks.all_passed is True


def test_detects_crypto_roundtrip_corruption(tmp_path: Path):
    cfg = TrialConfig(
        mode="cpu-smoke",
        epochs=1,
        miners=3,
        k=3,
        out_dir=str(tmp_path / "bad_crypto"),
    )
    report = run_trial(cfg, backend=FakeBackend(corrupt_crypto=True))
    assert report.checks.crypto_roundtrip_ok is False
    assert report.checks.all_passed is False


def test_detects_nondeterministic_merge(tmp_path: Path):
    cfg = TrialConfig(
        mode="cpu-smoke",
        epochs=1,
        miners=3,
        k=3,
        out_dir=str(tmp_path / "bad_merge"),
    )
    report = run_trial(cfg, backend=FakeBackend(nondeterministic_merge=True))
    assert report.checks.merge_deterministic_ok is False
    assert report.checks.all_passed is False


def test_detects_poison_not_rejected(tmp_path: Path):
    cfg = TrialConfig(
        mode="cpu-smoke",
        epochs=1,
        miners=4,
        k=4,
        out_dir=str(tmp_path / "bad_screen"),
    )
    report = run_trial(cfg, backend=FakeBackend(disable_poison_screen=True))
    assert report.checks.poison_rejected_ok is False
    assert report.checks.all_passed is False


def test_live_b300_mode_config_and_managed_server_toggle(tmp_path: Path):
    """Verify live-b300 resolves 35b/bfloat16/cuda/K=16 and toggles managed eval server."""
    cfg_managed = TrialConfig(
        mode="live-b300",
        epochs=1,
        miners=4,
        out_dir=str(tmp_path / "live_managed"),
        eval_port=8123,
    )
    rc = cfg_managed.resolved()
    assert rc["scale"] == "35b"
    assert rc["dtype"] == "bfloat16"
    assert rc["device"] == "cuda"
    assert rc["k"] == 16
    assert rc["manage_eval_server"] is True

    be = FakeBackend()
    report = run_trial(cfg_managed, backend=be)
    assert report.checks.all_passed is True
    # Scorer was called with live-b300 + manage_eval_server=True (once for epoch 0, once for final eval)
    assert len(be.scorer_calls) == 2
    assert all(c["mode"] == "live-b300" and c["manage_eval_server"] is True for c in be.scorer_calls)
    assert all(c["eval_port"] == 8123 for c in be.scorer_calls)

    # With explicit --eval-url, manage_eval_server defaults to False
    cfg_url = TrialConfig(
        mode="live-b300",
        epochs=1,
        miners=4,
        k=4,
        out_dir=str(tmp_path / "live_url"),
        eval_url="http://127.0.0.1:8000",
    )
    assert cfg_url.resolved()["manage_eval_server"] is False
    be2 = FakeBackend()
    report2 = run_trial(cfg_url, backend=be2)
    assert report2.checks.all_passed is True
    assert all(c["eval_url"] == "http://127.0.0.1:8000" and not c["manage_eval_server"] for c in be2.scorer_calls)


def test_build_poison_map_respects_active_window():
    assert build_poison_map(n_miners=1, quorum_k=1, n_ascent=1, n_noise=1) == {}
    assert build_poison_map(n_miners=2, quorum_k=2, n_ascent=1, n_noise=1) == {1: "ascent"}
    assert build_poison_map(n_miners=4, quorum_k=4, n_ascent=1, n_noise=1) == {2: "ascent", 3: "noise"}
    assert build_poison_map(n_miners=10, quorum_k=4, n_ascent=1, n_noise=1) == {2: "ascent", 3: "noise"}


def test_normalization_helpers(tmp_path: Path):
    # 1D numpy array -> chunked 2D list[list[int]]
    arr_1d = np.arange(10, dtype=np.int64)
    assert normalize_token_sequences(arr_1d, seq_len=4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]

    # 2D numpy array
    arr_2d = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    assert normalize_token_sequences(arr_2d, seq_len=3) == [[1, 2, 3], [4, 5, 6]]

    # EpochData as dict
    nd = normalize_epoch_data({"eval_tokens": arr_2d}, seq_len=3)
    assert nd.eval_token_ids == [[1, 2, 3], [4, 5, 6]]

    # closed_commitments normalization for dict, EncryptedSubmission, and custom dataclass
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / "u0.enc").write_bytes(b"a")
    (bucket / "u1.enc").write_bytes(b"b")

    @dataclass
    class CustomCommit:
        uid: int
        commitment_hex: str
        bucket_key: str

    raw_list = [
        {"uid": 0, "commitment_hex": "aa", "bucket_key": "u0.enc"},
        CustomCommit(uid=1, commitment_hex="bb", bucket_key="u1.enc"),
    ]
    subs = normalize_closed_commitments(raw_list, epoch=0, bucket_dir=bucket)
    assert len(subs) == 2
    assert isinstance(subs[0], EncryptedSubmission)
    assert subs[0].uid == 0 and subs[0].commitment == "aa" and subs[0].ciphertext_path.endswith("u0.enc")
    assert subs[1].uid == 1 and subs[1].commitment == "bb" and subs[1].ciphertext_path.endswith("u1.enc")


def test_default_backend_raises_clear_missing_module_error(tmp_path: Path, monkeypatch):
    """When sibling modules are absent, DefaultBackend raises MissingModuleError."""
    import sys

    for name in (
        "teutonic_m1.model.init_checkpoint",
        "teutonic_m1.protocol.crypto",
        "teutonic_m1.eval_server.client",
        "teutonic_m1.data.teutonic_dataset",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    be = DefaultBackend()
    with pytest.raises(MissingModuleError, match="Module A"):
        be.init_base_checkpoint("tiny", str(tmp_path / "ckpt"), seed=0, dtype="float32")
    with pytest.raises(MissingModuleError, match="Module C"):
        be.generate_keypair()
    with pytest.raises(MissingModuleError, match="Module B"):
        be.create_scorer("cpu-smoke", str(tmp_path / "ckpt"))
    with pytest.raises(MissingModuleError, match="Module D"):
        be.create_sampler(seed=0, cache_dir=str(tmp_path / "cache"))


def test_cli_parser_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_dir = tmp_path / "cli_out"
    parser = build_parser()
    args = parser.parse_args(
        ["--mode", "cpu-smoke", "--epochs", "2", "--miners", "4", "--k", "4", "--out", str(out_dir)]
    )
    assert args.mode == "cpu-smoke"
    assert args.epochs == 2
    assert args.miners == 4
    assert args.k == 4

    # Wire DefaultBackend -> FakeBackend to test main() end-to-end
    monkeypatch.setattr(
        "teutonic_m1.orchestrator.run_mock_trial.DefaultBackend",
        lambda: FakeBackend(),
    )
    rc = main(
        ["--mode", "cpu-smoke", "--epochs", "2", "--miners", "4", "--k", "4", "--out", str(out_dir)]
    )
    assert rc == 0
    assert (out_dir / "trial_report.json").exists()
    assert (out_dir / "summary.md").exists()

    # Non-zero exit code when a check fails in strict mode
    monkeypatch.setattr(
        "teutonic_m1.orchestrator.run_mock_trial.DefaultBackend",
        lambda: FakeBackend(corrupt_crypto=True),
    )
    rc_fail = main(
        ["--mode", "cpu-smoke", "--epochs", "1", "--miners", "3", "--k", "3", "--out", str(tmp_path / "cli_fail")]
    )
    assert rc_fail == 1
