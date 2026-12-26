"""Tests for reference miner follow-ups: live burn, commit verification, schedule pacing, error-feedback persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from teutonic_m1.chain.finney import CommitBurnInfo
from teutonic_m1.crypto.presigned import generate_ed25519_hotkey
from teutonic_m1.stream.apply_loop import init_stream_genesis
from teutonic_m1.stream.config import StreamConfig
from teutonic_m1.stream.miner import StreamMiner
from teutonic_m1.stream.r2_stream import build_stream_presigned_manifest


def test_miner_error_feedback_persists_across_restart(tmp_path: Path) -> None:
    val_cfg = StreamConfig(model_scale="tiny", chunk_size=4096, k=16, work_dir=tmp_path / "val_work")
    init_stream_genesis(val_cfg, start_block=1000, offline=True, seed=0)
    ckpt_dir = val_cfg.checkpoints_dir / "seq_00000000"

    work = tmp_path / "miner_work"
    m1 = StreamMiner(
        work_dir=work,
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        local_steps=1,
        seq_len=16,
        batch_size=1,
        offline=True,
    )
    m1.sync_from_local(ckpt_dir, checkpoint_seq=0)
    seqs = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    m1.train_and_encode(train_sequences=seqs)

    ef_path = work / "error_feedback.safetensors"
    assert ef_path.is_file()
    assert len(m1.error_feedback) > 0

    # New StreamMiner instance on the same work_dir must reload error_feedback
    m2 = StreamMiner(
        work_dir=work,
        model_scale="tiny",
        chunk_size=4096,
        k=16,
        local_steps=1,
        seq_len=16,
        batch_size=1,
        offline=True,
    )
    assert set(m2.error_feedback.keys()) == set(m1.error_feedback.keys())
    for k in m1.error_feedback:
        assert torch.allclose(m2.error_feedback[k], m1.error_feedback[k])


def test_miner_upload_and_commit_uses_live_burn_and_verifies_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sk, hk = generate_ed25519_hotkey()

    class _FakeSubStore:
        def generate_presigned_put(self, object_key: str, *, expires_in: int, content_type: str) -> str:
            return f"https://r2.example.com/{object_key}"

    manifest = build_stream_presigned_manifest(
        _FakeSubStore(),  # type: ignore[arg-type]
        {7: hk},
        slots_per_uid=2,
        ttl_seconds=7200,
        max_bytes=1024,
    )

    class _FakeR2:
        def fetch_presigned_manifest(self) -> dict[str, Any]:
            return manifest

    class _FakeKP:
        ss58_address = hk

    class _FakeChain:
        netuid = 3

        def __init__(self, now_block: int, is_success: bool) -> None:
            self._now_block = now_block
            self._is_success = is_success
            self.last_max_burn_rao: int | None = None

        def current_block(self) -> int:
            return self._now_block

        def fetch_commit_burn_config(self) -> CommitBurnInfo:
            # Stored burn is 0.50 TAO (above max_burn_tao=0.25), but after 100 blocks (2 half-lives)
            # live burn is 0.125 TAO (below max_burn_tao=0.25)!
            return CommitBurnInfo(
                netuid=3,
                channel=1,
                enabled=True,
                burn_rao=500_000_000,
                min_burn_rao=1_000,
                max_burn_rao=10_000_000_000,
                half_life=50,
                last_update_block=1000,
            )

        def commit_stream_update(self, **kwargs: Any) -> dict[str, Any]:
            self.last_max_burn_rao = kwargs["max_burn_rao"]
            return {
                "dry_run": False,
                "is_success": self._is_success,
                "extrinsic_hash": "0xabc123",
                "block_hash": "0xdef456",
                "block_number": self._now_block + 1,
                "error_message": None if self._is_success else "BurnPriceLimitExceeded",
                "max_burn_rao": kwargs["max_burn_rao"],
            }

    monkeypatch.setattr("teutonic_m1.stream.miner.upload_teu_via_presigned_url", lambda url, p: None)

    teu_file = tmp_path / "u.teu"
    teu_file.write_bytes(b"1234")

    # 1. At block 1100 (live burn = 0.125 TAO <= 0.25): proceeds and succeeds
    chain_ok = _FakeChain(now_block=1100, is_success=True)
    miner = StreamMiner(
        work_dir=tmp_path / "m_ok",
        model_scale="tiny",
        r2_client=_FakeR2(),  # type: ignore[arg-type]
        chain_client=chain_ok,
        keypair=_FakeKP(),
        ed25519_key=sk,
        uid=7,
        max_burn_tao=0.25,
    )
    res = miner.upload_and_commit(teu_file, "a" * 64, dry_run=False)
    assert res["is_success"] is True
    assert res["block_number"] == 1101
    assert res["live_burn_tao"] == pytest.approx(0.125)
    assert chain_ok.last_max_burn_rao == int(125_000_000 * 1.25) + 10_000_000

    # 2. Failed extrinsic must raise RuntimeError (never silently ignored)
    chain_fail = _FakeChain(now_block=1100, is_success=False)
    miner_fail = StreamMiner(
        work_dir=tmp_path / "m_fail",
        model_scale="tiny",
        r2_client=_FakeR2(),  # type: ignore[arg-type]
        chain_client=chain_fail,
        keypair=_FakeKP(),
        ed25519_key=sk,
        uid=7,
        max_burn_tao=0.25,
    )
    with pytest.raises(RuntimeError, match="BurnPriceLimitExceeded"):
        miner_fail.upload_and_commit(teu_file, "a" * 64, dry_run=False)


def test_miner_run_loop_paces_before_sync_and_commits_immediately(tmp_path: Path) -> None:
    events: list[str] = []

    class _FakeChain:
        def __init__(self) -> None:
            self.block = 100

        def current_block(self) -> int:
            return self.block

    chain = _FakeChain()
    miner = StreamMiner(
        work_dir=tmp_path / "m_loop",
        model_scale="tiny",
        chain_client=chain,
        min_interval_seconds=0.0,
        min_hotkey_spacing_blocks=25,
    )

    def _fake_sync() -> None:
        events.append(f"sync@{chain.block}")

    def _fake_train() -> tuple[Path, str, int, float]:
        events.append(f"train@{chain.block}")
        return tmp_path / "x.teu", "b" * 64, 1, 1.0

    def _fake_commit(p: Any, sha: str, *, dry_run: bool = False) -> dict[str, Any]:
        events.append(f"commit@{chain.block}")
        blk = chain.block
        return {"is_success": True, "block_number": blk}

    def _fake_sleep(secs: float, stop_event: Any) -> None:
        events.append("wait")
        chain.block += 25

    miner.sync_from_r2 = _fake_sync  # type: ignore[method-assign]
    miner.train_and_encode = _fake_train  # type: ignore[method-assign]
    miner.upload_and_commit = _fake_commit  # type: ignore[method-assign]
    miner._sleep_interruptible = _fake_sleep  # type: ignore[method-assign]

    miner.run_loop(max_rounds=2, dry_run=False)

    # Round 1: sync -> train -> immediate commit (no wait between train and commit)
    # Round 2: wait for 25-block spacing BEFORE sync -> sync -> train -> immediate commit
    assert events == [
        "sync@100",
        "train@100",
        "commit@100",
        "wait",
        "sync@125",
        "train@125",
        "commit@125",
    ]
