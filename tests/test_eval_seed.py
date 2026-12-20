"""Eval seed derived from the post-cutoff finney close_block hash; run-epoch wiring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from teutonic_m1.chain.finney import FinneyChainLedger, derive_eval_seed, encode_commitment_payload

H1 = "0x" + "ab" * 32
H2 = "0x" + "cd" * 32


def test_derive_eval_seed_matches_formula_and_is_deterministic() -> None:
    msg = f"teutonic-m1-eval:3:0:1234:{H1}"
    expect = int.from_bytes(hashlib.sha256(msg.encode()).digest()[:8], "big")
    assert derive_eval_seed(3, 0, 1234, H1) == expect
    assert derive_eval_seed(3, 0, 1234, H1) == derive_eval_seed(3, 0, 1234, H1.upper().replace("0X", "0x"))
    assert 0 <= expect < 2**64


def test_derive_eval_seed_changes_with_block_hash_and_inputs() -> None:
    base = derive_eval_seed(3, 0, 1234, H1)
    assert derive_eval_seed(3, 0, 1234, H2) != base
    assert derive_eval_seed(3, 1, 1234, H1) != base
    assert derive_eval_seed(3, 0, 1235, H1) != base
    assert base != 9000 + 0


class _HashSubstrate:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def get_block_hash(self, block_id: int) -> str:
        self.calls.append(block_id)
        return (H1 if block_id % 2 == 0 else H2).upper().replace("0X", "0x")


def test_ledger_get_block_hash_normalizes() -> None:
    sub = _HashSubstrate()
    ledger = FinneyChainLedger(substrate=sub)
    assert ledger.get_block_hash(10) == H1
    assert ledger.get_block_hash(11) == H2
    assert sub.calls == [10, 11]


class _FakeVal:
    def __init__(self, v: Any) -> None:
        self.value = v


class _ChainSubstrate:
    """Minimal fake finney: 3 hotkeys, quorum of 2 commitments at blocks 101/102."""

    def __init__(self, hks: dict[int, str], commits: dict) -> None:
        self.block = 120
        self._hotkeys = hks
        self._commits = commits
        self.hash_calls: list[int] = []

    def get_block_number(self, _: Any) -> int:
        return self.block

    def get_block_hash(self, block_id: int) -> str:
        self.hash_calls.append(int(block_id))
        return "0x" + hashlib.sha256(f"blk{block_id}".encode()).hexdigest()

    def query(self, module: str, storage: str, params: list[Any]) -> _FakeVal:
        if (module, storage) == ("SubtensorModule", "SubnetworkN"):
            return _FakeVal(len(self._hotkeys))
        if (module, storage) == ("Commitments", "ChannelCommitmentOf"):
            return _FakeVal(self._commits.get((int(params[0]), str(params[1]), int(params[2]))))
        return _FakeVal(None)

    def query_map(self, module: str, storage: str, params: list[Any], page_size: int = 256) -> list[Any]:
        if (module, storage) == ("SubtensorModule", "Keys"):
            return [(_FakeVal(uid), _FakeVal(hk)) for uid, hk in self._hotkeys.items()]
        return []


def _closed_ledger(tmp_path: Path, state_db: Any = None) -> tuple[FinneyChainLedger, _ChainSubstrate]:
    from teutonic_m1.crypto.presigned import generate_ed25519_hotkey

    hks = {u: generate_ed25519_hotkey()[1] for u in (1, 2)}
    commits = {
        (3, hks[u], 1): {"block": 100 + u, "info": encode_commitment_payload(0, "ab" * 32, f"k{u}")}
        for u in (1, 2)
    }
    sub = _ChainSubstrate(hks, commits)
    ledger = FinneyChainLedger(
        netuid=3, channel=1, k=2, max_wait_blocks=50,
        download_dir=tmp_path / "dl", public_dir=tmp_path / "pub",
        substrate=sub, state_db=state_db,
    )
    ledger.open_epoch(0, start_block=100)
    ledger.poll_commitments(0)
    assert ledger.is_closed(0) and ledger.close_block(0) == 102
    return ledger, sub


def _args(**kw: Any) -> Any:
    import argparse

    base = dict(epoch=0, eval_seed=None, eval_seed_block=None, dry_run=True, eval_seqs=1024, eval_seq_len=1024)
    base.update(kw)
    return argparse.Namespace(**base)


def test_resolve_eval_seed_uses_close_block_hash(tmp_path: Path) -> None:
    from teutonic_m1.cli import _resolve_eval_seed

    ledger, sub = _closed_ledger(tmp_path)
    info = _resolve_eval_seed(_args(), ledger, None)
    assert sub.hash_calls == [102]
    bh = sub.get_block_hash(102)
    assert info["eval_seed_block"] == 102 and info["eval_seed_block_hash"] == bh
    assert info["eval_seed"] == derive_eval_seed(3, 0, 102, bh)
    assert info["eval_seed"] != 9000
    assert info["eval_seed_source"] == "close_block_hash"


def test_resolve_eval_seed_pinned_block_and_explicit_dry_run(tmp_path: Path) -> None:
    from teutonic_m1.cli import _resolve_eval_seed

    ledger, sub = _closed_ledger(tmp_path)
    info = _resolve_eval_seed(_args(eval_seed_block=110), ledger, None)
    assert info["eval_seed_block"] == 110 and info["eval_seed_source"] == "pinned_block_hash"
    with pytest.raises(SystemExit):
        _resolve_eval_seed(_args(eval_seed_block=101), ledger, None)  # before cutoff
    with pytest.raises(SystemExit):
        _resolve_eval_seed(_args(eval_seed=5, dry_run=False), ledger, None)
    info = _resolve_eval_seed(_args(eval_seed=5), ledger, None)
    assert info["eval_seed"] == 5 and info["eval_seed_source"] == "explicit_dry_run"


def test_resolve_eval_seed_persisted_and_reused_on_restart(tmp_path: Path) -> None:
    from teutonic_m1.cli import _resolve_eval_seed
    from teutonic_m1.storage import ValidatorStateStore

    db = tmp_path / "s.db"
    store = ValidatorStateStore(db)
    ledger, sub = _closed_ledger(tmp_path, store)
    first = _resolve_eval_seed(_args(), ledger, store)
    row = store.get_epoch(0)
    assert int(row["eval_seed"]) == first["eval_seed"] and row["eval_seed_block"] == 102
    store.close()

    store2 = ValidatorStateStore(db)
    ledger2, sub2 = _closed_ledger(tmp_path / "b", store2)
    again = _resolve_eval_seed(_args(eval_seed_block=115), ledger2, store2)
    assert again["eval_seed"] == first["eval_seed"] and again["eval_seed_source"] == "persisted"
    assert sub2.hash_calls == []  # restart does not re-derive
    store2.close()


def test_run_epoch_cli_defaults_and_no_predictable_seed() -> None:
    import teutonic_m1.cli as cli

    src = Path(cli.__file__).read_text(encoding="utf-8")
    assert "9000 + args.epoch" not in src
    parser = cli._build_validator_parser()
    a = parser.parse_args(["run-epoch", "--epoch", "0", "--base-checkpoint", "x", "--eval-server-url", "u"])
    assert (a.eval_seqs, a.eval_seq_len) == (1024, 1024)
    assert a.eval_seed is None and a.eval_seed_block is None
    assert "eval_tokens=args.eval_seqs * args.eval_seq_len" in src
