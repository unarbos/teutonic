"""Tests for Pure LOO + paired document-level LCB + surplus burn and CLI entrypoints."""

from __future__ import annotations

import json
from pathlib import Path

from teutonic_m1.cli import miner_main, validator_main
from teutonic_m1.protocol.loo_lcb import paired_doc_lcb, score_epoch_loo_lcb


def test_loo_lcb_rewards_honest_and_zeros_clones_and_poison() -> None:
    # 16 held-out documents with varying difficulty
    coalition = [2.5 + 0.1 * (i % 4) for i in range(16)]
    # Honest miner 1: consistently lowers loss by ~0.020 on every document
    loo_honest = [c + 0.020 + (0.001 if i % 2 == 0 else -0.001) for i, c in enumerate(coalition)]
    # Exact clone Sybil 2: removing it leaves identical coalition loss (delta == 0)
    loo_clone = list(coalition)
    # Noisy miner 3: tiny mean +0.001 with huge variance (fails LCB gate)
    loo_noisy = [c + (0.05 if i % 2 == 0 else -0.048) for i, c in enumerate(coalition)]
    # Poison miner 4: removing it improves loss (negative delta)
    loo_poison = [c - 0.030 for c in coalition]

    res = score_epoch_loo_lcb(
        coalition_uids=[1, 2, 3, 4],
        coalition_doc_losses=coalition,
        loo_doc_losses_by_uid={
            1: loo_honest,
            2: loo_clone,
            3: loo_noisy,
            4: loo_poison,
        },
        z=2.0,
        gain_scale=0.05,
    )
    assert res.results[1].lcb > 0.018
    assert res.results[1].reward_weight > 0.35
    assert res.results[2].lcb == 0.0
    assert res.results[2].reward_weight == 0.0
    assert res.results[3].lcb == 0.0
    assert res.results[3].reward_weight == 0.0
    assert res.results[4].lcb == 0.0
    assert res.results[4].reward_weight == 0.0
    # Surplus emission burned to UID 0
    assert abs(res.burn_weight + sum(res.reward_weights.values()) - 1.0) < 1e-9
    assert res.burn_weight > 0.5


def test_paired_doc_lcb_edge_cases() -> None:
    assert paired_doc_lcb([], []) == (0.0, 0.0, 0.0, 0.0)
    mean_d, se, t_stat, lcb = paired_doc_lcb([2.0], [2.1], z=2.0)
    assert abs(mean_d - 0.1) < 1e-9
    assert se == 0.0
    assert abs(lcb - 0.1) < 1e-9


def test_cli_validator_keygen_and_dry_run(tmp_path: Path, capsys: Any) -> None:
    priv_out = tmp_path / "val.key"
    rc = validator_main(["keygen", "--private-key-out", str(priv_out)])
    assert rc == 0
    assert priv_out.is_file()
    out = json.loads(capsys.readouterr().out)
    assert len(out["validator_x25519_pubkey"]) == 64

    scores_file = tmp_path / "scores.json"
    scores_file.write_text(json.dumps({"1": 0.01, "2": 0.02}), encoding="utf-8")
    rc2 = validator_main(
        ["set-weights", "--scores-json", str(scores_file), "--gain-scale", "0.05", "--dry-run"]
    )
    assert rc2 == 0
    w_out = json.loads(capsys.readouterr().out)
    assert w_out["dry_run"] is True
    assert w_out["dests"] == [0, 1, 2]
    assert sum(w_out["weights"]) == 65535


def test_cli_miner_commit_dry_run(tmp_path: Path, capsys: Any) -> None:
    enc = tmp_path / "u1.enc"
    enc.write_bytes(b"encrypted-lora-ciphertext")
    rc = miner_main(
        [
            "commit",
            "--epoch", "0",
            "--ciphertext", str(enc),
            "--url", "https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev/u1.enc",
            "--hotkey", "5GshuhsdF6qkrUqLuaPu6gRvPhwD2ktzjreqapevcr59vW9b",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["call"] == "set_commitment_to"
    assert out["encoded_call_hex"].startswith("0x")
