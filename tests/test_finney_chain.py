"""Unit and live read-only integration tests for finney SN3 chain I/O."""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path
from typing import Any

import pytest

from teutonic_m1.chain.finney import (
    BURN_UID,
    FINNEY_WS_URL,
    FinneyChainLedger,
    decode_commitment_fields,
    encode_commitment_payload,
    scores_to_u16_weights,
)
from teutonic_m1.protocol.crypto import commitment_hash, encrypt_lora, generate_keypair


def test_commitment_payload_roundtrip_single_and_multi_field() -> None:
    sha = "a1b2c3d4e5f60718" * 4
    url = "https://pub-example.r2.dev/loras/u7_e3.enc"
    info = encode_commitment_payload(3, sha, url)
    assert len(info["fields"][0]) == 1
    decoded = decode_commitment_fields(info["fields"])
    assert decoded is not None
    assert decoded.epoch == 3
    assert decoded.sha256_prefix == sha[:16]
    assert decoded.url == url

    # Long URL spans 2 Raw fields cleanly
    long_url = "https://pub-example.r2.dev/" + ("a" * 130) + "/u7.enc"
    info2 = encode_commitment_payload(12, sha, long_url)
    assert len(info2["fields"][0]) == 2
    decoded2 = decode_commitment_fields(info2["fields"])
    assert decoded2 is not None
    assert decoded2.epoch == 12
    assert decoded2.url == long_url

    # Unrelated commitment is ignored
    assert decode_commitment_fields([{"Raw12": list(b"r2ready:v1:x")}]) is None


def test_scores_to_u16_weights_surplus_burn_and_normalization() -> None:
    # Empty / zero scores -> 100% burn to UID 0
    assert scores_to_u16_weights({}) == ([BURN_UID], [65535])
    assert scores_to_u16_weights({5: 0.0, 9: -0.01}) == ([BURN_UID], [65535])

    # Partial gain (0.01 + 0.02 = 0.03 out of gain_scale 0.05 -> 60% miners, 40% burn UID 0)
    dests, weights = scores_to_u16_weights({5: 0.01, 9: 0.02}, gain_scale=0.05, burn_uid=0)
    assert dests == [0, 5, 9]
    assert sum(weights) == 65535
    assert abs(weights[0] / 65535 - 0.40) < 1e-4
    assert abs(weights[1] / 65535 - 0.20) < 1e-4
    assert abs(weights[2] / 65535 - 0.40) < 1e-4

    # Saturated gain (>= gain_scale) -> 0 burn, normalized proportionally
    dests2, weights2 = scores_to_u16_weights({5: 0.04, 9: 0.06}, gain_scale=0.05, burn_uid=0)
    assert dests2 == [5, 9]
    assert sum(weights2) == 65535
    assert abs(weights2[0] / 65535 - 0.40) < 1e-4
    assert abs(weights2[1] / 65535 - 0.60) < 1e-4


class _Val:
    def __init__(self, value: Any) -> None:
        self.value = value


class _FakeSubstrate:
    def __init__(self, block: int, hotkeys: dict[int, str], channel_commits: dict[tuple[int, str, int], Any]) -> None:
        self.block = block
        self.hotkeys = hotkeys
        self.channel_commits = channel_commits

    def get_block_number(self, _hash: Any) -> int:
        return self.block

    def query(self, module: str, storage: str, params: list[Any]) -> _Val:
        if module == "SubtensorModule" and storage == "SubnetworkN":
            return _Val(len(self.hotkeys))
        if module == "SubtensorModule" and storage == "ValidatorPermit":
            return _Val([True] + [False] * max(0, len(self.hotkeys) - 1))
        if module == "Commitments" and storage == "ChannelCommitmentOf":
            return _Val(self.channel_commits.get(tuple(params)))
        if module == "Commitments" and storage == "CommitBurnConfig":
            return _Val(
                {
                    "enabled": True,
                    "burn": 200_000_000,
                    "min_burn": 200_000_000,
                    "max_burn": 5_000_000_000,
                    "half_life": 32,
                    "last_update_block": 100,
                }
            )
        return _Val(None)

    def query_map(self, module: str, storage: str, params: list[Any], page_size: int = 256) -> list[tuple[_Val, _Val]]:
        if module == "SubtensorModule" and storage == "Keys":
            return [(_Val(uid), _Val(hk)) for uid, hk in self.hotkeys.items()]
        return []


def test_finney_ledger_offline_quorum_download_and_decrypt(tmp_path: Path) -> None:
    pub, priv = generate_keypair()

    # Create 2 tiny fake adapters and encrypt them
    web_root = tmp_path / "www"
    web_root.mkdir()
    enc_hashes: dict[int, str] = {}
    for uid in (1, 2):
        adir = tmp_path / f"adapter_{uid}"
        adir.mkdir()
        (adir / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
        (adir / "adapter_model.safetensors").write_bytes(f"lora-bytes-uid-{uid}".encode())
        enc_path = web_root / f"uid_{uid}.enc"
        encrypt_lora(adir, pub, enc_path)
        enc_hashes[uid] = commitment_hash(enc_path)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        hotkeys = {0: "5Burn", 1: "5Miner1", 2: "5Miner2"}
        commits = {
            (3, "5Miner1", 1): {
                "block": 105,
                "info": encode_commitment_payload(0, enc_hashes[1], f"http://127.0.0.1:{port}/uid_1.enc"),
            },
            (3, "5Miner2", 1): {
                "block": 108,
                "info": encode_commitment_payload(0, enc_hashes[2], f"http://127.0.0.1:{port}/uid_2.enc"),
            },
        }
        fake_sub = _FakeSubstrate(block=110, hotkeys=hotkeys, channel_commits=commits)
        ledger = FinneyChainLedger(
            netuid=3,
            channel=1,
            k=2,
            max_wait_blocks=50,
            download_dir=tmp_path / "dl",
            public_dir=tmp_path / "pub",
            substrate=fake_sub,
        )
        ledger.open_epoch(0, start_block=100)
        polled = ledger.poll_commitments(0)
        assert len(polled) == 2
        assert ledger.is_closed(0)
        assert ledger.close_reason(0) == "quorum"
        assert ledger.close_block(0) == 108

        rejected: dict[int, str] = {}
        refs = ledger.close_and_publish(0, priv, rejected=rejected)
        assert rejected == {}, f"Unexpected rejections: {rejected}"
        assert [r.uid for r in refs] == [1, 2]
    finally:
        server.shutdown()
        server.server_close()


def test_live_finney_sn3_readonly_and_dry_run_calls() -> None:
    """Live read-only verification against finney spec 600 (netuid=3); submits NO extrinsics."""
    ledger = FinneyChainLedger(ws_url=FINNEY_WS_URL, netuid=3, mecid=0, channel=1)
    try:
        mg = ledger.fetch_metagraph()
        assert mg.block > 9_000_000
        assert mg.n > 0
        assert 0 in mg.hotkeys

        burn = ledger.fetch_commit_burn_config(1)
        assert burn.enabled is True
        assert burn.half_life == 32
        assert burn.min_burn_rao >= 0

        # Dry-run Commitments.set_commitment_to
        c_res = ledger.commit_lora(
            keypair=None,
            hotkey_ss58=mg.hotkeys[0],
            epoch=0,
            commitment_hex="a" * 64,
            url="https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev/test.enc",
            dry_run=True,
        )
        assert c_res["dry_run"] is True
        assert c_res["encoded_call_hex"].startswith("0x")
        assert len(c_res["encoded_call_hex"]) > 20

        # Dry-run SubtensorModule.set_weights with surplus burn to UID 0
        w_res = ledger.set_epoch_weights(
            keypair=None,
            lcb_scores={1: 0.015, 2: 0.010},
            gain_scale=0.05,
            burn_uid=BURN_UID,
            use_mechanism_weights=False,
            dry_run=True,
        )
        assert w_res["dry_run"] is True
        assert w_res["dests"] == [0, 1, 2]
        assert sum(w_res["weights"]) == 65535
        assert w_res["encoded_call_hex"].startswith("0x")

        # Dry-run SubtensorModule.set_mechanism_weights
        wm_res = ledger.set_epoch_weights(
            keypair=None,
            lcb_scores={1: 0.02},
            gain_scale=0.05,
            burn_uid=BURN_UID,
            use_mechanism_weights=True,
            dry_run=True,
        )
        assert wm_res["dry_run"] is True
        assert wm_res["call"] == "set_mechanism_weights"
        assert wm_res["encoded_call_hex"].startswith("0x")
    finally:
        ledger.close()
