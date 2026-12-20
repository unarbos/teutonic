"""Tests for FinneyChainLedger, commitment payload codec, u16 weight conversion, and live read-only checks."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

from teutonic_m1.chain.finney import (
    BURN_UID,
    FINNEY_WS_URL,
    FinneyChainLedger,
    decode_commitment_fields,
    encode_commitment_payload,
    scores_to_u16_weights,
)
from teutonic_m1.crypto.presigned import generate_ed25519_hotkey
from teutonic_m1.storage.r2 import R2Config, R2SubmissionsStore, submission_object_key


class _FakeVal:
    def __init__(self, v: Any) -> None:
        self.value = v


class _FakeSubstrate:
    def __init__(
        self,
        *,
        block: int,
        hotkeys: dict[int, str],
        channel_commits: dict[tuple[int, str, int], dict[str, Any]],
    ) -> None:
        self._block = block
        self._hotkeys = hotkeys
        self._commits = channel_commits

    def get_block_number(self, _: Any) -> int:
        return self._block

    def query(self, module: str, storage: str, params: list[Any]) -> _FakeVal:
        if (module, storage) == ("SubtensorModule", "SubnetworkN"):
            return _FakeVal(len(self._hotkeys))
        if (module, storage) == ("SubtensorModule", "ValidatorPermit"):
            return _FakeVal([False] * len(self._hotkeys))
        if (module, storage) == ("Commitments", "ChannelCommitmentOf"):
            key = (int(params[0]), str(params[1]), int(params[2]))
            return _FakeVal(self._commits.get(key))
        return _FakeVal(None)

    def query_map(self, module: str, storage: str, params: list[Any], page_size: int = 256) -> list[Any]:
        if (module, storage) == ("SubtensorModule", "Keys"):
            return [(_FakeVal(uid), _FakeVal(hk)) for uid, hk in self._hotkeys.items()]
        return []


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": '"fake"'}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        data = self.objects[(Bucket, Key)]
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}


def test_commitment_payload_roundtrip_single_and_multi_field() -> None:
    sha = "a1b2c3d4e5f60718" * 4
    key = "submissions/epoch_0003/uid_0007_5GshuhsdF6qkrUqLuaPu6gRvPhwD2ktzjreqapevcr59vW9b.safetensors"
    info = encode_commitment_payload(3, sha, key)
    assert len(info["fields"][0]) <= 3
    decoded = decode_commitment_fields(info["fields"])
    assert decoded is not None
    assert decoded.epoch == 3
    assert decoded.sha256_prefix == sha
    assert decoded.object_key == key

    # Short prefix still supported
    info_short = encode_commitment_payload(3, sha, "submissions/epoch_0003/u7.safetensors", sha_prefix_len=16)
    assert len(info_short["fields"][0]) == 1
    dec_short = decode_commitment_fields(info_short["fields"])
    assert dec_short is not None and dec_short.sha256_prefix == sha[:16]

    # Long payload spanning multiple Raw fields
    long_url = "submissions/epoch_0009/" + ("a" * 160) + ".safetensors"
    info2 = encode_commitment_payload(9, sha, long_url)
    assert len(info2["fields"][0]) >= 2
    decoded2 = decode_commitment_fields(info2["fields"])
    assert decoded2 is not None
    assert decoded2.epoch == 9
    assert decoded2.object_key == long_url


def test_scores_to_u16_weights_surplus_burn_and_normalization() -> None:
    # No positive miners -> 100% burn to UID 0
    dests, weights = scores_to_u16_weights({1: 0.0, 2: -0.5}, burn_uid=BURN_UID, gain_scale=0.05)
    assert dests == [0]
    assert weights == [65535]

    # Partial gain -> surplus burned to UID 0
    dests, weights = scores_to_u16_weights({1: 0.01, 2: 0.02}, burn_uid=BURN_UID, gain_scale=0.05)
    assert dests == [0, 1, 2]
    assert sum(weights) == 65535
    assert weights[0] > 0  # 40% burned
    assert weights[2] > weights[1]

    # Total gain >= gain_scale -> normalized proportionally across positive miners (no burn)
    dests, weights = scores_to_u16_weights({1: 0.05, 2: 0.15}, burn_uid=BURN_UID, gain_scale=0.10)
    assert dests == [1, 2]
    assert sum(weights) == 65535
    assert abs(weights[1] / weights[0] - 3.0) < 0.01


def test_finney_ledger_offline_quorum_private_r2_ingest(tmp_path: Path) -> None:
    _, hk0 = generate_ed25519_hotkey()
    _, hk1 = generate_ed25519_hotkey()
    _, hk2 = generate_ed25519_hotkey()

    fake_s3 = _FakeS3()
    sub_store = R2SubmissionsStore(
        R2Config(bucket="teutonic-mech1-submissions", public_base_url=""),
        s3_client=fake_s3,
    )

    key1 = submission_object_key(0, 1, hk1)
    key2 = submission_object_key(0, 2, hk2)
    b1 = b"unencrypted-safetensors-uid-1"
    b2 = b"unencrypted-safetensors-uid-2"
    sha1 = hashlib.sha256(b1).hexdigest()
    sha2 = hashlib.sha256(b2).hexdigest()
    fake_s3.put_object("teutonic-mech1-submissions", key1, b1)
    fake_s3.put_object("teutonic-mech1-submissions", key2, b2)

    hotkeys = {0: hk0, 1: hk1, 2: hk2}
    commits = {
        (3, hk1, 1): {"block": 105, "info": encode_commitment_payload(0, sha1, key1)},
        (3, hk2, 1): {"block": 108, "info": encode_commitment_payload(0, sha2, key2)},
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
    refs = ledger.close_and_publish(0, submissions_store=sub_store, rejected=rejected)
    assert rejected == {}
    assert [r.uid for r in refs] == [1, 2]
    assert refs[0].sha256 == sha1
    assert refs[1].sha256 == sha2
    assert (Path(refs[0].path) / "adapter_model.safetensors").read_bytes() == b1
    assert (Path(refs[1].path) / "adapter_model.safetensors").read_bytes() == b2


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
            object_key=f"submissions/epoch_0000/uid_0000_{mg.hotkeys[0]}.safetensors",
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
