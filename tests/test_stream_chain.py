"""Tests for m1s:1: commitment codec and strict (block, extrinsic_index) ordering (Section 13.5)."""

from __future__ import annotations

from teutonic_m1.chain.finney import encode_commitment_payload
from teutonic_m1.stream.chain import (
    decode_stream_commitment_fields,
    encode_stream_commitment_payload,
    parse_block_stream_commitments,
)


def test_stream_commitment_codec_roundtrip_and_ignores_legacy() -> None:
    sha = "a3f9" * 16
    obj_key = "submissions/stream/20261226T1800Z_u0042_s01_9f2a1b3c.teu"
    encoded = encode_stream_commitment_payload(sha, obj_key)
    decoded = decode_stream_commitment_fields(encoded)
    assert decoded is not None
    assert decoded.version == 1
    assert decoded.sha256_hex == sha
    assert decoded.object_key == obj_key
    assert decoded.raw_text == f"m1s:1:{sha}:{obj_key}"

    # Legacy epoch m1:<epoch>: commitment MUST return None
    legacy_encoded = encode_commitment_payload(
        epoch=12,
        commitment_hex=sha,
        url="submissions/epoch_0012/uid_0042_hk.safetensors",
    )
    assert decode_stream_commitment_fields(legacy_encoded) is None


def test_same_block_strict_extrinsic_index_ordering() -> None:
    sha1 = "11" * 32
    sha2 = "22" * 32
    sha3 = "33" * 32
    legacy_sha = "44" * 32

    key1 = "submissions/stream/20261226T1800Z_u0007_s00_aaaa.teu"
    key2 = "submissions/stream/20261226T1800Z_u0003_s01_bbbb.teu"
    key3 = "submissions/stream/20261226T1800Z_u0009_s02_cccc.teu"

    block_data = {
        "extrinsics": [
            # idx 0: Timestamp.set
            {
                "call": {
                    "call_module": "Timestamp",
                    "call_function": "set",
                    "call_args": [{"name": "now", "value": 1_798_308_000_000}],
                }
            },
            # idx 1: Failed extrinsic (must be ignored)
            {
                "address": "hk7",
                "call": {
                    "call_module": "Commitments",
                    "call_function": "set_commitment_to",
                    "call_args": [
                        {"name": "netuid", "value": 3},
                        {"name": "channel", "value": 1},
                        {"name": "info", "value": encode_stream_commitment_payload(sha1, key1)},
                    ],
                },
            },
            # idx 2: Legacy m1: commitment (must be ignored)
            {
                "address": "hk7",
                "call": {
                    "call_module": "Commitments",
                    "call_function": "set_commitment_to",
                    "call_args": [
                        {"name": "netuid", "value": 3},
                        {"name": "channel", "value": 1},
                        {
                            "name": "info",
                            "value": encode_commitment_payload(5, legacy_sha, "submissions/epoch_0005/a.safetensors"),
                        },
                    ],
                },
            },
            # idx 3: Valid stream commitment from uid 7
            {
                "address": "hk7",
                "call": {
                    "call_module": "Commitments",
                    "call_function": "set_commitment_to",
                    "call_args": [
                        {"name": "netuid", "value": 3},
                        {"name": "channel", "value": 1},
                        {"name": "info", "value": encode_stream_commitment_payload(sha1, key1)},
                    ],
                },
            },
            # idx 4: Valid stream commitment from uid 3 (lower UID, higher extrinsic index!)
            {
                "address": "hk3",
                "call": {
                    "call_module": "Commitments",
                    "call_function": "set_commitment_to",
                    "call_args": [
                        {"name": "netuid", "value": 3},
                        {"name": "channel", "value": 1},
                        {"name": "info", "value": encode_stream_commitment_payload(sha2, key2)},
                    ],
                },
            },
            # idx 5: Unregistered hotkey (must be ignored)
            {
                "address": "hkUnknown",
                "call": {
                    "call_module": "Commitments",
                    "call_function": "set_commitment_to",
                    "call_args": [
                        {"name": "netuid", "value": 3},
                        {"name": "channel", "value": 1},
                        {"name": "info", "value": encode_stream_commitment_payload(sha3, key3)},
                    ],
                },
            },
        ]
    }
    events = [
        {"extrinsic_idx": 0, "module_id": "System", "event_id": "ExtrinsicSuccess"},
        {"extrinsic_idx": 1, "module_id": "System", "event_id": "ExtrinsicFailed"},
        {"extrinsic_idx": 2, "module_id": "System", "event_id": "ExtrinsicSuccess"},
        {"extrinsic_idx": 3, "module_id": "System", "event_id": "ExtrinsicSuccess"},
        {"extrinsic_idx": 4, "module_id": "System", "event_id": "ExtrinsicSuccess"},
        {"extrinsic_idx": 5, "module_id": "System", "event_id": "ExtrinsicSuccess"},
    ]

    commits = parse_block_stream_commitments(
        block_number=7123456,
        block_data=block_data,
        events=events,
        netuid=3,
        channel=1,
        hotkey_to_uid={"hk7": 7, "hk3": 3},
    )

    assert len(commits) == 2
    assert [(c.block_number, c.extrinsic_index, c.uid) for c in commits] == [
        (7123456, 3, 7),
        (7123456, 4, 3),
    ]
    assert commits[0].sha256_hex == sha1
    assert commits[1].sha256_hex == sha2


def test_presigned_stream_manifest_seal_unseal_roundtrip() -> None:
    from teutonic_m1.crypto.presigned import generate_ed25519_hotkey
    from teutonic_m1.stream.r2_stream import (
        build_stream_presigned_manifest,
        unseal_stream_slots,
    )

    sk1, hk1 = generate_ed25519_hotkey()
    _, hk2 = generate_ed25519_hotkey()

    class _FakeSubStore:
        def generate_presigned_put(self, object_key: str, *, expires_in: int, content_type: str) -> str:
            return f"https://r2.example.com/{object_key}?exp={expires_in}"

    manifest = build_stream_presigned_manifest(
        _FakeSubStore(),  # type: ignore[arg-type]
        {1: hk1, 2: hk2},
        slots_per_uid=6,
        ttl_seconds=7200,
        max_bytes=376_140_288,
    )
    assert manifest["mode"] == "async_stream"
    assert set(manifest["entries"].keys()) == {"1", "2"}

    unsealed = unseal_stream_slots(sk1, manifest["entries"]["1"]["ciphertext_b64"])
    assert unsealed["uid"] == 1
    assert unsealed["hotkey"] == hk1
    assert len(unsealed["slots"]) == 6
    assert unsealed["slots"][0]["max_bytes"] == 376_140_288


def test_cli_stream_subparsers_registered_without_breaking_legacy() -> None:
    from teutonic_m1.cli import _build_miner_parser, _build_validator_parser

    mp = _build_miner_parser()
    vp = _build_validator_parser()

    # New stream subcommands parse cleanly
    assert mp.parse_args(["stream-sync", "--scale", "tiny"]).cmd == "stream-sync"
    assert mp.parse_args(["stream-run", "--scale", "tiny"]).cmd == "stream-run"
    assert mp.parse_args(["stream-encode", "--scale", "tiny", "--out", "x.teu"]).cmd == "stream-encode"
    assert vp.parse_args(["stream-init-genesis", "--scale", "tiny"]).cmd == "stream-init-genesis"
    assert vp.parse_args(["stream-run", "--scale", "tiny"]).cmd == "stream-run"
    assert vp.parse_args(["stream-scorer", "--gpu-id", "0"]).cmd == "stream-scorer"

    # Legacy subcommands remain intact
    assert mp.parse_args(["status"]).cmd == "status"
    assert vp.parse_args(["status"]).cmd == "status"

