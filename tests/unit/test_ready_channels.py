from hashlib import blake2b

import pytest

from miner.cli import build_parser
from miner.ready_channels import ready_cap
from teutonic.access.chain import ready_signals_from_block
from teutonic.access.contracts import ready_signal_payload


def paid_write(channel=1, netuid=3, hotkey="hot", payload=None):
    name = f"mini{channel}" if channel else "main4"
    raw = (payload or ready_signal_payload("a" * 64, "b" * 64, name)).encode()
    args = {
        "netuid": netuid,
        "mecid": 0,
        "channel": channel,
        "hotkey": hotkey,
        "max_burn": 10,
        "info": {"fields": [{f"Raw{len(raw)}": "0x" + raw.hex()}]},
    }
    call = {
        "call_module": "Commitments",
        "call_function": "set_commitment_to",
        "call_args": [{"name": k, "value": v} for k, v in args.items()],
    }
    block = {"extrinsics": [{"address": "cold", "call": call}]}
    receipt = {
        "netuid": netuid,
        "mecid": 0,
        "channel": channel,
        "hotkey": hotkey,
        "coldkey": "cold",
        "tao": 4,
        "seq": 2,
        "content_hash": "0x" + blake2b(bytes([4, len(raw) + 1]) + raw, digest_size=32).hexdigest(),
    }
    event = {
        "extrinsic_idx": 0,
        "event": {
            "module_id": "Commitments",
            "event_id": "CommitmentBurned",
            "attributes": receipt,
        },
    }
    return block, event


@pytest.mark.parametrize("channel", range(5))
def test_paid_channel_cli_and_finalized_reader(channel):
    name = f"MINI{channel}" if channel else "MAIN4"
    args = build_parser().parse_args(["ready", "--channel", name, "--max-burn-tao", "0.000000010"])
    assert ready_cap(args.competition, args.max_burn_tao) == 10
    block, event = paid_write(channel)
    (signal,) = ready_signals_from_block(block, [event], netuid=3, block_number=50)
    assert (signal.competition, signal.signalling_hotkey, signal.block_number) == (
        name.lower(),
        "hot",
        50,
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("tao", 0),
        ("tao", 11),
        ("seq", 0),
        ("hotkey", "other"),
        ("coldkey", "hot"),
        ("channel", 2),
        ("netuid", 4),
        ("mecid", 1),
        ("content_hash", "00" * 32),
    ],
)
def test_wrong_or_free_receipt_is_rejected(key, value):
    block, event = paid_write()
    event["event"]["attributes"][key] = value
    assert not ready_signals_from_block(block, [event], netuid=3, block_number=50)


def test_matching_payload_on_wrong_channel_and_legacy_bypass_are_rejected():
    block, event = paid_write()
    call = block["extrinsics"][0]["call"]
    next(a for a in call["call_args"] if a["name"] == "channel")["value"] = 2
    event["event"]["attributes"]["channel"] = 2
    assert not ready_signals_from_block(block, [event], netuid=3, block_number=50)
    call["call_function"] = "set_commitment"
    block["extrinsics"][0]["address"] = "hot"
    event["event"].update(event_id="Commitment", attributes={"netuid": 3, "who": "hot"})
    assert not ready_signals_from_block(block, [event], netuid=3, block_number=50)


def test_free_activation_channel_cannot_admit_ready():
    from teutonic.access.chain import activation_signals_from_block
    from teutonic.access.crypto import encode_ss58_public_key
    from teutonic.credentials import activation_signal_payload

    hot = encode_ss58_public_key(bytes(range(32)))
    block, event = paid_write(255, hotkey=hot, payload=activation_signal_payload(bytes(64)))
    event["event"]["attributes"].update(tao=0, seq=0)
    (signal,) = activation_signals_from_block(
        block, [event], netuid=3, chain_generation="test", block_number=50
    )
    assert signal.signalling_hotkey == hot
    assert not ready_signals_from_block(block, [event], netuid=3, block_number=50)


@pytest.mark.parametrize("name", ["mix08", "mix10"])
def test_retired_submissions_are_rejected(name):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ready", "--channel", name])
    block, event = paid_write(0, payload=ready_signal_payload("a" * 64, "b" * 64, name))
    assert not ready_signals_from_block(block, [event], netuid=3, block_number=50)


@pytest.mark.parametrize("price", [None, {"burn": 0}, {"burn": 11}])
def test_unpayable_quote_stops_before_signing(price):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from miner.ready_channels import post_channel_commitment

    substrate = Mock()
    substrate.runtime_call.return_value = price
    with pytest.raises(RuntimeError, match="burn quote"):
        post_channel_commitment(
            SimpleNamespace(substrate=substrate), None, SimpleNamespace(netuid=3), "unused", 0, 10
        )
    substrate.create_signed_extrinsic.assert_not_called()


def test_retry_reads_paid_ready_at_finalized_block():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from miner.ready_channels import finalized_commitment

    sub = Mock()
    sub.get_commitment.return_value = ""
    s = sub.substrate
    s.get_block_hash.side_effect = lambda n: str(n)
    s.get_block_number.side_effect = int
    s.query.side_effect = lambda module, table, params, block_hash: (
        {"block": 22} if params[-1] == 1 else None
    )
    block, event = paid_write(1)
    s.get_block.return_value = block
    s.get_events.return_value = [event]
    state = SimpleNamespace(
        netuid=3,
        uid=2,
        hotkey="hot",
        observed_finalized_block=25,
        registration_block=10,
        registration_id="a" * 64,
    )
    assert finalized_commitment(sub, state) == ready_signal_payload("a" * 64, "b" * 64, "mini1")
    sub.get_commitment.assert_called_once_with(3, 2, block=25)
    s.get_events.assert_called_once_with("22")
