from hashlib import blake2b
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from miner.cli import build_parser
from miner.ready_channels import post_channel_commitment, ready_cap
from teutonic.access.chain import ready_signals_from_block
from teutonic.access.contracts import ready_signal_payload
from teutonic.access.crypto import encode_ss58_public_key

OWNER = encode_ss58_public_key(bytes(range(32)))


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


def proxy_events(block, burn, real="cold"):
    tx = block["extrinsics"][0]
    tx["address"] = "delegate"
    tx["call"] = {
        "call_module": "Proxy",
        "call_function": "proxy",
        "call_args": [
            {"name": "real", "value": real},
            {"name": "force_proxy_type", "value": None},
            {"name": "call", "value": tx["call"]},
        ],
    }
    return [
        burn,
        {
            "extrinsic_idx": 0,
            "event": {
                "module_id": "Proxy",
                "event_id": "ProxyExecuted",
                "attributes": {"result": {"Ok": ()}},
            },
        },
    ]


@pytest.mark.parametrize("channel", range(5))
def test_proxy_ready_preserves_burn_position(channel):
    block, burn = paid_write(channel)
    events = proxy_events(block, burn)
    block["extrinsics"].insert(0, {})
    for event in events:
        event["extrinsic_idx"] = 1
    events.insert(0, {})
    (signal,) = ready_signals_from_block(block, iter(events), netuid=3, block_number=50)
    assert signal.competition == (f"mini{channel}" if channel else "main4")
    assert (signal.signalling_hotkey, signal.extrinsic_index, signal.event_index) == ("hot", 1, 1)


def test_proxy_requires_one_success_for_the_same_extrinsic_after_the_burn():
    block, burn = paid_write()
    _, success = proxy_events(block, burn)
    failed = {"extrinsic_idx": 0, "module_id": "System", "event_id": "ExtrinsicFailed"}
    for events in (
        [burn],
        [success],
        [success, burn],
        [burn, success, success],
        [burn, burn, success],
        [burn, success, failed],
        [burn, dict(success, extrinsic_idx=1)],
    ):
        assert not ready_signals_from_block(block, events, netuid=3, block_number=50)
    for result in ({"Err": "CallFiltered"}, {}, None, {"Ok": (), "Err": "failed"}):
        success["event"]["attributes"]["result"] = result
        assert not ready_signals_from_block(block, [burn, success], netuid=3, block_number=50)


def test_proxy_rejects_wrong_real_unsigned_malformed_nested_and_batch_calls():
    block, burn = paid_write()
    events = proxy_events(block, burn)
    tx = block["extrinsics"][0]
    outer = tx["call"]
    inner = outer["call_args"][2]["value"]
    tx["address"] = None
    assert not ready_signals_from_block(block, events, netuid=3, block_number=50)
    tx["address"] = "delegate"
    outer["call_args"][0]["value"] = "someone-else"
    assert not ready_signals_from_block(block, events, netuid=3, block_number=50)
    outer["call_args"][0]["value"] = "cold"
    batch = {"call_module": "Utility", "call_function": "batch", "call_args": []}
    for call in (None, {}, batch, dict(outer, call_args=list(outer["call_args"]))):
        outer["call_args"][2] = {"name": "call", "value": call}
        assert not ready_signals_from_block(block, events, netuid=3, block_number=50)
    outer["call_args"][2]["value"] = inner
    outer["call_function"] = "proxy_announced"
    assert not ready_signals_from_block(block, events, netuid=3, block_number=50)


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
@pytest.mark.parametrize("proxy", [False, True])
def test_wrong_or_free_receipt_is_rejected(key, value, proxy):
    block, event = paid_write()
    events = proxy_events(block, event) if proxy else [event]
    event["event"]["attributes"][key] = value
    assert not ready_signals_from_block(block, events, netuid=3, block_number=50)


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


@pytest.mark.parametrize("proxy", [False, True])
def test_free_activation_channel_cannot_admit_ready(proxy):
    from teutonic.access.chain import activation_signals_from_block
    from teutonic.credentials import activation_signal_payload

    hot = encode_ss58_public_key(bytes(range(32)))
    block, event = paid_write(255, hotkey=hot, payload=activation_signal_payload(bytes(64)))
    events = proxy_events(block, event) if proxy else [event]
    event["event"]["attributes"].update(tao=0, seq=0)
    (signal,) = activation_signals_from_block(
        block, events, netuid=3, chain_generation="test", block_number=50
    )
    assert signal.signalling_hotkey == hot
    assert not ready_signals_from_block(block, events, netuid=3, block_number=50)


@pytest.mark.parametrize("name", ["mix08", "mix10"])
def test_retired_submissions_are_rejected(name):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ready", "--channel", name])
    block, event = paid_write(0, payload=ready_signal_payload("a" * 64, "b" * 64, name))
    assert not ready_signals_from_block(block, [event], netuid=3, block_number=50)


@pytest.mark.parametrize("price", [None, {"burn": 0}, {"burn": 11}])
def test_unpayable_quote_stops_before_signing(price):
    substrate = Mock()
    substrate.runtime_call.return_value = price
    with pytest.raises(RuntimeError, match="burn quote"):
        post_channel_commitment(
            SimpleNamespace(substrate=substrate), None, SimpleNamespace(netuid=3), "unused", 0, 10
        )
    substrate.create_signed_extrinsic.assert_not_called()


@pytest.mark.parametrize("channel", [0, 1, 2, 3, 4, 255])
def test_direct_channel_write_without_proxy_flag(channel):
    from teutonic.credentials import activation_signal_payload

    sub = Mock()
    s = sub.substrate
    s.runtime_call.return_value = {"burn": 4}
    s.submit_extrinsic.return_value = SimpleNamespace(
        is_success=True, block_hash="block", extrinsic_idx=0
    )
    if channel == 255:
        args = build_parser().parse_args(["register"])
        payload = activation_signal_payload(bytes(64))
        cap = 0
    else:
        name = f"mini{channel}" if channel else "main4"
        args = build_parser().parse_args(
            ["ready", "--channel", name, "--max-burn-tao", "0.000000010"]
        )
        payload = ready_signal_payload("a" * 64, "b" * 64, name)
        cap = ready_cap(args.competition, args.max_burn_tao)
    assert args.proxy_for is None
    block, burn = paid_write(channel, payload=payload)
    if channel == 255:
        burn["event"]["attributes"].update(tao=0, seq=0)
    s.get_block.return_value = block
    s.get_events.return_value = [burn]
    state = SimpleNamespace(netuid=3, hotkey="hot")
    wallet = SimpleNamespace(coldkey="cold")
    post_channel_commitment(sub, wallet, state, payload, channel, cap, proxy_for=args.proxy_for)
    s.query.assert_not_called()
    if channel == 255:
        s.get_chain_finalised_head.assert_not_called()
        s.runtime_call.assert_not_called()
    else:
        s.runtime_call.assert_called_once_with(
            "SubnetRegistrationRuntimeApi",
            "get_commit_burn",
            [3, 0, channel],
            block_hash=s.get_chain_finalised_head.return_value,
        )
    s.compose_call.assert_called_once()
    call = s.compose_call.call_args.kwargs
    assert (call["call_module"], call["call_function"]) == ("Commitments", "set_commitment_to")
    assert call["call_params"]["channel"] == channel
    assert call["call_params"]["max_burn"] == cap
    s.create_signed_extrinsic.assert_called_once_with(
        call=s.compose_call.return_value, keypair="cold"
    )
    s.submit_extrinsic.assert_called_once_with(
        s.create_signed_extrinsic.return_value, wait_for_inclusion=True, wait_for_finalization=True
    )


def test_proxy_owner_checked_before_signing():
    sub = Mock()
    sub.substrate.query.return_value = "wrong-owner"
    state = SimpleNamespace(netuid=3, hotkey="hot")
    with pytest.raises(RuntimeError, match="finalized hotkey owner"):
        post_channel_commitment(sub, None, state, "unused", 1, 10, proxy_for=OWNER)
    sub.substrate.create_signed_extrinsic.assert_not_called()


@pytest.mark.parametrize("channel", [1, 255])
def test_miner_proxy_submission_verifies_inner_result_and_never_retries_direct(channel):
    sub = Mock()
    s = sub.substrate
    s.query.return_value = OWNER
    s.runtime_call.return_value = {"burn": 4}
    s.compose_call.side_effect = ["inner", "outer", "inner", "outer"]
    s.submit_extrinsic.return_value = SimpleNamespace(
        is_success=True, block_hash="block", extrinsic_idx=0
    )
    payload = (
        "r2activate:v1:test"
        if channel == 255
        else ready_signal_payload("a" * 64, "b" * 64, "mini1")
    )
    cap = 0 if channel == 255 else 10
    block, burn = paid_write(channel, payload=payload)
    burn["event"]["attributes"]["coldkey"] = OWNER
    if channel == 255:
        burn["event"]["attributes"].update(tao=0, seq=0)
    s.get_block.return_value = block
    s.get_events.return_value = proxy_events(block, burn, OWNER)
    state = SimpleNamespace(netuid=3, hotkey="hot")
    wallet = SimpleNamespace(coldkey="delegate")
    post_channel_commitment(sub, wallet, state, payload, channel, cap, proxy_for=OWNER)
    s.query.assert_called_once_with(
        "SubtensorModule", "Owner", ["hot"], block_hash=s.get_chain_finalised_head.return_value
    )
    inner, outer = s.compose_call.call_args_list
    assert inner.kwargs["call_function"] == "set_commitment_to"
    assert inner.kwargs["call_params"]["max_burn"] == cap
    assert outer.kwargs == {
        "call_module": "Proxy",
        "call_function": "proxy",
        "call_params": {"real": OWNER, "force_proxy_type": None, "call": "inner"},
    }
    s.create_signed_extrinsic.assert_called_once_with(call="outer", keypair="delegate")
    s.get_events.return_value[-1]["event"]["attributes"]["result"] = {"Err": "CallFiltered"}
    with pytest.raises(RuntimeError, match="ProxyExecuted"):
        post_channel_commitment(sub, wallet, state, payload, channel, cap, proxy_for=OWNER)
    assert s.submit_extrinsic.call_count == 2


@pytest.mark.parametrize("proxy", [False, True])
def test_retry_reads_paid_ready_at_finalized_block(proxy):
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
    s.get_events.return_value = proxy_events(block, event) if proxy else [event]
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
