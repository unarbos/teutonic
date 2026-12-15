"""Verify direct and single-proxy channel writes against finalized runtime events."""

from collections.abc import Mapping
from hashlib import blake2b

from teutonic.competitions import ACTIVATION_CHANNEL, READY_CHANNELS

from .contracts import ReadySignal


def _channel_receipts(events):
    # ProxyExecuted follows the inner burn. Keep the burn's original event position.
    burns = {}
    proxy_success = {}
    rejected = set()
    for position, wrapped in enumerate(events):
        record = getattr(wrapped, "value", wrapped)
        if not isinstance(record, Mapping):
            continue
        event = record.get("event", record)
        idx = record.get("extrinsic_idx")
        if type(idx) is not int or not isinstance(event, Mapping):
            continue
        kind = event.get("module_id"), event.get("event_id")
        attrs = event.get("attributes")
        if kind == ("Commitments", "CommitmentBurned"):
            if idx in burns:
                rejected.add(idx)
            burns[idx] = (position, attrs)
        elif kind == ("Proxy", "ProxyExecuted"):
            result = attrs.get("result") if isinstance(attrs, Mapping) else None
            if idx in proxy_success or result not in ({"Ok": ()}, {"Ok": None}, {"Ok": []}):
                rejected.add(idx)
            proxy_success[idx] = position
        elif kind == ("System", "ExtrinsicFailed"):
            rejected.add(idx)
    for idx, (position, receipt) in burns.items():
        if idx not in rejected:
            yield idx, position, receipt, proxy_success.get(idx, -1) > position


def channel_writes(block, events, *, netuid):
    extrinsics = block.get("extrinsics", ())
    for idx, position, receipt, proxy_ok in _channel_receipts(events):
        if not 0 <= idx < len(extrinsics):
            continue
        tx = getattr(extrinsics[idx], "value", extrinsics[idx])
        if not isinstance(receipt, Mapping) or not isinstance(tx, Mapping):
            continue
        try:
            coldkey = tx["address"]
            if not isinstance(coldkey, str) or not coldkey:
                continue
            call = tx["call"]
            if (call.get("call_module"), call.get("call_function")) == ("Proxy", "proxy"):
                if not proxy_ok:
                    continue
                proxy = {a["name"]: a["value"] for a in call["call_args"]}
                coldkey, call = proxy["real"], proxy["call"]
                if not isinstance(coldkey, str) or not coldkey:
                    continue
            if (call.get("call_module"), call.get("call_function")) != (
                "Commitments",
                "set_commitment_to",
            ):
                continue
            args = {a["name"]: a["value"] for a in call["call_args"]}
            channel = args["channel"]
            hotkey = args["hotkey"]
            if (
                args["netuid"] != netuid
                or receipt["netuid"] != netuid
                or args["mecid"] != 0
                or receipt["mecid"] != 0
                or receipt["channel"] != channel
                or receipt["hotkey"] != hotkey
                or receipt["coldkey"] != coldkey
                or not 0 <= receipt["tao"] <= args["max_burn"]
            ):
                continue
            if channel == ACTIVATION_CHANNEL:
                if receipt["tao"] != 0:
                    continue
            elif (
                channel not in READY_CHANNELS.values() or receipt["tao"] <= 0 or receipt["seq"] <= 0
            ):
                continue
            (field,) = args["info"]["fields"]
            ((tag, encoded),) = field.items()
            raw = (
                bytes.fromhex(encoded.removeprefix("0x"))
                if isinstance(encoded, str)
                else bytes(encoded)
            )
            if tag != f"Raw{len(raw)}" or len(raw) > 128:
                continue
            # SCALE compact vector length 1 followed by the length-tagged Raw variant.
            digest = blake2b(bytes((4, len(raw) + 1)) + raw, digest_size=32).digest()
            observed = receipt["content_hash"]
            if isinstance(observed, str):
                observed = bytes.fromhex(observed.removeprefix("0x"))
            if bytes(observed) != digest:
                continue
            yield channel, raw.decode(), hotkey, idx, position
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
            continue


def paid_ready_signals(block, events, *, netuid, block_number):
    for channel, payload, hotkey, idx, position in channel_writes(block, events, netuid=netuid):
        if channel == ACTIVATION_CHANNEL:
            continue
        try:
            signal = ReadySignal.parse(
                payload,
                signalling_hotkey=hotkey,
                block_number=block_number,
                extrinsic_index=idx,
                event_index=position,
            )
        except ValueError:
            continue
        if READY_CHANNELS.get(signal.competition) == channel:
            yield signal
