"""Finalized ready lookup and coldkey-signed channel writes for the miner."""

import argparse
import re

from async_substrate_interface.errors import StorageFunctionNotFound

from teutonic.access.channel_ready import channel_writes, paid_ready_signals
from teutonic.access.contracts import ReadySignal
from teutonic.competitions import (
    ACTIVATION_CHANNEL,
    READY_CHANNELS,
    SUBMISSION_COMPETITIONS,
    normalize_competition,
)


def burn_rao(text):
    if not re.fullmatch(r"[0-9]{1,11}(?:\.[0-9]{1,9})?", text):
        raise argparse.ArgumentTypeError(
            "use a positive TAO amount with at most nine decimal places"
        )
    whole, _, fraction = text.partition(".")
    amount = int(whole) * 10**9 + int(fraction.ljust(9, "0"))
    if not 0 < amount < 2**64:
        raise argparse.ArgumentTypeError("max burn is outside the positive u64 rao range")
    return amount


def add_ready_args(parser):
    parser.add_argument(
        "--competition",
        "--channel",
        type=normalize_competition,
        choices=SUBMISSION_COMPETITIONS,
        default="main4",
    )
    parser.add_argument(
        "--max-burn-tao", metavar="TAO", help="maximum commitment burn for a paid channel"
    )


def ready_cap(competition, text):
    if competition in READY_CHANNELS and text is None:
        raise RuntimeError("supply --max-burn-tao for a paid ready channel")
    if competition not in READY_CHANNELS and text is not None:
        raise RuntimeError("--max-burn-tao applies only to paid ready channels")
    try:
        return burn_rao(text) if text is not None else None
    except argparse.ArgumentTypeError as exc:
        raise RuntimeError(str(exc)) from exc


def block_signals(substrate, block_hash, netuid):
    return paid_ready_signals(
        substrate.get_block(block_hash=block_hash),
        substrate.get_events(block_hash),
        netuid=netuid,
        block_number=substrate.get_block_number(block_hash),
    )


def finalized_commitment(subtensor, state, *, include_legacy_ready=True):
    substrate = subtensor.substrate
    height = state.observed_finalized_block
    legacy = str(subtensor.get_commitment(state.netuid, state.uid, block=height) or "")
    if include_legacy_ready and legacy.startswith("r2ready:v1"):
        old = ReadySignal.parse(
            legacy,
            signalling_hotkey=state.hotkey,
            block_number=height,
            extrinsic_index=0,
            event_index=0,
        )
        if old.registration_id == state.registration_id and not old.competition.startswith("mini"):
            return legacy
    head = substrate.get_block_hash(height)
    for channel in sorted(set(READY_CHANNELS.values())):
        try:
            stored = substrate.query(
                "Commitments",
                "ChannelCommitmentOf",
                [state.netuid, state.hotkey, channel],
                block_hash=head,
            )
        except StorageFunctionNotFound:
            return legacy if legacy.startswith("r2activate:") else ""
        row = getattr(stored, "value", stored)
        if not row or row["block"] < state.registration_block:
            continue
        block_hash = substrate.get_block_hash(row["block"])
        for signal in block_signals(substrate, block_hash, state.netuid):
            if (
                signal.signalling_hotkey == state.hotkey
                and signal.registration_id == state.registration_id
                and READY_CHANNELS[signal.competition] == channel
            ):
                return signal.raw_payload
    stored = substrate.query(
        "Commitments",
        "ChannelCommitmentOf",
        [state.netuid, state.hotkey, ACTIVATION_CHANNEL],
        block_hash=head,
    )
    row = getattr(stored, "value", stored)
    if row and row["block"] >= state.registration_block:
        at = substrate.get_block_hash(row["block"])
        for ch, payload, hotkey, _, _ in channel_writes(
            substrate.get_block(block_hash=at), substrate.get_events(at), netuid=state.netuid
        ):
            if (
                ch == ACTIVATION_CHANNEL
                and hotkey == state.hotkey
                and payload.startswith("r2activate:v1:")
            ):
                return payload
    return legacy if legacy.startswith("r2activate:") else ""


def post_channel_commitment(subtensor, wallet, state, payload, channel, cap):
    substrate = subtensor.substrate
    if channel != ACTIVATION_CHANNEL:
        price = substrate.runtime_call(
            "SubnetRegistrationRuntimeApi",
            "get_commit_burn",
            [state.netuid, 0, channel],
            block_hash=substrate.get_chain_finalised_head(),
        )
        price = getattr(price, "value", price)
        if not price or not 0 < price["burn"] <= cap:
            raise RuntimeError("channel has no positive finalized burn quote within --max-burn-tao")
    raw = payload.encode()
    call = substrate.compose_call(
        call_module="Commitments",
        call_function="set_commitment_to",
        call_params={
            "netuid": state.netuid,
            "mecid": 0,
            "channel": channel,
            "hotkey": state.hotkey,
            "max_burn": cap,
            "info": {"fields": [[{f"Raw{len(raw)}": raw}]]},
        },
    )
    tx = substrate.create_signed_extrinsic(call=call, keypair=wallet.coldkey)
    receipt = substrate.submit_extrinsic(tx, wait_for_inclusion=True, wait_for_finalization=True)
    if not receipt.is_success:
        raise RuntimeError(f"channel ready failed: {receipt.error_message}")
    writes = channel_writes(
        substrate.get_block(block_hash=receipt.block_hash),
        substrate.get_events(receipt.block_hash),
        netuid=state.netuid,
    )
    if not any(
        (ch, data, hotkey, idx) == (channel, payload, state.hotkey, receipt.extrinsic_idx)
        for ch, data, hotkey, idx, _ in writes
    ):
        raise RuntimeError("finalized write has no matching channel commitment receipt")
