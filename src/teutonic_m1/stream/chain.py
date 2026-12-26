"""On-chain commitment codec and sequential (block, extrinsic_index) watcher for Async Streaming.

Implements Section 4 of docs/ASYNC_STREAM_SPEC.md, reusing teutonic_m1.chain.finney.
"""

from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass
from typing import Any, Optional

from teutonic_m1.chain.finney import (
    BURN_UID,
    DEFAULT_CHANNEL,
    DEFAULT_MECID,
    DEFAULT_NETUID,
    FINNEY_WS_URL,
    MAX_FIELD_BYTES,
    MAX_FIELDS,
    CommitBurnInfo,
    FinneyChainLedger,
    MetagraphSnapshot,
    _extract_field_bytes,
)
from teutonic_m1.stream.config import STREAM_COMMIT_PREFIX

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamCommitmentPayload:
    """Decoded `m1s:1:<sha256_hex_64>:<object_key>` on-chain commitment payload."""

    version: int
    sha256_hex: str
    object_key: str
    raw_text: str


@dataclass(frozen=True)
class TempoStatus:
    """On-chain subnet tempo / epoch progress snapshot at a single block."""

    netuid: int
    current_block: int
    tempo: int
    last_epoch_block: int
    blocks_since_last_step: int
    next_epoch_block: int
    blocks_until_next_epoch: int


@dataclass(frozen=True)
class StreamChainCommitment:
    """One verified on-chain stream commitment ordered strictly by (block_number, extrinsic_index)."""

    block_number: int
    extrinsic_index: int
    uid: int
    hotkey: str
    sha256_hex: str
    object_key: str
    commit_timestamp_utc: str
    raw_payload: str

    @property
    def sort_key(self) -> tuple[int, int]:
        return (self.block_number, self.extrinsic_index)


def encode_stream_commitment_payload(
    sha256_hex: str,
    object_key: str,
) -> dict[str, list[dict[str, list[int]]]]:
    """Encode `m1s:1:<sha256_hex_64>:<object_key>` into spec-600 CommitmentInfo.fields."""
    clean_sha = sha256_hex.strip().lower()
    if len(clean_sha) != 64:
        raise ValueError(f"sha256_hex must be 64 hex chars, got length {len(clean_sha)}")
    int(clean_sha, 16)
    clean_key = object_key.strip()
    if not clean_key:
        raise ValueError("object_key must be non-empty")

    text = f"{STREAM_COMMIT_PREFIX}{clean_sha}:{clean_key}"
    raw = text.encode("utf-8")
    if len(raw) > MAX_FIELD_BYTES * MAX_FIELDS:
        raise ValueError(
            f"Stream commitment payload ({len(raw)} bytes) exceeds max "
            f"{MAX_FIELD_BYTES * MAX_FIELDS} bytes"
        )

    fields: list[dict[str, list[int]]] = []
    for i in range(0, len(raw), MAX_FIELD_BYTES):
        chunk = raw[i : i + MAX_FIELD_BYTES]
        fields.append({f"Raw{len(chunk)}": list(chunk)})
    return {"fields": [fields]}


def decode_stream_commitment_fields(fields: Any) -> Optional[StreamCommitmentPayload]:
    """Decode spec-600 CommitmentInfo.fields into StreamCommitmentPayload, or None if not `m1s:1:`."""
    if not fields:
        return None
    if isinstance(fields, dict) and "fields" in fields:
        fields = fields["fields"]

    flat: list[Any] = []
    for item in fields:
        if isinstance(item, (list, tuple)):
            flat.extend(item)
        else:
            flat.append(item)

    raw = b"".join(_extract_field_bytes(f) for f in flat)
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None

    if not text.startswith(STREAM_COMMIT_PREFIX):
        return None

    rest = text[len(STREAM_COMMIT_PREFIX) :]
    parts = rest.split(":", 1)
    if len(parts) != 2:
        return None
    sha_hex, object_key = parts[0].lower(), parts[1].strip()
    if len(sha_hex) != 64 or not object_key:
        return None
    try:
        int(sha_hex, 16)
    except ValueError:
        return None

    return StreamCommitmentPayload(
        version=1,
        sha256_hex=sha_hex,
        object_key=object_key,
        raw_text=text,
    )


def _as_dict(obj: Any) -> Any:
    if hasattr(obj, "value"):
        return obj.value
    return obj


def _call_args_map(call_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract call arguments as {name: value} from substrateinterface decoded call dict."""
    args = call_dict.get("call_args")
    if isinstance(args, dict):
        return args
    out: dict[str, Any] = {}
    if isinstance(args, list):
        for item in args:
            if isinstance(item, dict) and "name" in item:
                out[str(item["name"])] = item.get("value")
    return out


def _extract_set_commitment_calls(
    call_dict: dict[str, Any],
    *,
    effective_signer: Optional[str] = None,
    via_proxy: bool = False,
) -> list[tuple[dict[str, Any], Optional[str], bool]]:
    """Extract Commitments.set_commitment_to calls (including Utility.batch* and Proxy.proxy* wrappers).

    Returns a list of `(call_dict, effective_signer, via_proxy)` tuples in deterministic
    call order. When unwrapped through `Proxy.proxy` or `Proxy.proxy_announced`,
    `effective_signer` is set to the `real` account SS58 address.
    """
    module = str(call_dict.get("call_module", ""))
    fn = str(call_dict.get("call_function", ""))
    if module == "Commitments" and fn == "set_commitment_to":
        return [(call_dict, effective_signer, via_proxy)]
    if module == "Utility" and fn in ("batch", "batch_all", "force_batch"):
        args = _call_args_map(call_dict)
        sub_calls = args.get("calls") or []
        found: list[tuple[dict[str, Any], Optional[str], bool]] = []
        for sub in sub_calls:
            if isinstance(sub, dict):
                found.extend(
                    _extract_set_commitment_calls(
                        sub,
                        effective_signer=effective_signer,
                        via_proxy=via_proxy,
                    )
                )
        return found
    if module == "Proxy" and fn in ("proxy", "proxy_announced"):
        args = _call_args_map(call_dict)
        real_ss58 = _extract_hotkey_ss58(args.get("real"))
        inner = args.get("call")
        if isinstance(inner, dict):
            return _extract_set_commitment_calls(
                inner,
                effective_signer=real_ss58 or effective_signer,
                via_proxy=True,
            )
    return []


def _extract_block_timestamp_utc(extrinsics: list[Any]) -> str:
    """Extract UTC ISO-8601 timestamp from Timestamp.set extrinsic, or current UTC wall time."""
    for ext in extrinsics:
        d = _as_dict(ext)
        if not isinstance(d, dict):
            continue
        call = d.get("call")
        if not isinstance(call, dict):
            continue
        if call.get("call_module") == "Timestamp" and call.get("call_function") == "set":
            args = _call_args_map(call)
            now_ms = args.get("now")
            if now_ms is not None:
                try:
                    dt = _dt.datetime.fromtimestamp(int(now_ms) / 1000.0, tz=_dt.timezone.utc)
                    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
                except Exception:  # noqa: BLE001
                    pass
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _event_extrinsic_idx(d: dict[str, Any]) -> Optional[int]:
    ext_idx = d.get("extrinsic_idx")
    if ext_idx is None:
        phase = d.get("phase")
        if isinstance(phase, dict) and "ApplyExtrinsic" in phase:
            ext_idx = phase["ApplyExtrinsic"]
    return int(ext_idx) if ext_idx is not None else None


def _successful_extrinsic_indices(events: list[Any]) -> set[int]:
    """Return set of extrinsic indices that emitted System.ExtrinsicSuccess."""
    ok: set[int] = set()
    for ev in events:
        d = _as_dict(ev)
        if not isinstance(d, dict):
            continue
        ext_idx = _event_extrinsic_idx(d)
        if ext_idx is None:
            continue
        module = d.get("module_id") or (d.get("event") or {}).get("module_id")
        event_id = d.get("event_id") or (d.get("event") or {}).get("event_id")
        if module == "System" and event_id == "ExtrinsicSuccess":
            ok.add(ext_idx)
    return ok


def _dispatch_result_is_err(val: Any) -> bool:
    if isinstance(val, dict):
        if "Err" in val:
            return True
        if "result" in val:
            return _dispatch_result_is_err(val["result"])
    if isinstance(val, (list, tuple)):
        return any(_dispatch_result_is_err(item) for item in val)
    if isinstance(val, str) and val.startswith("Err"):
        return True
    return False


def _failed_proxy_extrinsic_indices(events: list[Any]) -> set[int]:
    """Return extrinsic indices where Proxy.ProxyExecuted reported an inner dispatch Err."""
    failed: set[int] = set()
    for ev in events:
        d = _as_dict(ev)
        if not isinstance(d, dict):
            continue
        ext_idx = _event_extrinsic_idx(d)
        if ext_idx is None:
            continue
        module = d.get("module_id") or (d.get("event") or {}).get("module_id")
        event_id = d.get("event_id") or (d.get("event") or {}).get("event_id")
        if module == "Proxy" and event_id == "ProxyExecuted":
            attrs = d.get("attributes")
            if attrs is None:
                attrs = (d.get("event") or {}).get("attributes")
            if _dispatch_result_is_err(attrs):
                failed.add(ext_idx)
    return failed


def _extrinsic_signer_ss58(ext_dict: dict[str, Any]) -> Optional[str]:
    addr = ext_dict.get("address")
    if isinstance(addr, str) and addr:
        return addr
    if isinstance(addr, dict):
        for k in ("Id", "Address32", "value"):
            if isinstance(addr.get(k), str) and addr[k]:
                return addr[k]
    return None


def _extract_hotkey_ss58(val: Any) -> Optional[str]:
    if isinstance(val, str) and val:
        return val
    if isinstance(val, dict):
        for k in ("Id", "Address32", "value"):
            if isinstance(val.get(k), str) and val[k]:
                return val[k]
    return None


def parse_block_stream_commitments(
    *,
    block_number: int,
    block_data: dict[str, Any],
    events: list[Any],
    netuid: int,
    channel: int,
    hotkey_to_uid: dict[str, int],
    mecid: Optional[int] = None,
    refresh_metagraph: Optional[Any] = None,
) -> list[StreamChainCommitment]:
    """Parse all valid `m1s:1:` Commitments.set_commitment_to extrinsics in one block.

    Returns commitments sorted strictly by (block_number, extrinsic_index).
    """
    extrinsics = block_data.get("extrinsics") or []
    ts_utc = _extract_block_timestamp_utc(extrinsics)
    ok_indices = _successful_extrinsic_indices(events)
    failed_proxy_indices = _failed_proxy_extrinsic_indices(events)

    results: list[StreamChainCommitment] = []
    refreshed = False

    for ext_idx, ext in enumerate(extrinsics):
        if ext_idx not in ok_indices:
            continue
        ext_dict = _as_dict(ext)
        if not isinstance(ext_dict, dict):
            continue
        call = ext_dict.get("call")
        if not isinstance(call, dict):
            continue
        signer = _extrinsic_signer_ss58(ext_dict)
        if not signer:
            continue

        matching_calls = _extract_set_commitment_calls(call)
        if not matching_calls:
            continue

        for cdict, effective_signer, via_proxy in matching_calls:
            if via_proxy and ext_idx in failed_proxy_indices:
                continue
            args = _call_args_map(cdict)
            try:
                c_netuid = int(args.get("netuid", -1))
                c_channel = int(args.get("channel", -1))
            except (TypeError, ValueError):
                continue
            if c_netuid != int(netuid) or c_channel != int(channel):
                continue
            if mecid is not None and "mecid" in args and args["mecid"] is not None:
                try:
                    if int(args["mecid"]) != int(mecid):
                        continue
                except (TypeError, ValueError):
                    continue

            info = args.get("info")
            if not isinstance(info, dict):
                continue
            payload = decode_stream_commitment_fields(info.get("fields"))
            if payload is None:
                continue

            target_hotkey = _extract_hotkey_ss58(args.get("hotkey")) or effective_signer or signer
            uid = hotkey_to_uid.get(target_hotkey)
            if uid is None and refresh_metagraph is not None and not refreshed:
                refreshed = True
                new_map = refresh_metagraph()
                if isinstance(new_map, dict):
                    hotkey_to_uid.clear()
                    hotkey_to_uid.update(new_map)
                    uid = hotkey_to_uid.get(target_hotkey)
            if uid is None:
                logger.debug("Ignoring stream commitment from unregistered hotkey %s", target_hotkey)
                continue

            results.append(
                StreamChainCommitment(
                    block_number=int(block_number),
                    extrinsic_index=int(ext_idx),
                    uid=int(uid),
                    hotkey=target_hotkey,
                    sha256_hex=payload.sha256_hex,
                    object_key=payload.object_key,
                    commit_timestamp_utc=ts_utc,
                    raw_payload=payload.raw_text,
                )
            )
            # One stream commitment per extrinsic index (PK is (block_number, extrinsic_index))
            break

    results.sort(key=lambda c: c.sort_key)
    return results


class StreamChainClient:
    """Thin async-stream chain client wrapping FinneyChainLedger."""

    def __init__(
        self,
        *,
        ws_url: str = FINNEY_WS_URL,
        netuid: int = DEFAULT_NETUID,
        mecid: int = DEFAULT_MECID,
        channel: int = DEFAULT_CHANNEL,
        substrate: Any = None,
        ledger: Optional[FinneyChainLedger] = None,
    ) -> None:
        self.netuid = int(netuid)
        self.mecid = int(mecid)
        self.channel = int(channel)
        self.ledger = ledger or FinneyChainLedger(
            ws_url=ws_url,
            netuid=self.netuid,
            mecid=self.mecid,
            channel=self.channel,
            substrate=substrate,
        )
        self._metagraph: Optional[MetagraphSnapshot] = None
        self._metagraph_block: int = -1

    @property
    def substrate(self) -> Any:
        return self.ledger.substrate

    def close(self) -> None:
        self.ledger.close()

    def current_block(self) -> int:
        return self.ledger.current_block()

    def get_block_hash(self, block_number: int) -> str:
        return self.ledger.get_block_hash(int(block_number))

    def fetch_commit_burn_config(self) -> CommitBurnInfo:
        return self.ledger.fetch_commit_burn_config(channel=self.channel)

    def fetch_metagraph(self, *, force: bool = False, refresh_interval_blocks: int = 25) -> MetagraphSnapshot:
        now_block = self.current_block()
        if (
            force
            or self._metagraph is None
            or (now_block - self._metagraph_block) >= refresh_interval_blocks
        ):
            self._metagraph = self.ledger.fetch_metagraph()
            self._metagraph_block = now_block
        return self._metagraph

    def get_last_update_block(self, hotkey_ss58: str) -> Optional[int]:
        """Return SubtensorModule.LastUpdate[netuid][uid] for hotkey_ss58, or None if unregistered."""
        uid = self.substrate.query("SubtensorModule", "Uids", [self.netuid, hotkey_ss58]).value
        if uid is None:
            return None
        last_updates = self.substrate.query("SubtensorModule", "LastUpdate", [self.netuid]).value
        if not last_updates or int(uid) >= len(last_updates):
            return None
        return int(last_updates[int(uid)])

    def weights_rate_limit_wait_blocks(self, hotkey_ss58: str) -> tuple[int, int]:
        return self.ledger.weights_rate_limit_wait_blocks(hotkey_ss58)

    def fetch_tempo_status(self) -> TempoStatus:
        """Query SubtensorModule Tempo, BlocksSinceLastStep, and LastEpochBlock atomically at chain head."""
        block_hash = self.substrate.get_chain_head()
        cur_block = int(self.substrate.get_block_number(block_hash))
        tempo_val = self.substrate.query(
            "SubtensorModule", "Tempo", [self.netuid], block_hash=block_hash
        ).value
        tempo = int(tempo_val or 0)
        bsls_val = self.substrate.query(
            "SubtensorModule", "BlocksSinceLastStep", [self.netuid], block_hash=block_hash
        ).value
        bsls = int(bsls_val or 0)
        last_epoch_block = 0
        try:
            leb_val = self.substrate.query(
                "SubtensorModule", "LastEpochBlock", [self.netuid], block_hash=block_hash
            ).value
            if leb_val is not None:
                last_epoch_block = int(leb_val)
        except Exception:  # noqa: BLE001
            last_epoch_block = 0
        if last_epoch_block <= 0:
            last_epoch_block = max(0, cur_block - bsls)
        if tempo > 0:
            blocks_remaining = max(0, tempo - bsls)
            next_epoch_block = max(last_epoch_block + tempo, cur_block + blocks_remaining)
        else:
            blocks_remaining = 0
            next_epoch_block = cur_block
        return TempoStatus(
            netuid=int(self.netuid),
            current_block=cur_block,
            tempo=tempo,
            last_epoch_block=last_epoch_block,
            blocks_since_last_step=bsls,
            next_epoch_block=next_epoch_block,
            blocks_until_next_epoch=blocks_remaining,
        )

    def set_normalized_weights(
        self,
        *,
        keypair: Any,
        normalized_weights: dict[int, float],
        burn_uid: int = BURN_UID,
        version_key: int = 1,
        use_mechanism_weights: bool = False,
        dry_run: bool = False,
        wait_for_inclusion: bool = True,
        wait_for_finalization: bool = False,
    ) -> dict[str, Any]:
        return self.ledger.set_normalized_weights(
            keypair=keypair,
            normalized_weights=normalized_weights,
            burn_uid=burn_uid,
            version_key=version_key,
            use_mechanism_weights=use_mechanism_weights,
            dry_run=dry_run,
            wait_for_inclusion=wait_for_inclusion,
            wait_for_finalization=wait_for_finalization,
        )

    def commit_stream_update(
        self,
        *,
        keypair: Any,
        sha256_hex: str,
        object_key: str,
        hotkey_ss58: Optional[str] = None,
        max_burn_rao: Optional[int] = None,
        dry_run: bool = False,
        wait_for_inclusion: bool = True,
        wait_for_finalization: bool = False,
    ) -> dict[str, Any]:
        """Submit an `m1s:1:<sha256>:<object_key>` commitment to SN3 channel 1."""
        info = encode_stream_commitment_payload(sha256_hex, object_key)
        if max_burn_rao is None:
            now_blk = self.current_block()
            burn = self.fetch_commit_burn_config()
            live_rao = burn.live_burn_rao(now_blk)
            max_burn_rao = int(live_rao * 1.25) + 10_000_000
        target_hk = (hotkey_ss58 or (keypair.ss58_address if keypair is not None else "")).strip()
        if not target_hk:
            raise ValueError("hotkey_ss58 or keypair with ss58_address is required")

        call = self.substrate.compose_call(
            call_module="Commitments",
            call_function="set_commitment_to",
            call_params={
                "netuid": self.netuid,
                "mecid": self.mecid,
                "channel": self.channel,
                "hotkey": target_hk,
                "info": info,
                "max_burn": int(max_burn_rao),
            },
        )
        if dry_run:
            return {
                "dry_run": True,
                "netuid": self.netuid,
                "channel": self.channel,
                "sha256_hex": sha256_hex,
                "object_key": object_key,
                "max_burn_rao": int(max_burn_rao),
            }

        extrinsic = self.substrate.create_signed_extrinsic(call=call, keypair=keypair)
        receipt = self.substrate.submit_extrinsic(
            extrinsic,
            wait_for_inclusion=wait_for_inclusion,
            wait_for_finalization=wait_for_finalization,
        )
        block_number = getattr(receipt, "block_number", None)
        if block_number is None and receipt.block_hash:
            try:
                block_number = int(self.substrate.get_block_number(receipt.block_hash))
            except Exception:  # noqa: BLE001
                block_number = None
        return {
            "dry_run": False,
            "is_success": bool(receipt.is_success),
            "extrinsic_hash": receipt.extrinsic_hash,
            "block_hash": receipt.block_hash,
            "block_number": block_number,
            "error_message": getattr(receipt, "error_message", None),
            "max_burn_rao": int(max_burn_rao),
        }

    def scan_block(self, block_number: int) -> list[StreamChainCommitment]:
        """Fetch block + events and parse all valid `m1s:1:` commitments in strict extrinsic order."""
        block_hash = self.get_block_hash(block_number)
        block_data = self.substrate.get_block(block_hash=block_hash)
        events = self.substrate.get_events(block_hash=block_hash) or []
        mg = self.fetch_metagraph()
        hk_map = dict(mg.hotkey_to_uid)

        def _refresh() -> dict[str, int]:
            fresh = self.fetch_metagraph(force=True)
            return dict(fresh.hotkey_to_uid)

        return parse_block_stream_commitments(
            block_number=block_number,
            block_data=block_data,
            events=events,
            netuid=self.netuid,
            channel=self.channel,
            hotkey_to_uid=hk_map,
            mecid=self.mecid,
            refresh_metagraph=_refresh,
        )
