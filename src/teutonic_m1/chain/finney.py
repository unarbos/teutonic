"""Real Bittensor finney (spec 600) SN3 chain ledger, commitments, and weight submission."""

from __future__ import annotations

import hashlib

import json
import sys
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from teutonic_m1 import config
from teutonic_m1.contracts import LoraRef
from teutonic_m1.protocol.quorum import QuorumError
from teutonic_m1.storage.state_db import ValidatorStateStore
from teutonic_m1.storage.r2 import (
    DEFAULT_MAX_SUBMISSION_BYTES,
    R2SubmissionsStore,
    sha256_file,
    submission_object_key,
)

FINNEY_WS_URL = "wss://entrypoint-finney.opentensor.ai:443"
DEFAULT_NETUID = 3
DEFAULT_MECID = 0
DEFAULT_CHANNEL = 1  # Channel 1..3 have min_burn=0.20 TAO, half_life=32 on SN3
BURN_UID = 0

MAX_FIELD_BYTES = 128
MAX_FIELDS = 3
PAYLOAD_PREFIX = "m1:"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoRACommitmentPayload:
    epoch: int
    sha256_prefix: str  # 16..64 hex chars (full 64-char sha256 by default)
    url: str  # private R2 object_key (e.g. submissions/epoch_0001/uid_0007_<hk>.safetensors)
    raw_text: str

    @property
    def object_key(self) -> str:
        return self.url


@dataclass(frozen=True)
class CommitBurnInfo:
    netuid: int
    channel: int
    enabled: bool
    burn_rao: int
    min_burn_rao: int
    max_burn_rao: int
    half_life: int
    last_update_block: int
    increase_mult_bits: int = 0

    @property
    def burn_tao(self) -> float:
        return self.burn_rao / 1e9

    @property
    def min_burn_tao(self) -> float:
        return self.min_burn_rao / 1e9

    @property
    def max_burn_tao(self) -> float:
        return self.max_burn_rao / 1e9

    @property
    def increase_mult(self) -> float:
        return self.increase_mult_bits / float(1 << 64) if self.increase_mult_bits else 0.0

    def live_burn_rao(self, now_block: int) -> int:
        """Compute live decayed commit burn in rao at `now_block`, clamped to [min_burn_rao, max_burn_rao]."""
        burn = float(self.burn_rao)
        elapsed = max(0, int(now_block) - int(self.last_update_block))
        if self.half_life > 0 and elapsed > 0:
            burn = burn * (2.0 ** (-elapsed / float(self.half_life)))
        val = int(round(burn))
        lo = int(self.min_burn_rao)
        hi = int(self.max_burn_rao)
        if val < lo:
            val = lo
        if hi > 0 and val > hi:
            val = hi
        return val

    def live_burn_tao(self, now_block: int) -> float:
        """Compute live decayed commit burn in TAO at `now_block`."""
        return self.live_burn_rao(now_block) / 1e9


@dataclass(frozen=True)
class MetagraphSnapshot:
    netuid: int
    block: int
    n: int
    uids: list[int]
    hotkeys: dict[int, str]
    hotkey_to_uid: dict[str, int]
    stakes_rao: dict[int, int] = field(default_factory=dict)
    validator_permits: dict[int, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class OnChainCommitment:
    uid: int
    hotkey: str
    epoch: int
    sha256_prefix: str
    url: str  # private R2 object_key
    block: int
    channel: int
    raw_payload: str

    @property
    def object_key(self) -> str:
        return self.url


def encode_commitment_payload(
    epoch: int,
    commitment_hex: str,
    url: str,
    *,
    sha_prefix_len: int = 64,
) -> dict[str, list[dict[str, list[int]]]]:
    """Encode a Mechanism 1 LoRA commitment into spec-600 CommitmentInfo.fields.

    Compact format: m1:<epoch>:<sha256_prefix>:<url>
    Splits across up to MAX_FIELDS (3) RawN fields of <= 128 bytes each.
    """
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    clean_sha = commitment_hex.strip().lower()
    if len(clean_sha) < 16:
        raise ValueError(f"commitment_hex too short: {commitment_hex!r}")
    int(clean_sha, 16)
    clean_url = url.strip()
    if not clean_url:
        raise ValueError("url must be non-empty")

    prefix = clean_sha[: max(16, min(len(clean_sha), sha_prefix_len))]
    text = f"{PAYLOAD_PREFIX}{epoch}:{prefix}:{clean_url}"
    raw = text.encode("utf-8")
    if len(raw) > MAX_FIELD_BYTES * MAX_FIELDS:
        raise ValueError(
            f"Commitment payload ({len(raw)} bytes) exceeds max "
            f"{MAX_FIELD_BYTES * MAX_FIELDS} bytes"
        )

    fields: list[dict[str, list[int]]] = []
    for i in range(0, len(raw), MAX_FIELD_BYTES):
        chunk = raw[i : i + MAX_FIELD_BYTES]
        fields.append({f"Raw{len(chunk)}": list(chunk)})
    # Spec-600 BoundedVec<Data, MaxFields> encodes as a 1-element tuple wrapping the list of Data items
    return {"fields": [fields]}


def _extract_field_bytes(field_obj: Any) -> bytes:
    if not isinstance(field_obj, dict):
        return b""
    for k, v in field_obj.items():
        if not str(k).startswith("Raw"):
            continue
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
        if isinstance(v, str):
            if v.startswith("0x") or v.startswith("0X"):
                return bytes.fromhex(v[2:])
            return v.encode("utf-8")
        if isinstance(v, list):
            return bytes(int(x) & 0xFF for x in v)
    return b""


def decode_commitment_fields(fields: Any) -> Optional[LoRACommitmentPayload]:
    """Decode spec-600 CommitmentInfo.fields into LoRACommitmentPayload, or None if unrelated."""
    if not fields:
        return None
    # Unwrap 1-element tuple/list wrapper used by BoundedVec in compose_call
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
    if not text.startswith(PAYLOAD_PREFIX):
        return None
    rest = text[len(PAYLOAD_PREFIX) :]
    parts = rest.split(":", 2)
    if len(parts) != 3:
        return None
    epoch_str, sha_prefix, url = parts
    try:
        epoch = int(epoch_str)
    except ValueError:
        return None
    if epoch < 0 or len(sha_prefix) < 16 or not url:
        return None
    try:
        int(sha_prefix, 16)
    except ValueError:
        return None
    return LoRACommitmentPayload(
        epoch=epoch,
        sha256_prefix=sha_prefix.lower(),
        url=url,
        raw_text=text,
    )


def scores_to_u16_weights(
    lcb_scores: dict[int, float],
    *,
    burn_uid: int = BURN_UID,
    gain_scale: float = 1.0,
    max_u16: int = 65535,
) -> tuple[list[int], list[int]]:
    """Convert Pure LOO + LCB scores into (dests, weights) u16 vectors with surplus burn to UID 0.

    - Each miner's raw fraction is max(0, lcb_i) / gain_scale.
    - If total raw fraction < 1.0, the unallocated surplus (1.0 - total) is burned to burn_uid.
    - If total raw fraction >= 1.0, weights are normalized proportionally across positive miners.
    - If no miner has positive LCB, 100% (max_u16) is assigned to burn_uid.
    """
    if gain_scale <= 0.0:
        raise ValueError(f"gain_scale must be > 0, got {gain_scale}")
    if max_u16 <= 0 or max_u16 > 65535:
        raise ValueError(f"max_u16 must be in 1..65535, got {max_u16}")

    pos: dict[int, float] = {}
    for uid, val in lcb_scores.items():
        fv = float(val)
        if fv > 0.0:
            pos[int(uid)] = fv

    if not pos:
        return [int(burn_uid)], [int(max_u16)]

    raw_fracs = {uid: val / gain_scale for uid, val in pos.items()}
    total_frac = sum(raw_fracs.values())

    fracs: dict[int, float] = {}
    if total_frac >= 1.0:
        for uid, f in raw_fracs.items():
            fracs[uid] = f / total_frac
    else:
        for uid, f in raw_fracs.items():
            fracs[uid] = f
        surplus = 1.0 - total_frac
        if surplus > 1e-12:
            fracs[int(burn_uid)] = fracs.get(int(burn_uid), 0.0) + surplus

    items = sorted(fracs.items(), key=lambda kv: kv[0])
    exact = [(uid, f * max_u16) for uid, f in items]
    floored = {uid: int(val) for uid, val in exact}
    remainder = max_u16 - sum(floored.values())
    if remainder > 0:
        by_frac = sorted(exact, key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))
        for uid, _ in by_frac[:remainder]:
            floored[uid] += 1

    dests = [uid for uid, w in sorted(floored.items()) if w > 0]
    weights = [floored[uid] for uid in dests]
    if not dests:
        return [int(burn_uid)], [int(max_u16)]
    return dests, weights


def weights_to_u16(
    normalized_weights: dict[int, float],
    *,
    burn_uid: int = BURN_UID,
) -> tuple[list[int], list[int]]:
    """Convert normalized weights (summing to <= 1.0) into uint16 weights summing to 65535.

    Any surplus (1.0 - sum) burns to burn_uid (UID 0). Empty or all-zero maps burn 100% to UID 0.
    """
    pos = {int(u): float(w) for u, w in normalized_weights.items() if float(w) > 0.0 and int(u) != int(burn_uid)}
    total = sum(pos.values())
    if total <= 0.0:
        return [int(burn_uid)], [65535]
    if total > 1.0:
        pos = {u: w / total for u, w in pos.items()}
        total = 1.0
    burn_frac = max(0.0, 1.0 - total)

    fracs: dict[int, float] = dict(pos)
    if burn_frac > 0.0:
        fracs[int(burn_uid)] = burn_frac

    dests = sorted(fracs.keys())
    raw = [fracs[u] * 65535 for u in dests]
    floors = [int(x) for x in raw]
    rem = 65535 - sum(floors)
    if rem > 0:
        order = sorted(range(len(dests)), key=lambda i: (-(raw[i] - floors[i]), dests[i]))
        for idx in order[:rem]:
            floors[idx] += 1

    out_dests = [u for u, w in zip(dests, floors) if w > 0]
    out_weights = [w for w in floors if w > 0]
    if not out_dests:
        return [int(burn_uid)], [65535]
    return out_dests, out_weights


@dataclass
class _LiveEpochState:
    epoch: int
    start_block: int
    closed: bool = False
    close_block: Optional[int] = None
    close_reason: Optional[str] = None
    # Planned fixed-window cutoff persisted while the epoch is still open (later than
    # start_block + epoch_duration_blocks when the epoch was advertised late).
    planned_close_block: Optional[int] = None
    commitments: dict[int, OnChainCommitment] = field(default_factory=dict)


class FinneyChainLedger:
    """Live Bittensor finney SN3 commitment ledger & weight submitter (spec 600)."""

    def __init__(
        self,
        *,
        ws_url: str = FINNEY_WS_URL,
        netuid: int = DEFAULT_NETUID,
        mecid: int = DEFAULT_MECID,
        channel: int = DEFAULT_CHANNEL,
        k: int = config.DEFAULT_QUORUM_K,
        max_wait_blocks: int = 360,
        window_mode: str = "quorum",
        epoch_duration_blocks: Optional[int] = None,
        download_dir: Optional[Union[str, Path]] = None,
        public_dir: Optional[Union[str, Path]] = None,
        substrate: Any = None,
        state_db: Optional[ValidatorStateStore] = None,
    ) -> None:
        if k < 1:
            raise ValueError(f"Quorum k must be >= 1, got {k}")
        if max_wait_blocks < 0:
            raise ValueError(f"max_wait_blocks must be >= 0, got {max_wait_blocks}")

        self.ws_url = ws_url
        self.netuid = int(netuid)
        self.mecid = int(mecid)
        self.channel = int(channel)
        if window_mode not in ("quorum", "fixed-window"):
            raise ValueError(f"window_mode must be 'quorum' or 'fixed-window', got {window_mode!r}")
        self.k = int(k)
        self.max_wait_blocks = int(max_wait_blocks)
        self.window_mode = str(window_mode)
        self.epoch_duration_blocks = (
            int(epoch_duration_blocks)
            if epoch_duration_blocks is not None
            else int(max_wait_blocks)
        )
        self.download_dir = Path(download_dir).resolve() if download_dir else None
        self.public_dir = Path(public_dir).resolve() if public_dir else None
        if self.download_dir:
            self.download_dir.mkdir(parents=True, exist_ok=True)
        if self.public_dir:
            self.public_dir.mkdir(parents=True, exist_ok=True)

        self._substrate = substrate
        self._epochs: dict[int, _LiveEpochState] = {}
        self.state_db = state_db
        if self.state_db is not None:
            self._rehydrate_from_state_db()

    # ------------------------------------------------------ durable state (SQLite WAL)
    def _rehydrate_from_state_db(self) -> None:
        """Restore self._epochs (boundaries + commitments) from persisted rows after a restart."""
        assert self.state_db is not None
        for row in self.state_db.list_epochs():
            if row.get("start_block") is None:
                # Only seen by the pre-signed publisher; the epoch itself was never opened.
                continue
            epoch = int(row["epoch"])
            closed = bool(row.get("close_reason")) or row.get("status") in (
                "closed", "evaluating", "published", "failed"
            )
            state = _LiveEpochState(
                epoch=epoch,
                start_block=int(row["start_block"]),
                closed=closed,
                close_block=None if row.get("close_block") is None else int(row["close_block"]),
                close_reason=row.get("close_reason"),
                planned_close_block=(
                    None if (closed or row.get("close_block") is None) else int(row["close_block"])
                ),
            )
            for sub in self.state_db.list_submissions(epoch):
                if sub.get("commit_block") is None:
                    continue
                uid = int(sub["uid"])
                sha = str(sub.get("committed_sha256") or "")
                key = str(sub.get("object_key") or "")
                state.commitments[uid] = OnChainCommitment(
                    uid=uid,
                    hotkey=str(sub["hotkey"]),
                    epoch=epoch,
                    sha256_prefix=sha,
                    url=key,
                    block=int(sub["commit_block"]),
                    channel=int(sub["channel"]) if sub.get("channel") is not None else self.channel,
                    raw_payload=str(sub.get("raw_payload") or f"{PAYLOAD_PREFIX}{epoch}:{sha}:{key}"),
                )
            self._epochs[epoch] = state
        if self._epochs:
            logger.info("Rehydrated %d epoch(s) from %s", len(self._epochs), self.state_db.path)

    def _persist_commitment(self, epoch: int, rec: OnChainCommitment) -> None:
        if self.state_db is None:
            return
        self.state_db.upsert_submission(
            epoch,
            rec.uid,
            hotkey=rec.hotkey,
            object_key=rec.object_key,
            committed_sha256=rec.sha256_prefix,
            commit_block=rec.block,
            channel=rec.channel,
            raw_payload=rec.raw_payload,
        )

    def _persist_close(self, epoch: int, state: _LiveEpochState) -> None:
        if self.state_db is None or not state.closed:
            return
        self.state_db.record_epoch_close(epoch, state.close_block, state.close_reason)

    def _persist_verification(
        self,
        epoch: int,
        rec: OnChainCommitment,
        *,
        status: str,
        reason: Optional[str] = None,
        actual_sha256: Optional[str] = None,
        local_path: Optional[Union[str, Path]] = None,
        size_bytes: Optional[int] = None,
    ) -> None:
        if self.state_db is None:
            return
        self.state_db.upsert_submission(
            epoch,
            rec.uid,
            hotkey=rec.hotkey,
            object_key=rec.object_key,
            committed_sha256=rec.sha256_prefix,
            actual_sha256=actual_sha256,
            commit_block=rec.block,
            channel=rec.channel,
            verification_status=status,
            rejection_reason=reason,
            local_path=None if local_path is None else str(local_path),
            size_bytes=size_bytes,
            raw_payload=rec.raw_payload,
            clear_rejection=(status == "verified"),
        )

    @property
    def substrate(self) -> Any:
        if self._substrate is None:
            from substrateinterface import SubstrateInterface

            sub = SubstrateInterface(url=self.ws_url, ws_options={"timeout": 30})
            sub.init_runtime()
            self._substrate = sub
        return self._substrate

    def close(self) -> None:
        sub = self._substrate
        self._substrate = None
        if sub is not None and hasattr(sub, "close"):
            try:
                sub.close()
            except Exception:  # noqa: BLE001
                pass

    def get_block_hash(self, block_number: int) -> str:
        """Return the finney block hash (0x-prefixed hex) for ``block_number``."""
        h = self.substrate.get_block_hash(int(block_number))
        if h is None:
            raise RuntimeError(f"finney block {int(block_number)} has no hash yet (not produced?)")
        if isinstance(h, (bytes, bytearray)):
            h = "0x" + bytes(h).hex()
        h = str(h).strip().lower()
        return h if h.startswith("0x") else "0x" + h

    def current_block(self) -> int:
        return int(self.substrate.get_block_number(None))

    def fetch_commit_burn_config(self, channel: Optional[int] = None) -> CommitBurnInfo:
        ch = self.channel if channel is None else int(channel)
        raw = self.substrate.query("Commitments", "CommitBurnConfig", [(self.netuid, ch)]).value
        if not raw:
            raise RuntimeError(f"No CommitBurnConfig for netuid={self.netuid}, channel={ch}")
        inc_raw = raw.get("increase_mult")
        inc_bits = int(inc_raw.get("bits", 0)) if isinstance(inc_raw, dict) else int(inc_raw or 0)
        return CommitBurnInfo(
            netuid=self.netuid,
            channel=ch,
            enabled=bool(raw.get("enabled", False)),
            burn_rao=int(raw.get("burn", 0)),
            min_burn_rao=int(raw.get("min_burn", 0)),
            max_burn_rao=int(raw.get("max_burn", 0)),
            half_life=int(raw.get("half_life", 0)),
            last_update_block=int(raw.get("last_update_block", 0)),
            increase_mult_bits=inc_bits,
        )

    def fetch_metagraph(self) -> MetagraphSnapshot:
        try:
            sub = self.substrate
            block = int(sub.get_block_number(None))
            n = int(sub.query("SubtensorModule", "SubnetworkN", [self.netuid]).value or 0)

            hotkeys: dict[int, str] = {}
            hotkey_to_uid: dict[str, int] = {}
            for k_obj, v_obj in sub.query_map("SubtensorModule", "Keys", [self.netuid], page_size=256):
                uid = int(k_obj.value)
                hk = str(v_obj.value)
                hotkeys[uid] = hk
                hotkey_to_uid[hk] = uid

            permits_raw = sub.query("SubtensorModule", "ValidatorPermit", [self.netuid]).value or []
            validator_permits = {i: bool(p) for i, p in enumerate(permits_raw)}
        except Exception:
            self.close()
            raise

        uids = sorted(hotkeys.keys())
        return MetagraphSnapshot(
            netuid=self.netuid,
            block=block,
            n=n,
            uids=uids,
            hotkeys=hotkeys,
            hotkey_to_uid=hotkey_to_uid,
            stakes_rao={},
            validator_permits=validator_permits,
        )

    def _fetch_channel_commitments_serial(
        self,
        mg: MetagraphSnapshot,
    ) -> list[tuple[int, str, dict[str, Any]]]:
        """Legacy path: one storage query per registered UID (about 0.37 s each on finney)."""
        sub = self.substrate
        out: list[tuple[int, str, dict[str, Any]]] = []
        for uid in mg.uids:
            hk = mg.hotkeys[uid]
            res = sub.query("Commitments", "ChannelCommitmentOf", [self.netuid, hk, self.channel])
            val = res.value if res is not None else None
            if val:
                out.append((int(uid), hk, val))
        return out

    def _fetch_channel_commitments_batched(
        self,
        mg: MetagraphSnapshot,
    ) -> list[tuple[int, str, dict[str, Any]]]:
        """Read every ChannelCommitmentOf entry of (netuid, channel) with a prefix key scan.

        ChannelCommitmentOf is a map (netuid: Identity, hotkey: Twox64Concat, channel: Identity),
        so all keys under the netuid prefix can be listed with state_getKeysPaged and their values
        fetched in one state_queryStorageAt call, instead of one RPC round trip per registered UID
        (~1300 UIDs x ~0.37 s = 8+ minutes per poll, which delayed window close by up to ~15 min).
        Raises if the node/client does not support the calls or a key does not decode, so the
        caller can fall back to the serial path.
        """
        from scalecodec.base import ScaleBytes
        from scalecodec.utils.ss58 import ss58_encode

        sub = self.substrate
        prefix = sub.create_storage_key("Commitments", "ChannelCommitmentOf", [self.netuid]).to_hex()
        prefix_len = (len(prefix) - 2) // 2
        keys: list[str] = []
        start: Optional[str] = None
        while True:
            page = sub.rpc_request("state_getKeysPaged", [prefix, 1000, start]).get("result") or []
            keys.extend(page)
            if len(page) < 1000:
                break
            start = page[-1]
        selected: dict[str, str] = {}
        for k in keys:
            if not str(k).lower().startswith(prefix.lower()):
                raise RuntimeError(f"unexpected storage key outside prefix: {k}")
            rest = bytes.fromhex(str(k)[2:])[prefix_len:]
            if len(rest) != 8 + 32 + 1:
                raise RuntimeError(f"unexpected ChannelCommitmentOf key length {len(rest)} for {k}")
            channel = int(rest[40])
            if channel != int(self.channel):
                continue
            selected[str(k)] = ss58_encode(rest[8:40])
        entries: list[tuple[int, str, dict[str, Any]]] = []
        if not selected:
            return entries
        results = sub.rpc_request("state_queryStorageAt", [list(selected.keys())]).get("result") or []
        value_type = sub.get_metadata_storage_function(
            "Commitments", "ChannelCommitmentOf"
        ).get_value_type_string()
        hk_to_uid = mg.hotkey_to_uid
        for changes in results:
            for key, raw in changes.get("changes", []):
                if raw is None:
                    continue
                hk = selected.get(str(key))
                if hk is None or hk not in hk_to_uid:
                    continue  # deregistered hotkey: serial path only visits registered UIDs
                obj = sub.runtime_config.create_scale_object(
                    value_type, data=ScaleBytes(raw), metadata=sub.metadata
                )
                obj.decode()
                val = obj.value
                if val:
                    entries.append((int(hk_to_uid[hk]), hk, val))
        return entries

    def _read_channel_commitment_entries(
        self,
        mg: MetagraphSnapshot,
    ) -> list[tuple[int, str, dict[str, Any]]]:
        sub = self.substrate
        if all(hasattr(sub, a) for a in ("rpc_request", "create_storage_key", "runtime_config", "metadata")):
            try:
                return self._fetch_channel_commitments_batched(mg)
            except Exception as exc:  # noqa: BLE001 - fall back to the serial scan
                if not getattr(self, "_batch_commit_warned", False):
                    print(
                        f"[chain] WARNING: batched ChannelCommitmentOf read failed "
                        f"({type(exc).__name__}: {exc}); falling back to per-UID queries",
                        flush=True,
                    )
                    self._batch_commit_warned = True
        return self._fetch_channel_commitments_serial(mg)

    def fetch_channel_commitments(
        self,
        *,
        metagraph: Optional[MetagraphSnapshot] = None,
        epoch: Optional[int] = None,
        min_block: Optional[int] = None,
    ) -> list[OnChainCommitment]:
        """Read spec-600 ChannelCommitmentOf entries for registered SN3 hotkeys on self.channel."""
        mg = metagraph or self.fetch_metagraph()
        found: list[OnChainCommitment] = []

        for uid, hk, val in self._read_channel_commitment_entries(mg):
            blk = int(val.get("block", 0))
            if min_block is not None and blk < min_block:
                continue
            fields = (val.get("info") or {}).get("fields") or []
            parsed = decode_commitment_fields(fields)
            if parsed is None:
                continue
            if epoch is not None and parsed.epoch != epoch:
                continue
            found.append(
                OnChainCommitment(
                    uid=uid,
                    hotkey=hk,
                    epoch=parsed.epoch,
                    sha256_prefix=parsed.sha256_prefix,
                    url=parsed.url,
                    block=blk,
                    channel=self.channel,
                    raw_payload=parsed.raw_text,
                )
            )

        found.sort(key=lambda c: (c.block, c.uid))
        return found

    # ------------------------------------------------------ fixed-window scheduling
    _CLOSED_STATUSES = ("closed", "evaluating", "published", "failed")

    def _prev_close_block(self, epoch: int) -> Optional[int]:
        """close_block of epoch-1, only if epoch-1 has actually closed."""
        if epoch <= 0:
            return None
        prev_state = self._epochs.get(epoch - 1)
        if prev_state is not None and prev_state.closed and prev_state.close_block is not None:
            return int(prev_state.close_block)
        if self.state_db is not None:
            prev_row = self.state_db.get_epoch(epoch - 1)
            if (
                prev_row is not None
                and prev_row.get("close_block") is not None
                and (prev_row.get("close_reason") or prev_row.get("status") in self._CLOSED_STATUSES)
            ):
                return int(prev_row["close_block"])
        return None

    def _persisted_planned_close(self, epoch: int) -> Optional[int]:
        """Planned cutoff stored in epochs.close_block while the epoch is still open."""
        if self.state_db is None:
            return None
        row = self.state_db.get_epoch(epoch)
        if row is None or row.get("close_block") is None or row.get("close_reason"):
            return None
        if row.get("status") != "open":
            return None
        return int(row["close_block"])

    def _persist_planned_window(self, epoch: int, start_block: int, close_block: int) -> None:
        if self.state_db is None:
            return
        self.state_db.ensure_epoch(epoch, start_block=int(start_block), status="open")
        row = self.state_db.get_epoch(epoch)
        if row is not None and (row.get("close_reason") or row.get("status") != "open"):
            return
        self.state_db.update_epoch(epoch, close_block=int(close_block))

    def plan_submission_window(
        self,
        epoch: int,
        *,
        current_block: Optional[int] = None,
        advertised: bool = False,
    ) -> dict[str, Optional[int]]:
        """Plan and persist the fixed-window submission window of epoch.

        start_block = previous epoch's close_block (commitments count from start_block + 1),
        so nothing committed between windows is dropped.

        * advertised=True (called right before latest.json advertises submission_epoch=epoch):
          close_block = max(start_block + duration, current_block + duration), never shrinking an
          existing plan. Miners therefore always get >= duration blocks after the advertisement.
        * advertised=False (epoch opened by run-epoch): keep an existing persisted plan unless its
          cutoff is already <= current_block, in which case extend to current_block + duration.
          With no persisted plan, apply the same max() rule as advertisement.
        """
        duration = int(self.epoch_duration_blocks)
        now = int(self.current_block() if current_block is None else current_block)
        state = self._epochs.get(epoch)
        if state is not None and state.closed:
            return {
                "epoch": int(epoch),
                "start_block": int(state.start_block),
                "open_block": int(state.start_block) + 1,
                "close_block": state.close_block,
                "current_block": now,
            }
        row = self.state_db.get_epoch(epoch) if self.state_db is not None else None
        if row is not None and (row.get("close_reason") or row.get("status") in self._CLOSED_STATUSES):
            return {
                "epoch": int(epoch),
                "start_block": row.get("start_block"),
                "open_block": None if row.get("start_block") is None else int(row["start_block"]) + 1,
                "close_block": row.get("close_block"),
                "current_block": now,
            }
        prev_close = self._prev_close_block(epoch)
        if state is not None:
            sb = int(state.start_block)
        elif row is not None and row.get("start_block") is not None:
            sb = int(row["start_block"])
        elif prev_close is not None and self.window_mode == "fixed-window":
            sb = int(prev_close)
        else:
            sb = now
        scheduled = sb + duration
        planned: Optional[int] = None
        if state is not None and state.planned_close_block is not None:
            planned = int(state.planned_close_block)
        elif row is not None and row.get("close_block") is not None and not row.get("close_reason") \
                and row.get("status") == "open":
            planned = int(row["close_block"])
        if self.window_mode != "fixed-window":
            close = scheduled
        elif planned is not None:
            if advertised:
                close = max(planned, scheduled, now + duration) if now > sb else max(planned, scheduled)
            else:
                close = max(planned, scheduled) if planned > now else max(planned, now + duration)
        else:
            close = max(scheduled, now + duration) if now > sb else scheduled
        close = max(int(close), scheduled)
        if state is not None:
            state.planned_close_block = close
        if self.window_mode == "fixed-window":
            self._persist_planned_window(epoch, sb, close)
        return {
            "epoch": int(epoch),
            "start_block": sb,
            "open_block": sb + 1,
            "close_block": close,
            "current_block": now,
        }

    def ensure_ready_submission_window(
        self,
        epoch: int,
        *,
        current_block: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Guarantee >= epoch_duration_blocks after the epoch's base checkpoint is published.

        Called by run-epoch right after it opens epoch E. run-epoch E only starts after epoch
        E-1 has been published, i.e. after the base checkpoint miners train on for epoch E is
        public, and the epoch's pre-signed PUT URLs are (re)published in the same startup. The
        window advertised at the previous window close can otherwise end only a few blocks after
        that (Epoch 59: base published ~15:10Z, close_block 9786210 at 15:16Z, ~6 minutes).

        Applied once per epoch: the ready block is persisted in epochs.window_ready_block, so a
        restart of run-epoch never extends the window again. Only ever extends close_block:
            close_block = max(planned_close_block, ready_block + epoch_duration_blocks)
        Returns a dict describing the decision, or None if not applicable.
        """
        if self.window_mode != "fixed-window":
            return None
        state = self._epochs.get(epoch)
        if state is None or state.closed:
            return None
        duration = int(self.epoch_duration_blocks)
        planned = state.planned_close_block
        if planned is None:
            planned = self._persisted_planned_close(epoch)
        if planned is None:
            planned = int(state.start_block) + duration
        planned = int(planned)
        ready_done: Optional[int] = None
        if self.state_db is not None:
            ready_done = self.state_db.get_window_ready_block(epoch)
        elif epoch in getattr(self, "_ready_applied", set()):
            ready_done = -1
        if ready_done is not None:
            return {
                "epoch": int(epoch), "applied": False, "already_applied": True,
                "ready_block": None if ready_done < 0 else int(ready_done),
                "previous_close_block": planned, "close_block": planned, "extended": False,
            }
        now = int(self.current_block() if current_block is None else current_block)
        close = max(planned, now + duration)
        state.planned_close_block = close
        if self.state_db is not None:
            self._persist_planned_window(epoch, int(state.start_block), close)
            self.state_db.set_window_ready_block(epoch, now)
        else:
            if not hasattr(self, "_ready_applied"):
                self._ready_applied = set()
            self._ready_applied.add(epoch)
        return {
            "epoch": int(epoch), "applied": True, "already_applied": False,
            "ready_block": now, "previous_close_block": planned, "close_block": close,
            "extended": close > planned, "duration_blocks": duration,
        }

    def open_epoch(self, epoch: int, start_block: Optional[int] = None) -> int:
        if epoch in self._epochs:
            if self.state_db is not None:
                # Idempotent across restarts: keep the originally persisted start_block.
                st = self._epochs[epoch]
                if (
                    self.window_mode == "fixed-window"
                    and not st.closed
                    and epoch > 0
                    and self._prev_close_block(epoch) == st.start_block
                ):
                    # Pre-planned when advertised (row rehydrated with its start_block): keep that
                    # plan unless its cutoff already passed.
                    self.plan_submission_window(epoch, advertised=False)
                return st.start_block
            raise QuorumError(f"Epoch {epoch} is already open")
        if start_block is None:
            prev_close: Optional[int] = None
            if self.window_mode == "fixed-window" and epoch > 0:
                prev_state = self._epochs.get(epoch - 1)
                if prev_state is not None and prev_state.close_block is not None:
                    prev_close = int(prev_state.close_block)
                elif self.state_db is not None:
                    prev_row = self.state_db.get_epoch(epoch - 1)
                    if prev_row is not None and prev_row.get("close_block") is not None:
                        prev_close = int(prev_row["close_block"])
            sb = prev_close if prev_close is not None else self.current_block()
        else:
            sb = int(start_block)
        if self.state_db is not None:
            row = self.state_db.record_epoch_open(epoch, sb)
            if row.get("start_block") is not None:
                sb = int(row["start_block"])
        self._epochs[epoch] = _LiveEpochState(epoch=epoch, start_block=sb)
        if self.window_mode == "fixed-window" and epoch > 0 and self._prev_close_block(epoch) == sb:
            # Chained pipelined window: honour a plan persisted when this epoch was advertised,
            # or guarantee a full window from now if it is being opened late.
            self._epochs[epoch].planned_close_block = self._persisted_planned_close(epoch)
            self.plan_submission_window(epoch, advertised=False)
        return sb

    def _get_epoch(self, epoch: int) -> _LiveEpochState:
        if epoch not in self._epochs:
            raise QuorumError(f"Unknown epoch {epoch}")
        return self._epochs[epoch]

    def poll_commitments(
        self,
        epoch: int,
        *,
        metagraph: Optional[MetagraphSnapshot] = None,
    ) -> list[OnChainCommitment]:
        """Sync on-chain SN3 commitments for epoch and enforce K-quorum / timeout cutoff."""
        state = self._get_epoch(epoch)
        if state.closed:
            return sorted(state.commitments.values(), key=lambda c: (c.block, c.uid))

        mg = metagraph or self.fetch_metagraph()
        now_block = mg.block
        if self.window_mode == "fixed-window":
            window_blocks = self.epoch_duration_blocks
            deadline = state.start_block + window_blocks
            if state.planned_close_block is not None:
                deadline = max(deadline, int(state.planned_close_block))
            chained_from_prev = False
            if epoch > 0:
                prev_st = self._epochs.get(epoch - 1)
                if prev_st is not None and prev_st.close_block == state.start_block:
                    chained_from_prev = True
                elif self.state_db is not None:
                    prev_row = self.state_db.get_epoch(epoch - 1)
                    if prev_row is not None and prev_row.get("close_block") == state.start_block:
                        chained_from_prev = True
            min_blk = state.start_block + 1 if chained_from_prev else state.start_block
            onchain = self.fetch_channel_commitments(
                metagraph=mg,
                epoch=epoch,
                min_block=min_blk,
            )
            for rec in onchain:
                if rec.block > deadline:
                    break
                if rec.uid in state.commitments:
                    continue
                state.commitments[rec.uid] = rec
                self._persist_commitment(epoch, rec)
            if now_block >= deadline:
                state.closed = True
                state.close_block = deadline
                state.close_reason = "fixed_window"
        else:
            onchain = self.fetch_channel_commitments(
                metagraph=mg,
                epoch=epoch,
                min_block=state.start_block,
            )
            deadline = state.start_block + self.max_wait_blocks
            for rec in onchain:
                if rec.block >= deadline:
                    break
                if rec.uid in state.commitments:
                    continue
                state.commitments[rec.uid] = rec
                self._persist_commitment(epoch, rec)
                if len(state.commitments) >= self.k:
                    state.closed = True
                    state.close_block = rec.block
                    state.close_reason = "quorum"
                    break

            if not state.closed and now_block >= deadline:
                state.closed = True
                state.close_block = deadline
                state.close_reason = "timeout"

        self._persist_close(epoch, state)
        return sorted(state.commitments.values(), key=lambda c: (c.block, c.uid))

    def is_closed(self, epoch: int, now_block: Optional[int] = None) -> bool:
        state = self._get_epoch(epoch)
        if not state.closed and now_block is not None:
            window_blocks = self.epoch_duration_blocks if self.window_mode == "fixed-window" else self.max_wait_blocks
            deadline_blk = state.start_block + window_blocks
            if self.window_mode == "fixed-window" and state.planned_close_block is not None:
                deadline_blk = max(deadline_blk, int(state.planned_close_block))
            if now_block >= deadline_blk:
                state.closed = True
                state.close_block = deadline_blk
                state.close_reason = "fixed_window" if self.window_mode == "fixed-window" else "timeout"
                self._persist_close(epoch, state)
        return state.closed

    def close_reason(self, epoch: int) -> Optional[str]:
        return self._get_epoch(epoch).close_reason

    def close_block(self, epoch: int) -> Optional[int]:
        return self._get_epoch(epoch).close_block

    def get_commitments(self, epoch: int) -> list[OnChainCommitment]:
        state = self._get_epoch(epoch)
        return sorted(state.commitments.values(), key=lambda c: (c.block, c.uid))

    def close_and_publish(
        self,
        epoch: int,
        *,
        submissions_store: R2SubmissionsStore,
        now_block: Optional[int] = None,
        strict: bool = False,
        rejected: Optional[dict[int, str]] = None,
        max_bytes: Optional[int] = DEFAULT_MAX_SUBMISSION_BYTES,
        download_workers: int = 16,
    ) -> list[LoraRef]:
        """Download committed unencrypted adapters from private R2 submissions store and verify SHA-256.

        Downloads run concurrently on up to ``download_workers`` threads (clamped to
        ``max(1, min(download_workers, len(commitments)))``); results are applied in commitment order.
        """
        state = self._get_epoch(epoch)
        if not self.is_closed(epoch, now_block=now_block):
            raise QuorumError(
                f"Cannot publish epoch {epoch}: not closed yet "
                f"({len(state.commitments)}/{self.k} commitments)"
            )
        if self.download_dir is None or self.public_dir is None:
            raise QuorumError("download_dir and public_dir must be configured on FinneyChainLedger")

        dl_epoch_dir = self.download_dir / f"epoch_{epoch}"
        dl_epoch_dir.mkdir(parents=True, exist_ok=True)
        pub_epoch_dir = self.public_dir / f"epoch_{epoch}"
        pub_epoch_dir.mkdir(parents=True, exist_ok=True)

        published: list[LoraRef] = []
        local_rejected: dict[int, str] = {}

        commitments = self.get_commitments(epoch)
        workers = max(1, min(int(download_workers), len(commitments))) if commitments else 1

        def _fetch_one(rec: OnChainCommitment) -> dict[str, Any]:
            """Download + SHA-256 verify + stage one commitment (no state_db / shared-dict writes)."""
            expected_key = submission_object_key(epoch, rec.uid, rec.hotkey)
            if rec.object_key != expected_key:
                return {
                    "kind": "invalid_object_key",
                    "reason": f"invalid_object_key: expected {expected_key}, got {rec.object_key}",
                }
            raw_path = dl_epoch_dir / f"uid_{rec.uid}_{rec.hotkey}.safetensors"
            try:
                submissions_store.download_submission(
                    expected_key,
                    raw_path,
                    expected_sha256=None,
                    max_bytes=max_bytes,
                )
            except Exception as exc:  # noqa: BLE001 - classified on the main thread
                return {"kind": "download_failed", "exc": exc, "reason": f"download_failed: {exc}"}

            actual_sha = sha256_file(raw_path)
            if not actual_sha.startswith(rec.sha256_prefix):
                return {
                    "kind": "mismatch",
                    "actual_sha": actual_sha,
                    "raw_path": raw_path,
                    "reason": (
                        f"commitment_mismatch: expected prefix {rec.sha256_prefix}, got {actual_sha}"
                    ),
                }

            dest_dir = pub_epoch_dir / f"uid_{rec.uid}"
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            staged_weights = dest_dir / "adapter_model.safetensors"
            shutil.copy2(raw_path, staged_weights)
            try:
                size_bytes: Optional[int] = staged_weights.stat().st_size
            except OSError:
                size_bytes = None
            return {
                "kind": "verified",
                "actual_sha": actual_sha,
                "dest_dir": dest_dir,
                "size_bytes": size_bytes,
            }

        if workers == 1:
            outcomes = [_fetch_one(rec) for rec in commitments]
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="r2-download") as ex:
                futures = [ex.submit(_fetch_one, rec) for rec in commitments]
                outcomes = []
                first_worker_exc: Optional[BaseException] = None
                for fut in futures:
                    try:
                        outcomes.append(fut.result())
                    except BaseException as exc:  # noqa: BLE001 - unexpected worker crash
                        outcomes.append({"kind": "worker_error", "exc": exc})
                        if first_worker_exc is None:
                            first_worker_exc = exc
                if first_worker_exc is not None:
                    raise first_worker_exc

        # Apply outcomes on the main thread in exact commitment order so `published`,
        # `local_rejected`, strict-mode errors and SQLite persistence stay deterministic.
        for rec, out in zip(commitments, outcomes):
            kind = out["kind"]
            if kind == "invalid_object_key":
                reason = out["reason"]
                if strict:
                    raise QuorumError(f"uid={rec.uid} {reason}")
                local_rejected[rec.uid] = reason
                self._persist_verification(epoch, rec, status="rejected", reason=reason)
            elif kind == "download_failed":
                if strict:
                    raise out["exc"]
                local_rejected[rec.uid] = out["reason"]
                self._persist_verification(
                    epoch, rec, status="download_failed", reason=local_rejected[rec.uid]
                )
            elif kind == "mismatch":
                reason = out["reason"]
                if strict:
                    raise QuorumError(f"uid={rec.uid} {reason}")
                local_rejected[rec.uid] = reason
                self._persist_verification(
                    epoch, rec, status="rejected", reason=reason, actual_sha256=out["actual_sha"],
                    local_path=out["raw_path"],
                )
            else:
                published.append(
                    LoraRef(uid=rec.uid, epoch=epoch, path=str(out["dest_dir"]), sha256=out["actual_sha"])
                )
                self._persist_verification(
                    epoch, rec, status="verified", actual_sha256=out["actual_sha"],
                    local_path=out["dest_dir"], size_bytes=out["size_bytes"],
                )

        if rejected is not None:
            rejected.update(local_rejected)

        if self.state_db is not None:
            self.state_db.record_epoch_close(epoch, state.close_block, state.close_reason)

        manifest = {
            "epoch": epoch,
            "netuid": self.netuid,
            "channel": self.channel,
            "close_reason": state.close_reason,
            "close_block": state.close_block,
            "published": [
                {"uid": r.uid, "epoch": r.epoch, "path": r.path, "sha256": r.sha256}
                for r in published
            ],
            "rejected": {str(u): r for u, r in sorted(local_rejected.items())},
        }
        (pub_epoch_dir / "published_manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return published

    def build_commit_lora_call(
        self,
        *,
        hotkey_ss58: str,
        epoch: int,
        commitment_hex: str,
        object_key: Optional[str] = None,
        url: Optional[str] = None,
        max_burn_rao: Optional[int] = None,
    ) -> Any:
        """Compose a spec-600 Commitments.set_commitment_to call."""
        target = (object_key or url or "").strip()
        if not target:
            raise ValueError("Provide object_key (private R2 key) for the on-chain commitment")
        info = encode_commitment_payload(epoch, commitment_hex, target)
        if max_burn_rao is None:
            burn_info = self.fetch_commit_burn_config()
            max_burn_rao = int(burn_info.burn_rao * 1.25) + 10_000_000
        return self.substrate.compose_call(
            call_module="Commitments",
            call_function="set_commitment_to",
            call_params={
                "netuid": self.netuid,
                "mecid": self.mecid,
                "channel": self.channel,
                "hotkey": hotkey_ss58,
                "info": info,
                "max_burn": int(max_burn_rao),
            },
        )

    def commit_lora(
        self,
        *,
        keypair: Any,
        hotkey_ss58: str,
        epoch: int,
        commitment_hex: str,
        object_key: Optional[str] = None,
        url: Optional[str] = None,
        max_burn_rao: Optional[int] = None,
        dry_run: bool = False,
        wait_for_inclusion: bool = True,
        wait_for_finalization: bool = False,
    ) -> dict[str, Any]:
        """Submit (or dry-run compose) an on-chain SHA-256 submission commitment on SN3 finney."""
        call = self.build_commit_lora_call(
            hotkey_ss58=hotkey_ss58,
            epoch=epoch,
            commitment_hex=commitment_hex,
            object_key=object_key,
            url=url,
            max_burn_rao=max_burn_rao,
        )
        encoded_hex = call.encode().to_hex() if hasattr(call, "encode") else ""
        if dry_run:
            return {
                "dry_run": True,
                "pallet": "Commitments",
                "call": "set_commitment_to",
                "netuid": self.netuid,
                "mecid": self.mecid,
                "channel": self.channel,
                "epoch": epoch,
                "encoded_call_hex": encoded_hex,
            }
        extrinsic = self.substrate.create_signed_extrinsic(call=call, keypair=keypair)
        receipt = self.substrate.submit_extrinsic(
            extrinsic,
            wait_for_inclusion=wait_for_inclusion,
            wait_for_finalization=wait_for_finalization,
        )
        return {
            "dry_run": False,
            "extrinsic_hash": receipt.extrinsic_hash,
            "block_hash": receipt.block_hash,
            "is_success": bool(receipt.is_success),
            "error_message": getattr(receipt, "error_message", None),
        }

    def build_set_weights_call(
        self,
        lcb_scores: dict[int, float],
        *,
        gain_scale: float = 1.0,
        burn_uid: int = BURN_UID,
        version_key: int = 1,
        use_mechanism_weights: bool = False,
    ) -> tuple[Any, list[int], list[int]]:
        """Compose a spec-600 SubtensorModule.set_weights (or set_mechanism_weights) call."""
        dests, weights = scores_to_u16_weights(
            lcb_scores,
            burn_uid=burn_uid,
            gain_scale=gain_scale,
        )
        if use_mechanism_weights:
            call = self.substrate.compose_call(
                call_module="SubtensorModule",
                call_function="set_mechanism_weights",
                call_params={
                    "netuid": self.netuid,
                    "mecid": self.mecid,
                    "dests": dests,
                    "weights": weights,
                    "version_key": int(version_key),
                },
            )
        else:
            call = self.substrate.compose_call(
                call_module="SubtensorModule",
                call_function="set_weights",
                call_params={
                    "netuid": self.netuid,
                    "dests": dests,
                    "weights": weights,
                    "version_key": int(version_key),
                },
            )
        return call, dests, weights

    def effective_version_key(self, version_key: int) -> int:
        """Raise version_key to the subnet's on-chain WeightsVersionKey when it is lower.

        The chain rejects set_weights with version_key < WeightsVersionKey at pool validation
        (Invalid Transaction, Custom error: 255 = BadRequest).
        """
        try:
            onchain = int(self.substrate.query("SubtensorModule", "WeightsVersionKey", [self.netuid]).value or 0)
        except Exception:  # noqa: BLE001
            return int(version_key)
        if onchain > int(version_key):
            print(
                f"[validator] version_key {int(version_key)} < on-chain WeightsVersionKey {onchain}; using {onchain}",
                file=sys.stderr,
                flush=True,
            )
            return onchain
        return int(version_key)

    def weights_rate_limit_wait_blocks(self, hotkey_ss58: str) -> tuple[int, int]:
        """Return (blocks_to_wait, earliest_block) before hotkey may set weights again (0 if allowed)."""
        try:
            uid = self.substrate.query("SubtensorModule", "Uids", [self.netuid, hotkey_ss58]).value
            if uid is None:
                return 0, 0
            last = int(self.substrate.query("SubtensorModule", "LastUpdate", [self.netuid]).value[int(uid)])
            limit = int(self.substrate.query("SubtensorModule", "WeightsSetRateLimit", [self.netuid]).value or 0)
            now = int(self.substrate.get_block_number(None))
        except Exception:  # noqa: BLE001
            return 0, 0
        if last == 0:
            return 0, 0
        earliest = last + limit
        return max(0, earliest - now), earliest

    def set_epoch_weights(
        self,
        *,
        keypair: Any,
        lcb_scores: dict[int, float],
        gain_scale: float = 1.0,
        burn_uid: int = BURN_UID,
        version_key: int = 1,
        use_mechanism_weights: bool = False,
        dry_run: bool = False,
        wait_for_inclusion: bool = True,
        wait_for_finalization: bool = False,
        epoch: Optional[int] = None,
        hotkeys_by_uid: Optional[dict[int, str]] = None,
    ) -> dict[str, Any]:
        """Submit (or dry-run compose) Pure LOO + LCB weights with surplus burned to UID 0.

        When a state_db is attached and `epoch` is given, the per-UID u16 weights and the
        submission outcome (tx_hash, submitted_block, status, error) are persisted to
        scores_and_weights.
        """
        version_key = self.effective_version_key(version_key)
        call, dests, weights = self.build_set_weights_call(
            lcb_scores,
            gain_scale=gain_scale,
            burn_uid=burn_uid,
            version_key=version_key,
            use_mechanism_weights=use_mechanism_weights,
        )
        encoded_hex = call.encode().to_hex() if hasattr(call, "encode") else ""
        if dry_run:
            return {
                "dry_run": True,
                "pallet": "SubtensorModule",
                "call": "set_mechanism_weights" if use_mechanism_weights else "set_weights",
                "netuid": self.netuid,
                "mecid": self.mecid,
                "dests": dests,
                "weights": weights,
                "burn_uid": burn_uid,
                "encoded_call_hex": encoded_hex,
            }
        try:
            extrinsic = self.substrate.create_signed_extrinsic(call=call, keypair=keypair)
            receipt = self.substrate.submit_extrinsic(
                extrinsic,
                wait_for_inclusion=wait_for_inclusion,
                wait_for_finalization=wait_for_finalization,
            )
        except Exception as exc:
            self._persist_weights_outcome(
                epoch, dests, weights, tx_hash=None, submitted_block=None,
                status="failed", error=f"{type(exc).__name__}: {exc}", hotkeys_by_uid=hotkeys_by_uid,
            )
            raise
        ok = bool(receipt.is_success)
        err = getattr(receipt, "error_message", None)
        submitted_block: Optional[int] = None
        block_hash = getattr(receipt, "block_hash", None)
        if block_hash:
            try:
                submitted_block = int(self.substrate.get_block_number(block_hash))
            except Exception:
                submitted_block = None
        if submitted_block is None:
            try:
                submitted_block = self.current_block()
            except Exception:
                submitted_block = None
        tx_hash = receipt.extrinsic_hash
        self._persist_weights_outcome(
            epoch, dests, weights,
            tx_hash=None if tx_hash is None else str(tx_hash),
            submitted_block=submitted_block,
            status="submitted" if ok else "failed",
            error=None if ok else (str(err) if err else "extrinsic failed"),
            hotkeys_by_uid=hotkeys_by_uid,
        )
        return {
            "dry_run": False,
            "dests": dests,
            "weights": weights,
            "extrinsic_hash": receipt.extrinsic_hash,
            "block_hash": receipt.block_hash,
            "is_success": ok,
            "error_message": err,
        }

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
        epoch: Optional[int] = None,
        window_epochs: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """Submit pre-normalized (e.g. rolling 10-epoch average) weights to finney."""
        version_key = self.effective_version_key(version_key)
        dests, weights = weights_to_u16(normalized_weights, burn_uid=burn_uid)
        if use_mechanism_weights:
            call = self.substrate.compose_call(
                call_module="SubtensorModule",
                call_function="set_mechanism_weights",
                call_params={
                    "netuid": self.netuid,
                    "mecid": self.mecid,
                    "dests": dests,
                    "weights": weights,
                    "version_key": int(version_key),
                },
            )
        else:
            call = self.substrate.compose_call(
                call_module="SubtensorModule",
                call_function="set_weights",
                call_params={
                    "netuid": self.netuid,
                    "dests": dests,
                    "weights": weights,
                    "version_key": int(version_key),
                },
            )
        encoded_hex = call.encode().to_hex() if hasattr(call, "encode") else ""
        w_start = int(window_epochs[0]) if window_epochs else int(epoch or 0)
        w_end = int(window_epochs[-1]) if window_epochs else int(epoch or 0)
        w_size = len(window_epochs) if window_epochs else 1

        if dry_run:
            if self.state_db is not None and epoch is not None:
                self.state_db.record_weight_submission(
                    epoch=int(epoch),
                    window_start_epoch=w_start,
                    window_end_epoch=w_end,
                    window_size=w_size,
                    normalized_weights=normalized_weights,
                    dests=dests,
                    weights_u16=weights,
                    status="dry_run",
                )
            return {
                "dry_run": True,
                "pallet": "SubtensorModule",
                "call": "set_mechanism_weights" if use_mechanism_weights else "set_weights",
                "netuid": self.netuid,
                "mecid": self.mecid,
                "dests": dests,
                "weights": weights,
                "burn_uid": burn_uid,
                "encoded_call_hex": encoded_hex,
                "window_epochs": window_epochs or [],
            }

        try:
            extrinsic = self.substrate.create_signed_extrinsic(call=call, keypair=keypair)
            receipt = self.substrate.submit_extrinsic(
                extrinsic,
                wait_for_inclusion=wait_for_inclusion,
                wait_for_finalization=wait_for_finalization,
            )
        except Exception as exc:
            if self.state_db is not None and epoch is not None:
                self.state_db.record_weight_submission(
                    epoch=int(epoch),
                    window_start_epoch=w_start,
                    window_end_epoch=w_end,
                    window_size=w_size,
                    normalized_weights=normalized_weights,
                    dests=dests,
                    weights_u16=weights,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise

        ok = bool(receipt.is_success)
        err = getattr(receipt, "error_message", None)
        submitted_block: Optional[int] = None
        block_hash = getattr(receipt, "block_hash", None)
        if block_hash:
            try:
                submitted_block = int(self.substrate.get_block_number(block_hash))
            except Exception:
                submitted_block = None
        if submitted_block is None:
            try:
                submitted_block = self.current_block()
            except Exception:
                submitted_block = None
        tx_hash = None if receipt.extrinsic_hash is None else str(receipt.extrinsic_hash)
        if self.state_db is not None and epoch is not None:
            self.state_db.record_weight_submission(
                epoch=int(epoch),
                window_start_epoch=w_start,
                window_end_epoch=w_end,
                window_size=w_size,
                normalized_weights=normalized_weights,
                dests=dests,
                weights_u16=weights,
                status="submitted" if ok else "failed",
                tx_hash=tx_hash,
                submitted_block=submitted_block,
                error=None if ok else (str(err) if err else "extrinsic failed"),
            )
            for uid, w in zip(dests, weights):
                self.state_db.upsert_score(
                    int(epoch),
                    int(uid),
                    weight_u16=int(w),
                    tx_hash=tx_hash,
                    submitted_block=submitted_block,
                    status="submitted" if ok else "failed",
                    error=None if ok else (str(err) if err else "extrinsic failed"),
                    clear_error=ok,
                )
        return {
            "dry_run": False,
            "dests": dests,
            "weights": weights,
            "extrinsic_hash": receipt.extrinsic_hash,
            "block_hash": receipt.block_hash,
            "is_success": ok,
            "error_message": err,
            "window_epochs": window_epochs or [],
        }

    def _persist_weights_outcome(
        self,
        epoch: Optional[int],
        dests: list[int],
        weights: list[int],
        *,
        tx_hash: Optional[str],
        submitted_block: Optional[int],
        status: str,
        error: Optional[str],
        hotkeys_by_uid: Optional[dict[int, str]] = None,
    ) -> None:
        if self.state_db is None or epoch is None:
            return
        hk = hotkeys_by_uid or {}
        for uid, w in zip(dests, weights):
            self.state_db.upsert_score(
                int(epoch),
                int(uid),
                hotkey=hk.get(int(uid)),
                weight_u16=int(w),
                tx_hash=tx_hash,
                submitted_block=submitted_block,
                status=status,
                error=error,
                clear_error=(status == "submitted"),
            )
        if status == "submitted":
            self.state_db.update_epoch(int(epoch), status="published")


def derive_eval_seed(netuid: int, epoch: int, block_number: int, block_hash: str) -> int:
    """Chain-anchored eval-set seed.

    ``int.from_bytes(sha256(f"teutonic-m1-eval:{netuid}:{epoch}:{block_number}:{block_hash.lower()}")[:8], "big")``.

    ``block_number`` is normally the epoch ``close_block`` (after the commit cutoff), so no miner
    can know the eval set before locking their commitment on-chain.
    """
    bh = str(block_hash).strip().lower()
    msg = f"teutonic-m1-eval:{int(netuid)}:{int(epoch)}:{int(block_number)}:{bh}"
    return int.from_bytes(hashlib.sha256(msg.encode("utf-8")).digest()[:8], "big")
