"""Decaying-sum scoring, weight normalization, and single-signer safety guards.

Implements Sections 8 and 11.1 of docs/ASYNC_STREAM_SPEC.md.
"""

from __future__ import annotations

import datetime as _dt
import fcntl
import logging
import math
import os
import socket
import uuid
from pathlib import Path
from typing import Any, Collection, Mapping, Optional, Sequence

from teutonic_m1.chain.finney import BURN_UID, weights_to_u16
from teutonic_m1.stream.chain import TempoStatus
from teutonic_m1.stream.config import (
    DEFAULT_CUTOVER_GUARD_BLOCKS,
    DEFAULT_PAY_HALF_LIFE_UPDATES,
    DEFAULT_LOOKBACK_HALF_LIVES,
    DEFAULT_SIGNER_LEASE_TTL_SECONDS,
    StreamConfig,
)
from teutonic_m1.stream.r2_stream import StreamR2Publisher
from teutonic_m1.stream.state_db import StreamStateDB

logger = logging.getLogger(__name__)


class SingleSignerError(RuntimeError):
    """Raised when a single-signer safety guard refuses live weight submission."""


def _parse_utc_ts(ts: Any) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = _dt.datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp()


def _utc_now_iso() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


BLOCKS_PER_HOUR = 300.0  # 12 s blocks
PAY_BURN_HALF_LIFE_META = "pay_burn_half_life_blocks"
PAY_BURN_INCREASE_MULT_META = "pay_burn_increase_mult"


def pay_half_life_from_burn(half_life_blocks: float, increase_mult: float) -> int:
    """H_u = round(300 / (half_life_blocks * log2(increase_mult))), at least 1.

    This is the target commits per hour implied by the channel-1 commit-burn config:
    each commit multiplies the burn by increase_mult and the burn halves every
    half_life_blocks, so at the target rate the burn is stationary.
    """
    hl = float(half_life_blocks)
    mult = float(increase_mult)
    if hl <= 0.0 or not math.isfinite(mult) or mult <= 1.0:
        raise ValueError(
            f"invalid burn config for pay half-life: half_life={half_life_blocks}, increase_mult={increase_mult}"
        )
    return max(1, int(round(BLOCKS_PER_HOUR / (hl * math.log2(mult)))))


def resolve_pay_half_life_updates(
    db: Any,
    chain_client: Optional[Any] = None,
    *,
    override: Optional[float] = None,
    burn_config: Optional[Any] = None,
) -> tuple[float, str]:
    """Return (H_u, source).

    Order: explicit override (CLI) -> live Commitments.CommitBurnConfig (stored as
    last known) -> last known stored value -> DEFAULT_PAY_HALF_LIFE_UPDATES.
    """
    if override is not None and float(override) > 0.0:
        return float(override), "override"
    burn = burn_config
    if burn is None and chain_client is not None:
        try:
            burn = chain_client.fetch_commit_burn_config()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pay half-life: live CommitBurnConfig read failed (%s); using last known", exc)
            burn = None
    if burn is not None:
        try:
            h_u = pay_half_life_from_burn(burn.half_life, burn.increase_mult)
            if db is not None:
                try:
                    db.set_meta(PAY_BURN_HALF_LIFE_META, str(int(burn.half_life)))
                    db.set_meta(PAY_BURN_INCREASE_MULT_META, repr(float(burn.increase_mult)))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Pay half-life: could not store last known burn config: %s", exc)
            return float(h_u), "chain"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pay half-life: unusable burn config (%s); using last known", exc)
    if db is not None:
        try:
            hl_raw = db.get_meta(PAY_BURN_HALF_LIFE_META)
            mult_raw = db.get_meta(PAY_BURN_INCREASE_MULT_META)
            if hl_raw is not None and mult_raw is not None:
                return float(pay_half_life_from_burn(float(hl_raw), float(mult_raw))), "last_known"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pay half-life: could not read last known burn config: %s", exc)
    return float(DEFAULT_PAY_HALF_LIFE_UPDATES), "default"


def compute_update_credit(delta_loss: float, se: float = 0.0) -> float:
    """Pay credit for a single update under king-based scoring: max(0, mean_delta - 2 * SE)."""
    d = float(delta_loss)
    s = float(se)
    if not (math.isfinite(d) and math.isfinite(s)):
        return 0.0
    return max(0.0, d - 2.0 * max(0.0, s))


def applied_update_ordinal(seq: int, reset_seqs: Sequence[int] = ()) -> int:
    """Number of applied updates with log seq <= seq.

    Log seqs are contiguous from genesis (seq 0). type: reset entries take a
    seq but are not updates, so they are subtracted and never advance the pay clock.
    """
    s = int(seq)
    return s - sum(1 for r in reset_seqs if int(r) <= s)


def compute_decayed_scores(
    score_rows: Sequence[Mapping[str, Any]],
    *,
    head_seq: Optional[int] = None,
    reset_seqs: Sequence[int] = (),
    pay_half_life_updates: float = DEFAULT_PAY_HALF_LIFE_UPDATES,
    lookback_half_lives: Optional[float] = DEFAULT_LOOKBACK_HALF_LIVES,
    registered_hotkeys: Optional[Mapping[str, int]] = None,
    voided_seqs: Optional[Collection[int]] = None,
    now_ts: Optional[float] = None,  # accepted for compatibility; pay no longer depends on wall-clock time
) -> dict[str, float]:
    """Compute decaying-sum score S_m = sum(credit_i * 2^-(N - n_i)/H_u) per hotkey.

    - credit_i = max(0, mean_delta_i - 2 * SE_i) against update i's king K_i.
    - N is the count of applied updates at the current head (head_seq minus
      reset entries at or before it); n_i is the same count at update i's seq.
    - If head_seq is None, the highest scored seq is used as the head.
    - Sum, not average (Sybil-invariant).
    - Non-improving updates earn 0 credit.
    - Deregistered hotkeys are ignored when registered_hotkeys is provided.
    """
    del now_ts
    if pay_half_life_updates <= 0.0:
        raise ValueError(f"pay_half_life_updates must be > 0, got {pay_half_life_updates}")
    h_u = float(pay_half_life_updates)
    resets = [int(r) for r in reset_seqs]
    if head_seq is None:
        head = max((int(row["seq"]) for row in score_rows), default=0)
    else:
        head = int(head_seq)
    n_now = applied_update_ordinal(head, resets)
    max_age = None if lookback_half_lives is None else float(lookback_half_lives) * h_u

    voided_set = {int(s) for s in voided_seqs} if voided_seqs else set()
    scores: dict[str, float] = {}
    for row in score_rows:
        hk = str(row["hotkey"])
        if registered_hotkeys is not None and hk not in registered_hotkeys:
            continue
        delta = float(row["delta_loss"])
        se = float(row.get("se", 0.0) or 0.0)
        if not math.isfinite(delta) or not math.isfinite(se):
            continue
        seq_i = int(row["seq"])
        if seq_i in voided_set or seq_i > head:
            continue
        if "king_seq" in row and (row["king_seq"] is None or row.get("crowned") is None):
            continue
        age = float(max(0, n_now - applied_update_ordinal(seq_i, resets)))
        if max_age is not None and age > max_age:
            continue
        credit = compute_update_credit(delta, se)
        decay = math.pow(2.0, -age / h_u)
        scores[hk] = scores.get(hk, 0.0) + credit * decay

    return scores


def compute_stream_weights(
    score_rows: Sequence[Mapping[str, Any]],
    hotkey_to_uid: Mapping[str, int],
    *,
    head_seq: Optional[int] = None,
    reset_seqs: Sequence[int] = (),
    pay_half_life_updates: float = DEFAULT_PAY_HALF_LIFE_UPDATES,
    lookback_half_lives: Optional[float] = DEFAULT_LOOKBACK_HALF_LIVES,
    burn_uid: int = BURN_UID,
    voided_seqs: Optional[Collection[int]] = None,
    now_ts: Optional[float] = None,
) -> tuple[dict[str, float], dict[int, float], list[int], list[int]]:
    """Compute (decayed_scores_by_hotkey, normalized_weights_by_uid, dests, weights_u16).

    - P_m = max(S_m, 0.0)
    - If sum(P_k) > 0: w_m = P_m / sum(P_k)
    - Else: normalized_weights={}, dests=[burn_uid], weights_u16=[65535] (100% burn).
    """
    decayed = compute_decayed_scores(
        score_rows,
        head_seq=head_seq,
        reset_seqs=reset_seqs,
        pay_half_life_updates=pay_half_life_updates,
        lookback_half_lives=lookback_half_lives,
        registered_hotkeys=hotkey_to_uid,
        voided_seqs=voided_seqs,
        now_ts=now_ts,
    )

    positives_by_uid: dict[int, float] = {}
    for hk, s_val in decayed.items():
        if s_val > 0.0 and hk in hotkey_to_uid:
            uid = int(hotkey_to_uid[hk])
            if uid == int(burn_uid):
                continue
            positives_by_uid[uid] = positives_by_uid.get(uid, 0.0) + s_val

    total_pos = sum(positives_by_uid.values())
    if total_pos > 0.0:
        normalized = {uid: val / total_pos for uid, val in positives_by_uid.items()}
    else:
        normalized = {}

    dests, weights_u16 = weights_to_u16(normalized, burn_uid=burn_uid)
    return decayed, normalized, dests, weights_u16


def instantaneous_share_vector(
    normalized_weights: Mapping[int, float],
    *,
    burn_uid: int = BURN_UID,
) -> dict[int, float]:
    """Return instantaneous normalized share vector p(b) summing to 1.0 (or {burn_uid: 1.0} if empty)."""
    cleaned: dict[int, float] = {}
    for uid, val in normalized_weights.items():
        v = float(val)
        if math.isfinite(v) and v > 0.0:
            cleaned[int(uid)] = cleaned.get(int(uid), 0.0) + v
    total = sum(cleaned.values())
    if total > 0.0:
        return {uid: val / total for uid, val in cleaned.items()}
    return {int(burn_uid): 1.0}


def compute_window_average_weights(
    accumulated: Mapping[int, float],
    total_blocks: int,
    *,
    fallback_shares: Optional[Mapping[int, float]] = None,
    burn_uid: int = BURN_UID,
) -> tuple[dict[int, float], list[int], list[int]]:
    """Compute (avg_shares_by_uid, dests, weights_u16) from a tempo accumulator."""
    if int(total_blocks) > 0:
        raw: dict[int, float] = {}
        for uid, val in accumulated.items():
            v = float(val) / float(total_blocks)
            if math.isfinite(v) and v > 0.0:
                raw[int(uid)] = raw.get(int(uid), 0.0) + v
        total = sum(raw.values())
        if total > 0.0:
            avg_shares = {uid: val / total for uid, val in raw.items()}
            dests, weights_u16 = weights_to_u16(avg_shares, burn_uid=burn_uid)
            return avg_shares, dests, weights_u16
    avg_shares = instantaneous_share_vector(fallback_shares or {}, burn_uid=burn_uid)
    dests, weights_u16 = weights_to_u16(avg_shares, burn_uid=burn_uid)
    return avg_shares, dests, weights_u16


def build_weights_window_payload(
    window: Mapping[str, Any],
    *,
    netuid: int,
    current_block: int,
    blocks_until_next_epoch: int,
    close_margin_blocks: int,
    burn_uid: int = BURN_UID,
) -> dict[str, Any]:
    """Build the public transparency payload for stream/weights_window.json."""
    accumulated = {int(k): float(v) for k, v in (window.get("accumulated") or {}).items()}
    last_shares = {int(k): float(v) for k, v in (window.get("last_shares") or {}).items()}
    total_blocks = int(window.get("total_blocks", 0))
    avg_shares, dests, weights_u16 = compute_window_average_weights(
        accumulated,
        total_blocks,
        fallback_shares=last_shares,
        burn_uid=burn_uid,
    )
    all_uids = sorted(set(avg_shares.keys()) | set(last_shares.keys()) | set(accumulated.keys()))
    uids_list = [
        {
            "uid": uid,
            "average_share": float(avg_shares.get(uid, 0.0)),
            "instantaneous_share": float(last_shares.get(uid, 0.0)),
            "accumulated_block_share": float(accumulated.get(uid, 0.0)),
        }
        for uid in all_uids
    ]
    uids_list.sort(key=lambda r: (-r["average_share"], r["uid"]))
    tempo_start = int(window["tempo_start_block"])
    tempo_end = int(window["tempo_end_block"])
    submit_target = max(tempo_start, tempo_end - int(close_margin_blocks))
    return {
        "schema_version": 1,
        "updated_at_utc": _utc_now_iso(),
        "netuid": int(netuid),
        "tempo": int(window["tempo"]),
        "tempo_start_block": tempo_start,
        "tempo_end_block": tempo_end,
        "current_block": int(current_block),
        "blocks_until_next_epoch": int(blocks_until_next_epoch),
        "close_margin_blocks": int(close_margin_blocks),
        "submit_target_block": submit_target,
        "blocks_covered": total_blocks,
        "last_accumulated_block": int(window["last_accumulated_block"]),
        "submitted": window.get("submitted_block") is not None,
        "submitted_block": window.get("submitted_block"),
        "submitted_tx_hash": window.get("submitted_tx_hash"),
        "submitted_at_utc": window.get("submitted_at_utc"),
        "average_shares": {str(u): float(v) for u, v in sorted(avg_shares.items())},
        "instantaneous_shares": {str(u): float(v) for u, v in sorted(last_shares.items())},
        "dests": dests,
        "weights_u16": weights_u16,
        "uids": uids_list,
    }


def find_legacy_validator_processes(*, proc_root: Path = Path("/proc"), own_pid: Optional[int] = None) -> list[tuple[int, str]]:
    """Scan /proc for any running teutonic-validator invoking `run-epoch` or `auto-run`."""
    if not proc_root.is_dir():
        return []
    me = os.getpid() if own_pid is None else int(own_pid)
    found: list[tuple[int, str]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        cmdline_path = entry / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p for p in raw.decode("utf-8", errors="ignore").split("\x00") if p]
        joined = " ".join(parts)
        if "teutonic-validator" in joined and ("run-epoch" in parts or "auto-run" in parts):
            found.append((pid, joined))
    return found


class SingleSignerGuard:
    """Enforces all 5 Section 11.1 single-signer safety guards before live weight submission."""

    def __init__(
        self,
        *,
        lock_path: Path,
        hotkey_ss58: str,
        enable_live_weights: bool = False,
        confirm_cutover: bool = False,
        cutover_guard_blocks: int = DEFAULT_CUTOVER_GUARD_BLOCKS,
        force_takeover: bool = False,
        lease_ttl_seconds: float = DEFAULT_SIGNER_LEASE_TTL_SECONDS,
        r2_publisher: Optional[StreamR2Publisher] = None,
        chain_client: Optional[Any] = None,
        proc_root: Path = Path("/proc"),
        instance_id: Optional[str] = None,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.hotkey_ss58 = str(hotkey_ss58)
        self.enable_live_weights = bool(enable_live_weights)
        self.confirm_cutover = bool(confirm_cutover)
        self.cutover_guard_blocks = int(cutover_guard_blocks)
        self.force_takeover = bool(force_takeover)
        self.lease_ttl_seconds = float(lease_ttl_seconds)
        self.r2_publisher = r2_publisher
        self.chain_client = chain_client
        self.proc_root = proc_root
        self.instance_id = instance_id or str(uuid.uuid4())
        self.hostname = socket.gethostname()
        self.started_at_utc = _utc_now_iso()
        self._lock_fd: Optional[int] = None
        self._acquired = False

    def acquire(self) -> None:
        """Run all 5 single-signer safety checks and acquire exclusive lock + R2 lease."""
        if not self.enable_live_weights:
            return

        # 1. Exclusive local file lock (fcntl.flock LOCK_EX | LOCK_NB)
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise SingleSignerError(
                f"Another validator instance holds the signer lock {self.lock_path}"
            ) from exc
        self._lock_fd = fd

        try:
            # 2. Legacy process check (/proc scan for run-epoch / auto-run)
            legacy_procs = find_legacy_validator_processes(proc_root=self.proc_root)
            if legacy_procs:
                details = "; ".join(f"pid={pid}: {cmd}" for pid, cmd in legacy_procs)
                raise SingleSignerError(
                    f"Legacy epoch validator process(es) detected: {details}. "
                    "Stop the old validator before enabling live weights."
                )

            # 3. On-chain LastUpdate recency check
            if self.chain_client is not None and not self.confirm_cutover:
                last_upd = self.chain_client.get_last_update_block(self.hotkey_ss58)
                if last_upd is not None and last_upd > 0:
                    cur_blk = int(self.chain_client.current_block())
                    age_blocks = cur_blk - int(last_upd)
                    if age_blocks < self.cutover_guard_blocks:
                        raise SingleSignerError(
                            f"Hotkey {self.hotkey_ss58} set weights {age_blocks} blocks ago "
                            f"(last_update={last_upd}, current={cur_blk}, guard={self.cutover_guard_blocks}). "
                            "Verify the old validator pod is stopped, then pass --confirm-cutover."
                        )

            # 4. R2 signer lease check
            if self.r2_publisher is not None:
                existing = self.r2_publisher.read_signer_lease()
                if existing and existing.get("instance_id") != self.instance_id:
                    hb_str = existing.get("heartbeat_at_utc") or existing.get("started_at_utc")
                    if hb_str:
                        age_s = _dt.datetime.now(_dt.timezone.utc).timestamp() - _parse_utc_ts(hb_str)
                        if age_s < self.lease_ttl_seconds and not self.force_takeover:
                            raise SingleSignerError(
                                f"Active R2 signer lease held by host={existing.get('hostname')} "
                                f"pid={existing.get('pid')} (age={age_s:.0f}s < {self.lease_ttl_seconds:.0f}s). "
                                "Stop the other validator or pass --force-takeover."
                            )
                self.heartbeat()

            self._acquired = True
        except Exception:
            self.release()
            raise

    def heartbeat(self) -> None:
        """Update R2 signer lease heartbeat."""
        if not self.enable_live_weights or self.r2_publisher is None:
            return
        lease = {
            "instance_id": self.instance_id,
            "hostname": self.hostname,
            "pid": os.getpid(),
            "hotkey": self.hotkey_ss58,
            "started_at_utc": self.started_at_utc,
            "heartbeat_at_utc": _utc_now_iso(),
        }
        self.r2_publisher.write_signer_lease(lease)

    def release(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = None
        self._acquired = False


class StreamWeightSetter:
    """Computes decaying-sum weights from SQLite scores and submits to finney SN3."""

    def __init__(
        self,
        cfg: StreamConfig,
        db: StreamStateDB,
        *,
        chain_client: Optional[Any] = None,
        keypair: Optional[Any] = None,
        signer_guard: Optional[SingleSignerGuard] = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.chain_client = chain_client
        self.keypair = keypair
        self.signer_guard = signer_guard

    def compute_current_weights(
        self,
        hotkey_to_uid: Mapping[str, int],
        *,
        now_ts: Optional[float] = None,
    ) -> tuple[dict[str, float], dict[int, float], list[int], list[int]]:
        rows = self.db.list_scores_with_timestamps()
        head_seq = int(self.db.get_head_seq())
        reset_seqs = self.db.list_reset_seqs()
        voided = set(self.db.list_voided_seqs().keys()) if hasattr(self.db, "list_voided_seqs") else set()
        if voided:
            logger.info("Excluding voided seqs from pay: %s", sorted(voided))
        h_u, h_src = resolve_pay_half_life_updates(
            self.db, self.chain_client, override=self.cfg.pay_half_life_updates
        )
        logger.info("Pay half-life H_u=%g applied updates (source=%s)", h_u, h_src)
        return compute_stream_weights(
            rows,
            hotkey_to_uid,
            head_seq=head_seq,
            reset_seqs=reset_seqs,
            pay_half_life_updates=h_u,
            lookback_half_lives=self.cfg.lookback_half_lives,
            burn_uid=self.cfg.burn_uid,
            voided_seqs=voided,
            now_ts=now_ts,
        )

    def submit_once(
        self,
        *,
        hotkey_to_uid: Optional[Mapping[str, int]] = None,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Compute and submit (or dry-run) weights once, persisting the attempt in SQLite."""
        if hotkey_to_uid is None:
            if self.chain_client is None:
                raise RuntimeError("No hotkey_to_uid or chain_client provided")
            mg = self.chain_client.fetch_metagraph(force=True)
            hotkey_to_uid = mg.hotkey_to_uid

        decayed, normalized, dests, weights_u16 = self.compute_current_weights(
            hotkey_to_uid, now_ts=now_ts
        )

        dry_run = not self.cfg.enable_live_weights
        if not dry_run and self.signer_guard is not None:
            self.signer_guard.heartbeat()

        cur_block: Optional[int] = None
        if self.chain_client is not None:
            try:
                cur_block = int(self.chain_client.current_block())
            except Exception:  # noqa: BLE001
                cur_block = None

        if dry_run or self.chain_client is None or self.keypair is None:
            self.db.record_weight_submission(
                block_number=cur_block,
                tx_hash=None,
                is_success=True,
                dry_run=True,
                dests=dests,
                weights_u16=weights_u16,
                scores=decayed,
            )
            return {
                "dry_run": True,
                "is_success": True,
                "dests": dests,
                "weights_u16": weights_u16,
                "normalized_weights": normalized,
                "decayed_scores": decayed,
            }

        # Check rate limit before submitting live
        wait_blocks, earliest_block = self.chain_client.weights_rate_limit_wait_blocks(
            self.keypair.ss58_address
        )
        if wait_blocks > 0:
            logger.info(
                "Skipping set_weights: rate-limited for %d more blocks (earliest=%d)",
                wait_blocks,
                earliest_block,
            )
            return {
                "dry_run": False,
                "skipped_rate_limit": True,
                "wait_blocks": wait_blocks,
                "earliest_block": earliest_block,
                "dests": dests,
                "weights_u16": weights_u16,
            }

        try:
            res = self.chain_client.set_normalized_weights(
                keypair=self.keypair,
                normalized_weights=normalized,
                burn_uid=self.cfg.burn_uid,
                version_key=self.cfg.version_key,
                use_mechanism_weights=self.cfg.use_mechanism_weights,
                dry_run=False,
            )
            self.db.record_weight_submission(
                block_number=cur_block,
                tx_hash=res.get("extrinsic_hash"),
                is_success=bool(res.get("is_success", False)),
                dry_run=False,
                dests=res.get("dests", dests),
                weights_u16=res.get("weights", weights_u16),
                scores=decayed,
                error=res.get("error_message"),
            )
            return res
        except Exception as exc:  # noqa: BLE001
            self.db.record_weight_submission(
                block_number=cur_block,
                tx_hash=None,
                is_success=False,
                dry_run=False,
                dests=dests,
                weights_u16=weights_u16,
                scores=decayed,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise

    def accumulate_once(
        self,
        *,
        hotkey_to_uid: Optional[Mapping[str, int]] = None,
        tempo_status: Optional[TempoStatus] = None,
        now_ts: Optional[float] = None,
    ) -> tuple[dict[str, Any], TempoStatus, dict[str, float]]:
        """Compute instantaneous share vector p(b) and accumulate into the persisted tempo window."""
        if hotkey_to_uid is None:
            if self.chain_client is None:
                raise RuntimeError("No hotkey_to_uid or chain_client provided")
            mg = self.chain_client.fetch_metagraph()
            hotkey_to_uid = mg.hotkey_to_uid
        if tempo_status is None:
            if self.chain_client is None:
                raise RuntimeError("No tempo_status or chain_client provided")
            tempo_status = self.chain_client.fetch_tempo_status()

        decayed, normalized, _dests, _weights_u16 = self.compute_current_weights(
            hotkey_to_uid, now_ts=now_ts
        )
        p_now = instantaneous_share_vector(normalized, burn_uid=self.cfg.burn_uid)
        window = self.db.accumulate_weight_window(
            tempo_start_block=tempo_status.last_epoch_block,
            tempo_end_block=tempo_status.next_epoch_block,
            tempo=tempo_status.tempo,
            current_block=tempo_status.current_block,
            current_shares=p_now,
        )
        return window, tempo_status, decayed

    def should_submit_for_tempo(
        self,
        window: Mapping[str, Any],
        tempo_status: TempoStatus,
    ) -> bool:
        """True iff weights have not been submitted this tempo and close is within margin."""
        if window.get("submitted_block") is not None:
            return False
        if int(tempo_status.tempo) <= 0:
            return False
        return int(tempo_status.blocks_until_next_epoch) <= int(self.cfg.weights_close_margin_blocks)

    def step_tempo_weights(
        self,
        *,
        hotkey_to_uid: Optional[Mapping[str, int]] = None,
        tempo_status: Optional[TempoStatus] = None,
        r2_publisher: Optional[StreamR2Publisher] = None,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Accumulate current block interval, publish transparency window, and submit near tempo close."""
        window, ts, decayed = self.accumulate_once(
            hotkey_to_uid=hotkey_to_uid,
            tempo_status=tempo_status,
            now_ts=now_ts,
        )
        payload = build_weights_window_payload(
            window,
            netuid=self.cfg.netuid,
            current_block=ts.current_block,
            blocks_until_next_epoch=ts.blocks_until_next_epoch,
            close_margin_blocks=self.cfg.weights_close_margin_blocks,
            burn_uid=self.cfg.burn_uid,
        )
        if r2_publisher is not None:
            try:
                r2_publisher.publish_weights_window(payload)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to publish stream/weights_window.json: %s", exc)

        if not self.should_submit_for_tempo(window, ts):
            # Late fallback: if the main loop stalled through the close margin of the
            # previous tempo (e.g. a long dense apply), that window rolled over without
            # a submission. Submit its block-weighted average now instead of skipping it.
            prev = None
            if int(ts.tempo) > 0:
                prev = self.db.get_weight_window(int(ts.last_epoch_block) - int(ts.tempo))
            if (
                prev is not None
                and prev.get("submitted_block") is None
                and int(prev.get("total_blocks") or 0) > 0
            ):
                logger.warning(
                    "Previous tempo window %s missed its close margin; submitting it late at block %d",
                    prev.get("tempo_start_block"),
                    ts.current_block,
                )
                window = prev
            else:
                reason = "already_submitted" if window.get("submitted_block") is not None else "not_due"
                return {
                    "submitted": False,
                    "reason": reason,
                    "window": window,
                    "window_payload": payload,
                    "tempo_status": ts,
                }

        avg_shares, dests, weights_u16 = compute_window_average_weights(
            window["accumulated"],
            window["total_blocks"],
            fallback_shares=window["last_shares"],
            burn_uid=self.cfg.burn_uid,
        )
        dry_run = not self.cfg.enable_live_weights
        if not dry_run and self.signer_guard is not None:
            self.signer_guard.heartbeat()

        if dry_run or self.chain_client is None or self.keypair is None:
            self.db.record_weight_submission(
                block_number=ts.current_block,
                tx_hash=None,
                is_success=True,
                dry_run=True,
                dests=dests,
                weights_u16=weights_u16,
                scores=decayed,
            )
            self.db.mark_weight_window_submitted(
                tempo_start_block=int(window["tempo_start_block"]),
                submitted_block=ts.current_block,
                tx_hash=None,
            )
            window = self.db.get_weight_window(int(window["tempo_start_block"])) or window
            payload = build_weights_window_payload(
                window,
                netuid=self.cfg.netuid,
                current_block=ts.current_block,
                blocks_until_next_epoch=ts.blocks_until_next_epoch,
                close_margin_blocks=self.cfg.weights_close_margin_blocks,
                burn_uid=self.cfg.burn_uid,
            )
            if r2_publisher is not None:
                try:
                    r2_publisher.publish_weights_window(payload)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to publish stream/weights_window.json: %s", exc)
            return {
                "submitted": True,
                "dry_run": True,
                "is_success": True,
                "dests": dests,
                "weights_u16": weights_u16,
                "normalized_weights": avg_shares,
                "decayed_scores": decayed,
                "window": window,
                "window_payload": payload,
                "tempo_status": ts,
            }

        wait_blocks, earliest_block = self.chain_client.weights_rate_limit_wait_blocks(
            self.keypair.ss58_address
        )
        if wait_blocks > 0:
            logger.info(
                "Deferring tempo set_weights (tempo_start=%d, rem=%d): rate-limited for %d blocks (earliest=%d)",
                ts.last_epoch_block,
                ts.blocks_until_next_epoch,
                wait_blocks,
                earliest_block,
            )
            return {
                "submitted": False,
                "dry_run": False,
                "skipped_rate_limit": True,
                "wait_blocks": wait_blocks,
                "earliest_block": earliest_block,
                "dests": dests,
                "weights_u16": weights_u16,
                "window": window,
                "window_payload": payload,
                "tempo_status": ts,
            }

        try:
            res = self.chain_client.set_normalized_weights(
                keypair=self.keypair,
                normalized_weights=avg_shares,
                burn_uid=self.cfg.burn_uid,
                version_key=self.cfg.version_key,
                use_mechanism_weights=self.cfg.use_mechanism_weights,
                dry_run=False,
            )
            ok = bool(res.get("is_success", False))
            tx_hash = res.get("extrinsic_hash")
            self.db.record_weight_submission(
                block_number=ts.current_block,
                tx_hash=tx_hash,
                is_success=ok,
                dry_run=False,
                dests=res.get("dests", dests),
                weights_u16=res.get("weights", weights_u16),
                scores=decayed,
                error=res.get("error_message"),
            )
            if ok:
                self.db.mark_weight_window_submitted(
                    tempo_start_block=int(window["tempo_start_block"]),
                    submitted_block=ts.current_block,
                    tx_hash=tx_hash,
                )
                window = self.db.get_weight_window(int(window["tempo_start_block"])) or window
                payload = build_weights_window_payload(
                    window,
                    netuid=self.cfg.netuid,
                    current_block=ts.current_block,
                    blocks_until_next_epoch=ts.blocks_until_next_epoch,
                    close_margin_blocks=self.cfg.weights_close_margin_blocks,
                    burn_uid=self.cfg.burn_uid,
                )
                if r2_publisher is not None:
                    try:
                        r2_publisher.publish_weights_window(payload)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to publish stream/weights_window.json: %s", exc)
                logger.info(
                    "Submitted tempo-integrated weights: tempo_start=%d blocks_covered=%d rem=%d tx=%s dests=%s",
                    ts.last_epoch_block,
                    window["total_blocks"],
                    ts.blocks_until_next_epoch,
                    tx_hash,
                    res.get("dests", dests),
                )
            else:
                logger.warning(
                    "Tempo set_weights returned is_success=False (tempo_start=%d, rem=%d, err=%s); will retry",
                    ts.last_epoch_block,
                    ts.blocks_until_next_epoch,
                    res.get("error_message"),
                )
            out = dict(res)
            out["submitted"] = ok
            out["window"] = window
            out["window_payload"] = payload
            out["tempo_status"] = ts
            return out
        except Exception as exc:  # noqa: BLE001
            self.db.record_weight_submission(
                block_number=ts.current_block,
                tx_hash=None,
                is_success=False,
                dry_run=False,
                dests=dests,
                weights_u16=weights_u16,
                scores=decayed,
                error=f"{type(exc).__name__}: {exc}",
            )
            logger.warning(
                "Tempo set_weights failed (tempo_start=%d, rem=%d): %s; continuing accumulation and retrying",
                ts.last_epoch_block,
                ts.blocks_until_next_epoch,
                exc,
            )
            return {
                "submitted": False,
                "dry_run": False,
                "is_success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "window": window,
                "window_payload": payload,
                "tempo_status": ts,
            }
