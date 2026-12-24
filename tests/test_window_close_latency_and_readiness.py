"""Window close latency (batched ChannelCommitmentOf read) and base-readiness window guarantee."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scalecodec.base import ScaleBytes
from scalecodec.utils.ss58 import ss58_encode

from teutonic_m1.chain.finney import FinneyChainLedger, encode_commitment_payload
from teutonic_m1.storage.state_db import ValidatorStateStore

from test_pipelined_30m_epochs import _FakeLedger
from test_submission_window_drift import DURATION, PREV_CLOSE, _epoch6_closed

NETUID = 3
PREFIX = "0x" + "ab" * 32 + "0300"


class _ScaleObj:
    def __init__(self, value: Any) -> None:
        self.value = value

    def decode(self) -> None:
        return None


_RAW_VALUES: dict[str, dict[str, Any]] = {}  # hex storage value -> decoded CommitmentInfo


class _RuntimeConfig:
    def create_scale_object(self, type_string: str, data: Any = None, metadata: Any = None) -> _ScaleObj:
        # state_queryStorageAt returns hex-encoded SCALE bytes, as the real node does.
        raw = data.data if hasattr(data, "data") else data
        if isinstance(raw, (bytes, bytearray)):
            raw = "0x" + bytes(raw).hex()
        return _ScaleObj(_RAW_VALUES[str(raw)])


class _MetaFn:
    def get_value_type_string(self) -> str:
        return "CommitmentInfo"


class _BatchSubstrate:
    """Minimal substrate mock with prefix key listing + batch storage reads."""

    def __init__(self, hotkeys: dict[int, str], commits: dict[tuple[str, int], dict[str, Any]]) -> None:
        self.hotkeys = hotkeys
        self.commits = commits  # (ss58, channel) -> value
        self.runtime_config = _RuntimeConfig()
        self.metadata = None
        self.serial_queries = 0
        self.batch_calls = 0
        self.fail_batch = False

    def _key(self, hk: str, channel: int) -> str:
        from scalecodec.utils.ss58 import ss58_decode

        raw = bytes.fromhex(ss58_decode(hk))
        return PREFIX + (b"\x00" * 8 + raw + bytes([channel])).hex()

    def create_storage_key(self, module: str, storage: str, params: list[Any]) -> ScaleBytes:
        assert (module, storage) == ("Commitments", "ChannelCommitmentOf")
        return ScaleBytes(PREFIX)

    def get_metadata_storage_function(self, module: str, storage: str) -> _MetaFn:
        return _MetaFn()

    def rpc_request(self, method: str, params: list[Any]) -> dict[str, Any]:
        if self.fail_batch:
            raise RuntimeError("rpc unavailable")
        if method == "state_getKeysPaged":
            return {"result": [self._key(hk, ch) for (hk, ch) in self.commits]}
        if method == "state_queryStorageAt":
            self.batch_calls += 1
            by_key = {self._key(hk, ch): v for (hk, ch), v in self.commits.items()}
            changes = []
            for k in params[0]:
                v = by_key.get(k)
                if v is None:
                    changes.append([k, None])
                    continue
                raw = "0x" + f"{len(_RAW_VALUES) + 1:04x}"
                _RAW_VALUES[raw] = v
                changes.append([k, raw])
            return {"result": [{"changes": changes}]}
        raise AssertionError(method)

    def get_block_number(self, _: Any) -> int:
        return 1000

    def query(self, module: str, storage: str, params: list[Any]) -> Any:
        class _V:
            def __init__(self, v: Any) -> None:
                self.value = v

        if (module, storage) == ("Commitments", "ChannelCommitmentOf"):
            self.serial_queries += 1
            return _V(self.commits.get((str(params[1]), int(params[2]))))
        return _V(None)

    def query_map(self, module: str, storage: str, params: list[Any], page_size: int = 256) -> list[Any]:
        class _V:
            def __init__(self, v: Any) -> None:
                self.value = v

        if (module, storage) == ("SubtensorModule", "Keys"):
            return [(_V(u), _V(h)) for u, h in self.hotkeys.items()]
        return []


def _val(epoch: int, block: int, uid: int, hk: str) -> dict[str, Any]:
    key = f"submissions/epoch_{epoch:04d}/uid_{uid:04d}_{hk}.safetensors"
    return {"deposit": 0, "block": block, "info": encode_commitment_payload(epoch, "ab" * 32, key)}


def _ledger_with(sub: _BatchSubstrate) -> FinneyChainLedger:
    led = FinneyChainLedger(netuid=NETUID, channel=1, window_mode="fixed-window", epoch_duration_blocks=DURATION)
    led._substrate = sub
    return led


def _hk(n: int) -> str:
    return ss58_encode(bytes([n]) * 32)


def test_batched_commitment_read_matches_serial_and_uses_one_batch_call() -> None:
    hks = {u: _hk(u) for u in range(1, 6)}
    commits = {
        (hks[1], 1): _val(7, 110, 1, hks[1]),
        (hks[2], 1): _val(7, 105, 2, hks[2]),
        (hks[3], 1): _val(6, 90, 3, hks[3]),  # other epoch
        (hks[4], 2): _val(7, 111, 4, hks[4]),  # other channel
        (_hk(9), 1): _val(7, 112, 9, _hk(9)),  # deregistered hotkey
    }
    sub = _BatchSubstrate(hks, commits)
    led = _ledger_with(sub)
    mg = led.fetch_metagraph()
    batched = led.fetch_channel_commitments(metagraph=mg, epoch=7)
    assert sub.serial_queries == 0 and sub.batch_calls == 1
    assert [(c.uid, c.block) for c in batched] == [(2, 105), (1, 110)]
    serial_entries = led._fetch_channel_commitments_serial(mg)
    assert sorted((u, v["block"]) for u, _, v in serial_entries) == [(1, 110), (2, 105), (3, 90)]


def test_batched_commitment_read_falls_back_to_serial_on_rpc_error() -> None:
    hks = {u: _hk(u) for u in range(1, 4)}
    commits = {(hks[1], 1): _val(7, 110, 1, hks[1]), (hks[3], 1): _val(7, 120, 3, hks[3])}
    sub = _BatchSubstrate(hks, commits)
    sub.fail_batch = True
    led = _ledger_with(sub)
    got = led.fetch_channel_commitments(epoch=7)
    assert [(c.uid, c.block) for c in got] == [(1, 110), (3, 120)]
    assert sub.serial_queries == 3


def test_readiness_guarantee_extends_window_like_epoch_59(tmp_path: Path) -> None:
    led, db = _epoch6_closed(tmp_path)
    led.plan_submission_window(7, current_block=PREV_CLOSE, advertised=True)
    ready = PREV_CLOSE + DURATION - 22  # base published ~22 blocks before the advertised cutoff
    led._now = ready
    led.open_epoch(7)
    before = led.plan_submission_window(7, advertised=False)
    assert before["close_block"] == PREV_CLOSE + DURATION  # old behaviour: only 22 blocks left
    res = led.ensure_ready_submission_window(7)
    assert res is not None and res["applied"] and res["extended"]
    assert res["close_block"] == ready + DURATION
    assert db.get_epoch(7)["close_block"] == ready + DURATION
    assert db.get_window_ready_block(7) == ready
    led._now = PREV_CLOSE + DURATION + 1
    led.poll_commitments(7)
    assert not led.is_closed(7)
    led._now = ready + DURATION
    led.poll_commitments(7)
    assert led.is_closed(7) and led.close_block(7) == ready + DURATION
    db.close()


def test_readiness_guarantee_keeps_window_already_long_enough_and_applies_once(tmp_path: Path) -> None:
    led, db = _epoch6_closed(tmp_path)
    led.plan_submission_window(7, current_block=PREV_CLOSE + 60, advertised=True)  # close = +210
    led._now = PREV_CLOSE + 60  # close (+210) == ready + 150: already satisfied
    led.open_epoch(7)
    res = led.ensure_ready_submission_window(7)
    assert res is not None and res["applied"] and not res["extended"]
    assert res["close_block"] == PREV_CLOSE + 60 + DURATION

    # Restart later: rehydrated ledger must not extend again.
    led2 = _FakeLedger([], k=4, max_wait_blocks=150, window_mode="fixed-window",
                       epoch_duration_blocks=DURATION, state_db=db)
    led2._now = PREV_CLOSE + 150
    led2.open_epoch(7)
    again = led2.ensure_ready_submission_window(7)
    assert again is not None and again["already_applied"] and not again["applied"]
    assert db.get_epoch(7)["close_block"] == PREV_CLOSE + 60 + DURATION
    db.close()


def test_state_db_migrates_window_ready_block(tmp_path: Path) -> None:
    db = ValidatorStateStore(tmp_path / "s.db")
    db.ensure_epoch(3, status="open")
    assert db.get_window_ready_block(3) is None
    db.set_window_ready_block(3, 123)
    db.set_window_ready_block(3, 456)
    assert db.get_window_ready_block(3) == 123
    db.close()
    db = ValidatorStateStore(tmp_path / "s.db")
    assert db.get_window_ready_block(3) == 123
    db.close()
