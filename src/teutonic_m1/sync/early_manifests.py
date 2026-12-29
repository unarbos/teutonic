"""Run 10 early merge manifests: public copies of valid submissions at close, and LOO weights.

Both are published from background threads so the validator never blocks on them, and every
failure is logged and swallowed. Submission files are copied only after the epoch close block,
once the batch has been validated and screened, so nothing is public while miners can still commit.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from teutonic_m1.sync.state_db import utc_now_iso
from teutonic_m1.sync.updates import _lora_scale, _read_safetensors_header

logger = logging.getLogger(__name__)

PUBLIC_DATA_BASE = "https://data.teutonic.ai"
MERGE_FORMULA = (
    "W_next = W_base + sum_i w_i * dW_i, where dW_i = scale_i * (B_i @ A_i) for each LoRA pair "
    "(scale_i = lora_alpha / r from the file metadata, else 1.0; transposed for embedding pairs) "
    "plus the file's direct BF16 deltas on small parameters. Accumulate in FP32 and cast once to BF16."
)
AUTHORITATIVE_NOTE = (
    "Provisional until the epoch is published. If the candidate fails the commit check or the epoch "
    "holds the base, the final epoch_XXXX.json (and the published checkpoint) is authoritative; "
    "this file is rewritten with status=hold and all weights 0 in that case."
)
UPLOAD_WORKERS = 4


def epoch_dir_key(run_id: str, epoch: int) -> str:
    return f"sync/{run_id}/epochs/epoch_{int(epoch):04d}"


def provisional_key(run_id: str, epoch: int) -> str:
    return f"{epoch_dir_key(run_id, epoch)}_provisional.json"


def weights_key(run_id: str, epoch: int) -> str:
    return f"{epoch_dir_key(run_id, epoch)}_weights.json"


def public_submission_key(run_id: str, epoch: int, uid: int, sha256_hex: str) -> str:
    return f"{epoch_dir_key(run_id, epoch)}/submissions/{int(uid):04d}_{str(sha256_hex).lower()[:12]}.teu"


def public_url(key: str) -> str:
    return f"{PUBLIC_DATA_BASE}/{key.lstrip('/')}"


def describe_update_file(path: Optional[str]) -> dict[str, Any]:
    """Format and LoRA scale from the safetensors header only (no tensor load)."""
    info: dict[str, Any] = {"format": "lora_safetensors", "scale": None, "lora_alpha": None}
    if not path:
        return info
    try:
        _header, meta = _read_safetensors_header(Path(path))
        scale, alpha = _lora_scale(meta)
        info["lora_alpha"] = alpha
        if scale is not None:
            info["scale"] = float(scale)
            info["scale_rule"] = "lora_alpha_over_r" if alpha is not None else "default_1"
        else:
            info["scale"] = None
            info["scale_rule"] = "per_pair_lora_alpha_over_rank"
        if "r" in meta:
            try:
                info["lora_rank"] = int(meta["r"])
            except ValueError:
                pass
    except Exception as exc:  # noqa: BLE001
        info["scale_error"] = type(exc).__name__
    return info


class EarlyManifestPublisher:
    """Background publisher for one validator. All public methods return immediately."""

    def __init__(
        self,
        *,
        run_id: str,
        work_dir: Path,
        r2_pub: Any,
        db: Any,
        refresh_latest: Optional[Callable[[], None]] = None,
    ) -> None:
        self.run_id = str(run_id)
        self.work_dir = Path(work_dir)
        self.r2_pub = r2_pub
        self.db = db
        self.refresh_latest = refresh_latest
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._holds: dict[int, str] = {}
        self._weights_payloads: dict[int, dict[str, Any]] = {}
        self._threads: list[threading.Thread] = []

    # ---- public hooks (called from the validator thread) ----

    def start_provisional(
        self,
        *,
        epoch: int,
        close_block: int,
        base_checkpoint_prefix: str,
        valid_subs: Sequence[Mapping[str, Any]],
    ) -> None:
        try:
            subs = [dict(s) for s in valid_subs]
            snap_dir = self.work_dir / "early_publish" / f"epoch_{int(epoch):04d}"
            snap_dir.mkdir(parents=True, exist_ok=True)
            for s in subs:
                lp = s.get("local_path")
                if not lp or not Path(lp).is_file():
                    continue
                dst = snap_dir / Path(lp).name
                try:
                    if not dst.exists():
                        os.link(lp, dst)
                except OSError:
                    shutil.copyfile(lp, dst)
                s["_snapshot_path"] = str(dst)
            self._spawn(
                self._publish_provisional,
                int(epoch),
                int(close_block),
                str(base_checkpoint_prefix),
                subs,
                snap_dir,
                name=f"run10-provisional-{epoch}",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Epoch %d provisional manifest setup failed (continuing): %s", epoch, exc)

    def publish_weights(
        self,
        *,
        epoch: int,
        close_block: int,
        base_checkpoint_prefix: str,
        all_subs: Sequence[Mapping[str, Any]],
        weights_by_key: Mapping[tuple[int, int], float],
        hold_reason: Optional[str] = None,
    ) -> None:
        try:
            epoch = int(epoch)
            rows = []
            for s in all_subs:
                k = (int(s["block_number"]), int(s["extrinsic_index"]))
                w = float(weights_by_key.get(k, 0.0))
                status = str(s.get("status") or "")
                if k in weights_by_key:
                    status = "credited" if w > 0.0 else "discarded"
                sha = str(s["sha256_hex"]).lower()
                pub_key = public_submission_key(self.run_id, epoch, int(s["uid"]), sha)
                rows.append(
                    {
                        "uid": int(s["uid"]),
                        "hotkey": str(s["hotkey"]),
                        "sha256": sha,
                        "object_key": str(s["object_key"]),
                        "block_number": k[0],
                        "extrinsic_index": k[1],
                        "in_loo": k in weights_by_key,
                        "status": status,
                        "reject_reason": s.get("reject_reason"),
                        "w": w,
                        "public_url": public_url(pub_key) if k in weights_by_key else None,
                    }
                )
            payload = {
                "schema": "run10_merge_weights_v1",
                "run_id": self.run_id,
                "epoch": epoch,
                "close_block": int(close_block),
                "base_checkpoint_prefix": str(base_checkpoint_prefix).strip("/"),
                "status": "hold" if hold_reason else "loo_complete",
                "hold_reason": hold_reason,
                "merge_formula": MERGE_FORMULA,
                "note": AUTHORITATIVE_NOTE,
                "final_epoch_url": public_url(f"{epoch_dir_key(self.run_id, epoch)}.json"),
                "provisional_manifest_url": public_url(provisional_key(self.run_id, epoch)),
                "submissions": rows,
            }
            if hold_reason:
                for r in rows:
                    r["w"] = 0.0
            with self._lock:
                if epoch in self._holds and not hold_reason:
                    payload["status"] = "hold"
                    payload["hold_reason"] = self._holds[epoch]
                    for r in rows:
                        r["w"] = 0.0
                if hold_reason:
                    self._holds[epoch] = str(hold_reason)
                self._weights_payloads[epoch] = payload
            self._spawn(self._write_weights, epoch, name=f"run10-weights-{epoch}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Epoch %d weights manifest setup failed (continuing): %s", epoch, exc)

    def mark_hold(self, epoch: int, reason: str) -> None:
        """Epoch held after LOO (e.g. nonfinite candidate): rewrite weights with zeros."""
        try:
            epoch = int(epoch)
            with self._lock:
                self._holds[epoch] = str(reason)
                payload = self._weights_payloads.get(epoch)
                if payload is None:
                    return
                payload["status"] = "hold"
                payload["hold_reason"] = str(reason)
                for r in payload["submissions"]:
                    r["w"] = 0.0
            self._spawn(self._write_weights, epoch, name=f"run10-weights-hold-{epoch}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Epoch %d weights hold update failed (continuing): %s", epoch, exc)

    def join(self, timeout: Optional[float] = None) -> None:
        """Test helper: wait for background publishes."""
        for t in list(self._threads):
            t.join(timeout)

    # ---- internals ----

    def _spawn(self, fn: Callable[..., None], *args: Any, name: str) -> None:
        t = threading.Thread(target=self._guard, args=(fn, args), name=name, daemon=True)
        self._threads = [x for x in self._threads if x.is_alive()]
        self._threads.append(t)
        t.start()

    @staticmethod
    def _guard(fn: Callable[..., None], args: tuple[Any, ...]) -> None:
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Early manifest publish failed (continuing): %s", exc)

    def _record_pointer(self, epoch: int, field: str, url: str) -> None:
        try:
            import json

            with self._lock:
                raw = self.db.get_meta("run10_early_manifests")
                cur = json.loads(raw) if raw else {}
                if int(cur.get("epoch", -1)) > int(epoch):
                    return
                if int(cur.get("epoch", -1)) < int(epoch):
                    cur = {"epoch": int(epoch)}
                cur[field] = url
                cur["epoch"] = int(epoch)
                self.db.set_meta("run10_early_manifests", json.dumps(cur))
            if self.refresh_latest is not None:
                self.refresh_latest()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Early manifest pointer update failed (continuing): %s", exc)

    def _publish_provisional(
        self,
        epoch: int,
        close_block: int,
        base_prefix: str,
        subs: list[dict[str, Any]],
        snap_dir: Path,
    ) -> None:
        store = getattr(self.r2_pub, "public_store", None)
        if store is None:
            return
        n = len(subs)
        coeff = (1.0 / n) if n else 0.0
        rows: list[dict[str, Any]] = []

        def _one(s: dict[str, Any]) -> dict[str, Any]:
            sha = str(s["sha256_hex"]).lower()
            key = public_submission_key(self.run_id, epoch, int(s["uid"]), sha)
            src = s.get("_snapshot_path") or s.get("local_path")
            row = {
                "uid": int(s["uid"]),
                "hotkey": str(s["hotkey"]),
                "sha256": sha,
                "object_key": str(s["object_key"]),
                "block_number": int(s["block_number"]),
                "extrinsic_index": int(s["extrinsic_index"]),
                "public_key": key,
                "public_url": None,
                "coefficient": coeff,
                **describe_update_file(src),
            }
            try:
                if not src or not Path(src).is_file():
                    raise FileNotFoundError(f"local submission missing: {src}")
                row["bytes"] = Path(src).stat().st_size
                store.upload_file(
                    src,
                    key,
                    content_type="application/octet-stream",
                    cache_control="public, max-age=31536000, immutable",
                )
                row["public_url"] = public_url(key)
            except Exception as exc:  # noqa: BLE001
                row["copy_error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Epoch %d uid=%d public copy failed: %s", epoch, s["uid"], exc)
            return row

        if subs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=UPLOAD_WORKERS) as pool:
                rows = list(pool.map(_one, subs))
        copied = sum(1 for r in rows if r["public_url"])
        base_prefix = base_prefix.strip("/")
        payload = {
            "schema": "run10_provisional_merge_v1",
            "run_id": self.run_id,
            "epoch": epoch,
            "close_block": close_block,
            "base_checkpoint_prefix": base_prefix,
            "base_checkpoint_manifest_url": public_url(f"{base_prefix}/checkpoint_manifest.json"),
            "published_at_utc": utc_now_iso(),
            "n_valid": n,
            "n_public": copied,
            "provisional_coefficient": coeff,
            "coalition_rule": "fixed_denominator_1_over_n",
            "merge_formula": MERGE_FORMULA,
            "note": (
                "Valid submissions of this epoch, public only after close. Each provisional coefficient is "
                "1/N, the fixed-1/N full coalition that LOO evaluates. Final weights w_i are published in "
                "weights_manifest_url as soon as LOO finishes. The final checkpoint is the source of truth."
            ),
            "weights_manifest_url": public_url(weights_key(self.run_id, epoch)),
            "submissions": rows,
        }
        self.r2_pub.publish_json(provisional_key(self.run_id, epoch), payload)
        logger.warning(
            "Epoch %d provisional manifest published (%d/%d valid submissions public): %s",
            epoch,
            copied,
            n,
            public_url(provisional_key(self.run_id, epoch)),
        )
        self._record_pointer(epoch, "provisional_manifest_url", public_url(provisional_key(self.run_id, epoch)))
        shutil.rmtree(snap_dir, ignore_errors=True)

    def _write_weights(self, epoch: int) -> None:
        if getattr(self.r2_pub, "public_store", None) is None:
            return
        with self._write_lock:
            self._write_weights_locked(epoch)

    def _write_weights_locked(self, epoch: int) -> None:
        with self._lock:
            payload = dict(self._weights_payloads[epoch])
            payload["submissions"] = [dict(r) for r in payload["submissions"]]
            if epoch in self._holds:
                payload["status"] = "hold"
                payload["hold_reason"] = self._holds[epoch]
                for r in payload["submissions"]:
                    r["w"] = 0.0
        payload["published_at_utc"] = utc_now_iso()
        self.r2_pub.publish_json(weights_key(self.run_id, epoch), payload)
        logger.warning(
            "Epoch %d weights manifest published (status=%s): %s",
            epoch,
            payload["status"],
            public_url(weights_key(self.run_id, epoch)),
        )
        self._record_pointer(epoch, "weights_manifest_url", public_url(weights_key(self.run_id, epoch)))
