"""Keep published epoch history on the live dashboard when the state DB lacks it.

The dashboard JSON is rebuilt from the validator state DB on every publish. If that DB
is rebuilt or restored without the older miner_submissions / eval_jobs rows (as happened
on 2026-12-22 after the eval pod was lost), past epochs would be republished with no
submissions and no coalition loss.

This guard keeps a local archive of the history rows of finalized epochs
(mech1-dashboard-history.json next to the local dashboard copy). On each publish:

* finalized epochs whose DB submission rows are present refresh their archive entry;
* finalized epochs whose DB has no submission rows, while the archive (or, failing that,
  the public records published/epoch_NNNN/eval_results.json and per_doc_losses.json) has
  them, are filled from that record;
* if the new payload would drop history rows that the previously published dashboard had,
  the upload is skipped (the previous dashboard stays up) and a warning is logged.

Nothing here raises into the validator: any unexpected error leaves the payload as built.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, Union

ARCHIVE_NAME = "mech1-dashboard-history.json"
DEFAULT_PUBLIC_BASE = "https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev"
PUBLIC_RETRY_S = 600.0

EPOCH_FILL_FIELDS = (
    "coalition_loss", "eval_loss_after_same_slice", "eval_sequences", "eval_tokens_count",
    "n_committed", "n_rejected",
)

_lock = threading.Lock()
_public_failed_at: dict[int, float] = {}
_public_cache: dict[int, Optional[dict[str, Any]]] = {}


def _rows_by_epoch(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = {}
    for r in rows or []:
        try:
            out.setdefault(int(r["epoch"]), []).append(r)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _num(v: Any) -> Optional[float]:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _fetch_public(base: str, key: str, timeout: float = 15.0) -> Optional[dict[str, Any]]:
    req = urllib.request.Request(base.rstrip("/") + "/" + key,
                                 headers={"User-Agent": "Mozilla/5.0 teutonic-dashboard"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:  # noqa: BLE001
        return None


def epoch_from_public(epoch: int, base: str, eval_seq_len: Optional[int]) -> Optional[dict[str, Any]]:
    """Rebuild one finalized epoch's dashboard rows from its public R2 records (None if unavailable)."""
    p = f"published/epoch_{int(epoch):04d}"
    er = _fetch_public(base, f"{p}/eval_results.json")
    if not er or not er.get("finalized", True) or not er.get("miners"):
        return None
    pd = _fetch_public(base, f"{p}/per_doc_losses.json") or {}
    cum = pd.get("cumulative") or {}
    coal_arr = cum.get("coalition") or []
    loo_arr = cum.get("loo") or {}
    coal_loss = _num(er.get("coalition_loss"))
    n_docs = len(coal_arr) or None
    history: list[dict[str, Any]] = []
    n_rej = 0
    for m in sorted(er["miners"], key=lambda r: int(r["uid"])):
        uid = int(m["uid"])
        reason = m.get("rejection_reason")
        rejected = (m.get("verification_status") in ("rejected", "download_failed")) or bool(reason)
        n_rej += int(rejected)
        w = _num(m.get("normalized_weight")) or 0.0
        if rejected:
            st = "poison" if reason and ("norm" in reason or "non_finite" in reason) else "screened_out"
        elif w > 0:
            st = "merged"
        else:
            st = "zero_reward"
        loo = _num(m.get("loo_loss"))
        if loo is None and loo_arr.get(str(uid)):
            arr = loo_arr[str(uid)]
            loo = sum(arr) / len(arr)
        history.append({
            "epoch": int(epoch), "uid": uid, "hotkey": m.get("hotkey"),
            "commitment": m.get("lora_sha256"), "block": m.get("commit_block"),
            "status": st, "reject_reason": reason, "individual_loss": None,
            "loo_loss": loo, "coalition_loss": coal_loss, "base_loss": None,
            "delta_vs_base": _num(m.get("raw_delta")), "shapley": None,
            "marginal_lcb": _num(m.get("marginal_lcb")),
            "reward_weight": 0.0 if rejected else w,
            "reward_pct": 0.0 if rejected else 100.0 * w,
            "provisional": False, "projected_merge": None,
            "merged": (not rejected) and w > 0, "rejected": rejected,
            "merge_weight": 0.0 if rejected else w,
            "shadow_merge_weight": None, "shadow_pay_amount": None,
            "lora_sha256": m.get("lora_sha256"), "weight_u16": None,
        })
    fields = {
        "coalition_loss": coal_loss,
        "eval_loss_after_same_slice": coal_loss,
        "eval_sequences": n_docs,
        "eval_tokens_count": (n_docs * eval_seq_len) if (n_docs and eval_seq_len) else n_docs,
        "n_committed": len(history),
        "n_rejected": n_rej,
    }
    return {"history": history, "fields": fields, "source": "public"}


def guard_history(
    payload: dict[str, Any],
    *,
    archive_path: Optional[Union[str, Path]],
    previous_path: Optional[Union[str, Path]] = None,
    public_base: Optional[str] = None,
    eval_seq_len: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], bool]:
    """Return (payload_to_publish, ok_to_publish). Never raises."""
    try:
        with _lock:
            return _guard(payload, archive_path, previous_path, public_base, eval_seq_len, log)
    except Exception as exc:  # noqa: BLE001 - never break publishing on guard bugs
        log(f"[dashboard] WARNING: history guard error {type(exc).__name__}: {exc}; publishing as built")
        return payload, True


def _guard(payload, archive_path, previous_path, public_base, eval_seq_len, log):
    if not archive_path:
        return payload, True
    archive_path = Path(archive_path)
    archive = _read_json(archive_path) or {}
    arch_epochs: dict[str, Any] = dict(archive.get("epochs") or {})

    hist_by_e = _rows_by_epoch(payload.get("history") or [])
    filled: list[int] = []
    changed_archive = False

    for er in payload.get("epochs") or []:
        if not er.get("finalized", True):
            continue
        e = int(er["epoch"])
        rows = hist_by_e.get(e, [])
        if rows:
            fields = {k: er.get(k) for k in EPOCH_FILL_FIELDS}
            old = arch_epochs.get(str(e)) or {}
            if old.get("history") != rows or old.get("fields") != fields:
                arch_epochs[str(e)] = {"history": rows, "fields": fields, "source": "db"}
                changed_archive = True
            continue
        # DB has no submission rows for this finalized epoch.
        entry = arch_epochs.get(str(e))
        if not (entry and entry.get("history")) and public_base:
            cached = _public_cache.get(e)
            last_fail = _public_failed_at.get(e)
            if cached:
                entry = cached
            elif last_fail is None or (time.monotonic() - last_fail) > PUBLIC_RETRY_S:
                entry = epoch_from_public(e, public_base, eval_seq_len)
                if entry:
                    _public_cache[e] = entry
                else:
                    _public_failed_at[e] = time.monotonic()
            if entry and entry.get("history"):
                arch_epochs[str(e)] = entry
                changed_archive = True
        if entry and entry.get("history"):
            hist_by_e[e] = [dict(r) for r in entry["history"]]
            for k, v in (entry.get("fields") or {}).items():
                if k in EPOCH_FILL_FIELDS and v is not None:
                    er[k] = v
            filled.append(e)

    if filled:
        new_hist: list[dict[str, Any]] = []
        for e in sorted(hist_by_e):
            new_hist.extend(sorted(hist_by_e[e], key=lambda r: int(r["uid"])))
        payload["history"] = new_hist
        net = payload.get("network")
        if isinstance(net, dict):
            eps = payload.get("epochs") or []
            net["poison_rejected"] = sum(int(x.get("n_rejected") or 0) for x in eps)
            fin = [x for x in eps if x.get("finalized", True) and x.get("coalition_loss") is not None]
            if fin:
                first = fin[0]["coalition_loss"]
                net["initial_loss"] = first
                latest = net.get("live_coalition_loss")
                if latest is None:
                    latest = fin[-1]["coalition_loss"]
                net["total_delta"] = None if latest is None else latest - first
        log(f"[dashboard] history guard: filled epochs {filled} from archived/published records")

    ok = True
    if previous_path:
        prev = _read_json(Path(previous_path))
        if prev:
            prev_by_e = _rows_by_epoch(prev.get("history") or [])
            now_by_e = _rows_by_epoch(payload.get("history") or [])
            finalized = {int(x["epoch"]) for x in payload.get("epochs") or [] if x.get("finalized", True)}
            lost = sorted(e for e, rows in prev_by_e.items()
                          if rows and e in finalized and len(now_by_e.get(e, [])) < len(rows))
            if lost:
                ok = False
                log(f"[dashboard] WARNING: history guard refused upload: epochs {lost} would lose "
                    f"history rows that the published dashboard has")
    if changed_archive and ok:
        try:
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(archive_path, {"schema_version": 1, "epochs": arch_epochs})
        except Exception as exc:  # noqa: BLE001
            log(f"[dashboard] WARNING: history archive write failed: {type(exc).__name__}: {exc}")
    return payload, ok


def default_public_base() -> Optional[str]:
    return os.environ.get("TEUTONIC_DASHBOARD_PUBLIC_BASE", DEFAULT_PUBLIC_BASE) or None
