"""Schema, history persistence, delta math, and R2 publisher for mech1-benchmarks.json."""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Union

SITE_BENCHMARKS_KEY = "mech1-benchmarks.json"
SITE_CACHE_CONTROL = "no-cache, must-revalidate"
SITE_CONTENT_TYPE = "application/json; charset=utf-8"
BENCHMARKS_SCHEMA_VERSION = 1

BENCHMARK_DEFS: dict[str, dict[str, Any]] = {
    "private_ppl": {
        "name": "Private Holdout BPB",
        "short_name": "HOLD-OUT BPB",
        "metric": "bpb",
        "secondary_metric": "ppl",
        "unit": "bpb",
        "higher_is_better": False,
        "description": "Fixed private post-2025 corpus (262K tokens, disjoint from training/eval, never published)",
    },
    "hellaswag": {
        "name": "HellaSwag",
        "short_name": "HELLASWAG",
        "metric": "acc_norm",
        "unit": "pct",
        "higher_is_better": True,
        "description": "Common-sense sentence completion (fixed 1,000-example val subset, acc_norm)",
    },
    "arc_challenge": {
        "name": "ARC-Challenge",
        "short_name": "ARC-CHALLENGE",
        "metric": "acc_norm",
        "unit": "pct",
        "higher_is_better": True,
        "description": "Grade-school science reasoning (full 1,172-example test split, acc_norm)",
    },
    "uncheatable_bpb": {
        "name": "UncheatableEval BPB",
        "short_name": "UNCHEATABLE BPB",
        "metric": "bpb",
        "unit": "bpb",
        "higher_is_better": False,
        "description": "UncheatableEval-2026-10 bits per byte, overall and by domain (all 7,500 docs, official chunking/BOS conventions)",
    },
    "mmlu_5shot": {
        "name": "MMLU (5-shot)",
        "short_name": "MMLU 5-SHOT",
        "metric": "acc",
        "unit": "pct",
        "higher_is_better": True,
        "description": "Broad knowledge across 57 subjects (fixed 1,140-example stratified subset, 20/subject)",
    },
}


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _finite(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def primary_score(bench_key: str, score_entry: Optional[dict[str, Any]]) -> Optional[float]:
    if not isinstance(score_entry, dict):
        return None
    metric = BENCHMARK_DEFS[bench_key]["metric"]
    return _finite(score_entry.get(metric))


def compute_deltas(
    scores: dict[str, Any],
    baseline_scores: Optional[dict[str, Any]],
) -> dict[str, Optional[float]]:
    """Return raw delta (current - baseline) for each benchmark's primary metric."""
    deltas: dict[str, Optional[float]] = {}
    for key in BENCHMARK_DEFS:
        cur = primary_score(key, scores.get(key))
        base = primary_score(key, (baseline_scores or {}).get(key))
        if cur is None or base is None:
            deltas[key] = None
        else:
            deltas[key] = round(cur - base, 6)
    return deltas


def load_history(path: Union[str, Path]) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"baseline": None, "runs": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"baseline": None, "runs": []}
    data.setdefault("baseline", None)
    data.setdefault("runs", [])
    return data


def save_history(path: Union[str, Path], data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def record_baseline(history_path: Union[str, Path], run_entry: dict[str, Any]) -> dict[str, Any]:
    hist = load_history(history_path)
    entry = dict(run_entry)
    entry["is_baseline"] = True
    hist["baseline"] = entry
    # Keep baseline also represented in runs sorted by epoch without duplicates for epoch 0.
    runs = [r for r in hist["runs"] if not (r.get("epoch") == entry.get("epoch") and r.get("is_baseline"))]
    runs.append(entry)
    runs.sort(key=lambda r: (int(r.get("epoch", 0)), str(r.get("scored_at", ""))))
    hist["runs"] = runs
    save_history(history_path, hist)
    return hist


def record_live_run(history_path: Union[str, Path], run_entry: dict[str, Any]) -> dict[str, Any]:
    hist = load_history(history_path)
    entry = dict(run_entry)
    entry["is_baseline"] = False
    # Replace an earlier non-baseline run for the same epoch so history stays one point per epoch.
    runs = [
        r
        for r in hist["runs"]
        if not (int(r.get("epoch", -1)) == int(entry["epoch"]) and not r.get("is_baseline"))
    ]
    runs.append(entry)
    runs.sort(key=lambda r: (int(r.get("epoch", 0)), str(r.get("scored_at", ""))))
    hist["runs"] = runs
    save_history(history_path, hist)
    return hist


def build_benchmarks_payload(
    history_data: dict[str, Any],
    *,
    schedule: str = "2x/day (every 12h during idle submission window)",
    dataset_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the public /mech1-benchmarks.json payload (never includes private holdout text)."""
    baseline = history_data.get("baseline")
    baseline_scores = baseline.get("scores") if isinstance(baseline, dict) else None
    runs = list(history_data.get("runs") or [])
    runs.sort(key=lambda r: (int(r.get("epoch", 0)), str(r.get("scored_at", ""))))

    benchmarks_meta: dict[str, Any] = {}
    for key, spec in BENCHMARK_DEFS.items():
        item = dict(spec)
        if dataset_meta and isinstance(dataset_meta.get(key), dict):
            for k in ("n_samples", "n_tokens", "subset", "source_summary", "sha256"):
                if k in dataset_meta[key]:
                    item[k] = dataset_meta[key][k]
        benchmarks_meta[key] = item

    history_rows: list[dict[str, Any]] = []
    for r in runs:
        scores = r.get("scores") or {}
        history_rows.append(
            {
                "epoch": int(r["epoch"]),
                "checkpoint": r.get("checkpoint"),
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "scored_at": r.get("scored_at"),
                "duration_s": _finite(r.get("duration_s")),
                "scorer": r.get("scorer"),
                "is_baseline": bool(r.get("is_baseline", False)),
                "scores": scores,
                "deltas_vs_baseline": compute_deltas(scores, baseline_scores),
            }
        )

    live_runs = [r for r in history_rows if not r["is_baseline"]]
    latest = live_runs[-1] if live_runs else (history_rows[-1] if history_rows else None)

    baseline_out = None
    if isinstance(baseline, dict):
        b_scores = baseline.get("scores") or {}
        baseline_out = {
            "epoch": int(baseline.get("epoch", 0)),
            "checkpoint": baseline.get("checkpoint"),
            "checkpoint_sha256": baseline.get("checkpoint_sha256"),
            "scored_at": baseline.get("scored_at"),
            "duration_s": _finite(baseline.get("duration_s")),
            "scorer": baseline.get("scorer"),
            "scores": b_scores,
        }

    return {
        "schema_version": BENCHMARKS_SCHEMA_VERSION,
        "mech_id": 1,
        "generated_at": utc_now_iso(),
        "schedule": schedule,
        "monitoring_only": True,
        "benchmarks": benchmarks_meta,
        "baseline": baseline_out,
        "latest": latest,
        "history": history_rows,
    }


def _read_env_file(path: Optional[Union[str, Path]]) -> dict[str, str]:
    vals: dict[str, str] = {}
    if path is None:
        return vals
    p = Path(path)
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


class SiteBenchmarksPublisher:
    """Uploads ONLY `mech1-benchmarks.json` to the teutonic-site R2 bucket."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        region_name: str = "auto",
        s3_client: Any = None,
        key: str = SITE_BENCHMARKS_KEY,
        local_copy: Optional[Union[str, Path]] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        if key.lstrip("/") != SITE_BENCHMARKS_KEY:
            raise ValueError(
                f"benchmarks publisher may only write {SITE_BENCHMARKS_KEY!r}, got {key!r}"
            )
        self.bucket = bucket
        self.key = SITE_BENCHMARKS_KEY
        self.local_copy = Path(local_copy) if local_copy else None
        self._log = log
        self._lock = threading.Lock()
        if s3_client is not None:
            self._s3 = s3_client
        else:
            import boto3
            from botocore.config import Config

            self._s3 = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                region_name=region_name,
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 2, "mode": "standard"},
                    connect_timeout=10,
                    read_timeout=20,
                ),
            )

    @classmethod
    def from_env(
        cls, env_file: Optional[Union[str, Path]] = None, **kw: Any
    ) -> Optional["SiteBenchmarksPublisher"]:
        vals = _read_env_file(env_file)

        def g(name: str, default: str = "") -> str:
            return vals.get(name) or os.environ.get(name) or default

        bucket = g("TEUTONIC_SITE_R2_BUCKET")
        endpoint = g("TEUTONIC_SITE_R2_ENDPOINT")
        acct = g("TEUTONIC_SITE_R2_ACCOUNT_ID")
        if not endpoint and acct:
            endpoint = f"https://{acct}.r2.cloudflarestorage.com"
        ak, sk = g("TEUTONIC_SITE_R2_ACCESS_KEY_ID"), g("TEUTONIC_SITE_R2_SECRET_ACCESS_KEY")
        if not (bucket and endpoint and ak and sk) and "s3_client" not in kw:
            return None
        return cls(
            bucket=bucket,
            endpoint_url=endpoint,
            access_key_id=ak,
            secret_access_key=sk,
            region_name=g("TEUTONIC_SITE_R2_REGION", "auto"),
            **kw,
        )

    def publish(self, payload: dict[str, Any]) -> bool:
        body = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        with self._lock:
            if self.local_copy is not None:
                self.local_copy.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.local_copy.with_suffix(".tmp")
                tmp.write_bytes(body)
                tmp.replace(self.local_copy)
            try:
                self._s3.put_object(
                    Bucket=self.bucket,
                    Key=self.key,
                    Body=body,
                    ContentType=SITE_CONTENT_TYPE,
                    CacheControl=SITE_CACHE_CONTROL,
                )
                return True
            except Exception as exc:  # noqa: BLE001
                self._log(f"[benchmarks] WARNING: {self.key} upload failed: {type(exc).__name__}: {exc}")
                return False
