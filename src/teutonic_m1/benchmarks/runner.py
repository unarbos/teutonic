"""CLI and 2x/day submission-window daemon for SN3 Mechanism 1 holdout benchmarks.

Usage:
  python -m teutonic_m1.benchmarks.runner prepare --holdout-dir /root/holdout
  python -m teutonic_m1.benchmarks.runner run-baseline --holdout-dir /root/holdout \
      --checkpoint /root/holdout/checkpoints/epoch_0000 --site-r2-env /root/.secrets/r2-teutonic-site.env
  python -m teutonic_m1.benchmarks.runner run-live --holdout-dir /root/holdout \
      --site-r2-env /root/.secrets/r2-teutonic-site.env
  python -m teutonic_m1.benchmarks.runner daemon --holdout-dir /root/holdout \
      --site-r2-env /root/.secrets/r2-teutonic-site.env --interval-hours 12
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import requests

from teutonic_m1.benchmarks.datasets import load_pinned_tokenizer, prepare_all_datasets
from teutonic_m1.benchmarks.uncheatable import score_uncheatable
from teutonic_m1.benchmarks.scorer import (
    BenchmarkAbortedError,
    LocalHFMultiGPUScorer,
    VLLMPoolScorer,
    aggregate_mc_scores,
    prepare_mc_requests,
    score_ppl_from_logliks,
)
from teutonic_m1.benchmarks.store import (
    SiteBenchmarksPublisher,
    build_benchmarks_payload,
    load_history,
    record_baseline,
    record_live_run,
    utc_now_iso,
)
from teutonic_m1.dashboard.live import base_checkpoint_sha256

DEFAULT_EVAL_URLS = tuple(f"http://127.0.0.1:{8000 + i}" for i in range(8))
DEFAULT_DASHBOARD_JSON = Path("/root/validator_work/mech1-dashboard.json")
DEFAULT_HOLDOUT_DIR = Path("/root/holdout")
DEFAULT_SITE_R2_ENV = Path("/root/.secrets/r2-teutonic-site.env")

OPEN_WINDOW_STATUSES = frozenset({"open", "collecting", "waiting", "pending"})


def parse_epoch_from_checkpoint_path(path_str: str) -> Optional[int]:
    m = re.search(r"epoch_(\d+)", str(path_str))
    return int(m.group(1)) if m else None


def inspect_submission_window(
    dashboard_json: Path = DEFAULT_DASHBOARD_JSON,
    *,
    min_remaining_blocks: int = 25,
    max_stale_seconds: float = 300.0,
) -> tuple[bool, str, dict[str, Any]]:
    """Read-only check of whether the validator is currently in a safe idle submission window."""
    if not dashboard_json.is_file():
        return False, f"dashboard snapshot missing: {dashboard_json}", {}
    try:
        data = json.loads(dashboard_json.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"failed reading dashboard snapshot: {exc}", {}

    gen_at = data.get("generated_at")
    if isinstance(gen_at, str) and gen_at:
        try:
            ts = _dt.datetime.fromisoformat(gen_at.replace("Z", "+00:00"))
            age_s = (_dt.datetime.now(_dt.timezone.utc) - ts).total_seconds()
            if age_s > max_stale_seconds:
                return False, f"dashboard snapshot stale ({age_s:.0f}s > {max_stale_seconds:.0f}s)", data
        except ValueError:
            pass

    pending = data.get("pending") or {}
    eval_prog = data.get("eval_progress") or {}
    p_status = str(pending.get("status") or "").lower()
    e_status = str(eval_prog.get("status") or "").lower()
    active_workers = int(eval_prog.get("active_workers") or 0)

    if active_workers > 0 or e_status in ("evaluating", "scoring", "preparing", "merging"):
        return False, f"validator eval active (eval_status={e_status}, workers={active_workers})", data

    if p_status not in OPEN_WINDOW_STATUSES:
        return False, f"submission window not open (pending.status={p_status!r})", data

    cur_block = pending.get("current_block")
    close_block = pending.get("close_block") or pending.get("cutoff_block")
    if cur_block is not None and close_block is not None:
        remaining = int(close_block) - int(cur_block)
        if remaining < min_remaining_blocks:
            return (
                False,
                f"window closing soon ({remaining} blocks left < {min_remaining_blocks})",
                data,
            )
        return True, f"window open ({remaining} blocks remaining)", data

    return True, f"window open (status={p_status})", data


def inspect_eval_servers(base_urls: Sequence[str], *, timeout: float = 5.0) -> tuple[bool, str, Optional[str]]:
    """Verify all eval servers are healthy and loaded with the exact same checkpoint root."""
    roots: set[str] = set()
    for u in base_urls:
        try:
            h = requests.get(f"{u.rstrip('/')}/health", timeout=timeout)
            if h.status_code != 200:
                return False, f"{u} /health returned {h.status_code}", None
            m = requests.get(f"{u.rstrip('/')}/v1/models", timeout=timeout)
            m.raise_for_status()
            items = m.json().get("data") or []
            if not items:
                return False, f"{u} /v1/models empty", None
            root = str(items[0].get("root") or "")
            if not root:
                return False, f"{u} missing model root", None
            roots.add(root)
        except Exception as exc:  # noqa: BLE001
            return False, f"{u} unreachable: {exc}", None

    if len(roots) != 1:
        return False, f"eval servers disagree on loaded checkpoint: {sorted(roots)}", None
    return True, "all eval servers healthy and aligned", next(iter(roots))


def add_private_ppl_bpb(entry: dict[str, Any], holdout_dir: Path) -> None:
    """Add bits-per-byte to a private_ppl score from stored NLL and frozen byte count."""
    bp = Path(holdout_dir) / "private_ppl_v1.bytes.json"
    if not bp.is_file():
        return
    try:
        info = json.loads(bp.read_text(encoding="utf-8"))
        n_bytes = int(info["n_scored_bytes"])
        n_tokens = int(entry.get("n_tokens") or 0)
        mean_nll = float(entry["mean_nll"])
    except Exception:  # noqa: BLE001
        return
    if n_bytes <= 0 or n_tokens <= 0:
        return
    entry["n_bytes"] = n_bytes
    entry["bpb"] = round(mean_nll * n_tokens / (math.log(2.0) * n_bytes), 6)


def evaluate_all_benchmarks(
    scorer: Any,
    holdout_dir: Path,
    tokenizer: Any,
    *,
    ppl_batch_size: int = 8,
    mc_batch_size: int = 16,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run all 4 frozen benchmarks using `scorer.score_spans(seqs, starts)`."""
    scores: dict[str, Any] = {}

    # 1. Private held-out perplexity
    t0 = time.monotonic()
    ppl_data = json.loads((holdout_dir / "private_ppl_v1.tokens.json").read_text(encoding="utf-8"))
    ppl_seqs: list[list[int]] = ppl_data["sequences"]
    ppl_starts = [1] * len(ppl_seqs)
    ppl_lls = scorer.score_spans(ppl_seqs, ppl_starts, batch_size=ppl_batch_size)
    scores["private_ppl"] = score_ppl_from_logliks(ppl_seqs, ppl_lls)
    add_private_ppl_bpb(scores["private_ppl"], holdout_dir)
    log(
        f"[benchmarks] private_ppl: ppl={scores['private_ppl']['ppl']:.4f} "
        f"(nll={scores['private_ppl']['mean_nll']:.4f}) in {time.monotonic()-t0:.1f}s"
    )

    def encode_fn(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    # 5. UncheatableEval bits per byte (overall + per domain), if installed
    unc = score_uncheatable(scorer, holdout_dir, batch_size=max(1, ppl_batch_size // 2), log=log)
    if unc is not None:
        scores["uncheatable_bpb"] = unc

    # 2, 3, 4. HellaSwag, ARC-Challenge, MMLU 5-shot
    mc_files = [
        ("hellaswag", holdout_dir / "benchmarks" / "hellaswag_val_1000.json"),
        ("arc_challenge", holdout_dir / "benchmarks" / "arc_challenge_test_full.json"),
        ("mmlu_5shot", holdout_dir / "benchmarks" / "mmlu_5shot_1140.json"),
    ]
    for key, path in mc_files:
        tb = time.monotonic()
        bdata = json.loads(path.read_text(encoding="utf-8"))
        examples = bdata["examples"]
        seqs, starts, idx_map = prepare_mc_requests(examples, encode_fn, max_seq_len=8192)
        lls = scorer.score_spans(seqs, starts, batch_size=mc_batch_size)
        res = aggregate_mc_scores(examples, lls, idx_map)
        scores[key] = res
        log(
            f"[benchmarks] {key}: acc_norm={res['acc_norm']*100:.2f}% acc={res['acc']*100:.2f}% "
            f"(n={res['n']}) in {time.monotonic()-tb:.1f}s"
        )

    return scores


def _publish_history(
    holdout_dir: Path,
    hist: dict[str, Any],
    site_r2_env: Optional[Path],
    *,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    meta_path = holdout_dir / "datasets_meta.json"
    dataset_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    payload = build_benchmarks_payload(hist, dataset_meta=dataset_meta)
    local_json = holdout_dir / "mech1-benchmarks.json"
    local_json.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    if site_r2_env is not None and site_r2_env.is_file():
        pub = SiteBenchmarksPublisher.from_env(site_r2_env, local_copy=local_json, log=log)
        if pub is not None:
            ok = pub.publish(payload)
            log(f"[benchmarks] published mech1-benchmarks.json to R2: ok={ok}")
    return payload


def cmd_run_baseline(args: argparse.Namespace) -> int:
    holdout_dir = Path(args.holdout_dir)
    ckpt_dir = Path(args.checkpoint)
    if not (ckpt_dir / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint config.json missing in {ckpt_dir}")

    tok = load_pinned_tokenizer(ckpt_dir)
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    t0 = time.monotonic()
    print(f"[benchmarks] Loading baseline {ckpt_dir} across GPUs {gpu_ids} (cap {args.max_mem_gib}GiB/GPU)...", flush=True)
    scorer = LocalHFMultiGPUScorer(
        ckpt_dir,
        gpu_ids=gpu_ids,
        max_memory_gib_per_gpu=args.max_mem_gib,
        batch_size=args.mc_batch_size,
    )
    try:
        scores = evaluate_all_benchmarks(
            scorer,
            holdout_dir,
            tok,
            ppl_batch_size=args.ppl_batch_size,
            mc_batch_size=args.mc_batch_size,
        )
    finally:
        scorer.close()

    dur = round(time.monotonic() - t0, 1)
    entry = {
        "epoch": int(args.epoch),
        "checkpoint": ckpt_dir.name,
        "checkpoint_sha256": base_checkpoint_sha256(ckpt_dir),
        "scored_at": utc_now_iso(),
        "duration_s": dur,
        "scorer": f"hf_bf16_gpus_{'_'.join(map(str, gpu_ids))}",
        "scores": scores,
    }
    hist = record_baseline(holdout_dir / "benchmarks_history.json", entry)
    _publish_history(holdout_dir, hist, Path(args.site_r2_env) if args.site_r2_env else None)
    print(f"[benchmarks] Baseline epoch {args.epoch} completed in {dur:.1f}s", flush=True)
    return 0


def cmd_run_live(args: argparse.Namespace) -> int:
    holdout_dir = Path(args.holdout_dir)
    dash_json = Path(args.dashboard_json)
    urls = [u.strip() for u in args.eval_urls.split(",") if u.strip()]

    if not args.skip_window_check:
        ok, msg, _ = inspect_submission_window(
            dash_json,
            min_remaining_blocks=args.min_start_blocks,
        )
        if not ok:
            print(f"[benchmarks] Skipping live run: {msg}", flush=True)
            return 2

    ok_srv, msg_srv, loaded_root = inspect_eval_servers(urls)
    if not ok_srv or not loaded_root:
        print(f"[benchmarks] Eval servers not ready: {msg_srv}", flush=True)
        return 3

    loaded_epoch = parse_epoch_from_checkpoint_path(loaded_root)
    if loaded_epoch is None:
        print(f"[benchmarks] Could not parse epoch from loaded checkpoint {loaded_root}", flush=True)
        return 4

    def abort_check() -> Optional[str]:
        if args.skip_window_check:
            return None
        ok_w, reason_w, _ = inspect_submission_window(
            dash_json,
            min_remaining_blocks=args.min_abort_blocks,
        )
        return None if ok_w else reason_w

    tok = load_pinned_tokenizer(loaded_root)
    t0 = time.monotonic()
    print(f"[benchmarks] Scoring live epoch {loaded_epoch} ({loaded_root}) across {len(urls)} vLLM servers...", flush=True)
    scorer = VLLMPoolScorer(
        urls,
        batch_size=args.mc_batch_size,
        workers_per_url=args.workers_per_url,
        abort_check=abort_check,
    )
    try:
        scores = evaluate_all_benchmarks(
            scorer,
            holdout_dir,
            tok,
            ppl_batch_size=args.ppl_batch_size,
            mc_batch_size=args.mc_batch_size,
        )
    except BenchmarkAbortedError as exc:
        print(f"[benchmarks] ABORTED cleanly to protect validation: {exc}", flush=True)
        return 5
    finally:
        scorer.close()

    dur = round(time.monotonic() - t0, 1)
    entry = {
        "epoch": int(loaded_epoch),
        "checkpoint": Path(loaded_root).name,
        "checkpoint_sha256": base_checkpoint_sha256(loaded_root),
        "scored_at": utc_now_iso(),
        "duration_s": dur,
        "scorer": f"vllm_{len(urls)}x_b300",
        "scores": scores,
    }
    hist = record_live_run(holdout_dir / "benchmarks_history.json", entry)
    _publish_history(holdout_dir, hist, Path(args.site_r2_env) if args.site_r2_env else None)
    print(f"[benchmarks] Live epoch {loaded_epoch} completed in {dur:.1f}s", flush=True)
    return 0


def _hours_since_last_live_run(holdout_dir: Path) -> tuple[float, Optional[int]]:
    hist = load_history(holdout_dir / "benchmarks_history.json")
    live_runs = [r for r in hist.get("runs") or [] if not r.get("is_baseline")]
    if not live_runs:
        return 1e9, None
    last = live_runs[-1]
    scored_at = last.get("scored_at")
    last_epoch = int(last["epoch"]) if "epoch" in last else None
    if not isinstance(scored_at, str):
        return 1e9, last_epoch
    ts = _dt.datetime.fromisoformat(scored_at.replace("Z", "+00:00"))
    hours = (_dt.datetime.now(_dt.timezone.utc) - ts).total_seconds() / 3600.0
    return hours, last_epoch


def cmd_daemon(args: argparse.Namespace) -> int:
    holdout_dir = Path(args.holdout_dir)
    dash_json = Path(args.dashboard_json)
    urls = [u.strip() for u in args.eval_urls.split(",") if u.strip()]
    interval_h = float(args.interval_hours)
    poll_s = float(args.poll_seconds)

    print(
        f"[benchmarks-daemon] started: interval={interval_h}h poll={poll_s}s "
        f"min_start_blocks={args.min_start_blocks} min_abort_blocks={args.min_abort_blocks}",
        flush=True,
    )
    while True:
        try:
            hours, last_epoch = _hours_since_last_live_run(holdout_dir)
            if hours >= interval_h:
                ok_w, msg_w, _ = inspect_submission_window(
                    dash_json,
                    min_remaining_blocks=args.min_start_blocks,
                )
                if ok_w:
                    ok_s, msg_s, loaded_root = inspect_eval_servers(urls)
                    loaded_ep = parse_epoch_from_checkpoint_path(loaded_root or "")
                    if ok_s and loaded_ep is not None and loaded_ep != last_epoch:
                        print(
                            f"[benchmarks-daemon] due ({hours:.2f}h >= {interval_h}h), {msg_w}, "
                            f"starting live run on epoch {loaded_ep}",
                            flush=True,
                        )
                        rc = cmd_run_live(args)
                        print(f"[benchmarks-daemon] run-live exited rc={rc}", flush=True)
                    else:
                        print(
                            f"[benchmarks-daemon] waiting (due={hours:.2f}h, srv={msg_s}, loaded_ep={loaded_ep}, last_ep={last_epoch})",
                            flush=True,
                        )
        except Exception as exc:  # noqa: BLE001
            print(f"[benchmarks-daemon] WARNING: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(poll_s)


def cmd_score_uncheatable_baseline(args: argparse.Namespace) -> int:
    """Score ONLY UncheatableEval on the Epoch 0 baseline via a temporary vLLM server.

    Merges the result into the existing baseline entry without touching its other scores.
    """
    from teutonic_m1.benchmarks.store import save_history
    from teutonic_m1.benchmarks.uncheatable import score_uncheatable

    holdout_dir = Path(args.holdout_dir)
    dash_json = Path(args.dashboard_json)
    if not args.skip_window_check:
        ok, msg, _ = inspect_submission_window(dash_json, min_remaining_blocks=args.min_start_blocks)
        if not ok:
            print(f"[benchmarks] Skipping baseline scoring: {msg}", flush=True)
            return 2
    urls = [u.strip() for u in args.eval_urls.split(",") if u.strip()]

    def abort_check() -> Optional[str]:
        if args.skip_window_check:
            return None
        ok_w, reason_w, _ = inspect_submission_window(dash_json, min_remaining_blocks=args.min_abort_blocks)
        return None if ok_w else reason_w

    t0 = time.monotonic()
    scorer = VLLMPoolScorer(urls, batch_size=args.batch_size, workers_per_url=args.workers_per_url, abort_check=abort_check)
    try:
        res = score_uncheatable(scorer, holdout_dir, batch_size=args.batch_size)
    except BenchmarkAbortedError as exc:
        print(f"[benchmarks] ABORTED cleanly to protect validation: {exc}", flush=True)
        return 5
    finally:
        scorer.close()
    if res is None:
        print("[benchmarks] UncheatableEval dataset not installed", flush=True)
        return 6
    dur = round(time.monotonic() - t0, 1)
    res = dict(res)
    res["duration_s"] = dur
    res["scorer"] = args.scorer_label
    res["scored_at"] = utc_now_iso()
    hist_path = holdout_dir / "benchmarks_history.json"
    hist = load_history(hist_path)
    base = hist.get("baseline")
    if not isinstance(base, dict):
        print("[benchmarks] no baseline entry to merge into", flush=True)
        return 7
    base.setdefault("scores", {})["uncheatable_bpb"] = res
    for r in hist.get("runs") or []:
        if r.get("is_baseline") and int(r.get("epoch", -1)) == int(base.get("epoch", 0)):
            r.setdefault("scores", {})["uncheatable_bpb"] = res
    save_history(hist_path, hist)
    _publish_history(holdout_dir, hist, Path(args.site_r2_env) if args.site_r2_env else None)
    print(f"[benchmarks] baseline uncheatable_bpb={res['bpb']} merged in {dur:.1f}s", flush=True)
    return 0


def cmd_backfill_private_bpb(args: argparse.Namespace) -> int:
    """Add BPB to every stored private_ppl score (baseline + history) from stored NLL."""
    from teutonic_m1.benchmarks.store import save_history

    holdout_dir = Path(args.holdout_dir)
    hist_path = holdout_dir / "benchmarks_history.json"
    hist = load_history(hist_path)
    n = 0
    entries = list(hist.get("runs") or [])
    if isinstance(hist.get("baseline"), dict):
        entries.append(hist["baseline"])
    for e in entries:
        pp = (e.get("scores") or {}).get("private_ppl")
        if isinstance(pp, dict):
            add_private_ppl_bpb(pp, holdout_dir)
            n += 1
            print(f"[benchmarks] epoch {e.get('epoch')} baseline={bool(e.get('is_baseline'))} ppl={pp.get('ppl')} bpb={pp.get('bpb')}")
    save_history(hist_path, hist)
    _publish_history(holdout_dir, hist, Path(args.site_r2_env) if args.site_r2_env else None)
    print(f"[benchmarks] backfilled private BPB on {n} entries")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="SN3 Mechanism 1 holdout benchmark runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Fetch and freeze all 4 benchmark datasets")
    p_prep.add_argument("--holdout-dir", default=str(DEFAULT_HOLDOUT_DIR))
    p_prep.add_argument("--checkpoint", default=None, help="Optional local checkpoint dir for tokenizer")
    p_prep.add_argument("--force", action="store_true")

    p_base = sub.add_parser("run-baseline", help="One-off Epoch 0 baseline via multi-GPU HF scorer")
    p_base.add_argument("--holdout-dir", default=str(DEFAULT_HOLDOUT_DIR))
    p_base.add_argument("--checkpoint", required=True)
    p_base.add_argument("--epoch", type=int, default=0)
    p_base.add_argument("--gpus", default="1,2,3,4,5,6,7")
    p_base.add_argument("--max-mem-gib", type=int, default=16)
    p_base.add_argument("--ppl-batch-size", type=int, default=2)
    p_base.add_argument("--mc-batch-size", type=int, default=8)
    p_base.add_argument("--site-r2-env", default=str(DEFAULT_SITE_R2_ENV))

    for name in ("run-live", "daemon"):
        sp = sub.add_parser(name)
        sp.add_argument("--holdout-dir", default=str(DEFAULT_HOLDOUT_DIR))
        sp.add_argument("--dashboard-json", default=str(DEFAULT_DASHBOARD_JSON))
        sp.add_argument("--eval-urls", default=",".join(DEFAULT_EVAL_URLS))
        sp.add_argument("--workers-per-url", type=int, default=2)
        sp.add_argument("--ppl-batch-size", type=int, default=8)
        sp.add_argument("--mc-batch-size", type=int, default=16)
        sp.add_argument("--min-start-blocks", type=int, default=60)
        sp.add_argument("--min-abort-blocks", type=int, default=25)
        sp.add_argument("--site-r2-env", default=str(DEFAULT_SITE_R2_ENV))
        sp.add_argument("--skip-window-check", action="store_true")
        if name == "daemon":
            sp.add_argument("--interval-hours", type=float, default=12.0)
            sp.add_argument("--poll-seconds", type=float, default=60.0)

    p_ub = sub.add_parser("score-uncheatable-baseline", help="Score UncheatableEval on Epoch 0 via a temporary vLLM server and merge into baseline")
    p_ub.add_argument("--holdout-dir", default=str(DEFAULT_HOLDOUT_DIR))
    p_ub.add_argument("--dashboard-json", default=str(DEFAULT_DASHBOARD_JSON))
    p_ub.add_argument("--eval-urls", default="http://127.0.0.1:8099")
    p_ub.add_argument("--workers-per-url", type=int, default=4)
    p_ub.add_argument("--batch-size", type=int, default=4)
    p_ub.add_argument("--min-start-blocks", type=int, default=60)
    p_ub.add_argument("--min-abort-blocks", type=int, default=25)
    p_ub.add_argument("--site-r2-env", default=str(DEFAULT_SITE_R2_ENV))
    p_ub.add_argument("--scorer-label", default="vllm_tp4_b300_temp")
    p_ub.add_argument("--skip-window-check", action="store_true")

    p_bf = sub.add_parser("backfill-private-bpb", help="Add BPB to stored private holdout scores")
    p_bf.add_argument("--holdout-dir", default=str(DEFAULT_HOLDOUT_DIR))
    p_bf.add_argument("--site-r2-env", default=str(DEFAULT_SITE_R2_ENV))

    args = p.parse_args(argv)
    if args.cmd == "prepare":
        prepare_all_datasets(args.holdout_dir, local_checkpoint_dir=args.checkpoint, force=args.force)
        return 0
    if args.cmd == "run-baseline":
        return cmd_run_baseline(args)
    if args.cmd == "run-live":
        return cmd_run_live(args)
    if args.cmd == "daemon":
        return cmd_daemon(args)
    if args.cmd == "score-uncheatable-baseline":
        return cmd_score_uncheatable_baseline(args)
    if args.cmd == "backfill-private-bpb":
        return cmd_backfill_private_bpb(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
