"""Build a static dashboard. See README.md for the version 1 wire format."""

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ASSETS = Path(__file__).parent


def read_json(path):
    # A failed screen can produce a non-finite loss. Keep output valid for fetch().
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)


def manifests(root, name):
    result = {}
    for path in sorted(root.glob(f"epoch_*/{name}.json")):
        data = read_json(path)
        # Checkpoint N+1 contains the manifest for merge N.
        epoch = data.get("epoch", int(path.parent.name[6:]))
        result[epoch] = data
    return result


def difference(value, base):
    return value - base if value is not None and base is not None else None


def publication(data):
    hashes = {item["uid"]: item["sha256"] for item in data.get("published", [])}
    rejected = {int(uid): reason for uid, reason in data.get("rejected", {}).items()}
    return hashes, rejected


def merge_entries(manifest, hashes):
    """Join by explicit UID, published directory name, or unique adapter digest."""
    entries = {}
    for entry in manifest.get("entries", []):
        digest = entry.get("lora_sha256") or entry.get("adapter_sha256")
        uid = entry.get("uid")
        if uid is None:
            match = re.search(r"(?:^|[/\\])uid_(\d+)[/\\]?$", entry.get("adapter_dir", ""))
            if match:
                uid = int(match[1])
            else:
                matches = [u for u, h in hashes.items() if h and h == digest]
                if len(matches) == 1:
                    uid = matches[0]
        if uid is not None:
            entries[int(uid)] = (digest, entry.get("weight"))
    return entries


def history_rows(ep, manifest, published, ledger):
    hashes, rejected = publication(published)
    entries = merge_entries(manifest, hashes)

    scores = {s["uid"]: s for s in ep.get("miner_scores", [])}
    poison = set(ep.get("poison_uids_committed", [])) | set(map(int, ep.get("poison_map", {})))
    late = set(ep.get("rejected_late_uids", []))
    uids = set(ep.get("committed_uids", [])) | late | scores.keys() | hashes.keys()
    base = ep.get("eval_loss_before")
    for uid in sorted(uids | rejected.keys() | entries.keys() | ledger.keys()):
        score = scores.get(uid, {})
        record = ledger.get(uid, {})
        digest, merge_weight = entries.get(uid, (None, None))
        weight = score.get("reward_weight")
        reason = score.get("reject_reason") or rejected.get(uid)
        lora = digest or hashes.get(uid)
        merged = uid in entries
        screened = score.get("passed_screen") is False or uid in rejected
        if uid in late or record.get("status") == "rejected_late":
            status = "rejected_late"
        elif uid in poison:
            status = "poison"
        elif screened:
            status = "screened_out"
        elif score.get("passed_screen") and weight == 0:
            status = "zero_reward"
        elif merged:
            status = "merged"
        else:
            status = record.get("status")
        yield {
            "epoch": ep["epoch"],
            "uid": uid,
            "commitment": record.get("commitment") or lora,
            "block": record.get("block"),
            "status": status,
            "reject_reason": reason,
            "individual_loss": score.get("individual_loss"),
            "base_loss": base,
            "delta_vs_base": difference(score.get("individual_loss"), base),
            "shapley": score.get("shapley"),
            "reward_weight": weight,
            "reward_pct": 100 * weight if weight is not None else None,
            "merged": merged,
            "merge_weight": merge_weight,
            "lora_sha256": lora,
            "rejected": screened
            or status == "rejected_late"
            or uid in ep.get("poison_uids_rejected", []),
        }


def pending_epoch(epoch, k, base, wait, records, uploads, pub, meta):
    hashes, rejected = publication(pub)
    uids = records.keys() | hashes.keys() | rejected.keys()
    # The mock driver uploads before committing, even for late miners.
    bucket_only = not uids and not pub and not meta
    if bucket_only:
        uids = uploads
    commitments = []
    for uid in sorted(uids):
        row = records.get(uid, {})
        commitments.append(
            {
                "uid": uid,
                "commitment": row.get("commitment") or hashes.get(uid),
                "block": row.get("block"),
                "submitted_at": row.get("submitted_at"),
                "status": "rejected" if uid in rejected else row.get("status"),
            }
        )
    accepted = [r for r in commitments if r["status"] not in ("rejected_late", "rejected")]
    closed = pub.get("close_reason") or meta.get("closed_by") or meta.get("close_reason")
    close_block = pub.get("close_block", meta.get("close_block"))
    start = meta.get("start_block")
    now = meta.get("current_block")
    if not closed and k and len(accepted) >= k and not bucket_only:
        closed = "quorum"
        blocks = [r["block"] for r in accepted]
        if close_block is None and None not in blocks:
            close_block = sorted(blocks)[k - 1]
    if not closed and None not in (start, wait, now) and now >= start + wait:
        closed = "timeout"
        close_block = start + wait
    return {
        "epoch": epoch,
        "k": k,
        "n_pending": len(accepted),
        "closed_by": closed,
        "start_block": start,
        "close_block": close_block,
        "max_wait_blocks": wait,
        "base_sha256": base,
        "commitments": commitments,
        "bucket_only": bool(bucket_only and uploads),
    }


def build_dashboard(trial_dir: Path, mech_id: int = 1, ledger_snapshot: Path | None = None):
    report = read_json(trial_dir / "trial_report.json")
    config = report.get("config", {})
    merges = manifests(trial_dir / "checkpoints", "merge_manifest")
    publications = manifests(trial_dir / "published", "published_manifest")
    snapshot = read_json(ledger_snapshot) if ledger_snapshot else []
    meta = snapshot if isinstance(snapshot, dict) else {}
    ledger = defaultdict(dict)
    records = snapshot if isinstance(snapshot, list) else snapshot["commitments"]
    for item in records:
        ledger[item["epoch"]][item["uid"]] = item
    uploads = defaultdict(set)
    for path in trial_dir.glob("bucket/epoch_*/uid_*.enc"):
        uploads[int(path.parent.name[6:])].add(int(path.stem[4:]))

    completed = sorted(report["epochs"], key=lambda ep: ep["epoch"])
    trajectory = report.get("eval_loss_trajectory", [])
    epochs, history = [], []
    base = None
    k = config.get("k")
    for index, ep in enumerate(completed):
        epoch = ep["epoch"]
        k = ep.get("quorum_k", k)
        manifest = {**merges.get(epoch, {}), **(ep.get("merge_manifest") or {})}
        pub = publications.get(epoch, {})
        rows = list(history_rows(ep, manifest, pub, ledger.get(epoch, {})))
        history.extend(rows)
        before = ep.get("eval_loss_before")
        after = ep.get("eval_loss_after_same_slice")
        fresh = (
            completed[index + 1].get("eval_loss_before")
            if index + 1 < len(completed)
            else report.get("final_eval_loss")
        )
        if fresh is None and index + 1 < len(trajectory):
            fresh = trajectory[index + 1]
        old_base = manifest.get("base_sha256_before", base)
        base = manifest.get("base_sha256_after") if manifest else old_base
        epochs.append(
            {
                "epoch": epoch,
                "eval_loss_before": before,
                "eval_loss_after_same_slice": after,
                "delta": difference(after, before),
                "next_eval_loss": fresh,
                "eval_tokens_count": ep.get("eval_tokens_count"),
                "n_committed": len(ep["committed_uids"]),
                "n_merged": sum(r["merged"] for r in rows),
                "n_rejected": sum(r["rejected"] for r in rows),
                "closed_by": pub.get("close_reason") or ep.get("quorum_closed_by"),
                "close_block": pub.get("close_block"),
                "base_sha256_before": old_base,
                "base_sha256_after": base,
                "merged_lora_sha256": manifest.get("merged_lora_sha256"),
            }
        )

    next_epoch = epochs[-1]["epoch"] + 1 if epochs else 0
    current = max(next_epoch, meta.get("epoch", 0), *ledger, *uploads, *publications)
    if meta.get("epoch", current) != current:
        meta = {}
    k = meta.get("k", k)
    base = meta.get("base_sha256", base)
    pending = pending_epoch(
        current,
        k,
        base,
        meta.get("max_wait_blocks", config.get("max_wait_blocks")),
        ledger.get(current, {}),
        uploads.get(current, set()),
        publications.get(current, {}),
        meta,
    )
    initial = report.get("initial_eval_loss", trajectory[0] if trajectory else None)
    latest = report.get("final_eval_loss", trajectory[-1] if trajectory else None)
    return {
        "schema_version": 1,
        "mech_id": mech_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "network": {
            "mode": report.get("mode"),
            "current_epoch": current,
            "k": k,
            "epochs_completed": len(epochs),
            "base_sha256": base,
            "initial_loss": initial,
            "latest_loss": latest,
            "total_delta": report.get("eval_loss_delta", difference(latest, initial)),
            "merged_loras": sum(e["n_merged"] for e in epochs),
            "poison_rejected": sum(r["status"] == "poison" and r["rejected"] for r in history),
            "started_at": report.get("started_at"),
            "finished_at": report.get("finished_at"),
        },
        "epochs": epochs,
        "pending": pending,
        "history": history,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mech-id", type=int, default=1)
    parser.add_argument("--ledger-snapshot", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument(
        "--root",
        action="store_true",
        help="Write straight into --out (site root) instead of --out/<mech_id>/.",
    )
    parser.add_argument(
        "--data-name",
        default="dashboard.json",
        help="File name of the dashboard data JSON written next to index.html and fetched by it.",
    )
    parser.add_argument(
        "--benchmarks-url",
        default="./mech1-benchmarks.json",
        help="URL of the holdout benchmarks JSON (default: ./mech1-benchmarks.json).",
    )
    parser.add_argument(
        "--market-url",
        default="",
        help="Optional URL of the teutonic.ai dashboard.json feed supplying top-bar market prices.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    data = build_dashboard(args.trial_dir, args.mech_id, args.ledger_snapshot)
    if "/" in args.data_name or args.data_name in ("", ".", ".."):
        parser.error("--data-name must be a bare file name")
    target = args.out if args.root else args.out / str(args.mech_id)
    target.mkdir(parents=True, exist_ok=True)
    html = (ASSETS / "template.html").read_text(encoding="utf-8")
    html = (
        html.replace("{{MECH_ID}}", str(args.mech_id))
        .replace("{{POLL_MS}}", str(round(args.poll_seconds * 1000)))
        .replace("{{DATA_URL}}", "./" + args.data_name)
        .replace("{{MARKET_URL}}", args.market_url)
        .replace("{{BENCHMARKS_URL}}", args.benchmarks_url)
    )
    shutil.copyfile(ASSETS / "favicon.png", target / "favicon.png")
    (target / args.data_name).write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    (target / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
