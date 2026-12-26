"""SN3 dashboard export. No wallet, signer, validator DB or admin API."""

import concurrent.futures, datetime, json, math, re, sys, time
from collections import defaultdict, deque

import requests
from chain_reader import database, ROOT, START

SITE = "https://teutonic.ai"
STREAM = "https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev/stream/"
QUOTE = "https://api.coinbase.com/v2/prices/TAO-USD/spot"
HOUR = 3600000


def get(url):
    r = requests.get(url, timeout=(5, 25))
    r.raise_for_status()
    return r.content


def records(url):
    return [json.loads(line) for line in get(url).splitlines() if line.strip()]


def compact(data):
    return json.dumps(
        data, separators=(",", ":"), allow_nan=False, sort_keys=True
    ).encode()


def fee(block):
    c = block["fee_config"]
    if not c or not c["enabled"]:
        return 0
    elapsed = max(0, block["block"] - c["last_update_block"])
    raw = c["burn"]
    if c["half_life"]:
        raw = int(raw * 2 ** (-elapsed / c["half_life"]))
    return max(c["min_burn"], min(c["max_burn"], raw)) / 1e9


def allocation(b):
    if not b["pool_alpha_rao"] or b["miner_share_u64"] is None:
        return None
    split = b["mechanism_split"]
    if not split and b["mechanisms"] != 1:
        return None
    share = split[0] / 65535 if split else 1
    return (
        b["alpha_out_rao"]
        / 1e9
        * int(b["miner_share_u64"])
        / (2**64 - 1)
        * share
        * b["tao_rao"]
        / b["pool_alpha_rao"]
    )


def timeline(blocks):
    window = deque()
    fees = 0
    volume = 0
    pay = 0
    unknown = 0
    points = []
    start = blocks[0]["ms"]
    for b in blocks:
        ms = b["ms"]
        while window and ms - window[0][0] >= HOUR:
            _, n, f, p = window.popleft()
            volume -= n
            fees -= f
            pay -= p or 0
            unknown -= int(p is None)
        n = len(b["commitments"])
        f = sum(c["tao_rao"] for c in b["commitments"])
        p = allocation(b)
        window.append((ms, n, f, p))
        volume += n
        fees += f
        pay += p or 0
        unknown += int(p is None)
        if b["block"] < START or ms < blocks[-1]["ms"] - 6 * HOUR:
            continue
        points.append(
            dict(
                ms=ms,
                block=b["block"],
                cost=fee(b),
                count=volume,
                blocks=len(window),
                paid=fees / 1e9 / len(window),
                reward=None if unknown else pay / len(window),
                complete=ms - start >= HOUR,
                hourly=None if unknown else pay,
            )
        )
    return points


def quote():
    f = ROOT / "quote.json"
    prior = json.loads(f.read_bytes()) if f.exists() else {}
    if time.time() - prior.get("as_of", 0) > 60:
        try:
            q = json.loads(get(QUOTE))["data"]
            amount = float(q["amount"])
            if q["base"] == "TAO" and q["currency"] == "USD" and 0 < amount < 1e8:
                prior = dict(as_of=int(time.time()), tao_usd=amount, source=QUOTE)
                f.write_bytes(compact(prior))
        except (ValueError, KeyError, requests.RequestException):
            print("USD source unavailable", flush=True)
    return prior


def history():
    db = database()
    top = db.execute("select max(n) from blocks").fetchone()[0]
    # Exclude any partial older backfill before a gap.
    blocks = []
    for n, payload in db.execute(
        "select n,payload from blocks order by n desc limit 2500"
    ):
        if n != top - len(blocks):
            break
        blocks.append(json.loads(payload))
    db.close()
    return blocks[::-1]


def sample_counts(score, logged):
    """Prefer the snapshot's cumulative totals, then an exact matching score record."""

    def valid(n):
        return type(n) is int and n >= 0

    fields = ("eval_samples", "eval_batches", "eval_tokens")
    for source in (score, logged):
        if not source or any(
            source.get(k) != score.get(k)
            for k in ("seq", "hotkey", "scored_at_utc", "delta_loss")
        ):
            continue
        if valid(source.get("eval_samples")) and valid(source.get("eval_batches")):
            return {k: source[k] for k in fields if valid(source.get(k))}
    # Original scorer recorded exactly one evaluation batch for each update.
    if not logged or any(
        logged.get(k) != score.get(k)
        for k in (
            "seq",
            "hotkey",
            "scored_at_utc",
            "delta_loss",
            "loss_before",
            "loss_after",
        )
    ):
        return {}
    n, t = logged.get("n_seqs"), logged.get("total_tokens")
    batches = logged.get("eval_batches", 1)
    if (
        not valid(batches)
        or not batches
        or not valid(n)
        or not valid(t)
        or not n
        or any(k in logged for k in ("batch_idx", "batch_index", "batch_count"))
    ):
        return {}
    return dict(eval_samples=n, eval_tokens=t, eval_batches=batches)


def build(d, log, score_log, blocks, usd, prior_scores=()):
    if d["mode"] != "async_stream" or d["network"]["netuid"] != 3:
        raise ValueError("unexpected validator")
    head = d["stream"]["head_seq"]
    if len(log) <= head or log[head]["head_hash"] != d["stream"]["head_hash"]:
        raise ValueError("log behind validator or head mismatch")
    scores = {
        s["seq"]: s
        for s in score_log
        if s["seq"] <= head and s["scored_at_utc"] <= d["updated_at_utc"]
    }
    logged = scores.copy()
    for u in d["recent_updates"]:
        if u["status"] in ("scored", "voided"):
            scores[u["seq"]] = u
        else:
            scores.pop(u["seq"], None)
    if len(scores) < d["stream"]["updates_scored"]:
        raise ValueError("incomplete scores")
    updates = []
    stats = defaultdict(lambda: dict(wins=0, total_loss=0.0, scored=0, commits=0))
    matched = set()
    # A reset starts a new run: earlier updates stay in the log (and in the
    # carried-over miner stats) but are not part of the current run's curve.
    resets = {
        u["seq"]
        for u in log[1 : head + 1]
        if u.get("kind") == "reset" or u.get("type") == "reset"
    }
    run_start = max(resets, default=0)
    run_block = log[run_start].get("reset_block") or 0 if run_start else 0
    for i, u in enumerate(log[1 : head + 1], 1):
        if u["seq"] != i or u["prev_head_hash"] != log[i - 1]["head_hash"]:
            raise ValueError("broken log")
        if i in resets:
            continue
        if not re.fullmatch(
            r"stream/updates/[0-9]+_[0-9a-f]{16}\.teu", u["public_key"]
        ):
            raise ValueError("bad update key")
        hk = u["hotkey"]
        row = {
            k: u[k]
            for k in (
                "seq",
                "uid",
                "hotkey",
                "block_number",
                "extrinsic_index",
                "commit_timestamp_utc",
                "public_key",
                "update_sha256",
                "norm_capped_count",
                "applied_at_utc",
            )
        }
        matched.add((u["block_number"], u["extrinsic_index"]))
        st = stats[hk]
        in_run = i > run_start
        st["commits"] += 1
        sc = scores.get(i)
        if sc and (sc.get("loss_before") is None or sc.get("loss_after") is None):
            sc = None
        if sc:
            if sc["hotkey"] != hk or not math.isclose(
                sc["loss_before"] - sc["loss_after"], sc["delta_loss"], abs_tol=1e-6
            ):
                raise ValueError("score mismatch")
            row.update(
                {
                    k: sc[k]
                    for k in (
                        "loss_before",
                        "loss_after",
                        "delta_loss",
                        "se",
                        "scored_at_utc",
                    )
                }
            )
            counts = sample_counts(sc, logged.get(i))
            if not counts:
                for previous in reversed(prior_scores):
                    counts = sample_counts(sc, previous.get(i))
                    if counts:
                        break
            row.update(counts)
            st["wins"] += int(sc["delta_loss"] > 0)
            st["total_loss"] += sc["delta_loss"]
            st["scored"] += 1
        row["status"] = "scored" if sc else "scoring"
        if in_run:
            updates.append(row)
    pending = []
    for b in blocks:
        if b["block"] < START:
            continue
        if b["block"] < run_block:
            continue
        for c in b["commitments"]:
            if not c.get("stream") or (b["block"], c["index"]) in matched:
                continue
            pending.append(
                dict(
                    block_number=b["block"],
                    extrinsic_index=c["index"],
                    uid=c["uid"],
                    hotkey=c["hotkey"],
                    commit_timestamp_utc=datetime.datetime.fromtimestamp(
                        b["ms"] / 1000, datetime.timezone.utc
                    ).isoformat(),
                    status="observed",
                )
            )
    # The validator publishes a queue count, but no rejection identities.
    # Only call unmatched rows queued if all candidates agree with the count.
    queue = d["stream"]["queue_depth"]
    if queue and len(pending) == queue:
        for p in pending:
            p["status"] = "queued"
    miners = []
    for m in d["miners"]:
        st = stats[m["hotkey"]]
        if st["scored"] != m["submissions_scored"]:
            raise ValueError("score snapshot changed")
        miners.append(dict(m, **st))
    if sum(m["weight"] for m in miners) > 1.000001:
        raise ValueError("ambiguous weight attribution")
    by_key = {m["hotkey"]: m for m in miners}
    for u in pending:
        if u["status"] != "queued" or u["uid"] is None:
            continue
        hk = u["hotkey"]
        if hk not in by_key:
            entry = dict(
                hotkey=hk, uid=u["uid"], decayed_score=0, weight=0, **stats[hk]
            )
            miners.append(entry)
            by_key[hk] = entry
        by_key[hk]["commits"] += 1
    net = timeline(blocks)
    last = blocks[-1]
    return dict(
        schema=4,
        validator=d,
        updates=updates,
        unmatched=pending,
        miners=miners,
        network=net,
        market=dict(
            usd=usd,
            alpha_tao=last["tao_rao"] / last["pool_alpha_rao"]
            if last["pool_alpha_rao"]
            else None,
            registration_tao=last["registration_rao"] / 1e9,
        ),
        block_tip=last["block"],
        stream_url=STREAM,
    )


# A rescore may replace a log entry before the public snapshot catches up.
_recent_scores = deque(maxlen=4)


def snapshot(blocks):
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        d = pool.submit(get, SITE + "/mech1-dashboard.json")
        logs = pool.submit(records, STREAM + "log.jsonl")
        scores = pool.submit(records, STREAM + "scores.jsonl")
        usd = pool.submit(quote)
        dashboard = json.loads(d.result())
        records_now = scores.result()
        current_run = None
        try:
            current_run = json.loads(get(STREAM + "runs/index.json")).get("current")
        except Exception:
            current_run = None
        try:
            out = build(
                dashboard, logs.result(), records_now, blocks, usd.result(), _recent_scores
            )
            if current_run:
                out["current_run"] = current_run
            return out
        finally:
            recent = {u["seq"] for u in dashboard["recent_updates"]}
            _recent_scores.append({r["seq"]: r for r in records_now if r["seq"] in recent})


def output(name, obj, publish):
    raw = compact(obj)
    dest = ROOT / name
    if (
        dest.exists()
        and dest.read_bytes() == raw
        and (not publish or (ROOT / (name + ".sent-v2")).exists())
    ):
        return
    if publish:
        from site_store import put

        put(name, raw)
        (ROOT / (name + ".sent-v2")).touch()
    else:
        (ROOT / (name + ".sent-v2")).unlink(missing_ok=True)
    dest.with_suffix(".tmp").write_bytes(raw)
    dest.with_suffix(".tmp").replace(dest)


def run(publish=False):
    blocks = history()
    obj = snapshot(blocks)
    if not obj["network"]:
        raise ValueError("no chain data")
    output(
        "blocks.json",
        [b for b in blocks if b["ms"] >= blocks[-1]["ms"] - 7 * HOUR - 60000],
        publish,
    )
    output("live.json", obj, publish)
    print(
        "snapshot",
        obj["block_tip"],
        len(obj["updates"]),
        len(obj["miners"]),
        len(obj["network"]),
        flush=True,
    )


if __name__ == "__main__":
    while True:
        try:
            run("--publish" in sys.argv)
        except Exception as exc:
            if "--loop" not in sys.argv:
                raise
            print(
                "refresh failed",
                type(exc).__name__,
                str(exc)[:100] if isinstance(exc, ValueError) else "",
                flush=True,
            )
        if "--loop" not in sys.argv:
            break
        time.sleep(15)
