"""Read-only finalized Finney observations, restartable from a local SQLite cursor."""

import json, os, sqlite3, time, sys, re
from pathlib import Path
from substrateinterface import SubstrateInterface

ROOT = Path(os.environ.get("TEU_STATE", "state"))
ROOT.mkdir(parents=True, exist_ok=True)
RPC = "wss://entrypoint-finney.opentensor.ai:443"
START = 9808430
SUB = "SubtensorModule"


def database():
    db = sqlite3.connect(ROOT / "blocks.sqlite", timeout=15)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS blocks(n INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
    )
    return db


def keys(s):
    return [
        s.create_storage_key(p, k, args)
        for p, k, args in [
            ("Timestamp", "Now", []),
            ("System", "Events", []),
            ("Commitments", "CommitBurnConfig", [(3, 1)]),
            *[
                (SUB, k, [3])
                for k in [
                    "SubnetTAO",
                    "SubnetAlphaIn",
                    "SubnetAlphaOutEmission",
                    "SubnetEmissionWeights",
                    "MechanismEmissionSplit",
                    "MechanismCountCurrent",
                    "Burn",
                ]
            ],
        ]
    ]


def mark_stream(s, b):
    if not b["commitments"]:
        return
    calls = s.get_block(block_hash=b["hash"])["extrinsics"]
    for c in b["commitments"]:
        call = calls[c["index"]].value["call"]

        # Never publish call contents or staging keys.
        def visit(x):
            if isinstance(x, dict):
                if x.get("name") == "info" and isinstance(x.get("value"), dict):
                    fields = x["value"].get("fields", [])
                    raw = b""
                    for f in fields:
                        if not isinstance(f, dict):
                            continue
                        for k, v in f.items():
                            if k.startswith("Raw"):
                                if isinstance(v, str):
                                    raw += (
                                        bytes.fromhex(v[2:])
                                        if v.startswith("0x")
                                        else v.encode()
                                    )
                                elif isinstance(v, list):
                                    raw += bytes(v)
                    if re.match(rb"^m1s:1:[A-Fa-f0-9]{64}:.+", raw):
                        return True
                return any(visit(v) for v in x.values())
            if isinstance(x, list):
                return any(visit(v) for v in x)
            return False

        c["stream"] = visit(call)


def read(s, ks, n):
    h = s.get_block_hash(n)
    if not h:
        raise ValueError("block missing")
    data = {k.to_hex(): v.value for k, v in s.query_multi(ks, block_hash=h)}
    stamp, events, burn, tao, alpha, out, weights, split, count, reg = [
        data[k.to_hex()] for k in ks
    ]
    commits = []
    for e in events:
        ev = e.get("event", e)
        if (
            ev.get("module_id") != "Commitments"
            or ev.get("event_id") != "CommitmentBurned"
        ):
            continue
        a = ev["attributes"]
        if (a["netuid"], a["mecid"], a["channel"]) != (3, 0, 1):
            continue
        hot = a["hotkey"]
        uid = s.query(SUB, "Uids", [3, hot], block_hash=h).value
        commits.append(
            dict(
                index=e["extrinsic_idx"],
                uid=uid,
                hotkey=hot,
                tao_rao=a["tao"],
                alpha_recycled_rao=a["alpha_recycled"],
            )
        )
    config = (
        {
            k: burn[k]
            for k in (
                "burn",
                "min_burn",
                "max_burn",
                "half_life",
                "last_update_block",
                "enabled",
            )
        }
        if burn
        else None
    )
    b = dict(
        block=n,
        hash=h,
        ms=stamp,
        commitments=commits,
        fee_config=config,
        tao_rao=tao,
        pool_alpha_rao=alpha,
        alpha_out_rao=out,
        miner_share_u64=str(weights[4]) if len(weights) > 4 else None,
        mechanism_split=split,
        mechanisms=count,
        registration_rao=reg,
    )

    mark_stream(s, b)
    return b


def collect(once=False):
    db = database()
    s = SubstrateInterface(url=RPC, ss58_format=42, ws_options={"timeout": 30})
    ks = keys(s)
    for n, payload in db.execute(
        "select * from blocks order by n desc limit 2500"
    ).fetchall():
        b = json.loads(payload)
        if any("stream" not in c for c in b["commitments"]):
            mark_stream(s, b)
            with db:
                db.execute("update blocks set payload=? where n=?", (json.dumps(b), n))
    while True:
        tip = s.get_block_number(s.get_chain_finalised_head())
        high = db.execute("select max(n) from blocks").fetchone()[0]
        if not high:
            high = max(START - 309, tip - 2300)
        # A normal full node prunes old state. Use an archive for catch-up.
        if tip - high > 200:
            archive = SubstrateInterface(
                url="wss://archive.chain.opentensor.ai:443",
                ss58_format=42,
                ws_options={"timeout": 30},
            )
            ak = keys(archive)
            try:
                for n in range(high + 1, tip - 100):
                    b = read(archive, ak, n)
                    with db:
                        db.execute(
                            "insert or ignore into blocks values (?,?)",
                            (n, json.dumps(b)),
                        )
            finally:
                archive.close()
            continue
        for n in range(high + 1, tip + 1):
            b = read(s, ks, n)
            with db:
                db.execute(
                    "insert or ignore into blocks values (?,?)", (n, json.dumps(b))
                )
            if n % 10 == 0 or n == tip or b["commitments"]:
                print(
                    "finalized",
                    n,
                    "of",
                    tip,
                    "commits",
                    len(b["commitments"]),
                    flush=True,
                )
        if once:
            return
        time.sleep(8)


if __name__ == "__main__":
    collect("--once" in sys.argv)
