"""Display-only bits-per-byte conversion for SN3 Mechanism 1 epoch eval losses.

The validator reports eval losses as mean NLL in nats per scored token. This module
reconstructs each epoch's published eval slice (from the public
published/epoch_XXXX/eval_docs/round_XX.jsonl doc-id lists plus the public
teutonic-text document indexes and cached document texts) and computes:
  * scored tokens: every token of every eval sequence except the first token of
    each sequence (the eval server scores positions 1..len-1);
  * scored UTF-8 bytes: the byte-level BPE bytes of those scored tokens, with the
    inserted EOS document separators contributing 0 bytes.
BPB = mean_nll_nats * scored_tokens / (ln 2 * scored_bytes).

It never touches the validator, its scoring path, the state DB or the eval servers;
it only reads public artifacts and the read-only dataset cache, and writes
mech1-eval-bpb.json (optionally uploaded to the teutonic-site bucket).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import math
import pickle
import subprocess
from pathlib import Path
from typing import Any, Optional

PUBLIC_R2 = "https://pub-fbd87559ca60418a9c49e9fc1c66d7fc.r2.dev"
DATASET_R2 = "https://pub-41c7413282854bc5816ba78e1e21eec8.r2.dev/teutonic-text/"
SITE_KEY = "mech1-eval-bpb.json"
EOS_TOKEN_ID = 151645
LN2 = math.log(2.0)


def _curl(url: str) -> Optional[bytes]:
    p = subprocess.run(["curl", "-sf", "--max-time", "60", url], capture_output=True)
    return p.stdout if p.returncode == 0 else None


def _curl_range(url: str, off: int, ln: int) -> bytes:
    p = subprocess.run(["curl", "-sf", "--max-time", "120", "-r", f"{off}-{off + ln - 1}", url], capture_output=True)
    if p.returncode != 0 or len(p.stdout) != ln:
        raise RuntimeError(f"range GET failed for {url}")
    return p.stdout


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class EvalSliceBytes:
    def __init__(self, cache_root: str | Path, tokenizer_dir: str | Path, doc_cache: str | Path) -> None:
        import numpy as np
        from transformers import AutoTokenizer

        self.np = np
        self.cache_root = Path(cache_root)
        self.doc_cache = Path(doc_cache)
        self.doc_cache.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        self._u2b = {v: k for k, v in _bytes_to_unicode().items()}
        self._tok_len: dict[int, int] = {}
        pairs = pickle.load(open(sorted(self.cache_root.glob("shard_pairs_*.pkl"))[0], "rb"))
        self.idx2text = {p.index_path: p.text_path for p in pairs}
        self.index_files = glob.glob(str(self.cache_root / "indexes" / "**" / "*.npy"), recursive=True)
        self.loc: dict[str, tuple[str, int, int, int]] = {}
        self.searched: set[str] = set()
        self.text: dict[str, str] = {}
        self.dtoks: dict[str, list[int]] = {}

    def token_nbytes(self, t: int) -> int:
        t = int(t)
        if t == EOS_TOKEN_ID:
            return 0
        v = self._tok_len.get(t)
        if v is None:
            s = self.tok.convert_ids_to_tokens(t)
            try:
                v = len(bytes(self._u2b[c] for c in s))
            except KeyError:
                v = 0
            self._tok_len[t] = v
        return v

    def locate(self, need: set[str]) -> None:
        # Ids already scanned for and absent are not rescanned (old epochs reference
        # documents that are no longer in the current dataset indexes).
        missing = need - set(self.loc) - self.searched
        if not missing:
            return
        self.searched.update(missing)
        np = self.np
        nb = np.array([bytes.fromhex(d) for d in missing], dtype="V32")
        for f in self.index_files:
            a = np.load(f, allow_pickle=False)
            if "doc_id" not in (a.dtype.names or ()):
                continue
            ids = a["doc_id"].astype("V32")
            mask = np.isin(ids, nb)
            for i in np.nonzero(mask)[0]:
                row = a[i]
                self.loc.setdefault(
                    bytes(row["doc_id"]).hex(),
                    (f, int(i), int(row["byte_offset"]), int(row["byte_length"])),
                )

    def get_text(self, d: str) -> str:
        if d in self.text:
            return self.text[d]
        f, i, off, ln = self.loc[d]
        rel = f[f.find("/indexes/") + len("/indexes/"):]
        tp = self.idx2text[rel]
        cp = self.cache_root / "docs" / hashlib.sha256(tp.encode()).hexdigest()[:16] / f"{i}_{off}_{ln}.utf8"
        lp = self.doc_cache / d
        if cp.is_file() and cp.stat().st_size == ln:
            raw = cp.read_bytes()
        elif lp.is_file():
            raw = lp.read_bytes()
        elif ln == 0:
            raw = b""
        else:
            raw = _curl_range(DATASET_R2 + tp, off, ln)
            lp.write_bytes(raw)
        txt = raw.decode("utf-8")
        self.text[d] = txt
        return txt

    def doc_tokens(self, d: str) -> list[int]:
        if d not in self.dtoks:
            self.dtoks[d] = list(self.tok.encode(self.get_text(d), add_special_tokens=False)) + [EOS_TOKEN_ID]
        return self.dtoks[d]

    def fetch_round(self, epoch: int, r: int) -> Optional[list[list[str]]]:
        raw = _curl(f"{PUBLIC_R2}/published/epoch_{epoch:04d}/eval_docs/round_{r:02d}.jsonl")
        if raw is None:
            return None
        return [json.loads(l)["doc_id"].split(",") for l in raw.decode().splitlines() if l.strip()]

    def reconstruct_packed(self, rows: list[list[str]], seq_len: int) -> tuple[list[list[int]], int]:
        out: list[list[int]] = []
        pending: Optional[tuple[str, list[int]]] = None
        problems = 0
        for row in rows:
            ids = list(row)
            seq: list[int] = []
            if pending is not None:
                pid, rem = pending
                pending = None
                if ids and ids[0] == pid:
                    ids = ids[1:]
                else:
                    problems += 1
                if len(rem) >= seq_len:
                    seq = rem[:seq_len]
                    if len(rem) > seq_len:
                        pending = (pid, rem[seq_len:])
                    out.append(seq)
                    continue
                seq = list(rem)
            for d in ids:
                t = self.doc_tokens(d)
                if len(t) > seq_len:
                    seq = t[:seq_len]
                    if len(t) > seq_len:
                        pending = (d, t[seq_len:])
                    break
                seq.extend(t)
                if len(seq) == seq_len:
                    break
            out.append(seq)
        return out, problems

    def reconstruct_stream(self, doc_ids: list[str], n_seqs: int, seq_len: int) -> list[list[int]]:
        buf: list[int] = []
        need = n_seqs * seq_len
        for d in doc_ids:
            buf.extend(self.doc_tokens(d))
            if len(buf) >= need:
                break
        buf = buf[:need]
        return [buf[i * seq_len : (i + 1) * seq_len] for i in range(len(buf) // seq_len)]

    def measure_round(self, epoch: int, r: int, audit: dict[str, Any]) -> Optional[dict[str, Any]]:
        rows = self.fetch_round(epoch, r)
        if not rows:
            return None
        seq_len = int(audit.get("eval_seq_len") or 4096)
        n_seqs = int(audit.get("eval_seqs") or len(rows))
        whole = "whole-document" in str(audit.get("sampling") or "")
        ids = [d for row in rows for d in row]
        self.locate(set(ids))
        missing = [d for d in set(ids) if d not in self.loc]
        if missing:
            return {"error": f"{len(missing)} doc ids not found in indexes"}
        if whole:
            seqs, problems = self.reconstruct_packed(rows, seq_len)
        else:
            seqs, problems = self.reconstruct_stream(ids, n_seqs, seq_len), 0
        scored = 0
        nbytes = 0
        neos = 0
        for s in seqs:
            for t in s[1:]:
                scored += 1
                if int(t) == EOS_TOKEN_ID:
                    neos += 1
                nbytes += self.token_nbytes(t)
        return {
            "round": r,
            "packing": "whole_document" if whole else "stream",
            "seq_len": seq_len,
            "n_sequences": len(seqs),
            "scored_tokens": scored,
            "scored_bytes": nbytes,
            "scored_eos_tokens": neos,
            "bytes_per_scored_token": round(nbytes / scored, 6) if scored else None,
            "reconstruction_problems": problems,
        }


def bpb_factor(entry: dict[str, Any]) -> Optional[float]:
    st, sb = entry.get("scored_tokens"), entry.get("scored_bytes")
    if not st or not sb:
        return None
    return float(st) / (LN2 * float(sb))


LOSS_FIELDS = (
    "base_loss",
    "eval_loss_before",
    "coalition_loss",
    "optimal_merge_loss",
    "eval_loss_after_same_slice",
    "next_eval_loss",
)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Display-only BPB conversion of epoch eval losses")
    ap.add_argument("--cache-root", default="/root/validator_work/r2_cache")
    ap.add_argument("--tokenizer", default="/root/holdout/checkpoints/epoch_0000")
    ap.add_argument("--doc-cache", default="/root/holdout/evalbytes_docs")
    ap.add_argument("--state", default="/root/holdout/eval_bpb_state.json")
    ap.add_argument("--out", default="/root/holdout/mech1-eval-bpb.json")
    ap.add_argument("--dashboard-json", default="/root/validator_work/mech1-dashboard.json")
    ap.add_argument("--site-r2-env", default="")
    ap.add_argument("--max-epoch", type=int, default=10000)
    ap.add_argument("--retry-errors", action="store_true", help="Recompute epochs previously recorded with an error")
    ap.add_argument(
        "--watch-seconds",
        type=float,
        default=0.0,
        help="If > 0, repeat forever with this pause, picking up newly published epochs",
    )
    args = ap.parse_args(argv)

    shared: list[EvalSliceBytes] = []
    while True:
        try:
            run_once(args, shared)
        except Exception as exc:  # noqa: BLE001
            print(f"[eval-bpb] WARNING: {type(exc).__name__}: {exc}", flush=True)
        if args.watch_seconds <= 0:
            return 0
        import time

        time.sleep(args.watch_seconds)


def run_once(args: argparse.Namespace, shared: Optional[list["EvalSliceBytes"]] = None) -> int:
    state_path = Path(args.state)
    state: dict[str, Any] = json.loads(state_path.read_text()) if state_path.is_file() else {"epochs": {}}
    if shared:
        m = shared[0]
    else:
        m = EvalSliceBytes(args.cache_root, args.tokenizer, args.doc_cache)
        if shared is not None:
            shared.append(m)
    # One index scan for every published eval doc id (the indexes hold ~284M rows).
    all_ids: set[str] = set()
    ep = 0
    misses = 0
    while ep <= args.max_epoch and misses < 3:
        raw = _curl(f"{PUBLIC_R2}/published/epoch_{ep:04d}/eval_audit.json")
        if raw is None:
            misses += 1
            ep += 1
            continue
        misses = 0
        for r in range(6):
            rows = m.fetch_round(ep, r)
            if rows is None:
                break
            all_ids.update(d for row in rows for d in row)
        ep += 1
    print(f"[eval-bpb] locating {len(all_ids)} doc ids in dataset indexes", flush=True)
    m.locate(all_ids)
    print(f"[eval-bpb] located {len(all_ids & set(m.loc))}", flush=True)
    ep = 0
    misses = 0
    while ep <= args.max_epoch and misses < 3:
        key = str(ep)
        prev = (state["epochs"].get(key) or {}).get("rounds") or {}
        if prev and "error" not in (prev.get("0") or {"error": "missing"}):
            ep += 1
            continue
        if prev and not args.retry_errors:
            ep += 1
            continue
        raw = _curl(f"{PUBLIC_R2}/published/epoch_{ep:04d}/eval_audit.json")
        if raw is None:
            misses += 1
            ep += 1
            continue
        misses = 0
        audit = json.loads(raw)
        rounds: dict[str, Any] = {}
        for r in range(max(1, len(audit.get("eval_docs") or []))):
            try:
                res = m.measure_round(ep, r, audit)
            except Exception as exc:  # noqa: BLE001
                res = {"error": f"{type(exc).__name__}: {exc}"}
            if res is not None:
                rounds[str(r)] = res
        state["epochs"][key] = {"rounds": rounds, "computed_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}
        print(f"[eval-bpb] epoch {ep}: {json.dumps(rounds.get('0'))}", flush=True)
        state_path.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
        ep += 1

    dash = json.loads(Path(args.dashboard_json).read_text())
    out_epochs: dict[str, Any] = {}
    for e in dash.get("epochs") or []:
        k = str(int(e["epoch"]))
        rounds = (state["epochs"].get(k) or {}).get("rounds") or {}
        r0 = rounds.get("0") or {}
        f0 = bpb_factor(r0) if "error" not in r0 else None
        item: dict[str, Any] = {
            "round0_scored_tokens": r0.get("scored_tokens"),
            "round0_scored_bytes": r0.get("scored_bytes"),
            "round0_bytes_per_token": r0.get("bytes_per_scored_token"),
            "packing": r0.get("packing"),
        }
        for name in LOSS_FIELDS:
            v = e.get(name)
            item[name + "_bpb"] = round(float(v) * f0, 6) if (v is not None and f0) else None
        out_epochs[k] = item
    payload = {
        "schema_version": 1,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "display_only": True,
        "formula": "bpb = mean_nll_nats_per_token * scored_tokens / (ln(2) * scored_utf8_bytes)",
        "notes": (
            "Round-0 eval slice of each epoch (the slice used for base, coalition/optimal-merge and "
            "post-merge gate losses). Scored tokens exclude the first token of each sequence; "
            "EOS separators count 0 bytes."
        ),
        "epochs": out_epochs,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    if args.site_r2_env:
        from teutonic_m1.benchmarks.store import SiteBenchmarksPublisher

        pub = SiteBenchmarksPublisher.from_env(args.site_r2_env)
        if pub is not None:
            body = Path(args.out).read_bytes()
            pub._s3.put_object(
                Bucket=pub.bucket,
                Key=SITE_KEY,
                Body=body,
                ContentType="application/json; charset=utf-8",
                CacheControl="no-cache, must-revalidate",
            )
            print("[eval-bpb] uploaded", SITE_KEY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
