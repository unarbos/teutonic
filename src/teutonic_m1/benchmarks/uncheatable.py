"""UncheatableEval bits-per-byte benchmark (monitoring only) for SN3 Mechanism 1.

Dataset: Jellyfish042/UncheatableEval-2026-10 (HF revision recorded in the frozen
manifest), the release Prime Intellect evaluated INTELLECT-5-mini and 27 other base
models on (https://www.primeintellect.ai/pretraining). 7,500 documents, 500 in each of
15 categories, published October 2026. We use every document (no contamination filter,
unlike Prime Intellect's 5,525-document filtered subset) and the content field,
which is what the official evaluator scores.

Scoring follows evaluator.py of https://github.com/Jellyfish042/uncheatable_eval:
  * tokenize content with add_special_tokens=False;
  * split into consecutive chunks of chunk_size=4000 tokens (non-overlapping);
  * prepend one BOS-like token to every chunk (bos_mode); this tokenizer has no BOS
    token, so we use add_default_eos (<|im_end|>, id 151645), the mode the official
    configs use for Qwen3 base models;
  * every token of the text is scored, including the first (given the prefix);
  * BPB = sum of token NLL in nats / ln(2) / total UTF-8 bytes of the scored text.
    The official per-category bpb is mean(sample NLL) / mean(sample bytes) / ln 2,
    which equals total NLL / total bytes / ln 2.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

UNCHEATABLE_KEY = "uncheatable_bpb"
UNCHEATABLE_DIRNAME = "uncheatable_v1"
UNCHEATABLE_FILE = "uncheatable_v1.json"
SOURCE_DATASET = "Jellyfish042/UncheatableEval-2026-10"
SOURCE_REVISION = "87a300906c15c2433c5285035042dabdcbec0725"
CHUNK_SIZE = 4000
PREFIX_TOKEN_ID = 151645  # <|im_end|>, bos_mode="add_default_eos"
BOS_MODE = "add_default_eos"
LN2 = math.log(2.0)

# Prime Intellect's chart groups: All / Code / Papers / Fiction / Wikipedia / News / Markdown.
DOMAIN_OF_CATEGORY: dict[str, str] = {
    "github_cpp": "code",
    "github_javascript": "code",
    "github_python": "code",
    "github_other": "code",
    "arxiv_cs": "papers",
    "arxiv_math": "papers",
    "arxiv_other": "papers",
    "arxiv_physics": "papers",
    "biorxiv_all": "papers",
    "ao3_english": "fiction",
    "ao3_nonenglish": "fiction",
    "wikipedia_english": "wikipedia",
    "wikipedia_nonenglish": "wikipedia",
    "bbc_news": "news",
    "github_markdown": "markdown",
}
DOMAIN_ORDER = ("code", "papers", "fiction", "wikipedia", "news", "markdown")


def uncheatable_path(holdout_dir: str | Path) -> Path:
    return Path(holdout_dir) / UNCHEATABLE_DIRNAME / UNCHEATABLE_FILE


def build_uncheatable_dataset(
    parquet_path: str | Path,
    out_path: str | Path,
    tokenizer: Any,
    *,
    prefix_token_id: int = PREFIX_TOKEN_ID,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, Any]:
    """Freeze the UncheatableEval documents (text token ids + UTF-8 byte counts)."""
    import pyarrow.parquet as pq

    raw = Path(parquet_path).read_bytes()
    parquet_sha = hashlib.sha256(raw).hexdigest()
    rows = pq.read_table(str(parquet_path)).to_pylist()
    docs: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        text = r["content"]
        cat = str(r["category"])
        ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
        if len(ids) < 2:
            raise ValueError(f"document {i} too short")
        docs.append(
            {
                "i": i,
                "category": cat,
                "domain": DOMAIN_OF_CATEGORY.get(cat, cat),
                "date": r.get("date"),
                "n_bytes": len(text.encode("utf-8")),
                "ids": ids,
            }
        )
    payload = {
        "benchmark": UNCHEATABLE_KEY,
        "version": 1,
        "source_dataset": SOURCE_DATASET,
        "source_revision": SOURCE_REVISION,
        "source_parquet_sha256": parquet_sha,
        "field": "content",
        "chunk_size": int(chunk_size),
        "prefix_token_id": int(prefix_token_id),
        "bos_mode": BOS_MODE,
        "n_docs": len(docs),
        "n_bytes": sum(d["n_bytes"] for d in docs),
        "n_tokens": sum(len(d["ids"]) for d in docs),
        "max_doc_tokens": max(len(d["ids"]) for d in docs),
        "docs": docs,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o600)
    tmp.replace(out)
    meta = {k: v for k, v in payload.items() if k != "docs"}
    meta["sha256"] = hashlib.sha256(data).hexdigest()
    meta["categories"] = sorted({d["category"] for d in docs})
    return meta


def load_uncheatable_dataset(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare_uncheatable_requests(
    dataset: dict[str, Any],
) -> tuple[list[list[int]], list[int], list[int]]:
    """Return (sequences, start_indices, doc_index_per_sequence).

    Each sequence is [prefix] + chunk and scoring starts at index 1, so every
    text token is scored given at least the prefix token, exactly as the official
    evaluator does for add_* bos modes.
    """
    prefix = int(dataset.get("prefix_token_id", PREFIX_TOKEN_ID))
    chunk = int(dataset.get("chunk_size", CHUNK_SIZE))
    seqs: list[list[int]] = []
    starts: list[int] = []
    doc_idx: list[int] = []
    for di, d in enumerate(dataset["docs"]):
        ids = [int(t) for t in d["ids"]]
        for begin in range(0, len(ids), chunk):
            seqs.append([prefix] + ids[begin : begin + chunk])
            starts.append(1)
            doc_idx.append(di)
    return seqs, starts, doc_idx


def _bpb(nll_nats: float, n_bytes: int) -> Optional[float]:
    if n_bytes <= 0:
        return None
    return nll_nats / LN2 / n_bytes


def aggregate_uncheatable(
    dataset: dict[str, Any],
    logliks: Sequence[float],
    doc_idx: Sequence[int],
) -> dict[str, Any]:
    docs = dataset["docs"]
    doc_nll = [0.0] * len(docs)
    for ll, di in zip(logliks, doc_idx):
        doc_nll[di] += -float(ll)
    total_nll = sum(doc_nll)
    total_bytes = sum(int(d["n_bytes"]) for d in docs)

    def group(key: str) -> dict[str, Any]:
        acc: dict[str, list[float]] = {}
        for d, nll in zip(docs, doc_nll):
            g = acc.setdefault(str(d[key]), [0.0, 0.0, 0.0])
            g[0] += nll
            g[1] += int(d["n_bytes"])
            g[2] += 1
        out: dict[str, Any] = {}
        for name, (nll, nb, n) in acc.items():
            v = _bpb(nll, int(nb))
            out[name] = {
                "bpb": round(v, 6) if v is not None else None,
                "n_bytes": int(nb),
                "n_docs": int(n),
                "nll_nats": round(nll, 4),
            }
        return out

    domains = group("domain")
    ordered = {k: domains[k] for k in DOMAIN_ORDER if k in domains}
    for k in sorted(domains):
        ordered.setdefault(k, domains[k])
    overall = _bpb(total_nll, total_bytes)
    return {
        "bpb": round(overall, 6) if overall is not None else None,
        "n_docs": len(docs),
        "n_bytes": int(total_bytes),
        "n_tokens": sum(len(d["ids"]) for d in docs),
        "n_sequences": len(logliks),
        "nll_nats": round(total_nll, 4),
        "domains": ordered,
        "categories": dict(sorted(group("category").items())),
        "chunk_size": int(dataset.get("chunk_size", CHUNK_SIZE)),
        "bos_mode": dataset.get("bos_mode", BOS_MODE),
        "source_dataset": dataset.get("source_dataset", SOURCE_DATASET),
    }


def score_uncheatable(
    scorer: Any,
    holdout_dir: str | Path,
    *,
    batch_size: int = 4,
    log: Callable[[str], None] = print,
) -> Optional[dict[str, Any]]:
    """Score the frozen UncheatableEval set; returns None if it is not installed."""
    import time

    path = uncheatable_path(holdout_dir)
    if not path.is_file():
        return None
    t0 = time.monotonic()
    ds = load_uncheatable_dataset(path)
    seqs, starts, doc_idx = prepare_uncheatable_requests(ds)
    lls = scorer.score_spans(seqs, starts, batch_size=batch_size)
    res = aggregate_uncheatable(ds, lls, doc_idx)
    dom = " ".join(f"{k}={v['bpb']:.4f}" for k, v in res["domains"].items() if v["bpb"] is not None)
    log(
        f"[benchmarks] uncheatable_bpb: bpb={res['bpb']:.4f} ({dom}) "
        f"docs={res['n_docs']} bytes={res['n_bytes']} in {time.monotonic() - t0:.1f}s"
    )
    return res
