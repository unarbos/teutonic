"""Deterministic dataset builders for SN3 Mechanism 1 holdout benchmarks.

Zero external dataset-library dependencies (uses pure requests + stdlib).
Builds and freezes four fixed benchmark files under `holdout_dir`:
  1. private_ppl_v1.jsonl + private_ppl_v1.tokens.json (chmod 600, NEVER published)
     Disjoint post-2025 text from 2026 arXiv papers + 2025-2026 Wikipedia Current Events.
  2. benchmarks/hellaswag_val_1000.json (Rowan/hellaswag val, fixed 1,000-example subset)
  3. benchmarks/arc_challenge_test_full.json (allenai/ai2_arc ARC-Challenge full 1,172 test)
  4. benchmarks/mmlu_5shot_1140.json (cais/mmlu 5-shot, 20/subject x 57 subjects = 1,140)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import requests

from teutonic_m1.config import EOS_TOKEN_ID, TOKENIZER_REPO, TOKENIZER_REVISION

USER_AGENT = "teutonic-m1-holdout-bench/1.0 (https://teutonic.ai)"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_SPLITS_API = "https://datasets-server.huggingface.co/splits"
HELLASWAG_VAL_JSONL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"

ARXIV_CATEGORIES = (
    "cs.AI",
    "cs.LG",
    "cs.CL",
    "math.CO",
    "physics.gen-ph",
    "q-bio.NC",
    "stat.ML",
    "econ.TH",
)

WIKI_2025_2026_PAGES = (
    "2026",
    "2025",
    "2026_in_science",
    "2025_in_science",
    "2026_in_spaceflight",
    "2025_in_spaceflight",
    "2026_in_artificial_intelligence",
    "2025_in_artificial_intelligence",
    "Portal:Current_events/2026_January",
    "Portal:Current_events/2026_February",
    "Portal:Current_events/2026_March",
    "Portal:Current_events/2026_April",
    "Portal:Current_events/2026_May",
    "Portal:Current_events/2026_June",
    "Portal:Current_events/2026_July",
    "Portal:Current_events/2026_August",
    "Portal:Current_events/2026_September",
    "Portal:Current_events/2026_October",
    "Portal:Current_events/2026_November",
    "Portal:Current_events/2026_December",
    "Portal:Current_events/2025_July",
    "Portal:Current_events/2025_August",
    "Portal:Current_events/2025_September",
    "Portal:Current_events/2025_October",
    "Portal:Current_events/2025_November",
    "Portal:Current_events/2025_December",
)

MMLU_CHOICES = (" A", " B", " C", " D")
MMLU_LETTERS = ("A", "B", "C", "D")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pinned_tokenizer(local_checkpoint_dir: Optional[str | Path] = None):
    """Load the pinned Teutonic tokenizer (prefers local checkpoint dir if provided)."""
    from transformers import AutoTokenizer

    if local_checkpoint_dir is not None and (Path(local_checkpoint_dir) / "tokenizer.json").is_file():
        return AutoTokenizer.from_pretrained(str(local_checkpoint_dir), trust_remote_code=True)
    return AutoTokenizer.from_pretrained(
        TOKENIZER_REPO,
        revision=TOKENIZER_REVISION,
        trust_remote_code=True,
    )


def hellaswag_preprocess(text: str) -> str:
    """Standard lm-eval-harness HellaSwag preprocessing."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def _hf_get_rows(
    sess: requests.Session,
    dataset: str,
    config: str,
    split: str,
    *,
    max_rows: Optional[int] = None,
    page_size: int = 100,
    timeout: float = 45.0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        length = page_size if max_rows is None else min(page_size, max_rows - len(rows))
        if length <= 0:
            break
        for attempt in range(5):
            resp = sess.get(
                HF_ROWS_API,
                params={
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": length,
                },
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            break
        data = resp.json()
        batch = [item["row"] for item in data.get("rows") or []]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        total = data.get("num_rows_total")
        if total is not None and offset >= int(total):
            break
        if len(batch) < length:
            break
    return rows


def build_hellaswag_subset(
    out_path: Path,
    *,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    rows = _hf_get_rows(sess, "Rowan/hellaswag", "default", "validation", max_rows=max(2000, n_samples))
    rows.sort(key=lambda r: int(r["ind"]))
    rng = random.Random(seed)
    rng.shuffle(rows)
    selected = rows[:n_samples]

    examples: list[dict[str, Any]] = []
    for r in selected:
        ctx_a = str(r["ctx_a"])
        ctx_b = str(r["ctx_b"])
        ctx = ctx_a + " " + (ctx_b[:1].upper() + ctx_b[1:] if ctx_b else "")
        activity = str(r.get("activity_label") or "").strip()
        full_ctx = hellaswag_preprocess(f"{activity}: {ctx}" if activity else ctx)
        endings = [" " + hellaswag_preprocess(str(e)) for e in r["endings"]]
        examples.append(
            {
                "id": str(r["ind"]),
                "context": full_ctx,
                "choices": endings,
                "gold": int(r["label"]),
            }
        )

    payload = {
        "benchmark": "hellaswag",
        "source": "Rowan/hellaswag",
        "split": "validation",
        "subset": f"fixed_{len(examples)}_seed_{seed}",
        "n_samples": len(examples),
        "seed": seed,
        "examples": examples,
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return {
        "n_samples": len(examples),
        "subset": payload["subset"],
        "sha256": sha256_bytes(raw),
    }


def build_arc_challenge_full(out_path: Path) -> dict[str, Any]:
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    rows = _hf_get_rows(sess, "allenai/ai2_arc", "ARC-Challenge", "test")
    rows.sort(key=lambda r: str(r["id"]))

    examples: list[dict[str, Any]] = []
    for r in rows:
        ch = r["choices"]
        labels = [str(x) for x in ch["label"]]
        texts = [str(x) for x in ch["text"]]
        ans = str(r["answerKey"])
        if ans not in labels:
            continue
        examples.append(
            {
                "id": str(r["id"]),
                "context": f"Question: {str(r['question']).strip()}\nAnswer:",
                "choices": [" " + t.strip() for t in texts],
                "gold": labels.index(ans),
            }
        )

    payload = {
        "benchmark": "arc_challenge",
        "source": "allenai/ai2_arc:ARC-Challenge",
        "split": "test",
        "subset": f"full_test_{len(examples)}",
        "n_samples": len(examples),
        "examples": examples,
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return {
        "n_samples": len(examples),
        "subset": payload["subset"],
        "sha256": sha256_bytes(raw),
    }


def _format_mmlu_question(row: dict[str, Any], include_answer: bool) -> str:
    q = str(row["question"]).strip()
    ch = [str(c).strip() for c in row["choices"]]
    lines = [q]
    for letter, text in zip(MMLU_LETTERS, ch):
        lines.append(f"{letter}. {text}")
    if include_answer:
        lines.append(f"Answer: {MMLU_LETTERS[int(row['answer'])]}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def build_mmlu_5shot_subset(
    out_path: Path,
    *,
    per_subject: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    import csv
    import io
    import tarfile

    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    resp = sess.get("https://people.eecs.berkeley.edu/~hendrycks/data.tar", timeout=120)
    resp.raise_for_status()

    dev_by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test_by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}

    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".csv"):
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[-2] not in ("dev", "test"):
                continue
            split = parts[-2]
            fname = parts[-1]
            suffix = f"_{split}.csv"
            if not fname.endswith(suffix):
                continue
            subj = fname[: -len(suffix)]
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            reader = csv.reader(io.TextIOWrapper(fobj, encoding="utf-8"))
            for row in reader:
                if len(row) < 6:
                    continue
                ans = letter_to_idx.get(row[5].strip().upper())
                if ans is None:
                    continue
                item = {
                    "question": row[0],
                    "choices": [row[1], row[2], row[3], row[4]],
                    "answer": ans,
                }
                if split == "dev":
                    dev_by_subj[subj].append(item)
                else:
                    test_by_subj[subj].append(item)

    subjects = sorted(test_by_subj.keys())
    if not subjects:
        raise RuntimeError("No MMLU subjects parsed from data.tar")

    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    for subj in subjects:
        subj_label = subj.replace("_", " ")
        header = f"The following are multiple choice questions (with answers) about {subj_label}.\n\n"
        few_shot_str = "\n\n".join(
            _format_mmlu_question(r, include_answer=True) for r in dev_by_subj.get(subj, [])[:5]
        )
        prefix = header + (few_shot_str + "\n\n" if few_shot_str else "")

        s_rows = list(test_by_subj[subj])
        s_rows.sort(key=lambda r: str(r["question"]))
        rng.shuffle(s_rows)
        for idx, r in enumerate(s_rows[:per_subject]):
            ctx = prefix + _format_mmlu_question(r, include_answer=False)
            examples.append(
                {
                    "id": f"{subj}:{idx}",
                    "subject": subj,
                    "context": ctx,
                    "choices": list(MMLU_CHOICES),
                    "gold": int(r["answer"]),
                }
            )

    payload = {
        "benchmark": "mmlu_5shot",
        "source": "hendrycks/mmlu",
        "split": "test",
        "n_shot": 5,
        "subjects": len(subjects),
        "per_subject": per_subject,
        "subset": f"stratified_{per_subject}_per_subject_{len(examples)}_seed_{seed}",
        "n_samples": len(examples),
        "seed": seed,
        "examples": examples,
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return {
        "n_samples": len(examples),
        "subset": payload["subset"],
        "sha256": sha256_bytes(raw),
    }


def _fetch_arxiv_2025_2026_docs(max_per_cat: int = 120) -> list[dict[str, Any]]:
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for cat in ARXIV_CATEGORIES:
        url = (
            "https://export.arxiv.org/api/query"
            f"?search_query=cat:{cat}&sortBy=submittedDate&sortOrder=descending&max_results={max_per_cat}"
        )
        try:
            resp = sess.get(url, timeout=45)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            for entry in root.findall("atom:entry", ns):
                eid = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                pub = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
                if not eid or eid in seen_ids:
                    continue
                if not (pub.startswith("2025-") or pub.startswith("2026-")):
                    continue
                title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
                summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
                if len(summary) < 200:
                    continue
                seen_ids.add(eid)
                docs.append(
                    {
                        "source": f"arxiv:{cat}",
                        "published": pub,
                        "id": eid,
                        "text": f"{title}\n\n{summary}",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[holdout] WARNING: arxiv fetch failed for {cat}: {exc}")
        time.sleep(1.0)
    return docs


def _fetch_wikipedia_2025_2026_docs() -> list[dict[str, Any]]:
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    docs: list[dict[str, Any]] = []
    for title in WIKI_2025_2026_PAGES:
        try:
            resp = sess.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": "1",
                    "titles": title,
                    "format": "json",
                    "redirects": "1",
                },
                timeout=30,
            )
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                if "missing" in page:
                    continue
                extract = (page.get("extract") or "").strip()
                if len(extract) < 500:
                    continue
                docs.append(
                    {
                        "source": "wikipedia:2025-2026",
                        "published": "2025-2026",
                        "id": f"wiki:{page.get('title', title)}",
                        "text": f"{page.get('title', title)}\n\n{extract}",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[holdout] WARNING: wikipedia fetch failed for {title}: {exc}")
        time.sleep(0.25)
    return docs


def build_private_holdout_ppl(
    jsonl_path: Path,
    tokens_path: Path,
    tokenizer: Any,
    *,
    n_sequences: int = 128,
    seq_len: int = 2048,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Fetch, freeze (chmod 600), and pre-tokenize the private disjoint holdout corpus."""
    docs = _fetch_arxiv_2025_2026_docs() + _fetch_wikipedia_2025_2026_docs()
    if not docs:
        raise RuntimeError("Failed to fetch any post-2025 holdout documents")

    docs.sort(key=lambda d: (d["source"], d["id"]))
    rng = random.Random(seed)
    rng.shuffle(docs)

    target_tokens = n_sequences * seq_len
    packed_tokens: list[int] = []
    used_docs: list[dict[str, Any]] = []
    source_counts: dict[str, int] = defaultdict(int)

    for d in docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        if len(ids) < 32:
            continue
        packed_tokens.extend(ids)
        packed_tokens.append(int(EOS_TOKEN_ID))
        used_docs.append(d)
        source_counts[d["source"].split(":")[0]] += 1
        if len(packed_tokens) >= target_tokens:
            break

    if len(packed_tokens) < target_tokens:
        raise RuntimeError(
            f"Not enough holdout tokens collected: got {len(packed_tokens)}, need {target_tokens}"
        )

    sequences = [
        packed_tokens[i * seq_len : (i + 1) * seq_len]
        for i in range(n_sequences)
    ]

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_bytes = "".join(json.dumps(d, sort_keys=True) + "\n" for d in used_docs).encode("utf-8")
    jsonl_path.write_bytes(jsonl_bytes)
    os.chmod(jsonl_path, 0o600)

    tok_payload = {
        "benchmark": "private_ppl",
        "version": 1,
        "tokenizer_repo": TOKENIZER_REPO,
        "tokenizer_revision": TOKENIZER_REVISION,
        "eos_token_id": EOS_TOKEN_ID,
        "n_sequences": n_sequences,
        "seq_len": seq_len,
        "n_scored_tokens": n_sequences * (seq_len - 1),
        "n_documents": len(used_docs),
        "source_counts": dict(source_counts),
        "source_summary": "Private post-2025 arXiv + Wikipedia Current Events (disjoint from teutonic-text)",
        "jsonl_sha256": sha256_bytes(jsonl_bytes),
        "sequences": sequences,
    }
    tok_bytes = (json.dumps(tok_payload, sort_keys=True) + "\n").encode("utf-8")
    tokens_path.write_bytes(tok_bytes)
    os.chmod(tokens_path, 0o600)

    return {
        "n_samples": n_sequences,
        "n_tokens": n_sequences * (seq_len - 1),
        "subset": f"{n_sequences}x{seq_len}_post2025_private",
        "source_summary": tok_payload["source_summary"],
        "sha256": sha256_bytes(tok_bytes),
    }


def prepare_all_datasets(
    holdout_dir: str | Path,
    *,
    local_checkpoint_dir: Optional[str | Path] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build and freeze all 4 benchmark datasets under `holdout_dir`."""
    root = Path(holdout_dir)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    bdir = root / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path = root / "datasets_meta.json"

    meta: dict[str, Any] = {}
    if meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ppl_jsonl = root / "private_ppl_v1.jsonl"
    ppl_tokens = root / "private_ppl_v1.tokens.json"
    if force or not ppl_tokens.is_file():
        print("[prepare] Building private post-2025 holdout perplexity corpus...", flush=True)
        tok = load_pinned_tokenizer(local_checkpoint_dir)
        meta["private_ppl"] = build_private_holdout_ppl(ppl_jsonl, ppl_tokens, tok)
        print(f"[prepare] private_ppl ready: {meta['private_ppl']}", flush=True)

    hs_path = bdir / "hellaswag_val_1000.json"
    if force or not hs_path.is_file():
        print("[prepare] Building HellaSwag 1,000-example val subset...", flush=True)
        meta["hellaswag"] = build_hellaswag_subset(hs_path)
        print(f"[prepare] hellaswag ready: {meta['hellaswag']}", flush=True)

    arc_path = bdir / "arc_challenge_test_full.json"
    if force or not arc_path.is_file():
        print("[prepare] Building ARC-Challenge full test split...", flush=True)
        meta["arc_challenge"] = build_arc_challenge_full(arc_path)
        print(f"[prepare] arc_challenge ready: {meta['arc_challenge']}", flush=True)

    mmlu_path = bdir / "mmlu_5shot_1140.json"
    if force or not mmlu_path.is_file():
        print("[prepare] Building MMLU 5-shot stratified 1,140-example subset...", flush=True)
        meta["mmlu_5shot"] = build_mmlu_5shot_subset(mmlu_path)
        print(f"[prepare] mmlu_5shot ready: {meta['mmlu_5shot']}", flush=True)

    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta
