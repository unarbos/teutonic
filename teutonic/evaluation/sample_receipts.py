"""Public verification records for selected whole documents."""
import base64
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from urllib.parse import quote

import numpy as np

from .packed_text import BUCKETS, IndexPages, Partition, canonical, digest, relative_path


PUBLIC_ORIGINS = {
    "dataset": "https://pub-41c7413282854bc5816ba78e1e21eec8.r2.dev/",
    "code": "https://pub-64e3f687d8a2411ca8595bc760d31654.r2.dev/",
}


class PrivateProvenance:
    def __init__(self, dataset):
        self.dataset = dataset
        self.pages = IndexPages(dataset.reader, 32 * 1024 * 1024)
        self.parts = {}
        def verified(obj):
            raw = dataset.reader.read(obj, 0, obj["size_bytes"])
            if hashlib.sha256(raw).hexdigest() != obj["sha256"]:
                raise ValueError("private provenance checksum mismatch")
            return raw
        schema = json.loads(verified(dataset.manifest["provenance"]["schema"]))
        if (schema["format"] != "teutonic-aligned-provenance-v2" or schema["alignment"] != "index-row"
                or schema["dtype"] != [["source_row", "<u8"], ["char_count", "<u8"]]):
            raise ValueError("unsupported private provenance layout")
        self.sources = schema["sources"]
        self.entries = {}
        for line in verified(schema["partitions"]).splitlines():
            entry = json.loads(line)
            path = entry["index_path"]
            if path in self.entries or entry["index_sha256"] != dataset.objects[path]["sha256"]:
                raise ValueError("private provenance partition mismatch")
            self.entries[path] = entry

    def locator(self, doc, path):
        entry = self.entries[path]
        if path not in self.parts:
            obj = entry["object"]
            if obj["shard_id"] != doc.shard_id or obj["document_count"] != self.dataset.objects[path]["document_count"]:
                raise ValueError("private provenance alignment mismatch")
            self.parts[path] = Partition(self.dataset.reader, obj, pages=self.pages,
                                        dtype=np.dtype([("source_row", "<u8"), ("char_count", "<u8")]))
        row = self.parts[path].row(doc.row)
        src = self.sources[entry["source"]]
        repo, revision = src["source_repo"], src["source_revision"]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("invalid upstream source")
        file = relative_path(entry["source_file"])
        identity = {"source_repo": repo, "source_revision": revision, "source_file": file,
                    "source_row": int(row["source_row"]), "text_column": src["text_column"],
                    "rendering_policy": src["rendering_policy"]}
        if "source_filter" in src:
            identity["source_filter"] = src["source_filter"]
        if digest(identity) != doc.doc_id:
            raise ValueError("private source locator differs from sampled document ID")
        return {"repo": repo, "revision": revision, "file": file, "row": int(row["source_row"]),
                "text_column": src["text_column"], "url": f"https://huggingface.co/datasets/{repo}/blob/{revision}/{quote(file)}"}


def sample_receipt(dataset, documents):
    counts, private = Counter(), {}
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=4) as stream:
        for i, doc in enumerate(documents, 1):
            if dataset.sources:
                name, path = doc.partition.split("/", 1)
                source = dataset.sources[name]
            else:
                source, path = dataset, doc.partition
                name = source.reader.prefix.rstrip("/")
            counts[name] += 1
            record = {"sample": i, "source_id": name, "release_sha256": source.pin["sha256"],
                      "dataset": doc.dataset, "split": doc.category, "doc_id": doc.doc_id,
                      "length_bucket": next(label for label, lo, hi, _ in BUCKETS if lo <= doc.original_mimo_token_count <= hi),
                      "utf8_bytes": doc.byte_length, "text_sha256": doc.text_sha256}
            bucket = source.pin["bucket"]
            if bucket == "dataset-priv":
                if name not in private:
                    private[name] = PrivateProvenance(source)
                record["upstream"] = private[name].locator(doc, path)
            else:
                shard = relative_path(source.texts[doc.shard_id]["path"])
                record["packed"] = {"url": PUBLIC_ORIGINS[bucket] + quote(source.reader.prefix + shard),
                                    "byte_offset": doc.byte_offset, "byte_length": doc.byte_length}
                record["index"] = {"url": PUBLIC_ORIGINS[bucket] + quote(source.reader.prefix + path), "row": doc.row}
            stream.write(canonical(record) + b"\n")
    body = buf.getvalue()
    return {"metadata": {"schema_version": 1, "documents": len(documents), "sources": dict(counts),
                         "sha256": hashlib.sha256(body).hexdigest()},
            "gzip_base64": base64.b64encode(body).decode("ascii")}


def verify_receipt(body, metadata):
    """Check the public field contract before the publisher writes to its bucket."""
    common = {"sample", "source_id", "release_sha256", "dataset", "split", "doc_id",
              "length_bucket", "utf8_bytes", "text_sha256"}
    counts = Counter()
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
        for i in range(1, metadata["documents"] + 1):
            line = stream.readline(16 * 1024)
            if not line.endswith(b"\n"):
                raise ValueError("invalid sample receipt row length or count")
            record = json.loads(line)
            if (record.get("sample") != i or record.get("length_bucket") not in {b[0] for b in BUCKETS}
                    or any(not re.fullmatch(r"[a-f0-9]{64}", record[k]) for k in ("release_sha256", "doc_id", "text_sha256"))):
                raise ValueError("invalid sample receipt identity")
            fields = record.keys() - common
            if fields == {"upstream"}:
                upstream = record["upstream"]
                if (set(upstream) != {"repo", "revision", "file", "row", "text_column", "url"}
                        or not upstream["url"].startswith("https://huggingface.co/datasets/")):
                    raise ValueError("invalid upstream sample locator")
            elif fields == {"packed", "index"}:
                packed, index = record["packed"], record["index"]
                if (set(packed) != {"url", "byte_offset", "byte_length"} or set(index) != {"url", "row"}
                        or packed["byte_length"] != record["utf8_bytes"]
                        or not all(obj["url"].startswith(tuple(PUBLIC_ORIGINS.values())) for obj in (packed, index))):
                    raise ValueError("invalid public sample locator")
            else:
                raise ValueError("unapproved sample receipt fields")
            if not common <= record.keys():
                raise ValueError("missing sample receipt fields")
            counts[record["source_id"]] += 1
        if stream.read(1) or dict(counts) != metadata["sources"] or metadata["schema_version"] != 1:
            raise ValueError("sample receipt counts or schema differ")
