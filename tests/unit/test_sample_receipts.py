import base64
import gzip
import hashlib
import io
import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from teutonic.evaluation.packed_text import Document, canonical, digest
from teutonic.evaluation.sample_receipts import sample_receipt, verify_receipt


def private_fixture():
    objects, blobs, entries, docs = {}, {}, [], []
    dtype = [["source_row", "<u8"], ["char_count", "<u8"]]
    src = {"source_repo": "example/corpus", "source_revision": "a" * 40,
           "text_column": "body", "rendering_policy": "utf8", "source_filter": "keep"}

    def blob(path, raw):
        blobs[path] = raw
        sha = hashlib.sha256(raw).hexdigest()
        return {"path": path, "size_bytes": len(raw), "sha256": sha, "etag": sha}

    for i in range(2):
        data = io.BytesIO()
        np.save(data, np.array([(10 + i, 5)], dtype=[tuple(field) for field in dtype]))
        sidecar = blob(f"sidecar-{i}", data.getvalue())
        path, file = f"index/{i}", f"train/{i}.parquet"
        objects[path] = {"sha256": str(i) * 64, "document_count": 1}
        entries.append({
            "source": 0, "source_file": file, "index_path": path, "index_sha256": objects[path]["sha256"],
            "object": {**sidecar, "document_count": 1, "shard_id": i},
        })
        identity = digest(dict(src, source_row=10 + i, source_file=file))
        docs.append(Document(identity, "private", "split", "private/" + path, 0, i, 0, 5, 3, "a" * 64))
    partitions = blob("partitions", b"\n".join(map(canonical, entries)))
    schema = blob("schema", canonical({"format": "teutonic-aligned-provenance-v2", "alignment": "index-row",
                                       "sources": [src], "dtype": dtype, "partitions": partitions}))
    reader = SimpleNamespace(read=lambda obj, start, size: blobs[obj["path"]][start:start + size])
    source = SimpleNamespace(reader=reader, objects=objects, manifest={"provenance": {"schema": schema}},
                             pin={"bucket": "dataset-priv", "sha256": "f" * 64})
    return SimpleNamespace(sources={"private": source}), docs, blobs


def test_private_receipt_overlaps_partitions_and_preserves_receipt_bytes():
    dataset, docs, blobs = private_fixture()
    second = Event()

    def read(obj, start, size):
        if obj["path"] == "sidecar-0":
            assert second.wait(3), "unrelated partitions were read serially"
        if obj["path"] == "sidecar-1":
            second.set()
        return blobs[obj["path"]][start:start + size]

    dataset.sources["private"].reader.read = read
    ordered = docs * 130
    progress = []
    receipt = sample_receipt(dataset, ordered, on_progress=progress.append)
    body = base64.b64decode(receipt["gzip_base64"])
    verify_receipt(body, receipt["metadata"])
    assert progress == [0, 256, 260]
    # Captured from the serial receipt writer for this input and document order.
    assert receipt["metadata"]["sha256"] == "958016febd164f0a293ba3f7e887aa3245c43e6e7557fd356ce2779d3392420a"
    rows = [json.loads(line) for line in gzip.decompress(body).splitlines()]
    assert [row["upstream"]["row"] for row in rows] == [10, 11] * 130


@pytest.mark.parametrize("damage,error", [("schema", "checksum"), ("partitions", "checksum"),
                                           ("doc_id", "locator"), ("shard_id", "alignment")])
def test_private_receipt_fails_closed(damage, error):
    dataset, docs, blobs = private_fixture()
    if damage in blobs:
        blobs[damage] = b"x" * len(blobs[damage])
    else:
        docs[1] = replace(docs[1], **{damage: "0" * 64 if damage == "doc_id" else 7})
    progress = []
    with pytest.raises(ValueError, match=error):
        sample_receipt(dataset, docs, on_progress=progress.append)
    assert progress == [0]
