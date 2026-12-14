"""Regression tests for the token-weighted MINI Code release."""

import hashlib
import json
from copy import deepcopy

import pytest

from scripts.prepare_mini_shared import BUNDLE, review
from teutonic.evaluation.configuration import canonical_manifest_bytes
from teutonic.evaluation.mini_channels import (
    EQUAL_CODE_SHA256,
    SHARED_SHA256,
    validate_document_mix,
)
from teutonic.evaluation.packed_text import MIX_FORMAT, effective_target_tokens
from teutonic.evaluator.mini_sampling import shared_targets


def test_only_code_shares_changed_and_both_pins_remain_readable():
    raw = (BUNDLE / "manifest.json").read_bytes()
    pin = json.loads((BUNDLE / "pin.json").read_bytes())
    assert pin["sha256"] == hashlib.sha256(raw).hexdigest() == SHARED_SHA256
    assert pin["key"] == f"teutonic-text/splits/mini-shared/{SHARED_SHA256}.json"
    mix = validate_document_mix(json.loads(raw))
    code = next(group for group in mix["groups"] if group["name"] == "code")
    assert code["quota_basis_points"] == 1140
    shares = code["dataset_quota_basis_points"]
    assert shares == {"refinecode": 9344, "stack-edu": 656}
    shares.update({"refinecode": 5000, "stack-edu": 5000})
    assert hashlib.sha256(canonical_manifest_bytes(mix)).hexdigest() == EQUAL_CODE_SHA256
    validate_document_mix(mix)
    shares.update({"refinecode": 9343, "stack-edu": 657})
    with pytest.raises(ValueError, match="reviewed"):
        validate_document_mix(mix)


def test_code_uses_inventory_weights_in_each_length_bucket():
    mix = json.loads((BUNDLE / "manifest.json").read_bytes())
    sources = [s for group in mix["groups"] for s in group["dataset_quota_basis_points"]]
    counts = {"refinecode": 1032944291389, "stack-edu": 72565437502}
    total = sum(counts.get(s, 1) for s in sources)
    parent = {k: mix[k] for k in ("dataset", "sampling", "token_budget", "empty_bucket_policy")}
    parent.update(
        format=MIX_FORMAT,
        competition="main4",
        categories=[
            {
                "dataset": s,
                "category": s,
                "weight": counts.get(s, 1) / total,
                "empty_buckets": [],
                "small_buckets": [],
            }
            for s in sources
        ],
    )
    rows = review(mix, parent)
    exclusions = {"sft-reasoning": "small_buckets", "stack-edu": "empty_buckets"}
    for row in parent["categories"]:
        if row["dataset"] in exclusions:
            row[exclusions[row["dataset"]]] = ["2-4096"]
    allocations = shared_targets(mix, parent, mix["token_budget"])
    assert effective_target_tokens(allocations) == 60_000_000 - 1_920_000 - 224_352
    for bucket in ("2-4096", "4097-16384"):
        assert {
            r["dataset"]: r["effective"]
            for r in rows
            if r["bucket"] == bucket and r["group"] == "code"
        } == {"refinecode": 3195648, "stack-edu": 224352}
    wrong = deepcopy(mix)
    next(g for g in wrong["groups"] if g["name"] == "code")["dataset_quota_basis_points"] = {
        "refinecode": 5000,
        "stack-edu": 5000,
    }
    with pytest.raises(ValueError, match="MAIN4 source"):
        review(wrong, parent)
