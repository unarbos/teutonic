"""Reviewed dataset and submission contracts for the four MINI channels."""

import hashlib
import json
from pathlib import Path

from .packed_text import MIX_FORMAT, validate_mix

SHARED_FORMAT = "teutonic-mini-shared-mix-v1"
DOCUMENT_FORMATS = (MIX_FORMAT, SHARED_FORMAT)
EQUAL_CODE_SHA256 = "610574d43f32c306f5343c95a5ea564bd765279dbbeb125e826e0df7505e6bff"
SHARED_SHA256 = "5ead86dbd7549832cea6a70de4625fbf2b34a3bd206b8908771a55154b130a9c"
SEEDS = json.loads(Path(__file__).with_name("mini_seeds.json").read_bytes())
CHANNELS = {f"mini{i}": i for i in range(1, 5)}
POLICIES = {i: f"teutonic-mini-channel{i}-v1" for i in CHANNELS.values()}
MINI_BPB_THRESHOLD = 0.01


def validate_document_mix(value):
    if value.get("format") != SHARED_FORMAT:
        return validate_mix(value)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() not in (SHARED_SHA256, EQUAL_CODE_SHA256):
        raise ValueError("MINI dataset differs from the reviewed shared manifest")
    return value
