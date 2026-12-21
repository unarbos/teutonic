"""Compact single-line SCREENED OUT rejection reasons in the dashboard template."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).resolve().parents[1] / "src" / "teutonic_m1" / "dashboard" / "template.html"

CASES = [
    ("commitment_mismatch: expected prefix " + "a" * 64 + ", got " + "b" * 64, "commitment mismatch"),
    ("invalid_adapter: lora_layer_norm_exceeded: 'base_model.model.lm_head' effective norm 1.7e+04 > max_lora_layer_norm=1500.0", "norm cap exceeded"),
    ("invalid_adapter: lora_total_norm_exceeded: total effective norm 3000 > max_lora_total_norm=2000.0", "norm cap exceeded"),
    ("invalid_adapter: cancelling update with uid=273, residual=0", "cancelling pair (uid 273)"),
    ("invalid_adapter: cancelling group uids=[1, 2, 3], residual=0.0069", "cancelling group"),
    ("opposing_pair_negative_cosine: uid=2 cos=-1.0", "opposing pair"),
    ("invalid_adapter: opposing large-norm pair with uid=1173, cosine=-0.99, residual=0.010001", "opposing pair"),
    ("download failed: 404 Not Found", "download failed"),
    ("invalid_adapter: sha " + "c" * 64 + " bad", "sha bad"),
    ("invalid_adapter: " + "x" * 60, "x" * 35 + "\u2026"),
]


def _helper_source() -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    start = html.index("function shortRejectReason(")
    end = html.index("\n}\n", start) + 3
    return html[start:end]


def test_reject_reason_renders_inline_single_line() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    assert 'reason.className = "reject-tag";' in html
    assert "reason.title = String(r.reject_reason);" in html
    assert ".reject-tag{" in html and "white-space:nowrap" in html.split(".reject-tag{", 1)[1].split("}", 1)[0]
    assert 'reason.className = "mono";' not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_short_reject_reason_labels() -> None:
    script = _helper_source() + "\nconst cases = " + json.dumps([c[0] for c in CASES]) + ";\nconsole.log(JSON.stringify(cases.map(shortRejectReason)));\n"
    out = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True).stdout
    assert json.loads(out) == [c[1] for c in CASES]
