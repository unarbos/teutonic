"""Streaming-DiLoCo model fragment partition (fragments_v1) and per-fragment stats.

Defines a fixed, versioned, contiguous partition of canonical model tensors into
fragments so miners train real multi-layer blocks (or embed / lm_head) and submit
dense single-fragment TEU2 updates.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

from teutonic_m1.model.init_checkpoint import _iter_parameter_specs
from teutonic_m1.stream.config import (
    DEFAULT_FRAGMENT_NORM_CAP_RATIO,
    DEFAULT_TEU2_INT4_SCALE_BLOCK,
    FRAGMENTS_VERSION,
)

# Canonical 35B fragments_v1 layout: 9 strictly contiguous tensor_id ranges
# covering all 381 tensors and 35,015,229,440 parameters.
#   0: embed            (id 0..0,     1 tensor,  1.246B params)
#   1: prelude_core_0_2 (id 1..55,   55 tensors, 4.782B params; prelude.0..1 + core.0..2)
#   2: core_3_7         (id 56..110, 55 tensors, 4.782B params; core.3..7)
#   3: core_8_12        (id 111..165,55 tensors, 4.782B params; core.8..12)
#   4: core_13_17       (id 166..220,55 tensors, 4.782B params; core.13..17)
#   5: core_18_22       (id 221..275,55 tensors, 4.782B params; core.18..22)
#   6: core_23_27       (id 276..330,55 tensors, 4.782B params; core.23..27)
#   7: core_28_coda     (id 331..379,49 tensors, 3.825B params; core.28..29 + coda.0..1 + norm + loop_adaln/reinj)
#   8: lm_head          (id 380..380, 1 tensor,  1.246B params)
_FRAGMENTS_35B_SPEC: tuple[tuple[int, str, str, int, int], ...] = (
    (0, "embed", "Token embeddings (model.embed_tokens.weight)", 0, 0),
    (1, "prelude_core_0_2", "Prelude layers 0-1 and core layers 0-2 (5 layers)", 1, 55),
    (2, "core_3_7", "Core layers 3-7 (5 layers)", 56, 110),
    (3, "core_8_12", "Core layers 8-12 (5 layers)", 111, 165),
    (4, "core_13_17", "Core layers 13-17 (5 layers)", 166, 220),
    (5, "core_18_22", "Core layers 18-22 (5 layers)", 221, 275),
    (6, "core_23_27", "Core layers 23-27 (5 layers)", 276, 330),
    (
        7,
        "core_28_coda",
        "Core layers 28-29, coda layers 0-1, final norm, and loop modulation (4 layers + 5 global tensors)",
        331,
        379,
    ),
    (8, "lm_head", "Output language-model head (lm_head.weight)", 380, 380),
)


@dataclass(frozen=True)
class FragmentSpec:
    """One contiguous fragment in a model partition."""

    fragment_id: int
    name: str
    description: str
    start_tensor_id: int
    end_tensor_id: int
    tensor_ids: tuple[int, ...]
    tensor_names: tuple[str, ...]
    num_params: int

    @property
    def num_tensors(self) -> int:
        return len(self.tensor_ids)

    @property
    def approx_int4_bytes(self) -> int:
        """Approximate uncompressed TEU2 int4-block (sb=64, fp32 scales) payload bytes."""
        val_bytes = (self.num_params + 1) // 2
        scale_bytes = ((self.num_params + DEFAULT_TEU2_INT4_SCALE_BLOCK - 1) // DEFAULT_TEU2_INT4_SCALE_BLOCK) * 4
        return val_bytes + scale_bytes + self.num_tensors * 24

    def to_dict(self, *, include_tensor_names: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "fragment_id": self.fragment_id,
            "name": self.name,
            "description": self.description,
            "start_tensor_id": self.start_tensor_id,
            "end_tensor_id": self.end_tensor_id,
            "num_tensors": self.num_tensors,
            "num_params": self.num_params,
            "approx_int4_bytes": self.approx_int4_bytes,
            "approx_int4_mib": round(self.approx_int4_bytes / (1024 * 1024), 1),
        }
        if include_tensor_names:
            d["tensor_names"] = list(self.tensor_names)
        return d


@dataclass(frozen=True)
class FragmentPartition:
    """Complete disjoint, exhaustive partition of a model's canonical tensors."""

    version: str
    scale: str
    num_tensors: int
    total_params: int
    fragments: tuple[FragmentSpec, ...]
    _by_id: Mapping[int, FragmentSpec]
    _by_name: Mapping[str, FragmentSpec]
    _by_tensor_id_tuple: Mapping[tuple[int, ...], FragmentSpec]

    @property
    def num_fragments(self) -> int:
        return len(self.fragments)

    def get(self, key: int | str) -> FragmentSpec:
        if isinstance(key, int):
            if key not in self._by_id:
                raise KeyError(f"Unknown fragment_id {key!r} in {self.version} ({self.scale})")
            return self._by_id[key]
        s = str(key).strip()
        if s.isdigit():
            fid = int(s)
            if fid in self._by_id:
                return self._by_id[fid]
        if s in self._by_name:
            return self._by_name[s]
        raise KeyError(f"Unknown fragment {key!r} in {self.version} ({self.scale})")

    def match_tensor_ids(self, tensor_ids: Sequence[int]) -> Optional[FragmentSpec]:
        """Return the matching FragmentSpec if tensor_ids exactly equal one fragment's IDs."""
        return self._by_tensor_id_tuple.get(tuple(int(i) for i in tensor_ids))

    def to_dict(
        self,
        *,
        include_tensor_names: bool = False,
        fragment_norm_cap_ratio: float = DEFAULT_FRAGMENT_NORM_CAP_RATIO,
        fragment_enforce_block: Optional[int] = None,
    ) -> dict[str, Any]:
        return {
            "version": self.version,
            "scale": self.scale,
            "num_fragments": self.num_fragments,
            "num_tensors": self.num_tensors,
            "total_params": self.total_params,
            "fragment_norm_cap_ratio": float(fragment_norm_cap_ratio),
            "fragment_enforce_block": int(fragment_enforce_block) if fragment_enforce_block is not None else None,
            "int4_default_scale_block": DEFAULT_TEU2_INT4_SCALE_BLOCK,
            "fragments": [f.to_dict(include_tensor_names=include_tensor_names) for f in self.fragments],
        }


def get_fragments(model_config: Any, *, version: str = FRAGMENTS_VERSION) -> FragmentPartition:
    """Build the canonical FragmentPartition for model_config (supports 35b and tiny/custom)."""
    if version != FRAGMENTS_VERSION:
        raise ValueError(f"Unsupported fragments version: {version!r}")

    specs = [
        (name, tuple(int(d) for d in shape), math.prod(int(d) for d in shape))
        for name, shape, _ in _iter_parameter_specs(model_config)
    ]
    num_tensors = len(specs)
    total_params = sum(p for _, _, p in specs)
    scale = str(getattr(model_config, "scale", "custom"))

    ranges: list[tuple[int, str, str, int, int]] = []
    if num_tensors == 381 and not getattr(model_config, "tie_word_embeddings", False):
        ranges = list(_FRAGMENTS_35B_SPEC)
    else:
        # Generic deterministic partition for tiny or custom scales:
        # embed (0), body split into ~2-6 contiguous layer blocks, lm_head (last, if untied).
        has_lm_head = (not getattr(model_config, "tie_word_embeddings", False)) and specs[-1][0] == "lm_head.weight"
        body_start = 1
        body_end = num_tensors - 2 if has_lm_head else num_tensors - 1
        ranges.append((0, "embed", "Token embeddings", 0, 0))
        # Group body tensors by physical layer prefix so layers are never split across fragments
        layer_spans: list[tuple[str, int, int]] = []
        for idx in range(body_start, body_end + 1):
            name = specs[idx][0]
            parts = name.split(".")
            if len(parts) >= 3 and parts[0] == "model" and parts[1] in ("prelude", "core", "coda"):
                key = f"{parts[1]}.{parts[2]}"
            else:
                key = "__tail__"
            if layer_spans and layer_spans[-1][0] == key:
                layer_spans[-1] = (key, layer_spans[-1][1], idx)
            else:
                layer_spans.append((key, idx, idx))
        # Merge __tail__ into the last physical layer span
        if len(layer_spans) >= 2 and layer_spans[-1][0] == "__tail__":
            prev_k, prev_s, _ = layer_spans[-2]
            _, _, tail_e = layer_spans[-1]
            layer_spans = layer_spans[:-2] + [(prev_k, prev_s, tail_e)]
        n_layers = len(layer_spans)
        n_body_frags = min(max(1, n_layers), 2 if n_layers <= 4 else 6)
        fid = 1
        for b in range(n_body_frags):
            l0 = (b * n_layers) // n_body_frags
            l1 = ((b + 1) * n_layers) // n_body_frags - 1
            if l0 > l1:
                continue
            s_id = layer_spans[l0][1]
            e_id = layer_spans[l1][2]
            fname = f"body_{b}"
            fdesc = f"Layers {layer_spans[l0][0]}..{layer_spans[l1][0]}"
            ranges.append((fid, fname, fdesc, s_id, e_id))
            fid += 1
        if has_lm_head:
            ranges.append((fid, "lm_head", "Output language-model head", num_tensors - 1, num_tensors - 1))

    frags: list[FragmentSpec] = []
    covered: set[int] = set()
    for fid, name, desc, s_id, e_id in ranges:
        t_ids = tuple(range(s_id, e_id + 1))
        for i in t_ids:
            if i in covered:
                raise ValueError(f"Overlapping tensor_id {i} in fragment partition")
            covered.add(i)
        t_names = tuple(specs[i][0] for i in t_ids)
        n_params = sum(specs[i][2] for i in t_ids)
        frags.append(
            FragmentSpec(
                fragment_id=fid,
                name=name,
                description=desc,
                start_tensor_id=s_id,
                end_tensor_id=e_id,
                tensor_ids=t_ids,
                tensor_names=t_names,
                num_params=n_params,
            )
        )

    if len(covered) != num_tensors:
        raise ValueError(f"Fragment partition covers {len(covered)} != {num_tensors} tensors")

    return FragmentPartition(
        version=version,
        scale=scale,
        num_tensors=num_tensors,
        total_params=total_params,
        fragments=tuple(frags),
        _by_id={f.fragment_id: f for f in frags},
        _by_name={f.name: f for f in frags},
        _by_tensor_id_tuple={f.tensor_ids: f for f in frags},
    )


def build_fragments_stats(
    partition: FragmentPartition,
    updates: Iterable[Mapping[str, Any]],
    scores_by_seq: Mapping[int, Mapping[str, Any]],
    *,
    after_seq: int = 0,
    recent_window: int = 5,
    generated_at_utc: Optional[str] = None,
) -> dict[str, Any]:
    """Compute per-fragment public stats (stream/fragments_stats.json) for the active run."""
    now = generated_at_utc or (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    per_frag: dict[int, list[dict[str, Any]]] = {f.fragment_id: [] for f in partition.fragments}
    head_seq = int(after_seq)
    for u in updates:
        seq = int(u.get("seq", 0))
        if seq > head_seq:
            head_seq = seq
        if seq <= int(after_seq):
            continue
        if str(u.get("entry_type", "update")) != "update":
            continue
        fid = u.get("fragment_id")
        if fid is None:
            continue
        fid_int = int(fid)
        if fid_int not in per_frag:
            continue
        sc = scores_by_seq.get(seq) or {}
        per_frag[fid_int].append(
            {
                "seq": seq,
                "uid": int(u.get("uid", -1)),
                "hotkey": str(u.get("hotkey", "")),
                "block_number": int(u.get("block_number", 0)),
                "applied_at_utc": u.get("applied_at_utc"),
                "delta_loss": sc.get("delta_loss"),
                "credit": sc.get("credit"),
                "crowned": sc.get("crowned"),
            }
        )

    rows: list[dict[str, Any]] = []
    for f in partition.fragments:
        hist = sorted(per_frag[f.fragment_id], key=lambda r: r["seq"])
        last = hist[-1] if hist else None
        recent = hist[-recent_window:]
        scored = [r for r in hist if r["credit"] is not None]
        recent_scored = [r for r in recent if r["credit"] is not None]
        cum_credit = sum(float(r["credit"]) for r in scored)
        cum_delta = sum(float(r["delta_loss"]) for r in scored if r["delta_loss"] is not None)
        rec_credit = sum(float(r["credit"]) for r in recent_scored)
        rec_delta = sum(float(r["delta_loss"]) for r in recent_scored if r["delta_loss"] is not None)
        recent_miners = []
        seen_u: set[int] = set()
        for r in reversed(recent):
            if r["uid"] not in seen_u:
                seen_u.add(r["uid"])
                recent_miners.append({"uid": r["uid"], "hotkey": r["hotkey"], "seq": r["seq"]})
        rows.append(
            {
                "fragment_id": f.fragment_id,
                "name": f.name,
                "num_tensors": f.num_tensors,
                "num_params": f.num_params,
                "update_count": len(hist),
                "last_seq": last["seq"] if last else None,
                "last_block": last["block_number"] if last else None,
                "last_updated_at_utc": last["applied_at_utc"] if last else None,
                "staleness_updates": (head_seq - last["seq"]) if last else None,
                "cumulative_credit": round(cum_credit, 6),
                "cumulative_delta_loss": round(cum_delta, 6),
                "recent_credit": round(rec_credit, 6),
                "recent_delta_loss": round(rec_delta, 6),
                "recent_miners": recent_miners,
            }
        )

    # Sort stalest-first helper list (never-updated first, then lowest last_seq)
    stalest_order = [
        r["fragment_id"]
        for r in sorted(
            rows,
            key=lambda r: (0 if r["last_seq"] is None else 1, r["last_seq"] or 0, r["fragment_id"]),
        )
    ]

    return {
        "version": partition.version,
        "scale": partition.scale,
        "generated_at_utc": now,
        "head_seq": head_seq,
        "since_seq": int(after_seq),
        "stalest_order": stalest_order,
        "fragments": rows,
    }
