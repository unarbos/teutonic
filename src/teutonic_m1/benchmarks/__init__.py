"""Monitoring-only holdout benchmark suite for Teutonic Mechanism 1 (SN3).

Evaluates the latest published checkpoint twice per day during idle submission
windows on four fixed benchmarks, compared against the Epoch 0 genesis baseline:
  1. Private held-out perplexity (disjoint post-2025 text, never published)
  2. HellaSwag (acc_norm, fixed 1,000-example validation subset)
  3. ARC-Challenge (acc_norm, full 1,172-example test split)
  4. MMLU 5-shot (acc, fixed 1,140-example stratified subset: 20/subject x 57)

Scores are published to `/mech1-benchmarks.json` for monitoring only and never
affect miner rewards or weights.
"""

from teutonic_m1.benchmarks.store import (
    BENCHMARK_DEFS,
    SITE_BENCHMARKS_KEY,
    SiteBenchmarksPublisher,
    build_benchmarks_payload,
    compute_deltas,
)

__all__ = [
    "BENCHMARK_DEFS",
    "SITE_BENCHMARKS_KEY",
    "SiteBenchmarksPublisher",
    "build_benchmarks_payload",
    "compute_deltas",
]
