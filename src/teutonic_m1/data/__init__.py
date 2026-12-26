"""Module data (see SPEC.md section 7)."""

from teutonic_m1.data.teutonic_dataset import (
    EpochData,
    EpochSampler,
    ShardPair,
    SimpleByteTokenizer,
    TeutonicR2Client,
    build_offline_fixture_documents,
    load_pinned_tokenizer,
    parse_manifest_shard_pairs,
)

__all__ = [
    "EpochData",
    "EpochSampler",
    "ShardPair",
    "SimpleByteTokenizer",
    "TeutonicR2Client",
    "build_offline_fixture_documents",
    "load_pinned_tokenizer",
    "parse_manifest_shard_pairs",
]
