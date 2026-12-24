"""Tests for SN3 Mechanism 1 eval-cycle speedups (score-preserving, deterministic)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import teutonic_m1.cli as cli
from teutonic_m1 import config
from teutonic_m1.contracts import LossResult
from teutonic_m1.data.teutonic_dataset import EpochSampler, ShardPair
from teutonic_m1.protocol import house_momentum as hm
from teutonic_m1.protocol.merge import checkpoint_sha256, merge_loras


def _make_multi_shard_base(root: Path, n_shards: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "test"}), encoding="utf-8")
    g = torch.Generator().manual_seed(123)
    for i in range(n_shards):
        tensors = {
            f"model.layers.{i}.self_attn.q_proj.weight": (
                torch.randn((32, 24), generator=g) * 0.1
            ).to(torch.bfloat16),
            f"model.layers.{i}.input_layernorm.weight": (
                torch.randn((24,), generator=g) * 0.1
            ).to(torch.bfloat16),
        }
        save_file(
            tensors,
            str(root / f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"),
            metadata={"format": "pt"},
        )
    return root


def _make_multi_layer_adapter(root: Path, seed: int, n_layers: int = 4, rank: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for i in range(n_layers):
        tensors[f"model.layers.{i}.self_attn.q_proj.lora_A.weight"] = (
            torch.randn((rank, 24), generator=g) * 0.05
        ).to(torch.bfloat16)
        tensors[f"model.layers.{i}.self_attn.q_proj.lora_B.weight"] = (
            torch.randn((32, rank), generator=g) * 0.05
        ).to(torch.bfloat16)
        tensors[f"delta.model.layers.{i}.input_layernorm.weight"] = (
            torch.randn((24,), generator=g) * 0.01
        ).to(torch.bfloat16)
    meta = {
        "r": str(rank),
        "lora_alpha": str(float(rank)),
        "format_version": "2",
        "adapter_type": config.ADAPTER_TYPE_FULL_LAYER,
    }
    save_file(tensors, str(root / config.ADAPTER_WEIGHTS_FILE), metadata=meta)
    return root


def test_parallel_merge_loras_byte_identical_to_sequential(tmp_path: Path) -> None:
    base = _make_multi_shard_base(tmp_path / "base", n_shards=4)
    a1 = _make_multi_layer_adapter(tmp_path / "a1", seed=11, n_layers=4)
    a2 = _make_multi_layer_adapter(tmp_path / "a2", seed=22, n_layers=4)

    seq_out = tmp_path / "seq"
    par_out = tmp_path / "par"
    m_seq = merge_loras(base, [(str(a1), 0.6), (str(a2), 0.4)], seq_out, epoch=7, device="cpu", max_workers=1)
    m_par = merge_loras(base, [(str(a1), 0.6), (str(a2), 0.4)], par_out, epoch=7, device="cpu", max_workers=4)

    assert m_par.base_sha256_before == m_seq.base_sha256_before
    assert m_par.base_sha256_after == m_seq.base_sha256_after
    assert m_par.base_sha256_after == checkpoint_sha256(par_out)
    assert m_par.merged_lora_sha256 == m_seq.merged_lora_sha256

    seq_shards = sorted(seq_out.glob("*.safetensors"))
    par_shards = sorted(par_out.glob("*.safetensors"))
    assert [p.name for p in par_shards] == [p.name for p in seq_shards]
    for s, p in zip(seq_shards, par_shards):
        assert p.read_bytes() == s.read_bytes()
    assert (par_out / "merge_manifest.json").read_text() == (seq_out / "merge_manifest.json").read_text()


class _CountingPool:
    def __init__(self, n_workers: int, delay: float = 0.0) -> None:
        self.n_workers = n_workers
        self.delay = delay
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def __len__(self) -> int:
        return self.n_workers

    def loss_coalition(self, eval_seqs: list[list[int]], weighted_adapters: Any) -> LossResult:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls += 1
        try:
            if self.delay > 0:
                time.sleep(self.delay)
            shift = -0.05 if list(weighted_adapters) else 0.0
            per_seq = [2.0 + 0.01 * float(seq[0]) + shift for seq in eval_seqs]
            mean = sum(per_seq) / len(per_seq)
            return LossResult(mean_nll=mean, n_tokens=len(eval_seqs) * 4, per_seq_nll=per_seq)
        finally:
            with self._lock:
                self.active -= 1


def test_evaluate_post_merge_gate_sharded_matches_single_worker() -> None:
    seqs = [[i, i + 1, i + 2] for i in range(17)]
    p1 = _CountingPool(n_workers=1)
    p8 = _CountingPool(n_workers=8, delay=0.02)

    g1 = cli.evaluate_post_merge_gate(p1, seqs, [("a", 0.5)], known_base_loss=None)
    g8 = cli.evaluate_post_merge_gate(p8, seqs, [("a", 0.5)], known_base_loss=None)

    assert g8["accepted"] == g1["accepted"] is True
    assert g8["base_per_seq_nll"] == pytest.approx(g1["base_per_seq_nll"])
    assert g8["candidate_per_seq_nll"] == pytest.approx(g1["candidate_per_seq_nll"])
    assert g8["base_loss"] == pytest.approx(g1["base_loss"])
    assert g8["candidate_merged_loss"] == pytest.approx(g1["candidate_merged_loss"])
    assert p8.calls == 8  # 4 chunks base + 4 chunks candidate
    assert p8.max_active >= 4

    # Known base loss path uses all 8 workers for candidate chunks
    p8k = _CountingPool(n_workers=8, delay=0.02)
    g1k = cli.evaluate_post_merge_gate(_CountingPool(1), seqs, [("a", 0.5)], known_base_loss=2.5)
    g8k = cli.evaluate_post_merge_gate(p8k, seqs, [("a", 0.5)], known_base_loss=2.5)
    assert g8k["candidate_per_seq_nll"] == pytest.approx(g1k["candidate_per_seq_nll"])
    assert g8k["candidate_merged_loss"] == pytest.approx(g1k["candidate_merged_loss"])
    assert g8k["base_per_seq_nll"] is None
    assert p8k.calls == 8


class _FakeR2Client:
    def __init__(self, shards: list[ShardPair]) -> None:
        self._shards = shards

    def load_shard_pairs(self) -> list[ShardPair]:
        return self._shards

    def fetch_document(self, shard: ShardPair, doc_idx: int) -> tuple[str, str]:
        doc_id = f"{shard.shard_id}:{doc_idx}"
        # Deterministic variable-length text
        words = [f"w{(doc_idx + j) % 13}" for j in range(5 + (doc_idx % 7))]
        return doc_id, " ".join(words)


def test_parallel_r2_doc_prefetch_exact_match_with_sequential(tmp_path: Path) -> None:
    shards = [
        ShardPair(
            dataset="d", category="c", shard_id=f"s{i}",
            index_path=f"idx{i}", text_path=f"txt{i}",
            document_count=200, index_sha256="", text_sha256="",
        )
        for i in range(4)
    ]

    def _tok(text: str) -> list[int]:
        return [abs(hash(w)) % 100 + 1 for w in text.split()]

    s_seq = EpochSampler(seed=999, cache_dir=str(tmp_path / "c1"), tokenizer=_tok, offline=True)
    s_par = EpochSampler(seed=999, cache_dir=str(tmp_path / "c2"), tokenizer=_tok, offline=True)
    s_seq.offline = False
    s_par.offline = False
    s_seq._client = _FakeR2Client(shards)  # type: ignore[assignment]
    s_par._client = _FakeR2Client(shards)  # type: ignore[assignment]

    seen_seq: set[tuple[int, int]] = {(0, 1), (2, 5)}
    seen_par: set[tuple[int, int]] = {(0, 1), (2, 5)}
    rng_seq = np.random.default_rng(4242)
    rng_par = np.random.default_rng(4242)

    rows_seq, ids_seq = s_seq._draw_packed_slice_r2(rng_seq, shards, seen_seq, n_seqs=12, seq_len=32, fetch_workers=1)
    rows_par, ids_par = s_par._draw_packed_slice_r2(
        rng_par, shards, seen_par, n_seqs=12, seq_len=32, fetch_workers=8, prefetch_batch=16
    )

    assert rows_par == rows_seq
    assert ids_par == ids_seq
    assert seen_par == seen_seq


def test_update_house_momentum_cli_subcommand_patches_shadow_json(tmp_path: Path) -> None:
    work = tmp_path / "work"
    a1 = _make_multi_layer_adapter(tmp_path / "a1", seed=3, n_layers=1)
    # Pre-write a shadow json as if post-publish shadow thread wrote it
    hm.persist_shadow_result(work, 77, {"schema_version": 1, "mode": "shadow_house_momentum", "status": "ok", "epoch": 77})
    comp_json = work / "momentum" / ".components_epoch_0077.json"
    comp_json.write_text(json.dumps([[str(a1), 1.0]]), encoding="utf-8")

    rc = cli.validator_main([
        "update-house-momentum",
        "--work-dir", str(work),
        "--epoch", "77",
        "--components-json", str(comp_json),
        "--beta", "0.5",
        "--rank", "4",
        "--applied",
    ])
    assert rc == 0
    assert not comp_json.exists()
    st = hm.load_momentum_state(work)
    assert st is not None and st["last_epoch"] == 77
    shm_path = work / "momentum" / f"{hm.SHADOW_RESULT_PREFIX}0077.json"
    shm = json.loads(shm_path.read_text(encoding="utf-8"))
    assert shm["merge_applied"] is True
    assert shm["momentum_update_after_epoch"]["status"] == "initialized"


def test_cli_shadow_and_ema_off_critical_path_wiring() -> None:
    src = Path(cli.__file__).read_text(encoding="utf-8")
    i_bg_shadow = src.index("_run_hm_shadow_bg")
    i_merge = src.index("merged_manifest = merge_loras(", i_bg_shadow)
    i_pub = src.index('dash.set_status("published"', i_merge)
    i_ema_bg = src.index("spawn_background_momentum_update(", i_pub)
    assert i_bg_shadow < i_merge < i_pub < i_ema_bg
