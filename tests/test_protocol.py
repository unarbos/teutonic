"""Unit tests for Module C (teutonic_m1.protocol): crypto, quorum, shapley, merge."""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Optional

import pytest
import torch
from safetensors.torch import load_file, save_file

from teutonic_m1 import config
from teutonic_m1.contracts import LossResult, MinerScore
from teutonic_m1.protocol.crypto import (
    CryptoError,
    commitment_hash,
    decrypt_lora,
    encrypt_lora,
    generate_keypair,
    lora_weights_sha256,
    pack_dir_deterministic,
    unpack_tar_safe,
)
from teutonic_m1.protocol.merge import (
    canonical_json_dumps,
    checkpoint_sha256,
    merge_loras,
)
from teutonic_m1.protocol.quorum import MockLedger, QuorumError
from teutonic_m1.protocol.shapley import (
    ScreenConfig,
    fallback_build_coalition,
    inspect_adapter_weights,
    score_epoch,
)


# ---------------------------------------------------------------------------
# Helpers for synthetic PEFT adapters and base checkpoints (CPU-only, tiny)
# ---------------------------------------------------------------------------


def make_lora_adapter(
    adapter_dir: Path,
    *,
    r: int = 4,
    alpha: int = 8,
    in_dim: int = 8,
    out_dim: int = 8,
    modules: tuple[str, ...] = (
        "base_model.model.model.prelude.0.self_attn.q_proj",
        "base_model.model.model.core.0.mlp.down_proj",
    ),
    seed: int = 0,
    scale: float = 0.05,
    dtype: torch.dtype = torch.float32,
    override_tensors: Optional[dict[str, torch.Tensor]] = None,
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for mod in modules:
        a = torch.randn((r, in_dim), generator=gen, dtype=torch.float32) * scale
        b = torch.randn((out_dim, r), generator=gen, dtype=torch.float32) * scale
        tensors[f"{mod}.lora_A.weight"] = a.to(dtype)
        tensors[f"{mod}.lora_B.weight"] = b.to(dtype)
    if override_tensors:
        tensors.update(override_tensors)

    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["q_proj", "down_proj"],
    }
    (adapter_dir / config.ADAPTER_CONFIG_FILE).write_text(
        json.dumps(cfg, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    save_file(tensors, str(adapter_dir / config.ADAPTER_WEIGHTS_FILE))
    return adapter_dir


def make_base_checkpoint(
    base_dir: Path,
    *,
    in_dim: int = 8,
    out_dim: int = 8,
    sharded: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    w_q = (torch.randn((out_dim, in_dim), generator=gen) * 0.2).to(dtype)
    w_d = (torch.randn((out_dim, in_dim), generator=gen) * 0.2).to(dtype)
    w_other = (torch.randn((out_dim,), generator=gen) * 0.1).to(dtype)

    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "looped_qwen", "hidden_size": in_dim}) + "\n",
        encoding="utf-8",
    )

    if not sharded:
        save_file(
            {
                "model.prelude.0.self_attn.q_proj.weight": w_q,
                "model.core.0.mlp.down_proj.weight": w_d,
                "model.norm.weight": w_other,
            },
            str(base_dir / "model.safetensors"),
        )
    else:
        save_file(
            {
                "model.prelude.0.self_attn.q_proj.weight": w_q,
                "model.norm.weight": w_other,
            },
            str(base_dir / "model-00001-of-00002.safetensors"),
        )
        save_file(
            {
                "model.core.0.mlp.down_proj.weight": w_d,
            },
            str(base_dir / "model-00002-of-00002.safetensors"),
        )
        (base_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.prelude.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                        "model.norm.weight": "model-00001-of-00002.safetensors",
                        "model.core.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return base_dir


# ---------------------------------------------------------------------------
# 1. Light top-level import check
# ---------------------------------------------------------------------------


def test_light_top_level_imports():
    code = (
        "import sys; "
        "import teutonic_m1.protocol; "
        "heavy = [m for m in ('torch', 'transformers', 'vllm', 'peft') if m in sys.modules]; "
        "assert not heavy, f'Heavy modules imported at top level: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Crypto tests
# ---------------------------------------------------------------------------


def test_crypto_roundtrip_and_commitment(tmp_path: Path):
    pub_hex, priv_hex = generate_keypair()
    assert len(pub_hex) == 64 and len(priv_hex) == 64
    pub2, priv2 = generate_keypair()
    assert pub_hex != pub2 and priv_hex != priv2

    adapter_dir = make_lora_adapter(tmp_path / "orig_adapter", seed=1)
    enc_path = tmp_path / "enc" / "sub.bin"
    commit = encrypt_lora(adapter_dir, pub_hex, enc_path)
    assert commit == commitment_hash(enc_path)
    assert len(commit) == 64

    dec_dir = tmp_path / "dec_adapter"
    returned = decrypt_lora(enc_path, priv_hex, dec_dir)
    assert Path(returned).resolve() == dec_dir.resolve()
    assert lora_weights_sha256(dec_dir) == lora_weights_sha256(adapter_dir)
    assert (dec_dir / config.ADAPTER_CONFIG_FILE).read_bytes() == (
        adapter_dir / config.ADAPTER_CONFIG_FILE
    ).read_bytes()


def test_crypto_deterministic_tar_ignores_mtime(tmp_path: Path):
    d1 = make_lora_adapter(tmp_path / "a1", seed=7)
    d2 = make_lora_adapter(tmp_path / "a2", seed=7)
    # Alter mtimes on d2
    for f in d2.iterdir():
        os.utime(f, (1000000, 1000000))
    assert pack_dir_deterministic(d1) == pack_dir_deterministic(d2)


def test_crypto_tamper_and_wrong_key_detection(tmp_path: Path):
    pub_hex, priv_hex = generate_keypair()
    _, wrong_priv_hex = generate_keypair()
    adapter_dir = make_lora_adapter(tmp_path / "adapter", seed=2)
    enc_path = tmp_path / "sub.bin"
    encrypt_lora(adapter_dir, pub_hex, enc_path)
    orig_bytes = bytearray(enc_path.read_bytes())

    # Wrong private key
    with pytest.raises(CryptoError):
        decrypt_lora(enc_path, wrong_priv_hex, tmp_path / "out_wrong_key")

    # Tampered ciphertext byte (last byte = GCM tag)
    tampered = tmp_path / "tampered_tag.bin"
    b = bytearray(orig_bytes)
    b[-1] ^= 0x01
    tampered.write_bytes(bytes(b))
    with pytest.raises(CryptoError):
        decrypt_lora(tampered, priv_hex, tmp_path / "out_tampered_tag")

    # Tampered header ephemeral pubkey (authenticated via AAD)
    tampered_hdr = tmp_path / "tampered_hdr.bin"
    b2 = bytearray(orig_bytes)
    b2[10] ^= 0x80
    tampered_hdr.write_bytes(bytes(b2))
    with pytest.raises(CryptoError):
        decrypt_lora(tampered_hdr, priv_hex, tmp_path / "out_tampered_hdr")

    # Truncated file
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(bytes(orig_bytes[:20]))
    with pytest.raises(CryptoError):
        decrypt_lora(trunc, priv_hex, tmp_path / "out_trunc")


def test_crypto_rejects_tar_path_traversal(tmp_path: Path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        data = b"pwned"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(CryptoError):
        unpack_tar_safe(buf.getvalue(), tmp_path / "safe_out")


# ---------------------------------------------------------------------------
# 3. Quorum tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 8, 16, 32])
def test_quorum_configurable_k_and_cutoff(tmp_path: Path, k: int):
    ledger = MockLedger(k=k, max_wait_blocks=100, bucket_dir=tmp_path / "bucket")
    ledger.open_epoch(epoch=0, start_block=10)

    for uid in range(k):
        assert not ledger.is_closed(0, now_block=10 + uid)
        commit_hex = f"{uid:064x}"
        ledger.commit(uid=uid, epoch=0, commitment_hex=commit_hex, bucket_key=f"u{uid}.enc", block=10 + uid)

    assert ledger.is_closed(0, now_block=10 + k)
    assert ledger.close_reason(0) == "quorum"
    assert ledger.close_block(0) == 10 + k - 1
    assert len(ledger.closed_commitments(0)) == k

    # Further commits after cutoff must be rejected
    with pytest.raises(QuorumError):
        ledger.commit(uid=k + 1, epoch=0, commitment_hex="a" * 64, bucket_key="late.enc", block=10 + k)


def test_quorum_duplicate_uid_and_timeout(tmp_path: Path):
    ledger = MockLedger(k=16, max_wait_blocks=20, bucket_dir=tmp_path / "bucket")
    ledger.open_epoch(epoch=1, start_block=100)

    ledger.commit(uid=5, epoch=1, commitment_hex="1" * 64, bucket_key="u5.enc", block=105)
    # Duplicate UID rejected
    with pytest.raises(QuorumError):
        ledger.commit(uid=5, epoch=1, commitment_hex="2" * 64, bucket_key="u5b.enc", block=106)

    # Not closed before timeout
    assert not ledger.is_closed(1, now_block=119)
    with pytest.raises(QuorumError):
        ledger.closed_commitments(1, now_block=119)

    # Timeout reached at start_block + max_wait_blocks == 120
    assert ledger.is_closed(1, now_block=120)
    assert ledger.close_reason(1) == "timeout"
    assert ledger.close_block(1) == 120
    subs = ledger.closed_commitments(1)
    assert len(subs) == 1 and subs[0].uid == 5

    # Commit at/after timeout rejected
    with pytest.raises(QuorumError):
        ledger.commit(uid=6, epoch=1, commitment_hex="3" * 64, bucket_key="u6.enc", block=120)


def test_quorum_bucket_decrypt_and_immediate_publish(tmp_path: Path):
    pub_hex, priv_hex = generate_keypair()
    ledger = MockLedger(
        k=3,
        max_wait_blocks=50,
        bucket_dir=tmp_path / "bucket",
        public_dir=tmp_path / "public",
    )
    ledger.open_epoch(epoch=0, start_block=0)

    orig_hashes: dict[int, str] = {}
    for uid in (10, 20, 30):
        adir = make_lora_adapter(tmp_path / f"miner_{uid}", seed=uid)
        orig_hashes[uid] = lora_weights_sha256(adir)
        enc_tmp = tmp_path / f"miner_{uid}.enc"
        chash = encrypt_lora(adir, pub_hex, enc_tmp)
        bkey = ledger.upload_to_bucket(enc_tmp, epoch=0, uid=uid)
        ledger.commit(uid=uid, epoch=0, commitment_hex=chash, bucket_key=bkey, block=uid)

    assert ledger.is_closed(0)

    # Tamper with miner 30's ciphertext in the bucket after commitment
    tampered_path = ledger.resolve_bucket_path("epoch_0/uid_30.enc")
    raw = bytearray(tampered_path.read_bytes())
    raw[-1] ^= 0xFF
    tampered_path.write_bytes(bytes(raw))

    rejected: dict[int, str] = {}
    published = ledger.decrypt_and_publish(0, priv_hex, rejected=rejected)
    assert [r.uid for r in published] == [10, 20]
    assert published[0].sha256 == orig_hashes[10]
    assert published[1].sha256 == orig_hashes[20]
    assert 30 in rejected and rejected[30] == "commitment_mismatch"

    manifest_path = tmp_path / "public" / "epoch_0" / "published_manifest.json"
    assert manifest_path.is_file()
    pub_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(pub_manifest["published"]) == 2
    assert "30" in pub_manifest["rejected"]

    # Strict mode raises on tampered submission
    with pytest.raises(CryptoError):
        ledger.decrypt_and_publish(0, priv_hex, strict=True)


# ---------------------------------------------------------------------------
# 4. Shapley tests
# ---------------------------------------------------------------------------


class _AdditiveGameScorer:
    """Fake Scorer where loss(S) = base_loss - sum_{u in S} value[u]."""

    def __init__(self, base_loss: float, values_by_path: dict[str, float]):
        self.base_loss = base_loss
        self.values_by_path = values_by_path

    def loss(self, token_ids: list[list[int]], lora_path: Optional[str] = None) -> LossResult:
        if lora_path is None:
            return LossResult(mean_nll=self.base_loss, n_tokens=100)
        # Coalition paths encode member paths in a tiny json file written by fake builder
        p = Path(lora_path)
        meta = p / "fake_coalition.json"
        if meta.is_file():
            members = json.loads(meta.read_text(encoding="utf-8"))
            val = sum(self.values_by_path[m] for m in members)
        else:
            val = self.values_by_path[lora_path]
        return LossResult(mean_nll=self.base_loss - val, n_tokens=100)


def _fake_coalition_builder(members: list[tuple[str, float]], out_dir: str, max_lora_rank: int) -> str:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "fake_coalition.json").write_text(
        json.dumps([m[0] for m in members]),
        encoding="utf-8",
    )
    return str(dest)


def test_shapley_additive_toy_game_exact(tmp_path: Path):
    base_loss = 5.0
    # True additive improvements: uid 1 -> 0.6, uid 2 -> 0.3, uid 3 -> 0.1
    subs = {1: str(tmp_path / "u1"), 2: str(tmp_path / "u2"), 3: str(tmp_path / "u3")}
    values = {subs[1]: 0.6, subs[2]: 0.3, subs[3]: 0.1}
    scorer = _AdditiveGameScorer(base_loss, values)

    scores = score_epoch(
        scorer,
        [[1, 2, 3, 4]],
        subs,
        n_permutations=16,
        max_lora_rank=64,
        coalition_builder=_fake_coalition_builder,
        seed=0,
        screen_cfg=ScreenConfig(check_adapter_weights=False),
    )

    by_uid = {s.uid: s for s in scores}
    assert math.isclose(by_uid[1].shapley, 0.6, abs_tol=1e-12)
    assert math.isclose(by_uid[2].shapley, 0.3, abs_tol=1e-12)
    assert math.isclose(by_uid[3].shapley, 0.1, abs_tol=1e-12)
    assert math.isclose(by_uid[1].reward_weight, 0.6, abs_tol=1e-12)
    assert math.isclose(by_uid[2].reward_weight, 0.3, abs_tol=1e-12)
    assert math.isclose(by_uid[3].reward_weight, 0.1, abs_tol=1e-12)
    # Ranked descending by reward_weight
    assert [s.uid for s in scores] == [1, 2, 3]


def test_shapley_negative_shapley_gets_zero_weight(tmp_path: Path):
    """A miner that passes individual screen vs base but hurts coalitions gets weight 0."""
    subs = {1: str(tmp_path / "u1"), 2: str(tmp_path / "u2"), 3: str(tmp_path / "u3")}

    class _AntagonisticScorer:
        def loss(self, token_ids, lora_path=None):
            if lora_path is None:
                return LossResult(mean_nll=5.0, n_tokens=10)
            p = Path(lora_path)
            if (p / "fake_coalition.json").is_file():
                members = set(json.loads((p / "fake_coalition.json").read_text()))
            else:
                members = {lora_path}
            # u1 and u2 are good; u3 slightly beats base alone (4.95) but wrecks any coalition (+2.0)
            loss_val = 5.0
            if subs[1] in members:
                loss_val -= 1.0
            if subs[2] in members:
                loss_val -= 1.0
            if subs[3] in members:
                if len(members) == 1:
                    loss_val = 4.95
                else:
                    loss_val += 2.0
            return LossResult(mean_nll=loss_val, n_tokens=10)

    scores = score_epoch(
        _AntagonisticScorer(),
        [[1, 2]],
        subs,
        n_permutations=60,
        max_lora_rank=64,
        coalition_builder=_fake_coalition_builder,
        seed=42,
        screen_cfg=ScreenConfig(check_adapter_weights=False),
    )
    by_uid = {s.uid: s for s in scores}
    assert by_uid[3].passed_screen is True
    assert by_uid[3].shapley < 0.0
    assert by_uid[3].reward_weight == 0.0
    assert math.isclose(by_uid[1].reward_weight + by_uid[2].reward_weight, 1.0, abs_tol=1e-12)


def test_shapley_poison_screening(tmp_path: Path):
    good = make_lora_adapter(tmp_path / "good", seed=1, scale=0.02)
    worse = make_lora_adapter(tmp_path / "worse", seed=2, scale=0.02)
    nan_loss = make_lora_adapter(tmp_path / "nan_loss", seed=3, scale=0.02)
    nan_weights = make_lora_adapter(
        tmp_path / "nan_weights",
        seed=4,
        scale=0.02,
        override_tensors={
            "base_model.model.model.prelude.0.self_attn.q_proj.lora_A.weight": torch.full(
                (4, 8), float("nan")
            )
        },
    )
    huge_norm = make_lora_adapter(tmp_path / "huge_norm", seed=5, scale=500.0)

    class _ScreenScorer:
        def loss(self, token_ids, lora_path=None):
            if lora_path is None:
                return LossResult(mean_nll=4.0, n_tokens=10)
            if lora_path == str(good):
                return LossResult(mean_nll=3.5, n_tokens=10)
            if lora_path == str(worse):
                return LossResult(mean_nll=4.5, n_tokens=10)
            if lora_path == str(nan_loss):
                return LossResult(mean_nll=float("nan"), n_tokens=10)
            raise AssertionError(f"Should have been rejected before scoring: {lora_path}")

    subs = {
        1: str(good),
        2: str(worse),
        3: str(nan_loss),
        4: str(nan_weights),
        5: str(huge_norm),
    }
    scores = score_epoch(
        _ScreenScorer(),
        [[1, 2, 3]],
        subs,
        n_permutations=10,
        max_lora_rank=32,
        seed=0,
        screen_cfg=ScreenConfig(max_module_frobenius_norm=50.0, max_delta_frobenius_norm=100.0),
    )
    by_uid = {s.uid: s for s in scores}
    assert by_uid[1].passed_screen and by_uid[1].reward_weight == 1.0
    assert not by_uid[2].passed_screen and by_uid[2].reject_reason == "worse_than_base"
    assert not by_uid[3].passed_screen and by_uid[3].reject_reason == "non_finite_loss"
    assert not by_uid[4].passed_screen and by_uid[4].reject_reason.startswith("non_finite_weights")
    assert not by_uid[5].passed_screen and (
        "norm_exceeded" in by_uid[5].reject_reason or "weight_abs_exceeded" in by_uid[5].reject_reason
    )
    for bad_uid in (2, 3, 4, 5):
        assert by_uid[bad_uid].reward_weight == 0.0
        assert by_uid[bad_uid].shapley is None


def test_fallback_coalition_exact_and_compressed(tmp_path: Path):
    a1 = make_lora_adapter(tmp_path / "a1", r=3, alpha=6, in_dim=10, out_dim=12, seed=10, scale=0.1)
    a2 = make_lora_adapter(tmp_path / "a2", r=4, alpha=8, in_dim=10, out_dim=12, seed=20, scale=0.1)

    t1 = load_file(str(a1 / config.ADAPTER_WEIGHTS_FILE))
    t2 = load_file(str(a2 / config.ADAPTER_WEIGHTS_FILE))
    c1, c2 = 0.7, 0.3

    # Exact concatenation (3 + 4 = 7 <= max_lora_rank=16)
    out_exact = Path(fallback_build_coalition([(str(a1), c1), (str(a2), c2)], str(tmp_path / "coal_exact"), max_lora_rank=16))
    te = load_file(str(out_exact / config.ADAPTER_WEIGHTS_FILE))
    cfg_e = json.loads((out_exact / config.ADAPTER_CONFIG_FILE).read_text())
    assert cfg_e["r"] == 7 and cfg_e["lora_alpha"] == 7

    for mod in (
        "base_model.model.model.prelude.0.self_attn.q_proj",
        "base_model.model.model.core.0.mlp.down_proj",
    ):
        expected = c1 * (6 / 3) * (t1[f"{mod}.lora_B.weight"] @ t1[f"{mod}.lora_A.weight"]) + c2 * (8 / 4) * (
            t2[f"{mod}.lora_B.weight"] @ t2[f"{mod}.lora_A.weight"]
        )
        actual = te[f"{mod}.lora_B.weight"] @ te[f"{mod}.lora_A.weight"]
        assert torch.allclose(actual, expected, atol=1e-5)

    # Compressed (max_lora_rank=4 < 7)
    out_comp = Path(fallback_build_coalition([(str(a1), c1), (str(a2), c2)], str(tmp_path / "coal_comp"), max_lora_rank=4))
    tc = load_file(str(out_comp / config.ADAPTER_WEIGHTS_FILE))
    cfg_c = json.loads((out_comp / config.ADAPTER_CONFIG_FILE).read_text())
    assert cfg_c["r"] == 4 and cfg_c["lora_alpha"] == 4
    assert tc["base_model.model.model.prelude.0.self_attn.q_proj.lora_A.weight"].shape == (4, 10)
    assert tc["base_model.model.model.prelude.0.self_attn.q_proj.lora_B.weight"].shape == (12, 4)


# ---------------------------------------------------------------------------
# 5. Merge tests
# ---------------------------------------------------------------------------


def test_merge_exact_fp32_math_and_determinism(tmp_path: Path):
    base_dir = make_base_checkpoint(tmp_path / "base", sharded=True, dtype=torch.bfloat16)
    a1 = make_lora_adapter(tmp_path / "a1", r=4, alpha=8, seed=11, scale=0.05)
    a2 = make_lora_adapter(tmp_path / "a2", r=4, alpha=16, seed=22, scale=0.05)

    scores = [
        MinerScore(uid=1, individual_loss=3.1, passed_screen=True, shapley=0.75, reward_weight=0.75),
        MinerScore(uid=2, individual_loss=3.4, passed_screen=True, shapley=0.25, reward_weight=0.25),
    ]

    out1 = tmp_path / "merged_1"
    out2 = tmp_path / "merged_2"

    m1 = merge_loras(
        base_dir,
        [(str(a1), 0.75), (str(a2), 0.25)],
        out1,
        epoch=3,
        scores=scores,
    )
    # Reversed input order must yield identical weights and identical hashes!
    m2 = merge_loras(
        base_dir,
        [(str(a2), 0.25), (str(a1), 0.75)],
        out2,
        epoch=3,
        scores=list(reversed(scores)),
    )

    assert m1.base_sha256_before == m2.base_sha256_before == checkpoint_sha256(base_dir)
    assert m1.base_sha256_after == m2.base_sha256_after
    assert m1.base_sha256_after != m1.base_sha256_before
    assert m1.merged_lora_sha256 == m2.merged_lora_sha256
    assert (out1 / "merge_manifest.json").read_bytes() == (out2 / "merge_manifest.json").read_bytes()

    # Verify exact math against manual FP32 -> bf16 calculation
    orig_s1 = load_file(str(base_dir / "model-00001-of-00002.safetensors"))
    new_s1 = load_file(str(out1 / "model-00001-of-00002.safetensors"))
    t1 = load_file(str(a1 / config.ADAPTER_WEIGHTS_FILE))
    t2 = load_file(str(a2 / config.ADAPTER_WEIGHTS_FILE))

    mod = "base_model.model.model.prelude.0.self_attn.q_proj"
    expected_q = (
        orig_s1["model.prelude.0.self_attn.q_proj.weight"].float()
        + 0.75 * (8 / 4) * (t1[f"{mod}.lora_B.weight"].float() @ t1[f"{mod}.lora_A.weight"].float())
        + 0.25 * (16 / 4) * (t2[f"{mod}.lora_B.weight"].float() @ t2[f"{mod}.lora_A.weight"].float())
    ).to(torch.bfloat16)
    assert torch.equal(new_s1["model.prelude.0.self_attn.q_proj.weight"], expected_q)
    # Untouched parameter unchanged
    assert torch.equal(new_s1["model.norm.weight"], orig_s1["model.norm.weight"])
    # Config and index copied
    assert (out1 / "config.json").is_file()
    assert (out1 / "model.safetensors.index.json").is_file()

    # Verify canonical JSON manifest parses cleanly and has fixed float formatting
    manifest_text = (out1 / "merge_manifest.json").read_text(encoding="utf-8")
    assert "0.750000000000" in manifest_text
    parsed = json.loads(manifest_text)
    assert parsed["epoch"] == 3
    assert parsed["entries"][0]["rank"] == 1
    assert parsed["entries"][0]["uid"] == 1
    assert parsed["entries"][1]["rank"] == 2
    assert parsed["entries"][1]["uid"] == 2


def test_merge_zero_weights_noop(tmp_path: Path):
    base_dir = make_base_checkpoint(tmp_path / "base", sharded=False, dtype=torch.bfloat16)
    out_dir = tmp_path / "merged_noop"
    manifest = merge_loras(base_dir, [], out_dir, epoch=0)
    assert manifest.merged_lora_sha256 is None
    assert manifest.base_sha256_before == manifest.base_sha256_after


# ---------------------------------------------------------------------------
# 6. End-to-end Protocol flow (crypto -> quorum -> shapley -> merge)
# ---------------------------------------------------------------------------


def test_protocol_end_to_end_flow(tmp_path: Path):
    pub_hex, priv_hex = generate_keypair()
    base_dir = make_base_checkpoint(tmp_path / "base", sharded=False, dtype=torch.bfloat16)

    ledger = MockLedger(
        k=3,
        max_wait_blocks=50,
        bucket_dir=tmp_path / "bucket",
        public_dir=tmp_path / "public",
    )
    ledger.open_epoch(epoch=0, start_block=0)

    # 3 miners: uid 1 good, uid 2 good, uid 3 poison (NaN weights)
    for uid, bad in ((1, False), (2, False), (3, True)):
        override = (
            {
                "base_model.model.model.prelude.0.self_attn.q_proj.lora_B.weight": torch.full(
                    (8, 4), float("inf")
                )
            }
            if bad
            else None
        )
        adir = make_lora_adapter(tmp_path / f"m_{uid}", seed=uid * 10, scale=0.03, override_tensors=override)
        enc = tmp_path / f"m_{uid}.enc"
        chash = encrypt_lora(adir, pub_hex, enc)
        bkey = ledger.upload_to_bucket(enc, epoch=0, uid=uid)
        ledger.commit(uid=uid, epoch=0, commitment_hex=chash, bucket_key=bkey, block=uid)

    assert ledger.is_closed(0)
    published = ledger.decrypt_and_publish(0, priv_hex)
    assert len(published) == 3

    # Score using a real-tensor-aware fake scorer + fallback coalition builder
    submissions = {ref.uid: ref.path for ref in published}

    class _NormBonusScorer:
        """Scores any LoRA adapter by subtracting a small function of its delta L2 norm."""

        def loss(self, token_ids, lora_path=None):
            if lora_path is None:
                return LossResult(mean_nll=5.0, n_tokens=16)
            cfg = json.loads((Path(lora_path) / config.ADAPTER_CONFIG_FILE).read_text())
            scale = cfg["lora_alpha"] / cfg["r"]
            tensors = load_file(str(Path(lora_path) / config.ADAPTER_WEIGHTS_FILE))
            mod = "base_model.model.model.prelude.0.self_attn.q_proj"
            delta = scale * (tensors[f"{mod}.lora_B.weight"].float() @ tensors[f"{mod}.lora_A.weight"].float())
            return LossResult(mean_nll=5.0 - float(delta.pow(2).sum().item()), n_tokens=16)

    scores = score_epoch(
        _NormBonusScorer(),
        [[1, 2, 3, 4]],
        submissions,
        n_permutations=12,
        max_lora_rank=32,
        coalition_builder=None,  # exercises fallback_build_coalition
        seed=7,
    )
    by_uid = {s.uid: s for s in scores}
    assert by_uid[1].passed_screen and by_uid[1].reward_weight > 0.0
    assert by_uid[2].passed_screen and by_uid[2].reward_weight > 0.0
    assert not by_uid[3].passed_screen and by_uid[3].reward_weight == 0.0

    weighted = [(submissions[s.uid], s.reward_weight) for s in scores if s.reward_weight > 0.0]
    manifest = merge_loras(
        base_dir,
        weighted,
        tmp_path / "merged_epoch_0",
        epoch=0,
        scores=scores,
        adapter_by_uid=submissions,
    )
    assert manifest.base_sha256_after != manifest.base_sha256_before
    assert manifest.merged_lora_sha256 is not None
    assert len(manifest.entries) == 3
    assert manifest.entries[-1]["uid"] == 3 and manifest.entries[-1]["weight"] == 0.0
