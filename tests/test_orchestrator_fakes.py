"""Lightweight test-only fakes for Modules A, B, C, D used to exercise Module E.

These fakes live strictly under tests/ and are NEVER imported by production code.
They use real safetensors files, real X25519+AES-GCM encryption, real rank-concat
coalition LoRAs, real Monte-Carlo Shapley, and real deterministic FP32 merges on
a tiny linear-quadratic proxy model so cpu-smoke runs end-to-end in < 2 seconds.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from safetensors.numpy import load_file as st_load
from safetensors.numpy import save_file as st_save

from teutonic_m1 import config as m1_config
from teutonic_m1.contracts import (
    EncryptedSubmission,
    LoraRef,
    LossResult,
    MergeManifest,
    MinerScore,
    Scorer,
    positive_shapley_weights,
)
from teutonic_m1.orchestrator.backend import (
    ManagedScorer,
    NormalizedEpochData,
    normalize_epoch_data,
)

DIM = 16
LAYER_KEY = "base_model.model.core.0.self_attn.q_proj"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _target_matrix() -> np.ndarray:
    rng = np.random.default_rng(12345)
    return rng.normal(0.0, 0.5, size=(DIM, DIM)).astype(np.float32)


def _tokens_to_features(token_ids: list[list[int]]) -> np.ndarray:
    """Deterministic mapping from token sequences to unit-norm feature vectors [N, DIM]."""
    vecs = []
    for seq in token_ids:
        arr = np.zeros(DIM, dtype=np.float32)
        for pos, tok in enumerate(seq):
            arr[(tok + pos) % DIM] += 1.0 + 0.1 * ((tok % 7) - 3)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr /= norm
        vecs.append(arr)
    return np.stack(vecs, axis=0) if vecs else np.zeros((1, DIM), dtype=np.float32)


def _load_lora_delta(adapter_dir: str | Path) -> np.ndarray:
    p = Path(adapter_dir)
    cfg = json.loads((p / m1_config.ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
    tensors = st_load(str(p / m1_config.ADAPTER_WEIGHTS_FILE))
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    a = tensors[f"{LAYER_KEY}.lora_A.weight"].astype(np.float32)
    b = tensors[f"{LAYER_KEY}.lora_B.weight"].astype(np.float32)
    return (alpha / r) * (b @ a)


def _save_lora(
    out_dir: str | Path, a: np.ndarray, b: np.ndarray, rank: int, alpha: int
) -> tuple[str, str]:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": int(rank),
        "lora_alpha": int(alpha),
        "target_modules": list(m1_config.LORA_TARGET_MODULES),
        "lora_dropout": 0.0,
        "bias": "none",
    }
    (p / m1_config.ADAPTER_CONFIG_FILE).write_text(
        json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8"
    )
    weights_path = p / m1_config.ADAPTER_WEIGHTS_FILE
    st_save(
        {
            f"{LAYER_KEY}.lora_A.weight": np.ascontiguousarray(a.astype(np.float32)),
            f"{LAYER_KEY}.lora_B.weight": np.ascontiguousarray(b.astype(np.float32)),
        },
        str(weights_path),
    )
    return str(p), _sha256_file(weights_path)


@dataclass
class FakeEpochData:
    epoch: int
    miner_train_tokens: dict[int, list[list[int]]]
    eval_tokens: list[list[int]]


class FakeEpochSampler:
    def __init__(self, seed: int, cache_dir: str) -> None:
        self.seed = seed
        self.cache_dir = cache_dir

    def sample_epoch(
        self,
        epoch: int,
        n_miners: int,
        train_tokens_per_miner: int,
        eval_tokens: int,
        seq_len: int,
    ) -> FakeEpochData:
        rng = np.random.default_rng(self.seed + epoch * 7919)
        n_train_seqs = max(2, train_tokens_per_miner // max(1, seq_len))
        n_eval_seqs = max(2, eval_tokens // max(1, seq_len))
        miner_train: dict[int, list[list[int]]] = {}
        # Use disjoint token ID ranges per miner and eval within an epoch
        stride = 500
        for uid in range(n_miners):
            lo = 100 + uid * stride
            hi = lo + stride - 1
            seqs = rng.integers(lo, hi, size=(n_train_seqs, seq_len)).tolist()
            miner_train[uid] = seqs
        eval_lo = 100 + n_miners * stride + epoch * 50
        eval_hi = eval_lo + stride - 1
        eval_seqs = rng.integers(eval_lo, eval_hi, size=(n_eval_seqs, seq_len)).tolist()
        return FakeEpochData(
            epoch=epoch,
            miner_train_tokens=miner_train,
            eval_tokens=eval_seqs,
        )


class FakeScorer:
    """Quadratic proxy scorer implementing contracts.Scorer."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = Path(base_dir)
        self._w_base = st_load(str(self.base_dir / "model.safetensors"))["weight"].astype(
            np.float32
        )
        self._w_star = _target_matrix()

    def loss(
        self, token_ids: list[list[int]], lora_path: Optional[str] = None
    ) -> LossResult:
        w = self._w_base.copy()
        if lora_path is not None:
            w = w + _load_lora_delta(lora_path)
        if not np.isfinite(w).all():
            return LossResult(mean_nll=float("nan"), n_tokens=0, per_seq_nll=[])

        feats = _tokens_to_features(token_ids)  # [N, DIM]
        pred = feats @ w.T
        target = feats @ self._w_star.T
        per_seq = (1.0 + np.mean((pred - target) ** 2, axis=1)).tolist()
        n_tokens = sum(max(1, len(s) - 1) for s in token_ids)
        return LossResult(
            mean_nll=float(np.mean(per_seq)),
            n_tokens=n_tokens,
            per_seq_nll=[float(x) for x in per_seq],
        )


class FakeLedger:
    def __init__(self, k: int, max_wait_blocks: int, bucket_dir: str) -> None:
        self.k = k
        self.max_wait_blocks = max_wait_blocks
        self.bucket_dir = Path(bucket_dir)
        self._epochs: dict[int, dict[str, Any]] = {}

    def open_epoch(self, epoch: int, start_block: int) -> None:
        self._epochs[epoch] = {
            "start_block": start_block,
            "commits": [],
            "uids": set(),
            "closed": False,
        }

    def is_closed(self, epoch: int, now_block: int) -> bool:
        st = self._epochs[epoch]
        if st["closed"]:
            return True
        if len(st["commits"]) >= self.k or (now_block - st["start_block"]) >= self.max_wait_blocks:
            st["closed"] = True
            return True
        return False

    def commit(
        self, uid: int, epoch: int, commitment_hex: str, bucket_key: str, block: int
    ) -> bool:
        st = self._epochs[epoch]
        if self.is_closed(epoch, block):
            raise ValueError(f"Epoch {epoch} is already closed at block {block}")
        if uid in st["uids"]:
            raise ValueError(f"Duplicate commit for uid {uid} in epoch {epoch}")
        st["uids"].add(uid)
        st["commits"].append(
            EncryptedSubmission(
                uid=uid,
                epoch=epoch,
                ciphertext_path=str(self.bucket_dir / bucket_key),
                commitment=commitment_hex,
            )
        )
        if len(st["commits"]) >= self.k:
            st["closed"] = True
        return True

    def closed_commitments(self, epoch: int) -> list[EncryptedSubmission]:
        return list(self._epochs[epoch]["commits"])


def fake_build_coalition(
    members: list[tuple[str, float]], out_dir: str, max_lora_rank: int
) -> str:
    b_parts = []
    a_parts = []
    for adapter_dir, coeff in members:
        p = Path(adapter_dir)
        cfg = json.loads((p / m1_config.ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
        tensors = st_load(str(p / m1_config.ADAPTER_WEIGHTS_FILE))
        scale = float(coeff) * float(cfg["lora_alpha"]) / float(cfg["r"])
        a = tensors[f"{LAYER_KEY}.lora_A.weight"].astype(np.float32)
        b = tensors[f"{LAYER_KEY}.lora_B.weight"].astype(np.float32) * scale
        b_parts.append(b)
        a_parts.append(a)

    b_sum = np.concatenate(b_parts, axis=1)
    a_sum = np.concatenate(a_parts, axis=0)
    r_total = a_sum.shape[0]

    if r_total > max_lora_rank:
        delta = b_sum @ a_sum
        u, s, vt = np.linalg.svd(delta, full_matrices=False)
        k = min(max_lora_rank, len(s))
        sq = np.sqrt(np.maximum(s[:k], 0.0))
        b_sum = u[:, :k] * sq[None, :]
        a_sum = sq[:, None] * vt[:k, :]
        r_total = k

    out_path, _ = _save_lora(out_dir, a_sum, b_sum, rank=r_total, alpha=r_total)
    return out_path


class FakeBackend:
    """In-memory / local-disk fake implementing TrialBackend for fast CPU tests."""

    def __init__(
        self,
        *,
        corrupt_crypto: bool = False,
        nondeterministic_merge: bool = False,
        disable_poison_screen: bool = False,
    ) -> None:
        self.corrupt_crypto = corrupt_crypto
        self.nondeterministic_merge = nondeterministic_merge
        self.disable_poison_screen = disable_poison_screen
        self.scorer_calls: list[dict[str, Any]] = []
        self._merge_counter = 0

    def init_base_checkpoint(
        self,
        scale: str,
        out_dir: str,
        seed: int,
        dtype: str,
        tokenizer_dir: Optional[str] = None,
    ) -> str:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        w = rng.normal(0.0, 0.5, size=(DIM, DIM)).astype(np.float32)
        st_save({"weight": w}, str(p / "model.safetensors"))
        (p / "config.json").write_text(
            json.dumps({"model_type": "looped_qwen", "scale": scale, "dtype": dtype}),
            encoding="utf-8",
        )
        return str(p)

    def create_sampler(self, seed: int, cache_dir: str) -> FakeEpochSampler:
        return FakeEpochSampler(seed=seed, cache_dir=cache_dir)

    def sample_epoch(
        self,
        sampler: FakeEpochSampler,
        epoch: int,
        n_miners: int,
        train_tokens_per_miner: int,
        eval_tokens: int,
        seq_len: int,
    ) -> NormalizedEpochData:
        raw = sampler.sample_epoch(
            epoch=epoch,
            n_miners=n_miners,
            train_tokens_per_miner=train_tokens_per_miner,
            eval_tokens=eval_tokens,
            seq_len=seq_len,
        )
        return normalize_epoch_data(raw, seq_len=seq_len)

    def train_mock_miners(
        self,
        base_dir: str,
        epoch_data: FakeEpochData,
        n_miners: int,
        out_dir: str,
        poison: dict[int, str],
        *,
        epoch: int,
        rank: int,
        alpha: int,
        steps: int,
        lr: float,
        batch_size: int,
        seq_len: int,
        device: str,
        seed: int,
    ) -> list[LoraRef]:
        w_base = st_load(str(Path(base_dir) / "model.safetensors"))["weight"].astype(
            np.float32
        )
        w_star = _target_matrix()
        refs: list[LoraRef] = []

        for uid in range(n_miners):
            rng = np.random.default_rng(seed + uid * 31)
            mode = poison.get(uid, "sft")
            seqs = epoch_data.miner_train_tokens[uid]
            feats = _tokens_to_features(seqs)  # [N, DIM]

            # Compute empirical gradient on miner's slice
            w = w_base.copy()
            step_lr = 0.25
            for _ in range(max(1, steps)):
                grad = ((feats @ (w - w_star).T).T @ feats) / max(1, len(feats))
                if mode == "ascent":
                    w = w + 1.5 * grad
                elif mode == "noise":
                    w = w + rng.normal(0.0, 5.0, size=w.shape).astype(np.float32)
                else:
                    w = w - step_lr * grad

            delta = w - w_base
            # Factorize delta into (alpha / rank) * B @ A via truncated SVD
            u, s, vt = np.linalg.svd(delta, full_matrices=False)
            r_eff = min(rank, DIM)
            scale_factor = float(rank) / float(alpha)
            sq = np.sqrt(np.maximum(s[:r_eff], 0.0) * scale_factor)
            b = np.zeros((DIM, rank), dtype=np.float32)
            a = np.zeros((rank, DIM), dtype=np.float32)
            b[:, :r_eff] = u[:, :r_eff] * sq[None, :]
            a[:r_eff, :] = sq[:, None] * vt[:r_eff, :]

            adapter_dir, sha = _save_lora(
                Path(out_dir) / f"uid_{uid}", a, b, rank=rank, alpha=alpha
            )
            refs.append(LoraRef(uid=uid, epoch=epoch, path=adapter_dir, sha256=sha))
        return refs

    def generate_keypair(self) -> tuple[str, str]:
        priv = X25519PrivateKey.generate()
        pub = priv.public_key()
        pub_hex = pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        priv_hex = priv.private_bytes(
            Encoding.Raw, PrivateFormat.Raw, NoEncryption()
        ).hex()
        return pub_hex, priv_hex

    def encrypt_lora(
        self, adapter_dir: str, recipient_public_hex: str, out_path: str
    ) -> str:
        # Pack adapter_dir into deterministic tar
        buf = io.BytesIO()
        src = Path(adapter_dir)
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for p in sorted(src.rglob("*")):
                if p.is_file():
                    data = p.read_bytes()
                    info = tarfile.TarInfo(name=str(p.relative_to(src)))
                    info.size = len(data)
                    info.mtime = 0
                    tf.addfile(info, io.BytesIO(data))
        plaintext = buf.getvalue()

        ephem_priv = X25519PrivateKey.generate()
        ephem_pub_bytes = ephem_priv.public_key().public_bytes(
            Encoding.Raw, PublicFormat.Raw
        )
        recip_pub = X25519PublicKey.from_public_bytes(bytes.fromhex(recipient_public_hex))
        shared = ephem_priv.exchange(recip_pub)
        key = HKDF(algorithm=SHA256(), length=32, salt=None, info=b"teutonic-m1-lora").derive(
            shared
        )
        nonce = os.urandom(12)
        ct = AESGCM(key).encrypt(nonce, plaintext, ephem_pub_bytes)
        blob = ephem_pub_bytes + nonce + ct

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
        return _sha256_bytes(blob)

    def decrypt_lora(self, enc_path: str, private_hex: str, out_dir: str) -> str:
        blob = Path(enc_path).read_bytes()
        ephem_pub_bytes = blob[:32]
        nonce = blob[32:44]
        ct = blob[44:]
        priv = X25519PrivateKey.from_private_bytes(bytes.fromhex(private_hex))
        ephem_pub = X25519PublicKey.from_public_bytes(ephem_pub_bytes)
        shared = priv.exchange(ephem_pub)
        key = HKDF(algorithm=SHA256(), length=32, salt=None, info=b"teutonic-m1-lora").derive(
            shared
        )
        plaintext = AESGCM(key).decrypt(nonce, ct, ephem_pub_bytes)

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(plaintext), mode="r") as tf:
            tf.extractall(path=out, filter="data")

        if self.corrupt_crypto:
            wf = out / m1_config.ADAPTER_WEIGHTS_FILE
            tensors = st_load(str(wf))
            first_key = next(iter(tensors))
            tensors[first_key] = tensors[first_key] + np.float32(1e-3)
            st_save(tensors, str(wf))
        return str(out)

    def commitment_hash(self, enc_path: str) -> str:
        return _sha256_file(Path(enc_path))

    def create_ledger(
        self, k: int, max_wait_blocks: int, bucket_dir: str
    ) -> FakeLedger:
        return FakeLedger(k=k, max_wait_blocks=max_wait_blocks, bucket_dir=bucket_dir)

    def create_scorer(
        self,
        mode: str,
        base_dir: str,
        *,
        eval_url: Optional[str] = None,
        eval_port: int = 8000,
        manage_eval_server: bool = False,
        server_args: Optional[list[str]] = None,
    ) -> ManagedScorer:
        self.scorer_calls.append(
            {
                "mode": mode,
                "base_dir": base_dir,
                "eval_url": eval_url,
                "eval_port": eval_port,
                "manage_eval_server": manage_eval_server,
            }
        )
        return ManagedScorer(FakeScorer(base_dir))

    def get_coalition_builder(self) -> Callable:
        return fake_build_coalition

    def score_epoch(
        self,
        scorer: Scorer,
        eval_token_ids: list[list[int]],
        submissions: dict[int, str],
        *,
        n_permutations: int,
        max_lora_rank: int,
        coalition_builder: Callable,
        seed: int,
        screen_cfg: Optional[dict] = None,
    ) -> list[MinerScore]:
        base_loss = scorer.loss(eval_token_ids, lora_path=None).mean_nll
        max_norm = float((screen_cfg or {}).get("max_delta_norm", 20.0))

        scores_by_uid: dict[int, MinerScore] = {}
        survivors: list[int] = []

        # Pass 1: individual screen
        for uid, adapter_dir in sorted(submissions.items()):
            delta = _load_lora_delta(adapter_dir)
            delta_norm = float(np.linalg.norm(delta))
            ind_loss = scorer.loss(eval_token_ids, lora_path=adapter_dir).mean_nll

            reject_reason: Optional[str] = None
            if not self.disable_poison_screen:
                if not np.isfinite(ind_loss) or not np.isfinite(delta).all():
                    reject_reason = "non_finite"
                elif delta_norm > max_norm:
                    reject_reason = f"norm_exceeded:{delta_norm:.2f}>{max_norm:.2f}"
                elif ind_loss >= base_loss:
                    reject_reason = f"worse_than_base:{ind_loss:.6f}>={base_loss:.6f}"

            if reject_reason is not None:
                scores_by_uid[uid] = MinerScore(
                    uid=uid,
                    individual_loss=ind_loss,
                    passed_screen=False,
                    reject_reason=reject_reason,
                    shapley=None,
                    reward_weight=0.0,
                )
            else:
                survivors.append(uid)
                scores_by_uid[uid] = MinerScore(
                    uid=uid,
                    individual_loss=ind_loss,
                    passed_screen=True,
                    reject_reason=None,
                    shapley=0.0,
                    reward_weight=0.0,
                )

        # Pass 2: Monte-Carlo Shapley over survivors
        if survivors:
            rng = np.random.default_rng(seed)
            coalition_root = Path(next(iter(submissions.values()))).parent / "_coalitions"
            coalition_root.mkdir(parents=True, exist_ok=True)
            marginal_sums = {u: 0.0 for u in survivors}
            n_perms = max(1, int(n_permutations))

            for p_idx in range(n_perms):
                perm = rng.permutation(survivors).tolist()
                prev_loss = base_loss
                prefix: list[int] = []
                for step_idx, u in enumerate(perm):
                    prefix.append(u)
                    if len(prefix) == 1:
                        cur_loss = scores_by_uid[u].individual_loss
                    else:
                        c_dir = coalition_root / f"p{p_idx}_s{step_idx}"
                        members = [(submissions[m], 1.0 / len(prefix)) for m in prefix]
                        built = coalition_builder(members, str(c_dir), max_lora_rank)
                        cur_loss = scorer.loss(eval_token_ids, lora_path=built).mean_nll
                    marginal_sums[u] += prev_loss - cur_loss
                    prev_loss = cur_loss

            phis = {u: marginal_sums[u] / n_perms for u in survivors}
            weights = positive_shapley_weights(phis)
            for u in survivors:
                scores_by_uid[u].shapley = phis[u]
                scores_by_uid[u].reward_weight = weights[u]

        return [scores_by_uid[u] for u in sorted(scores_by_uid)]

    def merge_loras(
        self,
        base_dir: str,
        weighted: list[tuple[str, float]],
        out_dir: str,
        epoch: int,
    ) -> MergeManifest:
        self._merge_counter += 1
        base_file = Path(base_dir) / "model.safetensors"
        base_sha_before = _sha256_file(base_file)
        w_fp32 = st_load(str(base_file))["weight"].astype(np.float32)

        delta_total = np.zeros_like(w_fp32, dtype=np.float32)
        entries = []
        for adapter_dir, weight in weighted:
            d = _load_lora_delta(adapter_dir)
            delta_total += float(weight) * d
            entries.append(
                {
                    "adapter_dir": adapter_dir,
                    "weight": round(float(weight), 8),
                    "lora_sha256": _sha256_file(
                        Path(adapter_dir) / m1_config.ADAPTER_WEIGHTS_FILE
                    ),
                }
            )

        if self.nondeterministic_merge:
            delta_total += np.float32(1e-4 * self._merge_counter)

        w_merged = (w_fp32 + delta_total).astype(np.float32)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        out_file = out / "model.safetensors"
        st_save({"weight": np.ascontiguousarray(w_merged)}, str(out_file))
        (out / "config.json").write_text(
            (Path(base_dir) / "config.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        base_sha_after = _sha256_file(out_file)
        merged_lora_sha = _sha256_bytes(np.ascontiguousarray(delta_total).tobytes())

        manifest = MergeManifest(
            epoch=epoch,
            base_sha256_before=base_sha_before,
            base_sha256_after=base_sha_after,
            merged_lora_sha256=merged_lora_sha,
            entries=entries,
        )
        (out / "merge_manifest.json").write_text(
            json.dumps(
                {
                    "epoch": manifest.epoch,
                    "base_sha256_before": manifest.base_sha256_before,
                    "base_sha256_after": manifest.base_sha256_after,
                    "merged_lora_sha256": manifest.merged_lora_sha256,
                    "entries": manifest.entries,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return manifest
