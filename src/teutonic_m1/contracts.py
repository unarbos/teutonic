"""Shared dataclasses and protocols. Do not rename fields; see SPEC.md section 3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable


@dataclass
class LoraRef:
    uid: int
    epoch: int
    path: str  # directory containing adapter_config.json + adapter_model.safetensors
    sha256: str  # sha256 of adapter_model.safetensors bytes


@dataclass
class EncryptedSubmission:
    uid: int
    epoch: int
    ciphertext_path: str
    commitment: str  # sha256 hex of the ciphertext


@dataclass
class EvalRequest:
    token_ids: list[list[int]]
    lora: Optional[str] = None  # adapter dir / served name; None = base model


@dataclass
class LossResult:
    mean_nll: float  # nats per scored token
    n_tokens: int
    per_seq_nll: list[float] = field(default_factory=list)


@runtime_checkable
class Scorer(Protocol):
    def loss(self, token_ids: list[list[int]], lora_path: Optional[str] = None) -> LossResult:
        ...


@dataclass
class MinerScore:
    uid: int
    individual_loss: float
    passed_screen: bool
    reject_reason: Optional[str] = None
    shapley: Optional[float] = None
    reward_weight: float = 0.0


@dataclass
class MergeManifest:
    epoch: int
    base_sha256_before: str
    base_sha256_after: str
    merged_lora_sha256: Optional[str]
    entries: list[dict] = field(default_factory=list)


def positive_shapley_weights(phis: dict[int, float]) -> dict[int, float]:
    """w_i = max(0, phi_i) / sum_j max(0, phi_j); all zero if the denominator is 0."""
    pos = {u: max(0.0, float(p)) for u, p in phis.items()}
    total = sum(pos.values())
    if total <= 0.0:
        return {u: 0.0 for u in pos}
    return {u: v / total for u, v in pos.items()}
