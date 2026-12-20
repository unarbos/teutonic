"""Module trainer (see SPEC.md section 7)."""

from teutonic_m1.trainer.train_lora import (
    TrainResult,
    adapter_weights_sha256,
    train_full_layer,
    train_lora,
    train_mock_miners,
)

__all__ = [
    "TrainResult",
    "adapter_weights_sha256",
    "train_full_layer",
    "train_lora",
    "train_mock_miners",
]
