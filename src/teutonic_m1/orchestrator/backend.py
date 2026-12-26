"""Lazy module loader and dependency-injectable backend for the orchestrator.

All cross-module dependencies (Modules A, B, C, D) are imported lazily inside
methods so this module imports cleanly on CPU-only boxes and when sibling
modules are not yet merged.
"""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from teutonic_m1.contracts import (
    EncryptedSubmission,
    LoraRef,
    LossResult,
    MergeManifest,
    MinerScore,
    Scorer,
)


class MissingModuleError(ImportError):
    """Raised when a required sibling module (A/B/C/D) is not installed or incomplete."""


def _lazy_import_attr(module_name: str, attr_name: str, label: str) -> Any:
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        raise MissingModuleError(
            f"Missing {label} ({module_name}): {exc}. "
            "Ensure the sibling module is merged/installed or inject a test backend."
        ) from exc
    if not hasattr(mod, attr_name):
        raise MissingModuleError(
            f"{label} ({module_name}) does not expose expected attribute '{attr_name}'."
        )
    return getattr(mod, attr_name)


def _call_with_supported_kwargs(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """Call `fn(*args, **filtered_kwargs)` forwarding only kwargs accepted by `fn`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)

    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw:
        return fn(*args, **kwargs)

    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return fn(*args, **filtered)


def normalize_token_sequences(raw: Any, seq_len: int) -> list[list[int]]:
    """Convert a 1D/2D array or list of token IDs into list[list[int]]."""
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        return []
    first = raw[0]
    if isinstance(first, (list, tuple)):
        return [[int(t) for t in seq] for seq in raw if len(seq) > 0]
    # 1D sequence: chunk into slices of seq_len
    flat = [int(t) for t in raw]
    step = max(1, int(seq_len))
    seqs = [flat[i : i + step] for i in range(0, len(flat), step)]
    return [s for s in seqs if len(s) >= 2] or ([flat] if flat else [])


@dataclass
class NormalizedEpochData:
    """Wrapper around Module D's EpochData with normalized eval token sequences."""

    raw: Any
    eval_token_ids: list[list[int]]


def normalize_epoch_data(raw: Any, seq_len: int) -> NormalizedEpochData:
    """Extract eval token sequences from Module D's EpochData (dataclass or dict)."""
    eval_raw = None
    if isinstance(raw, dict):
        for key in ("eval_token_ids", "eval_tokens", "eval_seqs", "eval"):
            if key in raw:
                eval_raw = raw[key]
                break
    else:
        for attr in ("eval_token_ids", "eval_tokens", "eval_seqs", "eval"):
            if hasattr(raw, attr):
                eval_raw = getattr(raw, attr)
                break

    if eval_raw is None:
        raise TypeError(
            "EpochData returned by EpochSampler.sample_epoch does not expose "
            "eval_tokens / eval_token_ids / eval_seqs."
        )
    return NormalizedEpochData(
        raw=raw,
        eval_token_ids=normalize_token_sequences(eval_raw, seq_len=seq_len),
    )


def normalize_closed_commitments(
    raw: Any, epoch: int, bucket_dir: str | Path
) -> list[EncryptedSubmission]:
    """Normalize MockLedger.closed_commitments(epoch) into list[EncryptedSubmission]."""
    bucket = Path(bucket_dir)
    items: list[Any]
    if isinstance(raw, dict):
        items = []
        for uid, val in raw.items():
            if isinstance(val, dict):
                entry = dict(val)
                entry.setdefault("uid", int(uid))
                items.append(entry)
            else:
                items.append(val)
    else:
        items = list(raw)

    result: list[EncryptedSubmission] = []
    for item in items:
        if isinstance(item, EncryptedSubmission):
            path = Path(item.ciphertext_path)
            if not path.is_absolute() and not path.exists():
                candidate = bucket / path
                if candidate.exists():
                    item = EncryptedSubmission(
                        uid=item.uid,
                        epoch=item.epoch,
                        ciphertext_path=str(candidate),
                        commitment=item.commitment,
                    )
            result.append(item)
            continue

        if isinstance(item, dict):
            uid = int(item["uid"])
            ep = int(item.get("epoch", epoch))
            commitment = str(item.get("commitment") or item.get("commitment_hex"))
            raw_path = item.get("ciphertext_path") or item.get("bucket_key")
        else:
            uid = int(getattr(item, "uid"))
            ep = int(getattr(item, "epoch", epoch))
            commitment = str(
                getattr(item, "commitment", None)
                or getattr(item, "commitment_hex")
            )
            raw_path = getattr(item, "ciphertext_path", None) or getattr(
                item, "bucket_key"
            )

        path = Path(str(raw_path))
        if not path.is_absolute() and not path.exists():
            candidate = bucket / path
            if candidate.exists():
                path = candidate

        result.append(
            EncryptedSubmission(
                uid=uid,
                epoch=ep,
                ciphertext_path=str(path),
                commitment=commitment,
            )
        )
    return result


class ManagedScorer:
    """Context manager wrapping a contracts.Scorer and an optional eval server process."""

    def __init__(
        self,
        scorer: Scorer,
        process: Optional[subprocess.Popen] = None,
        on_close: Optional[Callable[[], None]] = None,
    ) -> None:
        self.scorer = scorer
        self._process = process
        self._on_close = on_close

    def loss(self, token_ids: list[list[int]], lora_path: Optional[str] = None) -> LossResult:
        return self.scorer.loss(token_ids, lora_path=lora_path)

    def close(self) -> None:
        if self._on_close is not None:
            try:
                self._on_close()
            finally:
                self._on_close = None
        if self._process is not None:
            proc = self._process
            self._process = None
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    def __enter__(self) -> "ManagedScorer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _wait_for_http_ready(base_url: str, proc: subprocess.Popen, timeout_sec: float = 300.0) -> None:
    """Poll /health and /v1/models until the vLLM server responds 200 or exits."""
    deadline = time.monotonic() + timeout_sec
    urls = [f"{base_url.rstrip('/')}/health", f"{base_url.rstrip('/')}/v1/models"]
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Eval server exited prematurely with return code {proc.returncode}."
            )
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if 200 <= resp.status < 300:
                        return
            except (urllib.error.URLError, OSError) as exc:
                last_err = exc
        time.sleep(1.0)
    raise TimeoutError(
        f"Eval server at {base_url} did not become ready within {timeout_sec}s (last error: {last_err})."
    )


@runtime_checkable
class TrialBackend(Protocol):
    """Interface for all external dependencies used by run_mock_trial."""

    def init_base_checkpoint(
        self,
        scale: str,
        out_dir: str,
        seed: int,
        dtype: str,
        tokenizer_dir: Optional[str] = None,
    ) -> str: ...

    def create_sampler(self, seed: int, cache_dir: str) -> Any: ...

    def sample_epoch(
        self,
        sampler: Any,
        epoch: int,
        n_miners: int,
        train_tokens_per_miner: int,
        eval_tokens: int,
        seq_len: int,
    ) -> NormalizedEpochData: ...

    def train_mock_miners(
        self,
        base_dir: str,
        epoch_data: Any,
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
    ) -> list[LoraRef]: ...

    def generate_keypair(self) -> tuple[str, str]: ...

    def encrypt_lora(
        self, adapter_dir: str, recipient_public_hex: str, out_path: str
    ) -> str: ...

    def decrypt_lora(self, enc_path: str, private_hex: str, out_dir: str) -> str: ...

    def commitment_hash(self, enc_path: str) -> str: ...

    def create_ledger(self, k: int, max_wait_blocks: int, bucket_dir: str) -> Any: ...

    def create_scorer(
        self,
        mode: str,
        base_dir: str,
        *,
        eval_url: Optional[str] = None,
        eval_port: int = 8000,
        manage_eval_server: bool = False,
        server_args: Optional[list[str]] = None,
    ) -> ManagedScorer: ...

    def get_coalition_builder(self) -> Callable: ...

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
    ) -> list[MinerScore]: ...

    def merge_loras(
        self,
        base_dir: str,
        weighted: list[tuple[str, float]],
        out_dir: str,
        epoch: int,
    ) -> MergeManifest: ...


class DefaultBackend:
    """Production backend that lazily resolves Modules A, B, C, and D."""

    def init_base_checkpoint(
        self,
        scale: str,
        out_dir: str,
        seed: int,
        dtype: str,
        tokenizer_dir: Optional[str] = None,
    ) -> str:
        try:
            mod = importlib.import_module("teutonic_m1.model.init_checkpoint")
        except Exception as exc:
            raise MissingModuleError(
                f"Missing Module A (teutonic_m1.model.init_checkpoint): {exc}"
            ) from exc

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if hasattr(mod, "init_checkpoint") and callable(mod.init_checkpoint):
            _call_with_supported_kwargs(
                mod.init_checkpoint,
                scale=scale,
                out_dir=str(out_path),
                out=str(out_path),
                seed=seed,
                dtype=dtype,
                tokenizer_dir=tokenizer_dir,
            )
            return str(out_path)

        cmd = [
            sys.executable,
            "-m",
            "teutonic_m1.model.init_checkpoint",
            "--scale",
            scale,
            "--out",
            str(out_path),
            "--seed",
            str(seed),
            "--dtype",
            dtype,
        ]
        if tokenizer_dir:
            cmd.extend(["--tokenizer-dir", tokenizer_dir])
        subprocess.run(cmd, check=True)
        return str(out_path)

    def create_sampler(self, seed: int, cache_dir: str) -> Any:
        cls = _lazy_import_attr(
            "teutonic_m1.data.teutonic_dataset", "EpochSampler", "Module D (data)"
        )
        return cls(seed=seed, cache_dir=cache_dir)

    def sample_epoch(
        self,
        sampler: Any,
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
        epoch_data: Any,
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
        fn = _lazy_import_attr(
            "teutonic_m1.trainer.train_lora", "train_mock_miners", "Module D (trainer)"
        )
        return _call_with_supported_kwargs(
            fn,
            base_dir,
            epoch_data,
            n_miners,
            out_dir,
            poison=poison,
            epoch=epoch,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            seed=seed,
        )

    def generate_keypair(self) -> tuple[str, str]:
        fn = _lazy_import_attr(
            "teutonic_m1.protocol.crypto", "generate_keypair", "Module C (crypto)"
        )
        return fn()

    def encrypt_lora(
        self, adapter_dir: str, recipient_public_hex: str, out_path: str
    ) -> str:
        fn = _lazy_import_attr(
            "teutonic_m1.protocol.crypto", "encrypt_lora", "Module C (crypto)"
        )
        return fn(adapter_dir, recipient_public_hex, out_path)

    def decrypt_lora(self, enc_path: str, private_hex: str, out_dir: str) -> str:
        fn = _lazy_import_attr(
            "teutonic_m1.protocol.crypto", "decrypt_lora", "Module C (crypto)"
        )
        return fn(enc_path, private_hex, out_dir)

    def commitment_hash(self, enc_path: str) -> str:
        fn = _lazy_import_attr(
            "teutonic_m1.protocol.crypto", "commitment_hash", "Module C (crypto)"
        )
        return fn(enc_path)

    def create_ledger(self, k: int, max_wait_blocks: int, bucket_dir: str) -> Any:
        cls = _lazy_import_attr(
            "teutonic_m1.protocol.quorum", "MockLedger", "Module C (quorum)"
        )
        return cls(k=k, max_wait_blocks=max_wait_blocks, bucket_dir=bucket_dir)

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
        if mode == "cpu-smoke":
            cls = _lazy_import_attr(
                "teutonic_m1.eval_server.client", "LocalHFScorer", "Module B (eval_server)"
            )
            return ManagedScorer(cls(base_dir))

        if mode == "live-b300":
            client_cls = _lazy_import_attr(
                "teutonic_m1.eval_server.client", "EvalClient", "Module B (eval_server)"
            )
            if eval_url and not manage_eval_server:
                return ManagedScorer(client_cls(eval_url))

            # Verify server module exists before spawning subprocess
            try:
                importlib.import_module("teutonic_m1.eval_server.server")
            except Exception as exc:
                raise MissingModuleError(
                    f"Missing Module B (teutonic_m1.eval_server.server): {exc}"
                ) from exc

            cmd = [
                sys.executable,
                "-m",
                "teutonic_m1.eval_server.server",
                "--model",
                str(base_dir),
                "--port",
                str(eval_port),
            ]
            if server_args:
                cmd.extend(server_args)
            proc = subprocess.Popen(cmd)
            url = f"http://127.0.0.1:{eval_port}"
            try:
                _wait_for_http_ready(url, proc)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise
            return ManagedScorer(client_cls(url), process=proc)

        raise ValueError(f"Unknown trial mode: {mode!r} (expected 'cpu-smoke' or 'live-b300')")

    def get_coalition_builder(self) -> Callable:
        return _lazy_import_attr(
            "teutonic_m1.eval_server.coalition", "build_coalition", "Module B (coalition)"
        )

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
        fn = _lazy_import_attr(
            "teutonic_m1.protocol.shapley", "score_epoch", "Module C (shapley)"
        )
        return _call_with_supported_kwargs(
            fn,
            scorer,
            eval_token_ids,
            submissions,
            n_permutations=n_permutations,
            max_lora_rank=max_lora_rank,
            coalition_builder=coalition_builder,
            seed=seed,
            screen_cfg=screen_cfg,
        )

    def merge_loras(
        self,
        base_dir: str,
        weighted: list[tuple[str, float]],
        out_dir: str,
        epoch: int,
    ) -> MergeManifest:
        fn = _lazy_import_attr(
            "teutonic_m1.protocol.merge", "merge_loras", "Module C (merge)"
        )
        return fn(base_dir, weighted, out_dir, epoch)
