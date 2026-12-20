"""EvalClient (vLLM OpenAI multi-LoRA scorer) and LocalHFScorer (CPU/GPU HF fallback).

Both implement teutonic_m1.contracts.Scorer:
    loss(token_ids: list[list[int]], lora_path: Optional[str] = None) -> LossResult
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

import requests
from requests.adapters import HTTPAdapter

from teutonic_m1.config import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE
from teutonic_m1.contracts import LossResult


def _extract_choice_prompt_logprobs(choice: dict[str, Any]) -> list[Any]:
    """Extract prompt_logprobs list from a vLLM /v1/completions choice object."""
    if "prompt_logprobs" in choice and choice["prompt_logprobs"] is not None:
        return choice["prompt_logprobs"]
    logprobs_obj = choice.get("logprobs")
    if isinstance(logprobs_obj, dict) and "prompt_logprobs" in logprobs_obj:
        return logprobs_obj["prompt_logprobs"]
    raise ValueError(
        f"Completion choice missing 'prompt_logprobs'; keys={sorted(choice.keys())}"
    )


def _lookup_token_logprob(step_entry: Any, token_id: int) -> float:
    """Extract the logprob for token_id from a single prompt_logprobs step entry."""
    if step_entry is None:
        raise ValueError(f"Unexpected None prompt_logprobs entry for token_id={token_id}")
    if isinstance(step_entry, (int, float)):
        return float(step_entry)
    if isinstance(step_entry, dict):
        val = step_entry.get(str(token_id))
        if val is None:
            val = step_entry.get(token_id)
        if val is None:
            raise KeyError(
                f"Token id {token_id} not found in prompt_logprobs entry keys={list(step_entry.keys())[:8]}"
            )
        if isinstance(val, dict):
            return float(val["logprob"])
        return float(val)
    raise TypeError(f"Unsupported prompt_logprobs entry type: {type(step_entry).__name__}")


def _score_sequence_from_prompt_logprobs(
    seq: list[int], prompt_logprobs: list[Any]
) -> tuple[float, int]:
    """Compute (sum_nll, n_scored_tokens) for one token sequence."""
    if len(seq) < 2:
        return 0.0, 0
    if len(prompt_logprobs) != len(seq):
        raise ValueError(
            f"prompt_logprobs length ({len(prompt_logprobs)}) != sequence length ({len(seq)})"
        )
    seq_nll = 0.0
    for pos in range(1, len(seq)):
        lp = _lookup_token_logprob(prompt_logprobs[pos], int(seq[pos]))
        seq_nll += -lp
    return seq_nll, len(seq) - 1


def _adapter_lora_name(lora_dir: Path) -> str:
    """Generate a deterministic, URL/vLLM-safe served LoRA name for an adapter directory."""
    weights_path = lora_dir / ADAPTER_WEIGHTS_FILE
    h = hashlib.sha256()
    if weights_path.is_file():
        with weights_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    else:
        h.update(str(lora_dir.resolve()).encode("utf-8"))
    return f"lora_{h.hexdigest()[:16]}"


class EvalClient:
    """HTTP client for a vLLM OpenAI-compatible multi-LoRA eval server.

    Implements `teutonic_m1.contracts.Scorer`.
    """

    def __init__(
        self,
        base_url: str,
        *,
        base_model: Optional[str] = None,
        batch_size: int = 16,
        max_concurrency: int = 8,
        timeout: float = 120.0,
        api_key: Optional[str] = None,
        auto_load_lora: bool = True,
        auto_unload_lora: bool = False,
        prompt_logprobs: int = 1,
        max_tokens: int = 1,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")

        self.base_url = base_url.rstrip("/")
        self._base_model = base_model
        self.batch_size = batch_size
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.auto_load_lora = auto_load_lora
        self.auto_unload_lora = auto_unload_lora
        self.prompt_logprobs = prompt_logprobs
        self.max_tokens = max_tokens

        self._lock = threading.Lock()
        self._loaded_by_path: dict[str, str] = {}
        self._served_names: set[str] = set()

        self._session = requests.Session()
        pool_size = max(16, max_concurrency * 2)
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> EvalClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def health(self) -> bool:
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=self.timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        resp = self._session.get(f"{self.base_url}/v1/models", timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        return [str(item["id"]) for item in payload.get("data", [])]

    def _get_base_model(self) -> str:
        with self._lock:
            if self._base_model is not None:
                return self._base_model
        models = self.list_models()
        if not models:
            raise RuntimeError(f"No models reported by {self.base_url}/v1/models")
        with self._lock:
            if self._base_model is None:
                self._base_model = models[0]
            return self._base_model

    def load_lora(self, name: str, path: str | os.PathLike[str]) -> None:
        resolved = str(Path(path).resolve()) if Path(path).exists() else str(path)
        resp = self._session.post(
            f"{self.base_url}/v1/load_lora_adapter",
            json={"lora_name": name, "lora_path": resolved},
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            # Tolerate idempotent reload if server reports already loaded
            if resp.status_code in (400, 409) and "already" in resp.text.lower():
                pass
            else:
                resp.raise_for_status()
        with self._lock:
            self._loaded_by_path[resolved] = name
            self._served_names.add(name)

    def unload_lora(self, name: str) -> None:
        resp = self._session.post(
            f"{self.base_url}/v1/unload_lora_adapter",
            json={"lora_name": name},
            timeout=self.timeout,
        )
        if resp.status_code >= 400 and resp.status_code != 404:
            resp.raise_for_status()
        with self._lock:
            self._served_names.discard(name)
            to_del = [p for p, n in self._loaded_by_path.items() if n == name]
            for p in to_del:
                del self._loaded_by_path[p]

    @contextlib.contextmanager
    def lora_context(
        self, path: str | os.PathLike[str], name: Optional[str] = None
    ) -> Iterator[str]:
        lora_dir = Path(path)
        lora_name = name or _adapter_lora_name(lora_dir)
        self.load_lora(lora_name, lora_dir)
        try:
            yield lora_name
        finally:
            self.unload_lora(lora_name)

    def _resolve_model(self, lora_path: Optional[str]) -> tuple[str, bool]:
        """Resolve lora_path to (served_model_name, should_unload_after)."""
        if lora_path is None:
            return self._get_base_model(), False

        with self._lock:
            if lora_path in self._served_names:
                return lora_path, False

        p = Path(lora_path)
        if p.exists():
            resolved = str(p.resolve())
            with self._lock:
                existing = self._loaded_by_path.get(resolved)
                if existing is not None:
                    return existing, False
            if self.auto_load_lora:
                name = _adapter_lora_name(p)
                self.load_lora(name, resolved)
                return name, self.auto_unload_lora

        # Assume caller passed an already-served LoRA name
        return lora_path, False

    def _score_batch(
        self, model_name: str, batch: list[list[int]]
    ) -> list[tuple[float, int]]:
        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": batch,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "prompt_logprobs": self.prompt_logprobs,
            "add_special_tokens": False,
        }
        resp = self._session.post(
            f"{self.base_url}/v1/completions",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if len(choices) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} completion choices, got {len(choices)}"
            )

        # Sort choices by index to preserve batch ordering
        ordered = sorted(choices, key=lambda c: int(c.get("index", 0)))
        results: list[tuple[float, int]] = []
        for seq, choice in zip(batch, ordered):
            plp = _extract_choice_prompt_logprobs(choice)
            results.append(_score_sequence_from_prompt_logprobs(seq, plp))
        return results

    def loss(
        self, token_ids: list[list[int]], lora_path: Optional[str] = None
    ) -> LossResult:
        if not token_ids:
            return LossResult(mean_nll=0.0, n_tokens=0, per_seq_nll=[])

        model_name, should_unload = self._resolve_model(lora_path)
        try:
            batches: list[list[list[int]]] = [
                token_ids[i : i + self.batch_size]
                for i in range(0, len(token_ids), self.batch_size)
            ]

            if len(batches) == 1 or self.max_concurrency == 1:
                batch_results = [self._score_batch(model_name, b) for b in batches]
            else:
                workers = min(self.max_concurrency, len(batches))
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = [
                        ex.submit(self._score_batch, model_name, b) for b in batches
                    ]
                    batch_results = [f.result() for f in futures]

            total_nll = 0.0
            total_tokens = 0
            per_seq_nll: list[float] = []
            for br in batch_results:
                for seq_sum, seq_n in br:
                    total_nll += seq_sum
                    total_tokens += seq_n
                    per_seq_nll.append((seq_sum / seq_n) if seq_n > 0 else 0.0)

            mean_nll = (total_nll / total_tokens) if total_tokens > 0 else 0.0
            return LossResult(
                mean_nll=mean_nll, n_tokens=total_tokens, per_seq_nll=per_seq_nll
            )
        finally:
            if should_unload:
                self.unload_lora(model_name)


def _strip_peft_prefix(key: str) -> tuple[str, str] | None:
    """Return (module_path, 'A'|'B') from a PEFT safetensors key."""
    for suffix, side in (
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
    ):
        if key.endswith(suffix):
            prefix = key[: -len(suffix)]
            if prefix.startswith("base_model.model."):
                prefix = prefix[len("base_model.model.") :]
            return prefix, side
    return None


class LocalHFScorer:
    """CPU/GPU HuggingFace fallback scorer implementing `teutonic_m1.contracts.Scorer`.

    Applies LoRA deltas `(alpha / r) * B @ A` temporarily in-place with exact weight
    restoration so arbitrary adapters and coalitions work cleanly without mutating
    the base model permanently.
    """

    def __init__(
        self,
        model_dir: Optional[str | os.PathLike[str]] = None,
        *,
        model: Any = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        batch_size: int = 8,
        trust_remote_code: bool = False,
    ) -> None:
        if model_dir is None and model is None:
            raise ValueError("Either model_dir or model must be provided")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.model_dir = str(model_dir) if model_dir is not None else None
        self._model = model
        self._device_arg = device
        self._dtype_arg = dtype
        self.batch_size = batch_size
        self.trust_remote_code = trust_remote_code
        self._device: Any = None
        self._modules_by_name: dict[str, Any] = {}

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        device: Optional[str] = None,
        batch_size: int = 8,
    ) -> LocalHFScorer:
        return cls(model_dir=None, model=model, device=device, batch_size=batch_size)

    def _ensure_loaded(self) -> Any:
        import torch

        if self._model is None:
            # Register custom looped_qwen model if Module A is present
            try:
                import teutonic_m1.model  # noqa: F401
                # teutonic_m1.model is lazy; importing modeling registers
                # LoopedQwenForCausalLM with AutoModelForCausalLM.
                import teutonic_m1.model.modeling  # noqa: F401
            except Exception:
                pass
            from transformers import AutoModelForCausalLM

            dtype_map = {
                "float32": torch.float32,
                "fp32": torch.float32,
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
            }
            load_kwargs: dict[str, Any] = {
                "trust_remote_code": self.trust_remote_code,
            }
            assert self.model_dir is not None
            if self._dtype_arg is not None:
                target_dtype = dtype_map[self._dtype_arg]
                try:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_dir, dtype=target_dtype, **load_kwargs
                    )
                except TypeError:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_dir, torch_dtype=target_dtype, **load_kwargs
                    )
            else:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_dir, **load_kwargs
                )

        if self._device is None:
            if self._device_arg is not None:
                self._device = torch.device(self._device_arg)
                self._model.to(self._device)
            else:
                try:
                    self._device = next(self._model.parameters()).device
                except StopIteration:
                    self._device = torch.device("cpu")
            self._model.eval()
            self._modules_by_name = dict(self._model.named_modules())

        return self._model

    @contextlib.contextmanager
    def _apply_lora_temporarily(self, lora_path: Optional[str]) -> Iterator[None]:
        if lora_path is None:
            yield
            return

        import torch
        from safetensors.torch import load_file as pt_load_file

        lora_dir = Path(lora_path)
        with (lora_dir / ADAPTER_CONFIG_FILE).open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        r = int(cfg["r"])
        alpha = float(cfg.get("lora_alpha", r))
        scale = alpha / float(r)

        tensors = pt_load_file(str(lora_dir / ADAPTER_WEIGHTS_FILE), device="cpu")
        pairs: dict[str, dict[str, Any]] = {}
        for key, tensor in tensors.items():
            parsed = _strip_peft_prefix(key)
            if parsed is None:
                continue
            mod_name, side = parsed
            pairs.setdefault(mod_name, {})[side] = tensor

        backups: list[tuple[Any, Any]] = []
        try:
            with torch.no_grad():
                for mod_name, ab in pairs.items():
                    if "A" not in ab or "B" not in ab:
                        raise ValueError(f"Incomplete LoRA pair for {mod_name} in {lora_dir}")
                    if mod_name not in self._modules_by_name:
                        raise KeyError(
                            f"LoRA target module {mod_name!r} not found in model"
                        )
                    mod = self._modules_by_name[mod_name]
                    w = mod.weight
                    backups.append((w, w.detach().clone()))

                    a_t = ab["A"].to(device=w.device, dtype=torch.float32)
                    b_t = ab["B"].to(device=w.device, dtype=torch.float32)
                    delta = (b_t @ a_t) * scale
                    if delta.shape == w.shape:
                        w.data.copy_((w.detach().float() + delta).to(dtype=w.dtype))
                    elif delta.T.shape == w.shape:
                        # Handle transposed linear layers (e.g., GPT-2 Conv1D)
                        w.data.copy_((w.detach().float() + delta.T).to(dtype=w.dtype))
                    else:
                        raise ValueError(
                            f"Delta shape {tuple(delta.shape)} incompatible with weight shape "
                            f"{tuple(w.shape)} for module {mod_name!r}"
                        )
            yield
        finally:
            with torch.no_grad():
                for w, orig in backups:
                    w.data.copy_(orig)

    def loss(
        self, token_ids: list[list[int]], lora_path: Optional[str] = None
    ) -> LossResult:
        if not token_ids:
            return LossResult(mean_nll=0.0, n_tokens=0, per_seq_nll=[])

        import torch
        import torch.nn.functional as F

        model = self._ensure_loaded()
        total_nll = 0.0
        total_tokens = 0
        per_seq_nll: list[float] = []

        with self._apply_lora_temporarily(lora_path), torch.no_grad():
            for start in range(0, len(token_ids), self.batch_size):
                batch = token_ids[start : start + self.batch_size]
                max_len = max(len(seq) for seq in batch)
                if max_len < 2:
                    per_seq_nll.extend(0.0 for _ in batch)
                    continue

                bsz = len(batch)
                input_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=self._device)
                attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self._device)
                for i, seq in enumerate(batch):
                    if seq:
                        input_ids[i, : len(seq)] = torch.tensor(
                            seq, dtype=torch.long, device=self._device
                        )
                        attention_mask[i, : len(seq)] = 1

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                mask = attention_mask[:, 1:].bool()

                vocab_size = logits.shape[-1]
                token_nll = F.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape(bsz, max_len - 1)

                for i in range(bsz):
                    seq_mask = mask[i]
                    n_i = int(seq_mask.sum().item())
                    if n_i == 0:
                        per_seq_nll.append(0.0)
                    else:
                        s_i = float(token_nll[i][seq_mask].sum().item())
                        total_nll += s_i
                        total_tokens += n_i
                        per_seq_nll.append(s_i / n_i)

        mean_nll = (total_nll / total_tokens) if total_tokens > 0 else 0.0
        return LossResult(
            mean_nll=mean_nll, n_tokens=total_tokens, per_seq_nll=per_seq_nll
        )
