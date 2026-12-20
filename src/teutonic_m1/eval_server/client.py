"""EvalClient (vLLM OpenAI dense weight-swap & multi-LoRA scorer) and LocalHFScorer (CPU/GPU HF fallback).

Both implement teutonic_m1.contracts.Scorer:
    loss(token_ids: list[list[int]], lora_path: Optional[str] = None) -> LossResult
and also expose:
    loss_coalition(token_ids: list[list[int]], weighted_adapters: list[tuple[str, float]]) -> LossResult
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import queue
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import requests
from requests.adapters import HTTPAdapter

from teutonic_m1.config import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE
from teutonic_m1.contracts import LossResult
from teutonic_m1.protocol.adapter import compute_lora_delta, parse_adapter_dir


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
    """HTTP client for a vLLM OpenAI-compatible eval server.

    Supports both:
    - **Dense weight-swap mode** (weight_swap=True): swaps full-layer coalition weights
      in-VRAM via POST /collective_rpc + POST /reset_prefix_cache, then scores against
      the dense base model via /v1/completions (prompt_logprobs=1).
    - **Legacy multi-LoRA mode** (weight_swap=False): dynamically loads/unloads PEFT LoRA
      adapters via /v1/load_lora_adapter.

    Implements teutonic_m1.contracts.Scorer.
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
        weight_swap: bool = False,
        reset_cache_on_swap: bool = True,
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
        self.weight_swap = weight_swap
        self.reset_cache_on_swap = reset_cache_on_swap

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

    # ---- vLLM 0.35.0 dev-mode collective_rpc & prefix cache endpoints ----

    def collective_rpc(
        self,
        method: str,
        *,
        args: Sequence[str] = (),
        kwargs: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> list[Any]:
        """Call POST /collective_rpc on a vLLM server running with VLLM_SERVER_DEV_MODE=1."""
        body: dict[str, Any] = {
            "method": str(method),
            "args": [str(a) for a in args],
            "kwargs": {str(k): str(v) for k, v in (kwargs or {}).items()},
        }
        if timeout is not None:
            body["timeout"] = float(timeout)
        resp = self._session.post(
            f"{self.base_url}/collective_rpc",
            json=body,
            timeout=timeout if timeout is not None else self.timeout,
        )
        resp.raise_for_status()
        if not resp.content:
            return []
        data = resp.json()
        return list(data.get("results", []))

    def reset_prefix_cache(
        self,
        *,
        reset_running_requests: bool = False,
        reset_external: bool = False,
    ) -> bool:
        """Call POST /reset_prefix_cache on a vLLM server running with VLLM_SERVER_DEV_MODE=1."""
        resp = self._session.post(
            f"{self.base_url}/reset_prefix_cache",
            params={
                "reset_running_requests": str(bool(reset_running_requests)).lower(),
                "reset_external": str(bool(reset_external)).lower(),
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        if not resp.content:
            return True
        return bool(resp.json().get("success", True))

    def snapshot_base_weights(self) -> list[Any]:
        """Trigger snapshot_base_weights() on all vLLM workers."""
        return self.collective_rpc("snapshot_base_weights")

    def reset_to_base(self) -> list[Any]:
        """Restore base shadow weights on all vLLM workers and reset prefix cache."""
        res = self.collective_rpc("reset_to_base")
        if self.reset_cache_on_swap:
            self.reset_prefix_cache()
        return res

    def apply_coalition(
        self,
        weighted_adapters: Sequence[tuple[str | os.PathLike[str], float]],
    ) -> list[Any]:
        """Apply weighted full-layer adapters in-VRAM via collective_rpc and reset prefix cache."""
        payload = {
            "adapters": [
                {"path": str(Path(p).resolve()) if Path(p).exists() else str(p), "weight": float(w)}
                for p, w in weighted_adapters
            ]
        }
        res = self.collective_rpc("apply_coalition", args=[json.dumps(payload)])
        if self.reset_cache_on_swap:
            self.reset_prefix_cache()
        return res

    # ---- Legacy multi-LoRA endpoints ----

    def load_lora(self, name: str, path: str | os.PathLike[str]) -> None:
        resolved = str(Path(path).resolve()) if Path(path).exists() else str(path)
        resp = self._session.post(
            f"{self.base_url}/v1/load_lora_adapter",
            json={"lora_name": name, "lora_path": resolved},
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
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

        ordered = sorted(choices, key=lambda c: int(c.get("index", 0)))
        results: list[tuple[float, int]] = []
        for seq, choice in zip(batch, ordered):
            plp = _extract_choice_prompt_logprobs(choice)
            results.append(_score_sequence_from_prompt_logprobs(seq, plp))
        return results

    def _score_sequences(self, model_name: str, token_ids: list[list[int]]) -> LossResult:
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

    def loss_coalition(
        self,
        token_ids: list[list[int]],
        weighted_adapters: Sequence[tuple[str | os.PathLike[str], float]],
    ) -> LossResult:
        """Swap a weighted full-layer coalition into vLLM via collective_rpc and score."""
        if not token_ids:
            return LossResult(mean_nll=0.0, n_tokens=0, per_seq_nll=[])

        active = [(p, float(w)) for p, w in weighted_adapters if float(w) != 0.0]
        if active:
            self.apply_coalition(active)
        else:
            self.reset_to_base()
        model_name = self._get_base_model()
        return self._score_sequences(model_name, token_ids)

    def loss(
        self, token_ids: list[list[int]], lora_path: Optional[str] = None
    ) -> LossResult:
        if not token_ids:
            return LossResult(mean_nll=0.0, n_tokens=0, per_seq_nll=[])

        if self.weight_swap:
            if lora_path is None:
                self.reset_to_base()
            else:
                self.apply_coalition([(lora_path, 1.0)])
            return self._score_sequences(self._get_base_model(), token_ids)

        model_name, should_unload = self._resolve_model(lora_path)
        try:
            return self._score_sequences(model_name, token_ids)
        finally:
            if should_unload:
                self.unload_lora(model_name)


def parse_eval_server_urls(values: Any) -> list[str]:
    """Normalize ``--eval-server-url`` input into an ordered, de-duplicated list of worker URLs.

    Accepts a single URL, a comma-separated string, or a (possibly repeated) sequence of either.
    Trailing slashes are stripped; first occurrence wins.
    """
    if values is None:
        items: list[Any] = []
    elif isinstance(values, (str, os.PathLike)):
        items = [values]
    else:
        items = list(values)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for part in str(item).split(","):
            url = part.strip().rstrip("/")
            if not url or url in seen:
                continue
            seen.add(url)
            out.append(url)
    if not out:
        raise ValueError("at least one eval server URL is required")
    return out


class EvalPoolError(RuntimeError):
    """Raised when one or more eval pool workers are unusable."""


class EvalClientPool:
    """Thread-safe pool of weight-swap ``EvalClient`` workers (one per GPU / vLLM server URL).

    A ``queue.Queue`` hands out worker clients so **each worker executes at most one
    weight-swap + loss pass at a time** (two concurrent ``apply_coalition`` /
    ``reset_to_base`` calls on the same GPU would corrupt scoring). After every pass the
    worker is reset to base weights, and the client is always returned to the queue.
    """

    def __init__(
        self,
        urls: Any,
        *,
        weight_swap: bool = True,
        reset_after_pass: bool = True,
        client_factory: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> None:
        self.urls = parse_eval_server_urls(urls)
        self.weight_swap = bool(weight_swap)
        self.reset_after_pass = bool(reset_after_pass)
        factory = client_factory or (lambda u: EvalClient(u, weight_swap=self.weight_swap, **client_kwargs))
        self.clients: list[Any] = [factory(u) for u in self.urls]
        self._available: "queue.Queue[Any]" = queue.Queue()
        for c in self.clients:
            self._available.put(c)
        self._stats_lock = threading.Lock()
        self._active_by_url: dict[str, int] = {}
        self.max_active_by_url: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.clients)

    @property
    def size(self) -> int:
        return len(self.clients)

    def close(self) -> None:
        for c in self.clients:
            close = getattr(c, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> "EvalClientPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _url_of(self, client: Any) -> str:
        return str(getattr(client, "base_url", id(client)))

    @contextlib.contextmanager
    def acquire(self, timeout: Optional[float] = None) -> Iterator[Any]:
        """Borrow an idle worker client exclusively; always returned to the pool."""
        client = self._available.get() if timeout is None else self._available.get(timeout=timeout)
        url = self._url_of(client)
        with self._stats_lock:
            n = self._active_by_url.get(url, 0) + 1
            self._active_by_url[url] = n
            self.max_active_by_url[url] = max(self.max_active_by_url.get(url, 0), n)
        try:
            yield client
        finally:
            with self._stats_lock:
                self._active_by_url[url] -= 1
            self._available.put(client)

    def prepare_workers(
        self,
        expected_base_path: Optional[str | os.PathLike[str]] = None,
        expected_base_sha: Optional[str] = None,
    ) -> dict[str, dict[str, Any]]:
        """Check every worker: reuse an existing base shadow (``shadow_ready``) or snapshot it.

        Never re-snapshots a worker whose shadow is already ready (its live weights may hold a
        coalition mid-pass from another process otherwise, and re-cloning is wasteful). A worker
        that reports an active coalition is reset to base. Raises ``EvalPoolError`` if any worker
        is unreachable or unhealthy.

        When ``expected_base_path`` and/or ``expected_base_sha`` are given, every worker must
        report (via ``get_weight_swap_status``) that it has that base checkpoint loaded:
        ``model_path`` must resolve to the same directory as ``expected_base_path``, and, when both
        are known, the worker's ``base_sha256`` must equal ``expected_base_sha``. A worker that
        does not report its loaded model, or reports a different one, raises ``EvalPoolError``
        instead of silently scoring against a stale base checkpoint.
        """
        status: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        check_base = expected_base_path is not None or expected_base_sha is not None
        exp_path_resolved: Optional[str] = None
        if expected_base_path is not None:
            exp_path_resolved = str(Path(expected_base_path).resolve())

        def base_mismatch(url: str, info: dict[str, Any]) -> Optional[str]:
            if not check_base:
                return None
            loaded = info.get("model_path_resolved") or info.get("model_path")
            loaded_sha = info.get("base_sha256")
            if exp_path_resolved is not None:
                if not loaded:
                    return (
                        f"{url}: eval worker does not report its loaded model_path "
                        f"(expected base checkpoint {exp_path_resolved}); restart the eval server "
                        f"with the current code and --model {exp_path_resolved}"
                    )
                try:
                    loaded_resolved = str(Path(str(loaded)).resolve())
                except Exception:  # noqa: BLE001
                    loaded_resolved = str(loaded)
                if loaded_resolved != exp_path_resolved:
                    return (
                        f"{url}: eval worker has base checkpoint {loaded_resolved} loaded, but this "
                        f"epoch's --base-checkpoint is {exp_path_resolved}; restart the eval servers "
                        f"with --model {exp_path_resolved}"
                    )
            if expected_base_sha:
                if exp_path_resolved is None and not loaded_sha:
                    return (
                        f"{url}: eval worker does not report its base_sha256 "
                        f"(expected {expected_base_sha})"
                    )
                if loaded_sha and str(loaded_sha).lower() != str(expected_base_sha).lower():
                    return (
                        f"{url}: eval worker base checkpoint sha256 {loaded_sha} != expected "
                        f"base checkpoint sha256 {expected_base_sha} (loaded model {loaded})"
                    )
            return None

        def check(client: Any) -> tuple[str, dict[str, Any], Optional[str]]:
            url = self._url_of(client)
            info: dict[str, Any] = {}
            try:
                if not client.health():
                    return url, info, f"{url}: /health not OK"
                if not self.weight_swap:
                    return url, info, None
                try:
                    res = client.collective_rpc("get_weight_swap_status")
                    info = dict(res[0]) if res and isinstance(res[0], dict) else {}
                except Exception as exc:  # noqa: BLE001 - older servers may not expose status
                    info = {"status_error": f"{type(exc).__name__}: {exc}"}
                mismatch = base_mismatch(url, info)
                if mismatch:
                    return url, info, mismatch
                if not info.get("shadow_ready", False):
                    client.snapshot_base_weights()
                    info["snapshotted"] = True
                elif str(info.get("active_coalition_sha256", "base")) != "base":
                    client.reset_to_base()
                    info["reset_to_base"] = True
                return url, info, None
            except Exception as exc:  # noqa: BLE001
                return url, info, f"{url}: {type(exc).__name__}: {exc}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.clients)) as ex:
            for url, info, err in ex.map(check, self.clients):
                status[url] = info
                if err:
                    errors.append(err)
        if errors:
            raise EvalPoolError("eval pool worker check failed: " + "; ".join(errors))
        return status

    def loss_coalition(
        self,
        token_ids: list[list[int]],
        weighted_adapters: Sequence[tuple[str | os.PathLike[str], float]],
    ) -> LossResult:
        """Score one coalition pass on an exclusively-held worker, then reset it to base."""
        with self.acquire() as client:
            try:
                return client.loss_coalition(token_ids, weighted_adapters)
            finally:
                if self.weight_swap and self.reset_after_pass:
                    try:
                        client.reset_to_base()
                    except Exception as exc:  # noqa: BLE001 - best effort cleanup
                        import sys

                        print(
                            f"[eval-pool] WARNING: reset_to_base failed on {self._url_of(client)}: "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )

    def loss(self, token_ids: list[list[int]], lora_path: Optional[str] = None) -> LossResult:
        weighted = [(lora_path, 1.0)] if lora_path is not None else []
        return self.loss_coalition(token_ids, weighted)

    def worker_statuses(self) -> dict[str, Any]:
        """Return ``get_weight_swap_status`` for each worker URL."""
        out: dict[str, Any] = {}
        for c in self.clients:
            res = c.collective_rpc("get_weight_swap_status")
            out[self._url_of(c)] = res[0] if res else None
        return out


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
    """CPU/GPU HuggingFace fallback scorer implementing teutonic_m1.contracts.Scorer.

    Applies full-layer adapters (2D LoRA pairs including embed_tokens/lm_head AND
    direct additive deltas delta.*) temporarily in-place with exact weight restoration
    so arbitrary adapters and coalitions work cleanly without mutating the base model.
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
        self._params_by_name: dict[str, Any] = {}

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
            try:
                import teutonic_m1.model  # noqa: F401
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
            self._params_by_name = dict(self._model.named_parameters())

        return self._model

    @contextlib.contextmanager
    def _apply_coalition_temporarily(
        self, weighted_adapters: Sequence[tuple[str | os.PathLike[str], float]]
    ) -> Iterator[None]:
        active = [(str(p), float(w)) for p, w in weighted_adapters if float(w) != 0.0]
        if not active:
            yield
            return

        import torch

        param_keys = set(self._params_by_name.keys())
        # Accumulate per-parameter deltas in FP32
        lora_contribs: dict[str, list[tuple[float, Any, Any, bool]]] = {}
        delta_contribs: dict[str, list[tuple[float, Any]]] = {}

        for adapter_dir, weight in active:
            parsed = parse_adapter_dir(adapter_dir, available_hf_keys=param_keys, device="cpu")
            for hf_key, (a_t, b_t, transpose_prod) in parsed.lora_pairs.items():
                if hf_key not in self._params_by_name:
                    raise KeyError(f"LoRA target parameter {hf_key!r} not found in model")
                lora_contribs.setdefault(hf_key, []).append(
                    (weight * parsed.scale, a_t, b_t, transpose_prod)
                )
            for hf_key, d_t in parsed.additive_deltas.items():
                if hf_key not in self._params_by_name:
                    raise KeyError(f"Delta parameter {hf_key!r} not found in model")
                delta_contribs.setdefault(hf_key, []).append((weight, d_t))

        touched = sorted(set(lora_contribs.keys()) | set(delta_contribs.keys()))
        backups: list[tuple[Any, Any]] = []
        try:
            with torch.no_grad():
                for pname in touched:
                    w = self._params_by_name[pname]
                    backups.append((w, w.detach().clone()))
                    acc = w.detach().float()
                    for coeff, a_t, b_t, transpose_prod in lora_contribs.get(pname, ()):
                        a_dev = a_t.to(device=w.device, dtype=torch.float32)
                        b_dev = b_t.to(device=w.device, dtype=torch.float32)
                        delta = compute_lora_delta(
                            a_dev, b_dev, scale=coeff, transpose_product=transpose_prod
                        )
                        if delta.shape == acc.shape:
                            acc = acc + delta
                        elif delta.T.shape == acc.shape:
                            acc = acc + delta.T
                        else:
                            raise ValueError(
                                f"Delta shape {tuple(delta.shape)} incompatible with weight shape "
                                f"{tuple(acc.shape)} for parameter {pname!r}"
                            )
                    for coeff, d_t in delta_contribs.get(pname, ()):
                        d_dev = d_t.to(device=w.device, dtype=torch.float32)
                        if d_dev.shape != acc.shape:
                            raise ValueError(
                                f"Additive delta shape {tuple(d_dev.shape)} != weight shape "
                                f"{tuple(acc.shape)} for parameter {pname!r}"
                            )
                        acc = acc + d_dev * float(coeff)
                    w.data.copy_(acc.to(dtype=w.dtype))
            yield
        finally:
            with torch.no_grad():
                for w, orig in backups:
                    w.data.copy_(orig)

    def _run_loss(self, model: Any, token_ids: list[list[int]]) -> LossResult:
        import torch
        import torch.nn.functional as F

        total_nll = 0.0
        total_tokens = 0
        per_seq_nll: list[float] = []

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

    def loss_coalition(
        self,
        token_ids: list[list[int]],
        weighted_adapters: Sequence[tuple[str | os.PathLike[str], float]],
    ) -> LossResult:
        if not token_ids:
            return LossResult(mean_nll=0.0, n_tokens=0, per_seq_nll=[])
        import torch

        model = self._ensure_loaded()
        with self._apply_coalition_temporarily(weighted_adapters), torch.no_grad():
            return self._run_loss(model, token_ids)

    def loss(
        self, token_ids: list[list[int]], lora_path: Optional[str] = None
    ) -> LossResult:
        if not token_ids:
            return LossResult(mean_nll=0.0, n_tokens=0, per_seq_nll=[])
        weighted = [(lora_path, 1.0)] if lora_path is not None else []
        return self.loss_coalition(token_ids, weighted)
