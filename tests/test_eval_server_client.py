"""Unit tests for EvalClient (against a fake HTTP vLLM server) and LocalHFScorer."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file as np_save_file

from teutonic_m1.config import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE
from teutonic_m1.contracts import LossResult, Scorer
from teutonic_m1.eval_server.client import EvalClient, LocalHFScorer
from teutonic_m1.eval_server.coalition import build_coalition


def _fake_token_logprob(model_name: str, prev_tok: int, cur_tok: int) -> float:
    """Deterministic negative log-prob function for the fake vLLM server."""
    h = abs(hash((model_name, prev_tok, cur_tok))) % 1000
    return -0.25 - (h / 1000.0) * 3.0


class FakeVLLMServer:
    """In-process fake vLLM OpenAI server supporting multi-LoRA and prompt_logprobs."""

    def __init__(self, base_model: str = "fake-looped-35b", reverse_choices: bool = True) -> None:
        self.base_model = base_model
        self.reverse_choices = reverse_choices
        self.loaded_loras: dict[str, str] = {}
        self.load_calls: list[tuple[str, str]] = []
        self.unload_calls: list[str] = []
        self.completion_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> FakeVLLMServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    with parent._lock:
                        ids = [parent.base_model, *sorted(parent.loaded_loras.keys())]
                    self._send_json(
                        200, {"object": "list", "data": [{"id": m} for m in ids]}
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path == "/v1/load_lora_adapter":
                    name = payload["lora_name"]
                    path = payload["lora_path"]
                    with parent._lock:
                        parent.loaded_loras[name] = path
                        parent.load_calls.append((name, path))
                    self._send_json(200, {"status": "loaded", "lora_name": name})
                elif self.path == "/v1/unload_lora_adapter":
                    name = payload["lora_name"]
                    with parent._lock:
                        parent.loaded_loras.pop(name, None)
                        parent.unload_calls.append(name)
                    self._send_json(200, {"status": "unloaded", "lora_name": name})
                elif self.path == "/v1/completions":
                    with parent._lock:
                        parent.completion_requests.append(payload)
                        known = {parent.base_model, *parent.loaded_loras.keys()}
                    model = payload["model"]
                    if model not in known:
                        self._send_json(404, {"error": f"unknown model {model}"})
                        return

                    prompts = payload["prompt"]
                    assert isinstance(prompts, list) and all(isinstance(p, list) for p in prompts)
                    assert payload.get("add_special_tokens") is False

                    choices = []
                    for idx, seq in enumerate(prompts):
                        plp: list[Any] = [None]
                        for t in range(1, len(seq)):
                            lp = _fake_token_logprob(model, int(seq[t - 1]), int(seq[t]))
                            plp.append(
                                {
                                    str(seq[t]): {
                                        "logprob": lp,
                                        "rank": 1,
                                        "decoded_token": f"t{seq[t]}",
                                    }
                                }
                            )
                        choices.append(
                            {"index": idx, "text": "", "prompt_logprobs": plp}
                        )
                    if parent.reverse_choices:
                        choices = list(reversed(choices))
                    self._send_json(200, {"id": "cmpl-fake", "choices": choices})
                else:
                    self._send_json(404, {"error": "not found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


def test_top_level_imports_are_light():
    """Importing teutonic_m1.eval_server must not eagerly import torch/transformers/vllm."""
    code = (
        "import sys; "
        "import teutonic_m1.eval_server; "
        "heavy = [m for m in ('torch', 'transformers', 'vllm', 'peft') if m in sys.modules]; "
        "assert not heavy, f'Heavy modules imported eagerly: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_eval_client_exact_nll_batched_concurrent_and_lora_lifecycle(tmp_path: Path):
    # Create a dummy adapter directory for auto-loading tests
    lora_dir = tmp_path / "adapter_1"
    lora_dir.mkdir()
    (lora_dir / ADAPTER_CONFIG_FILE).write_text('{"r": 4, "lora_alpha": 8}', encoding="utf-8")
    np_save_file(
        {"base_model.model.x.lora_A.weight": np.zeros((4, 4), dtype=np.float32)},
        str(lora_dir / ADAPTER_WEIGHTS_FILE),
    )

    prompts = [
        [1, 2, 3, 4, 5],
        [10, 20, 30],
        [7, 8, 9, 10, 11, 12, 13],
        [42],  # length 1 -> 0 scored tokens
        [5, 6, 7, 8],
        [100, 101, 102, 103, 104],
        [9, 8, 7],
    ]

    with FakeVLLMServer(base_model="teutonic-35b", reverse_choices=True) as srv:
        with EvalClient(srv.url, batch_size=2, max_concurrency=4) as client:
            assert isinstance(client, Scorer)
            assert client.health()
            assert client.list_models() == ["teutonic-35b"]

            res = client.loss(prompts, lora_path=None)
            assert isinstance(res, LossResult)

            # Compute ground truth manually
            expected_per_seq = []
            tot_nll = 0.0
            tot_tok = 0
            for seq in prompts:
                if len(seq) < 2:
                    expected_per_seq.append(0.0)
                    continue
                s = sum(
                    -_fake_token_logprob("teutonic-35b", seq[t - 1], seq[t])
                    for t in range(1, len(seq))
                )
                n = len(seq) - 1
                tot_nll += s
                tot_tok += n
                expected_per_seq.append(s / n)

            assert res.n_tokens == tot_tok
            assert math.isclose(res.mean_nll, tot_nll / tot_tok, rel_tol=1e-12)
            for got, exp in zip(res.per_seq_nll, expected_per_seq):
                assert math.isclose(got, exp, rel_tol=1e-12)

            # Auto-load LoRA from directory path
            res_lora = client.loss(prompts[:3], lora_path=str(lora_dir))
            assert len(srv.load_calls) == 1
            loaded_name = srv.load_calls[0][0]
            assert loaded_name in srv.loaded_loras
            assert res_lora.mean_nll != res.mean_nll

            # Calling again reuses already-loaded adapter (no duplicate load call)
            res_lora_2 = client.loss(prompts[:3], lora_path=str(lora_dir))
            assert len(srv.load_calls) == 1
            assert math.isclose(res_lora.mean_nll, res_lora_2.mean_nll, rel_tol=1e-12)

            # Explicit unload
            client.unload_lora(loaded_name)
            assert loaded_name not in srv.loaded_loras
            assert srv.unload_calls == [loaded_name]

            # Context manager loads and unloads cleanly
            with client.lora_context(lora_dir, name="custom_lora") as name:
                assert name == "custom_lora"
                assert "custom_lora" in srv.loaded_loras
                _ = client.loss(prompts[:2], lora_path=name)
            assert "custom_lora" not in srv.loaded_loras


def _build_tiny_hf_qwen2(model_dir: Path) -> Any:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    model.save_pretrained(str(model_dir))
    return model


def _save_qwen2_lora(
    out_dir: Path,
    model: Any,
    *,
    r: int,
    lora_alpha: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Create a LoRA targeting Qwen2 q_proj and o_proj and return {mod_name: delta_fp64}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    deltas: dict[str, np.ndarray] = {}
    scale = lora_alpha / float(r)

    for name, mod in model.named_modules():
        if name.endswith(".q_proj") or name.endswith(".o_proj"):
            out_dim, in_dim = mod.weight.shape
            a = rng.standard_normal((r, in_dim)).astype(np.float32) * 0.05
            b = rng.standard_normal((out_dim, r)).astype(np.float32) * 0.05
            tensors[f"base_model.model.{name}.lora_A.weight"] = a
            tensors[f"base_model.model.{name}.lora_B.weight"] = b
            deltas[name] = scale * (b.astype(np.float64) @ a.astype(np.float64))

    np_save_file(tensors, str(out_dir / ADAPTER_WEIGHTS_FILE))
    cfg = {
        "bias": "none",
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": r,
        "target_modules": ["o_proj", "q_proj"],
    }
    (out_dir / ADAPTER_CONFIG_FILE).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return deltas


def test_local_hf_scorer_exact_loss_and_coalition_equivalence(tmp_path: Path):
    import torch
    import torch.nn.functional as F

    model_dir = tmp_path / "tiny_qwen2"
    ref_model = _build_tiny_hf_qwen2(model_dir)

    prompts = [
        [1, 5, 9, 12, 33, 4],
        [7, 15, 22],
        [3, 4, 5, 6, 7, 8, 9, 10],
    ]

    scorer = LocalHFScorer(model_dir, device="cpu", batch_size=2)
    assert isinstance(scorer, Scorer)

    # 1. Verify base loss matches manual per-sequence PyTorch cross-entropy
    base_res = scorer.loss(prompts, lora_path=None)
    manual_per_seq = []
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for seq in prompts:
            inp = torch.tensor([seq], dtype=torch.long)
            logits = ref_model(input_ids=inp).logits[0, :-1].float()
            targets = inp[0, 1:]
            nll = F.cross_entropy(logits, targets, reduction="sum").item()
            n = len(seq) - 1
            tot_nll += nll
            tot_tok += n
            manual_per_seq.append(nll / n)

    assert base_res.n_tokens == tot_tok
    assert math.isclose(base_res.mean_nll, tot_nll / tot_tok, rel_tol=1e-5, abs_tol=1e-6)
    for got, exp in zip(base_res.per_seq_nll, manual_per_seq):
        assert math.isclose(got, exp, rel_tol=1e-5, abs_tol=1e-6)

    # 2. Verify coalition LoRA scored by LocalHFScorer equals manually summed deltas on base model
    lora1_dir = tmp_path / "lora1"
    lora2_dir = tmp_path / "lora2"
    deltas1 = _save_qwen2_lora(lora1_dir, ref_model, r=4, lora_alpha=8.0, seed=11)
    deltas2 = _save_qwen2_lora(lora2_dir, ref_model, r=6, lora_alpha=12.0, seed=22)

    coalition_dir = tmp_path / "coalition"
    build_coalition([(str(lora1_dir), 0.6), (str(lora2_dir), 0.4)], coalition_dir, max_lora_rank=16)

    coalition_res = scorer.loss(prompts, lora_path=str(coalition_dir))
    assert not math.isclose(coalition_res.mean_nll, base_res.mean_nll, rel_tol=1e-6)

    # Base weights must be restored cleanly after LoRA scoring
    base_res_after = scorer.loss(prompts, lora_path=None)
    assert math.isclose(base_res_after.mean_nll, base_res.mean_nll, rel_tol=1e-7, abs_tol=1e-7)

    # Manually add 0.6*delta1 + 0.4*delta2 to ref_model and score
    with torch.no_grad():
        for name, mod in ref_model.named_modules():
            if name in deltas1:
                combined = 0.6 * deltas1[name] + 0.4 * deltas2[name]
                mod.weight.data.add_(torch.from_numpy(combined).to(mod.weight.dtype))
        ref_tot_nll = 0.0
        for seq in prompts:
            inp = torch.tensor([seq], dtype=torch.long)
            logits = ref_model(input_ids=inp).logits[0, :-1].float()
            ref_tot_nll += F.cross_entropy(logits, inp[0, 1:], reduction="sum").item()
    expected_coalition_nll = ref_tot_nll / tot_tok

    assert math.isclose(
        coalition_res.mean_nll, expected_coalition_nll, rel_tol=1e-5, abs_tol=1e-5
    )
