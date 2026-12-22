"""Unit tests for server.py launcher config/CLI and benchmark.py throughput sweep CLI."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_eval_server_client import FakeVLLMServer, _build_tiny_hf_qwen2

from teutonic_m1.eval_server import benchmark, server


def test_server_config_b300_defaults_and_flags():
    cfg = server.ServerConfig(model="/models/looped-35b", port=8123)
    env = server.build_vllm_env({"PATH": "/usr/bin"})
    assert env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"
    assert env["PATH"] == "/usr/bin"

    args = server.build_vllm_args(cfg)
    assert "--model" in args and "/models/looped-35b" in args
    assert "--port" in args and "8123" in args
    assert "--enable-lora" in args
    assert "--max-loras" in args
    assert "--max-lora-rank" in args
    assert "--max-cpu-loras" in args
    assert "--max-num-batched-tokens" in args
    assert "--gpu-memory-utilization" in args
    assert "--dtype" in args and "bfloat16" in args
    assert "--max-model-len" in args and "8192" in args
    assert cfg.max_model_len == 8192
    assert cfg.max_model_len >= 4096 + 1  # Fits 4096-token eval prompt + 1 completion token
    assert server.ServerConfig.dense_weight_swap(model="/models/m").max_model_len == 8192
    assert "--no-enable-prefix-caching" in args
    assert "--enable-prefix-caching" not in args
    assert "--enforce-eager" not in args  # CUDA graphs ON by default

    cfg_eager_pc = server.ServerConfig(
        model="/models/m", enforce_eager=True, enable_prefix_caching=True
    )
    args2 = server.build_vllm_args(cfg_eager_pc)
    assert "--enforce-eager" in args2
    assert "--enable-prefix-caching" in args2
    assert "--no-enable-prefix-caching" not in args2

    # Round-trip ServerConfig through build_vllm_args -> parse_args
    round_tripped, dry_run = server.parse_args(args)
    assert not dry_run
    assert round_tripped == cfg


def test_server_cli_dry_run(capsys):
    rc = server.main(
        [
            "--model",
            "/tmp/fake-model",
            "--port",
            "8001",
            "--max-loras",
            "32",
            "--max-lora-rank",
            "128",
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["env"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"
    cmd = data["command"]
    assert "vllm.entrypoints.openai.api_server" in cmd
    assert "--enable-lora" in cmd
    assert "32" in cmd
    assert "128" in cmd


def test_register_looped_model_plugin_handles_absent_and_present(monkeypatch):
    # Simulate Module A absent: None in sys.modules makes the import raise ImportError
    import teutonic_m1.model as _model_pkg

    monkeypatch.delattr(_model_pkg, "vllm_plugin", raising=False)
    monkeypatch.setitem(sys.modules, "teutonic_m1.model.vllm_plugin", None)
    assert server.register_looped_model_plugin() is False
    monkeypatch.delitem(sys.modules, "teutonic_m1.model.vllm_plugin", raising=False)

    # Inject a fake plugin module and verify register() is invoked
    called = []
    fake_mod = types.ModuleType("teutonic_m1.model.vllm_plugin")
    fake_mod.register = lambda: called.append(True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "teutonic_m1.model.vllm_plugin", fake_mod)
    assert server.register_looped_model_plugin() is True
    assert called == [True]


def test_benchmark_cli_http_sweep(tmp_path: Path):
    out_json = tmp_path / "bench_http.json"
    with FakeVLLMServer(base_model="teutonic-35b") as srv:
        rc = benchmark.main(
            [
                "--base-url",
                srv.url,
                "--concurrencies",
                "1,2",
                "--batch-sizes",
                "2,4",
                "--n-sequences",
                "6",
                "--seq-len",
                "10",
                "--repeats",
                "1",
                "--out",
                str(out_json),
            ]
        )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report["results"]) == 4  # 2 batch sizes x 2 concurrencies
    assert report["best"] is not None
    for row in report["results"]:
        assert row["n_sequences"] == 6
        assert row["n_scored_tokens"] == 6 * 9
        assert row["tokens_per_sec"] > 0
        assert row["sequences_per_sec"] > 0
        assert row["evals_per_sec"] > 0
        assert row["mean_nll"] > 0


def test_benchmark_cli_local_hf_sweep(tmp_path: Path):
    model_dir = tmp_path / "tiny_qwen2"
    _build_tiny_hf_qwen2(model_dir)
    out_json = tmp_path / "bench_hf.json"

    rc = benchmark.main(
        [
            "--model",
            str(model_dir),
            "--scorer",
            "local-hf",
            "--batch-sizes",
            "2,4",
            "--n-sequences",
            "4",
            "--seq-len",
            "8",
            "--vocab-size",
            "128",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report["results"]) == 2
    for row in report["results"]:
        assert row["n_scored_tokens"] == 4 * 7
        assert row["tokens_per_sec"] > 0
        assert row["sequences_per_sec"] > 0
        assert row["evals_per_sec"] > 0
