"""Offline integration tests for the static mechanism dashboard."""

import json
import os
import subprocess
import sys
from html.parser import HTMLParser

import pytest

from teutonic_m1.dashboard.builder import main


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(value for name, value in attrs if name in ("src", "href"))


def test_cpu_smoke(tmp_path):
    # Keep torch thread settings and offline mode local to the trial.
    trial = tmp_path / "trial"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from teutonic_m1.orchestrator import DefaultBackend, TrialConfig, run_trial
from teutonic_m1.data.teutonic_dataset import EpochSampler

class Offline(DefaultBackend):
    def create_sampler(self, seed, cache_dir):
        return EpochSampler(seed=seed, cache_dir=cache_dir, offline=True)

run_trial(TrialConfig(mode="cpu-smoke", epochs=3, miners=6, out_dir=sys.argv[1]), backend=Offline())
""",
            str(trial),
        ],
        env={**os.environ, "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"},
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "teutonic_m1.dashboard.builder",
            "--trial-dir",
            str(trial),
            "--out",
            str(tmp_path),
            "--mech-id",
            "17",
            "--poll-seconds",
            "8",
        ],
        check=True,
    )
    out = tmp_path / "17"
    report = json.loads((trial / "trial_report.json").read_text())
    data = json.loads((out / "dashboard.json").read_text(), parse_constant=pytest.fail)
    assert data["schema_version"] == 1 and data["mech_id"] == 17
    assert data["generated_at"] and data["network"]["epochs_completed"] == 3
    assert data["network"]["latest_loss"] == report["final_eval_loss"]
    assert data["network"]["total_delta"] == report["eval_loss_delta"]
    assert data["pending"]["epoch"] == 3 and data["pending"]["commitments"] == []
    assert len(data["history"]) == 18
    for ep, source in zip(data["epochs"], report["epochs"], strict=True):
        assert ep["next_eval_loss"] == pytest.approx(
            report["eval_loss_trajectory"][ep["epoch"] + 1]
        )
        assert ep["delta"] == pytest.approx(
            source["eval_loss_after_same_slice"] - source["eval_loss_before"]
        )
        rows = {row["uid"]: row for row in data["history"] if row["epoch"] == ep["epoch"]}
        merged = [r for r in rows.values() if r["merged"]]
        assert len(merged) == ep["n_merged"]
        assert sum(r["reward_pct"] for r in merged) == pytest.approx(100)
        for score in source["miner_scores"]:
            row = rows[score["uid"]]
            assert row["shapley"] == score["shapley"]
            assert row["reward_pct"] == pytest.approx(100 * score["reward_weight"])
            assert row["reject_reason"] == score["reject_reason"]
            if score["uid"] in source["poison_uids_committed"]:
                assert row["status"] == "poison"
            elif score["reward_weight"]:
                assert row["status"] == "merged"
                assert row["commitment"] == row["lora_sha256"] and len(row["commitment"]) == 64
                assert row["merge_weight"] == pytest.approx(score["reward_weight"])
    html = (out / "index.html").read_text()
    for token in (
        "MECHANISM 17",
        "EPOCH-BY-EPOCH LOSS CURVE",
        "PENDING COMMITMENTS",
        "COMMITMENT HISTORY",
        'fetch("./dashboard.json?t=" + Date.now()',
        "no-store",
        "8000",
    ):
        assert token in html
    assert "lorem" not in html.lower() and "todo" not in html.lower()
    parser = Assets()
    parser.feed(html)
    assert parser.urls
    for url in parser.urls:
        assert url.startswith(("https://", "data:")) or (out / url).is_file()


def test_manifests_ledger_and_bucket(tmp_path):
    def write(path, obj):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(obj))

    write(
        "trial_report.json",
        {
            "config": {"k": 4, "max_wait_blocks": 20},
            "epochs": [
                {
                    "epoch": 0,
                    "committed_uids": [0, 1, 2, 3],
                    "rejected_late_uids": [4],
                    "eval_loss_before": 2,
                    "poison_map": {"2": "noise"},
                    "miner_scores": [
                        {
                            "uid": 0,
                            "reward_weight": 1,
                            "passed_screen": True,
                            "individual_loss": 1.5,
                        },
                        {"uid": 1, "reward_weight": 0, "passed_screen": True, "shapley": -1},
                        {
                            "uid": 2,
                            "passed_screen": False,
                            "reject_reason": "norm_exceeded:49.98>20.00",
                        },
                    ],
                }
            ],
        },
    )
    write(
        "checkpoints/epoch_1/merge_manifest.json",
        {
            "epoch": 0,
            "entries": [{"adapter_dir": "uid_0", "weight": 1, "lora_sha256": "adapter"}],
            "base_sha256_after": "base",
        },
    )
    write(
        "published/epoch_0/published_manifest.json",
        {
            "close_block": 30,
            "close_reason": "quorum",
            "published": [{"uid": 1, "sha256": "published"}],
            "rejected": {"3": "invalid"},
        },
    )
    pending = {
        "epoch": 1,
        "uid": 8,
        "commitment": "live",
        "block": 40,
        "submitted_at": "2026-12-19T12:00:00Z",
        "status": "pending",
    }
    write("ledger.json", [{"uid": 0, "epoch": 0, "commitment": "chain", "block": 28}, pending])
    write("bucket/epoch_1/uid_8.enc", None)
    args = ["--trial-dir", str(tmp_path), "--out", str(tmp_path)]
    main(args + ["--ledger-snapshot", str(tmp_path / "ledger.json")])
    path = tmp_path / "1/dashboard.json"
    data = json.loads(path.read_text())
    assert [r["status"] for r in data["history"]] == [
        "merged",
        "zero_reward",
        "poison",
        "screened_out",
        "rejected_late",
    ]
    merged, zero, poison, screened, late = data["history"]
    assert (merged["commitment"], merged["block"], merged["lora_sha256"]) == (
        "chain",
        28,
        "adapter",
    )
    assert merged["delta_vs_base"] == -0.5 and zero["commitment"] == "published"
    assert poison["reject_reason"] == "norm_exceeded:49.98>20.00"
    assert screened["reject_reason"] == "invalid" and late["commitment"] is None
    assert data["epochs"][0]["close_block"] == 30
    assert data["pending"]["base_sha256"] == "base" and data["pending"]["n_pending"] == 1
    pending.pop("epoch")
    assert data["pending"]["commitments"] == [pending]
    main(args)
    bucket = json.loads(path.read_text())["pending"]
    assert bucket["bucket_only"] and bucket["commitments"][0]["commitment"] is None
    assert bucket["commitments"][0]["uid"] == 8 and bucket["close_block"] is None


@pytest.mark.parametrize(
    "blocks, expected_reason, expected_block",
    [([100, 103], "quorum", 103), ([101], "timeout", 110)],
)
def test_pending_cutoff(tmp_path, blocks, expected_reason, expected_block):
    (tmp_path / "trial_report.json").write_text('{"epochs":[]}')
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps(
            {
                "epoch": 0,
                "k": 2,
                "start_block": 100,
                "current_block": 112,
                "max_wait_blocks": 10,
                "commitments": [
                    {"epoch": 0, "uid": i, "block": block, "commitment": str(i)}
                    for i, block in enumerate(blocks)
                ],
            }
        )
    )
    main(["--trial-dir", str(tmp_path), "--out", str(tmp_path), "--ledger-snapshot", str(ledger)])
    pending = json.loads((tmp_path / "1/dashboard.json").read_text())["pending"]
    assert pending["closed_by"] == expected_reason
    assert pending["close_block"] == expected_block
    assert pending["n_pending"] == len(blocks)
    assert pending["commitments"][0]["submitted_at"] is None
