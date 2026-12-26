"""Reporting dataclasses and output writers (trial_report.json + summary.md)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class VerificationChecks:
    crypto_roundtrip_ok: bool
    commitment_verified_ok: bool
    quorum_enforced_ok: bool
    poison_rejected_ok: bool
    shapley_weights_ok: bool
    merge_deterministic_ok: bool
    eval_loss_reduced: bool

    @property
    def all_passed(self) -> bool:
        return (
            self.crypto_roundtrip_ok
            and self.commitment_verified_ok
            and self.quorum_enforced_ok
            and self.poison_rejected_ok
            and self.shapley_weights_ok
            and self.merge_deterministic_ok
            and self.eval_loss_reduced
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["all_passed"] = self.all_passed
        return d


@dataclass
class EpochReport:
    epoch: int
    base_dir_before: str
    base_dir_after: str
    eval_loss_before: float
    eval_tokens_count: int
    eval_loss_after_same_slice: Optional[float]
    n_miners_trained: int
    poison_map: dict[int, str]
    quorum_k: int
    quorum_closed_by: str  # "quorum" | "timeout"
    committed_uids: list[int]
    rejected_late_uids: list[int]
    crypto_roundtrip_ok: bool
    commitment_verified_ok: bool
    quorum_enforced_ok: bool
    miner_scores: list[dict]
    poison_uids_committed: list[int]
    poison_uids_rejected: list[int]
    poison_uids_zero_reward: list[int]
    poison_rejected_ok: bool
    shapley_weights_ok: bool
    merge_manifest: Optional[dict]
    merge_deterministic_ok: bool
    duration_sec: float

    def to_dict(self) -> dict:
        d = asdict(self)
        # Ensure JSON object keys for poison_map are strings for deterministic sorting
        d["poison_map"] = {str(k): v for k, v in self.poison_map.items()}
        return d


@dataclass
class TrialReport:
    mode: str
    config: dict
    started_at: str
    finished_at: str
    duration_sec: float
    initial_base_dir: str
    final_base_dir: str
    eval_loss_trajectory: list[float]
    initial_eval_loss: float
    final_eval_loss: float
    eval_loss_delta: float
    epochs: list[EpochReport] = field(default_factory=list)
    checks: VerificationChecks = field(
        default_factory=lambda: VerificationChecks(
            crypto_roundtrip_ok=False,
            commitment_verified_ok=False,
            quorum_enforced_ok=False,
            poison_rejected_ok=False,
            shapley_weights_ok=False,
            merge_deterministic_ok=False,
            eval_loss_reduced=False,
        )
    )

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "config": self.config,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_sec": round(self.duration_sec, 4),
            "initial_base_dir": self.initial_base_dir,
            "final_base_dir": self.final_base_dir,
            "eval_loss_trajectory": [round(x, 6) for x in self.eval_loss_trajectory],
            "initial_eval_loss": round(self.initial_eval_loss, 6),
            "final_eval_loss": round(self.final_eval_loss, 6),
            "eval_loss_delta": round(self.eval_loss_delta, 6),
            "epochs": [e.to_dict() for e in self.epochs],
            "checks": self.checks.to_dict(),
        }


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def render_summary_markdown(report: TrialReport) -> str:
    """Render a concise human-readable Markdown summary of a mock trial."""
    lines: list[str] = []
    overall = _status(report.checks.all_passed)
    lines.append(f"# Teutonic Mechanism 1 Mock Trial Summary ({overall})")
    lines.append("")
    lines.append(f"- **Mode**: `{report.mode}`")
    lines.append(f"- **Started (UTC)**: `{report.started_at}`")
    lines.append(f"- **Finished (UTC)**: `{report.finished_at}`")
    lines.append(f"- **Duration**: `{report.duration_sec:.2f}s`")
    lines.append(f"- **Epochs**: `{len(report.epochs)}`")
    lines.append(
        f"- **Eval loss**: `{report.initial_eval_loss:.6f}` -> `{report.final_eval_loss:.6f}` "
        f"(delta `{report.eval_loss_delta:+.6f}`)"
    )
    lines.append(
        "- **Eval loss trajectory**: "
        + " -> ".join(f"`{v:.6f}`" for v in report.eval_loss_trajectory)
    )
    lines.append("")

    lines.append("## Verification Checks")
    lines.append("")
    lines.append("| Check | Status |")
    lines.append("|---|---|")
    c = report.checks
    lines.append(f"| Encryption/decryption roundtrip | {_status(c.crypto_roundtrip_ok)} |")
    lines.append(f"| Commitment hash verification | {_status(c.commitment_verified_ok)} |")
    lines.append(f"| Quorum enforcement | {_status(c.quorum_enforced_ok)} |")
    lines.append(f"| Poison rejection | {_status(c.poison_rejected_ok)} |")
    lines.append(f"| Shapley reward weights | {_status(c.shapley_weights_ok)} |")
    lines.append(f"| Deterministic FP32 merge | {_status(c.merge_deterministic_ok)} |")
    lines.append(f"| Eval loss reduction across epochs | {_status(c.eval_loss_reduced)} |")
    lines.append(f"| **Overall** | **{_status(c.all_passed)}** |")
    lines.append("")

    lines.append("## Epoch Summary")
    lines.append("")
    lines.append(
        "| Epoch | Eval Loss (Before) | Eval Loss (Same Slice After) | Committed | "
        "Closed By | Poison Rejected | Merge Det. | Base SHA After |"
    )
    lines.append("|---:|---:|---:|---:|---|---|---|---|")
    for ep in report.epochs:
        after_same = (
            f"{ep.eval_loss_after_same_slice:.6f}"
            if ep.eval_loss_after_same_slice is not None
            else "n/a"
        )
        sha_after = "n/a"
        if ep.merge_manifest and ep.merge_manifest.get("base_sha256_after"):
            sha_after = f"`{str(ep.merge_manifest['base_sha256_after'])[:12]}`"
        poison_str = f"{len(ep.poison_uids_rejected)}/{len(ep.poison_uids_committed)}"
        lines.append(
            f"| {ep.epoch} | {ep.eval_loss_before:.6f} | {after_same} | "
            f"{len(ep.committed_uids)}/{ep.n_miners_trained} | {ep.quorum_closed_by} | "
            f"{poison_str} | {_status(ep.merge_deterministic_ok)} | {sha_after} |"
        )
    lines.append("")

    for ep in report.epochs:
        lines.append(f"### Epoch {ep.epoch} Miner Scores")
        lines.append("")
        lines.append("| UID | Role | Ind. Loss | Passed Screen | Reject Reason | Shapley | Reward Weight |")
        lines.append("|---:|---|---:|---|---|---:|---:|")
        for ms in ep.miner_scores:
            uid = ms["uid"]
            role = ep.poison_map.get(uid, "honest")
            ind_loss = ms.get("individual_loss")
            ind_str = f"{ind_loss:.6f}" if isinstance(ind_loss, (int, float)) else str(ind_loss)
            shap = ms.get("shapley")
            shap_str = f"{shap:.6f}" if isinstance(shap, (int, float)) else "n/a"
            rw = ms.get("reward_weight", 0.0)
            reason = ms.get("reject_reason") or ""
            lines.append(
                f"| {uid} | {role} | {ind_str} | {ms.get('passed_screen')} | "
                f"{reason} | {shap_str} | {rw:.6f} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_trial_report(report: TrialReport, out_dir: str | Path) -> tuple[Path, Path]:
    """Write trial_report.json and summary.md to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "trial_report.json"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    md_path = out / "summary.md"
    md_path.write_text(render_summary_markdown(report), encoding="utf-8")

    return json_path, md_path
