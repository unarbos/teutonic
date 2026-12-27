"""Auto-generated teutonic.ai/llms.txt renderer, version parser, and R2 uploader.

Strict safety invariant:
- SiteLlmsPublisher may ONLY upload the single key `llms.txt` to the teutonic-site bucket.
- It must never touch `index.html`, `/dashboard-v4/*`, `/async/*`, or `mech1-dashboard.json`.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import re
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, Union

from teutonic_m1.model.config import get_config
from teutonic_m1.stream.config import (
    GENESIS_CHECKPOINT_SHA256,
    STREAM_COMMIT_PREFIX,
    TEU_MAGIC,
    TEU_VERSION,
    StreamConfig,
)
from teutonic_m1.stream.state_db import StreamStateDB
from teutonic_m1.stream.weights import (
    PAY_BURN_HALF_LIFE_META,
    PAY_BURN_INCREASE_MULT_META,
    pay_half_life_from_burn,
)
from teutonic_m1.stream.wire import build_canonical_schema

SITE_LLMS_KEY = "llms.txt"
DEFAULT_LLMS_URL = "https://teutonic.ai/llms.txt"
DEFAULT_REPO_URL = "https://github.com/unarbos/teutonic"
DEFAULT_SPEC_URL = "https://teutonic.ai/async/SPEC.md"
DEFAULT_DATA_MANIFEST_URL = (
    "https://pub-41c7413282854bc5816ba78e1e21eec8.r2.dev/teutonic-text/manifest.json"
)
DEFAULT_TOKENIZER_ID = "dendriteholdings/teutonic-II-110B-genesis"
DEFAULT_TOKENIZER_REV = "8f971f030f5d801f812540007b396058f69cc08a"

LLMS_VERSION_BEGIN = "<!-- BEGIN LLMS VERSION -->"
LLMS_VERSION_END = "<!-- END LLMS VERSION -->"
LIVE_SETTINGS_BEGIN = "<!-- BEGIN GENERATED LIVE SETTINGS -->"
LIVE_SETTINGS_END = "<!-- END GENERATED LIVE SETTINGS -->"

_VERSION_LINE_RE = re.compile(
    r"llms_version`?:\s*`?sha256:([0-9a-fA-F]{16,64})`?(?:\s*\|\s*`?updated_at_utc`?:\s*`?([0-9T:\-Z]+)`?)?"
)


def _utc_now_iso() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def default_llms_template_path() -> Path:
    """Locate docs/async_stream_llms.txt relative to this package."""
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "docs" / "async_stream_llms.txt"


def get_repo_code_commit(repo_dir: Optional[Union[str, Path]] = None) -> str:
    """Return the current git HEAD SHA for the running checkout, or 'unknown'."""
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def parse_llms_version(text: str) -> Optional[dict[str, Optional[str]]]:
    """Extract {sha256, updated_at_utc} from an llms.txt document, or None if absent."""
    m = _VERSION_LINE_RE.search(text)
    if not m:
        return None
    return {
        "sha256": m.group(1).lower(),
        "updated_at_utc": m.group(2) if m.lastindex and m.lastindex >= 2 else None,
    }


def fetch_llms_txt(url: str = DEFAULT_LLMS_URL, *, timeout: float = 15.0) -> str:
    """HTTP GET llms.txt with no-cache headers."""
    req = urllib.request.Request(
        url,
        headers={
            "Cache-Control": "no-cache",
            "User-Agent": "teutonic-stream-miner/1",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


# Documented channel-1 CommitBurnConfig used only when neither the live chain read nor the
# validator's last-known stored config is available (Finney block 9811039 values, matching SN120).
FALLBACK_BURN_DOC = {
    "min_burn_rao": 10_000_000,
    "max_burn_rao": 10_000_000_000,
    "half_life": 300,
    "increase_mult": 21213755684765984358 / float(1 << 64),
    "increase_mult_bits": 21213755684765984358,
}
_BURN_TOKEN_RE = re.compile(r"\{\{BURN_[A-Z_]+\}\}")


def _fmt_tao_rao(rao: int) -> str:
    tao = rao / 1e9
    txt = f"{tao:.9f}".rstrip("0")
    if txt.endswith("."):
        txt += "0"
    if len(txt.split(".")[1]) < 2:
        txt += "0" * (2 - len(txt.split(".")[1]))
    return f"{txt} TAO ({rao:,} rao)"


def burn_doc_values(
    burn_config: Optional[Any] = None,
    db: Optional[Any] = None,
    *,
    lookback_half_lives: float = 16.0,
) -> dict[str, str]:
    """Values for the ``{{BURN_*}}`` placeholders in docs/async_stream_llms.txt.

    Source order: live CommitBurnConfig -> last-known half_life/increase_mult stored by the
    validator -> FALLBACK_BURN_DOC. Keeps the static prose in sync with the chain.
    """
    vals = dict(FALLBACK_BURN_DOC)
    got_live = False
    if burn_config is not None:
        try:
            hl = int(burn_config.half_life)
            mult = float(burn_config.increase_mult)
            if hl > 0 and mult > 1.0:
                vals["half_life"] = hl
                vals["increase_mult"] = mult
                bits = int(getattr(burn_config, "increase_mult_bits", 0) or 0)
                vals["increase_mult_bits"] = bits or int(round(mult * float(1 << 64)))
                if getattr(burn_config, "min_burn_rao", None) is not None:
                    vals["min_burn_rao"] = int(burn_config.min_burn_rao)
                if getattr(burn_config, "max_burn_rao", None):
                    vals["max_burn_rao"] = int(burn_config.max_burn_rao)
                got_live = True
        except Exception:  # noqa: BLE001
            got_live = False
    if not got_live and db is not None:
        try:
            hl_raw = db.get_meta(PAY_BURN_HALF_LIFE_META)
            mult_raw = db.get_meta(PAY_BURN_INCREASE_MULT_META)
            if hl_raw is not None and mult_raw is not None:
                hl = int(float(hl_raw))
                mult = float(mult_raw)
                if hl > 0 and mult > 1.0:
                    vals["half_life"] = hl
                    vals["increase_mult"] = mult
                    vals["increase_mult_bits"] = int(round(mult * float(1 << 64)))
        except Exception:  # noqa: BLE001
            pass
    h_u = int(pay_half_life_from_burn(vals["half_life"], vals["increase_mult"]))
    minutes = vals["half_life"] * 12.0 / 60.0
    if minutes >= 60 and abs(minutes / 60.0 - round(minutes / 60.0)) < 1e-9:
        hrs = int(round(minutes / 60.0))
        span = f"{hrs} hour" + ("s" if hrs != 1 else "")
    else:
        span = f"about {minutes:g} min"
    mult = float(vals["increase_mult"])
    return {
        "{{BURN_H_U}}": str(h_u),
        "{{BURN_TARGET_RATE}}": str(h_u),
        "{{BURN_LOOKBACK}}": f"{int(round(lookback_half_lives * h_u))}",
        "{{BURN_MIN}}": _fmt_tao_rao(int(vals["min_burn_rao"])),
        "{{BURN_MAX}}": _fmt_tao_rao(int(vals["max_burn_rao"])),
        "{{BURN_HALF_LIFE}}": f"{int(vals['half_life'])} blocks ({span})",
        "{{BURN_MULT}}": f"{mult:.4g} (U64F64 `bits = {int(vals['increase_mult_bits'])}`)",
        "{{BURN_MULT_X}}": f"{mult:.4g}",
    }


def fill_burn_doc_placeholders(text: str, values: dict[str, str]) -> str:
    for token, value in values.items():
        text = text.replace(token, value)
    return _BURN_TOKEN_RE.sub("", text)


def norm_cap_doc_values(cfg: Any, db: Optional[Any] = None) -> dict[str, str]:
    """Values for the ``{{NORM_*}}`` placeholders in docs/async_stream_llms.txt.

    Uses the validator config constants, overridden by the active run's config recorded in
    ``runs_history_json`` when present, so the docs follow the live cap.
    """
    frag = float(cfg.fragment_norm_cap_ratio)
    tensor = float(cfg.norm_cap_ratio)
    if db is not None:
        try:
            import json as _json

            runs = _json.loads(db.get_meta("runs_history_json") or "[]")
            active = db.get_meta("active_run_id") or cfg.active_run_id
            for r in runs:
                if (r.get("id") or r.get("run_id")) == active:
                    rc = r.get("config") or {}
                    if rc.get("fragment_norm_cap_ratio") is not None:
                        frag = float(rc["fragment_norm_cap_ratio"])
                    if rc.get("norm_cap_ratio") is not None:
                        tensor = float(rc["norm_cap_ratio"])
                    break
        except Exception:  # noqa: BLE001
            pass
    return {
        "{{NORM_FRAGMENT_RATIO}}": f"{frag:g}",
        "{{NORM_TENSOR_RATIO}}": f"{tensor:g}",
        "{{NORM_FLOOR}}": f"{float(cfg.norm_cap_floor):g}",
    }


def build_live_settings_markdown(
    cfg: StreamConfig,
    *,
    db: Optional[StreamStateDB] = None,
    burn_config: Optional[Any] = None,
    current_block: Optional[int] = None,
    code_commit: Optional[str] = None,
    repo_url: str = DEFAULT_REPO_URL,
    spec_url: str = DEFAULT_SPEC_URL,
    reset_deployed: bool = True,
) -> str:
    """Render the deterministic 'Live settings' markdown section from actual validator config."""
    model_cfg = get_config(cfg.model_scale)
    pay_h_b = float(cfg.pay_half_life_blocks)
    schema = build_canonical_schema(model_cfg, chunk_size=cfg.chunk_size, k=cfg.k)
    r2_base = cfg.r2_public_url.rstrip("/")

    commit = code_commit if code_commit is not None else get_repo_code_commit()
    short_commit = commit[:12] if commit != "unknown" else "unknown"
    commit_url = f"{repo_url.rstrip('/')}/tree/{commit}" if commit != "unknown" else repo_url
    changelog_url = (
        f"{repo_url.rstrip('/')}/blob/{commit}/docs/CHANGELOG.md"
        if commit != "unknown"
        else f"{repo_url.rstrip('/')}/blob/main/docs/CHANGELOG.md"
    )

    head_seq: Optional[int] = None
    last_reset_seq: Optional[int] = None
    last_reset_block: Optional[int] = None
    gen_prefix = cfg.genesis_checkpoint_prefix.rstrip("/")
    base_ckpt: dict[str, Any] = {
        "prefix": gen_prefix,
        "checkpoint_sha256": GENESIS_CHECKPOINT_SHA256,
        "manifest_url": f"{r2_base}/{gen_prefix}/checkpoint_manifest.json",
        "base_url": f"{r2_base}/{gen_prefix}",
    }
    if db is not None:
        head_seq = db.get_head_seq()
        last_reset_seq = db.get_last_reset_seq()
        last_reset_block = db.get_last_reset_block()
        db_base = db.get_base_checkpoint(r2_public_url=cfg.r2_public_url)
        if db_base is not None:
            base_ckpt = db_base

    burn_line = (
        "Live channel-1 commit-burn price decays linearly toward `min_burn` over time; "
        "query `Commitments.CommitBurnConfig(netuid=3, channel=1)` on Finney and compute "
        "`live_burn = max(min_burn, current_burn - decay_rate * (current_block - last_update_block))`."
    )
    if burn_config is not None:
        try:
            min_tao = float(getattr(burn_config, "min_burn_tao", 0.0))
            max_tao = float(getattr(burn_config, "max_burn_tao", 0.0))
            cur_tao = float(
                getattr(burn_config, "burn_tao", getattr(burn_config, "current_burn_tao", 0.0))
            )
            live_str = ""
            if current_block is not None and hasattr(burn_config, "live_burn_tao"):
                live_tao = float(burn_config.live_burn_tao(int(current_block)))
                live_str = f"live_burn={live_tao:.6f} TAO at block {int(current_block)}, "
            burn_line = (
                f"{live_str}min_burn={min_tao:.6f} TAO, max_burn={max_tao:.6f} TAO, "
                f"stored_current_burn={cur_tao:.6f} TAO "
                "(read live decayed price via `Commitments.CommitBurnConfig(3, 1)` on Finney)."
            )
        except Exception:  # noqa: BLE001
            pass

    reset_status_note = (
        "active"
        if reset_deployed
        else "coming in next validator deploy (implement log_head.json reset handling now)"
    )
    magic_str = TEU_MAGIC.decode("ascii")
    head_seq_str = f"`head_seq={head_seq}`, " if head_seq is not None else ""

    lines = [
        "## Live settings (auto-generated from validator config)",
        "",
        f"- **Code commit:** `{short_commit}` ({commit_url})",
        f"- **Changelog:** {changelog_url}",
        f"- **Design spec:** {spec_url}",
        f"- **Network:** Finney `netuid={int(cfg.netuid)}`, `mecid={int(cfg.mecid)}`, `channel={int(cfg.channel)}`, commitment prefix `{STREAM_COMMIT_PREFIX}`, `finality_lag_blocks={int(cfg.finality_lag_blocks)}`",
        f"- **Base checkpoint:** `{base_ckpt['prefix']}` (`sha256={base_ckpt['checkpoint_sha256']}`), manifest: {base_ckpt.get('manifest_url', '')}",
        f"- **Head & reset state ({reset_status_note}):** {head_seq_str}`last_reset_seq={last_reset_seq}`, `last_reset_block={last_reset_block}` (always read live values from `stream/log_head.json`).",
        f"- **Wire format:** TEU2 (default, zstd-compressed byte-budget sparse/dense diff; see section 6.1) and legacy `{magic_str}` (v{TEU_VERSION}), both accepted. TEU2 limits: `max_update_bytes={int(cfg.max_update_bytes):,}` compressed bytes, `max_total_entries={int(cfg.max_total_entries):,}`. TEU1: `chunk_size={int(cfg.chunk_size)}`, `k={int(cfg.k)}`, `update_bytes={int(schema.expected_file_size):,}` bytes. `{len(schema.tensors)}` tensors, `{int(schema.total_params):,}` params.",
        f"- **Per-tensor norm cap:** `norm_cap_ratio={cfg.norm_cap_ratio:g}`, `norm_cap_floor={cfg.norm_cap_floor:g}`.",
        f"- **Per-hotkey spacing:** `min_hotkey_spacing_blocks={int(cfg.min_hotkey_spacing_blocks)}` blocks (skipped commits logged to `stream/skips.jsonl`).",
        (
            f"- **Active run & policy (Run 5 — Full-Model 10% Sparse):** `current_run={db.get_meta('active_run_id') or cfg.active_run_id if db is not None else cfg.active_run_id}`, `update_policy=sparse_10pct_v1`, `sparse_enforce_block={db.get_meta('sparse_enforce_block') or cfg.sparse_enforce_block if db is not None else cfg.sparse_enforce_block}`, `index_mode=3 (TEU2_INDEX_CHUNK_BITMAP)`, `dtype=4 (TEU2_DTYPE_INT4_BLOCK)`, `chunk_size={int(cfg.sparse_chunk_size)}`, `max_k_per_chunk={int(cfg.sparse_max_k_per_chunk)}` (~10% per chunk; tail chunks `min({int(cfg.sparse_max_k_per_chunk)}, max(1, ceil(0.10 * chunk_len)))`), `min_tensor_coverage={cfg.sparse_min_tensor_coverage:.0%}` (`>= {int(-(-len(schema.tensors) * cfg.sparse_min_tensor_coverage // 1))}/{len(schema.tensors)}` canonical tensors must have non-zero updates), `norm_cap_ratio={cfg.norm_cap_ratio:g}` (per-tensor cap: `||Delta_t||_2 <= {cfg.norm_cap_ratio:g} * max(||W_t||_2, {cfg.norm_cap_floor:g})`), `max_update_bytes={int(cfg.max_update_bytes):,}` (4800 MiB, fits single R2 PUT). Legacy TEU1, fragment-only dense TEU2, and updates violating chunk popcount or <95% tensor coverage are deterministically rejected in `stream/skips.jsonl`. Miner pay/score accumulators (`S_m` and tempo weights) CARRY OVER across resets."
            if (
                (db is not None and bool((db.get_meta("sparse_enforce_block") or "").strip()))
                or cfg.sparse_enforce_block is not None
            )
            else f"- **Active run & fragments:** `current_run={db.get_meta('active_run_id') or cfg.active_run_id if db is not None else cfg.active_run_id}`, `fragments_version={cfg.fragments_version}`, `fragment_enforce_block={db.get_meta('fragment_enforce_block') or cfg.fragment_enforce_block if db is not None else cfg.fragment_enforce_block}`, `fragment_norm_cap_ratio={cfg.fragment_norm_cap_ratio:g}` (per-fragment norm cap: `||Delta_frag|| <= {cfg.fragment_norm_cap_ratio:g} * max(||W_frag||, {cfg.norm_cap_floor:g})`), `int4-block` (dtype=4, default `scale_block=64`). After `fragment_enforce_block`, ONLY dense single-fragment TEU2 updates are accepted (TEU1 and sparse TEU2 are rejected in `stream/skips.jsonl`). Miner pay/score accumulators (`S_m` and tempo weights) CARRY OVER across resets."
        ),
        f"- **Commit burn:** {burn_line}",
        f"- **Eval:** `eval_seqs={int(cfg.eval_seqs)}`, `eval_seq_len={int(cfg.eval_seq_len)}`, `seed_delay_blocks={int(cfg.seed_delay_blocks)}`, `num_scorers={int(cfg.num_scorers)}`, corpus: {DEFAULT_DATA_MANIFEST_URL}, tokenizer: `{DEFAULT_TOKENIZER_ID}` @ `{DEFAULT_TOKENIZER_REV}`.",
        f"- **Pay & weights (king-based scoring):** Every head `i` is scored against a fixed comparison model `K_i` (the current king, starting at genesis or the last reset checkpoint): `delta_i = loss(K_i) - loss(head_i)` on the same seeded batch. On batch 0, if `delta_i > 0`, head `i` is crowned as king for `i+1`; otherwise `K` stays put. Later batches refine against the same `K_i`. Update credit is `credit_i = max(0, mean_delta_i - 2 * SE_i)`. Decaying sum `S_m = sum credit_i * 2^(-(b_now - b_i) / H_blocks)` by **block height**, with `pay_half_life_blocks={pay_h_b:g}` ({pay_h_b * 12.0 / 3600.0:g} hours at 12 s/block): `b_i` is update `i`'s commitment block and `b_now` is the current chain block, so credit halves every {pay_h_b:g} blocks regardless of how many updates others submit. `lookback_half_lives={cfg.lookback_half_lives:g}` ({cfg.lookback_half_lives * pay_h_b:g} blocks), `weights_interval_seconds={int(cfg.weights_interval_seconds)}` (burn UID `{int(cfg.burn_uid)}` if all zero).",
        "- **Machine-readable public endpoints:**",
        f"  - Head & reset pointer: {r2_base}/stream/log_head.json",
        f"  - Append-only log: {r2_base}/stream/log.jsonl",
        f"  - Scores log: {r2_base}/stream/scores.jsonl",
        f"  - Skips log: {r2_base}/stream/skips.jsonl",
        f"  - Live tempo weights accumulator: {r2_base}/stream/weights_window.json",
        f"  - Latest checkpoint pointer: {r2_base}/stream/checkpoints/latest.json",
        f"  - Active runs index: {r2_base}/stream/runs/index.json",
        f"  - Fragment partition ({cfg.fragments_version}): {r2_base}/stream/fragments.json",
        f"  - Per-fragment stats: {r2_base}/stream/fragments_stats.json",
        f"  - Presigned upload manifest: {r2_base}/stream/presigned/manifest.json",
        "  - Live dashboard JSON: https://teutonic.ai/mech1-dashboard.json",
    ]
    return "\n".join(lines)


def _replace_between_markers(text: str, begin: str, end: str, body: str) -> str:
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    replacement = f"{begin}\n{body}\n{end}"
    if pattern.search(text):
        return pattern.sub(lambda _m: replacement, text, count=1)
    return text + "\n\n" + replacement + "\n"


def render_llms_txt(
    cfg: StreamConfig,
    *,
    template_path: Optional[Union[str, Path]] = None,
    template_text: Optional[str] = None,
    db: Optional[StreamStateDB] = None,
    burn_config: Optional[Any] = None,
    current_block: Optional[int] = None,
    code_commit: Optional[str] = None,
    updated_at_utc: Optional[str] = None,
    repo_url: str = DEFAULT_REPO_URL,
    spec_url: str = DEFAULT_SPEC_URL,
    reset_deployed: bool = True,
) -> tuple[str, str]:
    """Render llms.txt from template + live settings and embed a deterministic content hash.

    Returns:
        (rendered_text, content_sha256_hex)
    """
    if template_text is None:
        p = Path(template_path) if template_path is not None else default_llms_template_path()
        template_text = p.read_text(encoding="utf-8")

    if "{{NORM_" in template_text:
        for _tok, _val in norm_cap_doc_values(cfg, db).items():
            template_text = template_text.replace(_tok, _val)
        template_text = re.sub(r"\{\{NORM_[A-Z_]+\}\}", "", template_text)

    if "{{BURN_" in template_text:
        template_text = fill_burn_doc_placeholders(
            template_text,
            burn_doc_values(
                burn_config, db, lookback_half_lives=float(cfg.lookback_half_lives)
            ),
        )

    live_md = build_live_settings_markdown(
        cfg,
        db=db,
        burn_config=burn_config,
        current_block=current_block,
        code_commit=code_commit,
        repo_url=repo_url,
        spec_url=spec_url,
        reset_deployed=reset_deployed,
    )
    rendered = _replace_between_markers(
        template_text, LIVE_SETTINGS_BEGIN, LIVE_SETTINGS_END, live_md
    )

    # Compute deterministic content hash with the version banner normalized to a placeholder
    placeholder = "> `llms_version`: `sha256:0000000000000000000000000000000000000000000000000000000000000000`"
    canonical_for_hash = _replace_between_markers(
        rendered, LLMS_VERSION_BEGIN, LLMS_VERSION_END, placeholder
    )
    content_sha256 = hashlib.sha256(canonical_for_hash.encode("utf-8")).hexdigest()

    ts = updated_at_utc or _utc_now_iso()
    bc = (db.get_meta("breaking_change_at") if db is not None else None) or cfg.breaking_change_at or ts
    run_id = (db.get_meta("active_run_id") if db is not None else None) or cfg.active_run_id
    version_line = (
        f"> `llms_version`: `sha256:{content_sha256}` | "
        f"`breaking_change_at`: `{bc}` | "
        f"`current_run`: `{run_id}` | "
        f"`updated_at_utc`: `{ts}`"
    )
    final_text = _replace_between_markers(
        rendered, LLMS_VERSION_BEGIN, LLMS_VERSION_END, version_line
    )
    return final_text, content_sha256


def _read_env_file(env_file: Optional[Union[str, Path]]) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_file:
        return vals
    p = Path(env_file)
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            vals[k] = v.strip().strip('"').strip("'")
    return vals


class SiteLlmsPublisher:
    """Uploads ONLY `llms.txt` to the teutonic-site R2 bucket. Refuses all other keys."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        region_name: str = "auto",
        s3_client: Any = None,
        key: str = SITE_LLMS_KEY,
        local_copy: Optional[Union[str, Path]] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        if key.lstrip("/") != SITE_LLMS_KEY:
            raise ValueError(
                f"SiteLlmsPublisher may ONLY write {SITE_LLMS_KEY!r}, got {key!r}"
            )
        self.bucket = bucket
        self.key = SITE_LLMS_KEY
        self.local_copy = Path(local_copy) if local_copy else None
        self._log = log
        self._lock = threading.Lock()
        self.uploads_ok = 0
        self.uploads_failed = 0
        if s3_client is not None:
            self._s3 = s3_client
        else:
            import boto3
            from botocore.config import Config

            self._s3 = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                region_name=region_name,
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 2, "mode": "standard"},
                    connect_timeout=10,
                    read_timeout=20,
                ),
            )

    @classmethod
    def from_env(
        cls, env_file: Optional[Union[str, Path]] = None, **kw: Any
    ) -> Optional["SiteLlmsPublisher"]:
        vals = _read_env_file(env_file)

        def pick(*names: str, default: str = "") -> str:
            for n in names:
                if vals.get(n):
                    return vals[n]
            for n in names:
                if os.environ.get(n):
                    return os.environ[n]
            return default

        bucket = pick(
            "TEUTONIC_SITE_R2_BUCKET", "R2_BUCKET", "R2_BUCKET_NAME", "BUCKET", "BUCKET_NAME",
            default="teutonic-site",
        )
        endpoint = pick(
            "TEUTONIC_SITE_R2_ENDPOINT", "R2_ENDPOINT_URL", "AWS_ENDPOINT_URL", "ENDPOINT_URL", "R2_ENDPOINT"
        )
        acct = pick("TEUTONIC_SITE_R2_ACCOUNT_ID", "R2_ACCOUNT_ID", "ACCOUNT_ID", "CF_ACCOUNT_ID")
        if not endpoint and acct:
            endpoint = f"https://{acct}.r2.cloudflarestorage.com"
        ak = pick("TEUTONIC_SITE_R2_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID", "ACCESS_KEY_ID")
        sk = pick("TEUTONIC_SITE_R2_SECRET_ACCESS_KEY", "R2_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY", "SECRET_ACCESS_KEY")
        if not (bucket and endpoint and ak and sk) and "s3_client" not in kw:
            kw.get("log", print)(
                "[llms] WARNING: site R2 config incomplete; llms.txt publishing disabled"
            )
            return None
        try:
            return cls(
                bucket=bucket,
                endpoint_url=endpoint,
                access_key_id=ak,
                secret_access_key=sk,
                region_name=pick("TEUTONIC_SITE_R2_REGION", "R2_REGION", default="auto"),
                **kw,
            )
        except Exception as exc:  # noqa: BLE001
            kw.get("log", print)(f"[llms] WARNING: cannot init llms publisher: {type(exc).__name__}: {exc}")
            return None

    def publish_text(self, text: str) -> bool:
        body = text.encode("utf-8")
        with self._lock:
            if self.local_copy is not None:
                try:
                    self.local_copy.parent.mkdir(parents=True, exist_ok=True)
                    self.local_copy.write_bytes(body)
                except Exception as exc:  # noqa: BLE001
                    self._log(f"[llms] WARNING: failed writing local copy {self.local_copy}: {exc}")
            try:
                self._s3.put_object(
                    Bucket=self.bucket,
                    Key=self.key,
                    Body=body,
                    ContentType="text/plain; charset=utf-8",
                    CacheControl="no-cache, must-revalidate",
                )
                self.uploads_ok += 1
                return True
            except Exception as exc:  # noqa: BLE001
                self.uploads_failed += 1
                self._log(f"[llms] WARNING: failed uploading {self.key} to {self.bucket}: {exc}")
                return False
