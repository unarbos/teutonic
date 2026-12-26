#!/usr/bin/env bash
# Perform a deterministic head reset on the SN3 Teutonic async stream.
#
# Usage:
#   ./scripts/reset_stream.sh [--checkpoint-prefix PREFIX] [--checkpoint-dir DIR] \
#       [--reset-block BLOCK | --block-margin N] [--reason TEXT] [--work-dir DIR]
#
# IMPORTANT: Stop the running stream-validator process BEFORE running this script,
# then restart stream-validator immediately after it completes.
set -euo pipefail

VENV="${TEUTONIC_VENV:-/opt/teutonic-venv}"
R2_ENV="${R2_ENV:-/root/.secrets/r2-teutonic-mech1.env}"
SUB_R2_ENV="${SUB_R2_ENV:-/root/.secrets/r2-teutonic-mech1-submissions.env}"
SITE_R2_ENV="${SITE_R2_ENV:-/root/.secrets/r2-teutonic-site.env}"
WORK_DIR="${WORK_DIR:-/root/stream_work}"
SCALE="${SCALE:-35b}"
CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX:-checkpoints/mech1/epoch_0000}"
CHECKPOINT_DIR=""
RESET_BLOCK=""
BLOCK_MARGIN="5"
REASON="operator reset"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --scale) SCALE="$2"; shift 2 ;;
    --checkpoint-prefix) CHECKPOINT_PREFIX="$2"; shift 2 ;;
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --reset-block) RESET_BLOCK="$2"; shift 2 ;;
    --block-margin) BLOCK_MARGIN="$2"; shift 2 ;;
    --reason) REASON="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n "2,10p" "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

CMD=(
  "${VENV}/bin/teutonic-validator"
  --r2-env "${R2_ENV}"
  --submissions-r2-env "${SUB_R2_ENV}"
  --site-r2-env "${SITE_R2_ENV}"
  stream-reset
  --work-dir "${WORK_DIR}"
  --scale "${SCALE}"
  --checkpoint-prefix "${CHECKPOINT_PREFIX}"
  --block-margin "${BLOCK_MARGIN}"
  --reason "${REASON}"
)
if [[ -n "${CHECKPOINT_DIR}" ]]; then
  CMD+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [[ -n "${RESET_BLOCK}" ]]; then
  CMD+=(--reset-block "${RESET_BLOCK}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf "DRY RUN: "; printf "%q " "${CMD[@]}"; echo
  exit 0
fi

exec "${CMD[@]}"
