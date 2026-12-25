#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(realpath -m "$1")
VIDEO_ROOT=$(realpath -m "$2")
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
mkdir -p "$ROOT" "$VIDEO_ROOT"
exec "$PY" "$REPO/scripts/cp1_14z_campaign.py" --run-root "$ROOT" --video-root "$VIDEO_ROOT"
