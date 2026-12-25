#!/usr/bin/env bash
set -Eeuo pipefail
root=$(realpath -m "$1")
video_root=$(realpath -m "$2")
repo=/root/autodl-tmp/robotics/falcon-g1-access-push
python_bin=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
mkdir -p "$root" "$video_root"
exec "$python_bin" "$repo/scripts/cp1_14zc_campaign.py" --run-root "$root" --video-root "$video_root"
