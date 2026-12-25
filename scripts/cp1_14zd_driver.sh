#!/usr/bin/env bash
set -Eeuo pipefail
root=$(realpath -m "$1");video=$(realpath -m "$2");repo=/root/autodl-tmp/robotics/falcon-g1-access-push;mkdir -p "$root" "$video";exec /root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python "$repo/scripts/cp1_14zd_campaign.py" --run-root "$root" --video-root "$video"
