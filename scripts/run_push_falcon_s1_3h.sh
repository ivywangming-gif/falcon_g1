#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
run_root="${1:?run root required}"
num_envs="${NUM_ENVS:-2048}"
mkdir -p "$run_root"
echo "$$" > "$run_root/launcher.pid"
export PYTHONPATH="$repo/src:$repo/scripts:/root/autodl-tmp/robotics/falcon_sandbox/FALCON${PYTHONPATH:+:$PYTHONPATH}"

timeout --signal=INT --kill-after=120s 9900s \
  "$python_bin" "$repo/scripts/push_falcon_s1_worker.py" \
  --mode train --num-envs "$num_envs" --run-root "$run_root" \
  --actor-lr 1.0e-5 --critic-lr 3.0e-4 --checkpoint-interval 250 \
  --eval-interval 250
status=$?
if [[ "$status" -eq 124 || "$status" -eq 130 || "$status" -eq 143 ]]; then
  # timeout is an expected campaign boundary; preserve the worker's latest
  # checkpoint and let the report layer classify the run as TIMEOUT_COMPLETE.
  if [[ -f "$run_root/training_status.json" ]]; then
    sed -i 's/"status": "RUNNING"/"status": "TIMEOUT_COMPLETE"/' "$run_root/training_status.json" || true
  fi
  exit 0
fi
exit "$status"
