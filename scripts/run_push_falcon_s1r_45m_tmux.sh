#!/usr/bin/env bash
set -euo pipefail

REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"
RUN_ROOT="/root/autodl-tmp/robotics/runs/push_falcon_s1r_20260813_094217"
PYTHON_BIN="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
LOG_PATH="$RUN_ROOT/PUSH_FALCON_S1R_45M.log"

test -f "$RUN_ROOT/s1r_smoke_status.json"
grep -q '"S1R_SMOKE": "PASS"' "$RUN_ROOT/s1r_smoke_status.json"
test -x "$PYTHON_BIN"

cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO/scripts:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
exec "$PYTHON_BIN" scripts/push_falcon_s1r_worker.py \
  --mode pilot \
  --run-root "$RUN_ROOT" \
  --num-envs 2048 \
  --seed 20260813 \
  --wall-seconds 2700 \
  --checkpoint-interval 25 \
  --actor-lr 1.0e-5 \
  --critic-lr 3.0e-4 \
  --rollout-steps 24 \
  --epochs 3 \
  --minibatches 8 \
  >> "$LOG_PATH" 2>&1
