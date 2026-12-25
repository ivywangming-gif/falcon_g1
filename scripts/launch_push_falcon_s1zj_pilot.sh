#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT=/root/autodl-tmp/robotics/runs/s1zj_push_falcon_20260818_002
PYTHON=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
WORKER=/root/autodl-tmp/robotics/falcon-g1-access-push/scripts/push_falcon_s1zj_worker.py

mkdir -p "$RUN_ROOT" "$RUN_ROOT/eval_E1" "$RUN_ROOT/eval_E2"
"$PYTHON" "$WORKER" --mode pilot --run-root "$RUN_ROOT" --num-envs 64 --box-mass 8 --box-friction 0.25 --wall-seconds 600
"$PYTHON" "$WORKER" --mode eval --run-root "$RUN_ROOT/eval_E1" --num-envs 1 --box-mass 8 --box-friction 0.25 --condition E1 --checkpoint "$RUN_ROOT/checkpoints/last.pt" --eval-steps 150
"$PYTHON" "$WORKER" --mode eval --run-root "$RUN_ROOT/eval_E2" --num-envs 1 --box-mass 5 --box-friction 0.15 --condition E2 --checkpoint "$RUN_ROOT/checkpoints/last.pt" --eval-steps 150
