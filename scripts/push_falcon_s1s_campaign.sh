#!/usr/bin/env bash
# Bounded S1S posture-hold campaign.  P3 is deliberately absent: both
# independently selected P3-family candidates failed the direct no-policy
# gravity hold, so training either would violate the S1S hard rejection gate.
set -euo pipefail

S1S_REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
S1S_PYTHON=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
S1S_ROOT=/root/autodl-tmp/robotics/runs/push_falcon_s1s_20260815_013358
S1S_WORKER="$S1S_REPO/scripts/push_falcon_s1s_posture_worker.py"

cd "$S1S_REPO"

"$S1S_PYTHON" "$S1S_WORKER" --mode train --posture P1 --run-root "$S1S_ROOT" --num-envs 256 --updates 20 --rollout-steps 64 --epochs 2 --minibatches 2
"$S1S_PYTHON" "$S1S_WORKER" --mode train --posture P2 --run-root "$S1S_ROOT" --num-envs 256 --updates 20 --rollout-steps 64 --epochs 2 --minibatches 2

"$S1S_PYTHON" "$S1S_WORKER" --mode evaluate --posture P1 --run-root "$S1S_ROOT" --num-envs 1 --checkpoint "$S1S_ROOT/s1s_posture_training/P1/checkpoints/iteration_0020.pt"
"$S1S_PYTHON" "$S1S_WORKER" --mode evaluate --posture P2 --run-root "$S1S_ROOT" --num-envs 1 --checkpoint "$S1S_ROOT/s1s_posture_training/P2/checkpoints/iteration_0020.pt"

"$S1S_PYTHON" "$S1S_REPO/scripts/push_falcon_s1s_finalize.py" --run-root "$S1S_ROOT"
