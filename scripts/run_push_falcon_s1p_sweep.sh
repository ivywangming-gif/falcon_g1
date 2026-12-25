#!/usr/bin/env bash
set -euo pipefail

S1P_RUN_ROOT="${1:?usage: run_push_falcon_s1p_sweep.sh RUN_ROOT}"
S1P_PYTHON="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
exec "${S1P_PYTHON}" scripts/push_falcon_s1p_sweep.py --run-root "${S1P_RUN_ROOT}" --run
