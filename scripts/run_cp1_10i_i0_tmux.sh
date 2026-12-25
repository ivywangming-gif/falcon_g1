#!/usr/bin/env bash
set -u

REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"
ROOT="$REPO/runs/falcon_cp1_10i_i0_20260802_"
A0_ROOT="${ROOT}a0"
I10_ROOT="${ROOT}i10"
PY="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
ONNX="/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
CONTRACT="$REPO/reports/cp1_10d/contact_coupling_contract.json"
BASE="$REPO/runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/candidate_A/checkpoints/iteration_0000.pt"
I10="$REPO/runs/falcon_cp1_10g_micro_20260802_005500/training_0006_0010/checkpoints/iteration_0010.pt"
mkdir -p "$A0_ROOT" "$I10_ROOT"
printf '%s\n' "$$" > "$ROOT.tmux_shell_pid"
date +%s%N > "$ROOT.started_unix_ns"
touch "$ROOT.heartbeat"

run_one() {
    local name="$1"
    local root="$2"
    local residual="$3"
    local command=(env PYTHONPATH=src "$PY" scripts/cp1_10i_yaw_baseline_worker.py
        --mode census --num-envs 8 --eval-steps 150 --run-root "$root"
        --checkpoint "$BASE" --candidate A --cp1-10b --cp1-10d --cp1-10d-stage R0
        --cp1-10f-order forward --onnx "$ONNX" --contact-contract "$CONTRACT"
        --push-probability 0 --force-probability 0 --seed 1710)
    if [ -n "$residual" ]; then
        command+=(--residual-checkpoint "$residual")
    fi
    printf '%q ' "${command[@]}" > "$root.command.txt"
    printf '\n' >> "$root.command.txt"
    sha256sum "$root.command.txt" > "$root.command.sha256"
    date +%s%N > "$root.started_unix_ns"
    touch "$ROOT.heartbeat"
    timeout --signal=TERM --kill-after=10s 180s "${command[@]}" > "$root.root.log" 2>&1
    local rc=$?
    printf '%s\n' "$rc" > "$root.root.exit"
    date +%s%N > "$root.ended_unix_ns"
    touch "$ROOT.heartbeat"
    return "$rc"
}

run_one A0 "$A0_ROOT" "" || true
run_one I10 "$I10_ROOT" "$I10" || true
date +%s%N > "$ROOT.ended_unix_ns"
touch "$ROOT.heartbeat"
