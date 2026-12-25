#!/usr/bin/env bash
set -Eeuo pipefail

REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"
RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
WORKER="$REPO/scripts/cp1_10o_candidate_c_train.py"
EVAL="$REPO/scripts/cp1_10o_candidate_c_eval.py"
GATE="$REPO/scripts/cp1_10o_gate.py"
FINAL="$REPO/scripts/generate_cp1_10o_final.py"
STATUS_TOOL="$REPO/scripts/cp1_10o_status.py"
A0="$REPO/runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/candidate_A/checkpoints/iteration_0000.pt"
I11="$REPO/runs/falcon_cp1_10i_smoke_20260802_1215/checkpoints/iteration_0011.pt"
I12="$REPO/runs/falcon_cp1_10l_y1_20260802_065143/training_plus2/checkpoints/iteration_0012.pt"
ONNX="/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
CONTACT="$REPO/runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/contact_contract/contact_16.json"
STATUS_PATH="$RUN_ROOT/status.json"
HEARTBEAT_PATH="$RUN_ROOT/heartbeat.json"
PEAK_PATH="$RUN_ROOT/gpu_peak.json"
LOCK_PATH="$RUN_ROOT/campaign.lock"
HEARTBEAT_PID=""

exec 9>"$LOCK_PATH"
flock -n 9 || { echo "campaign lock already held"; exit 73; }

update_status() {
    "$PY" "$STATUS_TOOL" update --path "$STATUS_PATH" --status "$1" --stage "$2" \
        --current-update "${3:-0}" --latest-checkpoint "${4:-}" --reason "${5:-}"
    "$PY" "$STATUS_TOOL" heartbeat --status-path "$STATUS_PATH" --heartbeat-path "$HEARTBEAT_PATH" --peak-path "$PEAK_PATH"
}

fail_campaign() {
    update_status "FAILED" "$1" "${2:-0}" "${3:-}" "$4" || true
    exit "${5:-1}"
}

heartbeat_loop() {
    while :; do
        "$PY" "$STATUS_TOOL" heartbeat --status-path "$STATUS_PATH" --heartbeat-path "$HEARTBEAT_PATH" --peak-path "$PEAK_PATH" || true
        sleep 30
    done
}

on_exit() {
    local rc=$?
    if [[ -n "$HEARTBEAT_PID" ]]; then
        kill "$HEARTBEAT_PID" 2>/dev/null || true
        wait "$HEARTBEAT_PID" 2>/dev/null || true
    fi
    "$PY" "$STATUS_TOOL" heartbeat --status-path "$STATUS_PATH" --heartbeat-path "$HEARTBEAT_PATH" --peak-path "$PEAK_PATH" || true
    if [[ $rc -ne 0 ]]; then
        update_status "FAILED" "EXIT" "0" "" "DRIVER_EXIT_${rc}" || true
    fi
}
trap on_exit EXIT
trap 'exit 143' TERM INT

sha256sum "$I11" | awk '{print $1}' | grep -Fx "2452137ef50dd447f4fb9c4421a0b3e47981a4e63767954658d84bb009a48834" >/dev/null || fail_campaign PREFLIGHT 0 "" "I11_SHA_MISMATCH" 74
sha256sum "$I12" | awk '{print $1}' | grep -Fx "3e3e4fb208977db65bc54e2b9c5bf21e273087d9b60e77773d72e54d2a4f0c43" >/dev/null || fail_campaign PREFLIGHT 0 "" "I12_SHA_MISMATCH" 75
update_status "RUNNING" "PREFLIGHT" 0 "$I11" ""
heartbeat_loop &
HEARTBEAT_PID=$!

COMMON=(--mode train --iterations 1 --checkpoint "$A0" --residual-checkpoint "$I11" --candidate A
    --cp1-10b --cp1-10d --cp1-10d-stage R0 --cp1-10i --cp1-10i-stage Y1
    --upper-actor-lr 0 --actor-lr 1e-4 --critic-lr 3e-4 --desired-kl 0.01
    --push-probability 0 --force-probability 0 --force-n 0 --checkpoint-interval 1 --eval-interval 50
    --seed 1710 --onnx "$ONNX" --contact-contract "$CONTACT")

mkdir -p "$RUN_ROOT/train_o1"
update_status "RUNNING" "TRAIN_C0_C4" 0 "$I11" ""
timeout --signal=TERM --kill-after=30s 1800s env PYTHONPATH=src "$PY" "$WORKER" \
    --parent-checkpoint "$A0" --output-root "$RUN_ROOT/train_o1" --max-updates 4 --save-at 2,4 "${COMMON[@]}" \
    --run-root "$RUN_ROOT/train_o1/runtime" --num-envs 512 || fail_campaign TRAIN_C0_C4 0 "" "TRAINING_FAILED_OR_TIMEOUT" 81
test "$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "$RUN_ROOT/train_o1/worker_status.json")" = COMPLETE || fail_campaign TRAIN_C0_C4 4 "$RUN_ROOT/train_o1/checkpoints/candidate_update_0004.pt" "C4_WORKER_NOT_COMPLETE" 82
C4="$RUN_ROOT/train_o1/checkpoints/candidate_update_0004.pt"
test -f "$C4" || fail_campaign TRAIN_C0_C4 4 "" "C4_CHECKPOINT_MISSING" 83

mkdir -p "$RUN_ROOT/gate_c4_I11" "$RUN_ROOT/gate_c4_C4"
update_status "RUNNING" "GATE_C4_I11" 4 "$C4" ""
timeout --signal=TERM --kill-after=15s 180s env PYTHONPATH=src "$PY" "$EVAL" \
    --policy-label I11 --output "$RUN_ROOT/gate_c4_I11/I11.json" --mode eval --num-envs 4 --eval-steps 100 --run-root "$RUN_ROOT/gate_c4_I11" \
    --checkpoint "$A0" --residual-checkpoint "$I11" --candidate A --cp1-10b --cp1-10d --cp1-10d-stage R0 --seed 1710 --push-probability 0 --force-probability 0 --onnx "$ONNX" --contact-contract "$CONTACT" || fail_campaign GATE_C4_I11 4 "$C4" "I11_EVAL_FAILED" 84
update_status "RUNNING" "GATE_C4_C4" 4 "$C4" ""
timeout --signal=TERM --kill-after=15s 180s env PYTHONPATH=src "$PY" "$EVAL" \
    --policy-label C4 --candidate-checkpoint "$C4" --output "$RUN_ROOT/gate_c4_C4/C4.json" --mode eval --num-envs 4 --eval-steps 100 --run-root "$RUN_ROOT/gate_c4_C4" \
    --checkpoint "$A0" --residual-checkpoint "$I11" --candidate A --cp1-10b --cp1-10d --cp1-10d-stage R0 --seed 1710 --push-probability 0 --force-probability 0 --onnx "$ONNX" --contact-contract "$CONTACT" || fail_campaign GATE_C4_C4 4 "$C4" "C4_EVAL_FAILED" 85
set +e
timeout --signal=TERM --kill-after=10s 60s env PYTHONPATH=src "$PY" "$GATE" --baseline "$RUN_ROOT/gate_c4_I11/I11.json" --candidate "$RUN_ROOT/gate_c4_C4/C4.json" --output "$RUN_ROOT/gate_c4.json" --stage C4
C4_GATE_RC=$?
set -e
if [[ $C4_GATE_RC -ne 0 ]]; then
    "$PY" "$FINAL" --run-root "$RUN_ROOT" --i11 "$I11" --c4 "$RUN_ROOT/gate_c4_C4/C4.json" --c4-gate "$RUN_ROOT/gate_c4.json"
    update_status "COMPLETE" "STOPPED_AT_C4" 4 "$C4" "C4_GATE_FAILED"
    exit 0
fi

mkdir -p "$RUN_ROOT/train_o2"
update_status "RUNNING" "TRAIN_C4_C8" 4 "$C4" ""
timeout --signal=TERM --kill-after=30s 1800s env PYTHONPATH=src "$PY" "$WORKER" \
    --parent-checkpoint "$A0" --resume-checkpoint "$C4" --output-root "$RUN_ROOT/train_o2" --max-updates 8 --save-at 6,8 "${COMMON[@]}" \
    --run-root "$RUN_ROOT/train_o2/runtime" --num-envs 512 || fail_campaign TRAIN_C4_C8 4 "$C4" "TRAINING_FAILED_OR_TIMEOUT" 86
test "$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "$RUN_ROOT/train_o2/worker_status.json")" = COMPLETE || fail_campaign TRAIN_C4_C8 8 "$RUN_ROOT/train_o2/checkpoints/candidate_update_0008.pt" "C8_WORKER_NOT_COMPLETE" 87
C8="$RUN_ROOT/train_o2/checkpoints/candidate_update_0008.pt"
test -f "$C8" || fail_campaign TRAIN_C4_C8 8 "" "C8_CHECKPOINT_MISSING" 88
mkdir -p "$RUN_ROOT/gate_c8_C8"
update_status "RUNNING" "GATE_C8_C8" 8 "$C8" ""
timeout --signal=TERM --kill-after=15s 180s env PYTHONPATH=src "$PY" "$EVAL" \
    --policy-label C8 --candidate-checkpoint "$C8" --output "$RUN_ROOT/gate_c8_C8/C8.json" --mode eval --num-envs 4 --eval-steps 100 --run-root "$RUN_ROOT/gate_c8_C8" \
    --checkpoint "$A0" --residual-checkpoint "$I11" --candidate A --cp1-10b --cp1-10d --cp1-10d-stage R0 --seed 1710 --push-probability 0 --force-probability 0 --onnx "$ONNX" --contact-contract "$CONTACT" || fail_campaign GATE_C8_C8 8 "$C8" "C8_EVAL_FAILED" 89
set +e
timeout --signal=TERM --kill-after=10s 60s env PYTHONPATH=src "$PY" "$GATE" --baseline "$RUN_ROOT/gate_c4_I11/I11.json" --candidate "$RUN_ROOT/gate_c8_C8/C8.json" --output "$RUN_ROOT/gate_c8.json" --stage C8
set -e
"$PY" "$FINAL" --run-root "$RUN_ROOT" --i11 "$I11" --c4 "$RUN_ROOT/gate_c4_C4/C4.json" --c8 "$RUN_ROOT/gate_c8_C8/C8.json" --c4-gate "$RUN_ROOT/gate_c4.json" --c8-gate "$RUN_ROOT/gate_c8.json"
update_status "COMPLETE" "COMPLETE" 8 "$C8" ""
