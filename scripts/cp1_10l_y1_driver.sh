#!/usr/bin/env bash
set -Eeuo pipefail

REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"
RUN_ROOT="__RUN_ROOT__"
PY="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
CONTROL="$REPO/scripts/cp1_10l_y1_control.py"
WORKER="$REPO/scripts/cp1_10i_train_worker.py"
EVALUATOR="$REPO/scripts/cp1_10k_deterministic_eval.py"
A0="$REPO/runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/candidate_A/checkpoints/iteration_0000.pt"
I11="$REPO/runs/falcon_cp1_10i_smoke_20260802_1215/checkpoints/iteration_0011.pt"
I11_SHA="2452137ef50dd447f4fb9c4421a0b3e47981a4e63767954658d84bb009a48834"
ONNX="/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
CONTACT="$REPO/runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/contact_contract/contact_16.json"
STATUS="$RUN_ROOT/status.json"
HEARTBEAT="$RUN_ROOT/heartbeat.json"
PEAK="$RUN_ROOT/gpu_peak.json"
LOCK="$RUN_ROOT/campaign.lock"
FINAL="$RUN_ROOT/final_report.json"
TRAIN_PLUS2="$RUN_ROOT/training_plus2"
GATE_PLUS2="$RUN_ROOT/gate_plus2"
TRAIN_PLUS4="$RUN_ROOT/training_plus4"
GATE_PLUS4="$RUN_ROOT/gate_plus4"
CURRENT_STAGE="PREFLIGHT"
CURRENT_ITERATION=11
LATEST_CHECKPOINT="$I11"
HEARTBEAT_PID=""
START_UNIX="$(date +%s)"

mkdir -p "$RUN_ROOT"
exec 9>"$LOCK"
flock -n 9 || { echo "campaign lock already held"; exit 73; }

update_status() {
    local state="$1" stage="$2" iteration="$3" checkpoint="$4" rc="$5" reason="$6"
    CURRENT_STAGE="$stage"
    CURRENT_ITERATION="$iteration"
    LATEST_CHECKPOINT="$checkpoint"
    "$PY" "$CONTROL" status --path "$STATUS" --status "$state" --stage "$stage" \
        --iteration "$iteration" --checkpoint "$checkpoint" --return-code "$rc" --reason "$reason"
    "$PY" "$CONTROL" heartbeat --status-path "$STATUS" --heartbeat-path "$HEARTBEAT" --peak-path "$PEAK"
}

record_failure() {
    local reason="$1" rc="$2"
    "$PY" "$CONTROL" failure --output "$FINAL" --stage "$CURRENT_STAGE" --reason "$reason" || true
    update_status "FAILED" "$CURRENT_STAGE" "$CURRENT_ITERATION" "$LATEST_CHECKPOINT" "$rc" "$reason" || true
}

on_exit() {
    local rc=$?
    if [[ -n "$HEARTBEAT_PID" ]]; then
        kill "$HEARTBEAT_PID" 2>/dev/null || true
        wait "$HEARTBEAT_PID" 2>/dev/null || true
    fi
    "$PY" "$CONTROL" heartbeat --status-path "$STATUS" --heartbeat-path "$HEARTBEAT" --peak-path "$PEAK" || true
    if [[ $rc -ne 0 && ! -f "$FINAL" ]]; then
        record_failure "DRIVER_EXIT_${rc}" "$rc"
    fi
    date -u +%Y-%m-%dT%H:%M:%SZ > "$RUN_ROOT/ended_utc"
}
trap on_exit EXIT
trap 'exit 143' TERM INT

heartbeat_loop() {
    while :; do
        "$PY" "$CONTROL" heartbeat --status-path "$STATUS" --heartbeat-path "$HEARTBEAT" --peak-path "$PEAK" || true
        sleep 30
    done
}

sha256sum "$I11" | awk '{print $1}' | grep -Fx "$I11_SHA" >/dev/null || { record_failure "I11_SHA_MISMATCH" 74; exit 74; }
"$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["classification"]=="SIGNED_YAW_PIPELINE_PASS" and p["Y1_AUTHORIZED"]=="YES"' "$REPO/reports/cp1_10l/final_status.json" || { record_failure "L_AUDIT_NOT_AUTHORIZED" 75; exit 75; }
date -u +%Y-%m-%dT%H:%M:%SZ > "$RUN_ROOT/started_utc"
update_status "RUNNING" "TRAIN_PLUS2" 11 "$I11" 0 ""
heartbeat_loop &
HEARTBEAT_PID=$!

COMMON=(--mode train --num-envs 512 --iterations 2 --checkpoint "$A0" --candidate A
    --cp1-10b --cp1-10d --cp1-10d-stage R0 --cp1-10i --cp1-10i-stage Y1
    --upper-actor-lr 0 --actor-lr 5e-6 --critic-lr 3e-4 --desired-kl 0.01
    --push-probability 0 --force-probability 0 --force-n 0 --checkpoint-interval 1
    --eval-interval 50 --seed 1710 --onnx "$ONNX" --contact-contract "$CONTACT")

mkdir -p "$TRAIN_PLUS2"
if ! timeout --signal=TERM --kill-after=30s 900s env PYTHONPATH=src "$PY" "$WORKER" \
    "${COMMON[@]}" --run-root "$TRAIN_PLUS2" --residual-checkpoint "$I11"; then
    record_failure "PLUS2_TRAINING_FAILED_OR_TIMEOUT" 81
    exit 81
fi
I13="$TRAIN_PLUS2/checkpoints/iteration_0013.pt"
"$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["status"]=="COMPLETE" and p["iterations_completed"]==13' "$TRAIN_PLUS2/worker_status.json" || { record_failure "PLUS2_WORKER_CONTRACT_FAILURE" 82; exit 82; }
test -f "$I13" || { record_failure "PLUS2_CHECKPOINT_MISSING" 83; exit 83; }
sha256sum "$I13" > "$RUN_ROOT/plus2_checkpoint.sha256"
update_status "RUNNING" "GATE_PLUS2" 13 "$I13" 0 ""

mkdir -p "$GATE_PLUS2"
if ! timeout --signal=TERM --kill-after=10s 180s env PYTHONPATH=src "$PY" "$EVALUATOR" \
    --policy-label I13 --cases stand,yaw_pos_0.1,yaw_neg_0.1,vx_pos_0.2 \
    --duration-s 2.0 --exclude-prefix-s 0.5 --deterministic-mean --headless \
    --mode census --num-envs 4 --eval-steps 100 --run-root "$GATE_PLUS2" \
    --checkpoint "$A0" --residual-checkpoint "$I13" --candidate A --cp1-10b \
    --cp1-10d --cp1-10d-stage R0 --cp1-10f-order forward --seed 1710 \
    --push-probability 0 --force-probability 0 --force-n 0 --onnx "$ONNX" --contact-contract "$CONTACT"; then
    record_failure "PLUS2_EVALUATOR_FAILED_OR_TIMEOUT" 84
    exit 84
fi
set +e
"$PY" "$CONTROL" gate --candidate "$GATE_PLUS2/I13.json" --output "$RUN_ROOT/plus2_gate.json" --stage PLUS2
PLUS2_GATE_RC=$?
set -e
if [[ $PLUS2_GATE_RC -ne 0 ]]; then
    "$PY" "$CONTROL" finalize --plus2 "$RUN_ROOT/plus2_gate.json" --output "$FINAL"
    update_status "COMPLETE" "EARLY_STOP_PLUS2" 13 "$I13" "$PLUS2_GATE_RC" "Y1_REGRESSION_EARLY_STOP_AT_PLUS2"
    exit 0
fi

update_status "RUNNING" "TRAIN_PLUS4" 13 "$I13" 0 ""
mkdir -p "$TRAIN_PLUS4"
if ! timeout --signal=TERM --kill-after=30s 900s env PYTHONPATH=src "$PY" "$WORKER" \
    "${COMMON[@]}" --run-root "$TRAIN_PLUS4" --residual-checkpoint "$I13"; then
    record_failure "PLUS4_TRAINING_FAILED_OR_TIMEOUT" 85
    exit 85
fi
I15="$TRAIN_PLUS4/checkpoints/iteration_0015.pt"
"$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["status"]=="COMPLETE" and p["iterations_completed"]==15' "$TRAIN_PLUS4/worker_status.json" || { record_failure "PLUS4_WORKER_CONTRACT_FAILURE" 86; exit 86; }
test -f "$I15" || { record_failure "PLUS4_CHECKPOINT_MISSING" 87; exit 87; }
sha256sum "$I15" > "$RUN_ROOT/plus4_checkpoint.sha256"
update_status "RUNNING" "GATE_PLUS4" 15 "$I15" 0 ""

mkdir -p "$GATE_PLUS4"
if ! timeout --signal=TERM --kill-after=10s 180s env PYTHONPATH=src "$PY" "$EVALUATOR" \
    --policy-label I15 --cases stand,yaw_pos_0.1,yaw_neg_0.1,vx_pos_0.2 \
    --duration-s 2.0 --exclude-prefix-s 0.5 --deterministic-mean --headless \
    --mode census --num-envs 4 --eval-steps 100 --run-root "$GATE_PLUS4" \
    --checkpoint "$A0" --residual-checkpoint "$I15" --candidate A --cp1-10b \
    --cp1-10d --cp1-10d-stage R0 --cp1-10f-order forward --seed 1710 \
    --push-probability 0 --force-probability 0 --force-n 0 --onnx "$ONNX" --contact-contract "$CONTACT"; then
    record_failure "PLUS4_EVALUATOR_FAILED_OR_TIMEOUT" 88
    exit 88
fi
set +e
"$PY" "$CONTROL" gate --candidate "$GATE_PLUS4/I15.json" --output "$RUN_ROOT/plus4_gate.json" --stage PLUS4
PLUS4_GATE_RC=$?
set -e
"$PY" "$CONTROL" finalize --plus2 "$RUN_ROOT/plus2_gate.json" --plus4 "$RUN_ROOT/plus4_gate.json" --output "$FINAL"
FINAL_CLASSIFICATION="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["classification"])' "$FINAL")"
update_status "COMPLETE" "COMPLETE" 15 "$I15" "$PLUS4_GATE_RC" "$FINAL_CLASSIFICATION"

