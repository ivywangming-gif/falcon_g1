#!/usr/bin/env bash
set -Eeuo pipefail

REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"
RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"
WORKER="$REPO/scripts/cp1_12_command_adapter_worker.py"
STATUS_TOOL="$REPO/scripts/cp1_12_status.py"
FINALIZER="$REPO/scripts/cp1_12_finalize.py"
BASELINE_GATE="$REPO/scripts/cp1_12_baseline_gate.py"
ONNX="/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
CONTACT="$REPO/reports/cp1_10/contact_sensor_contract.json"
STATUS_PATH="$RUN_ROOT/status.json"
HEARTBEAT_PATH="$RUN_ROOT/heartbeat.json"
PEAK_PATH="$RUN_ROOT/gpu_peak.json"
LOCK_PATH="$RUN_ROOT/campaign.lock"
WORKER_STATUS=""
HEARTBEAT_PID=""

exec 9>"$LOCK_PATH"
flock -n 9 || { echo "CP1.12 campaign lock already held"; exit 73; }

update_status() {
    "$PY" "$STATUS_TOOL" update --path "$STATUS_PATH" --status "$1" --stage "$2" \
        --current-update "${3:-0}" --latest-checkpoint "${4:-}" --reason "${5:-}"
}

heartbeat_once() {
    local args=(heartbeat --status-path "$STATUS_PATH" --heartbeat-path "$HEARTBEAT_PATH" --peak-path "$PEAK_PATH")
    if [[ -n "$WORKER_STATUS" ]]; then args+=(--worker-status "$WORKER_STATUS"); fi
    "$PY" "$STATUS_TOOL" "${args[@]}"
}

heartbeat_loop() {
    while :; do heartbeat_once || true; sleep 30; done
}

fail_campaign() {
    local stage="$1" reason="$2" rc="${3:-1}"
    update_status "FAILED" "$stage" "0" "" "$reason" || true
    "$PY" -c 'import json,sys,time; p=sys.argv[1]; json.dump({"status":"RUNTIME_OR_IMPLEMENTATION_FAILURE","classification":"RUNTIME_OR_IMPLEMENTATION_FAILURE","reason":sys.argv[2],"EXTENSION_ELIGIBLE":"NO","automatic_update_101":False,"box_used":False,"force_curriculum_used":False,"written_unix":time.time()},open(p,"w"),indent=2)' "$RUN_ROOT/final_report.json" "$reason" || true
    exit "$rc"
}

on_exit() {
    local rc=$?
    if [[ -n "$HEARTBEAT_PID" ]]; then kill "$HEARTBEAT_PID" 2>/dev/null || true; wait "$HEARTBEAT_PID" 2>/dev/null || true; fi
    heartbeat_once || true
    if [[ $rc -ne 0 ]]; then update_status "FAILED" "EXIT" "0" "" "DRIVER_EXIT_${rc}" || true; fi
}
trap on_exit EXIT
trap 'exit 143' TERM INT

COMMON=(--iterations 100 --cp1-10b --candidate legacy --push-probability 0 --force-probability 0 --force-n 0 --seed 1212 --onnx "$ONNX" --contact-contract "$CONTACT")

update_status "RUNNING" "STAGE_0_PROVENANCE" 0 "" ""
heartbeat_loop & HEARTBEAT_PID=$!
test "$(sha256sum "$ONNX" | awk '{print $1}')" = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0" || fail_campaign STAGE_0_PROVENANCE OFFICIAL_ONNX_SHA_MISMATCH 74
test -f "$RUN_ROOT/provenance.json" -a -f "$RUN_ROOT/resolved_config.json" || fail_campaign STAGE_0_PROVENANCE MISSING_LAUNCH_PROVENANCE 75

mkdir -p "$RUN_ROOT/baseline_runtime"
WORKER_STATUS="$RUN_ROOT/worker_status.json"
update_status "RUNNING" "STAGE_1_OFFICIAL_BASELINE_41" 0 "" ""
timeout --signal=TERM --kill-after=30s 3600s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode baseline --output-root "$RUN_ROOT" --mode eval --num-envs 4 --run-root "$RUN_ROOT/baseline_runtime" "${COMMON[@]}" || fail_campaign STAGE_1_OFFICIAL_BASELINE_41 BASELINE_FAILED_OR_TIMEOUT 81
test "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "$RUN_ROOT/worker_status.json")" = COMPLETE || fail_campaign STAGE_1_OFFICIAL_BASELINE_41 BASELINE_WORKER_STATUS_FAIL 82
EXPECTED_CASES=$(PYTHONPATH=src "$PY" -c 'from falcon_g1.cp1_12_command_adapter import command_cases; print(",".join(case.name for case in command_cases()))')
timeout 60s env PYTHONPATH=src "$PY" "$BASELINE_GATE" --baseline "$RUN_ROOT/official_baseline_41case.json" --worker-status "$RUN_ROOT/worker_status.json" --expected-cases "$EXPECTED_CASES" --output "$RUN_ROOT/baseline_gate.json" || fail_campaign STAGE_1_OFFICIAL_BASELINE_41 BASELINE_VALIDITY_OR_SAFETY_GATE_FAILED 83

update_status "RUNNING" "STAGE_1R_SHORT_EVALUATOR_SMOKE" 0 "" ""
timeout --signal=TERM --kill-after=15s 180s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode baseline --output-root "$RUN_ROOT/short_smoke" --case-names "stand,vx_pos_0.2,yaw_neg_0.2,arc_neg_0.2" --duration-s 2.0 --steady-exclusion-s 0.5 --output-name short_smoke.json --mode eval --num-envs 2 --run-root "$RUN_ROOT/short_smoke/runtime" "${COMMON[@]}" || fail_campaign STAGE_1R_SHORT_EVALUATOR_SMOKE SHORT_SMOKE_FAILED 84
mkdir -p "$RUN_ROOT/short_smoke/runtime"
test "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "$RUN_ROOT/short_smoke/worker_status.json")" = COMPLETE || fail_campaign STAGE_1R_SHORT_EVALUATOR_SMOKE SHORT_SMOKE_WORKER_STATUS_FAIL 85
test "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("case_count"))' "$RUN_ROOT/short_smoke/short_smoke.json")" = 4 || fail_campaign STAGE_1R_SHORT_EVALUATOR_SMOKE SHORT_SMOKE_CASE_COUNT_FAIL 86
mkdir -p "$RUN_ROOT/smoke/runtime"
WORKER_STATUS="$RUN_ROOT/smoke/worker_status.json"
update_status "RUNNING" "STAGE_2_SMOKE_64ENV_2UPDATES" 0 "" ""
timeout --signal=TERM --kill-after=30s 1800s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode train --output-root "$RUN_ROOT/smoke" --max-updates 2 --mode train --num-envs 64 --run-root "$RUN_ROOT/smoke/runtime" "${COMMON[@]}" || fail_campaign STAGE_2_SMOKE_64ENV_2UPDATES SMOKE_FAILED_OR_TIMEOUT 83
test "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status"))' "$WORKER_STATUS")" = COMPLETE || fail_campaign STAGE_2_SMOKE_64ENV_2UPDATES SMOKE_NOT_COMPLETE 84
test -f "$RUN_ROOT/smoke/checkpoints/update_0002.pt" || fail_campaign STAGE_2_SMOKE_64ENV_2UPDATES SMOKE_CHECKPOINT_MISSING 85

mkdir -p "$RUN_ROOT/formal/runtime_0_25" "$RUN_ROOT/evaluations"
WORKER_STATUS="$RUN_ROOT/formal/worker_status.json"
update_status "RUNNING" "STAGE_3_FORMAL_UPDATE_1_25" 0 "" ""
timeout --signal=TERM --kill-after=30s 7200s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode train --output-root "$RUN_ROOT/formal" --max-updates 25 --formal --mode train --num-envs 512 --run-root "$RUN_ROOT/formal/runtime_0_25" "${COMMON[@]}" || fail_campaign STAGE_3_FORMAL_UPDATE_1_25 FORMAL_0_25_FAILED_OR_TIMEOUT 86
CKPT25="$RUN_ROOT/formal/checkpoints/update_0025.pt"
test -f "$CKPT25" || fail_campaign STAGE_3_FORMAL_UPDATE_1_25 UPDATE25_CHECKPOINT_MISSING 87

mkdir -p "$RUN_ROOT/evaluations/runtime25"
WORKER_STATUS="$RUN_ROOT/evaluations/worker_status.json"
update_status "RUNNING" "STAGE_4_EVAL_UPDATE25" 25 "$CKPT25" ""
timeout --signal=TERM --kill-after=30s 1800s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode eval --output-root "$RUN_ROOT/evaluations" --checkpoint "$CKPT25" --eval-label update25 --sentinel --mode eval --num-envs 4 --run-root "$RUN_ROOT/evaluations/runtime25" "${COMMON[@]}" || fail_campaign STAGE_4_EVAL_UPDATE25 UPDATE25_EVAL_FAILED 88

mkdir -p "$RUN_ROOT/formal/runtime_25_50"
WORKER_STATUS="$RUN_ROOT/formal/worker_status.json"
update_status "RUNNING" "STAGE_5_FORMAL_UPDATE_26_50" 25 "$CKPT25" ""
timeout --signal=TERM --kill-after=30s 7200s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode train --output-root "$RUN_ROOT/formal" --resume "$CKPT25" --max-updates 50 --formal --mode train --num-envs 512 --run-root "$RUN_ROOT/formal/runtime_25_50" "${COMMON[@]}" || fail_campaign STAGE_5_FORMAL_UPDATE_26_50 FORMAL_25_50_FAILED_OR_TIMEOUT 89
CKPT50="$RUN_ROOT/formal/checkpoints/update_0050.pt"
test -f "$CKPT50" || fail_campaign STAGE_5_FORMAL_UPDATE_26_50 UPDATE50_CHECKPOINT_MISSING 90

mkdir -p "$RUN_ROOT/evaluations/runtime50"
WORKER_STATUS="$RUN_ROOT/evaluations/worker_status.json"
update_status "RUNNING" "STAGE_5_EVAL_UPDATE50" 50 "$CKPT50" ""
timeout --signal=TERM --kill-after=30s 1800s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode eval --output-root "$RUN_ROOT/evaluations" --checkpoint "$CKPT50" --eval-label update50 --sentinel --mode eval --num-envs 4 --run-root "$RUN_ROOT/evaluations/runtime50" "${COMMON[@]}" || fail_campaign STAGE_5_EVAL_UPDATE50 UPDATE50_EVAL_FAILED 91

mkdir -p "$RUN_ROOT/formal/runtime_50_100"
WORKER_STATUS="$RUN_ROOT/formal/worker_status.json"
update_status "RUNNING" "STAGE_6_FORMAL_UPDATE_51_100" 50 "$CKPT50" ""
timeout --signal=TERM --kill-after=30s 7200s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode train --output-root "$RUN_ROOT/formal" --resume "$CKPT50" --max-updates 100 --formal --mode train --num-envs 512 --run-root "$RUN_ROOT/formal/runtime_50_100" "${COMMON[@]}" || fail_campaign STAGE_6_FORMAL_UPDATE_51_100 FORMAL_50_100_FAILED_OR_TIMEOUT 92
CKPT100="$RUN_ROOT/formal/checkpoints/update_0100.pt"
test -f "$CKPT100" || fail_campaign STAGE_6_FORMAL_UPDATE_51_100 UPDATE100_CHECKPOINT_MISSING 93

mkdir -p "$RUN_ROOT/evaluations/runtime100"
WORKER_STATUS="$RUN_ROOT/evaluations/worker_status.json"
update_status "RUNNING" "STAGE_7_EVAL_UPDATE100_41" 100 "$CKPT100" ""
timeout --signal=TERM --kill-after=30s 3600s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode eval --output-root "$RUN_ROOT/evaluations" --checkpoint "$CKPT100" --eval-label update100 --mode eval --num-envs 4 --run-root "$RUN_ROOT/evaluations/runtime100" "${COMMON[@]}" || fail_campaign STAGE_7_EVAL_UPDATE100_41 UPDATE100_EVAL_FAILED 94

WORKER_STATUS="$RUN_ROOT/formal/worker_status.json"
update_status "RUNNING" "STAGE_8_CLASSIFICATION" 100 "$CKPT100" ""
timeout 60s "$PY" "$FINALIZER" --run-root "$RUN_ROOT" || fail_campaign STAGE_8_CLASSIFICATION CLASSIFICATION_FAILED 95
update_status "COMPLETE" "STAGE_8_COMPLETE" 100 "$CKPT100" ""
