#!/usr/bin/env bash
set -u -o pipefail

RUN_ROOT=$(realpath -m "$1")
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
EVAL="$REPO/scripts/cp1_14_case_eval.py"
AUDIT="$REPO/scripts/cp1_14v_teacher_audit.py"
STATUS="$RUN_ROOT/status.json"
HEARTBEAT="$RUN_ROOT/heartbeat.json"
LOG="$RUN_ROOT/teacher.log"
RESULTS="$RUN_ROOT/case_process_results.jsonl"
CANARY_RESULTS="$RUN_ROOT/canary_process_results.jsonl"
START=$(date +%s)
LOCK="$RUN_ROOT/teacher.lock"
CASES=(stand vx_pos_0.1 vx_neg_0.1 yaw_pos_0.1 yaw_neg_0.1 vx_pos_0.2 vx_neg_0.2 yaw_pos_0.2 yaw_neg_0.2)

mkdir -p "$RUN_ROOT"
mkdir "$LOCK" 2>/dev/null || exit 30
write_status() {
    STATUS_PATH="$STATUS" "$PY" - "$1" "$2" "$3" <<'PY2'
import json, os, sys, time
path = os.environ["STATUS_PATH"]
data = {"phase": sys.argv[1], "classification": sys.argv[2], "detail": sys.argv[3], "training_started": False, "updated_at": time.time()}
tmp = path + ".tmp"
open(tmp, "w").write(json.dumps(data, indent=2) + "\n")
os.replace(tmp, path)
PY2
}
heartbeat() {
    while true; do
        HEARTBEAT_PATH="$HEARTBEAT" START_TIME="$START" "$PY" - <<'PY2'
import json, os, time
path = os.environ["HEARTBEAT_PATH"]
data = {"pid": os.getppid(), "timestamp": time.time(), "elapsed_s": time.time() - float(os.environ["START_TIME"]), "training_started": False}
tmp = path + ".tmp"
open(tmp, "w").write(json.dumps(data, indent=2) + "\n")
os.replace(tmp, path)
PY2
        sleep 30
    done
}
heartbeat &
HEARTBEAT_PID=$!
cleanup() {
    kill "$HEARTBEAT_PID" 2>/dev/null
    wait "$HEARTBEAT_PID" 2>/dev/null
    rmdir "$LOCK" 2>/dev/null
}
trap cleanup EXIT INT TERM

export PYTHONPATH="$REPO/scripts:$REPO/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
CANARY_DIR="$RUN_ROOT/evaluations/artifact_canary"
FORMAL_DIR="$RUN_ROOT/evaluations/teacher_baseline"
mkdir -p "$CANARY_DIR" "$FORMAL_DIR"
: > "$RESULTS"
: > "$CANARY_RESULTS"

record_case() {
    local case_name="$1" start_time="$2" end_time="$3" rc="$4" output="$5"
    "$PY" - "$case_name" "$start_time" "$end_time" "$rc" "$output" "$RESULTS" <<'PY2'
import json, sys
case_name, start_time, end_time, rc, output, results = sys.argv[1:]
data = None
parseable = False
try:
    with open(output) as stream:
        data = json.load(stream)
    parseable = isinstance(data, dict)
except Exception:
    pass
valid = bool(int(rc) == 0 and parseable and data.get("status") == "PASS" and data.get("result_complete") is True and data.get("case") == case_name and data.get("policy") == "teacher")
record = {"case": case_name, "start_time": start_time, "end_time": end_time, "return_code": int(rc), "output_path": output, "output_exists": __import__("os").path.isfile(output), "json_parseable": parseable, "status": data.get("status") if data else None, "result_complete": data.get("result_complete") if data else False, "valid": valid}
with open(results, "a") as stream:
    stream.write(json.dumps(record, sort_keys=True) + "\n")
PY2
}

canary_output="$CANARY_DIR/stand.json"
write_status ARTIFACT_CANARY RUNNING "planned=1 attempted=0 valid=0"
canary_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
set +e
timeout 180s env CUDA_VISIBLE_DEVICES=0 "$PY" "$EVAL" --policy teacher --case stand --output "$canary_output" --num-envs 4 --duration 1.5 >>"$LOG" 2>&1
canary_rc=$?
set -e
canary_end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
RESULTS="$CANARY_RESULTS" record_case stand "$canary_start" "$canary_end" "$canary_rc" "$canary_output"
set +e
"$PY" - "$canary_output" "$canary_rc" <<'PY2'
import json, sys
path, rc = sys.argv[1:]
try:
    data = json.load(open(path))
    required = ("status", "result_complete", "launch_cwd", "runtime_cwd", "resolved_output_path", "actual_mean", "effective_command_min", "effective_command_max")
    ok = int(rc) == 0 and data.get("status") == "PASS" and data.get("result_complete") is True and all(key in data for key in required) and data["resolved_output_path"] == path and not str(data["resolved_output_path"]).startswith("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/runs/")
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY2
canary_check_rc=$?
set -e
if [ "$canary_check_rc" -ne 0 ]; then
    write_status ARTIFACT_CANARY FAILED "canary_rc=$canary_rc; valid=0; formal_cases_not_started"
    exit 40
fi
write_status ARTIFACT_CANARY PASS "canary_rc=0; valid=1; formal_cases_authorized"
: > "$RESULTS"

valid_count=0
attempted_count=0
write_status TEACHER_CASES RUNNING "planned=9 attempted=0 valid=0"
for case_name in "${CASES[@]}"; do
    output="$FORMAL_DIR/$case_name.json"
    start_time=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    set +e
timeout 180s env CUDA_VISIBLE_DEVICES=0 "$PY" "$EVAL" --policy teacher --case "$case_name" --output "$output" --num-envs 4 --duration 10.0 >>"$LOG" 2>&1
    rc=$?
    set -e
    end_time=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    record_case "$case_name" "$start_time" "$end_time" "$rc" "$output"
    attempted_count=$((attempted_count + 1))
    valid_now=$($PY - "$case_name" "$output" "$rc" <<'PY2'
import json, sys
case_name, output, rc = sys.argv[1:]
try:
    data = json.load(open(output))
    ok = int(rc) == 0 and data.get("status") == "PASS" and data.get("result_complete") is True and data.get("policy") == "teacher" and data.get("case") == case_name
except Exception:
    ok = False
print(1 if ok else 0)
PY2
)
    valid_count=$((valid_count + valid_now))
    write_status TEACHER_CASES RUNNING "planned=9 attempted=$attempted_count valid=$valid_count"
done

set +e
"$PY" "$AUDIT" --input-dir "$FORMAL_DIR" --output "$RUN_ROOT/teacher_baseline_manifest.json" --process-results "$RESULTS" >>"$LOG" 2>&1
audit_rc=$?
set -e
if [ "$audit_rc" -eq 0 ]; then
    final_classification=TEACHER_BASELINE_COMPLETE
else
    if [ "$valid_count" -eq 0 ]; then final_classification=TEACHER_EVALUATION_NO_VALID_RESULTS; else final_classification=PARTIAL_TEACHER_EVALUATION; fi
fi
STATUS_PATH="$STATUS" MANIFEST_PATH="$RUN_ROOT/teacher_baseline_manifest.json" FINAL_CLASSIFICATION="$final_classification" "$PY" - <<'PY2'
import json, os
from cp1_14v_artifact_contract import atomic_write_json
status_path = os.environ["STATUS_PATH"]
manifest = json.load(open(os.environ["MANIFEST_PATH"]))
status = {
    "phase": "TEACHER_CASES", "classification": os.environ["FINAL_CLASSIFICATION"],
    "training_started": False, "cases_planned": manifest["cases_planned"],
    "cases_attempted": manifest["cases_attempted"], "case_processes_exited": manifest["case_processes_exited"],
    "case_processes_rc0": manifest["case_processes_rc0"], "case_output_files_present": manifest["case_output_files_present"],
    "case_json_parseable": manifest["case_json_parseable"], "case_result_complete": manifest["case_result_complete"],
    "valid_cases": manifest["valid_cases"], "completed": manifest["completed"],
    "result_complete": f'{manifest["result_complete_count"]}/{manifest["cases_planned"]}',
}
atomic_write_json(status_path, status)
PY2
if [ "$audit_rc" -ne 0 ]; then exit 50; fi
