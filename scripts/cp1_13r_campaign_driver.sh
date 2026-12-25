#!/usr/bin/env bash
set -u -o pipefail
RUN_ROOT="$1"
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
WORKER="$REPO/scripts/cp1_13r_train_worker.py"
GATE="$REPO/scripts/cp1_13r_gate.py"
EVAL="$REPO/scripts/cp1_13r_case_eval.py"
STATUS="$RUN_ROOT/status.json"
HEARTBEAT="$RUN_ROOT/heartbeat.json"
CAMPAIGN_LOG="$RUN_ROOT/campaign.log"
START_EPOCH=$(date +%s)
LOCK="$RUN_ROOT/campaign.lock"
mkdir "$LOCK" 2>/dev/null || { echo "LOCK_EXISTS" >&2; exit 30; }
write_status() {
  local phase="$1" classification="$2" detail="${3:-}"
  STATUS_PATH="$STATUS" python - "$phase" "$classification" "$detail" <<'PY'
import json,sys,time,os
phase,classification,detail=sys.argv[1:]
p=os.environ["STATUS_PATH"]
obj={"phase":phase,"classification":classification,"detail":detail,"training_started":True,"updated_at":time.time()}
t=p+".tmp"; open(t,"w").write(json.dumps(obj,indent=2)+"\n"); os.replace(t,p)
PY
}
heartbeat_loop() {
  while true; do
    python - "$HEARTBEAT" "$START_EPOCH" <<'PY'
import json,sys,time,os
p,start=sys.argv[1:]
obj={"pid":os.getpid(),"timestamp":time.time(),"elapsed_s":time.time()-float(start),"gpu":"cuda:0"}
t=p+".tmp"; open(t,"w").write(json.dumps(obj,indent=2)+"\n"); os.replace(t,p)
PY
    sleep 30
  done
}
heartbeat_loop & HEART_PID=$!
cleanup() { kill "$HEART_PID" 2>/dev/null || true; rm -rf "$LOCK" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
write_status PREFLIGHT TRAINING_STACK_COMPLETE "pipeline launched"
run_worker() {
  local stage="$1" envs="$2" updates="$3" ckpt="${4:-}"
  local stage_root="$RUN_ROOT/$stage"
  mkdir -p "$stage_root"
  write_status "$stage" RUNNING "num_envs=$envs updates=$updates"
  local cmd=(timeout 27000s env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO/scripts:$REPO/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON" "$PY" "$WORKER" --run-root "$RUN_ROOT" --stage "$stage" --num-envs "$envs" --updates "$updates")
  if [[ -n "$ckpt" ]]; then cmd+=(--checkpoint "$ckpt"); fi
  "${cmd[@]}" >> "$CAMPAIGN_LOG" 2>&1 || true
  if [[ -f "$stage_root/worker_result.json" ]] && python - "$stage_root/worker_result.json" <<'PY'
import json,sys
try: raise SystemExit(0 if json.load(open(sys.argv[1])).get("completed") else 1)
except Exception: raise SystemExit(1)
PY
  then
    write_status "$stage" PASS "completed"
    return 0
  fi
  local err="$(cat "$stage_root/worker_result.json" 2>/dev/null || true)"
  write_status "$stage" FAIL "$err"
  return 1
}
run_worker smoke 64 2 || exit 10
if run_worker capacity_2048 2048 2; then
  CAPACITY=2048
else
  if grep -Eiq 'out of memory|CUDA error.*memory|CUBLAS_STATUS_ALLOC_FAILED' "$RUN_ROOT/capacity_2048/worker_result.json" 2>/dev/null; then
    run_worker capacity_1024 1024 2 || exit 11
    CAPACITY=1024
  else
    exit 12
  fi
fi
run_worker formal "$CAPACITY" 100 || exit 20
FORMAL_CKPT="$RUN_ROOT/formal/model_100.pt"
[[ -f "$FORMAL_CKPT" ]] || { write_status formal FAIL "missing model_100.pt"; exit 21; }
write_status gate RUNNING "9 case isolated deterministic evaluation"
"$PY" "$GATE" --formal-root "$RUN_ROOT/formal" --eval-script "$EVAL" --output "$RUN_ROOT/gate_status.json" >> "$CAMPAIGN_LOG" 2>&1 || true
if ! python - "$RUN_ROOT/gate_status.json" <<'PY'
import json,sys
try: raise SystemExit(0 if json.load(open(sys.argv[1])).get("gate_pass") else 1)
except Exception: raise SystemExit(1)
PY
then
  write_status gate FRESH_FALCON_100_NO_CLEAR_LEARNING "gate failed; overnight not started"
  exit 0
fi
write_status gate FRESH_FALCON_100_PROMISING "gate passed"
run_worker overnight "$CAPACITY" 1400 "$FORMAL_CKPT" || exit 40
write_status overnight FRESH_FALCON_OVERNIGHT_PROMISING "completed"
exit 0
