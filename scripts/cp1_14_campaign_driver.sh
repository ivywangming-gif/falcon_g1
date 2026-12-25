#!/usr/bin/env bash
set -u -o pipefail
RUN_ROOT="$1"
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
WORKER="$REPO/scripts/cp1_14_train_worker.py"
EVAL="$REPO/scripts/cp1_14_case_eval.py"
GATE="$REPO/scripts/cp1_14_gate.py"
STATUS="$RUN_ROOT/status.json"; HEARTBEAT="$RUN_ROOT/heartbeat.json"; LOG="$RUN_ROOT/campaign.log"; MEMORY="$RUN_ROOT/memory.jsonl"
START=$(date +%s); LOCK="$RUN_ROOT/campaign.lock"; mkdir "$LOCK" 2>/dev/null || exit 30
write_status() { STATUS_PATH="$STATUS" python - "$1" "$2" "${3:-}" <<'PY'
import json,os,sys,time
p=os.environ['STATUS_PATH']; o={'phase':sys.argv[1],'classification':sys.argv[2],'detail':sys.argv[3],'training_started':True,'updated_at':time.time()}; t=p+'.tmp'; open(t,'w').write(json.dumps(o,indent=2)+'\n'); os.replace(t,p)
PY
}
write_failure_status() { STATUS_PATH="$STATUS" python - "$1" "$2" "$3" "$4" <<'PY'
import json,os,sys,time
p=os.environ['STATUS_PATH']; stage,rc,path,detail=sys.argv[1:]; o={'phase':stage.upper(),'classification':'FAILED','detail':detail,'reason':f'WORKER_EXIT_{rc}','worker_result_path':path,'training_process_alive':False,'training_started':True,'updated_at':time.time()}; t=p+'.tmp'; open(t,'w').write(json.dumps(o,indent=2)+'\n'); os.replace(t,p)
PY
}
heartbeat() { while true; do python - "$HEARTBEAT" "$START" "$MEMORY" <<'PY'
import json,os,subprocess,sys,time
p,start,memory=sys.argv[1:]; gpu='';
try: gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True,stderr=subprocess.DEVNULL).strip()
except Exception: pass
o={'pid':os.getpid(),'timestamp':time.time(),'elapsed_s':time.time()-float(start),'gpu':gpu}; t=p+'.tmp'; open(t,'w').write(json.dumps(o,indent=2)+'\n'); os.replace(t,p); open(memory,'a').write(json.dumps(o)+'\n')
PY
sleep 30; done; }
heartbeat & HPID=$!
cleanup(){ kill "$HPID" 2>/dev/null; wait "$HPID" 2>/dev/null; rm -rf "$LOCK" 2>/dev/null; }
trap cleanup EXIT INT TERM
export PYTHONPATH="$REPO/scripts:$REPO/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
CASES=(stand vx_pos_0.1 vx_neg_0.1 yaw_pos_0.1 yaw_neg_0.1 vx_pos_0.2 vx_neg_0.2 yaw_pos_0.2 yaw_neg_0.2)
run_eval_set(){ local policy="$1" checkpoint="$2" outdir="$3"; mkdir -p "$outdir"; write_status "$policy" RUNNING "9-case 4-env 10s isolated evaluation"; for case in "${CASES[@]}"; do local out="$outdir/$case.json"; set +e; timeout 180s env CUDA_VISIBLE_DEVICES=0 "$PY" "$EVAL" --policy "$policy" --case "$case" --output "$out" --checkpoint "$checkpoint" --num-envs 4 --duration 10.0 >> "$LOG" 2>&1; local rc=$?; set -e; [[ "$rc" -eq 0 ]] || return 1; [[ -f "$out" ]] || return 1; done; return 0; }
run_worker(){ local stage="$1" envs="$2" updates="$3" checkpoint="${4:-}"; mkdir -p "$RUN_ROOT/$stage"; write_status "$stage" RUNNING "num_envs=$envs updates=$updates"; local cmd=(timeout 27000s env CUDA_VISIBLE_DEVICES=0 "$PY" "$WORKER" --run-root "$RUN_ROOT" --stage "$stage" --num-envs "$envs" --updates "$updates" --checkpoint-interval 10); [[ -n "$checkpoint" ]] && cmd+=(--checkpoint "$checkpoint"); local rc=0; "${cmd[@]}" >> "$LOG" 2>&1 || rc=$?; local result="$RUN_ROOT/$stage/worker_result.json"; [[ -f "$result" ]] && cp "$result" "$RUN_ROOT/worker_result.json"; if [[ "$rc" -ne 0 ]]; then write_failure_status "$stage" "$rc" "$result" "worker exited before successful completion"; return "$rc"; fi; python - "$result" <<'PY'
import json,sys
try: raise SystemExit(0 if json.load(open(sys.argv[1])).get('completed') else 1)
except Exception: raise SystemExit(1)
PY
rc=$?; if [[ "$rc" -ne 0 ]]; then write_failure_status "$stage" "$rc" "$result" "worker result completed=false"; return "$rc"; fi; return 0; }
write_status PREFLIGHT NATIVE_PRECISION_STATIC_PASS "driver started"
BASELINE_OLD=/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14_native_precision_repaired_20260803_041713
BASELINE_DIR="$BASELINE_OLD/evaluations/teacher_baseline"
BASELINE_MANIFEST="$RUN_ROOT/evaluations/teacher_baseline_manifest.json"
mkdir -p "$RUN_ROOT/evaluations"
if "$PY" "$REPO/scripts/cp1_14_baseline_audit.py" --baseline-dir "$BASELINE_DIR" --old-run "$BASELINE_OLD" --output "$BASELINE_MANIFEST" >> "$LOG" 2>&1; then
    mkdir -p "$RUN_ROOT/evaluations/teacher_baseline"
    cp "$BASELINE_DIR"/*.json "$RUN_ROOT/evaluations/teacher_baseline/"
    REUSE_TEACHER_BASELINE=YES
else
    REUSE_TEACHER_BASELINE=NO
    run_eval_set teacher "" "$RUN_ROOT/evaluations/teacher_baseline" || { write_status baseline NATIVE_PRECISION_BASELINE_FAIL "teacher baseline failed"; exit 10; }
fi
write_status baseline TEACHER_BASELINE_READY "reuse_teacher_baseline=$REUSE_TEACHER_BASELINE"
run_worker smoke 64 2 || exit 20
if run_worker capacity_1024 1024 2; then CAPACITY=1024; else if grep -Eiq 'out of memory|CUDA error.*memory|CUBLAS_STATUS_ALLOC_FAILED' "$RUN_ROOT/capacity_1024/worker_result.json" 2>/dev/null; then run_worker capacity_512 512 2 || exit 31; CAPACITY=512; else exit 30; fi; fi
run_worker formal 2048 100 || exit 40
[[ -f "$RUN_ROOT/formal/model_100.pt" ]] || exit 41
run_eval_set student "$RUN_ROOT/formal/model_100.pt" "$RUN_ROOT/evaluations/student_update100" || exit 50
write_status gate RUNNING "9-case native precision update100 gate"
set +e; "$PY" "$GATE" --baseline-dir "$RUN_ROOT/evaluations/teacher_baseline" --student-dir "$RUN_ROOT/evaluations/student_update100" --output "$RUN_ROOT/evaluations/update100_gate.json" >> "$LOG" 2>&1; gate_rc=$?; set -e
if ! python - "$RUN_ROOT/evaluations/update100_gate.json" <<'PY'
import json,sys
try: raise SystemExit(0 if json.load(open(sys.argv[1])).get('gate_pass') else 1)
except Exception: raise SystemExit(1)
PY
then write_status gate NATIVE_PRECISION_100_NO_LEARNING "gate failed; no update1001"; exit 0; fi
write_status gate NATIVE_PRECISION_100_PROMISING "gate passed; authorized same-campaign resume"
run_worker overnight 2048 900 "$RUN_ROOT/formal/model_100.pt" || exit 60
write_status overnight NATIVE_PRECISION_1000_COMPLETE "no level1 unlock"
exit 0
