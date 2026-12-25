#!/usr/bin/env bash
set -u -o pipefail
RUN_ROOT=$(realpath -m "$1")
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
WORKER="$REPO/scripts/cp1_14_train_worker.py"
EVAL="$REPO/scripts/cp1_14_case_eval.py"
MANIFEST="$REPO/scripts/cp1_14x_manifest.py"
COMPARE="$REPO/scripts/cp1_14x_compare.py"
GATE="$REPO/scripts/cp1_14y1_gate.py"
CASES=(stand vx_pos_0.1 vx_neg_0.1 yaw_pos_0.1 yaw_neg_0.1 vx_pos_0.2 vx_neg_0.2 yaw_pos_0.2 yaw_neg_0.2)
MODEL100="$REPO/runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"
MODEL100_SHA=c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5
TEACHER_ROOT="$REPO/runs/cp1_14x_canonical_student_eval_20260803_095721"
ONNX="/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA=8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0
STATUS="$RUN_ROOT/status.json"; HEARTBEAT="$RUN_ROOT/heartbeat.json"; LOG="$RUN_ROOT/campaign.log"; MEMORY="$RUN_ROOT/memory.jsonl"; LOCK="$RUN_ROOT/campaign.lock"
START=$(date +%s); DRIVER_PID=$$
mkdir -p "$RUN_ROOT" "$RUN_ROOT/checkpoints" "$RUN_ROOT/evaluations" "$RUN_ROOT/worker_results"
mkdir "$LOCK" 2>/dev/null || exit 30
export PYTHONPATH="$REPO/scripts:$REPO/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
write_status(){ STATUS_PATH="$STATUS" "$PY" - "$1" "$2" "$3" <<'PY'
import json,os,sys,time
p=os.environ['STATUS_PATH']; d={'stage':sys.argv[1],'status':sys.argv[2],'detail':sys.argv[3],'training_started':True,'formal_training_started':True,'overnight_started':False,'updated_at':time.time()}; t=p+'.tmp'; open(t,'w').write(json.dumps(d,indent=2,sort_keys=True)+'\n'); os.replace(t,p)
PY
}
heartbeat(){ while true; do HEARTBEAT_PATH="$HEARTBEAT" MEMORY_PATH="$MEMORY" START_TIME="$START" DRIVER_PID="$DRIVER_PID" "$PY" - <<'PY'
import json,os,subprocess,time
p=os.environ['HEARTBEAT_PATH']; m=os.environ['MEMORY_PATH']
try: gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True,stderr=subprocess.DEVNULL).strip()
except Exception: gpu=''
d={'driver_pid':int(os.environ['DRIVER_PID']),'timestamp':time.time(),'elapsed_s':time.time()-float(os.environ['START_TIME']),'gpu_compute':gpu}; t=p+'.tmp'; open(t,'w').write(json.dumps(d,indent=2,sort_keys=True)+'\n'); os.replace(t,p); open(m,'a').write(json.dumps(d)+'\n')
PY
sleep 30; done; }
cleanup(){ if [[ -n "${HPID:-}" ]]; then kill "$HPID" 2>/dev/null; wait "$HPID" 2>/dev/null; fi; rmdir "$LOCK" 2>/dev/null; }
trap cleanup EXIT INT TERM
heartbeat & HPID=$!
write_status TRAIN_TO_150 RUNNING "resume model100; num_envs=2048; target=150"
run_train(){ local stage="$1" updates="$2" checkpoint="$3" envs="$4"; mkdir -p "$RUN_ROOT/$stage"; local cmd=(timeout 27000s env CUDA_VISIBLE_DEVICES=0 "$PY" "$WORKER" --run-root "$RUN_ROOT" --stage "$stage" --num-envs "$envs" --updates "$updates" --checkpoint-interval 25); [[ -n "$checkpoint" ]] && cmd+=(--checkpoint "$checkpoint"); "${cmd[@]}" >> "$LOG" 2>&1; local rc=$?; [[ -f "$RUN_ROOT/$stage/worker_result.json" ]] && cp "$RUN_ROOT/$stage/worker_result.json" "$RUN_ROOT/worker_results/$stage.json"; return "$rc"; }
run_gate(){ local update="$1" checkpoint="$2"; local root="$RUN_ROOT/evaluations/update_$update"; mkdir -p "$root/student"; : > "$root/student_process_results.jsonl"; cp "$TEACHER_ROOT"/teacher/*.json "$root/teacher/" 2>/dev/null || { mkdir -p "$root/teacher"; cp "$TEACHER_ROOT"/teacher/*.json "$root/teacher/"; }; cp "$TEACHER_ROOT"/teacher_manifest.json "$root/teacher_manifest.json"; cp "$TEACHER_ROOT"/paired_protocol.json "$root/paired_protocol.json"; local config_sha; config_sha=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config_sha"])' "$TEACHER_ROOT/paired_protocol.json"); for case_name in "${CASES[@]}"; do local out="$root/student/$case_name.json"; timeout 180s env CUDA_VISIBLE_DEVICES=0 "$PY" "$EVAL" --policy student --case "$case_name" --output "$out" --checkpoint "$checkpoint" --num-envs 4 --duration 10.0 --seed 35 --pair-id "cp1_14x_$case_name" --config-sha "$config_sha" >> "$LOG" 2>&1 || return 1; "$PY" - "$case_name" "$out" "$root/student_process_results.jsonl" <<'PY'
import json,sys
case,out,record=sys.argv[1:]; d=json.load(open(out)); open(record,'a').write(json.dumps({'policy':'student','case':case,'pair_id':'cp1_14x_'+case,'return_code':0,'output_path':out,'output_exists':True,'json_parseable':True,'status':d.get('status'),'result_complete':d.get('result_complete',False)})+'\n')
PY
done; "$PY" "$MANIFEST" --policy student --input-dir "$root/student" --process-results "$root/student_process_results.jsonl" --output "$root/student_manifest.json" --checkpoint-sha "$(sha256sum "$checkpoint" | cut -d' ' -f1)" --config-sha "$config_sha" >> "$LOG" 2>&1 || return 1; compare_rc=0; "$PY" "$COMPARE" --teacher-dir "$root/teacher" --student-dir "$root/student" --run-root "$root" >> "$LOG" 2>&1 || compare_rc=$?; echo "update=$update compare_rc=$compare_rc" >> "$LOG"; "$PY" "$GATE" --run-root "$root" --update "$update" --checkpoint "$checkpoint" --teacher-dir "$root/teacher" --student-dir "$root/student" >> "$LOG" 2>&1 || return 1; return 0; }
previous="$MODEL100"; previous_update=100
for update in 150 200 250 300; do stage="train_to_$update"; write_status "$stage" RUNNING "from_update=$previous_update target=$update envs=2048"; delta=$((update-previous_update)); if ! run_train "$stage" "$delta" "$previous" 2048; then if grep -Eiq 'out of memory|CUDA error.*memory|CUBLAS_STATUS_ALLOC_FAILED|OutOfMemoryError' "$LOG" "$RUN_ROOT/$stage/worker_result.json" 2>/dev/null; then write_status "$stage" OOM_FALLBACK "2048 CUDA OOM; retrying authorized 1024 fallback"; if ! run_train "${stage}_1024" "$delta" "$previous" 1024; then write_status "$stage" FAILED "2048 and authorized 1024 fallback failed"; exit 41; fi; stage="${stage}_1024"; else write_status "$stage" FAILED "worker failed; no fallback authorized"; exit 40; fi; fi; checkpoint="$RUN_ROOT/$stage/model_$update.pt"; [[ -f "$checkpoint" ]] || { write_status "$stage" FAILED "missing checkpoint $checkpoint"; exit 42; }; cp "$checkpoint" "$RUN_ROOT/checkpoints/model_$update.pt"; checkpoint="$RUN_ROOT/checkpoints/model_$update.pt"; write_status "EVAL_$update" RUNNING "9 student cases; canonical teacher reused; checkpoint=$update"; if ! run_gate "$update" "$checkpoint"; then write_status "EVAL_$update" FAILED "canonical evaluator or gate failed"; exit 43; fi; cp "$RUN_ROOT/evaluations/update_$update/progress_report.json" "$RUN_ROOT/progress_update_$update.json"; previous="$checkpoint"; previous_update=$update; done
# update300 is the only transition point into Y2; the decision is frozen before any resume.
"$PY" "$REPO/scripts/cp1_14y1_decide.py" --campaign-root "$RUN_ROOT" --teacher-dir "$RUN_ROOT/evaluations/teacher" --update 300 >> "$LOG" 2>&1
DECIDE_RC=$?
if [[ "$DECIDE_RC" -eq 10 ]]; then
  write_status AUTOSCALE_GATE COMPLETED "bounded campaign stopped by frozen gate; no Y2"
  "$PY" "$REPO/scripts/cp1_14y1_decide.py" --campaign-root "$RUN_ROOT" --teacher-dir "$RUN_ROOT/evaluations/teacher" --update 300 --finalize >> "$LOG" 2>&1
  exit 0
fi
if [[ "$DECIDE_RC" -ne 0 ]]; then write_status AUTOSCALE_GATE FAILED "autoscale decision failed"; exit 44; fi
AUTO=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["auto_scale_authorized"])' "$RUN_ROOT/autoscale_decision.json")
if [[ "$AUTO" != "True" ]]; then
  write_status AUTOSCALE_GATE COMPLETED "AUTO_SCALE_AUTHORIZED=NO; stopped at update300"
  "$PY" "$REPO/scripts/cp1_14y1_decide.py" --campaign-root "$RUN_ROOT" --teacher-dir "$RUN_ROOT/evaluations/teacher" --update 300 --finalize >> "$LOG" 2>&1
  exit 0
fi
Y2_START=$(date +%s)
previous="$RUN_ROOT/checkpoints/model_300.pt"; previous_update=300
for update in 500 750 1000; do
  elapsed=$(( $(date +%s) - Y2_START )); remaining=$((27000 - elapsed)); if [[ "$remaining" -le 0 ]]; then write_status TIME_LIMIT_COMPLETE COMPLETED "Y2 wall-clock limit reached before update=$update"; break; fi
  stage="train_to_$update"; write_status "$stage" RUNNING "Y2 from_update=$previous_update target=$update envs=2048"; delta=$((update-previous_update));
  cmd=(timeout "${remaining}s" env CUDA_VISIBLE_DEVICES=0 "$PY" "$WORKER" --run-root "$RUN_ROOT" --stage "$stage" --num-envs 2048 --updates "$delta" --checkpoint-interval 50 --checkpoint "$previous"); "${cmd[@]}" >> "$LOG" 2>&1; rc=$?; [[ -f "$RUN_ROOT/$stage/worker_result.json" ]] && cp "$RUN_ROOT/$stage/worker_result.json" "$RUN_ROOT/worker_results/$stage.json"; if [[ "$rc" -ne 0 ]]; then write_status "$stage" FAILED "Y2 worker failed; no automatic repair"; break; fi
  checkpoint="$RUN_ROOT/$stage/model_$update.pt"; if [[ ! -f "$checkpoint" ]]; then write_status "$stage" FAILED "missing Y2 checkpoint"; break; fi; cp "$checkpoint" "$RUN_ROOT/checkpoints/model_$update.pt"; checkpoint="$RUN_ROOT/checkpoints/model_$update.pt"; write_status "EVAL_$update" RUNNING "Y2 canonical student cases"; if ! run_gate "$update" "$checkpoint"; then write_status "EVAL_$update" FAILED "Y2 evaluator/gate failed"; break; fi; cp "$RUN_ROOT/evaluations/update_$update/progress_report.json" "$RUN_ROOT/progress_update_$update.json"; previous="$checkpoint"; previous_update=$update; "$PY" "$REPO/scripts/cp1_14y1_decide.py" --campaign-root "$RUN_ROOT" --teacher-dir "$RUN_ROOT/evaluations/teacher" --update "$update" >> "$LOG" 2>&1; y2_decide=$?; if [[ "$y2_decide" -ne 0 ]]; then write_status Y2_EARLY_STOP EARLY_STOPPED "frozen Y2 gate stopped at update=$update"; break; fi
done
write_status AUTOSCALE_GATE COMPLETED "bounded/autoscale campaign complete; best checkpoint selection frozen"
"$PY" "$REPO/scripts/cp1_14y1_decide.py" --campaign-root "$RUN_ROOT" --teacher-dir "$RUN_ROOT/evaluations/teacher" --update 300 --finalize >> "$LOG" 2>&1
