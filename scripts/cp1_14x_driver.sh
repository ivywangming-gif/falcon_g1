#!/usr/bin/env bash
set -u -o pipefail
RUN_ROOT=$(realpath -m "$1")
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
EVAL="$REPO/scripts/cp1_14_case_eval.py"
CHECKPOINT="$REPO/runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"
CHECKPOINT_SHA=c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5
ONNX_SHA=8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0
STATUS="$RUN_ROOT/status.json"; HEARTBEAT="$RUN_ROOT/heartbeat.json"; LOG="$RUN_ROOT/campaign.log"; START=$(date +%s); LOCK="$RUN_ROOT/campaign.lock"
CASES=(stand vx_pos_0.1 vx_neg_0.1 yaw_pos_0.1 yaw_neg_0.1 vx_pos_0.2 vx_neg_0.2 yaw_pos_0.2 yaw_neg_0.2)
export PYTHONPATH="$REPO/scripts:$REPO/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
mkdir "$LOCK" 2>/dev/null || exit 30
write_status(){ STATUS_PATH="$STATUS" "$PY" - "$1" "$2" "$3" <<'PY2'
import json,os,sys,time
from cp1_14v_artifact_contract import atomic_write_json
atomic_write_json(os.environ['STATUS_PATH'],{'stage':sys.argv[1],'status':sys.argv[2],'detail':sys.argv[3],'training_started':False,'overnight_started':False,'updated_at':time.time()})
PY2
}
heartbeat(){ while true; do HEARTBEAT_PATH="$HEARTBEAT" START_TIME="$START" "$PY" - <<'PY2'
import json,os,time
from cp1_14v_artifact_contract import atomic_write_json
atomic_write_json(os.environ['HEARTBEAT_PATH'],{'pid':os.getppid(),'timestamp':time.time(),'elapsed_s':time.time()-float(os.environ['START_TIME']),'training_started':False})
PY2
sleep 30; done; }
heartbeat & HPID=$!
cleanup(){ kill "$HPID" 2>/dev/null; wait "$HPID" 2>/dev/null; rmdir "$LOCK" 2>/dev/null; }
trap cleanup EXIT INT TERM
CONFIG_SHA=$($PY -c 'import json; print(json.load(open("'$RUN_ROOT'/paired_protocol.json"))["config_sha"])')
mkdir -p "$RUN_ROOT/canary/teacher" "$RUN_ROOT/canary/student" "$RUN_ROOT/teacher" "$RUN_ROOT/student"
: > "$RUN_ROOT/teacher_process_results.jsonl"; : > "$RUN_ROOT/student_process_results.jsonl"; : > "$RUN_ROOT/canary_process_results.jsonl"
record(){ local policy="$1" case_name="$2" pair_id="$3" start="$4" end="$5" rc="$6" output="$7" records="$8"; "$PY" - "$policy" "$case_name" "$pair_id" "$start" "$end" "$rc" "$output" "$records" <<'PY2'
import json,os,sys
policy,case,pair,start,end,rc,out,records=sys.argv[1:]
data=None
try: data=json.load(open(out))
except Exception: pass
row={'policy':policy,'case':case,'pair_id':pair,'start_time':start,'end_time':end,'return_code':int(rc),'output_path':out,'output_exists':os.path.isfile(out),'json_parseable':isinstance(data,dict),'status':data.get('status') if data else None,'result_complete':data.get('result_complete',False) if data else False}
with open(records,'a') as f: f.write(json.dumps(row,sort_keys=True)+'\n')
PY2
}
run_case(){ local policy="$1" case_name="$2" duration="$3" output="$4" records="$5"; local pair_id="cp1_14x_$case_name"; local start=$(date -u +%Y-%m-%dT%H:%M:%SZ); local cmd=(timeout 180s env CUDA_VISIBLE_DEVICES=0 "$PY" "$EVAL" --policy "$policy" --case "$case_name" --output "$output" --num-envs 4 --duration "$duration" --seed 35 --pair-id "$pair_id" --config-sha "$CONFIG_SHA"); if [ "$policy" = student ]; then cmd+=(--checkpoint "$CHECKPOINT"); fi; "${cmd[@]}" >>"$LOG" 2>&1; local rc=$?; local end=$(date -u +%Y-%m-%dT%H:%M:%SZ); record "$policy" "$case_name" "$pair_id" "$start" "$end" "$rc" "$output" "$records"; return "$rc"; }
write_status CANARY RUNNING "teacher/student vx_pos_0.1"
set +e
run_case teacher vx_pos_0.1 1.5 "$RUN_ROOT/canary/teacher/vx_pos_0.1.json" "$RUN_ROOT/canary_process_results.jsonl"; teacher_canary_rc=$?
run_case student vx_pos_0.1 1.5 "$RUN_ROOT/canary/student/vx_pos_0.1.json" "$RUN_ROOT/canary_process_results.jsonl"; student_canary_rc=$?
set +e
"$PY" - "$RUN_ROOT/canary/teacher/vx_pos_0.1.json" "$RUN_ROOT/canary/student/vx_pos_0.1.json" "$teacher_canary_rc" "$student_canary_rc" "$CHECKPOINT" "$CHECKPOINT_SHA" "$ONNX_SHA" "$CONFIG_SHA" <<'PY2'
import json,math,sys
tp,sp,trc,src,checkpoint,checkpoint_sha,onnx_sha,config_sha=sys.argv[1:]
try:
 t=json.load(open(tp)); s=json.load(open(sp)); exact=lambda d: all(abs(x-y)<1e-6 for x,y in zip(d['effective_command_min'],[.1,0,0])) and all(abs(x-y)<1e-6 for x,y in zip(d['effective_command_max'],[.1,0,0]))
 ok=int(trc)==int(src)==0 and t['result_complete'] and s['result_complete'] and t['policy_role']=='OFFICIAL_TEACHER' and t['evaluated_checkpoint'] is None and t['teacher_obs_dim']==575 and s['policy_role']=='STUDENT_LOWER' and s['evaluated_checkpoint']==checkpoint and s['evaluated_checkpoint_sha256']==checkpoint_sha and s['student_obs_dim']==581 and s['upper_obs_dim']==575 and t['onnx_sha256']==s['onnx_sha256']==onnx_sha and t['config_sha256']==s['config_sha256']==config_sha and exact(t) and exact(s) and t['mode_min']==t['mode_max']==s['mode_min']==s['mode_max']==1 and t['tapping_min']==t['tapping_max']==s['tapping_min']==s['tapping_max']==1 and math.isfinite(s['lower_action_delta_max']) and s['lower_action_delta_max']>1e-8 and s['upper_action_delta_max']<1e-6 and not any((t['force_enabled'],t['box_used'],s['force_enabled'],s['box_used']))
except Exception: ok=False
raise SystemExit(0 if ok else 1)
PY2
canary_check_rc=$?
if [ "$canary_check_rc" -ne 0 ]; then write_status CANARY FAILED "teacher_rc=$teacher_canary_rc student_rc=$student_canary_rc"; exit 40; fi
write_status CANARY PASS "paired artifacts and routing valid"
attempted=0
for case_name in "${CASES[@]}"; do
 write_status FORMAL RUNNING "pair=$case_name attempted=$attempted/18"
 set +e
 run_case teacher "$case_name" 10.0 "$RUN_ROOT/teacher/$case_name.json" "$RUN_ROOT/teacher_process_results.jsonl"; trc=$?
 run_case student "$case_name" 10.0 "$RUN_ROOT/student/$case_name.json" "$RUN_ROOT/student_process_results.jsonl"; src=$?
 attempted=$((attempted+2))
done
set +e
"$PY" "$REPO/scripts/cp1_14x_manifest.py" --policy teacher --input-dir "$RUN_ROOT/teacher" --process-results "$RUN_ROOT/teacher_process_results.jsonl" --output "$RUN_ROOT/teacher_manifest.json" --config-sha "$CONFIG_SHA" >>"$LOG" 2>&1; tmrc=$?
"$PY" "$REPO/scripts/cp1_14x_manifest.py" --policy student --input-dir "$RUN_ROOT/student" --process-results "$RUN_ROOT/student_process_results.jsonl" --output "$RUN_ROOT/student_manifest.json" --checkpoint-sha "$CHECKPOINT_SHA" --config-sha "$CONFIG_SHA" >>"$LOG" 2>&1; smrc=$?
"$PY" "$REPO/scripts/cp1_14x_compare.py" --teacher-dir "$RUN_ROOT/teacher" --student-dir "$RUN_ROOT/student" --run-root "$RUN_ROOT" >>"$LOG" 2>&1; crc=$?
STATUS_PATH="$STATUS" ROOT="$RUN_ROOT" TMRC="$tmrc" SMRC="$smrc" CRC="$crc" "$PY" - <<'PY2'
import json,os
from cp1_14v_artifact_contract import atomic_write_json
root=os.environ['ROOT']; t=json.load(open(root+'/teacher_manifest.json')); s=json.load(open(root+'/student_manifest.json')); p=json.load(open(root+'/pair_manifest.json')) if os.path.isfile(root+'/pair_manifest.json') else {'valid_pairs':0}; ok=int(os.environ['TMRC'])==int(os.environ['SMRC'])==int(os.environ['CRC'])==0 and t['valid_cases']==s['valid_cases']==p['valid_pairs']==9
atomic_write_json(os.environ['STATUS_PATH'],{'stage':'COMPLETE' if ok else 'FAILED','status':'COMPLETED' if ok else 'FAILED','policies_planned':2,'cases_planned':9,'processes_attempted':18,'processes_rc0':t['processes_rc0']+s['processes_rc0'],'outputs_present':t['outputs_present']+s['outputs_present'],'JSON_parseable':t['JSON_parseable']+s['JSON_parseable'],'result_complete':t['result_complete']+s['result_complete'],'valid_teacher_cases':t['valid_cases'],'valid_student_cases':s['valid_cases'],'valid_pairs':p['valid_pairs'],'policy_behavior_conclusion':'AVAILABLE' if ok else 'UNAVAILABLE','canary_pass':True,'training_started':False,'overnight_started':False})
raise SystemExit(0 if ok else 1)
PY2
