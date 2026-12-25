#!/usr/bin/env bash
set -Eeuo pipefail
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
WORKER=$REPO/scripts/cp1_12_command_adapter_worker.py
CHECKPOINT=$REPO/runs/falcon_cp1_12s_resume75_100_20260802_131444/formal_resume/checkpoints/update_0100.pt
OLD_ROOT=$REPO/runs/falcon_cp1_12r_cmd_adapter_100_20260802_120446
ONNX=/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx
CONTACT=$REPO/reports/cp1_10/contact_sensor_contract.json
STATUS=$RUN_ROOT/status.json; HEART=$RUN_ROOT/heartbeat.json; LOCK=$RUN_ROOT/campaign.lock; WORKER_STATUS=""
exec 9>"$LOCK"; flock -n 9 || exit 73
atomic(){ "$PY" - "$1" "$2" <<'PYATOMIC'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads(sys.argv[2]); d['updated_unix']=time.time(); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n'); t.replace(p)
PYATOMIC
}
set_status(){ atomic "$STATUS" "{\"status\":\"$1\",\"stage\":\"$2\",\"cases_total\":41,\"cases_completed\":${3:-0},\"current_case\":\"${4:-}\",\"current_case_index\":${5:--1},\"current_attempt\":${6:-0},\"valid_result_count\":${7:-0},\"failed_case_count\":${8:-0},\"shutdown_warning_count\":${9:-0},\"checkpoint_sha256\":\"$(sha256sum "$CHECKPOINT"|awk '{print $1}')\"}"; }
heartbeat(){ "$PY" - "$HEART" "$STATUS" <<'PYHEART'
import json,sys,time
from pathlib import Path
h,s=map(Path,sys.argv[1:]); d=json.loads(s.read_text()) if s.exists() else {}; d['heartbeat_unix']=time.time(); t=h.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n'); t.replace(h)
PYHEART
}
heartbeat_loop(){ while :; do heartbeat || true; sleep 30; done; }
fail(){ local reason=$1; set_status FAILED "$2" "${3:-0}" "${4:-}" "${5:--1}" "${6:-0}" "${7:-0}" "${8:-1}" "${9:-0}"; "$PY" - "$RUN_ROOT/final_report.json" "$reason" <<'PYFAIL'
import json,sys,time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"status":"FINAL_EVALUATION_INCOMPLETE","classification":"FINAL_EVALUATION_INCOMPLETE","reason":"FINAL_EVALUATION_PENDING","failure_detail":sys.argv[2],"PROMOTION_AUTHORIZED":"NO","EXTENSION_ELIGIBLE":"NO","TRAINING_STARTED":False,"PPO_UPDATE_COUNT":0,"CHECKPOINT_CHANGED":False,"written_unix":time.time()},indent=2,sort_keys=True)+'\n')
PYFAIL
exit 1; }
trap 'rc=$?; [[ -n "${HEART_PID:-}" ]] && kill "$HEART_PID" 2>/dev/null || true; heartbeat || true; exit $rc' EXIT
trap 'exit 143' TERM INT
mkdir -p "$RUN_ROOT/cases" "$RUN_ROOT/statuses" "$RUN_ROOT/telemetry" "$RUN_ROOT/logs" "$RUN_ROOT/attempts" "$RUN_ROOT/evaluations"
EXPECTED_SHA=$(sha256sum "$CHECKPOINT"|awk '{print $1}'); [[ "$EXPECTED_SHA" == efd8118c3e657fa535c68d7cff70984aa8c1558fd708a0b992e72a10ac9a4cad ]] || fail CHECKPOINT_SHA_MISMATCH STAGE_0_PRECHECK
cp "$OLD_ROOT/official_baseline_41case.json" "$RUN_ROOT/official_baseline_41case.json"; cp "$OLD_ROOT/evaluations/update25.json" "$RUN_ROOT/evaluations/update25.json"; cp "$OLD_ROOT/evaluations/update50.json" "$RUN_ROOT/evaluations/update50.json"
cat > "$RUN_ROOT/resolved_config.json" <<EOF
{"checkpoint":"$CHECKPOINT","checkpoint_sha256":"$EXPECTED_SHA","evaluation_mode":"ONE_CASE_PER_PROCESS","num_envs":4,"duration_s":4.0,"steady_start_s":0.75,"max_attempts":2,"hard_timeout_s":90,"training_started":false}
EOF
set_status RUNNING STAGE_0_RUNTIME_SMOKE 0 "stand" 0 0 0 0 0
heartbeat_loop & HEART_PID=$!
mapfile -t CASE_ROWS < <(PYTHONPATH=src "$PY" -c 'from falcon_g1.cp1_12_command_adapter import command_cases; from pathlib import Path; seed=1212; [print(i,c.name,seed+i) for i,c in enumerate(command_cases())]')
COMMON=(--iterations 100 --cp1-10b --candidate legacy --push-probability 0 --force-probability 0 --force-n 0 --onnx "$ONNX" --contact-contract "$CONTACT" --duration-s 4.0 --exclude-prefix-s 0.75)
run_case(){ local idx=$1 name=$2 seed=$3; local target="$RUN_ROOT/cases/${idx}_${name}.json"; [[ -s "$target" ]] && "$PY" - "$target" "$EXPECTED_SHA" "$name" <<'PYVALID' && return 0
import json,sys
p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get('result_complete') and p.get('checkpoint_sha256')==sys.argv[2] and p.get('case')==sys.argv[3] else 1)
PYVALID
local attempt rc=0; for attempt in 1 2; do local ar="$RUN_ROOT/attempts/${idx}_${name}_a${attempt}"; mkdir -p "$ar"; set_status RUNNING CASE_RUNNING "$COMPLETED" "$name" "$idx" "$attempt" "$VALID" "$FAILED" "$WARN"; set +e; timeout --signal=INT --kill-after=30s 90s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode eval-single-case --output-root "$ar" --checkpoint "$CHECKPOINT" --case-name "$name" --output-json "$target" --status-json "$RUN_ROOT/statuses/${idx}_${name}.json" --mode eval --seed "$seed" --num-envs 4 --run-root "$ar/runtime" "${COMMON[@]}" >"$RUN_ROOT/logs/${idx}_${name}_a${attempt}.log" 2>&1; rc=$?; set -e
 if "$PY" - "$target" "$EXPECTED_SHA" "$name" <<'PYVALID2'
import json,sys
p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get('result_complete') and p.get('checkpoint_sha256')==sys.argv[2] and p.get('case')==sys.argv[3] else 1)
PYVALID2
 then [[ $rc -ne 0 ]] && WARN=$((WARN+1)); return 0; fi
 done; return 1; }
COMPLETED=0; VALID=0; FAILED=0; WARN=0
for row in "${CASE_ROWS[@]}"; do read -r idx name seed <<<"$row"; if ! run_case "$idx" "$name" "$seed"; then [[ "$idx" == 0 ]] && fail STAND_RUNTIME_SMOKE_FAIL STAGE_0_RUNTIME_SMOKE "$COMPLETED" "$name" "$idx" 2 "$VALID" "$FAILED" "$WARN"; FAILED=$((FAILED+1)); fail CASE_RUNTIME_FAILURE STAGE_CASES "$COMPLETED" "$name" "$idx" 2 "$VALID" "$FAILED" "$WARN"; fi; COMPLETED=$((COMPLETED+1)); VALID=$((VALID+1)); set_status RUNNING CASE_COMPLETE "$COMPLETED" "$name" "$idx" 0 "$VALID" "$FAILED" "$WARN"; done
PYTHONPATH=src "$PY" - "$RUN_ROOT" "$EXPECTED_SHA" <<'PYMERGE'
import json,sys,time
from pathlib import Path
from falcon_g1.cp1_12_command_adapter import command_cases
r=Path(sys.argv[1]); expected=sys.argv[2]; paths=list((r/'cases').glob('*.json')); rows=sorted((json.loads(p.read_text()) for p in paths),key=lambda x:x['canonical_index']); names=[c.name for c in command_cases()]
if len(rows)!=41 or [x['canonical_index'] for x in rows]!=list(range(41)) or {x['case'] for x in rows}!=set(names) or any(not x.get('result_complete') or x.get('checkpoint_sha256')!=expected for x in rows): raise SystemExit('MERGE_CONTRACT_FAIL')
out={"schema_version":"CP1_12T_MERGED_V1","status":"PASS","case_count":41,"evaluation_mode":"ONE_CASE_PER_PROCESS","checkpoint_sha256":expected,"rows":rows,"shutdown_warning_count":sum(1 for x in rows if x.get('shutdown_status') not in ('PENDING','COMPLETE')),"result_complete":True,"official_actor_hash_before":rows[0]["official_actor_hash_before"],"official_actor_hash_after":rows[0]["official_actor_hash_after"],"merged_unix":time.time()}; (r/'evaluations/update100.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
PYMERGE
mkdir -p "$RUN_ROOT/formal"; cp "$REPO/runs/falcon_cp1_12s_resume75_100_20260802_131444/formal_resume/worker_status.json" "$RUN_ROOT/formal/worker_status.json"; "$PY" "$REPO/scripts/cp1_12_finalize.py" --run-root "$RUN_ROOT"; set_status COMPLETE STAGE_COMPLETE 41 "" -1 0 41 "$FAILED" "$WARN"
