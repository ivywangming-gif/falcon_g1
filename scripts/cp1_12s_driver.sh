#!/usr/bin/env bash
set -Eeuo pipefail
REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"; RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python"; WORKER="$REPO/scripts/cp1_12_command_adapter_worker.py"
OLD_ROOT="$REPO/runs/falcon_cp1_12r_cmd_adapter_100_20260802_120446"; UPDATE75="$OLD_ROOT/formal/checkpoints/update_0075.pt"; ONNX="/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"; CONTACT="$REPO/reports/cp1_10/contact_sensor_contract.json"
STATUS="$RUN_ROOT/status.json"; HEART="$RUN_ROOT/heartbeat.json"; PEAK="$RUN_ROOT/gpu_peak.json"; LOCK="$RUN_ROOT/campaign.lock"; WORKER_STATUS=""
exec 9>"$LOCK"; flock -n 9 || exit 73
atomic(){ "$PY" - "$1" "$2" <<'PYCODE'
import json,sys,time
p=__import__('pathlib').Path(sys.argv[1]); d=json.loads(sys.argv[2]); d['updated_unix']=time.time(); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n'); t.replace(p)
PYCODE
}
status(){ atomic "$STATUS" "{\"status\":\"$1\",\"stage\":\"$2\",\"current_update\":${3:-0},\"latest_checkpoint\":\"${4:-}\",\"reason\":\"${5:-}\"}"; }
beat(){ "$PY" - "$HEART" "$STATUS" "$PEAK" "$WORKER_STATUS" <<'PYCODE'
import json,sys,time,subprocess,pathlib
h,s,p,w=map(pathlib.Path,sys.argv[1:]); d=json.loads(s.read_text()) if s.exists() else {}; ws=json.loads(w.read_text()) if w.exists() else {}; q=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True); rows=[x.strip() for x in q.stdout.splitlines() if x.strip()]; mem=0
for x in rows:
 try: mem+=float(x.split(',')[1])
 except: pass
peak=max(mem,(json.loads(p.read_text()).get('gpu_peak_memory_mib',0) if p.exists() else 0)); p.write_text(json.dumps({'gpu_peak_memory_mib':peak})+'\n'); d.update(current_update=ws.get('updates_completed',d.get('current_update',0)),worker_status=ws.get('status'),gpu_memory_mib=mem,gpu_peak_memory_mib=peak); h.write_text(json.dumps({'heartbeat_unix':time.time(),**d},indent=2)+'\n')
PYCODE
}
loop(){ while :; do beat || true; sleep 30; done; }
fail(){ status FAILED "$1" 0 "${2}"; exit "${3:-1}"; }
trap 'rc=$?; [[ -n "${HEART_PID:-}" ]] && kill "$HEART_PID" 2>/dev/null || true; beat || true; exit $rc' EXIT
trap 'exit 143' TERM INT
mkdir -p "$RUN_ROOT"; cp "$REPO/reports/cp1_12s/root_cause.json" "$RUN_ROOT/root_cause.json"; cp "$REPO/reports/cp1_12s/root_cause.md" "$RUN_ROOT/root_cause.md"
"$PY" - "$RUN_ROOT/checkpoint_audit.json" "$UPDATE75" "$OLD_ROOT/formal/checkpoints/update_0050.pt" <<'PYCODE'
import json,sys,torch,hashlib,pathlib
out,p75,p50=map(pathlib.Path,sys.argv[1:]); rows=[]
for p in (p50,p75):
 d=torch.load(p,map_location='cpu',weights_only=False); finite=all(torch.isfinite(v).all().item() for v in d['actor'].values()) and all(torch.isfinite(v).all().item() for v in d['critic'].values()); rows.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'iteration':d.get('iteration'),'keys':sorted(d.keys()),'complete_resume_contract':d.get('complete_resume_contract',False),'finite_model':finite,'runtime_not_restored_by_resume':True})
out.write_text(json.dumps({'status':'PASS' if rows[-1]['iteration']==75 and rows[-1]['complete_resume_contract'] and rows[-1]['finite_model'] else 'FAIL','update50':rows[0],'update75':rows[1]},indent=2,sort_keys=True)+'\n')
if json.loads(out.read_text())['status']!='PASS': raise SystemExit(1)
PYCODE
cp "$OLD_ROOT/official_baseline_41case.json" "$RUN_ROOT/official_baseline_41case.json"; mkdir -p "$RUN_ROOT/evaluations"; cp "$OLD_ROOT/evaluations/update25.json" "$RUN_ROOT/evaluations/update25.json"; cp "$OLD_ROOT/evaluations/update50.json" "$RUN_ROOT/evaluations/update50.json"; cp "$OLD_ROOT/formal/metrics.jsonl" "$RUN_ROOT/old_metrics_1_97.jsonl"
cat > "$RUN_ROOT/provenance.json" <<EOF
{"old_root":"$OLD_ROOT","resume_checkpoint":"$UPDATE75","resume_checkpoint_sha256":"$(sha256sum "$UPDATE75"|awk '{print $1}')","update50_checkpoint_sha256":"$(sha256sum "$OLD_ROOT/formal/checkpoints/update_0050.pt"|awk '{print $1}')","official_onnx_sha256":"$(sha256sum "$ONNX"|awk '{print $1}')","runtime_state_restored":false,"old_evidence_reused":["official_baseline_41case","update25_evaluation","update50_evaluation","metrics_1_75"]}
EOF
cp "$RUN_ROOT/provenance.json" "$RUN_ROOT/resolved_config.json"; WORKER_STATUS="$RUN_ROOT/smoke/worker_status.json"; mkdir -p "$RUN_ROOT/smoke"
status RUNNING STAGE_A_MEMORY_SMOKE 75 "$UPDATE75"; loop & HEART_PID=$!
COMMON=(--iterations 100 --cp1-10b --candidate legacy --push-probability 0 --force-probability 0 --force-n 0 --seed 1212 --onnx "$ONNX" --contact-contract "$CONTACT")
timeout --signal=TERM --kill-after=30s 3600s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode train --output-root "$RUN_ROOT/smoke" --resume "$UPDATE75" --max-updates 87 --mode train --num-envs 64 --run-root "$RUN_ROOT/smoke/runtime" "${COMMON[@]}" || fail STAGE_A_MEMORY_SMOKE SMOKE_FAILED 81
"$PY" "$REPO/scripts/cp1_12s_memory_gate.py" "$RUN_ROOT/smoke/metrics.jsonl" "$RUN_ROOT/memory_smoke_gate.json" || fail STAGE_A_MEMORY_SMOKE SMOKE_GATE_FAILED 82
WORKER_STATUS="$RUN_ROOT/formal_resume/worker_status.json"; mkdir -p "$RUN_ROOT/formal_resume"; status RUNNING STAGE_B_FORMAL_RESUME_76_100 75 "$UPDATE75"
timeout --signal=TERM --kill-after=360s 3600s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode train --output-root "$RUN_ROOT/formal_resume" --resume "$UPDATE75" --max-updates 100 --formal --mode train --num-envs 512 --run-root "$RUN_ROOT/formal_resume/runtime" "${COMMON[@]}" || fail STAGE_B_FORMAL_RESUME_76_100 FORMAL_RESUME_FAILED 83
CKPT100="$RUN_ROOT/formal_resume/checkpoints/update_0100.pt"; test -f "$CKPT100" || fail STAGE_B_FORMAL_RESUME_76_100 UPDATE100_CHECKPOINT_MISSING 84
WORKER_STATUS="$RUN_ROOT/evaluations/worker_status.json"; mkdir -p "$RUN_ROOT/evaluations/runtime100"; status RUNNING STAGE_C_EVAL_UPDATE100 100 "$CKPT100"
timeout --signal=TERM --kill-after=10s 180s env PYTHONPATH=src "$PY" "$WORKER" --cp1-12-mode eval --output-root "$RUN_ROOT/evaluations" --checkpoint "$CKPT100" --eval-label update100 --mode eval --num-envs 4 --run-root "$RUN_ROOT/evaluations/runtime100" "${COMMON[@]}" || fail STAGE_C_EVAL_UPDATE100 EVAL_FAILED 85
"$PY" "$REPO/scripts/cp1_12s_finalize.py" --run-root "$RUN_ROOT" --old-root "$OLD_ROOT"; status COMPLETE STAGE_D_COMPLETE 100 "$CKPT100"
