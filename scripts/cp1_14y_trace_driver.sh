#!/usr/bin/env bash
set -u -o pipefail

RUN_ROOT="$(realpath -m "$1")"
REPO=/root/autodl-tmp/robotics/falcon-g1-access-push
PY=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
WORKER="$REPO/scripts/cp1_14y_trace_worker.py"
STATUS="$RUN_ROOT/status.json"
HEARTBEAT="$RUN_ROOT/heartbeat.json"
LOG="$RUN_ROOT/trace.log"
LOCK="$RUN_ROOT/trace.lock"
START=$(date +%s)

mkdir -p "$RUN_ROOT"
mkdir "$LOCK" 2>/dev/null || exit 30

atomic_status() {
  STATUS_PATH="$STATUS" "$PY" - "$1" "$2" "$3" <<'PY'
import json, os, sys, time
path = os.environ["STATUS_PATH"]
payload = {
    "stage": sys.argv[1],
    "status": sys.argv[2],
    "detail": sys.argv[3],
    "training_started": True,
    "formal_training_started": False,
    "next_training_authorized": False,
    "updated_at": time.time(),
}
tmp = path + f".tmp.{os.getpid()}"
with open(tmp, "w") as stream:
    json.dump(payload, stream, indent=2, sort_keys=True)
    stream.write("\n")
os.replace(tmp, path)
PY
}

promote() {
  "$PY" - "$1" "$2" <<'PY'
import os, shutil, sys
source, target = sys.argv[1:]
temporary = target + f".tmp.{os.getpid()}"
shutil.copy2(source, temporary)
os.replace(temporary, target)
PY
}

heartbeat() {
  while true; do
    "$PY" - "$HEARTBEAT" "$START" "$DRIVER_PID" "$RUN_ROOT/worker.pid" <<'PY'
import json, os, subprocess, sys, time
from pathlib import Path
path, start, driver_pid, worker_pid = sys.argv[1:]
worker_pid = Path(worker_pid).read_text().strip() if Path(worker_pid).is_file() else ""
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True, stderr=subprocess.DEVNULL,
    ).strip()
except Exception:
    gpu = ""
payload = {
    "driver_pid": int(driver_pid),
    "worker_pid": int(worker_pid) if worker_pid else None,
    "timestamp": time.time(),
    "elapsed_s": time.time() - float(start),
    "gpu_compute": gpu,
}
tmp = path + f".tmp.{os.getpid()}"
with open(tmp, "w") as stream:
    json.dump(payload, stream, indent=2, sort_keys=True)
    stream.write("\n")
os.replace(tmp, path)
PY
    sleep 30
  done
}

cleanup() {
  kill "${HEARTBEAT_PID:-}" 2>/dev/null || true
  wait "${HEARTBEAT_PID:-}" 2>/dev/null || true
  rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

DRIVER_PID=$$
export PYTHONPATH="$REPO/scripts:$REPO/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
atomic_status SIGNAL_TRACE RUNNING "preparing 256-env model_100 branch"
heartbeat & HEARTBEAT_PID=$!

run_stage() {
  local stage="$1" envs="$2"
  mkdir -p "$RUN_ROOT/$stage"
  atomic_status SIGNAL_TRACE RUNNING "worker stage=$stage num_envs=$envs updates=2"
  set +e
  timeout 1800s env CUDA_VISIBLE_DEVICES=0 "$PY" "$WORKER" \
    --run-root "$RUN_ROOT" --stage "$stage" --num-envs "$envs" >> "$LOG" 2>&1 &
  WORKER_PID=$!
  echo "$WORKER_PID" > "$RUN_ROOT/worker.pid"
  wait "$WORKER_PID"
  local rc=$?
  set -e
  return "$rc"
}

if run_stage trace_256 256; then
  SELECTED_STAGE=trace_256
else
  if grep -Eiq "out of memory|CUDA error.*memory|CUBLAS_STATUS_ALLOC_FAILED|OutOfMemoryError" "$RUN_ROOT/trace_256/worker_result.json" "$LOG" 2>/dev/null; then
    atomic_status SIGNAL_TRACE OOM_FALLBACK "256-env trace OOM; trying authorized 128-env fallback"
    if run_stage trace_128 128; then
      SELECTED_STAGE=trace_128
    else
      atomic_status SIGNAL_TRACE FAILED "128-env OOM fallback failed"
      exit 31
    fi
  else
    atomic_status SIGNAL_TRACE FAILED "256-env trace worker failed"
    exit 30
  fi
fi

for artifact in worker_result.json signal_summary.json metrics.jsonl training_metrics.jsonl; do
  [[ -f "$RUN_ROOT/$SELECTED_STAGE/$artifact" ]] || { atomic_status SIGNAL_TRACE FAILED "missing $SELECTED_STAGE/$artifact"; exit 40; }
  promote "$RUN_ROOT/$SELECTED_STAGE/$artifact" "$RUN_ROOT/$artifact"
done
promote "$RUN_ROOT/$SELECTED_STAGE/model_102.pt" "$RUN_ROOT/model_102.pt"
atomic_status SIGNAL_TRACE COMPLETED "Y0 two-update trace complete; no automatic continuation"
exit 0
