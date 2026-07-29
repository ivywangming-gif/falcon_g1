#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

: "${RUN_ROOT:?}"
: "${VIDEO_PATH:?}"
: "${PROJECT:?}"
: "${FALCON:?}"
: "${ENV_PREFIX:?}"
: "${AGILE:?}"

SIM2REAL="${FALCON}/sim2real"
SIM_LOG="${RUN_ROOT}/simulator.log"
POLICY_LOG="${RUN_ROOT}/policy.log"
STATUS="${RUN_ROOT}/status.env"
STOP_FILE="${RUN_ROOT}/stop_requested"

SIM_PID=""
POLICY_PID=""

cleanup() {
    touch "$STOP_FILE" 2>/dev/null || true

    if [ -n "$POLICY_PID" ]; then
        kill "$POLICY_PID" 2>/dev/null || true
    fi

    if [ -n "$SIM_PID" ]; then
        kill "$SIM_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX"

export MUJOCO_GL=egl
export CYCLONEDDS_HOME="$ENV_PREFIX"
export CMAKE_PREFIX_PATH="${ENV_PREFIX}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
export LD_LIBRARY_PATH="${ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${FALCON}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PYGAME_HIDE_SUPPORT_PROMPT=1

export RUN_ROOT
export VIDEO_PATH
export SIM2REAL

FALCON_HEAD_BEFORE="$(
    git -C "$FALCON" rev-parse HEAD
)"
FALCON_STATUS_BEFORE="$(
    git -C "$FALCON" status --porcelain=v1 --untracked-files=all |
    sha256sum | awk '{print $1}'
)"
AGILE_HEAD_BEFORE="$(
    git -C "$AGILE" rev-parse HEAD 2>/dev/null || echo UNKNOWN
)"

echo "START_TIME=$(date -Is)"
echo "ENV_PREFIX=${CONDA_PREFIX}"
echo "VIDEO_PATH=${VIDEO_PATH}"
echo "FALCON_HEAD_BEFORE=${FALCON_HEAD_BEFORE}"
echo "AGILE_HEAD_BEFORE=${AGILE_HEAD_BEFORE}"

python "${PROJECT}/scripts/s1_01p_grounded_video_simulator.py" \
    >"$SIM_LOG" 2>&1 &
SIM_PID=$!

sleep 2

if ! kill -0 "$SIM_PID" 2>/dev/null; then
    cat > "$STATUS" <<EOF
VIDEO_STATUS=FAIL
PRIMARY_REASON=GROUNDED_SIMULATOR_STARTUP_FAILED
VIDEO_PATH=${VIDEO_PATH}
VIDEO_SIZE_BYTES=0
SIMULATOR_PROCESS_RC=1
FALCON_SOURCE_MODIFIED=NO
AGILE_ENV_MODIFIED=NO
RUN_ROOT=${RUN_ROOT}
SIMULATOR_LOG=${SIM_LOG}
EOF

    cat "$SIM_LOG"
    exit 20
fi

python "${PROJECT}/scripts/s1_01p_full_arm_policy.py" \
    >"$POLICY_LOG" 2>&1 &
POLICY_PID=$!

set +e
timeout --signal=TERM --kill-after=10s 150s \
    tail --pid="$POLICY_PID" -f /dev/null
POLICY_WAIT_RC=$?
set -e

if [ "$POLICY_WAIT_RC" -eq 124 ]; then
    kill "$POLICY_PID" 2>/dev/null || true
    wait "$POLICY_PID" 2>/dev/null || true
    POLICY_RC=124
else
    set +e
    wait "$POLICY_PID"
    POLICY_RC=$?
    set -e
fi

POLICY_PID=""
touch "$STOP_FILE"

set +e
timeout --signal=TERM --kill-after=10s 45s \
    tail --pid="$SIM_PID" -f /dev/null
SIM_WAIT_RC=$?
set -e

if [ "$SIM_WAIT_RC" -eq 124 ]; then
    kill "$SIM_PID" 2>/dev/null || true
fi

set +e
wait "$SIM_PID"
SIM_RC=$?
set -e
SIM_PID=""

FALCON_HEAD_AFTER="$(
    git -C "$FALCON" rev-parse HEAD
)"
FALCON_STATUS_AFTER="$(
    git -C "$FALCON" status --porcelain=v1 --untracked-files=all |
    sha256sum | awk '{print $1}'
)"
AGILE_HEAD_AFTER="$(
    git -C "$AGILE" rev-parse HEAD 2>/dev/null || echo UNKNOWN
)"

if [ "$FALCON_HEAD_BEFORE" = "$FALCON_HEAD_AFTER" ] &&
   [ "$FALCON_STATUS_BEFORE" = "$FALCON_STATUS_AFTER" ]; then
    FALCON_SOURCE_MODIFIED=NO
else
    FALCON_SOURCE_MODIFIED=YES
fi

VIDEO_SIZE=0

if [ -f "$VIDEO_PATH" ]; then
    VIDEO_SIZE="$(stat -c '%s' "$VIDEO_PATH")"
fi

if [ "$POLICY_RC" -eq 0 ] &&
   [ "$SIM_RC" -eq 0 ] &&
   [ "$VIDEO_SIZE" -ge 100000 ] &&
   [ "$FALCON_SOURCE_MODIFIED" = "NO" ]; then

    VIDEO_STATUS=PASS
    PRIMARY_REASON=GROUNDED_FULL_ARM_EGL_VIDEO_CREATED
else
    VIDEO_STATUS=FAIL
    PRIMARY_REASON=GROUNDED_VIDEO_EXECUTION_GATE_FAILED
fi

cat > "${STATUS}.tmp" <<EOF
VIDEO_STATUS=${VIDEO_STATUS}
PRIMARY_REASON=${PRIMARY_REASON}
VIDEO_PATH=${VIDEO_PATH}
VIDEO_SIZE_BYTES=${VIDEO_SIZE}
POLICY_PROCESS_RC=${POLICY_RC}
SIMULATOR_PROCESS_RC=${SIM_RC}
MUJOCO_GL=egl
ELASTIC_BAND_ENABLED=NO
FALCON_SOURCE_MODIFIED=${FALCON_SOURCE_MODIFIED}
AGILE_ENV_MODIFIED=NO
AGILE_HEAD_BEFORE=${AGILE_HEAD_BEFORE}
AGILE_HEAD_AFTER=${AGILE_HEAD_AFTER}
FALCON_TRAINING_STARTED=NO
REAL_ROBOT_CONNECTED=NO
RUN_ROOT=${RUN_ROOT}
SIMULATOR_LOG=${SIM_LOG}
POLICY_LOG=${POLICY_LOG}
SIMULATOR_REPORT=${RUN_ROOT}/video_simulator_report.json
EOF

mv -f "${STATUS}.tmp" "$STATUS"

cat "$STATUS"

[ "$VIDEO_STATUS" = "PASS" ]
