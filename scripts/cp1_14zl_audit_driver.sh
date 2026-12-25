#!/usr/bin/env bash
set -Eeuo pipefail
if [[ "$#" -ne 2 ]]; then echo EXPECTED_EXACTLY_2_ARGUMENTS >&2; exit 64; fi
if [[ "${CP114_CANONICAL_LAUNCHER:-}" != "1" ]]; then echo USE_SCRIPTS_CP1_14_TMUX_LAUNCHER_PY >&2; exit 65; fi
repo=/root/autodl-tmp/robotics/falcon-g1-access-push
python_bin=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
driver=$(realpath -m -- "$0"); run_root=$(realpath -m -- "$1"); startup_channel="$2"
[[ "$run_root" = /* && -n "$startup_channel" ]] || exit 66
mkdir -p "$run_root"; lock_dir="$run_root/.driver.lock"; mkdir "$lock_dir" || exit 70
log="$run_root/driver.log"; campaign_pid=""; heartbeat_pid=""
cleanup() {
  rc=$?; trap - EXIT INT TERM; set +e
  "$python_bin" "$repo/scripts/cp1_14zh_driver_rescue.py" --run-root "$run_root"
  [[ -z "$campaign_pid" ]] || kill -TERM "$campaign_pid" 2>/dev/null || true
  [[ -z "$heartbeat_pid" ]] || kill -TERM "$heartbeat_pid" 2>/dev/null || true
  [[ -z "$campaign_pid" ]] || wait "$campaign_pid" 2>/dev/null || true
  [[ -z "$heartbeat_pid" ]] || wait "$heartbeat_pid" 2>/dev/null || true
  rmdir "$lock_dir" 2>/dev/null || true
  printf '%s\n' "$rc" > "$run_root/driver.exit"
  exit "$rc"
}
trap cleanup EXIT INT TERM
exec >> "$log" 2>&1
export PYTHONPATH="$repo/scripts:$repo/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
"$python_bin" "$repo/scripts/cp1_14zf_driver_bootstrap.py" init --run-root "$run_root" --startup-channel "$startup_channel" --driver-pid "$$" --parent-pid "$PPID" --driver "$driver" --cwd "$PWD"
"$python_bin" "$repo/scripts/cp1_14_driver_heartbeat.py" --path "$run_root/heartbeat.json" --driver-pid "$$" --status-path "$run_root/status.json" & heartbeat_pid=$!
"$python_bin" "$repo/scripts/cp1_14zf_driver_bootstrap.py" ready --run-root "$run_root" --startup-channel "$startup_channel" --driver-pid "$$" --parent-pid "$PPID" --driver "$driver" --cwd "$PWD"
"$python_bin" "$repo/scripts/cp1_14zl_audit_campaign.py" --run-root "$run_root" --startup-channel "$startup_channel" & campaign_pid=$!
wait "$campaign_pid"
