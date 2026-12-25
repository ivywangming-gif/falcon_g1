#!/usr/bin/env bash
set -Eeuo pipefail
if [[ "$#" -ne 2 ]]; then echo "EXPECTED_EXACTLY_2_ARGUMENTS" >&2; exit 64; fi
if [[ "${CP114_CANONICAL_LAUNCHER:-}" != "1" ]]; then echo "USE_SCRIPTS_CP1_14_TMUX_LAUNCHER_PY" >&2; exit 65; fi
repo=/root/autodl-tmp/robotics/falcon-g1-access-push
python_bin=/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python
driver=$(realpath -m -- "$0");run_root=$(realpath -m -- "$1");startup_channel="$2"
old_ze="$repo/runs/cp1_14ze_lifecycle_20260804_014147";old_zf="$repo/runs/cp1_14zf_lifecycle_20260804_020123";old_zg="$repo/runs/cp1_14zg_lifecycle_20260804_023835"
[[ "$run_root" = /* && -n "$startup_channel" ]] || exit 66
[[ "$run_root" != "$old_ze" && "$run_root" != "$old_zf" && "$run_root" != "$old_zg" ]] || exit 69
mkdir -p "$run_root";lock_dir="$run_root/.driver.lock";mkdir "$lock_dir" || exit 70
log="$run_root/driver.log";heartbeat_pid="";campaign_pid=""
cleanup() {
 rc=$?;trap - EXIT INT TERM;set +e
 "$python_bin" "$repo/scripts/cp1_14zh_driver_rescue.py" --run-root "$run_root"
 if [[ -n "$campaign_pid" ]] && kill -0 "$campaign_pid" 2>/dev/null; then kill -TERM "$campaign_pid" 2>/dev/null; wait "$campaign_pid" 2>/dev/null; fi
 if [[ -n "$heartbeat_pid" ]] && kill -0 "$heartbeat_pid" 2>/dev/null; then kill -TERM "$heartbeat_pid" 2>/dev/null; wait "$heartbeat_pid" 2>/dev/null; fi
 rmdir "$lock_dir" 2>/dev/null;printf '%s\n' "$rc" > "$run_root/driver.exit";exit "$rc"
}
trap cleanup EXIT INT TERM
exec >> "$log" 2>&1
export PYTHONPATH="$repo/scripts:$repo/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"
"$python_bin" "$repo/scripts/cp1_14zf_driver_bootstrap.py" init --run-root "$run_root" --startup-channel "$startup_channel" --driver-pid "$$" --parent-pid "$PPID" --driver "$driver" --cwd "$PWD"
"$python_bin" "$repo/scripts/cp1_14_driver_heartbeat.py" --path "$run_root/heartbeat.json" --driver-pid "$$" --status-path "$run_root/status.json" &
heartbeat_pid=$!
"$python_bin" "$repo/scripts/cp1_14zf_driver_bootstrap.py" ready --run-root "$run_root" --startup-channel "$startup_channel" --driver-pid "$$" --parent-pid "$PPID" --driver "$driver" --cwd "$PWD"
source_checkpoint="$repo/runs/cp1_14zh_lifecycle_20260804_065919/lifecycle_canary/adapter_001/model_1.pt"
"$python_bin" "$repo/scripts/cp1_14zj_campaign.py" --run-root "$run_root" --startup-channel "$startup_channel" --checkpoint "$source_checkpoint" &
campaign_pid=$!
wait "$campaign_pid"
