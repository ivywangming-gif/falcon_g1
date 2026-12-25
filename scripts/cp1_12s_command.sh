#!/usr/bin/env bash
set -Eeuo pipefail
REPO="/root/autodl-tmp/robotics/falcon-g1-access-push"; TS="$(date -u +%Y%m%d_%H%M%S)"; SESSION="cp1_12s_resume75_100_${TS}"; RUN_ROOT="$REPO/runs/falcon_cp1_12s_resume75_100_${TS}"; mkdir -p "$RUN_ROOT"
cp "$REPO/scripts/cp1_12s_driver.sh" "$RUN_ROOT/driver.sh"; chmod +x "$RUN_ROOT/driver.sh"
printf '%s\n' "tmux new-session -d -s '$SESSION' \"bash '$RUN_ROOT/driver.sh' >> '$RUN_ROOT/campaign.log' 2>&1\"" > "$RUN_ROOT/command.sh"; chmod +x "$RUN_ROOT/command.sh"
sha256sum "$RUN_ROOT/command.sh" | awk '{print $1}' > "$RUN_ROOT/command.sha256"; sha256sum "$RUN_ROOT/driver.sh" | awk '{print $1}' > "$RUN_ROOT/driver.sha256"
tmux new-session -d -s "$SESSION" "bash '$RUN_ROOT/driver.sh' >> '$RUN_ROOT/campaign.log' 2>&1"
echo "SESSION=$SESSION"; echo "RUN_ROOT=$RUN_ROOT"; echo "DRIVER_PID=$(tmux list-panes -t "$SESSION" -F '#{pane_pid}')"; echo "COMMAND_SHA256=$(cat "$RUN_ROOT/command.sha256")"; echo "DRIVER_SHA256=$(cat "$RUN_ROOT/driver.sha256")"
