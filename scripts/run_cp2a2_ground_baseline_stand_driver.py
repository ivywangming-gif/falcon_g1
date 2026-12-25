#!/usr/bin/env python3
"""Detached driver for the authorized CP2A2 grounded stand regression."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
from datetime import datetime, timezone


REPO = Path(__file__).resolve().parents[1]
ISAAC_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
WORKER = REPO / "scripts/cp2a2_ground_baseline_stand.py"


def put(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_root.resolve(); video = args.video_root.resolve()
    run.mkdir(parents=True, exist_ok=True); video.mkdir(parents=True, exist_ok=True)
    status = args.status_path.resolve(); heartbeat = args.heartbeat_path.resolve()
    log = run / "cp2a2_ground_baseline_stand.log"
    initial = {
        "STATUS": "LAUNCHED", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
        "TRAINING_STARTED": "NO", "FULL_WRIST_IK_STARTED": "NO",
        "FIX_APPLIED": "RESTORED_BASELINE_GROUND_COLLISION_ONLY",
        "GROUND_PRIM_PATH": "/World/defaultGroundPlane",
        "GROUND_CREATED_BEFORE_SIM_RESET": "YES", "COMMAND": [0.0, 0.0, 0.0],
        "COMMAND_STAND": 0, "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_USED": "NO",
        "SIDE_CONTACT_CAMERA": "YES", "CURRENT_STAGE": "GROUND_BASELINE_STAND",
        "RUN_ROOT": str(run), "VIDEO_ROOT": str(video), "STATUS_PATH": str(status),
        "HEARTBEAT_PATH": str(heartbeat), "LOG": str(log), "DRIVER_PID": os.getpid(),
        "GPU_PROCESS_PID": None,
    }
    put(status, initial)
    put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "pid": os.getpid(), "phase": "GROUND_BASELINE_STAND"})
    worker_command = [str(ISAAC_PYTHON), str(WORKER), "--run-root", str(run),
                      "--video-root", str(video), "--status-path", str(status),
                      "--heartbeat-path", str(heartbeat)]
    (run / "launch_command.txt").write_text(json.dumps({"driver": os.sys.argv,
                                                          "worker": worker_command,
                                                          "stage": "GROUND_BASELINE_STAND"}, indent=2) + "\n")
    (run / "worker_command.txt").write_text(json.dumps(worker_command) + "\n")
    env = dict(os.environ)
    env.update({"PYTHONPATH": f"{REPO / 'src'}:{env.get('PYTHONPATH', '')}",
                "XDG_CACHE_HOME": str(REPO / ".cache/xdg"),
                "PIP_CACHE_DIR": str(REPO / ".cache/pip"),
                "TMPDIR": str(REPO / ".cache/tmp")})
    with log.open("w", buffering=1) as stream:
        worker = subprocess.Popen(worker_command, cwd=REPO, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        put(status, {**initial, "GPU_PROCESS_PID": worker.pid, "CURRENT_STAGE": "GROUND_BASELINE_STAND"})
        put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "pid": os.getpid(), "phase": "GROUND_BASELINE_STAND",
                        "worker_pid": worker.pid})
        try:
            return_code = worker.wait(timeout=900)
        except subprocess.TimeoutExpired:
            put(status, {**initial, "STATUS": "INVALID", "CURRENT_STAGE": "GROUND_BASELINE_STAND_TIMEOUT",
                         "GPU_PROCESS_PID": worker.pid})
            try:
                os.killpg(os.getpgid(worker.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            return_code = worker.wait(timeout=30)
        try:
            worker_status = json.loads(status.read_text())
        except (OSError, json.JSONDecodeError):
            worker_status = {}
        final = {**initial, **worker_status, "STATUS": "COMPLETE" if return_code == 0 else "FAILED",
                 "CURRENT_STAGE": "GROUND_BASELINE_STAND_COMPLETE" if return_code == 0 else "GROUND_BASELINE_STAND_FAILED",
                 "GPU_PROCESS_PID": worker.pid, "RETURN_CODE": return_code}
        put(status, final)
        put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "pid": os.getpid(), "phase": final["CURRENT_STAGE"],
                        "worker_pid": worker.pid, "return_code": return_code})
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
