#!/usr/bin/env python3
"""Detached P1-only full-wrist dual-camera driver."""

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
WORKER = REPO / "scripts/cp2a2_p1_full_wrist_dual_camera.py"
SOURCE_TARGET = Path("/root/autodl-tmp/robotics/runs/cp2a2_full_wrist_palm_contact_posture_20260806_030033/full_wrist_candidate_targets.json")
SOURCE_AUDIT = Path("/root/autodl-tmp/robotics/runs/cp2a2_full_wrist_palm_contact_posture_20260806_030033/upper_ik_mode_audit.json")
P1_ID = "P1_d0p35_z0p62"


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
    target_source = json.loads(SOURCE_TARGET.read_text())
    p1 = [candidate for candidate in target_source["candidates"] if candidate.get("candidate_id") == P1_ID]
    if len(p1) != 1:
        raise RuntimeError("P1_STATIC_TARGET_NOT_FOUND")
    target_payload = {**target_source, "candidate_count": 1, "candidates": p1,
                      "selected_candidate_id": P1_ID, "source_target_path": str(SOURCE_TARGET),
                      "p2_p3_p4_runtime_started": False}
    target_path = run / "full_wrist_candidate_targets.json"
    audit_path = run / "upper_ik_mode_audit.json"
    put(target_path, target_payload); put(audit_path, json.loads(SOURCE_AUDIT.read_text()))
    log = run / "cp2a2_p1_full_wrist_dual_camera.log"
    status_path = args.status_path.resolve(); heartbeat_path = args.heartbeat_path.resolve()
    initial = {"STATUS": "LAUNCHED", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
        "TRAINING_STARTED": "NO", "FULL_WRIST_IK": "YES", "CANDIDATE": P1_ID, "CANDIDATE_COUNT": 1,
        "P2_P3_P4_STARTED": "NO", "CP2B_STARTED": "NO", "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_USED": "YES",
        "BOX_GEOMETRY_M": [1.20, 0.70, 0.80], "COMMAND": [0.0, 0.0, 0.0], "COMMAND_STAND": 0,
        "BASE_HEIGHT_COMMAND": 0.75, "WAIST_COMMAND": [0.0, 0.0, 0.0], "GROUND_BASELINE_STAND": "PASS",
        "GROUND_PRIM_PATH": "/World/defaultGroundPlane", "OVERVIEW_CAMERA": "YES", "SIDE_CONTACT_CAMERA": "YES",
        "CURRENT_STAGE": "P1_FULL_WRIST_POSTURE", "RUN_ROOT": str(run), "VIDEO_ROOT": str(video),
        "STATUS_PATH": str(status_path), "HEARTBEAT_PATH": str(heartbeat_path), "LOG": str(log),
        "DRIVER_PID": os.getpid(), "GPU_PROCESS_PID": None}
    put(status_path, initial)
    put(heartbeat_path, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                         "phase": "P1_FULL_WRIST_POSTURE", "candidate": P1_ID})
    worker_command = [str(ISAAC_PYTHON), str(WORKER), "--run-root", str(run), "--video-root", str(video),
                      "--status-path", str(status_path), "--heartbeat-path", str(heartbeat_path),
                      "--target-path", str(target_path), "--audit-path", str(audit_path)]
    (run / "launch_command.txt").write_text(json.dumps({"driver": os.sys.argv, "worker": worker_command,
                                                          "stage": "P1_FULL_WRIST_POSTURE", "candidate": P1_ID}, indent=2) + "\n")
    (run / "worker_command.txt").write_text(json.dumps(worker_command) + "\n")
    env = dict(os.environ)
    env.update({"PYTHONPATH": f"{REPO / 'src'}:{env.get('PYTHONPATH', '')}",
                "XDG_CACHE_HOME": str(REPO / ".cache/xdg"), "PIP_CACHE_DIR": str(REPO / ".cache/pip"),
                "TMPDIR": str(REPO / ".cache/tmp")})
    with log.open("w", buffering=1) as stream:
        worker = subprocess.Popen(worker_command, cwd=REPO, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        put(status_path, {**initial, "GPU_PROCESS_PID": worker.pid, "CURRENT_STAGE": "P1_FULL_WRIST_POSTURE"})
        put(heartbeat_path, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                             "phase": "P1_FULL_WRIST_POSTURE", "worker_pid": worker.pid, "candidate": P1_ID})
        try:
            return_code = worker.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            put(status_path, {**initial, "STATUS": "INVALID", "CURRENT_STAGE": "P1_TIMEOUT",
                              "GPU_PROCESS_PID": worker.pid})
            try:
                os.killpg(os.getpgid(worker.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            return_code = worker.wait(timeout=30)
        try:
            worker_status = json.loads(status_path.read_text())
        except (OSError, json.JSONDecodeError):
            worker_status = {}
        final = {**initial, **worker_status, "STATUS": "COMPLETE" if return_code == 0 else "FAILED",
                 "CURRENT_STAGE": "P1_FULL_WRIST_POSTURE_COMPLETE" if return_code == 0 else "P1_FAILED",
                 "GPU_PROCESS_PID": worker.pid, "RETURN_CODE": return_code, "P2_P3_P4_STARTED": "NO",
                 "CP2B_STARTED": "NO"}
        put(status_path, final)
        put(heartbeat_path, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                             "phase": final["CURRENT_STAGE"], "worker_pid": worker.pid,
                             "return_code": return_code, "candidate": P1_ID})
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
