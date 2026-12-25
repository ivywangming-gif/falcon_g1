#!/usr/bin/env python3
"""Detached CP2A2 launcher: full-wrist static generation, then Isaac Sim."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
from datetime import datetime, timezone


REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts/cp2_full_wrist_posture_canary.py"
GENERATOR = REPO / "src/falcon_g1/cp2_full_wrist_target_generator.py"
BASELINE = REPO / "scripts/cp1_grounded_rollout_proven_base.py"
FULL_IK_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_sim2sim/bin/python")
ISAAC_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def put(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_provenance(run: Path, video_root: Path) -> None:
    baseline_text = BASELINE.read_text().splitlines(keepends=True)
    runner_text = RUNNER.read_text().splitlines(keepends=True)
    patch = difflib.unified_diff(baseline_text, runner_text,
        fromfile="a/scripts/cp1_grounded_rollout_proven_base.py",
        tofile="b/scripts/cp2_full_wrist_posture_canary.py")
    (run / "runner_diff.patch").write_text("".join(patch))
    put(run / "runner_provenance.json", {
        "stage": "CP2A2_FULL_WRIST_PALM_CONTACT_POSTURE_CANARY",
        "runner": str(RUNNER), "runner_sha256": sha256(RUNNER),
        "adapter": str(GENERATOR), "adapter_sha256": sha256(GENERATOR),
        "runner_diff_path": str((run / "runner_diff.patch").resolve()),
        "official_falcon_head": OFFICIAL_COMMIT, "official_onnx": str(ONNX),
        "official_onnx_sha256": sha256(ONNX), "expected_onnx_sha256": ONNX_SHA,
        "frozen_usd": str(USD), "frozen_usd_sha256": sha256(USD), "expected_usd_sha256": USD_SHA,
        "full_ik_python": str(FULL_IK_PYTHON), "isaac_python": str(ISAAC_PYTHON),
        "video_root": str(video_root), "box_geometry_m": [1.20, 0.70, 0.80],
        "candidate_ids": ["P1_d0p35_z0p62", "P2_d0p35_z0p66", "P3_d0p40_z0p62", "P4_d0p40_z0p66"],
        "timeline": {"default_hold_s": 2.0, "full_wrist_transition_s": 3.0, "contact_posture_hold_s": 4.0,
                     "total_s": 9.0, "fps": 40.0, "physics_dt": 0.005, "decimation": 4},
        "frozen_route": {"command": [0.0, 0.0, 0.0], "command_stand": 0,
                         "base_height_command": 0.75, "waist_command": [0.0, 0.0, 0.0],
                         "training_started": False, "physical_box_used": False, "pushing_started": False},
        "cp2b_auto_start": False,
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_root.resolve(); video = args.video_root.resolve(); run.mkdir(parents=True, exist_ok=True); video.mkdir(parents=True, exist_ok=True)
    status = args.status_path.resolve(); heartbeat = args.heartbeat_path.resolve(); log = run / "cp2_full_wrist_posture.log"
    target = run / "full_wrist_candidate_targets.json"; audit = run / "upper_ik_mode_audit.json"
    write_provenance(run, video)
    initial = {"STATUS": "LAUNCHED", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX", "TRAINING_STARTED": "NO",
               "CURRENT_IK": "G1_29_ARM_IK_NOWRISTS", "TARGET_IK": "G1_29_ARM_IK_FULL_WRISTS",
               "BOX_GEOMETRY_M": [1.20, 0.70, 0.80], "PALM_NORMAL_TARGET": "BOX_POSITIVE_X",
               "FINGER_DIRECTION_TARGET": "WORLD_NEGATIVE_Z", "CANDIDATE_COUNT": 4,
               "PHYSICAL_BOX_USED": "NO", "CP2B_AUTO_START": "NO", "CP2B_STARTED": "NO",
               "CURRENT_STAGE": "FULL_WRIST_STATIC_IK_AND_FRAME_CALIBRATION", "RUN_ROOT": str(run),
               "VIDEO_ROOT": str(video), "STATUS_PATH": str(status), "HEARTBEAT_PATH": str(heartbeat),
               "LOG": str(log), "DRIVER_PID": os.getpid(), "GPU_PROCESS_PID": None}
    put(status, initial)
    put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": "LAUNCHED"})
    (run / "launch_command.txt").write_text(json.dumps({"driver": os.sys.argv, "stage": initial["CURRENT_STAGE"]}, indent=2) + "\n")
    env = dict(os.environ)
    env.update({"PYTHONPATH": f"{REPO / 'src'}:{env.get('PYTHONPATH', '')}", "XDG_CACHE_HOME": str(REPO / ".cache/xdg"),
                "PIP_CACHE_DIR": str(REPO / ".cache/pip"), "TMPDIR": str(REPO / ".cache/tmp")})
    with log.open("w", buffering=1) as stream:
        generator_command = [str(FULL_IK_PYTHON), str(GENERATOR), "--output", str(target), "--audit", str(audit)]
        put(status, {**initial, "CURRENT_STAGE": "FULL_WRIST_STATIC_IK_AND_FRAME_CALIBRATION", "IK_PROCESS_PID": None})
        generator = subprocess.Popen(generator_command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        put(status, {**initial, "IK_PROCESS_PID": generator.pid, "CURRENT_STAGE": "FULL_WRIST_STATIC_IK_AND_FRAME_CALIBRATION"})
        put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": "FULL_WRIST_STATIC_IK_AND_FRAME_CALIBRATION", "ik_pid": generator.pid})
        if generator.wait(timeout=900) != 0:
            put(status, {**initial, "STATUS": "CP2A2_FAILED", "CURRENT_STAGE": "FULL_WRIST_IK_GENERATION_FAILED", "IK_PROCESS_PID": generator.pid})
            return 1
        worker_command = [str(ISAAC_PYTHON), str(RUNNER), "--run-root", str(run), "--video-root", str(video),
                          "--status-path", str(status), "--heartbeat-path", str(heartbeat), "--target-path", str(target), "--audit-path", str(audit)]
        (run / "worker_command.txt").write_text(json.dumps(worker_command) + "\n")
        worker = subprocess.Popen(worker_command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        put(status, {**initial, "STATUS": "RUNNING", "CURRENT_STAGE": "FULL_WRIST_POSTURE_SWEEP", "IK_PROCESS_PID": generator.pid, "GPU_PROCESS_PID": worker.pid})
        put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": "FULL_WRIST_POSTURE_SWEEP", "worker_pid": worker.pid})
        try:
            return_code = worker.wait(timeout=2400)
        except subprocess.TimeoutExpired:
            put(status, {**initial, "STATUS": "INVALID", "CURRENT_STAGE": "CP2A2_TIMEOUT", "IK_PROCESS_PID": generator.pid, "GPU_PROCESS_PID": worker.pid})
            try:
                os.killpg(os.getpgid(worker.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            return_code = worker.wait(timeout=30)
        final = {**initial, "STATUS": "CP2A2_COMPLETE" if return_code == 0 else "CP2A2_FAILED",
                 "CURRENT_STAGE": "STOPPED_AFTER_CP2A2" if return_code == 0 else "STOPPED_WITH_ERROR",
                 "IK_PROCESS_PID": generator.pid, "GPU_PROCESS_PID": worker.pid, "RETURN_CODE": return_code}
        put(status, final); put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": final["CURRENT_STAGE"], "worker_pid": worker.pid, "return_code": return_code})
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
