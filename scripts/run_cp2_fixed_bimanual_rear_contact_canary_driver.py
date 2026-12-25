#!/usr/bin/env python3
"""Detached single-worker launcher for the CP2A Isaac Sim sweep."""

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

PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts/cp2_fixed_bimanual_rear_contact_template_canary.py"
BASELINE = REPO / "scripts/cp1_grounded_rollout_proven_base.py"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def put(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_provenance(run: Path, video_root: Path, upper: Path) -> None:
    baseline_text = subprocess.check_output(
        ["git", "show", "1b8369e:scripts/cp1_grounded_rollout.py"], cwd=REPO, text=True
    ).splitlines(keepends=True)
    runner_text = RUNNER.read_text().splitlines(keepends=True)
    patch = list(difflib.unified_diff(
        baseline_text, runner_text,
        fromfile="a/1b8369e:scripts/cp1_grounded_rollout.py",
        tofile=f"b/{RUNNER.relative_to(REPO)}",
    ))
    (run / "runner_diff.patch").write_text("".join(patch))
    put(run / "runner_provenance.json", {
        "baseline": "CP1_STANDALONE_GROUNDED_FALCON_PORT",
        "baseline_git_object": "1b8369e:scripts/cp1_grounded_rollout.py",
        "baseline_successful_runner": str(BASELINE),
        "baseline_successful_runner_sha256": sha256(BASELINE),
        "cp2a_runner": str(RUNNER),
        "cp2a_runner_sha256": sha256(RUNNER),
        "runner_diff_path": str((run / "runner_diff.patch").resolve()),
        "official_falcon_head": OFFICIAL_COMMIT,
        "official_onnx": str(ONNX), "official_onnx_sha256": sha256(ONNX),
        "expected_onnx_sha256": ONNX_SHA,
        "frozen_g1_usd": str(USD), "frozen_g1_usd_sha256": sha256(USD),
        "expected_usd_sha256": USD_SHA,
        "urdf": str(URDF), "urdf_sha256": sha256(URDF),
        "python": str(PYTHON), "working_directory": str(REPO.resolve()),
        "upper_default_source": str(upper.resolve()),
        "contact_template": "REAR_CENTER_BIMANUAL",
        "contact_geometry_source": "audited_fakehand_collision_mesh_aabb_centers",
        "grid": {"d_m": [0.30, 0.35, 0.40, 0.45], "z_m": [0.42, 0.48, 0.54], "half_separation_m": [0.13, 0.16]},
        "candidate_count": 24,
        "lifecycle": {"reset_to_first_action": True, "interpolation_s": 1.5, "hold_s": 2.5,
                      "same_isaac_process": True, "no_physical_box": True, "no_external_force": True,
                      "no_randomization": True, "command": [0.0, 0.0, 0.0], "command_stand": 0},
        "core_baseline_contract_unchanged": ["environment", "gravity", "ground", "free_base", "initial_pose",
                                               "observation_history_575", "joint_order", "action_scale", "PD",
                                               "dt_0p005", "decimation_4", "camera", "encoder"],
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--upper-target-values", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_root.resolve(); video_root = args.video_root.resolve()
    run.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    status = args.status_path.resolve(); heartbeat = args.heartbeat_path.resolve()
    log = run / "canary.log"
    write_provenance(run, video_root, args.upper_target_values)
    command = [str(PYTHON), str(RUNNER), "--run-root", str(run), "--video-root", str(video_root),
               "--status-path", str(status), "--heartbeat-path", str(heartbeat),
               "--upper-target-values", str(args.upper_target_values.resolve())]
    (run / "launch_command.txt").write_text(json.dumps(command) + "\n")
    environment = dict(os.environ)
    environment.update({
        "PYTHONPATH": str(REPO / "src"),
        "XDG_CACHE_HOME": str(REPO / ".cache/xdg"),
        "PIP_CACHE_DIR": str(REPO / ".cache/pip"),
        "TMPDIR": str(REPO / ".cache/tmp"),
    })
    initial = {
        "STATUS": "LAUNCHED", "BASELINE": "CP1_STANDALONE_GROUNDED_FALCON_PORT",
        "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
        "CURRENT_STAGE": "WORKER_STARTING", "DRIVER_PID": os.getpid(),
        "RUN_ROOT": str(run), "VIDEO_ROOT": str(video_root), "LOG": str(log),
        "CP2A_STATUS": "LAUNCHING", "CP2B_STARTED": False,
    }
    put(status, initial)
    with log.open("w", buffering=1) as stream:
        worker = subprocess.Popen(command, cwd=REPO, env=environment, stdout=stream,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        put(status, {**initial, "GPU_WORKER_PID": worker.pid, "CURRENT_STAGE": "WORKER_RUNNING"})
        put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "pid": os.getpid(), "phase": "WORKER_RUNNING", "worker_pid": worker.pid})
        try:
            return_code = worker.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            put(status, {**initial, "GPU_WORKER_PID": worker.pid, "STATUS": "INVALID",
                         "CURRENT_STAGE": "CP2A_TIMEOUT_30_MIN"})
            try:
                os.kill(worker.pid, signal.SIGUSR1)
            except ProcessLookupError:
                pass
            try:
                os.killpg(os.getpgid(worker.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            return_code = worker.wait(timeout=30)
        final = {**initial, "GPU_WORKER_PID": worker.pid, "RETURN_CODE": return_code,
                 "STATUS": "CP2A_COMPLETE" if return_code == 0 else "CP2A_FAILED",
                 "CURRENT_STAGE": "STOPPED_AFTER_CP2A" if return_code == 0 else "STOPPED_WITH_ERROR"}
        put(status, final)
        put(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "pid": os.getpid(), "phase": final["CURRENT_STAGE"],
                        "worker_pid": worker.pid, "return_code": return_code})
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
