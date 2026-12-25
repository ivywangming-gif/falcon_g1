#!/usr/bin/env python3
"""Single detached driver for the revised CP2 qualification."""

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
RUNNER = REPO / "scripts/cp2_revised_0p8_box_rear_contact_canary.py"
BASELINE = REPO / "scripts/cp1_grounded_rollout_proven_base.py"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_provenance(run: Path, video_root: Path, upper: Path) -> None:
    baseline_text = subprocess.check_output(["git", "show", "1b8369e:scripts/cp1_grounded_rollout.py"], cwd=REPO, text=True).splitlines(keepends=True)
    runner_text = RUNNER.read_text().splitlines(keepends=True)
    diff = difflib.unified_diff(baseline_text, runner_text, fromfile="a/1b8369e:scripts/cp1_grounded_rollout.py", tofile=f"b/{RUNNER.relative_to(REPO)}")
    (run / "runner_diff.patch").write_text("".join(diff))
    atomic_json(run / "runner_provenance.json", {
        "baseline": "CP1_STANDALONE_GROUNDED_FALCON_PORT", "baseline_git_object": "1b8369e:scripts/cp1_grounded_rollout.py", "trusted_runner": str(BASELINE), "trusted_runner_sha256": sha256(BASELINE), "revised_runner": str(RUNNER), "revised_runner_sha256": sha256(RUNNER), "runner_diff_path": str((run / "runner_diff.patch").resolve()), "official_commit": OFFICIAL_COMMIT, "official_onnx": str(ONNX), "official_onnx_sha256": sha256(ONNX), "frozen_usd": str(USD), "frozen_usd_sha256": sha256(USD), "urdf": str(URDF), "urdf_sha256": sha256(URDF), "python": str(PYTHON), "working_directory": str(REPO.resolve()), "upper_default_source": str(upper.resolve()), "old_cp2a_geometry_forensic_only": [1.20, .60, .60], "box_geometry_m": [1.20, .70, .80], "candidate_ids": [x[0] for x in (("A1_d0p35_z0p62_s0p17",), ("A2_d0p35_z0p66_s0p17",), ("A3_d0p35_z0p70_s0p17",), ("A4_d0p40_z0p62_s0p17",), ("A5_d0p40_z0p66_s0p17",), ("A6_d0p40_z0p70_s0p17",))], "contact_template": "REAR_CENTER_BIMANUAL", "lifecycle": {"default_hold_s": 1.5, "transition_s": 2.0, "contact_target_hold_s": 4.0, "reset_to_first_action": True, "same_isaac_process": True, "no_randomization": True, "command": [0, 0, 0], "command_stand": 0}, "core_contract_unchanged": ["AppLauncher_order", "environment", "asset", "gravity", "ground", "free_base", "reset_first_action", "observation_575_history", "joint_mapping", "action_scale", "default_offset", "PD", "dt_0p005", "decimation_4", "camera", "encoder"]
    })


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, required=True); parser.add_argument("--video-root", type=Path, required=True); parser.add_argument("--upper-target-values", type=Path, required=True); args = parser.parse_args()
    run, video_root = args.run_root.resolve(), args.video_root.resolve(); run.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True); status, heartbeat = run / "status.json", run / "heartbeat.json"; log = run / "canary.log"
    write_provenance(run, video_root, args.upper_target_values)
    command = [str(PYTHON), str(RUNNER), "--run-root", str(run), "--video-root", str(video_root), "--status-path", str(status), "--heartbeat-path", str(heartbeat), "--upper-target-values", str(args.upper_target_values.resolve())]; (run / "launch_command.txt").write_text(json.dumps(command) + "\n")
    env = dict(os.environ); env.update({"PYTHONPATH": str(REPO / "src"), "XDG_CACHE_HOME": str(REPO / ".cache/xdg"), "PIP_CACHE_DIR": str(REPO / ".cache/pip"), "TMPDIR": str(REPO / ".cache/tmp")})
    initial = {"STATUS": "LAUNCHED", "BASELINE": "CP1_STANDALONE_GROUNDED_FALCON_PORT", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX", "CURRENT_STAGE": "WORKER_STARTING", "DRIVER_PID": os.getpid(), "RUN_ROOT": str(run), "VIDEO_ROOT": str(video_root), "LOG": str(log), "CP2A1_STATUS": "LAUNCHING", "CP2B_STATUS": "NOT_AUTHORIZED", "PUSHING_STARTED": "NO", "TRAINING_STARTED": "NO", "BOX_GEOMETRY_M": [1.20, .70, .80], "CANDIDATE_COUNT": 6}
    atomic_json(status, initial)
    with log.open("w", buffering=1) as stream:
        worker = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True); atomic_json(status, {**initial, "GPU_PROCESS_PID": worker.pid, "CURRENT_STAGE": "WORKER_RUNNING"}); atomic_json(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": "WORKER_RUNNING", "worker_pid": worker.pid})
        try: code = worker.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            atomic_json(status, {**initial, "STATUS": "INVALID", "CURRENT_STAGE": "TIMEOUT_30_MIN", "GPU_PROCESS_PID": worker.pid});
            try: os.killpg(os.getpgid(worker.pid), signal.SIGTERM)
            except ProcessLookupError: pass
            code = worker.wait(timeout=30)
    existing = json.loads(status.read_text()) if status.exists() else {}
    existing.update({"RETURN_CODE": code, "DRIVER_PID": os.getpid(), "GPU_PROCESS_PID": worker.pid})
    if code != 0: existing.update({"STATUS": "FAILED", "CURRENT_STAGE": "STOPPED_WITH_ERROR"})
    elif existing.get("CURRENT_STAGE") != "COMPLETED": existing.update({"STATUS": "COMPLETED", "CURRENT_STAGE": "COMPLETED"})
    atomic_json(status, existing); atomic_json(heartbeat, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": existing["CURRENT_STAGE"], "worker_pid": worker.pid, "return_code": code})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
