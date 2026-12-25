#!/usr/bin/env python3
"""Launch exactly the two requested official-ONNX canaries and stop."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
WORKER = REPO / "scripts/cp1_14zm_teacher_gait_worker.py"


def atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    output_root = args.output_root.resolve()
    status_path = run_root / "status.json"
    heartbeat_path = run_root / "heartbeat.json"
    log_path = run_root / "driver.log"
    contract_root = run_root / "contract"
    run_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    contract = load(contract_root / "contract_audit.json")
    if contract.get("status") != "PASS_OFFICIAL_CONTRACT_AUDIT":
        atomic(status_path, {"status": "BLOCKED_OFFICIAL_ONNX_OBSERVATION_CONTRACT", "stage": "CONTRACT", "training_started": False, "formal_cases_started": False})
        return 2
    worker = [str(PYTHON), str(WORKER), "--run-root", str(run_root), "--output-root", str(output_root)]
    base = {
        "status": "RUNNING",
        "stage": "UPPER_FIXED_CANARY",
        "training_started": False,
        "formal_cases_started": False,
        "driver_pid": os.getpid(),
        "driver_command": [str(PYTHON), str(Path(__file__).resolve()), "--run-root", str(run_root), "--output-root", str(output_root)],
        "run_root": str(run_root),
        "video_root": str(output_root),
        "status_path": str(status_path),
        "heartbeat_path": str(heartbeat_path),
        "log": str(log_path),
        "current_stage": "UPPER_FIXED_CANARY",
    }
    atomic(status_path, base)
    atomic(heartbeat_path, {"stage": "UPPER_FIXED_CANARY", "updated_at_utc": time.time(), "driver_pid": os.getpid()})
    env = {**os.environ, "PYTHONPATH": f"{REPO}/scripts:{REPO}/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"}
    with log_path.open("a") as stream:
        stream.write("START " + " ".join(worker) + "\n")
        process = subprocess.Popen(worker, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
        base["gpu_worker_pid"] = process.pid
        base["gpu_worker_command"] = worker
        atomic(status_path, base)
        atomic(heartbeat_path, {"stage": "UPPER_FIXED_CANARY", "updated_at_utc": time.time(), "driver_pid": os.getpid(), "gpu_worker_pid": process.pid})
        return_code = process.wait()
        stream.write(f"END rc={return_code}\n")
    worker_result = load(run_root / "teacher_gait_worker_result.json")
    final = {
        **base,
        "status": "CANARY_GENERATED" if return_code == 0 and worker_result.get("result_complete") else "CANARY_FAILED",
        "stage": "CANARY_GENERATED" if return_code == 0 and worker_result.get("result_complete") else "FAILED",
        "worker_return_code": return_code,
        "worker_result": worker_result,
        "formal_cases_started": False,
    }
    atomic(status_path, final)
    atomic(heartbeat_path, {"stage": final["stage"], "updated_at_utc": time.time(), "driver_pid": os.getpid(), "gpu_worker_pid": process.pid})
    return 0 if final["status"] == "CANARY_GENERATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
