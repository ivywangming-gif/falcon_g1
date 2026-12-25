#!/usr/bin/env python3
"""Serial detached-stage orchestrator for the CP1.10C no-training census."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time


REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
RESOLVER = REPO / ".pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt"
CP1_10B_ROOT = REPO / "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205"
A0 = CP1_10B_ROOT / "candidate_A/checkpoints/iteration_0000.pt"
A1000 = CP1_10B_ROOT / "candidate_A/checkpoints/iteration_1000.pt"
REPORT = REPO / "reports/cp1_10c/policy_census.json"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--run-root", type=Path, required=True)
parser.add_argument("--launch-command", required=True)
args = parser.parse_args()
run_root = args.run_root.resolve()
run_root.mkdir(parents=True, exist_ok=False)
status_path = run_root / "status.json"
heartbeat_path = run_root / "heartbeat.json"
log_path = run_root / "census.log"

environment = os.environ.copy()
environment.update(
    {
        "PYTHONPATH": ":".join(
            [
                str(REPO / "src"),
                str(REPO / "third_party/IsaacLab/source/isaaclab"),
                str(REPO / "third_party/IsaacLab/source/isaaclab_tasks"),
                str(REPO / "third_party/IsaacLab/source/isaaclab_rl"),
            ]
        ),
        "XDG_CACHE_HOME": str(REPO / ".cache/cp1_10c/xdg"),
        "PIP_CACHE_DIR": str(REPO / ".cache/pip"),
        "TMPDIR": str(REPO / ".cache/cp1_10c/tmp"),
    }
)
for key in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR"):
    Path(environment[key]).mkdir(parents=True, exist_ok=True)

state = {
    "phase": "CP1_10C_NO_TRAINING_POLICY_CENSUS",
    "status": "STARTING",
    "stage": "initialization",
    "pid": os.getpid(),
    "run_root": str(run_root),
    "started_at_unix": time.time(),
    "launch_command": args.launch_command,
    "launch_command_sha256": sha256_text(args.launch_command),
    "training_started": False,
    "candidate_B_enabled": False,
    "box_used": False,
    "CP3_started": False,
    "AGILE_imported": False,
}


def write_state(**updates) -> None:
    state.update(updates, updated_at_unix=time.time())
    atomic_json(status_path, state)


stop_heartbeat = threading.Event()


def heartbeat() -> None:
    while not stop_heartbeat.wait(30.0):
        atomic_json(
            heartbeat_path,
            {
                "pid": os.getpid(),
                "stage": state["stage"],
                "status": state["status"],
                "timestamp_unix": time.time(),
            },
        )


def execute(label: str, extra: list[str]) -> dict:
    target = run_root / label
    command = [
        str(PYTHON),
        "scripts/cp1_10c_census_worker.py",
        "--mode", "census",
        "--num-envs", "16",
        "--eval-steps", "250",
        "--run-root", str(target),
        "--seed", "1710",
        "--push-probability", "0",
        "--force-probability", "0",
        *extra,
    ]
    write_state(stage=label, status="RUNNING", command=command)
    with log_path.open("a") as log:
        log.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] STAGE={label}\n")
        log.write("COMMAND=" + " ".join(command) + "\n")
        log.flush()
        completed = subprocess.run(
            command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT
        )
    if completed.returncode:
        raise RuntimeError(f"{label} failed with return code {completed.returncode}")
    report = json.loads((target / "census.json").read_text())
    if report.get("status") != "PASS_CENSUS_COMPLETED":
        raise RuntimeError(f"{label} census report failed: {report}")
    return report


threading.Thread(target=heartbeat, daemon=True).start()
write_state(status="RUNNING")
atomic_json(
    heartbeat_path,
    {"pid": os.getpid(), "stage": "initialization", "status": "RUNNING", "timestamp_unix": time.time()},
)

try:
    policies = {
        "official_falcon_onnx": execute(
            "official_falcon_onnx",
            ["--candidate", "legacy", "--cp1-10b", "--onnx", str(ONNX)],
        ),
        "official_isaaclab_resolver_checkpoint": execute(
            "official_isaaclab_resolver_checkpoint",
            ["--candidate", "legacy", "--checkpoint", str(RESOLVER)],
        ),
        "candidate_A_iteration_0000": execute(
            "candidate_A_iteration_0000",
            ["--candidate", "A", "--cp1-10b", "--checkpoint", str(A0), "--onnx", str(ONNX)],
        ),
        "candidate_A_iteration_1000": execute(
            "candidate_A_iteration_1000",
            ["--candidate", "A", "--cp1-10b", "--checkpoint", str(A1000), "--onnx", str(ONNX)],
        ),
    }
    all_complete = all(item["status"] == "PASS_CENSUS_COMPLETED" for item in policies.values())
    harness_pass = all(item["command_harness_status"] == "PASS" for item in policies.values())
    selection_rule_pass = all(
        row["confirmation_run"]
        == (row["five_second"]["screening_classification"] in {"PASS", "BORDERLINE"})
        for item in policies.values()
        for row in item["rows"]
    )
    report = {
        "phase": "CP1_10C_BASE_VELOCITY_TRACKING_REWARD_SAFETY_REPAIR",
        "stage": "NO_TRAINING_POLICY_CENSUS",
        "status": "PASS" if all_complete and harness_pass and selection_rule_pass else "FAIL",
        "policy_count": len(policies),
        "case_count_per_policy": 41,
        "five_second_screening": True,
        "ten_second_confirmation_only_for_pass_or_borderline": selection_rule_pass,
        "command_harness_status": "PASS" if harness_pass else "FAIL",
        "policies": policies,
        "training_started": False,
        "candidate_B_enabled": False,
        "candidate_C_enabled": False,
        "observation_590_used": False,
        "RNN_used": False,
        "box_used": False,
        "CP3_started": False,
        "AGILE_imported": False,
        "source_run_root": str(run_root),
    }
    atomic_json(REPORT, report)
    write_state(status="COMPLETE", stage="complete", report=str(REPORT))
except BaseException as error:
    write_state(
        status="FAILED",
        failed_stage=state["stage"],
        error_type=type(error).__name__,
        error=str(error),
    )
    raise
finally:
    stop_heartbeat.set()
    atomic_json(
        heartbeat_path,
        {"pid": os.getpid(), "stage": state["stage"], "status": state["status"], "timestamp_unix": time.time()},
    )
