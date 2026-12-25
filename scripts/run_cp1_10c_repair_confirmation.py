#!/usr/bin/env python3
"""Confirm the stopped CP1.10C repair checkpoint without further training."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
PILOT_ROOT = REPO / "runs/falcon_cp1_10c_repair_20260801_094255"
CHECKPOINT = PILOT_ROOT / "candidate_A_repair/checkpoints/iteration_0050.pt"
CONTACT = REPO / "reports/cp1_10/contact_sensor_contract.json"
RESULT = REPO / "reports/cp1_10c/repair_pilot_result.json"

parser = argparse.ArgumentParser()
parser.add_argument("--run-root", type=Path, required=True)
args = parser.parse_args()
run_root = args.run_root.resolve()
run_root.mkdir(parents=True, exist_ok=False)
status_path = run_root / "status.json"
heartbeat_path = run_root / "heartbeat.json"
log_path = run_root / "confirmation.log"
census_root = run_root / "candidate_A_iteration_0050"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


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
for name in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR"):
    Path(environment[name]).mkdir(parents=True, exist_ok=True)

command = [
    str(PYTHON),
    "scripts/cp1_10c_census_worker.py",
    "--mode",
    "census",
    "--num-envs",
    "16",
    "--eval-steps",
    "250",
    "--run-root",
    str(census_root),
    "--seed",
    "1710",
    "--push-probability",
    "0",
    "--force-probability",
    "0",
    "--candidate",
    "A",
    "--cp1-10b",
    "--cp1-10c",
    "--checkpoint",
    str(CHECKPOINT),
    "--contact-contract",
    str(CONTACT),
]
command_sha = hashlib.sha256(
    json.dumps(command, separators=(",", ":")).encode()
).hexdigest()
state = {
    "phase": "CP1_10C_REPAIR_PILOT_NO_TRAINING_CONFIRMATION",
    "status": "RUNNING",
    "stage": "candidate_A_iteration_0050_census",
    "pid": os.getpid(),
    "worker_pid": None,
    "tmux_session": os.environ.get("CP1_10C_TMUX_SESSION"),
    "run_root": str(run_root),
    "log": str(log_path),
    "command": command,
    "command_sha256": command_sha,
    "training_started": False,
    "candidate_B_enabled": False,
    "box_used": False,
    "CP3_started": False,
    "AGILE_imported": False,
    "started_at_unix": time.time(),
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
                "status": state["status"],
                "stage": state["stage"],
                "pid": state["pid"],
                "worker_pid": state["worker_pid"],
                "timestamp_unix": time.time(),
            },
        )


write_state()
atomic_json(
    heartbeat_path,
    {
        "status": state["status"],
        "stage": state["stage"],
        "pid": state["pid"],
        "worker_pid": None,
        "timestamp_unix": time.time(),
    },
)
threading.Thread(target=heartbeat, daemon=True).start()

try:
    with log_path.open("a") as log:
        log.write("COMMAND=" + json.dumps(command) + "\n")
        log.write("COMMAND_SHA256=" + command_sha + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        write_state(worker_pid=process.pid)
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"census worker failed with return code {return_code}")
    census_path = census_root / "census.json"
    census = json.loads(census_path.read_text())
    if census.get("status") != "PASS_CENSUS_COMPLETED":
        raise RuntimeError("iteration-50 census did not complete")

    pilot_status = json.loads((PILOT_ROOT / "status.json").read_text())
    validation = pilot_status.get("iterations_completed")
    worker_status = json.loads(
        (PILOT_ROOT / "candidate_A_repair/worker_status.json").read_text()
    )
    validation_50 = worker_status["latest_metrics"]["validation_50"]
    classifications = Counter(
        row["five_second"]["screening_classification"] for row in census["rows"]
    )
    stand = next(row for row in census["rows"] if row["case"] == "stand")
    gates = {
        "pilot_reached_iteration_50": validation == 50,
        "pilot_early_stopped": pilot_status.get("status") == "EARLY_STOPPED",
        "stand_rollout_gate": validation_50["stand_horizontal_speed"] <= 0.1,
        "positive_reward_dominance_gate": (
            validation_50["dominant_positive_reward_fraction"] <= 0.5
        ),
        "utilization_0_1_gate": (
            validation_50["mean_0_1_command_utilization"] <= 2.0
        ),
        "termination_trend_gate": not validation_50[
            "termination_consecutively_worsening"
        ],
        "upper_actor_frozen": worker_status["latest_metrics"][
            "upper_actor_frozen_contract"
        ],
        "deterministic_census_completed": census["case_count"] == 41,
        "deterministic_command_harness": census["command_harness_status"] == "PASS",
    }
    result = {
        "phase": "CP1_10C_BASE_VELOCITY_TRACKING_REWARD_SAFETY_REPAIR",
        "status": "PILOT_FAIL_EARLY_STOP",
        "selected_candidate": None,
        "repair_pilot_continuation_authorized": False,
        "pilot_run_root": str(PILOT_ROOT),
        "pilot_status": pilot_status,
        "iteration_50_validation": validation_50,
        "iteration_50_checkpoint": str(CHECKPOINT),
        "iteration_50_census": {
            "path": str(census_path),
            "classification_counts": dict(sorted(classifications.items())),
            "ten_second_confirmation_count": census[
                "ten_second_confirmation_count"
            ],
            "stand": stand,
        },
        "gates": gates,
        "training_started_by_confirmation": False,
        "candidate_B_enabled": False,
        "box_used": False,
        "CP3_started": False,
        "AGILE_imported": False,
    }
    atomic_json(RESULT, result)
    write_state(status="COMPLETE", stage="complete", report=str(RESULT))
except BaseException as error:
    write_state(
        status="FAILED",
        error_type=type(error).__name__,
        error=str(error),
    )
    raise
finally:
    stop_heartbeat.set()
    atomic_json(
        heartbeat_path,
        {
            "status": state["status"],
            "stage": state["stage"],
            "pid": state["pid"],
            "worker_pid": state["worker_pid"],
            "timestamp_unix": time.time(),
        },
    )
