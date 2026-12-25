#!/usr/bin/env python3
"""Run the single gated CP1.10C Candidate A repair pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
PREFLIGHT = REPO / "reports/cp1_10c/preflight_status.json"
CONTACT = REPO / "reports/cp1_10/contact_sensor_contract.json"
CANDIDATE_A_ITERATION_0 = REPO / (
    "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/"
    "candidate_A/checkpoints/iteration_0000.pt"
)

parser = argparse.ArgumentParser()
parser.add_argument("--run-root", type=Path, required=True)
args = parser.parse_args()
run_root = args.run_root.resolve()
run_root.mkdir(parents=True, exist_ok=False)
status_path = run_root / "status.json"
heartbeat_path = run_root / "heartbeat.json"
log_path = run_root / "pilot.log"


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def command_sha256(command: list[str]) -> str:
    encoded = json.dumps(command, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


preflight = json.loads(PREFLIGHT.read_text())
if preflight.get("status") != "PASS" or preflight.get("training_authorized") is not True:
    raise RuntimeError("CP1.10C preflight is not PASS")

command = [
    str(PYTHON),
    "scripts/cp1_10_worker.py",
    "--mode",
    "train",
    "--num-envs",
    "512",
    "--iterations",
    "250",
    "--run-root",
    str(run_root / "candidate_A_repair"),
    "--checkpoint",
    str(CANDIDATE_A_ITERATION_0),
    "--candidate",
    "A",
    "--cp1-10b",
    "--cp1-10c",
    "--contact-contract",
    str(CONTACT),
    "--training-phase",
    "precision",
    "--actor-lr",
    "5e-6",
    "--upper-actor-lr",
    "0",
    "--critic-lr",
    "3e-4",
    "--desired-kl",
    "0.01",
    "--checkpoint-interval",
    "50",
    "--eval-interval",
    "50",
    "--push-probability",
    "0",
    "--force-probability",
    "0",
    "--seed",
    "1701",
]
digest = command_sha256(command)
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

state = {
    "phase": "CP1_10C_BASE_VELOCITY_TRACKING_REWARD_SAFETY_REPAIR",
    "status": "STARTING",
    "stage": "candidate_A_repair_pilot",
    "pid": os.getpid(),
    "worker_pid": None,
    "tmux_session": os.environ.get("CP1_10C_TMUX_SESSION"),
    "run_root": str(run_root),
    "log": str(log_path),
    "heartbeat": str(heartbeat_path),
    "command": command,
    "command_sha256": digest,
    "PPO_STARTED": "NO",
    "candidate_A_enabled": True,
    "candidate_B_enabled": False,
    "candidate_C_enabled": False,
    "box_used": False,
    "CP3_started": False,
    "AGILE_imported": False,
    "RNN_used": False,
    "observation_590_used": False,
    "started_at_unix": time.time(),
}


def write_state(**updates) -> None:
    state.update(updates, updated_at_unix=time.time())
    atomic_json(status_path, state)


def write_heartbeat() -> None:
    atomic_json(
        heartbeat_path,
        {
            "status": state["status"],
            "stage": state["stage"],
            "pid": state["pid"],
            "worker_pid": state["worker_pid"],
            "command_sha256": digest,
            "timestamp_unix": time.time(),
        },
    )


write_state()
write_heartbeat()
with log_path.open("a") as log:
    log.write("COMMAND=" + json.dumps(command) + "\n")
    log.write("COMMAND_SHA256=" + digest + "\n")
    log.flush()
    process = subprocess.Popen(
        command,
        cwd=REPO,
        env=environment,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    write_state(status="RUNNING", worker_pid=process.pid, PPO_STARTED="YES")
    write_heartbeat()
    while True:
        try:
            return_code = process.wait(timeout=30.0)
            break
        except subprocess.TimeoutExpired:
            write_heartbeat()

worker_status_path = run_root / "candidate_A_repair/worker_status.json"
worker_status = (
    json.loads(worker_status_path.read_text()) if worker_status_path.is_file() else {}
)
final_status = worker_status.get("status", "FAILED" if return_code else "UNKNOWN")
write_state(
    status=final_status,
    return_code=return_code,
    worker_status_path=str(worker_status_path),
    iterations_completed=worker_status.get("iterations_completed"),
    early_stop_reason=worker_status.get("early_stop_reason"),
    completed_at_unix=time.time(),
)
write_heartbeat()
raise SystemExit(0 if return_code == 0 else return_code)
