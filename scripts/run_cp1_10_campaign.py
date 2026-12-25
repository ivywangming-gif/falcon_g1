#!/usr/bin/env python3
"""Run the gated CP1.10 movement-recovery campaign serially on one GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
CP17 = REPO / "runs/falcon_cp1_7_overnight_20260730_174025/checkpoints/iteration_0600.pt"
CP19 = REPO / "runs/falcon_cp1_9_training_20260731_064108/run_b_huber/checkpoints/iteration_0200.pt"
CP19_FORCE = REPO / "runs/falcon_cp1_9_training_20260731_064108/force_continuation/checkpoints/iteration_0300.pt"
REPORTS = REPO / "reports/cp1_10"

parser = argparse.ArgumentParser()
parser.add_argument("--run-root", type=Path, required=True)
ARGS = parser.parse_args()
RUN_ROOT = ARGS.run_root.resolve()
STATUS = RUN_ROOT / "status.json"
HEARTBEAT = RUN_ROOT / "heartbeat.json"
CAMPAIGN_LOG = RUN_ROOT / "campaign.log"
RUN_ROOT.mkdir(parents=True, exist_ok=False)
REPORTS.mkdir(parents=True, exist_ok=True)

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
        "XDG_CACHE_HOME": str(REPO / ".cache/cp1_10/xdg"),
        "PIP_CACHE_DIR": str(REPO / ".cache/pip"),
        "TMPDIR": str(REPO / ".cache/cp1_10/tmp"),
    }
)
for key in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR"):
    Path(environment[key]).mkdir(parents=True, exist_ok=True)


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


state = {
    "phase": "CP1_10",
    "status": "STARTING",
    "stage": "preflight",
    "started_at_unix": time.time(),
    "pid": os.getpid(),
    "run_root": str(RUN_ROOT),
    "PPO_STARTED": "NO",
    "AGILE_IMPORTED": "NO",
    "AGILE_ENV_USED": "NO",
    "AGILE_CHECKPOINT_LOADED": "NO",
}


def write_state(**updates) -> None:
    state.update(updates, updated_at_unix=time.time())
    atomic_json(STATUS, state)


stop_heartbeat = threading.Event()


def heartbeat_loop() -> None:
    while not stop_heartbeat.wait(30.0):
        atomic_json(
            HEARTBEAT,
            {
                "pid": os.getpid(),
                "stage": state.get("stage"),
                "status": state.get("status"),
                "timestamp_unix": time.time(),
            },
        )


threading.Thread(target=heartbeat_loop, daemon=True).start()
write_state(status="RUNNING")
atomic_json(HEARTBEAT, {"pid": os.getpid(), "stage": "preflight", "status": "RUNNING", "timestamp_unix": time.time()})


def execute(stage: str, command: list[str]) -> None:
    write_state(stage=stage, status="RUNNING", command=command)
    with CAMPAIGN_LOG.open("a") as log:
        log.write("\n[{}] STAGE={}\n".format(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stage))
        log.write("COMMAND=" + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        write_state(status="FAILED", failed_stage=stage, return_code=result.returncode)
        raise RuntimeError(f"{stage} failed with return code {result.returncode}")


def write_contact_markdown(report: dict) -> None:
    lines = [
        "# CP1.10 ContactSensor Contract",
        "",
        "- FOOT_CONTACT_SENSOR_STATUS: {}".format(report["FOOT_CONTACT_SENSOR_STATUS"]),
        "- CONTACT_NAME_MAPPING: {}".format(report["CONTACT_NAME_MAPPING"]),
        "- CONTACT_FORCE_NONZERO: {}".format(report["CONTACT_FORCE_NONZERO"]),
        "- STAND_BILATERAL_CONTACT: {}".format(report["STAND_BILATERAL_CONTACT"]),
        "- SINGLE_FOOT_LIFT_CONTACT_DROP: {}".format(report["SINGLE_FOOT_LIFT_CONTACT_DROP"]),
        "- WALKING_CONTACT_ALTERNATION: {}".format(report["WALKING_CONTACT_ALTERNATION"]),
        "- stand contact ratios: left={:.4f}, right={:.4f}".format(report["stand_contact_ratio_left"], report["stand_contact_ratio_right"]),
        "- lift contact ratios: left={:.4f}, right={:.4f}".format(report["lift_contact_ratio_left"], report["lift_contact_ratio_right"]),
        "",
        "Robot and ContactSensor indices were resolved independently by exact body name.",
    ]
    (REPORTS / "contact_sensor_contract.md").write_text("\n".join(lines) + "\n")


def write_movement_markdown(report: dict) -> None:
    lines = [
        "# CP1.10 Current Policy Movement Audit",
        "",
        "| checkpoint | condition | falls | wrong | stall | median utilization |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["evaluations"]:
        lines.append(
            "| {} | {} | {} | {} | {} | {:.4f} |".format(row["checkpoint_label"], row["condition"], row["fall_count"], row["wrong_direction_count"], row["stall_count"], row["median_command_utilization"])
        )
    lines.extend(
        [
            "",
            "Signed velocity, net displacement, desired displacement, yaw change, and linear/yaw utilization are retained in the JSON rows.",
        ]
    )
    (REPORTS / "current_policy_movement_audit.md").write_text("\n".join(lines) + "\n")


def worker(stage: str, arguments: list[str]) -> None:
    execute(stage, [str(PYTHON), "scripts/cp1_10_worker.py", *arguments])


try:
    contact_root = RUN_ROOT / "contact_contract"
    worker(
        "contact_sensor_contract",
        [
            "--mode", "contact", "--num-envs", "16", "--run-root", str(contact_root),
            "--checkpoint", str(CP17), "--candidate", "legacy",
            "--push-probability", "0", "--force-probability", "0",
        ],
    )
    contact = json.loads((contact_root / "contact_16.json").read_text())
    atomic_json(REPORTS / "contact_sensor_contract.json", contact)
    write_contact_markdown(contact)

    checkpoints = [("cp1_7_iteration_0600", CP17), ("cp1_9_huber_iteration_0200", CP19), ("cp1_9_force_iteration_0300", CP19_FORCE)]
    conditions = [
        ("neutral_no_force", False, 0.0),
        ("push_ready_no_force", True, 0.0),
        ("push_ready_10n", True, 10.0),
    ]
    evaluations = []
    for checkpoint_label, checkpoint in checkpoints:
        for condition, push_ready, force_n in conditions:
            target = RUN_ROOT / "movement_audit" / checkpoint_label / condition
            arguments = [
                "--mode", "eval", "--num-envs", "69", "--run-root", str(target),
                "--checkpoint", str(checkpoint), "--candidate", "legacy",
                "--eval-steps", "500", "--eval-seed-count", "3",
                "--force-n", str(force_n), "--push-probability", "0", "--force-probability", "0",
            ]
            if push_ready:
                arguments.append("--push-ready")
            worker(f"audit_{checkpoint_label}_{condition}", arguments)
            result = json.loads((target / "eval_69.json").read_text())
            result["checkpoint_label"] = checkpoint_label
            result["condition"] = condition
            evaluations.append(result)
    audit = {
        "status": "COMPLETE",
        "evaluation_count": len(evaluations),
        "checkpoints": [{"label": label, "path": str(path)} for label, path in checkpoints],
        "conditions": [item[0] for item in conditions],
        "evaluations": evaluations,
    }
    atomic_json(REPORTS / "current_policy_movement_audit.json", audit)
    write_movement_markdown(audit)

    sanity_name = "cp1_10_sanity_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    existing = set((REPO / "logs/rsl_rl/g1_flat").glob("**/model_*.pt"))
    execute(
        "official_g1_sanity_training",
        [
            str(PYTHON),
            "third_party/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py",
            "--task", "Isaac-Velocity-Flat-G1-v0",
            "--num_envs", "256",
            "--max_iterations", "300",
            "--run_name", sanity_name,
            "--seed", "1910",
            "--headless",
            "env.events.base_external_force_torque=null",
            "env.events.push_robot=null",
        ],
    )
    produced = sorted(
        set((REPO / "logs/rsl_rl/g1_flat").glob("**/model_*.pt")) - existing,
        key=lambda path: path.stat().st_mtime,
    )
    if not produced:
        raise RuntimeError("official G1 sanity training produced no checkpoint")
    official_checkpoint = produced[-1]
    execute(
        "official_g1_sanity_evaluation",
        [
            str(PYTHON), "scripts/cp1_10_isaaclab_sanity.py",
            "--checkpoint", str(official_checkpoint),
            "--num-envs", "16", "--steps", "500",
            "--run-root", str(REPORTS), "--seed", "1910", "--headless",
        ],
    )
    sanity = json.loads((REPORTS / "isaaclab_g1_sanity.json").read_text())
    if sanity["PHYSICS_OR_ASSET_STACK_STATUS"] != "PASS":
        write_state(status="BLOCKED", stage="physics_or_asset_stack", reason="OFFICIAL_G1_SANITY_FAIL")
        raise SystemExit(2)
    if contact["FOOT_CONTACT_SENSOR_STATUS"] != "PASS":
        write_state(status="BLOCKED", stage="contact_sensor_contract", reason="FALCON_CONTACT_SENSOR_FAIL")
        raise SystemExit(2)

    state["PPO_STARTED"] = "YES"
    candidates = [
        ("candidate_a_warmstart", "warmstart", 400),
        ("candidate_b_fresh", "fresh", 600),
    ]
    candidate_results = []
    for label, candidate, iterations in candidates:
        target = RUN_ROOT / label
        worker(
            f"train_{label}",
            [
                "--mode", "train", "--num-envs", "512", "--iterations", str(iterations),
                "--run-root", str(target), "--checkpoint", str(CP19),
                "--candidate", candidate, "--contact-contract", str(REPORTS / "contact_sensor_contract.json"),
                "--training-phase", "precision", "--actor-lr", "1e-5", "--critic-lr", "3e-4",
                "--checkpoint-interval", "50", "--push-probability", "0", "--force-probability", "0",
            ],
        )
        checkpoints_out = sorted((target / "checkpoints").glob("iteration_*.pt"))
        if not checkpoints_out:
            raise RuntimeError(f"{label} produced no checkpoint")
        validations = []
        for validation_checkpoint in checkpoints_out:
            iteration_text = validation_checkpoint.stem.split("_")[-1]
            if int(iteration_text) == 0 or int(iteration_text) % 50:
                continue
            validation_root = target / "validation" / iteration_text
            worker(
                f"validate_{label}_{iteration_text}",
                [
                    "--mode", "eval", "--num-envs", "69", "--run-root", str(validation_root),
                    "--checkpoint", str(validation_checkpoint), "--candidate", candidate,
                    "--contact-contract", str(REPORTS / "contact_sensor_contract.json"),
                    "--eval-steps", "500", "--eval-seed-count", "3",
                    "--push-probability", "0", "--force-probability", "0",
                ],
            )
            validation = json.loads((validation_root / "eval_69.json").read_text())
            validation["checkpoint"] = str(validation_checkpoint)
            validations.append(validation)
        if not validations:
            raise RuntimeError(f"{label} produced no 50-iteration validation")
        validations.sort(
            key=lambda item: (
                item["fall_count"], item["wrong_direction_count"], item["stall_count"],
                -item["median_command_utilization"], item["integrated_heading_error_mean"],
                item["final_cross_track_mean"], item["raw_along_axis_rmse_mean"],
            )
        )
        atomic_json(target / "validation_index.json", {"validations": validations})
        selected_checkpoint = Path(validations[0]["checkpoint"])
        eval_root = target / "heldout"
        worker(
            f"heldout_{label}",
            [
                "--mode", "eval", "--num-envs", "115", "--run-root", str(eval_root),
                "--checkpoint", str(selected_checkpoint), "--candidate", candidate,
                "--contact-contract", str(REPORTS / "contact_sensor_contract.json"),
                "--eval-steps", "500", "--eval-seed-count", "5",
                "--push-probability", "0", "--force-probability", "0",
            ],
        )
        result = json.loads((eval_root / "eval_115.json").read_text())
        result["label"] = label
        result["candidate_kind"] = candidate
        result["selected_checkpoint"] = str(selected_checkpoint)
        candidate_results.append(result)

    def action_fraction(result: dict) -> float:
        denominator = result["physics_samples_per_env"] * 115 * 29
        return result["action_clip_count"] / max(denominator, 1)

    def torque_fraction(result: dict) -> float:
        denominator = result["physics_samples_per_env"] * 115 * 29
        return result["torque_saturation_count"] / max(denominator, 1)

    def displacement_error(result: dict) -> float:
        return sum(abs(row["along_track_displacement"] - row["desired_along_displacement"]) for row in result["rows"]) / len(result["rows"])

    def rank_key(result: dict):
        return (
            result["fall_count"],
            result["wrong_direction_count"],
            result["stall_count"],
            -result["median_command_utilization"],
            displacement_error(result),
            result["integrated_heading_error_mean"],
            result["final_cross_track_mean"],
            result["raw_along_axis_rmse_mean"],
            result["foot_slip_mean"],
            action_fraction(result) + torque_fraction(result),
        )

    candidate_results.sort(key=rank_key)
    selected = candidate_results[0]
    selected["movement_gate"] = {
        "fall_count": selected["fall_count"],
        "wrong_direction_count": selected["wrong_direction_count"],
        "stall_count": selected["stall_count"],
        "median_command_utilization": selected["median_command_utilization"],
        "contact_telemetry_valid": contact["FOOT_CONTACT_SENSOR_STATUS"] == "PASS",
        "action_clip_fraction": action_fraction(selected),
        "torque_saturation_fraction": torque_fraction(selected),
    }
    gate = (
        selected["fall_count"] == 0
        and selected["wrong_direction_count"] == 0
        and selected["stall_count"] == 0
        and selected["median_command_utilization"] >= 0.60
        and action_fraction(selected) < 0.01
        and torque_fraction(selected) < 0.02
    )
    selection = {"status": "PASS" if gate else "FAIL", "selected": selected, "candidates": candidate_results}
    atomic_json(REPORTS / "candidate_selection.json", selection)
    if not gate:
        write_state(status="BLOCKED", stage="movement_gate", reason="NO_CANDIDATE_PASSED_MOVEMENT_GATE")
        raise SystemExit(2)

    candidate_kind = selected["candidate_kind"]
    checkpoint = Path(selected["selected_checkpoint"])
    push_root = RUN_ROOT / "push_ready_continuation"
    worker(
        "push_ready_continuation",
        [
            "--mode", "train", "--num-envs", "512", "--iterations", "200",
            "--run-root", str(push_root), "--checkpoint", str(checkpoint),
            "--candidate", candidate_kind, "--contact-contract", str(REPORTS / "contact_sensor_contract.json"),
            "--training-phase", "force", "--actor-lr", "5e-6", "--upper-actor-lr", "0",
            "--checkpoint-interval", "50", "--push-probability", "1", "--force-probability", "0",
        ],
    )
    push_checkpoint = sorted((push_root / "checkpoints").glob("iteration_*.pt"))[-1]
    force_root = RUN_ROOT / "force_continuation"
    worker(
        "force_continuation",
        [
            "--mode", "train", "--num-envs", "512", "--iterations", "300",
            "--run-root", str(force_root), "--checkpoint", str(push_checkpoint),
            "--candidate", candidate_kind, "--contact-contract", str(REPORTS / "contact_sensor_contract.json"),
            "--training-phase", "force", "--actor-lr", "5e-6", "--upper-actor-lr", "0",
            "--checkpoint-interval", "50", "--push-probability", "1", "--force-probability", "0.5",
        ],
    )
    write_state(status="COMPLETE", stage="complete", selected_checkpoint=str(checkpoint))
except SystemExit:
    raise
except Exception as error:
    write_state(status="FAILED", error_type=type(error).__name__, error=str(error))
    raise
finally:
    stop_heartbeat.set()
    atomic_json(
        HEARTBEAT,
        {
            "pid": os.getpid(),
            "stage": state.get("stage"),
            "status": state.get("status"),
            "timestamp_unix": time.time(),
            "final": True,
        },
    )
