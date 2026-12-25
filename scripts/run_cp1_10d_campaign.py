#!/usr/bin/env python3
"""Single detached staged campaign driver for CP1.10D."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
from typing import Any

import numpy as np

from falcon_g1.cp1_10d_curriculum import ANCHOR_CASES, enabled_case_names


REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
REPORT_ROOT = REPO / "reports/cp1_10d"
A0 = REPO / (
    "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/"
    "candidate_A/checkpoints/iteration_0000.pt"
)
ONNX = Path(
    "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/"
    "sim2real/models/falcon/g1_29dof.onnx"
)
CONTACT = REPO / "reports/cp1_10/contact_sensor_contract.json"
A0_CENSUS = REPORT_ROOT.parent / "cp1_10c/policy_census.json"
INITIAL_RESIDUAL = REPO / ".cache/cp1_10d/residual_contract_roundtrip.pt"
STAGE_END = {"R0": 20, "R1": 60, "R2": 100, "R3": 140}
STAGE_START = {"R0": 0, "R1": 20, "R2": 60, "R3": 100}
STAGES = ("R0", "R1", "R2", "R3")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def command_sha256(command: list[str]) -> str:
    encoded = json.dumps(command, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> dict[str, str]:
    result = os.environ.copy()
    result.update(
        {
            "PYTHONPATH": ":".join(
                [
                    str(REPO / "src"),
                    str(REPO / "third_party/IsaacLab/source/isaaclab"),
                    str(REPO / "third_party/IsaacLab/source/isaaclab_tasks"),
                    str(REPO / "third_party/IsaacLab/source/isaaclab_rl"),
                ]
            ),
            "XDG_CACHE_HOME": str(REPO / ".cache/cp1_10d/xdg"),
            "PIP_CACHE_DIR": str(REPO / ".cache/pip"),
            "TMPDIR": str(REPO / ".cache/cp1_10d/tmp"),
        }
    )
    for name in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR"):
        Path(result[name]).mkdir(parents=True, exist_ok=True)
    return result


def baseline_rows() -> dict[str, dict[str, Any]]:
    census = load_json(A0_CENSUS)["policies"]["candidate_A_iteration_0000"]
    return {row["case"]: row for row in census["rows"]}


def census_rows(census: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case"]: row for row in census["rows"]}


def baseline_height_p01(row: dict[str, Any], duration: str = "five_second") -> float:
    stored = row[duration].get("root_height_p01")
    if stored is not None:
        return float(stored)
    path = Path(row[duration]["telemetry_path"])
    with np.load(path) as data:
        return float(np.quantile(np.asarray(data["root_height"], dtype=np.float64), 0.01))


def effective(row: dict[str, Any]) -> dict[str, Any]:
    return row["ten_second"] or row["five_second"]


def anchor_checks(
    census: dict[str, Any],
    baseline: dict[str, dict[str, Any]],
    full: bool,
    baseline_source: str,
) -> dict[str, Any]:
    current = census_rows(census)
    details = {}
    for name in ANCHOR_CASES:
        if name not in current:
            continue
        candidate_row = current[name]
        baseline_row = baseline[name]
        candidate_five = candidate_row["five_second"]
        baseline_five = baseline_row["five_second"]
        termination_ok = (
            candidate_five["termination_event_count"]
            <= baseline_five["termination_event_count"]
        )
        unique_ok = (
            candidate_five["unique_env_failure_count"]
            <= baseline_five["unique_env_failure_count"]
        )
        height_baseline = baseline_height_p01(baseline_row)
        height_ok = candidate_five["root_height_p01"] >= height_baseline - 1.0e-6
        confirmation_ok = True
        if full and candidate_row["ten_second"] is not None:
            baseline_ten = baseline_row["ten_second"]
            confirmation_ok = bool(
                baseline_ten is not None
                and candidate_row["ten_second"]["termination_event_count"]
                <= baseline_ten["termination_event_count"]
                and candidate_row["ten_second"]["unique_env_failure_count"]
                <= baseline_ten["unique_env_failure_count"]
            )
        details[name] = {
            "baseline_source": baseline_source,
            "termination_not_above_A0": termination_ok,
            "unique_failure_not_above_A0": unique_ok,
            "root_height_p01_not_below_A0": height_ok,
            "confirmation_not_above_A0": confirmation_ok,
            "candidate_root_height_p01": candidate_five["root_height_p01"],
            "A0_root_height_p01": height_baseline,
        }
    return {
        "status": "PASS"
        if len(details) == len(ANCHOR_CASES)
        and all(all(value for key, value in row.items() if isinstance(value, bool)) for row in details.values())
        else "FAIL",
        "details": details,
    }


def basic_gate(census: dict[str, Any]) -> dict[str, Any]:
    rows = [row["five_second"] for row in census.get("rows", [])]
    checks = {
        "worker_completed": census.get("status") == "PASS_CENSUS_COMPLETED",
        "normal_close": census.get("normal_close") is True,
        "command_harness": census.get("command_harness_status") == "PASS",
        "all_finite": bool(rows) and all(row.get("all_finite") for row in rows),
        "action_bounds": bool(rows)
        and all(row.get("action_clip_fraction", 1.0) < 0.03 for row in rows),
        "torque_quality": bool(rows)
        and all(row.get("torque_saturation_fraction", 1.0) < 0.05 for row in rows),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def stand_safety_gate(census: dict[str, Any], stage: str) -> dict[str, Any]:
    rows = census_rows(census)
    if "stand" not in rows:
        return {"status": "FAIL", "checks": {"stand_case_present": False}}
    stand = effective(rows["stand"])
    limit = 0.08 if stage == "R0" else 0.05
    horizontal_speed = math.hypot(stand["mean_body_vx"], stand["mean_body_vy"])
    abs_yaw_rate = abs(stand["mean_body_wz"])
    checks = {
        "stand_case_present": True,
        "stand_horizontal_speed_within_limit": horizontal_speed <= limit,
        "stand_yaw_rate_within_limit": abs_yaw_rate <= limit,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "horizontal_speed": horizontal_speed,
        "abs_yaw_rate": abs_yaw_rate,
        "limit": limit,
    }


def stage_promotion(
    stage: str,
    census: dict[str, Any],
    baseline: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    basic = basic_gate(census)
    anchors = anchor_checks(
        census,
        baseline,
        full=True,
        baseline_source=str(A0_CENSUS),
    )
    rows = {row["case"]: row for row in census["rows"]}
    stand = effective(rows["stand"])
    stand_speed = math.hypot(stand["mean_body_vx"], stand["mean_body_vy"])
    stand_yaw = abs(stand["mean_body_wz"])
    checks: dict[str, bool] = {
        "basic_gate": basic["status"] == "PASS",
        "anchor_preservation": anchors["status"] == "PASS",
        "stand_horizontal_speed": stand_speed <= (0.08 if stage == "R0" else 0.05),
        "stand_yaw_rate": stand_yaw <= (0.08 if stage == "R0" else 0.05),
    }
    axis_details = {}
    low_speed_details = {}
    arc_details = {}
    if stage != "R0":
        for name in enabled_case_names(stage):
            if name == "stand":
                continue
            row = effective(rows[name])
            command = rows[name]["command"]
            utilization = row["along_axis_utilization"]
            axis_ok = (
                isinstance(utilization, (int, float))
                and math.isfinite(utilization)
                and 0.5 <= utilization <= 1.5
            )
            if command[2] and (command[0] or command[1]):
                yaw_utilization = row["yaw_utilization"]
                axis_ok = axis_ok and 0.5 <= yaw_utilization <= 1.5
                arc_details[name] = {
                    "linear_utilization": utilization,
                    "yaw_utilization": yaw_utilization,
                    "both_directions_and_range": axis_ok,
                    "lateral_drift": row.get("arc_lateral_drift_mean_abs"),
                }
            axis_details[name] = {"utilization": utilization, "passed": axis_ok}
            magnitude = max(abs(value) for value in command)
            if magnitude in (0.1, 0.2):
                baseline_rmse = baseline[name]["five_second"]["along_axis_rmse"]
                low_speed_ok = (
                    row["along_axis_rmse"] < magnitude
                    and row["along_axis_rmse"] < baseline_rmse
                )
                low_speed_details[name] = {
                    "rmse": row["along_axis_rmse"],
                    "command_magnitude": magnitude,
                    "A0_rmse": baseline_rmse,
                    "passed": low_speed_ok,
                }
        checks["all_enabled_axes_direction_and_utilization"] = all(
            row["passed"] for row in axis_details.values()
        )
        checks["low_speed_rmse_signal_and_A0_improvement"] = bool(low_speed_details) and all(
            row["passed"] for row in low_speed_details.values()
        )
        checks["stand_zero_termination"] = stand["termination_event_count"] == 0
    if stage == "R3":
        checks["arcs_track_linear_and_yaw"] = len(arc_details) == 10 and all(
            row["both_directions_and_range"] for row in arc_details.values()
        )
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "stage": stage,
        "checks": checks,
        "stand": {
            "horizontal_speed": stand_speed,
            "abs_yaw_rate": stand_yaw,
            "termination_event_count": stand["termination_event_count"],
        },
        "anchor_preservation": anchors,
        "enabled_axis_details": axis_details,
        "low_speed_details": low_speed_details,
        "arc_details": arc_details,
    }


class Campaign:
    def __init__(self, run_root: Path):
        self.root = run_root.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.log_path = self.root / "campaign.log"
        self.status_path = self.root / "status.json"
        self.heartbeat_path = self.root / "heartbeat.json"
        self.env = environment()
        self.state: dict[str, Any] = {
            "phase": "CP1_10D_ANCHOR_PRESERVING_LOW_SPEED_TRACKING_REPAIR",
            "status": "STARTING",
            "stage": "R0",
            "driver_pid": os.getpid(),
            "worker_pid": None,
            "iterations_completed": 0,
            "max_iterations": 140,
            "start_checkpoint": str(A0),
            "official_lower_frozen": True,
            "upper_actor_frozen": True,
            "residual_only": True,
            "candidate_B_enabled": False,
            "candidate_C_enabled": False,
            "box_used": False,
            "CP3_started": False,
            "AGILE_imported": False,
            "RNN_used": False,
            "observation_590_used": False,
            "started_at_unix": time.time(),
        }
        self.stop_heartbeat = threading.Event()

    def write_state(self, **updates) -> None:
        self.state.update(updates, updated_at_unix=time.time())
        atomic_json(self.status_path, self.state)

    def heartbeat(self) -> None:
        while not self.stop_heartbeat.wait(30.0):
            atomic_json(
                self.heartbeat_path,
                {
                    "status": self.state["status"],
                    "stage": self.state["stage"],
                    "driver_pid": os.getpid(),
                    "worker_pid": self.state.get("worker_pid"),
                    "iterations_completed": self.state["iterations_completed"],
                    "timestamp_unix": time.time(),
                },
            )

    def execute(self, label: str, command: list[str], report_path: Path) -> dict[str, Any]:
        self.write_state(status="RUNNING", active_task=label, active_command=command)
        with self.log_path.open("a") as log:
            log.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {label}\n")
            log.write("COMMAND=" + json.dumps(command) + "\n")
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=REPO,
                env=self.env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            self.write_state(worker_pid=process.pid)
            while True:
                try:
                    return_code = process.wait(timeout=30.0)
                    break
                except subprocess.TimeoutExpired:
                    atomic_json(
                        self.heartbeat_path,
                        {
                            "status": "RUNNING",
                            "stage": self.state["stage"],
                            "active_task": label,
                            "driver_pid": os.getpid(),
                            "worker_pid": process.pid,
                            "iterations_completed": self.state["iterations_completed"],
                            "timestamp_unix": time.time(),
                        },
                    )
        self.write_state(worker_pid=None)
        if return_code != 0 or not report_path.is_file():
            raise RuntimeError(f"{label} failed with return code {return_code}")
        return load_json(report_path)


def train_command(root: Path, stage: str, checkpoint: Path) -> list[str]:
    return [
        str(PYTHON),
        "scripts/cp1_10d_train_worker.py",
        "--mode",
        "train",
        "--num-envs",
        "512",
        "--iterations",
        "10",
        "--run-root",
        str(root),
        "--checkpoint",
        str(A0),
        "--residual-checkpoint",
        str(checkpoint),
        "--candidate",
        "A",
        "--cp1-10b",
        "--cp1-10d",
        "--cp1-10d-stage",
        stage,
        "--onnx",
        str(ONNX),
        "--contact-contract",
        str(CONTACT),
        "--actor-lr",
        "5e-6",
        "--upper-actor-lr",
        "0",
        "--critic-lr",
        "3e-4",
        "--desired-kl",
        "0.01",
        "--push-probability",
        "0",
        "--force-probability",
        "0",
        "--seed",
        "1710",
    ]


def census_command(root: Path, stage: str, checkpoint: Path, full: bool) -> list[str]:
    command = [
        str(PYTHON),
        "scripts/cp1_10d_census_worker.py",
        "--mode",
        "census",
        "--num-envs",
        "16",
        "--eval-steps",
        "250",
        "--run-root",
        str(root),
        "--checkpoint",
        str(A0),
        "--residual-checkpoint",
        str(checkpoint),
        "--candidate",
        "A",
        "--cp1-10b",
        "--cp1-10d",
        "--cp1-10d-stage",
        stage,
        "--onnx",
        str(ONNX),
        "--contact-contract",
        str(CONTACT),
        "--push-probability",
        "0",
        "--force-probability",
        "0",
        "--seed",
        "1710",
    ]
    if full:
        command.append("--cp1-10d-confirm")
    return command


def write_final_status(
    status: str,
    highest_stage: str | None,
    checkpoint: Path | None,
    next_gate: str,
) -> None:
    d0 = load_json(REPORT_ROOT / "baseline_identity_audit.json")
    payload = {
        "CP1_10D_STATUS": status,
        "BASELINE_IDENTITY_CLASSIFICATION": d0["classification"],
        "REWARD_MARGIN_STATUS": load_json(REPORT_ROOT / "reward_margin_contract.json")["status"],
        "STAND_REWARD_STATUS": load_json(REPORT_ROOT / "stand_reward_contract.json")["status"],
        "HEIGHT_SAFETY_STATUS": load_json(REPORT_ROOT / "height_safety_contract.json")["status"],
        "RESIDUAL_ARCHITECTURE_STATUS": load_json(REPORT_ROOT / "residual_architecture_contract.json")["status"],
        "ANCHOR_PRESERVATION_STATUS": "PASS" if highest_stage is not None else "NOT_YET_PASSED",
        "HIGHEST_STAGE_PASSED": highest_stage or "NONE",
        "FULL_PRIMITIVE_PILOT_PASS": status == "PASS_R3_FULL_PRIMITIVE_PILOT",
        "SELECTED_CHECKPOINT": None if checkpoint is None else str(checkpoint),
        "OFFICIAL_LOWER_MODIFIED": False,
        "UPPER_ACTOR_MODIFIED": False,
        "BOX_USED": False,
        "CP3_STARTED": False,
        "AGILE_IMPORTED": False,
        "NEXT_GATE": next_gate,
    }
    atomic_json(REPORT_ROOT / "final_status.json", payload)


def run_campaign(run_root: Path) -> int:
    campaign = Campaign(run_root)
    thread = threading.Thread(target=campaign.heartbeat, daemon=True)
    thread.start()
    atomic_json(campaign.heartbeat_path, {"status": "STARTING", "stage": "R0", "driver_pid": os.getpid(), "timestamp_unix": time.time()})
    baseline = baseline_rows()
    current_checkpoint = INITIAL_RESIDUAL
    highest_stage = None
    write_final_status(
        "RUNNING_R0", None, None, "R0_ANCHOR_PRESERVATION_GATE"
    )
    for pending_stage in STAGES:
        atomic_json(
            REPORT_ROOT / f"stage_{pending_stage}.json",
            {
                "status": "NOT_STARTED",
                "stage": pending_stage,
                "start_iteration": STAGE_START[pending_stage],
                "end_iteration": STAGE_END[pending_stage],
                "gates": [],
            },
        )
    try:
        for stage in STAGES:
            campaign.write_state(stage=stage)
            short_baseline_root = campaign.root / "baselines" / stage / "short_A0"
            short_baseline_census = campaign.execute(
                f"{stage}_SHORT_A0_BASELINE",
                census_command(
                    short_baseline_root,
                    stage,
                    INITIAL_RESIDUAL,
                    full=False,
                ),
                short_baseline_root / "census.json",
            )
            short_baseline_basic = basic_gate(short_baseline_census)
            if short_baseline_basic["status"] != "PASS":
                raise RuntimeError(
                    f"{stage} paired short A0 baseline failed: {short_baseline_basic}"
                )
            short_baseline = census_rows(short_baseline_census)
            stage_report: dict[str, Any] = {
                "status": "RUNNING",
                "stage": stage,
                "start_iteration": STAGE_START[stage],
                "end_iteration": STAGE_END[stage],
                "short_A0_baseline": str(short_baseline_root / "census.json"),
                "gates": [],
            }
            atomic_json(REPORT_ROOT / f"stage_{stage}.json", stage_report)
            for target_iteration in range(
                STAGE_START[stage] + 10, STAGE_END[stage] + 1, 10
            ):
                train_root = campaign.root / "training" / stage / f"iteration_{target_iteration:04d}"
                worker = campaign.execute(
                    f"{stage}_TRAIN_TO_{target_iteration}",
                    train_command(train_root, stage, current_checkpoint),
                    train_root / "worker_status.json",
                )
                if worker.get("status") != "COMPLETE" or worker.get("iterations_completed") != target_iteration:
                    raise RuntimeError(f"training worker stopped: {worker}")
                current_checkpoint = Path(worker["latest_checkpoint"])
                full = target_iteration % 20 == 0
                gate_root = campaign.root / "gates" / stage / f"iteration_{target_iteration:04d}"
                census = campaign.execute(
                    f"{stage}_{'FULL' if full else 'SHORT'}_GATE_{target_iteration}",
                    census_command(gate_root, stage, current_checkpoint, full),
                    gate_root / "census.json",
                )
                basic = basic_gate(census)
                stand_safety = stand_safety_gate(census, stage)
                gate_baseline = baseline if full else short_baseline
                gate_baseline_source = (
                    str(A0_CENSUS)
                    if full
                    else str(short_baseline_root / "census.json")
                )
                anchors = anchor_checks(
                    census,
                    gate_baseline,
                    full=full,
                    baseline_source=gate_baseline_source,
                )
                gate = {
                    "iteration": target_iteration,
                    "type": "FULL_PROMOTION_CENSUS" if full else "SHORT_DETERMINISTIC_GATE",
                    "checkpoint": str(current_checkpoint),
                    "census": str(gate_root / "census.json"),
                    "baseline_census": gate_baseline_source,
                    "basic": basic,
                    "stand_safety": stand_safety,
                    "anchor_preservation": anchors,
                }
                stage_report["gates"].append(gate)
                campaign.write_state(iterations_completed=target_iteration)
                if (
                    basic["status"] != "PASS"
                    or stand_safety["status"] != "PASS"
                    or anchors["status"] != "PASS"
                ):
                    stage_report.update(status="ANCHOR_PRESERVATION_FAIL", failed_gate=gate)
                    atomic_json(REPORT_ROOT / f"stage_{stage}.json", stage_report)
                    write_final_status("ANCHOR_PRESERVATION_FAIL", highest_stage, None, "STOP_REPAIR_REVIEW")
                    campaign.write_state(status="ANCHOR_PRESERVATION_FAIL", failed_gate=gate)
                    return 2
                if full and target_iteration == STAGE_END[stage]:
                    promotion = stage_promotion(stage, census, baseline)
                    gate["promotion"] = promotion
                    if promotion["status"] != "PASS":
                        worker_metric = worker.get("latest_metrics", {})
                        saturated = worker_metric.get("residual_action", {}).get("p99", 0.0) >= 0.95
                        failure = (
                            "RESIDUAL_CAPACITY_INSUFFICIENT" if saturated and stage != "R0" else
                            "ANCHOR_PRESERVATION_FAIL" if stage == "R0" else "PILOT_FAIL"
                        )
                        stage_report.update(status=failure, failed_gate=gate)
                        atomic_json(REPORT_ROOT / f"stage_{stage}.json", stage_report)
                        write_final_status(failure, highest_stage, None, "STOP_REPAIR_REVIEW")
                        campaign.write_state(status=failure, failed_gate=gate)
                        return 3
                    highest_stage = stage
                    stage_report.update(
                        status="PASS",
                        promotion=promotion,
                        selected_checkpoint=str(current_checkpoint),
                    )
                atomic_json(REPORT_ROOT / f"stage_{stage}.json", stage_report)
        final = "PASS_R3_FULL_PRIMITIVE_PILOT"
        write_final_status(final, "R3", current_checkpoint, "LOWER_ACTOR_V2_MATURATION")
        campaign.write_state(status=final, selected_checkpoint=str(current_checkpoint))
        return 0
    except BaseException as error:
        write_final_status("PILOT_FAIL", highest_stage, None, "STOP_REPAIR_REVIEW")
        campaign.write_state(
            status="PILOT_FAIL",
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        campaign.stop_heartbeat.set()
        atomic_json(
            campaign.heartbeat_path,
            {
                "status": campaign.state["status"],
                "stage": campaign.state["stage"],
                "driver_pid": os.getpid(),
                "worker_pid": campaign.state.get("worker_pid"),
                "iterations_completed": campaign.state["iterations_completed"],
                "timestamp_unix": time.time(),
            },
        )


def validate_preflight() -> dict[str, Any]:
    required_reports = (
        "baseline_identity_audit.json",
        "reward_margin_contract.json",
        "stand_reward_contract.json",
        "height_safety_contract.json",
        "residual_architecture_contract.json",
    )
    report_status = {
        name: load_json(REPORT_ROOT / name).get("status") for name in required_reports
    }
    contact = load_json(CONTACT)
    falcon_clean = not subprocess.check_output(
        ["git", "status", "--short"], cwd=ONNX.parents[3], text=True
    ).strip()
    isaac_clean = not subprocess.check_output(
        ["git", "status", "--short"], cwd=REPO / "third_party/IsaacLab", text=True
    ).strip()
    checks = {
        "all_D0_D1_D2_reports_pass": all(value == "PASS" for value in report_status.values()),
        "candidate_A_iteration_0000_exists": A0.is_file(),
        "initial_residual_checkpoint_exists": INITIAL_RESIDUAL.is_file(),
        "contact_contract_pass": contact.get("FOOT_CONTACT_SENSOR_STATUS") == "PASS",
        "official_falcon_checkout_clean": falcon_clean,
        "isaac_lab_checkout_clean": isaac_clean,
        "max_iterations_140": max(STAGE_END.values()) == 140,
        "candidate_B_disabled": True,
        "candidate_C_disabled": True,
        "box_disabled": True,
        "CP3_disabled": True,
        "AGILE_disabled": True,
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "training_authorized": all(checks.values()),
        "checks": checks,
        "report_status": report_status,
        "start_checkpoint": str(A0),
        "start_checkpoint_sha256": sha256(A0),
        "official_onnx": str(ONNX),
        "official_onnx_sha256": sha256(ONNX),
        "initial_residual_checkpoint": str(INITIAL_RESIDUAL),
        "initial_residual_checkpoint_sha256": sha256(INITIAL_RESIDUAL),
        "num_envs": 512,
        "max_iterations": 140,
        "current_stage": "R0",
    }
    atomic_json(REPORT_ROOT / "preflight_status.json", result)
    return result


def launch(run_root: Path) -> dict[str, Any]:
    preflight = validate_preflight()
    if preflight["status"] != "PASS" or not preflight["training_authorized"]:
        raise RuntimeError("CP1.10D preflight is not PASS")
    run_root = run_root.resolve()
    if run_root.exists():
        raise FileExistsError(run_root)
    session = f"cp1_10d_{run_root.name[-15:]}"
    command = [
        str(PYTHON),
        str(Path(__file__).resolve()),
        "--mode",
        "campaign",
        "--run-root",
        str(run_root),
    ]
    digest = command_sha256(command)
    command_text = " ".join(shlex.quote(value) for value in command)
    tmux_environment = f"CP1_10D_TMUX_SESSION={shlex.quote(session)}"
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", session, f"{tmux_environment} {command_text}"],
        cwd=REPO,
        check=True,
    )
    pane_pid = int(
        subprocess.check_output(
            ["tmux", "list-panes", "-t", session, "-F", "#{pane_pid}"], text=True
        ).strip().splitlines()[0]
    )
    for _ in range(50):
        if (run_root / "status.json").is_file():
            break
        time.sleep(0.1)
    return {
        "TMUX_SESSION": session,
        "DRIVER_PID": pane_pid,
        "RUN_ROOT": str(run_root),
        "CAMPAIGN_LOG": str(run_root / "campaign.log"),
        "STATUS_PATH": str(run_root / "status.json"),
        "HEARTBEAT_PATH": str(run_root / "heartbeat.json"),
        "COMMAND_SHA256": digest,
        "START_CHECKPOINT": "A_ITERATION_0000",
        "OFFICIAL_LOWER_FROZEN": "YES",
        "UPPER_ACTOR_FROZEN": "YES",
        "RESIDUAL_ONLY": "YES",
        "MAX_ITERATIONS": 140,
        "CURRENT_STAGE": "R0",
        "BOX_USED": "NO",
        "CP3_STARTED": "NO",
        "AGILE_IMPORTED": "NO",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "launch", "campaign"), required=True)
    parser.add_argument("--run-root", type=Path)
    args = parser.parse_args()
    if args.mode == "preflight":
        result = validate_preflight()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    if args.run_root is None:
        raise ValueError("--run-root is required")
    if args.mode == "launch":
        print(json.dumps(launch(args.run_root), indent=2, sort_keys=True))
        return 0
    return run_campaign(args.run_root)


if __name__ == "__main__":
    raise SystemExit(main())
