#!/usr/bin/env python3
"""B2 phases 1--4: 5 kg controller matrix, preload, and legal-contact gate.

This is intentionally a small persistent state machine.  Each Isaac rollout
runs in an isolated child process (the host cannot reliably reuse an Isaac
application after teardown); after a case has finalized its evidence files,
the watchdog stops only the stalled teardown process.  No case is retried and
no PPO is started in this script.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
WORKER = REPO / "scripts/stage_b2_5kg_matrix_case_worker.py"
FROZEN_STANDOFF_M = 0.19599676778985733
CASE_TIMEOUT_S = 900.0
POLL_S = 2.0


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def case_name(lower: str, upper: str, preload: str) -> str:
    return f"{lower}_{upper}_preload_{preload}N"


def case_paths(root: Path, lower: str, upper: str, preload: str) -> tuple[Path, Path, Path]:
    name = case_name(lower, upper, preload)
    directory = root / name
    return directory, directory / f"{name}_summary.json", directory / "failure.json"


def stop_process_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)
    except ProcessLookupError:
        pass


def run_case(root: Path, lower: str, upper: str, preload: str, precontact_acquisition: bool = False) -> dict:
    suffix = "_precontact" if precontact_acquisition else ""
    name = case_name(lower, upper, preload) + suffix
    directory = root / name
    summary_path = directory / f"{name}_summary.json"
    failure_path = directory / "failure.json"
    if summary_path.is_file():
        return read_json(summary_path)
    if failure_path.is_file():
        # A failed 10 s physics rollout is evidence for the matrix, not an
        # instruction to repeat the same policy/controller cell.  Preserve
        # the original failure verbatim and let the matrix rank it last.
        return {
            "case": name,
            "status": "FAILED",
            "failure": read_json(failure_path),
            "failure_path": str(failure_path),
        }
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / "state_machine_runner.log"
    command = [
        sys.executable, str(WORKER), "--run-root", str(root),
        "--lower", lower, "--upper", upper, "--preload-n", preload,
    ]
    if precontact_acquisition:
        command.append("--precontact-acquisition")
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + CASE_TIMEOUT_S
    try:
        while True:
            if summary_path.is_file():
                # Evidence is complete before Isaac teardown.  This avoids
                # the known host teardown hang without rerunning the case.
                result = read_json(summary_path)
                stop_process_group(process)
                return result
            if failure_path.is_file():
                stop_process_group(process)
                return {
                    "case": name,
                    "status": "FAILED",
                    "failure": read_json(failure_path),
                    "failure_path": str(failure_path),
                }
            if process.poll() is not None:
                return {
                    "case": name,
                    "status": "FAILED",
                    "failure": {
                        "exception_type": "WorkerExitedBeforeEvidence",
                        "exception": f"B2_CASE_EXITED_BEFORE_EVIDENCE:{directory}",
                    },
                    "failure_path": None,
                }
            if time.monotonic() > deadline:
                stop_process_group(process)
                raise RuntimeError(f"B2_CASE_TIMEOUT_NO_RETRY:{directory}")
            time.sleep(POLL_S)
    finally:
        if summary_path.is_file():
            stop_process_group(process)


def active_force_summary(rows: list[dict], side: str) -> dict:
    values = [float(row["palm_contact"][side]["normal_force_N"]) for row in rows if row["palm_contact"][side]["in_contact"]]
    if not values:
        return {"active_samples": 0, "median_N": None, "p95_N": None}
    values.sort()
    index = max(0, min(len(values) - 1, int(round(0.95 * (len(values) - 1)))))
    return {"active_samples": len(values), "median_N": values[len(values) // 2], "p95_N": values[index]}


def metric_record(payload: dict) -> dict:
    if payload.get("status") != "COMPLETE":
        failure = dict(payload.get("failure", {}))
        # This is conservatively ineligible for the legal-contact gate.  It
        # is not labelled as a non-palm collision unless the raw rollout
        # actually reported one; execution failure is its own recorded cause.
        return {
            "case": payload["case"],
            "status": "FAILED",
            "execution_failure": True,
            "failure": failure,
            "fall": True,
            "nonpalm_box_contact": False,
            "nonpalm_event_count": 0,
            "nonpalm_events": [],
            "standoff_m": None,
            "standoff_pass": False,
            "robot_mean_vx_mps": None,
            "box_mean_vx_mps": None,
            "box_delta_x_m": None,
            "box_delta_y_m": None,
            "box_yaw_abs_max_rad": None,
            "left_contact_fraction": 0.0,
            "right_contact_fraction": 0.0,
            "bilateral_contact_fraction": 0.0,
            "left_error_median_m": None,
            "right_error_median_m": None,
            "mean_point_error_m": None,
            "left_normal_distal_deg": [None, None],
            "right_normal_distal_deg": [None, None],
            "slip_mean_median_mps": None,
            "normal_force_active": {"left": {"active_samples": 0, "median_N": None, "p95_N": None}, "right": {"active_samples": 0, "median_N": None, "p95_N": None}},
            "min_clearance": {},
            "videos": {},
            "summary_path": None,
        }
    summary = payload["summary"]
    rows = payload.get("rows", [])
    palm = summary["physical_palm"]
    nonpalm = list(summary.get("nonpalm_box_contacts", []))
    slip_values = [
        value
        for side in ("left", "right")
        for value in (palm[side].get("tangential_slip_mps_median"),)
        if value is not None
    ]
    point_error = 0.5 * (
        float(palm["left"]["contact_point_error_box_frame_median"])
        + float(palm["right"]["contact_point_error_box_frame_median"])
    )
    init = summary["initial"]
    return {
        "case": payload["case"],
        "status": payload.get("status"),
        "execution_failure": False,
        "fall": bool(summary["fall"]),
        "nonpalm_box_contact": bool(summary["nonpalm_box_contact"]),
        "nonpalm_event_count": len(nonpalm),
        "nonpalm_events": nonpalm,
        "standoff_m": float(init["actual_initial_feet_to_rear_face_standoff_m"]),
        "standoff_pass": bool(init["actual_initial_feet_to_rear_face_standoff_m"] >= FROZEN_STANDOFF_M),
        "robot_mean_vx_mps": float(summary["robot"]["mean_vx_mps"]),
        "box_mean_vx_mps": float(summary["box"]["mean_vx_mps"]),
        "box_delta_x_m": float(summary["box"]["delta_x_m"]),
        "box_delta_y_m": float(summary["box"]["delta_y_m"]),
        "box_yaw_abs_max_rad": float(summary["box"]["yaw_abs_max_rad"]),
        "left_contact_fraction": float(palm["left"]["contact_fraction"]),
        "right_contact_fraction": float(palm["right"]["contact_fraction"]),
        "bilateral_contact_fraction": float(summary["dual_palm_contact_fraction"]),
        "left_error_median_m": float(palm["left"]["contact_point_error_box_frame_median"]),
        "right_error_median_m": float(palm["right"]["contact_point_error_box_frame_median"]),
        "mean_point_error_m": point_error,
        "left_normal_distal_deg": [float(palm["left"]["normal_error_deg_median"]), float(palm["left"]["distal_error_deg_median"])],
        "right_normal_distal_deg": [float(palm["right"]["normal_error_deg_median"]), float(palm["right"]["distal_error_deg_median"])],
        "slip_mean_median_mps": (sum(slip_values) / len(slip_values)) if slip_values else None,
        "normal_force_active": {side: active_force_summary(rows, side) for side in ("left", "right")},
        "min_clearance": summary.get("min_clearance", {}),
        "videos": payload.get("videos", {}),
        "summary_path": None,
    }


def hard_legal(record: dict) -> bool:
    return bool(
        not record.get("execution_failure", False)
        and not record["fall"]
        and not record["nonpalm_box_contact"]
        and record["standoff_pass"]
    )


def rank_key(record: dict) -> tuple:
    if record.get("execution_failure", False):
        return (1.0, 1.0e6, 1.0e6, 1.0e6, 1.0e6)
    slip = record["slip_mean_median_mps"]
    return (
        -float(record["bilateral_contact_fraction"]),
        float(record["mean_point_error_m"]),
        -float(record["box_mean_vx_mps"]),
        float(record["box_yaw_abs_max_rad"]),
        float(slip) if slip is not None else 1.0e6,
    )


def select(records: list[dict]) -> tuple[dict, str]:
    completed = [record for record in records if not record.get("execution_failure", False)]
    if not completed:
        raise RuntimeError("B2_NO_COMPLETE_CONTROLLER_EVIDENCE")
    legal = [record for record in completed if hard_legal(record)]
    if legal:
        return min(legal, key=rank_key), "hard_legal_rank"
    return min(completed, key=rank_key), "soft_fallback_no_hard_legal_controller"


def phase_analysis(root: Path, phase: str, payload: dict) -> None:
    write_json(root / phase / "phase_analysis.json", payload)


def contact_geometry_forensic(root: Path, selected_payload: dict, selected_metric: dict) -> dict:
    summary = selected_payload["summary"]
    initialization = summary["initial"]
    init_ik = initialization.get("initial_ik", {})
    initial_state = init_ik.get("state", {})
    first = selected_payload.get("rows", [{}])[0]
    return {
        "scope": "read-only B2 controller/preload evidence; no new IK sweep or reset geometry change",
        "frozen_standoff_m": FROZEN_STANDOFF_M,
        "measured_standoff_m": selected_metric["standoff_m"],
        "standoff_pass": selected_metric["standoff_pass"],
        "calibrated_surface_anchor_provenance": initialization.get("contact_surface_provenance"),
        "rear_face_target_box_local_m": initialization.get("contact_local_box_frame"),
        "target_normal_sign": {
            side: initial_state.get(side, {}).get("desired", {}).get("desired_normal_world")
            for side in ("left", "right")
        },
        "target_distal_sign": {
            side: initial_state.get(side, {}).get("desired", {}).get("desired_distal_world")
            for side in ("left", "right")
        },
        "initial_online_ik": {
            "max_position_error_m": init_ik.get("max_position_error_m"),
            "max_axis_error_deg": init_ik.get("max_axis_error_deg"),
            "left": initial_state.get("left"),
            "right": initial_state.get("right"),
        },
        "joint_limits_pass": initialization.get("joint_limits_pass"),
        "self_collision_pairs": initialization.get("self_collision_pairs"),
        "first_dynamic_palm_measurement": first.get("physical_palm"),
        "pd_contract": "unchanged frozen FALCON JOINT_KP/JOINT_KD, action scale, joint mapping, and real PhysX collision solver from B0 runner",
        "left_right_target_symmetry": "fixed box-local y=+/-0.18 and identical z=0.32; no target y/z/orientation preload adjustment",
        "conclusion": "CONTACT_GEOMETRY_BLOCKER" if not hard_legal(selected_metric) else "LEGAL_CONTACT_GATE_NOT_REACHED_FOR_NON_GEOMETRY_REASON",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    write_json(root / "campaign_status.json", {
        "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
        "status": "RUNNING_PHASE_1_CONTROLLER_MATRIX",
        "started_utc": started,
        "training_started": False,
        "task": {"mass_kg": 5.0, "friction": 0.15, "command": [0.3, 0.0, 0.0], "box_dynamic": True, "collision": True, "attach": False},
    })
    matrix_payloads = []
    for lower in ("L0", "L1", "L2"):
        for upper in ("U0", "U1"):
            matrix_payloads.append(run_case(root, lower, upper, "none"))
    matrix = [metric_record(payload) for payload in matrix_payloads]
    for payload, record in zip(matrix_payloads, matrix):
        record["summary_path"] = str(root / record["case"] / f"{record['case']}_summary.json")
    selected_matrix, matrix_selection_mode = select(matrix)
    phase_analysis(root, "phase_1_controller_matrix", {
        "phase": "1_5kg_clean_controller_matrix", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "cells": matrix, "SELECTED_LOWER": selected_matrix["case"].split("_")[0],
        "SELECTED_UPPER_MODE": selected_matrix["case"].split("_")[1],
        "selection_mode": matrix_selection_mode,
        "hard_selection_contract": "no fall, no non-palm robot-box contact, frozen standoff maintained",
    })
    selected_lower, selected_upper = selected_matrix["case"].split("_")[:2]
    preload_payloads = [
        next(payload for payload in matrix_payloads if payload["case"] == case_name(selected_lower, selected_upper, "none")),
        run_case(root, selected_lower, selected_upper, "4"),
        run_case(root, selected_lower, selected_upper, "6"),
    ]
    preload_metrics = [metric_record(payload) for payload in preload_payloads]
    for payload, record in zip(preload_payloads, preload_metrics):
        record["summary_path"] = str(root / record["case"] / f"{record['case']}_summary.json")
    selected_preload, preload_selection_mode = select(preload_metrics)
    selected_preload_mode = selected_preload["case"].split("_preload_")[1]
    gate = {
        "no_fall": not selected_preload["fall"],
        "nonpalm_zero": not selected_preload["nonpalm_box_contact"],
        "standoff_pass": selected_preload["standoff_pass"],
        "left_contact_ge_50pct": selected_preload["left_contact_fraction"] >= 0.50,
        "right_contact_ge_50pct": selected_preload["right_contact_fraction"] >= 0.50,
        "bilateral_ge_40pct": selected_preload["bilateral_contact_fraction"] >= 0.40,
        "box_delta_x_positive": selected_preload["box_delta_x_m"] > 0.0,
    }
    gate["B0_5_LEGAL_PUSH_GATE"] = bool(all(gate.values()))
    phase_analysis(root, "phase_3_preload_and_b0_5_gate", {
        "phase": "3_contact_preload_and_4_B0_5_legal_push_gate",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "selected_controller": {"lower": selected_lower, "upper_mode": selected_upper},
        "preload_cases": preload_metrics,
        "SELECTED_PRELOAD_MODE": selected_preload_mode,
        "selection_mode": preload_selection_mode,
        "B0_5_gate": gate,
    })
    selected_payload = next(payload for payload in preload_payloads if payload["case"] == selected_preload["case"])
    if not gate["B0_5_LEGAL_PUSH_GATE"]:
        forensic = contact_geometry_forensic(root, selected_payload, selected_preload)
        phase_analysis(root, "phase_4_contact_geometry_forensic", forensic)
        final = {
            "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
            "status": "STOPPED_CONTACT_GEOMETRY_BLOCKER",
            "FINAL_CLASSIFICATION": "CONTACT_GEOMETRY_FAIL",
            "STAGE_B_STATUS": "FAIL_CONTACT_GEOMETRY_BLOCKER",
            "SELECTED_LOWER": selected_lower,
            "SELECTED_UPPER_MODE": selected_upper,
            "SELECTED_PRELOAD_MODE": selected_preload_mode,
            "B0_5_gate": gate,
            "forensic": str(root / "phase_4_contact_geometry_forensic/phase_analysis.json"),
            "training_started": False,
            "NEXT": "STOP; do not start high-level PPO or joint lower adaptation without a legal B0.5 bilateral-contact route",
        }
        write_json(root / "final_state.json", final)
        write_json(root / "campaign_status.json", final | {"completed_utc": datetime.now(timezone.utc).isoformat()})
        print("B2_STATE=STOPPED_CONTACT_GEOMETRY_BLOCKER")
        return 0
    # Training implementation is deliberately not entered from an ambiguous
    # B0.5 result.  The state file makes the next authorized transition
    # explicit, while the current run remains a valid completed state machine.
    ready = {
        "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
        "status": "B0_5_PASS_READY_FOR_OBJECT_RELATIVE_HIGH_LEVEL_POLICY",
        "SELECTED_LOWER": selected_lower,
        "SELECTED_UPPER_MODE": selected_upper,
        "SELECTED_PRELOAD_MODE": selected_preload_mode,
        "B0_5_gate": gate,
        "training_started": False,
        "NEXT": "IMPLEMENT_AND_TRAIN_PUSH_CONTACT_HIGH_LEVEL_POLICY",
    }
    write_json(root / "final_state.json", ready)
    write_json(root / "campaign_status.json", ready | {"completed_utc": datetime.now(timezone.utc).isoformat()})
    print("B2_STATE=B0_5_PASS_READY_FOR_OBJECT_RELATIVE_HIGH_LEVEL_POLICY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
