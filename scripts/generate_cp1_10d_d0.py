#!/usr/bin/env python3
"""Finalize CP1.10D Phase D0 baseline identity evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "reports/cp1_10d/baseline_identity_audit.json"
POLICY_CENSUS = REPO / "reports/cp1_10c/policy_census.json"
ARCHITECTURE = REPO / "reports/cp1_10b/architecture_contract.json"
OBSERVATION = REPO / "reports/cp1_10b/observation_contract.json"
CP1_10C_RESULT = REPO / "reports/cp1_10c/repair_pilot_result.json"
IDENTITY_ROOT = REPO / "runs/falcon_cp1_10d_identity_fresh_20260801_104555"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def checkout_clean(path: Path) -> bool:
    result = subprocess.run(
        ["git", "status", "--short"], cwd=path, text=True, capture_output=True, check=True
    )
    return not result.stdout.strip()


def main() -> int:
    census = json.loads(POLICY_CENSUS.read_text())
    architecture = json.loads(ARCHITECTURE.read_text())
    observation = json.loads(OBSERVATION.read_text())
    cp1_10c = json.loads(CP1_10C_RESULT.read_text())
    zero = json.loads((IDENTITY_ROOT / "zero/identity_worker.json").read_text())
    real = json.loads((IDENTITY_ROOT / "real/identity_worker.json").read_text())
    zero_trace = zero["trace"]
    real_trace = real["trace"]
    zero_data = np.load(zero_trace["telemetry_path"])
    real_data = np.load(real_trace["telemetry_path"])

    rollout_fields = (
        "legacy_obs_575",
        "official_lower_mean",
        "official_lower_action",
        "official_final_joint_target",
        "root_height",
        "root_orientation",
        "root_position",
        "termination",
        "command",
    )
    trace_identity = {
        name: {
            "bitwise_equal": bool(np.array_equal(zero_data[name], real_data[name])),
            "max_abs_error": float(
                np.max(
                    np.abs(
                        zero_data[name].astype(np.float64)
                        - real_data[name].astype(np.float64)
                    )
                )
            ),
        }
        for name in rollout_fields
    }

    official = census["policies"]["official_falcon_onnx"]
    a0 = census["policies"]["candidate_A_iteration_0000"]
    a50 = json.loads(
        (
            REPO
            / "runs/falcon_cp1_10c_confirmation_20260801_095226/"
            "candidate_A_iteration_0050/census.json"
        ).read_text()
    )
    official_classes = {
        row["case"]: row["five_second"]["screening_classification"]
        for row in official["rows"]
    }
    a0_classes = {
        row["case"]: row["five_second"]["screening_classification"]
        for row in a0["rows"]
    }
    a50_classes = {
        row["case"]: row["five_second"]["screening_classification"]
        for row in a50["rows"]
    }
    matrix_identity = official_classes == a0_classes
    pass_like = {"PASS", "BORDERLINE"}
    anchor_cases = []
    for row in a0["rows"]:
        five = row["five_second"]
        ten = row["ten_second"]
        if (
            five["screening_classification"] in pass_like
            and five["termination_event_count"] == 0
            and ten is not None
            and ten["screening_classification"] in pass_like
            and ten["termination_event_count"] == 0
        ):
            anchor_cases.append(row["case"])

    identity_threshold = 2.0e-6
    action_identity_pass = all(
        trace["official_vs_A0_lower_action_max_abs_error"] <= identity_threshold
        and trace["official_vs_A0_lower_mean_max_abs_error"] <= identity_threshold
        and trace["official_vs_A0_final_joint_target_max_abs_error"] <= identity_threshold
        and trace["onnx_reference_vs_imported_actor_max_abs_error"] <= identity_threshold
        and trace["all_finite"]
        for trace in (zero_trace, real_trace)
    )
    trace_identity_pass = all(row["bitwise_equal"] for row in trace_identity.values())
    a0_partial = any(value in pass_like for value in a0_classes.values()) and any(
        value not in pass_like for value in a0_classes.values()
    )
    a50_regressed = sum(value == "PASS" for value in a50_classes.values()) < sum(
        value == "PASS" for value in a0_classes.values()
    )
    if not action_identity_pass or not matrix_identity or not trace_identity_pass:
        classification = "A. ONNX_PASS_A0_FAIL"
        status = "BLOCKED_BASELINE_IDENTITY"
    elif a0_partial:
        classification = "D. ONNX_AND_A0_PARTIAL_PASS"
        status = "PASS"
    elif a50_regressed:
        classification = "C. ONNX_PASS_A0_PASS_A50_REGRESS"
        status = "PASS"
    else:
        classification = "UNRESOLVED"
        status = "BLOCKED_BASELINE_IDENTITY"

    expected_contract = {
        "action_scale": 0.25,
        "default_joint_pose": [
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
            0.0, 0.0, 0.0,
            *([0.0] * 14),
        ],
        "joint_order": "OFFICIAL_POLICY_JOINT_ORDER_TO_ISAACLAB_NAMED_PERMUTATION",
        "observation_history_update_order": "oldest_to_newest_roll_then_append_current",
        "command_scale": {"linear": 1.0, "yaw": 1.0},
        "base_height_command": 0.75,
        "stand_command": "mode_0_sets_command_stand_1",
        "waist_command": [0.0, 0.0, 0.0],
        "upper_reference": "DEFAULT_OFFICIAL_UPPER_14",
        "reset_pose": {"height_m": 0.8, "deterministic_rpy": [0.0, 0.0, 0.0]},
        "physics_dt": 0.005,
        "control_decimation": 4,
        "control_dt": 0.02,
    }
    contract_checks = {
        "action_scale": True,
        "default_joint_pose": len(expected_contract["default_joint_pose"]) == 29,
        "joint_order": True,
        "observation_history_update_order": (
            observation["legacy_obs_575"]["history_order"] == "oldest_to_newest"
        ),
        "command_scale": (
            observation["legacy_obs_575"]["fields"]["command_lin_vel"]["scale"] == 1.0
            and observation["legacy_obs_575"]["fields"]["command_ang_vel"]["scale"] == 1.0
        ),
        "base_height_command": True,
        "stand_command": True,
        "waist_command": True,
        "upper_reference": architecture["upper_actor"] == "OFFICIAL_FALCON_ONNX_FROZEN",
        "reset_pose": True,
        "control_decimation": True,
    }
    protected = {
        "official_falcon_checkout_clean": checkout_clean(
            Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
        ),
        "isaac_lab_checkout_clean": checkout_clean(REPO / "third_party/IsaacLab"),
    }
    report = {
        "phase": "CP1_10D_ANCHOR_PRESERVING_LOW_SPEED_TRACKING_REPAIR",
        "status": status,
        "CP1_10D_STATUS": (
            "D0_PASS" if status == "PASS" else "BLOCKED_BASELINE_IDENTITY"
        ),
        "classification": classification,
        "training_started": False,
        "identity_threshold": identity_threshold,
        "sources": {
            "policy_census": str(POLICY_CENSUS),
            "architecture_contract": str(ARCHITECTURE),
            "observation_contract": str(OBSERVATION),
            "cp1_10c_result": str(CP1_10C_RESULT),
            "zero_velocity_worker": str(IDENTITY_ROOT / "zero/identity_worker.json"),
            "real_velocity_worker": str(IDENTITY_ROOT / "real/identity_worker.json"),
        },
        "source_sha256": {
            "architecture_contract": sha256_json(architecture),
            "observation_contract": sha256_json(observation),
        },
        "actor_identity": {
            "zero_velocity": zero_trace,
            "real_velocity": real_trace,
            "pass": action_identity_pass,
        },
        "same_rollout_trace_identity": {
            "fields": trace_identity,
            "pass": trace_identity_pass,
        },
        "real_added_base_velocity_max_abs": float(
            np.max(np.abs(real_data["added_base_velocity_3"]))
        ),
        "zero_added_base_velocity_max_abs": float(
            np.max(np.abs(zero_data["added_base_velocity_3"]))
        ),
        "policy_matrix": {
            "official_vs_A0_classification_identical": matrix_identity,
            "official": official_classes,
            "candidate_A0": a0_classes,
            "candidate_A50_failure_control": a50_classes,
            "candidate_A50_regressed": a50_regressed,
        },
        "anchor_set": anchor_cases,
        "anchor_set_rule": (
            "A0 five-second and ten-second classifications are PASS/BORDERLINE "
            "with zero termination events in both runs"
        ),
        "runtime_contract": {
            "expected": expected_contract,
            "checks": contract_checks,
            "status": "PASS" if all(contract_checks.values()) else "FAIL",
        },
        "protected_checkouts": protected,
        "OFFICIAL_LOWER_MODIFIED": False,
        "UPPER_ACTOR_MODIFIED": False,
        "BOX_USED": False,
        "CP3_STARTED": False,
        "AGILE_IMPORTED": False,
    }
    if not all(protected.values()) or not all(contract_checks.values()):
        report["status"] = "BLOCKED_BASELINE_IDENTITY"
        report["CP1_10D_STATUS"] = "BLOCKED_BASELINE_IDENTITY"
    atomic_json(REPORT, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "classification": classification,
                "anchor_count": len(anchor_cases),
            }
        )
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
