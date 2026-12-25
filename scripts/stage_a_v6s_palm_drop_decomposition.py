#!/usr/bin/env python3
"""Read-only physical-palm Ddrop decomposition for Stage-A V6S checkpoints.

Each counterfactual keeps the measured lower-body gait and root yaw.  Starting
from the measured state, it sequentially restores the q0 WALK root roll/pitch,
the .75-m root-height reference, the +6-degree waist reference, and finally
the Z072_BETA06 upper-14 reference.  It therefore reports contributions rather
than claiming that any one correction is an independently achievable policy.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stage_a_v6_breakdown_audit import CalibratedPalmFK, clean, numeric, vector, write_json


Q0_ROOT_ROLL_RAD = 0.0
Q0_ROOT_PITCH_RAD = -0.020468990425613443
ROOT_HEIGHT_REF_M = 0.75


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def root_quat_with_q0_tilt(root_quat_wxyz: np.ndarray) -> np.ndarray:
    """Replace only roll/pitch, retaining each measured frame's yaw."""
    xyzw = np.asarray(root_quat_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
    _, _, yaw = Rotation.from_quat(xyzw).as_euler("xyz", degrees=False)
    corrected_xyzw = Rotation.from_euler(
        "xyz", [Q0_ROOT_ROLL_RAD, Q0_ROOT_PITCH_RAD, yaw], degrees=False
    ).as_quat()
    return corrected_xyzw[[3, 0, 1, 2]]


def ddrop_summary(z: np.ndarray, target_z: float) -> dict:
    drop = np.maximum(float(target_z) - np.asarray(z, dtype=np.float64), 0.0)
    return {
        "per_side_m": numeric(drop),
        "both_palms_mean_m": float(np.mean(drop)),
        "both_palms_median_m": float(np.median(drop)),
        "both_palms_max_m": float(np.max(drop)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--telemetry", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--walk-start-s", type=float, default=5.0)
    parser.add_argument("--walk-end-s", type=float, default=9.0)
    parser.add_argument("--sample-stride", type=int, default=10)
    args = parser.parse_args()
    telemetry = args.telemetry.resolve()
    evaluation = args.evaluation.resolve()
    if not telemetry.is_file() or not evaluation.is_file():
        raise RuntimeError("V6S_DECOMPOSITION_INPUT_MISSING")
    if args.sample_stride < 1 or args.walk_end_s <= args.walk_start_s:
        raise RuntimeError("V6S_DECOMPOSITION_ARGUMENT_INVALID")

    report = json.loads(evaluation.read_text())
    if report.get("control_contract", {}).get("v6r_faithful_joint_dual_agent") != 1:
        raise RuntimeError("V6S_DECOMPOSITION_REQUIRES_V6R_CONTRACT_TELEMETRY")
    target_upper = np.asarray(report["posture"]["full_q29"][15:], dtype=np.float64)
    target_waist = float(report["posture"]["full_q29"][14])
    target_z = float(report["physical_palm"]["target_world_z_m"])

    all_rows = read_rows(telemetry)
    walk_rows = [
        row for row in all_rows
        if args.walk_start_s <= float(row["time_s"]) <= args.walk_end_s
    ][:: args.sample_stride]
    if not walk_rows:
        raise RuntimeError("V6S_DECOMPOSITION_EMPTY_WALK_WINDOW")

    fk = CalibratedPalmFK()
    names = (
        "ACTUAL",
        "ROOT_ORIENTATION_Q0_WALK",
        "ROOT_HEIGHT_075",
        "WAIST_REFERENCE_6DEG",
        "UPPER14_REFERENCE_Z072_BETA06",
    )
    pin_xyz = {name: {side: [] for side in ("left", "right")} for name in names}
    sim_xyz = {side: [] for side in ("left", "right")}
    sim_normal = {side: [] for side in ("left", "right")}
    sim_distal = {side: [] for side in ("left", "right")}
    root_tilt, root_height, waist_error, upper_abs_error = [], [], [], []

    for row in walk_rows:
        q_actual = vector(row["q29_official_rad"])
        root_actual = vector(row["root_pos_w_m"])
        quat_actual = vector(row["root_quat_wxyz"])
        root_tilt_quat = root_quat_with_q0_tilt(quat_actual)
        root_height_ref = root_actual.copy()
        root_height_ref[2] = ROOT_HEIGHT_REF_M
        q_waist_ref = q_actual.copy()
        q_waist_ref[14] = target_waist
        q_upper_ref = q_waist_ref.copy()
        q_upper_ref[15:] = target_upper
        combinations = {
            "ACTUAL": (q_actual, root_actual, quat_actual),
            "ROOT_ORIENTATION_Q0_WALK": (q_actual, root_actual, root_tilt_quat),
            "ROOT_HEIGHT_075": (q_actual, root_height_ref, root_tilt_quat),
            "WAIST_REFERENCE_6DEG": (q_waist_ref, root_height_ref, root_tilt_quat),
            "UPPER14_REFERENCE_Z072_BETA06": (q_upper_ref, root_height_ref, root_tilt_quat),
        }
        for name, (q_value, root_value, quat_value) in combinations.items():
            palms = fk.palms(q_value, root_value, quat_value)
            for side in ("left", "right"):
                pin_xyz[name][side].append(palms[side]["xyz_W"])
        sim = ast.literal_eval(row["physical_palm"])
        for side in ("left", "right"):
            sim_xyz[side].append(np.asarray(sim[side]["xyz_W"], dtype=np.float64))
            sim_normal[side].append(float(sim[side]["normal_error_deg"]))
            sim_distal[side].append(float(sim[side]["distal_error_deg"]))
        root_tilt.append([float(row["root_roll_rad"]), float(row["root_pitch_rad"])])
        root_height.append(float(root_actual[2]))
        waist_error.append(float(q_actual[14] - target_waist))
        upper_abs_error.append(np.abs(q_actual[15:] - target_upper))

    for name in names:
        for side in ("left", "right"):
            pin_xyz[name][side] = np.asarray(pin_xyz[name][side], dtype=np.float64)
    sim_xyz = {side: np.asarray(values, dtype=np.float64) for side, values in sim_xyz.items()}

    z_by_name = {
        name: np.stack([pin_xyz[name][side][:, 2] for side in ("left", "right")], axis=1)
        for name in names
    }
    drops = {name: ddrop_summary(z, target_z) for name, z in z_by_name.items()}
    contribution_labels = (
        ("ROOT_ORIENTATION", names[0], names[1]),
        ("ROOT_HEIGHT", names[1], names[2]),
        ("WAIST_TRACKING", names[2], names[3]),
        ("ARM_TRACKING", names[3], names[4]),
    )
    contributions = {}
    for label, previous, current in contribution_labels:
        uplift = z_by_name[current] - z_by_name[previous]
        previous_drop = np.maximum(target_z - z_by_name[previous], 0.0)
        current_drop = np.maximum(target_z - z_by_name[current], 0.0)
        ddrop_reduction = previous_drop - current_drop
        contributions[label] = {
            "z_uplift_m": numeric(uplift),
            "z_uplift_both_palms_median_m": float(np.median(uplift)),
            "z_uplift_abs_both_palms_median_m": float(np.median(np.abs(uplift))),
            "Ddrop_reduction_m": numeric(ddrop_reduction),
            "Ddrop_reduction_both_palms_median_m": float(np.median(ddrop_reduction)),
        }
    remaining = np.maximum(target_z - z_by_name[names[-1]], 0.0)
    contributions["REMAINING_LOWER_GAIT_AND_ROOT_YAW_COUPLING"] = {
        "Ddrop_m": numeric(remaining),
        "Ddrop_both_palms_median_m": float(np.median(remaining)),
        "interpretation": "Measured lower joints and root yaw remain; this is not assigned to a single joint group.",
    }

    alignment = {}
    for side in ("left", "right"):
        difference = pin_xyz["ACTUAL"][side] - sim_xyz[side]
        alignment[side] = {
            "xyz_difference_m": numeric(difference),
            "norm_median_m": float(np.median(np.linalg.norm(difference, axis=1))),
            "norm_max_m": float(np.max(np.linalg.norm(difference, axis=1))),
        }
    addressed = [(label, abs(item["Ddrop_reduction_both_palms_median_m"])) for label, item in contributions.items() if "Ddrop_reduction_both_palms_median_m" in item]
    dominant = max(addressed, key=lambda pair: pair[1])[0] if addressed else "NONE"
    output = {
        "stage": "STAGE_A_V6S_STRAIGHT_GAIT_AND_PALM_RECOVERY",
        "mode": "READ_ONLY_CALIBRATED_PHYSICAL_PALM_COUNTERFACTUAL",
        "sources": {"telemetry": str(telemetry), "evaluation": str(evaluation)},
        "method": {
            "sequence": list(names),
            "root_orientation_reference": {"roll_rad": Q0_ROOT_ROLL_RAD, "pitch_rad": Q0_ROOT_PITCH_RAD, "yaw": "measured per frame"},
            "root_height_reference_m": ROOT_HEIGHT_REF_M,
            "lower_gait": "measured and held in every counterfactual",
            "physical_palm_fk": "existing calibrated Pinocchio FK from stage_a_v6_breakdown_audit.CalibratedPalmFK",
            "not_a_policy_or_ik_claim": True,
        },
        "samples": {"all_physics_rows": len(all_rows), "walk_rows_used": len(walk_rows), "sample_stride": args.sample_stride, "walk_window_s": [args.walk_start_s, args.walk_end_s]},
        "target": {"palm_world_z_m": target_z, "waist_pitch_rad": target_waist, "upper14": target_upper},
        "measured_state": {
            "root_roll_pitch_rad": numeric(np.asarray(root_tilt)),
            "root_height_m": numeric(np.asarray(root_height)),
            "waist_error_actual_minus_ref_rad": numeric(np.asarray(waist_error)),
            "upper_abs_error_rad": numeric(np.asarray(upper_abs_error)),
            "upper_q_MAE_rad": float(np.mean(upper_abs_error)),
            "upper_q_P95_rad": float(np.percentile(upper_abs_error, 95)),
            "upper_q_max_rad": float(np.max(upper_abs_error)),
            "physical_palm_simulator": {
                side: {"xyz_W_m": numeric(sim_xyz[side]), "normal_error_deg": numeric(np.asarray(sim_normal[side])), "distal_error_deg": numeric(np.asarray(sim_distal[side]))}
                for side in ("left", "right")
            },
        },
        "counterfactual_palm_xyz_W_m": {name: {side: numeric(pin_xyz[name][side]) for side in ("left", "right")} for name in names},
        "Ddrop_by_counterfactual": drops,
        "palm_drop_contribution": contributions,
        "dominant_addressed_component_by_median_abs_Ddrop_change": dominant,
        "pinocchio_vs_simulator_actual_fk_alignment": alignment,
    }
    write_json(args.output.resolve(), output)
    print(json.dumps(clean(output), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
