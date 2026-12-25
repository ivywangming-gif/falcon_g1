#!/usr/bin/env python3
"""Read-only V5 palm-drop decomposition for Stage-A V6 initialization.

This does not solve IK, instantiate Isaac, modify a policy, or train.  It
uses the saved iter70 physical-palm telemetry and the already calibrated
G1/Pinocchio FK to separate the effect of dynamic arm tracking, waist
tracking, and root-height variation while retaining the measured lower-body
gait state in each counterfactual.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
PALM_FRAME = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"

JOINT_NAMES = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def numeric(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "median": np.median(values, axis=0),
        "mean": np.mean(values, axis=0),
        "min": np.min(values, axis=0),
        "max": np.max(values, axis=0),
        "p05": np.percentile(values, 5, axis=0),
        "p95": np.percentile(values, 95, axis=0),
    }


class CalibratedPalmFK:
    def __init__(self) -> None:
        sys.path.insert(0, str(REPO / "src"))
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        payload = json.loads(PALM_FRAME.read_text())
        self.offset = {
            side: np.asarray(payload[side]["p_palm_local"], dtype=np.float64)
            for side in ("left", "right")
        }
        self.frame = {
            side: np.asarray(payload[side]["frame_from_link"], dtype=np.float64)
            for side in ("left", "right")
        }
        self.hand_ids = {side: self.model.getFrameId(f"{side}_rubber_hand") for side in ("left", "right")}
        self.joint_q_indices = np.asarray(
            [self.model.joints[self.model.getJointId(f"{name}_joint")].idx_q for name in JOINT_NAMES], dtype=np.int64
        )

    def palms(self, q29: np.ndarray, root_position: np.ndarray, root_quat_wxyz: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        root_xyzw = Rotation.from_quat(np.asarray(root_quat_wxyz, dtype=np.float64)[[1, 2, 3, 0]]).as_quat()
        q = self.pin.neutral(self.model)
        q[:3] = np.asarray(root_position, dtype=np.float64)
        q[3:7] = root_xyzw
        q[self.joint_q_indices] = np.asarray(q29, dtype=np.float64)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        result = {}
        for side in ("left", "right"):
            hand = self.data.oMf[self.hand_ids[side]]
            result[side] = {
                "xyz_W": hand.translation + hand.rotation @ self.offset[side],
                "normal_W": hand.rotation @ self.frame[side][:, 0],
                "distal_W": hand.rotation @ self.frame[side][:, 2],
            }
        return result


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def vector(value: str) -> np.ndarray:
    return np.asarray(json.loads(value), dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--telemetry", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-stride", type=int, default=10)
    args = parser.parse_args()
    telemetry = args.telemetry.resolve()
    evaluation = args.evaluation.resolve()
    if not telemetry.is_file() or not evaluation.is_file():
        raise RuntimeError("V5_AUDIT_INPUT_MISSING")
    if int(args.sample_stride) < 1:
        raise RuntimeError("SAMPLE_STRIDE_MUST_BE_POSITIVE")

    report = json.loads(evaluation.read_text())
    if report.get("v5_moe_checkpoint", {}).get("iteration") != 70:
        raise RuntimeError("V6_AUDIT_REQUIRES_V5_ITER70")
    rows = read_rows(telemetry)
    if not rows:
        raise RuntimeError("V5_TELEMETRY_EMPTY")
    target_upper = np.asarray(report["posture"]["upper14"], dtype=np.float64)
    target_waist = float(report["posture"]["waist_pitch_rad"])
    target_z = float(report["physical_palm"]["target_world_z_m"])
    fk = CalibratedPalmFK()

    samples = rows[:: int(args.sample_stride)]
    names = ("actual", "upper_ref_same_lower_root", "upper_waist_ref_same_lower_root", "plus_root_height_075")
    pin_xyz = {name: {side: [] for side in ("left", "right")} for name in names}
    sim_xyz = {side: [] for side in ("left", "right")}
    sim_normal = {side: [] for side in ("left", "right")}
    sim_distal = {side: [] for side in ("left", "right")}
    upper_errors, waist_errors, root_z, root_pitch = [], [], [], []
    for row in samples:
        q_actual = vector(row["q29_official_rad"])
        root = vector(row["root_pos_w_m"])
        quat = vector(row["root_quat_wxyz"])
        q_upper = q_actual.copy(); q_upper[15:] = target_upper
        q_upper_waist = q_upper.copy(); q_upper_waist[14] = target_waist
        root_z_ref = root.copy(); root_z_ref[2] = 0.75
        combinations = {
            "actual": (q_actual, root),
            "upper_ref_same_lower_root": (q_upper, root),
            "upper_waist_ref_same_lower_root": (q_upper_waist, root),
            "plus_root_height_075": (q_upper_waist, root_z_ref),
        }
        for name, (q_value, root_value) in combinations.items():
            palms = fk.palms(q_value, root_value, quat)
            for side in ("left", "right"):
                pin_xyz[name][side].append(palms[side]["xyz_W"])
        # Evaluator telemetry is CSV written from Python dicts, so this
        # field intentionally uses a repr (single quotes), not JSON.
        sim = ast.literal_eval(row["physical_palm"])
        for side in ("left", "right"):
            sim_xyz[side].append(np.asarray(sim[side]["xyz_W"], dtype=np.float64))
            sim_normal[side].append(float(sim[side]["normal_error_deg"]))
            sim_distal[side].append(float(sim[side]["distal_error_deg"]))
        upper_errors.append(np.abs(q_actual[15:] - target_upper))
        waist_errors.append(float(q_actual[14] - target_waist))
        root_z.append(float(root[2]))
        root_pitch.append(float(row["root_pitch_rad"]))

    for name in names:
        for side in ("left", "right"):
            pin_xyz[name][side] = np.asarray(pin_xyz[name][side], dtype=np.float64)
    sim_xyz = {side: np.asarray(value, dtype=np.float64) for side, value in sim_xyz.items()}
    # Contributions are sequential counterfactual z uplifts with lower gait,
    # root orientation, x/y, and all non-addressed joints held measured.
    contributions = {}
    prior = names[0]
    for name, label in zip(names[1:], ("ARM_TRACKING", "WAIST_TRACKING", "ROOT_HEIGHT")):
        uplift = np.stack([pin_xyz[name][side][:, 2] - pin_xyz[prior][side][:, 2] for side in ("left", "right")], axis=1)
        contributions[label] = {
            "z_uplift_m": numeric(uplift),
            "median_abs_uplift_m": float(np.median(np.abs(uplift))),
            "mean_abs_uplift_m": float(np.mean(np.abs(uplift))),
        }
        prior = name
    residual_after = np.stack([target_z - pin_xyz[names[-1]][side][:, 2] for side in ("left", "right")], axis=1)
    contributions["REMAINING_LOWER_BODY_ROOT_ORIENTATION_COUPLING"] = {
        "z_deficit_to_target_m": numeric(residual_after),
        "median_abs_deficit_m": float(np.median(np.abs(residual_after))),
        "mean_abs_deficit_m": float(np.mean(np.abs(residual_after))),
    }
    ranked = sorted(
        ((name, item["median_abs_uplift_m"]) for name, item in contributions.items() if "median_abs_uplift_m" in item),
        key=lambda item: item[1], reverse=True,
    )
    remaining = float(contributions["REMAINING_LOWER_BODY_ROOT_ORIENTATION_COUPLING"]["median_abs_deficit_m"])
    largest_addressed = float(ranked[0][1]) if ranked else 0.0
    if remaining > 1.5 * max(largest_addressed, 1.0e-6):
        root_cause = "COMBINATION_ARM_WAIST_AND_LOWER_BODY_ROOT_ORIENTATION_COUPLING"
    elif len(ranked) >= 2 and abs(ranked[0][1] - ranked[1][1]) <= 0.003:
        root_cause = "COMBINATION_ARM_AND_WAIST_TRACKING"
    else:
        root_cause = ranked[0][0] if ranked and ranked[0][1] > 0.002 else "COMBINATION_OR_LOWER_BODY_COUPLING"

    sim_pin_alignment = {}
    for side in ("left", "right"):
        difference = pin_xyz["actual"][side] - sim_xyz[side]
        sim_pin_alignment[side] = {
            "xyz_difference_m": numeric(difference),
            "norm_median_m": float(np.median(np.linalg.norm(difference, axis=1))),
            "norm_max_m": float(np.max(np.linalg.norm(difference, axis=1))),
        }
    output = {
        "stage": "STAGE_A_V6_JOINT_DUAL_AGENT_PUSH",
        "mode": "READ_ONLY_V5_ITER70_BREAKDOWN",
        "sources": {"telemetry": str(telemetry), "evaluation": str(evaluation), "urdf": str(URDF), "physical_palm_frame": str(PALM_FRAME)},
        "samples": {"physics_rows": len(rows), "sample_stride": int(args.sample_stride), "used": len(samples), "dt_s": 0.005},
        "final_target": {"waist_pitch_rad": target_waist, "upper14": target_upper, "palm_world_z_m": target_z},
        "actual": {
            "root_z_m": numeric(np.asarray(root_z)),
            "root_pitch_rad": numeric(np.asarray(root_pitch)),
            "waist_error_actual_minus_command_rad": numeric(np.asarray(waist_errors)),
            "upper_abs_error_rad": numeric(np.asarray(upper_errors)),
            "upper_q_MAE_rad": float(np.mean(upper_errors)),
            "upper_q_P95_rad": float(np.percentile(upper_errors, 95)),
            "upper_q_max_rad": float(np.max(upper_errors)),
            "physical_palm_simulator": {
                side: {
                    "xyz_W_m": numeric(sim_xyz[side]),
                    "normal_error_deg": numeric(np.asarray(sim_normal[side])),
                    "distal_error_deg": numeric(np.asarray(sim_distal[side])),
                } for side in ("left", "right")
            },
        },
        "pinocchio_counterfactual_palm_xyz_W_m": {
            name: {side: numeric(pin_xyz[name][side]) for side in ("left", "right")} for name in names
        },
        "pinocchio_vs_simulator_actual_fk_alignment": sim_pin_alignment,
        "palm_drop_contribution": contributions,
        "root_cause_classification": root_cause,
        "interpretation": (
            "Sequential counterfactual: measured lower/root-orientation and all non-addressed joints remain fixed; "
            "first replace upper14 with reference, then waist with +6deg reference, then root z with .75m. "
            "The remaining term is explicitly not attributed to one joint group."
        ),
    }
    write_json(args.output.resolve(), output)
    print(json.dumps(clean(output), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
