#!/usr/bin/env python3
"""Read-only WALK-window forensic and V6S fixed-speed reward calibration.

This script never creates an Isaac application, changes a checkpoint, or
trains.  It consumes the same 200-Hz evaluator telemetry for the exact q0
route and the requested V6R warm start, then reports measured gait symmetry
and the response curves used by the bounded V6S lower-recovery branch.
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


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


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
    if isinstance(value, (bool, str)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_value(value: str):
    """Evaluator CSV nested values are Python reprs, not necessarily JSON."""

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def scalar_summary(values: np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None, "min": None}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
        "min": float(np.min(array)),
    }


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def full_runs(values: np.ndarray, dt: float) -> tuple[list[float], list[float]]:
    """Return complete stance and swing durations; edge-truncated runs omitted."""

    if len(values) < 3:
        return [], []
    runs: list[tuple[bool, int, int]] = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or bool(values[index]) != bool(values[start]):
            runs.append((bool(values[start]), start, index))
            start = index
    stance, swing = [], []
    for index, (contact, start, end) in enumerate(runs):
        if index == 0 or index == len(runs) - 1:
            continue
        duration = (end - start) * dt
        (stance if contact else swing).append(duration)
    return stance, swing


def read_window(path: Path, start_s: float, end_s: float) -> list[dict]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = [row for row in rows if start_s <= float(row["time_s"]) <= end_s]
    if not selected:
        raise RuntimeError(f"WALK_WINDOW_EMPTY:{path}")
    return selected


def pair_values(rows: list[dict], field: str) -> np.ndarray:
    return np.asarray([parse_value(row[field]) for row in rows], dtype=np.float64)


def gait_case(rows: list[dict], label: str, dt: float) -> dict:
    from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER

    q = pair_values(rows, "q29_official_rad")
    dq = pair_values(rows, "dq29_official_rps")
    torque_present = "applied_torque_29d_Nm" in rows[0]
    torque = pair_values(rows, "applied_torque_29d_Nm") if torque_present else np.full_like(q, np.nan)
    effort = pair_values(rows, "applied_torque_effort_ratio_29d") if torque_present else np.full_like(q, np.nan)
    root = pair_values(rows, "root_pos_w_m")
    foot = np.asarray(
        [[parse_value(row["foot_position_w_m"])[side] for side in ("left", "right")] for row in rows],
        dtype=np.float64,
    )
    foot_velocity = np.asarray(
        [[parse_value(row["foot_velocity_w_mps"])[side] for side in ("left", "right")] for row in rows],
        dtype=np.float64,
    )
    contact = np.asarray(
        [[bool(parse_value(row["foot_contact_state"])[side]) for side in ("left", "right")] for row in rows],
        dtype=bool,
    )

    lower_pairs = (
        ("hip_pitch", "left_hip_pitch_joint", "right_hip_pitch_joint"),
        ("hip_roll", "left_hip_roll_joint", "right_hip_roll_joint"),
        ("knee", "left_knee_joint", "right_knee_joint"),
        ("ankle_pitch", "left_ankle_pitch_joint", "right_ankle_pitch_joint"),
        ("ankle_roll", "left_ankle_roll_joint", "right_ankle_roll_joint"),
    )
    joints = {}
    for compact, left_name, right_name in lower_pairs:
        left = OFFICIAL_POLICY_JOINT_ORDER.index(left_name)
        right = OFFICIAL_POLICY_JOINT_ORDER.index(right_name)
        item = {}
        for side, index in (("left", left), ("right", right)):
            item[side] = {
                "ROM_rad": float(np.ptp(q[:, index])),
                "velocity_abs_p95_radps": float(np.percentile(np.abs(dq[:, index]), 95)),
                "applied_torque_abs_p95_Nm": float(np.percentile(np.abs(torque[:, index]), 95)),
                "applied_torque_abs_max_Nm": float(np.max(np.abs(torque[:, index]))),
                "effort_ratio_p95": float(np.percentile(effort[:, index], 95)),
                "effort_ratio_max": float(np.max(effort[:, index])),
            }
        item["symmetry_abs_ROM_rad"] = abs(item["left"]["ROM_rad"] - item["right"]["ROM_rad"])
        item["symmetry_abs_torque_p95_Nm"] = abs(
            item["left"]["applied_torque_abs_p95_Nm"] - item["right"]["applied_torque_abs_p95_Nm"]
        )
        joints[compact] = item

    feet = {}
    for side_index, side in enumerate(("left", "right")):
        side_contact = contact[:, side_index]
        stance, swing = full_runs(side_contact, dt)
        touchdown = np.flatnonzero(side_contact[1:] & ~side_contact[:-1]) + 1
        touchdown_x = foot[touchdown, side_index, 0]
        touchdown_x_rel = touchdown_x - root[touchdown, 0]
        step_length = np.abs(np.diff(touchdown_x))
        swing_mask = ~side_contact
        ground_proxy = float(np.min(foot[:, side_index, 2]))
        clearance = foot[swing_mask, side_index, 2] - ground_proxy if np.any(swing_mask) else np.zeros(0)
        contact_slip = np.linalg.norm(foot_velocity[side_contact, side_index, :2], axis=1)
        feet[side] = {
            "contact_fraction": float(np.mean(side_contact)),
            "stance_duration_s": scalar_summary(np.asarray(stance)),
            "swing_duration_s": scalar_summary(np.asarray(swing)),
            "touchdown_count": int(len(touchdown)),
            "touchdown_x_relative_root_m": scalar_summary(touchdown_x_rel),
            "step_length_proxy_m": scalar_summary(step_length),
            "swing_clearance_proxy_m": scalar_summary(clearance),
            "contact_slip_mps": scalar_summary(contact_slip),
        }

    velocity = np.asarray([float(row["vx_mps"]) for row in rows], dtype=np.float64)
    yaw = np.asarray([float(row["root_yaw_rad"]) for row in rows], dtype=np.float64)
    roll = np.asarray([float(row["root_roll_rad"]) for row in rows], dtype=np.float64)
    pitch = np.asarray([float(row["root_pitch_rad"]) for row in rows], dtype=np.float64)
    waist_actual = np.asarray([float(row["waist_pitch_actual_rad"]) for row in rows], dtype=np.float64)
    waist_ref = np.asarray([float(row["waist_pitch_ref_rad"]) for row in rows], dtype=np.float64)
    support = np.asarray([float(row["support_margin_proxy_m"]) for row in rows], dtype=np.float64)
    total_effort = np.asarray([float(row["applied_torque_effort_ratio_max"]) for row in rows], dtype=np.float64)
    total_slip = np.asarray([float(row["foot_slip_mps"]) for row in rows], dtype=np.float64)

    symmetry = {
        "contact_fraction_abs": abs(feet["left"]["contact_fraction"] - feet["right"]["contact_fraction"]),
        "stance_duration_median_abs_s": abs(
            (feet["left"]["stance_duration_s"]["median"] or 0.0)
            - (feet["right"]["stance_duration_s"]["median"] or 0.0)
        ),
        "swing_duration_median_abs_s": abs(
            (feet["left"]["swing_duration_s"]["median"] or 0.0)
            - (feet["right"]["swing_duration_s"]["median"] or 0.0)
        ),
        "step_length_median_abs_m": abs(
            (feet["left"]["step_length_proxy_m"]["median"] or 0.0)
            - (feet["right"]["step_length_proxy_m"]["median"] or 0.0)
        ),
        "touchdown_x_relative_root_median_abs_m": abs(
            (feet["left"]["touchdown_x_relative_root_m"]["median"] or 0.0)
            - (feet["right"]["touchdown_x_relative_root_m"]["median"] or 0.0)
        ),
        "swing_clearance_median_abs_m": abs(
            (feet["left"]["swing_clearance_proxy_m"]["median"] or 0.0)
            - (feet["right"]["swing_clearance_proxy_m"]["median"] or 0.0)
        ),
        "contact_slip_mean_abs_mps": abs(
            (feet["left"]["contact_slip_mps"]["mean"] or 0.0)
            - (feet["right"]["contact_slip_mps"]["mean"] or 0.0)
        ),
        "joint_ROM_abs_rad": {name: float(value["symmetry_abs_ROM_rad"]) for name, value in joints.items()},
    }
    displacement_xy = root[-1, :2] - root[0, :2]
    start_heading = float(yaw[0])
    forward_axis = np.asarray((math.cos(start_heading), math.sin(start_heading)), dtype=np.float64)
    lateral_axis = np.asarray((-math.sin(start_heading), math.cos(start_heading)), dtype=np.float64)
    return {
        "label": label,
        "frames": int(len(rows)),
        "window_s": [float(rows[0]["time_s"]), float(rows[-1]["time_s"])],
        "locomotion": {
            "mean_vx_mps": float(np.mean(velocity)),
            "vx_std_mps": float(np.std(velocity)),
            "delta_x_m": float(root[-1, 0] - root[0, 0]),
            "delta_y_m": float(root[-1, 1] - root[0, 1]),
            "walk_start_yaw_rad": start_heading,
            "delta_forward_relative_start_heading_m": float(np.dot(displacement_xy, forward_axis)),
            "delta_lateral_relative_start_heading_m": float(np.dot(displacement_xy, lateral_axis)),
            "delta_yaw_rad": wrap(float(yaw[-1] - yaw[0])),
        },
        "root": {
            "roll_rad": scalar_summary(roll),
            "pitch_rad": scalar_summary(pitch),
            "roll_abs_p95_rad": float(np.percentile(np.abs(roll), 95)),
            "pitch_abs_p95_rad": float(np.percentile(np.abs(pitch), 95)),
            "support_margin_proxy_m": scalar_summary(support),
            "foot_slip_mps": scalar_summary(total_slip),
        },
        "waist": {
            "MAE_rad": float(np.mean(np.abs(waist_actual - waist_ref))),
            "actual_rad": scalar_summary(waist_actual),
            "reference_rad": scalar_summary(waist_ref),
        },
        "feet": feet,
        "joints": joints,
        "effort": {
            "all_joint_effort_ratio_max": float(np.max(total_effort)),
            "all_joint_effort_ratio_p95": float(np.percentile(total_effort, 95)),
        },
        "symmetry": symmetry,
        "provenance": {
            "foot_metrics": "200-Hz evaluator ankle-roll-link center/contact-state proxy; not a foot-sole force plate",
            "torque": "IsaacLab ArticulationData.applied_torque after ISAACLAB_TO_OFFICIAL named mapping",
        },
    }


def response(vx: float, command: float, sigma: float) -> float:
    return math.exp(-((command - vx) ** 2) / sigma)


def reward_curve() -> dict:
    command = 0.30
    velocities = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
    official_sigma = 0.25
    narrow_sigma = 0.01
    # V6S retains the official +2.0 component and allocates the remaining
    # V6R target-peak scale (+3.0) to the explicitly narrow task term.  At
    # vx=.30 the total peak is still 5.0; the slope away from .30 is now
    # visibly strong without pretending the official curve disappeared.
    official_scale, narrow_scale = 2.0, 3.0
    rows = []
    for vx in velocities:
        official = response(vx, command, official_sigma)
        narrow = response(vx, command, narrow_sigma)
        rows.append({
            "actual_vx_mps": vx,
            "error_mps": vx - command,
            "official_raw_sigma_0p25": official,
            "v6r_push_replacement_raw_sigma_0p01": narrow,
            "v6s_narrow_raw_sigma_0p01": narrow,
            "v6s_official_weighted": official_scale * official,
            "v6s_narrow_weighted": narrow_scale * narrow,
            "v6s_combined_weighted": official_scale * official + narrow_scale * narrow,
        })
    return {
        "formula_audit": {
            "official_source": "humanoidverse decoupled_locomotion_stand_height_waist_wbc_ma.py::_reward_tracking_lin_vel_x",
            "official_formula": "exp(-(vx_cmd-vx)^2 / reward_tracking_sigma.lin_vel)",
            "official_sigma": official_sigma,
            "v6r_source": "falcon_g1.stage_a_v6r_joint.StageAV6RFalconJointTask::_reward_tracking_lin_vel_x",
            "v6r_push_formula": "exp(-(vx_cmd-vx)^2 / 0.01), replacing the official term only on PUSH",
            "v6r_raw_at_vx_0p447": response(0.447, command, narrow_sigma),
            "official_raw_at_vx_0p447": response(0.447, command, official_sigma),
            "interpretation": (
                "The .917 value is the pre-V6R official sigma=.25 curve. The inspected V6R PUSH override is "
                "already .01 and yields about .115 at .447; V6S follows the user instruction to restore the "
                "official component and add, rather than replace with, the narrow fixed-speed component."
            ),
        },
        "v6s_selected_contract": {
            "command_vx_mps": command,
            "official_scale": official_scale,
            "narrow_fixed_vx_scale": narrow_scale,
            "narrow_sigma": narrow_sigma,
            "selection_rationale": (
                "sigma=.01 is the existing inspected V6R narrow response: |error|=.05 has raw .779 and "
                "|error|=.15 has raw .105. Keeping official +2 and narrow +3 preserves the V6R total +5 "
                "target-peak calibration while making off-target reward materially lower."
            ),
        },
        "rows": rows,
    }


def classification(q0: dict, push: dict) -> dict:
    base = q0["symmetry"]
    current = push["symmetry"]
    stance = (
        current["contact_fraction_abs"] > max(base["contact_fraction_abs"] + 0.10, 0.10)
        or current["stance_duration_median_abs_s"] > base["stance_duration_median_abs_s"] + 0.05
    )
    step = (
        current["touchdown_x_relative_root_median_abs_m"]
        > base["touchdown_x_relative_root_median_abs_m"] + 0.05
        or current["step_length_median_abs_m"] > base["step_length_median_abs_m"] + 0.04
    )
    roll = (
        abs(push["root"]["roll_rad"]["median"] or 0.0) > q0["root"]["roll_abs_p95_rad"]
        or push["root"]["roll_abs_p95_rad"] > 1.25 * q0["root"]["roll_abs_p95_rad"]
    )
    torque = push["effort"]["all_joint_effort_ratio_max"] >= 0.90
    components = []
    if step:
        components.append("STEP_LENGTH_ASYMMETRY")
    if stance:
        components.append("STANCE_TIME_ASYMMETRY")
    if roll:
        components.append("ROLL_COMPENSATION")
    if torque:
        components.append("TORQUE_LIMIT")
    if not components:
        components.append("NO_DOMINANT_GAIT_ASYMMETRY_IDENTIFIED")
    return {
        "classification": components,
        "symmetry_reward_required": bool(step or stance or roll),
        "torque_limit_evidence": "PRESENT" if torque else "NOT_PRESENT_AT_0p90_EFFORT_RATIO_SCREEN",
        "evidence": {
            "q0_contact_fraction_abs": base["contact_fraction_abs"],
            "push_contact_fraction_abs": current["contact_fraction_abs"],
            "q0_touchdown_x_relative_root_median_abs_m": base["touchdown_x_relative_root_median_abs_m"],
            "push_touchdown_x_relative_root_median_abs_m": current["touchdown_x_relative_root_median_abs_m"],
            "q0_root_roll_abs_p95_rad": q0["root"]["roll_abs_p95_rad"],
            "push_root_roll_abs_p95_rad": push["root"]["roll_abs_p95_rad"],
            "push_max_effort_ratio": push["effort"]["all_joint_effort_ratio_max"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q0-telemetry", required=True, type=Path)
    parser.add_argument("--push-telemetry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--curve-output", required=True, type=Path)
    parser.add_argument("--walk-start-s", type=float, default=5.0)
    parser.add_argument("--walk-end-s", type=float, default=9.0)
    args = parser.parse_args()
    if args.walk_end_s <= args.walk_start_s:
        raise RuntimeError("INVALID_WALK_WINDOW")
    q0_rows = read_window(args.q0_telemetry.resolve(), args.walk_start_s, args.walk_end_s)
    push_rows = read_window(args.push_telemetry.resolve(), args.walk_start_s, args.walk_end_s)
    q0 = gait_case(q0_rows, "q0_exact_recovered_official_route", 0.005)
    push = gait_case(push_rows, "v6r_final_upper_only_after15_joint_iter0010", 0.005)
    result = {
        "stage": "STAGE_A_V6S_STRAIGHT_GAIT_AND_PALM_RECOVERY",
        "mode": "READ_ONLY_GAIT_FORENSIC",
        "walk_window": {"t0_s": args.walk_start_s, "t1_s": args.walk_end_s, "reason": "same 4-s elapsed gait slice for direct-reset q0 and PUSH evaluations"},
        "sources": {"q0_telemetry": str(args.q0_telemetry.resolve()), "push_telemetry": str(args.push_telemetry.resolve())},
        "q0_official": q0,
        "v6r_start": push,
        "gait_failure_classification": classification(q0, push),
        "v6s_root_orientation_reference": {
            "root_roll_target_rad": 0.0,
            "root_pitch_target_rad": q0["root"]["pitch_rad"]["median"],
            "root_roll_q0_abs_p95_rad": q0["root"]["roll_abs_p95_rad"],
            "root_pitch_q0_abs_p95_rad": q0["root"]["pitch_abs_p95_rad"],
            "waist_is_independent": True,
            "interpretation": "root pitch target is the measured q0 WALK median, not the +6deg waist command",
        },
    }
    curve = reward_curve()
    write_json(args.output.resolve(), result)
    write_json(args.curve_output.resolve(), curve)
    print(json.dumps(clean({"forensic": result, "vx_reward_curve": curve}), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
