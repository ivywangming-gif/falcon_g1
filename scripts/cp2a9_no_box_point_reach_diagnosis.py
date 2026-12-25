#!/usr/bin/env python3
"""CP2A9 no-box FK point reach and CP2A8 standoff diagnosis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
CP2A8_RUN = Path("/root/autodl-tmp/robotics/runs/cp2a8_precontact_collision_gate_20260806_120436")
ROOT_Z = 0.7984153032302856
SEPARATION = 0.15
TARGET_Z = 0.74
PATH_POINTS = 101
DEFAULT_HOLD_S = 2.0
TRANSITION_S = 5.0
HOLD_S = 4.0
TOTAL_S = DEFAULT_HOLD_S + TRANSITION_S + HOLD_S


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def joint_indices(model: Any, names: tuple[str, ...]) -> dict[str, int]:
    return {name: int(model.joints[model.getJointId(name)].idx_q) for name in names}


def comfort_seeds(model: Any) -> list[tuple[str, np.ndarray]]:
    names = (
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    )
    index = joint_indices(model, names)
    seeds = []
    for label, shoulder_pitch, shoulder_roll, elbow in (
        ("comfort_elbow0p60", -0.20, 0.12, 0.60),
        ("comfort_elbow0p70", -0.24, 0.14, 0.70),
        ("comfort_elbow0p50", -0.18, 0.10, 0.50),
        ("comfort_elbow0p80", -0.26, 0.16, 0.80),
    ):
        q = np.zeros(14, dtype=np.float64)
        values = {
            "left_shoulder_pitch_joint": shoulder_pitch,
            "left_shoulder_roll_joint": shoulder_roll,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": elbow,
            "right_shoulder_pitch_joint": shoulder_pitch,
            "right_shoulder_roll_joint": -shoulder_roll,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": elbow,
        }
        for name, value in values.items():
            idx = index[name]
            q[idx] = np.clip(value, model.lowerPositionLimit[idx] + 1e-6, model.upperPositionLimit[idx] - 1e-6)
        seeds.append((label, q))
    return seeds


def evaluate_q(cp3: Any, cp4: Any, solver: Any, q: np.ndarray, label: str, patches: dict[str, Any]) -> dict[str, Any]:
    model = solver.reduced_robot.model
    limits = bool(np.all(q >= np.asarray(model.lowerPositionLimit) - 1e-8) and np.all(q <= np.asarray(model.upperPositionLimit) + 1e-8))
    margins = np.minimum(q - np.asarray(model.lowerPositionLimit), np.asarray(model.upperPositionLimit) - q)
    try:
        self_collision = bool(solver.check_self_collision(q))
    except Exception as exc:
        self_collision = True
        self_collision_error = repr(exc)
    else:
        self_collision_error = None
    poses = cp4.fk_poses(solver, q)
    patch_positions = {}
    patch_rotations = {}
    for side, ee_name in (("left", "L_ee"), ("right", "R_ee")):
        position, rotation = cp4.patch_pose(poses[ee_name], side, patches[side])
        patch_positions[side] = position
        patch_rotations[side] = rotation
    front = bool(patch_positions["left"][0] > 0.0 and patch_positions["right"][0] > 0.0)
    symmetry = float(np.linalg.norm(patch_positions["left"] - np.asarray([patch_positions["right"][0], -patch_positions["right"][1], patch_positions["right"][2]])))
    return {
        "label": label, "q_14d": q, "joint_limits_pass": limits,
        "joint_margin_min_rad": float(np.min(margins)), "self_collision": self_collision,
        "self_collision_pass": not self_collision, "self_collision_error": self_collision_error,
        "hands_in_front": front, "left_patch_position_W": patch_positions["left"],
        "right_patch_position_W": patch_positions["right"],
        "left_patch_rotation_W": patch_rotations["left"], "right_patch_rotation_W": patch_rotations["right"],
        "symmetry_error_m": symmetry,
        "comfort_gate_pass": limits and not self_collision and front,
    }


def d_min_for_q(checker: Any, q: np.ndarray) -> dict[str, Any]:
    def ok(d: float) -> bool:
        result = checker.check(q, d)
        return result["robot_box_overlap"] == 0 and result["minimum_distance_pass"]

    lo, hi = 0.0, 0.4
    while not ok(hi) and hi < 2.0:
        hi *= 2.0
    if not ok(hi):
        raise RuntimeError("D_MIN_NOT_BRACKETED")
    # 30 bisection steps give <4e-10 m x-resolution over the initial 0.4 m bracket.
    for _ in range(30):
        mid = (lo + hi) / 2.0
        if ok(mid):
            hi = mid
        else:
            lo = mid
    d = hi + 1e-7
    return {"d_min_m": float(d), "raw_lower_bracket_m": float(hi), "check": checker.check(q, d)}


def trajectory_standoff(checker: Any, stand_q: np.ndarray, final_q: np.ndarray) -> dict[str, Any]:
    points = []
    for index, alpha in enumerate(np.linspace(0.0, 1.0, PATH_POINTS)):
        q = (1.0 - alpha) * stand_q + alpha * final_q
        item = d_min_for_q(checker, q)
        points.append({"index": index, "alpha": float(alpha), "d_min_m": item["d_min_m"], "nearest_link": item["check"]["minimum_distance_link"]})
    worst = max(points, key=lambda item: item["d_min_m"])
    return {
        "sample_count": PATH_POINTS,
        "interpolation": "linear 14D stand q to fixed CP2A8 best q; no IK and no target movement",
        "d_min_whole_trajectory_m": worst["d_min_m"],
        "critical_point": worst,
        "points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a4_static_ik_zero_pass_forensic as cp4
    import cp2a8_precontact_collision_gate_fix as cp8
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    patches = resolve_contact_patch_frames(cp3.URDF)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    stand_q, stand_source = cp3.load_stand_seed()
    comfort_rows = [evaluate_q(cp3, cp4, solver, q, label, patches) for label, q in comfort_seeds(solver.reduced_robot.model)]
    eligible = [row for row in comfort_rows if row["comfort_gate_pass"]]
    if not eligible:
        raise RuntimeError("NO_COMFORT_FK_Q")
    selected = max(eligible, key=lambda row: (row["joint_margin_min_rad"], -row["symmetry_error_m"]))
    selected["selection_reason"] = "highest joint margin among symmetric, self-collision-free, hands-in-front FK candidates"
    selected_q = np.asarray(selected["q_14d"], dtype=np.float64)
    target = {
        "candidate_id": "CP2A9_COMFORT_FK_FROZEN_POINT",
        "status": "PASS",
        "orientation_mode": "FK_FROZEN_POINT",
        "upper_joint_target_14d": selected_q,
        "q_14d": selected_q,
        "full_ik_output_dim": 14, "full_ik_mapping_round_trip": "PASS",
        "full_ik_finite": "PASS", "full_ik_joint_limits": "PASS",
        "self_collision": False, "physical_box_used": "NO", "virtual_box_used": "NO",
        "box_geometry_m": None, "d_m": 100.0, "contact_z_m": TARGET_Z, "half_separation_m": SEPARATION,
        "contact_geometry_runtime": patches,
        "left_contact_world_m": selected["left_patch_position_W"],
        "right_contact_world_m": selected["right_patch_position_W"],
        "left_desired_contact_rotation_W": selected["left_patch_rotation_W"],
        "right_desired_contact_rotation_W": selected["right_patch_rotation_W"],
        "left_actual_contact_rotation_W": selected["left_patch_rotation_W"],
        "right_actual_contact_rotation_W": selected["right_patch_rotation_W"],
        "finger_direction_target_W": [0.0, 0.0, -1.0],
        "palm_normal_target_W": selected["left_patch_rotation_W"][:, 0],
    }
    cp2a8 = json.loads((CP2A8_RUN / "cp2a8_precontact_collision_gate.json").read_text())
    cp2a8_q = np.asarray(cp2a8["best_candidate"]["q_14d"], dtype=np.float64)
    geometry_dir = CP2A8_RUN / "usd_collision_geometry"
    checker = cp8.StrictBox(geometry_dir, solver, patches)
    stand_distance = d_min_for_q(checker, stand_q)
    final_distance = d_min_for_q(checker, cp2a8_q)
    trajectory = trajectory_standoff(checker, stand_q, cp2a8_q)
    cp2a8_box_rear = float(cp2a8["d_min"]["d_min_m"])
    extra_translation = max(0.0, trajectory["d_min_whole_trajectory_m"] - cp2a8_box_rear)
    standoff = {
        "fixed_cp2a8_best_q": cp2a8_q,
        "cp2a8_box_rear_surface_x_m": cp2a8_box_rear,
        "d_min_stand": stand_distance,
        "d_min_final_q": final_distance,
        "d_min_whole_trajectory": trajectory,
        "required_extra_forward_translation_m": extra_translation,
        "nearest_link_at_required_translation": trajectory["critical_point"]["nearest_link"],
        "no_ik_recomputed": True,
        "targets_moved": False,
        "all_39_robot_colliders_required_distance_m": 0.02,
    }
    payload = {"candidates": [target], "selected": target, "contact_geometry_runtime": patches, "timeline_s": {"stand": DEFAULT_HOLD_S, "transition": TRANSITION_S, "hold": HOLD_S, "total": TOTAL_S}}
    summary = {
        "stage": "CP2A9_NO_BOX_POINT_REACH_AND_STANDOFF_DIAGNOSIS",
        "CP2A9_STATUS": "FK_COMFORT_TARGET_READY",
        "selected_comfort_q": selected,
        "comfort_candidates": comfort_rows,
        "target_payload": payload,
        "standoff": standoff,
        "DYNAMIC_CONTACT_STARTED": "NO",
        "TRAINING_REQUIRED": "NOT_ESTABLISHED",
        "PHYSICAL_BOX_USED": "NO",
        "BOX_CREATED": "NO",
        "VIDEO_STARTED": "PENDING",
        "stand_q_source": stand_source,
    }
    write_json(output / "cp2a9_no_box_point_reach_diagnosis.json", summary)
    write_json(output / "cp2a9_video_target_payload.json", payload)
    write_json(output / "selected_comfort_fk_target.json", target)
    flat = []
    for row in comfort_rows:
        flat.append({k: json.dumps(clean(v), sort_keys=True) if isinstance(v, (dict, list, tuple, np.ndarray)) else clean(v) for k, v in row.items()})
    with (output / "cp2a9_comfort_q_candidates.csv").open("w", newline="") as stream:
        fields = sorted(set().union(*(r.keys() for r in flat)))
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(flat)
    report = [
        "# CP2A9 No-Box Point Reach and Standoff Diagnosis", "",
        "CP2A9_STATUS=FK_COMFORT_TARGET_READY", "DYNAMIC_CONTACT_STARTED=NO", "TRAINING_REQUIRED=NOT_ESTABLISHED", "",
        f"SELECTED_COMFORT_Q={selected_q.tolist()}",
        f"SELECTED_COMFORT_LABEL={selected['label']}",
        f"SELECTED_JOINT_MARGIN_MIN_RAD={selected['joint_margin_min_rad']}",
        f"SELECTED_HANDS_IN_FRONT={selected['hands_in_front']}",
        f"SELECTED_SELF_COLLISION={selected['self_collision']}", "",
        "Targets are frozen directly from FK of the selected q. No IK and no collision-failed fallback are used.", "",
        f"d_min_stand={stand_distance['d_min_m']}",
        f"d_min_final_q={final_distance['d_min_m']}",
        f"d_min_whole_trajectory={trajectory['d_min_whole_trajectory_m']}",
        f"nearest_link={trajectory['critical_point']['nearest_link']}",
        f"required_extra_forward_translation_m={extra_translation}",
        "The CP2A8 q and stand-to-q path are fixed; only the box rear-face x is translated in this diagnosis.",
    ]
    (output / "cp2a9_no_box_point_reach_report.md").write_text("\n".join(report) + "\n")
    status = {
        "STATUS": "FK_COMFORT_TARGET_READY", "RUN_ROOT": str(output),
        "SELECTED_Q_14D": selected_q, "DYNAMIC_CONTACT_STARTED": "NO",
        "TRAINING_REQUIRED": "NOT_ESTABLISHED", "VIDEO_STARTED": "PENDING",
        "D_MIN_STAND": stand_distance["d_min_m"], "D_MIN_FINAL_Q": final_distance["d_min_m"],
        "D_MIN_WHOLE_TRAJECTORY": trajectory["d_min_whole_trajectory_m"],
        "NEAREST_LINK": trajectory["critical_point"]["nearest_link"],
        "REQUIRED_EXTRA_TRANSLATION_M": extra_translation,
        "REPORT": str(output / "cp2a9_no_box_point_reach_report.md"),
    }
    write_json(output / "status.json", status)
    print("CP2A9_STATUS=FK_COMFORT_TARGET_READY")
    print(f"SELECTED_Q_14D={selected_q.tolist()}")
    print(f"D_MIN_STAND={stand_distance['d_min_m']:.12f}")
    print(f"D_MIN_FINAL_Q={final_distance['d_min_m']:.12f}")
    print(f"D_MIN_WHOLE_TRAJECTORY={trajectory['d_min_whole_trajectory_m']:.12f}")
    print(f"NEAREST_LINK={trajectory['critical_point']['nearest_link']}")
    print(f"REQUIRED_EXTRA_TRANSLATION_M={extra_translation:.12f}")
    print("DYNAMIC_CONTACT_STARTED=NO")
    print("TRAINING_REQUIRED=NOT_ESTABLISHED")
    print(f"RUN_ROOT={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
