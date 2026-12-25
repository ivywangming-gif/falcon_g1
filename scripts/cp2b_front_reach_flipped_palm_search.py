#!/usr/bin/env python3
"""Small forward-position search for the flipped physical palm semantic frame."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FRAME_RUN = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343")
FRAME_JSON = FRAME_RUN / "physical_palm_frame.json"
POSITIVE_RESULTS = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json")
POSITIVE_Q = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/selected_positive_control_q.json")
ROOT_HEIGHT_REFERENCE_M = 0.7984153032302856
GRID_X_B = (0.22, 0.28, 0.34, 0.40)
GRID_S = (0.14, 0.18, 0.22)
GRID_Z_W = (0.55, 0.65, 0.75)
DESIRED_NORMAL_W = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_DISTAL_W = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
MIRROR_SIGNS = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
PALM_GATE_DEG = 3.0
DISTAL_GATE_DEG = 5.0
POSITION_REPORT_GATE_M = 0.03
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
EE_OFFSETS = {"left": np.asarray([0.15, -0.075, 0.0]), "right": np.asarray([0.15, 0.075, 0.0])}


def clean(value):
    if isinstance(value, dict): return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str): return value
    return str(value)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64); return vector / max(float(np.linalg.norm(vector)), 1e-12)


def angle_deg(first, second):
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def collision_pairs(full_solver, q):
    import pinocchio as pin

    pin.computeCollisions(full_solver.reduced_robot.model, full_solver.data, full_solver.geom_model, full_solver.geom_data, q, False)
    pairs = []
    for index, pair in enumerate(full_solver.geom_model.collisionPairs):
        if not full_solver.geom_data.collisionResults[index].isCollision(): continue
        first = full_solver.geom_model.geometryObjects[pair.first]; second = full_solver.geom_model.geometryObjects[pair.second]
        model = full_solver.reduced_robot.model
        pairs.append({"pair_index": int(index), "first_geometry": first.name, "second_geometry": second.name, "first_link": model.names[first.parentJoint], "second_link": model.names[second.parentJoint]})
    return pairs


def make_patches(palms):
    patches = {}
    for side in ("left", "right"):
        frame = np.asarray(palms[side]["frame_from_link"], dtype=np.float64).copy()
        # Freeze the sign-disambiguated contract: left -y, right +y.
        frame[:, 0] *= -1.0; frame[:, 1] *= -1.0
        patches[side] = {"patch_rotation_from_link": frame, "local_patch_offset_m": palms[side]["p_palm_local"], "p_palm_local": palms[side]["p_palm_local"]}
    return patches


def make_target(x_b, separation, z_w, pose, patches):
    from falcon_g1.cp2_full_wrist_target_generator import _target_for_ee

    R_wb = pose["rotation_W"]; p_wb = pose["position_W"]
    R_target_w = np.column_stack((DESIRED_NORMAL_W, np.cross(DESIRED_DISTAL_W, DESIRED_NORMAL_W), DESIRED_DISTAL_W))
    R_target_b = R_wb.T @ R_target_w
    left_w = p_wb + R_wb[:, 0] * x_b + R_wb[:, 1] * separation; left_w[2] = z_w
    right_w = p_wb + R_wb[:, 0] * x_b - R_wb[:, 1] * separation; right_w[2] = z_w
    left_b = R_wb.T @ (left_w - p_wb); right_b = R_wb.T @ (right_w - p_wb)
    left_target, _ = _target_for_ee("left", left_b, R_target_b, patches["left"])
    right_target, _ = _target_for_ee("right", right_b, R_target_b, patches["right"])
    return {"x_B_m": x_b, "half_separation_m": separation, "z_W_m": z_w, "target_rotation_W": R_target_w, "target_rotation_B": R_target_b, "left_target_world": left_w, "right_target_world": right_w, "left_target_B": left_b, "right_target_B": right_b, "left_target_T_B": left_target, "right_target_T_B": right_target}


def evaluate(full_solver, q, target, patches, pose, solver_meta, seed_name, seed_source):
    import pinocchio as pin

    model = full_solver.reduced_robot.model; data = model.createData(); pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    result = {"seed_name": seed_name, "seed_source": seed_source, "q_14d": q, "solver": solver_meta, "finite": bool(q.shape == (14,) and np.isfinite(q).all())}
    max_position = 0.0; max_normal = 0.0; max_distal = 0.0; natural_penalty = 0.0
    for side, prefix in (("left", "L"), ("right", "R")):
        ee = data.oMf[model.getFrameId(f"{prefix}_ee")]
        patch_R_B = ee.rotation @ np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        patch_B = ee.translation + ee.rotation @ (np.asarray(patches[side]["local_patch_offset_m"]) - EE_OFFSETS[side])
        patch_W = pose["position_W"] + pose["rotation_W"] @ patch_B; patch_R_W = pose["rotation_W"] @ patch_R_B
        shoulder = pose["position_W"] + pose["rotation_W"] @ data.oMf[model.getFrameId(f"{side}_shoulder_yaw_link")].translation
        elbow = pose["position_W"] + pose["rotation_W"] @ data.oMf[model.getFrameId(f"{side}_elbow_link")].translation
        wrist = pose["position_W"] + pose["rotation_W"] @ data.oMf[model.getFrameId(f"{side}_wrist_yaw_link")].translation
        forearm = patch_W - elbow; horizontal = max(float(np.linalg.norm(forearm[:2])), 1e-12); forearm_angle = float(np.degrees(np.arctan2(max(0.0, -forearm[2]), horizontal)))
        upper_arm = elbow - shoulder; upper_angle = float(np.degrees(np.arccos(np.clip(abs(float(upper_arm[2])) / max(float(np.linalg.norm(upper_arm)), 1e-12), -1.0, 1.0))))
        target_W = np.asarray(target[f"{side}_target_world"], dtype=np.float64); position_error = float(np.linalg.norm(patch_W - target_W)); normal_error = angle_deg(patch_R_W[:, 0], DESIRED_NORMAL_W); distal_error = angle_deg(patch_R_W[:, 2], DESIRED_DISTAL_W)
        pfront = bool(patch_B[0] > 0.0); elbow_above = bool(elbow[2] > patch_W[2])
        natural = abs(forearm_angle - 18.0) + max(0.0, 15.0 - upper_angle) * 0.5 + (0.0 if elbow_above else 20.0)
        result[side] = {"target_patch_position_W": target_W, "actual_patch_position_W": patch_W, "position_error_m": position_error, "patch_position_B": patch_B, "palm_normal_W": patch_R_W[:, 0], "distal_direction_W": patch_R_W[:, 2], "palm_normal_error_deg": normal_error, "distal_direction_error_deg": distal_error, "pelvis_front_x_B_m": float(patch_B[0]), "pelvis_front_pass": pfront, "shoulder_position_W": shoulder, "elbow_position_W": elbow, "wrist_position_W": wrist, "forearm_downward_angle_deg": forearm_angle, "upper_arm_angle_from_vertical_deg": upper_angle, "elbow_above_hand": elbow_above, "natural_penalty": natural}
        max_position = max(max_position, position_error); max_normal = max(max_normal, normal_error); max_distal = max(max_distal, distal_error); natural_penalty += natural
    limits = bool(result["finite"] and np.all(q >= model.lowerPositionLimit) and np.all(q <= model.upperPositionLimit)); margin = float(np.min(np.minimum(q - model.lowerPositionLimit, model.upperPositionLimit - q))) if result["finite"] else -np.inf
    pairs = collision_pairs(full_solver, q) if result["finite"] else []; self_collision = bool(pairs)
    mirror_error = float(np.linalg.norm(q[:7] - MIRROR_SIGNS * q[7:])) if result["finite"] else np.inf
    reasons = []
    if not solver_meta.get("success", False): reasons.append("SOLVER_NOT_SUCCESSFUL")
    if not result["finite"]: reasons.append("NONFINITE_OR_WRONG_DIMENSION")
    if not all(result[side]["pelvis_front_pass"] for side in ("left", "right")): reasons.append("HAND_NOT_IN_PELVIS_FRONT")
    if max_normal > 3.0: reasons.append("PALM_NORMAL_ERROR")
    if max_distal > 5.0: reasons.append("DISTAL_DIRECTION_ERROR")
    if not limits: reasons.append("JOINT_LIMITS")
    if self_collision: reasons.append("SELF_COLLISION")
    result.update({"max_position_error_m": max_position, "position_report_gate_m": POSITION_REPORT_GATE_M, "joint_limits_pass": limits, "joint_limit_margin_min_rad": margin, "self_collision": self_collision, "self_collision_pairs": pairs, "mirror_q_error_l2": mirror_error, "elbow_natural_penalty": natural_penalty, "static_hard_gate_pass": not reasons, "hard_gate_reasons": reasons})
    return result


def run_search(run_root):
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2b_physical_palm_frame_calibration as calibration
    import cp2a3_static_feasible_contact_pose_search as cp3
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    metadata, meshes = calibration.load_meshes(); palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}; patches = make_patches(palms)
    settled = json.loads(POSITIVE_RESULTS.read_text()); T_WB = np.asarray(settled["settled_pelvis_T_WB"], dtype=np.float64); pose = {"position_W": T_WB[:3, 3], "rotation_W": T_WB[:3, :3], "T_WB": T_WB}
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}; full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    stable, stable_source = cp3.load_stand_seed(); old = np.asarray(json.loads(POSITIVE_Q.read_text())["D_selected"]["q_14d"], dtype=np.float64); bent = cp3.build_bent_seed(full_solver.reduced_robot.model); seeds = [("stable_stand_actual_14d", stable, stable_source), ("prior_comfortable_positive_control_q", old, str(POSITIVE_Q)), ("symmetric_bent_elbow_14d", bent, "cp2a3.build_bent_seed")]
    rows = []; candidate_count = 0
    for x_b in GRID_X_B:
        for separation in GRID_S:
            for z_w in GRID_Z_W:
                target = make_target(x_b, separation, z_w, pose, patches); candidate_id = f"xB{x_b:.2f}_s{separation:.2f}_zW{z_w:.2f}"; candidate_count += 1
                for seed_name, seed, source in seeds:
                    with contextlib.redirect_stdout(io.StringIO()):
                        q, solver_meta = cp3.raw_solve(full_solver, target["left_target_T_B"], target["right_target_T_B"], seed)
                    row = evaluate(full_solver, q, target, patches, pose, solver_meta, seed_name, source); row.update({"candidate_id": candidate_id, "x_B_m": x_b, "half_separation_m": separation, "z_W_m": z_w, "target": target}); rows.append(row)
    passing = [row for row in rows if row["static_hard_gate_pass"]]
    passing.sort(key=lambda row: (max(row["left"]["palm_normal_error_deg"], row["right"]["palm_normal_error_deg"], row["left"]["distal_direction_error_deg"], row["right"]["distal_direction_error_deg"]), -row["joint_limit_margin_min_rad"], row["mirror_q_error_l2"], row["elbow_natural_penalty"], row["max_position_error_m"]))
    top = passing[:3]
    summary = {"stage": "CP2B_FRONT_REACH_FLIPPED_PALM_SEARCH", "status": "PASS" if passing else "NO_PASS", "search_paused_after_stage": True, "contact_point_search_started": False, "dynamic_contact_started": False, "training_started": False, "physical_box_used": False, "semantic_contract": {"left_palm_normal_local": "-y", "right_palm_normal_local": "+y", "distal_axis_source": str(FRAME_JSON), "desired_normal_W": DESIRED_NORMAL_W, "desired_distal_W": DESIRED_DISTAL_W}, "settled_pelvis_T_WB": T_WB, "target_definition": "x_B and y_B are pelvis-frame coordinates; z_W is world height; world target is FK-verified after one pelvis transform", "grids": {"x_B_m": GRID_X_B, "half_separation_m": GRID_S, "z_W_m": GRID_Z_W}, "candidate_count": candidate_count, "solution_count": len(rows), "solver_seed_count_per_candidate": 3, "full_ik_class": "G1_29_ArmIK", "full_ik_output_dim": 14, "hard_gates": {"palm_normal_error_deg_max": 3.0, "distal_error_deg_max": 5.0, "joint_limits": True, "self_collision": True, "pelvis_front": True}, "pass_count": len(passing), "top3": top, "all_rows": rows, "failure_reason_counts": dict(Counter(reason for row in rows for reason in row["hard_gate_reasons"])), "video": None}
    atomic_json(run_root / "cp2b_front_reach_flipped_palm_search.json", summary)
    fields = ["candidate_id", "seed_name", "x_B_m", "half_separation_m", "z_W_m", "static_hard_gate_pass", "max_position_error_m", "joint_limit_margin_min_rad", "mirror_q_error_l2", "elbow_natural_penalty", "self_collision", "hard_gate_reasons"]
    with (run_root / "cp2b_front_reach_flipped_palm_search.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows: writer.writerow({field: row.get(field) for field in fields})
    report = ["# CP2B Front Reach Flipped Palm Search", "", f"Status: `{summary['status']}`; candidates: `{candidate_count}`; solutions: `{len(rows)}`; static passes: `{len(passing)}`.", "", "No box, contact, pushing, or training was started.", "", "Ranking: self-collision-free, orientation error, joint margin, mirror error, elbow naturalness.", ""]
    report.append("## Top candidates")
    for rank, row in enumerate(top, 1): report.append(f"{rank}. `{row['candidate_id']}` seed `{row['seed_name']}` position max `{row['max_position_error_m']:.4f} m`, orientation `{max(row['left']['palm_normal_error_deg'], row['right']['palm_normal_error_deg'], row['left']['distal_direction_error_deg'], row['right']['distal_direction_error_deg']):.4f} deg`, mirror `{row['mirror_q_error_l2']:.4f}`, naturalness `{row['elbow_natural_penalty']:.4f}`")
    if not top:
        report += ["", "## Best failed candidates"]
        failed = sorted(rows, key=lambda row: (bool(row["self_collision"]), max(row["left"]["palm_normal_error_deg"], row["right"]["palm_normal_error_deg"], row["left"]["distal_direction_error_deg"], row["right"]["distal_direction_error_deg"]), row["max_position_error_m"]))[:5]
        for row in failed:
            pairs = "; ".join(f"{p['first_link']}/{p['second_link']}" for p in row["self_collision_pairs"])
            report.append(f"- `{row['candidate_id']}` `{row['seed_name']}` reasons={row['hard_gate_reasons']} pairs={pairs}")
    report += ["", f"- JSON: `{run_root / 'cp2b_front_reach_flipped_palm_search.json'}`", f"- CSV: `{run_root / 'cp2b_front_reach_flipped_palm_search.csv'}`"]
    (run_root / "cp2b_front_reach_flipped_palm_search_report.md").write_text("\n".join(report) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args(); stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"); run_root = (args.run_root or (REPO.parent / "runs" / f"cp2b_front_reach_flipped_palm_search_{stamp}")).resolve(); run_root.mkdir(parents=True, exist_ok=True)
    summary = run_search(run_root); print(f"CP2B_FRONT_REACH_FLIPPED_PALM_SEARCH={summary['status']}\nRUN_ROOT={run_root}\nPASS_COUNT={summary['pass_count']}\nDYNAMIC_CONTACT_STARTED=NO\nTRAINING_REQUIRED=NOT_ESTABLISHED", flush=True); return 0


if __name__ == "__main__": raise SystemExit(main())
