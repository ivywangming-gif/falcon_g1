#!/usr/bin/env python3
"""Offline CP2A3 full-wrist contact-pose search with FK revalidation.

This stage deliberately does not import Isaac Lab or start a simulator.  The
official full-wrist G1_29_ArmIK solver is used for every seed, then Pinocchio
FK is recomputed from the returned 14-D configuration before any candidate can
pass the static hard gate.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
ROOT_HEIGHT_REFERENCE_M = 0.7984153032302856
BOX_DIMS_M = (1.20, 0.70, 0.80)
BOX_REAR_SURFACE_X_M = -0.60
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
EE_OFFSETS = {
    "left": np.asarray([0.15, -0.075, 0.0], dtype=np.float64),
    "right": np.asarray([0.15, 0.075, 0.0], dtype=np.float64),
}
GRID_D_M = (0.30, 0.35, 0.40)
GRID_CONTACT_Z_M = (0.66, 0.70, 0.74)
GRID_HALF_SEPARATION_M = (0.15, 0.17)
TIER_CONFIG = (
    ("TIER_A", 0, (0.0,)),
    ("TIER_B", 1, (-10.0, 10.0)),
    ("TIER_C", 2, (-20.0, 20.0)),
)
STAND_SEED_CSV = Path("/root/autodl-tmp/robotics/runs/falcon_proven_cp1_stand_canary_20260805_085255/stand_upper_target_actual.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def normalize(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm < 1e-12 or not np.isfinite(norm):
        raise ValueError("NONFINITE_OR_ZERO_AXIS")
    return value / norm


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def contact_rotation(palm_normal: np.ndarray, finger_direction: np.ndarray) -> np.ndarray:
    normal = normalize(palm_normal)
    finger = normalize(finger_direction)
    lateral = normalize(np.cross(finger, normal))
    rotation = np.column_stack((normal, lateral, finger))
    if np.linalg.det(rotation) < 0.0:
        rotation[:, 1] *= -1.0
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or np.linalg.det(rotation) < 0.99:
        raise ValueError("CONTACT_FRAME_NOT_RIGHT_HANDED")
    return rotation


def reset_solver(solver: Any, seed: np.ndarray) -> None:
    solver.init_data = np.asarray(seed, dtype=np.float64).copy()
    if hasattr(solver, "smooth_filter"):
        solver.smooth_filter._data_queue = []
        solver.smooth_filter._filtered_data = np.zeros_like(solver.init_data)


def solver_stats(solver: Any) -> dict[str, Any]:
    try:
        stats = solver.opti.stats()
        return {"success": bool(stats.get("success", False)), "return_status": str(stats.get("return_status", "UNKNOWN"))}
    except Exception as error:
        return {"success": False, "return_status": f"STATS_UNAVAILABLE:{error!r}"}


def raw_solve(solver: Any, left_target: np.ndarray, right_target: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    reset_solver(solver, seed)
    try:
        returned, _ = solver.solve_ik(
            left_target, right_target,
            current_lr_arm_motor_q=np.asarray(seed, dtype=np.float64),
            current_lr_arm_motor_dq=np.zeros_like(seed, dtype=np.float64),
            EE_efrc_L=np.zeros(6), EE_efrc_R=np.zeros(6), collision_check=True,
        )
        raw = np.asarray(solver.opti.value(solver.var_q), dtype=np.float64).reshape(-1)
        stats = solver_stats(solver)
        return raw, {"solver_return_shape": list(np.asarray(returned).shape), **stats}
    except Exception as error:
        returned = np.asarray(seed, dtype=np.float64)
        return returned, {"success": False, "return_status": f"EXCEPTION:{error!r}", "solver_return_shape": list(returned.shape)}


def model_joint_indices(model: Any, names: tuple[str, ...]) -> dict[str, int]:
    return {name: int(model.joints[model.getJointId(name)].idx_q) for name in names}


def load_stand_seed() -> tuple[np.ndarray, str]:
    if STAND_SEED_CSV.exists():
        with STAND_SEED_CSV.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            row = rows[-1]
            values = np.asarray([float(row[f"actual_{index}"]) for index in range(14)], dtype=np.float64)
            if values.shape == (14,) and np.isfinite(values).all():
                return values, str(STAND_SEED_CSV) + "#last_actual_14d"
    return np.zeros(14, dtype=np.float64), "official_default_upper_target_zero_fallback"


def build_bent_seed(model: Any) -> np.ndarray:
    indices = model_joint_indices(model, UPPER_DOF_ORDER)
    seed = np.zeros(14, dtype=np.float64)
    requested = {
        "left_shoulder_pitch_joint": -0.25, "left_shoulder_roll_joint": 0.18,
        "left_shoulder_yaw_joint": 0.0, "left_elbow_joint": 0.90,
        "right_shoulder_pitch_joint": -0.25, "right_shoulder_roll_joint": -0.18,
        "right_shoulder_yaw_joint": 0.0, "right_elbow_joint": 0.90,
    }
    for name, index in indices.items():
        low = float(model.lowerPositionLimit[index]); high = float(model.upperPositionLimit[index])
        seed[index] = float(np.clip(requested.get(name, 0.0), low + 1e-5, high - 1e-5))
    return seed


def map_nowrist_seed(nowrist: Any, q_nowrist: np.ndarray, full_model: Any) -> np.ndarray:
    q_full = np.zeros(14, dtype=np.float64)
    nowrist_indices = model_joint_indices(nowrist.reduced_robot.model, tuple(
        name for name in UPPER_DOF_ORDER if "wrist" not in name
    ))
    full_indices = model_joint_indices(full_model, UPPER_DOF_ORDER)
    for name, nowrist_index in nowrist_indices.items():
        q_full[full_indices[name]] = float(q_nowrist[nowrist_index])
    return q_full


def make_target(d: float, half_separation: float, contact_z: float, tilt_deg: float, patches: dict[str, dict[str, Any]]) -> dict[str, Any]:
    theta = math.radians(tilt_deg)
    desired_normal = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    desired_finger = np.asarray([0.0, math.sin(theta), -math.cos(theta)], dtype=np.float64)
    desired_rotation = contact_rotation(desired_normal, desired_finger)
    left_world = np.asarray([d, half_separation, contact_z], dtype=np.float64)
    right_world = np.asarray([d, -half_separation, contact_z], dtype=np.float64)
    left_local = left_world - np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M])
    right_local = right_world - np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M])
    from falcon_g1.cp2_full_wrist_target_generator import _target_for_ee
    left_target, _ = _target_for_ee("left", left_local, desired_rotation, patches["left"])
    right_target, _ = _target_for_ee("right", right_local, desired_rotation, patches["right"])
    return {
        "d_m": d, "contact_z_m": contact_z, "half_separation_m": half_separation,
        "finger_target_tilt_deg": tilt_deg, "desired_palm_normal_W": desired_normal,
        "desired_finger_direction_target_W": desired_finger,
        "desired_finger_direction_W": np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
        "desired_contact_rotation_W": desired_rotation,
        "left_contact_O_m": np.asarray([BOX_REAR_SURFACE_X_M, half_separation, contact_z]),
        "right_contact_O_m": np.asarray([BOX_REAR_SURFACE_X_M, -half_separation, contact_z]),
        "left_contact_world_m": left_world, "right_contact_world_m": right_world,
        "left_contact_local_to_root_m": left_local, "right_contact_local_to_root_m": right_local,
        "left_target_T_local": left_target, "right_target_T_local": right_target,
    }


def frame_data(solver: Any, q: np.ndarray, target: dict[str, Any], patches: dict[str, dict[str, Any]]) -> dict[str, Any]:
    model = solver.reduced_robot.model
    data = model.createData()
    import pinocchio as pin
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    frame_ids = {name: model.getFrameId(name) for name in (
        "L_ee", "R_ee", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
        "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
    )}
    root_offset = np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M], dtype=np.float64)
    result: dict[str, Any] = {}
    forearm_pass = True
    for side, prefix in (("left", "L"), ("right", "R")):
        ee = data.oMf[frame_ids[f"{prefix}_ee"]]
        patch_from_link = np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        patch_position = ee.translation + ee.rotation @ (
            np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64) - EE_OFFSETS[side]
        ) + root_offset
        patch_rotation = ee.rotation @ patch_from_link
        shoulder = data.oMf[frame_ids[f"{side}_shoulder_yaw_link"]].translation + root_offset
        elbow = data.oMf[frame_ids[f"{side}_elbow_link"]].translation + root_offset
        wrist = data.oMf[frame_ids[f"{side}_wrist_yaw_link"]].translation + root_offset
        forearm = patch_position - elbow
        dz = float(forearm[2])
        horizontal = max(float(np.linalg.norm(forearm[:2])), 1e-12)
        downward_angle = float(math.degrees(math.atan2(max(0.0, -dz), horizontal)))
        upper_arm = elbow - shoulder
        upper_arm_angle = float(math.degrees(math.acos(np.clip(abs(float(upper_arm[2])) / max(float(np.linalg.norm(upper_arm)), 1e-12), -1.0, 1.0))))
        position_error = float(np.linalg.norm(patch_position - target[f"{side}_contact_world_m"]))
        palm_error = angle_deg(patch_rotation[:, 0], target["desired_palm_normal_W"])
        finger_world_error = angle_deg(patch_rotation[:, 2], target["desired_finger_direction_W"])
        finger_target_error = angle_deg(patch_rotation[:, 2], target["desired_finger_direction_target_W"])
        forearm_ok = bool(elbow[2] > patch_position[2] and 5.0 <= downward_angle <= 35.0)
        forearm_pass = forearm_pass and forearm_ok
        result.update({
            f"{side}_shoulder_position_W": shoulder, f"{side}_elbow_position_W": elbow,
            f"{side}_wrist_position_W": wrist, f"{side}_contact_patch_position_W": patch_position,
            f"{side}_actual_contact_rotation_W": patch_rotation,
            f"{side}_forearm_vector": forearm, f"{side}_forearm_downward_delta_z_m": dz,
            f"{side}_forearm_downward_angle_deg": downward_angle,
            f"{side}_upper_arm_angle_from_vertical_deg": upper_arm_angle,
            f"{side}_position_residual_m": position_error,
            f"{side}_palm_normal_error_deg": palm_error,
            f"{side}_finger_direction_error_deg": finger_world_error,
            f"{side}_finger_target_error_deg": finger_target_error,
            f"{side}_elbow_above_hand": bool(elbow[2] > patch_position[2]),
        })
    result["forearm_posture_pass"] = forearm_pass
    return result


def normalized_limit_margin(model: Any, q: np.ndarray) -> tuple[float, float, bool]:
    indices = model_joint_indices(model, UPPER_DOF_ORDER)
    normalized = []; absolute = []; passed = True
    for name, index in indices.items():
        low = float(model.lowerPositionLimit[index]); high = float(model.upperPositionLimit[index])
        value = float(q[index])
        normalized.append(min(value - low, high - value) / max(high - low, 1e-12))
        absolute.append(min(value - low, high - value))
        passed = passed and low - 1e-8 <= value <= high + 1e-8
    return float(min(normalized)), float(min(absolute)), bool(passed)


def evaluate_solution(
    full_solver: Any, q: np.ndarray, target: dict[str, Any], patches: dict[str, dict[str, Any]],
    solver_metadata: dict[str, Any], seed_name: str, tier_name: str, tier_rank: int,
    candidate_id: str,
) -> dict[str, Any]:
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    finite = bool(q.shape == (14,) and np.isfinite(q).all())
    if finite:
        margin, margin_rad, limits = normalized_limit_margin(full_solver.reduced_robot.model, q)
        try:
            self_collision = bool(full_solver.check_self_collision(q))
        except Exception as error:
            self_collision = True
            solver_metadata = {**solver_metadata, "collision_check_error": repr(error)}
        fk = frame_data(full_solver, q, target, patches)
    else:
        margin, margin_rad, limits, self_collision = float("nan"), float("nan"), False, True
        fk = {}
    reasons = []
    if not solver_metadata.get("success", False): reasons.append("SOLVER_NOT_SUCCESSFUL")
    if not finite: reasons.append("NONFINITE_OR_WRONG_DIMENSION")
    if not limits: reasons.append("JOINT_LIMITS")
    if self_collision: reasons.append("SELF_COLLISION")
    if finite:
        for side in ("left", "right"):
            if fk[f"{side}_position_residual_m"] > 0.03: reasons.append(f"{side.upper()}_POSITION_RESIDUAL")
            if fk[f"{side}_palm_normal_error_deg"] > 10.0: reasons.append(f"{side.upper()}_PALM_NORMAL")
            if fk[f"{side}_finger_direction_error_deg"] > 20.0: reasons.append(f"{side.upper()}_FINGER_DIRECTION")
            if not fk[f"{side}_elbow_above_hand"]: reasons.append(f"{side.upper()}_ELBOW_NOT_ABOVE_HAND")
        if not fk["forearm_posture_pass"]: reasons.append("FOREARM_DOWNWARD_POSTURE")
    else:
        reasons.append("FK_NOT_AVAILABLE")
    passed = not reasons
    row = {
        "candidate_id": candidate_id, "tier": tier_name, "tier_rank": tier_rank,
        "solver_seed": seed_name, "d_m": target["d_m"], "contact_z_m": target["contact_z_m"],
        "half_separation_m": target["half_separation_m"], "finger_target_tilt_deg": target["finger_target_tilt_deg"],
        "box_geometry_m": list(BOX_DIMS_M), "box_rear_surface_xO_m": BOX_REAR_SURFACE_X_M,
        "palm_normal_target_W": target["desired_palm_normal_W"],
        "finger_direction_target_W": target["desired_finger_direction_W"],
        "finger_direction_solver_target_W": target["desired_finger_direction_target_W"],
        "left_contact_O_m": target["left_contact_O_m"], "right_contact_O_m": target["right_contact_O_m"],
        "left_contact_world_m": target["left_contact_world_m"], "right_contact_world_m": target["right_contact_world_m"],
        "q_upper_14d": q, "finite": finite, "joint_limits_pass": limits,
        "joint_limit_margin": margin, "joint_limit_margin_min_rad": margin_rad,
        "self_collision": self_collision, "solver_success": bool(solver_metadata.get("success", False)),
        "solver_return_status": solver_metadata.get("return_status"),
        "hard_gate_pass": passed, "hard_gate_reasons": reasons,
        **fk,
    }
    return row


def candidate_id(d: float, z: float, separation: float, tier: str, tilt: float) -> str:
    tilt_label = str(tilt).replace("-", "m").replace(".", "p")
    return f"d{d:.2f}_z{z:.2f}_s{separation:.2f}_{tier}_tilt{tilt_label}"


def run_search(output_dir: Path) -> dict[str, Any]:
    sys.path.insert(0, str(FALCON))
    sys.path.insert(0, str(REPO / "src"))
    import pinocchio as pin
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists
    from falcon_g1.cp2_full_wrist_target_generator import build_upper_ik_mode_audit, resolve_contact_patch_frames

    if sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    audit = build_upper_ik_mode_audit()
    if not audit.get("audit_pass"):
        raise RuntimeError("UPPER_IK_MODE_AUDIT_FAILED")
    patches = resolve_contact_patch_frames(URDF)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    if full_solver.reduced_robot.model.nq != 14:
        raise RuntimeError("FULL_IK_OUTPUT_DIM_NOT_14")
    if nowrist_solver.reduced_robot.model.nq != 8:
        raise RuntimeError("NOWRISTS_OUTPUT_DIM_NOT_8")
    stable_seed, stable_source = load_stand_seed()
    bent_seed = build_bent_seed(full_solver.reduced_robot.model)
    full_indices = model_joint_indices(full_solver.reduced_robot.model, UPPER_DOF_ORDER)
    seed_meta = {"stable_stand_actual_14d": {"source": stable_source, "values": stable_seed},
                 "symmetric_bent_within_limits_14d": {"source": "CP2A3_DETERMINISTIC_BENT_SEED", "values": bent_seed}}

    rows: list[dict[str, Any]] = []
    static_targets: list[dict[str, Any]] = []
    for d in GRID_D_M:
        for contact_z in GRID_CONTACT_Z_M:
            for separation in GRID_HALF_SEPARATION_M:
                for tier_name, tier_rank, tilts in TIER_CONFIG:
                    for tilt in tilts:
                        target = make_target(d, separation, contact_z, tilt, patches)
                        cid = candidate_id(d, contact_z, separation, tier_name, tilt)
                        nowrist_q, nowrist_meta = raw_solve(nowrist_solver, target["left_target_T_local"], target["right_target_T_local"], np.zeros(8, dtype=np.float64))
                        nowrist_seed = map_nowrist_seed(nowrist_solver, nowrist_q, full_solver.reduced_robot.model) if nowrist_q.shape == (8,) else np.zeros(14)
                        seed_entries = (
                            ("stable_stand_actual_14d", stable_seed),
                            ("nowrists_solution_plus_zero_wrists", nowrist_seed),
                            ("symmetric_bent_elbow_14d", bent_seed),
                        )
                        static_targets.append({"candidate_id": cid, "tier": tier_name, "tier_rank": tier_rank,
                                               "d_m": d, "contact_z_m": contact_z, "half_separation_m": separation,
                                               "finger_target_tilt_deg": tilt, "target": target,
                                               "nowrists_solver": nowrist_meta, "nowrists_q": nowrist_q,
                                               "nowrists_seed_14d": nowrist_seed})
                        for seed_name, seed in seed_entries:
                            q, metadata = raw_solve(full_solver, target["left_target_T_local"], target["right_target_T_local"], seed)
                            row = evaluate_solution(full_solver, q, target, patches, metadata, seed_name, tier_name, tier_rank, cid)
                            row["nowrists_reference_seed_14d"] = nowrist_seed
                            rows.append(row)
    passing = sorted((row for row in rows if row["hard_gate_pass"]), key=lambda row: (
        row["tier_rank"], max(row["left_position_residual_m"], row["right_position_residual_m"]),
        max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"]),
        max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"]),
        -row["joint_limit_margin"],
    ))
    selected = passing[0] if passing else None
    status = "STATIC_FEASIBLE_CONTACT_POSE_FOUND" if selected else "NO_FEASIBLE_FIXED_PALM_POSE_IN_CURRENT_SEARCH"
    summary = {
        "schema_version": 1, "stage": "CP2A3_STATIC_FEASIBLE_CONTACT_POSE_SEARCH",
        "status": status, "CP2A3_STATUS": status, "CP2B_STARTED": "NO",
        "TRAINING_REQUIRED": "NOT_ESTABLISHED" if selected is None else "NO",
        "DYNAMIC_STARTED": "NO", "SIMULATOR_STARTED": "NO", "PHYSICAL_BOX_USED": "NO",
        "official_falcon_head": OFFICIAL_COMMIT, "onnx": str(ONNX), "onnx_sha256": sha256(ONNX),
        "urdf": str(URDF), "urdf_sha256": sha256(URDF), "box_geometry_m": list(BOX_DIMS_M),
        "box_rear_surface_xO_m": BOX_REAR_SURFACE_X_M, "root_height_reference_m": ROOT_HEIGHT_REFERENCE_M,
        "grid_d_m": list(GRID_D_M), "grid_contact_z_m": list(GRID_CONTACT_Z_M),
        "grid_half_separation_m": list(GRID_HALF_SEPARATION_M), "tier_config": [list(item) for item in TIER_CONFIG],
        "palm_normal_target_W": [1.0, 0.0, 0.0], "finger_direction_hard_gate_W": [0.0, 0.0, -1.0],
        "full_ik_class": "G1_29_ArmIK", "full_ik_output_dim": 14,
        "full_ik_translational_cost_enabled": True, "full_ik_rotational_cost_enabled": True,
        "full_ik_smooth_cost_enabled": True, "full_ik_joint_limits_enabled": True,
        "full_ik_self_collision_check_enabled": True, "full_ik_fk_revalidation": True,
        "solver_seed_count_per_target": 3, "target_count": len(static_targets), "solution_count": len(rows),
        "passing_solution_count": len(passing), "seed_metadata": seed_meta, "upper_dof_order": list(UPPER_DOF_ORDER),
        "contact_geometry_runtime": patches, "upper_ik_mode_audit": audit,
        "selected_candidate_id": selected["candidate_id"] if selected else None,
        "selected_solver_seed": selected["solver_seed"] if selected else None,
        "selected_solution": selected,
        "failure_reason_counts": dict(Counter(reason for row in rows for reason in row["hard_gate_reasons"])),
        "solutions": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "static_contact_pose_search.json", summary)
    write_json(output_dir / "selected_static_contact_pose.json", {
        "status": status, "CP2B_STARTED": "NO", "selected": selected,
        "selection_rule": "TIER_A_THEN_TIER_B_THEN_TIER_C; residual; orientation; finger; joint margin",
    })
    fields = [
        "candidate_id", "tier", "tier_rank", "solver_seed", "d_m", "contact_z_m", "half_separation_m",
        "finger_target_tilt_deg", "solver_success", "solver_return_status", "finite", "joint_limits_pass",
        "joint_limit_margin", "joint_limit_margin_min_rad", "self_collision", "hard_gate_pass",
        "hard_gate_reasons", "left_position_residual_m", "right_position_residual_m",
        "left_palm_normal_error_deg", "right_palm_normal_error_deg", "left_finger_direction_error_deg",
        "right_finger_direction_error_deg", "left_elbow_position_W", "right_elbow_position_W",
        "left_contact_patch_position_W", "right_contact_patch_position_W", "left_forearm_downward_angle_deg",
        "right_forearm_downward_angle_deg", "left_forearm_downward_delta_z_m", "right_forearm_downward_delta_z_m",
        "left_elbow_above_hand", "right_elbow_above_hand", "forearm_posture_pass",
    ]
    with (output_dir / "static_contact_pose_search.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            serial = dict(row); serial["hard_gate_reasons"] = ";".join(row["hard_gate_reasons"])
            writer.writerow({field: clean(serial.get(field)) for field in fields})
    report = [
        "# CP2A3 Static Feasible Contact Pose Search",
        "",
        f"- Status: `{status}`",
        "- Isaac Sim: not started; physical box: not used; CP2B: not started.",
        f"- Full IK: `G1_29_ArmIK`, 14 upper joints, FK revalidation on every solution.",
        f"- Grid: d={list(GRID_D_M)}, contact_z={list(GRID_CONTACT_Z_M)}, half_separation={list(GRID_HALF_SEPARATION_M)}.",
        f"- Targets: {len(static_targets)}; solutions: {len(rows)}; static hard-gate passes: {len(passing)}.",
        "",
        "## Hard Gate",
        "",
        "Position <= 0.03 m per hand; palm-normal <= 10 deg; finger direction versus world -z <= 20 deg; finite; joint limits; no self-collision; elbow above hand; forearm downward angle 5-35 deg.",
        "",
        "## Selection",
        "",
        f"- Selected: `{selected['candidate_id']}` / `{selected['solver_seed']}`" if selected else "- Selected: none.",
        f"- Failure reasons: `{dict(Counter(reason for row in rows for reason in row['hard_gate_reasons']))}`",
        "",
        "The result is a static reachability result only. It does not authorize physical contact or CP2B.",
    ]
    (output_dir / "static_contact_pose_report.md").write_text("\n".join(report) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run_search(args.output_dir.resolve())
    print(f"CP2A3_STATUS={summary['CP2A3_STATUS']}")
    print(f"STATIC_TARGET_COUNT={summary['target_count']}")
    print(f"STATIC_SOLUTION_COUNT={summary['solution_count']}")
    print(f"STATIC_PASS_COUNT={summary['passing_solution_count']}")
    print(f"SELECTED_CANDIDATE={summary['selected_candidate_id']}")
    print("CP2B_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
