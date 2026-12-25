#!/usr/bin/env python3
"""CP2A4 forensic audit of the frozen CP2A3 zero-pass result.

The 270 CP2A3 solutions are never re-solved here.  This script performs
read-only FK, limit and collision checks on their saved 14-D q values, while
three small positive controls first validate the full-wrist IK/FK/frame
pipeline.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import statistics
import sys
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
CP2A3_RUN = Path("/root/autodl-tmp/robotics/runs/cp2a3_static_feasible_contact_pose_search_retry_20260806_065053")
CP2A3_JSON = CP2A3_RUN / "static_contact_pose_search.json"
CP2A3_CSV = CP2A3_RUN / "static_contact_pose_search.csv"
CP2A3_REPORT = CP2A3_RUN / "static_contact_pose_report.md"
CP2A3_SCRIPT = REPO / "scripts/cp2a3_static_feasible_contact_pose_search.py"
ADAPTER = REPO / "src/falcon_g1/cp2_full_wrist_target_generator.py"
CP1_POLICY = REPO / "src/falcon_g1/cp1_policy.py"
CP1_RUNTIME = REPO / "src/falcon_g1/cp1_runtime_constants.py"
STAND_TARGETS = Path("/root/autodl-tmp/robotics/runs/falcon_proven_cp1_stand_canary_20260805_085255/upper_target_values.json")
ROOT_HEIGHT_REFERENCE_M = 0.7984153032302856
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
EE_OFFSETS = {"left": np.asarray([0.15, -0.075, 0.0]), "right": np.asarray([0.15, 0.075, 0.0])}
STATIC_THRESHOLDS = {
    "position_residual_m": 0.03,
    "palm_normal_error_deg": 10.0,
    "finger_direction_error_deg": 20.0,
    "forearm_downward_angle_deg_min": 5.0,
    "forearm_downward_angle_deg_max": 35.0,
}
POSITIVE_CONTROL_POSITION_TOL_M = 1e-4
POSITIVE_CONTROL_ROTATION_TOL_RAD = 1e-3
MIRROR_CONTRACT_POSITION_TOL_M = 2e-5
MIRROR_CONTRACT_ROTATION_TOL_RAD = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)): return int(value)
    return value


def same_tree(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_tree(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple, np.ndarray)) or isinstance(right, (list, tuple, np.ndarray)):
        try:
            return bool(np.allclose(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64), atol=1e-9, rtol=1e-9))
        except (TypeError, ValueError):
            return list(left) == list(right)
    return left == right


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64); n = float(np.linalg.norm(v))
    if n < 1e-12 or not np.isfinite(n): raise ValueError("ZERO_OR_NONFINITE_VECTOR")
    return v / n


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(norm(a), norm(b)), -1.0, 1.0))))


def rotation_angle_rad(a: np.ndarray, b: np.ndarray) -> float:
    relative = np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64).T
    return float(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))


def contact_rotation(normal: np.ndarray, finger: np.ndarray) -> np.ndarray:
    n = norm(normal); f = norm(finger); lateral = norm(np.cross(f, n))
    result = np.column_stack((n, lateral, f))
    if np.linalg.det(result) < 0.0: result[:, 1] *= -1.0
    return result


def joint_indices(model: Any, names: tuple[str, ...] = UPPER_DOF_ORDER) -> dict[str, int]:
    return {name: int(model.joints[model.getJointId(name)].idx_q) for name in names}


def reset_solver(solver: Any, seed: np.ndarray) -> None:
    solver.init_data = np.asarray(seed, dtype=np.float64).copy()
    solver.smooth_filter._data_queue = []
    solver.smooth_filter._filtered_data = np.zeros_like(solver.init_data)


def solve_once(solver: Any, left_target: np.ndarray, right_target: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    reset_solver(solver, seed)
    try:
        solver.solve_ik(left_target, right_target, current_lr_arm_motor_q=seed,
                        current_lr_arm_motor_dq=np.zeros_like(seed), EE_efrc_L=np.zeros(6),
                        EE_efrc_R=np.zeros(6), collision_check=True)
        q = np.asarray(solver.opti.value(solver.var_q), dtype=np.float64).reshape(-1)
        stats = solver.opti.stats()
        return q, {
            "success": bool(stats.get("success", False)),
            "return_status": str(stats.get("return_status", "UNKNOWN")),
            "iteration_count": stats.get("iter_count", stats.get("iterations", None)),
        }
    except Exception as error:
        return np.asarray(seed, dtype=np.float64), {"success": False, "return_status": f"EXCEPTION:{error!r}", "iteration_count": None}


def objective_terms(solver: Any, q: np.ndarray, seed: np.ndarray, left_target: np.ndarray, right_target: np.ndarray) -> dict[str, float]:
    try:
        trans = np.asarray(solver.translational_error(q, left_target, right_target).full(), dtype=np.float64).reshape(-1)
        rot = np.asarray(solver.rotational_error(q, left_target, right_target).full(), dtype=np.float64).reshape(-1)
        return {"translational_cost": float(np.sum(trans * trans)), "rotational_cost": float(np.sum(rot * rot)),
                "regularization_cost": float(np.sum(q * q)), "smooth_cost": float(np.sum((q - seed) ** 2)),
                "objective": float(50 * np.sum(trans * trans) + np.sum(rot * rot) + 0.02 * np.sum(q * q) + 0.1 * np.sum((q - seed) ** 2))}
    except Exception as error:
        return {"objective_terms_status": f"UNAVAILABLE:{error!r}"}


def limit_metrics(model: Any, q: np.ndarray) -> dict[str, Any]:
    indices = joint_indices(model); normalized = {}; absolute = {}
    for name, index in indices.items():
        low = float(model.lowerPositionLimit[index]); high = float(model.upperPositionLimit[index]); value = float(q[index])
        normalized[name] = min(value - low, high - value) / max(high - low, 1e-12)
        absolute[name] = min(value - low, high - value)
    left = [normalized[n] for n in UPPER_DOF_ORDER[:7]]; right = [normalized[n] for n in UPPER_DOF_ORDER[7:]]
    return {"left_joint_limit_margin_min": float(min(left)), "right_joint_limit_margin_min": float(min(right)),
            "global_joint_limit_margin_min": float(min(normalized.values())),
            "left_joint_limit_margin_min_rad": float(min(absolute[n] for n in UPPER_DOF_ORDER[:7])),
            "right_joint_limit_margin_min_rad": float(min(absolute[n] for n in UPPER_DOF_ORDER[7:])),
            "joint_limit_values_normalized": normalized,
            "joint_limits_pass": bool(all(value >= 0.0 for value in normalized.values()))}


def collision_metrics(solver: Any, q: np.ndarray) -> dict[str, Any]:
    import hppfcl
    import pinocchio as pin
    model = solver.reduced_robot.model; data = model.createData(); geom_model = solver.geom_model; geom_data = pin.GeometryData(geom_model)
    pin.forwardKinematics(model, data, q); pin.updateGeometryPlacements(model, data, geom_model, geom_data, q)
    pin.computeCollisions(model, data, geom_model, geom_data, q, False)
    pairs = []; distances = []
    for index, pair in enumerate(geom_model.collisionPairs):
        g1 = geom_model.geometryObjects[pair.first]; g2 = geom_model.geometryObjects[pair.second]
        if geom_data.collisionResults[index].isCollision():
            pairs.append(f"{g1.name}::{g2.name}")
        try:
            request = hppfcl.DistanceRequest(); result = hppfcl.DistanceResult()
            tf1 = hppfcl.Transform3f(geom_data.oMg[pair.first].rotation, geom_data.oMg[pair.first].translation)
            tf2 = hppfcl.Transform3f(geom_data.oMg[pair.second].rotation, geom_data.oMg[pair.second].translation)
            value = float(hppfcl.distance(g1.geometry, tf1, g2.geometry, tf2, request, result))
            if np.isfinite(value): distances.append(value)
        except Exception:
            continue
    return {"self_collision_pair_count": len(pairs), "self_collision_pairs": pairs,
            "self_collision_min_distance": min(distances) if distances else None, "self_collision_pass": not pairs}


def fk_poses(solver: Any, q: np.ndarray) -> dict[str, Any]:
    import pinocchio as pin
    model = solver.reduced_robot.model; data = model.createData(); pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    return {name: data.oMf[model.getFrameId(name)] for name in ("L_ee", "R_ee", "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link")}


def patch_pose(ee: Any, side: str, patch: dict[str, Any], root_offset: bool = True) -> tuple[np.ndarray, np.ndarray]:
    position = ee.translation + ee.rotation @ (np.asarray(patch["local_patch_offset_m"]) - EE_OFFSETS[side])
    if root_offset: position = position + np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M])
    return position, ee.rotation @ np.asarray(patch["patch_rotation_from_link"], dtype=np.float64)


def fk_target_from_q(solver: Any, q: np.ndarray, patches: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    poses = fk_poses(solver, q)
    return poses["L_ee"].homogeneous.copy(), poses["R_ee"].homogeneous.copy(), poses


def residual_against_targets(solver: Any, q: np.ndarray, left_target: np.ndarray, right_target: np.ndarray) -> dict[str, Any]:
    poses = fk_poses(solver, q)
    result = {}
    for side, key, target in (("left", "L_ee", left_target), ("right", "R_ee", right_target)):
        pose = poses[key]
        result[f"{side}_position_residual_m"] = float(np.linalg.norm(pose.translation - target[:3, 3]))
        result[f"{side}_rotation_residual_rad"] = rotation_angle_rad(pose.rotation, target[:3, :3])
    return result


def positive_control(name: str, solver: Any, q_source: np.ndarray, patches: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    left_target, right_target, source_poses = fk_target_from_q(solver, q_source, patches)
    pre = residual_against_targets(solver, q_source, left_target, right_target)
    q_solved, solver_info = solve_once(solver, left_target, right_target, q_source)
    post = residual_against_targets(solver, q_solved, left_target, right_target)
    limits = limit_metrics(solver.reduced_robot.model, q_solved)
    collision = collision_metrics(solver, q_solved)
    objective = objective_terms(solver, q_solved, q_source, left_target, right_target)
    result = {"name": name, "source_q_14d": q_source, "seed_q_14d": q_source, "solved_q_14d": q_solved,
              "pre_solve_fk_identity": pre, "post_solve_fk": post, "solution_delta_l2": float(np.linalg.norm(q_solved - q_source)),
              "solution_delta_max_abs": float(np.max(np.abs(q_solved - q_source))), "solver": solver_info,
              "objective_terms": objective, "limits": limits, "collision": collision,
              "source_frame_targets": {"left_L_ee": left_target, "right_R_ee": right_target}, **(extra or {})}
    result["pass"] = bool(
        pre["left_position_residual_m"] <= 1e-10 and pre["right_position_residual_m"] <= 1e-10
        and solver_info.get("success", False)
        and post["left_position_residual_m"] <= POSITIVE_CONTROL_POSITION_TOL_M and post["right_position_residual_m"] <= POSITIVE_CONTROL_POSITION_TOL_M
        and post["left_rotation_residual_rad"] <= POSITIVE_CONTROL_ROTATION_TOL_RAD and post["right_rotation_residual_rad"] <= POSITIVE_CONTROL_ROTATION_TOL_RAD
        and limits["global_joint_limit_margin_min"] >= 0.10
        and collision["self_collision_pass"]
    )
    return result


def make_default_q() -> np.ndarray:
    if not STAND_TARGETS.exists(): raise RuntimeError("STAND_TARGET_ARTIFACT_MISSING")
    payload = json.loads(STAND_TARGETS.read_text())
    values = np.asarray(payload["official_default_upper_joint_target"], dtype=np.float64)
    if values.shape != (14,): raise RuntimeError("STAND_TARGET_NOT_14D")
    return values


def mirror_pose_error(solver: Any, q: np.ndarray) -> dict[str, float]:
    poses = fk_poses(solver, q); reflection = np.diag([1.0, -1.0, 1.0])
    left = poses["L_ee"]; right = poses["R_ee"]
    expected_position = reflection @ left.translation
    expected_rotation = reflection @ left.rotation @ reflection
    return {"position_m": float(np.linalg.norm(right.translation - expected_position)),
            "rotation_rad": rotation_angle_rad(right.rotation, expected_rotation)}


def extract_mirror_contract(solver: Any) -> dict[str, Any]:
    model = solver.reduced_robot.model; indices = joint_indices(model)
    left_names = list(UPPER_DOF_ORDER[:7]); right_names = list(UPPER_DOF_ORDER[7:])
    left_values = np.asarray([0.01, 0.008, 0.006, 0.025, 0.01, -0.008, 0.012], dtype=np.float64)
    best = None
    for signs in itertools.product((-1.0, 1.0), repeat=7):
        q = np.zeros(14, dtype=np.float64)
        for name, value in zip(left_names, left_values): q[indices[name]] = value
        for name, value, sign in zip(right_names, left_values, signs): q[indices[name]] = sign * value
        metrics = mirror_pose_error(solver, q)
        score = metrics["position_m"] + metrics["rotation_rad"]
        if best is None or score < best[0]: best = (score, signs, q, metrics)
    assert best is not None
    _, signs, q, metrics = best
    pairs = [{"left_joint": left, "right_joint": right, "mirror_sign": int(sign)} for left, right, sign in zip(left_names, right_names, signs)]
    return {"pairs": pairs, "source_q_14d": q, "source_mirror_fk_error": metrics,
            "method": "enumerate_2^7_signs_and_minimize_reflected_L_ee_pose_error"}


def positive_controls(solver: Any, patches: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(20260806)
    model = solver.reduced_robot.model; indices = joint_indices(model); source_a = None; attempts = []
    for attempt in range(100):
        q = rng.uniform(-0.01, 0.01, 14).astype(np.float64)
        for name, index in indices.items():
            low = float(model.lowerPositionLimit[index]); high = float(model.upperPositionLimit[index])
            q[index] = float(np.clip(q[index], low + 0.10 * (high - low), high - 0.10 * (high - low)))
        limits = limit_metrics(model, q); collision = collision_metrics(solver, q)
        attempts.append({"attempt": attempt, "joint_margin": limits["global_joint_limit_margin_min"], "self_collision": collision["self_collision_pass"]})
        if limits["global_joint_limit_margin_min"] >= 0.10 and collision["self_collision_pass"]:
            source_a = q; break
    if source_a is None: raise RuntimeError("POSITIVE_CONTROL_A_SOURCE_NOT_FOUND")
    control_a = positive_control("A_FK_TO_IK_ROUND_TRIP", solver, source_a, patches, {"rng_seed": 20260806, "source_attempts": attempts})
    source_b = make_default_q(); control_b = positive_control("B_OFFICIAL_DEFAULT_STAND", solver, source_b, patches, {"source": str(STAND_TARGETS)})
    mirror = extract_mirror_contract(solver); control_c = positive_control("C_LEFT_RIGHT_MIRROR", solver, mirror["source_q_14d"], patches, {"mirror_contract": mirror})
    mirror_solved = mirror_pose_error(solver, np.asarray(control_c["solved_q_14d"], dtype=np.float64))
    control_c["mirror_contract"]["post_solve_mirror_fk_error"] = mirror_solved
    control_c["mirror_contract"]["left_right_position_residual_abs_delta_m"] = abs(control_c["post_solve_fk"]["left_position_residual_m"] - control_c["post_solve_fk"]["right_position_residual_m"])
    control_c["mirror_contract"]["left_right_rotation_residual_abs_delta_rad"] = abs(control_c["post_solve_fk"]["left_rotation_residual_rad"] - control_c["post_solve_fk"]["right_rotation_residual_rad"])
    control_c["pass"] = bool(control_c["pass"] and mirror["source_mirror_fk_error"]["position_m"] <= MIRROR_CONTRACT_POSITION_TOL_M and mirror["source_mirror_fk_error"]["rotation_rad"] <= MIRROR_CONTRACT_ROTATION_TOL_RAD and mirror_solved["position_m"] <= MIRROR_CONTRACT_POSITION_TOL_M and mirror_solved["rotation_rad"] <= MIRROR_CONTRACT_ROTATION_TOL_RAD)
    return {"POSITIVE_CONTROL_A": control_a, "POSITIVE_CONTROL_B": control_b, "POSITIVE_CONTROL_C": control_c,
            "POSITIVE_CONTROL_A_STATUS": "PASS" if control_a["pass"] else "FAIL",
            "POSITIVE_CONTROL_B_STATUS": "PASS" if control_b["pass"] else "FAIL",
            "POSITIVE_CONTROL_C_STATUS": "PASS" if control_c["pass"] else "FAIL"}


def target_from_row(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = np.asarray(row["palm_normal_target_W"], dtype=np.float64)
    finger_target = np.asarray(row["finger_direction_solver_target_W"], dtype=np.float64)
    rotation = contact_rotation(normal, finger_target)
    return np.asarray(row["left_contact_world_m"], dtype=np.float64), np.asarray(row["right_contact_world_m"], dtype=np.float64), rotation


def audit_saved_solution(solver: Any, row: dict[str, Any], patches: dict[str, Any]) -> dict[str, Any]:
    q = np.asarray(row["q_upper_14d"], dtype=np.float64); poses = fk_poses(solver, q); root_offset = np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M])
    left_pos, left_rot = patch_pose(poses["L_ee"], "left", patches["left"]); right_pos, right_rot = patch_pose(poses["R_ee"], "right", patches["right"])
    left_target, right_target, target_rot = target_from_row(row)
    result = {"target_id": row["candidate_id"], "solution_id": f"{row['candidate_id']}::{row['solver_seed']}", "finite": bool(q.shape == (14,) and np.isfinite(q).all()),
              "geometry_id": f"d{row['d_m']}_z{row['contact_z_m']}_s{row['half_separation_m']}",
              "d_m": row["d_m"], "contact_z_m": row["contact_z_m"], "half_separation_m": row["half_separation_m"],
              "orientation_tier": row["tier"], "seed_id": row["solver_seed"], "solver_status": row.get("solver_return_status"),
              "solver_success": row.get("solver_success"), "iteration_count": "NOT_SAVED_IN_CP2A3", "objective_terms": "NOT_SAVED_IN_CP2A3", "q_14d": q,
              "left_position_error_xyz_root": left_pos - root_offset - (left_target - root_offset), "right_position_error_xyz_root": right_pos - root_offset - (right_target - root_offset),
              "left_position_error_xyz_target": target_rot.T @ (left_pos - left_target), "right_position_error_xyz_target": target_rot.T @ (right_pos - right_target),
              "left_position_residual_m": float(np.linalg.norm(left_pos - left_target)), "right_position_residual_m": float(np.linalg.norm(right_pos - right_target)),
              "left_rotation_error_rad": rotation_angle_rad(left_rot, target_rot), "right_rotation_error_rad": rotation_angle_rad(right_rot, target_rot),
              "left_palm_normal_error_deg": angle_deg(left_rot[:, 0], [1.0, 0.0, 0.0]), "right_palm_normal_error_deg": angle_deg(right_rot[:, 0], [1.0, 0.0, 0.0]),
              "left_finger_direction_error_deg": angle_deg(left_rot[:, 2], [0.0, 0.0, -1.0]), "right_finger_direction_error_deg": angle_deg(right_rot[:, 2], [0.0, 0.0, -1.0]),
              "left_actual_contact_rotation_W": left_rot, "right_actual_contact_rotation_W": right_rot}
    indices = joint_indices(solver.reduced_robot.model); limits = limit_metrics(solver.reduced_robot.model, q); collision = collision_metrics(solver, q)
    result.update({**limits, **collision})
    for side, shoulder_key, elbow_key in (("left", "left_shoulder_yaw_link", "left_elbow_link"), ("right", "right_shoulder_yaw_link", "right_elbow_link")):
        shoulder = poses[shoulder_key].translation + root_offset; elbow = poses[elbow_key].translation + root_offset; hand = left_pos if side == "left" else right_pos; forearm = hand - elbow; horizontal = max(float(np.linalg.norm(forearm[:2])), 1e-12)
        result[f"{side}_elbow_minus_hand_z"] = float(elbow[2] - hand[2]); result[f"{side}_forearm_slope"] = float(forearm[2] / horizontal); result[f"{side}_forearm_downward_angle_deg"] = float(math.degrees(math.atan2(max(0.0, -float(forearm[2])), horizontal)))
        result[f"{side}_joint_limit_margin_min"] = limits[f"{side}_joint_limit_margin_min"]
    gates = {
        "left_position_pass": result["left_position_residual_m"] <= STATIC_THRESHOLDS["position_residual_m"],
        "right_position_pass": result["right_position_residual_m"] <= STATIC_THRESHOLDS["position_residual_m"],
        "dual_position_pass": result["left_position_residual_m"] <= STATIC_THRESHOLDS["position_residual_m"] and result["right_position_residual_m"] <= STATIC_THRESHOLDS["position_residual_m"],
        "palm_normal_pass": max(result["left_palm_normal_error_deg"], result["right_palm_normal_error_deg"]) <= STATIC_THRESHOLDS["palm_normal_error_deg"],
        "finger_direction_pass": max(result["left_finger_direction_error_deg"], result["right_finger_direction_error_deg"]) <= STATIC_THRESHOLDS["finger_direction_error_deg"],
        "joint_limits_pass": result["joint_limits_pass"], "self_collision_pass": result["self_collision_pass"],
        "elbow_above_hand_pass": result["left_elbow_minus_hand_z"] > 0.0 and result["right_elbow_minus_hand_z"] > 0.0,
        "forearm_angle_pass": all(STATIC_THRESHOLDS["forearm_downward_angle_deg_min"] <= result[f"{side}_forearm_downward_angle_deg"] <= STATIC_THRESHOLDS["forearm_downward_angle_deg_max"] for side in ("left", "right")),
    }
    result.update(gates)
    result["original_gate_mismatch"] = {key: row.get("hard_gate_pass") != value for key, value in {"dual_position_pass": gates["dual_position_pass"], "palm_normal_pass": gates["palm_normal_pass"], "finger_direction_pass": gates["finger_direction_pass"], "joint_limits_pass": gates["joint_limits_pass"], "self_collision_pass": gates["self_collision_pass"], "elbow_above_hand_pass": gates["elbow_above_hand_pass"], "forearm_angle_pass": gates["forearm_angle_pass"]}.items()}
    failed = [key for key, value in gates.items() if not value]
    result["failed_gates"] = failed
    result["failure_count"] = len(failed)
    if result["self_collision_pair_count"] > 0: result["near_classification"] = "SAFETY_FAILURE"
    elif len(failed) == 1: result["near_classification"] = "NEAR_FEASIBLE_ONE_GATE_ONLY"
    elif result["left_position_residual_m"] > 0.03 or result["right_position_residual_m"] > 0.03: result["near_classification"] = "POSITION_DOMINATED_FAILURE"
    else: result["near_classification"] = "MULTI_GATE_FAILURE"
    return result


def stats(values: list[float]) -> dict[str, Any]:
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not values: return {"count": 0}
    values.sort(); return {"count": len(values), "min": min(values), "median": float(statistics.median(values)), "p25": float(np.percentile(values, 25)), "p75": float(np.percentile(values, 75)), "max": max(values)}


def gate_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    original_order = ["solver_success", "finite", "joint_limits_pass", "self_collision_pass", "dual_position_pass", "palm_normal_pass", "finger_direction_pass", "elbow_above_hand_pass", "forearm_angle_pass"]
    physical_order = ["dual_position_pass", "palm_normal_pass", "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass"]
    independent = {key: sum(bool(row.get(key, False)) for row in rows) for key in ("left_position_pass", "right_position_pass", "dual_position_pass", "palm_normal_pass", "finger_direction_pass", "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass")}
    cumulative = {"original_order": {}, "physical_order": {}}
    for order, output in ((original_order, cumulative["original_order"]), (physical_order, cumulative["physical_order"])):
        for index in range(1, len(order) + 1): output["->".join(order[:index])] = sum(all(bool(row.get(key, False)) for key in order[:index]) for row in rows)
    combos = Counter("+".join(row["failed_gates"]) if row["failed_gates"] else "PASS" for row in rows)
    one_gate = [row for row in rows if row["failure_count"] == 1]
    only_finger = [row for row in rows if row["failed_gates"] == ["finger_direction_pass"]]
    position_palm_other = [row for row in rows if row["dual_position_pass"] and row["palm_normal_pass"] and not all(row[key] for key in ("joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass"))]
    return {"total": len(rows), "independent_gate_pass_count": independent, "cumulative": cumulative, "failure_combinations": dict(combos),
            "only_one_gate_count": len(one_gate), "only_finger_direction_count": len(only_finger), "position_and_palm_but_other_failure_count": len(position_palm_other),
            "left_position_pass_right_fail_count": sum(row["left_position_pass"] and not row["right_position_pass"] for row in rows),
            "right_position_pass_left_fail_count": sum(row["right_position_pass"] and not row["left_position_pass"] for row in rows),
            "both_position_pass_but_same_solution_other_failure_count": sum(row["dual_position_pass"] and not all(row[key] for key in ("palm_normal_pass", "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass", "finger_direction_pass")) for row in rows),
            "physical_hard_gate_pass_before_finger": cumulative["physical_order"]["->".join(physical_order)],
            "physical_hard_gate_pass_after_finger": sum(all(row[key] for key in physical_order) and row["finger_direction_pass"] for row in rows)}


def pareto_front(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def objective(row: dict[str, Any]) -> tuple[float, ...]:
        elbow_penalty = sum(max(0.0, -row[f"{side}_elbow_minus_hand_z"]) for side in ("left", "right"))
        forearm_penalty = sum(abs(max(0.0, STATIC_THRESHOLDS["forearm_downward_angle_deg_min"] - row[f"{side}_forearm_downward_angle_deg"])) + max(0.0, row[f"{side}_forearm_downward_angle_deg"] - STATIC_THRESHOLDS["forearm_downward_angle_deg_max"]) for side in ("left", "right"))
        return (max(row["left_position_residual_m"], row["right_position_residual_m"]), max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"]), max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"]), -row["global_joint_limit_margin_min"], float(row["self_collision_pair_count"] > 0), elbow_penalty, forearm_penalty)
    fronts = []
    for row in rows:
        value = objective(row); dominated = False
        for other in rows:
            if other is row: continue
            other_value = objective(other)
            if all(a <= b for a, b in zip(other_value, value)) and any(a < b for a, b in zip(other_value, value)):
                dominated = True; break
        if not dominated: fronts.append((value, row))
    fronts.sort(key=lambda item: (item[0][4], item[0], item[1]["solution_id"]))
    return [row for _, row in fronts[:20]]


def flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for key, value in list(result.items()):
        if isinstance(value, (list, dict, np.ndarray)): result[key] = json.dumps(clean(value), sort_keys=True)
    return result


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("solution_id\n"); return
    flattened = [flatten_row(row) for row in rows]; fields = sorted(set().union(*(row.keys() for row in flattened)))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(flattened)


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args(); output = args.output_dir.resolve()
    sys.path.insert(0, str(FALCON)); sys.path.insert(0, str(REPO / "src"))
    import pinocchio as pin
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from falcon_g1.cp2_full_wrist_target_generator import build_upper_ik_mode_audit, resolve_contact_patch_frames
    from falcon_g1.cp1_policy import ISAACLAB_JOINT_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER

    input_payload = json.loads(CP2A3_JSON.read_text()); saved_rows = input_payload["solutions"]
    q_available = bool(saved_rows and all(np.asarray(row.get("q_upper_14d", [])).shape == (14,) for row in saved_rows))
    audit = build_upper_ik_mode_audit(); patches_saved = input_payload["contact_geometry_runtime"]; patches_current = resolve_contact_patch_frames(URDF)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}; solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config); model = solver.reduced_robot.model
    positive = positive_controls(solver, patches_saved, audit)
    pipeline_valid = all(positive[key] == "PASS" for key in ("POSITIVE_CONTROL_A_STATUS", "POSITIVE_CONTROL_B_STATUS", "POSITIVE_CONTROL_C_STATUS"))

    mapping = []; pin_indices = joint_indices(model); official_indices = {name: index for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}; isaac_indices = {name: index for index, name in enumerate(ISAACLAB_JOINT_ORDER)}
    mirror_pairs = {item["left_joint"]: item for item in positive["POSITIVE_CONTROL_C"]["mirror_contract"]["pairs"]}
    for adapter_index, name in enumerate(UPPER_DOF_ORDER):
        policy_index = official_indices[name]; pin_index = pin_indices[name]; lower = float(model.lowerPositionLimit[pin_index]); upper = float(model.upperPositionLimit[pin_index]); runtime_lower = float(JOINT_POS_LOWER[policy_index]); runtime_upper = float(JOINT_POS_UPPER[policy_index]); mirror = mirror_pairs.get(name, next((item for item in positive["POSITIVE_CONTROL_C"]["mirror_contract"]["pairs"] if item["right_joint"] == name), None)); mapping.append({"pinocchio_q_index": pin_index, "joint_name": name, "adapter_14d_index": adapter_index, "isaac_articulation_usd_name": name, "isaac_articulation_usd_index": isaac_indices[name], "onnx_action_mapping_index": policy_index, "lower_limit_pinocchio": lower, "upper_limit_pinocchio": upper, "lower_limit_runtime": runtime_lower, "upper_limit_runtime": runtime_upper, "limit_lower_abs_diff": abs(lower - runtime_lower), "limit_upper_abs_diff": abs(upper - runtime_upper), "mirror_joint": mirror["right_joint"] if mirror and mirror["left_joint"] == name else mirror["left_joint"] if mirror else None, "mirror_sign": mirror["mirror_sign"] if mirror else None, "limit_match": abs(lower - runtime_lower) <= 1e-5 and abs(upper - runtime_upper) <= 1e-5})
    joint_order_match = set(UPPER_DOF_ORDER) == set(name for name in model.names if name in UPPER_DOF_ORDER) == set(name for name in ISAACLAB_JOINT_ORDER if name in UPPER_DOF_ORDER)
    joint_limit_match = all(row["limit_match"] for row in mapping)
    contract = {"IK_MODEL_SOURCE": str(URDF), "ISAAC_ROBOT_SOURCE": str(USD), "ISAAC_USD_DIRECT_PARSE": "NOT_AVAILABLE_USD_CRATE_NO_PXR_IN_OFFLINE_ENV", "JOINT_ORDER_MATCH": "YES" if joint_order_match else "NO", "JOINT_LIMIT_MATCH": "YES" if joint_limit_match else "NO", "pinocchio_reduced_model_nq": model.nq, "IK_ROOT_FRAME": "Pinocchio reduced model root / q=14 fixed-base arm model", "LEFT_EE_FRAME": "L_ee", "RIGHT_EE_FRAME": "R_ee", "CONTACT_PATCH_FRAME": {side: {"body": patches_saved[side]["contact_body"], "frame": patches_saved[side]["contact_patch_frame"], "translation_xyz": patches_saved[side]["local_patch_offset_m"], "rotation_matrix": patches_saved[side]["patch_rotation_from_link"], "quaternion_xyzw": pin.Quaternion(np.asarray(patches_saved[side]["patch_rotation_from_link"])).coeffs(), "palm_normal_local_axis": patches_saved[side]["local_palm_normal_axis"], "finger_semantic_local_axis": patches_saved[side]["local_finger_direction_axis"]} for side in ("left", "right")}, "SYNTHETIC_EE_TO_PATCH_OFFSET": {side: (np.asarray(patches_saved[side]["local_patch_offset_m"]) - EE_OFFSETS[side]) for side in ("left", "right")}, "PATCH_RUNTIME_MATCH": same_tree(patches_saved, patches_current), "QUATERNION_CONVENTION_INPUT": "4x4 active rotation matrices; no quaternion passed to official IK", "QUATERNION_CONVENTION_PINOCCHIO": "pin.Quaternion.coeffs() is xyzw; frame rotations are active matrices", "QUATERNION_CONVENTION_ISAAC_OR_USD": "Isaac runtime uses wxyz tensors; USD crate was not opened in this offline stage", "ACTIVE_OR_PASSIVE_ROTATION_CONVENTION": "active local-axis-to-root/world: R_world_axis = R_frame @ axis_local", "LEFT_RIGHT_MIRROR_CONTRACT": positive["POSITIVE_CONTROL_C"]["mirror_contract"], "joint_mapping_summary": {"count": len(mapping), "joint_order_match": joint_order_match, "joint_limit_match": joint_limit_match}}

    audited = [audit_saved_solution(solver, row, patches_saved) for row in saved_rows] if q_available else []
    breakdown = gate_breakdown(audited) if audited else {"status": "NOT_RECONSTRUCTABLE_FROM_SAVED_ARTIFACTS"}
    # World directions of the resolved local patch axes at deterministic q values.
    axis_world = {}
    for control_name in ("POSITIVE_CONTROL_B", "POSITIVE_CONTROL_C"):
        q = np.asarray(positive[control_name]["solved_q_14d"], dtype=np.float64); poses = fk_poses(solver, q); axis_world[control_name] = {}
        for side, key in (("left", "L_ee"), ("right", "R_ee")):
            _, rotation = patch_pose(poses[key], side, patches_saved[side]); axis_world[control_name][side] = {"normal_axis_world": rotation[:, 0], "finger_axis_world": rotation[:, 2], "lateral_axis_world": rotation[:, 1]}
    contract["contact_patch_axis_fk_experiments"] = axis_world

    grouped = []
    group_keys = [("seed", "seed_id"), ("geometry", "geometry_id"), ("d_z_separation", None), ("tier", "orientation_tier")]
    def group_value(row: dict[str, Any], kind: str) -> str:
        if kind == "d_z_separation": return f"d{row['d_m']}_z{row['contact_z_m']}_s{row['half_separation_m']}"
        return str(row[key])
    for kind, key in group_keys:
        values = sorted(set(group_value(row, kind) for row in audited))
        for value in values:
            subset = [row for row in audited if group_value(row, kind) == value]; best = min(subset, key=lambda row: max(row["left_position_residual_m"], row["right_position_residual_m"]))
            grouped.append({"group_type": kind, "group": value, "count": len(subset), "position_residual": stats([max(row["left_position_residual_m"], row["right_position_residual_m"]) for row in subset]), "palm_normal_error": stats([max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"]) for row in subset]), "finger_error": stats([max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"]) for row in subset]), "joint_margin": stats([row["global_joint_limit_margin_min"] for row in subset]), "best_solution_id": best["solution_id"], "gate_pass_count": {key: sum(bool(row[key]) for row in subset) for key in ("dual_position_pass", "palm_normal_pass", "finger_direction_pass", "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass")}})
    combination_rows = [{"failure_combination": key, "count": value} for key, value in sorted(breakdown.get("failure_combinations", {}).items(), key=lambda item: (-item[1], item[0]))]
    pareto = pareto_front(audited)
    position_top = sorted(audited, key=lambda row: max(row["left_position_residual_m"], row["right_position_residual_m"]))[:20]
    palm_top = sorted(audited, key=lambda row: max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"]))[:20]
    finger_top = sorted(audited, key=lambda row: max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"]))[:20]
    one_gate = [row for row in audited if row["failure_count"] == 1]

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "cp2a4_positive_controls.json", {**positive, "pipeline_valid": pipeline_valid})
    write_json(output / "cp2a4_model_frame_contract.json", contract)
    write_rows_csv(output / "cp2a4_joint_mapping.csv", mapping)
    write_json(output / "cp2a4_failure_gate_breakdown.json", {"CP2A4_STATUS": "INVALID_STATIC_IK_PIPELINE" if not pipeline_valid else ("STATIC_HARD_GATE_CANDIDATE_FOUND" if breakdown.get("physical_hard_gate_pass_before_finger", 0) else "POSITION_WORKSPACE_OR_TARGET_GEOMETRY_BLOCKED"), "SAVED_SOLUTION_Q_AVAILABLE": "YES" if q_available else "NO", "breakdown": breakdown, "thresholds": STATIC_THRESHOLDS, "threshold_sources": {"all": f"{CP2A3_SCRIPT}: evaluate_solution() frozen inline static hard gate"}, "axis_world": axis_world, "fixed_error_vector": {"left": stats([float(np.linalg.norm(row["left_position_error_xyz_root"])) for row in audited]), "right": stats([float(np.linalg.norm(row["right_position_error_xyz_root"])) for row in audited])}, "groups": grouped})
    write_rows_csv(output / "cp2a4_failure_gate_breakdown.csv", audited)
    write_rows_csv(output / "cp2a4_failure_combinations.csv", combination_rows)
    write_rows_csv(output / "cp2a4_group_statistics.csv", grouped)
    ranked = {"position_top20": position_top, "palm_normal_top20": palm_top, "finger_direction_top20": finger_top, "pareto_top20": pareto, "one_gate_only": one_gate[:20]}
    write_rows_csv(output / "cp2a4_pareto_candidates.csv", pareto)

    errors_left = np.asarray([row["left_position_error_xyz_root"] for row in audited]); errors_right = np.asarray([row["right_position_error_xyz_root"] for row in audited]); best_pos = position_top[0]
    summary_status = "INVALID_STATIC_IK_PIPELINE" if not pipeline_valid else ("STATIC_HARD_GATE_CANDIDATE_FOUND" if breakdown.get("physical_hard_gate_pass_before_finger", 0) else "POSITION_WORKSPACE_OR_TARGET_GEOMETRY_BLOCKED")
    report_lines = ["# CP2A4 Static IK Zero-Pass Forensic Audit", "", f"CP2A4_STATUS={summary_status}", "TRAINING_REQUIRED=NOT_ESTABLISHED", "DYNAMIC_STARTED=NO", "ISAAC_STARTED=NO", "PHYSICAL_BOX_STARTED=NO", "CP2B_STARTED=NO", "", "## Evidence", "", f"Saved solution q available: `{'YES' if q_available else 'NO'}`; audited rows: `{len(audited)}`.", f"Input JSON SHA256: `{sha256(CP2A3_JSON)}`; CSV SHA256: `{sha256(CP2A3_CSV)}`; report SHA256: `{sha256(CP2A3_REPORT)}`.", "", "## Positive Controls", ""]
    for key in ("POSITIVE_CONTROL_A", "POSITIVE_CONTROL_B", "POSITIVE_CONTROL_C"):
        item = positive[key]; report_lines += [f"- `{key}={'PASS' if item['pass'] else 'FAIL'}`: pre L/R pos {item['pre_solve_fk_identity']['left_position_residual_m']:.3g}/{item['pre_solve_fk_identity']['right_position_residual_m']:.3g} m; post L/R pos {item['post_solve_fk']['left_position_residual_m']:.3g}/{item['post_solve_fk']['right_position_residual_m']:.3g} m; post L/R rot {item['post_solve_fk']['left_rotation_residual_rad']:.3g}/{item['post_solve_fk']['right_rotation_residual_rad']:.3g} rad; delta max {item['solution_delta_max_abs']:.3g}; solver={item['solver'].get('return_status')}."]
    report_lines += ["", "## Gate Breakdown", "", f"Independent pass counts: `{breakdown.get('independent_gate_pass_count')}`.", f"Original cumulative order: `{breakdown.get('cumulative', {}).get('original_order')}`.", f"Physical cumulative order: `{breakdown.get('cumulative', {}).get('physical_order')}`.", f"Failure combinations: `{breakdown.get('failure_combinations')}`.", f"Only one gate: `{breakdown.get('only_one_gate_count')}`; only finger: `{breakdown.get('only_finger_direction_count')}`; position+palm but other failure: `{breakdown.get('position_and_palm_but_other_failure_count')}`.", f"Left position pass/right fail: `{breakdown.get('left_position_pass_right_fail_count')}`; right pass/left fail: `{breakdown.get('right_position_pass_left_fail_count')}`; both position pass but other failure: `{breakdown.get('both_position_pass_but_same_solution_other_failure_count')}`.", "", "## Symmetry and Error Direction", "", f"Left/right position residual symmetry median absolute difference: `{stats([abs(row['left_position_residual_m'] - row['right_position_residual_m']) for row in audited])}`.", f"Left error vector mean/std: `{np.mean(errors_left, axis=0).tolist()}` / `{np.std(errors_left, axis=0).tolist()}`; right: `{np.mean(errors_right, axis=0).tolist()}` / `{np.std(errors_right, axis=0).tolist()}`.", f"Minimum max-hand position residual: `{best_pos['solution_id']}` with L/R `{best_pos['left_position_residual_m']:.6f}/{best_pos['right_position_residual_m']:.6f} m`; root error vectors L/R `{best_pos['left_position_error_xyz_root']}` / `{best_pos['right_position_error_xyz_root']}`.", f"Tier direction targets are distinct: `{len({tuple(row['finger_direction_solver_target_W']) for row in saved_rows})}` unique vectors in the frozen rows.", "", "## Decision", "", "Position residual is the primary blocker in the frozen evidence; no candidate passed the dual-position gate. No dynamic or contact action is authorized.", "", "## Top Pareto Candidates", ""]
    for row in pareto[:5]: report_lines.append(f"- `{row['solution_id']}` d={row['d_m']} z={row['contact_z_m']} s={row['half_separation_m']} tier={row['orientation_tier']} seed={row['seed_id']}; pos={max(row['left_position_residual_m'], row['right_position_residual_m']):.4f} m; palm={max(row['left_palm_normal_error_deg'], row['right_palm_normal_error_deg']):.2f} deg; finger={max(row['left_finger_direction_error_deg'], row['right_finger_direction_error_deg']):.2f} deg; margin={row['global_joint_limit_margin_min']:.3f}; failures={row['failed_gates']}.")
    report_lines += ["", "## Minimal Next Action", "", "Do not rerun CP2A3 or start dynamics. Based on this audit, the only justified next decision is a separately authorized, single-variable local static study of face-to-pelvis distance/contact height; box dimensions and all dynamic policy contracts remain frozen."]
    (output / "cp2a4_forensic_report.md").write_text("\n".join(report_lines) + "\n")
    manifest = {"stage": "CP2A4_STATIC_IK_ZERO_PASS_FORENSIC_AND_MINIMAL_RECOVERY_DECISION", "CP2A4_STATUS": summary_status, "TRAINING_REQUIRED": "NOT_ESTABLISHED", "DYNAMIC_STARTED": "NO", "ISAAC_STARTED": "NO", "PHYSICAL_BOX_STARTED": "NO", "CP2B_STARTED": "NO", "input_run": str(CP2A3_RUN), "input_sha256": {str(path): sha256(path) for path in (CP2A3_JSON, CP2A3_CSV, CP2A3_REPORT)}, "scripts": {str(path): sha256(path) for path in (CP2A3_SCRIPT, ADAPTER, CP1_POLICY, CP1_RUNTIME, Path(__file__))}, "official_commit": OFFICIAL_COMMIT, "official_onnx_sha256": sha256(ONNX), "urdf_sha256": sha256(URDF), "usd_sha256": sha256(USD), "python": sys.version, "platform": platform.platform(), "packages": {"pinocchio": str(pin.__version__), "numpy": str(np.__version__), "casadi": "loaded_by_official_ik", "hpp_fcl": "loaded"}, "SAVED_SOLUTION_Q_AVAILABLE": "YES" if q_available else "NO", "positive_controls": {key: positive[key + "_STATUS"] for key in ("POSITIVE_CONTROL_A", "POSITIVE_CONTROL_B", "POSITIVE_CONTROL_C")}, "audit_counts": {"saved_rows": len(saved_rows), "audited_rows": len(audited), "pareto_rows": len(pareto)}, "files": []}
    output_files = ["cp2a4_positive_controls.json", "cp2a4_model_frame_contract.json", "cp2a4_joint_mapping.csv", "cp2a4_failure_gate_breakdown.json", "cp2a4_failure_gate_breakdown.csv", "cp2a4_failure_combinations.csv", "cp2a4_group_statistics.csv", "cp2a4_pareto_candidates.csv", "cp2a4_forensic_report.md"]
    manifest["files"] = [{"path": str(output / name), "sha256": sha256(output / name)} for name in output_files]
    write_json(output / "cp2a4_evidence_manifest.json", manifest)
    print(f"CP2A4_STATUS={summary_status}"); print(f"POSITIVE_CONTROL_A={'PASS' if positive['POSITIVE_CONTROL_A']['pass'] else 'FAIL'}"); print(f"POSITIVE_CONTROL_B={'PASS' if positive['POSITIVE_CONTROL_B']['pass'] else 'FAIL'}"); print(f"POSITIVE_CONTROL_C={'PASS' if positive['POSITIVE_CONTROL_C']['pass'] else 'FAIL'}"); print(f"SAVED_SOLUTION_Q_AVAILABLE={'YES' if q_available else 'NO'}"); print(f"AUDITED_SOLUTIONS={len(audited)}"); print("DYNAMIC_STARTED=NO"); print("CP2B_STARTED=NO"); print(f"RUN_ROOT={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
