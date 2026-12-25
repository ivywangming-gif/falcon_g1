#!/usr/bin/env python3
"""Offline CP2B P1 real-box rear-face full-wrist search.

The target patch positions are generated from the requested box rear face and
pelvis-to-face distance.  No CP2A12 patch position is used.  The search uses
the pinned full-wrist 14-DoF model, Pinocchio FK, the resolved hand patch
frames, and the persisted USD PhysX collision layer through HPP-FCL.
"""

from __future__ import annotations

import argparse
import csv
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
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
USD_PHYSICS = REPO / ".cache/cp1_13r/g1_usd/configuration/g1_29dof_fakehand_physics.usd"
USD_BASE = REPO / ".cache/cp1_13r/g1_usd/configuration/g1_29dof_fakehand_base.usd"
USD_GEOMETRY_SOURCE = Path("/root/autodl-tmp/robotics/runs/cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
ROOT_Z = 0.7984153032302856
BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
HEIGHTS = (0.50, 0.58, 0.66, 0.72)
SEPARATIONS = (0.15, 0.20, 0.25)
DISTANCES = (0.28, 0.34, 0.40)
POSITION_GATE_M = 0.02
PALM_NORMAL_GATE_DEG = 5.0
DESIRED_NORMAL = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_FINGER = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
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
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def flatten(row: dict[str, Any]) -> dict[str, Any]:
    return {key: json.dumps(clean(value), sort_keys=True)
            if isinstance(value, (dict, list, tuple, np.ndarray)) else clean(value)
            for key, value in row.items()}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    flat = [flatten(row) for row in rows]
    fields = sorted(set().union(*(row.keys() for row in flat))) if flat else ["candidate_id"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)


def normalize(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    length = float(np.linalg.norm(value))
    if length < 1e-12 or not np.isfinite(length):
        raise ValueError("NONFINITE_OR_ZERO_VECTOR")
    return value / length


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def contact_rotation(normal: np.ndarray, finger: np.ndarray) -> np.ndarray:
    normal = normalize(normal)
    finger = normalize(finger)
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


def raw_official_solve(solver: Any, left_target: np.ndarray, right_target: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    reset_solver(solver, seed)
    try:
        returned, _ = solver.solve_ik(
            left_target, right_target,
            current_lr_arm_motor_q=np.asarray(seed, dtype=np.float64),
            current_lr_arm_motor_dq=np.zeros_like(seed, dtype=np.float64),
            EE_efrc_L=np.zeros(6), EE_efrc_R=np.zeros(6), collision_check=True,
        )
        q = np.asarray(solver.opti.value(solver.var_q), dtype=np.float64).reshape(-1)
        stats = solver.opti.stats()
        return q, {
            "success": bool(stats.get("success", False)),
            "return_status": str(stats.get("return_status", "UNKNOWN")),
            "solver_return_shape": list(np.asarray(returned).shape),
            "solver_mode": "G1_29_ArmIK_NoWrists_SEED_GENERATION",
        }
    except Exception as error:
        return np.asarray(seed, dtype=np.float64), {
            "success": False, "return_status": f"EXCEPTION:{error!r}",
            "solver_return_shape": list(np.asarray(seed).shape),
            "solver_mode": "G1_29_ArmIK_NoWrists_SEED_GENERATION",
        }


def margin_metrics(model: Any, q: np.ndarray) -> dict[str, Any]:
    lower = np.asarray(model.lowerPositionLimit, dtype=np.float64)
    upper = np.asarray(model.upperPositionLimit, dtype=np.float64)
    margins = np.minimum(q - lower, upper - q)
    spans = np.maximum(upper - lower, 1e-12)
    normalized = margins / spans
    return {
        "joint_limits_pass": bool(np.isfinite(q).all() and np.isfinite(normalized).all() and np.all(margins >= -1e-9)),
        "joint_limit_margin": float(np.min(normalized)) if np.isfinite(normalized).all() else -math.inf,
        "joint_limit_margin_min_rad": float(np.min(margins)) if np.isfinite(margins).all() else -math.inf,
        "joint_limit_margin_by_joint": {name: float(normalized[index]) for index, name in enumerate(UPPER_DOF_ORDER)},
    }


class FaceContactIK:
    """Full 14-DoF position plus palm-normal solver; finger is rank-only."""

    def __init__(self, full_solver: Any, patches: dict[str, Any], symmetry_signs: np.ndarray):
        import casadi
        from pinocchio import casadi as cpin

        self.model = full_solver.reduced_robot.model
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()
        cq = casadi.SX.sym("cp2b_p1_q_fk", self.model.nq, 1)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, cq)
        left = self.cdata.oMf[self.cmodel.getFrameId("L_ee")]
        right = self.cdata.oMf[self.cmodel.getFrameId("R_ee")]
        left_offset = casadi.DM(np.asarray(patches["left"]["local_patch_offset_m"], dtype=np.float64) - EE_OFFSETS["left"])
        right_offset = casadi.DM(np.asarray(patches["right"]["local_patch_offset_m"], dtype=np.float64) - EE_OFFSETS["right"])
        left_axis = casadi.DM(np.asarray(patches["left"]["patch_rotation_from_link"], dtype=np.float64)[:, 0])
        right_axis = casadi.DM(np.asarray(patches["right"]["patch_rotation_from_link"], dtype=np.float64)[:, 0])
        left_patch = left.translation + left.rotation @ left_offset
        right_patch = right.translation + right.rotation @ right_offset
        left_normal = left.rotation @ left_axis
        right_normal = right.rotation @ right_axis
        self.fk = casadi.Function("cp2b_p1_patch_fk", [cq], [left_patch, right_patch, left_normal, right_normal])
        self.opti = casadi.Opti()
        self.q = self.opti.variable(self.model.nq)
        self.q_seed = self.opti.parameter(self.model.nq)
        self.left_target = self.opti.parameter(3, 1)
        self.right_target = self.opti.parameter(3, 1)
        left_patch, right_patch, left_normal, right_normal = self.fk(self.q)
        q_left = self.q[:7]
        q_right = self.q[7:]
        seed_left = self.q_seed[:7]
        seed_right = self.q_seed[7:]
        symmetry = casadi.diag(casadi.DM(np.asarray(symmetry_signs, dtype=np.float64)))
        symmetry_error = (q_left - seed_left) - symmetry @ (q_right - seed_right)
        normal_target = casadi.DM(DESIRED_NORMAL)
        position_error = casadi.vertcat(left_patch - self.left_target, right_patch - self.right_target)
        normal_error = casadi.vertcat(casadi.cross(left_normal, normal_target), casadi.cross(right_normal, normal_target))
        self.opti.subject_to(self.opti.bounded(self.model.lowerPositionLimit, self.q, self.model.upperPositionLimit))
        self.opti.minimize(
            120.0 * casadi.sumsqr(position_error)
            + 25.0 * casadi.sumsqr(normal_error)
            + 0.015 * casadi.sumsqr(self.q - self.q_seed)
            + 0.35 * casadi.sumsqr(symmetry_error)
        )
        self.opti.solver("ipopt", {"ipopt": {"print_level": 0, "max_iter": 180, "tol": 1e-8}, "print_time": False, "calc_lam_p": False})

    def solve(self, left_target: np.ndarray, right_target: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        self.opti.set_initial(self.q, seed)
        self.opti.set_value(self.q_seed, seed)
        self.opti.set_value(self.left_target, left_target)
        self.opti.set_value(self.right_target, right_target)
        try:
            self.opti.solve()
            stats = self.opti.stats()
            return np.asarray(self.opti.value(self.q), dtype=np.float64).reshape(-1), {
                "success": bool(stats.get("success", False)),
                "return_status": str(stats.get("return_status", "UNKNOWN")),
                "solver_mode": "G1_29_ArmIK_FULL_WRISTS_POSITION_PALM_NORMAL_FINGER_RANK_ONLY",
            }
        except Exception as error:
            return np.asarray(seed, dtype=np.float64), {
                "success": False, "return_status": f"EXCEPTION:{error!r}",
                "solver_mode": "G1_29_ArmIK_FULL_WRISTS_POSITION_PALM_NORMAL_FINGER_RANK_ONLY",
            }


def patch_fk(full_solver: Any, q: np.ndarray, patches: dict[str, Any]) -> dict[str, Any]:
    import pinocchio as pin

    model = full_solver.reduced_robot.model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result: dict[str, Any] = {}
    for side, frame_name in (("left", "L_ee"), ("right", "R_ee")):
        ee = data.oMf[model.getFrameId(frame_name)]
        offset = np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64) - EE_OFFSETS[side]
        patch_from_link = np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        patch_position_b = ee.translation + ee.rotation @ offset
        patch_rotation_b = ee.rotation @ patch_from_link
        patch_position_w = patch_position_b + np.asarray([0.0, 0.0, ROOT_Z])
        patch_rotation_w = patch_rotation_b
        result[side] = {
            "contact_patch_position_W": patch_position_w,
            "contact_patch_position_B": patch_position_b,
            "actual_contact_rotation_W": patch_rotation_w,
            "palm_normal_W": patch_rotation_w[:, 0],
            "finger_direction_W": patch_rotation_w[:, 2],
        }
    return result


class USDBoxGate:
    """Check every persisted USD collision shape; only exact hand shapes are allowed."""

    def __init__(self, geometry_dir: Path, full_solver: Any):
        import hppfcl
        from cp2a6_final_distance_bracket import USDBoxCollisionChecker

        base = USDBoxCollisionChecker(geometry_dir, full_solver)
        self.hppfcl = hppfcl
        self.base = base
        self.model = full_solver.reduced_robot.model
        self.allowed_shape_ids = {item["shape_id"] for item, _ in base.shapes if item["link_name"] in {"left_rubber_hand", "right_rubber_hand"}}

    def check(self, q: np.ndarray, rear_x: float, target: dict[str, Any]) -> dict[str, Any]:
        import pinocchio as pin

        data = self.model.createData()
        pin.forwardKinematics(self.model, data, q)
        pin.updateFramePlacements(self.model, data)
        box = self.hppfcl.Box(*BOX_DIMS.tolist())
        box_tf = self.hppfcl.Transform3f(np.eye(3), np.asarray([rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0]))
        collision_request = self.hppfcl.CollisionRequest()
        distance_request = self.hppfcl.DistanceRequest()
        records = []
        for item, shape in self.base.shapes:
            link_name = str(item["link_name"])
            pose = data.oMf[self.model.getFrameId(link_name)]
            local_rotation = np.asarray(item["local_rotation"], dtype=np.float64)
            local_translation = np.asarray(item["local_translation"], dtype=np.float64)
            shape_tf = self.hppfcl.Transform3f(
                np.asarray(pose.rotation) @ local_rotation,
                np.asarray([0.0, 0.0, ROOT_Z]) + np.asarray(pose.translation) + np.asarray(pose.rotation) @ local_translation,
            )
            cres = self.hppfcl.CollisionResult()
            self.hppfcl.collide(shape, shape_tf, box, box_tf, collision_request, cres)
            dres = self.hppfcl.DistanceResult()
            try:
                distance = float(self.hppfcl.distance(shape, shape_tf, box, box_tf, distance_request, dres))
            except Exception:
                distance = None
            overlap = bool(cres.isCollision())
            records.append({
                "shape_id": item["shape_id"], "link_name": link_name, "source_prim": item["source_prim"],
                "robot_box_overlap": int(overlap), "distance_m": distance,
                "allowed_contact_patch_shape": item["shape_id"] in self.allowed_shape_ids,
            })
        overlap = [row for row in records if row["robot_box_overlap"]]
        illegal = [row for row in overlap if not row["allowed_contact_patch_shape"]]
        nonoverlap_distances = [row["distance_m"] for row in records if not row["robot_box_overlap"] and row["distance_m"] is not None and np.isfinite(row["distance_m"])]
        all_distances = [row["distance_m"] for row in records if row["distance_m"] is not None and np.isfinite(row["distance_m"])]
        hand_overlap = [row for row in overlap if row["allowed_contact_patch_shape"]]
        return {
            "box_pose_world": {"rear_surface_x_m": rear_x, "front_surface_x_m": rear_x + float(BOX_DIMS[0]), "bounds_y_m": [-0.35, 0.35], "bounds_z_m": [0.0, 0.80]},
            "shape_count_checked": len(records),
            "allowed_contact_patch_shape_ids": sorted(self.allowed_shape_ids),
            "fakehand_whole_link_exempted": False,
            "robot_box_collision": bool(overlap),
            "allowed_hand_patch_overlap": bool(hand_overlap),
            "illegal_non_hand_robot_box_collision": bool(illegal),
            "robot_box_collision_pass": not bool(illegal),
            "minimum_robot_box_distance_m": min(all_distances) if all_distances else None,
            "minimum_non_hand_robot_box_distance_m": min(nonoverlap_distances) if nonoverlap_distances else None,
            "collision_pairs": overlap,
            "illegal_collision_pairs": illegal,
            "records": records,
            "target_patch_points_on_rear_face": True,
        }


def make_target(d: float, s: float, z: float, patches: dict[str, Any]) -> dict[str, Any]:
    left_world = np.asarray([d, s, z], dtype=np.float64)
    right_world = np.asarray([d, -s, z], dtype=np.float64)
    left_local = left_world - np.asarray([0.0, 0.0, ROOT_Z])
    right_local = right_world - np.asarray([0.0, 0.0, ROOT_Z])
    desired_rotation = contact_rotation(DESIRED_NORMAL, DESIRED_FINGER)
    from falcon_g1.cp2_full_wrist_target_generator import _target_for_ee
    left_target, _ = _target_for_ee("left", left_local, desired_rotation, patches["left"])
    right_target, _ = _target_for_ee("right", right_local, desired_rotation, patches["right"])
    return {
        "candidate_id": f"d{d:.2f}_z{z:.2f}_s{s:.2f}".replace(".", "p"),
        "d_m": d, "contact_z_m": z, "half_separation_m": s,
        "box_rear_surface_x_m": d, "box_front_surface_x_m": d + float(BOX_DIMS[0]),
        "left_contact_world_m": left_world, "right_contact_world_m": right_world,
        "left_contact_local_to_pelvis_m": left_local, "right_contact_local_to_pelvis_m": right_local,
        "desired_palm_normal_W": DESIRED_NORMAL, "desired_finger_direction_W": DESIRED_FINGER,
        "desired_contact_rotation_W": desired_rotation,
        "left_target_T_local": left_target, "right_target_T_local": right_target,
    }


def evaluate(full_solver: Any, q: np.ndarray, meta: dict[str, Any], seed_name: str, target: dict[str, Any], patches: dict[str, Any], gate: USDBoxGate) -> dict[str, Any]:
    finite = bool(q.shape == (14,) and np.isfinite(q).all())
    model = full_solver.reduced_robot.model
    limits = margin_metrics(model, q) if finite else {"joint_limits_pass": False, "joint_limit_margin": -math.inf, "joint_limit_margin_min_rad": -math.inf, "joint_limit_margin_by_joint": {}}
    if finite:
        try:
            self_collision = bool(full_solver.check_self_collision(q))
            self_collision_error = None
        except Exception as error:
            self_collision, self_collision_error = True, repr(error)
    else:
        self_collision, self_collision_error = True, None
    fk = patch_fk(full_solver, q, patches) if finite else {}
    failures = []
    metrics = {}
    for side in ("left", "right"):
        if finite:
            item = fk[side]
            xyz = item["contact_patch_position_W"] - target[f"{side}_contact_world_m"]
            position = float(np.linalg.norm(xyz))
            normal_error = angle_deg(item["palm_normal_W"], DESIRED_NORMAL)
            finger_error = angle_deg(item["finger_direction_W"], DESIRED_FINGER)
            metrics[side] = {
                **item, "position_error_xyz_W": xyz, "position_residual_m": position,
                "palm_normal_error_deg": normal_error, "finger_direction_error_deg": finger_error,
            }
            if position > POSITION_GATE_M: failures.append(f"{side.upper()}_POSITION_RESIDUAL")
            if normal_error > PALM_NORMAL_GATE_DEG: failures.append(f"{side.upper()}_PALM_NORMAL")
        else:
            metrics[side] = {"position_residual_m": math.inf, "palm_normal_error_deg": math.inf, "finger_direction_error_deg": math.inf}
            failures.extend([f"{side.upper()}_POSITION_RESIDUAL", f"{side.upper()}_PALM_NORMAL"])
    if not meta.get("success", False): failures.append("SOLVER_NOT_SUCCESSFUL")
    if not finite: failures.append("NONFINITE_OR_WRONG_DIMENSION")
    if not limits["joint_limits_pass"]: failures.append("JOINT_LIMITS")
    if self_collision: failures.append("SELF_COLLISION")
    box = gate.check(q, float(target["d_m"]), target) if finite else {"robot_box_collision_pass": False, "illegal_non_hand_robot_box_collision": True, "records": [], "minimum_robot_box_distance_m": None, "minimum_non_hand_robot_box_distance_m": None}
    if box.get("illegal_non_hand_robot_box_collision", True): failures.append("ILLEGAL_NON_HAND_ROBOT_BOX_COLLISION")
    max_position = max(metrics["left"]["position_residual_m"], metrics["right"]["position_residual_m"])
    max_normal = max(metrics["left"]["palm_normal_error_deg"], metrics["right"]["palm_normal_error_deg"])
    max_finger = max(metrics["left"]["finger_direction_error_deg"], metrics["right"]["finger_direction_error_deg"])
    return {
        "candidate_id": target["candidate_id"], "seed_name": seed_name, "d_m": target["d_m"], "contact_z_m": target["contact_z_m"], "half_separation_m": target["half_separation_m"],
        "solver": meta, "q_14d": q, "finite": finite, "joint_limits_pass": limits["joint_limits_pass"],
        "joint_limit_margin": limits["joint_limit_margin"], "joint_limit_margin_min_rad": limits["joint_limit_margin_min_rad"], "joint_limit_margin_by_joint": limits["joint_limit_margin_by_joint"],
        "self_collision": self_collision, "self_collision_error": self_collision_error, "finger_direction_role": "RANK_ONLY",
        "left": metrics["left"], "right": metrics["right"], "robot_box": box,
        "max_position_residual_m": max_position, "max_palm_normal_error_deg": max_normal, "max_finger_direction_error_deg": max_finger,
        "failed_gates": sorted(set(failures)), "static_hard_gate_pass": not failures,
    }


def row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    non_hand_distance = row.get("robot_box", {}).get("minimum_non_hand_robot_box_distance_m", row.get("robot_box_minimum_non_hand_distance_m"))
    return (
        -int(row["static_hard_gate_pass"]), row["max_position_residual_m"], row["max_palm_normal_error_deg"],
        row["max_finger_direction_error_deg"], -float(row["joint_limit_margin"]),
        -(float(non_hand_distance) if non_hand_distance is not None else -math.inf),
        str(row.get("seed_name", row.get("best_seed_name", ""))),
    )


def candidate_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return row_key(row) + (float(row["d_m"]), float(row["contact_z_m"]), float(row["half_separation_m"]))


def run(output_dir: Path) -> int:
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists
    from cp2a6_final_distance_bracket import USDBoxCollisionChecker

    if sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    patches = resolve_contact_patch_frames(URDF)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    if full_solver.reduced_robot.model.nq != 14:
        raise RuntimeError("FULL_WRIST_OUTPUT_DIM_NOT_14")
    stable_seed, stable_source = cp3.load_stand_seed()
    bent_seed = cp3.build_bent_seed(full_solver.reduced_robot.model)
    symmetry_signs = np.asarray([-1.0 if abs(left) > 1e-6 and abs(right) > 1e-6 and left * right < 0 else 1.0 for left, right in zip(stable_seed[:7], stable_seed[7:])], dtype=np.float64)
    geometry_metadata = json.loads((USD_GEOMETRY_SOURCE / "usd_collision_geometry.json").read_text())
    gate = USDBoxGate(USD_GEOMETRY_SOURCE, full_solver)
    face_solver = FaceContactIK(full_solver, patches, symmetry_signs)
    all_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    seed_source = {
        "stable_stand_actual_14d": str(stable_source),
        "symmetric_bent_elbow_14d": "CP2A3_DETERMINISTIC_BENT_SEED",
    }
    for z in HEIGHTS:
        for s in SEPARATIONS:
            for d in DISTANCES:
                target = make_target(float(d), float(s), float(z), patches)
                nowrist_q, nowrist_meta = raw_official_solve(nowrist_solver, target["left_target_T_local"], target["right_target_T_local"], np.zeros(8, dtype=np.float64))
                nowrist_seed = cp3.map_nowrist_seed(nowrist_solver, nowrist_q, full_solver.reduced_robot.model) if nowrist_q.shape == (8,) else np.zeros(14, dtype=np.float64)
                seeds = [
                    ("stable_stand_actual_14d", stable_seed),
                    ("nowrists_solution_plus_zero_wrists", nowrist_seed),
                    ("symmetric_bent_elbow_14d", bent_seed),
                ]
                seed_rows = []
                for seed_name, seed in seeds:
                    q, meta = face_solver.solve(target["left_contact_local_to_pelvis_m"], target["right_contact_local_to_pelvis_m"], np.asarray(seed, dtype=np.float64))
                    row = evaluate(full_solver, q, meta, seed_name, target, patches, gate)
                    row["seed_source"] = seed_source.get(seed_name, "CP2B_TARGET_SPECIFIC_NOWRISTS_SOLUTION_PLUS_ZERO_WRISTS")
                    row["nowrist_seed_solver"] = nowrist_meta
                    seed_rows.append(row)
                    all_rows.append(row)
                best = sorted(seed_rows, key=row_key)[0]
                candidate_rows.append({
                    "candidate_id": target["candidate_id"], "d_m": d, "contact_z_m": z, "half_separation_m": s,
                    "box_rear_surface_x_m": d, "left_contact_world_m": target["left_contact_world_m"], "right_contact_world_m": target["right_contact_world_m"],
                    "best_seed_name": best["seed_name"], "q_14d": best["q_14d"], "static_hard_gate_pass": best["static_hard_gate_pass"],
                    "max_position_residual_m": best["max_position_residual_m"], "max_palm_normal_error_deg": best["max_palm_normal_error_deg"],
                    "max_finger_direction_error_deg": best["max_finger_direction_error_deg"], "joint_limit_margin": best["joint_limit_margin"],
                    "joint_limit_margin_min_rad": best["joint_limit_margin_min_rad"], "self_collision": best["self_collision"],
                    "robot_box_minimum_distance_m": best["robot_box"]["minimum_robot_box_distance_m"], "robot_box_minimum_non_hand_distance_m": best["robot_box"].get("minimum_non_hand_robot_box_distance_m"),
                    "robot_box_collision_pairs": best["robot_box"]["collision_pairs"], "illegal_non_hand_collision_pairs": best["robot_box"]["illegal_collision_pairs"],
                    "failed_gates": best["failed_gates"], "seed_solution_count": len(seed_rows), "seed_solutions": seed_rows,
                })
    candidate_rows.sort(key=candidate_key)
    for rank, row in enumerate(candidate_rows, 1):
        row["rank"] = rank
    passes = [row for row in candidate_rows if row["static_hard_gate_pass"]]
    pass_rows = sorted(passes, key=candidate_key)
    top10 = candidate_rows[:10]
    variable_trends = {}
    for field, label in (("d_m", "d"), ("contact_z_m", "z"), ("half_separation_m", "s")):
        groups = []
        for value in sorted({float(row[field]) for row in candidate_rows}):
            subset = [row for row in candidate_rows if abs(float(row[field]) - value) < 1e-9]
            groups.append({"value_m": value, "best_max_position_residual_m": min(row["max_position_residual_m"] for row in subset), "pass_count": sum(bool(row["static_hard_gate_pass"]) for row in subset)})
        variable_trends[label] = groups
    status = "STATIC_PASS_AVAILABLE" if passes else "NO_STATIC_PASS"
    payload = {
        "stage": "CP2B_P1_REAL_BOX_FACE_CONTACT_SEARCH", "status": status,
        "physical_box_used": False, "dynamic_started": False, "isaac_started": False, "training_started": False,
        "box_geometry_m": BOX_DIMS, "box_bounds_definition": "rear x=d in pelvis-aligned world; front=d+1.20; y=[-0.35,+0.35]; z=[0,0.80]",
        "distance_definition": "d is pelvis-to-rear-face distance along pelvis-aligned +x; no CP2A12 patch position used",
        "grid": {"height_z_m": HEIGHTS, "half_separation_s_m": SEPARATIONS, "pelvis_to_rear_face_d_m": DISTANCES},
        "full_wrist_ik_class": "G1_29_ArmIK_FULL_WRISTS", "full_wrist_output_dim": 14,
        "full_wrist_ik_solve_count": len(all_rows), "combination_count": len(candidate_rows), "seed_count_per_combination": 3,
        "desired_palm_normal_W": DESIRED_NORMAL, "desired_finger_direction_W": DESIRED_FINGER, "finger_direction_role": "RANK_ONLY",
        "hard_thresholds": {"position_residual_m": POSITION_GATE_M, "palm_normal_error_deg": PALM_NORMAL_GATE_DEG, "joint_limits": True, "self_collision": False, "illegal_non_hand_robot_box_collision": False},
        "contact_geometry_runtime": patches, "symmetry_signs": symmetry_signs,
        "usd_asset": {"usd_wrapper": str(USD), "usd_wrapper_sha256": sha256(USD), "usd_physics_layer": str(USD_PHYSICS), "usd_physics_layer_sha256": sha256(USD_PHYSICS), "usd_base_layer": str(USD_BASE), "usd_base_layer_sha256": sha256(USD_BASE), "geometry_source": str(USD_GEOMETRY_SOURCE), "geometry_metadata": geometry_metadata, "allowed_contact_shape_ids": sorted(gate.allowed_shape_ids), "fakehand_whole_link_exempted": False},
        "solutions": candidate_rows, "all_seed_solutions": all_rows, "static_pass_candidates": pass_rows, "top10": top10,
        "variable_trends": variable_trends,
        "next_action_if_no_pass": "Do not expand automatically; analyze the best variable trend only and wait for authorization.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "cp2b_p1_real_box_face_contact_search.json", payload)
    write_csv(output_dir / "cp2b_p1_real_box_face_contact_search.csv", all_rows)
    write_csv(output_dir / "cp2b_p1_candidate_summary.csv", candidate_rows)
    write_json(output_dir / "selected_static_contact_pose.json", {"status": status, "selected": pass_rows[0] if pass_rows else None, "dynamic_started": False, "training_started": False})
    report = [
        "# CP2B P1 Real Box Face Contact Search", "", f"STATUS={status}", f"COMBINATION_COUNT={len(candidate_rows)}", f"FULL_IK_SOLVE_COUNT={len(all_rows)}", "ISAAC_STARTED=NO", "DYNAMIC_STARTED=NO", "PHYSICAL_BOX_USED=NO", "TRAINING_STARTED=NO", "",
        "## Frozen geometry", "", "BOX=1.20x0.70x0.80 m; each target is exactly rear face x=d, y=+/-s, z; d is pelvis-to-rear-face distance. CP2A12 patch positions were not used.", "",
        "## Hard gates", "", "position <= 0.020 m; palm normal <= 5 deg; joint limits pass; self collision pass; no non-hand robot-box collision. Finger-down is rank-only.", "",
        "## PASS candidates", "",
    ]
    if pass_rows:
        for row in pass_rows:
            report.append(f"rank={row['rank']} {row['candidate_id']} seed={row['best_seed_name']} pos={row['max_position_residual_m']:.6f} normal={row['max_palm_normal_error_deg']:.3f} finger={row['max_finger_direction_error_deg']:.3f} margin={row['joint_limit_margin']:.6f} min_box_dist={row['robot_box_minimum_distance_m']} q={row['q_14d']}")
    else:
        report.append("NONE")
    report += ["", "## Top 10 combinations", ""]
    for row in top10:
        report.append(f"rank={row['rank']} {row['candidate_id']} seed={row['best_seed_name']} pass={row['static_hard_gate_pass']} pos={row['max_position_residual_m']:.6f} normal={row['max_palm_normal_error_deg']:.3f} finger={row['max_finger_direction_error_deg']:.3f} margin={row['joint_limit_margin']:.6f} min_box_dist={row['robot_box_minimum_distance_m']} failures={row['failed_gates']} q={row['q_14d']}")
    report += ["", f"VARIABLE_TRENDS={json.dumps(clean(variable_trends), sort_keys=True)}", "", "No dynamic, contact, pushing, Isaac, or training stage was started."]
    (output_dir / "cp2b_p1_real_box_face_contact_search_report.md").write_text("\n".join(report) + "\n")
    print(f"STATUS={status}")
    print(f"COMBINATION_COUNT={len(candidate_rows)}")
    print(f"FULL_IK_SOLVE_COUNT={len(all_rows)}")
    print(f"STATIC_PASS_COUNT={len(pass_rows)}")
    print(f"RUN_ROOT={output_dir}")
    print(f"REPORT={output_dir / 'cp2b_p1_real_box_face_contact_search_report.md'}")
    print("ISAAC_STARTED=NO")
    print("DYNAMIC_STARTED=NO")
    print("PHYSICAL_BOX_USED=NO")
    print("TRAINING_STARTED=NO")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    return run(args.output_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
