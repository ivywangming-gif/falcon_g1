#!/usr/bin/env python3
"""CP2A12 positive controls for a forward-facing full-wrist palm.

This stage is deliberately static.  Positive Control D constrains only the
resolved collision-mesh palm normals and leaves patch position free.  Control
E converts D's own FK result back into a complete patch target and asks the
official 14-DoF full-wrist solver to reproduce it from the same q.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
CP2A10_RAW = Path("/root/autodl-tmp/robotics/runs/cp2a10_upper_target_tracking_recovery_20260806_151717/cp2a10_raw_telemetry.jsonl")
SETTLED_POSE_SOURCE = Path("/root/autodl-tmp/robotics/runs/cp2a11_static_target_search_20260806_155648/cp2a11_static_target_search.json")
HALF_SEPARATION_M = 0.15
CP2A11_X_B = 0.30
CONTACT_Z_W = 0.60
NORMAL_TARGET_W = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
FINGER_TARGET_W = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
EE_OFFSETS = {
    "left": np.asarray([0.15, -0.075, 0.0], dtype=np.float64),
    "right": np.asarray([0.15, 0.075, 0.0], dtype=np.float64),
}
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
NORMAL_GATE_DEG = 0.01
# E has two separate checks.  The D-q -> complete target round trip is the
# frame audit and uses machine-scale tolerances.  The official solver's
# regularization is retained, so its returned q is checked with a small
# numerical re-solve tolerance and reported separately.
E_TARGET_ROUND_TRIP_POSITION_M = 1e-8
E_TARGET_ROUND_TRIP_ORIENTATION_DEG = 1e-6
E_RESOLVE_POSITION_GATE_M = 0.005
E_RESOLVE_ORIENTATION_GATE_DEG = 1.0


def clean(value):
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


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length < 1e-12 or not np.isfinite(length):
        raise ValueError("ZERO_OR_NONFINITE_AXIS")
    return vector / length


def angle_deg(first, second):
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def rpy_rotation(roll_deg, pitch_deg, yaw_deg):
    roll, pitch, yaw = np.radians([roll_deg, pitch_deg, yaw_deg])
    return np.asarray([
        [np.cos(yaw) * np.cos(pitch), np.cos(yaw) * np.sin(pitch) * np.sin(roll) - np.sin(yaw) * np.cos(roll), np.cos(yaw) * np.sin(pitch) * np.cos(roll) + np.sin(yaw) * np.sin(roll)],
        [np.sin(yaw) * np.cos(pitch), np.sin(yaw) * np.sin(pitch) * np.sin(roll) + np.cos(yaw) * np.cos(roll), np.sin(yaw) * np.sin(pitch) * np.cos(roll) - np.cos(yaw) * np.sin(roll)],
        [-np.sin(pitch), np.cos(pitch) * np.sin(roll), np.cos(pitch) * np.cos(roll)],
    ], dtype=np.float64)


def contact_rotation(normal, finger):
    normal = normalize(normal)
    finger = normalize(finger)
    lateral = normalize(np.cross(finger, normal))
    rotation = np.column_stack((normal, lateral, finger))
    if np.linalg.det(rotation) < 0.0:
        rotation[:, 1] *= -1.0
    return rotation


def load_settled_pose():
    rows = [json.loads(line) for line in CP2A10_RAW.read_text().splitlines() if line.strip()]
    transition = next(row for row in rows if row["phase"] == "FULL_WRIST_TRANSITION")
    item = transition["row"]
    return {
        "source": str(CP2A10_RAW),
        "phase": transition["phase"],
        "time_s": transition["time_s"],
        "pelvis_position_W": np.asarray(item["root_position_W"], dtype=np.float64),
        "pelvis_rotation_W": rpy_rotation(item["root_roll_deg"], item["root_pitch_deg"], item["root_yaw_deg"]),
        "root_height_m": item["root_height_m"],
        "root_roll_deg": item["root_roll_deg"],
        "root_pitch_deg": item["root_pitch_deg"],
        "root_yaw_deg": item["root_yaw_deg"],
    }


def margin_metrics(model, q):
    normalized = []
    absolute = []
    for index in range(model.nq):
        low = float(model.lowerPositionLimit[index])
        high = float(model.upperPositionLimit[index])
        value = float(q[index])
        normalized.append(min(value - low, high - value) / max(high - low, 1e-12))
        absolute.append(min(value - low, high - value))
    return {
        "joint_limits_pass": bool(np.isfinite(normalized).all() and min(normalized) >= 0.0),
        "joint_limit_margin": float(min(normalized)),
        "joint_limit_margin_min_rad": float(min(absolute)),
    }


def reset_solver(solver, seed):
    solver.init_data = np.asarray(seed, dtype=np.float64).copy()
    solver.smooth_filter._data_queue = []
    solver.smooth_filter._filtered_data = np.zeros_like(solver.init_data)


def raw_solve(solver, left_target, right_target, seed):
    reset_solver(solver, seed)
    try:
        returned, _ = solver.solve_ik(
            left_target, right_target, current_lr_arm_motor_q=np.asarray(seed, dtype=np.float64),
            current_lr_arm_motor_dq=np.zeros_like(seed), EE_efrc_L=np.zeros(6), EE_efrc_R=np.zeros(6),
            collision_check=True,
        )
        q = np.asarray(solver.opti.value(solver.var_q), dtype=np.float64).reshape(-1)
        stats = solver.opti.stats()
        return q, {"success": bool(stats.get("success", False)), "return_status": str(stats.get("return_status", "UNKNOWN")), "solver_return_shape": list(np.asarray(returned).shape)}
    except Exception as error:
        return np.asarray(seed, dtype=np.float64), {"success": False, "return_status": f"EXCEPTION:{error!r}", "solver_return_shape": list(np.asarray(seed).shape)}


def patch_fk(full_solver, q, patches, settled):
    import pinocchio as pin

    model = full_solver.reduced_robot.model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = {}
    for side in ("left", "right"):
        ee = data.oMf[model.getFrameId("L_ee" if side == "left" else "R_ee")]
        patch_from_link = np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        patch_position_B = ee.translation + ee.rotation @ (
            np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64) - EE_OFFSETS[side]
        )
        patch_rotation_B = ee.rotation @ patch_from_link
        patch_position_W = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ patch_position_B
        patch_rotation_W = settled["pelvis_rotation_W"] @ patch_rotation_B
        result[side] = {
            "patch_position_B": patch_position_B,
            "patch_rotation_B": patch_rotation_B,
            "patch_position_W": patch_position_W,
            "patch_rotation_W": patch_rotation_W,
            "palm_normal_W": patch_rotation_W[:, 0],
            "finger_direction_W": patch_rotation_W[:, 2],
        }
    return result


def ee_fk(full_solver, q):
    import pinocchio as pin

    model = full_solver.reduced_robot.model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return {
        "left": data.oMf[model.getFrameId("L_ee")],
        "right": data.oMf[model.getFrameId("R_ee")],
    }


def target_for_ee(side, patch_position_B, patch_rotation_B, patch):
    from falcon_g1.cp2_full_wrist_target_generator import _target_for_ee
    return _target_for_ee(side, patch_position_B, patch_rotation_B, patch)[0]


def mirror_signs(seed):
    seed = np.asarray(seed, dtype=np.float64)
    signs = []
    for left, right in zip(seed[:7], seed[7:]):
        signs.append(-1.0 if abs(left) > 1e-6 and abs(right) > 1e-6 and left * right < 0 else 1.0)
    return np.asarray(signs, dtype=np.float64)


class ForwardPalmOnlyIK:
    """Full 14-DoF model: exact patch normals, no patch position target."""

    def __init__(self, full_solver, patches, desired_normal_B, symmetry_signs):
        import casadi
        from pinocchio import casadi as cpin

        self.model = full_solver.reduced_robot.model
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()
        self.cq = casadi.SX.sym("cp2a12_q", self.model.nq, 1)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)
        left = self.cdata.oMf[self.cmodel.getFrameId("L_ee")]
        right = self.cdata.oMf[self.cmodel.getFrameId("R_ee")]
        patch_left = casadi.DM(np.asarray(patches["left"]["patch_rotation_from_link"], dtype=np.float64)[:, 0])
        patch_right = casadi.DM(np.asarray(patches["right"]["patch_rotation_from_link"], dtype=np.float64)[:, 0])
        normal_left = left.rotation @ patch_left
        normal_right = right.rotation @ patch_right
        target = normalize(desired_normal_B)
        reference = np.asarray([0.0, 0.0, 1.0]) if abs(target[2]) < 0.9 else np.asarray([0.0, 1.0, 0.0])
        tangent_1 = normalize(np.cross(target, reference))
        tangent_2 = normalize(np.cross(target, tangent_1))
        target_dm = casadi.DM(target)
        t1_dm = casadi.DM(tangent_1)
        t2_dm = casadi.DM(tangent_2)
        self.fk = casadi.Function("cp2a12_palm_fk", [self.cq], [left.translation, left.rotation, right.translation, right.rotation, normal_left, normal_right])
        self.opti = casadi.Opti()
        self.q = self.opti.variable(self.model.nq)
        self.q_seed = self.opti.parameter(self.model.nq)
        self.q_last = self.opti.parameter(self.model.nq)
        fk = self.fk(self.q)
        n_left, n_right = fk[4], fk[5]
        for normal_expr in (n_left, n_right):
            self.opti.subject_to((t1_dm.T @ normal_expr)[0] == 0.0)
            self.opti.subject_to((t2_dm.T @ normal_expr)[0] == 0.0)
            self.opti.subject_to((target_dm.T @ normal_expr)[0] >= 1.0 - 1e-8)
        self.opti.subject_to(self.opti.bounded(self.model.lowerPositionLimit, self.q, self.model.upperPositionLimit))
        signs = casadi.DM(np.diag(symmetry_signs))
        delta = self.q - self.q_seed
        symmetric_delta = (self.q[:7] - self.q_seed[:7]) - signs @ (self.q[7:] - self.q_seed[7:])
        self.opti.minimize(
            1.0 * casadi.sumsqr(delta)
            + 0.75 * casadi.sumsqr(symmetric_delta)
            + 0.05 * casadi.sumsqr(self.q - self.q_last)
        )
        self.opti.solver("ipopt", {"ipopt": {"print_level": 0, "max_iter": 120, "tol": 1e-8}, "print_time": False, "calc_lam_p": False})

    def solve(self, seed):
        self.opti.set_initial(self.q, seed)
        self.opti.set_value(self.q_seed, seed)
        self.opti.set_value(self.q_last, seed)
        try:
            self.opti.solve()
            stats = self.opti.stats()
            return np.asarray(self.opti.value(self.q), dtype=np.float64).reshape(-1), {
                "success": bool(stats.get("success", False)), "return_status": str(stats.get("return_status", "UNKNOWN")),
                "solver_mode": "FULL_WRIST_PALM_NORMAL_HARD_POSITION_FREE",
            }
        except Exception as error:
            return np.asarray(seed, dtype=np.float64), {"success": False, "return_status": f"EXCEPTION:{error!r}", "solver_mode": "FULL_WRIST_PALM_NORMAL_HARD_POSITION_FREE"}


def static_metrics(full_solver, q, patches, settled, reference=None):
    fk = patch_fk(full_solver, q, patches, settled)
    result = {}
    for side in ("left", "right"):
        item = fk[side]
        if reference is None:
            desired_position = None
            desired_rotation = None
        else:
            desired_position = reference[side]["patch_position_W"]
            desired_rotation = reference[side]["patch_rotation_W"]
        result[side] = {
            "patch_position_B": item["patch_position_B"], "patch_position_W": item["patch_position_W"],
            "patch_rotation_B": item["patch_rotation_B"], "patch_rotation_W": item["patch_rotation_W"],
            "palm_normal_W": item["palm_normal_W"], "finger_direction_W": item["finger_direction_W"],
            "palm_normal_error_deg": angle_deg(item["palm_normal_W"], NORMAL_TARGET_W) if reference is None else angle_deg(item["palm_normal_W"], desired_rotation[:, 0]),
            "finger_direction_error_deg": angle_deg(item["finger_direction_W"], FINGER_TARGET_W) if reference is None else angle_deg(item["finger_direction_W"], desired_rotation[:, 2]),
            "position_residual_m": None if desired_position is None else float(np.linalg.norm(item["patch_position_W"] - desired_position)),
            "xyz_error_W": None if desired_position is None else item["patch_position_W"] - desired_position,
        }
    return result


def transform_audit(settled, patches):
    p = settled["pelvis_position_W"]
    R = settled["pelvis_rotation_W"]
    T_WB = np.eye(4)
    T_WB[:3, :3] = R
    T_WB[:3, 3] = p
    desired_R_W = contact_rotation(NORMAL_TARGET_W, FINGER_TARGET_W)
    entries = []
    for side, y in (("left", HALF_SEPARATION_M), ("right", -HALF_SEPARATION_M)):
        p_B_nominal = np.asarray([CP2A11_X_B, y, 0.0], dtype=np.float64)
        p_W_before = p + R @ p_B_nominal
        p_W_after = p_W_before.copy()
        p_W_after[2] = CONTACT_Z_W
        p_B_after = R.T @ (p_W_after - p)
        T_W_patch = np.eye(4)
        T_W_patch[:3, :3] = desired_R_W
        T_W_patch[:3, 3] = p_W_after
        T_B_patch = np.linalg.inv(T_WB) @ T_W_patch
        entries.append({
            "side": side, "p_B_nominal_before_world_z_override": p_B_nominal,
            "desired_xyz_W_before_z_override": p_W_before, "desired_xyz_W_after_z_override": p_W_after,
            "desired_xyz_B_after_z_override": p_B_after,
            "desired_normal_W": NORMAL_TARGET_W, "desired_normal_B": R.T @ NORMAL_TARGET_W,
            "T_W_patch_after": T_W_patch, "T_B_patch_after": T_B_patch,
            "target_for_ee_T_B": target_for_ee(side, p_B_after, R.T @ desired_R_W, patches[side]),
        })
    return {
        "definition": "T_WB=[R_WB,p_WB]; p_W=p_WB+R_WB*p_B; after that only world z is set to 0.600 m; no pelvis height is added again",
        "T_WB": T_WB, "settled_pelvis_pose": settled, "x_B_m": CP2A11_X_B,
        "contact_z_W_m": CONTACT_Z_W, "transform_count_B_to_W": 1,
        "z_override_is_world_coordinate": True, "entries": entries,
    }


def build_e_target(full_solver, d_fk, patches, settled):
    targets = {}
    for side in ("left", "right"):
        targets[side] = target_for_ee(side, d_fk[side]["patch_position_B"], d_fk[side]["patch_rotation_B"], patches[side])
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import hashlib
    import cp2a3_static_feasible_contact_pose_search as cp3
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists

    if hashlib.sha256(ONNX.read_bytes()).hexdigest() != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    settled = load_settled_pose()
    patches = resolve_contact_patch_frames(URDF)
    audit = transform_audit(settled, patches)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    stable_seed, stable_source = cp3.load_stand_seed()
    bent_seed = cp3.build_bent_seed(full_solver.reduced_robot.model)
    x_entry = {item["side"]: item for item in audit["entries"]}
    nowrist_q, nowrist_meta = raw_solve(nowrist_solver, x_entry["left"]["target_for_ee_T_B"], x_entry["right"]["target_for_ee_T_B"], np.zeros(8))
    nowrist_seed = cp3.map_nowrist_seed(nowrist_solver, nowrist_q, full_solver.reduced_robot.model)
    seed_items = [
        ("stable_stand_actual_14d", stable_seed),
        ("nowrists_xB0p30_plus_zero_wrists", nowrist_seed),
        ("symmetric_bent_elbow_14d", bent_seed),
    ]
    symmetry = mirror_signs(stable_seed)
    desired_normal_B = settled["pelvis_rotation_W"].T @ NORMAL_TARGET_W
    solver = ForwardPalmOnlyIK(full_solver, patches, desired_normal_B, symmetry)
    d_rows = []
    for seed_name, seed in seed_items:
        q, metadata = solver.solve(seed)
        finite = bool(q.shape == (14,) and np.isfinite(q).all())
        limits = margin_metrics(full_solver.reduced_robot.model, q) if finite else {"joint_limits_pass": False, "joint_limit_margin": -np.inf, "joint_limit_margin_min_rad": -np.inf}
        self_collision = bool(full_solver.check_self_collision(q)) if finite else True
        metrics = static_metrics(full_solver, q, patches, settled) if finite else {}
        max_normal = max(metrics.get("left", {}).get("palm_normal_error_deg", np.inf), metrics.get("right", {}).get("palm_normal_error_deg", np.inf))
        normal_residual = max(abs(float(np.dot(metrics.get(side, {}).get("palm_normal_W", [np.nan] * 3), desired_normal_B))) for side in ()) if False else None
        failed = []
        if not metadata.get("success", False): failed.append("SOLVER_NOT_SUCCESSFUL")
        if not finite: failed.append("NONFINITE_OR_WRONG_DIMENSION")
        if not limits["joint_limits_pass"]: failed.append("JOINT_LIMITS")
        if self_collision: failed.append("SELF_COLLISION")
        if max_normal > NORMAL_GATE_DEG: failed.extend(["LEFT_PALM_NORMAL" if metrics["left"]["palm_normal_error_deg"] > NORMAL_GATE_DEG else "", "RIGHT_PALM_NORMAL" if metrics["right"]["palm_normal_error_deg"] > NORMAL_GATE_DEG else ""])
        failed = [item for item in failed if item]
        d_rows.append({
            "control": "D", "seed_name": seed_name, "solver": metadata, "q_14d": q, "finite": finite,
            **limits, "self_collision": self_collision, "hard_gate_reasons": failed,
            "static_hard_gate_pass": not failed, "seed_q_14d": seed,
            "seed_symmetry_signs": symmetry, "seed_distance_l2": float(np.linalg.norm(q - seed)),
            "left": metrics.get("left", {}), "right": metrics.get("right", {}),
        })
    d_pass = [row for row in d_rows if row["static_hard_gate_pass"]]
    d_ranked = sorted(d_pass, key=lambda row: (-row["joint_limit_margin"], max(row["left"]["palm_normal_error_deg"], row["right"]["palm_normal_error_deg"]), row["seed_distance_l2"], max(row["left"]["finger_direction_error_deg"], row["right"]["finger_direction_error_deg"])))
    d_best = d_ranked[0] if d_ranked else None
    e_rows = []
    if d_best is not None:
        d_fk = patch_fk(full_solver, d_best["q_14d"], patches, settled)
        e_targets = build_e_target(full_solver, d_fk, patches, settled)
        d_ee = ee_fk(full_solver, d_best["q_14d"])
        target_round_trip = {}
        for side in ("left", "right"):
            target = e_targets[side]
            actual = d_ee[side]
            target_round_trip[side] = {
                "target_ee_T_B": target,
                "d_q_actual_ee_T_B": np.block([[actual.rotation, actual.translation.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]]),
                "position_residual_m": float(np.linalg.norm(actual.translation - target[:3, 3])),
                "orientation_residual_deg": float(np.degrees(np.arccos(np.clip((np.trace(actual.rotation @ target[:3, :3].T) - 1.0) / 2.0, -1.0, 1.0)))),
            }
        q_e, e_meta = raw_solve(full_solver, e_targets["left"], e_targets["right"], d_best["q_14d"])
        e_fk = patch_fk(full_solver, q_e, patches, settled)
        e_failed = []
        round_trip_pass = all(
            target_round_trip[side]["position_residual_m"] <= E_TARGET_ROUND_TRIP_POSITION_M
            and target_round_trip[side]["orientation_residual_deg"] <= E_TARGET_ROUND_TRIP_ORIENTATION_DEG
            for side in ("left", "right")
        )
        if not round_trip_pass:
            e_failed.append("TARGET_FRAME_ROUND_TRIP")
        e_finite = bool(q_e.shape == (14,) and np.isfinite(q_e).all())
        e_limits = margin_metrics(full_solver.reduced_robot.model, q_e) if e_finite else {"joint_limits_pass": False, "joint_limit_margin": -np.inf, "joint_limit_margin_min_rad": -np.inf}
        e_collision = bool(full_solver.check_self_collision(q_e)) if e_finite else True
        for side in ("left", "right"):
            e_fk[side]["position_residual_m"] = float(np.linalg.norm(e_fk[side]["patch_position_W"] - d_fk[side]["patch_position_W"]))
            e_fk[side]["position_xyz_error_W"] = e_fk[side]["patch_position_W"] - d_fk[side]["patch_position_W"]
            e_fk[side]["normal_error_deg"] = angle_deg(e_fk[side]["patch_rotation_W"][:, 0], d_fk[side]["patch_rotation_W"][:, 0])
            e_fk[side]["finger_error_deg"] = angle_deg(e_fk[side]["patch_rotation_W"][:, 2], d_fk[side]["patch_rotation_W"][:, 2])
            if e_fk[side]["position_residual_m"] > E_RESOLVE_POSITION_GATE_M: e_failed.append(f"{side.upper()}_POSITION_RESIDUAL")
            if e_fk[side]["normal_error_deg"] > E_RESOLVE_ORIENTATION_GATE_DEG: e_failed.append(f"{side.upper()}_ORIENTATION_RESIDUAL")
        if not e_meta.get("success", False): e_failed.append("SOLVER_NOT_SUCCESSFUL")
        if not e_finite: e_failed.append("NONFINITE_OR_WRONG_DIMENSION")
        if not e_limits["joint_limits_pass"]: e_failed.append("JOINT_LIMITS")
        if e_collision: e_failed.append("SELF_COLLISION")
        e_rows.append({"control": "E", "seed": d_best["q_14d"], "q_14d": q_e, "solver": e_meta, "finite": e_finite, **e_limits, "self_collision": e_collision, "target_ee_T_B": e_targets, "target_round_trip": target_round_trip, "target_round_trip_pass": round_trip_pass, "d_fk_reference": d_fk, "fk": e_fk, "hard_gate_reasons": e_failed, "static_hard_gate_pass": not e_failed})
    d_e_pass = bool(d_best is not None and e_rows and e_rows[0]["static_hard_gate_pass"])
    status = "STATIC_FORWARD_PALM_D_E_PASS_VIDEO_AUTHORIZED" if d_e_pass else "NO_STATIC_FORWARD_PALM_PASS"
    payload = {
        "stage": "CP2A12_FORWARD_PALM_POSITIVE_CONTROL", "CP2A12_STATUS": status,
        "FORWARD_PALM_FEASIBLE": "YES" if d_e_pass else "NO", "DYNAMIC_STARTED": "PENDING" if d_e_pass else "NO",
        "PHYSICAL_BOX_USED": "NO", "CONTACT_STARTED": "NO", "TRAINING_STARTED": "NO", "CP2B_STARTED": "NO",
        "settled_pelvis_T_WB": audit["T_WB"], "transform_audit": audit,
        "contact_geometry_runtime": patches, "seed_sources": {"stable": stable_source, "nowrist": nowrist_meta, "bent": "cp2a3.build_bent_seed"},
        "D": {"hard_task": "PATCH_NORMAL_WORLD_POSITIVE_X_POSITION_FREE", "normal_gate_deg": NORMAL_GATE_DEG, "rows": d_rows, "selected": d_best},
        "E": {"target_round_trip_position_m": E_TARGET_ROUND_TRIP_POSITION_M, "target_round_trip_orientation_deg": E_TARGET_ROUND_TRIP_ORIENTATION_DEG, "resolve_position_gate_m": E_RESOLVE_POSITION_GATE_M, "resolve_orientation_gate_deg": E_RESOLVE_ORIENTATION_GATE_DEG, "rows": e_rows, "pass": d_e_pass},
    }
    write_json(output_dir / "cp2a12_transform_audit.json", audit)
    write_json(output_dir / "cp2a12_positive_control_results.json", payload)
    write_json(output_dir / "selected_positive_control_q.json", {"status": status, "D_selected": d_best, "E": e_rows[0] if e_rows else None, "DYNAMIC_STARTED": "NO" if not d_e_pass else "PENDING"})
    with (output_dir / "cp2a12_positive_control.csv").open("w", newline="") as stream:
        rows = []
        rows.extend(d_rows)
        rows.extend(e_rows)
        fields = sorted(set().union(*(row.keys() for row in rows))) if rows else ["control"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(clean(value), sort_keys=True) if isinstance(value, (dict, list, tuple, np.ndarray)) else clean(value) for key, value in row.items()})
    lines = [
        "# CP2A12 Forward Palm Positive Control", "", f"CP2A12_STATUS={status}",
        f"FORWARD_PALM_FEASIBLE={'YES' if d_e_pass else 'NO'}", "DYNAMIC_STARTED=NO" if not d_e_pass else "DYNAMIC_STARTED=AUTHORIZED_AFTER_STATIC_PASS",
        "No Isaac Sim, box, contact, pushing, fallback, or training was started by this static stage.", "",
        "## Transform audit", audit["definition"], f"transform_count_B_to_W={audit['transform_count_B_to_W']}",
        f"z_override_is_world_coordinate={audit['z_override_is_world_coordinate']}", f"T_WB={clean(audit['T_WB'])}", "",
        "## Positive Control D", f"D_PASS_COUNT={len(d_pass)}",
    ]
    for row in d_rows:
        lines.append(f"{row['seed_name']} pass={row['static_hard_gate_pass']} normal_L/R={row.get('left',{}).get('palm_normal_error_deg')} / {row.get('right',{}).get('palm_normal_error_deg')} deg margin={row['joint_limit_margin']} self_collision={row['self_collision']} failures={row['hard_gate_reasons']}")
    lines += ["", "## Positive Control E", f"E_PASS={d_e_pass}"]
    if e_rows:
        lines.append(f"E target round-trip position L/R={e_rows[0]['target_round_trip']['left']['position_residual_m']} / {e_rows[0]['target_round_trip']['right']['position_residual_m']} m; orientation L/R={e_rows[0]['target_round_trip']['left']['orientation_residual_deg']} / {e_rows[0]['target_round_trip']['right']['orientation_residual_deg']} deg")
        lines.append(f"E official re-solve position L/R={e_rows[0]['fk']['left']['position_residual_m']} / {e_rows[0]['fk']['right']['position_residual_m']} m; normal L/R={e_rows[0]['fk']['left']['normal_error_deg']} / {e_rows[0]['fk']['right']['normal_error_deg']} deg; failures={e_rows[0]['hard_gate_reasons']}")
    else:
        lines.append("E_NOT_RUN=NO_D_STATIC_PASS")
    (output_dir / "cp2a12_report.md").write_text("\n".join(lines) + "\n")
    print(f"CP2A12_STATUS={status}")
    print(f"FORWARD_PALM_FEASIBLE={'YES' if d_e_pass else 'NO'}")
    print(f"D_PASS_COUNT={len(d_pass)}")
    print(f"E_RUN={'YES' if e_rows else 'NO'}")
    print(f"RUN_ROOT={output_dir}")
    print(f"REPORT={output_dir / 'cp2a12_report.md'}")
    if d_best is not None:
        print(f"BEST_Q_14D={d_best['q_14d']}")
        print(f"BEST_LEFT_PATCH_W={d_best['left']['patch_position_W']}")
        print(f"BEST_RIGHT_PATCH_W={d_best['right']['patch_position_W']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
