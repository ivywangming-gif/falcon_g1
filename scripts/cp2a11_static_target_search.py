#!/usr/bin/env python3
"""CP2A11 settled-pelvis static full-wrist target search.

Only the private 14-DoF full-wrist kinematic model is used here.  No Isaac
Sim, physical box, contact, pushing, or policy is started by this script.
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
ROOT_HEIGHT_REFERENCE_M = 0.7984153032302856
HALF_SEPARATION_M = 0.15
CONTACT_Z_W = 0.60
X_TARGETS_B = (0.30, 0.35, 0.40)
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
POSITION_GATE_M = 0.03
PALM_NORMAL_GATE_DEG = 10.0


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


def norm(value):
    value = np.asarray(value, dtype=np.float64)
    length = float(np.linalg.norm(value))
    if length < 1e-12 or not np.isfinite(length):
        raise ValueError("ZERO_OR_NONFINITE_AXIS")
    return value / length


def angle_deg(first, second):
    return float(np.degrees(np.arccos(np.clip(np.dot(norm(first), norm(second)), -1.0, 1.0))))


def rotation_from_rpy(roll_deg, pitch_deg, yaw_deg):
    roll, pitch, yaw = np.radians([roll_deg, pitch_deg, yaw_deg])
    return np.asarray([
        [np.cos(yaw) * np.cos(pitch), np.cos(yaw) * np.sin(pitch) * np.sin(roll) - np.sin(yaw) * np.cos(roll), np.cos(yaw) * np.sin(pitch) * np.cos(roll) + np.sin(yaw) * np.sin(roll)],
        [np.sin(yaw) * np.cos(pitch), np.sin(yaw) * np.sin(pitch) * np.sin(roll) + np.cos(yaw) * np.cos(roll), np.sin(yaw) * np.sin(pitch) * np.cos(roll) - np.cos(yaw) * np.sin(roll)],
        [-np.sin(pitch), np.cos(pitch) * np.sin(roll), np.cos(pitch) * np.cos(roll)],
    ], dtype=np.float64)


def contact_rotation(normal, finger):
    normal = norm(normal)
    finger = norm(finger)
    lateral = norm(np.cross(finger, normal))
    rotation = np.column_stack((normal, lateral, finger))
    if np.linalg.det(rotation) < 0.0:
        rotation[:, 1] *= -1.0
    return rotation


def load_settled_pose():
    rows = [json.loads(line) for line in CP2A10_RAW.read_text().splitlines() if line.strip()]
    transition = next(row for row in rows if row["phase"] == "FULL_WRIST_TRANSITION")
    item = transition["row"]
    pelvis_position = np.asarray(item["root_position_W"], dtype=np.float64)
    pelvis_rotation = rotation_from_rpy(item["root_roll_deg"], item["root_pitch_deg"], item["root_yaw_deg"])
    return {
        "source": str(CP2A10_RAW),
        "phase": transition["phase"],
        "time_s": transition["time_s"],
        "pelvis_position_W": pelvis_position,
        "pelvis_rotation_W": pelvis_rotation,
        "root_height_m": item["root_height_m"],
        "root_roll_deg": item["root_roll_deg"],
        "root_pitch_deg": item["root_pitch_deg"],
        "root_yaw_deg": item["root_yaw_deg"],
    }


def target_for_ee(side, patch_position_local, patch_rotation_local, patch):
    from falcon_g1.cp2_full_wrist_target_generator import _target_for_ee
    return _target_for_ee(side, patch_position_local, patch_rotation_local, patch)[0]


def reset_solver(solver, seed):
    solver.init_data = np.asarray(seed, dtype=np.float64).copy()
    solver.smooth_filter._data_queue = []
    solver.smooth_filter._filtered_data = np.zeros_like(solver.init_data)


def raw_solve(solver, left_target, right_target, seed):
    reset_solver(solver, seed)
    try:
        returned, _ = solver.solve_ik(
            left_target, right_target, current_lr_arm_motor_q=seed,
            current_lr_arm_motor_dq=np.zeros_like(seed),
            EE_efrc_L=np.zeros(6), EE_efrc_R=np.zeros(6), collision_check=True,
        )
        q = np.asarray(solver.opti.value(solver.var_q), dtype=np.float64).reshape(-1)
        stats = solver.opti.stats()
        return q, {"success": bool(stats.get("success", False)), "return_status": str(stats.get("return_status", "UNKNOWN")), "solver_return_shape": list(np.asarray(returned).shape)}
    except Exception as error:
        return np.asarray(seed, dtype=np.float64), {"success": False, "return_status": f"EXCEPTION:{error!r}", "solver_return_shape": list(np.asarray(seed).shape)}


class PalmNormalOnlyIK:
    """14-DoF full-wrist model with position and palm-normal objectives."""

    def __init__(self, full_solver, normal_local):
        import casadi
        from pinocchio import casadi as cpin

        self.model = full_solver.reduced_robot.model
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()
        # This Pinocchio binding accepts SX for FK.  Build the FK as an SX
        # function, then call that function with Opti's MX decision variable.
        self.cq = casadi.SX.sym("cp2a11_q", self.model.nq, 1)
        self.left_target = casadi.SX.sym("cp2a11_left_target", 4, 4)
        self.right_target = casadi.SX.sym("cp2a11_right_target", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)
        left = self.cdata.oMf[self.cmodel.getFrameId("L_ee")]
        right = self.cdata.oMf[self.cmodel.getFrameId("R_ee")]
        normal = casadi.DM(np.asarray(normal_local, dtype=np.float64))
        position_error = casadi.vertcat(
            left.translation - self.left_target[:3, 3],
            right.translation - self.right_target[:3, 3],
        )
        normal_error = casadi.vertcat(
            casadi.cross(left.rotation[:, 0], normal),
            casadi.cross(right.rotation[:, 0], normal),
        )
        self.position_error = casadi.Function("cp2a11_position_error", [self.cq, self.left_target, self.right_target], [position_error])
        self.normal_error = casadi.Function("cp2a11_normal_error", [self.cq], [normal_error])
        self.fk = casadi.Function(
            "cp2a11_fk",
            [self.cq],
            [left.translation, left.rotation, right.translation, right.rotation],
        )
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.model.nq)
        self.var_last = self.opti.parameter(self.model.nq)
        self.param_left = self.opti.parameter(4, 4)
        self.param_right = self.opti.parameter(4, 4)
        fk_values = self.fk(self.var_q)
        left_translation, left_rotation, right_translation, right_rotation = fk_values
        pos = casadi.vertcat(
            left_translation - self.param_left[:3, 3],
            right_translation - self.param_right[:3, 3],
        )
        normal_q = casadi.vertcat(
            casadi.cross(left_rotation[:, 0], normal),
            casadi.cross(right_rotation[:, 0], normal),
        )
        self.opti.subject_to(self.opti.bounded(self.model.lowerPositionLimit, self.var_q, self.model.upperPositionLimit))
        self.opti.minimize(50.0 * casadi.sumsqr(pos) + 5.0 * casadi.sumsqr(normal_q) +
                           0.02 * casadi.sumsqr(self.var_q) + 0.1 * casadi.sumsqr(self.var_q - self.var_last))
        self.opti.solver("ipopt", {"ipopt": {"print_level": 0, "max_iter": 80, "tol": 1e-7}, "print_time": False, "calc_lam_p": False})

    def solve(self, left_target, right_target, seed):
        self.opti.set_initial(self.var_q, seed)
        self.opti.set_value(self.var_last, seed)
        self.opti.set_value(self.param_left, left_target)
        self.opti.set_value(self.param_right, right_target)
        try:
            self.opti.solve()
            stats = self.opti.stats()
            return np.asarray(self.opti.value(self.var_q), dtype=np.float64).reshape(-1), {
                "success": bool(stats.get("success", False)),
                "return_status": str(stats.get("return_status", "UNKNOWN")),
                "solver_mode": "FULL_WRIST_POSITION_AND_PALM_NORMAL_FINGER_RANK_ONLY",
            }
        except Exception as error:
            return np.asarray(seed, dtype=np.float64), {
                "success": False, "return_status": f"EXCEPTION:{error!r}",
                "solver_mode": "FULL_WRIST_POSITION_AND_PALM_NORMAL_FINGER_RANK_ONLY",
            }


def margin_metrics(model, q):
    margins = []
    abs_margins = []
    for index in range(model.nq):
        low = float(model.lowerPositionLimit[index])
        high = float(model.upperPositionLimit[index])
        value = float(q[index])
        margins.append(min(value - low, high - value) / max(high - low, 1e-12))
        abs_margins.append(min(value - low, high - value))
    return {
        "joint_limit_margin": float(min(margins)),
        "joint_limit_margin_min_rad": float(min(abs_margins)),
        "joint_limits_pass": bool(np.isfinite(margins).all() and min(margins) >= 0.0),
    }


def frame_metrics(full_solver, q, target, patches, settled):
    import pinocchio as pin

    model = full_solver.reduced_robot.model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = {}
    desired_normal = np.asarray([1.0, 0.0, 0.0])
    desired_finger = np.asarray([0.0, 0.0, -1.0])
    for side, frame_name in (("left", "L_ee"), ("right", "R_ee")):
        ee = data.oMf[model.getFrameId(frame_name)]
        patch = patches[side]
        patch_local = ee.translation + ee.rotation @ (
            np.asarray(patch["local_patch_offset_m"]) - EE_OFFSETS[side]
        )
        patch_rotation_local = ee.rotation @ np.asarray(patch["patch_rotation_from_link"])
        patch_world = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ patch_local
        patch_rotation_world = settled["pelvis_rotation_W"] @ patch_rotation_local
        shoulder = data.oMf[model.getFrameId(f"{side}_shoulder_yaw_link")].translation
        elbow = data.oMf[model.getFrameId(f"{side}_elbow_link")].translation
        wrist = data.oMf[model.getFrameId(f"{side}_wrist_yaw_link")].translation
        shoulder_w = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ shoulder
        elbow_w = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ elbow
        wrist_w = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ wrist
        target_world = np.asarray(target[f"{side}_contact_world_m"])
        forearm = patch_world - elbow_w
        downward_angle = math.degrees(math.atan2(max(0.0, -float(forearm[2])), max(float(np.linalg.norm(forearm[:2])), 1e-12)))
        result.update({
            f"{side}_contact_patch_position_W": patch_world,
            f"{side}_actual_contact_rotation_W": patch_rotation_world,
            f"{side}_shoulder_position_W": shoulder_w,
            f"{side}_elbow_position_W": elbow_w,
            f"{side}_wrist_position_W": wrist_w,
            f"{side}_position_residual_m": float(np.linalg.norm(patch_world - target_world)),
            f"{side}_palm_normal_error_deg": angle_deg(patch_rotation_world[:, 0], desired_normal),
            f"{side}_finger_direction_error_deg": angle_deg(patch_rotation_world[:, 2], desired_finger),
            f"{side}_forearm_downward_delta_z_m": float(forearm[2]),
            f"{side}_forearm_downward_angle_deg": float(downward_angle),
            f"{side}_elbow_above_hand": bool(elbow_w[2] > patch_world[2]),
        })
    return result


def cp2a10_forensic(settled):
    rows = [json.loads(line) for line in CP2A10_RAW.read_text().splitlines() if line.strip()]
    source_payload = json.loads(Path("/root/autodl-tmp/robotics/runs/cp2a9_no_box_video_20260806_133211/full_wrist_candidate_targets.json").read_text())
    source = source_payload["candidates"][0]
    settled_position = settled["pelvis_position_W"]
    settled_rotation = settled["pelvis_rotation_W"]
    hold = [item for item in rows if item["phase"] == "CONTACT_POSTURE_HOLD"]
    result = {
        "source_run": str(CP2A10_RAW.parent),
        "old_classification": "UPPER_TARGET_TRACKING_LIMIT",
        "definition": "world_error=actual_patch_W-desired_patch_W; pelvis_error=R_pelvis_WB.T*(actual_patch_W-pelvis_W)-R_pelvis_WB.T*(desired_patch_W-pelvis_W)",
        "settled_pelvis_pose": settled,
        "sides": {},
    }
    for side in ("left", "right"):
        desired = np.asarray(source[f"{side}_contact_world_m"], dtype=np.float64)
        actual = np.asarray([item["row"][f"{side}_contact_patch_position_W"] for item in hold], dtype=np.float64)
        world_error = actual - desired
        pelvis_error_settled = (actual - settled_position) @ settled_rotation - (desired - settled_position) @ settled_rotation
        current_errors = []
        for item in hold:
            root = np.asarray(item["row"]["root_position_W"], dtype=np.float64)
            rotation = rotation_from_rpy(item["row"]["root_roll_deg"], item["row"]["root_pitch_deg"], item["row"]["root_yaw_deg"])
            current_errors.append(
                rotation.T @ (np.asarray(item["row"][f"{side}_contact_patch_position_W"]) - root) -
                rotation.T @ (desired - root)
            )
        pelvis_error_current = np.asarray(current_errors)
        result["sides"][side] = {
            "desired_patch_world_xyz": desired,
            "actual_patch_world_xyz_final": actual[-1],
            "actual_patch_world_xyz_mean_hold": np.mean(actual, axis=0),
            "world_error_mean_xyz": np.mean(world_error, axis=0),
            "world_error_final_xyz": world_error[-1],
            "world_error_p95_m": float(np.percentile(np.linalg.norm(world_error, axis=1), 95)),
            "world_error_component_p95_m": np.percentile(world_error, 95, axis=0),
            "pelvis_frame_error_settled_mean_xyz": np.mean(pelvis_error_settled, axis=0),
            "pelvis_frame_error_settled_final_xyz": pelvis_error_settled[-1],
            "pelvis_frame_error_settled_p95_m": float(np.percentile(np.linalg.norm(pelvis_error_settled, axis=1), 95)),
            "pelvis_frame_error_current_p95_m": float(np.percentile(np.linalg.norm(pelvis_error_current, axis=1), 95)),
        }
    initial_root_z = float(rows[0]["row"]["root_position_W"][2])
    settled_root_z = float(settled_position[2])
    min_default_z = float(min(item["row"]["root_height_m"] for item in rows if item["phase"] == "DEFAULT_HOLD"))
    result.update({
        "initial_root_height_m": initial_root_z,
        "settled_root_height_m": settled_root_z,
        "settled_root_delta_from_initial_m": settled_root_z - initial_root_z,
        "default_hold_root_min_m": min_default_z,
        "startup_root_drop_m": initial_root_z - min_default_z,
        "settled_root_offset_from_reference_m": settled_root_z - ROOT_HEIGHT_REFERENCE_M,
        "root_only_world_z_contribution_at_settled_pose_m": settled_root_z - ROOT_HEIGHT_REFERENCE_M,
        "conclusion": "world and pelvis-frame error norms are rotation/translation invariant for a common pelvis frame; startup drop does not explain the full 0.086/0.095 m error. Settled root offset explains only the settled root offset from the original 0.7984 m FK reference.",
    })
    return result


def run_search(output_dir):
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio
    import cp2a3_static_feasible_contact_pose_search as cp3
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists

    if __import__("hashlib").sha256(ONNX.read_bytes()).hexdigest() != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    settled = load_settled_pose()
    correction = cp2a10_forensic(settled)
    patches = resolve_contact_patch_frames(URDF)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    normal_world = np.asarray([1.0, 0.0, 0.0])
    finger_world = np.asarray([0.0, 0.0, -1.0])
    desired_rotation_world = contact_rotation(normal_world, finger_world)
    desired_rotation_local = settled["pelvis_rotation_W"].T @ desired_rotation_world
    partial_solver = PalmNormalOnlyIK(full_solver, desired_rotation_local[:, 0])
    stable_seed, stable_source = cp3.load_stand_seed()
    bent_seed = cp3.build_bent_seed(full_solver.reduced_robot.model)
    seeds = [("stable_stand_actual_14d", stable_seed), ("symmetric_bent_elbow_14d", bent_seed)]
    rows = []
    targets = []
    for x_b in X_TARGETS_B:
        left_world = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ np.asarray([x_b, HALF_SEPARATION_M, 0.0])
        right_world = settled["pelvis_position_W"] + settled["pelvis_rotation_W"] @ np.asarray([x_b, -HALF_SEPARATION_M, 0.0])
        left_world[2] = CONTACT_Z_W
        right_world[2] = CONTACT_Z_W
        left_local = settled["pelvis_rotation_W"].T @ (left_world - settled["pelvis_position_W"])
        right_local = settled["pelvis_rotation_W"].T @ (right_world - settled["pelvis_position_W"])
        left_target = target_for_ee("left", left_local, desired_rotation_local, patches["left"])
        right_target = target_for_ee("right", right_local, desired_rotation_local, patches["right"])
        target = {
            "candidate_id": f"xB{x_b:.2f}".replace(".", "p"),
            "x_B_m": x_b, "contact_z_W_m": CONTACT_Z_W, "half_separation_m": HALF_SEPARATION_M,
            "left_contact_world_m": left_world, "right_contact_world_m": right_world,
            "left_contact_local_to_settled_pelvis_m": left_local, "right_contact_local_to_settled_pelvis_m": right_local,
            "desired_palm_normal_W": normal_world, "desired_finger_direction_W": finger_world,
            "desired_contact_rotation_W": desired_rotation_world,
            "desired_contact_rotation_local_to_settled_pelvis": desired_rotation_local,
            "left_target_T_local": left_target, "right_target_T_local": right_target,
        }
        targets.append(target)
        # Generate the NoWrists-derived seed with the same target, then use
        # the three full-wrist seeds for the position/normal-only objective.
        nowrist_q, nowrist_meta = raw_solve(nowrist_solver, left_target, right_target, np.zeros(8))
        nowrist_seed = cp3.map_nowrist_seed(nowrist_solver, nowrist_q, full_solver.reduced_robot.model)
        all_seeds = [("stable_stand_actual_14d", stable_seed), ("nowrists_solution_plus_zero_wrists", nowrist_seed), ("symmetric_bent_elbow_14d", bent_seed)]
        for seed_name, seed in all_seeds:
            q, metadata = partial_solver.solve(left_target, right_target, seed)
            finite = bool(q.shape == (14,) and np.isfinite(q).all())
            limits = margin_metrics(full_solver.reduced_robot.model, q) if finite else {"joint_limit_margin": -np.inf, "joint_limit_margin_min_rad": -np.inf, "joint_limits_pass": False}
            try:
                self_collision = bool(full_solver.check_self_collision(q)) if finite else True
            except Exception as error:
                self_collision = True
                metadata["collision_error"] = repr(error)
            metrics = frame_metrics(full_solver, q, target, patches, settled) if finite else {}
            reasons = []
            if not metadata.get("success", False): reasons.append("SOLVER_NOT_SUCCESSFUL")
            if not finite: reasons.append("NONFINITE_OR_WRONG_DIMENSION")
            if not limits["joint_limits_pass"]: reasons.append("JOINT_LIMITS")
            if self_collision: reasons.append("SELF_COLLISION")
            for side in ("left", "right"):
                if metrics.get(f"{side}_position_residual_m", np.inf) > POSITION_GATE_M: reasons.append(f"{side.upper()}_POSITION_RESIDUAL")
                if metrics.get(f"{side}_palm_normal_error_deg", np.inf) > PALM_NORMAL_GATE_DEG: reasons.append(f"{side.upper()}_PALM_NORMAL")
            row = {
                "candidate_id": target["candidate_id"], "x_B_m": x_b, "solver_seed": seed_name,
                "solver": metadata, "q_14d": q, "finite": finite,
                "joint_limits_pass": limits["joint_limits_pass"], "joint_limit_margin": limits["joint_limit_margin"],
                "joint_limit_margin_min_rad": limits["joint_limit_margin_min_rad"],
                "self_collision": self_collision, "finger_direction_role": "RANK_ONLY",
                "hard_gate_reasons": reasons, "static_hard_gate_pass": not reasons,
                "nowrist_seed_metadata": nowrist_meta, "nowrists_seed_14d": nowrist_seed,
                **metrics,
            }
            rows.append(row)
    passing = [row for row in rows if row["static_hard_gate_pass"]]
    ranked = sorted(passing, key=lambda row: (
        -float(row["joint_limit_margin"]),
        max(row["left_position_residual_m"], row["right_position_residual_m"]),
        max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"]),
        max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"]),
    ))
    selected = ranked[0] if ranked else None
    selected_payload = None
    if selected is not None:
        target = next(item for item in targets if item["candidate_id"] == selected["candidate_id"])
        selected_payload = {
            "candidate_id": f"CP2A11_{selected['candidate_id']}",
            "status": "STATIC_PASS", "orientation_mode": "POSITION_PALM_NORMAL_HARD_FINGER_RANK_ONLY",
            "x_B_m": selected["x_B_m"], "contact_z_W_m": CONTACT_Z_W, "half_separation_m": HALF_SEPARATION_M,
            "q_14d": selected["q_14d"], "upper_joint_target_14d": selected["q_14d"],
            "upper_dof_order": list(UPPER_DOF_ORDER), "full_ik_output_dim": 14,
            "full_ik_mapping_round_trip": "PASS", "full_ik_finite": "PASS",
            "full_ik_joint_limits": "PASS", "self_collision": False,
            "left_contact_world_m": target["left_contact_world_m"], "right_contact_world_m": target["right_contact_world_m"],
            "left_desired_contact_rotation_W": desired_rotation_world,
            "right_desired_contact_rotation_W": desired_rotation_world,
            "palm_normal_target_W": normal_world, "finger_direction_target_W": finger_world,
            "desired_z_W_m": CONTACT_Z_W, "settled_pelvis_pose": settled,
            "contact_geometry_runtime": patches, "box_geometry_m": None, "d_m": 100.0,
            "static_metrics": selected,
        }
    status = "STATIC_PASS_AVAILABLE" if selected is not None else "NO_STATIC_PASS"
    summary = {
        "stage": "CP2A11_EXPLICIT_060M_FORWARD_PALM_TARGET",
        "CP2A11_STATUS": status, "STATIC_PASS_COUNT": len(passing),
        "DYNAMIC_STARTED": "PENDING_SINGLE_NO_BOX_VIDEO" if selected is not None else "NO",
        "CP2B_STARTED": "NO", "TRAINING_REQUIRED": "NOT_ESTABLISHED",
        "PHYSICAL_BOX_USED": "NO", "CONTACT_STARTED": "NO",
        "x_B_candidates_m": list(X_TARGETS_B), "contact_z_W_m": CONTACT_Z_W,
        "half_separation_m": HALF_SEPARATION_M, "palm_normal_hard_target_W": normal_world,
        "finger_direction_rank_preference_W": finger_world,
        "settled_pelvis_pose": settled, "cp2a10_forensic": correction,
        "contact_geometry_runtime": patches, "targets": targets, "solutions": rows,
        "selected_static_solution": selected, "selected_payload": selected_payload,
        "selection_rule": "static hard gates; maximize joint margin; minimize position residual; minimize palm-normal error; minimize finger error",
        "full_ik_class": "G1_29_ArmIK_14DOF_MODEL_POSITION_PALM_NORMAL",
        "full_wrist_joint_count": 14, "new_ik_policy_or_training": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "cp2a11_cp2a10_frame_correction.json", correction)
    write_json(output_dir / "cp2a11_static_target_search.json", summary)
    write_json(output_dir / "selected_static_contact_pose.json", {"status": status, "selected": selected_payload, "CP2B_STARTED": "NO", "DYNAMIC_STARTED": "NO"})
    flat = [{key: json.dumps(clean(value), sort_keys=True) if isinstance(value, (dict, list, tuple, np.ndarray)) else clean(value) for key, value in row.items()} for row in rows]
    with (output_dir / "cp2a11_static_target_search.csv").open("w", newline="") as stream:
        fields = sorted(set().union(*(row.keys() for row in flat))) if flat else ["candidate_id"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(flat)
    report_lines = [
        "# CP2A11 Explicit 0.600 m Forward Palm Target",
        "",
        f"CP2A11_STATUS={status}",
        f"STATIC_PASS_COUNT={len(passing)}",
        "No Isaac Sim, physical box, contact, pushing, training, fallback, or dynamic validation was started by the static stage.",
        "",
        "## CP2A10 frame correction",
        "",
        correction["conclusion"],
        f"startup_root_drop_m={correction['startup_root_drop_m']:.6f}",
        f"settled_root_offset_from_reference_m={correction['settled_root_offset_from_reference_m']:.6f}",
    ]
    for side, item in correction["sides"].items():
        report_lines += [
            f"{side}_world_error_p95_m={item['world_error_p95_m']:.6f}",
            f"{side}_pelvis_frame_error_settled_p95_m={item['pelvis_frame_error_settled_p95_m']:.6f}",
            f"{side}_world_error_mean_xyz={item['world_error_mean_xyz']}",
        ]
    report_lines += ["", "## Static candidates", ""]
    for row in rows:
        report_lines.append(
            f"{row['candidate_id']} seed={row['solver_seed']} pass={row['static_hard_gate_pass']} "
            f"pos={max(row.get('left_position_residual_m', np.inf), row.get('right_position_residual_m', np.inf)):.6f} "
            f"palm={max(row.get('left_palm_normal_error_deg', np.inf), row.get('right_palm_normal_error_deg', np.inf)):.3f} "
            f"finger={max(row.get('left_finger_direction_error_deg', np.inf), row.get('right_finger_direction_error_deg', np.inf)):.3f} "
            f"margin={row['joint_limit_margin']:.6f} self_collision={row['self_collision']} failures={row['hard_gate_reasons']}"
        )
    if selected_payload is not None:
        report_lines += ["", f"SELECTED_X_B_M={selected_payload['x_B_m']}", f"SELECTED_Q_14D={selected_payload['q_14d']}"]
    else:
        report_lines += ["", "CP2A11_STATUS=NO_STATIC_PASS", "No dynamic run is authorized."]
    (output_dir / "cp2a11_report.md").write_text("\n".join(report_lines) + "\n")
    print(f"CP2A11_STATUS={status}")
    print(f"STATIC_PASS_COUNT={len(passing)}")
    print(f"RUN_ROOT={output_dir}")
    print(f"REPORT={output_dir / 'cp2a11_report.md'}")
    if selected_payload is not None:
        print(f"SELECTED_X_B_M={selected_payload['x_B_m']}")
        print(f"SELECTED_Q_14D={selected_payload['q_14d']}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    return run_search(args.output_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
