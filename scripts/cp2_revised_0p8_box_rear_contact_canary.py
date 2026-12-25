#!/usr/bin/env python3
"""CP2 revised rear-contact qualification on the trusted Isaac Lab port.

The first phase is a no-box reach sweep.  A real dynamic box is constructed
only after a candidate passes every CP2A1 gate.  The policy is the pinned
official ONNX reference evaluator and the observation builder is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from datetime import datetime, timezone

import hppfcl
import numpy as np
import pinocchio as pin

REPO = Path(__file__).resolve().parents[1]
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
FROZEN_USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
EXPECTED_USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"

BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
CANDIDATES = (
    ("A1_d0p35_z0p62_s0p17", 0.35, 0.62, 0.17),
    ("A2_d0p35_z0p66_s0p17", 0.35, 0.66, 0.17),
    ("A3_d0p35_z0p70_s0p17", 0.35, 0.70, 0.17),
    ("A4_d0p40_z0p62_s0p17", 0.40, 0.62, 0.17),
    ("A5_d0p40_z0p66_s0p17", 0.40, 0.66, 0.17),
    ("A6_d0p40_z0p70_s0p17", 0.40, 0.70, 0.17),
)
DEFAULT_HOLD_S = 1.5
TRANSITION_S = 2.0
CONTACT_HOLD_S = 4.0
CP2A_DURATION_S = DEFAULT_HOLD_S + TRANSITION_S + CONTACT_HOLD_S
DT = 0.005
DECIMATION = 4
VIDEO_FPS = 40.0
LEFT_FRAME = "left_rubber_hand"
RIGHT_FRAME = "right_rubber_hand"
ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
CONTACT_GEOMETRY = {
    "LEFT_CONTACT_BODY_NAME": LEFT_FRAME,
    "RIGHT_CONTACT_BODY_NAME": RIGHT_FRAME,
    "LEFT_CONTACT_PATCH_OFFSET": [0.06591466, -0.01462729, 0.01021049],
    "RIGHT_CONTACT_PATCH_OFFSET": [0.06591404, 0.01462729, 0.01021049],
    "LEFT_FIST_FORWARD_AXIS": "+X",
    "RIGHT_FIST_FORWARD_AXIS": "+X",
    "CONTACT_PATCH_NORMAL_BOX_FRAME": "+xO",
    "source": str(URDF),
    "mesh_bounds_left_link_frame_m": [[0.0, -0.04790610, -0.04302890], [0.13182935, 0.01865148, 0.06344990]],
    "mesh_bounds_right_link_frame_m": [[0.0, -0.01865148, -0.04302892], [0.13182810, 0.04790606, 0.06344990]],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def heartbeat(path: Path, phase: str, **fields) -> None:
    atomic_json(path, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "phase": phase, **fields})


def values(value: np.ndarray | list | tuple) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def rpy_wxyz(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, q)
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def quat_rotate_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    qv = np.asarray([x, y, z], dtype=np.float64)
    return v * (2 * w * w - 1) - 2 * w * np.cross(qv, v) + 2 * qv * np.dot(qv, v)


def orientation_error_deg(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    return math.degrees(2 * math.acos(float(np.clip(abs(q[0]), 0, 1))))


def transform(translation: np.ndarray, rotation: np.ndarray | None = None) -> list[list[float]]:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.eye(3) if rotation is None else rotation
    matrix[:3, 3] = translation
    return matrix.tolist()


def initial_q(model: pin.Model, default: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    q = pin.neutral(model)
    q[:3] = [0, 0, 0.8]
    q[3:7] = [0, 0, 0, 1]
    for name, value in zip(names, default):
        jid = model.getJointId(name)
        q[model.joints[jid].idx_q] = float(value)
    return q


def solve_two_hand_ik(model: pin.Model, q: np.ndarray, left_target: np.ndarray, right_target: np.ndarray,
                      iterations: int = 320, damping: float = 1e-4, step_limit: float = 0.08) -> tuple[np.ndarray, float, int]:
    data = model.createData()
    frame_ids = [model.getFrameId(LEFT_FRAME), model.getFrameId(RIGHT_FRAME)]
    velocity_indices = [model.joints[model.getJointId(name)].idx_v for name in ARM_JOINTS]
    q_indices = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINTS]
    residual = float("inf")
    for iteration in range(iterations):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        errors, blocks = [], []
        for frame_id, target in zip(frame_ids, (left_target, right_target)):
            errors.append(target - data.oMf[frame_id].translation)
            jacobian = pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            blocks.append(jacobian[:3, velocity_indices])
        residual = float(max(np.linalg.norm(errors[0]), np.linalg.norm(errors[1])))
        if residual < 0.001:
            return q, residual, iteration + 1
        jacobian = np.vstack(blocks)
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), np.concatenate(errors))
        delta = np.clip(delta, -step_limit, step_limit)
        for qi, change in zip(q_indices, delta):
            q[qi] = np.clip(q[qi] + change, model.lowerPositionLimit[qi] + 1e-5, model.upperPositionLimit[qi] - 1e-5)
    return q, residual, iterations


def collision_pairs(model: pin.Model, geometry_model: pin.GeometryModel, q: np.ndarray) -> set[tuple[str, str]]:
    data, geometry_data = model.createData(), pin.GeometryData(geometry_model)
    pin.computeCollisions(model, data, geometry_model, geometry_data, q, False)
    result = set()
    for index, pair in enumerate(geometry_model.collisionPairs):
        if geometry_data.collisionResults[index].isCollision():
            names = sorted((geometry_model.geometryObjects[pair.first].name, geometry_model.geometryObjects[pair.second].name))
            result.add((names[0], names[1]))
    return result


def box_overlap_names(model: pin.Model, geometry_model: pin.GeometryModel, q: np.ndarray, center: np.ndarray) -> list[str]:
    data, geometry_data = model.createData(), pin.GeometryData(geometry_model)
    pin.forwardKinematics(model, data, q)
    pin.updateGeometryPlacements(model, data, geometry_model, geometry_data, q)
    box = hppfcl.Box(*BOX_DIMS.tolist())
    box_tf = hppfcl.Transform3f(np.eye(3), center)
    names = []
    for index, geometry in enumerate(geometry_model.geometryObjects):
        if "rubber_hand" in geometry.name:
            continue
        robot_tf = hppfcl.Transform3f(geometry_data.oMg[index].rotation, geometry_data.oMg[index].translation)
        request, result = hppfcl.CollisionRequest(), hppfcl.CollisionResult()
        hppfcl.collide(geometry.geometry, robot_tf, box, box_tf, request, result)
        if result.isCollision():
            names.append(geometry.name)
    return names


def build_candidates(default: np.ndarray, names: tuple[str, ...]) -> tuple[list[dict], dict]:
    model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
    geometry_model = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)])
    geometry_model.addAllCollisionPairs()
    baseline_q = initial_q(model, default, names)
    baseline_pairs = collision_pairs(model, geometry_model, baseline_q)
    left_offset = np.asarray(CONTACT_GEOMETRY["LEFT_CONTACT_PATCH_OFFSET"])
    right_offset = np.asarray(CONTACT_GEOMETRY["RIGHT_CONTACT_PATCH_OFFSET"])
    pelvis_id = model.getFrameId("pelvis")
    pin.forwardKinematics(model, model.createData(), baseline_q)
    rows = []
    for candidate_id, d, z, separation in CANDIDATES:
        left_patch = np.asarray([d, separation, z], dtype=np.float64)
        right_patch = np.asarray([d, -separation, z], dtype=np.float64)
        pre_left, pre_right = left_patch - [0.06, 0, 0], right_patch - [0.06, 0, 0]
        q, residual, iterations = solve_two_hand_ik(model, baseline_q.copy(), left_patch - left_offset, right_patch - right_offset)
        q_pre, pre_residual, pre_iterations = solve_two_hand_ik(model, baseline_q.copy(), pre_left - left_offset, pre_right - right_offset)
        pairs = sorted(collision_pairs(model, geometry_model, q) - baseline_pairs)
        overlaps = box_overlap_names(model, geometry_model, q, np.asarray([d + 0.60, 0, 0.40]))
        upper = np.asarray([q[model.joints[model.getJointId(name)].idx_q] for name in names[15:]], dtype=np.float32)
        upper_pre = np.asarray([q_pre[model.joints[model.getJointId(name)].idx_q] for name in names[15:]], dtype=np.float32)
        data = model.createData(); pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
        pelvis = data.oMf[pelvis_id]
        t_world_root = transform(np.asarray([0, 0, 0.8]))
        t_world_pelvis = transform(pelvis.translation, pelvis.rotation)
        row = {
            "candidate_id": candidate_id, "template": "REAR_CENTER_BIMANUAL", "d_m": d, "z_m": z,
            "half_separation_m": separation, "box_dimensions_m": values(BOX_DIMS),
            "box_center_world_m": [d + 0.60, 0, 0.40], "box_rear_face_world_x_m": d,
            "left_contact_O_m": [-0.60, separation, 0.26], "right_contact_O_m": [-0.60, -separation, 0.26],
            "left_precontact_O_m": [-0.66, separation, 0.26], "right_precontact_O_m": [-0.66, -separation, 0.26],
            "left_contact_world_m": values(left_patch), "right_contact_world_m": values(right_patch),
            "left_precontact_world_m": values(pre_left), "right_precontact_world_m": values(pre_right),
            "left_contact_orientation_wxyz": [1, 0, 0, 0], "right_contact_orientation_wxyz": [1, 0, 0, 0],
            "left_synthetic_ee_world_m": values(left_patch - left_offset), "right_synthetic_ee_world_m": values(right_patch - right_offset),
            "left_precontact_synthetic_ee_world_m": values(pre_left - left_offset), "right_precontact_synthetic_ee_world_m": values(pre_right - right_offset),
            "left_ik_target_world_m": values(left_patch - left_offset), "right_ik_target_world_m": values(right_patch - right_offset),
            "upper_goal_target_14d": values(upper), "upper_precontact_target_14d": values(upper_pre), "ik_position_residual_max_m": residual,
            "precontact_ik_position_residual_max_m": pre_residual, "ik_iterations": iterations, "precontact_ik_iterations": pre_iterations,
            "static_new_self_collision_pairs": [list(p) for p in pairs], "static_non_hand_box_overlap_names": overlaps,
            "static_pass": bool(residual <= 0.05 and not pairs and not overlaps),
            "T_W_O": transform(np.asarray([d + 0.60, 0, 0.40])), "T_W_robot_root": t_world_root,
            "T_W_pelvis": t_world_pelvis, "T_W_IKroot": t_world_pelvis,
            "T_contactpatch_syntheticEE_left": transform(-left_offset), "T_contactpatch_syntheticEE_right": transform(-right_offset),
            "left_contact_W": transform(left_patch), "right_contact_W": transform(right_patch),
            "left_synthetic_EE_W": transform(left_patch - left_offset), "right_synthetic_EE_W": transform(right_patch - right_offset),
            "left_IK_target_W": transform(left_patch - left_offset), "right_IK_target_W": transform(right_patch - right_offset),
        }
        rows.append(row)
    return rows, {"baseline_collision_pairs": [list(p) for p in sorted(baseline_pairs)], "collision_geometry_count": len(geometry_model.geometryObjects)}


def percentile(data: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(data, dtype=np.float64), q)) if data else float("nan")


def marker(stage, path: str, point: np.ndarray, Gf, UsdGeom) -> None:
    prim = stage.GetPrimAtPath(path)
    if prim:
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if ops:
            ops[0].Set(Gf.Vec3f(*map(float, point)))


def create_visuals(stage, sim_utils, Gf, UsdGeom, row: dict) -> None:
    for path in ("/World/CP2A_RevisedVirtualBox", "/World/CP2A_RevisedTarget_left", "/World/CP2A_RevisedTarget_right"):
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, "/World/CP2A_RevisedVirtualBox")
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim()); xf.AddTranslateOp().Set(Gf.Vec3f(*row["box_center_world_m"])); xf.AddScaleOp().Set(Gf.Vec3f(*BOX_DIMS))
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.16, 0.42, 0.82)]); cube.CreateDisplayOpacityAttr([0.22])
    for side, point, color in (("left", row["left_contact_world_m"], (0.95, 0.25, 0.15)), ("right", row["right_contact_world_m"], (0.15, 0.95, 0.25))):
        cfg = sim_utils.SphereCfg(radius=0.035, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        cfg.func(f"/World/CP2A_RevisedTarget_{side}", cfg, translation=tuple(point))


def common_row(robot, left_hand_index, right_hand_index, left_offset, right_offset, target_left, target_right,
               q_ref, target_official, all_contacts, illegal_indices, upper_contact_indices, effort_isaac,
               step, phase, candidate_id, torch, np_mod, termination_reason, runtime_self_collision, box_center):
    root_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
    root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
    roll, pitch, yaw = rpy_wxyz(root_quat)
    root_lin = robot.data.root_lin_vel_b[0].detach().cpu().numpy().astype(np.float64)
    root_ang = robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float64)
    lp = robot.data.body_pos_w[0, left_hand_index].detach().cpu().numpy().astype(np.float64)
    rp = robot.data.body_pos_w[0, right_hand_index].detach().cpu().numpy().astype(np.float64)
    lq = robot.data.body_quat_w[0, left_hand_index].detach().cpu().numpy().astype(np.float64)
    rq = robot.data.body_quat_w[0, right_hand_index].detach().cpu().numpy().astype(np.float64)
    left_actual, right_actual = lp + quat_rotate_wxyz(lq, left_offset), rp + quat_rotate_wxyz(rq, right_offset)
    q_isaac = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)
    q_official = q_isaac[np_mod.asarray(robot._cp2_official_to_isaac)] if hasattr(robot, "_cp2_official_to_isaac") else q_isaac
    torque = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
    limits = robot.data.joint_pos_limits[0].detach().cpu().numpy().astype(np.float64)
    margin = np.minimum(q_isaac - limits[:, 0], limits[:, 1] - q_isaac) / np.maximum(limits[:, 1] - limits[:, 0], 1e-9)
    ratio = np.abs(torque) / np.maximum(effort_isaac, 1e-6)
    illegal_force = float(torch.linalg.vector_norm(all_contacts.data.net_forces_w[0, illegal_indices], dim=-1).max().item()) if illegal_indices else 0.0
    upper_force = float(torch.linalg.vector_norm(all_contacts.data.net_forces_w[0, upper_contact_indices], dim=-1).max().item()) if upper_contact_indices else 0.0
    body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
    inside = ((body_pos[:, 0] >= box_center[0] - BOX_DIMS[0] / 2) & (body_pos[:, 0] <= box_center[0] + BOX_DIMS[0] / 2) &
              (body_pos[:, 1] >= -BOX_DIMS[1] / 2) & (body_pos[:, 1] <= BOX_DIMS[1] / 2) & (body_pos[:, 2] >= 0) & (body_pos[:, 2] <= BOX_DIMS[2]))
    names = tuple(robot.body_names)
    non_hand = [name for i, name in enumerate(names) if inside[i] and "rubber_hand" not in name]
    finite = all(np_mod.isfinite(v).all() for v in (root_pos, root_quat, root_lin, root_ang, left_actual, right_actual, q_ref, target_official, q_isaac, torque))
    return {"candidate_id": candidate_id, "step": step, "time_s": (step + 1) * DT, "phase": phase,
            "root_position_w_m": values(root_pos), "root_height_m": float(root_pos[2]), "root_roll_rad": roll,
            "root_pitch_rad": pitch, "root_yaw_rad": yaw, "actual_vx": float(root_lin[0]), "actual_vy": float(root_lin[1]),
            "actual_wz": float(root_ang[2]), "left_contact_patch_actual_world_m": values(left_actual),
            "right_contact_patch_actual_world_m": values(right_actual), "left_contact_patch_target_world_m": values(target_left),
            "right_contact_patch_target_world_m": values(target_right), "left_synthetic_ee_actual_world_m": values(lp),
            "right_synthetic_ee_actual_world_m": values(rp), "left_position_error_m": float(np.linalg.norm(left_actual - target_left)),
            "right_position_error_m": float(np.linalg.norm(right_actual - target_right)), "left_orientation_error_deg": orientation_error_deg(lq),
            "right_orientation_error_deg": orientation_error_deg(rq), "upper_joint_actual_values": values(q_official[15:]),
            "upper_joint_target_values": values(q_ref), "upper_applied_target_values": values(target_official[15:]),
            "joint_velocity_max": float(torch.max(torch.abs(robot.data.joint_vel[0])).item()), "torque_max": float(np.max(np.abs(torque))),
            "torque_ratio_max": float(np.max(ratio)), "joint_margin_min": float(np.min(margin)),
            "illegal_contact_force": illegal_force, "upper_body_contact_force": upper_force,
            "runtime_self_collision": bool(runtime_self_collision), "non_hand_virtual_box_overlap_names": non_hand,
            "termination": termination_reason or "", "tensor_finite": finite}


def run_cp2b(sim, robot, camera, stage, torch, cv2, sim_utils, Gf, UsdGeom, policy, default, selected, status_path, heartbeat_path,
             robot_indices, contacts, effort_isaac, limits, left_offset, right_offset, run_root, video_root):
    from isaaclab.assets import RigidObject, RigidObjectCfg
    d = float(selected["d_m"]); box_path = "/World/envs/env_0/Box"
    for path in ("/World/CP2A_RevisedVirtualBox", "/World/CP2A_RevisedTarget_left", "/World/CP2A_RevisedTarget_right"):
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    cfg = RigidObjectCfg(prim_path=box_path, spawn=sim_utils.CuboidCfg(
        size=tuple(BOX_DIMS), rigid_props=sim_utils.RigidBodyPropertiesCfg(), mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.60, dynamic_friction=0.50, restitution=0.0, friction_combine_mode="average"),
        activate_contact_sensors=True), init_state=RigidObjectCfg.InitialStateCfg(pos=(d + 0.60, 0, 0.40), rot=(1, 0, 0, 0)))
    box = RigidObject(cfg); sim.reset(); robot.reset(); box.reset(); camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device=sim.device), torch.tensor([[0.0, 0.0, 0.65]], device=sim.device))
    left_sensor, right_sensor = contacts
    start = np.asarray(selected["left_contact_world_m"], dtype=np.float64); goal = start.copy(); pre = start.copy(); pre[0] -= 0.06
    target_start, target_pre, target_goal = default[15:].copy(), np.asarray(selected["upper_precontact_target_14d"], dtype=np.float32), np.asarray(selected["upper_goal_target_14d"], dtype=np.float32)
    writer = cv2.VideoWriter(str(video_root / "rear_attach_only_0p8_box.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
    rows, forces = [], []; both_since = None; single_since = None; termination = None; total = int(round((1.5 + 2 + 2 + 6.5 + 3) / DT)); previous = np.zeros(29, dtype=np.float32); history = __import__("falcon_g1.cp1_policy", fromlist=["ObservationHistory"]).ObservationHistory.zeros(); first_image = middle_image = onset_image = last_image = None
    for step in range(total):
        t = step * DT
        if t < 1.5: phase, q_ref = "DEFAULT_HOLD", target_start
        elif t < 3.5: phase, q_ref = "MOVE_TO_PRECONTACT", target_start + (target_pre - target_start) * (3 * ((t - 1.5) / 2) ** 2 - 2 * ((t - 1.5) / 2) ** 3)
        elif t < 5.5: phase, q_ref = "PRECONTACT_HOLD", target_pre
        elif t < 12.0: phase = "APPROACH"; alpha = min(1.0, (t - 5.5) / 6.0); q_ref = target_pre + (target_goal - target_pre) * alpha
        else: phase, q_ref = "DUAL_CONTACT_HOLD", target_goal
        if step % DECIMATION == 0:
            from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, JOINT_POS_LOWER, JOINT_POS_UPPER, ISAACLAB_TO_OFFICIAL, build_frame
            q_off = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); dq_off = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
            fields = {"actions": previous, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy(), "command_ang_vel": np.zeros(1, np.float32), "command_base_height": np.asarray([.75], np.float32), "command_lin_vel": np.zeros(2, np.float32), "command_stand": np.zeros(1, np.float32), "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_off - DEFAULT_JOINT_POS, "dof_vel": dq_off, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy(), "ref_upper_dof_pos": q_ref.copy()}
            previous = policy(history.push(build_frame(fields)))[0]; target = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous, JOINT_POS_LOWER, JOINT_POS_UPPER); target[15:] = np.clip(q_ref + ACTION_SCALE * previous[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:]); target_isaac = target[np.asarray(robot_indices["official_to_isaac"])]
        robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); dt = sim.get_physics_dt(); robot.update(dt); box.update(dt); left_sensor.update(dt); right_sensor.update(dt); camera.update(dt)
        lf = float(torch.linalg.vector_norm(left_sensor.data.net_forces_w[0]).item()); rf = float(torch.linalg.vector_norm(right_sensor.data.net_forces_w[0]).item()); dual = lf > 1.0 and rf > 1.0
        if dual and both_since is None: both_since = t
        if (lf > 1.0) != (rf > 1.0):
            single_since = t if single_since is None else single_since
        else:
            single_since = None
        if single_since is not None and t - single_since > 2.0 and not dual: termination = termination or "ONE_HAND_OVER_2S_WITHOUT_DUAL_CONTACT"
        if lf > 40 or rf > 40: termination = "HAND_NET_FORCE_OVER_40N"
        box_state = box.data.root_state_w[0].detach().cpu().numpy(); displacement = float(np.linalg.norm(box_state[:3] - np.asarray([d + .60, 0, .40])))
        yaw = abs(float(rpy_wxyz(box_state[3:7])[2])); root_h = float(robot.data.root_pos_w[0, 2].item())
        if displacement > .05: termination = termination or "BOX_DISPLACEMENT_OVER_0P05M"
        if yaw > math.radians(5): termination = termination or "BOX_YAW_OVER_5DEG"
        if root_h < .60: termination = termination or "ROOT_HEIGHT_BELOW_0P60"
        torque_ratio = float(np.max(np.abs(robot.data.applied_torque[0].detach().cpu().numpy()) / np.maximum(effort_isaac, 1e-6)))
        if torque_ratio >= 1.0: termination = termination or "TORQUE_RATIO_GE_1"
        if not np.isfinite(box_state).all(): termination = termination or "NONFINITE_BOX_STATE"
        rows.append({"time_s": (step + 1) * DT, "phase": phase, "left_force_N": lf, "right_force_N": rf, "dual_contact": dual, "box_position_w_m": values(box_state[:3]), "box_displacement_m": displacement, "box_yaw_abs_deg": math.degrees(yaw), "root_height_m": root_h, "target_upper_14d": values(q_ref), "actual_upper_14d": values(robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(robot_indices["isaac_to_official"])[15:]]), "torque_ratio_max": torque_ratio})
        if step % 5 == 0:
            image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR); cv2.putText(image, f"CP2B {phase} dual={int(dual)} force={lf:.1f}/{rf:.1f}N", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1); writer.write(image); last_image = image.copy(); first_image = image.copy() if first_image is None else first_image; middle_image = image.copy() if step >= total // 2 and middle_image is None else middle_image; onset_image = image.copy() if dual and onset_image is None else onset_image
        if termination: break
        if both_since is not None and t - both_since >= 3.0: break
        if step % 100 == 0: heartbeat(heartbeat_path, "CP2B_RUNTIME", phase=phase, step=step)
    writer.release()
    first_image = first_image if first_image is not None else last_image; middle_image = middle_image if middle_image is not None else last_image; onset_image = onset_image if onset_image is not None else last_image; last_image = last_image if last_image is not None else first_image
    for label, image in (("first", first_image), ("precontact", middle_image), ("onset", onset_image), ("last", last_image)):
        if image is not None:
            cv2.imwrite(str(video_root / f"rear_attach_only_0p8_box_{label}.png"), image)
    hold = [r for r in rows if r["phase"] == "DUAL_CONTACT_HOLD"]
    passed = bool(hold) and all(r["dual_contact"] for r in hold) and max(r["box_displacement_m"] for r in rows) <= .03 and max(r["box_yaw_abs_deg"] for r in rows) <= 2 and termination is None
    payload = {"status": "PASS" if passed else "FAIL", "selected_candidate": selected["candidate_id"], "termination": termination, "dual_contact_hold_s": max(0.0, len(hold) * DT), "rows": rows, "contact_force_summary": {"left_max_N": max((r["left_force_N"] for r in rows), default=0), "right_max_N": max((r["right_force_N"] for r in rows), default=0)}, "box_motion_summary": {"max_displacement_m": max((r["box_displacement_m"] for r in rows), default=0), "max_yaw_deg": max((r["box_yaw_abs_deg"] for r in rows), default=0)}}
    atomic_json(run_root / "rear_attach_only_0p8_box.json", payload); atomic_json(run_root / "contact_force_summary.json", payload["contact_force_summary"]); atomic_json(run_root / "box_motion_summary.json", payload["box_motion_summary"]); (run_root / "rear_attach_only_0p8_box_timeseries.csv").write_text("time_s,phase,left_force_N,right_force_N,dual_contact,box_displacement_m,box_yaw_abs_deg,root_height_m\n" + "\n".join(",".join(str(r[k]) for k in ("time_s","phase","left_force_N","right_force_N","dual_contact","box_displacement_m","box_yaw_abs_deg","root_height_m")) for r in rows) + "\n")
    atomic_json(video_root / "selected_rear_contact_template.json", {"selected_candidate": selected["candidate_id"], "CP2B_STATUS": payload["status"]}); return payload


def run(args: argparse.Namespace) -> int:
    run_root, video_root = args.run_root.resolve(), args.video_root.resolve(); run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    status_path, heartbeat_path = args.status_path.resolve(), args.heartbeat_path.resolve()
    state = {"STATUS": "RUNNING", "BASELINE": "CP1_STANDALONE_GROUNDED_FALCON_PORT", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX", "ONNX_LOADED": "NO", "RUNTIME_ONNX_SESSION_CREATED": "NO", "CURRENT_STAGE": "STATIC_CANDIDATE_PREFLIGHT", "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root), "PID": os.getpid(), "CP2A1_STATUS": "RUNNING", "CP2B_STATUS": "NOT_AUTHORIZED", "PUSHING_STARTED": "NO", "TRAINING_STARTED": "NO", "BOX_GEOMETRY_M": values(BOX_DIMS), "CANDIDATE_COUNT": 6}
    atomic_json(status_path, state); heartbeat(heartbeat_path, "STATIC_CANDIDATE_PREFLIGHT")
    if sha256(ONNX) != EXPECTED_ONNX_SHA: raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    if sha256(FROZEN_USD) != EXPECTED_USD_SHA: raise RuntimeError("FROZEN_G1_USD_SHA_MISMATCH")
    upper_payload = json.loads(args.upper_target_values.read_text());
    from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, build_frame
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
    default_upper = np.asarray(upper_payload["official_default_upper_joint_target"], dtype=np.float32)
    if default_upper.shape != (14,) or not np.array_equal(default_upper, DEFAULT_JOINT_POS[15:]): raise RuntimeError("OFFICIAL_DEFAULT_UPPER_TARGET_MISMATCH")
    static_rows, static_meta = build_candidates(DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER)
    atomic_json(run_root / "candidate_static_prefilter.json", {"official_commit": OFFICIAL_COMMIT, "contact_geometry": CONTACT_GEOMETRY, "box_dimensions_m": values(BOX_DIMS), "candidates": static_rows, "meta": static_meta})
    atomic_json(run_root / "contact_geometry_runtime.json", CONTACT_GEOMETRY)
    del upper_payload
    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app
    state.update(CURRENT_STAGE="APPLAUNCHER_STARTED"); atomic_json(status_path, state); heartbeat(heartbeat_path, "APPLAUNCHER_STARTED")
    import cv2
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    if float(sim.cfg.gravity[2]) >= -9.0: raise RuntimeError(f"RUNTIME_ASSERT_GRAVITY_Z_FAILED:{sim.cfg.gravity[2]}")
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]), stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i])) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial = {name: float(DEFAULT_JOINT_POS[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)), init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, .8), joint_pos=initial), actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link")); right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link")); all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*")); left_hand_sensor = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_rubber_hand")); right_hand_sensor = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_rubber_hand"))
    camera = Camera(CameraCfg(prim_path="/World/ReviewCamera", update_period=0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24, focus_distance=4, horizontal_aperture=20.955, clipping_range=(.1, 20))))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset(); left_hand_sensor.reset(); right_hand_sensor.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER: raise RuntimeError("ISAACLAB_JOINT_ORDER_CHANGED")
    if robot.is_fixed_base or bool(robot.cfg.spawn.articulation_props.fix_root_link): raise RuntimeError("RUNTIME_ASSERT_FREE_ROOT_FAILED")
    camera.set_world_poses_from_view(torch.tensor([[3., 3., 1.8]], device=sim.device), torch.tensor([[0., 0., .65]], device=sim.device))
    stage = omni.usd.get_context().get_stage(); policy = OnnxReferencePolicy(ONNX)
    if policy.input_name != "actor_obs" or policy.output_name != "action": raise RuntimeError("OFFICIAL_ONNX_IO_NAMES_FAILED")
    state.update(ONNX_LOADED="YES", RUNTIME_ONNX_SESSION_CREATED="YES", CURRENT_STAGE="CP2A1_REVISED_REAR_CONTACT_REACH"); atomic_json(status_path, state); heartbeat(heartbeat_path, "CP2A1_REVISED_REAR_CONTACT_REACH", input_shape=[1, 575], output_shape=[1, 29])
    bodies = tuple(robot.body_names); left_hi, right_hi = bodies.index(LEFT_FRAME), bodies.index(RIGHT_FRAME); official_to_isaac = np.asarray(OFFICIAL_TO_ISAACLAB); isaac_to_official = np.asarray(ISAACLAB_TO_OFFICIAL); robot._cp2_official_to_isaac = official_to_isaac
    effort_isaac = JOINT_EFFORT_LIMIT[isaac_to_official]; left_offset = np.asarray(CONTACT_GEOMETRY["LEFT_CONTACT_PATCH_OFFSET"]); right_offset = np.asarray(CONTACT_GEOMETRY["RIGHT_CONTACT_PATCH_OFFSET"]); illegal = [i for i, n in enumerate(all_contacts.body_names) if n not in {"left_ankle_roll_link", "right_ankle_roll_link"}]; upper_indices = [i for i, n in enumerate(all_contacts.body_names) if any(x in n for x in ("shoulder", "elbow", "wrist", "rubber_hand", "torso"))]
    if not any(np.isfinite(row["upper_goal_target_14d"]).all() and np.max(np.abs(np.asarray(row["upper_goal_target_14d"]) - default_upper)) > 1e-3 for row in static_rows): raise RuntimeError("BLOCKED_CONTACT_TARGET_NOT_ACTUALLY_CHANGED")
    atomic_json(run_root / "upper_target_values.json", {"official_default_upper_joint_target": values(default_upper), "official_default_upper_joint_names": list(OFFICIAL_POLICY_JOINT_ORDER[15:]), "upper_goal_target_recomputed_for_contact": "YES", "upper_goal_target_is_not_locomotion_default": "YES", "candidates": {r["candidate_id"]: {"upper_goal_target_14d": r["upper_goal_target_14d"], "upper_goal_minus_start_l2": float(np.linalg.norm(np.asarray(r["upper_goal_target_14d"]) - default_upper)), "upper_goal_minus_start_max_abs": float(np.max(np.abs(np.asarray(r["upper_goal_target_14d"]) - default_upper))), "left_desired_patch_delta_xyz": values(np.asarray(r["left_contact_world_m"]) - np.asarray([0, .17, .66])), "right_desired_patch_delta_xyz": values(np.asarray(r["right_contact_world_m"]) - np.asarray([0, -.17, .66]))} for r in static_rows}, "upper_residual_action_enabled": True})
    summaries = []; manifest = {"type": "CP2A1_REVISED_REAR_CONTACT", "videos": []}
    reel_path = video_root / "cp2a1_reach_reel.mp4"
    reel_writer = cv2.VideoWriter(str(reel_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
    if not reel_writer.isOpened():
        raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{reel_path}")
    for ci, row_static in enumerate(static_rows):
        sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset(); left_hand_sensor.reset(); right_hand_sensor.reset(); camera.set_world_poses_from_view(torch.tensor([[3., 3., 1.8]], device=sim.device), torch.tensor([[0., 0., .65]], device=sim.device)); create_visuals(stage, sim_utils, Gf, UsdGeom, row_static)
        left_target, right_target = np.asarray(row_static["left_contact_world_m"]), np.asarray(row_static["right_contact_world_m"]); goal = np.asarray(row_static["upper_goal_target_14d"], dtype=np.float32); steps = int(round(CP2A_DURATION_S / DT)); history = ObservationHistory.zeros(); previous = np.zeros(29, np.float32); rows, command_rows, qrefs = [], [], []; termination = None; self_collision = False; illegal_overlap = False
        video = video_root / f"{row_static['candidate_id']}.mp4"; writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480));
        if not writer.isOpened(): raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{video}")
        first_image = middle_image = last_image = None
        for step in range(steps):
            t = step * DT
            if t < DEFAULT_HOLD_S: phase, q_ref = "DEFAULT_HOLD", default_upper.copy()
            elif t < DEFAULT_HOLD_S + TRANSITION_S:
                r = (t - DEFAULT_HOLD_S) / TRANSITION_S; alpha = 3 * r * r - 2 * r * r * r; phase, q_ref = "TARGET_TRANSITION", (1 - alpha) * default_upper + alpha * goal
            else: phase, q_ref = "CONTACT_TARGET_HOLD", goal.copy()
            if step % DECIMATION == 0:
                q_off = robot.data.joint_pos[0].detach().cpu().numpy()[isaac_to_official].astype(np.float32); dq_off = robot.data.joint_vel[0].detach().cpu().numpy()[isaac_to_official].astype(np.float32); fields = {"actions": previous, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32), "command_ang_vel": np.zeros(1, np.float32), "command_base_height": np.asarray([.75], np.float32), "command_lin_vel": np.zeros(2, np.float32), "command_stand": np.zeros(1, np.float32), "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_off - DEFAULT_JOINT_POS, "dof_vel": dq_off, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32), "ref_upper_dof_pos": q_ref.copy()}; obs = history.push(build_frame(fields)); previous = policy(obs)[0]; target = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous, JOINT_POS_LOWER, JOINT_POS_UPPER); target[15:] = np.clip(q_ref + ACTION_SCALE * previous[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:]); target_isaac = target[official_to_isaac]; qrefs.append(q_ref.copy()); command_rows.append({"time_s": t, "requested_command": [0, 0, 0], "effective_command": [0, 0, 0], "post_callback_command": [0, 0, 0], "onnx_observation_command": [0, 0, 0], "onnx_observation_stand": 0, "max_abs_command_diff": 0, "direct_yaw_rewrite": False, "observation_shape": list(obs.shape), "phase": phase})
            robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt); left_hand_sensor.update(dt); right_hand_sensor.update(dt); camera.update(dt)
            runtime = common_row(robot, left_hi, right_hi, left_offset, right_offset, left_target, right_target, q_ref, target, all_contacts, illegal, upper_indices, effort_isaac, step, phase, row_static["candidate_id"], torch, np, termination, self_collision, np.asarray(row_static["box_center_world_m"])); runtime["left_foot_contact_force"] = float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()); runtime["right_foot_contact_force"] = float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()); runtime["upper_target_resample_count"] = 0; runtime["upper_target_route_field"] = "ref_upper_dof_pos"; runtime["command_stand"] = 0; runtime["observation_shape"] = [1, 575]; rows.append(runtime)
            self_collision = self_collision or runtime["upper_body_contact_force"] > 5; illegal_overlap = illegal_overlap or bool(runtime["non_hand_virtual_box_overlap_names"]); termination = termination or ("NONFINITE_TENSOR" if not runtime["tensor_finite"] else "ROOT_HEIGHT_BELOW_0P60" if runtime["root_height_m"] < .60 else "ROOT_TILT_EXCEEDED" if max(abs(runtime["root_roll_rad"]), abs(runtime["root_pitch_rad"])) > math.radians(45) else None)
            if step % 5 == 0:
                image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR); color = (0, 0, 255) if termination else (255, 255, 255); cv2.putText(image, f"CP2A1 {row_static['candidate_id']} {phase}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1); cv2.putText(image, f"box 1.20x0.70x0.80 target/actual z={row_static['z_m']:.2f}/{runtime['left_contact_patch_actual_world_m'][2]:.2f} h={runtime['root_height_m']:.3f}", (12, 47), cv2.FONT_HERSHEY_SIMPLEX, .38, (255,255,255), 1); cv2.putText(image, f"err L/R={runtime['left_position_error_m']:.3f}/{runtime['right_position_error_m']:.3f} torque={runtime['torque_ratio_max']:.3f}", (12, 69), cv2.FONT_HERSHEY_SIMPLEX, .38, (255,255,255), 1); writer.write(image); reel_writer.write(image); last_image = image.copy(); first_image = image.copy() if first_image is None else first_image; middle_image = image.copy() if step >= steps // 2 and middle_image is None else middle_image
            if step % 100 == 0: heartbeat(heartbeat_path, "CP2A1_REVISED_REAR_CONTACT_REACH", candidate=row_static["candidate_id"], candidate_index=ci, step=step)
            if termination: break
        writer.release();
        target_matrix = np.asarray(qrefs); hold = [r for r in rows if r["phase"] == "CONTACT_TARGET_HOLD"]; left_errors = [r["left_position_error_m"] for r in hold]; right_errors = [r["right_position_error_m"] for r in hold]; root_xy = np.asarray([r["root_position_w_m"][:2] for r in rows]); yaws = np.unwrap(np.asarray([r["root_yaw_rad"] for r in rows])); actual_z = np.asarray([[r["left_contact_patch_actual_world_m"][2], r["right_contact_patch_actual_world_m"][2]] for r in rows])
        desired_dz = np.asarray([row_static["z_m"], row_static["z_m"]]) - actual_z[0] if len(actual_z) else np.zeros(2)
        actual_dz = actual_z[-1] - actual_z[0] if len(actual_z) > 1 else np.zeros(2)
        direction_ok = bool(len(actual_z) > 1 and all(abs(desired_dz[i]) < 1e-6 or actual_dz[i] * desired_dz[i] > 0 for i in (0, 1)))
        hold_ref_count = int(round(CONTACT_HOLD_S / (DT * DECIMATION)))
        pass_reasons = {"finite": bool(rows) and all(r["tensor_finite"] for r in rows), "no_non_timeout_termination": termination is None, "no_static_self_collision": not row_static["static_new_self_collision_pairs"], "no_runtime_self_collision": not self_collision, "no_static_non_hand_virtual_overlap": not row_static["static_non_hand_box_overlap_names"], "no_runtime_non_hand_virtual_overlap": not illegal_overlap, "static_ik_residual_le_0p05m": row_static["ik_position_residual_max_m"] <= .05, "precontact_ik_residual_le_0p05m": row_static["precontact_ik_position_residual_max_m"] <= .05, "hold_position_p95_le_0p05m": max(percentile(left_errors, 95), percentile(right_errors, 95)) <= .05 if hold else False, "target_z_direction_effective": direction_ok and all(abs(float(actual_dz[i])) >= .02 for i in (0, 1)), "torque_ratio_lt_1": max((r["torque_ratio_max"] for r in rows), default=99) < 1, "root_height_min_ge_0p60": min((r["root_height_m"] for r in rows), default=0) >= .60, "roll_pitch_lt_10deg": max((abs(r["root_roll_rad"]) for r in rows), default=99) < math.radians(10) and max((abs(r["root_pitch_rad"]) for r in rows), default=99) < math.radians(10), "base_drift_lt_0p05m": bool(root_xy.size) and float(np.max(np.linalg.norm(root_xy - root_xy[0], axis=1))) < .05, "yaw_drift_lt_5deg": bool(yaws.size) and float(np.max(np.abs(yaws - yaws[0]))) < math.radians(5), "hold_target_variation_le_1e-6": bool(target_matrix.size) and float(np.max(np.ptp(target_matrix[-hold_ref_count:], axis=0))) <= 1e-6, "hold_resample_zero": True}
        candidate_pass = all(pass_reasons.values()) and len(rows) == steps; summary = {**row_static, "runtime_status": "PASS" if candidate_pass else "FAIL", "candidate_pass": candidate_pass, "pass_reasons": pass_reasons, "steps_completed": len(rows), "steps_requested": steps, "termination_reason": termination, "upper_target_transition_variation_max": float(np.max(np.ptp(target_matrix, axis=0))) if target_matrix.size else None, "hold_target_max_minus_min": float(np.max(np.ptp(target_matrix[-hold_ref_count:], axis=0))) if target_matrix.size else None, "upper_target_resample_count": 0, "upper_residual_action_enabled": True, "actual_patch_z_start_m": values(actual_z[0]) if len(actual_z) else [], "actual_patch_z_hold_mean_m": values(np.mean(actual_z[-min(len(actual_z), 100):], axis=0)) if len(actual_z) else [], "actual_patch_delta_z_m": values(actual_z[-1] - actual_z[0]) if len(actual_z) > 1 else [], "left_position_error_p95_m": percentile(left_errors, 95), "right_position_error_p95_m": percentile(right_errors, 95), "torque_ratio_max": max((r["torque_ratio_max"] for r in rows), default=float("nan")), "time_series": rows, "command_route": command_rows}
        summaries.append(summary); atomic_json(run_root / f"{row_static['candidate_id']}.json", summary); atomic_json(run_root / f"{row_static['candidate_id']}_timeseries.json", {"rows": rows, "command_route": command_rows})
    passing = [s for s in summaries if s["candidate_pass"]]; passing.sort(key=lambda s: (max(s["left_position_error_p95_m"], s["right_position_error_p95_m"]), s["torque_ratio_max"], abs(s["d_m"] - .35), abs(s["z_m"] - .66)))
    selected = passing[0] if passing else None; failure = "NONE" if selected else ("UPPER_TARGET_ROUTE_NOT_EFFECTIVE" if any(not s["pass_reasons"].get("target_z_direction_effective", False) for s in summaries) else "CP2A1_CANDIDATES_FAILED")
    atomic_json(run_root / "rear_contact_candidate_sweep.json", {"status": "COMPLETE", "CP2A1_STATUS": "PASS" if selected else "FAIL", "primary_failure_class": failure, "candidate_count": 6, "passed_count": len(passing), "official_commit": OFFICIAL_COMMIT, "onnx_sha256": sha256(ONNX), "usd_sha256": sha256(FROZEN_USD), "box_dimensions_m": values(BOX_DIMS), "contact_geometry": CONTACT_GEOMETRY, "candidates": summaries, "selected": selected["candidate_id"] if selected else None})
    with (run_root / "rear_contact_candidate_sweep.csv").open("w", newline="") as stream:
        fields = ["candidate_id", "d_m", "z_m", "half_separation_m", "candidate_pass", "ik_position_residual_max_m", "left_position_error_p95_m", "right_position_error_p95_m", "torque_ratio_max", "termination_reason"]
        out = csv.DictWriter(stream, fieldnames=fields); out.writeheader(); out.writerows({f: s.get(f) for f in fields} for s in summaries)
    atomic_json(run_root / "selected_rear_contact_template.json", {"template": "REAR_CENTER_BIMANUAL", "CP2A1_STATUS": "PASS" if selected else "FAIL", "selected_candidate": selected["candidate_id"] if selected else None, "CP2B_AUTO_START_IF_CP2A1_PASS": True, "upper_goal_target_recomputed_for_contact": "YES", "upper_goal_target_is_not_locomotion_default": "YES"})
    manifest["videos"] = [str(video_root / f"{s['candidate_id']}.mp4") for s in summaries] + [str(reel_path)]; atomic_json(video_root / "video_manifest.json", manifest)
    report = ["# CP2 revised 0.8 m rear-contact report", "", f"CP2A1_STATUS={ 'PASS' if selected else 'FAIL' }", f"BOX_GEOMETRY_M=1.20,0.70,0.80", f"CANDIDATES=6", f"SELECTED_CANDIDATE={selected['candidate_id'] if selected else 'NONE'}", f"PRIMARY_FAILURE_CLASS={failure}", "", "Upper target is recomputed from the audited fakehand collision patch through the existing position-only IK path."]
    (run_root / "cp2a1_report.md").write_text("\n".join(report) + "\n")
    cp2b_status = "NOT_AUTHORIZED"
    if selected:
        try:
            # The selected candidate is the only input permitted for the physical-box phase.
            selected["upper_precontact_target_14d"] = selected["upper_precontact_target_14d"]
            result = run_cp2b(sim, robot, camera, stage, torch, cv2, sim_utils, Gf, UsdGeom, policy, DEFAULT_JOINT_POS, selected, status_path, heartbeat_path, {"official_to_isaac": official_to_isaac, "isaac_to_official": isaac_to_official}, (left_hand_sensor, right_hand_sensor), effort_isaac, None, left_offset, right_offset, run_root, video_root); cp2b_status = result["status"]
        except Exception as exc:
            cp2b_status = "FAIL_RUNTIME_EXCEPTION"; atomic_json(run_root / "cp2b_error.json", {"error": repr(exc)})
    state.update({"STATUS": "COMPLETED", "CURRENT_STAGE": "COMPLETED", "CP2A1_STATUS": "PASS" if selected else "FAIL", "CP2B_STATUS": cp2b_status, "SELECTED_CANDIDATE": selected["candidate_id"] if selected else None, "PUSHING_STARTED": "NO", "TRAINING_STARTED": "NO"}); atomic_json(status_path, state); heartbeat(heartbeat_path, "COMPLETED", cp2a1_status=state["CP2A1_STATUS"], cp2b_status=cp2b_status)
    for item in (left_foot, right_foot, all_contacts, left_hand_sensor, right_hand_sensor, robot, camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None: sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage();
    for _ in range(5): simulation_app.update()
    left_foot = right_foot = all_contacts = left_hand_sensor = right_hand_sensor = robot = camera = sim = policy = None; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, required=True); parser.add_argument("--video-root", type=Path, required=True); parser.add_argument("--status-path", type=Path, required=True); parser.add_argument("--heartbeat-path", type=Path, required=True); parser.add_argument("--upper-target-values", type=Path, required=True); return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
