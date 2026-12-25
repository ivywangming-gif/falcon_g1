#!/usr/bin/env python3
"""CP2A runtime qualification for the fixed rear bimanual contact template.

This file is deliberately independent from the historical CP1 campaign
drivers.  It keeps the proven Isaac Lab robot, camera, PD, timing and direct
official ONNX path, while adding only the no-box contact-template sweep.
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
import signal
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

BOX_DIMS = np.asarray([1.20, 0.60, 0.60], dtype=np.float64)
GRID_D = (0.30, 0.35, 0.40, 0.45)
GRID_Z = (0.42, 0.48, 0.54)
GRID_S = (0.13, 0.16)
INTERPOLATION_S = 1.5
HOLD_S = 2.5
DT = 0.005
DECIMATION = 4
TOTAL_STEPS = int(round((INTERPOLATION_S + HOLD_S) / DT))
VIDEO_FPS = 40.0

# These are measured from the actual fakehand collision meshes, not wrist
# origins.  The patch is the AABB centroid in the rubber-hand link frame.
CONTACT_GEOMETRY = {
    "LEFT_CONTACT_BODY_NAME": "left_rubber_hand",
    "RIGHT_CONTACT_BODY_NAME": "right_rubber_hand",
    "LEFT_CONTACT_PATCH_FRAME": "left_rubber_hand_aabb_center",
    "RIGHT_CONTACT_PATCH_FRAME": "right_rubber_hand_aabb_center",
    "PALM_OR_FIST_FORWARD_AXIS": "+X",
    "rear_surface_normal_world": [1.0, 0.0, 0.0],
    "left_patch_offset_from_link_frame_m": [0.06591466, -0.01462729, 0.01021049],
    "right_patch_offset_from_link_frame_m": [0.06591404, 0.01462729, 0.01021049],
    "mesh_bounds_left_link_frame_m": [[0.0, -0.04790610, -0.04302890], [0.13182935, 0.01865148, 0.06344990]],
    "mesh_bounds_right_link_frame_m": [[0.0, -0.01865148, -0.04302892], [0.13182810, 0.04790606, 0.06344990]],
    "source": str(URDF),
}
LEFT_FRAME = "left_rubber_hand"
RIGHT_FRAME = "right_rubber_hand"
ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def heartbeat(path: Path, phase: str, **fields) -> None:
    atomic_json(path, {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(), "phase": phase, **fields,
    })


def as_list(value: np.ndarray | list | tuple) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def rpy_wxyz(quaternion: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quaternion)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def quat_rotate_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    qv = np.asarray([x, y, z], dtype=np.float64)
    return (vector * (2 * w * w - 1) - 2 * w * np.cross(qv, vector)
            + 2 * qv * np.dot(qv, vector))


def orientation_error_deg(quaternion: np.ndarray) -> float:
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    return math.degrees(2 * math.acos(float(np.clip(abs(q[0]), 0.0, 1.0))))


def initial_q(model: pin.Model, default_joint_pos: np.ndarray, official_joint_names: tuple[str, ...]) -> np.ndarray:
    q = pin.neutral(model)
    q[:3] = [0.0, 0.0, 0.8]
    q[3:7] = [0.0, 0.0, 0.0, 1.0]
    for name, value in zip(official_joint_names, default_joint_pos):
        joint_id = model.getJointId(name)
        q[model.joints[joint_id].idx_q] = float(value)
    return q


def solve_two_hand_ik(model: pin.Model, q: np.ndarray, left_target: np.ndarray,
                      right_target: np.ndarray, iterations: int = 220,
                      damping: float = 1e-4, step_limit: float = 0.10) -> tuple[np.ndarray, float, int]:
    data = model.createData()
    frame_ids = [model.getFrameId(LEFT_FRAME), model.getFrameId(RIGHT_FRAME)]
    velocity_indices = [model.joints[model.getJointId(name)].idx_v for name in ARM_JOINTS]
    q_indices = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINTS]
    residual = float("inf")
    for iteration in range(iterations):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        errors = []
        blocks = []
        for frame_id, target in zip(frame_ids, (left_target, right_target)):
            errors.append(target - data.oMf[frame_id].translation)
            jacobian = pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            blocks.append(jacobian[:3, velocity_indices])
        residual = float(max(np.linalg.norm(errors[0]), np.linalg.norm(errors[1])))
        if residual < 0.001:
            return q, residual, iteration + 1
        jacobian = np.vstack(blocks)
        error = np.concatenate(errors)
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
        delta = np.clip(delta, -step_limit, step_limit)
        for q_index, value in zip(q_indices, delta):
            q[q_index] = np.clip(
                q[q_index] + value,
                model.lowerPositionLimit[q_index] + 1e-5,
                model.upperPositionLimit[q_index] - 1e-5,
            )
    return q, residual, iterations


def collision_pairs(model: pin.Model, geometry_model: pin.GeometryModel, q: np.ndarray) -> set[tuple[str, str]]:
    data = model.createData()
    geometry_data = pin.GeometryData(geometry_model)
    pin.computeCollisions(model, data, geometry_model, geometry_data, q, False)
    pairs: set[tuple[str, str]] = set()
    for index, pair in enumerate(geometry_model.collisionPairs):
        if geometry_data.collisionResults[index].isCollision():
            names = sorted((geometry_model.geometryObjects[pair.first].name,
                            geometry_model.geometryObjects[pair.second].name))
            pairs.add((names[0], names[1]))
    return pairs


def static_non_hand_box_overlap(model: pin.Model, geometry_model: pin.GeometryModel,
                                q: np.ndarray, box_center: np.ndarray) -> list[str]:
    data = model.createData()
    geometry_data = pin.GeometryData(geometry_model)
    pin.forwardKinematics(model, data, q)
    pin.updateGeometryPlacements(model, data, geometry_model, geometry_data, q)
    box = hppfcl.Box(*BOX_DIMS.tolist())
    box_tf = hppfcl.Transform3f(np.eye(3), box_center)
    overlaps = []
    for index, geometry in enumerate(geometry_model.geometryObjects):
        if "rubber_hand" in geometry.name:
            continue
        robot_tf = hppfcl.Transform3f(geometry_data.oMg[index].rotation,
                                      geometry_data.oMg[index].translation)
        request, result = hppfcl.CollisionRequest(), hppfcl.CollisionResult()
        hppfcl.collide(geometry.geometry, robot_tf, box, box_tf, request, result)
        if result.isCollision():
            overlaps.append(geometry.name)
    return overlaps


def candidate_static_rows(default_joint_pos: np.ndarray, official_joint_names: tuple[str, ...]) -> tuple[list[dict], dict]:
    model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
    geometry_model = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)])
    geometry_model.addAllCollisionPairs()
    baseline_q = initial_q(model, default_joint_pos, official_joint_names)
    baseline_pairs = collision_pairs(model, geometry_model, baseline_q)
    left_offset = np.asarray(CONTACT_GEOMETRY["left_patch_offset_from_link_frame_m"], dtype=np.float64)
    right_offset = np.asarray(CONTACT_GEOMETRY["right_patch_offset_from_link_frame_m"], dtype=np.float64)
    rows = []
    for d in GRID_D:
        for z in GRID_Z:
            for separation in GRID_S:
                left_patch = np.asarray([d, separation, z], dtype=np.float64)
                right_patch = np.asarray([d, -separation, z], dtype=np.float64)
                q = baseline_q.copy()
                q, residual, iterations = solve_two_hand_ik(model, q, left_patch - left_offset, right_patch - right_offset)
                pairs = sorted(collision_pairs(model, geometry_model, q) - baseline_pairs)
                box_center = np.asarray([d + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0])
                illegal_overlap = static_non_hand_box_overlap(model, geometry_model, q, box_center)
                margin_values = []
                for name in official_joint_names[15:]:
                    joint_id = model.getJointId(name)
                    index = model.joints[joint_id].idx_q
                    margin_values.append(min(q[index] - model.lowerPositionLimit[index],
                                             model.upperPositionLimit[index] - q[index]) /
                                         max(model.upperPositionLimit[index] - model.lowerPositionLimit[index], 1e-9))
                static_pass = residual <= 0.05 and not pairs and not illegal_overlap and min(margin_values) >= 0.02
                rows.append({
                    "candidate_id": f"rear_center_bimanual_d{d:.2f}_z{z:.2f}_s{separation:.2f}",
                    "template": "REAR_CENTER_BIMANUAL",
                    "box_frame": {"origin": "geometric_center", "axes": {"x": "long", "y": "short", "z": "up"}},
                    "virtual_box_dimensions_m": as_list(BOX_DIMS),
                    "virtual_box_center_world_m": as_list(box_center),
                    "left_contact_point_box_frame_m": [-0.60, float(separation), float(z - BOX_DIMS[2] / 2.0)],
                    "right_contact_point_box_frame_m": [-0.60, -float(separation), float(z - BOX_DIMS[2] / 2.0)],
                    "left_precontact_point_box_frame_m": [-0.65, float(separation), float(z - BOX_DIMS[2] / 2.0)],
                    "right_precontact_point_box_frame_m": [-0.65, -float(separation), float(z - BOX_DIMS[2] / 2.0)],
                    "left_contact_point_world_m": as_list(left_patch),
                    "right_contact_point_world_m": as_list(right_patch),
                    "left_contact_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "right_contact_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "left_link_frame_ik_target_world_m": as_list(left_patch - left_offset),
                    "right_link_frame_ik_target_world_m": as_list(right_patch - right_offset),
                    "fixed_ik_target_official_joint_values": as_list(q[[model.joints[model.getJointId(name)].idx_q for name in official_joint_names]]),
                    "ik_position_residual_max_m": float(residual),
                    "ik_iterations": int(iterations),
                    "static_new_self_collision_pairs": [list(pair) for pair in pairs],
                    "static_non_hand_virtual_box_overlap_names": illegal_overlap,
                    "static_min_joint_margin": float(min(margin_values)),
                    "static_pass": bool(static_pass),
                    "static_qualification": "PREFILTER_ONLY",
                })
    return rows, {"baseline_collision_pairs": [list(pair) for pair in sorted(baseline_pairs)],
                  "collision_geometry_count": len(geometry_model.geometryObjects)}


def finite_list(values: list[float]) -> bool:
    return bool(np.isfinite(np.asarray(values, dtype=np.float64)).all())


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def marker_translate(stage, path: str, value: np.ndarray, Gf, UsdGeom) -> None:
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return
    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    if ops:
        ops[0].Set(Gf.Vec3f(*map(float, value)))


def create_visuals(stage, sim_utils, Gf, UsdGeom, box_center: np.ndarray, left_target: np.ndarray,
                   right_target: np.ndarray) -> None:
    for path in ("/World/CP2A_VirtualBox", "/World/CP2A_Target_left", "/World/CP2A_Target_right"):
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, "/World/CP2A_VirtualBox")
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    translate = xform.AddTranslateOp(); translate.Set(Gf.Vec3f(*map(float, box_center)))
    scale = xform.AddScaleOp(); scale.Set(Gf.Vec3f(*map(float, BOX_DIMS)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.45, 0.85)])
    cube.CreateDisplayOpacityAttr([0.22])
    for side, point, color in (("left", left_target, (0.95, 0.25, 0.15)),
                               ("right", right_target, (0.15, 0.95, 0.25))):
        cfg = sim_utils.SphereCfg(radius=0.035, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        cfg.func(f"/World/CP2A_Target_{side}", cfg, translation=tuple(map(float, point)))


def run(args: argparse.Namespace) -> int:
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    status_path = args.status_path.resolve(); heartbeat_path = args.heartbeat_path.resolve()
    state = {
        "STATUS": "RUNNING", "BASELINE": "CP1_STANDALONE_GROUNDED_FALCON_PORT",
        "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
        "ONNX_LOADED": "NO", "RUNTIME_ONNX_SESSION_CREATED": "NO",
        "CURRENT_STAGE": "STATIC_CANDIDATE_PREFLIGHT", "RUN_ROOT": str(run_root),
        "VIDEO_ROOT": str(video_root), "PID": os.getpid(), "CANDIDATE_COUNT": 24,
        "CP2A_STATUS": "RUNNING", "CP2B_STARTED": False,
    }
    atomic_json(status_path, state); heartbeat(heartbeat_path, "STATIC_CANDIDATE_PREFLIGHT")
    signal.signal(signal.SIGUSR1, lambda *_: __import__("faulthandler").dump_traceback(all_threads=True))

    if sha256(ONNX) != EXPECTED_ONNX_SHA:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    if sha256(FROZEN_USD) != EXPECTED_USD_SHA:
        raise RuntimeError("FROZEN_G1_USD_SHA_MISMATCH")
    upper_payload = json.loads(args.upper_target_values.read_text())

    from falcon_g1.cp1_policy import (
        ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL,
        JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
        OnnxReferencePolicy, ObservationHistory, build_frame,
    )
    from falcon_g1.cp1_runtime_constants import (
        JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
    )
    frozen_default_upper = np.asarray(upper_payload["official_default_upper_joint_target"], dtype=np.float32)
    if frozen_default_upper.shape != (14,) or not np.array_equal(frozen_default_upper, DEFAULT_JOINT_POS[15:]):
        raise RuntimeError("OFFICIAL_DEFAULT_UPPER_TARGET_MISMATCH")

    static_rows, static_meta = candidate_static_rows(DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER)
    atomic_json(run_root / "candidate_static_prefilter.json", {
        "official_commit": OFFICIAL_COMMIT, "contact_geometry": CONTACT_GEOMETRY,
        "grid": {"d_m": list(GRID_D), "z_m": list(GRID_Z), "half_separation_m": list(GRID_S)},
        "static_meta": static_meta, "candidates": static_rows,
    })

    # AppLauncher is intentionally created before every Isaac/Omniverse import.
    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app
    state.update(CURRENT_STAGE="APPLAUNCHER_STARTED")
    atomic_json(status_path, state); heartbeat(heartbeat_path, "APPLAUNCHER_STARTED")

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
    gravity = tuple(float(x) for x in sim.cfg.gravity)
    if gravity[2] >= -9.0:
        raise RuntimeError(f"RUNTIME_ASSERT_GRAVITY_Z_FAILED:{gravity[2]}")
    actuators = {
        name: ImplicitActuatorCfg(
            joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
            velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]),
            damping=float(JOINT_KD[index]))
        for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
    }
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index])
                         for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(
        prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(FROZEN_USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint_pos),
        actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
    right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
    camera = Camera(CameraCfg(
        prim_path="/World/ReviewCamera", update_period=0.0, height=480, width=640,
        data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955,
            clipping_range=(0.1, 20.0))))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
        raise RuntimeError("ISAACLAB_JOINT_ORDER_CHANGED")
    if bool(robot.cfg.spawn.articulation_props.fix_root_link) or robot.is_fixed_base:
        raise RuntimeError("RUNTIME_ASSERT_FREE_ROOT_FAILED")
    camera.set_world_poses_from_view(
        torch.tensor([[3.0, 3.0, 1.8]], device=sim.device),
        torch.tensor([[0.0, 0.0, 0.65]], device=sim.device))
    stage = omni.usd.get_context().get_stage()
    policy = OnnxReferencePolicy(ONNX)
    if policy.input_name != "actor_obs" or policy.output_name != "action":
        raise RuntimeError(f"OFFICIAL_ONNX_IO_NAMES_FAILED:{policy.input_name}:{policy.output_name}")
    state.update(ONNX_LOADED="YES", RUNTIME_ONNX_SESSION_CREATED="YES", CURRENT_STAGE="CP2A_RUNTIME_SWEEP")
    atomic_json(status_path, state); heartbeat(heartbeat_path, "CP2A_RUNTIME_SWEEP", input_shape=[1, 575], output_shape=[1, 29])

    body_names = tuple(robot.body_names)
    left_hand_index = body_names.index(LEFT_FRAME); right_hand_index = body_names.index(RIGHT_FRAME)
    left_foot_index = body_names.index("left_ankle_roll_link"); right_foot_index = body_names.index("right_ankle_roll_link")
    illegal_indices = [index for index, name in enumerate(all_contacts.body_names)
                       if name not in {"left_ankle_roll_link", "right_ankle_roll_link"}]
    upper_contact_indices = [index for index, name in enumerate(all_contacts.body_names)
                             if any(token in name for token in ("shoulder", "elbow", "wrist", "rubber_hand", "torso"))]
    effort_isaac = JOINT_EFFORT_LIMIT[np.asarray(ISAACLAB_TO_OFFICIAL)]
    lower_limits = JOINT_POS_LOWER[np.asarray(ISAACLAB_TO_OFFICIAL)]
    upper_limits = JOINT_POS_UPPER[np.asarray(ISAACLAB_TO_OFFICIAL)]
    left_offset = np.asarray(CONTACT_GEOMETRY["left_patch_offset_from_link_frame_m"], dtype=np.float64)
    right_offset = np.asarray(CONTACT_GEOMETRY["right_patch_offset_from_link_frame_m"], dtype=np.float64)
    summaries = []
    video_path = video_root / "rear_contact_sweep.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{video_path}")
    video_frames = 0
    try:
        for candidate_index, static in enumerate(static_rows):
            sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
            camera.set_world_poses_from_view(
                torch.tensor([[3.0, 3.0, 1.8]], device=sim.device),
                torch.tensor([[0.0, 0.0, 0.65]], device=sim.device))
            d, z, separation = (float(static["left_contact_point_world_m"][0]),
                                float(static["left_contact_point_world_m"][2]),
                                float(static["left_contact_point_world_m"][1]))
            left_patch = np.asarray(static["left_contact_point_world_m"], dtype=np.float64)
            right_patch = np.asarray(static["right_contact_point_world_m"], dtype=np.float64)
            box_center = np.asarray(static["virtual_box_center_world_m"], dtype=np.float64)
            fixed_target = np.asarray(static["fixed_ik_target_official_joint_values"], dtype=np.float32)
            if fixed_target.shape != (29,):
                raise RuntimeError("FIXED_IK_TARGET_NOT_29DOF")
            create_visuals(stage, sim_utils, Gf, UsdGeom, box_center, left_patch, right_patch)
            history = ObservationHistory.zeros(); previous_action = np.zeros(29, dtype=np.float32)
            rows = []; hand_rows = []; command_rows = []; fixed_targets = []; applied_targets = []
            termination_reason = None; runtime_self_collision = False; runtime_illegal_overlap = False
            candidate_start = time.monotonic()
            for step in range(TOTAL_STEPS):
                if step % DECIMATION == 0:
                    q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                    dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                    fields = {
                        "actions": previous_action,
                        "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                        "command_ang_vel": np.zeros(1, dtype=np.float32),
                        "command_base_height": np.asarray([0.75], dtype=np.float32),
                        "command_lin_vel": np.zeros(2, dtype=np.float32),
                        "command_stand": np.zeros(1, dtype=np.float32),
                        "command_waist_dofs": np.zeros(3, dtype=np.float32),
                        "dof_pos": q_official - DEFAULT_JOINT_POS, "dof_vel": dq_official,
                        "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                        "ref_upper_dof_pos": frozen_default_upper.copy(),
                    }
                    observation = history.push(build_frame(fields))
                    previous_action = policy(observation)[0]
                    policy_target = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action,
                                            JOINT_POS_LOWER, JOINT_POS_UPPER)
                    alpha = min(1.0, (step * DT) / INTERPOLATION_S)
                    upper_command = ((1.0 - alpha) * policy_target[15:] +
                                     alpha * np.clip(fixed_target[15:] + ACTION_SCALE * previous_action[15:],
                                                     JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:]))
                    target_official = policy_target.copy(); target_official[15:] = upper_command
                    target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
                    command_rows.append({
                        "time_s": step * DT, "requested_command": [0.0, 0.0, 0.0],
                        "effective_command": [0.0, 0.0, 0.0], "post_callback_command": [0.0, 0.0, 0.0],
                        "onnx_observation_command": [0.0, 0.0, 0.0], "onnx_observation_stand": 0.0,
                        "max_abs_command_diff": 0.0, "direct_yaw_rewrite": False,
                        "phase_s": step * DT, "history_shape": list(observation.shape),
                    })
                    fixed_targets.append(fixed_target.copy()); applied_targets.append(target_official.copy())
                robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0))
                robot.write_data_to_sim(); sim.step(render=True)
                dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt); camera.update(dt)
                root_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
                root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
                roll, pitch, yaw = rpy_wxyz(root_quat)
                root_lin = robot.data.root_lin_vel_b[0].detach().cpu().numpy().astype(np.float64)
                root_ang = robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float64)
                left_body_pos = robot.data.body_pos_w[0, left_hand_index].detach().cpu().numpy().astype(np.float64)
                right_body_pos = robot.data.body_pos_w[0, right_hand_index].detach().cpu().numpy().astype(np.float64)
                left_body_quat = robot.data.body_quat_w[0, left_hand_index].detach().cpu().numpy().astype(np.float64)
                right_body_quat = robot.data.body_quat_w[0, right_hand_index].detach().cpu().numpy().astype(np.float64)
                left_actual = left_body_pos + quat_rotate_wxyz(left_body_quat, left_offset)
                right_actual = right_body_pos + quat_rotate_wxyz(right_body_quat, right_offset)
                left_pos_error = float(np.linalg.norm(left_actual - left_patch))
                right_pos_error = float(np.linalg.norm(right_actual - right_patch))
                left_ori_error = orientation_error_deg(left_body_quat)
                right_ori_error = orientation_error_deg(right_body_quat)
                q_isaac = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)
                q_official_now = q_isaac[np.asarray(ISAACLAB_TO_OFFICIAL)]
                torque = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
                pos_limits = robot.data.joint_pos_limits[0].detach().cpu().numpy().astype(np.float64)
                margins = np.minimum(q_isaac - pos_limits[:, 0], pos_limits[:, 1] - q_isaac) / np.maximum(pos_limits[:, 1] - pos_limits[:, 0], 1e-9)
                torque_ratio = np.abs(torque) / np.maximum(effort_isaac, 1e-6)
                illegal_force = float(torch.linalg.vector_norm(all_contacts.data.net_forces_w[0, illegal_indices], dim=-1).max().item()) if illegal_indices else 0.0
                upper_force = float(torch.linalg.vector_norm(all_contacts.data.net_forces_w[0, upper_contact_indices], dim=-1).max().item()) if upper_contact_indices else 0.0
                runtime_self_collision = runtime_self_collision or upper_force > 5.0
                body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
                inside = ((body_pos[:, 0] >= box_center[0] - BOX_DIMS[0] / 2) & (body_pos[:, 0] <= box_center[0] + BOX_DIMS[0] / 2) &
                          (body_pos[:, 1] >= -BOX_DIMS[1] / 2) & (body_pos[:, 1] <= BOX_DIMS[1] / 2) &
                          (body_pos[:, 2] >= 0.0) & (body_pos[:, 2] <= BOX_DIMS[2]))
                non_hand_inside = [name for index, name in enumerate(body_names) if inside[index] and "rubber_hand" not in name]
                runtime_illegal_overlap = runtime_illegal_overlap or bool(non_hand_inside)
                finite = all(np.isfinite(value).all() for value in (root_pos, root_quat, root_lin, root_ang, left_actual, right_actual, previous_action, q_isaac, torque))
                if not finite:
                    termination_reason = termination_reason or "NONFINITE_TENSOR"
                elif root_pos[2] < 0.55:
                    termination_reason = termination_reason or "ROOT_HEIGHT_BELOW_0P55"
                elif abs(roll) > math.radians(45) or abs(pitch) > math.radians(45):
                    termination_reason = termination_reason or "ROOT_TILT_EXCEEDED"
                row = {
                    "candidate_id": static["candidate_id"], "step": step, "time_s": (step + 1) * DT,
                    "phase_s": step * DT, "root_position_w_m": as_list(root_pos), "root_quaternion_wxyz": as_list(root_quat),
                    "root_height_m": float(root_pos[2]), "root_roll_rad": roll, "root_pitch_rad": pitch, "root_yaw_rad": yaw,
                    "actual_vx": float(root_lin[0]), "actual_vy": float(root_lin[1]), "actual_wz": float(root_ang[2]),
                    "left_foot_contact_force": float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()),
                    "right_foot_contact_force": float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()),
                    "left_contact_patch_actual_world_m": as_list(left_actual), "right_contact_patch_actual_world_m": as_list(right_actual),
                    "left_contact_patch_target_world_m": as_list(left_patch), "right_contact_patch_target_world_m": as_list(right_patch),
                    "left_contact_patch_actual_quaternion_wxyz": as_list(left_body_quat),
                    "right_contact_patch_actual_quaternion_wxyz": as_list(right_body_quat),
                    "left_contact_patch_target_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "right_contact_patch_target_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "left_position_error_m": left_pos_error, "right_position_error_m": right_pos_error,
                    "left_orientation_error_deg": left_ori_error, "right_orientation_error_deg": right_ori_error,
                    "joint_margin_min": float(np.min(margins)), "torque_ratio_max": float(np.max(torque_ratio)),
                    "torque_saturated": bool(np.any(torque_ratio >= 0.99)), "illegal_contact_force": illegal_force,
                    "upper_body_contact_force": upper_force, "runtime_self_collision": bool(runtime_self_collision),
                    "non_hand_virtual_box_overlap_names": non_hand_inside, "runtime_illegal_virtual_box_overlap": bool(runtime_illegal_overlap),
                    "upper_joint_actual_values": as_list(q_official_now[15:]),
                    "upper_joint_applied_target_values": as_list(target_official[15:]),
                    "fixed_ik_target_values": as_list(fixed_target[15:]),
                    "fixed_ik_target_constant": True, "termination": termination_reason or "", "tensor_finite": finite,
                }
                rows.append(row)
                hand_rows.append({"time_s": row["time_s"], "left_target": as_list(left_patch), "right_target": as_list(right_patch),
                                  "left_actual": as_list(left_actual), "right_actual": as_list(right_actual),
                                  "left_actual_quaternion_wxyz": as_list(left_body_quat),
                                  "right_actual_quaternion_wxyz": as_list(right_body_quat),
                                  "upper_joint_actual_values": as_list(q_official_now[15:]),
                                  "upper_joint_applied_target_values": as_list(target_official[15:]),
                                  "left_position_error_m": left_pos_error, "right_position_error_m": right_pos_error,
                                  "left_orientation_error_deg": left_ori_error, "right_orientation_error_deg": right_ori_error})
                if step % 5 == 0:
                    image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                    color = (0, 0, 255) if termination_reason else (0, 255, 0)
                    pass_text = "FAIL" if termination_reason else "RUNNING"
                    cv2.putText(image, f"FALCON CP2A REAR BIMANUAL {pass_text}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
                    cv2.putText(image, f"candidate {candidate_index + 1}/24 d={d:.2f} z={z:.2f} s={separation:.2f}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
                    cv2.putText(image, f"L/R pos err={left_pos_error:.3f}/{right_pos_error:.3f}m ori={left_ori_error:.1f}/{right_ori_error:.1f}deg", (12, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
                    cv2.putText(image, f"margin={np.min(margins):.3f} torque={np.max(torque_ratio):.3f} tilt={math.degrees(roll):+.1f}/{math.degrees(pitch):+.1f}deg", (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
                    cv2.putText(image, f"box overlap={len(non_hand_inside)} self={int(runtime_self_collision)} t={row['time_s']:.2f}s", (12, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
                    writer.write(image); video_frames += 1
                if step % 100 == 0:
                    heartbeat(heartbeat_path, "CP2A_RUNTIME_SWEEP", candidate=static["candidate_id"], candidate_index=candidate_index, step=step, video_frames=video_frames)
                if termination_reason:
                    break
            fixed_array = np.asarray(fixed_targets, dtype=np.float64)
            left_errors = [row["left_position_error_m"] for row in rows]; right_errors = [row["right_position_error_m"] for row in rows]
            left_ori_errors = [row["left_orientation_error_deg"] for row in rows]; right_ori_errors = [row["right_orientation_error_deg"] for row in rows]
            root_positions = np.asarray([row["root_position_w_m"] for row in rows], dtype=np.float64)
            root_yaws = np.unwrap(np.asarray([row["root_yaw_rad"] for row in rows], dtype=np.float64))
            target_actual_matrix = np.asarray(applied_targets, dtype=np.float64)
            pass_reasons = {
                "finite": bool(rows) and all(row["tensor_finite"] for row in rows),
                "no_non_timeout_termination": termination_reason in (None, "TIMEOUT"),
                "no_static_self_collision": not static["static_new_self_collision_pairs"],
                "no_runtime_self_collision": not runtime_self_collision,
                "no_static_non_hand_box_overlap": not static["static_non_hand_virtual_box_overlap_names"],
                "no_runtime_non_hand_box_overlap": not runtime_illegal_overlap,
                "static_ik_residual_le_0p05m": static["ik_position_residual_max_m"] <= 0.05,
                "static_joint_margin_ge_0p02": static["static_min_joint_margin"] >= 0.02,
                "hand_position_p95_le_0p05m": max(percentile(left_errors, 95), percentile(right_errors, 95)) <= 0.05,
                "hand_orientation_p95_le_15deg": max(percentile(left_ori_errors, 95), percentile(right_ori_errors, 95)) <= 15.0,
                "torque_ratio_max_lt_0p80": max((row["torque_ratio_max"] for row in rows), default=float("inf")) < 0.80,
                "root_roll_pitch_lt_10deg": max((abs(row["root_roll_rad"]) for row in rows), default=float("inf")) < math.radians(10) and max((abs(row["root_pitch_rad"]) for row in rows), default=float("inf")) < math.radians(10),
                "base_drift_lt_0p05m": bool(root_positions.size) and float(np.max(np.linalg.norm(root_positions[:, :2] - root_positions[0, :2], axis=1))) < 0.05,
                "yaw_drift_lt_5deg": bool(root_yaws.size) and float(np.max(np.abs(root_yaws - root_yaws[0]))) < math.radians(5),
            }
            candidate_pass = all(pass_reasons.values()) and len(rows) == TOTAL_STEPS
            hold_rows = [row for row in rows if row["time_s"] >= INTERPOLATION_S]
            summary = {
                **static, "runtime_status": "PASS" if candidate_pass else "FAIL", "candidate_pass": candidate_pass,
                "runtime_pass_reasons": pass_reasons, "steps_completed": len(rows), "steps_requested": TOTAL_STEPS,
                "duration_s": len(rows) * DT, "interpolation_s": INTERPOLATION_S, "hold_s": HOLD_S,
                "left_position_error_mean_m": float(np.mean(left_errors)) if left_errors else None,
                "right_position_error_mean_m": float(np.mean(right_errors)) if right_errors else None,
                "left_position_error_p95_m": percentile(left_errors, 95), "right_position_error_p95_m": percentile(right_errors, 95),
                "left_position_error_max_m": max(left_errors, default=float("nan")), "right_position_error_max_m": max(right_errors, default=float("nan")),
                "left_orientation_error_p95_deg": percentile(left_ori_errors, 95), "right_orientation_error_p95_deg": percentile(right_ori_errors, 95),
                "torque_ratio_max": max((row["torque_ratio_max"] for row in rows), default=float("nan")),
                "joint_margin_min": min((row["joint_margin_min"] for row in rows), default=float("nan")),
                "root_roll_max_abs_deg": math.degrees(max((abs(row["root_roll_rad"]) for row in rows), default=float("nan"))),
                "root_pitch_max_abs_deg": math.degrees(max((abs(row["root_pitch_rad"]) for row in rows), default=float("nan"))),
                "base_drift_max_m": float(np.max(np.linalg.norm(root_positions[:, :2] - root_positions[0, :2], axis=1))) if root_positions.size else None,
                "yaw_drift_max_deg": math.degrees(float(np.max(np.abs(root_yaws - root_yaws[0])))) if root_yaws.size else None,
                "fixed_ik_target_max_minus_min": float(np.max(np.ptp(fixed_array, axis=0))) if fixed_array.size else None,
                "applied_upper_target_max_minus_min": float(np.max(np.ptp(target_actual_matrix[:, 15:], axis=0))) if target_actual_matrix.size else None,
                "upper_target_resample_count": 0, "upper_residual_action_enabled": True,
                "runtime_self_collision": runtime_self_collision, "runtime_non_hand_virtual_box_overlap": runtime_illegal_overlap,
                "command_route": command_rows, "hand_telemetry": hand_rows, "time_series": rows,
                "hold_sample_count": len(hold_rows), "termination_reason": termination_reason,
                "candidate_wall_time_s": time.monotonic() - candidate_start,
            }
            summaries.append(summary)
            atomic_json(run_root / f"{summary['candidate_id']}.json", summary)
    finally:
        writer.release()

    csv_path = run_root / "rear_contact_candidate_sweep.csv"
    csv_fields = ["candidate_id", "d_m", "z_m", "half_separation_m", "runtime_status", "candidate_pass",
                  "ik_position_residual_max_m", "left_position_error_p95_m", "right_position_error_p95_m",
                  "left_orientation_error_p95_deg", "right_orientation_error_p95_deg", "torque_ratio_max",
                  "joint_margin_min", "root_roll_max_abs_deg", "root_pitch_max_abs_deg", "base_drift_max_m",
                  "yaw_drift_max_deg", "fixed_ik_target_max_minus_min", "upper_target_resample_count", "termination_reason"]
    with csv_path.open("w", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=csv_fields); output.writeheader()
        for row in summaries:
            output.writerow({
                "candidate_id": row["candidate_id"], "d_m": row["left_contact_point_world_m"][0],
                "z_m": row["left_contact_point_world_m"][2], "half_separation_m": row["left_contact_point_world_m"][1],
                **{field: row.get(field) for field in csv_fields[4:]},
            })
    passing = [row for row in summaries if row["candidate_pass"]]
    passing.sort(key=lambda row: (
        row["static_non_hand_virtual_box_overlap_names"], row["static_min_joint_margin"],
        max(row["left_position_error_p95_m"], row["right_position_error_p95_m"]),
        abs(row["left_contact_point_world_m"][0] - 0.35),
        abs(row["left_contact_point_world_m"][2] - 0.45),
        abs(row["left_contact_point_world_m"][1] - 0.15),
    ))
    selected = passing[0] if passing else None
    selected_payload = {
        "CP2A_STATUS": "PASS" if selected else "BOX_HEIGHT_0P6_REAR_CONTACT_WORKSPACE_NOT_QUALIFIED",
        "template": "REAR_CENTER_BIMANUAL", "selected_candidate_id": selected["candidate_id"] if selected else None,
        "selection_basis": "no_overlap_margin_error_perturbation_symmetry_nominal_distance",
        "selected_candidate": selected,
        "cp2b_authorized": bool(selected), "cp2b_started": False,
    }
    atomic_json(run_root / "selected_rear_contact_template.json", selected_payload)
    atomic_json(run_root / "upper_target_values.json", {
        "target_mode": "FIXED_OFFICIAL_EE_IK_TARGET_PER_CANDIDATE",
        "joint_names": list(OFFICIAL_POLICY_JOINT_ORDER[15:]),
        "candidate_targets_source": "rear_contact_candidate_sweep.json",
        "upper_residual_action_enabled": True, "upper_target_resample_count": 0,
    })
    sweep_payload = {
        "status": "COMPLETE", "CP2A_STATUS": selected_payload["CP2A_STATUS"], "candidate_count": len(summaries),
        "passed_count": len(passing), "official_commit": OFFICIAL_COMMIT, "onnx": str(ONNX),
        "onnx_sha256": sha256(ONNX), "frozen_usd": str(FROZEN_USD), "frozen_usd_sha256": sha256(FROZEN_USD),
        "contact_geometry": CONTACT_GEOMETRY, "grid": {"d_m": list(GRID_D), "z_m": list(GRID_Z), "half_separation_m": list(GRID_S)},
        "thresholds": {"position_p95_m": 0.05, "orientation_p95_deg": 15.0, "torque_ratio_max": 0.80,
                       "root_roll_pitch_deg": 10.0, "base_drift_m": 0.05, "yaw_drift_deg": 5.0},
        "candidates": summaries, "selected": selected_payload,
        "video": str(video_path), "video_frames": video_frames, "video_fps": VIDEO_FPS,
        "no_physical_box": True, "no_external_force": True, "no_randomization": True,
    }
    atomic_json(run_root / "rear_contact_candidate_sweep.json", sweep_payload)
    report = [
        "# CP2A Rear Contact Reachability Report", "", f"Status: `{selected_payload['CP2A_STATUS']}`", "",
        "This is a no-box, deterministic official ONNX Isaac Sim qualification sweep.",
        "The virtual box is visual only and has no collision or dynamics.", "",
        f"Candidates: {len(summaries)}; runtime passes: {len(passing)}.",
        f"Contact bodies: `{LEFT_FRAME}`, `{RIGHT_FRAME}`; patch forward axis: `+X`.",
        f"Video: `{video_path}` ({video_frames} frames at {VIDEO_FPS:g} FPS).", "",
        "CP2B is not started automatically unless a candidate passes every development gate.",
    ]
    (run_root / "rear_contact_reachability_report.md").write_text("\n".join(report) + "\n")
    atomic_json(video_root / "video_manifest.json", {
        "type": "CP2A_REAR_CONTACT_SWEEP", "video": str(video_path), "video_frames": video_frames,
        "fps": VIDEO_FPS, "candidate_count": len(summaries), "cases": [row["candidate_id"] for row in summaries],
        "no_physical_box": True, "target_actual_markers": True, "contact_geometry": CONTACT_GEOMETRY,
    })
    state.update({"STATUS": "CP2A_COMPLETE", "CP2A_STATUS": selected_payload["CP2A_STATUS"],
                  "CURRENT_STAGE": "STOPPED_AFTER_CP2A", "PASSED_COUNT": len(passing),
                  "CP2B_STARTED": False})
    atomic_json(status_path, state); heartbeat(heartbeat_path, "STOPPED_AFTER_CP2A", passed_count=len(passing))
    for item in (left_foot, right_foot, all_contacts, robot, camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    for _ in range(5):
        simulation_app.update()
    left_foot = right_foot = all_contacts = robot = camera = sim = policy = None
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--upper-target-values", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
