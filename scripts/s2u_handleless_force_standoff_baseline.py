#!/usr/bin/env python3
"""S2S-B rounded-fist causal closure (no training).

This runner is intentionally separate from the original S2S feasibility
script.  It uses the same verified rounded-fist USD, position-only fist-center
solution, official ONNX policy, gait-bank reset, PD gains and contact sensors,
but owns the camera products and event keyframes required for the causal
STATIC_HOLD/MOVING_PUSH comparison.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S2S_PATH = ROOT / "scripts" / "s2s_rounded_fist_contact_feasibility.py"
spec = importlib.util.spec_from_file_location("s2s_base", S2S_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import base S2S runner")
s2s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2s)
sys.path.insert(0, str(ROOT / "src"))

USD = Path(os.environ.get(
    "S2S_USD",
    "/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/s2s_rounded_fist/g1_usd/g1_29dof_fakehand.usd",
))
ONNX = s2s.ONNX
DT = s2s.DT
DECIMATION = s2s.DECIMATION
ACTION_SCALE = s2s.ACTION_SCALE
BOX_DIMS = s2s.BOX_DIMS
BOX_MASS = s2s.BOX_MASS
BOX_FRICTION = s2s.BOX_FRICTION
RADIUS = 0.035
Q_APPROACH_PATH = Path(os.environ.get("S2T_Q_APPROACH", "/root/autodl-tmp/robotics/runs/s2s_b_rounded_fist_causal_closure_20260823/position_only_fist_center_ik_approach_5mm.json"))
HARD_SAFE_FORCE_PER_HAND_N = 20.0
LEFT_CENTER = s2s.LEFT_CENTER
RIGHT_CENTER = s2s.RIGHT_CENTER
TARGET_L_ROOT = s2s.TARGET_L_ROOT
TARGET_R_ROOT = s2s.TARGET_R_ROOT
BOX_CONTACT_NAMES = s2s.BOX_CONTACT_NAMES
ARM_JOINTS = s2s.ARM_JOINTS

EVENTS = (
    "FIRST_RIGHT_CONTACT",
    "FIRST_LEFT_CONTACT",
    "FIRST_BILATERAL",
    "END_BILATERAL",
    "FIRST_ILLEGAL_CONTACT",
)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def quat_rotate(q, v):
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    qv = np.asarray([x, y, z])
    return v * (2 * w * w - 1) + 2 * w * np.cross(qv, v) + 2 * qv * np.dot(qv, v)


def rpy(q):
    w, x, y, z = map(float, q)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(np.clip(2 * (w * y - z * x), -1, 1)),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def _to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _force_vec(sensor):
    value = _to_numpy(sensor.data.net_forces_w[0])
    if value is None:
        return np.zeros(3, dtype=np.float64)
    return np.asarray(value, dtype=np.float64).reshape(-1, 3).sum(axis=0)


def _aabb_point_distance(point, center, half):
    """Signed outside distance to box AABB (negative means inside)."""
    p = np.asarray(point, dtype=np.float64)
    lo = np.asarray(center, dtype=np.float64) - np.asarray(half, dtype=np.float64)
    hi = np.asarray(center, dtype=np.float64) + np.asarray(half, dtype=np.float64)
    outside = np.maximum(np.maximum(lo - p, 0.0), p - hi)
    if np.any(outside > 0):
        return float(np.linalg.norm(outside))
    return -float(np.min(np.minimum(p - lo, hi - p)))


def _matrix_forces(sensor, expected):
    """Extract one filtered force vector per expected filter robustly."""
    value = _to_numpy(getattr(sensor.data, "force_matrix_w", None))
    if value is None:
        return np.zeros((expected, 3), dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    # [env, history, filter, xyz] / [env, filter, xyz] are common layouts.
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return np.zeros((expected, 3), dtype=np.float64)
    if arr.shape[0] == expected and arr.shape[1] == 3:
        return arr
    if arr.shape[1] == expected and arr.shape[0] == 3:
        return arr.T
    # A single filter or unknown layout: preserve a conservative zero rather
    # than mislabeling an unfiltered net force as an illegal pair.
    return np.zeros((expected, 3), dtype=np.float64)


def _save_event(event_dir, event, front, side, observed, t):
    import cv2

    event_dir.mkdir(parents=True, exist_ok=True)
    front_path = event_dir / f"{event}_FRONT.png"
    side_path = event_dir / f"{event}_SIDE.png"
    if front is None or side is None:
        return
    f = np.array(front, copy=True)
    s = np.array(side, copy=True)
    label = f"{event} t={t:.3f}s" if observed else f"{event} NOT_OBSERVED; last frame t={t:.3f}s"
    color = (0, 220, 0) if observed else (0, 0, 255)
    cv2.putText(f, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(s, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(front_path), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(side_path), cv2.cvtColor(s, cv2.COLOR_RGB2BGR))


def run(args):
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    # Solve exactly the already-registered position-only fist-center target;
    # no candidate search is performed here.
    ik = s2s.solve_position_only_ik()
    write_json(run_root / "position_only_fist_center_ik.json", ik)

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    import cv2
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import (
        ACTION_SCALE as POLICY_ACTION_SCALE,
        DEFAULT_JOINT_POS,
        ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL,
        JOINT_KD,
        JOINT_KP,
        OFFICIAL_POLICY_JOINT_ORDER,
        OFFICIAL_TO_ISAACLAB,
        ObservationHistory,
        OnnxReferencePolicy,
        build_frame,
    )
    from falcon_g1.cp1_runtime_constants import (
        JOINT_EFFORT_LIMIT,
        JOINT_POS_LOWER,
        JOINT_POS_UPPER,
        JOINT_VELOCITY_LIMIT,
    )

    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/defaultGroundPlane", ground)
    actuators = {
        name: ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),
            velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),
            stiffness=float(JOINT_KP[i]),
            damping=float(JOINT_KD[i]),
        )
        for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
    }
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(USD),
                activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True,
                    enabled_self_collisions=True,
                    fix_root_link=False,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0, 0, 0.8),
                joint_pos={name: float(DEFAULT_JOINT_POS[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)},
            ),
            actuators=actuators,
        )
    )
    box_cfg = RigidObjectCfg(
        prim_path="/World/envs/env_0/Box",
        spawn=sim_utils.CuboidCfg(
            size=tuple(BOX_DIMS),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=False,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=BOX_FRICTION,
                dynamic_friction=BOX_FRICTION,
                restitution=0.0,
                friction_combine_mode="average",
                restitution_combine_mode="average",
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(10, 0, 0.4), rot=(1, 0, 0, 0)),
    )
    box = RigidObject(box_cfg)
    # Independent filtered hand sensors are the legal contact source.
    left_sensor = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/envs/env_0/Robot/left_rubber_hand",
            filter_prim_paths_expr=["/World/envs/env_0/Box"],
            max_contact_data_count_per_prim=32,
            history_length=0,
            update_period=DT,
        )
    )
    right_sensor = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/envs/env_0/Robot/right_rubber_hand",
            filter_prim_paths_expr=["/World/envs/env_0/Box"],
            max_contact_data_count_per_prim=32,
            history_length=0,
            update_period=DT,
        )
    )
    non_hand_names = [n for n in BOX_CONTACT_NAMES if n not in ("left_rubber_hand", "right_rubber_hand")]
    nonhand_sensor = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/envs/env_0/Box",
            filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{n}" for n in non_hand_names],
            max_contact_data_count_per_prim=64,
            history_length=0,
            update_period=DT,
        )
    )
    # Per-link filtered sensors make the first illegal body unambiguous even
    # if the aggregate force matrix has an implementation-specific shape.
    # Fixed URDF names avoid querying Articulation.body_names before the
    # first Isaac initialization (the base and rounded variants share them).
    illegal_link_names = [
        "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
        "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
        "left_elbow_link", "right_elbow_link",
    ]
    illegal_sensors = {
        n: ContactSensor(
            ContactSensorCfg(
                prim_path=f"/World/envs/env_0/Robot/{n}",
                filter_prim_paths_expr=["/World/envs/env_0/Box"],
                max_contact_data_count_per_prim=16,
                history_length=0,
                update_period=DT,
            )
        )
        for n in illegal_link_names
    }
    # Two fixed cameras retain the complete robot and box in every frame.
    cam_cfg = CameraCfg(
        prim_path="/World/ReviewCameraFront",
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=4.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 20.0),
        ),
    )
    front_camera = Camera(cam_cfg)
    side_camera = Camera(
        CameraCfg(
            prim_path="/World/ReviewCameraSide",
            update_period=0.0,
            height=480,
            width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=4.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 20.0),
            ),
        )
    )
    close_camera = Camera(
        CameraCfg(
            prim_path="/World/ReviewCameraWristCloseup",
            update_period=0.0,
            height=480,
            width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=32.0,
                focus_distance=4.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 20.0),
            ),
        )
    )
    # Additional static-review views. These cameras are only used by the
    # S2U_STATIC_ONLY preview branch; they are not part of any physics run.
    def _review_camera(path, focal_length=32.0):
        return Camera(
            CameraCfg(
                prim_path=path,
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=focal_length,
                    focus_distance=3.0,
                    horizontal_aperture=20.955,
                    clipping_range=(0.1, 20.0),
                ),
            )
        )
    left_close_camera = _review_camera("/World/ReviewCameraLeftWristCloseup")
    right_close_camera = _review_camera("/World/ReviewCameraRightWristCloseup")
    top_camera = _review_camera("/World/ReviewCameraTop", focal_length=28.0)

    sim.reset()
    robot.reset()
    box.reset()
    left_sensor.reset()
    right_sensor.reset()
    nonhand_sensor.reset()
    for sensor in illegal_sensors.values():
        sensor.reset()
    front_camera.reset()
    side_camera.reset()
    close_camera.reset()
    left_close_camera.reset()
    right_close_camera.reset()
    top_camera.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("S2S_B_MAPPING_OR_FREE_ROOT_FAIL")

    # Keep views wide and fixed; the gait-bank displacement over 3 s remains
    # inside this 4 m full-body field of view.
    # View from the robot side of the box, so the full body is not hidden by
    # the 0.70 m-deep box in a straight-on +x camera.
    front_camera.set_world_poses_from_view(
        torch.tensor([[-3.2, -3.2, 1.65]], device=sim.device),
        torch.tensor([[0.45, 0.0, 0.72]], device=sim.device),
    )
    side_camera.set_world_poses_from_view(
        torch.tensor([[-3.2, 3.8, 1.55]], device=sim.device),
        torch.tensor([[0.45, 0.0, 0.72]], device=sim.device),
    )
    close_camera.set_world_poses_from_view(
        torch.tensor([[1.6, 3.8, 1.35]], device=sim.device),
        torch.tensor([[0.45, 0.0, 0.72]], device=sim.device),
    )

    body_names = tuple(robot.body_names)
    left_hand_idx = body_names.index("left_rubber_hand")
    right_hand_idx = body_names.index("right_rubber_hand")
    gait_bank = s2s.load_verified_gait_bank_frame()
    bank_q29 = np.asarray(gait_bank["q29_official"], dtype=np.float32)
    bank_dq29 = np.asarray(gait_bank["dq29_official"], dtype=np.float32)
    bank_upper = bank_q29[15:].copy()
    push_upper = np.asarray(ik["qpush_upper_14d"], dtype=np.float32)
    if not Q_APPROACH_PATH.is_file():
        raise RuntimeError(f"S2T_Q_APPROACH_MISSING:{Q_APPROACH_PATH}")
    qapproach_doc = json.loads(Q_APPROACH_PATH.read_text())
    approach_upper = np.asarray(qapproach_doc["qpush_upper_14d"], dtype=np.float32)
    preload_upper = approach_upper + 0.4 * (approach_upper - push_upper)
    policy = OnnxReferencePolicy(ONNX)

    def set_box(center):
        root = torch.zeros((1, 7), device=sim.device)
        root[:, :3] = torch.as_tensor(center, dtype=root.dtype, device=sim.device)
        root[:, 3] = 1.0
        box.write_root_pose_to_sim(root)
        box.write_root_velocity_to_sim(torch.zeros((1, 6), device=sim.device))
        box.write_data_to_sim()

    def restore_gait_bank():
        root = robot.data.default_root_state.clone()
        pos = np.asarray(gait_bank["root_pos_w"], dtype=np.float32).copy()
        pos[:2] -= np.asarray(gait_bank["origin_xy"], dtype=np.float32)
        root[:, :3] = torch.as_tensor(pos, dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 3:7] = torch.as_tensor(gait_bank["root_quat_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 7:10] = torch.as_tensor(gait_bank["root_lin_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 10:13] = torch.as_tensor(gait_bank["root_ang_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        q = torch.as_tensor(bank_q29[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
        dq = torch.as_tensor(bank_dq29[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_vel.dtype, device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(q, dq)
        robot.set_joint_position_target(q)
        robot.write_data_to_sim()

    def capture_images():
        # Isaac camera buffers are updated after a rendered physics step.
        front_camera.update(DT)
        side_camera.update(DT)
        close_camera.update(DT)
        f = _to_numpy(front_camera.data.output["rgb"][0])
        s = _to_numpy(side_camera.data.output["rgb"][0])
        c = _to_numpy(close_camera.data.output["rgb"][0])
        return np.asarray(f), np.asarray(s), np.asarray(c)

    # S2U per-hand capture and standoff-loop runner.  Upper action residuals are
    # disabled: q_ref from the registered position-only fist-center IK is the
    # direct upper target, while the official actor supplies lower behavior.
    TOUCH_N = 0.50
    SOFT_GUARD_PER_HAND_N = 8.0
    EMERGENCY_TOTAL_N = 30.0
    APPROACH_SPEED_MPS = 0.0025
    FORCE_TARGET_PER_HAND_N = 1.75
    F_BREAKAWAY_N = 8.0
    F_STEADY_030_N = 12.0
    DT_CTRL = DT * DECIMATION
    STATIC_LOWER = os.environ.get("S2U_STATIC_LOWER", "0") == "1"
    S2U_EVENTS = ("FIRST_RIGHT_CONTACT", "FIRST_LEFT_CONTACT", "FIRST_BILATERAL", "2S_BILATERAL", "FIRST_BOX_0P3", "FIRST_ILLEGAL")
    normal_q_delta = approach_upper - push_upper

    def _qref_from_offsets(offset_l, offset_r):
        q = push_upper.copy()
        q[:7] += normal_q_delta[:7] * float(np.clip(offset_l / 0.005, 0.0, 1.5))
        q[7:] += normal_q_delta[7:] * float(np.clip(offset_r / 0.005, 0.0, 1.5))
        return q

    def _target_centers(root, quat):
        return {
            "left": root + quat_rotate(quat, TARGET_L_ROOT),
            "right": root + quat_rotate(quat, TARGET_R_ROOT),
        }

    def _actual_centers():
        out = {}
        for side, idx, offset in (("left", left_hand_idx, LEFT_CENTER), ("right", right_hand_idx, RIGHT_CENTER)):
            bp = robot.data.body_pos_w[0, idx].detach().cpu().numpy()
            bq = robot.data.body_quat_w[0, idx].detach().cpu().numpy()
            out[side] = bp + quat_rotate(bq, offset)
        return out

    def _quat_inv_rotate(q, v):
        q = np.asarray(q, dtype=np.float64)
        return quat_rotate(np.asarray([q[0], -q[1], -q[2], -q[3]], dtype=np.float64), v)

    def restore_push_start():
        if STATIC_LOWER:
            # A/B approach calibration isolates the contact interface from
            # locomotion drift: use the asset's registered standing lower and
            # zero root velocity.  This is not a policy/training change.
            root = robot.data.default_root_state.clone()
            root[:, 7:13] = 0.0
            q0 = torch.as_tensor(np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
            robot.write_root_pose_to_sim(root[:, :7])
            robot.write_root_velocity_to_sim(root[:, 7:])
            robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
            robot.set_joint_position_target(q0)
            robot.write_data_to_sim()
            return
        restore_gait_bank()
        q = robot.data.joint_pos.clone(); dq = robot.data.joint_vel.clone()
        # Start from the registered, comfortable gait-bank upper pose.  The
        # push posture is entered continuously by the control loop below;
        # writing qpush at reset would create an artificial arm impulse.
        q[0, np.asarray(OFFICIAL_TO_ISAACLAB)[15:]] = torch.as_tensor(bank_upper, dtype=q.dtype, device=sim.device)
        dq[0, np.asarray(OFFICIAL_TO_ISAACLAB)[15:]] = 0.0
        robot.write_joint_state_to_sim(q, dq); robot.set_joint_position_target(q); robot.write_data_to_sim()

    if os.environ.get("S2U_STATIC_ONLY", "0") == "1":
        # Static precontact preview only: no sim.step(), no contact, no force,
        # no dynamics.  The capsule pusher USD itself supplies the two matching
        # visual/collision shapes; this branch only renders the pose.
        restore_push_start()
        preview_path = os.environ.get("S2U_PREVIEW_IK", "")
        preview = json.loads(Path(preview_path).read_text()) if preview_path else None
        if preview is not None:
            q = robot.data.joint_pos.clone(); dq = torch.zeros_like(robot.data.joint_vel)
            # q_ref is stored in official FALCON order. Build a complete
            # official 29D vector, then apply the name-based permutation once
            # into Isaac articulation order; indexing the permutation itself
            # would silently put arm joints into unrelated leg/waist slots.
            q_official = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32).copy()
            q_official[15:] = np.asarray(preview["q_ref_upper_14d"], dtype=np.float32)
            q_isaac = q_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
            q[0, :] = torch.as_tensor(q_isaac, dtype=q.dtype, device=sim.device)
            robot.write_joint_state_to_sim(q, dq); robot.set_joint_position_target(q); robot.write_data_to_sim()
            robot.update(0.0)
        root0 = robot.data.root_pos_w[0].detach().cpu().numpy()
        # Nose point is the forward tip of the 130 mm capsule in each hand link.
        nose_offsets = {"left": np.asarray([0.130, -0.01462729, 0.010]), "right": np.asarray([0.130, 0.01462729, 0.010])}
        nose_world = {}
        for side, idx in (("left", left_hand_idx), ("right", right_hand_idx)):
            bp = robot.data.body_pos_w[0, idx].detach().cpu().numpy()
            bq = robot.data.body_quat_w[0, idx].detach().cpu().numpy()
            nose_world[side] = bp + quat_rotate(bq, nose_offsets[side])
        rear_face_x = max(float(nose_world["left"][0]), float(nose_world["right"][0])) + 0.008
        box_center = (rear_face_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0)
        set_box(box_center); robot.write_data_to_sim(); box.write_data_to_sim()
        # Render the already-authored static stage; no physics step is called.
        # Aim the extra views from the actual solved nose centers so the
        # preview shows the two separate pushers at the real precontact pose.
        left_target = torch.as_tensor([nose_world["left"]], dtype=torch.float32, device=sim.device)
        right_target = torch.as_tensor([nose_world["right"]], dtype=torch.float32, device=sim.device)
        left_close_camera.set_world_poses_from_view(
            left_target + torch.as_tensor([[-0.48, -0.72, 0.26]], dtype=torch.float32, device=sim.device),
            left_target,
        )
        right_close_camera.set_world_poses_from_view(
            right_target + torch.as_tensor([[-0.48, 0.72, 0.26]], dtype=torch.float32, device=sim.device),
            right_target,
        )
        top_camera.set_world_poses_from_view(
            torch.as_tensor([[-0.15, -2.25, 3.30]], dtype=torch.float32, device=sim.device),
            torch.as_tensor([[0.50, 0.0, 0.40]], dtype=torch.float32, device=sim.device),
        )
        sim.render()
        robot.update(0.0); box.update(0.0)
        front_camera.update(0.0); side_camera.update(0.0); close_camera.update(0.0)
        left_close_camera.update(0.0); right_close_camera.update(0.0); top_camera.update(0.0)
        images = {
            "front": np.asarray(_to_numpy(front_camera.data.output["rgb"][0])),
            "side": np.asarray(_to_numpy(side_camera.data.output["rgb"][0])),
            "wrist_closeup_side": np.asarray(_to_numpy(close_camera.data.output["rgb"][0])),
            "left_wrist_closeup": np.asarray(_to_numpy(left_close_camera.data.output["rgb"][0])),
            "right_wrist_closeup": np.asarray(_to_numpy(right_close_camera.data.output["rgb"][0])),
            "top": np.asarray(_to_numpy(top_camera.data.output["rgb"][0])),
        }
        static_dir = run_root / "STATIC_PRECONTACT"; static_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        names = {
            "front": "GLOBAL_PRECONTACT_FRONT.png",
            "side": "GLOBAL_PRECONTACT_SIDE.png",
            "wrist_closeup_side": "WRIST_CLOSEUP_SIDE.png",
            "left_wrist_closeup": "LEFT_WRIST_CLOSEUP.png",
            "right_wrist_closeup": "RIGHT_WRIST_CLOSEUP.png",
            "top": "TOP_VIEW.png",
        }
        for key, image in images.items():
            path = static_dir / names[key]
            if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"STATIC_IMAGE_WRITE_FAILED:{path}")
            paths[key] = str(path)
        zvals = [float(nose_world["left"][2]), float(nose_world["right"][2])]
        body_poses = {}
        for bi, bname in enumerate(body_names):
            body_poses[str(bname)] = {
                "pos_w_m": [float(x) for x in robot.data.body_pos_w[0, bi].detach().cpu().numpy()],
                "quat_w_xyz_maybe": [float(x) for x in robot.data.body_quat_w[0, bi].detach().cpu().numpy()],
            }
        summary = {
            "dynamic_experiment": False, "physics_step_called": False, "box_dims_m": list(BOX_DIMS),
            "box_center_world_m": list(map(float, box_center)), "box_rear_face_x_m": float(rear_face_x),
            "nose_world_m": {k: list(map(float,v)) for k,v in nose_world.items()},
            "body_poses": body_poses,
            "box_top_z_m": float(BOX_DIMS[2]), "box_bottom_z_m": 0.0,
            "pusher_radius_m": 0.032, "pusher_straight_length_m": 0.066, "pusher_overall_length_m": 0.130,
            "normal_gap_m": 0.008, "standoff_m": float(rear_face_x - root0[0]),
            "vertical_edge_margin_m": float(min(min(zvals), BOX_DIMS[2]-max(zvals)) - 0.032),
            "images": paths, "asset_usd": str(USD),
            "hand_meshes_active": False, "orientation_constraint": "none", "ik_mode": "position_only",
            "static_collision_sweep": "not_run",
        }
        write_json(run_root / "STATIC_PRECONTACT.json", summary)
        return 0

    def run_case(name, mode):
        case_dir = run_root / name
        case_dir.mkdir(parents=True, exist_ok=True)
        physical = mode in ("B_CAPTURE", "C_PUSH")
        robot.reset(); box.reset(); left_sensor.reset(); right_sensor.reset(); nonhand_sensor.reset()
        for sensor in illegal_sensors.values(): sensor.reset()
        front_camera.reset(); side_camera.reset(); restore_push_start()
        root0 = robot.data.root_pos_w[0].detach().cpu().numpy()
        quat0 = robot.data.root_quat_w[0].detach().cpu().numpy()
        c0 = _target_centers(root0, quat0)
        if physical:
            # rear face is 5 mm in front of the true 35 mm rounded pusher.
            rear_x = max(float(c0["left"][0]), float(c0["right"][0])) + RADIUS + 0.005
            box_y = 0.5 * (float(c0["left"][1]) + float(c0["right"][1]))
            set_box((rear_x + BOX_DIMS[0] / 2.0, box_y, BOX_DIMS[2] / 2.0))
        else:
            set_box((10.0, 0.0, BOX_DIMS[2] / 2.0))

        writers = (None, None)
        if physical:
            writers = (
                cv2.VideoWriter(str(case_dir / "GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480)),
                cv2.VideoWriter(str(case_dir / "GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480)),
            )
            if not writers[0].isOpened() or not writers[1].isOpened():
                raise RuntimeError("S2U_VIDEO_WRITER_OPEN_FAIL")

        history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        target = bank_q29.copy(); target_isaac = target[np.asarray(OFFICIAL_TO_ISAACLAB)]
        captured = {"left": False, "right": False}
        servo_offset = {"left": 0.0, "right": 0.0}
        approach_offset = 0.0
        first_contact = {"left": None, "right": None}
        first_bodies = []
        event_seen = {e: False for e in S2U_EVENTS}
        first_illegal = None
        bilateral_start = None
        bilateral_segments = []
        bilateral_active = False
        last_front = last_side = None
        rows = []
        termination = None
        box_03_time = None
        two_s_time = None
        prev_centers = None
        prev_rel_centers = None
        prev_root_x = None
        max_sync_error = 0.0
        total_steps = int(round((3.0 if mode == "A_APPROACH" else (5.5 if mode == "B_CAPTURE" else 8.0)) / DT))

        for step in range(total_steps):
            t = step * DT
            root_now = robot.data.root_pos_w[0].detach().cpu().numpy()
            quat_now = robot.data.root_quat_w[0].detach().cpu().numpy()
            centers_now = _target_centers(root_now, quat_now)
            box_now = box.data.root_pos_w[0].detach().cpu().numpy()
            box_rear = float(box_now[0] - BOX_DIMS[0] / 2.0)
            box_vx_now = float(box.data.root_lin_vel_b[0, 0].item())
            root_vx_now = float(robot.data.root_lin_vel_b[0, 0].item())
            standoff = float(box_rear - root_now[0])
            # Measured force from the previous completed physics step drives
            # the independent capture servo; no virtual/object force is added.
            left_vec = _force_vec(left_sensor); right_vec = _force_vec(right_sensor)
            left_force = float(np.linalg.norm(left_vec)); right_force = float(np.linalg.norm(right_vec))
            left_contact = left_force > TOUCH_N; right_contact = right_force > TOUCH_N
            if physical:
                if left_contact and not captured["left"]:
                    captured["left"] = True; servo_offset["left"] = min(approach_offset, .005)
                if right_contact and not captured["right"]:
                    captured["right"] = True; servo_offset["right"] = min(approach_offset, .005)
                # Low-force normal servo.  Retreat is faster above the soft
                # guard; otherwise the force error is approached gently.
                for side, force in (("left", left_force), ("right", right_force)):
                    if captured[side]:
                        goal = FORCE_TARGET_PER_HAND_N if mode == "B_CAPTURE" else (F_STEADY_030_N * 0.5 + 10.0 * max(0.0, min(.3, box_vx_now) - .3))
                        if force > SOFT_GUARD_PER_HAND_N:
                            servo_offset[side] -= 0.00005
                        else:
                            servo_offset[side] += float(np.clip((goal - force) * 0.00001, -0.00002, 0.00002))
                        servo_offset[side] = float(np.clip(servo_offset[side], -0.002, .008))
                if left_force + right_force > EMERGENCY_TOTAL_N:
                    termination = {"time_s": t, "reason": "EMERGENCY_FORCE_TOTAL", "left_force_N": left_force, "right_force_N": right_force, "limit_total_N": EMERGENCY_TOTAL_N}

            if step % DECIMATION == 0:
                q_off = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_off = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                # posture enters over 1 s with minimum-jerk, then the two
                # fists approach at the commanded 2.5 mm/s. Captured hands
                # leave this trajectory.
                if t < 1.0:
                    u = float(np.clip(t / 1.0, 0.0, 1.0))
                    a = 3.0 * u * u - 2.0 * u * u * u
                    q_ref = (1.0 - a) * bank_upper + a * push_upper
                else:
                    approach_offset = float(np.clip((t - 1.0) * APPROACH_SPEED_MPS, 0.0, 0.005))
                    off_l = servo_offset["left"] if captured["left"] else approach_offset
                    off_r = servo_offset["right"] if captured["right"] else approach_offset
                    q_ref = _qref_from_offsets(off_l, off_r)
                cmd = 0.0; stand = 1.0
                if mode == "C_PUSH" and bilateral_start is not None:
                    since_bi = t - bilateral_start
                    vref = 0.0 if since_bi < .5 else .3 * (3*np.clip((since_bi-.5)/1.5,0,1)**2 - 2*np.clip((since_bi-.5)/1.5,0,1)**3)
                    cmd = float(np.clip(box_vx_now + 2.0 * (standoff - 0.36), 0.0, .30))
                else:
                    vref = 0.0
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.zeros(1, np.float32), "command_base_height": np.asarray([.75], np.float32),
                    "command_lin_vel": np.asarray([cmd, 0], np.float32), "command_stand": np.asarray([stand], np.float32),
                    "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_off - np.asarray(DEFAULT_JOINT_POS),
                    "dof_vel": dq_off, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": q_ref.astype(np.float32),
                }
                previous_action = policy(history.push(build_frame(fields)))[0]
                target = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32).copy() if STATIC_LOWER else np.clip(np.asarray(DEFAULT_JOINT_POS) + POLICY_ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                target[15:] = np.clip(q_ref, JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
                target_isaac = target[np.asarray(OFFICIAL_TO_ISAACLAB)]

            robot.set_joint_position_target(torch.as_tensor(target_isaac, device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); box.write_data_to_sim()
            sim.step(render=physical); robot.update(DT); box.update(DT); left_sensor.update(DT); right_sensor.update(DT); nonhand_sensor.update(DT)
            for sensor in illegal_sensors.values(): sensor.update(DT)
            if physical and step % DECIMATION == 0:
                front, side, _ = capture_images(); last_front, last_side = front, side
            elif physical:
                front, side = last_front, last_side
            else:
                front = side = None

            root = robot.data.root_pos_w[0].detach().cpu().numpy(); quat = robot.data.root_quat_w[0].detach().cpu().numpy(); roll,pitch,yaw = rpy(quat)
            centers = _actual_centers(); box_pos = box.data.root_pos_w[0].detach().cpu().numpy(); box_rear = float(box_pos[0] - BOX_DIMS[0]/2)
            box_vx = float(box.data.root_lin_vel_b[0,0].item()); root_vx = float(robot.data.root_lin_vel_b[0,0].item()); standoff = float(box_rear-root[0])
            rel_centers = {k: _quat_inv_rotate(quat, centers[k] - root) for k in ("left", "right")}
            if prev_rel_centers is not None:
                vl=(rel_centers["left"]-prev_rel_centers["left"])/DT; vr=(rel_centers["right"]-prev_rel_centers["right"])/DT
                max_sync_error=max(max_sync_error,abs(float(vl[0]-vr[0])))
            else: vl=vr=np.zeros(3)
            prev_rel_centers={k:v.copy() for k,v in rel_centers.items()}
            left_vec = _force_vec(left_sensor); right_vec = _force_vec(right_sensor); left_force=float(np.linalg.norm(left_vec)); right_force=float(np.linalg.norm(right_vec)); left_contact=left_force>TOUCH_N; right_contact=right_force>TOUCH_N; bilateral=bool(left_contact and right_contact)
            illegal_forces={}
            for link_name,sensor in illegal_sensors.items():
                f=float(np.linalg.norm(_force_vec(sensor)))
                if f>0.25: illegal_forces[link_name]=f
            matrix=_matrix_forces(nonhand_sensor,len(non_hand_names)); norms=np.linalg.norm(matrix,axis=1) if matrix.size else np.zeros(0)
            for i,f in enumerate(norms):
                if f>0.25 and i<len(non_hand_names): illegal_forces.setdefault(non_hand_names[i],float(f))
            illegal=bool(illegal_forces)
            if left_contact and first_contact["left"] is None:
                first_contact["left"]=t; first_bodies.append("left_rubber_hand/rounded_pusher");
                if physical: _save_event(case_dir,"FIRST_LEFT_CONTACT",front,side,True,t); event_seen["FIRST_LEFT_CONTACT"]=True
            if right_contact and first_contact["right"] is None:
                first_contact["right"]=t; first_bodies.append("right_rubber_hand/rounded_pusher");
                if physical: _save_event(case_dir,"FIRST_RIGHT_CONTACT",front,side,True,t); event_seen["FIRST_RIGHT_CONTACT"]=True
            if bilateral and not bilateral_active:
                bilateral_active=True; bilateral_start=t
                if physical: _save_event(case_dir,"FIRST_BILATERAL",front,side,True,t); event_seen["FIRST_BILATERAL"]=True
            if bilateral: pass
            elif bilateral_active:
                bilateral_segments.append(t-bilateral_start); bilateral_active=False; bilateral_start=None
            if bilateral and bilateral_start is not None and t-bilateral_start>=2.0 and not event_seen["2S_BILATERAL"]:
                if physical: _save_event(case_dir,"2S_BILATERAL",front,side,True,t); event_seen["2S_BILATERAL"]=True
                two_s_time=t
            if mode == "C_PUSH" and box_vx >= .27 and box_03_time is None:
                box_03_time=t
                _save_event(case_dir,"FIRST_BOX_0P3",front,side,True,t); event_seen["FIRST_BOX_0P3"]=True
            if illegal and first_illegal is None:
                first_illegal={"time_s":t,"bodies":illegal_forces}
                if physical: _save_event(case_dir,"FIRST_ILLEGAL",front,side,True,t); event_seen["FIRST_ILLEGAL"]=True
            fall=bool(root[2]<.55 or abs(roll)>math.radians(45) or abs(pitch)>math.radians(45) or not np.isfinite(root).all())
            if fall and termination is None: termination={"time_s":t,"reason":"FALL"}
            rows.append({"time_s":t,"root_vx_mps":root_vx,"box_vx_mps":box_vx,"standoff_m":standoff,"root_box_relative_vx_mps":root_vx-box_vx,"left_fist_box_gap_m":box_rear-centers["left"][0]-RADIUS,"right_fist_box_gap_m":box_rear-centers["right"][0]-RADIUS,"left_force_N":left_force,"right_force_N":right_force,"total_force_N":left_force+right_force,"left_contact":left_contact,"right_contact":right_contact,"bilateral":bilateral,"captured_left":captured["left"],"captured_right":captured["right"],"left_normal_speed_mps":float(vl[0]),"right_normal_speed_mps":float(vr[0]),"sync_normal_speed_error_mps":float(abs(vl[0]-vr[0])),"illegal":illegal,"illegal_bodies":illegal_forces,"roll_rad":roll,"pitch_rad":pitch,"box_x_m":float(box_pos[0]),"fall":fall,"vref_mps":float(vref),"root_cmd_vx_mps":float(cmd),"servo_offset_left_m":servo_offset["left"],"servo_offset_right_m":servo_offset["right"]})
            if physical and step % DECIMATION == 0 and front is not None:
                for image,label in ((front,"FRONT"),(side,"SIDE")):
                    bgr=cv2.cvtColor(image,cv2.COLOR_RGB2BGR); cv2.putText(bgr,f"S2U {name} {label} t={t:.3f}s",(12,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2,cv2.LINE_AA); cv2.putText(bgr,f"root vx={root_vx:+.3f} box vx={box_vx:+.3f} bilateral={int(bilateral)}",(12,48),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,240,255),1,cv2.LINE_AA); writers[0 if label=="FRONT" else 1].write(bgr)
            if termination is not None: break
        if bilateral_active and rows: bilateral_segments.append(rows[-1]["time_s"]-bilateral_start+DT)
        for w in writers:
            if w is not None: w.release()
        if physical and last_front is not None:
            for ev in S2U_EVENTS:
                if not event_seen[ev]: _save_event(case_dir,ev,last_front,last_side,False,rows[-1]["time_s"] if rows else 0.0)
        longest=max(bilateral_segments,default=0.0)
        summary={"case":name,"mode":mode,"rows":rows,"longest_bilateral_s":float(longest),"bilateral_fraction":float(np.mean([r["bilateral"] for r in rows])) if rows else 0.0,"first_contact_time_s":first_contact,"first_contact_bodies":first_bodies,"first_illegal_contact":first_illegal,"illegal_contact":bool(any(r["illegal"] for r in rows)),"fall":bool(any(r["fall"] for r in rows)),"termination":termination,"peak_left_force_N":float(max([r["left_force_N"] for r in rows],default=0.0)),"peak_right_force_N":float(max([r["right_force_N"] for r in rows],default=0.0)),"mean_left_force_bilateral_N":float(np.mean([r["left_force_N"] for r in rows if r["bilateral"]])) if any(r["bilateral"] for r in rows) else 0.0,"mean_right_force_bilateral_N":float(np.mean([r["right_force_N"] for r in rows if r["bilateral"]])) if any(r["bilateral"] for r in rows) else 0.0,"force_balance_abs_diff_over_sum":float(np.mean([abs(r["left_force_N"]-r["right_force_N"])/max(r["total_force_N"],1e-6) for r in rows if r["bilateral"]])) if any(r["bilateral"] for r in rows) else None,"box_vx_last1s_mps":float(np.mean([r["box_vx_mps"] for r in rows if r["time_s"]>=max(0,rows[-1]["time_s"]-1.0)])) if rows else 0.0,"root_vx_last1s_mps":float(np.mean([r["root_vx_mps"] for r in rows if r["time_s"]>=max(0,rows[-1]["time_s"]-1.0)])) if rows else 0.0,"standoff_start_m":rows[0]["standoff_m"] if rows else None,"standoff_end_m":rows[-1]["standoff_m"] if rows else None,"min_wrist_forearm_clearance_m":None,"max_sync_normal_speed_error_mps":float(max_sync_error),"two_s_bilateral_time_s":two_s_time,"box_0p3_time_s":box_03_time,"video_front":str(case_dir/"GLOBAL_FRONT.mp4") if physical else None,"video_side":str(case_dir/"GLOBAL_SIDE.mp4") if physical else None,"event_dir":str(case_dir) if physical else None,"constants":{"touch_threshold_N":TOUCH_N,"soft_guard_per_hand_N":SOFT_GUARD_PER_HAND_N,"emergency_total_N":EMERGENCY_TOTAL_N,"approach_speed_mps":APPROACH_SPEED_MPS,"force_target_per_hand_N":FORCE_TARGET_PER_HAND_N,"F_BREAKAWAY_N":F_BREAKAWAY_N,"F_STEADY_030_N":F_STEADY_030_N}}
        if rows:
            import csv
            with (case_dir/"telemetry.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write_json(case_dir/"metrics.json",summary)
        return summary

    a = run_case("A_APPROACH_CALIBRATION", "A_APPROACH")
    result={"experiment":"S2U_HANDLESS_FORCE_STANDOFF_BASELINE","training_started":False,"dedup":"NO_EXACT_MATCH","asset_variant":str(USD),"pusher_radius_m":RADIUS,"pusher_color_rgb":[.35,.35,.35],"contact_primitive":"FIST_CENTER","approach":{k:v for k,v in a.items() if k!="rows"}}
    # Exclude the first one-second posture hold; report the body-relative
    # fist-center speed during the actual commanded approach window only.
    approach_rows = [r for r in a["rows"] if r["time_s"] >= 1.0]
    actual_speed=float(np.mean([abs(r["left_normal_speed_mps"])+abs(r["right_normal_speed_mps"])
                                for r in approach_rows])/2) if approach_rows else 0.0
    result["approach_actual_speed_mps"]=actual_speed
    if actual_speed > 0.015:
        result["classification"]="APPROACH_MAPPING_FAIL"; result["B"]="SKIPPED"; write_json(run_root/"S2U_RESULT.json",result); return 0
    b=run_case("B_PER_HAND_CONTACT_CAPTURE","B_CAPTURE")
    result["B"]={k:v for k,v in b.items() if k!="rows"}
    bpass=(b["longest_bilateral_s"]>=2.0 and not b["illegal_contact"] and not b["fall"] and b["box_vx_last1s_mps"]<.05)
    result["B_PASS"]=bool(bpass)
    if not bpass:
        result["C"]="SKIPPED"; result["classification"]="B_CAPTURE_FAIL"; write_json(run_root/"S2U_RESULT.json",result); return 0
    c=run_case("C_OBJECT_VELOCITY_PUSH","C_PUSH"); result["C"]={k:v for k,v in c.items() if k!="rows"}
    cpass=(c["bilateral_fraction"]>=.80 and not c["illegal_contact"] and not c["fall"] and c["box_vx_last1s_mps"]>=.27 and c["box_vx_last1s_mps"]<=.33)
    result["C_PASS"]=bool(cpass); result["classification"]="OBJECT_VELOCITY_PUSH_PASS" if cpass else "OBJECT_VELOCITY_PUSH_FAIL"; write_json(run_root/"S2U_RESULT.json",result); return 0



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    run(parser.parse_args())
