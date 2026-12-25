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
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("S2S_B_MAPPING_OR_FREE_ROOT_FAIL")

    # Keep views wide and fixed; the gait-bank displacement over 3 s remains
    # inside this 4 m full-body field of view.
    front_camera.set_world_poses_from_view(
        torch.tensor([[3.2, -3.2, 1.65]], device=sim.device),
        torch.tensor([[0.45, 0.0, 0.72]], device=sim.device),
    )
    side_camera.set_world_poses_from_view(
        torch.tensor([[1.6, 3.8, 1.55]], device=sim.device),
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
        f = _to_numpy(front_camera.data.output["rgb"][0])
        s = _to_numpy(side_camera.data.output["rgb"][0])
        return np.asarray(f), np.asarray(s)

    def run_case(name, mode):
        """Run A STATIC_HOLD or B MOVING_PUSH, returning rows/summary."""
        case_dir = run_root / name
        case_dir.mkdir(parents=True, exist_ok=True)
        robot.reset()
        box.reset()
        left_sensor.reset()
        right_sensor.reset()
        nonhand_sensor.reset()
        for sensor in illegal_sensors.values():
            sensor.reset()
        front_camera.reset()
        side_camera.reset()
        restore_gait_bank()
        root0 = robot.data.root_pos_w[0].detach().cpu().numpy()
        quat0 = robot.data.root_quat_w[0].detach().cpu().numpy()
        center_l0 = root0 + quat_rotate(quat0, TARGET_L_ROOT)
        center_r0 = root0 + quat_rotate(quat0, TARGET_R_ROOT)
        # Rear plane is 5 mm beyond the rounded sphere front in +x.
        rear_x = max(float(center_l0[0]), float(center_r0[0])) + RADIUS + 0.005
        box_y = 0.5 * (float(center_l0[1]) + float(center_r0[1]))
        set_box((rear_x + BOX_DIMS[0] / 2.0, box_y, BOX_DIMS[2] / 2.0))

        front_path = case_dir / "GLOBAL_FRONT.mp4"
        side_path = case_dir / "GLOBAL_SIDE.mp4"
        writer_front = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
        writer_side = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
        if not writer_front.isOpened() or not writer_side.isOpened():
            raise RuntimeError("S2S_B_VIDEO_WRITER_OPEN_FAIL")

        history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        target = bank_q29.copy()
        target_isaac = target[np.asarray(OFFICIAL_TO_ISAACLAB)]
        rows = []
        first_contact = {"left": None, "right": None}
        first_illegal = None
        first_bodies = []
        event_seen = {e: False for e in EVENTS}
        last_front = None
        last_side = None
        bilateral_active = False
        bilateral_start = None
        longest_bilateral = 0.0
        total_steps = int(round(3.0 / DT))
        termination = None
        ramp_started = None
        preload_start = None
        force_limit_stop = None
        box_half = BOX_DIMS / 2.0

        for step in range(total_steps):
            t = step * DT
            if step % DECIMATION == 0:
                q_off = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_off = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                # Both S2T cases are stationary command=0.  The fists first
                # enter the registered qpush posture (5 mm gap), then move
                # along the existing solved normal approach to first contact.
                cmd = 0.0
                stand = 0.0
                u0 = np.clip(t / 1.0, 0.0, 1.0)
                alpha0 = 3 * u0 * u0 - 2 * u0 * u0 * u0
                if t < 1.0:
                    q_ref = (1 - alpha0) * bank_upper + alpha0 * push_upper
                else:
                    u1 = np.clip((t - 1.0) / 0.5, 0.0, 1.0)
                    alpha1 = 3 * u1 * u1 - 2 * u1 * u1 * u1
                    q_ref = (1 - alpha1) * push_upper + alpha1 * approach_upper
                if mode == "A1_SMALL_PRELOAD" and preload_start is not None:
                    up = np.clip((t - preload_start) / 0.5, 0.0, 1.0)
                    ap = 3 * up * up - 2 * up * up * up
                    q_ref = (1 - ap) * approach_upper + ap * preload_upper
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.zeros(1, np.float32),
                    "command_base_height": np.asarray([.75], np.float32),
                    "command_lin_vel": np.asarray([cmd, 0], np.float32),
                    "command_stand": np.asarray([stand], np.float32),
                    "command_waist_dofs": np.zeros(3, np.float32),
                    "dof_pos": q_off - np.asarray(DEFAULT_JOINT_POS),
                    "dof_vel": dq_off,
                    "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": q_ref.astype(np.float32),
                }
                obs = history.push(build_frame(fields))
                previous_action = policy(obs)[0]
                policy_target = np.clip(np.asarray(DEFAULT_JOINT_POS) + POLICY_ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                target = policy_target.copy()
                target[15:] = np.clip(q_ref + POLICY_ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
                target_isaac = target[np.asarray(OFFICIAL_TO_ISAACLAB)]

            robot.set_joint_position_target(torch.as_tensor(target_isaac, device=sim.device).unsqueeze(0))
            robot.write_data_to_sim()
            box.write_data_to_sim()
            # Render every physics step so the MP4 is continuous, not repeated
            # stills. No force/servo/attachment is applied.
            sim.step(render=True)
            robot.update(DT)
            box.update(DT)
            left_sensor.update(DT)
            right_sensor.update(DT)
            nonhand_sensor.update(DT)
            for sensor in illegal_sensors.values():
                sensor.update(DT)
            front, side = capture_images()
            last_front, last_side = front, side

            root = robot.data.root_pos_w[0].detach().cpu().numpy()
            quat = robot.data.root_quat_w[0].detach().cpu().numpy()
            roll, pitch, yaw = rpy(quat)
            root_vx = float(robot.data.root_lin_vel_b[0, 0].item())
            box_pos = box.data.root_pos_w[0].detach().cpu().numpy()
            box_vx = float(box.data.root_lin_vel_b[0, 0].item())
            root_box_rel_vx = root_vx - box_vx
            box_rear = float(box_pos[0] - BOX_DIMS[0] / 2.0)
            hand_pos = {}
            fist_gap = {}
            for side_name, idx, offset in (
                ("left", left_hand_idx, LEFT_CENTER),
                ("right", right_hand_idx, RIGHT_CENTER),
            ):
                bp = robot.data.body_pos_w[0, idx].detach().cpu().numpy()
                bq = robot.data.body_quat_w[0, idx].detach().cpu().numpy()
                fp = bp + quat_rotate(bq, offset)
                hand_pos[side_name] = fp
                fist_gap[side_name] = float(box_rear - fp[0] - RADIUS)
            left_vec = _force_vec(left_sensor)
            right_vec = _force_vec(right_sensor)
            left_force = float(np.linalg.norm(left_vec))
            right_force = float(np.linalg.norm(right_vec))
            left_contact = left_force > 0.25
            right_contact = right_force > 0.25
            bilateral = bool(left_contact and right_contact)
            if (left_force > HARD_SAFE_FORCE_PER_HAND_N or right_force > HARD_SAFE_FORCE_PER_HAND_N) and force_limit_stop is None:
                force_limit_stop = {"time_s": t, "left_force_N": left_force, "right_force_N": right_force, "limit_per_hand_N": HARD_SAFE_FORCE_PER_HAND_N}
            if mode == "A1_SMALL_PRELOAD" and preload_start is None and bilateral:
                preload_start = t

            illegal_forces = {}
            for link_name, sensor in illegal_sensors.items():
                force = float(np.linalg.norm(_force_vec(sensor)))
                if force > 0.25:
                    illegal_forces[link_name] = force
            # Aggregate filtered matrix is retained as an independent audit;
            # never use unfiltered robot net force for legal contact.
            matrix = _matrix_forces(nonhand_sensor, len(non_hand_names))
            matrix_norms = np.linalg.norm(matrix, axis=1) if matrix.size else np.zeros(0)
            for i, force in enumerate(matrix_norms):
                if force > 0.25 and i < len(non_hand_names):
                    illegal_forces.setdefault(non_hand_names[i], float(force))
            illegal = bool(illegal_forces)
            if left_contact and first_contact["left"] is None:
                first_contact["left"] = t
                first_bodies.append("left_rubber_hand/HandlessRoundedPusherCollision")
                _save_event(case_dir, "FIRST_LEFT_CONTACT", front, side, True, t)
                event_seen["FIRST_LEFT_CONTACT"] = True
            if right_contact and first_contact["right"] is None:
                first_contact["right"] = t
                first_bodies.append("right_rubber_hand/HandlessRoundedPusherCollision")
                _save_event(case_dir, "FIRST_RIGHT_CONTACT", front, side, True, t)
                event_seen["FIRST_RIGHT_CONTACT"] = True
            if bilateral and not bilateral_active:
                bilateral_active = True
                bilateral_start = t
                _save_event(case_dir, "FIRST_BILATERAL", front, side, True, t)
                event_seen["FIRST_BILATERAL"] = True
            if bilateral:
                longest_bilateral = max(longest_bilateral, (t - bilateral_start + DT) if bilateral_start is not None else DT)
            elif bilateral_active:
                _save_event(case_dir, "END_BILATERAL", front, side, True, t)
                event_seen["END_BILATERAL"] = True
                bilateral_active = False
                bilateral_start = None
            if illegal and first_illegal is None:
                first_illegal = {"time_s": t, "bodies": illegal_forces}
                _save_event(case_dir, "FIRST_ILLEGAL_CONTACT", front, side, True, t)
                event_seen["FIRST_ILLEGAL_CONTACT"] = True

            wrist_clearances = {}
            for link_name in illegal_link_names:
                idx = body_names.index(link_name)
                p = robot.data.body_pos_w[0, idx].detach().cpu().numpy()
                wrist_clearances[link_name] = _aabb_point_distance(p, box_pos, box_half)
            min_wrist_clearance = float(min(wrist_clearances.values())) if wrist_clearances else float("nan")
            target_l_world = root + quat_rotate(quat, TARGET_L_ROOT)
            target_r_world = root + quat_rotate(quat, TARGET_R_ROOT)
            fall = bool(root[2] < 0.55 or abs(roll) > math.radians(45) or abs(pitch) > math.radians(45) or not np.isfinite(root).all())
            if fall and termination is None:
                termination = {"time_s": t, "reason": "FALL"}

            rows.append({
                "time_s": t,
                "root_vx_mps": root_vx,
                "box_vx_mps": box_vx,
                "root_box_relative_vx_mps": root_box_rel_vx,
                "root_x_m": float(root[0]),
                "box_x_m": float(box_pos[0]),
                "box_rear_x_m": box_rear,
                "base_box_standoff_m": float(box_rear - root[0]),
                "left_fist_box_gap_m": fist_gap["left"],
                "right_fist_box_gap_m": fist_gap["right"],
                "left_fist_center_error_m": float(np.linalg.norm(hand_pos["left"] - target_l_world)),
                "right_fist_center_error_m": float(np.linalg.norm(hand_pos["right"] - target_r_world)),
                "left_force_N": left_force,
                "right_force_N": right_force,
                "total_legal_hand_force_N": left_force + right_force,
                "left_contact": left_contact,
                "right_contact": right_contact,
                "bilateral": bilateral,
                "illegal_contact": illegal,
                "illegal_bodies": illegal_forces,
                "first_illegal_body": next(iter(illegal_forces), None),
                "min_wrist_forearm_box_clearance_m": min_wrist_clearance,
                "roll_rad": roll,
                "pitch_rad": pitch,
                "yaw_rad": yaw,
                "fall": fall,
                "ramp_started_s": ramp_started,
                "preload_started_s": preload_start,
                "force_limit_stop": force_limit_stop,
            })
            # Add a compact HUD to every continuous frame; this also makes it
            # obvious that frames are not duplicated by a visual replay.
            for image, label in ((front, "FRONT"), (side, "SIDE")):
                image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                cv2.putText(image_bgr, f"S2S-B {name} {label} t={t:.3f}s", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(image_bgr, f"root vx={root_vx:+.3f} box vx={box_vx:+.3f} bilateral={int(bilateral)}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 240, 255), 1, cv2.LINE_AA)
                if label == "FRONT":
                    writer_front.write(image_bgr)
                else:
                    writer_side.write(image_bgr)
            if termination is not None or force_limit_stop is not None:
                if force_limit_stop is not None and termination is None:
                    termination = {"time_s": t, "reason": "HARD_SAFE_FORCE_LIMIT", **force_limit_stop}
                break

        writer_front.release()
        writer_side.release()
        # If bilateral persists through timeout, its last frame is the end
        # event; if it ended earlier, that event was saved on the transition.
        if bilateral_active and last_front is not None:
            _save_event(case_dir, "END_BILATERAL", last_front, last_side, True, rows[-1]["time_s"])
            event_seen["END_BILATERAL"] = True
        for event in EVENTS:
            if not event_seen[event] and last_front is not None:
                _save_event(case_dir, event, last_front, last_side, False, rows[-1]["time_s"] if rows else 0.0)

        bilateral_segments = []
        active_start = None
        for row in rows:
            if row["bilateral"] and active_start is None:
                active_start = row["time_s"]
            if not row["bilateral"] and active_start is not None:
                bilateral_segments.append(row["time_s"] - active_start)
                active_start = None
        if active_start is not None and rows:
            bilateral_segments.append(rows[-1]["time_s"] - active_start + DT)
        summary = {
            "case": name,
            "mode": mode,
            "rows": rows,
            "first_contact_bodies": first_bodies,
            "first_contact_time_s": first_contact,
            "first_illegal_contact": first_illegal,
            "longest_bilateral_s": float(max(bilateral_segments, default=0.0)),
            "bilateral_fraction": float(np.mean([r["bilateral"] for r in rows])) if rows else 0.0,
            "illegal_contact": bool(any(r["illegal_contact"] for r in rows)),
            "fall": bool(any(r["fall"] for r in rows)),
            "fall_time_s": (termination["time_s"] if termination else None),
            "box_vx_mean_mps": float(np.mean([r["box_vx_mps"] for r in rows])) if rows else 0.0,
            "box_vx_last1s_mps": float(np.mean([r["box_vx_mps"] for r in rows if r["time_s"] >= 2.0])) if rows else 0.0,
            "base_box_standoff_start_m": rows[0]["base_box_standoff_m"] if rows else None,
            "base_box_standoff_end_m": rows[-1]["base_box_standoff_m"] if rows else None,
            "min_wrist_forearm_box_clearance_m": float(min((r["min_wrist_forearm_box_clearance_m"] for r in rows), default=float("nan"))),
            "video_front": str(front_path),
            "video_side": str(side_path),
            "event_paths": {e: {"front": str(case_dir / f"{e}_FRONT.png"), "side": str(case_dir / f"{e}_SIDE.png"), "observed": bool(event_seen[e])} for e in EVENTS},
            "physics": {"box_mass_kg": BOX_MASS, "box_friction": BOX_FRICTION, "box_dims_m": BOX_DIMS, "rounded_radius_m": RADIUS},
            "hard_safe_force_limit_per_hand_N": HARD_SAFE_FORCE_PER_HAND_N,
            "force_limit_stop": force_limit_stop,
            "preload_started_s": preload_start,
            "peak_left_force_N": float(max((r["left_force_N"] for r in rows), default=0.0)),
            "peak_right_force_N": float(max((r["right_force_N"] for r in rows), default=0.0)),
            "mean_left_force_bilateral_N": float(np.mean([r["left_force_N"] for r in rows if r["bilateral"]])) if any(r["bilateral"] for r in rows) else 0.0,
            "mean_right_force_bilateral_N": float(np.mean([r["right_force_N"] for r in rows if r["bilateral"]])) if any(r["bilateral"] for r in rows) else 0.0,
            "force_balance_abs_diff_over_sum": float(np.mean([abs(r["left_force_N"]-r["right_force_N"])/max(r["left_force_N"]+r["right_force_N"],1e-6) for r in rows if r["bilateral"]])) if any(r["bilateral"] for r in rows) else None,
            "mean_left_fist_center_error_m": float(np.mean([r["left_fist_center_error_m"] for r in rows])) if rows else None,
            "mean_right_fist_center_error_m": float(np.mean([r["right_fist_center_error_m"] for r in rows])) if rows else None,
        }
        write_json(case_dir / "metrics.json", summary)
        # Keep a flat CSV for quick plotting without loading the large JSON.
        import csv
        if rows:
            with (case_dir / "telemetry.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return summary

    result = {
        "experiment": "S2T_TRUE_HANDLESS_PUSHER_PRELOAD_TEST",
        "training_started": False,
        "controller_or_reward_changed": False,
        "asset_variant": str(USD),
        "sphere_radius_m": RADIUS,
        "position_only_ik": ik,
        "q_approach_path": str(Q_APPROACH_PATH),
        "hard_safe_force_limit_per_hand_N": HARD_SAFE_FORCE_PER_HAND_N,
        "contact_primitive": "FIST_CENTER",
    }
    a0 = run_case("A0_ZERO_PRELOAD", "A0_ZERO_PRELOAD")
    result["A0_ZERO_PRELOAD"] = {k: v for k, v in a0.items() if k != "rows"}
    a1 = run_case("A1_SMALL_PRELOAD", "A1_SMALL_PRELOAD")
    result["A1_SMALL_PRELOAD"] = {k: v for k, v in a1.items() if k != "rows"}
    if a0["longest_bilateral_s"] < 2.0 and a1["longest_bilateral_s"] >= 2.0 and not a1["illegal_contact"] and not a1["fall"]:
        classification = "MISSING_PRELOAD_WAS_PRIMARY_CAUSE"
    elif a0["longest_bilateral_s"] < 2.0 and a1["longest_bilateral_s"] < 2.0 and not a0["illegal_contact"] and not a1["illegal_contact"]:
        classification = "CONTACT_TARGET_HOLD_OR_ARM_CONTROL_FAILURE"
    elif a0["illegal_contact"] or a1["illegal_contact"]:
        classification = "END_EFFECTOR_GEOMETRY_STILL_FAIL"
    else:
        classification = "INCONCLUSIVE_FORCE_LIMIT_OR_FALL"
    result["final_classification"] = classification
    write_json(run_root / "S2T_RESULT.json", result)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    run(parser.parse_args())
