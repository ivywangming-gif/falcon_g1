#!/usr/bin/env python3
"""S2S rounded-fist contact feasibility (no training).

This is a deliberately narrow capability test.  The trusted official ONNX
policy, 29-DoF mapping, PD gains/limits and simulation timing are retained;
only the copied USD hand collision branches and the position-only fist-center
reference differ from the historical PALMAR_FACE experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
USD = Path(os.environ.get("S2S_USD", "/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/s2s_rounded_fist/g1_usd/g1_29dof_fakehand.usd"))
GAIT_BANK = Path("/root/autodl-tmp/robotics/runs/stage_a_v3b_sim_native_dynamics_fast_policy_prep_20260810_152500/q0_official_raw_physx_raw_physx_trace.npz")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
DT = 0.005
DECIMATION = 4
CONTROL_DT = DT * DECIMATION
ACTION_SCALE = 0.25
BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_MASS = 5.0
BOX_FRICTION = 0.15
RADIUS = 0.030
LEFT_CENTER = np.asarray([0.102, -0.01462729, 0.010], dtype=np.float64)
RIGHT_CENTER = np.asarray([0.102, 0.01462729, 0.010], dtype=np.float64)
TARGET_L_ROOT = np.asarray([0.300, 0.140, 0.770 - 0.800], dtype=np.float64)
TARGET_R_ROOT = np.asarray([0.300, -0.140, 0.770 - 0.800], dtype=np.float64)
ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
BOX_CONTACT_NAMES = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link", "left_hip_yaw_link",
    "right_hip_yaw_link", "torso_link", "left_knee_link", "right_knee_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_ankle_pitch_link",
    "right_ankle_pitch_link", "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_ankle_roll_link", "right_ankle_roll_link", "left_shoulder_yaw_link",
    "right_shoulder_yaw_link", "left_elbow_link", "right_elbow_link", "left_wrist_roll_link",
    "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand",
)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (np.floating, float)): return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str): return x
    return str(x)


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def solve_position_only_ik():
    """Full free-flyer Pinocchio DLS on exact rounded-fist-center frames."""
    model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
    # q0 is the comfortable official default, with the audited root height.
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER
    q0 = pin.neutral(model)
    q0[:3] = [0.0, 0.0, 0.8]
    q0[3:7] = [0.0, 0.0, 0.0, 1.0]
    for name, val in zip(OFFICIAL_POLICY_JOINT_ORDER, DEFAULT_JOINT_POS):
        jid = model.getJointId(name); q0[model.joints[jid].idx_q] = float(val)
    left_jid = model.getJointId("left_wrist_yaw_joint")
    right_jid = model.getJointId("right_wrist_yaw_joint")
    left_fid = model.addFrame(pin.Frame("S2S_L_fist_center", left_jid, 0,
        pin.SE3(np.eye(3), np.array([0.0415 + LEFT_CENTER[0], 0.003 + LEFT_CENTER[1], LEFT_CENTER[2]])), pin.FrameType.OP_FRAME), False)
    right_fid = model.addFrame(pin.Frame("S2S_R_fist_center", right_jid, 0,
        pin.SE3(np.eye(3), np.array([0.0415 + RIGHT_CENTER[0], -0.003 + RIGHT_CENTER[1], RIGHT_CENTER[2]])), pin.FrameType.OP_FRAME), False)
    data = model.createData()
    q = q0.copy(); qidx = [model.joints[model.getJointId(n)].idx_q for n in ARM_JOINTS]
    vidx = [model.joints[model.getJointId(n)].idx_v for n in ARM_JOINTS]
    targets = (np.asarray([0.300, 0.140, 0.770]), np.asarray([0.300, -0.140, 0.770]))
    residual = 1e9
    for iteration in range(600):
        pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
        errs = [targets[0] - data.oMf[left_fid].translation, targets[1] - data.oMf[right_fid].translation]
        J = np.vstack([pin.computeFrameJacobian(model, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, vidx]
                       for fid in (left_fid, right_fid)])
        e = np.concatenate(errs); residual = max(float(np.linalg.norm(errs[0])), float(np.linalg.norm(errs[1])))
        if residual < 5e-5: break
        task = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e)
        # A small null-space pull keeps the solution near q0 without changing
        # the position-only task definition.
        Jpinv = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), np.eye(6))
        null = (np.eye(14) - Jpinv @ J) @ (0.025 * np.asarray([q0[i] - q[i] for i in qidx]))
        delta = np.clip(task + null, -0.08, 0.08)
        for i, d in zip(qidx, delta):
            q[i] = np.clip(q[i] + d, model.lowerPositionLimit[i] + 1e-6, model.upperPositionLimit[i] - 1e-6)
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    actual = [data.oMf[left_fid].translation.copy(), data.oMf[right_fid].translation.copy()]
    q0_arm = np.asarray([q0[i] for i in qidx]); q_arm = np.asarray([q[i] for i in qidx])
    names = list(OFFICIAL_POLICY_JOINT_ORDER[15:])
    return {
        "q0_upper_14d": q0_arm, "qpush_upper_14d": q_arm, "q_delta_upper_14d": q_arm - q0_arm,
        "joint_names": names, "max_abs_delta_rad": float(np.max(np.abs(q_arm - q0_arm))),
        "max_abs_delta_joint": names[int(np.argmax(np.abs(q_arm - q0_arm)))],
        "target_fist_centers_world_m": [targets[0], targets[1]],
        "solved_fist_centers_world_m": actual, "position_residual_max_m": residual,
        "iterations": iteration + 1, "root_height_m": 0.8,
    }


def quat_rotate(q, v):
    q = np.asarray(q, dtype=np.float64); q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q; qv = np.asarray([x, y, z])
    return v * (2*w*w - 1) + 2*w*np.cross(qv, v) + 2*qv*np.dot(qv, v)


def quat_inv_rotate(q, v):
    q = np.asarray(q, dtype=np.float64); q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q; qv = np.asarray([-x, -y, -z])
    return v * (2*w*w - 1) + 2*w*np.cross(qv, v) + 2*qv*np.dot(qv, v)


def rpy(q):
    w, x, y, z = map(float, q)
    return (math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
            math.asin(np.clip(2*(w*y-z*x), -1, 1)),
            math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def load_verified_gait_bank_frame(index: int = 1652) -> dict:
    """Load an already accepted official FALCON moving gait phase.

    The ordinary IsaacLab default reset is a static pose and is not a valid
    locomotion capability reset. This archived bank is only an initial state;
    it does not change the ONNX policy, PD, asset, or physics.
    """
    if not GAIT_BANK.is_file():
        raise RuntimeError(f"S2S_VERIFIED_GAIT_BANK_MISSING:{GAIT_BANK}")
    with np.load(GAIT_BANK, allow_pickle=False) as payload:
        required = ("state__time_s", "state__q29_official", "state__dq29_official",
                    "state__root_pos_w", "state__root_quat_w",
                    "state__root_lin_vel_w", "state__root_ang_vel_w")
        missing = [k for k in required if k not in payload]
        if missing:
            raise RuntimeError(f"S2S_VERIFIED_GAIT_BANK_FIELDS_MISSING:{missing}")
        times = np.asarray(payload["state__time_s"], dtype=np.float32)
        valid = np.flatnonzero((times >= 5.0) & (times <= 9.0))
        if len(valid) < 32:
            raise RuntimeError("S2S_VERIFIED_GAIT_BANK_WINDOW_TOO_SHORT")
        selected = int(index)
        if selected not in set(valid.tolist()):
            selected = int(valid[int(index) % len(valid)])
        origin_xy = np.asarray(payload["state__root_pos_w"], dtype=np.float32)[valid[0], :2]
        return {
            "source_index": selected,
            "time_s": float(times[selected]),
            "q29_official": np.asarray(payload["state__q29_official"], dtype=np.float32)[selected].copy(),
            "dq29_official": np.asarray(payload["state__dq29_official"], dtype=np.float32)[selected].copy(),
            "root_pos_w": np.asarray(payload["state__root_pos_w"], dtype=np.float32)[selected].copy(),
            "root_quat_w": np.asarray(payload["state__root_quat_w"], dtype=np.float32)[selected].copy(),
            "root_lin_vel_w": np.asarray(payload["state__root_lin_vel_w"], dtype=np.float32)[selected].copy(),
            "root_ang_vel_w": np.asarray(payload["state__root_ang_vel_w"], dtype=np.float32)[selected].copy(),
            "origin_xy": origin_xy.copy(),
            "path": str(GAIT_BANK),
        }


def run(args):
    args.run_root.mkdir(parents=True, exist_ok=True)
    ik = solve_position_only_ik()
    write_json(args.run_root / "position_only_fist_center_ik.json", ik)
    write_json(args.run_root / "asset_variant_contract.json", {
        "variant_usd": str(USD), "source_usd_sha256": "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750",
        "variant_usd_sha256": sha256(USD), "sphere_radius_m": RADIUS,
        "left_center_offset_hand_link_m": LEFT_CENTER, "right_center_offset_hand_link_m": RIGHT_CENTER,
        "frontmost_x_m": 0.132, "original_mesh_frontmost_x_m": 0.13182935,
        "visual_mesh_unchanged": True, "wrist_forearm_collision_unchanged": True,
        "dof_mass_pd_mapping_unchanged": True, "official_commit": OFFICIAL_COMMIT,
    })

    # Isaac Lab imports must follow AppLauncher.
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=False).app
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import (ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL, OFFICIAL_TO_ISAACLAB, JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER,
        ObservationHistory, OnnxReferencePolicy, build_frame)
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT

    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground = sim_utils.GroundPlaneCfg(); ground.func("/World/defaultGroundPlane", ground)
    actuators = {n: ImplicitActuatorCfg(joint_names_expr=[n], effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),
        velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]), stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i]))
        for i, n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,0.8), joint_pos={n: float(DEFAULT_JOINT_POS[i]) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}), actuators=actuators))
    # Box is present for both phases; it is moved far away for no-box.
    box_cfg = RigidObjectCfg(prim_path="/World/envs/env_0/Box", spawn=sim_utils.CuboidCfg(size=tuple(BOX_DIMS),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=.002, rest_offset=0.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS), physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=BOX_FRICTION, dynamic_friction=BOX_FRICTION, restitution=0.0, friction_combine_mode="average", restitution_combine_mode="average"),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.58,.31,.12)), activate_contact_sensors=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(10,0,.4), rot=(1,0,0,0)))
    box = RigidObject(box_cfg)
    non_hand_names = [n for n in BOX_CONTACT_NAMES if n not in ("left_rubber_hand", "right_rubber_hand")]
    # Use the audited direction of the contact contract: each hand sensor is
    # filtered to Box, and a separate Box sensor is filtered to each non-hand
    # rigid body. This avoids confusing sensor/filter indices with link names.
    left_box_contact = ContactSensor(ContactSensorCfg(
        prim_path="/World/envs/env_0/Robot/left_rubber_hand",
        filter_prim_paths_expr=["/World/envs/env_0/Box"],
        max_contact_data_count_per_prim=32, history_length=0, update_period=DT))
    right_box_contact = ContactSensor(ContactSensorCfg(
        prim_path="/World/envs/env_0/Robot/right_rubber_hand",
        filter_prim_paths_expr=["/World/envs/env_0/Box"],
        max_contact_data_count_per_prim=32, history_length=0, update_period=DT))
    box_nonhand_contact = ContactSensor(ContactSensorCfg(
        prim_path="/World/envs/env_0/Box",
        filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{n}" for n in non_hand_names],
        max_contact_data_count_per_prim=32, history_length=0, update_period=DT))
    all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*", history_length=3, update_period=DT))
    sim.reset(); robot.reset(); box.reset(); left_box_contact.reset(); right_box_contact.reset(); box_nonhand_contact.reset(); all_contacts.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base: raise RuntimeError("MAPPING_OR_FREE_ROOT_FAIL")
    policy = OnnxReferencePolicy(ONNX)
    body_names = tuple(robot.body_names); left_idx = body_names.index("left_rubber_hand"); right_idx = body_names.index("right_rubber_hand")
    illegal_names = ("wrist_roll", "wrist_pitch", "wrist_yaw", "elbow", "shoulder", "torso", "pelvis", "hip", "knee", "ankle")
    hand_contact_indices = [0, 0]
    gait_bank = load_verified_gait_bank_frame()
    bank_q29 = np.asarray(gait_bank["q29_official"], dtype=np.float32)
    bank_upper = bank_q29[15:].copy()
    default_upper = bank_upper.copy()
    push_upper = bank_upper.copy() if os.environ.get("S2S_DEFAULT_UPPER") == "1" else np.asarray(ik["qpush_upper_14d"], dtype=np.float32)

    def set_box(center):
        root = torch.zeros((1,7), device=sim.device); root[:, :3] = torch.tensor(center, device=sim.device); root[:,3] = 1.0
        box.write_root_pose_to_sim(root); box.write_root_velocity_to_sim(torch.zeros((1,6), device=sim.device)); box.write_data_to_sim()

    def restore_gait_bank():
        root = robot.data.default_root_state.clone()
        pos = np.asarray(gait_bank["root_pos_w"], dtype=np.float32).copy()
        pos[:2] -= np.asarray(gait_bank["origin_xy"], dtype=np.float32)
        root[:, :3] = torch.as_tensor(pos, dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 3:7] = torch.as_tensor(gait_bank["root_quat_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 7:10] = torch.as_tensor(gait_bank["root_lin_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 10:13] = torch.as_tensor(gait_bank["root_ang_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        q = torch.as_tensor(bank_q29[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
        dq = torch.as_tensor(np.asarray(gait_bank["dq29_official"], dtype=np.float32)[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_vel.dtype, device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(q, dq)
        robot.set_joint_position_target(q)
        robot.write_data_to_sim()

    def case(name, physical):
        robot.reset(); box.reset(); left_box_contact.reset(); right_box_contact.reset(); box_nonhand_contact.reset(); all_contacts.reset()
        restore_gait_bank()
        # One zero-action physics step clears stale contact history while
        # preserving the complete verified moving gait state.
        if physical:
            # Place the rear face from the actual body-relative target and the
            # restored root pose, not at a hard-coded world x. The gait-bank
            # origin is intentionally nonzero.
            root0 = robot.data.root_pos_w[0].detach().cpu().numpy()
            quat0 = robot.data.root_quat_w[0].detach().cpu().numpy()
            center_l_w = root0 + quat_rotate(quat0, TARGET_L_ROOT)
            center_r_w = root0 + quat_rotate(quat0, TARGET_R_ROOT)
            rear_x = max(float(center_l_w[0]), float(center_r_w[0])) + RADIUS + 0.007
            box_y = 0.5 * (float(center_l_w[1]) + float(center_r_w[1]))
            set_box((rear_x + BOX_DIMS[0]/2, box_y, BOX_DIMS[2]/2))
        else:
            set_box((10.0, 0.0, BOX_DIMS[2]/2))
        # Do not advance an uncommanded/default-target physics step here.
        # The official lifecycle computes the first policy target before the
        # first step; an extra step injects a spurious impulse/fall.
        history = ObservationHistory.zeros(); previous_action = np.zeros(29, dtype=np.float32); target = bank_q29.copy(); target_isaac = target[np.asarray(OFFICIAL_TO_ISAACLAB)]
        rows=[]; first_bodies=[]; bilateral_times=[]; longest=0.0; current_bilateral=0.0; first_contact_time={}; fall_time=None
        total_steps = int(round((3.0 if not physical else 3.0) / DT))
        for step in range(total_steps):
            t = step*DT
            if t < 1.0:
                posture_alpha = (3*(t/1.0)**2 - 2*(t/1.0)**3); stand=1.0; cmd=0.0
            else:
                posture_alpha=1.0; stand=1.0; u=np.clip((t-1.0)/1.0,0,1); cmd=0.3*(3*u*u-2*u*u*u)
            if step % DECIMATION == 0:
                q_off = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_off = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                q_ref = (1-posture_alpha)*default_upper + posture_alpha*push_upper
                fields={"actions":previous_action,"base_ang_vel":robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),"command_ang_vel":np.zeros(1,np.float32),"command_base_height":np.asarray([.75],np.float32),"command_lin_vel":np.asarray([cmd,0],np.float32),"command_stand":np.asarray([stand],np.float32),"command_waist_dofs":np.zeros(3,np.float32),"dof_pos":q_off-np.asarray(DEFAULT_JOINT_POS),"dof_vel":dq_off,"projected_gravity":robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),"ref_upper_dof_pos":q_ref.astype(np.float32)}
                obs=history.push(build_frame(fields)); previous_action=policy(obs)[0]
                policy_target=np.clip(np.asarray(DEFAULT_JOINT_POS)+ACTION_SCALE*previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                target=policy_target.copy(); target[15:]=np.clip(q_ref + ACTION_SCALE*previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:]); target_isaac=target[np.asarray(OFFICIAL_TO_ISAACLAB)]
            robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); box.write_data_to_sim(); sim.step(); robot.update(DT); box.update(DT); left_box_contact.update(DT); right_box_contact.update(DT); box_nonhand_contact.update(DT); all_contacts.update(DT)
            root=robot.data.root_pos_w[0].detach().cpu().numpy(); quat=robot.data.root_quat_w[0].detach().cpu().numpy(); rr,pp,yy=rpy(quat); rv=robot.data.root_lin_vel_b[0].detach().cpu().numpy()
            lp=robot.data.body_pos_w[0,left_idx].detach().cpu().numpy()+quat_rotate(robot.data.body_quat_w[0,left_idx].detach().cpu().numpy(), LEFT_CENTER); rp=robot.data.body_pos_w[0,right_idx].detach().cpu().numpy()+quat_rotate(robot.data.body_quat_w[0,right_idx].detach().cpu().numpy(), RIGHT_CENTER)
            lr=quat_inv_rotate(quat,lp-root); rrpos=quat_inv_rotate(quat,rp-root); el=float(np.linalg.norm(lr-TARGET_L_ROOT)); er=float(np.linalg.norm(rrpos-TARGET_R_ROOT))
            left_vec = left_box_contact.data.net_forces_w[0]
            right_vec = right_box_contact.data.net_forces_w[0]
            if hasattr(left_vec, "detach"):
                left_vec = left_vec.detach().cpu().numpy()
                right_vec = right_vec.detach().cpu().numpy()
            left_vec = np.asarray(left_vec, dtype=np.float64).reshape(-1, 3).sum(axis=0)
            right_vec = np.asarray(right_vec, dtype=np.float64).reshape(-1, 3).sum(axis=0)
            left_force = float(np.linalg.norm(left_vec)); right_force = float(np.linalg.norm(right_vec))
            lc = bool(left_force > .25); rc = bool(right_force > .25)
            nonhand_matrix = box_nonhand_contact.data.force_matrix_w
            illegal_force = 0.0; illegal_name = ""; bodies=[]
            if nonhand_matrix is not None:
                nm = nonhand_matrix
                if hasattr(nm, "ndim") and int(nm.ndim) == 4:
                    nm = nm[:, 0]
                if hasattr(nm, "detach"):
                    nm = nm.detach().cpu().numpy()
                nm = np.asarray(nm)
                if nm.ndim == 3:
                    nm = nm[0]
                if nm.ndim != 2 or nm.shape[0] != len(non_hand_names):
                    raise RuntimeError(f"S2S_NONHAND_SENSOR_MATRIX_SHAPE:{nm.shape}")
                nfn = np.linalg.norm(nm, axis=-1)
                if nfn.size:
                    ii = int(np.argmax(nfn)); illegal_force = float(nfn[ii])
                    if illegal_force > .25: illegal_name = non_hand_names[ii]; bodies.append(illegal_name)
            if lc: bodies.append("left_rubber_hand")
            if rc: bodies.append("right_rubber_hand")
            total_force = left_force + right_force + illegal_force
            if lc and "left_rubber_hand" not in first_contact_time: first_contact_time["left_rubber_hand"]=t; first_bodies.append("left_rubber_hand")
            if rc and "right_rubber_hand" not in first_contact_time: first_contact_time["right_rubber_hand"]=t; first_bodies.append("right_rubber_hand")
            bilateral=bool(lc and rc); current_bilateral=current_bilateral+DT if bilateral else 0.; longest=max(longest,current_bilateral)
            if root[2]<.55 or abs(rr)>math.radians(45) or abs(pp)>math.radians(45) or not np.isfinite(root).all(): fall_time=fall_time if fall_time is not None else t
            rows.append({"time_s":t,"root_vx":float(rv[0]),"root_vy":float(rv[1]),"root_wz":float(robot.data.root_ang_vel_b[0,2].item()),"root_z":float(root[2]),"roll_rad":rr,"pitch_rad":pp,"fist_left_body_relative_error_m":el,"fist_right_body_relative_error_m":er,"left_contact":bool(lc),"right_contact":bool(rc),"bilateral":bilateral,"force_total_N":total_force,"illegal_box_force_N":illegal_force,"illegal_box_body":illegal_name,"left_force_N":left_force,"right_force_N":right_force,"contact_bodies":bodies,"box_vx":float(box.data.root_lin_vel_b[0,0].item()),"box_x":float(box.data.root_pos_w[0,0].item())})
            if fall_time is not None: break
        write_json(args.run_root/f"{name}_metrics.json",{"case":name,"physical_box":physical,"rows":rows,"first_contact_bodies":first_bodies,"first_contact_time_s":first_contact_time,"longest_bilateral_s":longest,"bilateral_fraction":float(np.mean([r["bilateral"] for r in rows])) if rows else 0.,"fall_time_s":fall_time,"box_vx_mean_mps":float(np.mean([r["box_vx"] for r in rows])) if rows else 0.,"box_vx_last1s_mps":float(np.mean([r["box_vx"] for r in rows if r["time_s"]>=2.0])) if rows else 0.,"first_contact_pair_contract":first_bodies==["left_rubber_hand","right_rubber_hand"] or first_bodies==["right_rubber_hand","left_rubber_hand"],"illegal_contact":any(r["illegal_box_force_N"]>.25 for r in rows),"ik":ik,"contact_sensor_contract":{"left_sensor_body":"/World/envs/env_0/Robot/left_rubber_hand","right_sensor_body":"/World/envs/env_0/Robot/right_rubber_hand","hand_filter":"/World/envs/env_0/Box","nonhand_sensor_body":"/World/envs/env_0/Box","nonhand_filter_order":non_hand_names}})
        return rows, longest, first_bodies, fall_time

    no_rows,no_long,no_first,no_fall=case("no_box",False)
    settled_rows = [r for r in no_rows if r["time_s"] >= 2.0]
    no_pass=bool(no_fall is None and settled_rows and float(np.mean([r["root_vx"] for r in settled_rows]))>=0.20 and max(r["fist_left_body_relative_error_m"] for r in settled_rows)<=0.05 and max(r["fist_right_body_relative_error_m"] for r in settled_rows)<=0.05)
    result={"experiment":"S2S_ROUNDED_FIST_CONTACT_FEASIBILITY","official_commit":OFFICIAL_COMMIT,"policy":"trusted official ONNX g1_29dof.onnx (no training)","sphere_radius_m":RADIUS,"left_center_offset_hand_link_m":LEFT_CENTER,"right_center_offset_hand_link_m":RIGHT_CENTER,"position_only_ik":ik,"verified_gait_bank":gait_bank,"no_box_pass":no_pass,"no_box_settled_tracking_window_s":[2.0,3.0],"no_box_longest_bilateral_s":no_long,"no_box_fall_time_s":no_fall,"training_started":False}
    if no_pass:
        real_rows,real_long,real_first,real_fall=case("real_box",True)
        result.update({"real_box_run":"EXECUTED","real_box_first_contact_bodies":real_first,"real_box_longest_bilateral_s":real_long,"real_box_fall_time_s":real_fall,"real_box_vx_mean_mps":float(np.mean([r["box_vx"] for r in real_rows])) if real_rows else 0.,"real_box_vx_last1s_mps":float(np.mean([r["box_vx"] for r in real_rows if r["time_s"]>=2.0])) if real_rows else 0.,"real_box_illegal_contact":any(r["illegal_box_force_N"]>.25 for r in real_rows)})
    else: result.update({"real_box_run":"NOT_RUN_NO_BOX_FAILED","real_box_first_contact_bodies":None,"real_box_longest_bilateral_s":None,"real_box_fall_time_s":None,"real_box_vx_mean_mps":None,"real_box_vx_last1s_mps":None})
    write_json(args.run_root/"S2S_RESULT.json",result)
    # Avoid explicit app.close(): Kit's close path terminates the interpreter.
    return 0


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,required=True); run(p.parse_args())
