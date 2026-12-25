#!/usr/bin/env python3
"""S1H exact-D4 physical executor with frozen official lower and upper PPO.

This runner deliberately uses the validated standalone D4 scene rather than
the historical DirectRLEnv wrapper.  Phase 3 established that the wrapper
reproduces the initial observation but diverges after contact-cache evolution;
the physical executor therefore is the same construction/reset/control path
that produced ``S1H_governor_zero_learning_10s``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
LOWER_RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt"
UPPER_RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/upper_actor_recovered.pt"
D_LEGAL = RUNS / "s1g_legal_hand_only_candidates_20260813_1530/S1G_dx_0p15m.json"
GOVERNOR_CONTRACT = RUNS / "s1h_relative_stance_20260813_1345/s1h_governor_contract.json"

PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
BOX_REAR_X = 0.37569968651836083
ILLEGAL_TERMINATION_FORCE_N = 5.0
CONTACT_THRESHOLD_N = 0.25
BOX_ROBOT_CONTACT_NAMES = (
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
NON_HAND_NAMES = tuple(name for name in BOX_ROBOT_CONTACT_NAMES if name not in {"left_rubber_hand", "right_rubber_hand"})

sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("contract", "parity", "train5"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, enable_cameras=True).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.cp1_policy import (
    ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_TO_OFFICIAL, OFFICIAL_TO_ISAACLAB,
    JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER,
    OnnxReferencePolicy,
)
from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
from falcon_g1.s1h_upper_ppo import S1H_UPPER_OBS_DIM, S1HUpperPPO, make_s1h_ppo_config
from falcon_g1.s1r_dual_ppo import CRITIC_OBS_DIM, LOWER_ACTION_DIM, LOWER_OBS_DIM, UPPER_ACTION_DIM
from falcon_g1.s1u_upper_ppo import S1UTaskAdapter, UPPER_KEY


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def smoothstep(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(0.0, 1.0)
    return value.square() * (3.0 - 2.0 * value)


def quat_rotate_inverse(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    qvec = torch.stack((-x, -y, -z), dim=-1)
    uv = torch.cross(qvec, vector, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return vector + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def quat_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    qvec = torch.stack((x, y, z), dim=-1)
    uv = torch.cross(qvec, vector, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return vector + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def rpy_from_wxyz(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x.square() + y.square()))
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    return roll, pitch


class S1HExactPhysicalEnv:
    """One physical D4 scene with the exact D_LEGAL control lifecycle."""

    UPPER_ABSOLUTE_RESIDUAL_LIMIT = (0.060, 0.050, 0.040, 0.055, 0.020, 0.018, 0.018, 0.060, 0.050, 0.040, 0.055, 0.020, 0.018, 0.018)
    UPPER_DELTA_RESIDUAL_LIMIT = (0.008, 0.007, 0.006, 0.007, 0.003, 0.0025, 0.0025, 0.008, 0.007, 0.006, 0.007, 0.003, 0.0025, 0.0025)
    REWARD_SCALES = {"box_vx_tracking": 3.0, "box_vy_tracking": 0.25, "box_wz_tracking": 0.25, "surface_proximity": 0.30, "bilateral_symmetry": -0.08, "anchor_magnitude": -0.35, "residual_rate": -0.20}

    def __init__(self, run_root: Path):
        self.num_envs = 1
        self.contract = load_json(GOVERNOR_CONTRACT)
        self.d_legal = load_json(D_LEGAL)
        self.anchor_q = torch.tensor(self.d_legal["q_14d"], dtype=torch.float32)
        self.sim = SimulationContext(SimulationCfg(dt=PHYSICS_DT, render_interval=1, device="cuda:0"))
        self.device = self.sim.device
        if tuple(float(value) for value in self.sim.cfg.gravity)[2] >= -9.0:
            raise RuntimeError("S1H_EXACT_GRAVITY_INVALID")
        usd_dir = run_root / "artifacts" / "g1_usd"
        usd_dir.mkdir(parents=True, exist_ok=True)
        converter = UrdfConverter(UrdfConverterCfg(
            asset_path=str(URDF), usd_dir=str(usd_dir), usd_file_name="g1_29dof_fakehand.usd",
            fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
                target_type="position"),
        ))
        sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
        actuators = {
            name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]))
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        self.robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=converter.usd_path, activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial), actuators=actuators,
        ))
        self.box = RigidObject(RigidObjectCfg(
            prim_path="/World/envs/env_0/Box",
            spawn=sim_utils.CuboidCfg(
                size=(1.40, 0.70, 0.80),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.15, dynamic_friction=0.15, restitution=0.0, friction_combine_mode="average", restitution_combine_mode="average"),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)), activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(4.0, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0)),
        ))
        self.left_box_contact = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_rubber_hand", filter_prim_paths_expr=["/World/envs/env_0/Box"], max_contact_data_count_per_prim=32, history_length=0))
        self.right_box_contact = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_rubber_hand", filter_prim_paths_expr=["/World/envs/env_0/Box"], max_contact_data_count_per_prim=32, history_length=0))
        self.box_robot_contact = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Box", filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name}" for name in NON_HAND_NAMES], max_contact_data_count_per_prim=32, history_length=0))
        self.left_foot_contact = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
        self.right_foot_contact = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
        self.camera = Camera(CameraCfg(prim_path="/World/ReviewCamera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
        self.sim.reset()
        for asset in (self.robot, self.box, self.left_box_contact, self.right_box_contact, self.box_robot_contact, self.left_foot_contact, self.right_foot_contact, self.camera):
            asset.reset()
        self.camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device=self.device), torch.tensor([[0.0, 0.0, 0.65]], device=self.device))
        if tuple(self.robot.joint_names) != tuple(__import__("falcon_g1.cp1_policy", fromlist=["ISAACLAB_JOINT_ORDER"]).ISAACLAB_JOINT_ORDER):
            raise RuntimeError("S1H_EXACT_JOINT_ORDER_INVALID")
        self.to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=self.device, dtype=torch.long)
        self.to_isaac = torch.tensor(OFFICIAL_TO_ISAACLAB, device=self.device, dtype=torch.long)
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.anchor_q = self.anchor_q.to(self.device)
        self.q_lower = torch.tensor(JOINT_POS_LOWER, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, device=self.device)
        self.upper_residual_delta_limit = torch.tensor(self.UPPER_DELTA_RESIDUAL_LIMIT, device=self.device)
        self.upper_residual_absolute_limit = torch.tensor(self.UPPER_ABSOLUTE_RESIDUAL_LIMIT, device=self.device)
        self.left_hand = self.robot.body_names.index("left_rubber_hand")
        self.right_hand = self.robot.body_names.index("right_rubber_hand")
        self.illegal_ids = torch.tensor([index for index, name in enumerate(BOX_ROBOT_CONTACT_NAMES) if name not in {"left_rubber_hand", "right_rubber_hand"}], device=self.device)
        self.box_left_contact_id = BOX_ROBOT_CONTACT_NAMES.index("left_rubber_hand")
        self.box_right_contact_id = BOX_ROBOT_CONTACT_NAMES.index("right_rubber_hand")
        diagnosis = load_json(Path(self.contract["source_diagnosis"]))
        reference_yz = diagnosis["legal_4s_reference"]["palm_support_reference_box_yz_m"]
        self.reference_yz = torch.tensor([reference_yz["left"], reference_yz["right"]], device=self.device)
        self.surface_near_band = torch.tensor([[-0.1624125267, -0.0232597658], [-0.0828484374, 0.09722258497]], device=self.device)
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        frame_payload, physical_frame, provenance = cp2c.physical_frame_payload()
        palms = cp2c.load_calibrated_palms(frame_payload)
        self.palm_frame_provenance = provenance
        for side in ("left", "right"):
            vertices = np.asarray(cp2c.surface_vertices(palms[side]), dtype=np.float32)
            rotation = np.asarray(physical_frame[side]["rotation"], dtype=np.float32)
            offset = np.asarray(physical_frame[side]["offset"], dtype=np.float32)
            physical = (vertices - offset[None, :]) @ rotation
            leading = float(physical[:, 0].max())
            selected = physical[np.abs(physical[:, 0] - leading) <= 5.0e-4]
            if not len(selected):
                raise RuntimeError(f"S1H_EXACT_PALM_SURFACE_EMPTY:{side}")
            support = selected.mean(axis=0) @ rotation.T + offset
            setattr(self, f"{side}_palm_vertices_link", torch.tensor(vertices, device=self.device))
            setattr(self, f"{side}_palm_support_link", torch.tensor(support, device=self.device))
        self.upper_residual = torch.zeros(1, 14, device=self.device)
        self.previous_residual = torch.zeros_like(self.upper_residual)
        self.last_lower_action = torch.zeros(1, 15, device=self.device)
        self.lower_history = torch.zeros(1, 5, 115, device=self.device)
        self.command_vx = torch.full((1,), float(self.contract["nominal_lower_vx_mps"]), device=self.device)
        self.last_governor_target = self.command_vx.clone()
        self.episode_step = 0
        self.latest_upper_reward = torch.zeros(1, device=self.device)
        self.terminal_critic_obs = torch.zeros(1, CRITIC_OBS_DIM, device=self.device)
        self.pre_reset_telemetry = {}
        self.latest_s1u_obs = {}

    def _box_twist_B(self):
        quat = self.box.data.root_quat_w
        return torch.cat((quat_rotate_inverse(quat, self.box.data.root_lin_vel_w)[:, :2], quat_rotate_inverse(quat, self.box.data.root_ang_vel_w)[:, 2:3]), dim=-1)

    def _official_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        return build_actor_frame_torch({
            "actions": torch.cat((self.last_lower_action, torch.zeros(1, 14, device=self.device)), dim=-1),
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": torch.zeros(1, 1, device=self.device),
            "command_base_height": torch.full((1, 1), 0.75, device=self.device),
            "command_lin_vel": torch.stack((self.command_vx, torch.zeros_like(self.command_vx)), dim=-1),
            "command_stand": torch.ones(1, 1, device=self.device),
            "command_waist_dofs": torch.zeros(1, 3, device=self.device),
            "dof_pos": q - self.default, "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": self.anchor_q.unsqueeze(0),
        })

    def _standoff(self):
        return -0.70 - quat_rotate_inverse(self.box.data.root_quat_w, self.robot.data.root_pos_w - self.box.data.root_pos_w)[:, 0]

    def _palm_surface_state(self):
        box_pos, box_quat = self.box.data.root_pos_w, self.box.data.root_quat_w
        gaps, yz = [], []
        for side, body_index in (("left", self.left_hand), ("right", self.right_hand)):
            vertices = getattr(self, f"{side}_palm_vertices_link")
            count = vertices.shape[0]
            hand_quat = self.robot.data.body_quat_w[:, body_index]
            vertices_w = quat_rotate(hand_quat[:, None, :].expand(-1, count, -1).reshape(-1, 4), vertices.unsqueeze(0).expand(1, -1, -1).reshape(-1, 3)).reshape(1, count, 3) + self.robot.data.body_pos_w[:, body_index, None, :]
            vertices_b = quat_rotate_inverse(box_quat[:, None, :].expand(-1, count, -1).reshape(-1, 4), (vertices_w - box_pos[:, None, :]).reshape(-1, 3)).reshape(1, count, 3)
            support_w = self.robot.data.body_pos_w[:, body_index] + quat_rotate(hand_quat, getattr(self, f"{side}_palm_support_link").unsqueeze(0))
            support_b = quat_rotate_inverse(box_quat, support_w - box_pos)
            gaps.append(-0.70 - vertices_b[..., 0].amax(-1))
            yz.append(support_b[:, 1:3])
        return torch.stack(gaps, dim=-1), torch.stack(yz, dim=1)

    def _upper_observation(self):
        gaps, yz = self._palm_surface_state()
        q = self.robot.data.joint_pos[:, self.to_official][:, 15:]
        dq = self.robot.data.joint_vel[:, self.to_official][:, 15:]
        desired = torch.tensor([0.3, 0.0, 0.0], device=self.device).unsqueeze(0)
        value = torch.cat((desired, self._box_twist_B(), gaps[:, :1], yz[:, 0], gaps[:, 1:2], yz[:, 1], q, dq, self.previous_residual), dim=-1)
        if value.shape[-1] != S1H_UPPER_OBS_DIM:
            raise RuntimeError(f"S1H_EXACT_UPPER_OBS_DIM_INVALID:{tuple(value.shape)}")
        return value

    def _contact_forces(self):
        matrix = self.box_robot_contact.data.force_matrix_w
        if matrix is None:
            raise RuntimeError("S1H_EXACT_BOX_CONTACT_MATRIX_NONE")
        if matrix.ndim == 4 and matrix.shape[1] == 1:
            matrix = matrix[:, 0]
        if matrix.shape != (1, len(NON_HAND_NAMES), 3):
            raise RuntimeError(f"S1H_EXACT_BOX_CONTACT_MATRIX_SHAPE:{tuple(matrix.shape)}")
        hand = torch.stack((self.left_box_contact.data.net_forces_w.reshape(1, -1, 3).sum(1), self.right_box_contact.data.net_forces_w.reshape(1, -1, 3).sum(1)), dim=1)
        complete = torch.zeros(1, len(BOX_ROBOT_CONTACT_NAMES), 3, device=self.device)
        complete[:, self.box_left_contact_id] = hand[:, 0]
        complete[:, self.box_right_contact_id] = hand[:, 1]
        complete[:, self.illegal_ids] = matrix
        return complete

    def _critic_observation(self):
        force = self._contact_forces()
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        values = torch.cat((self._official_frame().reshape(1, -1), self._upper_observation(), self.robot.data.root_lin_vel_w, self.robot.data.root_ang_vel_w, self.robot.data.root_pos_w[:, 2:3], force.reshape(1, -1), q, dq), dim=-1)
        return torch.nn.functional.pad(values, (0, max(0, CRITIC_OBS_DIM - values.shape[-1])))[:, :CRITIC_OBS_DIM]

    def _observations(self):
        frame = self._official_frame()
        self.lower_history = torch.roll(self.lower_history, -1, dims=1)
        self.lower_history[:, -1] = frame
        raw = {"lower": self.lower_history.reshape(1, -1), "upper": self._upper_observation(), "critic": self._critic_observation()}
        self.latest_s1u_obs = {key: value.detach().clone() for key, value in raw.items()}
        return raw

    def _governor_update(self):
        standoff = self._standoff()
        stop = float(self.contract["stop_standoff_m"])
        activation = float(self.contract["activation_standoff_m"])
        nominal = float(self.contract["nominal_lower_vx_mps"])
        target = nominal * smoothstep((standoff - stop) / (activation - stop))
        delta = float(self.contract["command_rate_limit_mps2"]) * CONTROL_DT
        self.command_vx = torch.clamp(torch.minimum(torch.maximum(target, self.command_vx - delta), self.command_vx + delta), 0.0, nominal)
        self.last_governor_target = target

    def _reset_exact_dlegal(self):
        # Empirically this reset is required after the PPO adapter setup to
        # recover the exact first D4 lower observation.  The no-extra-reset
        # variant is retained only in the phase-3 audit as a failed probe.
        self.sim.reset()
        for asset in (self.robot, self.box, self.left_box_contact, self.right_box_contact, self.box_robot_contact, self.left_foot_contact, self.right_foot_contact):
            asset.reset()
        q_official = torch.tensor(DEFAULT_JOINT_POS, device=self.device).unsqueeze(0)
        q_official[:, 15:] = self.anchor_q
        q_isaac = q_official[:, self.to_isaac]
        self.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac))
        self.robot.set_joint_position_target(q_isaac)
        self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(PHYSICS_DT)
        self.box.write_root_pose_to_sim(torch.tensor([[BOX_REAR_X + 0.70, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]], device=self.device))
        self.box.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.device))
        self.box.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(PHYSICS_DT); self.box.update(PHYSICS_DT)
        self.left_box_contact.update(PHYSICS_DT); self.right_box_contact.update(PHYSICS_DT); self.box_robot_contact.update(PHYSICS_DT)
        self.left_foot_contact.update(PHYSICS_DT); self.right_foot_contact.update(PHYSICS_DT)
        self.upper_residual.zero_(); self.previous_residual.zero_(); self.last_lower_action.zero_(); self.lower_history.zero_()
        self.command_vx.fill_(float(self.contract["nominal_lower_vx_mps"])); self.last_governor_target.copy_(self.command_vx)
        self.episode_step = 0

    def reset(self, seed=None):
        if seed is not None:
            torch.manual_seed(int(seed)); np.random.seed(int(seed))
        self._reset_exact_dlegal()
        return self._observations(), {}

    def step(self, actions: torch.Tensor):
        if tuple(actions.shape) != (1, 29):
            raise RuntimeError(f"S1H_EXACT_ACTION_SHAPE_INVALID:{tuple(actions.shape)}")
        applied_command = self.command_vx.clone()
        requested = actions[:, 15:].clamp(-self.upper_residual_delta_limit, self.upper_residual_delta_limit)
        activation = smoothstep(torch.tensor([(self.episode_step * CONTROL_DT - 1.0) / 0.5], device=self.device)).unsqueeze(-1)
        self.previous_residual = self.upper_residual.clone()
        self.upper_residual = (self.upper_residual + activation * requested).clamp(-self.upper_residual_absolute_limit, self.upper_residual_absolute_limit)
        self.last_lower_action = actions[:, :15].detach().clone()
        target = self.default.unsqueeze(0) + ACTION_SCALE * torch.cat((self.last_lower_action, torch.zeros_like(self.upper_residual)), dim=-1)
        target[:, 15:] = self.anchor_q + self.upper_residual
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        target_isaac = target[:, self.to_isaac]
        for _ in range(DECIMATION):
            self.robot.set_joint_position_target(target_isaac)
            self.robot.write_data_to_sim()
            self.sim.step(render=True)
            self.robot.update(PHYSICS_DT); self.box.update(PHYSICS_DT)
            self.left_box_contact.update(PHYSICS_DT); self.right_box_contact.update(PHYSICS_DT); self.box_robot_contact.update(PHYSICS_DT)
            self.left_foot_contact.update(PHYSICS_DT); self.right_foot_contact.update(PHYSICS_DT); self.camera.update(PHYSICS_DT)
        self.episode_step += 1
        twist = self._box_twist_B(); gaps, yz = self._palm_surface_state()
        rate = self.upper_residual - self.previous_residual
        near = torch.exp(-((gaps - gaps.clamp(self.surface_near_band[:, 0], self.surface_near_band[:, 1])).square()) / 0.02**2).mean(-1)
        yz_error = yz - self.reference_yz.unsqueeze(0)
        symmetry = (gaps[:, 0] - gaps[:, 1]).square() + (yz_error[:, 0] - yz_error[:, 1]).square().sum(-1)
        terms = {"box_vx_tracking": torch.exp(-((twist[:, 0] - 0.3) / 0.10).square()), "box_vy_tracking": torch.exp(-(twist[:, 1] / 0.08).square()), "box_wz_tracking": torch.exp(-(twist[:, 2] / 0.12).square()), "surface_proximity": near, "bilateral_symmetry": symmetry, "anchor_magnitude": self.upper_residual.square().mean(-1), "residual_rate": rate.square().mean(-1)}
        self.latest_upper_reward = sum((scale * terms[name] for name, scale in self.REWARD_SCALES.items()), torch.zeros(1, device=self.device)) * CONTROL_DT
        force = self._contact_forces(); force_norm = torch.linalg.vector_norm(force, dim=-1)
        illegal = force_norm[:, self.illegal_ids].amax(-1) > ILLEGAL_TERMINATION_FORCE_N
        roll, pitch = rpy_from_wxyz(self.robot.data.root_quat_w)
        fall = (self.robot.data.root_pos_w[:, 2] < 0.55) | (roll.abs() > 0.6) | (pitch.abs() > 0.6)
        terminated = fall | illegal
        truncated = torch.tensor([self.episode_step >= 500], device=self.device)
        q = self.robot.data.joint_pos[:, self.to_official][:, 15:]
        self.terminal_critic_obs = self._critic_observation().detach().clone()
        self.pre_reset_telemetry = {"time_s": torch.tensor([self.episode_step * CONTROL_DT], device=self.device), "standoff_m": self._standoff(), "governor_command_vx": applied_command, "governor_target_vx": self.last_governor_target, "lower_action_15": self.last_lower_action, "box_vx": twist[:, 0], "box_vy": twist[:, 1], "box_wz": twist[:, 2], "base_vx": self.robot.data.root_lin_vel_b[:, 0], "root_height": self.robot.data.root_pos_w[:, 2], "left_palm_gap": gaps[:, 0], "right_palm_gap": gaps[:, 1], "left_palm_y": yz[:, 0, 0], "left_palm_z": yz[:, 0, 1], "right_palm_y": yz[:, 1, 0], "right_palm_z": yz[:, 1, 1], "upper_q": q, "upper_residual": self.upper_residual, "left_contact": (force_norm[:, self.box_left_contact_id] > CONTACT_THRESHOLD_N).float(), "right_contact": (force_norm[:, self.box_right_contact_id] > CONTACT_THRESHOLD_N).float(), "illegal": illegal.float(), "terminated": terminated.float(), "upper_reward": self.latest_upper_reward, **{"upper_term_" + name: value for name, value in terms.items()}}
        self._governor_update()
        if bool((terminated | truncated).any()):
            raw, _ = self.reset()
        else:
            raw = self._observations()
        return raw, torch.zeros(1, device=self.device), terminated, truncated, {}


class S1HExactAdapter(S1UTaskAdapter):
    """FALCON upper PPO adapter with the actual lower action from official ONNX."""

    def __init__(self, physical_env):
        super().__init__(physical_env)
        self.official_lower_onnx = OnnxReferencePolicy()

    def _obs(self, raw):
        if "lower" not in raw:
            raw = self.physical_env.latest_s1u_obs
        self.current_lower_obs = raw["lower"].detach().clone()
        return {"actor_obs": raw["upper"], "critic_obs": raw["critic"]}

    def step(self, actor_state):
        if self.current_lower_obs is None:
            raise RuntimeError("S1H_EXACT_LOWER_OBSERVATION_MISSING")
        upper_action = actor_state["actions"].to(self.device).detach()
        lower_np = self.official_lower_onnx(self.current_lower_obs.detach().cpu().numpy().astype(np.float32, copy=False))[:, :15]
        lower_action = torch.from_numpy(lower_np).to(self.device)
        self.last_lower_action = lower_action.detach().clone()
        raw, _transport_reward, terminated, truncated, _ = self.physical_env.step(torch.cat((lower_action, upper_action), dim=-1))
        terminated = terminated.bool(); truncated = truncated.bool()
        infos = {"time_outs": truncated & ~terminated, "terminated": terminated, "truncated": truncated, "terminal_critic_obs": self.physical_env.terminal_critic_obs.detach().clone(), "pre_reset_telemetry": self.physical_env.pre_reset_telemetry, "frozen_lower_action": self.last_lower_action.detach().clone()}
        return self._obs(raw), {UPPER_KEY: self.physical_env.latest_upper_reward.detach().clone()}, terminated | truncated, infos


def make_env_algo():
    physical = S1HExactPhysicalEnv(ARGS.run_root)
    adapter = S1HExactAdapter(physical)
    algo = S1HUpperPPO(adapter, make_s1h_ppo_config(actor_lr=ARGS.actor_lr, critic_lr=ARGS.critic_lr, rollout_steps=ARGS.rollout_steps, epochs=ARGS.epochs, minibatches=ARGS.minibatches), ARGS.run_root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, physical.device)
    return physical, adapter, algo


def run_trace(adapter, algo, steps, label):
    obs = adapter.reset_all(); rows = []
    with torch.no_grad():
        for step in range(steps):
            lower_before = adapter.current_lower_obs.detach().clone()
            action = torch.zeros(1, UPPER_ACTION_DIM, device=adapter.device) if label == "zero-residual" else algo.deterministic_upper_actions(obs)
            obs, _rewards, dones, infos = adapter.step({"actions": action})
            tele = infos["pre_reset_telemetry"]
            row = {"env_id": 0, "step": step, "label": label, "lower_actor_history_575": clean(lower_before[0])}
            for name, value in tele.items():
                if isinstance(value, torch.Tensor) and value.shape[0] == 1:
                    row[name] = clean(value[0])
            rows.append(row)
            if bool(dones[0]):
                break
    return rows


def parity(adapter, algo):
    rows = run_trace(adapter, algo, ARGS.steps, "zero-residual")
    path = ARGS.run_root / "s1h_training_zero_update_timeseries.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    reference = list(csv.DictReader((RUNS / "s1h_governor_zero_learning_20260813_1405/S1H_governor_zero_learning_10s_telemetry.csv").open()))[3::4]
    columns = {"standoff_m": "standoff_m", "base_vx": "base_vx_b", "box_vx": "box_vx_B", "left_palm_gap": "left_palm_normal_gap_m", "right_palm_gap": "right_palm_normal_gap_m"}
    comparison = {}
    for target, source in columns.items():
        actual = np.asarray([float(row[target]) for row in rows]); expected = np.asarray([float(row[source]) for row in reference[:len(actual)]])
        comparison[target] = {"rmse": float(np.sqrt(np.mean((actual - expected)**2))), "max_abs": float(np.max(np.abs(actual - expected)))}
    actual_q = np.asarray([row["upper_q"] for row in rows]); expected_q = np.asarray([json.loads(row["joint_pos_official_29"])[15:] for row in reference[:len(actual_q)]])
    comparison["upper_q"] = {"rmse": float(np.sqrt(np.mean((actual_q - expected_q)**2))), "max_abs": float(np.max(np.abs(actual_q - expected_q)))}
    for target, source in (("left_contact", "left_box_contact_force"), ("right_contact", "right_box_contact_force")):
        actual = np.asarray([float(row[target]) > .5 for row in rows]); expected = np.asarray([float(row[source]) > CONTACT_THRESHOLD_N for row in reference[:len(actual)]])
        comparison[target] = {"disagreement_ratio": float(np.mean(actual != expected)), "max_abs": float(np.max(np.abs(actual - expected))), "rmse": float(np.sqrt(np.mean((actual - expected)**2)))}
    tolerance = {"standoff_m": .003, "base_vx": .03, "box_vx": .01, "upper_q": .02, "left_palm_gap": .003, "right_palm_gap": .003, "left_contact": .05, "right_contact": .05}
    passed = len(rows) >= ARGS.steps and len(reference) >= len(rows) and all(np.isfinite(item["rmse"]) and item["max_abs"] <= tolerance[name] for name, item in comparison.items())
    payload = {"TRAINING_ZERO_UPDATE_PARITY": "PASS" if passed else "FAIL", "status": "PASS" if passed else "FAIL", "zero_residual": True, "exploration": False, "training_backend": "verified_standalone_D4_scene", "timeseries": str(path), "reference": "/root/autodl-tmp/robotics/runs/s1h_governor_zero_learning_20260813_1405/S1H_governor_zero_learning_10s_telemetry.csv", "alignment": "runner physical steps 3,7,11,... align to S1H 50-Hz control steps", "comparison": comparison, "tolerance": tolerance}
    write_json(ARGS.run_root / "s1h_zero_update_parity.json", payload)
    return payload


def contract(adapter, algo):
    gradient = algo.synthetic_gradient_contract_test()
    payload = {"S1H_CONTRACT": "PASS" if gradient["status"] == "PASS" else "FAIL", "training_backend": "verified_standalone_D4_scene", "physical_lower_execution": "official_ONNX_FALCON_lower_15D_frozen", "upper_observation_dim": S1H_UPPER_OBS_DIM, "gradient": gradient, "ppo": algo.contract_snapshot(), "reward": {"scales": S1HExactPhysicalEnv.REWARD_SCALES, "terms": "R1 box twist; R2 surface proximity; R3 bilateral gap/y/z symmetry; R4 anchor and residual rate"}}
    write_json(ARGS.run_root / "s1h_contract.json", payload)
    return payload


def train5(adapter, algo):
    before = algo.lower_integrity(); obs = adapter.reset_all(); history = []
    for update in range(1, ARGS.updates + 1):
        obs, loss = algo.train_one_iteration(obs)
        history.append({"update": update, **clean(loss), **algo.last_rollout_summary, "lower_integrity": algo.lower_integrity()})
    after = algo.lower_integrity(); checkpoint = ARGS.run_root / "checkpoints" / f"s1h_after_{ARGS.updates}.pt"
    algo.save_checkpoint(checkpoint, {"updates": ARGS.updates, "history": history})
    payload = {"S1H_TRAIN5": "PASS" if before["parameters_exactly_equal"] and after["parameters_exactly_equal"] and after["relative_parameter_l2_delta"] == 0.0 else "FAIL", "history": history, "lower_before": before, "lower_after": after, "checkpoint": str(checkpoint)}
    write_json(ARGS.run_root / "s1h_train5.json", payload)
    return payload


def main():
    physical, adapter, algo = make_env_algo()
    if ARGS.mode == "contract":
        result = contract(adapter, algo)
    elif ARGS.mode == "parity":
        result = parity(adapter, algo)
    else:
        result = train5(adapter, algo)
    print(json.dumps(clean(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
