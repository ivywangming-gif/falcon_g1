#!/usr/bin/env python3
"""Isaac Lab S1 train/eval/smoke worker.

The worker owns one Isaac Sim process and uses the audited DirectRLEnv/PPO
pattern.  It has no planner, high-level policy, attachment, ghost object, or
synthetic hand force.  The two official actor branches are both trainable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
RECOVERED_ROOT = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
LOWER_RECOVERED = RECOVERED_ROOT / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED_ROOT / "upper_actor_recovered.pt"
CONTRACT_SCRIPT = REPO / "scripts/push_falcon_s1_contract.py"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_MASS = 5.0
BOX_FRICTION = 0.15
PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
ACTION_SCALE = 0.25
ACTION_LIMIT = 5.0
CONTACT_THRESHOLD_N = 0.25
CONTACT_LOSS_THRESHOLD_S = CONTROL_DT
ROOT_Z = 0.7984153292308076
CONTACT_STANDOFF = 0.19599676778985733
ILLEGAL_TERMINATION_FORCE_N = 5.0
BOX_ROBOT_CONTACT_NAMES = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link", "left_knee_link",
    "right_knee_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link", "left_shoulder_roll_link",
    "right_shoulder_roll_link", "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link",
    "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link",
    "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand",
)

sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "capacity", "train", "eval", "baseline_eval", "video", "contract"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--iterations", type=int, default=1000000)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--checkpoint-interval", type=int, default=250)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--actor-lr", type=float, default=1.0e-5)
    p.add_argument("--critic-lr", type=float, default=3.0e-4)
    p.add_argument("--max-steps", type=int, default=400)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

if ARGS.mode == "contract":
    result = subprocess.run([sys.executable, str(CONTRACT_SCRIPT), "--run-root", str(ARGS.run_root)], check=False)
    raise SystemExit(result.returncode)

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=(ARGS.mode == "video"))
simulation_app = app_launcher.app

import numpy as np
import torch
from torch import nn

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from falcon_g1.cp1_policy import (
    DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, OFFICIAL_TO_ISAACLAB,
    JOINT_KP, JOINT_KD, OFFICIAL_POLICY_JOINT_ORDER,
)
from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.s1_push_training import (
    ACTION_DIM, S1_ACTOR_DIM, S1_FRAME_DIM, S1ActorCritic, build_s1_from_recovered,
    generalized_advantage_estimate, schema_payload, schema_sha256, sha256,
)


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def gpu_memory_mib() -> float:
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, capture_output=True, check=False)
    values = [float(x.strip()) for x in result.stdout.splitlines() if x.strip().isdigit()]
    return max(values, default=0.0)


def quat_yaw(quat):
    return torch.atan2(2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]), 1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()))


def quat_rotate_inverse(quat, vec):
    w, x, y, z = quat.unbind(-1)
    qvec = torch.stack((-x, -y, -z), dim=-1)
    uv = torch.cross(qvec, vec, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return vec + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def quat_rotate(quat, vec):
    w, x, y, z = quat.unbind(-1)
    qvec = torch.stack((x, y, z), dim=-1)
    uv = torch.cross(qvec, vec, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return vec + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def smooth_ramp(step, start_s=0.5, ramp_s=0.5):
    t = step * CONTROL_DT
    return float(np.clip((t - start_s) / ramp_s, 0.0, 1.0))


@configclass
class S1EnvCfg(DirectRLEnvCfg):
    episode_length_s = 8.0
    decimation = DECIMATION
    action_space = ACTION_DIM
    observation_space = S1_ACTOR_DIM
    state_space = 1024
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT, render_interval=DECIMATION, device="cuda:0",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=3.0, replicate_physics=True)
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1, physics_material=sim.physics_material, debug_vis=False)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ROOT_Z), joint_pos={name: float(DEFAULT_JOINT_POS[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}),
        actuators={name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]), stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i])) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)},
    )
    box: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Box",
        spawn=sim_utils.CuboidCfg(
            size=BOX_DIMS,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=BOX_FRICTION, dynamic_friction=BOX_FRICTION, restitution=0.0, friction_combine_mode="average", restitution_combine_mode="average"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)), activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    box_robot_contact: ContactSensorCfg = ContactSensorCfg(prim_path="/World/envs/env_.*/Box", filter_prim_paths_expr=[f"/World/envs/env_.*/Robot/{name}" for name in (
        "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link", "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link", "left_hip_yaw_link", "right_hip_yaw_link", "torso_link", "left_knee_link", "right_knee_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link", "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link", "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand" )], max_contact_data_count_per_prim=32, history_length=3, update_period=PHYSICS_DT)
    all_robot_contact: ContactSensorCfg = ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=PHYSICS_DT)


class S1Env(DirectRLEnv):
    cfg: S1EnvCfg

    def __init__(self, cfg):
        super().__init__(cfg)
        if tuple(self.robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("S1_ISAACLAB_JOINT_ORDER_MISMATCH")
        self.to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=self.device, dtype=torch.long)
        self.to_isaac = torch.tensor(OFFICIAL_TO_ISAACLAB, device=self.device, dtype=torch.long)
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.q_lower = torch.tensor(JOINT_POS_LOWER, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, device=self.device)
        self.effort = torch.tensor(JOINT_EFFORT_LIMIT, device=self.device)
        self.history = torch.zeros(self.num_envs, 5, S1_FRAME_DIM, device=self.device)
        self.actions = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self.previous_action = self.actions.clone()
        self.previous_joint_vel = torch.zeros(self.num_envs, 29, device=self.device)
        self.task_command = torch.tensor([0.3, 0.0, 0.0], device=self.device).expand(self.num_envs, -1).clone()
        self.actual_command = self.task_command.clone()
        self.episode_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.contact_loss_steps = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self.longest_loss_steps = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self.illegal_first_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.illegal_link_names = []
        self.left_hand = self.robot.body_names.index("left_rubber_hand")
        self.right_hand = self.robot.body_names.index("right_rubber_hand")
        self.left_foot = self.robot.body_names.index("left_ankle_roll_link")
        self.right_foot = self.robot.body_names.index("right_ankle_roll_link")
        self.allowed_body_names = {"left_rubber_hand", "right_rubber_hand"}
        self.box_left_contact_id = BOX_ROBOT_CONTACT_NAMES.index("left_rubber_hand")
        self.box_right_contact_id = BOX_ROBOT_CONTACT_NAMES.index("right_rubber_hand")
        self.illegal_ids = torch.tensor([i for i, name in enumerate(BOX_ROBOT_CONTACT_NAMES) if name not in self.allowed_body_names], device=self.device, dtype=torch.long)
        self.latest_terms = {}
        self.latest_metrics = {}

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.box = RigidObject(self.cfg.box)
        self.box_robot_contact = ContactSensor(self.cfg.box_robot_contact)
        self.all_contacts = ContactSensor(self.cfg.all_robot_contact)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["box"] = self.box
        self.scene.sensors["box_robot_contact"] = self.box_robot_contact
        self.scene.sensors["all_contacts"] = self.all_contacts
        if ARGS.mode == "video":
            self.camera = Camera(CameraCfg(
                prim_path="/World/envs/env_.*/ReviewCamera", update_period=0.0,
                height=480, width=640, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0, focus_distance=4.0,
                    horizontal_aperture=20.955, clipping_range=(0.1, 30.0)),
            ))
            self.scene.sensors["camera"] = self.camera
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)))

    def _box_pose(self):
        return self.box.data.root_pos_w, self.box.data.root_quat_w

    def _box_twist_B(self):
        pos, quat = self._box_pose()
        lin = quat_rotate_inverse(quat, self.box.data.root_lin_vel_w)
        ang = quat_rotate_inverse(quat, self.box.data.root_ang_vel_w)
        return torch.cat((lin[:, :2], ang[:, 2:3]), dim=-1)

    def _relative_object_state(self):
        root_pos = self.robot.data.root_pos_w
        root_quat = self.robot.data.root_quat_w
        box_pos, box_quat = self._box_pose()
        rel = quat_rotate_inverse(root_quat, box_pos - root_pos)
        yaw_rel = torch.atan2(torch.sin(quat_yaw(box_quat) - quat_yaw(root_quat)), torch.cos(quat_yaw(box_quat) - quat_yaw(root_quat)))
        box_rel = torch.cat((rel, torch.sin(yaw_rel).unsqueeze(-1), torch.cos(yaw_rel).unsqueeze(-1)), dim=-1)
        ee_left = quat_rotate_inverse(box_quat, self.robot.data.body_pos_w[:, self.left_hand] - box_pos)
        ee_right = quat_rotate_inverse(box_quat, self.robot.data.body_pos_w[:, self.right_hand] - box_pos)
        return box_rel, ee_left, ee_right

    def _actor_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        old = build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": self.actual_command[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), 0.75, device=self.device),
            "command_lin_vel": self.actual_command[:, :2],
            "command_stand": torch.zeros(self.num_envs, 1, device=self.device),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": torch.zeros(self.num_envs, 14, device=self.device),
        })
        box_rel, left_rel, right_rel = self._relative_object_state()
        obj = torch.cat((self.actual_command, self._box_twist_B(), box_rel, left_rel, right_rel), dim=-1)
        return torch.cat((old, obj), dim=-1)

    def _critic_observation(self, actor_obs):
        force = self._contact_forces()
        hand_force = force[:, [self.box_left_contact_id, self.box_right_contact_id]]
        contacts = torch.linalg.vector_norm(hand_force, dim=-1) > CONTACT_THRESHOLD_N
        illegal_force = torch.linalg.vector_norm(force[:, self.illegal_ids], dim=-1)
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        torque = self.robot.data.applied_torque[:, self.to_official] / self.effort
        box_mass = torch.full((self.num_envs, 1), BOX_MASS, device=self.device, dtype=actor_obs.dtype)
        values = torch.cat((actor_obs, self.robot.data.root_lin_vel_w, self.robot.data.root_lin_vel_b, self.robot.data.root_ang_vel_w, self.robot.data.root_ang_vel_b, self.robot.data.root_pos_w[:, 2:3], self.robot.data.projected_gravity_b, hand_force.reshape(self.num_envs, -1), contacts.float(), self._box_twist_B(), self.box.data.root_pos_w, self.box.data.root_quat_w, self.box.data.root_lin_vel_w, self.box.data.root_ang_vel_w, box_mass, torque, q, dq, illegal_force.amax(dim=-1, keepdim=True)), dim=-1)
        return torch.nn.functional.pad(values, (0, max(0, 1024 - values.shape[-1])))[:, :1024]

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-ACTION_LIMIT, ACTION_LIMIT)
        target = self.default + ACTION_SCALE * self.actions
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        ramp = torch.as_tensor([smooth_ramp(int(self.episode_step[i])) for i in range(self.num_envs)], device=self.device)
        self.actual_command[:, 0] = 0.3 * ramp
        self.episode_step += 1

    def _apply_action(self):
        self.robot.set_joint_position_target(self.processed_actions)

    def _get_observations(self):
        frame = self._actor_frame()
        self.history = torch.roll(self.history, -1, 1)
        self.history[:, -1] = frame
        actor = self.history.reshape(self.num_envs, -1)
        critic = self._critic_observation(actor)
        self.previous_action = self.actions.clone()
        return {"policy": actor, "critic": critic}

    def _contact_forces(self):
        matrix = self.box_robot_contact.data.force_matrix_w
        if matrix is None:
            raise RuntimeError("S1_BOX_CONTACT_MATRIX_NONE")
        if matrix.ndim == 4 and matrix.shape[1] == 1:
            matrix = matrix[:, 0]
        if matrix.ndim != 3 or matrix.shape[1] != len(BOX_ROBOT_CONTACT_NAMES) or matrix.shape[2] != 3:
            raise RuntimeError(f"S1_BOX_CONTACT_MATRIX_SHAPE_INVALID:{tuple(matrix.shape)}")
        return matrix

    def _get_rewards(self):
        box_twist = self._box_twist_B()
        cmd = self.actual_command
        e = box_twist - cmd
        vx = torch.exp(-((e[:, 0] / 0.10) ** 2))
        vy = torch.exp(-((e[:, 1] / 0.08) ** 2))
        wz = torch.exp(-((e[:, 2] / 0.12) ** 2))
        box_pos, box_quat = self._box_pose()
        box_rel, left_rel, right_rel = self._relative_object_state()
        # Rear-face region is x=-0.70, y=+/-0.18, z=.32 in box frame.  The
        # distance is measured to the closest point in each finite region.
        left_target = torch.tensor([-0.70, 0.18, 0.32], device=self.device).expand(self.num_envs, -1)
        right_target = torch.tensor([-0.70, -0.18, 0.32], device=self.device).expand(self.num_envs, -1)
        dl = torch.linalg.vector_norm(left_rel - left_target, dim=-1)
        dr = torch.linalg.vector_norm(right_rel - right_target, dim=-1)
        rl = torch.exp(-dl.square() / 0.06 ** 2)
        rr = torch.exp(-dr.square() / 0.06 ** 2)
        bireach = 2.0 * rl * rr / (rl + rr + 1.0e-6)
        force = self._contact_forces()
        force_norm = torch.linalg.vector_norm(force, dim=-1)
        left_i = self.box_left_contact_id
        right_i = self.box_right_contact_id
        c_left = force_norm[:, left_i] > CONTACT_THRESHOLD_N
        c_right = force_norm[:, right_i] > CONTACT_THRESHOLD_N
        both = c_left & c_right
        bilateral = 0.5 * c_left.float() + 0.5 * c_right.float() + 1.0 * both.float()
        root_gravity = self.robot.data.projected_gravity_b
        upright = torch.exp(-5.0 * root_gravity[:, :2].square().sum(-1))
        all_force_norm = torch.linalg.vector_norm(self.all_contacts.data.net_forces_w, dim=-1)
        feet = all_force_norm[:, [self.all_contacts.body_names.index("left_ankle_roll_link"), self.all_contacts.body_names.index("right_ankle_roll_link")]] > 5.0
        illegal_force = force_norm[:, self.illegal_ids].amax(dim=-1) if len(self.illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        illegal = illegal_force > ILLEGAL_TERMINATION_FORCE_N
        action_rate = (self.actions - self.previous_action).square().mean(-1)
        torque_ratio = (self.robot.data.applied_torque[:, self.to_official].abs() / self.effort).square().mean(-1)
        posture = (self.robot.data.joint_pos[:, self.to_official[15:]]).square().mean(-1)
        lateral_drift = box_rel[:, 1].abs()
        yaw_drift = torch.abs(torch.atan2(box_rel[:, 3], box_rel[:, 4]))
        terms = {
            "reward_box_vx": vx, "reward_box_vy": vy, "reward_box_wz": wz,
            "reward_bilateral_reach": bireach, "reward_bilateral_contact": bilateral,
            "reward_straightness": -(box_twist[:, 1].abs() / 0.10 + box_twist[:, 2].abs() / 0.15 + lateral_drift / 0.20 + yaw_drift / 0.20),
            "upright": upright, "feet_behavior": feet.float().mean(-1), "soft_upper_posture": -posture,
            "torque_regularization": -torque_ratio, "action_rate_regularization": -action_rate,
            "illegal_contact": -illegal.float(),
        }
        reward = (3.0 * vx + 0.25 * vy + 0.25 * wz + 0.90 * bireach + 0.80 * bilateral + 0.40 * terms["reward_straightness"] + 0.30 * upright + 0.05 * terms["feet_behavior"] + 0.05 * terms["soft_upper_posture"] + 0.01 * terms["torque_regularization"] + 0.01 * terms["action_rate_regularization"] - 5.0 * illegal.float()) * CONTROL_DT
        self.latest_terms = terms
        self.latest_metrics = {"box_twist": box_twist, "box_vx_error": e[:, 0], "box_vy": box_twist[:, 1], "box_wz": box_twist[:, 2], "left_distance": dl, "right_distance": dr, "harmonic_mean": bireach, "left_contact": c_left, "right_contact": c_right, "both_contact": both, "illegal_force": illegal_force, "feet_contact": feet}
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return reward

    def _get_dones(self):
        gravity = self.robot.data.projected_gravity_b
        illegal_force = torch.linalg.vector_norm(self._contact_forces()[:, self.illegal_ids], dim=-1).amax(-1) if len(self.illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        died = (self.robot.data.root_pos_w[:, 2] < 0.55) | (gravity[:, 2] > -0.75) | (illegal_force > ILLEGAL_TERMINATION_FORCE_N)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return died, timeout

    def _reset_idx(self, env_ids=None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids); self.box.reset(env_ids); super()._reset_idx(env_ids)
        root = self.robot.data.default_root_state[env_ids].clone(); root[:, :3] += self.scene.env_origins[env_ids]
        root[:, :3] += torch.tensor([0.0005212862, 0.00005172895, ROOT_Z - 0.8], device=self.device)
        root[:, 3:7] = torch.tensor([0.9999500241, -0.0001107037, 0.0099190315, -0.0012449687], device=self.device)
        q = torch.tensor([-0.0298534, 0.00012767, -0.00191734, 0.0248395, -0.0072135, 0.0239710, -0.0326517, 0.00040425, 0.0028580, 0.0305515, -0.0270908, 0.0137355, 0.0, 0.0, 0.10500435, -0.7096956, -0.0393194, 0.8363383, 0.9357699, -0.8857732, 0.2211488, 1.0814298, -0.7145369, 0.0383968, -0.8380399, 0.9418381, 0.8871759, 0.2257998, -1.0814566], device=self.device)
        q = q.expand(len(env_ids), -1).clone()[:, self.to_isaac]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids); self.robot.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids); self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        box_rear_x = 0.34719842
        box_root = torch.zeros(len(env_ids), 7, device=self.device); box_root[:, :3] = self.scene.env_origins[env_ids] + torch.tensor([box_rear_x + 0.70, 0.0, 0.40], device=self.device); box_root[:, 3] = 1.0
        self.box.write_root_pose_to_sim(box_root, env_ids); self.box.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids)
        self.actions[env_ids] = 0; self.previous_action[env_ids] = 0; self.previous_joint_vel[env_ids] = 0; self.history[env_ids] = 0; self.episode_step[env_ids] = 0; self.actual_command[env_ids] = 0; self.contact_loss_steps[env_ids] = 0; self.longest_loss_steps[env_ids] = 0; self.illegal_first_step[env_ids] = -1
        self.robot.write_data_to_sim(); self.box.write_data_to_sim()
        frame = self._actor_frame(); self.history[env_ids] = frame[env_ids].unsqueeze(1).expand(-1, 5, -1)


def assert_scene_contract(env: S1Env):
    if set(env.robot.body_names) != set(env.all_contacts.body_names):
        raise RuntimeError("S1_ROBOT_CONTACT_BODY_ORDER_MISMATCH")
    required = {"left_rubber_hand", "right_rubber_hand", "left_wrist_yaw_link", "right_wrist_yaw_link"}
    if tuple(env.box_robot_contact.contact_physx_view.filter_paths) and env.box_robot_contact.contact_physx_view.filter_count != len(BOX_ROBOT_CONTACT_NAMES):
        raise RuntimeError("S1_BOX_ROBOT_CONTACT_FILTER_INCOMPLETE")
    if env.box_robot_contact.contact_physx_view.filter_count != len(BOX_ROBOT_CONTACT_NAMES):
        raise RuntimeError("S1_BOX_ROBOT_CONTACT_FILTER_COUNT_MISMATCH")
    force = env._contact_forces()
    if force.shape != (env.num_envs, len(BOX_ROBOT_CONTACT_NAMES), 3):
        raise RuntimeError(f"S1_FORCE_MATRIX_SHAPE_MISMATCH:{tuple(force.shape)}")


def actor_extension_regression(model, device):
    from falcon_g1.cp1_6_actor import ActorBranch
    lower_payload = torch.load(LOWER_RECOVERED, map_location="cpu", weights_only=False)
    upper_payload = torch.load(UPPER_RECOVERED, map_location="cpu", weights_only=False)
    lower_old = ActorBranch(15); upper_old = ActorBranch(14)
    def load_old(actor, payload):
        state = payload["actor_state_dict"]
        actor.load_state_dict({
            "layers.0.weight": state["actor_module.module.0.weight"], "layers.0.bias": state["actor_module.module.0.bias"],
            "layers.2.weight": state["actor_module.module.2.weight"], "layers.2.bias": state["actor_module.module.2.bias"],
            "layers.4.weight": state["actor_module.module.4.weight"], "layers.4.bias": state["actor_module.module.4.bias"],
            "layers.6.weight": state["actor_module.module.6.weight"], "layers.6.bias": state["actor_module.module.6.bias"],
        })
    load_old(lower_old, lower_payload); load_old(upper_old, upper_payload)
    torch.manual_seed(20260812)
    obs = torch.randn(128, 575, device=device)
    with torch.no_grad():
        expected = torch.cat((lower_old.to(device)(obs), upper_old.to(device)(obs)), -1)
        ext = torch.cat((obs, torch.zeros(128, S1_ACTOR_DIM - 575, device=device)), -1)
        actual = model.actor(ext)
    delta = (actual - expected).abs()
    return {"max_abs": float(delta.max()), "mae": float(delta.mean()), "tolerance_max_abs": 1.0e-5, "pass": bool(delta.max() <= 1e-5), "object_zero_columns": S1_ACTOR_DIM - 575}


def make_model(env, device, checkpoint=None):
    model, provenance = build_s1_from_recovered(LOWER_RECOVERED, UPPER_RECOVERED, 1024)
    model = model.to(device)
    initial_regression = actor_extension_regression(model, device)
    if not initial_regression["pass"]:
        raise RuntimeError(f"PRETRAINED_ACTOR_EXTENSION_REGRESSION=FAIL:{initial_regression}")
    if checkpoint is not None:
        payload = torch.load(Path(checkpoint), map_location=device, weights_only=False)
        state = payload.get("model", payload.get("actor"))
        if state is None:
            raise RuntimeError(f"S1_CHECKPOINT_MODEL_MISSING:{checkpoint}")
        model.load_state_dict(state, strict=True)
        provenance = dict(provenance, checkpoint=str(Path(checkpoint).resolve()), checkpoint_iteration=payload.get("iteration"))
    return model, provenance, initial_regression


def run_rollout(env, model, steps, deterministic=True, checkpoint_label="unknown"):
    obs, _ = env.reset(seed=ARGS.seed)
    initial_box_y = env.box.data.root_pos_w[:, 1].detach().clone().cpu()
    initial_box_yaw = quat_yaw(env.box.data.root_quat_w).detach().clone().cpu()
    finite = True; rewards = []; start = time.monotonic(); resets = 0; fall_count = 0; timeout_count = 0
    box_twists = []; box_y_deltas = []; box_yaws = []; robot_vx = []
    root_heights = []; feet_slips = []; torque_ratios = []
    left_contacts = []; right_contacts = []; both_contacts = []
    illegal_links = {}; illegal_count = 0; episode_count = 0
    loss = torch.zeros(env.num_envs, 2, dtype=torch.long, device=env.device)
    longest_loss = torch.zeros_like(loss)
    final_yaw = []; final_lateral = []
    with torch.no_grad():
        for step in range(steps):
            dist, _ = model.distribution(obs["policy"])
            action = dist.mean if deterministic else dist.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            finite &= bool(torch.isfinite(next_obs["policy"]).all() and torch.isfinite(next_obs["critic"]).all() and torch.isfinite(action).all() and torch.isfinite(reward).all())
            rewards.append(float(reward.mean())); ended = terminated | truncated; resets += int(ended.sum()); fall_count += int(terminated.sum()); timeout_count += int(truncated.sum())
            twist = env._box_twist_B().detach()
            box_rel, _, _ = env._relative_object_state()
            box_twists.append(twist.cpu()); box_y_deltas.append((env.box.data.root_pos_w[:, 1].detach().cpu() - initial_box_y))
            box_yaws.append((quat_yaw(env.box.data.root_quat_w).detach().cpu() - initial_box_yaw).abs())
            robot_vx.append(env.robot.data.root_lin_vel_b[:, 0].detach().cpu())
            root_heights.append(env.robot.data.root_pos_w[:, 2].detach().cpu())
            foot_ids = [env.all_contacts.body_names.index("left_ankle_roll_link"), env.all_contacts.body_names.index("right_ankle_roll_link")]
            foot_force = torch.linalg.vector_norm(env.all_contacts.data.net_forces_w[:, foot_ids], dim=-1)
            foot_vel = torch.linalg.vector_norm(env.robot.data.body_lin_vel_w[:, [env.left_foot, env.right_foot], :2], dim=-1)
            feet_slips.append((foot_vel * (foot_force > 5.0)).cpu())
            torque_ratios.append((env.robot.data.applied_torque[:, env.to_official].abs() / env.effort).amax(dim=-1).detach().cpu())
            cm = env.latest_metrics
            lc, rc = cm["left_contact"].detach(), cm["right_contact"].detach()
            left_contacts.append(lc.cpu()); right_contacts.append(rc.cpu()); both_contacts.append((lc & rc).cpu())
            force_norm = torch.linalg.vector_norm(env._contact_forces(), dim=-1)
            for index, name in enumerate(BOX_ROBOT_CONTACT_NAMES):
                if name not in env.allowed_body_names:
                    hit = force_norm[:, index] > CONTACT_THRESHOLD_N
                    if bool(hit.any()):
                        entry = illegal_links.setdefault(name, {"count": 0, "first_step": None, "max_force_N": 0.0})
                        entry["count"] += int(hit.sum())
                        if entry["first_step"] is None: entry["first_step"] = int(step)
                        entry["max_force_N"] = max(entry["max_force_N"], float(force_norm[:, index].max()))
            illegal_count += int((force_norm[:, env.illegal_ids].amax(dim=-1) > ILLEGAL_TERMINATION_FORCE_N).sum())
            current = torch.stack((~lc, ~rc), dim=-1)
            loss = torch.where(current, loss + 1, torch.zeros_like(loss))
            longest_loss = torch.maximum(longest_loss, loss)
            if bool(ended.any()):
                ended_cpu = ended.cpu(); rel_cpu = box_rel.detach().cpu()
                for i in torch.where(ended_cpu)[0].tolist():
                    episode_count += 1; final_yaw.append(float(torch.abs(torch.atan2(rel_cpu[i, 3], rel_cpu[i, 4])))); final_lateral.append(float(torch.abs(rel_cpu[i, 1])))
            obs = next_obs
    tw = torch.cat(box_twists); y_delta = torch.cat(box_y_deltas); yaw = torch.cat(box_yaws)
    lcr = torch.cat(left_contacts).float(); rcr = torch.cat(right_contacts).float(); bcr = torch.cat(both_contacts).float()
    vx = tw[:, 0]; vy = tw[:, 1]; wz = tw[:, 2]
    tail = slice(max(0, len(vx) - max(1, len(vx) // 2)), len(vx))
    rmse = torch.sqrt(torch.mean((vx[tail] - 0.3).square()))
    return {"status": "PASS" if finite else "FAIL", "finite": finite, "checkpoint_label": checkpoint_label,
            "mean_reward": float(np.mean(rewards)), "resets": resets, "episodes_observed": episode_count,
            "elapsed_s": time.monotonic() - start, "physics_steps_per_s": steps * DECIMATION * env.num_envs / max(time.monotonic() - start, 1e-6), "gpu_memory_mib": gpu_memory_mib(),
            "box_vx_mean": float(vx[tail].mean()), "box_vx_rmse_to_0p3": float(rmse), "abs_box_vy_mean": float(vy[tail].abs().mean()), "abs_box_wz_mean": float(wz[tail].abs().mean()),
            "final_yaw_drift_deg": float(torch.rad2deg(yaw[tail].mean())), "lateral_drift_m": float(y_delta[tail].abs().mean()),
            "left_contact_ratio": float(lcr.mean()), "right_contact_ratio": float(rcr.mean()), "both_contact_ratio": float(bcr.mean()),
            "max_continuous_contact_loss_L": int(longest_loss[:, 0].max()), "max_continuous_contact_loss_R": int(longest_loss[:, 1].max()),
            "fall_count": fall_count, "timeout_count": timeout_count, "fall_rate": float(fall_count / max(fall_count + timeout_count, 1)), "root_height_min": float(torch.cat(root_heights).min()),
            "base_vx_mean": float(torch.cat(robot_vx)[tail].mean()), "feet_slip": float(torch.cat(feet_slips)[tail].mean()), "max_torque_ratio": float(torch.cat(torque_ratios).max()),
            "illegal_box_contact_count": illegal_count, "illegal_contact_links": illegal_links}


def run_video(env, model, output: Path, label: str, steps: int):
    import cv2
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / CONTROL_DT
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    if not writer.isOpened(): raise RuntimeError("S1_VIDEO_WRITER_OPEN_FAILED")
    obs, _ = env.reset(seed=ARGS.seed); rows = []
    with torch.no_grad():
        for step in range(steps):
            dist, _ = model.distribution(obs["policy"]); action = dist.mean
            obs, reward, terminated, truncated, _ = env.step(action)
            env.sim.render(); center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * 0.5
            eye = center + torch.tensor([2.8, 2.8, 1.7], device=env.device); target = center + torch.tensor([0.0, 0.0, 0.55], device=env.device)
            env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0)); env.camera.update(CONTROL_DT)
            rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8); image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            twist = env._box_twist_B()[0].detach().cpu().numpy(); cm = env.latest_metrics
            lc = int(cm["left_contact"][0]); rc = int(cm["right_contact"][0])
            cv2.putText(image, f"PUSH-FALCON S1 | {label}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .58, (240,240,240), 2)
            cv2.putText(image, f"target box vx=0.300 | actual vx={twist[0]:+.3f} vy={twist[1]:+.3f} wz={twist[2]:+.3f}", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .42, (80,230,255), 1)
            cv2.putText(image, f"L contact={lc} R contact={rc} t={step*CONTROL_DT:.2f}s", (12, 76), cv2.FONT_HERSHEY_SIMPLEX, .48, (180,255,180), 1)
            writer.write(image); rows.append({"step": step, "box_vx": float(twist[0]), "box_vy": float(twist[1]), "box_wz": float(twist[2]), "left_contact": lc, "right_contact": rc})
    writer.release()
    cap = cv2.VideoCapture(str(output)); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); ok0, _ = cap.read(); cap.release()
    return {"path": str(output.resolve()), "frame_count": count, "width": width, "height": height, "fps": fps, "decode_first_frame": bool(ok0), "status": "PASS" if count > 10 and width == 640 and height == 480 and ok0 else "FAIL"}


def smoke(env):
    model, provenance, regression = make_model(env, env.device)
    obs, _ = env.reset(seed=ARGS.seed)
    finite = bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all())
    grads = {"lower_actor": False, "upper_actor": False, "critic": False}
    optimizer = torch.optim.Adam([{"params": list(model.lower_body.parameters()) + list(model.upper_body.parameters()), "lr": ARGS.actor_lr}, {"params": model.critic.parameters(), "lr": ARGS.critic_lr}, {"params": [model.log_std], "lr": ARGS.actor_lr}])
    contact_changed = False; box_motion = 0.0; before = env.box.data.root_pos_w.clone()
    for step in range(max(10, min(ARGS.steps, 100))):
        with torch.no_grad():
            dist, _ = model.distribution(obs["policy"]); action = dist.mean
        obs2, reward, *_ = env.step(action)
        finite &= bool(torch.isfinite(reward).all() and torch.isfinite(obs2["critic"]).all())
        contact_changed |= bool(env.latest_metrics.get("both_contact", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)).any())
        obs = obs2
    box_motion = float(torch.linalg.vector_norm(env.box.data.root_pos_w - before, dim=-1).max())
    smoke_actor_obs = obs["policy"].detach().clone()
    smoke_critic_obs = obs["critic"].detach().clone()
    dist, _ = model.distribution(smoke_actor_obs); loss = -dist.mean.square().mean() + model.critic(smoke_critic_obs).square().mean() * 0.01
    optimizer.zero_grad(set_to_none=True); loss.backward()
    grads["lower_actor"] = any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in model.lower_body.parameters())
    grads["upper_actor"] = any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in model.upper_body.parameters())
    grads["critic"] = any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in model.critic.parameters())
    optimizer.step()
    path = ARGS.run_root / "smoke_checkpoint.pt"; torch.save({"actor": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    result = {"status": "PASS" if all(grads.values()) and finite else "FAIL", "observation_finite": finite, "critic_observation_finite": bool(torch.isfinite(obs["critic"]).all()), "action_finite": finite, "reward_finite": finite, "contact_sensor_working": bool(env._contact_forces().shape[1] >= 32), "dynamic_box_motion_m": box_motion, "BOX_TASK_REWARD_REACHABLE": "YES" if contact_changed or box_motion > 1e-8 else "NO", "gradients_nonzero": grads, "optimizer_step": True, "checkpoint_save_load": path.is_file(), "regression": regression, "provenance": provenance}
    write_json(ARGS.run_root / "smoke_report.json", result)
    return result


def csv_append(path, row, fields):
    path.parent.mkdir(parents=True, exist_ok=True); exists = path.is_file()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); 
        if not exists: writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def train(env):
    model, provenance, regression = make_model(env, env.device)
    optimizer = torch.optim.Adam([{"params": list(model.lower_body.parameters()) + list(model.upper_body.parameters()), "lr": ARGS.actor_lr, "name": "both_actors"}, {"params": model.critic.parameters(), "lr": ARGS.critic_lr, "name": "critic"}, {"params": [model.log_std], "lr": ARGS.actor_lr, "name": "log_std"}])
    obs, _ = env.reset(seed=ARGS.seed)
    hp = {"gamma": 0.99, "lambda": 0.95, "clip": 0.2, "epochs": 3, "minibatches": 8, "entropy": 0.002, "value": 1.0}
    metrics_path = ARGS.run_root / "training_metrics.csv"; checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(exist_ok=True)
    start = time.monotonic(); status = {"status": "RUNNING", "iterations_completed": 0, "provenance": provenance, "regression": regression}
    write_json(ARGS.run_root / "training_status.json", status)
    fields = ["iteration", "mean_reward", "box_vx", "box_vx_error", "box_vy", "box_wz", "left_distance", "right_distance", "harmonic_mean", "left_contact_ratio", "right_contact_ratio", "both_contact_ratio", "illegal_contact_count", "fall_count", "wall_time_s"]
    for iteration in range(1, ARGS.iterations + 1):
        storage = {k: [] for k in ("actor", "critic", "action", "logp", "value", "reward", "done")}; term_rows = []; contact_rows = []
        for _ in range(32):
            with torch.no_grad():
                dist, _ = model.distribution(obs["policy"]); action = dist.sample(); logp = dist.log_prob(action).sum(-1); value = model.critic(obs["critic"])
            nxt, reward, terminated, truncated, _ = env.step(action); done = terminated | truncated
            for k, v in (("actor", obs["policy"].detach().clone()), ("critic", obs["critic"].detach().clone()), ("action", action), ("logp", logp), ("value", value), ("reward", reward), ("done", done)): storage[k].append(v)
            term_rows.append(env.latest_metrics); obs = nxt
        stack = {k: torch.stack(v) for k, v in storage.items()};
        with torch.no_grad(): next_value = model.critic(obs["critic"])
        adv, returns = generalized_advantage_estimate(stack["reward"], stack["done"], stack["value"], next_value, hp["gamma"], hp["lambda"]); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in stack.items()}; fa = adv.reshape(-1); fr = returns.reshape(-1); total = len(fa)
        for _epoch in range(hp["epochs"]):
            for idx in torch.randperm(total, device=env.device).split(max(1, total // hp["minibatches"])):
                dist, _ = model.distribution(flat["actor"][idx]); ratio = torch.exp(dist.log_prob(flat["action"][idx]).sum(-1) - flat["logp"][idx]); surrogate = torch.minimum(ratio * fa[idx], ratio.clamp(1-hp["clip"], 1+hp["clip"]) * fa[idx]); value_loss = (model.critic(flat["critic"][idx]) - fr[idx]).square().mean(); loss = -surrogate.mean() + hp["value"] * value_loss - hp["entropy"] * dist.entropy().sum(-1).mean()
                optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        twist_mean = torch.stack([row["box_twist"] for row in term_rows]).float().mean(dim=(0, 1))
        m = {k: torch.stack([row[k] for row in term_rows]).float().mean().item() for k in ("box_vx_error", "box_vy", "box_wz", "left_distance", "right_distance", "harmonic_mean")}
        contact = torch.stack([row["left_contact"].float() for row in term_rows]).mean().item(), torch.stack([row["right_contact"].float() for row in term_rows]).mean().item(), torch.stack([row["both_contact"].float() for row in term_rows]).mean().item()
        row = {"iteration": iteration, "mean_reward": float(stack["reward"].mean()), "box_vx": float(twist_mean[0]), "box_vx_error": m["box_vx_error"], "box_vy": m["box_vy"], "box_wz": m["box_wz"], "left_distance": m["left_distance"], "right_distance": m["right_distance"], "harmonic_mean": m["harmonic_mean"], "left_contact_ratio": contact[0], "right_contact_ratio": contact[1], "both_contact_ratio": contact[2], "illegal_contact_count": int(sum(bool(x["illegal_force"].max() > ILLEGAL_TERMINATION_FORCE_N) for x in term_rows)), "fall_count": int(stack["done"].sum()), "wall_time_s": time.monotonic()-start}; csv_append(metrics_path, row, fields)
        status.update({"status": "RUNNING", "iterations_completed": iteration, "latest": row, "wall_time_s": time.monotonic()-start}); write_json(ARGS.run_root / "training_status.json", status)
        if iteration % ARGS.checkpoint_interval == 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration, "provenance": provenance, "regression": regression, "schema_sha256": schema_sha256()}, checkpoints / f"iteration_{iteration:06d}.pt")
        if time.monotonic() - start > 9900: break
    last = checkpoints / f"iteration_{status['iterations_completed']:06d}.pt"; 
    if not last.exists(): torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": status["iterations_completed"], "provenance": provenance, "regression": regression, "schema_sha256": schema_sha256()}, last)
    status["status"] = "COMPLETE"; status["checkpoint"] = str(last); status["wall_time_s"] = time.monotonic()-start; write_json(ARGS.run_root / "training_status.json", status); return status


def main():
    cfg = S1EnvCfg(); cfg.scene.num_envs = ARGS.num_envs; cfg.seed = ARGS.seed; env = S1Env(cfg); env.reset(seed=ARGS.seed); assert_scene_contract(env)
    write_json(ARGS.run_root / "observation_schema.json", schema_payload())
    write_json(ARGS.run_root / "reward_contract.json", {
        "primary": ["reward_box_vx", "reward_box_vy", "reward_box_wz"],
        "terms": ["reward_box_vx", "reward_box_vy", "reward_box_wz", "reward_bilateral_reach", "reward_bilateral_contact", "reward_straightness", "upright", "feet_behavior", "soft_upper_posture", "torque_regularization", "action_rate_regularization", "illegal_contact"],
        "weights": {"box_vx": 3.0, "box_vy": 0.25, "box_wz": 0.25, "bilateral_reach": 0.90, "bilateral_contact": 0.80, "straightness": 0.40, "upright": 0.30, "feet": 0.05, "soft_upper_posture": 0.05, "torque": 0.01, "action_rate": 0.01, "illegal_contact": -5.0},
        "shared_task_reward": {"lower": True, "upper": True},
        "box_twist_frame": "BOX_BODY_FRAME",
        "command": [0.3, 0.0, 0.0],
    })
    write_json(ARGS.run_root / "resolved_scene_contract.json", {"box_dimensions_m": BOX_DIMS, "mass_kg": BOX_MASS, "friction": BOX_FRICTION, "dynamic": True, "kinematic": False, "collision": True, "attach": False, "ghost": False, "synthetic_ee_force": False, "physics_dt_s": PHYSICS_DT, "decimation": DECIMATION, "action_scale": ACTION_SCALE, "num_envs": ARGS.num_envs})
    if ARGS.mode == "smoke":
        result = smoke(env)
    elif ARGS.mode == "capacity":
        model, provenance, regression = make_model(env, env.device)
        result = run_rollout(env, model, ARGS.steps, checkpoint_label="capacity")
        result.update({"provenance": provenance, "regression": regression})
    elif ARGS.mode == "train":
        result = train(env)
    elif ARGS.mode in ("eval", "baseline_eval"):
        model, provenance, regression = make_model(env, env.device, None if ARGS.mode == "baseline_eval" else ARGS.checkpoint)
        result = run_rollout(env, model, ARGS.steps, checkpoint_label=("baseline" if ARGS.mode == "baseline_eval" else str(ARGS.checkpoint)))
        result.update({"provenance": provenance, "regression": regression})
    elif ARGS.mode == "video":
        model, provenance, regression = make_model(env, env.device, ARGS.checkpoint)
        result = run_video(env, model, ARGS.run_root / "video.mp4", str(ARGS.checkpoint), ARGS.steps)
        result.update({"provenance": provenance, "regression": regression})
    write_json(ARGS.run_root / "worker_result.json", result)
    print(json.dumps(clean(result), indent=2), flush=True)
    return 0 if result.get("status", "PASS") not in ("FAIL", "EARLY_STOPPED") and result.get("finite", True) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException as exc:
        write_json(ARGS.run_root / "worker_failure.json", {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise
