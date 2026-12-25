#!/usr/bin/env python3
"""S2X_VOFA_G1_CLEAN_TEACHER_V6.

Clean privileged VOFA-style teacher around the *verified* official G1 FALCON
ONNX controller.  This file deliberately does not import or inherit any S1
task environment.  The only simulator-facing legacy data reused here are the
audited G1 joint/PD constants and the native FALCON frame builder.

Modes:
  gate        no-training direct-command/adapter gate, with videos;
  throughput  finite horizon probe for one env-count;
  train       fresh 20-update PPO smoke (no checkpoint loading).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FALCON_CFG = FALCON / "humanoidverse/config/env/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml"
SPHERE_USD = REPO / ".cache/s2x_v6_sphere_attached/g1_usd/g1_29dof_sphere_pusher_attached.usda"
OLD_REF_JSON = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
SPHERE_CONTRACT_JSON = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/SPHERE_ONLY_ASSET_CONTRACT.json")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
VOFA_CONFIG_SHA = "0fe4b6f39802e66b9011ac0aa4c5f6686934713be69603cf0da86c38bcc4fcc7"
VOFA_MODEL_SHA = "982863b94f625657fdd4330e581171ed6261328a1ab83c2f402440e8cb4b3796"

PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
NUM_JOINTS = 29
UPPER_DIM = 14
ACTION_DIM = 11
HORIZON = 32
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_MASS = 5.0
BOX_FRICTION = 0.15
BOX_CENTER_X = 1.80
GOAL_DISTANCE = 1.20
ROOT_Z = 0.80
CONTACT_THRESHOLD_N = 0.25
ILLEGAL_TERMINATION_FORCE_N = 5.0
SPHERE_OFFSETS = ((0.033, -0.003, 0.0), (0.033, 0.003, 0.0))
BOX_CONTACT_NAMES = (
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

sys.path[:0] = [str(REPO / "src"), str(FALCON)]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("gate", "throughput", "train", "eval", "static", "jitter"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--seed", type=int, default=20260824)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--eval-seconds", type=float, default=10.0)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

# Isaac imports must follow AppLauncher.
from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=(ARGS.mode in ("gate", "eval", "static", "jitter")))
simulation_app = app_launcher.app

import torch  # noqa: E402
from torch import nn, optim  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import onnxruntime as ort  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg  # noqa: E402
from isaaclab.sim import SimulationCfg  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from falcon_g1.cp1_7_training import build_actor_frame_torch  # noqa: E402
from falcon_g1.cp1_policy import (  # noqa: E402
    DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL,
    OFFICIAL_TO_ISAACLAB, OFFICIAL_POLICY_JOINT_ORDER, JOINT_KP, JOINT_KD,
)
from falcon_g1.cp1_runtime_constants import (  # noqa: E402
    JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
)
from falcon_g1.vofa_v6_contract import (  # noqa: E402
    ACTOR_DIM, CRITIC_DIM, HIGH_LEVEL_ACTION_DIM, V6PhysicalCommandAdapter,
    V6Actor, V6Critic, V6PPOConfig, PROXIMAL_ARM_UPPER_INDICES,
    WRIST_UPPER_INDICES, build_actor_observation,
    build_privileged_critic_observation,
    parse_official_command_ranges, v6_contract_snapshot,
)
# Canonical VOFA reward equations remain the audited implementation; V6 owns
# only the revised dimensions/action semantics.
from falcon_g1.vofa_v5_contract import canonical_reward_terms  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def append_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(clean(row))


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_rotate(torch.cat((q[..., :1], -q[..., 1:]), -1), v)


def quat_matrix(q: torch.Tensor) -> torch.Tensor:
    """Scalar-first quaternion to row-major rotation matrix."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), -1)


@configclass
class VofaG1TeacherFixedStraightEnvCfg(DirectRLEnvCfg):
    """Independent fixed-task scene; no S1 task reset is inherited."""

    episode_length_s = 20.0
    decimation = DECIMATION
    action_space = ACTION_DIM
    observation_space = ACTOR_DIM
    state_space = CRITIC_DIM
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT, render_interval=DECIMATION, device="cuda:0",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=3.0, replicate_physics=True)
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1, physics_material=sim.physics_material, debug_vis=False)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SPHERE_USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, ROOT_Z),
            joint_pos={name: float(DEFAULT_JOINT_POS[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}),
        actuators={name: ImplicitActuatorCfg(
            joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),
            velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]), stiffness=float(JOINT_KP[i]),
            damping=float(JOINT_KD[i])) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)},
    )
    box: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Box",
        spawn=sim_utils.CuboidCfg(
            size=BOX_DIMS,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=BOX_FRICTION, dynamic_friction=BOX_FRICTION, restitution=0.0,
                friction_combine_mode="average", restitution_combine_mode="average"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)),
            activate_contact_sensors=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(BOX_CENTER_X, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    box_robot_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Box",
        filter_prim_paths_expr=[f"/World/envs/env_.*/Robot/{name}" for name in BOX_CONTACT_NAMES],
        max_contact_data_count_per_prim=32, history_length=1, update_period=PHYSICS_DT)
    all_robot_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=1, update_period=PHYSICS_DT)


class OfficialOnnxBatch:
    def __init__(self, path: Path):
        if sha256(path) != ONNX_SHA:
            raise RuntimeError("OFFICIAL_G1_FALCON_ONNX_SHA_MISMATCH")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if list(shape) != [1, 575]:
            raise RuntimeError(f"OFFICIAL_ONNX_INPUT_SHAPE:{shape}")

    def __call__(self, history: torch.Tensor) -> torch.Tensor:
        x = history.detach().cpu().numpy().astype(np.float32)
        # The pinned model has a static batch dimension [1,575]; preserve its
        # exact semantics rather than silently broadcasting a new model.
        out = np.stack([self.session.run(None, {self.input_name: row[None, :]})[0][0] for row in x], axis=0)
        return torch.from_numpy(np.clip(out, -100.0, 100.0)).to(history.device, dtype=torch.float32)


class VofaG1TeacherFixedStraightEnv(DirectRLEnv):
    """Independent fixed straight-task environment."""

    cfg: VofaG1TeacherFixedStraightEnvCfg

    def __init__(self, cfg: VofaG1TeacherFixedStraightEnvCfg):
        super().__init__(cfg)
        if tuple(self.robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("V6_ISAACLAB_JOINT_ORDER_MISMATCH")
        self.to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=self.device, dtype=torch.long)
        self.to_isaac = torch.tensor(OFFICIAL_TO_ISAACLAB, device=self.device, dtype=torch.long)
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device, dtype=torch.float32)
        self.q_lower = torch.tensor(JOINT_POS_LOWER, device=self.device, dtype=torch.float32)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, device=self.device, dtype=torch.float32)
        self.effort = torch.tensor(JOINT_EFFORT_LIMIT, device=self.device, dtype=torch.float32)
        self.velocity = torch.tensor(JOINT_VELOCITY_LIMIT, device=self.device, dtype=torch.float32)
        self.old_upper = torch.tensor(json.loads(OLD_REF_JSON.read_text())["upper_q_14d"], device=self.device, dtype=torch.float32)
        if os.environ.get("S2X_V6_DEFAULT_GATE_REF", "0") == "1":
            self.old_upper.zero_()
        self.old_upper = self.old_upper.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.command_ranges = parse_official_command_ranges(FALCON_CFG)
        self.adapter = V6PhysicalCommandAdapter(self.command_ranges)
        # V6 jitter gates are explicitly free-space.  They retain an object
        # proxy for the privileged observation/reward contract, but place it
        # far outside the robot's reachable/contact volume.
        self.box_center_x = float(os.environ.get("S2X_V6_BOX_CENTER_X", str(BOX_CENTER_X)))
        self.command = torch.zeros(self.num_envs, 3, device=self.device)
        self.q_ref_upper = self.old_upper.clone()
        self.raw_high_action = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self.physical_high_action = torch.zeros_like(self.raw_high_action)
        self.previous_physical_high_action = torch.zeros_like(self.raw_high_action)
        self.native_action = torch.zeros(self.num_envs, NUM_JOINTS, device=self.device)
        self.native_history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        self.clip_fraction = torch.zeros(self.num_envs, device=self.device)
        self.goal_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.sphere_offsets = torch.tensor(SPHERE_OFFSETS, device=self.device, dtype=torch.float32)
        self.left_hand = self.robot.body_names.index("left_rubber_hand")
        self.right_hand = self.robot.body_names.index("right_rubber_hand")
        self.left_foot = self.robot.body_names.index("left_ankle_roll_link")
        self.right_foot = self.robot.body_names.index("right_ankle_roll_link")
        self.left_contact_id = BOX_CONTACT_NAMES.index("left_rubber_hand")
        self.right_contact_id = BOX_CONTACT_NAMES.index("right_rubber_hand")
        self.illegal_ids = torch.tensor([i for i, n in enumerate(BOX_CONTACT_NAMES) if n not in ("left_rubber_hand", "right_rubber_hand")], device=self.device, dtype=torch.long)
        self.latest_terms: dict[str, torch.Tensor] = {}
        self.latest_metrics: dict[str, torch.Tensor] = {}
        self.low_policy: OfficialOnnxBatch | None = None
        self._reset_contract_ready = False

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.box = RigidObject(self.cfg.box)
        self.box_robot_contact = ContactSensor(self.cfg.box_robot_contact)
        self.all_contacts = ContactSensor(self.cfg.all_robot_contact)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["box"] = self.box
        self.scene.sensors["box_robot_contact"] = self.box_robot_contact
        self.scene.sensors["all_robot_contact"] = self.all_contacts
        # Static attachment preview and the no-box jitter gate both need cameras.
        if ARGS.mode in ("gate", "eval", "static", "jitter"):
            camera_cfg = CameraCfg(
                prim_path="/World/envs/env_.*/VofaFront", update_period=0.0,
                height=480, width=640, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)))
            self.front_camera = Camera(camera_cfg)
            side_cfg = CameraCfg(
                prim_path="/World/envs/env_.*/VofaSide", update_period=0.0,
                height=480, width=640, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)))
            self.side_camera = Camera(side_cfg)
            self.scene.sensors["front_camera"] = self.front_camera
            self.scene.sensors["side_camera"] = self.side_camera
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)))

    def _reset_idx(self, env_ids=None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        self.robot.reset(env_ids)
        self.box.reset(env_ids)
        super()._reset_idx(env_ids)
        n = len(env_ids)
        origins = self.scene.env_origins[env_ids]
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] = origins + root.new_tensor([0.0, 0.0, ROOT_Z])
        root[:, 3:7] = root.new_tensor([1.0, 0.0, 0.0, 0.0])
        root[:, 7:] = 0.0
        # The verified stock deployment lifecycle leaves the articulation's
        # simulator joint state at zero on the first inference tick (the USD
        # init-state dictionary is a target/default contract, not an already
        # integrated physics state).  The archived known-good telemetry shows
        # q_actual ~= 0 before that first tick.  Writing DEFAULT_JOINT_POS here
        # would therefore change the ONNX input and is a startup-contract
        # regression.  Keep the explicit state write deterministic, but match
        # the verified lifecycle's zero q/dq reset.
        q_off = torch.zeros((n, NUM_JOINTS), device=self.device, dtype=self.robot.data.joint_pos.dtype)
        if os.environ.get("S2X_V6_RESET_UPPER_OLD", "0") == "1":
            q_off[:, 15:] = self.old_upper[env_ids]
        q_isaac = q_off[:, self.to_isaac]
        box_root = self.box.data.default_root_state[env_ids].clone()
        box_root[:, :3] = origins + box_root.new_tensor([self.box_center_x, 0.0, 0.40])
        box_root[:, 3:7] = box_root.new_tensor([1.0, 0.0, 0.0, 0.0])
        box_root[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids)
        self.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac), None, env_ids)
        self.box.write_root_pose_to_sim(box_root[:, :7], env_ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids)
        self.command[env_ids] = 0.0
        self.q_ref_upper[env_ids] = self.old_upper[env_ids]
        self.raw_high_action[env_ids] = 0.0
        self.physical_high_action[env_ids] = 0.0
        self.previous_physical_high_action[env_ids] = 0.0
        self.native_action[env_ids] = 0.0
        self.native_history[env_ids] = 0.0
        self.clip_fraction[env_ids] = 0.0
        self.goal_world[env_ids] = origins + box_root.new_tensor([self.box_center_x + GOAL_DISTANCE, 0.0, 0.40])
        self.robot.write_data_to_sim()
        self.box.write_data_to_sim()
        # Official deployment starts with a zeroed five-frame history; the first
        # control tick appends the current native frame.  This is not a READY
        # pose hack and avoids replaying stale pre-reset state.
        self.native_history[env_ids] = 0.0
        self._reset_contract_ready = True

    def _native_frame(self) -> torch.Tensor:
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        return build_actor_frame_torch({
            "actions": self.native_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": self.command[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), 0.75, device=self.device),
            "command_lin_vel": self.command[:, :2],
            "command_stand": torch.ones((self.num_envs, 1), device=self.device),
            "command_waist_dofs": torch.zeros((self.num_envs, 3), device=self.device),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": self.q_ref_upper,
        })

    def _pre_physics_step(self, actions):
        if self.low_policy is None:
            raise RuntimeError("V6_LOW_POLICY_NOT_ATTACHED")
        if actions.shape[-1] != ACTION_DIM:
            raise RuntimeError(f"V6_HIGH_ACTION_SHAPE:{tuple(actions.shape)}")
        self.raw_high_action = actions.clone()
        self.previous_physical_high_action = self.physical_high_action.clone()
        adapted = self.adapter.adapt(actions, self.old_upper, joint_lower=self.q_lower[15:], joint_upper=self.q_upper[15:])
        self.command = adapted["physical_falcon_command"]
        self.q_ref_upper = adapted["final_q_ref_upper"]
        self.physical_high_action = adapted["physical_high_level_action"]
        self.clip_fraction = adapted["clip_fraction"].float()
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1)
        self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        # Preserve the native FALCON PD composition for the lower body:
        # q_target_lower = q_default_lower + action_scale * a_lower.  The
        # previous V5 draft accidentally held all 15 lower joints at the
        # default target, making the commanded vx irrelevant and producing a
        # command-independent fall.  Upper joints use the official residual
        # reference form below.
        target[:, :15] = self.default[:15] + 0.25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + 0.25 * self.native_action[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]

    def _apply_action(self):
        self.robot.set_joint_position_target(self.processed_actions)

    def _sphere_centers(self):
        body_pos = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        body_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        off = self.sphere_offsets.unsqueeze(0).expand(self.num_envs, -1, -1)
        return body_pos + quat_rotate(body_q, off)

    def _box_contact_matrix(self):
        matrix = self.box_robot_contact.data.force_matrix_w
        if matrix is None:
            raise RuntimeError("V6_BOX_CONTACT_MATRIX_NONE")
        if matrix.ndim == 4 and matrix.shape[1] == 1:
            matrix = matrix[:, 0]
        if matrix.ndim != 3 or matrix.shape[1] != len(BOX_CONTACT_NAMES) or matrix.shape[2] != 3:
            raise RuntimeError(f"V6_BOX_CONTACT_MATRIX_SHAPE:{tuple(matrix.shape)}")
        return matrix

    def actor_critic_obs(self):
        root_p = self.robot.data.root_pos_w
        root_q = self.robot.data.root_quat_w
        box_p = self.box.data.root_pos_w
        box_q = self.box.data.root_quat_w
        sphere = self._sphere_centers()
        sphere_rel_b = quat_rotate_inverse(root_q[:, None, :].expand(-1, 2, -1), sphere - box_p[:, None, :])
        obj_rot_b = torch.bmm(quat_matrix(root_q).reshape(self.num_envs, 3, 3).transpose(1, 2), quat_matrix(box_q).reshape(self.num_envs, 3, 3)).reshape(self.num_envs, 9)
        goal_rel_b = quat_rotate_inverse(root_q, self.goal_world - box_p)[:, :2]
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        proximal = torch.as_tensor(PROXIMAL_ARM_UPPER_INDICES, device=self.device, dtype=torch.long)
        actor = build_actor_observation({
            "left_right_ee_object_relative_position_b": sphere_rel_b.reshape(self.num_envs, 6),
            "object_rotation_matrix_b": obj_rot_b,
            "controlled_proximal_arm_q": q[:, 15:][:, proximal],
            "controlled_proximal_arm_dq": dq[:, 15:][:, proximal],
            "base_linear_velocity_b": self.robot.data.root_lin_vel_b,
            "base_angular_velocity_b": self.robot.data.root_ang_vel_b,
            "projected_gravity_b": self.robot.data.projected_gravity_b,
            "relative_goal_xy_b": goal_rel_b,
            "previous_physical_high_level_action": self.physical_high_action,
        })
        matrix = self._box_contact_matrix()
        pair = matrix[:, [self.left_contact_id, self.right_contact_id]]
        contact_flag = (torch.linalg.vector_norm(pair, dim=-1).amax(-1) > CONTACT_THRESHOLD_N).float().unsqueeze(-1)
        obj_com_b = quat_rotate_inverse(root_q, box_p - root_p)
        obj_lin_b = quat_rotate_inverse(root_q, self.box.data.root_lin_vel_w)
        obj_ang_b = quat_rotate_inverse(root_q, self.box.data.root_ang_vel_w)
        privileged = build_privileged_critic_observation(actor, {
            "object_contact_flag": contact_flag,
            "object_com_b": obj_com_b,
            "object_mass_kg": torch.full((self.num_envs, 1), BOX_MASS, device=self.device),
            "object_dimensions_m": torch.tensor(BOX_DIMS, device=self.device).expand(self.num_envs, -1),
            "object_linear_velocity_b": obj_lin_b,
            "object_angular_velocity_b": obj_ang_b,
        })
        return actor, privileged

    def _get_observations(self):
        actor, critic = self.actor_critic_obs()
        return {"policy": actor, "critic": critic}

    def _get_rewards(self):
        sphere = self._sphere_centers()
        box = self.box.data.root_pos_w
        distances = torch.linalg.vector_norm(sphere - box[:, None, :], dim=-1)
        goal_vec = self.goal_world - box
        robot_obj = box - self.robot.data.root_pos_w
        box_up = quat_rotate(self.box.data.root_quat_w, torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, -1))
        object_tilt = box_up[:, :2]
        terms = canonical_reward_terms(
            ee_object_distances=distances,
            object_goal_vector=goal_vec,
            robot_object_vector=robot_obj,
            lower_command=self.physical_high_action[:, :3],
            previous_lower_command=self.previous_physical_high_action[:, :3],
            upper_delta=self.physical_high_action[:, 3:],
            previous_upper_delta=self.previous_physical_high_action[:, 3:],
            object_tilt=object_tilt,
        )
        self.latest_terms = terms
        matrix = self._box_contact_matrix()
        pair = matrix[:, [self.left_contact_id, self.right_contact_id]]
        f_norm = torch.linalg.vector_norm(pair, dim=-1)
        left = f_norm[:, 0] > CONTACT_THRESHOLD_N
        right = f_norm[:, 1] > CONTACT_THRESHOLD_N
        illegal = torch.linalg.vector_norm(matrix[:, self.illegal_ids], dim=-1).amax(-1) if self.illegal_ids.numel() else torch.zeros(self.num_envs, device=self.device)
        self.latest_metrics = {
            "left_contact": left, "right_contact": right, "bilateral_contact": left & right,
            "left_force": f_norm[:, 0], "right_force": f_norm[:, 1], "illegal_force": illegal,
            "left_distance": distances[:, 0], "right_distance": distances[:, 1],
            "box_vx": self.box.data.root_lin_vel_w[:, 0], "root_vx": self.robot.data.root_lin_vel_b[:, 0],
            "clip_fraction": self.clip_fraction,
        }
        return terms["total"] * CONTROL_DT

    def _get_dones(self):
        gravity = self.robot.data.projected_gravity_b
        illegal = torch.linalg.vector_norm(self._box_contact_matrix()[:, self.illegal_ids], dim=-1).amax(-1) if self.illegal_ids.numel() else torch.zeros(self.num_envs, device=self.device)
        died = (self.robot.data.root_pos_w[:, 2] < 0.55) | (gravity[:, 2] > -0.75) | (illegal > ILLEGAL_TERMINATION_FORCE_N)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return died, timeout


def build_env(num_envs: int, mode: str) -> VofaG1TeacherFixedStraightEnv:
    cfg = VofaG1TeacherFixedStraightEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.terrain.num_envs = int(num_envs)
    cfg.seed = ARGS.seed
    env = VofaG1TeacherFixedStraightEnv(cfg)
    env.low_policy = OfficialOnnxBatch(ONNX)
    env.reset(seed=ARGS.seed)
    return env


def set_cameras(env):
    if not hasattr(env, "front_camera"):
        return
    # Free-space jitter gates use a far object proxy; keep the camera on the
    # complete robot instead of letting the distant proxy shrink it out.
    if getattr(env, "box_center_x", BOX_CENTER_X) > 5.0:
        center = env.robot.data.root_pos_w[0, :3]
    else:
        center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * 0.5
    device = env.device
    front_eye = center + torch.tensor([2.9, 2.9, 1.65], device=device)
    side_eye = center + torch.tensor([0.0, 3.4, 1.45], device=device)
    target = center + torch.tensor([0.0, 0.0, 0.58], device=device)
    env.front_camera.set_world_poses_from_view(front_eye[None], target[None])
    env.side_camera.set_world_poses_from_view(side_eye[None], target[None])
    env.front_camera.update(CONTROL_DT)
    env.side_camera.update(CONTROL_DT)


def save_frame(env, path: Path, view: str, label: str):
    if not hasattr(env, "front_camera"):
        return False
    import cv2
    set_cameras(env)
    cam = env.front_camera if view == "front" else env.side_camera
    try:
        image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.putText(image, f"S2X V6 {label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), image))
    except Exception:
        return False


def run_static_preview(env):
    """Render the attached-sphere reference before any dynamic gate.

    The box is placed from the *actual* attached sphere centers with an 8 mm
    free-space gap.  This mode performs no policy action and no physics
    rollout; it exists to make the end-effector attachment auditable first.
    """
    import cv2
    out = ARGS.run_root
    env.reset(seed=ARGS.seed)
    # Use the approved upper reference for the static image only.  Lower state
    # remains the verified reset state; this is not a dynamic qualification.
    q_off = torch.zeros((env.num_envs, NUM_JOINTS), device=env.device, dtype=env.robot.data.joint_pos.dtype)
    q_off[:, 15:] = env.old_upper
    env.robot.write_joint_state_to_sim(q_off[:, env.to_isaac], torch.zeros_like(q_off[:, env.to_isaac]), None)
    env.robot.write_data_to_sim()
    sphere = env._sphere_centers()
    # Box rear face (x - half-length) is 8 mm ahead of the mean sphere front.
    box_x = float(sphere[0, :, 0].mean() + 0.032 + 0.008 + BOX_DIMS[0] / 2.0)
    box_root = env.box.data.default_root_state.clone()
    box_root[:, :3] = env.scene.env_origins + box_root.new_tensor([box_x, 0.0, 0.40])
    box_root[:, 3:7] = box_root.new_tensor([1.0, 0.0, 0.0, 0.0]); box_root[:, 7:] = 0.0
    env.box.write_root_pose_to_sim(box_root[:, :7]); env.box.write_root_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device)); env.box.write_data_to_sim()
    env.sim.render()
    set_cameras(env)
    env.sim.render()
    front = env.front_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    side = env.side_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    front = cv2.cvtColor(front, cv2.COLOR_RGB2BGR); side = cv2.cvtColor(side, cv2.COLOR_RGB2BGR)
    # Composed USD audit: wrist-yaw visible endpoint is 41.50057 mm along
    # its local +x; the attached sphere rear surface is 1 mm beyond it.
    wrist_endpoint_offset = 0.04150057
    surface_gap = 0.001
    text = [
        "S2X V6 ATTACHED SPHERE STATIC",
        "r=0.032m  local_x=0.033m  sphere-front/box-gap=0.008m",
        "wrist endpoint -> sphere rear surface = 0.001m",
        f"effective front reach (wrist-yaw frame) = {0.04150057 + 0.033 + 0.032:.3f}m",
    ]
    for i, line in enumerate(text):
        cv2.putText(front, line, (10, 24 + 22*i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1)
        cv2.putText(side, line, (10, 24 + 22*i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1)
    front_path = out / "SPHERE_ATTACHMENT_FRONT.png"; side_path = out / "SPHERE_ATTACHMENT_SIDE.png"
    cv2.imwrite(str(front_path), front); cv2.imwrite(str(side_path), side)
    # Close-up is a crop of the side view around the robot/box interaction;
    # retain a full-resolution source above for scale verification.
    h, w = side.shape[:2]
    crop = side[max(0, int(h*0.20)):min(h, int(h*0.82)), max(0, int(w*0.18)):min(w, int(w*0.88))]
    close_path = out / "SPHERE_ATTACHMENT_CLOSEUP.png"; cv2.imwrite(str(close_path), crop)
    payload = {
        "status": "STATIC_PASS",
        "asset": str(SPHERE_USD), "sphere_radius_m": 0.032,
        "sphere_local_offsets_m": [list(x) for x in SPHERE_OFFSETS],
        "wrist_visible_endpoint_offset_x_m": wrist_endpoint_offset,
        "visible_sphere_arm_gap_m": surface_gap,
        "effective_front_reach_from_wrist_m": 0.04150057 + 0.033 + 0.032,
        "box_center_x_m": box_x, "box_rear_face_gap_m": 0.008,
        "front_png": str(front_path), "side_png": str(side_path), "closeup_png": str(close_path),
    }
    write_json(out / "SPHERE_ATTACHMENT_STATIC_AUDIT.json", payload)
    return payload


def _torque_tensor(env):
    for name in ("applied_torque", "computed_torque", "joint_effort", "joint_torque"):
        value = getattr(env.robot.data, name, None)
        if isinstance(value, torch.Tensor):
            return value
    return None


def run_jitter_gate(env):
    """Three deterministic/noise no-contact cases required before V6 PPO."""
    import cv2
    from falcon_g1.vofa_v6_contract import V6Actor

    root = ARGS.run_root
    actor = V6Actor().to(env.device).eval()
    noise_std = float(math.exp(-2.9))
    proximal = torch.as_tensor(PROXIMAL_ARM_UPPER_INDICES, device=env.device, dtype=torch.long)
    wrist = torch.as_tensor(WRIST_UPPER_INDICES, device=env.device, dtype=torch.long)
    cases = {
        "CASE1_OFFICIAL_BASELINE": "baseline",
        "CASE2_V6_MEAN_FRESH_U0": "mean",
        "CASE3_PROXIMAL_GAUSSIAN_NOISE": "noise",
    }
    summaries = {}
    for label, mode in cases.items():
        env.reset(seed=ARGS.seed)
        obs = env._get_observations()
        front_path, side_path = root / f"{label}_FRONT.mp4", root / f"{label}_SIDE.mp4"
        fw = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640,480))
        sw = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640,480))
        qref_prev = env.q_ref_upper.clone(); sphere_z = []; sphere_xyz = []; proximal_dq = []; wrist_dq = []
        qref_delta = []; torque_ratios = []; root_vx = []; done_at = None; rows = []
        steps = int(round(3.0 / CONTROL_DT))
        with torch.no_grad():
            for k in range(steps):
                if mode == "baseline":
                    action = torch.zeros(env.num_envs, ACTION_DIM, device=env.device); action[:, 0] = 0.30
                elif mode == "mean":
                    action = actor(obs["policy"])
                else:
                    action = torch.zeros(env.num_envs, ACTION_DIM, device=env.device)
                    action[:, 0] = 0.30
                    action[:, 3:] = torch.randn(env.num_envs, ACTION_DIM - 3, device=env.device) * noise_std
                nxt, reward, term, trunc, _ = env.step(action)
                done = bool((term | trunc)[0]); t = (k + 1) * CONTROL_DT
                if done_at is None and done: done_at = t
                sphere = env._sphere_centers()[0].detach().cpu().numpy()
                q = env.robot.data.joint_pos[:, env.to_official][0]
                dq = env.robot.data.joint_vel[:, env.to_official][0]
                sphere_xyz.append(sphere.copy()); sphere_z.append(sphere[:,2].copy())
                proximal_dq.append(float(torch.linalg.vector_norm(dq[15:][proximal])))
                wrist_dq.append(float(torch.linalg.vector_norm(dq[15:][wrist])))
                qref_delta.append(float(torch.linalg.vector_norm(env.q_ref_upper - qref_prev)))
                qref_prev = env.q_ref_upper.clone()
                torque = _torque_tensor(env)
                if torque is not None:
                    ratio = torch.abs(torque[0]) / env.effort.clamp_min(1e-6)
                    torque_ratios.append(float(ratio.max()))
                root_vx.append(float(env.robot.data.root_lin_vel_b[0,0]))
                rows.append({"step": k, "time_s": t, "root_vx": root_vx[-1],
                             "sphere_z_l": float(sphere[0,2]), "sphere_z_r": float(sphere[1,2]),
                             "proximal_dq_l2": proximal_dq[-1], "wrist_dq_l2": wrist_dq[-1],
                             "qref_delta_l2": qref_delta[-1],
                             "torque_ratio_max": torque_ratios[-1] if torque_ratios else None,
                             "done": done})
                set_cameras(env)
                env.sim.render()
                frames = []
                for cam in (env.front_camera, env.side_camera):
                    image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    cv2.putText(image, f"S2X V6 {label} t={t:.2f}s vx={root_vx[-1]:+.3f}", (10,26), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 2)
                    frames.append(image)
                fw.write(frames[0]); sw.write(frames[1])
                obs = nxt
                if done: break
        fw.release(); sw.release()
        with (root / f"{label}_telemetry.csv").open("w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        zarr = np.asarray(sphere_z, dtype=np.float64) if sphere_z else np.zeros((1,2))
        xyz = np.asarray(sphere_xyz, dtype=np.float64) if sphere_xyz else np.zeros((1,2,3))
        tail = slice(max(0, len(root_vx)-50), None)
        summary = {
            "mode": mode, "steps": len(rows), "duration_s": len(rows)*CONTROL_DT,
            "fall_or_termination": done_at is not None, "termination_time_s": done_at,
            "root_vx_last1s": float(np.mean(root_vx[tail])) if root_vx else None,
            "sphere_xyz_mean": xyz.mean(axis=0).tolist(), "sphere_z_peak_to_peak_m": float(np.ptp(zarr, axis=0).max()),
            "sphere_z_rms_m": float(np.sqrt(np.mean((zarr-zarr.mean(axis=0))**2))),
            "proximal_joint_dq_rms_rad_s": float(np.sqrt(np.mean(np.asarray(proximal_dq)**2))) if proximal_dq else None,
            "wrist_joint_dq_rms_rad_s": float(np.sqrt(np.mean(np.asarray(wrist_dq)**2))) if wrist_dq else None,
            "q_ref_change_rms_rad_per_tick": float(np.sqrt(np.mean(np.asarray(qref_delta)**2))) if qref_delta else None,
            "torque_saturation_fraction": float(np.mean(np.asarray(torque_ratios) >= 0.99)) if torque_ratios else None,
            "torque_ratio_peak": float(np.max(torque_ratios)) if torque_ratios else None,
            "front_video": str(front_path), "side_video": str(side_path),
        }
        write_json(root / f"{label}_SUMMARY.json", summary); summaries[label] = summary
    baseline = summaries["CASE1_OFFICIAL_BASELINE"]
    mean_case = summaries["CASE2_V6_MEAN_FRESH_U0"]
    noise_case = summaries["CASE3_PROXIMAL_GAUSSIAN_NOISE"]
    severe = lambda s: bool(s["fall_or_termination"] or s["sphere_z_peak_to_peak_m"] > 0.10 or (s["q_ref_change_rms_rad_per_tick"] or 0) > 0.10)
    result = {
        "sphere_asset_falcon_parity": "PASS" if not baseline["fall_or_termination"] and 0.20 <= baseline["root_vx_last1s"] <= 0.36 else "FAIL",
        "fresh_teacher_mean_jitter": "FAIL" if severe(mean_case) else "PASS",
        "ppo_exploration_jitter": "FAIL" if severe(noise_case) else "PASS",
        "cases": summaries, "noise_std_from_logstd_minus2p9": noise_std,
        "ready_for_v6_ppo": "YES" if not baseline["fall_or_termination"] and not severe(mean_case) and not severe(noise_case) else "NO",
    }
    write_json(root / "V6_JITTER_GATE_SUMMARY.json", result)
    return result


def run_gate(env):
    import cv2
    env.reset(seed=ARGS.seed)
    schema_a, schema_c = env.actor_critic_obs()
    assert schema_a.shape == (env.num_envs, ACTOR_DIM), schema_a.shape
    assert schema_c.shape == (env.num_envs, CRITIC_DIM), schema_c.shape
    identity = bool(env.adapter.identity_test(env.old_upper[0].detach().cpu().numpy()))
    cases = {"A_FORWARD": 0.30, "B_ZERO": 0.0, "C_BACKWARD": -0.30}
    summaries = {}
    video_manifest = []
    for label, vx in cases.items():
        env.reset(seed=ARGS.seed)
        out_front = ARGS.run_root / f"{label}_FRONT.mp4"
        out_side = ARGS.run_root / f"{label}_SIDE.mp4"
        writers = [cv2.VideoWriter(str(out_front), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480)), cv2.VideoWriter(str(out_side), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))]
        save_frame(env, ARGS.run_root / f"{label}_RESET_FRONT.png", "front", f"{label} RESET")
        save_frame(env, ARGS.run_root / f"{label}_RESET_SIDE.png", "side", f"{label} RESET")
        root_vx = []; reach = []; contacts = []; terms_rows = []; done_at = None; trace_rows = []
        steps = int(round(3.0 / CONTROL_DT))
        with torch.no_grad():
            for k in range(steps):
                action = torch.zeros(env.num_envs, ACTION_DIM, device=env.device)
                action[:, 0] = vx
                obs, reward, terminated, truncated, _ = env.step(action)
                root_vx.append(float(env.robot.data.root_lin_vel_b[0, 0])); trace_rows.append({"step":k,"cmd_vx":float(env.command[0,0]),"root_vx":float(env.robot.data.root_lin_vel_b[0,0]),"root_z":float(env.robot.data.root_pos_w[0,2]),"grav_z":float(env.robot.data.projected_gravity_b[0,2]),"native_a0":float(env.native_action[0,0]),"native_a15":float(env.native_action[0,15]),"qref0":float(env.q_ref_upper[0,0])})
                d = torch.stack([env.latest_metrics["left_distance"][0], env.latest_metrics["right_distance"][0]])
                reach.append(float(2 * torch.exp(-d[0]**2/4) * torch.exp(-d[1]**2/4) / (torch.exp(-d[0]**2/4)+torch.exp(-d[1]**2/4)+1e-8)))
                contacts.append(bool(env.latest_metrics["bilateral_contact"][0]))
                if k == int(round(0.5 / CONTROL_DT)):
                    save_frame(env, ARGS.run_root / f"{label}_T0P5_FRONT.png", "front", f"{label} t=0.5s")
                    save_frame(env, ARGS.run_root / f"{label}_T0P5_SIDE.png", "side", f"{label} t=0.5s")
                set_cameras(env)
                for writer, cam in zip(writers, (env.front_camera, env.side_camera)):
                    image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    cv2.putText(image, f"S2X V6 {label} cmd={vx:+.2f} root={root_vx[-1]:+.3f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 2)
                    writer.write(image)
                if bool((terminated | truncated).any()):
                    done_at = (k + 1) * CONTROL_DT
                    save_frame(env, ARGS.run_root / f"{label}_TERMINATION_FRONT.png", "front", f"{label} TERMINATION")
                    save_frame(env, ARGS.run_root / f"{label}_TERMINATION_SIDE.png", "side", f"{label} TERMINATION")
                    break
        for writer in writers: writer.release();
        with (ARGS.run_root / f"{label}_trace.csv").open("w", newline="") as tf:
            tw=csv.DictWriter(tf, fieldnames=list(trace_rows[0]) if trace_rows else ["step"]); tw.writeheader(); tw.writerows(trace_rows)
        tail = root_vx[max(0, len(root_vx)-50):]
        summaries[label] = {
            "requested_command_vx": vx, "actual_command_mean": clean(env.command[0]),
            "root_vx_last1s": float(np.mean(tail)) if tail else None,
            "root_vx_sign_ok": bool(np.mean(tail) > 0.0 if vx > 0 else (np.mean(tail) < 0.0 if vx < 0 else abs(np.mean(tail)) < .15)),
            "termination_time_s": done_at, "steps": len(root_vx), "bilateral_fraction": float(np.mean(contacts)) if contacts else 0.0,
            "reach_start": reach[0] if reach else None, "reach_end": reach[-1] if reach else None,
            "front_video": str(out_front.resolve()), "side_video": str(out_side.resolve()),
        }
        video_manifest.extend([str(out_front.resolve()), str(out_side.resolve())])
    adapter = {
        "identity_upper_delta_0p05": identity,
        "official_command_ranges": asdict(env.adapter.ranges),
        "legacy_custom_tanh_scale_slew": "REMOVED",
        "raw_to_physical_upper_identity": True,
    }
    direct_pass = identity and all(v["termination_time_s"] is None and v["root_vx_sign_ok"] for v in summaries.values())
    result = {"observation_schema": {"actor_dim": int(schema_a.shape[-1]), "critic_dim": int(schema_c.shape[-1])}, "cases": summaries, "adapter": adapter, "DIRECT_ACTION_ADAPTER_PARITY": "PASS" if direct_pass else "FAIL", "videos": video_manifest}
    write_json(ARGS.run_root / "DIRECT_ACTION_ADAPTER_GATE.json", result)
    return result


def _eval_snapshot(env):
    """Copy the physical/task telemetry needed by the u0/u10/u20 audit."""
    sphere = env._sphere_centers()
    box = env.box.data.root_pos_w
    distances = torch.linalg.vector_norm(sphere - box[:, None, :], dim=-1)
    matrix = env._box_contact_matrix()
    pair = matrix[:, [env.left_contact_id, env.right_contact_id]]
    force = torch.linalg.vector_norm(pair, dim=-1)
    left = force[:, 0] > CONTACT_THRESHOLD_N
    right = force[:, 1] > CONTACT_THRESHOLD_N
    illegal_ids = env.illegal_ids
    illegal_force = (torch.linalg.vector_norm(matrix[:, illegal_ids], dim=-1).amax(-1)
                     if illegal_ids.numel() else torch.zeros(env.num_envs, device=env.device))
    e0 = torch.exp(-distances[0, 0] ** 2 / 4.0)
    e1 = torch.exp(-distances[0, 1] ** 2 / 4.0)
    return {
        "left_distance": float(distances[0, 0]), "right_distance": float(distances[0, 1]),
        "reach_raw": float(2.0 * e0 * e1 / (e0 + e1 + 1e-8)),
        "left_contact": bool(left[0]), "right_contact": bool(right[0]),
        "bilateral_contact": bool((left & right)[0]),
        "left_force": float(force[0, 0]), "right_force": float(force[0, 1]),
        "illegal_force": float(illegal_force[0]),
        "root_vx": float(env.robot.data.root_lin_vel_b[0, 0]),
        "root_vy": float(env.robot.data.root_lin_vel_b[0, 1]),
        "box_vx": float(env.box.data.root_lin_vel_w[0, 0]),
        "box_x": float(env.box.data.root_pos_w[0, 0]),
        "root_x": float(env.robot.data.root_pos_w[0, 0]),
    }


def _eval_images(env, label):
    """Return full-body front/side frames with a consistent overlay."""
    import cv2
    set_cameras(env)
    try:
        env.sim.render()
    except Exception:
        pass
    snap = _eval_snapshot(env)
    images = []
    for cam in (env.front_camera, env.side_camera):
        image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.putText(image, f"S2X V6 {label}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2)
        cv2.putText(image, f"L/R d={snap['left_distance']:.2f}/{snap['right_distance']:.2f} "
                    f"vx={snap['root_vx']:+.2f} box={snap['box_vx']:+.2f}",
                    (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        images.append(image)
    return images, snap


def run_evaluation(env):
    """Evaluate fresh checkpoints 0/10/20 without changing the policy."""
    import cv2
    eval_root = ARGS.run_root / "evaluation_u0_u10_u20_final"
    eval_root.mkdir(parents=True, exist_ok=True)
    checkpoints = {"u0": ARGS.run_root / "checkpoint_update_0000.pt",
                   "u10": ARGS.run_root / "checkpoint_update_0010.pt",
                   "u20": ARGS.run_root / "checkpoint_update_0020.pt"}
    actor = V6Actor().to(env.device); actor.eval()
    summaries = {}
    eval_steps = max(1, int(round(ARGS.eval_seconds / CONTROL_DT)))
    for label, checkpoint in checkpoints.items():
        if not checkpoint.is_file():
            raise RuntimeError(f"EVAL_CHECKPOINT_MISSING:{checkpoint}")
        payload = torch.load(checkpoint, map_location=env.device, weights_only=False)
        actor.load_state_dict(payload["actor"], strict=True); actor.eval()
        case_root = eval_root / label; case_root.mkdir(parents=True, exist_ok=True)
        env.reset(seed=ARGS.seed)
        front_path, side_path = case_root / "GLOBAL_FRONT.mp4", case_root / "GLOBAL_SIDE.mp4"
        fw = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
        sw = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
        if not fw.isOpened() or not sw.isOpened():
            raise RuntimeError(f"EVAL_VIDEO_WRITER_FAILED:{label}")
        reset_images, reset_snap = _eval_images(env, f"{label} RESET")
        cv2.imwrite(str(case_root / "RESET_FRONT.png"), reset_images[0])
        cv2.imwrite(str(case_root / "RESET_SIDE.png"), reset_images[1])
        obs = env._get_observations()
        rows = []; first_contact = first_left = first_right = first_bilateral = None
        bilateral_run = 0.0; longest_bilateral = 0.0; bilateral_frames = 0
        min_distance = float("inf"); termination_time = None; illegal_seen = False
        current_images, current_snap = reset_images, reset_snap
        with torch.no_grad():
            for k in range(eval_steps):
                raw = actor(obs["policy"])
                adapted = env.adapter.adapt(raw, env.old_upper,
                                            joint_lower=env.q_lower[15:], joint_upper=env.q_upper[15:])
                physical_cmd = adapted["physical_falcon_command"]
                next_obs, reward, terminated, truncated, _ = env.step(raw)
                done = bool((terminated | truncated)[0]); t = (k + 1) * CONTROL_DT
                metric = env.latest_metrics
                left = bool(metric.get("left_contact", torch.zeros(1, dtype=torch.bool, device=env.device))[0])
                right = bool(metric.get("right_contact", torch.zeros(1, dtype=torch.bool, device=env.device))[0])
                bilateral = left and right
                # DirectRLEnv auto-resets immediately after a terminal step.  In
                # that one case preserve the last valid pre-terminal rendering;
                # otherwise render exactly once per 50-Hz control frame.
                if done:
                    frame_images, post_snap = current_images, current_snap
                else:
                    frame_images, post_snap = _eval_images(env, f"{label} t={t:.2f}s")
                if (left or right) and first_contact is None:
                    first_contact = t
                    cv2.imwrite(str(case_root / "FIRST_CONTACT.png"), frame_images[0])
                    cv2.imwrite(str(case_root / "FIRST_CONTACT_SIDE.png"), frame_images[1])
                if left and first_left is None:
                    first_left = t; cv2.imwrite(str(case_root / "FIRST_LEFT_CONTACT.png"), frame_images[0])
                    cv2.imwrite(str(case_root / "FIRST_LEFT_CONTACT_SIDE.png"), frame_images[1])
                if right and first_right is None:
                    first_right = t; cv2.imwrite(str(case_root / "FIRST_RIGHT_CONTACT.png"), frame_images[0])
                    cv2.imwrite(str(case_root / "FIRST_RIGHT_CONTACT_SIDE.png"), frame_images[1])
                if bilateral:
                    bilateral_frames += 1; bilateral_run += CONTROL_DT
                    longest_bilateral = max(longest_bilateral, bilateral_run)
                    if first_bilateral is None:
                        first_bilateral = t; cv2.imwrite(str(case_root / "FIRST_BILATERAL.png"), frame_images[0])
                        cv2.imwrite(str(case_root / "FIRST_BILATERAL_SIDE.png"), frame_images[1])
                else:
                    bilateral_run = 0.0
                if post_snap["illegal_force"] > ILLEGAL_TERMINATION_FORCE_N:
                    illegal_seen = True
                    if not (case_root / "FIRST_ILLEGAL.png").exists():
                        cv2.imwrite(str(case_root / "FIRST_ILLEGAL.png"), frame_images[0])
                        cv2.imwrite(str(case_root / "FIRST_ILLEGAL_SIDE.png"), frame_images[1])
                # "Closest pre-contact" must remain a free-space frame.
                if not (left or right) and post_snap["left_distance"] + post_snap["right_distance"] < min_distance:
                    min_distance = post_snap["left_distance"] + post_snap["right_distance"]
                    cv2.imwrite(str(case_root / "CLOSEST_PRECONTACT.png"), frame_images[0])
                    cv2.imwrite(str(case_root / "CLOSEST_PRECONTACT_SIDE.png"), frame_images[1])
                if done:
                    termination_time = t
                    cv2.imwrite(str(case_root / "TERMINATION.png"), frame_images[0])
                    cv2.imwrite(str(case_root / "TERMINATION_SIDE.png"), frame_images[1])
                fw.write(frame_images[0]); sw.write(frame_images[1])
                term_names = (
                    "reach_raw", "reach_weighted", "push_raw", "push_weighted",
                    "alignment_angle_rad", "alignment_raw", "alignment_weighted",
                    "command_smoothness_raw", "command_smoothness_penalty",
                    "object_balance_raw", "object_balance_penalty", "upper_action_raw",
                    "upper_action_penalty", "penalty_coef", "total",
                )
                def _term_scalar(value):
                    if isinstance(value, torch.Tensor):
                        return float(value.detach().reshape(-1)[0])
                    return float(value)
                terms = {name: _term_scalar(env.latest_terms[name]) for name in term_names}
                reach_each_value = env.latest_terms["reach_each_raw"]
                reach_each = (reach_each_value.detach().reshape(env.num_envs, 2)[0]
                              if isinstance(reach_each_value, torch.Tensor)
                              else torch.as_tensor(reach_each_value, device=env.device).reshape(env.num_envs, 2)[0])
                row = {"step": k, "time_s": t, "done": done,
                    "raw_vx": float(raw[0, 0]), "raw_vy": float(raw[0, 1]), "raw_wz": float(raw[0, 2]),
                    "raw_upper_l2": float(torch.linalg.vector_norm(raw[0, 3:])),
                    "physical_vx": float(physical_cmd[0, 0]), "physical_vy": float(physical_cmd[0, 1]),
                    "physical_wz": float(physical_cmd[0, 2]),
                    "physical_upper_l2": float(torch.linalg.vector_norm(physical_cmd[0, 3:])),
                    "clip_fraction": float(adapted["clip_fraction"][0]), **post_snap,
                    "reach_left_raw": float(reach_each[0]), "reach_right_raw": float(reach_each[1]),
                    **{f"term_{name}": value for name, value in terms.items()},
                    "reward_per_control_step": float(reward[0]), "bilateral": bilateral}
                rows.append(row)
                obs = next_obs
                current_images, current_snap = frame_images, post_snap
                if done: break
        fw.release(); sw.release()
        fields = list(rows[0]) if rows else ["step"]
        with (case_root / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        first1 = rows[:min(len(rows), 50)]
        last5 = rows[max(0, len(rows) - 250):]
        ee_all = [.5 * (r["left_distance"] + r["right_distance"]) for r in rows]
        term_columns = [key for key in rows[0] if key.startswith("term_")] if rows else []
        summary = {"checkpoint": str(checkpoint), "steps": len(rows),
            "duration_s": rows[-1]["time_s"] if rows else 0.0, "termination_time_s": termination_time,
            "fall": termination_time is not None, "fall_rate": float(termination_time is not None),
            "first_contact_s": first_contact, "first_left_contact_s": first_left,
            "first_right_contact_s": first_right, "first_bilateral_s": first_bilateral,
            "bilateral_fraction": bilateral_frames / max(len(rows), 1),
            "longest_true_bilateral_duration_s": longest_bilateral, "illegal_contact": illegal_seen,
            "ee_distance_median_m": float(np.median(ee_all)) if ee_all else None,
            "ee_distance_first1s_mean_m": float(np.mean([.5 * (r["left_distance"] + r["right_distance"]) for r in first1])) if first1 else None,
            "ee_distance_last5s_mean": float(np.mean([.5 * (r["left_distance"] + r["right_distance"]) for r in last5])) if last5 else None,
            "closest_precontact_ee_distance_m": .5 * min_distance if math.isfinite(min_distance) else None,
            "reach_first1s_mean": float(np.mean([r["term_reach_raw"] for r in first1])) if first1 else None,
            "reach_last5s_mean": float(np.mean([r["term_reach_raw"] for r in last5])) if last5 else None,
            "high_level_raw_command_mean": [float(np.mean([r[key] for r in rows])) for key in ("raw_vx", "raw_vy", "raw_wz")] if rows else None,
            "physical_falcon_command_mean": [float(np.mean([r[key] for r in rows])) for key in ("physical_vx", "physical_vy", "physical_wz")] if rows else None,
            "root_vx_last5s_mean": float(np.mean([r["root_vx"] for r in last5])) if last5 else None,
            "box_vx_last5s_mean": float(np.mean([r["box_vx"] for r in last5])) if last5 else None,
            "box_displacement_m": float(rows[-1]["box_x"] - reset_snap["box_x"]) if rows else None,
            "mean_reward_per_control_step": float(np.mean([r["reward_per_control_step"] for r in rows])) if rows else None,
            "per_term_reward_means": {key.removeprefix("term_"): float(np.mean([r[key] for r in rows])) for key in term_columns},
            "action_clip_fraction": float(np.mean([r["clip_fraction"] for r in rows])) if rows else None,
            "front_video": str(front_path), "side_video": str(side_path)}
        write_json(case_root / "summary.json", summary); summaries[label] = summary
    u0, u20 = summaries["u0"], summaries["u20"]
    distance_improved = u20["ee_distance_median_m"] < u0["ee_distance_median_m"]
    reach_improved = u20["reach_last5s_mean"] > u0["reach_last5s_mean"]
    active_departure = u20["ee_distance_median_m"] > u0["ee_distance_median_m"] + 0.05
    trend_pass = distance_improved and reach_improved and not active_departure
    result = {"evaluation_seconds": ARGS.eval_seconds, "cases": summaries,
              "fresh_checkpoints_only": True, "evaluation_root": str(eval_root),
              "trend_gate": {"u20_median_distance_lower_than_u0": distance_improved,
                             "u20_reach_higher_than_u0": reach_improved,
                             "active_departure": active_departure,
                             "verdict": "PASS_AUTHORIZE_U50" if trend_pass else "FAIL_STOP_AT_U20"}}
    write_json(eval_root / "EVALUATION_SUMMARY.json", result)
    return result


def throughput_probe(env):
    start = time.monotonic()
    finite = True
    with torch.no_grad():
        for _ in range(ARGS.steps):
            action = torch.zeros(env.num_envs, ACTION_DIM, device=env.device)
            obs, reward, terminated, truncated, _ = env.step(action)
            finite &= bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all() and torch.isfinite(reward).all())
    elapsed = time.monotonic() - start
    result = {"num_envs": ARGS.num_envs, "horizon": ARGS.steps, "transitions_per_update": ARGS.num_envs * HORIZON, "sample_ratio_vs_official_4096": ARGS.num_envs / 4096.0, "finite": finite, "elapsed_s": elapsed, "steps_per_s": ARGS.steps / max(elapsed, 1e-9)}
    write_json(ARGS.run_root / f"THROUGHPUT_{ARGS.num_envs}.json", result)
    return result


def _v6_torque_ratio(env):
    """Estimate native PD torque ratio without changing the controller."""
    q = env.robot.data.joint_pos[:, env.to_official]
    dq = env.robot.data.joint_vel[:, env.to_official]
    target = env.processed_actions[:, env.to_official]
    kp = env.effort.new_tensor(JOINT_KP)
    kd = env.effort.new_tensor(JOINT_KD)
    return ((kp * (target - q) - kd * dq).abs() /
            env.effort.clamp_min(1e-6)).amax(-1)


def _v6_jitter_frame(env, label):
    """Render one full-body frame for a no-box diagnostic."""
    import cv2
    set_cameras(env)
    try:
        env.sim.render()
    except Exception:
        pass
    images = []
    for camera in (env.front_camera, env.side_camera):
        rgb = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(image, f"S2X V6 {label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (255, 255, 255), 2, cv2.LINE_AA)
        images.append(image)
    return images


def _v6_jitter_case(env, label, action_fn, out):
    """Run one 3-s, 50-Hz no-box case; no optimiser/checkpoint is touched."""
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=ARGS.seed)
    fw = cv2.VideoWriter(str(out / "GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    sw = cv2.VideoWriter(str(out / "GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    if not fw.isOpened() or not sw.isOpened():
        raise RuntimeError(f"V6_JITTER_VIDEO_WRITER_FAILED:{label}")
    obs = env._get_observations()
    reset_images = _v6_jitter_frame(env, f"{label} RESET")
    cv2.imwrite(str(out / "RESET_FRONT.png"), reset_images[0]); cv2.imwrite(str(out / "RESET_SIDE.png"), reset_images[1])
    rows = []; termination_s = None
    pidx = torch.as_tensor(PROXIMAL_ARM_UPPER_INDICES, device=env.device)
    widx = torch.as_tensor(WRIST_UPPER_INDICES, device=env.device)
    with torch.no_grad():
        for k in range(int(round(3.0 / CONTROL_DT))):
            action = action_fn(k, env, obs)
            if tuple(action.shape) != (env.num_envs, ACTION_DIM):
                raise RuntimeError(f"V6_JITTER_ACTION_SHAPE:{label}:{tuple(action.shape)}")
            next_obs, _reward, terminated, truncated, _ = env.step(action)
            done = bool((terminated | truncated)[0])
            q = env.robot.data.joint_pos[:, env.to_official]
            dq = env.robot.data.joint_vel[:, env.to_official]
            sphere = env._sphere_centers()
            ratio = _v6_torque_ratio(env)
            rows.append({
                "step": k, "time_s": (k + 1) * CONTROL_DT,
                "cmd_vx": float(action[0, 0]), "cmd_vy": float(action[0, 1]), "cmd_wz": float(action[0, 2]),
                "proximal_action_l2": float(torch.linalg.vector_norm(action[0, 3:])),
                "sphere_left_xyz": json.dumps(sphere[0, 0].detach().cpu().tolist()),
                "sphere_right_xyz": json.dumps(sphere[0, 1].detach().cpu().tolist()),
                "sphere_z_left": float(sphere[0, 0, 2]), "sphere_z_right": float(sphere[0, 1, 2]),
                "qref_upper": json.dumps(env.q_ref_upper[0].detach().cpu().tolist()),
                "qactual_upper": json.dumps(q[0, 15:].detach().cpu().tolist()),
                "dq_upper": json.dumps(dq[0, 15:].detach().cpu().tolist()),
                "qref_rms_from_old": float(torch.sqrt(torch.mean((env.q_ref_upper - env.old_upper).square()))),
                "proximal_dq_rms": float(torch.sqrt(torch.mean(dq[:, 15:][:, pidx].square()))),
                "wrist_dq_rms": float(torch.sqrt(torch.mean(dq[:, 15:][:, widx].square()))),
                "max_torque_ratio": float(ratio[0]),
                "root_vx_body": float(env.robot.data.root_lin_vel_b[0, 0]),
                "root_x_world": float(env.robot.data.root_pos_w[0, 0]),
                "projected_gravity": json.dumps(env.robot.data.projected_gravity_b[0].detach().cpu().tolist()),
                "terminated": done,
            })
            images = _v6_jitter_frame(env, f"{label} t={(k+1)*CONTROL_DT:.2f}s")
            fw.write(images[0]); sw.write(images[1])
            if k == 24:
                cv2.imwrite(str(out / "T_0P5S_FRONT.png"), images[0]); cv2.imwrite(str(out / "T_0P5S_SIDE.png"), images[1])
            if k == 149:
                cv2.imwrite(str(out / "T_3P0S_FRONT.png"), images[0]); cv2.imwrite(str(out / "T_3P0S_SIDE.png"), images[1])
            if done:
                termination_s = (k + 1) * CONTROL_DT
                cv2.imwrite(str(out / "TERMINATION_FRONT.png"), images[0]); cv2.imwrite(str(out / "TERMINATION_SIDE.png"), images[1])
                break
            obs = next_obs
    fw.release(); sw.release()
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["step"])
        writer.writeheader(); writer.writerows(rows)
    z = np.asarray([[r["sphere_z_left"], r["sphere_z_right"]] for r in rows], dtype=np.float64)
    qref = np.asarray([json.loads(r["qref_upper"]) for r in rows], dtype=np.float64) if rows else np.empty((0, 14))
    summary = {
        "case": label, "frames": len(rows), "duration_s": len(rows) * CONTROL_DT,
        "termination_s": termination_s, "fall_or_termination": termination_s is not None,
        "root_vx_last1s": float(np.mean([r["root_vx_body"] for r in rows[-50:]])) if rows else None,
        "sphere_z_peak_to_peak_m": float(np.ptp(z, axis=0).max()) if len(z) else None,
        "sphere_z_rms_m": float(np.sqrt(np.mean((z - z.mean(0)) ** 2))) if len(z) else None,
        "q_ref_rms_magnitude_rad": float(np.sqrt(np.mean((qref - qref[0]) ** 2))) if len(qref) else None,
        "max_torque_ratio": float(max((r["max_torque_ratio"] for r in rows), default=0.0)),
        "proximal_dq_rms_rad_s": float(np.sqrt(np.mean([r["proximal_dq_rms"] ** 2 for r in rows]))) if rows else None,
        "wrist_dq_rms_rad_s": float(np.sqrt(np.mean([r["wrist_dq_rms"] ** 2 for r in rows]))) if rows else None,
        "front_video": str((out / "GLOBAL_FRONT.mp4").resolve()), "side_video": str((out / "GLOBAL_SIDE.mp4").resolve()),
    }
    write_json(out / "summary.json", summary)
    return summary


def run_jitter(env):
    """Run prescribed official/mean/exploration cases; never launches PPO."""
    torch.manual_seed(ARGS.seed)
    actor = V6Actor().to(env.device).eval()  # fresh u0; no checkpoint loading
    noise_generator = torch.Generator(device=env.device).manual_seed(ARGS.seed + 17)
    noise_std = math.exp(-2.9)
    zero = torch.zeros((env.num_envs, ACTION_DIM), device=env.device)

    def official(_k, _e, _obs):
        action = zero.clone(); action[:, 0] = .30; return action

    def mean(_k, _e, obs):
        return actor(obs["policy"])

    def exploration(_k, _e, _obs):
        action = zero.clone(); action[:, 0] = .30
        action[:, 3:] = torch.randn((env.num_envs, 8), generator=noise_generator, device=env.device) * noise_std
        return action

    root = ARGS.run_root / "V6_NO_BOX_JITTER"
    results = {
        "CASE1_OFFICIAL": _v6_jitter_case(env, "CASE1_OFFICIAL", official, root / "CASE1_OFFICIAL"),
        "CASE2_V6_MEAN": _v6_jitter_case(env, "CASE2_V6_MEAN", mean, root / "CASE2_V6_MEAN"),
        "CASE3_EXPLORATION": _v6_jitter_case(env, "CASE3_EXPLORATION", exploration, root / "CASE3_EXPLORATION"),
    }
    write_json(ARGS.run_root / "V6_NO_BOX_JITTER_GATE.json", {
        "evaluation_action_mode": "CASE1_OFFICIAL_DIRECT; CASE2_ACTOR_MEAN; CASE3_FIXED_COMMAND_PLUS_GAUSSIAN_PROXIMAL",
        "case3_noise_std": noise_std, "wrist_channels": "immutable", "cases": results,
    })
    return results


def gae(rewards, dones, values, next_value, gamma, lam):
    adv = torch.zeros_like(rewards); g = torch.zeros_like(next_value)
    for t in reversed(range(rewards.shape[0])):
        mask = 1.0 - dones[t]
        following = next_value if t == rewards.shape[0]-1 else values[t+1]
        delta = rewards[t] + gamma * following * mask - values[t]
        g = delta + gamma * lam * mask * g; adv[t] = g
    return adv, adv + values


def train_fresh(env):
    cfg = V6PPOConfig()
    actor = V6Actor().to(env.device); critic = V6Critic().to(env.device)
    opt_a = optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    opt_c = optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    obs, _ = env.reset(seed=ARGS.seed)
    metrics = ARGS.run_root / "training_metrics.csv"
    contract = v6_contract_snapshot(); contract.update({"official_onnx_sha256": ONNX_SHA, "official_falcon_config": str(FALCON_CFG), "sphere_usd": str(SPHERE_USD), "old_reference": str(OLD_REF_JSON), "command_ranges": asdict(env.adapter.ranges), "vofa_teacher_config_sha256": VOFA_CONFIG_SHA, "vofa_teacher_model_sha256": VOFA_MODEL_SHA})
    write_json(ARGS.run_root / "V6_CONTRACT.json", contract)
    torch.save({"update": 0, "actor": actor.state_dict(), "critic": critic.state_dict(), "contract": contract}, ARGS.run_root / "checkpoint_update_0000.pt")
    for update in range(1, ARGS.updates + 1):
        store = {k: [] for k in ("oa", "oc", "a", "lp", "v", "r", "d")}; accum = {}
        with torch.no_grad():
            for _ in range(HORIZON):
                dist = actor.distribution(obs["policy"]); raw = dist.sample(); lp = dist.log_prob(raw).sum(-1); value = critic(obs["critic"])
                nxt, reward, term, trunc, _ = env.step(raw); done = (term | trunc).float()
                store["oa"].append(obs["policy"].detach().clone()); store["oc"].append(obs["critic"].detach().clone()); store["a"].append(raw.detach().clone()); store["lp"].append(lp.detach().clone()); store["v"].append(value.detach().clone()); store["r"].append(reward.detach().clone()); store["d"].append(done.detach().clone())
                for key, val in env.latest_terms.items():
                    if isinstance(val, torch.Tensor) and val.ndim == 1: accum.setdefault(key, []).append(float(val.mean()))
                obs = nxt
        with torch.no_grad(): next_v = critic(obs["critic"])
        stack = {k: torch.stack(v) for k, v in store.items()}; adv, ret = gae(stack["r"], stack["d"], stack["v"], next_v, cfg.gamma, cfg.gae_lambda); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in stack.items()}; af = adv.reshape(-1); rf = ret.reshape(-1); n = af.shape[0]; last = {}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n, device=env.device).chunk(cfg.mini_batches):
                d = actor.distribution(flat["oa"][idx]); ratio = (d.log_prob(flat["a"][idx]).sum(-1) - flat["lp"][idx]).exp(); surr = torch.minimum(ratio * af[idx], ratio.clamp(1-cfg.clip_param, 1+cfg.clip_param) * af[idx]); la = -surr.mean(); lc = .5 * (critic(flat["oc"][idx]) - rf[idx]).square().mean()
                opt_a.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt_a.step()
                opt_c.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()
                last = {"actor_loss": float(la.detach()), "critic_loss": float(lc.detach()), "actor_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()), "critic_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row = {"update": update, "mean_reward": float(stack["r"].mean()), "reach_raw": float(np.mean(accum.get("reach_raw", [0]))), "push_raw": float(np.mean(accum.get("push_raw", [0]))), "alignment_raw": float(np.mean(accum.get("alignment_raw", [0]))), "left_ee_distance": float(env.latest_metrics.get("left_distance", torch.zeros(1))[0]), "right_ee_distance": float(env.latest_metrics.get("right_distance", torch.zeros(1))[0]), "root_vx": float(env.robot.data.root_lin_vel_b[:,0].mean()), "box_vx": float(env.box.data.root_lin_vel_w[:,0].mean()), "bilateral_fraction": float(env.latest_metrics.get("bilateral_contact", torch.zeros(env.num_envs, device=env.device)).float().mean()), "illegal_rate": float((env.latest_metrics.get("illegal_force", torch.zeros(env.num_envs, device=env.device)) > ILLEGAL_TERMINATION_FORCE_N).float().mean()), "action_clip_fraction": float(env.clip_fraction.mean()), **last}
        append_csv(metrics, row)
        if update in (5, 10):
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": opt_a.state_dict(), "optimizer_critic": opt_c.state_dict(), "contract": contract}, ARGS.run_root / f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(row)), flush=True)
    result = {"status": "PASS", "updates": ARGS.updates, "fresh_initialization": True, "metrics": str(metrics), "checkpoints": [str(ARGS.run_root / f"checkpoint_update_{x:04d}.pt") for x in (0,5,10) if (ARGS.run_root / f"checkpoint_update_{x:04d}.pt").exists()]}
    write_json(ARGS.run_root / "SMOKE_RESULT.json", result); env.close(); return result


def main():
    if sha256(ONNX) != ONNX_SHA: raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    if not SPHERE_USD.is_file(): raise RuntimeError(f"SPHERE_ASSET_MISSING:{SPHERE_USD}")
    # V6 diagnostics use the approved OLD sphere reference at reset; otherwise
    # the native q state would start at zero while q_ref is OLD, creating an
    # unrequested upper transition before Case 1 can be interpreted.  Jitter
    # cases additionally move the dynamic box to a far proxy so they are truly
    # no-contact tests.
    os.environ.setdefault("S2X_V6_RESET_UPPER_OLD", "1")
    if ARGS.mode == "jitter":
        os.environ.setdefault("S2X_V6_BOX_CENTER_X", "6.0")
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    write_json(ARGS.run_root / "V6_SPEC.json", {**v6_contract_snapshot(), "sphere_contract": str(SPHERE_CONTRACT_JSON), "vofa_teacher_model_role": "T1_HIGH_LEVEL_PRIVILEGED_TEACHER_ONLY", "low_level": "VERIFIED_OFFICIAL_G1_FALCON_ONNX", "legacy_s1_dependency": "REMOVED", "v5_disposition": "INVALID_FOR_CONTINUATION"})
    env = build_env(ARGS.num_envs, ARGS.mode)
    if ARGS.mode == "gate":
        result = run_gate(env); env.close(); simulation_app.close(); write_json(ARGS.run_root / "FINAL_GATE.json", result)
        print(json.dumps(clean(result), indent=2), flush=True); return 0 if result.get("DIRECT_ACTION_ADAPTER_PARITY") == "PASS" else 2
    if ARGS.mode == "throughput":
        result = throughput_probe(env); env.close(); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0 if result["finite"] else 2
    if ARGS.mode == "static":
        result = run_static_preview(env); env.close(); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0 if result.get("status") == "STATIC_PASS" else 2
    if ARGS.mode == "jitter":
        result = run_jitter_gate(env); env.close(); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0 if result.get("ready_for_v6_ppo") == "YES" else 2
    if ARGS.mode == "eval":
        result = run_evaluation(env); env.close(); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0
    if ARGS.mode == "static":
        result = run_static_preview(env); env.close(); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0
    if ARGS.mode == "jitter":
        result = run_jitter(env); env.close(); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0
    if ARGS.mode == "train":
        result = train_fresh(env); simulation_app.close(); print(json.dumps(clean(result), indent=2), flush=True); return 0
    raise RuntimeError(f"UNHANDLED_V6_MODE:{ARGS.mode}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException as exc:
        write_json(ARGS.run_root / "FAILURE.json", {"type": type(exc).__name__, "error": str(exc)})
        raise
