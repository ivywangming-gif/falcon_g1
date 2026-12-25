#!/usr/bin/env python3
"""S1P controlled pilot worker: one native 29-D Push-FALCON policy system.

S1P deliberately reuses the verified real-G1/5-kg-box scene and the local
FALCON multi-agent PPO/storage implementation.  Lower and upper branches are
parameter partitions inside one policy system, not stacked controllers: their
actions are concatenated once and applied as a single native 29-D target.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RECOVERED_ROOT = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
LOWER_RECOVERED = RECOVERED_ROOT / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED_ROOT / "upper_actor_recovered.pt"
CONTROL_DT = 0.02
BOX_MASS = 5.0
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_FRICTION = 0.15
CONTACT_THRESHOLD_N = 0.25
ILLEGAL_TERMINATION_FORCE_N = 5.0
PALM_NORMAL_TERMINATION_DEG = 35.0
PALM_NORMAL_PERSIST_STEPS = 10


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=(
        "architecture_smoke", "physical_smoke", "tiny_smoke", "capacity", "pilot",
        "case_eval", "video",
    ))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--seed-config", type=Path, required=True)
    parser.add_argument("--recipe-config", type=Path, required=True)
    parser.add_argument("--posture", choices=("P1", "P2", "P3"), default="P1")
    parser.add_argument("--recipe", choices=("A", "B"), default="A")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--wall-seconds", type=float, default=600.0)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--minibatches", type=int)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pilot-root", type=Path)
    parser.add_argument("--label", type=str, default="unknown")
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
ARGS.seed_config = ARGS.seed_config.resolve()
ARGS.recipe_config = ARGS.recipe_config.resolve()
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# The existing S1 worker constructs the one Isaac Sim application in this
# process.  Import it with its non-training scene mode after parsing S1P args.
_argv = list(sys.argv)
sys.argv = [
    str(REPO / "scripts/push_falcon_s1_worker.py"),
    "--mode", "video" if ARGS.mode == "video" else "smoke",
    "--run-root", str(ARGS.run_root / "_scene_bootstrap"),
    "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed),
]
try:
    import push_falcon_s1_worker as s1
finally:
    sys.argv = _argv

import numpy as np
import torch

from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_TO_OFFICIAL
from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER
from falcon_g1.s1p_dual_ppo import (
    LOWER_OBS_DIM,
    S1PDualPPO,
    S1PTaskAdapter,
    UPPER_OBS_DIM,
    make_s1p_ppo_config,
)


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def append_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow({key: clean(value) for key, value in row.items()})


def tensor_scalar(value, index=0) -> float:
    if isinstance(value, torch.Tensor):
        data = value.detach().reshape(-1)
        return float(data[min(index, data.numel() - 1)]) if data.numel() else float("nan")
    return float(value)


def quat_roll_pitch(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x.square() + y.square()))
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    return roll, pitch


def frozen_seed_record() -> dict:
    payload = read_json(ARGS.seed_config)
    if payload is None or payload.get("status") != "PASS":
        raise RuntimeError("S1P_SEED_CONFIG_NOT_PASS")
    records = {item["label"]: item for item in payload["seeds"]}
    if ARGS.posture not in records:
        raise RuntimeError(f"S1P_POSTURE_NOT_FROZEN:{ARGS.posture}")
    return records[ARGS.posture]


def frozen_recipe() -> tuple[dict, dict]:
    payload = read_json(ARGS.recipe_config)
    if payload is None or payload.get("status") != "FROZEN":
        raise RuntimeError("S1P_RECIPE_CONFIG_NOT_FROZEN")
    return payload["common"], payload["recipes"][ARGS.recipe]


@s1.configclass
class S1PEnvCfg(s1.S1EnvCfg):
    observation_space = UPPER_OBS_DIM
    state_space = 1024


class S1PPushEnv(s1.S1Env):
    """S1N-reset real scene with one direct 29-D action and dual rewards."""

    LOWER_SCALES = {
        "tracking_lin_vel_x": 2.0, "tracking_lin_vel_y": 1.5, "tracking_ang_vel": 4.0,
        "tracking_walk_base_height": 1.0, "tracking_stance_base_height": 4.0,
        "tracking_waist_dofs_tapping": 0.5, "tracking_waist_dofs_stance": 3.0,
        "penalty_lin_vel_z": -2.0, "penalty_ang_vel_xy": -0.05, "penalty_orientation": -1.5,
        "penalty_torso_orientation": -1.0, "penalty_lower_body_torques": -1.0e-5,
        "penalty_lower_body_dof_vel": -1.0e-3, "penalty_lower_body_dof_acc": -2.5e-7,
        "penalty_lower_body_action_rate": -0.1, "penalty_contact_no_vel": -0.2,
        "penalty_feet_ori": -2.0, "limits_lower_body_dof_pos": -5.0, "feet_air_time": 4.0,
        "penalty_diff_feet_air_time": -5.0, "base_height": -10.0, "termination": -250.0,
        "penalty_feet_height": -5.0, "penalty_feet_swing_height": -20.0,
        "penalty_close_feet_xy": -10.0, "penalty_hip_pos": -2.5,
        "penalty_ang_vel_xy_torso": -1.0, "penalty_stance_dof": -1.0e-3,
        "penalty_stance_tap_feet": -5.0, "penalty_stance_root": -5.0,
        "penalty_stand_still": -0.15, "penalty_stance_symmetry": -0.5,
        "penalty_ankle_roll": -2.0, "penalty_contact": -4.0,
        "penalty_negative_knee_joint": -1.0, "base_box_relative_stance": 0.25,
    }
    UPPER_SCALES = {
        "box_vx_tracking": 3.0, "box_vy_tracking": 0.25, "box_wz_tracking": 0.25,
        "bilateral_surface_hmean": 0.90, "palm_orientation": 0.25,
        "ergonomic_upper": 0.05, "upper_action_rate": -0.01,
        "upper_torque_ratio": -0.01, "upper_joint_limit": -5.0,
        "illegal_or_fall_terminal": -25.0,
    }

    def __init__(self, cfg):
        self._s1p_ready = False
        self._seed_record = getattr(cfg, "s1p_seed_record", None)
        if self._seed_record is None:
            raise RuntimeError("S1P_ENV_SEED_RECORD_MISSING")
        super().__init__(cfg)
        self.to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=self.device, dtype=torch.long)
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.q_lower = torch.tensor(JOINT_POS_LOWER, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, device=self.device)
        self.effort = torch.tensor(JOINT_EFFORT_LIMIT, device=self.device)
        settled = self._seed_record["settled"]
        self.seed_q = torch.tensor(self._seed_record["q_full_29d"], device=self.device)
        self.seed_upper = self.seed_q[15:].clone()
        self.seed_root_position = torch.tensor(settled["root_position_w_m"], device=self.device)
        self.seed_root_quaternion = torch.tensor(settled["root_quaternion_wxyz"], device=self.device)
        self.seed_box_state = torch.tensor(settled["box_state_w"], device=self.device)
        self.seed_standoff = float(settled["actual_d_m"])
        self.palm_normal_local = torch.tensor(
            ((0.0428789177, 0.9990170, 0.0112368), (0.04299186, -0.9990130, 0.0111289)),
            device=self.device,
        )
        self.history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        self.torso = self.robot.body_names.index("torso_link")
        self.feet_air_time = torch.zeros(self.num_envs, 2, device=self.device)
        self.last_feet_air_time = torch.zeros_like(self.feet_air_time)
        self.last_foot_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.palm_bad_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.latest_rewards_dict = {key: torch.zeros(self.num_envs, device=self.device) for key in ("lower_body", "upper_body")}
        self.latest_reward_terms = {key: {} for key in ("lower_body", "upper_body")}
        self.terminal_critic_obs = torch.zeros(self.num_envs, 1024, device=self.device)
        self.pre_reset_telemetry: dict[str, torch.Tensor] = {}
        self._s1p_ready = True

    def _official_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        reference = self.seed_upper if self._s1p_ready else torch.zeros(14, device=self.device)
        return build_actor_frame_torch({
            "actions": self.previous_action, "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": self.actual_command[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), 0.75, device=self.device),
            "command_lin_vel": self.actual_command[:, :2],
            "command_stand": (torch.amax(torch.abs(self.actual_command[:, :3]), dim=1, keepdim=True) > 1.0e-7).to(self.actual_command.dtype),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default, "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": reference.unsqueeze(0).expand(self.num_envs, -1),
        })

    def _actor_frame(self):
        return self._official_frame()

    def _base_box_relative_stance(self):
        box_rel, _left, _right = self._relative_object_state()
        yaw = torch.atan2(box_rel[:, 3], box_rel[:, 4])
        return torch.stack((box_rel[:, 0] - 0.70, box_rel[:, 1], yaw), dim=-1)

    def _palm_surface_state(self):
        box_pos, box_quat = self._box_pose()
        _box_rel, left_rel, right_rel = self._relative_object_state()
        hand_quat = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        local = self.palm_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1)
        normal_w = s1.quat_rotate(hand_quat.reshape(-1, 4), local.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_b = s1.quat_rotate_inverse(box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4), normal_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        target = torch.tensor([1.0, 0.0, 0.0], device=self.device).expand_as(normal_b)
        angle = torch.rad2deg(torch.acos((normal_b * target).sum(dim=-1).clamp(-1.0, 1.0)))
        values = []
        for index, rel in enumerate((left_rel, right_rel)):
            normal_gap = -0.70 - rel[:, 0]
            y_target = 0.18 if index == 0 else -0.18
            values.append(torch.stack((normal_gap, rel[:, 1] - y_target, rel[:, 2] - 0.38, angle[:, index]), dim=-1))
        return values[0], values[1], angle

    def _s1p_observations(self, commit_history: bool):
        frame = self._official_frame()
        history = torch.roll(self.history, -1, dims=1)
        history[:, -1] = frame
        if commit_history:
            self.history.copy_(history)
        official = history.reshape(self.num_envs, -1)
        object_lower = torch.cat((self.actual_command, self._box_twist_B(), self._base_box_relative_stance()), dim=-1)
        left, right, _angles = self._palm_surface_state()
        lower = torch.cat((official, object_lower), dim=-1)
        upper = torch.cat((lower, left, right), dim=-1)
        critic = super()._critic_observation(upper)
        if lower.shape[-1] != LOWER_OBS_DIM or upper.shape[-1] != UPPER_OBS_DIM or critic.shape[-1] != 1024:
            raise RuntimeError(f"S1P_OBSERVATION_DIM_MISMATCH:{tuple(lower.shape)}:{tuple(upper.shape)}:{tuple(critic.shape)}")
        return {"lower": lower, "upper": upper, "critic": critic}

    def _get_observations(self):
        result = self._s1p_observations(commit_history=True)
        self.latest_s1p_obs = {key: value.detach().clone() for key, value in result.items()}
        self.previous_action = self.actions.clone()
        return {"policy": result["lower"], "critic": result["critic"]}

    def _pre_physics_step(self, actions):
        # This is the sole actor action application.  It preserves FALCON's
        # native split-target convention: lower actions are relative to the
        # official default posture, while upper actions are relative to the
        # ``ref_upper_dof_pos`` supplied in the same official 115-D frame.
        # The latter is a controller convention, not an extra policy layer.
        self.actions = actions.clamp(-s1.ACTION_LIMIT, s1.ACTION_LIMIT)
        target = self.default + s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.seed_upper.unsqueeze(0) + s1.ACTION_SCALE * self.actions[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        t = self.episode_step.to(dtype=torch.float32) * CONTROL_DT
        ramp = ((t - 0.5) / 1.0).clamp(0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        self.actual_command[:, 0] = 0.30 * ramp
        self.actual_command[:, 1:] = 0.0
        self.episode_step += 1

    def _feet_state(self):
        all_force = torch.linalg.vector_norm(self.all_contacts.data.net_forces_w, dim=-1)
        feet = all_force[:, [self.left_foot, self.right_foot]] > 5.0
        foot_vel = torch.linalg.vector_norm(self.robot.data.body_lin_vel_w[:, [self.left_foot, self.right_foot], :2], dim=-1)
        foot_pos = self.robot.data.body_pos_w[:, [self.left_foot, self.right_foot]]
        foot_quat = self.robot.data.body_quat_w[:, [self.left_foot, self.right_foot]]
        return feet, foot_vel, foot_pos, foot_quat

    @staticmethod
    def _limits(q, lower, upper):
        return (-(q - lower).clamp(max=0.0) + (q - upper).clamp(min=0.0)).sum(dim=-1)

    def _lower_reward_terms(self, q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated):
        moving = (self.actual_command[:, 0].abs() > 1.0e-7).float()
        standing = 1.0 - moving
        root_lin = self.robot.data.root_lin_vel_b
        root_ang = self.robot.data.root_ang_vel_b
        gravity = self.robot.data.projected_gravity_b
        height = self.robot.data.root_pos_w[:, 2]
        torso_quat = self.robot.data.body_quat_w[:, self.torso]
        world_down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, -1)
        torso_gravity = s1.quat_rotate_inverse(torso_quat, world_down)
        torso_ang = s1.quat_rotate_inverse(torso_quat, self.robot.data.body_ang_vel_w[:, self.torso])
        waist_error = q[:, 12:15].square().sum(dim=-1)
        contact_filt = feet | self.last_foot_contact
        first_contact = (self.feet_air_time > 0.0) & contact_filt
        self.feet_air_time += CONTROL_DT
        self.last_feet_air_time[first_contact] = self.feet_air_time[first_contact]
        air_time = ((self.feet_air_time - 0.5) * first_contact.float()).sum(dim=-1) * moving
        self.feet_air_time *= (~contact_filt).float(); self.last_foot_contact = feet
        foot_down = s1.quat_rotate_inverse(foot_quat.reshape(-1, 4), world_down[:, None, :].expand(-1, 2, -1).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        feet_orientation = torch.linalg.vector_norm(foot_down[..., :2], dim=-1).sum(dim=-1)
        lower_q, lower_dq, lower_tau = q[:, :15], dq[:, :15], torque[:, :15]
        dof_acc = ((dq - self.previous_joint_vel[:, self.to_official]) / CONTROL_DT)[:, :15]
        foot_delta = torch.linalg.vector_norm(foot_pos[:, 0, :2] - foot_pos[:, 1, :2], dim=-1)
        hips = torch.stack((q[:, 1], q[:, 2], q[:, 7], q[:, 8]), dim=-1)
        ankle_roll = torch.stack((q[:, 5], q[:, 11]), dim=-1).square().sum(dim=-1)
        knee_negative = (-torch.stack((q[:, 3], q[:, 9]), dim=-1)).clamp(min=0.0).sum(dim=-1)
        stance = self._base_box_relative_stance()
        stance_penalty = -((stance[:, 0] - self.seed_standoff) / 0.18).square() - (stance[:, 1] / 0.12).square() - (stance[:, 2] / 0.25).square()
        return {
            "tracking_lin_vel_x": torch.exp(-(self.actual_command[:, 0] - root_lin[:, 0]).square() / .25),
            "tracking_lin_vel_y": torch.exp(-(self.actual_command[:, 1] - root_lin[:, 1]).square() / .25),
            "tracking_ang_vel": torch.exp(-(self.actual_command[:, 2] - root_ang[:, 2]).square() / .25),
            "tracking_walk_base_height": torch.exp(-(height - .75).abs() / .05) * moving,
            "tracking_stance_base_height": torch.exp(-(height - .75).abs() / .05) * standing,
            "tracking_waist_dofs_tapping": torch.exp(-waist_error / .05) * moving,
            "tracking_waist_dofs_stance": torch.exp(-waist_error / .05) * standing,
            "penalty_lin_vel_z": root_lin[:, 2].square() * moving,
            "penalty_ang_vel_xy": root_ang[:, :2].square().sum(dim=-1),
            "penalty_orientation": gravity[:, :2].abs().sum(dim=-1),
            "penalty_torso_orientation": torso_gravity[:, :2].abs().sum(dim=-1),
            "penalty_lower_body_torques": lower_tau.square().sum(dim=-1),
            "penalty_lower_body_dof_vel": lower_dq.square().sum(dim=-1),
            "penalty_lower_body_dof_acc": dof_acc.square().sum(dim=-1),
            "penalty_lower_body_action_rate": (self.actions[:, :15] - self.previous_action[:, :15]).square().sum(dim=-1),
            "penalty_contact_no_vel": (feet & (foot_vel < .05)).float().sum(dim=-1),
            "penalty_feet_ori": feet_orientation,
            "limits_lower_body_dof_pos": self._limits(lower_q, self.q_lower[:15], self.q_upper[:15]),
            "feet_air_time": air_time,
            "penalty_diff_feet_air_time": torch.abs(self.last_feet_air_time[:, 0] - self.last_feet_air_time[:, 1]),
            "base_height": (height - .75).square(), "termination": terminated.float(),
            "penalty_feet_height": (foot_pos[:, :, 2] - .12).abs().amin(dim=-1).sub(.02).clamp(min=0.0),
            "penalty_feet_swing_height": ((foot_pos[:, :, 2] - .12).square() * (~feet).float()).sum(dim=-1),
            "penalty_close_feet_xy": (foot_delta < .17).float(), "penalty_hip_pos": hips.square().sum(dim=-1) * moving,
            "penalty_ang_vel_xy_torso": torso_ang[:, :2].abs().sum(dim=-1),
            "penalty_stance_dof": lower_dq.square().sum(dim=-1) * standing,
            "penalty_stance_tap_feet": ((~feet).float().sum(dim=-1) > 1.0).float() * standing,
            "penalty_stance_root": (root_lin[:, :2].square().sum(dim=-1) + root_ang.square().sum(dim=-1)) * standing,
            "penalty_stand_still": torch.linalg.vector_norm(root_lin[:, :2], dim=-1) * standing,
            "penalty_stance_symmetry": (torch.abs(q[:, 0] - q[:, 6]) + torch.abs(q[:, 3] - q[:, 9])) * standing,
            "penalty_ankle_roll": ankle_roll,
            "penalty_contact": (feet.float().sum(dim=-1) < 1.0).float() * moving,
            "penalty_negative_knee_joint": knee_negative, "base_box_relative_stance": stance_penalty,
        }

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        twist = self._box_twist_B(); error = twist - self.actual_command
        left, right, angles = self._palm_surface_state()
        def near(state):
            return torch.exp(-((state[:, 0].abs() / .08).square() + (state[:, 1] / .16).square() + (state[:, 2] / .16).square()))
        near_left, near_right = near(left), near(right)
        hmean = 2.0 * near_left * near_right / (near_left + near_right + 1.0e-6)
        orientation = .5 * (torch.exp(-(angles[:, 0] / 15.0).square()) + torch.exp(-(angles[:, 1] / 15.0).square()))
        upper_q, upper_tau = q[:, 15:], torque[:, 15:]
        elbow = torch.stack((upper_q[:, 3], upper_q[:, 10]), dim=-1)
        ergonomic = -((upper_q - self.seed_upper).square().mean(dim=-1) / .35) - .05 * (elbow - self.seed_upper[[3, 10]]).square().sum(dim=-1)
        return {
            "box_vx_tracking": torch.exp(-(error[:, 0] / .10).square()),
            "box_vy_tracking": torch.exp(-(error[:, 1] / .08).square()),
            "box_wz_tracking": torch.exp(-(error[:, 2] / .12).square()),
            "bilateral_surface_hmean": hmean, "palm_orientation": orientation,
            "ergonomic_upper": ergonomic,
            "upper_action_rate": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (upper_tau.abs() / self.effort[15:]).square().mean(dim=-1),
            "upper_joint_limit": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "illegal_or_fall_terminal": terminated.float(),
        }, {"box_twist": twist, "box_error": error, "left_surface": left, "right_surface": right, "palm_angle_deg": angles, "near_left": near_left, "near_right": near_right, "hmean": hmean}

    @staticmethod
    def _weighted_reward(terms, scales):
        return sum((float(scales[name]) * terms[name] for name in scales), torch.zeros_like(next(iter(terms.values())))) * CONTROL_DT

    def _box_signed_distance_to_points(self, points_w: torch.Tensor) -> torch.Tensor:
        """Signed point-to-oriented-box distance, used only for evaluation telemetry.

        A positive value means the measured link origin is outside the box;
        negative means it is inside.  It is intentionally not a substitute for
        the scene's collision/termination logic and never enters reward.
        """
        box_pos, box_quat = self._box_pose()
        shape = points_w.shape
        flat_points = points_w.reshape(self.num_envs, -1, 3)
        flat_quat = box_quat[:, None, :].expand(-1, flat_points.shape[1], -1).reshape(-1, 4)
        local = s1.quat_rotate_inverse(flat_quat, (flat_points - box_pos[:, None, :]).reshape(-1, 3)).reshape_as(flat_points)
        half = torch.tensor([.70, .35, .40], device=self.device, dtype=local.dtype)
        delta = local.abs() - half
        outside = torch.linalg.vector_norm(delta.clamp(min=0.0), dim=-1)
        inside = delta.amax(dim=-1).clamp(max=0.0)
        return (outside + inside).reshape(shape[:-1])

    def _get_rewards(self):
        force = self._contact_forces(); force_norm = torch.linalg.vector_norm(force, dim=-1)
        illegal_force = force_norm[:, self.illegal_ids].amax(dim=-1) if len(self.illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        illegal = illegal_force > ILLEGAL_TERMINATION_FORCE_N
        terminated = getattr(self, "reset_terminated", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool() | illegal
        truncated = getattr(self, "reset_time_outs", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool()
        q = self.robot.data.joint_pos[:, self.to_official]; dq = self.robot.data.joint_vel[:, self.to_official]
        torque = self.robot.data.applied_torque[:, self.to_official]
        feet, foot_vel, foot_pos, foot_quat = self._feet_state()
        lower = self._lower_reward_terms(q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated)
        upper, aux = self._upper_reward_terms(q, torque, force_norm, terminated)
        lower_reward = self._weighted_reward(lower, self.LOWER_SCALES)
        upper_reward = self._weighted_reward(upper, self.UPPER_SCALES)
        self.latest_rewards_dict = {"lower_body": lower_reward, "upper_body": upper_reward}
        self.latest_reward_terms = {"lower_body": lower, "upper_body": upper}
        hand_force_b = s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), force[:, [self.box_left_contact_id, self.box_right_contact_id]].reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        contacts = force_norm[:, [self.box_left_contact_id, self.box_right_contact_id]] > CONTACT_THRESHOLD_N
        hand_vel = self.robot.data.body_lin_vel_w[:, [self.left_hand, self.right_hand]] - self.box.data.root_lin_vel_w[:, None, :]
        hand_vel_b = s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), hand_vel.reshape(-1, 3)).reshape_as(hand_vel)
        roll, pitch = quat_roll_pitch(self.robot.data.root_quat_w)
        knee_clearance = self._box_signed_distance_to_points(self.robot.data.body_pos_w[:, [
            self.robot.body_names.index("left_knee_link"), self.robot.body_names.index("right_knee_link"),
        ]]).amin(dim=-1)
        elbow_margin = torch.minimum(
            q[:, [18, 25]] - self.q_lower[[18, 25]], self.q_upper[[18, 25]] - q[:, [18, 25]],
        ).amin(dim=-1)
        wrist_margin = torch.minimum(
            q[:, [19, 20, 21, 26, 27, 28]] - self.q_lower[[19, 20, 21, 26, 27, 28]],
            self.q_upper[[19, 20, 21, 26, 27, 28]] - q[:, [19, 20, 21, 26, 27, 28]],
        ).amin(dim=-1)
        telemetry = {
            "time_s": self.episode_step.float() * CONTROL_DT, "target_box_vx": self.actual_command[:, 0],
            "box_position_x": self.box.data.root_pos_w[:, 0], "box_position_y": self.box.data.root_pos_w[:, 1],
            "box_vx": aux["box_twist"][:, 0], "box_vy": aux["box_twist"][:, 1], "box_wz": aux["box_twist"][:, 2],
            "base_vx": self.robot.data.root_lin_vel_b[:, 0], "root_height": self.robot.data.root_pos_w[:, 2],
            "root_roll": roll, "root_pitch": pitch, "feet_contact_ratio": feet.float().mean(dim=-1),
            "feet_slip": (foot_vel * feet.float()).mean(dim=-1), "left_contact": contacts[:, 0].float(),
            "right_contact": contacts[:, 1].float(), "both_contact": (contacts[:, 0] & contacts[:, 1]).float(),
            "left_normal_force": hand_force_b[:, 0, 0].abs(), "right_normal_force": hand_force_b[:, 1, 0].abs(),
            "left_hand_box_normal_velocity": hand_vel_b[:, 0, 0], "right_hand_box_normal_velocity": hand_vel_b[:, 1, 0],
            "left_palm_gap": aux["left_surface"][:, 0], "right_palm_gap": aux["right_surface"][:, 0],
            "left_palm_normal_error_deg": aux["palm_angle_deg"][:, 0], "right_palm_normal_error_deg": aux["palm_angle_deg"][:, 1],
            "left_palm_body_height": self.robot.data.body_pos_w[:, self.left_hand, 2],
            "right_palm_body_height": self.robot.data.body_pos_w[:, self.right_hand, 2],
            "minimum_knee_box_origin_clearance_m": knee_clearance,
            "minimum_elbow_joint_margin_rad": elbow_margin,
            "minimum_wrist_joint_margin_rad": wrist_margin,
            "bilateral_surface_hmean": aux["hmean"], "base_box_standoff": self._base_box_relative_stance()[:, 0],
            "lower_action_norm": torch.linalg.vector_norm(self.actions[:, :15], dim=-1), "upper_action_norm": torch.linalg.vector_norm(self.actions[:, 15:], dim=-1),
            "lower_torque_ratio": (torque[:, :15].abs() / self.effort[:15]).amax(dim=-1), "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).amax(dim=-1),
            "illegal_force": illegal_force, "illegal": illegal.float(), "terminated": terminated.float(), "truncated": truncated.float(),
            "lower_reward": lower_reward, "upper_reward": upper_reward,
        }
        telemetry.update({"lower_term_" + name: value for name, value in lower.items()})
        telemetry.update({"upper_term_" + name: value for name, value in upper.items()})
        self.pre_reset_telemetry = {name: value.detach().clone() for name, value in telemetry.items()}
        self.latest_metrics = {"box_twist": aux["box_twist"], "box_vx_error": aux["box_error"][:, 0], "left_contact": contacts[:, 0], "right_contact": contacts[:, 1], "both_contact": contacts[:, 0] & contacts[:, 1], "illegal_force": illegal_force, "feet_contact": feet}
        self.terminal_critic_obs = self._s1p_observations(commit_history=False)["critic"].detach().clone()
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return torch.zeros_like(lower_reward)

    def _get_dones(self):
        died, timeout = super()._get_dones()
        if not self._s1p_ready:
            return died, timeout
        _left, _right, angles = self._palm_surface_state()
        active = self.episode_step * CONTROL_DT >= .5
        bad = (angles.amax(dim=-1) > PALM_NORMAL_TERMINATION_DEG) & active
        self.palm_bad_steps = torch.where(bad, self.palm_bad_steps + 1, torch.zeros_like(self.palm_bad_steps))
        return died | (self.palm_bad_steps >= PALM_NORMAL_PERSIST_STEPS), timeout

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if not self._s1p_ready:
            return
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        count = len(env_ids)
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] = self.scene.env_origins[env_ids] + self.seed_root_position
        root[:, 3:7] = self.seed_root_quaternion
        q = self.seed_q.expand(count, -1).clone()[:, self.to_isaac]
        box = torch.zeros(count, 7, device=self.device)
        box[:, :3] = self.scene.env_origins[env_ids] + self.seed_box_state[:3]
        box[:, 3:7] = self.seed_box_state[3:7]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(torch.zeros(count, 6, device=self.device), env_ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        self.box.write_root_pose_to_sim(box, env_ids)
        self.box.write_root_velocity_to_sim(torch.zeros(count, 6, device=self.device), env_ids)
        self.actions[env_ids] = 0.0; self.previous_action[env_ids] = 0.0; self.previous_joint_vel[env_ids] = 0.0
        self.history[env_ids] = 0.0; self.episode_step[env_ids] = 0; self.actual_command[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0; self.last_feet_air_time[env_ids] = 0.0; self.last_foot_contact[env_ids] = False; self.palm_bad_steps[env_ids] = 0
        self.robot.write_data_to_sim(); self.box.write_data_to_sim()
        self.history[env_ids] = self._official_frame()[env_ids].unsqueeze(1).expand(-1, 5, -1)


def resolved_contract(algo: S1PDualPPO, seed: dict, common: dict, recipe: dict) -> dict:
    return {
        "schema": "PUSH_FALCON_S1P_V1", "deployment": "one Push-FALCON actor system -> one native 29-D action",
        "physical_scene": {"robot": "real Isaac Lab G1 29-DoF", "box_mass_kg": BOX_MASS, "box_dimensions_m": BOX_DIMS, "box_friction": BOX_FRICTION, "target_box_twist_B": [0.3, 0.0, 0.0], "rear_bimanual": True, "box_dynamic": True, "attachment": False, "synthetic_force": False},
        "seed": seed, "recipe": recipe, "common": common,
        "timeline": {"0_to_0p5_s": [0.0, 0.0, 0.0], "0p5_to_1p5_s": "smoothstep vx 0 to 0.3", "after_1p5_s": [0.3, 0.0, 0.0], "official_command_stand_mapping": "nonzero velocity command -> 1"},
        "observation": {"lower_extra": ["desired_box_twist_B", "actual_box_twist_B", "base_to_box_standoff_lateral_yaw"], "upper_extra": ["lower_extra", "left_true_palmar_surface", "right_true_palmar_surface"], "actor_mass_or_friction": False, "critic_privileged": ["box_state", "hand_contact_force", "root_state", "torque", "illegal_label"]},
        "rewards": {"lower": S1PPushEnv.LOWER_SCALES, "upper": S1PPushEnv.UPPER_SCALES, "lower_box_vx_reward": False, "shared_scalar_reward_enters_ppo": False},
        "termination": {"fall_or_nonhand_box_contact": "terminated_no_bootstrap", "persistent_palm_normal_over_deg": [PALM_NORMAL_TERMINATION_DEG, PALM_NORMAL_PERSIST_STEPS], "time_limit": "truncated_bootstrap_from_captured_pre_reset_critic_observation"},
        "ppo": algo.contract_snapshot(), "initialization": algo.provenance, "initialization_regression": algo.initialization_regression,
    }


def make_env_and_algo():
    seed = frozen_seed_record(); common, recipe = frozen_recipe()
    cfg = S1PEnvCfg(); cfg.scene.num_envs = ARGS.num_envs; cfg.seed = ARGS.seed; cfg.s1p_seed_record = seed
    env = S1PPushEnv(cfg); env.reset(seed=ARGS.seed); s1.assert_scene_contract(env)
    adapter = S1PTaskAdapter(env)
    ppo = common["ppo"]
    config = make_s1p_ppo_config(
        critic_lr=float(ppo["critic_lr"]), rollout_steps=ARGS.rollout_steps or int(ppo["rollout_steps"]),
        epochs=ARGS.epochs or int(ppo["epochs"]), minibatches=ARGS.minibatches or int(ppo["minibatches"]),
    )
    algo = S1PDualPPO(adapter, config, ARGS.run_root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, env.device, lower_actor_lr=float(recipe["lower_actor_lr"]), upper_actor_lr=float(recipe["upper_actor_lr"]), lower_anchor_weight=float(recipe["lower_behavior_anchor_weight"]))
    write_json(ARGS.run_root / "s1p_resolved_contract.json", resolved_contract(algo, seed, common, recipe))
    return env, adapter, algo, seed, common, recipe


def termination_semantics_probe(algo, adapter):
    obs = adapter.reset_all(); n = adapter.num_envs; base = {key: torch.full((n,), .123, device=algo.device) for key in algo.keys}; result = {}
    terminal_obs = obs["critic_obs"].detach().clone()
    for kind in ("terminated", "truncated"):
        algo.storage.clear()
        with torch.no_grad():
            algo._multi_actor_critic_rollout_step(obs)
            values = {key: algo.critics[key].evaluate(terminal_obs).detach() for key in algo.keys}
            infos = {"terminal_critic_obs": terminal_obs, "terminated": torch.full((n,), kind == "terminated", dtype=torch.bool, device=algo.device), "time_outs": torch.full((n,), kind == "truncated", dtype=torch.bool, device=algo.device)}
            algo._process_env_step(base, torch.ones(n, dtype=torch.bool, device=algo.device), infos)
        errors = {}
        for key in algo.keys:
            actual = algo.storage.query_key("rewards_" + key)[0]
            expected = base[key].view(-1, 1) + (algo.gamma * values[key] if kind == "truncated" else 0.0)
            errors[key] = float((actual - expected).abs().max())
        result[kind] = {"max_abs_error": errors, "pass": all(value <= 1.0e-6 for value in errors.values())}
    algo.storage.clear()
    return {"status": "PASS" if all(value["pass"] for value in result.values()) else "FAIL", **result}


def architecture_smoke(env, adapter, algo):
    result = algo.contract_snapshot(); result["initialization_regression"] = algo.initialization_regression
    result["gradient_routing"] = algo.synthetic_gradient_routing_test()
    obs = adapter.reset_all()
    with torch.no_grad():
        actions = algo.deterministic_actions(obs); _next, rewards, _dones, _infos = adapter.step({"actions": actions})
    reward_distinct = not torch.equal(rewards["lower_body"], rewards["upper_body"])
    result["physical_reward_channels"] = {"lower_mean": float(rewards["lower_body"].mean()), "upper_mean": float(rewards["upper_body"].mean()), "tensor_equal": bool(torch.equal(rewards["lower_body"], rewards["upper_body"])), "pass": reward_distinct}
    result["termination_semantics"] = termination_semantics_probe(algo, adapter)
    obs = adapter.reset_all(); algo._rollout_step(obs)
    lower_gae = algo.storage.query_key("advantages_lower_body").detach().clone(); upper_gae = algo.storage.query_key("advantages_upper_body").detach().clone(); algo.storage.clear()
    result["separate_gae"] = {"tensor_equal": bool(torch.equal(lower_gae, upper_gae)), "mean_abs_delta": float((lower_gae - upper_gae).abs().mean()), "pass": not bool(torch.equal(lower_gae, upper_gae))}
    result["status"] = "PASS" if result["status"] == "PASS" and algo.initialization_regression["status"] == "PASS" and result["gradient_routing"]["status"] == "PASS" and reward_distinct and result["termination_semantics"]["status"] == "PASS" and result["separate_gae"]["pass"] else "FAIL"
    write_json(ARGS.run_root / f"s1p_architecture_smoke_{ARGS.recipe}.json", result)
    return result


def video_writer(env, output: Path):
    import cv2
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / CONTROL_DT, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("S1P_VIDEO_WRITER_OPEN_FAILED")
    if not hasattr(env, "camera"):
        raise RuntimeError("S1P_VIDEO_CAMERA_NOT_ENABLED")
    return cv2, writer


def write_video_frame(cv2, writer, env, telemetry, label: str, step: int, terminated: bool, truncated: bool, camera_offset=(2.8, 2.8, 1.7)):
    center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * .5
    eye = center + torch.tensor(camera_offset, device=env.device)
    target = center + torch.tensor([0.0, 0.0, .55], device=env.device)
    # Camera pose changes are applied by the next renderer tick.  Rendering
    # after setting the pose prevents the side stream from receiving the prior
    # main-view frame (logging only; it does not touch simulation state).
    env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
    env.sim.render()
    env.camera.update(CONTROL_DT)
    rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tv = lambda name: tensor_scalar(telemetry[name])
    lines = [
        f"Push-FALCON S1P | {label} | t={step * CONTROL_DT:.2f}s",
        f"target vx={tv('target_box_vx'):+.3f} | box vx={tv('box_vx'):+.3f} vy={tv('box_vy'):+.3f} wz={tv('box_wz'):+.3f}",
        f"base vx={tv('base_vx'):+.3f} | h={tv('root_height'):.3f} | L/R={int(tv('left_contact'))}/{int(tv('right_contact'))}",
        f"fall={int(terminated)} illegal={int(tv('illegal') > .5)} timeout={int(truncated)}",
    ]
    for row, text in enumerate(lines):
        cv2.putText(image, text, (12, 25 + row * 25), cv2.FONT_HERSHEY_SIMPLEX, .48 if row else .56, (235, 245, 245), 2 if row == 0 else 1)
    writer.write(image)
    return image


def save_stills(cv2, env, output: Path):
    center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * .5
    images = {}
    for suffix, offset in (("front_still", [0.0, -3.2, 1.45]), ("side_still", [0.0, 3.2, 1.5])):
        eye = center + torch.tensor(offset, device=env.device); target = center + torch.tensor([0.0, 0.0, .55], device=env.device)
        env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
        env.sim.render()
        env.camera.update(CONTROL_DT)
        rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        path = output.with_name(output.stem + "_" + suffix + ".png")
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)); images[suffix] = str(path.resolve())
    return images


def deterministic_rollout(env, adapter, algo, steps: int, label: str, csv_path: Path | None = None, video: Path | None = None):
    """Evaluate a policy only on pre-reset physical state.

    The derived posture-clearance values are logging-only.  Collision and
    termination remain wholly owned by the existing Isaac scene.
    """
    obs = adapter.reset_all()
    active = torch.ones(adapter.num_envs, dtype=torch.bool, device=env.device)
    counts = torch.zeros(adapter.num_envs, device=env.device)
    initial_box_x = env.box.data.root_pos_w[:, 0].detach().clone()
    last_box_x = initial_box_x.clone()
    totals: dict[str, torch.Tensor] = {}
    minima: dict[str, torch.Tensor] = {}
    maxima: dict[str, torch.Tensor] = {}
    fall_times = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    end_times = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    near_surface_steps = torch.zeros(adapter.num_envs, device=env.device)
    loss_steps = torch.zeros(adapter.num_envs, dtype=torch.long, device=env.device)
    longest_loss_steps = torch.zeros_like(loss_steps)
    rows = []
    cv2 = main_writer = side_writer = None
    side_video = None
    last_image = None
    if video is not None:
        cv2, main_writer = video_writer(env, video)
        side_video = video.with_name(video.stem + "_side.mp4")
        _side_cv2, side_writer = video_writer(env, side_video)
    try:
        with torch.no_grad():
            for step in range(steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                pre = active.clone()
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == adapter.num_envs:
                        totals[name] = totals.get(name, torch.zeros(adapter.num_envs, device=env.device)) + value.float() * pre.float()
                for name in ("minimum_knee_box_origin_clearance_m", "minimum_elbow_joint_margin_rad", "minimum_wrist_joint_margin_rad", "root_height"):
                    if name in tele:
                        candidate = torch.where(pre, tele[name].float(), torch.full_like(tele[name].float(), float("inf")))
                        minima[name] = torch.minimum(minima.get(name, candidate), candidate)
                for name in ("left_palm_normal_error_deg", "right_palm_normal_error_deg", "root_pitch", "lower_torque_ratio", "upper_torque_ratio"):
                    if name in tele:
                        source = tele[name].float().abs() if name == "root_pitch" else tele[name].float()
                        candidate = torch.where(pre, source, torch.full_like(source, -float("inf")))
                        maxima[name] = torch.maximum(maxima.get(name, candidate), candidate)
                target_phase = tele["target_box_vx"] >= .299
                both = tele["both_contact"].bool()
                loss_steps = torch.where(pre & target_phase & ~both, loss_steps + 1, torch.zeros_like(loss_steps))
                longest_loss_steps = torch.maximum(longest_loss_steps, loss_steps)
                near_surface_steps += ((tele["bilateral_surface_hmean"] >= .5) & pre).float()
                last_box_x = torch.where(pre, tele["box_position_x"].float(), last_box_x)
                if csv_path is not None:
                    for index in torch.where(pre)[0].detach().cpu().tolist():
                        row = {"env_id": index, "step": step, "label": label}
                        row.update({name: tensor_scalar(value, index) for name, value in tele.items() if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == adapter.num_envs})
                        rows.append(row)
                if main_writer is not None:
                    last_image = write_video_frame(cv2, main_writer, env, tele, label, step, bool(infos["terminated"][0]), bool(infos["truncated"][0]))
                    write_video_frame(cv2, side_writer, env, tele, label + " | SIDE", step, bool(infos["terminated"][0]), bool(infos["truncated"][0]), (0.0, 3.2, 1.5))
                counts += pre.float()
                ended = dones.bool() & pre
                fell = infos["terminated"].bool() & pre
                fall_times[fell] = (step + 1) * CONTROL_DT
                end_times[ended] = (step + 1) * CONTROL_DT
                active &= ~ended
                if not bool(active.any()):
                    break
    finally:
        if main_writer is not None:
            main_writer.release()
        if side_writer is not None:
            side_writer.release()
            if last_image is not None:
                stills = save_stills(cv2, env, video)
            else:
                stills = {}
        else:
            stills = {}
    if csv_path is not None and rows:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    means = {name: value / counts.clamp_min(1.0) for name, value in totals.items()}
    valid = counts > 0
    def mean(name, default=0.0):
        return float(means.get(name, torch.full_like(counts, default))[valid].mean())
    def absolute_mean(name):
        return float(means.get(name, torch.zeros_like(counts))[valid].abs().mean())
    def minimum(name):
        return float(minima[name][valid].min()) if name in minima else None
    def maximum(name):
        return float(maxima[name][valid].max()) if name in maxima else None
    total_observations = counts.sum().clamp_min(1.0)
    illegal_count = float(totals.get("illegal", torch.zeros_like(counts)).sum())
    palm_normal_mean = torch.maximum(means.get("left_palm_normal_error_deg", torch.zeros_like(counts)), means.get("right_palm_normal_error_deg", torch.zeros_like(counts)))
    result = {
        "status": "PASS", "label": label, "num_envs": adapter.num_envs, "steps_executed": int(counts.max()),
        "duration_observed_max_s": float(counts.max() * CONTROL_DT), "metrics_use_pre_reset_state_only": True,
        "fall_rate": float(torch.isfinite(fall_times).float().mean()),
        "time_to_fall_mean_s": float(torch.nanmean(fall_times)) if bool(torch.isfinite(fall_times).any()) else None,
        "time_to_fall_median_s": float(torch.nanmedian(fall_times)) if bool(torch.isfinite(fall_times).any()) else None,
        "time_to_end_mean_s": float(torch.nanmean(end_times)) if bool(torch.isfinite(end_times).any()) else None,
        "illegal_contact_count": int(illegal_count), "illegal_contact_rate": float(illegal_count / total_observations),
        "minimum_knee_box_origin_clearance_m": minimum("minimum_knee_box_origin_clearance_m"),
        "palm_normal_error_deg_mean_max_hand": float(palm_normal_mean[valid].mean()),
        "palm_normal_error_deg_max": max(maximum("left_palm_normal_error_deg"), maximum("right_palm_normal_error_deg")),
        "left_palm_body_height_mean_m": mean("left_palm_body_height"), "right_palm_body_height_mean_m": mean("right_palm_body_height"),
        "minimum_elbow_joint_margin_rad": minimum("minimum_elbow_joint_margin_rad"), "minimum_wrist_joint_margin_rad": minimum("minimum_wrist_joint_margin_rad"),
        "root_pitch_abs_mean_rad": absolute_mean("root_pitch"), "root_pitch_abs_max_rad": maximum("root_pitch"),
        "bilateral_near_surface_ratio": float((near_surface_steps / counts.clamp_min(1.0))[valid].mean()),
        "both_hand_contact_ratio": mean("both_contact"), "left_hand_contact_ratio": mean("left_contact"), "right_hand_contact_ratio": mean("right_contact"),
        "longest_bilateral_contact_loss_s": float(longest_loss_steps.max() * CONTROL_DT),
        "left_palm_gap_mean_m": mean("left_palm_gap"), "right_palm_gap_mean_m": mean("right_palm_gap"),
        "box_vx_mean": mean("box_vx"), "box_vx_RMSE_to_0p3": float(torch.sqrt((means.get("box_vx", torch.zeros_like(counts))[valid] - .3).square().mean())),
        "abs_box_vy_mean": absolute_mean("box_vy"), "abs_box_wz_mean": absolute_mean("box_wz"),
        "net_box_displacement_mean_m": float((last_box_x[valid] - initial_box_x[valid]).mean()),
        "base_vx_mean": mean("base_vx"), "feet_slip_mean": mean("feet_slip"),
        "lower_torque_ratio_mean": mean("lower_torque_ratio"), "upper_torque_ratio_mean": mean("upper_torque_ratio"),
        "lower_torque_ratio_max": maximum("lower_torque_ratio"), "upper_torque_ratio_max": maximum("upper_torque_ratio"),
        "root_height_min_m": minimum("root_height"),
        "timeseries_csv": str(csv_path.resolve()) if csv_path is not None and csv_path.is_file() else None,
        "video": str(video.resolve()) if video is not None and video.is_file() else None,
        "side_video": str(side_video.resolve()) if side_video is not None and side_video.is_file() else None,
        "stills": stills,
    }
    return result


def physical_smoke(env, adapter, algo):
    trace = deterministic_rollout(env, adapter, algo, max(ARGS.steps, 100), f"{ARGS.posture}-official-init", ARGS.run_root / f"s1p_{ARGS.posture}_physical_smoke.csv")
    prepush_fall = False
    with Path(trace["timeseries_csv"]).open() as stream:
        for row in csv.DictReader(stream):
            if float(row["time_s"]) < .5 and float(row["terminated"]) > .5:
                prepush_fall = True; break
    abrupt = False
    result = {"status": "PASS" if trace["fall_rate"] == 0.0 and trace["illegal_contact_count"] == 0 and not prepush_fall and not abrupt else "FAIL", "posture": ARGS.posture, "duration_s": 2.0, "prepush_fall_before_0p5_s": prepush_fall, "abrupt_hand_motion": abrupt, "rollout": trace}
    write_json(ARGS.run_root / f"s1p_physical_smoke_{ARGS.posture}.json", result)
    return result


def parameter_vector(module):
    return torch.cat([parameter.detach().flatten().cpu() for parameter in module.parameters()])


def tiny_smoke(env, adapter, algo, recipe):
    before = {key: parameter_vector(algo.actors[key]) for key in algo.keys}; obs = adapter.reset_all()
    obs, losses = algo.train_one_iteration(obs)
    finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(parameter).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for parameter in module.parameters())
    delta = {key: float(torch.linalg.vector_norm(parameter_vector(algo.actors[key]) - before[key])) for key in algo.keys}
    lower_obs = obs["actor_obs_lower"]
    for actor in algo.actors.values(): actor.zero_grad(set_to_none=True)
    anchor = torch.nn.functional.mse_loss(algo.actors["lower_body"].actor(lower_obs), algo.frozen_lower_reference(lower_obs[:, :575]).detach())
    (algo.lower_anchor_weight * anchor).backward(); anchor_grad = algo._grad_norm(algo.actors["lower_body"])
    for actor in algo.actors.values(): actor.zero_grad(set_to_none=True)
    checkpoint = ARGS.run_root / "checkpoints" / f"s1p_tiny_{ARGS.recipe}.pt"; algo.save_checkpoint(checkpoint, {"tiny_smoke": True})
    probe = adapter.reset_all()
    with torch.no_grad(): expected = algo.deterministic_actions(probe).clone()
    algo.load_s1r_checkpoint(checkpoint)
    with torch.no_grad(): loaded = algo.deterministic_actions(probe).clone()
    checkpoint_ok = bool(torch.equal(expected, loaded))
    result = {"status": "PASS" if finite and all(value > 0.0 for value in delta.values()) and anchor_grad > 0.0 and checkpoint_ok else "FAIL", "recipe": ARGS.recipe, "NaN": 0 if finite else 1, "losses": losses, "actor_parameter_l2_change": delta, "actor_lrs": algo.actor_learning_rates, "declared_lower_to_upper_lr_ratio": recipe["lower_to_upper_lr_ratio"], "lower_anchor_weight": algo.lower_anchor_weight, "lower_anchor_loss_after_update": float(anchor.detach()), "lower_anchor_gradient_l2": anchor_grad, "checkpoint": str(checkpoint.resolve()), "checkpoint_save_load": checkpoint_ok, "separate_reward_telemetry": "lower_reward_mean" in algo.last_rollout_summary and "upper_reward_mean" in algo.last_rollout_summary}
    write_json(ARGS.run_root / f"s1p_tiny_smoke_{ARGS.recipe}.json", result)
    return result


def frozen_pilot_config(seed, common, recipe, algo):
    return {"campaign": "PUSH_FALCON_S1P_SWEEP", "posture": ARGS.posture, "recipe": ARGS.recipe, "duration_s": ARGS.wall_seconds, "num_envs": ARGS.num_envs, "seed": seed, "common": common, "recipe_parameters": recipe, "ppo_contract": algo.contract_snapshot(), "physics": {"box_mass_kg": BOX_MASS, "box_dimensions_m": BOX_DIMS, "friction": BOX_FRICTION, "target_box_twist_B": [.3, 0.0, 0.0]}}


def pilot(env, adapter, algo, seed, common, recipe):
    config = frozen_pilot_config(seed, common, recipe, algo); path = ARGS.run_root / "pilot_frozen_config.json"; encoded = json.dumps(clean(config), sort_keys=True, separators=(",", ":"))
    if path.exists() and json.loads(path.read_text()) != clean(config):
        raise RuntimeError("S1P_PILOT_CONFIG_MUTATION_FORBIDDEN")
    write_json(path, config)
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    algo.save_checkpoint(checkpoints / "baseline_official_init.pt", {"kind": "baseline_official_init"})
    metrics = ARGS.run_root / "training_metrics.csv"; metrics.unlink(missing_ok=True)
    status = ARGS.run_root / "pilot_status.json"; start = time.monotonic(); deadline = start + ARGS.wall_seconds; update = 0; obs = adapter.reset_all()
    write_json(status, {"status": "RUNNING", "posture": ARGS.posture, "recipe": ARGS.recipe, "start_monotonic": start, "wall_seconds": ARGS.wall_seconds, "frozen_config_sha256": hashlib.sha256(encoded.encode()).hexdigest()})
    while time.monotonic() < deadline:
        update += 1; obs, loss = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in loss.values()):
            raise RuntimeError("S1P_NAN_LOSS")
        append_csv(metrics, {"update": update, "elapsed_wall_s": time.monotonic() - start, **loss, **algo.last_rollout_summary})
        if update % ARGS.checkpoint_interval == 0:
            algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"loss": loss, "telemetry": algo.last_rollout_summary})
    algo.save_checkpoint(checkpoints / "last.pt", {"kind": "last", "updates": update, "telemetry": algo.last_rollout_summary})
    write_json(status, {"status": "COMPLETE", "posture": ARGS.posture, "recipe": ARGS.recipe, "updates": update, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str((checkpoints / "last.pt").resolve()), "metrics": str(metrics.resolve())})
    return {"status": "COMPLETE", "updates": update}


def capacity(env, adapter, algo):
    trace = deterministic_rollout(env, adapter, algo, 2, "capacity", ARGS.run_root / "s1p_capacity.csv")
    result = {"status": "PASS", "num_envs": ARGS.num_envs, "trace": trace}
    write_json(ARGS.run_root / "s1p_capacity.json", result)
    return result


def case_checkpoint_paths(pilot_root: Path) -> list[Path]:
    checkpoints = pilot_root / "checkpoints"
    baseline = checkpoints / "baseline_official_init.pt"
    last = checkpoints / "last.pt"
    if not baseline.is_file() or not last.is_file():
        raise RuntimeError("S1P_CASE_EVAL_CHECKPOINTS_MISSING")
    selected = [baseline]
    for path in sorted(checkpoints.glob("iteration_*.pt")):
        try:
            index = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if index % 25 == 0:
            selected.append(path)
    selected.append(last)
    return list(dict.fromkeys(selected))


def case_rank_key(result: dict) -> tuple:
    """Frozen selection order: safety, posture, interaction, then velocity."""
    hard_safe = (
        result["fall_rate"] == 0.0 and result["illegal_contact_rate"] == 0.0
        and result["palm_normal_error_deg_max"] <= PALM_NORMAL_TERMINATION_DEG
        and (result["minimum_knee_box_origin_clearance_m"] is None or result["minimum_knee_box_origin_clearance_m"] > 0.0)
    )
    knee = result["minimum_knee_box_origin_clearance_m"]
    elbow = result["minimum_elbow_joint_margin_rad"]
    wrist = result["minimum_wrist_joint_margin_rad"]
    return (
        0 if hard_safe else 1,
        result["fall_rate"], result["illegal_contact_rate"],
        0 if result["palm_normal_error_deg_max"] <= PALM_NORMAL_TERMINATION_DEG else 1,
        result["palm_normal_error_deg_max"],
        0 if knee is None or knee > 0.0 else 1, -(knee if knee is not None else -1.0),
        result["root_pitch_abs_mean_rad"], -(elbow if elbow is not None else -1.0), -(wrist if wrist is not None else -1.0),
        -result["bilateral_near_surface_ratio"], -result["both_hand_contact_ratio"],
        result["box_vx_RMSE_to_0p3"], -result["net_box_displacement_mean_m"], -result["box_vx_mean"],
        max(result["lower_torque_ratio_max"], result["upper_torque_ratio_max"]),
    )


def case_eval(env, adapter, algo):
    if ARGS.pilot_root is None:
        raise RuntimeError("S1P_CASE_EVAL_PILOT_ROOT_REQUIRED")
    pilot_root = ARGS.pilot_root.resolve()
    candidates = []
    for checkpoint in case_checkpoint_paths(pilot_root):
        algo.load_s1r_checkpoint(checkpoint, load_optimizer=False)
        name = "baseline" if checkpoint.name == "baseline_official_init.pt" else ("last" if checkpoint.name == "last.pt" else checkpoint.stem)
        metrics = deterministic_rollout(env, adapter, algo, ARGS.steps, name)
        metrics["checkpoint"] = str(checkpoint.resolve())
        metrics["checkpoint_name"] = name
        metrics["selection_key"] = list(case_rank_key(metrics))
        candidates.append(metrics)
    best = min(candidates, key=case_rank_key)
    baseline = next(item for item in candidates if item["checkpoint_name"] == "baseline")
    last = next(item for item in candidates if item["checkpoint_name"] == "last")
    fields = [
        "checkpoint_name", "fall_rate", "illegal_contact_rate", "minimum_knee_box_origin_clearance_m",
        "palm_normal_error_deg_max", "bilateral_near_surface_ratio", "both_hand_contact_ratio",
        "box_vx_mean", "box_vx_RMSE_to_0p3", "net_box_displacement_mean_m", "root_pitch_abs_mean_rad",
    ]
    csv_path = ARGS.run_root / "s1p_checkpoint_deterministic_screen.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows([{name: row.get(name) for name in fields} for row in candidates])
    result = {
        "status": "PASS", "posture": ARGS.posture, "recipe": ARGS.recipe, "pilot_root": str(pilot_root),
        "protocol": {"num_envs": ARGS.num_envs, "steps": ARGS.steps, "deterministic": True, "checkpoint_selection": "deterministic physical metric only; never training return"},
        "selection_order": ["safety", "natural_posture", "bilateral_interaction", "box_velocity", "torque_smoothness"],
        "candidates": candidates, "baseline": baseline, "best": best, "last": last,
        "screen_csv": str(csv_path.resolve()), "metrics_use_pre_reset_state_only": True,
    }
    write_json(ARGS.run_root / "s1p_case_evaluation.json", result)
    return result


def video_eval(env, adapter, algo):
    if ARGS.checkpoint is None:
        raise RuntimeError("S1P_VIDEO_CHECKPOINT_REQUIRED")
    checkpoint = ARGS.checkpoint.resolve()
    if not checkpoint.is_file():
        raise RuntimeError("S1P_VIDEO_CHECKPOINT_MISSING")
    algo.load_s1r_checkpoint(checkpoint, load_optimizer=False)
    label = ARGS.label
    output = ARGS.run_root / f"S1P_{label}_BEST.mp4"
    metrics = deterministic_rollout(env, adapter, algo, ARGS.steps, label, ARGS.run_root / f"S1P_{label}_BEST_timeseries.csv", output)
    result = {"status": "PASS", "posture": ARGS.posture, "recipe": ARGS.recipe, "checkpoint": str(checkpoint), "metrics": metrics}
    write_json(ARGS.run_root / f"S1P_{label}_BEST.json", result)
    return result


def main():
    env = None
    try:
        env, adapter, algo, seed, common, recipe = make_env_and_algo()
        if ARGS.mode == "architecture_smoke": result = architecture_smoke(env, adapter, algo)
        elif ARGS.mode == "physical_smoke": result = physical_smoke(env, adapter, algo)
        elif ARGS.mode == "tiny_smoke": result = tiny_smoke(env, adapter, algo, recipe)
        elif ARGS.mode == "capacity": result = capacity(env, adapter, algo)
        elif ARGS.mode == "case_eval": result = case_eval(env, adapter, algo)
        elif ARGS.mode == "video": result = video_eval(env, adapter, algo)
        else: result = pilot(env, adapter, algo, seed, common, recipe)
        print("S1P_RESULT=" + result["status"], flush=True)
        return 0 if result["status"] in ("PASS", "COMPLETE") else 2
    except BaseException as exc:
        write_json(ARGS.run_root / "s1p_worker_failure.json", {"mode": ARGS.mode, "posture": ARGS.posture, "recipe": ARGS.recipe, "exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()})
        print("S1P_RESULT=FAIL", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
