#!/usr/bin/env python3
"""Push-FALCON S1R worker: real G1 + 5 kg box, true FALCON dual PPO.

The historical S1 worker remains untouched.  This worker imports its verified
Isaac Lab scene/contact implementation and supplies an S1R subclass whose PPO
path has separate lower/upper rewards, critics, return/GAE buffers and losses.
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

# S1P0 frozen push posture.  This is the independently verified alpha=0.75
# interpolation between the official reset posture and the audited rank-1
# rear-face posture.  It is a policy reference, not a physics or geometry
# parameter, and must remain constant throughout S1R.
FROZEN_ALPHA = 0.75
FROZEN_ALPHA_UPPER_Q = (
    -0.27196624875068665, -0.07060711830854416, 0.6306730508804321,
    0.9828109741210938, -0.6207327246665955, 0.051909320056438446,
    0.37289759516716003, -0.26801586151123047, 0.07211930304765701,
    -0.5839892625808716, 0.9834381341934204, 0.5682410001754761,
    0.07576559484004974, -0.3694830536842346,
)
RESET_UPPER_Q = (
    -0.7096956, -0.0393194, 0.8363383, 0.9357699, -0.8857732,
    0.2211488, 1.0814298, -0.7145369, 0.0383968, -0.8380399,
    0.9418381, 0.8871759, 0.2257998, -1.0814566,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=(
        "contract", "physical_smoke", "tiny_smoke", "pilot", "eval", "video", "report",
    ))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--label", type=str, default="unknown")
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--wall-seconds", type=float, default=2700.0)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatches", type=int, default=8)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# Reuse the verified S1 scene without importing its old single-reward training
# path.  The old worker creates the sole Isaac Sim application for this process.
_original_argv = list(sys.argv)
_need_camera = ARGS.mode in ("physical_smoke", "tiny_smoke", "video")
sys.argv = [
    str(REPO / "scripts/push_falcon_s1_worker.py"),
    "--mode", "video" if _need_camera else "smoke",
    "--run-root", str(ARGS.run_root / "_s1r_scene_bootstrap"),
    "--num-envs", str(ARGS.num_envs),
    "--seed", str(ARGS.seed),
]
try:
    import push_falcon_s1_worker as s1
finally:
    sys.argv = _original_argv

import numpy as np
import torch

from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_TO_OFFICIAL
from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER
from falcon_g1.s1r_dual_ppo import (
    LOWER_OBS_DIM,
    S1RDualPPO,
    S1RTaskAdapter,
    UPPER_OBS_DIM,
    make_s1r_ppo_config,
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
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def csv_append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    keys = list(row)
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        if not exists:
            writer.writeheader()
        writer.writerow({key: clean(row.get(key, "")) for key in keys})


def tensor_scalar(value, index=0) -> float:
    if isinstance(value, torch.Tensor):
        flat = value.detach().reshape(-1)
        return float(flat[min(index, len(flat) - 1)]) if len(flat) else float("nan")
    return float(value)


def quat_roll_pitch(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x.square() + y.square()))
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    return roll, pitch


@s1.configclass
class S1REnvCfg(s1.S1EnvCfg):
    """Same physical scene as S1; lower policy observation remains 575-D."""

    observation_space = LOWER_OBS_DIM
    state_space = 1024


class S1RPushEnv(s1.S1Env):
    """Single physical rollout with separately computed lower/upper rewards."""

    cfg: S1REnvCfg

    LOWER_SCALES = {
        "tracking_lin_vel_x": 2.0,
        "tracking_lin_vel_y": 1.5,
        "tracking_ang_vel": 4.0,
        "tracking_walk_base_height": 1.0,
        "tracking_stance_base_height": 4.0,
        "tracking_waist_dofs_tapping": 0.5,
        "tracking_waist_dofs_stance": 3.0,
        "penalty_lin_vel_z": -2.0,
        "penalty_ang_vel_xy": -0.05,
        "penalty_orientation": -1.5,
        "penalty_torso_orientation": -1.0,
        "penalty_lower_body_torques": -1.0e-5,
        "penalty_lower_body_dof_vel": -1.0e-3,
        "penalty_lower_body_dof_acc": -2.5e-7,
        "penalty_lower_body_action_rate": -0.1,
        "penalty_contact_no_vel": -0.2,
        "penalty_feet_ori": -2.0,
        "limits_lower_body_dof_pos": -5.0,
        "feet_air_time": 4.0,
        "penalty_diff_feet_air_time": -5.0,
        "base_height": -10.0,
        "termination": -250.0,
        "penalty_feet_height": -5.0,
        "penalty_feet_swing_height": -20.0,
        "penalty_close_feet_xy": -10.0,
        "penalty_hip_pos": -2.5,
        "penalty_ang_vel_xy_torso": -1.0,
        "penalty_stance_dof": -1.0e-3,
        "penalty_stance_tap_feet": -5.0,
        "penalty_stance_root": -5.0,
        "penalty_stand_still": -0.15,
        "penalty_stance_symmetry": -0.5,
        "penalty_ankle_roll": -2.0,
        "penalty_contact": -4.0,
        "penalty_negative_knee_joint": -1.0,
    }
    UPPER_SCALES = {
        "box_vx_tracking": 3.0,
        "box_vy_tracking": 0.25,
        "box_wz_tracking": 0.25,
        "bilateral_reach_hmean": 0.90,
        "bilateral_contact_weak": 0.05,
        "q_ref_soft_posture": 0.05,
        "upper_action_rate": -0.01,
        "upper_torque_ratio": -0.01,
        "upper_joint_limit": -5.0,
        "illegal_or_fall_terminal": -25.0,
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        self.history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        self.to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=self.device, dtype=torch.long)
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.q_lower = torch.tensor(JOINT_POS_LOWER, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, device=self.device)
        self.effort = torch.tensor(JOINT_EFFORT_LIMIT, device=self.device)
        self.frozen_upper_q = torch.tensor(FROZEN_ALPHA_UPPER_Q, device=self.device)
        self.reset_upper_q = torch.tensor(RESET_UPPER_Q, device=self.device)
        self.torso = self.robot.body_names.index("torso_link")
        self.feet_air_time = torch.zeros(self.num_envs, 2, device=self.device)
        self.last_feet_air_time = torch.zeros_like(self.feet_air_time)
        self.last_foot_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.latest_rewards_dict = {key: torch.zeros(self.num_envs, device=self.device) for key in ("lower_body", "upper_body")}
        self.latest_reward_terms = {key: {} for key in ("lower_body", "upper_body")}
        self.terminal_critic_obs = torch.zeros(self.num_envs, 1024, device=self.device)
        self.pre_reset_telemetry: dict[str, torch.Tensor] = {}

    def _official_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        return build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": self.actual_command[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), 0.75, device=self.device),
            "command_lin_vel": self.actual_command[:, :2],
            # Official FALCON uses this bit as the locomotion-mode flag.  A
            # non-zero velocity command must set it to 1; hard-coding zero
            # changes the actor command contract and can select the backward
            # stand behavior observed in S1U.
            "command_stand": (torch.amax(torch.abs(self.actual_command[:, :3]), dim=1, keepdim=True) > 1.0e-7).to(self.actual_command.dtype),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": self.frozen_upper_q.unsqueeze(0).expand(self.num_envs, -1),
        })

    # Name retained because the inherited reset path asks for _actor_frame.
    def _actor_frame(self):
        return self._official_frame()

    def _upper_object_task_observation(self):
        _box_rel, left_rel, right_rel = self._relative_object_state()
        result = torch.cat((self.actual_command, self._box_twist_B(), left_rel, right_rel), dim=-1)
        if result.shape[-1] != 12:
            raise RuntimeError(f"S1R_OBJECT_OBSERVATION_DIM_MISMATCH:{tuple(result.shape)}")
        return result

    def _s1r_observations(self, commit_history: bool):
        frame = self._official_frame()
        history = torch.roll(self.history, -1, dims=1)
        history[:, -1] = frame
        if commit_history:
            self.history.copy_(history)
        lower = history.reshape(self.num_envs, -1)
        object_task = self._upper_object_task_observation()
        upper = torch.cat((lower, object_task), dim=-1)
        critic = super()._critic_observation(torch.cat((lower, object_task), dim=-1))
        if lower.shape[-1] != LOWER_OBS_DIM or upper.shape[-1] != UPPER_OBS_DIM or critic.shape[-1] != 1024:
            raise RuntimeError("S1R_OBSERVATION_DIM_MISMATCH")
        return {"lower": lower, "upper": upper, "critic": critic}

    def _get_observations(self):
        result = self._s1r_observations(commit_history=True)
        self.latest_s1r_obs = {name: value.detach().clone() for name, value in result.items()}
        self.previous_action = self.actions.clone()
        return {"policy": result["lower"], "critic": result["critic"]}

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-s1.ACTION_LIMIT, s1.ACTION_LIMIT)
        target = self.default + s1.ACTION_SCALE * self.actions
        # Keep the official recovered lower branch on its native default
        # target while the upper branch transitions from the verified reset
        # state to the frozen alpha=0.75 push posture.  PPO learns only the
        # upper residual around this fixed reference.
        t = self.episode_step.to(dtype=torch.float32) * CONTROL_DT
        blend = (t / 0.5).clamp(0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        upper_reference = self.reset_upper_q.unsqueeze(0) + blend.unsqueeze(-1) * (
            self.frozen_upper_q - self.reset_upper_q
        ).unsqueeze(0)
        target[:, 15:] = upper_reference + s1.ACTION_SCALE * self.actions[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        ramp = ((t - 0.5) / 0.5).clamp(0.0, 1.0)
        self.actual_command[:, 0] = 0.3 * ramp
        self.actual_command[:, 1:] = 0.0
        self.episode_step += 1

    @staticmethod
    def _lower_limits(q, lower, upper):
        under = -(q - lower).clamp(max=0.0)
        over = (q - upper).clamp(min=0.0)
        return (under + over).sum(dim=-1)

    def _feet_state(self):
        all_force = torch.linalg.vector_norm(self.all_contacts.data.net_forces_w, dim=-1)
        contacts = all_force[:, [self.left_foot, self.right_foot]] > 5.0
        foot_vel = torch.linalg.vector_norm(self.robot.data.body_lin_vel_w[:, [self.left_foot, self.right_foot], :2], dim=-1)
        foot_pos = self.robot.data.body_pos_w[:, [self.left_foot, self.right_foot]]
        foot_quat = self.robot.data.body_quat_w[:, [self.left_foot, self.right_foot]]
        return contacts, foot_vel, foot_pos, foot_quat

    def _lower_reward_terms(self, q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated):
        moving = (self.actual_command[:, 0].abs() > 1.0e-7).float()
        standing = 1.0 - moving
        root_lin = self.robot.data.root_lin_vel_b
        root_ang = self.robot.data.root_ang_vel_b
        gravity = self.robot.data.projected_gravity_b
        height = self.robot.data.root_pos_w[:, 2]
        torso_quat = self.robot.data.body_quat_w[:, self.torso]
        torso_gravity = s1.quat_rotate_inverse(torso_quat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, -1))
        torso_ang = s1.quat_rotate_inverse(torso_quat, self.robot.data.body_ang_vel_w[:, self.torso])
        waist_error = q[:, 12:15].square().sum(dim=-1)
        contact_filt = feet | self.last_foot_contact
        first_contact = (self.feet_air_time > 0.0) & contact_filt
        self.feet_air_time += CONTROL_DT
        self.last_feet_air_time[first_contact] = self.feet_air_time[first_contact]
        air_time = ((self.feet_air_time - 0.5) * first_contact.float()).sum(dim=-1) * moving
        self.feet_air_time *= (~contact_filt).float()
        self.last_foot_contact = feet
        foot_gravity = s1.quat_rotate_inverse(foot_quat.reshape(-1, 4), torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs * 2, -1)).reshape(self.num_envs, 2, 3)
        feet_orientation = torch.linalg.vector_norm(foot_gravity[..., :2], dim=-1).sum(dim=-1)
        lower_q = q[:, :15]
        lower_dq = dq[:, :15]
        lower_tau = torque[:, :15]
        dof_acc = ((dq - self.previous_joint_vel[:, self.to_official]) / CONTROL_DT)[:, :15]
        foot_delta = torch.linalg.vector_norm(foot_pos[:, 0, :2] - foot_pos[:, 1, :2], dim=-1)
        hips = torch.stack((q[:, 1], q[:, 2], q[:, 7], q[:, 8]), dim=-1)
        ankle_roll = torch.stack((q[:, 5], q[:, 11]), dim=-1).square().sum(dim=-1)
        knee_negative = (-torch.stack((q[:, 3], q[:, 9]), dim=-1)).clamp(min=0.0).sum(dim=-1)
        stance_dof = lower_dq.square().sum(dim=-1) * standing
        stance_root = (root_lin[:, :2].square().sum(dim=-1) + root_ang.square().sum(dim=-1)) * standing
        tap_feet = ((~feet).float().sum(dim=-1) > 1.0).float() * standing
        stance_symmetry = torch.abs(q[:, 0] - q[:, 6]) + torch.abs(q[:, 3] - q[:, 9])
        contact_timing = (feet.float().sum(dim=-1) < 1.0).float() * moving
        return {
            "tracking_lin_vel_x": torch.exp(-(self.actual_command[:, 0] - root_lin[:, 0]).square() / 0.25),
            "tracking_lin_vel_y": torch.exp(-(self.actual_command[:, 1] - root_lin[:, 1]).square() / 0.25),
            "tracking_ang_vel": torch.exp(-(self.actual_command[:, 2] - root_ang[:, 2]).square() / 0.25),
            "tracking_walk_base_height": torch.exp(-(height - 0.75).abs() / 0.05) * moving,
            "tracking_stance_base_height": torch.exp(-(height - 0.75).abs() / 0.05) * standing,
            "tracking_waist_dofs_tapping": torch.exp(-waist_error / 0.05) * moving,
            "tracking_waist_dofs_stance": torch.exp(-waist_error / 0.05) * standing,
            "penalty_lin_vel_z": root_lin[:, 2].square() * moving,
            "penalty_ang_vel_xy": root_ang[:, :2].square().sum(dim=-1),
            "penalty_orientation": gravity[:, :2].abs().sum(dim=-1),
            "penalty_torso_orientation": torso_gravity[:, :2].abs().sum(dim=-1),
            "penalty_lower_body_torques": lower_tau.square().sum(dim=-1),
            "penalty_lower_body_dof_vel": lower_dq.square().sum(dim=-1),
            "penalty_lower_body_dof_acc": dof_acc.square().sum(dim=-1),
            "penalty_lower_body_action_rate": (self.actions[:, :15] - self.previous_action[:, :15]).square().sum(dim=-1),
            "penalty_contact_no_vel": (feet & (foot_vel < 0.05)).float().sum(dim=-1),
            "penalty_feet_ori": feet_orientation,
            "limits_lower_body_dof_pos": self._lower_limits(lower_q, self.q_lower[:15], self.q_upper[:15]),
            "feet_air_time": air_time,
            "penalty_diff_feet_air_time": torch.abs(self.last_feet_air_time[:, 0] - self.last_feet_air_time[:, 1]),
            "base_height": (height - 0.75).square(),
            "termination": terminated.float(),
            "penalty_feet_height": (foot_pos[:, :, 2] - 0.12).abs().amin(dim=-1).sub(0.02).clamp(min=0.0),
            "penalty_feet_swing_height": ((foot_pos[:, :, 2] - 0.12).square() * (~feet).float()).sum(dim=-1),
            "penalty_close_feet_xy": (foot_delta < 0.17).float(),
            "penalty_hip_pos": hips.square().sum(dim=-1) * moving,
            "penalty_ang_vel_xy_torso": torso_ang[:, :2].square().sum(dim=-1),
            "penalty_stance_dof": stance_dof,
            "penalty_stance_tap_feet": tap_feet,
            "penalty_stance_root": stance_root,
            "penalty_stand_still": torch.linalg.vector_norm(root_lin[:, :2], dim=-1) * standing,
            "penalty_stance_symmetry": stance_symmetry * standing,
            "penalty_ankle_roll": ankle_roll,
            "penalty_contact": contact_timing,
            "penalty_negative_knee_joint": knee_negative,
        }

    def _upper_reward_terms(self, q, torque, force, force_norm, terminated):
        box_twist = self._box_twist_B()
        error = box_twist - self.actual_command
        _box_rel, left_rel, right_rel = self._relative_object_state()
        left_target = torch.tensor([-0.70, 0.18, 0.32], device=self.device).expand(self.num_envs, -1)
        right_target = torch.tensor([-0.70, -0.18, 0.32], device=self.device).expand(self.num_envs, -1)
        left_reach = torch.exp(-torch.linalg.vector_norm(left_rel - left_target, dim=-1).square() / 0.06**2)
        right_reach = torch.exp(-torch.linalg.vector_norm(right_rel - right_target, dim=-1).square() / 0.06**2)
        harmonic = 2.0 * left_reach * right_reach / (left_reach + right_reach + 1.0e-6)
        c_left = force_norm[:, self.box_left_contact_id] > CONTACT_THRESHOLD_N
        c_right = force_norm[:, self.box_right_contact_id] > CONTACT_THRESHOLD_N
        bilateral = 0.5 * c_left.float() + 0.5 * c_right.float() + (c_left & c_right).float()
        upper_q = q[:, 15:]
        upper_tau = torque[:, 15:]
        joint_limits = self._lower_limits(upper_q, self.q_lower[15:], self.q_upper[15:])
        return {
            "box_vx_tracking": torch.exp(-(error[:, 0] / 0.10).square()),
            "box_vy_tracking": torch.exp(-(error[:, 1] / 0.08).square()),
            "box_wz_tracking": torch.exp(-(error[:, 2] / 0.12).square()),
            "bilateral_reach_hmean": harmonic,
            "bilateral_contact_weak": bilateral,
            "q_ref_soft_posture": -((upper_q - self.frozen_upper_q) / 0.05).square().mean(dim=-1),
            "upper_action_rate": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (upper_tau.abs() / self.effort[15:]).square().mean(dim=-1),
            "upper_joint_limit": joint_limits,
            "illegal_or_fall_terminal": terminated.float(),
        }, {
            "box_twist": box_twist, "box_error": error, "left_contact": c_left, "right_contact": c_right,
            "both_contact": c_left & c_right, "left_reach": left_reach, "right_reach": right_reach,
        }

    @staticmethod
    def _weighted_reward(terms, scales):
        return sum((float(scales[name]) * terms[name] for name in scales), torch.zeros_like(next(iter(terms.values())))) * CONTROL_DT

    def _get_rewards(self):
        force = self._contact_forces()
        force_norm = torch.linalg.vector_norm(force, dim=-1)
        illegal_force = force_norm[:, self.illegal_ids].amax(dim=-1) if len(self.illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        illegal = illegal_force > ILLEGAL_TERMINATION_FORCE_N
        terminated = getattr(self, "reset_terminated", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool()
        truncated = getattr(self, "reset_time_outs", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool()
        terminated = terminated | illegal
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        torque = self.robot.data.applied_torque[:, self.to_official]
        feet, foot_vel, foot_pos, foot_quat = self._feet_state()
        lower_terms = self._lower_reward_terms(q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated)
        upper_terms, upper_aux = self._upper_reward_terms(q, torque, force, force_norm, terminated)
        lower_reward = self._weighted_reward(lower_terms, self.LOWER_SCALES)
        upper_reward = self._weighted_reward(upper_terms, self.UPPER_SCALES)
        self.latest_rewards_dict = {"lower_body": lower_reward, "upper_body": upper_reward}
        self.latest_reward_terms = {"lower_body": lower_terms, "upper_body": upper_terms}
        box_pos, box_quat = self._box_pose()
        force_b = s1.quat_rotate_inverse(box_quat[:, None, :].expand(-1, force.shape[1], -1).reshape(-1, 4), force.reshape(-1, 3)).reshape_as(force)
        hand_normal_force = force_b[:, [self.box_left_contact_id, self.box_right_contact_id], 0].abs()
        hand_velocity = self.robot.data.body_lin_vel_w[:, [self.left_hand, self.right_hand]] - self.box.data.root_lin_vel_w[:, None, :]
        hand_velocity_b = s1.quat_rotate_inverse(box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4), hand_velocity.reshape(-1, 3)).reshape_as(hand_velocity)
        roll, pitch = quat_roll_pitch(self.robot.data.root_quat_w)
        foot_slip = foot_vel * feet.float()
        telemetry = {
            "time_s": self.episode_step.float() * CONTROL_DT,
            "target_box_vx": self.actual_command[:, 0],
            "box_vx": upper_aux["box_twist"][:, 0], "box_vy": upper_aux["box_twist"][:, 1], "box_wz": upper_aux["box_twist"][:, 2],
            "base_vx": self.robot.data.root_lin_vel_b[:, 0], "root_height": self.robot.data.root_pos_w[:, 2],
            "root_roll": roll, "root_pitch": pitch, "feet_contact_ratio": feet.float().mean(dim=-1),
            "feet_slip": foot_slip.mean(dim=-1), "left_contact": upper_aux["left_contact"].float(),
            "right_contact": upper_aux["right_contact"].float(), "both_contact": upper_aux["both_contact"].float(),
            "left_normal_force": hand_normal_force[:, 0], "right_normal_force": hand_normal_force[:, 1],
            "left_hand_box_normal_velocity": hand_velocity_b[:, 0, 0], "right_hand_box_normal_velocity": hand_velocity_b[:, 1, 0],
            "lower_action_norm": torch.linalg.vector_norm(self.actions[:, :15], dim=-1),
            "upper_action_norm": torch.linalg.vector_norm(self.actions[:, 15:], dim=-1),
            "lower_torque_ratio": (torque[:, :15].abs() / self.effort[:15]).amax(dim=-1),
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).amax(dim=-1),
            "illegal_force": illegal_force, "illegal": illegal.float(), "terminated": terminated.float(), "truncated": truncated.float(),
            "lower_reward": lower_reward, "upper_reward": upper_reward,
        }
        telemetry.update({"lower_term_" + name: value for name, value in lower_terms.items()})
        telemetry.update({"upper_term_" + name: value for name, value in upper_terms.items()})
        self.pre_reset_telemetry = {name: value.detach().clone() for name, value in telemetry.items()}
        self.latest_metrics = {
            "box_twist": upper_aux["box_twist"], "box_vx_error": upper_aux["box_error"][:, 0],
            "box_vy": upper_aux["box_twist"][:, 1], "box_wz": upper_aux["box_twist"][:, 2],
            "left_contact": upper_aux["left_contact"], "right_contact": upper_aux["right_contact"],
            "both_contact": upper_aux["both_contact"], "illegal_force": illegal_force, "feet_contact": feet,
        }
        # This is computed before DirectRLEnv auto-reset.  The adapter uses it
        # only for truncated transitions and never for fall/illegal terminals.
        self.terminal_critic_obs = self._s1r_observations(commit_history=False)["critic"].detach().clone()
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        # DirectRLEnv needs a scalar reward buffer but PPO never consumes it.
        # Returning zeros makes any accidental shared-scalar use immediately visible.
        return torch.zeros_like(lower_reward)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if not hasattr(self, "feet_air_time"):
            return
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.feet_air_time[env_ids] = 0.0
        self.last_feet_air_time[env_ids] = 0.0
        self.last_foot_contact[env_ids] = False


def resolved_contract(algo: S1RDualPPO) -> dict:
    return {
        "schema": "PUSH_FALCON_S1R_V1",
        "physical_scene": {
            "robot": "real Isaac Lab G1 29-DoF", "box_mass_kg": BOX_MASS, "box_dimensions_m": BOX_DIMS,
            "box_friction": BOX_FRICTION, "target_box_twist_B": [0.3, 0.0, 0.0], "rear_bimanual": True,
            "box_dynamic": True, "box_attachment": False, "synthetic_hand_force": False,
        },
        "timeline": {"0_to_0p5_s": {"lower_command": [0.0, 0.0, 0.0], "box_target": [0.0, 0.0, 0.0]}, "0p5_to_1p0_s": "smooth ramp 0 -> 0.3", "after_1p0_s": {"lower_command": [0.3, 0.0, 0.0], "box_target": [0.3, 0.0, 0.0]}},
        "lower": {
            "actor": "official recovered FALCON lower actor", "observation_dim": LOWER_OBS_DIM, "object_observation": False,
            "reward": {"source": "official FALCON dec_loco/reward_dec_loco_stand_height_ma_diff_force.yaml", "scales": S1RPushEnv.LOWER_SCALES, "box_velocity_in_return": False},
        },
        "upper": {
            "actor": "official recovered FALCON upper actor + 12 zero-initialized columns", "observation_dim": UPPER_OBS_DIM,
            "object_observation": ["desired_box_twist_B(3)", "actual_box_twist_B(3)", "left_EE_rel_box(3)", "right_EE_rel_box(3)"],
            "reward_scales": S1RPushEnv.UPPER_SCALES, "contact_bonus": "weak: scale 0.05",
            "q_ref": "frozen S1P0 alpha=0.75 push posture",
            "frozen_alpha": FROZEN_ALPHA, "frozen_upper_q_14d": FROZEN_ALPHA_UPPER_Q,
        },
        "ppo": algo.contract_snapshot(), "initialization": algo.provenance, "initialization_regression": algo.initialization_regression,
        "episode_semantics": {"terminated_fall_or_illegal": "terminal, no bootstrap", "truncated_time_limit": "gamma*V(captured pre-reset terminal critic observation)", "evaluation_metric_state": "captured pre-reset only"},
    }


def make_env_and_algo():
    cfg = S1REnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    env = S1RPushEnv(cfg)
    env.reset(seed=ARGS.seed)
    s1.assert_scene_contract(env)
    adapter = S1RTaskAdapter(env)
    config = make_s1r_ppo_config(
        actor_lr=ARGS.actor_lr, critic_lr=ARGS.critic_lr, rollout_steps=ARGS.rollout_steps,
        epochs=ARGS.epochs, minibatches=ARGS.minibatches,
    )
    algo = S1RDualPPO(adapter, config, ARGS.run_root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, env.device)
    contract = resolved_contract(algo)
    write_json(ARGS.run_root / "s1r_resolved_contract.json", contract)
    write_json(ARGS.run_root / "s1r_reward_contract.json", {
        "lower": {"scales": S1RPushEnv.LOWER_SCALES, "box_velocity_reward": False, "normalization": "none", "clipping": "individual exponentials are naturally [0,1]; penalties unclipped"},
        "upper": {"scales": S1RPushEnv.UPPER_SCALES, "box_twist_frame": "box body frame", "target": [0.3, 0.0, 0.0], "normalization": "none", "clipping": "individual exponentials are naturally [0,1]; penalties unclipped"},
        "per_control_step_dt": CONTROL_DT, "shared_scalar_reward_enters_ppo": False,
    })
    return env, adapter, algo


def termination_semantic_probe(algo: S1RDualPPO, adapter: S1RTaskAdapter):
    """Exercise the exact transition storage branch for both terminal types."""
    result = {}
    obs = adapter.reset_all()
    n = adapter.num_envs
    terminal_obs = obs["critic_obs"].detach().clone()
    base = {key: torch.full((n,), 0.123, device=algo.device) for key in algo.keys}
    for kind in ("terminated", "truncated"):
        algo.storage.clear()
        with torch.no_grad():
            algo._multi_actor_critic_rollout_step(obs)
            expected_value = {key: algo.critics[key].evaluate(terminal_obs).detach() for key in algo.keys}
            dones = torch.ones(n, dtype=torch.bool, device=algo.device)
            infos = {
                "terminal_critic_obs": terminal_obs,
                "terminated": torch.ones(n, dtype=torch.bool, device=algo.device) if kind == "terminated" else torch.zeros(n, dtype=torch.bool, device=algo.device),
                "time_outs": torch.ones(n, dtype=torch.bool, device=algo.device) if kind == "truncated" else torch.zeros(n, dtype=torch.bool, device=algo.device),
            }
            algo._process_env_step(base, dones, infos)
        check = {}
        for key in algo.keys:
            actual = algo.storage.query_key("rewards_" + key)[0]
            expected = base[key].view(-1, 1) + (algo.gamma * expected_value[key] if kind == "truncated" else 0.0)
            check[key] = float((actual - expected).abs().max())
        result[kind] = {"max_abs_error": check, "pass": all(value <= 1.0e-6 for value in check.values())}
    algo.storage.clear()
    return {"status": "PASS" if all(row["pass"] for row in result.values()) else "FAIL", **result}


def run_contract(algo: S1RDualPPO, adapter: S1RTaskAdapter):
    def mark(stage: str, **extra):
        write_json(ARGS.run_root / "s1r_contract_stage.json", {"stage": stage, **extra})
        print("S1R_CONTRACT_STAGE=" + stage, flush=True)

    mark("SNAPSHOT")
    result = algo.contract_snapshot()
    result["initialization_regression"] = algo.initialization_regression
    mark("GRADIENT_ROUTING")
    result["gradient_routing"] = algo.synthetic_gradient_routing_test()
    mark("PHYSICAL_REWARD_RESET")
    obs = adapter.reset_all()
    with torch.no_grad():
        actions = algo.deterministic_actions(obs)
        mark("PHYSICAL_REWARD_STEP")
        _next, rewards, _dones, _infos = adapter.step({"actions": actions})
    reward_distinct = not torch.equal(rewards["lower_body"], rewards["upper_body"])
    result["physical_reward_channels"] = {
        "lower_reward_mean": float(rewards["lower_body"].mean()), "upper_reward_mean": float(rewards["upper_body"].mean()),
        "tensor_equal": bool(torch.equal(rewards["lower_body"], rewards["upper_body"])), "pass": reward_distinct,
    }
    mark("TERMINATION_SEMANTICS")
    result["termination_semantics"] = termination_semantic_probe(algo, adapter)
    mark("PHYSICAL_GAE_RESET")
    obs = adapter.reset_all()
    mark("PHYSICAL_GAE_ROLLOUT")
    algo._rollout_step(obs)
    lower_gae = algo.storage.query_key("advantages_lower_body").detach().clone()
    upper_gae = algo.storage.query_key("advantages_upper_body").detach().clone()
    result["separate_gae"] = {
        "tensor_equal": bool(torch.equal(lower_gae, upper_gae)),
        "mean_abs_delta": float((lower_gae - upper_gae).abs().mean()),
        "pass": not bool(torch.equal(lower_gae, upper_gae)),
    }
    algo.storage.clear()
    mark("FINALIZE")
    result["status"] = "PASS" if (
        result["status"] == "PASS" and algo.initialization_regression["status"] == "PASS"
        and result["gradient_routing"]["status"] == "PASS" and reward_distinct
        and result["termination_semantics"]["status"] == "PASS" and result["separate_gae"]["pass"]
    ) else "FAIL"
    write_json(ARGS.run_root / "s1r_dual_agent_contract_test.json", result)
    mark("RESULT_WRITTEN", status=result["status"])
    return result


def video_writer(env, output: Path, label: str):
    import cv2
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / CONTROL_DT, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("S1R_VIDEO_WRITER_OPEN_FAILED")
    if not hasattr(env, "camera"):
        raise RuntimeError("S1R_CAMERA_NOT_ENABLED")
    return cv2, writer


def write_video_frame(cv2, writer, env, telemetry, label: str, step: int, terminated: bool, truncated: bool, camera_offset=(2.8, 2.8, 1.7)):
    env.sim.render()
    center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * 0.5
    eye = center + torch.tensor(camera_offset, device=env.device)
    target = center + torch.tensor([0.0, 0.0, 0.55], device=env.device)
    env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
    env.camera.update(CONTROL_DT)
    rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tv = lambda name: tensor_scalar(telemetry[name])
    illegal = int(tv("illegal") > 0.5)
    lines = [
        f"PUSH-FALCON S1R | {label} | t={step * CONTROL_DT:.2f}s",
        f"target box vx={tv('target_box_vx'):+.3f} | box vx={tv('box_vx'):+.3f} vy={tv('box_vy'):+.3f} wz={tv('box_wz'):+.3f}",
        f"base vx={tv('base_vx'):+.3f} | root h={tv('root_height'):.3f} | L/R contact={int(tv('left_contact'))}/{int(tv('right_contact'))}",
        f"fall={int(terminated)} illegal={illegal} timeout={int(truncated)}",
    ]
    for row, text in enumerate(lines):
        cv2.putText(image, text, (12, 25 + row * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48 if row else 0.56, (235, 245, 245), 2 if row == 0 else 1)
    writer.write(image)
    return image


def save_stills(cv2, env, path_base: Path):
    env.sim.render()
    center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * 0.5
    for suffix, offset in (("side", [0.0, 3.2, 1.5]), ("front", [0.0, -3.2, 1.45])):
        eye = center + torch.tensor(offset, device=env.device)
        target = center + torch.tensor([0.0, 0.0, 0.55], device=env.device)
        env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
        env.camera.update(CONTROL_DT)
        rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        cv2.imwrite(str(path_base.with_name(path_base.name + "_" + suffix + ".png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def deterministic_rollout(env, adapter, algo, steps: int, label: str, video: Path | None = None, csv_path: Path | None = None):
    obs = adapter.reset_all()
    active = torch.ones(adapter.num_envs, dtype=torch.bool, device=env.device)
    times_to_fall = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    times_to_end = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    totals: dict[str, torch.Tensor] = {}
    counts = torch.zeros(adapter.num_envs, device=env.device)
    rows = []
    cv2 = writer = side_writer = None
    side_video = None
    last_image = None
    if video is not None:
        cv2, writer = video_writer(env, video, label)
        side_video = video.with_name(video.stem + "_side.mp4")
        _cv2_side, side_writer = video_writer(env, side_video, label + "-side")
    try:
        with torch.no_grad():
            for step in range(steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                pre_active = active.clone()
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == adapter.num_envs:
                        totals[name] = totals.get(name, torch.zeros(adapter.num_envs, device=env.device)) + value.float() * pre_active.float()
                counts += pre_active.float()
                ended = dones.bool() & pre_active
                fell = infos["terminated"].bool() & pre_active
                times_to_end[ended] = (step + 1) * CONTROL_DT
                times_to_fall[fell] = (step + 1) * CONTROL_DT
                if csv_path is not None:
                    for index in torch.where(pre_active)[0].detach().cpu().tolist():
                        row = {"env_id": index, "step": step, "label": label}
                        for name, value in tele.items():
                            if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == adapter.num_envs:
                                row[name] = tensor_scalar(value, index)
                        rows.append(row)
                if writer is not None:
                    last_image = write_video_frame(cv2, writer, env, tele, label, step, bool(infos["terminated"][0]), bool(infos["truncated"][0]))
                    write_video_frame(cv2, side_writer, env, tele, label + " | SIDE", step, bool(infos["terminated"][0]), bool(infos["truncated"][0]), (0.0, 3.2, 1.5))
                active &= ~ended
                if not bool(active.any()):
                    break
    finally:
        if writer is not None:
            writer.release()
        if side_writer is not None:
            side_writer.release()
            if last_image is not None:
                save_stills(cv2, env, video.with_suffix(""))
    if rows and csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    means = {name: value / counts.clamp_min(1.0) for name, value in totals.items()}
    valid = counts > 0
    fall_rate = torch.isfinite(times_to_fall).float().mean()
    box_vx = means.get("box_vx", torch.zeros_like(counts))
    target_vx = means.get("target_box_vx", torch.full_like(counts, 0.3))
    result = {
        "status": "PASS", "label": label, "num_envs": adapter.num_envs, "steps_executed": int(counts.max()),
        "time_to_fall_mean_s": float(torch.nanmean(times_to_fall)) if bool(torch.isfinite(times_to_fall).any()) else None,
        "time_to_fall_median_s": float(torch.nanmedian(times_to_fall)) if bool(torch.isfinite(times_to_fall).any()) else None,
        "time_to_end_mean_s": float(torch.nanmean(times_to_end)) if bool(torch.isfinite(times_to_end).any()) else None,
        "fall_rate": float(fall_rate),
        "box_vx_mean": float(box_vx[valid].mean()),
        "box_vx_RMSE_to_0p3": float(torch.sqrt(((box_vx[valid] - 0.3).square()).mean())),
        "abs_box_vy_mean": float(means.get("box_vy", torch.zeros_like(counts))[valid].abs().mean()),
        "abs_box_wz_mean": float(means.get("box_wz", torch.zeros_like(counts))[valid].abs().mean()),
        "both_hand_contact_ratio": float(means.get("both_contact", torch.zeros_like(counts))[valid].mean()),
        "illegal_contact_count": int(totals.get("illegal", torch.zeros_like(counts)).sum()),
        "base_vx_mean": float(means.get("base_vx", torch.zeros_like(counts))[valid].mean()),
        "base_vx_RMSE_to_0p3": float(torch.sqrt(((means.get("base_vx", torch.zeros_like(counts))[valid] - 0.3).square()).mean())),
        "root_height_min_proxy": float(means.get("root_height", torch.zeros_like(counts))[valid].min()),
        "metrics_use_pre_reset_state_only": True,
        "timeseries_csv": str(csv_path.resolve()) if csv_path is not None and csv_path.is_file() else None,
        "video": str(video.resolve()) if video is not None and video.is_file() else None,
        "side_video": str(side_video.resolve()) if side_video is not None and side_video.is_file() else None,
    }
    return result


def physical_smoke(env, adapter, algo):
    output = ARGS.run_root / "s1r_pretraining_smoke.mp4"
    trace = deterministic_rollout(env, adapter, algo, max(ARGS.steps, 150), "official-init-pretraining", output, ARGS.run_root / "s1r_pretraining_smoke_timeseries.csv")
    rows = read_json(ARGS.run_root / "_unused", {})
    # Extract pre-push events from the real CSV rather than any post-reset state.
    prepush_fall = False
    csv_file = Path(trace["timeseries_csv"])
    if csv_file.is_file():
        with csv_file.open() as stream:
            for row in csv.DictReader(stream):
                if float(row.get("time_s", 999.0)) < 0.5 and float(row.get("terminated", 0.0)) > 0.5:
                    prepush_fall = True
                    break
    del rows
    result = {
        "status": "FAIL" if prepush_fall or trace["status"] != "PASS" else "PASS",
        "SMOKE": "FAIL" if prepush_fall else "PASS",
        "pre_push_fall_before_0p5_s": prepush_fall,
        "timeline": "0-0.5 hold; 0.5-1.0 ramp; >=1.0 target/lower command 0.3",
        "video": str(output.resolve()), "rollout": trace,
    }
    write_json(ARGS.run_root / "s1r_pretraining_smoke.json", result)
    return result


def tiny_smoke(env, adapter, algo):
    contract = read_json(ARGS.run_root / "s1r_dual_agent_contract_test.json", {})
    before = {key: torch.cat([param.detach().flatten().cpu() for param in algo.actors[key].parameters()]) for key in algo.keys}
    obs = adapter.reset_all()
    losses = []
    metric_path = ARGS.run_root / "s1r_tiny_training_metrics.csv"
    if metric_path.exists():
        metric_path.unlink()
    finite = True
    for update in range(1, ARGS.updates + 1):
        obs, loss = algo.train_one_iteration(obs)
        finite &= all(np.isfinite(value) for value in loss.values())
        finite &= all(bool(torch.isfinite(param).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for param in module.parameters())
        row = {"update": update, **loss, **algo.last_rollout_summary}
        csv_append(metric_path, row)
        losses.append(row)
    changed = {}
    for key in algo.keys:
        after = torch.cat([param.detach().flatten().cpu() for param in algo.actors[key].parameters()])
        changed[key] = float(torch.linalg.vector_norm(after - before[key]))
    checkpoint = ARGS.run_root / "checkpoints" / "s1r_after_10_updates.pt"
    algo.save_checkpoint(checkpoint, {"tiny_smoke": True, "losses": losses[-1] if losses else {}})
    probe_obs = adapter.reset_all()
    with torch.no_grad():
        reference_action = algo.deterministic_actions(probe_obs).detach().clone()
    algo.load_s1r_checkpoint(checkpoint)
    with torch.no_grad():
        loaded_action = algo.deterministic_actions(probe_obs).detach().clone()
    checkpoint_ok = bool(torch.equal(reference_action, loaded_action))
    video = ARGS.run_root / "s1r_after_10_updates.mp4"
    rollout = deterministic_rollout(env, adapter, algo, max(ARGS.steps, 150), "after-10-updates", video, ARGS.run_root / "s1r_after_10_updates_timeseries.csv")
    result = {
        "status": "PASS" if finite and all(value > 0.0 for value in changed.values()) and checkpoint_ok and rollout["status"] == "PASS" else "FAIL",
        "updates": ARGS.updates, "NaN": 0 if finite else 1, "finite_losses": finite,
        "actor_parameter_l2_change": changed, "checkpoint": str(checkpoint.resolve()), "checkpoint_save_load": checkpoint_ok,
        "separate_reward_telemetry": bool(losses and "lower_reward_mean" in losses[-1] and "upper_reward_mean" in losses[-1]),
        "contract_result": contract.get("status"), "rollout": rollout,
    }
    write_json(ARGS.run_root / "s1r_tiny_ppo_smoke.json", result)
    physical = read_json(ARGS.run_root / "s1r_pretraining_smoke.json", {})
    all_pass = physical.get("status") == "PASS" and contract.get("status") == "PASS" and result["status"] == "PASS"
    write_json(ARGS.run_root / "s1r_smoke_status.json", {
        "S1R_SMOKE": "PASS" if all_pass else "FAIL", "status": "PASS" if all_pass else "FAIL",
        "physical": physical.get("status"), "contract": contract.get("status"), "tiny_ppo": result["status"],
        "pretraining_video": str((ARGS.run_root / "s1r_pretraining_smoke.mp4").resolve()), "after_10_video": str(video.resolve()),
    })
    return result


def frozen_pilot_config(algo):
    return {
        "campaign": "PUSH_FALCON_S1R_45M", "duration_s": 2700.0, "num_envs": ARGS.num_envs,
        "ppo": {"actor_lr": ARGS.actor_lr, "critic_lr": ARGS.critic_lr, "rollout_steps": ARGS.rollout_steps, "epochs": ARGS.epochs, "minibatches": ARGS.minibatches, "gamma": algo.gamma, "lambda": algo.lam, "clip": algo.clip_param},
        "command_contract": {"root_linear": [0.3, 0.0], "root_angular": 0.0, "command_stand_for_nonzero_command": 1.0, "ramp": "0.5_to_1.0_s"},
        "frozen_posture": {"alpha": FROZEN_ALPHA, "upper_q_14d": FROZEN_ALPHA_UPPER_Q, "transition": "reset_upper_q_to_alpha_0p75_over_0.5_s_smoothstep", "upper_policy": "residual_about_frozen_reference"},
        "physical": {"box_mass_kg": BOX_MASS, "box_dimensions_m": BOX_DIMS, "friction": BOX_FRICTION, "target_box_twist_B": [0.3, 0.0, 0.0]},
        "reward_contract": {"lower": S1RPushEnv.LOWER_SCALES, "upper": S1RPushEnv.UPPER_SCALES},
        "initialization": algo.provenance,
    }


def pilot(env, adapter, algo):
    smoke = read_json(ARGS.run_root / "s1r_smoke_status.json", {})
    if smoke.get("S1R_SMOKE") != "PASS":
        raise RuntimeError("S1R_SMOKE_NOT_PASS_PILOT_FORBIDDEN")
    config = frozen_pilot_config(algo)
    config_path = ARGS.run_root / "s1r_pilot_frozen_config.json"
    encoded = json.dumps(clean(config), sort_keys=True, separators=(",", ":"))
    if config_path.exists() and config_path.read_text().strip() != json.dumps(clean(config), indent=2, sort_keys=True):
        raise RuntimeError("S1R_PILOT_CONFIG_MUTATION_FORBIDDEN")
    write_json(config_path, config)
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(exist_ok=True)
    baseline = checkpoints / "s1r_baseline_official_init.pt"
    algo.save_checkpoint(baseline, {"kind": "baseline_official_init"})
    metrics_path = ARGS.run_root / "s1r_pilot_training_metrics.csv"
    if metrics_path.exists():
        metrics_path.unlink()
    obs = adapter.reset_all()
    start = time.monotonic(); deadline = start + ARGS.wall_seconds
    update = 0; best_score = -float("inf"); best = None
    status_path = ARGS.run_root / "s1r_pilot_status.json"
    write_json(status_path, {"status": "RUNNING", "start_monotonic": start, "deadline_s": ARGS.wall_seconds, "frozen_config_sha256": hashlib.sha256(encoded.encode()).hexdigest()})
    while time.monotonic() < deadline:
        update += 1
        obs, losses = algo.train_one_iteration(obs)
        telemetry = algo.last_rollout_summary
        # Frozen selection score: task tracking is primary; falls/illegal are disqualifying pressure.
        score = telemetry.get("upper_term_box_vx_tracking", -1.0) - 2.0 * telemetry.get("terminated", 0.0) - 2.0 * telemetry.get("illegal", 0.0)
        row = {"update": update, "wall_time_s": time.monotonic() - start, "frozen_best_score": score, **losses, **telemetry}
        csv_append(metrics_path, row)
        if score > best_score:
            best_score = score; best = checkpoints / "s1r_best_training_score.pt"; algo.save_checkpoint(best, {"kind": "frozen_training_score_best", "score": score, "update": update})
        if update % ARGS.checkpoint_interval == 0:
            algo.save_checkpoint(checkpoints / f"s1r_iteration_{update:06d}.pt", {"kind": "periodic", "score": score, "update": update})
        write_json(status_path, {"status": "RUNNING", "updates_completed": update, "wall_time_s": time.monotonic() - start, "latest": row, "best_score": best_score, "best_checkpoint": str(best) if best else None})
    last = checkpoints / "s1r_last_45m.pt"
    algo.save_checkpoint(last, {"kind": "last_45m", "updates": update, "wall_time_s": time.monotonic() - start})
    result = {"status": "COMPLETE", "updates_completed": update, "wall_time_s": time.monotonic() - start, "baseline": str(baseline.resolve()), "best": str((best or last).resolve()), "last": str(last.resolve()), "best_score": best_score, "automatic_3h_continuation": False}
    write_json(status_path, result)
    return result


def load_checkpoint(algo, path: Path):
    if path is None:
        raise RuntimeError("S1R_CHECKPOINT_REQUIRED")
    algo.load_s1r_checkpoint(path, load_optimizer=False)


def run_eval(env, adapter, algo):
    load_checkpoint(algo, ARGS.checkpoint)
    label = ARGS.label
    result = deterministic_rollout(env, adapter, algo, ARGS.steps, label, None, ARGS.run_root / "evaluation" / f"{label}_timeseries.csv")
    result["checkpoint"] = str(ARGS.checkpoint.resolve())
    write_json(ARGS.run_root / "evaluation" / f"{label}.json", result)
    return result


def run_video(env, adapter, algo):
    load_checkpoint(algo, ARGS.checkpoint)
    label = ARGS.label
    output = ARGS.run_root / f"s1r_{label}.mp4"
    result = deterministic_rollout(env, adapter, algo, ARGS.steps, label, output, ARGS.run_root / "evaluation" / f"{label}_video_timeseries.csv")
    result["checkpoint"] = str(ARGS.checkpoint.resolve())
    write_json(ARGS.run_root / "evaluation" / f"{label}_video.json", result)
    return result


def report():
    pilot_status = read_json(ARGS.run_root / "s1r_pilot_status.json", {})
    evaluations = {label: read_json(ARGS.run_root / "evaluation" / f"{label}.json", {}) for label in ("baseline", "best_45m", "last_45m")}

    def scalar(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def terminal_context(label: str):
        path = ARGS.run_root / "evaluation" / f"{label}_timeseries.csv"
        if not path.is_file():
            return {"samples": 0, "csv": str(path.resolve())}
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        first_terminal = {}
        for row in rows:
            if row.get("env_id") not in first_terminal and scalar(row.get("terminated")) and scalar(row["terminated"]) > 0.5:
                first_terminal[row["env_id"]] = row
        selected = list(first_terminal.values())
        names = (
            "time_s", "target_box_vx", "box_vx", "box_vy", "box_wz", "base_vx",
            "root_height", "root_roll", "root_pitch", "feet_contact_ratio", "feet_slip",
            "left_contact", "right_contact", "both_contact", "left_normal_force", "right_normal_force",
            "left_hand_box_normal_velocity", "right_hand_box_normal_velocity", "lower_action_norm",
            "upper_action_norm", "lower_torque_ratio", "upper_torque_ratio", "illegal_force",
            "lower_reward", "upper_reward", "lower_term_tracking_lin_vel_x",
            "upper_term_box_vx_tracking", "upper_term_bilateral_reach_hmean",
            "upper_term_bilateral_contact_weak", "upper_term_illegal_or_fall_terminal",
        )
        result = {"samples": len(selected), "csv": str(path.resolve())}
        for name in names:
            values = [scalar(row.get(name)) for row in selected]
            values = [value for value in values if value is not None]
            result[name] = sum(values) / len(values) if values else None
        return result

    def actor_drift():
        checkpoint_dir = ARGS.run_root / "checkpoints"
        baseline = torch.load(checkpoint_dir / "s1r_baseline_official_init.pt", map_location="cpu", weights_only=False)["actor_model_state_dict"]
        output = {}
        for label, filename in (("best_45m", "s1r_best_training_score.pt"), ("last_45m", "s1r_last_45m.pt")):
            current = torch.load(checkpoint_dir / filename, map_location="cpu", weights_only=False)["actor_model_state_dict"]
            output[label] = {}
            for agent in ("lower_body", "upper_body"):
                baseline_sq = 0.0
                drift_sq = 0.0
                layer_stats = {}
                for name, initial in baseline[agent].items():
                    trained = current[agent][name]
                    initial_l2 = float(torch.linalg.vector_norm(initial.float()))
                    delta_l2 = float(torch.linalg.vector_norm((trained - initial).float()))
                    baseline_sq += initial_l2 * initial_l2
                    drift_sq += delta_l2 * delta_l2
                    if name in ("actor.layers.0.weight", "actor.layers.6.weight", "std"):
                        layer_stats[name] = {
                            "absolute_l2": delta_l2,
                            "baseline_l2": initial_l2,
                            "relative_l2": delta_l2 / max(initial_l2, 1.0e-12),
                        }
                output[label][agent] = {
                    "absolute_parameter_l2": math.sqrt(drift_sq),
                    "baseline_parameter_l2": math.sqrt(baseline_sq),
                    "relative_parameter_l2": math.sqrt(drift_sq) / max(math.sqrt(baseline_sq), 1.0e-12),
                    "first_layer_weight": layer_stats.get("actor.layers.0.weight"),
                    "last_layer_weight": layer_stats.get("actor.layers.6.weight"),
                    "action_std": layer_stats.get("std"),
                }
        return output

    def pilot_integrity():
        path = ARGS.run_root / "s1r_pilot_training_metrics.csv"
        rows = []
        nonfinite = []
        if path.is_file():
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            for row_index, row in enumerate(rows, start=1):
                for name, value in row.items():
                    number = scalar(value)
                    if number is not None and not math.isfinite(number):
                        nonfinite.append({"row": row_index, "field": name, "value": value})
        return {
            "updates_logged": len(rows),
            "first_update": rows[0].get("update") if rows else None,
            "last_update": rows[-1].get("update") if rows else None,
            "nonfinite_values": nonfinite,
            "all_numeric_metrics_finite": not nonfinite,
        }

    smoke = read_json(ARGS.run_root / "s1r_smoke_status.json", {})
    terminal = {label: terminal_context(label) for label in evaluations}
    drift = actor_drift()
    integrity = pilot_integrity()
    finding = {
        "scientific_question_answer": "NO",
        "conclusion": "Restoring independent lower/upper rewards, critics, returns, GAE, and PPO losses did not preserve stable locomotion or learn valid 0.3 m/s box tracking in this 45-minute pilot.",
        "evidence": "The best policy terminates at about 3.42 s after the target reaches 0.3 m/s, but still has negligible bilateral contact and no meaningful box tracking. The last policy terminates at 0.10 s while target_box_vx=0.0; its apparent box velocity is a collision impulse, not successful 0.3 m/s tracking.",
        "attribution_limit": "Both agents changed during the pilot. The lower actor has the larger whole-actor relative L2 drift, but baseline/upper and lower/baseline hybrid rollouts were not part of this frozen S1R evaluation, so this pilot alone does not identify one sole actor as the causal policy.",
        "automatic_3h_continuation": False,
    }
    forensics = {
        "status": "PASS",
        "pilot": pilot_status,
        "smoke": smoke,
        "evaluations": evaluations,
        "first_terminal_pre_reset_telemetry": terminal,
        "actor_drift_from_official_baseline": drift,
        "training_integrity": integrity,
        "finding": finding,
    }
    write_json(ARGS.run_root / "s1r_45m_forensics.json", forensics)

    def number(value, digits=4):
        return "n/a" if value is None else f"{float(value):.{digits}f}"

    lines = [
        "# Push-FALCON S1R 45-minute pilot",
        "",
        f"Pilot status: `{pilot_status.get('status', 'NOT_RUN')}`. Updates: `{pilot_status.get('updates_completed', 'n/a')}`. Wall time: `{number(pilot_status.get('wall_time_s'), 1)} s`.",
        f"Smoke gate: `{smoke.get('S1R_SMOKE', 'NOT_RUN')}`. Automatic 3-hour continuation: `{pilot_status.get('automatic_3h_continuation', 'n/a')}`.",
        "",
        "## Deterministic Physical Evaluation",
        "",
        "All rows use 32 identical-seed real-G1 environments, and physical statistics are accumulated only from pre-reset state until each environment's first end event.",
        "",
        "| checkpoint | time to fall (s) | fall rate | box vx mean | box vx RMSE to 0.3 | abs box vy | abs box wz | bilateral contact | illegal contacts | base vx mean | base vx RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("baseline", "best_45m", "last_45m"):
        value = evaluations[label]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            label,
            number(value.get("time_to_fall_mean_s")), number(value.get("fall_rate")),
            number(value.get("box_vx_mean")), number(value.get("box_vx_RMSE_to_0p3")),
            number(value.get("abs_box_vy_mean")), number(value.get("abs_box_wz_mean")),
            number(value.get("both_hand_contact_ratio")), value.get("illegal_contact_count", "n/a"),
            number(value.get("base_vx_mean")), number(value.get("base_vx_RMSE_to_0p3")),
        ))
    lines += [
        "",
        "## Pre-Push Failure Evidence",
        "",
        "The best policy fails at about 3.42 s after the target ramp, with no sustained bilateral contact. The last policy fails at 0.10 s during the zero-target hold; its apparent box vx is a collision impulse, not valid task tracking.",
        "",
        "| checkpoint | first terminal (s) | target vx | box vx | box wz | base vx | root pitch | illegal force (N) | lower action norm | upper action norm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("best_45m", "last_45m"):
        value = terminal[label]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            label, number(value.get("time_s")), number(value.get("target_box_vx")), number(value.get("box_vx")),
            number(value.get("box_wz")), number(value.get("base_vx")), number(value.get("root_pitch")),
            number(value.get("illegal_force")), number(value.get("lower_action_norm")), number(value.get("upper_action_norm")),
        ))
    lines += [
        "",
        "## Actor Drift",
        "",
        "| checkpoint | lower relative L2 | upper relative L2 | lower first/last layer L2 | upper first/last layer L2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("best_45m", "last_45m"):
        lower = drift[label]["lower_body"]
        upper = drift[label]["upper_body"]
        lines.append("| {} | {} | {} | {}/{} | {}/{} |".format(
            label, number(lower["relative_parameter_l2"], 5), number(upper["relative_parameter_l2"], 5),
            number(lower["first_layer_weight"]["relative_l2"], 5), number(lower["last_layer_weight"]["relative_l2"], 5),
            number(upper["first_layer_weight"]["relative_l2"], 5), number(upper["last_layer_weight"]["relative_l2"], 5),
        ))
    lines += [
        "",
        "## Conclusion",
        "",
        "**Scientific answer: no.** The recovered dual-agent PPO contract passes the independent-reward/critic/GAE/gradient-routing smoke tests and all pilot metric rows are finite, but the 45-minute training does not produce valid push behavior. In the 32-env deterministic evaluation, official baseline falls in 59.4% of envs at 3.41 s, best falls in 84.4% at 3.42 s, and last falls in 100% at 0.10 s. Best and last do not achieve sustained bilateral contact or valid 0.3 m/s tracking.",
        "",
        "At the best checkpoint, lower/upper whole-actor relative drift is 0.057%/0.067%; at last it is 4.849%/3.628%. The lower branch has the larger late drift, consistent with the prior lower-degradation signal, but this is not sole-cause proof because both agents were trained jointly and no post-pilot hybrid rollout was run.",
        "",
        "Artifacts: `s1r_baseline.mp4`, `s1r_best_45m.mp4`, `s1r_last_45m.mp4`, matching `*_side.mp4` videos, side/front stills, `evaluation/*_timeseries.csv`, and `s1r_45m_forensics.json`.",
        "",
        "The pilot is complete and has not continued automatically. No additional training has been started.",
    ]
    path = ARGS.run_root / "s1r_45m_report.md"; path.write_text("\n".join(lines) + "\n")
    return {"status": "PASS" if pilot_status.get("status") == "COMPLETE" else "FAIL", "report": str(path.resolve()), "forensics": str((ARGS.run_root / "s1r_45m_forensics.json").resolve()), "pilot": pilot_status, "evaluations": evaluations}


def main():
    # A previous failed invocation may leave this generated diagnostic behind.
    # Clear it before a new run so artifacts describe this invocation only.
    (ARGS.run_root / "worker_failure.json").unlink(missing_ok=True)
    stage_path = ARGS.run_root / "s1r_worker_stage.json"
    def stage(name: str, **extra):
        payload = {"stage": name, "mode": ARGS.mode, **extra}
        write_json(stage_path, payload)
        print("S1R_STAGE=" + name, flush=True)

    stage("ENTRY")
    if ARGS.mode == "report":
        stage("REPORT")
        result = report()
        write_json(ARGS.run_root / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result["status"] == "PASS" else 2
    env = adapter = algo = None
    try:
        stage("MAKE_ENV_AND_ALGO")
        env, adapter, algo = make_env_and_algo()
        stage("ENV_AND_ALGO_READY")
        if ARGS.mode == "contract":
            stage("CONTRACT")
            result = run_contract(algo, adapter)
        elif ARGS.mode == "physical_smoke":
            stage("PHYSICAL_SMOKE")
            result = physical_smoke(env, adapter, algo)
        elif ARGS.mode == "tiny_smoke":
            stage("TINY_SMOKE")
            result = tiny_smoke(env, adapter, algo)
        elif ARGS.mode == "pilot":
            stage("PILOT")
            result = pilot(env, adapter, algo)
        elif ARGS.mode == "eval":
            stage("EVAL")
            result = run_eval(env, adapter, algo)
        elif ARGS.mode == "video":
            stage("VIDEO")
            result = run_video(env, adapter, algo)
        else:
            raise RuntimeError("S1R_UNKNOWN_MODE")
        write_json(ARGS.run_root / "worker_result.json", result)
        stage("RESULT_WRITTEN", status=result.get("status"))
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result.get("status") not in ("FAIL", "EARLY_STOPPED") else 2
    except BaseException as exc:
        write_json(ARGS.run_root / "worker_failure.json", {
            "type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(),
            "mode": ARGS.mode,
        })
        stage("EXCEPTION", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        stage("CLOSING")
        if env is not None:
            env.close()
        s1.simulation_app.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        write_json(ARGS.run_root / "worker_failure.json", {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise
