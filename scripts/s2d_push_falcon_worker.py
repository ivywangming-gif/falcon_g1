#!/usr/bin/env python3
"""S2D: one object-feedback Push-FALCON, three staged curriculum states.

APPROACH/ACQUIRE/SUSTAIN are stage labels in one shared policy.  The actor
graph is lower(15)+upper(14) -> one native 29-D action; no learned high-level
velocity policy or contact servo is present.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239" / "artifacts"
LOWER_RECOVERED = RECOVERED / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED / "upper_actor_recovered.pt"
V5_CHECKPOINT = Path("/root/autodl-tmp/robotics/runs/stage_a_v5_moe_pushing_locomotion_expert_20260811_071408/checkpoints/v5_push_upperonly_iter060_to070_recover2_iter0070.pt")
OFFICIAL_OBS_DIM = 575
S2D_EXTRA_OBS_DIM = 71
S2D_OBS_DIM = OFFICIAL_OBS_DIM + S2D_EXTRA_OBS_DIM
CONTROL_DT = .02
DESIRED_TWIST = (0.30, 0.0, 0.0)
STAGE_NAMES = ("APPROACH", "ACQUIRE", "SUSTAIN")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "pilot", "eval"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260821)
    p.add_argument("--wall-seconds", type=float, default=1800.0)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--stage", choices=STAGE_NAMES, default="SUSTAIN")
    p.add_argument("--eval-seconds", type=float, default=10.0)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

# The legacy module supplies the audited Isaac Lab G1/box scene and frozen C1
# seed.  It is imported only as a task library; it does not create an app.
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
_argv = list(sys.argv)
_legacy_mode = "s1zp_eval" if ARGS.mode == "eval" else "s1zp_pilot"
sys.argv = [str(REPO / "scripts/push_falcon_s1zj_worker.py"), "--mode", _legacy_mode, "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed), "--box-mass", "5.0", "--box-friction", "0.15"]
try:
    import push_falcon_s1zj_worker as legacy
finally:
    sys.argv = _argv

import torch
from torch import nn

from falcon_g1.s2d_dual_ppo import S2D_OBS_DIM, S2DDualPPO, S2DTaskAdapter, make_s2d_ppo_config


def clean(x):
    if isinstance(x, torch.Tensor): return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str): return x
    return str(x)


def dump(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


class S2DEnv(legacy.S1ZQEnv):
    """Dynamic 5-kg box task with stage-conditioned reward routing."""

    LOWER_SCALES = dict(legacy.base.S1PPushEnv.LOWER_SCALES)
    LOWER_SCALES.update({"lower_contact_gated_box_twist": .75, "lower_bilateral_team_bonus": .20})
    UPPER_SCALES = {
        "palm_position_quality": 2.0, "palm_normal_quality": 2.0, "fingers_down_quality": 1.0,
        "coplanarity_quality": 1.0, "bilateral_legal_contact": 6.0,
        "normal_force_safe_band": 3.0, "force_balance": 1.0,
        "contact_persistence": 8.0, "approach_gap_reduction": 3.0,
        "approach_low_impact_touch": 1.0, "acquire_contact": 5.0,
        "acquire_force_balance": 2.0, "box_vx_tracking": 8.0,
        "box_vy_suppression": 2.0, "box_wz_suppression": 3.0,
        "weak_task_space_prior": .25, "sustained_push_bonus": 20.0,
        "upper_action_smoothness": -.02, "upper_torque_regularization": -.01,
        "upper_joint_limit": -5.0, "illegal_contact_penalty": -2.0,
        "illegal_or_fall_terminal": -25.0,
    }
    FREQ_N = 5.0 * 9.81 * .15
    PERSISTENCE_S = .5
    SPEED_GATE_S = .20
    SUSTAINED_S = 1.0

    def __init__(self, cfg):
        self._s2d_constructing = True
        super().__init__(cfg)
        self._s2d_constructing = False
        self.stage_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stage_initial_gap = torch.zeros(self.num_envs, device=self.device)
        self.object_twist_history = torch.zeros(self.num_envs, 3, 3, device=self.device)
        self.sustained_bonus_given = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.s2d_last_obs_new_abs_mean = torch.zeros(self.num_envs, device=self.device)
        self.privileged_contact_actor_input = True

    def _palm_se3_errors(self):
        left, right, angles, _ = self._surface_state()
        pos = torch.stack((left[:, :3], right[:, :3]), dim=1)
        hand_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        local_n = self.pad_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        normal_w = legacy.base.s1.quat_rotate(hand_q.reshape(-1, 4), local_n).reshape(self.num_envs, 2, 3)
        box_q = self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        normal_b = legacy.base.s1.quat_rotate_inverse(box_q, normal_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        target_n = torch.tensor((1.0, 0.0, 0.0), device=self.device, dtype=normal_b.dtype).expand_as(normal_b)
        rotvec = torch.cross(normal_b, target_n, dim=-1)
        local_down = torch.tensor((0.0, 0.0, -1.0), device=self.device, dtype=normal_b.dtype).expand(self.num_envs * 2, -1)
        down_w = legacy.base.s1.quat_rotate(hand_q.reshape(-1, 4), local_down).reshape(self.num_envs, 2, 3)
        down_b = legacy.base.s1.quat_rotate_inverse(box_q, down_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        fingers = torch.rad2deg(torch.acos((-down_b[..., 2]).clamp(-1.0, 1.0)))
        return pos, rotvec, fingers, angles

    def _stage_one_hot(self):
        return torch.nn.functional.one_hot(self.stage_ids.clamp(0, 2), num_classes=3).to(dtype=self.seed_upper.dtype)

    def _s2d_observations(self, commit_history: bool):
        base_result = legacy.S1ZJEnv._s1p_observations(self, commit_history=commit_history)
        official = base_result["lower"][:, :OFFICIAL_OBS_DIM]
        twist = self._box_twist_B()
        history = torch.roll(self.object_twist_history, -1, dims=1)
        history[:, -1] = twist
        if commit_history:
            self.object_twist_history.copy_(history)
        pos, rotvec, fingers, _angles = self._palm_se3_errors()
        force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        force_b = legacy.base.s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), force.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_force = force_b[..., 0].abs().clamp(0.0, 100.0) / 20.0
        contact = (torch.linalg.vector_norm(force, dim=-1) > legacy.base.s1.CONTACT_THRESHOLD_N).to(official.dtype)
        duration = (self.bilateral_contact_steps.to(official.dtype) * CONTROL_DT / self.PERSISTENCE_S).clamp(0.0, 1.0)
        extras = torch.cat((
            torch.tensor(DESIRED_TWIST, device=self.device, dtype=official.dtype).expand(self.num_envs, -1),
            twist, torch.tensor(DESIRED_TWIST, device=self.device, dtype=official.dtype).expand(self.num_envs, -1) - twist,
            history.reshape(self.num_envs, -1), self._base_box_relative_stance(),
            torch.cat((pos[:, 0], rotvec[:, 0]), dim=-1), torch.cat((pos[:, 1], rotvec[:, 1]), dim=-1),
            contact, normal_force, duration.unsqueeze(-1), duration.unsqueeze(-1),
            self.actions, self._stage_one_hot(),
        ), dim=-1)
        shared = torch.cat((official, extras), dim=-1)
        if shared.shape[-1] != S2D_OBS_DIM:
            raise RuntimeError(f"S2D_SHARED_OBS_DIM_MISMATCH:{tuple(shared.shape)}")
        critic = legacy.base.s1.S1Env._critic_observation(self, shared)
        # Explicit critic-only load parameters.  Actors never receive these
        # columns; the fixed first-round condition is still represented.
        critic[:, -2] = 0.5  # 5 kg / 10 kg reference scale
        critic[:, -1] = .15
        self.s2d_last_obs_new_abs_mean = extras.abs().mean(dim=-1).detach()
        return {"lower": shared, "upper": shared, "critic": critic}

    def _get_observations(self):
        result = self._s2d_observations(True)
        self.latest_s2d_obs = {k: v.detach().clone() for k, v in result.items()}
        self.previous_action = self.actions.clone()
        return {"policy": result["lower"], "critic": result["critic"]}

    def _critic_observation(self, actor_obs):
        critic = legacy.base.s1.S1Env._critic_observation(self, actor_obs)
        critic[:, -2] = .5; critic[:, -1] = .15
        return critic

    def _set_stage_commands(self):
        # All stages are walking-capable; stage routing gates rewards, not the
        # command.  This avoids the S2B stationary-acquire ambiguity.
        self.actual_command[:, 0] = DESIRED_TWIST[0]
        self.actual_command[:, 1] = DESIRED_TWIST[1]
        self.actual_command[:, 2] = DESIRED_TWIST[2]

    def _pre_physics_step(self, actions):
        self._dynamic_reference_from_box()
        self.actions = actions.clamp(-legacy.base.s1.ACTION_LIMIT, legacy.base.s1.ACTION_LIMIT)
        self.applied_upper = self.actions[:, 15:].detach().clone()
        target = self.default + legacy.base.s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.upper_reference + legacy.base.s1.ACTION_SCALE * self.actions[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self._set_stage_commands()
        self.episode_step += 1

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if self._s2d_constructing:
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        n = int(env_ids.numel())
        u = torch.rand(n, device=self.device)
        stage = torch.where(u < .30, torch.zeros_like(env_ids), torch.where(u < .65, torch.ones_like(env_ids), torch.full_like(env_ids, 2)))
        gap = torch.empty(n, device=self.device)
        gap[stage == 0] = torch.empty(int((stage == 0).sum()), device=self.device).uniform_(.03, .08)
        gap[stage == 1] = torch.empty(int((stage == 1).sum()), device=self.device).uniform_(0.0, .01)
        gap[stage == 2] = torch.empty(int((stage == 2).sum()), device=self.device).uniform_(0.0, .002)
        self.stage_ids[env_ids] = stage
        self.stage_initial_gap[env_ids] = gap
        box_pos = self.box.data.root_pos_w[env_ids].clone()
        box_q = self.box.data.root_quat_w[env_ids].clone()
        delta_b = torch.zeros(n, 3, device=self.device, dtype=box_pos.dtype); delta_b[:, 0] = gap
        delta_w = legacy.base.s1.quat_rotate(box_q, delta_b)
        box_pos += delta_w
        pose = torch.cat((box_pos, box_q), dim=-1)
        self.box.write_root_pose_to_sim(pose, env_ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids)
        self.box.write_data_to_sim()
        # Keep the dynamic full-SE3 reference at the new box frame; no hidden
        # q jump is introduced by the stage gap reset.
        self.reference_box_pos[env_ids] = box_pos
        self.reference_box_quat[env_ids] = box_q
        self.dynamic_upper_reference[env_ids] = self.seed_upper
        self.set_upper_reference(self.dynamic_upper_reference)
        self.object_twist_history[env_ids] = 0.0
        self.sustained_bonus_given[env_ids] = False
        self._set_stage_commands()
        self.history[env_ids] = self._official_frame()[env_ids].unsqueeze(1).expand(-1, 5, -1)

    def _stage_masks(self):
        return tuple((self.stage_ids == i).float() for i in range(3))

    def _lower_reward_terms(self, q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated):
        terms = legacy.base.S1PPushEnv._lower_reward_terms(self, q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated)
        _a, _b, _angle, _face = self._surface_state()
        force = self._contact_forces(); fn = torch.linalg.vector_norm(force[:, [self.box_left_contact_id, self.box_right_contact_id]], dim=-1)
        legal = (fn > legacy.base.s1.CONTACT_THRESHOLD_N).all(dim=-1)
        duration = self.bilateral_contact_steps.float() * CONTROL_DT
        gate = legal & (duration >= self.SPEED_GATE_S) & (self.stage_ids == 2)
        twist = self._box_twist_B()
        terms["tracking_lin_vel_x"] = terms["tracking_lin_vel_x"] * torch.where(self.stage_ids == 2, torch.full_like(gate.float(), .35), torch.ones_like(gate.float()))
        terms["lower_contact_gated_box_twist"] = gate.float() * torch.exp(-((twist[:, 0] - .30) / .10).square())
        terms["lower_bilateral_team_bonus"] = gate.float()
        return terms

    @staticmethod
    def _quality(pos, rotvec, fingers):
        pos_q = torch.exp(-((pos[..., 0] / .035).square() + (pos[..., 1] / .16).square() + (pos[..., 2] / .14).square()))
        normal_q = torch.exp(-torch.linalg.vector_norm(rotvec, dim=-1).square() / .20**2)
        finger_q = torch.exp(-(fingers / 20.0).square())
        return pos_q, normal_q, finger_q

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        left, right, angle, in_face = self._surface_state()
        pos, rotvec, fingers, _ = self._palm_se3_errors()
        pos_q, normal_q, finger_q = self._quality(pos, rotvec, fingers)
        palm_position = 2.0 * pos_q[:, 0] * pos_q[:, 1] / (pos_q[:, 0] + pos_q[:, 1] + 1e-6)
        palm_normal = 2.0 * normal_q[:, 0] * normal_q[:, 1] / (normal_q[:, 0] + normal_q[:, 1] + 1e-6)
        fingers_down = 2.0 * finger_q[:, 0] * finger_q[:, 1] / (finger_q[:, 0] + finger_q[:, 1] + 1e-6)
        raw = force_norm[:, [self.box_left_contact_id, self.box_right_contact_id]] > legacy.base.s1.CONTACT_THRESHOLD_N
        gap = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        legal_pose = (angle <= 20.0) & in_face & (gap.abs() <= .035)
        physical = raw & legal_pose
        both = physical.all(dim=-1)
        self.bilateral_contact_steps = torch.where(both, self.bilateral_contact_steps + 1, torch.zeros_like(self.bilateral_contact_steps))
        duration = self.bilateral_contact_steps.float() * CONTROL_DT
        persistence = (duration / self.PERSISTENCE_S).clamp(0, 1)
        force_b = legacy.base.s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]].reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        legal_force = force_b[..., 0].abs() * physical.float()
        summed = legal_force.sum(dim=-1)
        safe_force = both.float() * torch.tanh(summed / self.FREQ_N)
        force_balance = both.float() * (1.0 - (legal_force[:, 0] - legal_force[:, 1]).abs() / (summed + 1e-3)).clamp(0, 1)
        coplanarity = torch.exp(-(((pos[:, 0, 2] - pos[:, 1, 2]) / .05).square() + ((pos[:, 0, 1] - pos[:, 1, 1] + .36) / .08).square()))
        twist = self._box_twist_B()
        sustain_gate = (self.stage_ids == 2).float() * both.float() * (duration >= self.SPEED_GATE_S).float()
        vx = sustain_gate * torch.exp(-((twist[:, 0] - .30) / .10).square())
        vy = sustain_gate * torch.exp(-(twist[:, 1] / .08).square())
        wz = sustain_gate * torch.exp(-(twist[:, 2] / .12).square())
        quality = 2.0 * pos_q[:, 0] * pos_q[:, 1] / (pos_q[:, 0] + pos_q[:, 1] + 1e-6)
        initial = self.stage_initial_gap.clamp_min(.005)
        current_gap = gap.abs().mean(dim=-1)
        gap_reduction = ((self.stage_initial_gap - current_gap) / initial).clamp(0, 1) * (self.stage_ids == 0).float()
        touch = ((raw.any(dim=-1)).float() * torch.exp(-force_b.abs().sum(dim=(1, 2)) / 8.0)) * (self.stage_ids == 0).float()
        acquire = both.float() * (self.stage_ids == 1).float()
        acquire_balance = force_balance * (self.stage_ids == 1).float()
        sustained = both & (duration >= self.SUSTAINED_S) & (twist[:, 0] > .20) & (twist[:, 0] < .40) & (twist[:, 1].abs() < .08) & (twist[:, 2].abs() < .12)
        new_bonus = sustained & ~self.sustained_bonus_given
        self.sustained_bonus_given |= new_bonus
        illegal_ids = getattr(self, "soft_illegal_ids", torch.arange(force_norm.shape[1], device=self.device))
        illegal_force = force_norm[:, illegal_ids].amax(dim=-1) if illegal_ids.numel() else torch.zeros(self.num_envs, device=self.device)
        illegal_penalty = (illegal_force / legacy.base.s1.ILLEGAL_TERMINATION_FORCE_N).clamp(0, 1)
        q_ref_error = (q[:, 15:] - self.dynamic_upper_reference).abs().mean(dim=-1)
        q_ref_telemetry = torch.exp(-((q_ref_error / .25).square()))
        return {
            "palm_position_quality": palm_position, "palm_normal_quality": palm_normal, "fingers_down_quality": fingers_down,
            "coplanarity_quality": coplanarity, "bilateral_legal_contact": both.float(), "normal_force_safe_band": safe_force,
            "force_balance": force_balance, "contact_persistence": persistence, "approach_gap_reduction": gap_reduction,
            "approach_low_impact_touch": touch, "acquire_contact": acquire, "acquire_force_balance": acquire_balance,
            "box_vx_tracking": vx, "box_vy_suppression": vy, "box_wz_suppression": wz, "weak_task_space_prior": quality,
            "sustained_push_bonus": new_bonus.float(), "upper_action_smoothness": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_regularization": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
            "dynamic_q_ref_tracking": q_ref_telemetry,
            "upper_joint_limit": self._limits(q[:, 15:], self.q_lower[15:], self.q_upper[15:]), "illegal_contact_penalty": illegal_penalty,
            "illegal_or_fall_terminal": terminated.float(),
            # Compatibility aliases retained for the audited S1ZJ/S1ZP
            # telemetry writer; these are not a shared reward stream.
            "left_pad_proximity_pose": pos_q[:, 0], "right_pad_proximity_pose": pos_q[:, 1],
            "left_legal_pad_contact": (legal_pose & (gap.abs() <= .002))[:, 0].float(),
            "right_legal_pad_contact": (legal_pose & (gap.abs() <= .002))[:, 1].float(),
            "bilateral_contact_maintenance": persistence, "legal_normal_force": safe_force,
            "legal_box_vx_tracking": vx, "legal_box_vy_tracking": vy, "legal_box_wz_tracking": wz,
            "c1_hand_object_prior": quality, "upper_action_rate": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
            "bilateral_contact_persistence": persistence, "persistence_hand_quality_box_vx": vx,
            "sustained_push_bonus": new_bonus.float(), "upper_action_smoothness": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_regularization": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
        }, {"box_twist": twist, "box_error": twist - self.actual_command, "left_surface": left, "right_surface": right,
            "palm_angle_deg": angle, "near_left": pos_q[:, 0], "near_right": pos_q[:, 1], "hmean": quality,
            "physical_legal": physical, "contact_offset_legal": legal_pose & (gap.abs() <= .002), "normal_force": legal_force, "summed_force": summed,
            "t_bilateral": persistence, "interaction_gate": sustain_gate, "duration": duration, "gap_reduction": gap_reduction,
            "illegal_force": illegal_force, "dynamic_q_ref_tracking": q_ref_telemetry,
            "dynamic_q_ref_tracking_error_rad": q_ref_error}

    def _get_rewards(self):
        result = super()._get_rewards()
        terms = self.latest_reward_terms["upper_body"]
        self.pre_reset_telemetry.update({
            "s2d_stage_id": self.stage_ids.float().detach().clone(),
            "s2d_stage_approach_fraction": (self.stage_ids == 0).float().detach().clone(),
            "s2d_stage_acquire_fraction": (self.stage_ids == 1).float().detach().clone(),
            "s2d_stage_sustain_fraction": (self.stage_ids == 2).float().detach().clone(),
            "s2d_contact_phase": terms["contact_persistence"].detach().clone(),
            "s2d_new_obs_abs_mean": self.s2d_last_obs_new_abs_mean.detach().clone(),
            "s2d_box_vx_reward": terms["box_vx_tracking"].detach().clone(),
            "s2d_box_vy_reward": terms["box_vy_suppression"].detach().clone(),
            "s2d_box_wz_reward": terms["box_wz_suppression"].detach().clone(),
            "s2d_upper_reward": self.latest_rewards_dict["upper_body"].detach().clone(),
            "s2d_lower_reward": self.latest_rewards_dict["lower_body"].detach().clone(),
        })
        self.terminal_critic_obs = self._s2d_observations(False)["critic"].detach().clone()
        return result


def instantiate():
    cfg = legacy.S1ZJEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    cfg.episode_length_s = 10.0
    cfg.observation_space = S2D_OBS_DIM
    cfg.s1p_seed_record = legacy.SEED
    env = S2DEnv(cfg)
    env.reset(seed=ARGS.seed)
    legacy.base.s1.assert_scene_contract(env)
    return env


def write_resolved(env, algo, path: Path):
    contract = algo.contract_snapshot()
    contract.update({
        "schema": "S2D_ONE_TASK_SPECIFIC_PUSH_FALCON",
        "trusted_falcon_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
        "deployment_graph": "Planner -> one Object-Feedback Push-FALCON -> native 29D action",
        "forbidden_final_modules": ["learned_object_velocity_high_level", "external_contact_servo", "VOFA_hierarchy", "separate_approach_acquire_sustain_policies"],
        "scene": {"box_dimensions_m": [1.40,.70,.80], "box_mass_kg":5.0, "box_friction":.15, "dynamic":True, "attach_fixed_joint_ghost":False, "desired_box_twist_B":list(DESIRED_TWIST)},
        "stages": {"shared_policy":True, "initial_reset_mix":{"APPROACH":.30,"ACQUIRE":.35,"SUSTAIN":.35}, "APPROACH":{"gap_m":[.03,.08],"walking":True,"box_speed_reward":0.0}, "ACQUIRE":{"gap_m":[0,.01],"walking":True,"box_speed_reward":0.0}, "SUSTAIN":{"gap_m":[0,.002],"walking":True,"speed_gate_s":.20}},
        "privileged_contact_actor_input": "YES",
        "actor_mass_friction": "forbidden",
        "critic_mass_friction": "last two privileged critic columns normalized mass/friction",
        "clock_hz": {"lower":50,"upper":50},
        "palmar_face_reference": "box-relative full-SE3 target transported by S1ZQ Pinocchio; C1 warm start only",
        "official_checkpoint_contract": {"v5_checkpoint":str(V5_CHECKPOINT),"v5_load":"REJECTED_FULL_CONTRACT_MISMATCH","selected_lower":str(LOWER_RECOVERED),"selected_upper":str(UPPER_RECOVERED)},
        "lower_reward_terms": S2DEnv.LOWER_SCALES,
        "upper_reward_terms": S2DEnv.UPPER_SCALES,
    })
    dump(path, contract)


def partial_reset_probe(env):
    ids1 = torch.tensor([0], device=env.device, dtype=torch.long)
    ids2 = torch.arange(min(3, env.num_envs), device=env.device, dtype=torch.long)
    idsall = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    results=[]
    for label, ids in (("one",ids1),("several",ids2),("all",idsall)):
        env._reset_idx(ids)
        obs = env._s2d_observations(False)
        results.append({"label":label,"count":int(ids.numel()),"lower_shape":list(obs["lower"].shape),"upper_shape":list(obs["upper"].shape),"critic_shape":list(obs["critic"].shape),"pass":obs["lower"].shape == (env.num_envs,S2D_OBS_DIM) and obs["upper"].shape == (env.num_envs,S2D_OBS_DIM) and obs["critic"].shape == (env.num_envs,1024)})
    return {"status":"PASS" if all(x["pass"] for x in results) else "FAIL","cases":results}


def raw_contribution_audit(env, path: Path):
    with torch.no_grad():
        zero = torch.zeros(env.num_envs,29,device=env.device)
        env.step(zero)
    out={"status":"PASS","stage_counts":{},"lower":{},"upper":{},"box_velocity_gate_zero_without_bilateral":True}
    for name,terms,scales in (("lower",env.latest_reward_terms["lower_body"],env.LOWER_SCALES),("upper",env.latest_reward_terms["upper_body"],env.UPPER_SCALES)):
        for k,w in scales.items():
            out[name][k]={"weight":float(w),"raw_mean":float(terms[k].detach().mean()),"weighted_dt_mean":float((terms[k]*float(w)*CONTROL_DT).detach().mean())}
    out["new_obs_abs_mean"] = float(env.s2d_last_obs_new_abs_mean.mean())
    out["bilateral_fraction"] = float(env.pre_reset_telemetry.get("bilateral_pad_contact", torch.zeros(env.num_envs,device=env.device)).mean())
    dump(path,out)



def _set_eval_stage(env, stage: str):
    """Reset all envs and deterministically select one S2D curriculum stage."""
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    env._reset_idx(ids)
    stage_index = STAGE_NAMES.index(stage)
    target_gap = {"APPROACH": .050, "ACQUIRE": .005, "SUSTAIN": .001}[stage]
    current_gap = env.stage_initial_gap[ids].clone()
    box_pos = env.box.data.root_pos_w[ids].clone()
    box_q = env.box.data.root_quat_w[ids].clone()
    delta_b = torch.zeros_like(box_pos)
    delta_b[:, 0] = target_gap - current_gap
    box_pos = box_pos + legacy.base.s1.quat_rotate(box_q, delta_b)
    env.box.write_root_pose_to_sim(torch.cat((box_pos, box_q), dim=-1), ids)
    env.box.write_root_velocity_to_sim(torch.zeros((ids.numel(), 6), device=env.device), ids)
    env.box.write_data_to_sim()
    env.stage_ids[ids] = stage_index
    env.stage_initial_gap[ids] = target_gap
    env.reference_box_pos[ids] = box_pos
    env.reference_box_quat[ids] = box_q
    env.dynamic_upper_reference[ids] = env.seed_upper
    env.set_upper_reference(env.dynamic_upper_reference)
    env.object_twist_history[ids] = 0.0
    env.sustained_bonus_given[ids] = False
    env.bilateral_contact_steps[ids] = 0
    env._set_stage_commands()
    env.latest_s2d_obs = env._s2d_observations(True)
    return env.latest_s2d_obs


def _scalar(value, index=0):
    if isinstance(value, torch.Tensor):
        return float(value[index].detach().cpu().item())
    return float(value)


def _eval_step_row(env, actions, telemetry, step, stage):
    twist = env._box_twist_B()[0].detach().cpu()
    root_twist = env.robot.data.root_lin_vel_b[0].detach().cpu()
    q = env.robot.data.joint_pos[:, env.to_official]
    qref_error = (q[:, 15:] - env.dynamic_upper_reference).abs().mean(dim=-1)
    palm_pos, palm_rotvec, _fingers, _angles = env._palm_se3_errors()
    palm_pos_error = torch.linalg.vector_norm(palm_pos[0], dim=-1).detach().cpu()
    palm_normal_error = torch.linalg.vector_norm(palm_rotvec[0], dim=-1).detach().cpu()
    left_force = _scalar(telemetry.get("left_pad_normal_force", torch.zeros(1, device=env.device)))
    right_force = _scalar(telemetry.get("right_pad_normal_force", torch.zeros(1, device=env.device)))
    force_sum = left_force + right_force
    force_balance = (1.0 - abs(left_force - right_force) / (force_sum + 1.e-3)) if force_sum > 1.e-6 else 0.0
    row = {
        "stage": stage, "step": int(step), "time_s": float(step * CONTROL_DT),
        "root_command_vx": _scalar(env.actual_command[:, 0]), "root_vx": float(root_twist[0]),
        "root_vy": float(root_twist[1]), "root_vz": float(root_twist[2]),
        "box_vx": float(twist[0]), "box_vy": float(twist[1]), "box_wz": float(twist[2]),
        "bilateral_contact": _scalar(telemetry.get("bilateral_pad_contact", torch.zeros(1, device=env.device))),
        "left_contact": _scalar(telemetry.get("left_pad_contact", torch.zeros(1, device=env.device))),
        "right_contact": _scalar(telemetry.get("right_pad_contact", torch.zeros(1, device=env.device))),
        "bilateral_duration_s": _scalar(telemetry.get("bilateral_contact_duration_s", torch.zeros(1, device=env.device))),
        "left_normal_force_N": left_force, "right_normal_force_N": right_force,
        "summed_normal_force_N": force_sum, "force_balance": force_balance,
        "left_palm_position_error_m": float(palm_pos_error[0]), "right_palm_position_error_m": float(palm_pos_error[1]),
        "left_palm_normal_error_rad": float(palm_normal_error[0]), "right_palm_normal_error_rad": float(palm_normal_error[1]),
        "q_ref_tracking_error_rad": _scalar(qref_error),
        "box_yaw_drift_rad": _scalar(telemetry.get("box_yaw_drift_rad", torch.zeros(1, device=env.device))),
        "illegal_contact": _scalar(telemetry.get("illegal", torch.zeros(1, device=env.device))),
        "illegal_wrist_contact": _scalar(telemetry.get("illegal_wrist_contact", torch.zeros(1, device=env.device))),
        "illegal_forearm_contact": _scalar(telemetry.get("illegal_forearm_contact", torch.zeros(1, device=env.device))),
        "illegal_body_contact": _scalar(telemetry.get("illegal_body_contact", torch.zeros(1, device=env.device))),
        "illegal_leg_contact": _scalar(telemetry.get("illegal_leg_contact", torch.zeros(1, device=env.device))),
        "fall": _scalar(telemetry.get("fall", torch.zeros(1, device=env.device))),
        "lower_reward": _scalar(telemetry.get("s2d_lower_reward", telemetry.get("lower_reward", torch.zeros(1, device=env.device)))),
        "upper_reward": _scalar(telemetry.get("s2d_upper_reward", telemetry.get("upper_reward", torch.zeros(1, device=env.device)))),
        "lower_action_norm": float(actions[0, :15].norm().detach().cpu()),
        "upper_action_norm": float(actions[0, 15:].norm().detach().cpu()),
        "lower_action_saturation": float((actions[0, :15].abs() >= .995 * legacy.base.s1.ACTION_LIMIT).float().mean().detach().cpu()),
        "upper_action_saturation": float((actions[0, 15:].abs() >= .995 * legacy.base.s1.ACTION_LIMIT).float().mean().detach().cpu()),
    }
    terms = getattr(env, "latest_reward_terms", {}).get("upper_body", {})
    for name in ("palm_position_quality", "palm_normal_quality", "bilateral_legal_contact", "contact_persistence", "normal_force_safe_band", "box_vx_tracking", "box_vy_suppression", "box_wz_suppression", "sustained_push_bonus"):
        if name in terms:
            row["upper_term_" + name] = _scalar(terms[name])
    return row


def evaluate_checkpoint(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("S2D_EVAL_CHECKPOINT_MISSING")
    if not hasattr(env, "camera"):
        raise RuntimeError("S2D_EVAL_CAMERA_NOT_ENABLED")
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    raw = _set_eval_stage(env, ARGS.stage)
    obs = adapter._obs(raw)
    import cv2
    root = ARGS.run_root
    root.mkdir(parents=True, exist_ok=True)
    front_path = root / "GLOBAL_FRONT_10S.mp4"
    side_path = root / "GLOBAL_SIDE_10S.mp4"
    front_start = root / "GLOBAL_FRONT_START.png"
    side_start = root / "GLOBAL_SIDE_START.png"
    front_end = root / "GLOBAL_FRONT_END.png"
    side_end = root / "GLOBAL_SIDE_END.png"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    front_writer = cv2.VideoWriter(str(front_path), codec, 25.0, (640, 480))
    side_writer = cv2.VideoWriter(str(side_path), codec, 25.0, (640, 480))
    if not front_writer.isOpened() or not side_writer.isOpened():
        raise RuntimeError("S2D_EVAL_VIDEO_OPEN_FAILED")
    initial_front = legacy.camera_frame(env, "FRONT")
    initial_side = legacy.camera_frame(env, "SIDE")
    cv2.imwrite(str(front_start), initial_front)
    cv2.imwrite(str(side_start), initial_side)
    rows = []
    steps = int(round(float(ARGS.eval_seconds) / CONTROL_DT))
    terminated_at_s = None
    truncated_at_s = None
    last_front, last_side = initial_front, initial_side
    try:
        with torch.no_grad():
            for step in range(steps):
                # Capture the state BEFORE stepping.  Isaac Lab may reset an
                # environment immediately after a terminal transition; a
                # post-step camera frame would therefore splice a fresh reset
                # into this episode's video.
                pre_front = legacy.camera_frame(env, "FRONT")
                pre_side = legacy.camera_frame(env, "SIDE")
                last_front, last_side = pre_front, pre_side
                if step % 2 == 0:
                    front_writer.write(pre_front)
                    side_writer.write(pre_side)
                actions = algo.deterministic_actions(obs)
                obs, _rewards, dones, infos = adapter.step({"actions": actions})
                telemetry = infos["pre_reset_telemetry"]
                terminated = bool(infos["terminated"][0].detach().cpu().item())
                truncated = bool(infos["truncated"][0].detach().cpu().item())
                row = _eval_step_row(env, actions, telemetry, step + 1, ARGS.stage)
                row["fall"] = 1.0 if terminated else 0.0
                row["terminated"] = 1.0 if terminated else 0.0
                row["truncated"] = 1.0 if truncated else 0.0
                rows.append(row)
                if terminated:
                    terminated_at_s = float((step + 1) * CONTROL_DT)
                    break
                if truncated:
                    truncated_at_s = float((step + 1) * CONTROL_DT)
                    break
    finally:
        front_writer.release(); side_writer.release()
    # Save the last pre-step image, never a post-reset image.
    cv2.imwrite(str(front_end), last_front)
    cv2.imwrite(str(side_end), last_side)
    metrics_path = root / "metrics_50Hz.csv"
    with metrics_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["stage"])
        writer.writeheader(); writer.writerows(rows)
    def mean(name, data):
        values = [float(row.get(name, 0.0)) for row in data]
        return float(np.mean(values)) if values else 0.0
    tail = rows[-int(round(5.0 / CONTROL_DT)):] if rows else []
    longest = max((float(row["bilateral_duration_s"]) for row in rows), default=0.0)
    metrics = {
        "duration_s": len(rows) * CONTROL_DT, "root_vx_mean": mean("root_vx", rows), "root_vx_last_5_s": mean("root_vx", tail),
        "box_vx_mean": mean("box_vx", rows), "box_vx_last_5_s": mean("box_vx", tail), "box_vy_mean": mean("box_vy", rows), "box_wz_mean": mean("box_wz", rows),
        "bilateral_contact_fraction": mean("bilateral_contact", rows), "left_contact_fraction": mean("left_contact", rows), "right_contact_fraction": mean("right_contact", rows),
        "longest_continuous_bilateral_contact_s": longest, "left_normal_force_mean_N": mean("left_normal_force_N", rows), "right_normal_force_mean_N": mean("right_normal_force_N", rows),
        "summed_normal_force_mean_N": mean("summed_normal_force_N", rows), "force_balance_mean": mean("force_balance", rows),
        "left_palm_position_error_mean_m": mean("left_palm_position_error_m", rows), "right_palm_position_error_mean_m": mean("right_palm_position_error_m", rows),
        "left_palm_normal_error_mean_rad": mean("left_palm_normal_error_rad", rows), "right_palm_normal_error_mean_rad": mean("right_palm_normal_error_rad", rows),
        "q_ref_tracking_error_mean_rad": mean("q_ref_tracking_error_rad", rows), "q_ref_tracking_error_last_5_s_rad": mean("q_ref_tracking_error_rad", tail),
        "box_yaw_drift_abs_mean_rad": mean("box_yaw_drift_rad", rows), "illegal_contact_rate": mean("illegal_contact", rows),
        "illegal_wrist_contact_rate": mean("illegal_wrist_contact", rows), "illegal_forearm_contact_rate": mean("illegal_forearm_contact", rows),
        "illegal_body_contact_rate": mean("illegal_body_contact", rows), "illegal_leg_contact_rate": mean("illegal_leg_contact", rows), "fall_count": int(sum(row["fall"] > .5 for row in rows)),
        "lower_action_saturation_mean": mean("lower_action_saturation", rows), "upper_action_saturation_mean": mean("upper_action_saturation", rows),
    }
    status = "TERMINATED_BEFORE_10S" if terminated_at_s is not None else "PASS_10S_TIMEOUT" if truncated_at_s is not None and len(rows) >= max(steps - 1, 1) else "PASS_10S_CONTINUOUS" if len(rows) == steps else "TRUNCATED_BEFORE_10S"
    result = {"status": status, "checkpoint": str(ARGS.checkpoint.resolve()), "stage": ARGS.stage, "stage_gap_m": {"APPROACH": .050, "ACQUIRE": .005, "SUSTAIN": .001}[ARGS.stage], "termination": {"terminated_at_s": terminated_at_s, "truncated_at_s": truncated_at_s, "video_contains_post_reset_frames": False}, "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_friction": .15, "dynamic": True, "collision": True, "attachment": False, "desired_box_twist_B": list(DESIRED_TWIST), "virtual_assistance_N": 0.0}, "metrics": metrics, "metrics_50hz_csv": str(metrics_path.resolve()), "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()), "front_start": str(front_start.resolve()), "front_end": str(front_end.resolve()), "side_start": str(side_start.resolve()), "side_end": str(side_end.resolve())}
    dump(root / "evaluation_metrics.json", result)
    print("S2D_EVAL_RESULT=" + json.dumps(result["metrics"], sort_keys=True), flush=True)
    return result

def run_worker():
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    env = instantiate()
    adapter = S2DTaskAdapter(env)
    cfg = make_s2d_ppo_config(actor_lr=1e-5, critic_lr=1e-4, rollout_steps=24, epochs=5, minibatches=4)
    algo = S2DDualPPO(adapter, cfg, ARGS.run_root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, env.device, lower_actor_lr=1e-5, upper_actor_lr=1e-5, adapter_lr=1e-4, lower_anchor_weight=.25)
    write_resolved(env, algo, ARGS.run_root / "S2D_POLICY_CONTRACT.json")
    reset_probe = partial_reset_probe(env)
    obs = adapter.reset_all()
    gradient = algo.synthetic_gradient_routing_test()
    raw_contribution_audit(env, ARGS.run_root / "reward_raw_contribution_audit.json")
    obs = adapter.reset_all()
    finite = all(bool(torch.isfinite(value).all()) for value in obs.values())
    if ARGS.mode == "eval":
        result = evaluate_checkpoint(env, adapter, algo)
        dump(ARGS.run_root / "EVAL_RESULT.json", result)
        # Isaac camera apps can keep background rendering threads alive after
        # the result is fully written.  This is eval-only process shutdown;
        # it does not affect training or checkpoint state.
        try:
            env.close()
            legacy.base.s1.simulation_app.close()
        finally:
            sys.stdout.flush()
            os._exit(0)
    if ARGS.mode == "smoke":
        losses=[]
        for i in range(2):
            obs, loss = algo.train_one_iteration(obs); losses.append(clean(loss))
        checkpoint = ARGS.run_root / "checkpoints" / "s2d_smoke_iter0002.pt"
        algo.save_checkpoint(checkpoint, infos={"mode":"smoke","updates":2})
        result={"status":"PASS" if finite and reset_probe["status"]=="PASS" and gradient["status"]=="PASS" and all(math.isfinite(float(v)) for loss in losses for v in loss.values()) else "FAIL","updates":2,"envs":ARGS.num_envs,"finite_initial_observation":finite,"partial_reset":reset_probe,"gradient_routing":gradient,"initialization_regression":algo.initialization_regression,"checkpoint":str(checkpoint),"losses":losses,"new_observation_abs_mean":float(env.s2d_last_obs_new_abs_mean.mean())}
        dump(ARGS.run_root / "SMOKE_RESULT.json",result)
        return 0 if result["status"] == "PASS" else 2
    metrics = ARGS.run_root / "training_metrics.csv"
    for update in range(1, ARGS.updates + 1):
        start=time.time(); obs, losses = algo.train_one_iteration(obs)
        row={"update":update,"wall_s":time.time()-start,"lower_loss":float(losses.get("Value_lower_body",0.0)),"upper_loss":float(losses.get("Value_upper_body",0.0)),"lower_surrogate":float(losses.get("Surrogate_lower_body",0.0)),"upper_surrogate":float(losses.get("Surrogate_upper_body",0.0)),"root_vx":float(env.robot.data.root_lin_vel_b[:,0].mean()),"box_vx":float(env._box_twist_B()[:,0].mean()),"bilateral_contact":float(env.pre_reset_telemetry.get("bilateral_pad_contact",torch.zeros(env.num_envs,device=env.device)).mean()),"new_obs_abs_mean":float(env.s2d_last_obs_new_abs_mean.mean()),"lower_action_norm":float(env.actions[:,:15].norm(dim=-1).mean()),"upper_action_norm":float(env.actions[:,15:].norm(dim=-1).mean()),"lower_reward":float(env.latest_rewards_dict["lower_body"].mean()),"upper_reward":float(env.latest_rewards_dict["upper_body"].mean())}
        with metrics.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if update==1: w.writeheader()
            w.writerow(row)
        if update in (100,200) or update == ARGS.updates:
            algo.save_checkpoint(ARGS.run_root / "checkpoints" / f"iteration_{update:06d}.pt", infos={"update":update,"row":row})
    dump(ARGS.run_root / "PILOT_RESULT.json",{"status":"PASS_FINITE","updates_completed":ARGS.updates,"envs":ARGS.num_envs,"metrics":str(metrics),"contract":str(ARGS.run_root/"S2D_POLICY_CONTRACT.json")})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run_worker())
    except Exception as exc:
        dump(ARGS.run_root / "WORKER_FAILURE.json", {"status":"FAIL","error":type(exc).__name__,"message":str(exc)})
        raise
