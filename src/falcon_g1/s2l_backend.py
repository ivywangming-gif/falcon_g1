"""S2L broad upper-intervention robustness training.

The upper actor is replaced by a deterministic zero residual.  A fully
trainable lower FALCON actor receives ordinary 575-D observations while the
environment continuously samples safe 14-D upper references.  No object,
contact, force, palm reward, or task-specific upper reward is introduced.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Normal

from isaac_utils.rotations import quat_rotate, get_euler_xyz_in_tensor
from falcon_g1.stage_a_falcon_backend import StageANoBoxTask, StageAFreshPPOMultiActorCritic


PUSH_QREF = torch.tensor(
    [-2.23556501, 0.4644671, 0.5822228, 1.41658301, 1.84728962, 0.00945506, 0.56644409,
     -2.23511835, -0.46498878, -0.57979952, 1.41673286, -1.84494585, 0.0089532, -0.56663642],
    dtype=torch.float32,
)
PALM_FRAME_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")


class S2LZeroUpperActor(nn.Module):
    """No neural upper policy: always emit zero upper residual."""

    def __init__(self, action_dim=14, std=0.6):
        super().__init__()
        self.action_dim = action_dim
        self.register_buffer("std_buffer", torch.full((action_dim,), float(std)))
        self.distribution = None

    @property
    def std(self):
        return self.std_buffer

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    @property
    def actor(self):
        return self

    def reset(self, dones=None):
        del dones

    def train(self, mode=True):
        super().train(mode)
        return self

    def update_distribution(self, obs):
        mean = torch.zeros(obs.shape[0], self.action_dim, device=obs.device, dtype=obs.dtype)
        self.distribution = Normal(mean, mean * 0.0 + self.std_buffer.to(obs))

    def act(self, obs, **kwargs):
        del kwargs
        self.update_distribution(obs)
        # Deterministic zero is intentional: this is not an upper neural
        # policy and should never perturb the sampled target posture.
        return torch.zeros(obs.shape[0], self.action_dim, device=obs.device, dtype=obs.dtype)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, obs):
        return torch.zeros(obs.shape[0], self.action_dim, device=obs.device, dtype=obs.dtype)


class S2LBroadUpperPoseTask(StageANoBoxTask):
    """HOMIE-style broad upper target sampler with smooth transitions."""

    def __init__(self, config, device):
        self._s2l_bootstrap = True
        config.stage_a.mode = "POSTURE"
        super().__init__(config, device)
        self.stage_a_mode = "S2L"
        s2l = config.stage_a.get("s2l", {})
        self.s2l_rho_max = float(s2l.get("rho_max", 0.1))
        self.s2l_transition_s = float(s2l.get("transition_s", 1.5))
        self.s2l_joint_rate = float(s2l.get("joint_rate_rad_s", 2.0))
        self.s2l_joint_acc = float(s2l.get("joint_acc_rad_s2", 12.0))
        self.s2l_canary_kind = str(s2l.get("canary_kind", "train")).lower()
        self.s2l_upper_lower = self.simulator.dof_pos_limits[self.upper_dof_indices, 0].detach().clone()
        self.s2l_upper_upper = self.simulator.dof_pos_limits[self.upper_dof_indices, 1].detach().clone()
        self.s2l_nominal = self.simulator.dof_pos[:, self.upper_dof_indices].detach().clone()
        # Keep a generous but joint-limit-safe interior, as in HOMIE-style
        # target sampling; rho controls how far from nominal we travel.
        span = self.s2l_upper_upper - self.s2l_upper_lower
        self.s2l_safe_lower = self.s2l_upper_lower + 0.12 * span
        self.s2l_safe_upper = self.s2l_upper_upper - 0.12 * span
        self.s2l_target = self.s2l_nominal.clone()
        self.s2l_reference = self.s2l_nominal.clone()
        self.s2l_prev_ref_vel = torch.zeros_like(self.s2l_reference)
        self.s2l_target_rho = torch.zeros(self.num_envs, device=self.device)
        self.s2l_target_kind = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.s2l_last_q_error = torch.zeros(self.num_envs, device=self.device)
        self.s2l_last_roll = torch.zeros(self.num_envs, device=self.device)
        self.s2l_last_pitch = torch.zeros(self.num_envs, device=self.device)
        self._load_palm_calibration()
        self._s2l_bootstrap = False
        self._s2l_assign(torch.arange(self.num_envs, device=self.device))
        self._s2l_update_reference(force_reset=True)

    def _load_palm_calibration(self):
        import json
        payload = json.loads(PALM_FRAME_JSON.read_text())
        offsets, frames = [], []
        for side in ("left", "right"):
            offsets.append(payload[side]["p_palm_local"])
            frame = torch.as_tensor(payload[side]["frame_from_link"], dtype=torch.float32)
            frame[:, 0] *= -1.0; frame[:, 1] *= -1.0
            frames.append(frame)
        self.s2l_palm_offset = torch.stack([torch.as_tensor(x, device=self.device) for x in offsets])
        self.s2l_palm_frame = torch.stack([x.to(self.device) for x in frames])
        self.left_hand_link_index = getattr(self, "left_hand_link_index", getattr(self, "left_hand", 0))
        self.right_hand_link_index = getattr(self, "right_hand_link_index", getattr(self, "right_hand", 0))

    def _palm_state(self):
        ids = (self.left_hand_link_index, self.right_hand_link_index)
        hp = torch.stack([self.simulator._rigid_body_pos[:, i, :] for i in ids], dim=1)
        hq = torch.stack([self.simulator._rigid_body_rot[:, i, :] for i in ids], dim=1)
        anchors = torch.stack([hp[:, s] + quat_rotate(hq[:, s], self.s2l_palm_offset[s].expand(self.num_envs, -1), True) for s in range(2)], dim=1)
        normals = torch.stack([quat_rotate(hq[:, s], self.s2l_palm_frame[s, :, 0].expand(self.num_envs, -1), True) for s in range(2)], dim=1)
        return anchors, torch.nn.functional.normalize(normals, dim=-1)

    def _sample_random_target(self, n):
        u = torch.rand(n, 14, device=self.device)
        broad = self.s2l_safe_lower.unsqueeze(0) + u * (self.s2l_safe_upper - self.s2l_safe_lower).unsqueeze(0)
        rho = torch.rand(n, device=self.device) * self.s2l_rho_max
        nominal = self.s2l_nominal[:1].expand(n, -1)
        target = nominal + rho[:, None] * (broad - nominal)
        return target, rho

    def _s2l_assign(self, env_ids):
        if env_ids.numel() == 0:
            return
        n = int(env_ids.numel())
        kind = torch.zeros(n, dtype=torch.long, device=self.device)
        if self.s2l_canary_kind == "random":
            target, rho = self._sample_random_target(n)
            kind.fill_(1)
        elif self.s2l_canary_kind == "push":
            target = PUSH_QREF.to(self.device).unsqueeze(0).expand(n, -1).clone()
            rho = torch.ones(n, device=self.device)
            kind.fill_(2)
        else:
            target = self.s2l_nominal[:1].expand(n, -1).clone()
            rho = torch.zeros(n, device=self.device)
            if self.s2l_canary_kind == "train":
                target, rho = self._sample_random_target(n)
                kind.fill_(1)
                # Keep a nominal anchor subset, while exposing the lower
                # policy to broad random upper interventions elsewhere.
                nominal_mask = torch.rand(n, device=self.device) < 0.30
                if torch.any(nominal_mask):
                    target[nominal_mask] = self.s2l_nominal[:1]
                    rho[nominal_mask] = 0.0
                    kind[nominal_mask] = 0
        self.s2l_target[env_ids] = target
        self.s2l_target_rho[env_ids] = rho
        self.s2l_target_kind[env_ids] = kind
        self.s2l_reference[env_ids] = self.s2l_nominal[:1]
        self.s2l_prev_ref_vel[env_ids] = 0.0

    def _stage_a_assign(self, env_ids):
        if getattr(self, "_s2l_bootstrap", False):
            return super()._stage_a_assign(env_ids)
        if getattr(self, "_stage_a_bootstrap", False):
            return super()._stage_a_assign(env_ids)
        self._s2l_assign(env_ids)

    def _resample_commands(self, env_ids):
        if env_ids.numel() == 0:
            return
        self.commands[env_ids, 0] = 0.3
        self.commands[env_ids, 1:4] = 0.0
        self.commands[env_ids, 4] = 1.0
        self.tapping_in_place[env_ids, 0] = 1.0
        self.commands[env_ids, 5:8] = 0.0
        self.commands[env_ids, 8] = self.config.rewards.desired_base_height
        self._s2l_assign(env_ids)

    def _stage_a_apply_persistent_commands(self):
        self.commands[:, 0] = 0.3; self.commands[:, 1:4] = 0.0; self.commands[:, 4] = 1.0
        self.tapping_in_place[:, 0] = 1.0; self.commands[:, 5:8] = 0.0
        self.commands[:, 8] = self.config.rewards.desired_base_height

    def _s2l_update_reference(self, force_reset=False):
        elapsed = self.episode_length_buf.float() * float(self.dt)
        x = (elapsed / max(self.s2l_transition_s, 1.0e-6)).clamp(0.0, 1.0)
        smooth = x * x * x * (x * (x * 6.0 - 15.0) + 10.0)  # minimum jerk
        desired = self.s2l_nominal + smooth[:, None] * (self.s2l_target - self.s2l_nominal)
        if not force_reset:
            vel = (desired - self.s2l_reference) / max(float(self.dt), 1.0e-6)
            acc = ((vel - self.s2l_prev_ref_vel) / max(float(self.dt), 1.0e-6)).clamp(-self.s2l_joint_acc, self.s2l_joint_acc)
            vel = self.s2l_prev_ref_vel + acc * float(self.dt)
            desired = self.s2l_reference + vel * float(self.dt)
            self.s2l_prev_ref_vel.copy_(vel.detach())
        else:
            self.s2l_prev_ref_vel.zero_()
        desired = torch.maximum(torch.minimum(desired, self.s2l_upper_upper.unsqueeze(0)), self.s2l_upper_lower.unsqueeze(0))
        self.s2l_reference.copy_(desired.detach())
        self.ref_upper_dof_pos.copy_(desired)
        self.stage_a_target_upper_dof_pos.copy_(desired)
        self.stage_a_desired_upper_dof_pos.copy_(desired)
        self.stage_a_ref_after_override.copy_(desired)
        q = self.simulator.dof_pos[:, self.upper_dof_indices]
        self.s2l_last_q_error.copy_(torch.linalg.vector_norm(q - desired, dim=-1))
        rpy = get_euler_xyz_in_tensor(self.simulator._rigid_body_rot[:, self.torso_index])
        self.s2l_last_roll.copy_(rpy[:, 0]); self.s2l_last_pitch.copy_(rpy[:, 1])

    def _stage_a_apply_persistent_ref(self):
        self._s2l_update_reference(force_reset=False)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        self._s2l_assign(env_ids)
        self._s2l_update_reference(force_reset=True)

    def _pre_compute_observations_callback(self, debug=False):
        super()._pre_compute_observations_callback(debug)

    def stage_a_distribution(self):
        return {"S2L_random_upper_pose": int(self.num_envs), "rho_max": self.s2l_rho_max,
                "nominal_fraction": float((self.s2l_target_kind == 0).float().mean().item())}

    def stage_a_command_summary(self):
        return {"count": int(self.num_envs), "command_vx_mps": 0.3, "walking_flag": 1,
                "rho_max": self.s2l_rho_max, "target_kind_hist": {
                    "nominal": int((self.s2l_target_kind == 0).sum().item()),
                    "random": int((self.s2l_target_kind == 1).sum().item()),
                    "push": int((self.s2l_target_kind == 2).sum().item()),
                }}

    def s2l_canary_metrics(self):
        anchors, normals = self._palm_state()
        target = PUSH_QREF.to(self.device)
        # Push geometry is evaluated against the fixed push q target's actual
        # palm geometry; no palm term enters training reward.
        qerr_push = torch.linalg.vector_norm(self.simulator.dof_pos[:, self.upper_dof_indices] - target.unsqueeze(0), dim=-1)
        normal_err = torch.acos(torch.clamp(normals[..., 0], -1.0 + 1e-6, 1.0 - 1e-6))
        symmetry = torch.abs(anchors[:, 0, 1] + anchors[:, 1, 1]) + torch.abs(anchors[:, 0, 2] - anchors[:, 1, 2])
        return {"rho": self.s2l_rho_max, "root_vx_mps": float(self.base_lin_vel[:, 0].mean().item()),
                "q_target_tracking_error_rad": float(self.s2l_last_q_error.mean().item()),
                "roll_deg": float(torch.rad2deg(self.s2l_last_roll).mean().item()),
                "pitch_deg": float(torch.rad2deg(self.s2l_last_pitch).mean().item()),
                "push_q_error_rad": float(qerr_push.mean().item()),
                "push_palm_normal_error_deg": float(torch.rad2deg(normal_err).mean().item()),
                "push_palm_symmetry_m": float(symmetry.mean().item()),
                "push_virtual_clearance_m": 0.07624613079838227}


class S2LLowerRobustPPO(StageAFreshPPOMultiActorCritic):
    """Train lower actor fully, with a nominal-only official KL anchor."""

    def install_s2l_lower(self, official_lower, anchor_lambda=0.10):
        self.s2l_official_lower = copy.deepcopy(official_lower).to(self.device).eval()
        for p in self.s2l_official_lower.parameters(): p.requires_grad_(False)
        # Replace the upper neural actor with a deterministic zero branch.
        self.actors["upper_body"] = S2LZeroUpperActor().to(self.device)
        self.s2l_anchor_lambda = float(anchor_lambda)
        self.s2l_installed = True
        self.set_actor_branch_updates_enabled(True, False)

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool):
        self.actor_updates_by_key = {"lower_body": bool(lower_body), "upper_body": False}
        self.actor_updates_enabled = bool(lower_body)
        if not getattr(self, "s2l_installed", False):
            return super().set_actor_branch_updates_enabled(lower_body, upper_body)
        for p in self.actors["lower_body"].parameters(): p.requires_grad_(bool(lower_body))
        for p in self.actors["upper_body"].parameters(): p.requires_grad_(False)

    def _compute_ppo_loss(self, policy_state_dict, key):
        losses = list(super()._compute_ppo_loss(policy_state_dict, key))
        if key != "lower_body" or not hasattr(self, "s2l_official_lower"):
            return tuple(losses)
        obs = policy_state_dict["actor_obs"]
        with torch.no_grad():
            ref = self.s2l_official_lower.act_inference(obs)
        mu = self.actors[key].action_mean
        # ref_upper_dof_pos occupies the final frame's 14-D field in the
        # pinned 575-D observation.  Near-zero references are nominal samples;
        # only those receive the behavior/KL anchor.
        frame = 115 * 4
        # sorted-frame field offsets: actions 0, base_ang_vel 29, command_ang_vel 32,
        # command_base_height 33, command_lin_vel 34, command_stand 36,
        # command_waist_dofs 37, dof_pos 40, dof_vel 69, projected_gravity 98,
        # ref_upper_dof_pos 101.
        ref_obs = obs[:, frame + 101:frame + 115]
        nominal = torch.linalg.vector_norm(ref_obs, dim=-1) < 0.05
        if torch.any(nominal):
            std = self.actors[key].std.to(mu).clamp_min(1e-4)
            anchor = 0.5 * torch.square((mu - ref) / std).mean(dim=-1)
            weighted = self.s2l_anchor_lambda * anchor[nominal].mean()
            losses[0] = losses[0] + weighted
            self.last_s2l_anchor = float(weighted.detach().item())
        else:
            self.last_s2l_anchor = 0.0
        return tuple(losses)


__all__ = ["S2LBroadUpperPoseTask", "S2LLowerRobustPPO", "S2LZeroUpperActor"]
