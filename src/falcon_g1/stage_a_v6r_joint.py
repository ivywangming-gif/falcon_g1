"""Faithful 50-Hz FALCON joint dual-agent PPO for Stage-A V6R.

V6R keeps the established hard-routed experts but restores the time contract
of the recovered FALCON actors: both lower and upper actions, previous-action
fields, and the five-frame actor history advance at 50 Hz while PhysX remains
at 200 Hz.  The immutable q0 pair remains an exact recovered official route.

Only the PUSH route is trainable.  Its lower and upper agents have independent
critics and update from the same whole-body rollout.  There is no box, contact
task, force curriculum, observation-schema change, action-schema change, or
modification of the frozen official ONNX.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Callable

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from falcon_g1.stage_a_falcon_backend import StageAFreshPPOMultiActorCritic
from falcon_g1.stage_a_residual_adapter import custom_reference_mask
from falcon_g1.stage_a_v5_moe import (
    V5_STABILITY_DIM,
    HardRoutedMoELowerActor,
    StageAV5MoEPushTask,
    StageAV5MoEPPOMultiActorCritic,
)
from falcon_g1.stage_a_v6_joint import HardRoutedV6UpperActor


class StageAV6RFalconJointTask(StageAV5MoEPushTask):
    """Direct-final V5 reset/task with V6R 50-Hz and vx-reward contracts."""

    def __init__(self, config, device):
        stage = config.get("stage_a", {})
        if not bool(stage.get("v6r_faithful_joint_enabled", False)):
            raise ValueError("V6R_JOINT_TASK_REQUIRES_EXPLICIT_ENABLE")
        if bool(stage.get("v5_serial_training", False)):
            raise ValueError("V6R_FORBIDS_V5_SERIAL_TRAINING")
        super().__init__(config, device)
        if abs(float(self.sim_dt) - 0.005) > 1.0e-9 or abs(float(self.dt) - 0.020) > 1.0e-9:
            raise ValueError(f"V6R_50HZ_DT_CONTRACT_FAILED:sim={self.sim_dt},control={self.dt}")
        self.stage_a_v6r_vx_sigma = float(stage.get("v6r_push_vx_tracking_sigma", 0.01))
        if not (0.0 < self.stage_a_v6r_vx_sigma < 0.25):
            raise ValueError("V6R_PUSH_VX_TRACKING_SIGMA_INVALID")

    def _reward_tracking_lin_vel_x(self):
        """Keep official q0 reward; sharpen only the final PUSH route.

        The original FALCON sigma=0.25 gives 0.916 raw reward at vx=.447 for
        a .3 command.  That makes a visible overspeed nearly reward-neutral.
        V6R uses the identical exponential form but sigma=.01 only where the
        custom final task is active; q0/default anchors retain the official
        formula unchanged.
        """

        official = super()._reward_tracking_lin_vel_x()
        error_sq = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        push = torch.exp(-error_sq / self.stage_a_v6r_vx_sigma)
        return torch.where(self.stage_a_adaptation_mask, push, official)

    def _compute_reward(self):
        result = super()._compute_reward()
        if "termination" in self.reward_scales:
            shared = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf["upper_body"] += shared
            if self.stage_a_reward_logging_enabled:
                self.log_dict["stage_a_reward_raw_v6r_shared_termination"] = (
                    self._reward_termination().detach().float()
                )
                self.log_dict["stage_a_reward_weighted_v6r_shared_termination"] = shared.detach()
        return result


class StageAV6RFalconJointPPO(StageAV5MoEPPOMultiActorCritic):
    """Two complete PUSH agents updating together at the native 50-Hz tick."""

    def __init__(self, *args, **kwargs):
        self.v6r_joint_installed = False
        self.last_v6r_timing: dict[str, object] = {}
        self.last_v6r_loss_masks: dict[str, object] = {}
        self.last_v6r_routing: dict[str, object] = {}
        super().__init__(*args, **kwargs)

    def install_v6r_joint_agents(self) -> None:
        if self.v6r_joint_installed:
            raise RuntimeError("V6R_JOINT_AGENTS_ALREADY_INSTALLED")
        if self.v5_moe_installed:
            raise RuntimeError("V6R_CANNOT_INSTALL_ON_V5_SERIAL_AGENTS")
        lower = self.actors["lower_body"]
        upper = self.actors["upper_body"]
        self.actors["lower_body"] = HardRoutedMoELowerActor(lower).to(self.device)
        self.actors["upper_body"] = HardRoutedV6UpperActor(upper).to(self.device)
        self.v6r_joint_installed = True
        self.set_actor_branch_updates_enabled(True, True)
        lower_trainable = [parameter for parameter in self.actors["lower_body"].parameters() if parameter.requires_grad]
        upper_trainable = [parameter for parameter in self.actors["upper_body"].parameters() if parameter.requires_grad]
        if not lower_trainable or not upper_trainable:
            raise RuntimeError("V6R_JOINT_TRAINABLE_PUSH_BRANCH_MISSING")
        weight_decay = float(self.config.get("weight_decay", 0.01))
        self.actor_optimizers["lower_body"] = optim.AdamW(
            lower_trainable, lr=self.actor_learning_rates["lower_body"], weight_decay=weight_decay
        )
        self.actor_optimizers["upper_body"] = optim.AdamW(
            upper_trainable, lr=self.actor_learning_rates["upper_body"], weight_decay=weight_decay
        )

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool) -> None:
        if not self.v6r_joint_installed:
            return StageAFreshPPOMultiActorCritic.set_actor_branch_updates_enabled(self, lower_body, upper_body)
        enabled = {"lower_body": bool(lower_body), "upper_body": bool(upper_body)}
        self.actor_updates_by_key = enabled
        self.actor_updates_enabled = any(enabled.values())
        lower = self.actors["lower_body"]
        for parameter in lower.q0_actor.parameters():
            parameter.requires_grad_(False)
        for parameter in lower.push_actor.parameters():
            parameter.requires_grad_(enabled["lower_body"])
        for parameter in lower.stability_branch.parameters():
            parameter.requires_grad_(enabled["lower_body"])
        upper = self.actors["upper_body"]
        for parameter in upper.q0_actor.parameters():
            parameter.requires_grad_(False)
        for parameter in upper.push_actor.parameters():
            parameter.requires_grad_(enabled["upper_body"])

    def _multi_actor_critic_rollout_step(self, obs_dict):
        if not self.v6r_joint_installed:
            return super()._multi_actor_critic_rollout_step(obs_dict)
        actor_obs = obs_dict["actor_obs"]
        critic_obs = obs_dict["critic_obs"]
        stability = self._v5_stability_from_critic(critic_obs)
        lower = self.actors["lower_body"]
        upper = self.actors["upper_body"]
        lower_actions = lower.act(actor_obs, stability_state=stability)
        upper_actions = upper.act(actor_obs)
        actions_dict = {"lower_body": lower_actions, "upper_body": upper_actions}
        for key, actor in (("lower_body", lower), ("upper_body", upper)):
            transition = getattr(self.multi_transitions, "transition_" + key)
            actions = actions_dict[key]
            transition.actions = actions
            transition.actions_log_prob = actor.get_actions_log_prob(actions).detach().unsqueeze(1)
            transition.action_mean = actor.action_mean.detach()
            transition.action_sigma = actor.action_std.detach()
            transition.values = self.critic_evaluation(critic_obs, key)
            transition.actor_obs = actor_obs
            transition.critic_obs = critic_obs
        self.last_v6r_routing = {
            "lower": lower.routing_audit(actor_obs, stability),
            "upper": upper.routing_audit(actor_obs),
        }
        self.last_v6r_timing = {
            "physics_hz": 200,
            "lower_control_hz": 50,
            "upper_control_hz": 50,
            "physics_steps_per_lower_action": 4,
            "physics_steps_per_upper_action": 4,
            "actor_history_frames": 5,
            "actor_history_span_s_at_50hz": 0.100,
            "previous_action_updates_per_s": 50,
            "action_hold": "both 29-D actions are sampled once per 20-ms control tick and held for exactly four physics steps",
        }
        return actions_dict

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if torch.any(mask):
            return values[mask].mean()
        return values.sum() * 0.0

    def _compute_ppo_loss(self, policy_state_dict, key):
        if not self.v6r_joint_installed:
            return super()._compute_ppo_loss(policy_state_dict, key)
        actions = policy_state_dict["actions_" + key]
        target_values = policy_state_dict["values_" + key]
        advantages = torch.squeeze(policy_state_dict["advantages_" + key])
        returns = policy_state_dict["returns_" + key]
        old_log_prob = policy_state_dict["actions_log_prob_" + key]
        old_mu = policy_state_dict["action_mean_" + key]
        old_sigma = policy_state_dict["action_sigma_" + key]
        actor_obs = policy_state_dict["actor_obs"]
        critic_obs = policy_state_dict["critic_obs"]
        actor = self.actors[key]
        if key == "lower_body":
            actor.act(actor_obs, stability_state=self._v5_stability_from_critic(critic_obs))
        else:
            actor.act(actor_obs)
        log_prob = actor.get_actions_log_prob(actions)
        value = self.critics[key].evaluate(critic_obs)
        mu, sigma, entropy = actor.action_mean, actor.action_std, actor.entropy
        policy_mask = custom_reference_mask(actor_obs)
        with torch.no_grad():
            kl_per_sample = torch.sum(
                torch.log(sigma / old_sigma + 1.0e-5)
                + (torch.square(old_sigma) + torch.square(old_mu - mu)) / (2.0 * torch.square(sigma) + 1.0e-5)
                - 0.5,
                dim=-1,
            )
            kl = self._masked_mean(kl_per_sample, policy_mask)
        log_ratio = log_prob - torch.squeeze(old_log_prob)
        # Same numerical guard as V6: it only prevents exp overflow before
        # PPO's ordinary ratio clipping; valid in-range gradients are exact.
        ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = self._masked_mean(torch.maximum(surrogate, surrogate_clipped), policy_mask)
        if self.use_clipped_value_loss:
            value_clipped = target_values + (value - target_values).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.maximum((value - returns).pow(2), (value_clipped - returns).pow(2)).mean()
        else:
            value_loss = (returns - value).pow(2).mean()
        entropy_loss = self._masked_mean(entropy, policy_mask)
        actor_loss = surrogate_loss - self.entropy_coef * entropy_loss
        self.last_v6r_loss_masks[key] = {
            "batch": int(policy_mask.numel()),
            "push_route_count": int(policy_mask.sum().item()),
            "policy_sample_count": int(policy_mask.sum().item()),
            "policy_sample_fraction": float(policy_mask.float().mean().item()),
            "critic_uses_all_50hz_states": True,
            "log_ratio_abs_p99": float(torch.quantile(log_ratio.detach().abs(), 0.99).item()),
            "log_ratio_exponent_clamp_fraction": float((log_ratio.detach().abs() > 20.0).float().mean().item()),
            "clip_fraction": float(
                self._masked_mean(
                    ((ratio.detach() < (1.0 - self.clip_param)) | (ratio.detach() > (1.0 + self.clip_param))).float(),
                    policy_mask,
                ).item()
            ),
            "advantage_mean": float(self._masked_mean(advantages.detach(), policy_mask).item()),
            "advantage_std": float(
                advantages.detach()[policy_mask].std(unbiased=False).item() if torch.any(policy_mask) else 0.0
            ),
        }
        return actor_loss, self.value_loss_coef * value_loss, value_loss, surrogate_loss, entropy_loss, kl

    def learn_bounded(
        self,
        iterations: int,
        deadline_epoch_s: float,
        on_iteration: Callable[[int, dict], None] | None = None,
    ) -> bool:
        def callback(iteration: int, stat: dict) -> None:
            stat["v6r_joint_timing"] = dict(self.last_v6r_timing)
            stat["v6r_policy_masks"] = dict(self.last_v6r_loss_masks)
            stat["v6r_hard_routing"] = dict(self.last_v6r_routing)
            if hasattr(self.env, "stage_a_v5_state_summary"):
                stat["v6r_whole_body_stability"] = self.env.stage_a_v5_state_summary()
            if on_iteration is not None:
                on_iteration(iteration, stat)
        return StageAFreshPPOMultiActorCritic.learn_bounded(
            self, iterations, deadline_epoch_s, on_iteration=callback
        )

    @torch.no_grad()
    def act_inference(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor | None = None):
        if not self.v6r_joint_installed:
            return StageAFreshPPOMultiActorCritic.act_inference(self, actor_obs)
        if critic_obs is None:
            stability = torch.zeros(actor_obs.shape[0], V5_STABILITY_DIM, dtype=actor_obs.dtype, device=actor_obs.device)
        else:
            stability = self._v5_stability_from_critic(critic_obs)
        return torch.cat(
            (
                self.actors["lower_body"].act_inference(actor_obs, stability_state=stability),
                self.actors["upper_body"].act_inference(actor_obs),
            ),
            dim=-1,
        )


class V6RCombinedDeploymentPolicy(nn.Module):
    """The existing 575-D actor plus 11-D live stability wrapper."""

    def __init__(self, lower: HardRoutedMoELowerActor, upper: HardRoutedV6UpperActor):
        super().__init__()
        self.lower = lower
        self.upper = upper

    def forward(self, actor_obs: torch.Tensor, stability_state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (self.lower.act_inference(actor_obs, stability_state=stability_state), self.upper.act_inference(actor_obs)),
            dim=-1,
        )


__all__ = [
    "StageAV6RFalconJointTask",
    "StageAV6RFalconJointPPO",
    "V6RCombinedDeploymentPolicy",
]
