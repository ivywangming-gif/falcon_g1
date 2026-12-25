"""Stage-A V6 joint dual-agent pushing locomotion.

V6 deliberately replaces V5's serial lower-only/upper-only phases with two
complete PUSH experts trained on the same whole-body rollout.  The q0 route is
still a hard, immutable copy of the exact recovered FALCON actors.  The PUSH
route owns a complete lower actor (plus the V5 live stability branch) and a
complete copied upper actor.  No actor observation, action, PD, mapping, USD,
box, or external-force contract is changed.

The environment runs at 200 Hz physics and has a 100 Hz control tick.  Upper
actions are sampled on every control tick; lower actions are sampled only on
alternate ticks and held for the intervening tick.  A per-sample storage mask
ensures that the held lower action is not counted twice in PPO's policy loss.
Critics still see every 100 Hz state/reward transition.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Callable

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from falcon_g1.stage_a_falcon_backend import StageAFreshPPOMultiActorCritic
from falcon_g1.stage_a_residual_adapter import OBSERVATION_DIM, UPPER_ACTION_DIM, custom_reference_mask
from falcon_g1.stage_a_v5_moe import (
    V5_STABILITY_DIM,
    HardRoutedMoELowerActor,
    StageAV5MoEPushTask,
    StageAV5MoEPPOMultiActorCritic,
)


class StageAV6JointPushTask(StageAV5MoEPushTask):
    """V5's trusted direct-final reset, with V6's explicitly shared terminal cost.

    The parent supplies the calibrated physical-palm FK, persistent target
    callback, direct verified-q0 gait-phase resets, and no-force simulator
    path.  V6 keeps termination as a common whole-body outcome: the ordinary
    native term remains in the lower reward group and the identical weighted
    term is mirrored into the upper reward group after native aggregation.
    """

    def __init__(self, config, device):
        stage = config.get("stage_a", {})
        if not bool(stage.get("v6_joint_dual_agent_enabled", False)):
            raise ValueError("V6_JOINT_TASK_REQUIRES_EXPLICIT_ENABLE")
        if bool(stage.get("v5_serial_training", False)):
            raise ValueError("V6_FORBIDS_V5_SERIAL_TRAINING")
        super().__init__(config, device)
        if abs(float(self.dt) - 0.010) > 1.0e-9:
            raise ValueError(f"V6_UPPER_CONTROL_DT_MUST_BE_10MS:{self.dt}")

    def _compute_reward(self):
        result = super()._compute_reward()
        if "termination" in self.reward_scales:
            shared = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf["upper_body"] += shared
            # Do not add this to episode_sums["termination"] a second time:
            # it is one physical terminal event intentionally credited to both
            # critics, not two simulator events.
            if self.stage_a_reward_logging_enabled:
                # The native termination tensor may be integer typed.  The
                # upstream episode meter concatenates logged values and calls
                # mean() without dtype promotion, so keep this V6-only raw
                # telemetry explicitly floating just as the base Stage-A
                # logger does.
                self.log_dict["stage_a_reward_raw_v6_shared_termination"] = (
                    self._reward_termination().detach().float()
                )
                self.log_dict["stage_a_reward_weighted_v6_shared_termination"] = shared.detach()
        return result


class HardRoutedV6UpperActor(nn.Module):
    """Exact frozen q0 upper expert plus a full trainable PUSH upper actor."""

    def __init__(self, recovered_actor: nn.Module):
        super().__init__()
        self.q0_actor = deepcopy(recovered_actor).eval()
        self.push_actor = deepcopy(recovered_actor)
        for parameter in self.q0_actor.parameters():
            parameter.requires_grad_(False)
        if self.push_actor.actor.input_dim != OBSERVATION_DIM or self.push_actor.actor.output_dim != UPPER_ACTION_DIM:
            raise RuntimeError("V6_PUSH_UPPER_ACTOR_DIMENSION_MISMATCH")
        self.distribution: Normal | None = None
        self._last_route_push: torch.Tensor | None = None
        Normal.set_default_validate_args = False

    @property
    def actor(self):
        return self.push_actor.actor

    @property
    def std(self):
        return self.push_actor.std

    @property
    def action_mean(self):
        if self.distribution is None:
            raise RuntimeError("V6_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.mean

    @property
    def action_std(self):
        if self.distribution is None:
            raise RuntimeError("V6_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.stddev

    @property
    def entropy(self):
        if self.distribution is None:
            raise RuntimeError("V6_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.entropy().sum(dim=-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.q0_actor.eval()
        return self

    def reset(self, dones=None):
        del dones

    def _means_stds(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        route_push = custom_reference_mask(actor_obs)
        with torch.no_grad():
            q0_mean = self.q0_actor.act_inference(actor_obs)
        push_mean = self.push_actor.act_inference(actor_obs)
        mean = torch.where(route_push.unsqueeze(-1), push_mean, q0_mean)
        q0_std = self.q0_actor.std.to(dtype=mean.dtype, device=mean.device)
        push_std = self.push_actor.std.to(dtype=mean.dtype, device=mean.device)
        std = torch.where(route_push.unsqueeze(-1), mean * 0.0 + push_std, mean * 0.0 + q0_std)
        self._last_route_push = route_push.detach()
        return mean, std.clamp_min(1.0e-6), route_push

    def update_distribution(self, actor_obs: torch.Tensor):
        mean, std, _ = self._means_stds(actor_obs)
        self.distribution = Normal(mean, std)

    def act(self, actor_obs: torch.Tensor, **kwargs):
        del kwargs
        self.update_distribution(actor_obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        if self.distribution is None:
            raise RuntimeError("V6_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, actor_obs: torch.Tensor):
        mean, _, _ = self._means_stds(actor_obs)
        return mean

    @torch.no_grad()
    def routing_audit(self, actor_obs: torch.Tensor) -> dict[str, float]:
        routed = self.act_inference(actor_obs)
        official = self.q0_actor.act_inference(actor_obs)
        route = custom_reference_mask(actor_obs)
        q0 = ~route
        delta = (routed[q0] - official[q0]).abs() if torch.any(q0) else torch.zeros(1, device=actor_obs.device)
        return {
            "push_route_fraction": float(route.float().mean().item()),
            "q0_route_count": int(q0.sum().item()),
            "q0_mae_vs_exact_recovered": float(delta.mean().item()),
            "q0_max_abs_vs_exact_recovered": float(delta.max().item()),
            "hard_gate": "custom 575-D waist/upper reference nonzero => PUSH; q0 refs => Q0",
        }


class StageAV6JointDualPPO(StageAV5MoEPPOMultiActorCritic):
    """Joint PPO for 50 Hz lower / 100 Hz upper FALCON PUSH experts."""

    def __init__(self, *args, **kwargs):
        self.v6_joint_installed = False
        self.v6_control_tick = 0
        self._v6_lower_cached_action: torch.Tensor | None = None
        self._v6_force_lower_resample: torch.Tensor | None = None
        self._v6_current_lower_sample_mask: torch.Tensor | None = None
        self.last_v6_timing: dict[str, object] = {}
        self.last_v6_loss_masks: dict[str, object] = {}
        self.last_v6_routing: dict[str, object] = {}
        super().__init__(*args, **kwargs)

    def install_v6_joint_dual_agents(self) -> None:
        if self.v6_joint_installed:
            raise RuntimeError("V6_JOINT_AGENTS_ALREADY_INSTALLED")
        if self.v5_moe_installed:
            raise RuntimeError("V6_CANNOT_INSTALL_ON_V5_SERIAL_AGENTS")
        lower = self.actors["lower_body"]
        upper = self.actors["upper_body"]
        self.actors["lower_body"] = HardRoutedMoELowerActor(lower).to(self.device)
        self.actors["upper_body"] = HardRoutedV6UpperActor(upper).to(self.device)
        self.storage.register_key("v6_lower_sample_mask", shape=(1,), dtype=torch.bool)
        self.v6_joint_installed = True
        self.set_actor_branch_updates_enabled(True, True)
        lower_trainable = [parameter for parameter in self.actors["lower_body"].parameters() if parameter.requires_grad]
        upper_trainable = [parameter for parameter in self.actors["upper_body"].parameters() if parameter.requires_grad]
        if not lower_trainable or not upper_trainable:
            raise RuntimeError("V6_JOINT_TRAINABLE_PUSH_BRANCH_MISSING")
        weight_decay = float(self.config.get("weight_decay", 0.01))
        self.actor_optimizers["lower_body"] = optim.AdamW(
            lower_trainable, lr=self.actor_learning_rates["lower_body"], weight_decay=weight_decay
        )
        self.actor_optimizers["upper_body"] = optim.AdamW(
            upper_trainable, lr=self.actor_learning_rates["upper_body"], weight_decay=weight_decay
        )
        self.v6_control_tick = 0
        self._v6_lower_cached_action = None
        self._v6_force_lower_resample = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool) -> None:
        if not self.v6_joint_installed:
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

    def _v6_lower_sample_now(self) -> torch.Tensor:
        if self._v6_force_lower_resample is None:
            self._v6_force_lower_resample = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
        global_slow_tick = (self.v6_control_tick % 2) == 0
        if global_slow_tick or self._v6_lower_cached_action is None:
            return torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
        return self._v6_force_lower_resample.clone()

    def _multi_actor_critic_rollout_step(self, obs_dict):
        if not self.v6_joint_installed:
            return super()._multi_actor_critic_rollout_step(obs_dict)
        actor_obs = obs_dict["actor_obs"]
        critic_obs = obs_dict["critic_obs"]
        stability = self._v5_stability_from_critic(critic_obs)
        lower = self.actors["lower_body"]
        upper = self.actors["upper_body"]
        sample_mask = self._v6_lower_sample_now()
        # Refresh the lower distribution at the actual full-body state.  Held
        # rows deliberately keep their previous physical target, and are
        # excluded from its PPO actor loss by v6_lower_sample_mask.
        lower.update_distribution(actor_obs, stability_state=stability)
        sampled_lower = lower.distribution.sample()
        if self._v6_lower_cached_action is None:
            lower_actions = sampled_lower
            sample_mask = torch.ones_like(sample_mask)
        else:
            lower_actions = torch.where(sample_mask.unsqueeze(-1), sampled_lower, self._v6_lower_cached_action)
        self._v6_lower_cached_action = lower_actions.detach().clone()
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
        self._v6_current_lower_sample_mask = sample_mask.detach().clone()
        self.last_v6_routing = {
            "lower": lower.routing_audit(actor_obs, stability),
            "upper": upper.routing_audit(actor_obs),
        }
        self.last_v6_timing = {
            "physics_hz": 200,
            "upper_control_hz": 100,
            "lower_control_hz": 50,
            "physics_steps_per_upper_action": 2,
            "physics_steps_per_lower_action": 4,
            "control_tick": int(self.v6_control_tick),
            "lower_sample_fraction_this_tick": float(sample_mask.float().mean().item()),
            "actor_history_frames": 5,
            "actor_history_span_s_at_upper_100hz": 0.050,
        }
        self.v6_control_tick += 1
        return actions_dict

    def _process_env_step(self, rewards, dones, infos):
        if not self.v6_joint_installed:
            return super()._process_env_step(rewards, dones, infos)
        if self._v6_current_lower_sample_mask is None:
            raise RuntimeError("V6_LOWER_SAMPLE_MASK_MISSING")
        slot = int(self.storage.step)
        mask = self._v6_current_lower_sample_mask.detach().clone().unsqueeze(1)
        result = super()._process_env_step(rewards, dones, infos)
        self.storage.v6_lower_sample_mask[slot].copy_(mask)
        self._v6_force_lower_resample = dones.reshape(-1).bool().detach().clone()
        return result

    @staticmethod
    def _v6_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if torch.any(mask):
            return values[mask].mean()
        # Preserve a well-defined zero with the same autograd graph/device.
        return values.sum() * 0.0

    def _compute_ppo_loss(self, policy_state_dict, key):
        if not self.v6_joint_installed:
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
            stability = self._v5_stability_from_critic(critic_obs)
            actor.act(actor_obs, stability_state=stability)
        else:
            actor.act(actor_obs)
        log_prob = actor.get_actions_log_prob(actions)
        value = self.critics[key].evaluate(critic_obs)
        mu, sigma, entropy = actor.action_mean, actor.action_std, actor.entropy
        trainable_route = custom_reference_mask(actor_obs)
        if key == "lower_body":
            lower_sample = policy_state_dict["v6_lower_sample_mask"].reshape(-1).bool()
            policy_mask = trainable_route & lower_sample
        else:
            policy_mask = trainable_route
        with torch.no_grad():
            kl_per_sample = torch.sum(
                torch.log(sigma / old_sigma + 1.0e-5)
                + (torch.square(old_sigma) + torch.square(old_mu - mu)) / (2.0 * torch.square(sigma) + 1.0e-5)
                - 0.5,
                dim=-1,
            )
            kl = self._v6_masked_mean(kl_per_sample, policy_mask)
        # The lower action is intentionally held on its intervening 100-Hz
        # tick and is excluded from the lower actor loss.  Even so, PPO still
        # evaluates a full mixed batch (including reset-boundary states), and
        # an unconstrained ``exp(log_ratio)`` can overflow *before* the normal
        # PPO clip is applied.  Clamping only the exponent is loss-equivalent
        # outside PPO's [1-clip, 1+clip] region, while preventing an Inf
        # surrogate from turning a finite, clipped gradient into NaNs.
        log_ratio = log_prob - torch.squeeze(old_log_prob)
        safe_log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        ratio = torch.exp(safe_log_ratio)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = self._v6_masked_mean(torch.maximum(surrogate, surrogate_clipped), policy_mask)
        if self.use_clipped_value_loss:
            value_clipped = target_values + (value - target_values).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.maximum((value - returns).pow(2), (value_clipped - returns).pow(2)).mean()
        else:
            value_loss = (returns - value).pow(2).mean()
        entropy_loss = self._v6_masked_mean(entropy, policy_mask)
        actor_loss = surrogate_loss - self.entropy_coef * entropy_loss
        self.last_v6_loss_masks[key] = {
            "batch": int(policy_mask.numel()),
            "push_route_count": int(trainable_route.sum().item()),
            "policy_sample_count": int(policy_mask.sum().item()),
            "policy_sample_fraction": float(policy_mask.float().mean().item()),
            "critic_uses_all_100hz_states": True,
            "log_ratio_abs_p99": float(torch.quantile(log_ratio.detach().abs(), 0.99).item()),
            "log_ratio_exponent_clamp_fraction": float(
                (log_ratio.detach().abs() > 20.0).float().mean().item()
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
            stat["v6_joint_timing"] = dict(self.last_v6_timing)
            stat["v6_policy_masks"] = dict(self.last_v6_loss_masks)
            stat["v6_hard_routing"] = dict(self.last_v6_routing)
            if hasattr(self.env, "stage_a_v5_state_summary"):
                stat["v6_whole_body_stability"] = self.env.stage_a_v5_state_summary()
            if on_iteration is not None:
                on_iteration(iteration, stat)
        return StageAFreshPPOMultiActorCritic.learn_bounded(
            self, iterations, deadline_epoch_s, on_iteration=callback
        )

    @torch.no_grad()
    def act_inference(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor | None = None):
        if not self.v6_joint_installed:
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


class V6CombinedDeploymentPolicy(nn.Module):
    """Deployment wrapper preserving the existing 575-D + 11-D split."""

    def __init__(self, lower: HardRoutedMoELowerActor, upper: HardRoutedV6UpperActor):
        super().__init__()
        self.lower = lower
        self.upper = upper

    def forward(self, actor_obs: torch.Tensor, stability_state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                self.lower.act_inference(actor_obs, stability_state=stability_state),
                self.upper.act_inference(actor_obs),
            ),
            dim=-1,
        )


__all__ = [
    "HardRoutedV6UpperActor",
    "StageAV6JointDualPPO",
    "StageAV6JointPushTask",
    "V6CombinedDeploymentPolicy",
]
