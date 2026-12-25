"""S1U: frozen-official-lower, upper-only FALCON PPO.

S1U deliberately keeps the local FALCON multi-actor PPO and rollout storage
implementation in the control path.  The physical environment is still one
29-DoF rollout, but its 15-D lower action is deterministically produced by an
official recovered actor that is never optimized.  Only the task-specific
14-D upper actor and its private critic have a reward, GAE, PPO loss, or
optimizer.

This module is intentionally independent from the historical S1R trainer so a
S1U experiment cannot accidentally resume or update an S1R lower policy.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn, optim

from humanoidverse.agents.decouple.ppo_decoupled_wbc_ma import PPOMultiActorCritic
from humanoidverse.agents.modules.data_utils import RolloutStorage

from .s1r_dual_ppo import (
    CRITIC_OBS_DIM,
    LOWER_ACTION_DIM,
    LOWER_OBS_DIM,
    OFFICIAL_OUTPUT_EQUIVALENCE_ATOL,
    UPPER_ACTION_DIM,
    UPPER_OBJECT_OBS_DIM,
    UPPER_OBS_DIM,
    ConfigNode,
    S1RCritic,
    S1RGaussianActor,
    build_recovered_s1r_actors,
)


UPPER_KEY = "upper_body"


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Stable exact digest for actor integrity checks across a training run."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"S1U_NON_TENSOR_STATE_ENTRY:{name}")
        cpu = value.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu.dtype).encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("utf-8"))
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def module_sha256(module: nn.Module) -> str:
    return state_dict_sha256(module.state_dict())


def _module_grad_norm(module: nn.Module) -> float:
    values = [parameter.grad.detach().square().sum() for parameter in module.parameters() if parameter.grad is not None]
    return float(torch.sqrt(torch.stack(values).sum())) if values else 0.0


def _clone_state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


class S1UTaskAdapter:
    """Expose only upper PPO state while composing frozen lower actions safely."""

    def __init__(self, physical_env):
        self.physical_env = physical_env
        self.num_envs = physical_env.num_envs
        self.device = physical_env.device
        self.frozen_lower_actor: S1RGaussianActor | None = None
        self.current_lower_obs: torch.Tensor | None = None
        self.last_lower_action = torch.zeros(self.num_envs, LOWER_ACTION_DIM, device=self.device)
        self.config = ConfigNode(
            num_envs=self.num_envs,
            robot=ConfigNode(
                body_keys=[UPPER_KEY],
                # The local FALCON MA base still reads both physical dimensions;
                # only ``upper_body`` is listed in body_keys / PPO storage.
                lower_body_actions_dim=LOWER_ACTION_DIM,
                upper_body_actions_dim=UPPER_ACTION_DIM,
                actions_dim=UPPER_ACTION_DIM,
                algo_obs_dim_dict={"actor_obs": UPPER_OBS_DIM, "critic_obs": CRITIC_OBS_DIM},
            ),
            obs=ConfigNode(history_length={"actor_obs": 1, "critic_obs": 1}),
            rewards=ConfigNode(reward_groups={UPPER_KEY: []}, reward_weights={UPPER_KEY: 1.0}),
        )

    def set_frozen_lower_actor(self, actor: S1RGaussianActor):
        self.frozen_lower_actor = actor
        self.frozen_lower_actor.eval()
        for parameter in self.frozen_lower_actor.parameters():
            parameter.requires_grad_(False)

    def _obs(self, raw: dict) -> dict:
        if "lower" not in raw or "upper" not in raw:
            raw = self.physical_env.latest_s1u_obs
        self.current_lower_obs = raw["lower"].detach().clone()
        return {
            "actor_obs": raw["upper"],
            "critic_obs": raw["critic"],
        }

    def reset_all(self) -> dict:
        raw, _ = self.physical_env.reset()
        return self._obs(raw)

    def step(self, actor_state: dict):
        if self.frozen_lower_actor is None or self.current_lower_obs is None:
            raise RuntimeError("S1U_FROZEN_LOWER_NOT_READY")
        upper_action = actor_state["actions"].to(self.device).detach()
        if upper_action.shape != (self.num_envs, UPPER_ACTION_DIM):
            raise RuntimeError(f"S1U_UPPER_ACTION_SHAPE_INVALID:{tuple(upper_action.shape)}")
        with torch.no_grad():
            self.frozen_lower_actor.eval()
            lower_action = self.frozen_lower_actor.act_inference(self.current_lower_obs)
        if lower_action.shape != (self.num_envs, LOWER_ACTION_DIM):
            raise RuntimeError(f"S1U_LOWER_ACTION_SHAPE_INVALID:{tuple(lower_action.shape)}")
        self.last_lower_action = lower_action.detach().clone()
        all_actions = torch.cat((lower_action.detach(), upper_action), dim=-1)
        raw, _transport_reward, terminated, truncated, _ = self.physical_env.step(all_actions)
        terminated = terminated.to(self.device).bool()
        truncated = truncated.to(self.device).bool()
        infos = {
            "time_outs": truncated & ~terminated,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_critic_obs": self.physical_env.terminal_critic_obs.detach().clone(),
            "pre_reset_telemetry": self.physical_env.pre_reset_telemetry,
            "frozen_lower_action": self.last_lower_action.detach().clone(),
        }
        reward = self.physical_env.latest_upper_reward.detach().clone()
        return self._obs(raw), {UPPER_KEY: reward}, terminated | truncated, infos


class S1UUpperPPO(PPOMultiActorCritic):
    """FALCON PPO specialization with exactly one trainable (upper) agent."""

    def __init__(
        self,
        env: S1UTaskAdapter,
        config: ConfigNode,
        log_dir: str | Path,
        lower_recovered: Path,
        upper_recovered: Path,
        device: str | torch.device,
    ):
        self.lower_recovered = Path(lower_recovered)
        self.upper_recovered = Path(upper_recovered)
        self.terminal_bootstrap_events = 0
        self.terminal_no_bootstrap_events = 0
        self.last_rollout_summary: dict[str, Any] = {}
        self._frozen_lower_reference: dict[str, torch.Tensor] = {}
        self.frozen_lower_checksum_initial = ""
        super().__init__(env, config, log_dir=str(log_dir), device=str(device))
        self.setup()

    def _setup_models_and_optimizer(self):
        recovered, provenance, regression = build_recovered_s1r_actors(
            self.lower_recovered, self.upper_recovered, self.device
        )
        self.frozen_lower_actor = recovered["lower_body"]
        self.frozen_lower_actor.eval()
        for parameter in self.frozen_lower_actor.parameters():
            parameter.requires_grad_(False)
        self._frozen_lower_reference = _clone_state_dict_cpu(self.frozen_lower_actor)
        self.frozen_lower_checksum_initial = module_sha256(self.frozen_lower_actor)

        # The only actor/critic registered to the FALCON PPO optimizer path is
        # the upper branch.  The frozen lower is deliberately outside this map.
        self.actors = nn.ModuleDict({UPPER_KEY: recovered[UPPER_KEY]})
        self.critics = nn.ModuleDict({UPPER_KEY: S1RCritic().to(self.device)})
        self.actor_learning_rates = {UPPER_KEY: float(self.actor_learning_rate)}
        self.critic_learning_rates = {UPPER_KEY: float(self.critic_learning_rate)}
        self.actor_optimizers = {
            UPPER_KEY: optim.AdamW(
                self.actors[UPPER_KEY].parameters(),
                lr=self.actor_learning_rates[UPPER_KEY],
                weight_decay=float(self.config.get("weight_decay", 0.01)),
            )
        }
        self.critic_optimizers = {
            UPPER_KEY: optim.AdamW(
                self.critics[UPPER_KEY].parameters(),
                lr=self.critic_learning_rates[UPPER_KEY],
                weight_decay=float(self.config.get("weight_decay", 0.01)),
            )
        }
        self.provenance = {
            **provenance,
            "campaign": "PUSH_FALCON_S1U",
            "lower_training": "frozen_official_recovered_actor",
            "upper_training": "official_recovered_actor_plus_12_zero_initialized_object_columns",
            "s1r_best_or_last_used": False,
        }
        self.initialization_regression = {
            **regression,
            "UPPER_INIT_REGRESSION": regression.get("status"),
            "lower_frozen_checksum_initial": self.frozen_lower_checksum_initial,
        }
        self.env.set_frozen_lower_actor(self.frozen_lower_actor)
        # The policy action is the residual increment.  The physical env
        # integrates it into a separately bounded absolute residual.
        self.actors[UPPER_KEY].set_action_bound(self.env.physical_env.upper_residual_delta_action_limit)
        self.initialization_regression.update({
            "upper_action_semantics": "bounded_residual_increment",
            "upper_residual_delta_action_limit": self.env.physical_env.upper_residual_delta_action_limit.detach().cpu().tolist(),
            "upper_absolute_residual_limit": self.env.physical_env.upper_residual_action_limit.detach().cpu().tolist(),
            "upper_action_bound_enforced": bool(torch.all(self.actors[UPPER_KEY].action_bound > 0.0)),
        })
        self._assert_frozen_lower_integrity()

    def _setup_storage(self):
        # Reuse FALCON RolloutStorage, but register no lower reward, value,
        # advantage, or action buffer whatsoever.
        self.storage = RolloutStorage(self.env.num_envs, self.num_steps_per_env, device=self.device)
        self.storage.register_key("actor_obs", shape=(UPPER_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("critic_obs", shape=(CRITIC_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("actions_" + UPPER_KEY, shape=(UPPER_ACTION_DIM,), dtype=torch.float)
        for name in ("rewards", "dones", "returns", "advantages", "values", "actions_log_prob"):
            self.storage.register_key(name + "_" + UPPER_KEY, shape=(1,), dtype=torch.float)
        self.storage.register_key("action_mean_" + UPPER_KEY, shape=(UPPER_ACTION_DIM,), dtype=torch.float)
        self.storage.register_key("action_sigma_" + UPPER_KEY, shape=(UPPER_ACTION_DIM,), dtype=torch.float)

    def _train_mode(self):
        self.actors[UPPER_KEY].train()
        self.critics[UPPER_KEY].train()
        self.frozen_lower_actor.eval()

    def _eval_mode(self):
        self.actors[UPPER_KEY].eval()
        self.critics[UPPER_KEY].eval()
        self.frozen_lower_actor.eval()

    def lower_integrity(self) -> dict:
        current = self.frozen_lower_actor.state_dict()
        delta_sq = 0.0
        reference_sq = 0.0
        max_abs = 0.0
        exact = True
        for name, initial in self._frozen_lower_reference.items():
            value = current[name].detach().cpu()
            difference = (value - initial).float()
            delta_sq += float(difference.square().sum())
            reference_sq += float(initial.float().square().sum())
            max_abs = max(max_abs, float(difference.abs().max()))
            exact = exact and bool(torch.equal(value, initial))
        current_digest = state_dict_sha256(current)
        return {
            "checksum_initial": self.frozen_lower_checksum_initial,
            "checksum_current": current_digest,
            "checksum_equal": current_digest == self.frozen_lower_checksum_initial,
            "parameters_exactly_equal": exact,
            "parameter_l2_delta": math.sqrt(delta_sq),
            "relative_parameter_l2_delta": math.sqrt(delta_sq) / max(math.sqrt(reference_sq), 1.0e-12),
            "parameter_max_abs_delta": max_abs,
            "requires_grad_all_false": all(not parameter.requires_grad for parameter in self.frozen_lower_actor.parameters()),
            "training_mode": bool(self.frozen_lower_actor.training),
            "optimizer_contains_lower": any(
                id(parameter) in {id(lower) for lower in self.frozen_lower_actor.parameters()}
                for optimizer in list(self.actor_optimizers.values()) + list(self.critic_optimizers.values())
                for group in optimizer.param_groups for parameter in group["params"]
            ),
        }

    def _assert_frozen_lower_integrity(self):
        integrity = self.lower_integrity()
        if not (
            integrity["checksum_equal"]
            and integrity["parameters_exactly_equal"]
            and integrity["requires_grad_all_false"]
            and not integrity["optimizer_contains_lower"]
        ):
            raise RuntimeError("S1U_FROZEN_LOWER_INTEGRITY_VIOLATION")
        return integrity

    def _multi_actor_critic_rollout_step(self, obs_dict: dict) -> torch.Tensor:
        transition = getattr(self.multi_transitions, "transition_" + UPPER_KEY)
        actor = self.actors[UPPER_KEY]
        actions = actor.act(obs_dict["actor_obs"])
        transition.actions = actions.detach()
        transition.actions_log_prob = actor.get_actions_log_prob(actions).detach().unsqueeze(1)
        transition.action_mean = actor.action_mean.detach()
        transition.action_sigma = actor.action_std.detach()
        transition.values = self.critic_evaluation(obs_dict["critic_obs"], UPPER_KEY)
        transition.actor_obs = obs_dict["actor_obs"].detach()
        transition.critic_obs = obs_dict["critic_obs"].detach()
        return actions.detach()

    def _process_env_step(self, rewards: dict, dones: torch.Tensor, infos: dict):
        transition = getattr(self.multi_transitions, "transition_" + UPPER_KEY)
        terminal_critic_obs = infos["terminal_critic_obs"].to(self.device)
        timeout_bootstrap = infos["time_outs"].to(self.device).bool().unsqueeze(1)
        terminal = infos["terminated"].to(self.device).bool().unsqueeze(1)
        self.terminal_bootstrap_events += int(timeout_bootstrap.sum())
        self.terminal_no_bootstrap_events += int(terminal.sum())
        transition.rewards = rewards[UPPER_KEY].to(self.device).view(-1, 1)
        # DirectRLEnv may already have auto-reset when ``step`` returns.  A
        # time-limit bootstrap therefore evaluates the captured pre-reset
        # observation.  Falls / illegal contacts receive no bootstrap.
        terminal_value = self.critics[UPPER_KEY].evaluate(terminal_critic_obs).detach()
        transition.rewards = transition.rewards + self.gamma * terminal_value * timeout_bootstrap.float()
        transition.dones = dones.to(self.device).view(-1, 1).bool()
        self.storage.add_multi_transitions(self.multi_transitions)
        self.multi_transitions.clear()
        self.actors[UPPER_KEY].reset(dones)
        self.critics[UPPER_KEY].reset(dones)

    @staticmethod
    def _accumulate(summary: dict[str, list[torch.Tensor]], values: Mapping[str, Any]):
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                summary.setdefault(name, []).append(value.detach().float().mean().cpu())

    def _rollout_step(self, obs_dict: dict):
        self.start_time = time.time()
        telemetry: dict[str, list[torch.Tensor]] = {}
        # ``inference_mode`` is unsafe around Isaac Lab's persistent auto-reset
        # buffers.  ``no_grad`` keeps the simulator state writable.
        with torch.no_grad():
            for _ in range(self.num_steps_per_env):
                upper_actions = self._multi_actor_critic_rollout_step(obs_dict)
                obs_dict, rewards, dones, infos = self.env.step({"actions": upper_actions})
                obs_dict = {name: value.to(self.device) for name, value in obs_dict.items()}
                self._process_env_step(rewards, dones.to(self.device), infos)
                self._accumulate(telemetry, infos.get("pre_reset_telemetry", {}))
            returns, advantages = self._compute_returns(
                last_obs_dict=obs_dict,
                policy_state_dict={
                    "values": self.storage.query_key("values_" + UPPER_KEY),
                    "dones": self.storage.query_key("dones_" + UPPER_KEY),
                    "rewards": self.storage.query_key("rewards_" + UPPER_KEY),
                },
                key=UPPER_KEY,
            )
            self.storage.batch_update_data("returns_" + UPPER_KEY, returns)
            self.storage.batch_update_data("advantages_" + UPPER_KEY, advantages)
        self.collection_time = time.time() - self.start_time
        self.last_rollout_summary = {name: float(torch.stack(values).mean()) for name, values in telemetry.items() if values}
        self.last_rollout_summary.update({
            "timeout_bootstrap_events_total": self.terminal_bootstrap_events,
            "terminal_no_bootstrap_events_total": self.terminal_no_bootstrap_events,
            "upper_reward_mean": float(self.storage.query_key("rewards_" + UPPER_KEY).mean()),
            "upper_gae_mean": float(self.storage.query_key("advantages_" + UPPER_KEY).mean()),
        })
        return obs_dict

    def _compute_ppo_loss(self, policy_state_dict: dict, key: str):
        if key != UPPER_KEY:
            raise RuntimeError("S1U_LOWER_PPO_LOSS_FORBIDDEN")
        actions = policy_state_dict["actions_" + key]
        target_values = policy_state_dict["values_" + key]
        advantages = policy_state_dict["advantages_" + key]
        returns = policy_state_dict["returns_" + key]
        old_log_prob = policy_state_dict["actions_log_prob_" + key]
        old_mu = policy_state_dict["action_mean_" + key]
        old_sigma = policy_state_dict["action_sigma_" + key]
        actor = self.actors[key]
        actor.act(policy_state_dict["actor_obs"])
        action_log_prob = actor.get_actions_log_prob(actions)
        value = self.critics[key].evaluate(policy_state_dict["critic_obs"])
        mu = actor.action_mean
        sigma = actor.action_std
        entropy = actor.entropy
        with torch.no_grad():
            kl = torch.sum(
                torch.log(sigma / old_sigma + 1.0e-5)
                + (old_sigma.square() + (old_mu - mu).square()) / (2.0 * sigma.square() + 1.0e-5)
                - 0.5,
                dim=-1,
            )
            kl_mean = kl.mean()
        ratio = torch.exp(action_log_prob - old_log_prob.squeeze(-1))
        surrogate = -advantages.squeeze(-1) * ratio
        surrogate_clipped = -advantages.squeeze(-1) * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.maximum(surrogate, surrogate_clipped).mean()
        if self.use_clipped_value_loss:
            value_clipped = target_values + (value - target_values).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.maximum((value - returns).square(), (value_clipped - returns).square()).mean()
        else:
            value_loss = (returns - value).square().mean()
        entropy_loss = entropy.mean()
        return surrogate_loss - self.entropy_coef * entropy_loss, self.value_loss_coef * value_loss, value_loss, surrogate_loss, entropy_loss, kl_mean

    def _update_ppo(self, policy_state_dict: dict, loss_dict: dict, key: str):
        actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean = self._compute_ppo_loss(policy_state_dict, key)
        self.actor_optimizers[key].zero_grad(set_to_none=True)
        self.critic_optimizers[key].zero_grad(set_to_none=True)
        actor_loss.backward()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.actors[key].parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critics[key].parameters(), self.max_grad_norm)
        self.actor_optimizers[key].step()
        self.critic_optimizers[key].step()
        loss_dict["Value_" + key] += float(value_loss.detach())
        loss_dict["Surrogate_" + key] += float(surrogate_loss.detach())
        loss_dict["Entropy_" + key] += float(entropy_loss.detach())
        loss_dict["KL_" + key] += float(kl_mean.detach())
        return loss_dict

    def train_one_iteration(self, obs_dict: dict) -> tuple[dict, dict]:
        self._assert_frozen_lower_integrity()
        self._train_mode()
        obs_dict = self._rollout_step(obs_dict)
        start = time.time()
        losses = self._training_step()
        self.learn_time = time.time() - start
        self.current_learning_iteration += 1
        self._assert_frozen_lower_integrity()
        return obs_dict, losses

    @torch.no_grad()
    def deterministic_upper_actions(self, obs_dict: dict) -> torch.Tensor:
        self._eval_mode()
        return self.actors[UPPER_KEY].act_inference(obs_dict["actor_obs"])

    def synthetic_gradient_contract_test(self, batch_size: int = 32) -> dict:
        """Exercise actual upper PPO losses and prove lower cannot receive grads."""
        actor_obs = torch.randn(batch_size, UPPER_OBS_DIM, device=self.device)
        critic_obs = torch.randn(batch_size, CRITIC_OBS_DIM, device=self.device)
        actor = self.actors[UPPER_KEY]
        with torch.no_grad():
            actor.act(actor_obs)
            offset = torch.linspace(0.05, 0.15, UPPER_ACTION_DIM, device=self.device)
            if actor.action_bound is not None:
                bound = actor.action_bound.to(self.device)
                action = actor.action_mean.detach() + 0.20 * bound * torch.tanh(offset)
                action = action.clamp(-bound * (1.0 - 1.0e-4), bound * (1.0 - 1.0e-4))
            else:
                action = actor.action_mean.detach() + offset
            old_log_prob = actor.get_actions_log_prob(action).detach().unsqueeze(1)
            old_mu = actor.action_mean.detach().clone()
            old_sigma = actor.action_std.detach().clone()
        state = {
            "actor_obs": actor_obs,
            "critic_obs": critic_obs,
            "actions_" + UPPER_KEY: action,
            "values_" + UPPER_KEY: torch.zeros(batch_size, 1, device=self.device),
            "advantages_" + UPPER_KEY: torch.linspace(-0.75, 1.25, batch_size, device=self.device).unsqueeze(1),
            "returns_" + UPPER_KEY: torch.linspace(-0.4, 0.6, batch_size, device=self.device).unsqueeze(1),
            "actions_log_prob_" + UPPER_KEY: old_log_prob,
            "action_mean_" + UPPER_KEY: old_mu,
            "action_sigma_" + UPPER_KEY: old_sigma,
        }
        lower_before = module_sha256(self.frozen_lower_actor)
        actor.zero_grad(set_to_none=True)
        self.critics[UPPER_KEY].zero_grad(set_to_none=True)
        self.frozen_lower_actor.zero_grad(set_to_none=True)
        actor_loss, _critic_loss, *_ = self._compute_ppo_loss(state, UPPER_KEY)
        actor_loss.backward()
        upper_actor_grad = _module_grad_norm(actor)
        lower_actor_grad_after_actor_loss = _module_grad_norm(self.frozen_lower_actor)

        actor.zero_grad(set_to_none=True)
        self.critics[UPPER_KEY].zero_grad(set_to_none=True)
        self.frozen_lower_actor.zero_grad(set_to_none=True)
        _actor_loss, critic_loss, *_ = self._compute_ppo_loss(state, UPPER_KEY)
        critic_loss.backward()
        upper_critic_grad = _module_grad_norm(self.critics[UPPER_KEY])
        lower_actor_grad_after_critic_loss = _module_grad_norm(self.frozen_lower_actor)
        actor.zero_grad(set_to_none=True)
        self.critics[UPPER_KEY].zero_grad(set_to_none=True)
        self.frozen_lower_actor.zero_grad(set_to_none=True)
        lower_after = module_sha256(self.frozen_lower_actor)
        integrity = self._assert_frozen_lower_integrity()
        result = {
            "upper_actor_grad_l2": upper_actor_grad,
            "upper_critic_grad_l2": upper_critic_grad,
            "lower_actor_grad_l2_after_upper_actor_loss": lower_actor_grad_after_actor_loss,
            "lower_actor_grad_l2_after_upper_critic_loss": lower_actor_grad_after_critic_loss,
            "lower_checksum_before": lower_before,
            "lower_checksum_after": lower_after,
            "lower_checksum_unchanged": lower_before == lower_after,
            "lower_integrity": integrity,
        }
        result["status"] = "PASS" if (
            upper_actor_grad > 0.0
            and upper_critic_grad > 0.0
            and lower_actor_grad_after_actor_loss == 0.0
            and lower_actor_grad_after_critic_loss == 0.0
            and result["lower_checksum_unchanged"]
            and integrity["parameters_exactly_equal"]
        ) else "FAIL"
        return result

    def contract_snapshot(self) -> dict:
        lower_parameter_ids = {id(parameter) for parameter in self.frozen_lower_actor.parameters()}
        optimizer_parameter_ids = {
            id(parameter)
            for optimizer in list(self.actor_optimizers.values()) + list(self.critic_optimizers.values())
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        lower_storage = [name for name in self.storage.stored_keys if "lower" in name]
        integrity = self.lower_integrity()
        status = (
            self.keys == [UPPER_KEY]
            and not (lower_parameter_ids & optimizer_parameter_ids)
            and not lower_storage
            and integrity["checksum_equal"]
            and integrity["parameters_exactly_equal"]
            and integrity["requires_grad_all_false"]
        )
        return {
            "status": "PASS" if status else "FAIL",
            "parent_algorithm": "humanoidverse.agents.decouple.ppo_decoupled_wbc_ma.PPOMultiActorCritic",
            "storage": "humanoidverse.agents.modules.data_utils.RolloutStorage",
            "rollout": "one 29-D whole-body physical rollout: frozen lower 15-D + trainable upper 14-D",
            "lower": {
                "action_dim": LOWER_ACTION_DIM,
                "actor_observation_dim": LOWER_OBS_DIM,
                "object_observation": False,
                "requires_grad": False,
                "optimizer": False,
                "ppo_loss": False,
                "critic": False,
                "running_statistics_update": False,
                "checksum": integrity,
            },
            "upper": {
                "action_dim": UPPER_ACTION_DIM,
                "actor_observation_dim": UPPER_OBS_DIM,
                "object_observation": {
                    "desired_box_twist_B": 3,
                    "actual_box_twist_B": 3,
                    "left_ee_rel_box": 3,
                    "right_ee_rel_box": 3,
                },
                "reward": True,
                "critic": True,
                "gae": True,
                "ppo_loss": True,
            },
            "lower_storage_keys": lower_storage,
            "upper_storage_keys": list(self.storage.stored_keys),
            "shared_scalar_reward_enters_ppo": False,
            "timeout_bootstrap_source": "captured_pre_reset_terminal_critic_obs",
            "terminated_bootstrap": False,
        }

    def save_checkpoint(self, path: Path, infos: dict | None = None):
        self._assert_frozen_lower_integrity()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "s1u_format": 1,
            "upper_actor_model_state_dict": self.actors[UPPER_KEY].state_dict(),
            "upper_critic_model_state_dict": self.critics[UPPER_KEY].state_dict(),
            "upper_actor_optimizer_state_dict": self.actor_optimizers[UPPER_KEY].state_dict(),
            "upper_critic_optimizer_state_dict": self.critic_optimizers[UPPER_KEY].state_dict(),
            "frozen_lower_actor_state_dict": self.frozen_lower_actor.state_dict(),
            "frozen_lower_checksum": self.frozen_lower_checksum_initial,
            "iter": self.current_learning_iteration,
            "infos": infos or {},
            "provenance": self.provenance,
            "initialization_regression": self.initialization_regression,
            "contract": self.contract_snapshot(),
        }, path)

    def load_s1u_checkpoint(self, path: Path, load_optimizer: bool = False):
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if payload.get("s1u_format") != 1:
            raise RuntimeError("S1U_CHECKPOINT_FORMAT_MISMATCH")
        checkpoint_lower = payload.get("frozen_lower_actor_state_dict")
        if checkpoint_lower is None:
            raise RuntimeError("S1U_CHECKPOINT_LOWER_PROVENANCE_MISSING")
        checkpoint_digest = state_dict_sha256(checkpoint_lower)
        if checkpoint_digest != self.frozen_lower_checksum_initial or payload.get("frozen_lower_checksum") != self.frozen_lower_checksum_initial:
            raise RuntimeError("S1U_CHECKPOINT_FROZEN_LOWER_MISMATCH")
        self.actors[UPPER_KEY].load_state_dict(payload["upper_actor_model_state_dict"], strict=True)
        self.critics[UPPER_KEY].load_state_dict(payload["upper_critic_model_state_dict"], strict=True)
        if load_optimizer:
            self.actor_optimizers[UPPER_KEY].load_state_dict(payload["upper_actor_optimizer_state_dict"])
            self.critic_optimizers[UPPER_KEY].load_state_dict(payload["upper_critic_optimizer_state_dict"])
        self.current_learning_iteration = int(payload.get("iter", 0))
        self._assert_frozen_lower_integrity()
        return payload


def make_s1u_ppo_config(
    *, actor_lr: float = 1.0e-5, critic_lr: float = 3.0e-4,
    rollout_steps: int = 24, epochs: int = 3, minibatches: int = 8,
) -> ConfigNode:
    """Single frozen pilot configuration; no adaptive LR schedule."""
    return ConfigNode(
        save_interval=50,
        num_steps_per_env=int(rollout_steps),
        load_optimizer=True,
        num_learning_iterations=1,
        init_at_random_ep_len=False,
        desired_kl=None,
        schedule="fixed",
        actor_learning_rate=float(actor_lr),
        critic_learning_rate=float(critic_lr),
        clip_param=0.2,
        num_learning_epochs=int(epochs),
        num_mini_batches=int(minibatches),
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.002,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        weight_decay=0.01,
    )


__all__ = [
    "CRITIC_OBS_DIM", "LOWER_ACTION_DIM", "LOWER_OBS_DIM", "OFFICIAL_OUTPUT_EQUIVALENCE_ATOL",
    "S1UTaskAdapter", "S1UUpperPPO", "UPPER_ACTION_DIM", "UPPER_KEY", "UPPER_OBJECT_OBS_DIM",
    "UPPER_OBS_DIM", "make_s1u_ppo_config", "module_sha256", "state_dict_sha256",
]
