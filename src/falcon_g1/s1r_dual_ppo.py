"""S1R: FALCON-compatible dual-agent PPO with independent objectives.

This module deliberately subclasses the local FALCON ``PPOMultiActorCritic``
implementation.  The only storage extension is necessary because S1R has two
different actor observations: the frozen official 575-D lower observation and
the 575-D official upper observation plus a current 12-D object task block.

The physical Isaac Lab task remains a single 29-DoF rollout.  It exposes two
reward tensors and a pre-reset terminal critic observation to this adapter;
there is no shared scalar reward in the PPO path.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn, optim
from torch.distributions import Normal

from humanoidverse.agents.decouple.ppo_decoupled_wbc_ma import PPOMultiActorCritic
from humanoidverse.agents.modules.data_utils import RolloutStorage

from .cp1_6_actor import ActorBranch
from .s1_push_training import (
    LOWER_ACTION_DIM,
    OFFICIAL_ONNX_SHA256,
    UPPER_ACTION_DIM,
    recovered_actor_branch,
    sha256,
)


LOWER_OBS_DIM = 575
UPPER_OBJECT_OBS_DIM = 12
UPPER_OBS_DIM = LOWER_OBS_DIM + UPPER_OBJECT_OBS_DIM
CRITIC_OBS_DIM = 1024
AGENT_KEYS = ("lower_body", "upper_body")
# The appended zero columns change the first GEMM's reduction width from 575
# to 587.  On CUDA that produces a few ULPs of legitimate accumulation drift
# even though all copied parameters and the appended columns are exact.
OFFICIAL_OUTPUT_EQUIVALENCE_ATOL = 1.0e-5


class ConfigNode(SimpleNamespace):
    """Small attribute/dict-compatible node used by the local FALCON PPO."""

    def get(self, name: str, default: Any = None):
        return getattr(self, name, default)


class S1RUpperActorBranch(nn.Module):
    """Official upper MLP with exactly 12 appended current-state columns."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(UPPER_OBS_DIM, 512), nn.ELU(),
                nn.Linear(512, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, UPPER_ACTION_DIM),
            ]
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != UPPER_OBS_DIM:
            raise ValueError(f"S1R upper observation must end in {UPPER_OBS_DIM}, got {tuple(observation.shape)}")
        value = observation
        for layer in self.layers:
            value = layer(value)
        return value


def _linear_layers(module: nn.Module) -> list[nn.Linear]:
    return [layer for layer in module.layers if isinstance(layer, nn.Linear)]


def initialize_upper_with_object_columns(official_upper: ActorBranch) -> S1RUpperActorBranch:
    """Copy official columns exactly and make the 12 task columns identically zero."""
    old_layers = _linear_layers(official_upper)
    if [tuple(layer.weight.shape) for layer in old_layers] != [
        (512, LOWER_OBS_DIM), (256, 512), (128, 256), (UPPER_ACTION_DIM, 128)
    ]:
        raise RuntimeError("S1R_OFFICIAL_UPPER_ARCHITECTURE_MISMATCH")
    new_actor = S1RUpperActorBranch()
    new_layers = _linear_layers(new_actor)
    with torch.no_grad():
        new_layers[0].weight.zero_()
        new_layers[0].weight[:, :LOWER_OBS_DIM].copy_(old_layers[0].weight)
        new_layers[0].bias.copy_(old_layers[0].bias)
        for old_layer, new_layer in zip(old_layers[1:], new_layers[1:]):
            new_layer.weight.copy_(old_layer.weight)
            new_layer.bias.copy_(old_layer.bias)
    return new_actor


class S1RGaussianActor(nn.Module):
    """FALCON PPOActor-compatible wrapper around an exact recovered branch."""

    def __init__(self, actor: nn.Module, initial_std: torch.Tensor):
        super().__init__()
        self.actor = actor
        initial_std = torch.as_tensor(initial_std, dtype=torch.float32).flatten()
        self.std = nn.Parameter(initial_std.clamp_min(1.0e-4).clone())
        # Optional action-space transform used by S1U upper residuals.  It is
        # deliberately a plain runtime tensor so official lower state-dicts
        # and their provenance remain byte-for-byte unchanged.
        self.action_bound: torch.Tensor | None = None
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False

    def set_action_bound(self, bound: torch.Tensor | None):
        self.action_bound = None if bound is None else torch.as_tensor(bound, device=self.std.device, dtype=self.std.dtype).detach().clone()
        if self.action_bound is not None and tuple(self.action_bound.shape) != tuple(self.std.shape):
            raise ValueError(f"S1_ACTION_BOUND_DIM_MISMATCH:{tuple(self.action_bound.shape)}:{tuple(self.std.shape)}")

    def _squash(self, value: torch.Tensor) -> torch.Tensor:
        if self.action_bound is None:
            return value
        return torch.tanh(value) * self.action_bound.to(device=value.device, dtype=value.dtype)

    def _unsquash(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_bound is None:
            return action
        scale = self.action_bound.to(device=action.device, dtype=action.dtype).clamp_min(1.0e-6)
        normalized = (action / scale).clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6)
        return torch.atanh(normalized)

    def reset(self, dones: torch.Tensor | None = None):
        del dones

    def update_distribution(self, actor_obs: torch.Tensor):
        mean = self.actor(actor_obs)
        self.distribution = Normal(mean, mean * 0.0 + self.std.clamp(1.0e-4, 1.0))

    def act(self, actor_obs: torch.Tensor) -> torch.Tensor:
        self.update_distribution(actor_obs)
        assert self.distribution is not None
        return self._squash(self.distribution.sample())

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        latent = self._unsquash(actions)
        log_prob = self.distribution.log_prob(latent)
        if self.action_bound is not None:
            scale = self.action_bound.to(device=actions.device, dtype=actions.dtype).clamp_min(1.0e-6)
            log_det = torch.log(scale) + torch.log1p(-torch.tanh(latent).square()).clamp_min(-30.0)
            log_prob = log_prob - log_det
        return log_prob.sum(dim=-1)

    @property
    def action_mean(self) -> torch.Tensor:
        assert self.distribution is not None
        return self._squash(self.distribution.mean)

    @property
    def action_std(self) -> torch.Tensor:
        assert self.distribution is not None
        if self.action_bound is None:
            return self.distribution.stddev
        return self.action_bound.to(device=self.distribution.stddev.device, dtype=self.distribution.stddev.dtype) * self.distribution.stddev * (1.0 - torch.tanh(self.distribution.mean).square()).clamp_min(1.0e-4)

    @property
    def entropy(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def act_inference(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self._squash(self.actor(actor_obs))


class S1RCritic(nn.Module):
    """A fresh, agent-private privileged critic.  It is never shared."""

    def __init__(self, input_dim: int = CRITIC_OBS_DIM):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def reset(self, dones: torch.Tensor | None = None):
        del dones

    def evaluate(self, critic_obs: torch.Tensor) -> torch.Tensor:
        if critic_obs.shape[-1] != CRITIC_OBS_DIM:
            raise ValueError(f"S1R critic observation must end in {CRITIC_OBS_DIM}")
        return self.critic(critic_obs)


def _payload_std(payload: dict, expected_dim: int) -> torch.Tensor:
    value = payload.get("actor_state_dict", {}).get("std")
    if value is None:
        raise RuntimeError("S1R_RECOVERED_ACTOR_STD_MISSING")
    value = torch.as_tensor(value, dtype=torch.float32).flatten()
    if value.numel() < expected_dim:
        raise RuntimeError("S1R_RECOVERED_ACTOR_STD_DIM_MISMATCH")
    return value[:expected_dim]


def build_recovered_s1r_actors(lower_path: Path, upper_path: Path, device: str | torch.device) -> tuple[nn.ModuleDict, dict, dict]:
    """Load only the verified official recovered actors; never S1 checkpoints."""
    lower_path = Path(lower_path)
    upper_path = Path(upper_path)
    lower_payload = torch.load(lower_path, map_location="cpu", weights_only=False)
    upper_payload = torch.load(upper_path, map_location="cpu", weights_only=False)
    for label, payload in (("lower", lower_payload), ("upper", upper_payload)):
        if payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256:
            raise RuntimeError(f"S1R_{label.upper()}_OFFICIAL_PROVENANCE_MISMATCH")
    lower_old = recovered_actor_branch(lower_payload)
    upper_old = recovered_actor_branch(upper_payload)
    lower = S1RGaussianActor(lower_old, _payload_std(lower_payload, LOWER_ACTION_DIM))
    upper = S1RGaussianActor(initialize_upper_with_object_columns(upper_old), _payload_std(upper_payload, UPPER_ACTION_DIM))
    actors = nn.ModuleDict({"lower_body": lower, "upper_body": upper}).to(device)
    sample = torch.randn(31, LOWER_OBS_DIM, device=device)
    with torch.no_grad():
        lower_delta = (actors["lower_body"].actor(sample) - lower_old.to(device)(sample)).abs()
        upper_input = torch.cat((sample, torch.zeros(sample.shape[0], UPPER_OBJECT_OBS_DIM, device=device)), dim=-1)
        upper_delta = (actors["upper_body"].actor(upper_input) - upper_old.to(device)(sample)).abs()
        object_columns = _linear_layers(actors["upper_body"].actor)[0].weight[:, LOWER_OBS_DIM:]
    regression = {
        "status": "PASS" if float(lower_delta.max()) <= OFFICIAL_OUTPUT_EQUIVALENCE_ATOL and float(upper_delta.max()) <= OFFICIAL_OUTPUT_EQUIVALENCE_ATOL and float(object_columns.abs().max()) == 0.0 else "FAIL",
        "lower_official_output_max_abs": float(lower_delta.max()),
        "upper_old_input_output_max_abs": float(upper_delta.max()),
        "upper_new_first_layer_columns": UPPER_OBJECT_OBS_DIM,
        "upper_new_column_max_abs": float(object_columns.abs().max()),
        "official_output_equivalence_atol": OFFICIAL_OUTPUT_EQUIVALENCE_ATOL,
        "lower_observation_dim": LOWER_OBS_DIM,
        "upper_observation_dim": UPPER_OBS_DIM,
    }
    provenance = {
        "initialization": "verified_official_recovered_FALCON_actors_only",
        "lower_source": str(lower_path.resolve()),
        "upper_source": str(upper_path.resolve()),
        "lower_sha256": sha256(lower_path),
        "upper_sha256": sha256(upper_path),
        "official_onnx_sha256": OFFICIAL_ONNX_SHA256,
        "iteration250_or_1250_used": False,
        "upper_extra_columns": UPPER_OBJECT_OBS_DIM,
        "upper_extra_column_initialization": "exact_zero",
    }
    return actors, provenance, regression


def make_s1r_ppo_config(
    *, actor_lr: float = 1.0e-5, critic_lr: float = 3.0e-4,
    rollout_steps: int = 24, epochs: int = 3, minibatches: int = 8,
) -> ConfigNode:
    """Frozen pilot PPO settings; schedule is fixed, not adaptive."""
    return ConfigNode(
        save_interval=25,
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


class S1RTaskAdapter:
    """Translate Isaac Lab's single-rollout API into FALCON's MA PPO API."""

    def __init__(self, physical_env):
        self.physical_env = physical_env
        self.num_envs = physical_env.num_envs
        self.device = physical_env.device
        self.config = ConfigNode(
            num_envs=self.num_envs,
            robot=ConfigNode(
                body_keys=list(AGENT_KEYS), lower_body_actions_dim=LOWER_ACTION_DIM,
                upper_body_actions_dim=UPPER_ACTION_DIM, actions_dim=LOWER_ACTION_DIM + UPPER_ACTION_DIM,
                algo_obs_dim_dict={"actor_obs_lower": LOWER_OBS_DIM, "actor_obs_upper": UPPER_OBS_DIM, "critic_obs": CRITIC_OBS_DIM},
            ),
            obs=ConfigNode(history_length={"actor_obs_lower": 1, "actor_obs_upper": 1, "critic_obs": 1}),
            rewards=ConfigNode(reward_groups={"lower_body": [], "upper_body": []}, reward_weights={"lower_body": 1.0, "upper_body": 1.0}),
        )

    def _obs(self, raw: dict) -> dict:
        # Isaac Lab returns its conventional ``policy``/``critic`` mapping.
        # The physical task saves the richer branch mapping at the same point,
        # after any automatic reset, so use that rather than inventing a second
        # simulator-facing observation space.
        if "lower" not in raw or "upper" not in raw:
            raw = self.physical_env.latest_s1r_obs
        return {
            "actor_obs_lower": raw["lower"],
            "actor_obs_upper": raw["upper"],
            "critic_obs": raw["critic"],
        }

    def reset_all(self) -> dict:
        raw, _ = self.physical_env.reset()
        return self._obs(raw)

    def step(self, actor_state: dict):
        raw, _transport_reward, terminated, truncated, _ = self.physical_env.step(actor_state["actions"])
        # DirectRLEnv resets internally before it returns raw.  The task copied
        # all physical metrics/rewards/terminal critic observations beforehand.
        terminated = terminated.to(self.device).bool()
        truncated = truncated.to(self.device).bool()
        timeout_bootstrap = truncated & ~terminated
        infos = {
            "time_outs": timeout_bootstrap,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_critic_obs": self.physical_env.terminal_critic_obs.detach().clone(),
            "pre_reset_telemetry": self.physical_env.pre_reset_telemetry,
        }
        rewards = {key: value.detach().clone() for key, value in self.physical_env.latest_rewards_dict.items()}
        return self._obs(raw), rewards, terminated | truncated, infos


class S1RDualPPO(PPOMultiActorCritic):
    """Official FALCON MA PPO flow with per-agent observation buffers."""

    def __init__(
        self, env: S1RTaskAdapter, config: ConfigNode, log_dir: str | Path,
        lower_recovered: Path, upper_recovered: Path, device: str | torch.device,
    ):
        self.lower_recovered = Path(lower_recovered)
        self.upper_recovered = Path(upper_recovered)
        self.terminal_bootstrap_events = 0
        self.terminal_no_bootstrap_events = 0
        self.last_rollout_summary: dict[str, Any] = {}
        super().__init__(env, config, log_dir=str(log_dir), device=str(device))
        self.setup()

    def _setup_models_and_optimizer(self):
        actors, provenance, regression = build_recovered_s1r_actors(self.lower_recovered, self.upper_recovered, self.device)
        self.actors = actors
        self.critics = nn.ModuleDict({key: S1RCritic().to(self.device) for key in self.keys})
        if self.critics["lower_body"] is self.critics["upper_body"]:
            raise RuntimeError("S1R_CRITIC_ALIAS_FORBIDDEN")
        self.provenance = provenance
        self.initialization_regression = regression
        self.actor_learning_rates = {key: float(self.actor_learning_rate) for key in self.keys}
        self.critic_learning_rates = {key: float(self.critic_learning_rate) for key in self.keys}
        self.actor_optimizers = {
            key: optim.AdamW(self.actors[key].parameters(), lr=self.actor_learning_rates[key], weight_decay=float(self.config.get("weight_decay", 0.01)))
            for key in self.keys
        }
        self.critic_optimizers = {
            key: optim.AdamW(self.critics[key].parameters(), lr=self.critic_learning_rates[key], weight_decay=float(self.config.get("weight_decay", 0.01)))
            for key in self.keys
        }

    def _setup_storage(self):
        self.storage = RolloutStorage(self.env.num_envs, self.num_steps_per_env, device=self.device)
        self.storage.register_key("actor_obs_lower", shape=(LOWER_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("actor_obs_upper", shape=(UPPER_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("critic_obs", shape=(CRITIC_OBS_DIM,), dtype=torch.float)
        for key in self.keys:
            self.storage.register_key("actions_" + key, shape=(self.num_act[key],), dtype=torch.float)
            self.storage.register_key("rewards_" + key, shape=(1,), dtype=torch.float)
            self.storage.register_key("dones_" + key, shape=(1,), dtype=torch.float)
            self.storage.register_key("returns_" + key, shape=(1,), dtype=torch.float)
            self.storage.register_key("advantages_" + key, shape=(1,), dtype=torch.float)
            self.storage.register_key("values_" + key, shape=(1,), dtype=torch.float)
            self.storage.register_key("actions_log_prob_" + key, shape=(1,), dtype=torch.float)
            self.storage.register_key("action_mean_" + key, shape=(self.num_act[key],), dtype=torch.float)
            self.storage.register_key("action_sigma_" + key, shape=(self.num_act[key],), dtype=torch.float)

    @staticmethod
    def _actor_obs_key(key: str) -> str:
        return "actor_obs_lower" if key == "lower_body" else "actor_obs_upper"

    def _multi_actor_critic_rollout_step(self, obs_dict: dict) -> dict:
        actions_dict = {}
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            actor_obs = obs_dict[self._actor_obs_key(key)]
            actions = self.actors[key].act(actor_obs)
            transition.actions = actions.detach()
            transition.actions_log_prob = self.actors[key].get_actions_log_prob(actions).detach().unsqueeze(1)
            transition.action_mean = self.actors[key].action_mean.detach()
            transition.action_sigma = self.actors[key].action_std.detach()
            transition.values = self.critic_evaluation(obs_dict["critic_obs"], key)
            transition.actor_obs = actor_obs.detach()
            transition.critic_obs = obs_dict["critic_obs"].detach()
            actions_dict[key] = actions.detach()
        return actions_dict

    def _store_multi_transitions(self):
        if self.storage.step >= self.num_steps_per_env:
            raise RuntimeError("S1R_STORAGE_OVERFLOW")
        first = getattr(self.multi_transitions, "transition_" + self.keys[0])
        self.storage.update_key("critic_obs", first.critic_obs)
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            self.storage.update_key(self._actor_obs_key(key), transition.actor_obs)
            self.storage.update_key("actions_" + key, transition.actions)
            self.storage.update_key("rewards_" + key, transition.rewards.view(-1, 1))
            self.storage.update_key("dones_" + key, transition.dones.view(-1, 1).float())
            self.storage.update_key("values_" + key, transition.values)
            self.storage.update_key("actions_log_prob_" + key, transition.actions_log_prob.view(-1, 1))
            self.storage.update_key("action_mean_" + key, transition.action_mean)
            self.storage.update_key("action_sigma_" + key, transition.action_sigma)
        self.storage.increment_step()

    def _process_env_step(self, rewards: dict, dones: torch.Tensor, infos: dict):
        terminal_critic_obs = infos["terminal_critic_obs"].to(self.device)
        timeout_bootstrap = infos["time_outs"].to(self.device).bool().unsqueeze(1)
        terminal = infos["terminated"].to(self.device).bool().unsqueeze(1)
        self.terminal_bootstrap_events += int(timeout_bootstrap.sum())
        self.terminal_no_bootstrap_events += int(terminal.sum())
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            transition.rewards = rewards[key].to(self.device).view(-1, 1)
            # Correct DirectRLEnv time-limit bootstrap: value is evaluated from
            # the captured terminal state, never post-reset observation/value.
            terminal_value = self.critics[key].evaluate(terminal_critic_obs).detach()
            transition.rewards = transition.rewards + self.gamma * terminal_value * timeout_bootstrap.float()
            transition.dones = dones.to(self.device).view(-1, 1).bool()
        self._store_multi_transitions()
        self.multi_transitions.clear()
        for actor in self.actors.values():
            actor.reset(dones)
        for critic in self.critics.values():
            critic.reset(dones)

    @staticmethod
    def _accumulate(summary: dict[str, list[torch.Tensor]], values: dict):
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                summary.setdefault(name, []).append(value.detach().float().mean().cpu())

    def _rollout_step(self, obs_dict: dict):
        self.start_time = time.time()
        telemetry: dict[str, list[torch.Tensor]] = {}
        # Do not use inference_mode around Isaac Lab stepping: its persistent
        # buffers must remain normal tensors for later auto-reset writes.
        with torch.no_grad():
            for _ in range(self.num_steps_per_env):
                actions = self._multi_actor_critic_rollout_step(obs_dict)
                actor_state = {"actions": torch.cat((actions["lower_body"], actions["upper_body"]), dim=-1)}
                obs_dict, rewards, dones, infos = self.env.step(actor_state)
                obs_dict = {name: value.to(self.device) for name, value in obs_dict.items()}
                self._process_env_step(rewards, dones.to(self.device), infos)
                self._accumulate(telemetry, infos.get("pre_reset_telemetry", {}))
            for key in self.keys:
                returns, advantages = self._compute_returns(
                    last_obs_dict=obs_dict,
                    policy_state_dict={
                        "values": self.storage.query_key("values_" + key),
                        "dones": self.storage.query_key("dones_" + key),
                        "rewards": self.storage.query_key("rewards_" + key),
                    },
                    key=key,
                )
                self.storage.batch_update_data("returns_" + key, returns)
                self.storage.batch_update_data("advantages_" + key, advantages)
        self.collection_time = time.time() - self.start_time
        self.last_rollout_summary = {name: float(torch.stack(values).mean()) for name, values in telemetry.items() if values}
        self.last_rollout_summary.update({
            "timeout_bootstrap_events_total": self.terminal_bootstrap_events,
            "terminal_no_bootstrap_events_total": self.terminal_no_bootstrap_events,
            "lower_reward_mean": float(self.storage.query_key("rewards_lower_body").mean()),
            "upper_reward_mean": float(self.storage.query_key("rewards_upper_body").mean()),
            "lower_gae_mean": float(self.storage.query_key("advantages_lower_body").mean()),
            "upper_gae_mean": float(self.storage.query_key("advantages_upper_body").mean()),
        })
        return obs_dict

    def _compute_ppo_loss(self, policy_state_dict: dict, key: str):
        actions_batch = policy_state_dict["actions_" + key]
        target_values_batch = policy_state_dict["values_" + key]
        advantages_batch = policy_state_dict["advantages_" + key]
        returns_batch = policy_state_dict["returns_" + key]
        old_log_prob = policy_state_dict["actions_log_prob_" + key]
        old_mu = policy_state_dict["action_mean_" + key]
        old_sigma = policy_state_dict["action_sigma_" + key]
        self.actors[key].act(policy_state_dict[self._actor_obs_key(key)])
        action_log_prob = self.actors[key].get_actions_log_prob(actions_batch)
        value_batch = self.critics[key].evaluate(policy_state_dict["critic_obs"])
        mu = self.actors[key].action_mean
        sigma = self.actors[key].action_std
        entropy = self.actors[key].entropy
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma / old_sigma + 1.0e-5)
                + (old_sigma.square() + (old_mu - mu).square()) / (2.0 * sigma.square() + 1.0e-5)
                - 0.5,
                dim=-1,
            )
            kl_mean = kl.mean()
        ratio = torch.exp(action_log_prob - old_log_prob.squeeze(-1))
        surrogate = -advantages_batch.squeeze(-1) * ratio
        surrogate_clipped = -advantages_batch.squeeze(-1) * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.maximum(surrogate, surrogate_clipped).mean()
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.maximum((value_batch - returns_batch).square(), (value_clipped - returns_batch).square()).mean()
        else:
            value_loss = (returns_batch - value_batch).square().mean()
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
        self._train_mode()
        obs_dict = self._rollout_step(obs_dict)
        start = time.time()
        loss_dict = self._training_step()
        self.learn_time = time.time() - start
        self.current_learning_iteration += 1
        return obs_dict, loss_dict

    def deterministic_actions(self, obs_dict: dict) -> torch.Tensor:
        return torch.cat(
            (
                self.actors["lower_body"].act_inference(obs_dict["actor_obs_lower"]),
                self.actors["upper_body"].act_inference(obs_dict["actor_obs_upper"]),
            ),
            dim=-1,
        )

    @staticmethod
    def _grad_norm(module: nn.Module) -> float:
        values = [param.grad.detach().square().sum() for param in module.parameters() if param.grad is not None]
        return float(torch.sqrt(torch.stack(values).sum())) if values else 0.0

    def synthetic_gradient_routing_test(self, batch_size: int = 32) -> dict:
        """Prove each actual PPO actor loss only reaches its own branch."""
        result: dict[str, dict] = {}
        for key in self.keys:
            obs_key = self._actor_obs_key(key)
            actor_obs = torch.randn(batch_size, LOWER_OBS_DIM if key == "lower_body" else UPPER_OBS_DIM, device=self.device)
            critic_obs = torch.randn(batch_size, CRITIC_OBS_DIM, device=self.device)
            with torch.no_grad():
                self.actors[key].act(actor_obs)
                action = self.actors[key].action_mean.detach() + 0.123
                old_logp = self.actors[key].get_actions_log_prob(action).detach().unsqueeze(1)
                old_mu = self.actors[key].action_mean.detach().clone()
                old_sigma = self.actors[key].action_std.detach().clone()
            state = {
                obs_key: actor_obs,
                "critic_obs": critic_obs,
                "actions_" + key: action,
                "values_" + key: torch.zeros(batch_size, 1, device=self.device),
                "advantages_" + key: torch.ones(batch_size, 1, device=self.device),
                "returns_" + key: torch.zeros(batch_size, 1, device=self.device),
                "actions_log_prob_" + key: old_logp,
                "action_mean_" + key: old_mu,
                "action_sigma_" + key: old_sigma,
            }
            for actor in self.actors.values():
                actor.zero_grad(set_to_none=True)
            for critic in self.critics.values():
                critic.zero_grad(set_to_none=True)
            actor_loss, _critic_loss, *_ = self._compute_ppo_loss(state, key)
            actor_loss.backward()
            lower_norm = self._grad_norm(self.actors["lower_body"])
            upper_norm = self._grad_norm(self.actors["upper_body"])
            expected_nonzero = lower_norm if key == "lower_body" else upper_norm
            expected_zero = upper_norm if key == "lower_body" else lower_norm
            result[key] = {
                "own_actor_grad_l2": expected_nonzero,
                "other_actor_grad_l2": expected_zero,
                "pass": bool(expected_nonzero > 0.0 and expected_zero == 0.0),
            }
        for actor in self.actors.values():
            actor.zero_grad(set_to_none=True)
        return {"status": "PASS" if all(item["pass"] for item in result.values()) else "FAIL", "per_loss": result}

    def contract_snapshot(self) -> dict:
        lower_params = {id(param) for param in self.actors["lower_body"].parameters()}
        upper_params = {id(param) for param in self.actors["upper_body"].parameters()}
        lower_critic_params = {id(param) for param in self.critics["lower_body"].parameters()}
        upper_critic_params = {id(param) for param in self.critics["upper_body"].parameters()}
        return {
            "status": "PASS" if not (lower_params & upper_params) and not (lower_critic_params & upper_critic_params) else "FAIL",
            "parent_algorithm": "humanoidverse.agents.decouple.ppo_decoupled_wbc_ma.PPOMultiActorCritic",
            "storage": "humanoidverse.agents.modules.data_utils.RolloutStorage",
            "rollout": "one 29-D whole-body physical rollout",
            "lower": {"action_dim": LOWER_ACTION_DIM, "actor_observation_dim": LOWER_OBS_DIM, "object_observation": False},
            "upper": {"action_dim": UPPER_ACTION_DIM, "actor_observation_dim": UPPER_OBS_DIM, "object_observation": {"desired_box_twist_B": 3, "actual_box_twist_B": 3, "left_ee_rel_box": 3, "right_ee_rel_box": 3}},
            "separate_actor_parameters": not bool(lower_params & upper_params),
            "separate_critic_parameters": not bool(lower_critic_params & upper_critic_params),
            "separate_reward_buffers": ["rewards_lower_body", "rewards_upper_body"],
            "separate_gae_buffers": ["advantages_lower_body", "advantages_upper_body"],
            "shared_scalar_reward_enters_ppo": False,
            "timeout_bootstrap_source": "captured_pre_reset_terminal_critic_obs",
            "terminated_bootstrap": False,
        }

    def save_checkpoint(self, path: Path, infos: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "s1r_format": 1,
            "actor_model_state_dict": {key: self.actors[key].state_dict() for key in self.keys},
            "critic_model_state_dict": {key: self.critics[key].state_dict() for key in self.keys},
            "actor_optimizer_state_dict": {key: self.actor_optimizers[key].state_dict() for key in self.keys},
            "critic_optimizer_state_dict": {key: self.critic_optimizers[key].state_dict() for key in self.keys},
            "iter": self.current_learning_iteration,
            "infos": infos or {},
            "provenance": self.provenance,
            "initialization_regression": self.initialization_regression,
            "contract": self.contract_snapshot(),
        }, path)

    def load_s1r_checkpoint(self, path: Path, load_optimizer: bool = True):
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if payload.get("s1r_format") != 1:
            raise RuntimeError("S1R_CHECKPOINT_FORMAT_MISMATCH")
        for key in self.keys:
            self.actors[key].load_state_dict(payload["actor_model_state_dict"][key], strict=True)
            self.critics[key].load_state_dict(payload["critic_model_state_dict"][key], strict=True)
            if load_optimizer:
                self.actor_optimizers[key].load_state_dict(payload["actor_optimizer_state_dict"][key])
                self.critic_optimizers[key].load_state_dict(payload["critic_optimizer_state_dict"][key])
        self.current_learning_iteration = int(payload["iter"])
        return payload


__all__ = [
    "AGENT_KEYS", "ConfigNode", "CRITIC_OBS_DIM", "LOWER_OBS_DIM", "S1RDualPPO", "S1RTaskAdapter",
    "UPPER_OBJECT_OBS_DIM", "UPPER_OBS_DIM", "build_recovered_s1r_actors", "make_s1r_ppo_config",
]
