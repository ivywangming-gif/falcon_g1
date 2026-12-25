"""S1P multi-agent PPO adapter for one 29-D Push-FALCON actor system.

The physical rollout is one whole-body action.  The official FALCON lower and
upper branches remain separately optimized because their critics, rewards,
returns, and GAE targets are intentionally distinct.  This module reuses the
local FALCON multi-agent PPO/storage implementation through ``S1RDualPPO``;
it only adds S1P's object-conditioned input columns and lower behavior anchor.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn, optim
from humanoidverse.agents.modules.data_utils import RolloutStorage

from .cp1_6_actor import ActorBranch
from .s1_push_training import LOWER_ACTION_DIM, OFFICIAL_ONNX_SHA256, UPPER_ACTION_DIM, recovered_actor_branch, sha256
from .s1r_dual_ppo import (
    AGENT_KEYS,
    CRITIC_OBS_DIM,
    OFFICIAL_OUTPUT_EQUIVALENCE_ATOL,
    ConfigNode,
    S1RCritic,
    S1RDualPPO,
    S1RGaussianActor,
    _linear_layers,
    _payload_std,
)


OFFICIAL_OBS_DIM = 575
LOWER_OBJECT_OBS_DIM = 9
UPPER_PALM_OBS_DIM = 8
LOWER_OBS_DIM = OFFICIAL_OBS_DIM + LOWER_OBJECT_OBS_DIM
UPPER_OBS_DIM = LOWER_OBS_DIM + UPPER_PALM_OBS_DIM


class S1PActorBranch(nn.Module):
    """Official MLP shape with appended object columns in its first layer."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.layers = nn.ModuleList((
            nn.Linear(self.input_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, output_dim),
        ))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != self.input_dim:
            raise ValueError(f"S1P actor observation mismatch: {tuple(observation.shape)}")
        value = observation
        for layer in self.layers:
            value = layer(value)
        return value


def _initialize_extended_actor(official: ActorBranch, input_dim: int, output_dim: int) -> S1PActorBranch:
    old_layers = _linear_layers(official)
    expected = [(512, OFFICIAL_OBS_DIM), (256, 512), (128, 256), (output_dim, 128)]
    if [tuple(layer.weight.shape) for layer in old_layers] != expected:
        raise RuntimeError("S1P_OFFICIAL_ACTOR_ARCHITECTURE_MISMATCH")
    actor = S1PActorBranch(input_dim, output_dim)
    new_layers = _linear_layers(actor)
    with torch.no_grad():
        new_layers[0].weight.zero_()
        new_layers[0].weight[:, :OFFICIAL_OBS_DIM].copy_(old_layers[0].weight)
        new_layers[0].bias.copy_(old_layers[0].bias)
        for old_layer, new_layer in zip(old_layers[1:], new_layers[1:]):
            new_layer.weight.copy_(old_layer.weight)
            new_layer.bias.copy_(old_layer.bias)
    return actor


def build_recovered_s1p_actors(lower_path: Path, upper_path: Path, device: str | torch.device):
    """Recover official branches and append exactly zero initialized columns."""
    lower_payload = torch.load(Path(lower_path), map_location="cpu", weights_only=False)
    upper_payload = torch.load(Path(upper_path), map_location="cpu", weights_only=False)
    for label, payload in (("lower", lower_payload), ("upper", upper_payload)):
        if payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256:
            raise RuntimeError(f"S1P_{label.upper()}_OFFICIAL_PROVENANCE_MISMATCH")
    lower_official = recovered_actor_branch(lower_payload)
    upper_official = recovered_actor_branch(upper_payload)
    lower_extended = _initialize_extended_actor(lower_official, LOWER_OBS_DIM, LOWER_ACTION_DIM)
    upper_extended = _initialize_extended_actor(upper_official, UPPER_OBS_DIM, UPPER_ACTION_DIM)
    actors = nn.ModuleDict({
        "lower_body": S1RGaussianActor(lower_extended, _payload_std(lower_payload, LOWER_ACTION_DIM)),
        "upper_body": S1RGaussianActor(upper_extended, _payload_std(upper_payload, UPPER_ACTION_DIM)),
    }).to(device)
    reference_lower = recovered_actor_branch(lower_payload).to(device).eval()
    for parameter in reference_lower.parameters():
        parameter.requires_grad_(False)
    sample = torch.randn(31, OFFICIAL_OBS_DIM, device=device)
    with torch.no_grad():
        lower_input = torch.cat((sample, torch.zeros(sample.shape[0], LOWER_OBJECT_OBS_DIM, device=device)), dim=-1)
        upper_input = torch.cat((sample, torch.zeros(sample.shape[0], UPPER_OBS_DIM - OFFICIAL_OBS_DIM, device=device)), dim=-1)
        lower_delta = (actors["lower_body"].actor(lower_input) - lower_official.to(device)(sample)).abs()
        upper_delta = (actors["upper_body"].actor(upper_input) - upper_official.to(device)(sample)).abs()
        lower_new = _linear_layers(actors["lower_body"].actor)[0].weight[:, OFFICIAL_OBS_DIM:]
        upper_new = _linear_layers(actors["upper_body"].actor)[0].weight[:, OFFICIAL_OBS_DIM:]
    regression = {
        "status": "PASS" if max(float(lower_delta.max()), float(upper_delta.max())) <= OFFICIAL_OUTPUT_EQUIVALENCE_ATOL and float(lower_new.abs().max()) == 0.0 and float(upper_new.abs().max()) == 0.0 else "FAIL",
        "lower_official_output_max_abs": float(lower_delta.max()),
        "upper_official_output_max_abs": float(upper_delta.max()),
        "lower_new_first_layer_columns": LOWER_OBJECT_OBS_DIM,
        "upper_new_first_layer_columns": UPPER_OBS_DIM - OFFICIAL_OBS_DIM,
        "lower_new_column_max_abs": float(lower_new.abs().max()),
        "upper_new_column_max_abs": float(upper_new.abs().max()),
        "official_output_equivalence_atol": OFFICIAL_OUTPUT_EQUIVALENCE_ATOL,
    }
    provenance = {
        "initialization": "verified_official_recovered_FALCON_actors_only",
        "lower_source": str(Path(lower_path).resolve()),
        "upper_source": str(Path(upper_path).resolve()),
        "lower_sha256": sha256(Path(lower_path)),
        "upper_sha256": sha256(Path(upper_path)),
        "official_onnx_sha256": OFFICIAL_ONNX_SHA256,
        "iteration250_or_1250_used": False,
        "lower_extra_columns": LOWER_OBJECT_OBS_DIM,
        "upper_extra_columns": UPPER_OBS_DIM - OFFICIAL_OBS_DIM,
        "all_extra_column_initialization": "exact_zero",
    }
    return actors, reference_lower, provenance, regression


class S1PTaskAdapter:
    """Expose one physical rollout through FALCON's two-reward PPO interface."""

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
        if "lower" not in raw or "upper" not in raw:
            raw = self.physical_env.latest_s1p_obs
        return {"actor_obs_lower": raw["lower"], "actor_obs_upper": raw["upper"], "critic_obs": raw["critic"]}

    def reset_all(self) -> dict:
        raw, _ = self.physical_env.reset()
        return self._obs(raw)

    def step(self, actor_state: dict):
        raw, _transport_reward, terminated, truncated, _ = self.physical_env.step(actor_state["actions"])
        terminated = terminated.to(self.device).bool()
        truncated = truncated.to(self.device).bool()
        return self._obs(raw), {key: value.detach().clone() for key, value in self.physical_env.latest_rewards_dict.items()}, terminated | truncated, {
            "time_outs": truncated & ~terminated,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_critic_obs": self.physical_env.terminal_critic_obs.detach().clone(),
            "pre_reset_telemetry": self.physical_env.pre_reset_telemetry,
        }


class S1PDualPPO(S1RDualPPO):
    """S1R's FALCON PPO path with S1P dimensions and lower behavior anchor."""

    def __init__(self, *args, lower_actor_lr: float, upper_actor_lr: float, lower_anchor_weight: float, **kwargs):
        self.s1p_lower_actor_lr = float(lower_actor_lr)
        self.s1p_upper_actor_lr = float(upper_actor_lr)
        self.lower_anchor_weight = float(lower_anchor_weight)
        self.last_lower_anchor_loss = 0.0
        super().__init__(*args, **kwargs)

    def _setup_models_and_optimizer(self):
        actors, reference_lower, provenance, regression = build_recovered_s1p_actors(self.lower_recovered, self.upper_recovered, self.device)
        self.actors = actors
        self.frozen_lower_reference = reference_lower
        self.critics = nn.ModuleDict({key: S1RCritic().to(self.device) for key in self.keys})
        if self.critics["lower_body"] is self.critics["upper_body"]:
            raise RuntimeError("S1P_CRITIC_ALIAS_FORBIDDEN")
        self.provenance = provenance
        self.initialization_regression = regression
        self.actor_learning_rates = {"lower_body": self.s1p_lower_actor_lr, "upper_body": self.s1p_upper_actor_lr}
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
            for name, shape in (("actions_", (self.num_act[key],)), ("rewards_", (1,)), ("dones_", (1,)), ("returns_", (1,)), ("advantages_", (1,)), ("values_", (1,)), ("actions_log_prob_", (1,)), ("action_mean_", (self.num_act[key],)), ("action_sigma_", (self.num_act[key],))):
                self.storage.register_key(name + key, shape=shape, dtype=torch.float)

    def _compute_ppo_loss(self, policy_state_dict: dict, key: str):
        actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean = super()._compute_ppo_loss(policy_state_dict, key)
        if key == "lower_body":
            observation = policy_state_dict["actor_obs_lower"]
            reference = self.frozen_lower_reference(observation[:, :OFFICIAL_OBS_DIM]).detach()
            anchor = torch.nn.functional.mse_loss(self.actors[key].actor(observation), reference)
            self.last_lower_anchor_loss = float(anchor.detach())
            actor_loss = actor_loss + self.lower_anchor_weight * anchor
        return actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean

    def synthetic_gradient_routing_test(self, batch_size: int = 32) -> dict:
        result = {}
        for key, dim in (("lower_body", LOWER_OBS_DIM), ("upper_body", UPPER_OBS_DIM)):
            actor_obs = torch.randn(batch_size, dim, device=self.device)
            critic_obs = torch.randn(batch_size, CRITIC_OBS_DIM, device=self.device)
            with torch.no_grad():
                self.actors[key].act(actor_obs)
                action = self.actors[key].action_mean.detach() + 0.123
                old_logp = self.actors[key].get_actions_log_prob(action).detach().unsqueeze(1)
                old_mu = self.actors[key].action_mean.detach().clone()
                old_sigma = self.actors[key].action_std.detach().clone()
            state = {self._actor_obs_key(key): actor_obs, "critic_obs": critic_obs, "actions_" + key: action, "values_" + key: torch.zeros(batch_size, 1, device=self.device), "advantages_" + key: torch.ones(batch_size, 1, device=self.device), "returns_" + key: torch.zeros(batch_size, 1, device=self.device), "actions_log_prob_" + key: old_logp, "action_mean_" + key: old_mu, "action_sigma_" + key: old_sigma}
            for actor in self.actors.values():
                actor.zero_grad(set_to_none=True)
            actor_loss, _critic_loss, *_ = self._compute_ppo_loss(state, key)
            actor_loss.backward()
            lower = self._grad_norm(self.actors["lower_body"])
            upper = self._grad_norm(self.actors["upper_body"])
            own, other = (lower, upper) if key == "lower_body" else (upper, lower)
            result[key] = {"own_actor_grad_l2": own, "other_actor_grad_l2": other, "pass": bool(own > 0.0 and other == 0.0)}
        for actor in self.actors.values():
            actor.zero_grad(set_to_none=True)
        return {"status": "PASS" if all(value["pass"] for value in result.values()) else "FAIL", "per_loss": result}

    def contract_snapshot(self) -> dict:
        result = super().contract_snapshot()
        result.update({
            "rollout": "one Push-FALCON actor system produces one native 29-D whole-body action",
            "lower": {"action_dim": LOWER_ACTION_DIM, "actor_observation_dim": LOWER_OBS_DIM, "object_observation": {"desired_box_twist_B": 3, "actual_box_twist_B": 3, "base_relative_box": 3}},
            "upper": {"action_dim": UPPER_ACTION_DIM, "actor_observation_dim": UPPER_OBS_DIM, "object_observation": {"lower_block": LOWER_OBJECT_OBS_DIM, "left_true_palmar_surface": 4, "right_true_palmar_surface": 4}},
            "lower_behavior_anchor": {"training_only": True, "weight": self.lower_anchor_weight, "reference": "frozen official recovered lower actor", "deployment_second_policy": False},
            "actor_learning_rates": self.actor_learning_rates,
        })
        return result


def make_s1p_ppo_config(*, critic_lr: float, rollout_steps: int, epochs: int, minibatches: int) -> ConfigNode:
    return ConfigNode(
        save_interval=5, num_steps_per_env=int(rollout_steps), load_optimizer=True, num_learning_iterations=1,
        init_at_random_ep_len=False, desired_kl=None, schedule="fixed", actor_learning_rate=1.0e-5,
        critic_learning_rate=float(critic_lr), clip_param=0.2, num_learning_epochs=int(epochs),
        num_mini_batches=int(minibatches), gamma=0.99, lam=0.95, value_loss_coef=1.0,
        entropy_coef=0.002, max_grad_norm=1.0, use_clipped_value_loss=True, weight_decay=0.01,
    )


__all__ = [
    "CRITIC_OBS_DIM", "LOWER_OBJECT_OBS_DIM", "LOWER_OBS_DIM", "OFFICIAL_OBS_DIM", "S1PDualPPO",
    "S1PTaskAdapter", "UPPER_OBS_DIM", "build_recovered_s1p_actors", "make_s1p_ppo_config",
]
