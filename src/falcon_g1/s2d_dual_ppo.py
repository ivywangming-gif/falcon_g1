"""S2D one-policy object-feedback Push-FALCON PPO.

The physical rollout is still one native 29-D action.  Lower and upper are
separate actors, critics, reward streams, GAE buffers, and PPO losses.  Both
actors deliberately consume the same full object-feedback observation.  The
extra observation adapter is a separate zero-initialized first layer so the
official recovered actors are behavior-equivalent at iteration zero.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn, optim
from humanoidverse.agents.modules.data_utils import RolloutStorage

from .s1_push_training import (
    LOWER_ACTION_DIM,
    UPPER_ACTION_DIM,
    OFFICIAL_ONNX_SHA256,
    recovered_actor_branch,
    sha256,
)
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
# desired(3), actual(3), error(3), short twist history(9), robot/face(3),
# two PALMAR_FACE 6D errors(12), contact flags(2), normal force(2),
# bilateral duration(1), contact phase(1), previous native action(29),
# stage one-hot(3).
S2D_EXTRA_OBS_DIM = 71
S2D_OBS_DIM = OFFICIAL_OBS_DIM + S2D_EXTRA_OBS_DIM


class S2DActorBranch(nn.Module):
    """Official MLP with an independently trainable object adapter."""

    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = int(output_dim)
        self.base_first = nn.Linear(OFFICIAL_OBS_DIM, 512)
        self.extra_first = nn.Linear(S2D_EXTRA_OBS_DIM, 512)
        self.layers = nn.ModuleList((
            nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, self.output_dim),
        ))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != S2D_OBS_DIM:
            raise ValueError(f"S2D actor observation mismatch: {tuple(observation.shape)}")
        value = self.base_first(observation[..., :OFFICIAL_OBS_DIM]) + self.extra_first(observation[..., OFFICIAL_OBS_DIM:])
        for layer in self.layers:
            value = layer(value)
        return value


def _copy_official(official: nn.Module, output_dim: int) -> S2DActorBranch:
    old = _linear_layers(official)
    expected = [(512, OFFICIAL_OBS_DIM), (256, 512), (128, 256), (output_dim, 128)]
    if [tuple(x.weight.shape) for x in old] != expected:
        raise RuntimeError("S2D_OFFICIAL_ACTOR_ARCHITECTURE_MISMATCH")
    actor = S2DActorBranch(output_dim)
    new_linear = [actor.base_first, actor.layers[1], actor.layers[3], actor.layers[5]]
    with torch.no_grad():
        actor.base_first.weight.copy_(old[0].weight)
        actor.base_first.bias.copy_(old[0].bias)
        actor.extra_first.weight.zero_()
        actor.extra_first.bias.zero_()
        for src, dst in zip(old[1:], new_linear[1:]):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
    return actor


def build_recovered_s2d_actors(lower_path: Path, upper_path: Path, device: str | torch.device):
    lower_payload = torch.load(Path(lower_path), map_location="cpu", weights_only=False)
    upper_payload = torch.load(Path(upper_path), map_location="cpu", weights_only=False)
    for name, payload in (("lower", lower_payload), ("upper", upper_payload)):
        if payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256:
            raise RuntimeError(f"S2D_{name.upper()}_OFFICIAL_PROVENANCE_MISMATCH")
    lower_official = recovered_actor_branch(lower_payload)
    upper_official = recovered_actor_branch(upper_payload)
    lower = S1RGaussianActor(_copy_official(lower_official, LOWER_ACTION_DIM), _payload_std(lower_payload, LOWER_ACTION_DIM))
    upper = S1RGaussianActor(_copy_official(upper_official, UPPER_ACTION_DIM), _payload_std(upper_payload, UPPER_ACTION_DIM))
    actors = nn.ModuleDict({"lower_body": lower, "upper_body": upper}).to(device)
    reference_lower = recovered_actor_branch(lower_payload).to(device).eval()
    for parameter in reference_lower.parameters():
        parameter.requires_grad_(False)
    sample = torch.randn(41, OFFICIAL_OBS_DIM, device=device)
    zeros = torch.zeros(sample.shape[0], S2D_EXTRA_OBS_DIM, device=device)
    with torch.no_grad():
        lower_input = torch.cat((sample, zeros), dim=-1)
        upper_input = lower_input
        lower_delta = (actors["lower_body"].actor(lower_input) - lower_official.to(device)(sample)).abs()
        upper_delta = (actors["upper_body"].actor(upper_input) - upper_official.to(device)(sample)).abs()
        lower_extra = actors["lower_body"].actor.extra_first.weight
        upper_extra = actors["upper_body"].actor.extra_first.weight
    regression = {
        "status": "PASS" if max(float(lower_delta.max()), float(upper_delta.max())) <= OFFICIAL_OUTPUT_EQUIVALENCE_ATOL and float(lower_extra.abs().max()) == 0.0 and float(upper_extra.abs().max()) == 0.0 else "FAIL",
        "lower_official_output_max_abs": float(lower_delta.max()),
        "upper_official_output_max_abs": float(upper_delta.max()),
        "extra_columns": S2D_EXTRA_OBS_DIM,
        "lower_extra_first_layer_max_abs": float(lower_extra.abs().max()),
        "upper_extra_first_layer_max_abs": float(upper_extra.abs().max()),
        "official_output_equivalence_atol": OFFICIAL_OUTPUT_EQUIVALENCE_ATOL,
    }
    provenance = {
        "initialization": "verified_official_recovered_FALCON_actors_only",
        "lower_source": str(Path(lower_path).resolve()),
        "upper_source": str(Path(upper_path).resolve()),
        "lower_sha256": sha256(Path(lower_path)),
        "upper_sha256": sha256(Path(upper_path)),
        "official_onnx_sha256": OFFICIAL_ONNX_SHA256,
        "extra_observation_initialization": "exact_zero_first_layer_adapter",
        "v5_checkpoint_migration": "rejected_full_contract_mismatch_no_partial_load",
    }
    return actors, reference_lower, provenance, regression


class S2DTaskAdapter:
    def __init__(self, physical_env):
        self.physical_env = physical_env
        self.num_envs = physical_env.num_envs
        self.device = physical_env.device
        self.config = ConfigNode(
            num_envs=self.num_envs,
            robot=ConfigNode(body_keys=list(AGENT_KEYS), lower_body_actions_dim=LOWER_ACTION_DIM,
                              upper_body_actions_dim=UPPER_ACTION_DIM, actions_dim=29,
                              algo_obs_dim_dict={"actor_obs_lower": S2D_OBS_DIM, "actor_obs_upper": S2D_OBS_DIM, "critic_obs": CRITIC_OBS_DIM}),
            obs=ConfigNode(history_length={"actor_obs_lower": 1, "actor_obs_upper": 1, "critic_obs": 1}),
            rewards=ConfigNode(reward_groups={"lower_body": [], "upper_body": []}, reward_weights={"lower_body": 1.0, "upper_body": 1.0}),
        )

    def _obs(self, raw: dict) -> dict:
        if "lower" not in raw or "upper" not in raw:
            raw = self.physical_env.latest_s2d_obs
        return {"actor_obs_lower": raw["lower"], "actor_obs_upper": raw["upper"], "critic_obs": raw["critic"]}

    def reset_all(self):
        raw, _ = self.physical_env.reset()
        return self._obs(raw)

    def step(self, actor_state: dict):
        raw, _transport_reward, terminated, truncated, _ = self.physical_env.step(actor_state["actions"])
        terminated = terminated.to(self.device).bool()
        truncated = truncated.to(self.device).bool()
        return self._obs(raw), {k: v.detach().clone() for k, v in self.physical_env.latest_rewards_dict.items()}, terminated | truncated, {
            "time_outs": truncated & ~terminated, "terminated": terminated, "truncated": truncated,
            "terminal_critic_obs": self.physical_env.terminal_critic_obs.detach().clone(),
            "pre_reset_telemetry": self.physical_env.pre_reset_telemetry,
        }


class S2DDualPPO(S1RDualPPO):
    """Official separate-agent PPO with one shared full actor observation."""

    def __init__(self, *args, lower_actor_lr: float = 1.0e-5, upper_actor_lr: float = 1.0e-5,
                 adapter_lr: float = 1.0e-4, lower_anchor_weight: float = 0.25, **kwargs):
        self.s2d_lower_actor_lr = float(lower_actor_lr)
        self.s2d_upper_actor_lr = float(upper_actor_lr)
        self.s2d_adapter_lr = float(adapter_lr)
        self.s2d_lower_anchor_weight = float(lower_anchor_weight)
        super().__init__(*args, **kwargs)

    def _setup_models_and_optimizer(self):
        actors, reference, provenance, regression = build_recovered_s2d_actors(self.lower_recovered, self.upper_recovered, self.device)
        self.actors, self.frozen_lower_reference = actors, reference
        self.critics = nn.ModuleDict({key: S1RCritic().to(self.device) for key in self.keys})
        if self.critics["lower_body"] is self.critics["upper_body"]:
            raise RuntimeError("S2D_CRITIC_ALIAS_FORBIDDEN")
        self.provenance, self.initialization_regression = provenance, regression
        self.actor_learning_rates = {"lower_body": self.s2d_lower_actor_lr, "upper_body": self.s2d_upper_actor_lr}
        self.critic_learning_rates = {key: float(self.critic_learning_rate) for key in self.keys}
        self.actor_optimizers = {}
        for key in self.keys:
            actor = self.actors[key].actor
            backbone = [p for n, p in actor.named_parameters() if not n.startswith("extra_first.")]
            adapter = list(actor.extra_first.parameters())
            self.actor_optimizers[key] = optim.AdamW([
                {"params": backbone, "lr": self.actor_learning_rates[key]},
                {"params": adapter, "lr": self.s2d_adapter_lr},
            ], weight_decay=float(self.config.get("weight_decay", 0.01)))
        self.critic_optimizers = {key: optim.AdamW(self.critics[key].parameters(), lr=self.critic_learning_rates[key], weight_decay=float(self.config.get("weight_decay", 0.01))) for key in self.keys}

    def _setup_storage(self):
        self.storage = RolloutStorage(self.env.num_envs, self.num_steps_per_env, device=self.device)
        self.storage.register_key("actor_obs_lower", shape=(S2D_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("actor_obs_upper", shape=(S2D_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("critic_obs", shape=(CRITIC_OBS_DIM,), dtype=torch.float)
        for key in self.keys:
            for name, shape in (("actions_", (self.num_act[key],)), ("rewards_", (1,)), ("dones_", (1,)), ("returns_", (1,)), ("advantages_", (1,)), ("values_", (1,)), ("actions_log_prob_", (1,)), ("action_mean_", (self.num_act[key],)), ("action_sigma_", (self.num_act[key],))):
                self.storage.register_key(name + key, shape=shape, dtype=torch.float)

    @staticmethod
    def _actor_obs_key(key: str) -> str:
        return "actor_obs_lower" if key == "lower_body" else "actor_obs_upper"

    def _compute_ppo_loss(self, policy_state_dict: dict, key: str):
        losses = super()._compute_ppo_loss(policy_state_dict, key)
        if key == "lower_body":
            obs = policy_state_dict["actor_obs_lower"]
            anchor = torch.nn.functional.mse_loss(self.actors[key].actor(obs), self.frozen_lower_reference(obs[..., :OFFICIAL_OBS_DIM]).detach())
            self.last_lower_anchor_loss = float(anchor.detach())
            losses = (losses[0] + self.s2d_lower_anchor_weight * anchor, *losses[1:])
        return losses

    def synthetic_gradient_routing_test(self, batch_size: int = 32) -> dict:
        result = {}
        for key in self.keys:
            obs = torch.randn(batch_size, S2D_OBS_DIM, device=self.device)
            critic = torch.randn(batch_size, CRITIC_OBS_DIM, device=self.device)
            with torch.no_grad():
                self.actors[key].act(obs); action = self.actors[key].action_mean.detach() + .123
                old_lp = self.actors[key].get_actions_log_prob(action).detach().unsqueeze(1)
                old_mu, old_sigma = self.actors[key].action_mean.detach().clone(), self.actors[key].action_std.detach().clone()
            state = {self._actor_obs_key(key): obs, "critic_obs": critic, "actions_"+key: action, "values_"+key: torch.zeros(batch_size,1,device=self.device), "advantages_"+key: torch.ones(batch_size,1,device=self.device), "returns_"+key: torch.zeros(batch_size,1,device=self.device), "actions_log_prob_"+key: old_lp, "action_mean_"+key: old_mu, "action_sigma_"+key: old_sigma}
            for actor in self.actors.values(): actor.zero_grad(set_to_none=True)
            loss, *_ = self._compute_ppo_loss(state, key); loss.backward()
            own = self._grad_norm(self.actors[key]); other_key = "upper_body" if key == "lower_body" else "lower_body"; other = self._grad_norm(self.actors[other_key])
            result[key] = {"own_actor_grad_l2": own, "other_actor_grad_l2": other, "pass": bool(own > 0 and other == 0)}
        for actor in self.actors.values(): actor.zero_grad(set_to_none=True)
        return {"status": "PASS" if all(x["pass"] for x in result.values()) else "FAIL", "per_loss": result}

    def contract_snapshot(self) -> dict:
        result = super().contract_snapshot()
        result.update({"schema": "S2D_ONE_TASK_SPECIFIC_PUSH_FALCON", "shared_actor_observation_dim": S2D_OBS_DIM, "actor_observation_extra_dim": S2D_EXTRA_OBS_DIM, "privileged_contact_actor_input": True, "lower_actor_lr": self.s2d_lower_actor_lr, "upper_actor_lr": self.s2d_upper_actor_lr, "object_adapter_lr": self.s2d_adapter_lr, "lower_anchor_weight": self.s2d_lower_anchor_weight, "q_target_lower": "default_lower + 0.25*a_lower", "q_target_upper": "q_ref_upper(box-relative full-SE3 PALMAR_FACE) + 0.25*a_upper", "upper_control_hz": 50, "lower_control_hz": 50})
        result["lower"]["actor_observation_dim"] = S2D_OBS_DIM
        result["upper"]["actor_observation_dim"] = S2D_OBS_DIM
        result["lower"]["shared_full_observation"] = True
        result["upper"]["shared_full_observation"] = True
        return result


def make_s2d_ppo_config(*, actor_lr: float = 1.0e-5, critic_lr: float = 1.0e-4, rollout_steps: int = 24, epochs: int = 5, minibatches: int = 4) -> ConfigNode:
    return ConfigNode(save_interval=100, num_steps_per_env=int(rollout_steps), load_optimizer=True, num_learning_iterations=1, init_at_random_ep_len=False, desired_kl=None, schedule="fixed", actor_learning_rate=float(actor_lr), critic_learning_rate=float(critic_lr), clip_param=.2, num_learning_epochs=int(epochs), num_mini_batches=int(minibatches), gamma=.99, lam=.95, value_loss_coef=1.0, entropy_coef=.002, max_grad_norm=1.0, use_clipped_value_loss=True, weight_decay=.01)


__all__ = ["S2D_OBS_DIM", "S2D_EXTRA_OBS_DIM", "S2DDualPPO", "S2DTaskAdapter", "build_recovered_s2d_actors", "make_s2d_ppo_config"]
