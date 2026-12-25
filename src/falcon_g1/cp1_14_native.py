"""CP1.14 ONNX-initialized native lower precision fine-tune components."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from humanoidverse.agents.decouple.ppo_decoupled_wbc_ma import PPOMultiActorCritic
from humanoidverse.agents.modules.data_utils import RolloutStorage
from humanoidverse.agents.modules.ppo_modules import PPOCritic
from falcon_g1.lower_actor_v2 import DEFAULT_OFFICIAL_ONNX, OFFICIAL_ONNX_SHA256, load_official_actor
from falcon_g1.cp1_14_precision_reward import reset_segment_integral

@dataclass(frozen=True)
class CP114ObservationSchema:
    legacy_actor_dim: int = 575
    extra_precision_dim: int = 6
    student_lower_dim: int = 581
    critic_dim: int | None = None
    extra_order: tuple[str, ...] = (
        "base_linear_velocity_x",
        "base_linear_velocity_y",
        "base_linear_velocity_z",
        "signed_twist_error_vx",
        "signed_twist_error_vy",
        "signed_twist_error_wz",
    )

    def __post_init__(self) -> None:
        if self.legacy_actor_dim + self.extra_precision_dim != self.student_lower_dim:
            raise ValueError("CP1.14 observation dimensions are inconsistent")
        if len(self.extra_order) != self.extra_precision_dim:
            raise ValueError("CP1.14 extra observation order is inconsistent")
        if self.critic_dim is not None and self.critic_dim <= 0:
            raise ValueError("CP1.14 critic dimension must be positive")

    def to_dict(self) -> dict:
        value = asdict(self)
        value["extra_order"] = list(self.extra_order)
        return value

    @property
    def sha256(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def with_critic_dim(self, critic_dim: int) -> "CP114ObservationSchema":
        return CP114ObservationSchema(critic_dim=int(critic_dim))


CP114_BASE_SCHEMA = CP114ObservationSchema()
LEGACY_OBSERVATION_DIM = CP114_BASE_SCHEMA.legacy_actor_dim
EXTRA_OBSERVATION_DIM = CP114_BASE_SCHEMA.extra_precision_dim
LOWER_OBSERVATION_DIM = CP114_BASE_SCHEMA.student_lower_dim
LOWER_ACTION_DIM = 15
UPPER_ACTION_DIM = 14
ACTION_STD = 0.05


def resolve_flat_observation_dim(obs_key: str, obs_dims: dict, history_lengths: dict) -> int:
    return int(obs_dims[obs_key]) * int(history_lengths.get(obs_key, 1))


def build_precision_extra_observation(
    base_linear_velocity: torch.Tensor,
    command_twist: torch.Tensor,
    base_angular_velocity: torch.Tensor,
) -> torch.Tensor:
    if base_linear_velocity.shape[-1] != 3 or command_twist.shape[-1] != 3:
        raise ValueError("CP1.14 base velocity and command twist must be 3-D")
    if base_angular_velocity.shape[-1] != 3:
        raise ValueError("CP1.14 base angular velocity must be 3-D")
    signed_twist_error = torch.cat(
        (
            command_twist[..., :2] - base_linear_velocity[..., :2],
            command_twist[..., 2:3] - base_angular_velocity[..., 2:3],
        ),
        dim=-1,
    )
    return torch.cat((base_linear_velocity, signed_twist_error), dim=-1)


def build_student_lower_observation(
    legacy_observation: torch.Tensor,
    base_linear_velocity: torch.Tensor,
    command_twist: torch.Tensor,
    base_angular_velocity: torch.Tensor,
) -> torch.Tensor:
    if legacy_observation.shape[-1] != LEGACY_OBSERVATION_DIM:
        raise ValueError(f"expected legacy observation dim {LEGACY_OBSERVATION_DIM}")
    extra = build_precision_extra_observation(base_linear_velocity, command_twist, base_angular_velocity)
    student = torch.cat((legacy_observation, extra), dim=-1)
    if student.shape[-1] != LOWER_OBSERVATION_DIM:
        raise AssertionError("CP1.14 student observation schema violation")
    return student


def create_cp114_rollout_storage(
    num_envs: int,
    num_steps: int,
    device: str | torch.device,
    schema: CP114ObservationSchema,
    action_dims: dict[str, int],
) -> RolloutStorage:
    if schema.critic_dim is None:
        raise ValueError("CP1.14 rollout storage requires a resolved critic dimension")
    storage = RolloutStorage(num_envs, num_steps, device=device)
    storage.register_key("actor_obs", shape=(schema.legacy_actor_dim,), dtype=torch.float)
    storage.register_key("actor_obs_lower", shape=(schema.student_lower_dim,), dtype=torch.float)
    storage.register_key("critic_obs", shape=(schema.critic_dim,), dtype=torch.float)
    for key, action_dim in action_dims.items():
        storage.register_key(f"actions_{key}", shape=(action_dim,), dtype=torch.float)
        for name in ("rewards", "dones", "returns", "advantages", "values", "actions_log_prob"):
            storage.register_key(f"{name}_{key}", shape=(1,), dtype=torch.float)
        storage.register_key(f"action_mean_{key}", shape=(action_dim,), dtype=torch.float)
        storage.register_key(f"action_sigma_{key}", shape=(action_dim,), dtype=torch.float)
    return storage


def _assert_detached_shape(tensor: torch.Tensor, expected: tuple[int, ...], name: str) -> None:
    if tuple(tensor.shape) != expected:
        raise AssertionError(f"{name} shape {tuple(tensor.shape)} != {expected}")
    if tensor.requires_grad or tensor.grad_fn is not None:
        raise AssertionError(f"{name} must not retain an autograd graph")


def insert_cp114_multi_transitions(
    storage: RolloutStorage,
    transitions: RolloutStorage.MultiTransitions,
    schema: CP114ObservationSchema,
    action_dims: dict[str, int],
) -> None:
    if storage.step >= storage.num_transitions_per_env:
        raise AssertionError("Rollout buffer overflow")
    lower = getattr(transitions, "transition_lower_body")
    upper = getattr(transitions, "transition_upper_body")
    num_envs = storage.num_envs
    _assert_detached_shape(lower.actor_obs, (num_envs, schema.student_lower_dim), "student_lower_obs")
    _assert_detached_shape(upper.actor_obs, (num_envs, schema.legacy_actor_dim), "upper_legacy_obs")
    _assert_detached_shape(lower.critic_obs, (num_envs, schema.critic_dim), "lower_critic_obs")
    _assert_detached_shape(upper.critic_obs, (num_envs, schema.critic_dim), "upper_critic_obs")
    if not torch.equal(lower.critic_obs, upper.critic_obs):
        raise AssertionError("lower and upper critic observations diverged")
    storage.update_key("actor_obs_lower", lower.actor_obs)
    storage.update_key("actor_obs", upper.actor_obs)
    storage.update_key("critic_obs", lower.critic_obs)
    for key, action_dim in action_dims.items():
        transition = getattr(transitions, f"transition_{key}")
        _assert_detached_shape(transition.actions, (num_envs, action_dim), f"actions_{key}")
        storage.update_key(f"actions_{key}", transition.actions)
        storage.update_key(f"rewards_{key}", transition.rewards.view(-1, 1))
        storage.update_key(f"dones_{key}", transition.dones.view(-1, 1))
        storage.update_key(f"values_{key}", transition.values)
        storage.update_key(f"actions_log_prob_{key}", transition.actions_log_prob.view(-1, 1))
        storage.update_key(f"action_mean_{key}", transition.action_mean)
        storage.update_key(f"action_sigma_{key}", transition.action_sigma)
    storage.increment_step()


def checkpoint_schema_fields(schema: CP114ObservationSchema) -> dict:
    return {"observation_schema": schema.to_dict(), "observation_schema_sha256": schema.sha256}


def validate_checkpoint_schema(payload: dict, expected: CP114ObservationSchema) -> None:
    actual = payload.get("observation_schema")
    actual_sha = payload.get("observation_schema_sha256")
    if actual != expected.to_dict() or actual_sha != expected.sha256:
        raise ValueError("CP1.14 checkpoint observation schema mismatch")


LOGGER_CONTRACT_VERSION = "CP1.14S_FROZEN_MODULE_LOGGER_V1"


def optimizer_group_metadata(optimizer: torch.optim.Optimizer) -> dict[str, dict]:
    result = {}
    for group in optimizer.param_groups:
        name = str(group.get("name", f"group_{len(result)}"))
        result[name] = {"lr": float(group["lr"]), "parameter_count": len(group["params"])}
    return result


def build_cp114_module_metadata(
    actor_optimizers: dict,
    critic_optimizers: dict,
    actors: dict,
    teacher_lower: nn.Module,
) -> dict:
    lower_groups = optimizer_group_metadata(actor_optimizers["lower_body"])
    return {
        "logger_contract_version": LOGGER_CONTRACT_VERSION,
        "lower_body": {
            "role": "STUDENT_LOWER",
            "trainable": True,
            "optimizer_present": True,
            "frozen": False,
            "param_groups": lower_groups,
            "legacy_lr": lower_groups["legacy_lower"]["lr"],
            "precision_projection_lr": lower_groups["precision_projection"]["lr"],
        },
        "upper_body": {
            "role": "FROZEN_UPPER",
            "trainable": False,
            "optimizer_present": False,
            "frozen": True,
            "learning_rate_applicable": False,
        },
        "teacher_lower": {
            "role": "FROZEN_TEACHER",
            "trainable": False,
            "optimizer_present": False,
            "frozen": True,
            "learning_rate_applicable": False,
        },
        "critic": {
            "role": "CRITIC",
            "trainable": True,
            "optimizer_present": True,
            "frozen": False,
            "learning_rates": {
                key: float(optimizer.param_groups[0]["lr"])
                for key, optimizer in critic_optimizers.items()
            },
        },
        "optimizer_registry": {
            "actor": ["lower_body"],
            "critic": sorted(critic_optimizers),
        },
        "upper_optimizer_state_present": False,
        "teacher_optimizer_state_present": False,
        "upper_actor_requires_grad": any(parameter.requires_grad for parameter in actors["upper_body"].parameters()),
        "teacher_lower_requires_grad": any(parameter.requires_grad for parameter in teacher_lower.parameters()),
    }


def validate_cp114_frozen_metadata(payload: dict, expected: dict) -> None:
    actual = payload.get("module_metadata")
    if actual != expected:
        raise ValueError("CP1.14 frozen module logger metadata mismatch")
    actor_states = payload.get("actor_optimizer_state_dict", {})
    if "upper_body" in actor_states or "teacher_lower" in actor_states:
        raise ValueError("CP1.14 checkpoint contains forbidden frozen optimizer state")
    if payload.get("upper_optimizer_present") is not False or payload.get("teacher_lower_optimizer_present") is not False:
        raise ValueError("CP1.14 checkpoint frozen optimizer flags invalid")


def state_dict_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class CP114NativeLowerNetwork(nn.Module):
    """Official 575-D lower network plus a zero-initialized 6-D projection."""

    def __init__(self, teacher_lower: nn.Module):
        super().__init__()
        self.legacy_projection = nn.Sequential(
            nn.Linear(LEGACY_OBSERVATION_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, LOWER_ACTION_DIM),
        )
        self.precision_projection = nn.Linear(EXTRA_OBSERVATION_DIM, 512, bias=False)
        self._load_teacher(teacher_lower)
        nn.init.zeros_(self.precision_projection.weight)

    def _load_teacher(self, teacher_lower: nn.Module) -> None:
        source = [x for x in teacher_lower.modules() if isinstance(x, nn.Linear)]
        target = [x for x in self.legacy_projection.modules() if isinstance(x, nn.Linear)]
        if [tuple(x.weight.shape) for x in source] != [(512, 575), (256, 512), (128, 256), (15, 128)]:
            raise ValueError("unexpected official lower actor architecture")
        with torch.no_grad():
            for src, dst in zip(source, target):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != LOWER_OBSERVATION_DIM:
            raise ValueError(f"expected lower observation dim {LOWER_OBSERVATION_DIM}")
        legacy = observation[..., :LEGACY_OBSERVATION_DIM]
        extra = observation[..., LEGACY_OBSERVATION_DIM:]
        first = self.legacy_projection[0](legacy) + self.precision_projection(extra)
        value = self.legacy_projection[1](first)
        for layer in self.legacy_projection[2:]:
            value = layer(value)
        return value

    def legacy_parameters(self):
        return self.legacy_projection.parameters()

    def precision_projection_norm(self) -> torch.Tensor:
        return torch.linalg.vector_norm(self.precision_projection.weight)


class _GaussianActorBase(nn.Module):
    def __init__(self, action_dim: int, std: float):
        super().__init__()
        self.std = nn.Parameter(torch.full((action_dim,), float(std)))
        self.distribution = None

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observation):
        mean = self.actor(observation)
        std = torch.clamp(self.std, min=1e-4)
        self.distribution = Normal(mean, mean * 0.0 + std)

    def act(self, observation, **kwargs):
        self.update_distribution(observation)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observation):
        return self.actor(observation)

    def reset(self, dones=None):
        return None


class CP114StudentLowerActor(_GaussianActorBase):
    def __init__(self, teacher_lower: nn.Module):
        super().__init__(LOWER_ACTION_DIM, ACTION_STD)
        self.actor = CP114NativeLowerNetwork(teacher_lower)


class CP114FrozenUpperActor(_GaussianActorBase):
    def __init__(self, teacher_upper: nn.Module):
        super().__init__(UPPER_ACTION_DIM, ACTION_STD)
        self.actor = copy.deepcopy(teacher_upper)
        self.requires_grad_(False)
        self.std.requires_grad_(False)


class CP114NativePPO(PPOMultiActorCritic):
    """Dual critic PPO with only native lower actor optimization."""

    def _init_config(self):
        super()._init_config()
        self.algo_obs_dim_dict = dict(self.algo_obs_dim_dict)
        self.algo_history_length_dict = dict(self.algo_history_length_dict)
        legacy_dim = resolve_flat_observation_dim(
            "actor_obs", self.algo_obs_dim_dict, self.algo_history_length_dict
        )
        critic_dim = resolve_flat_observation_dim(
            "critic_obs", self.algo_obs_dim_dict, self.algo_history_length_dict
        )
        if legacy_dim != CP114_BASE_SCHEMA.legacy_actor_dim:
            raise ValueError(f"CP1.14 legacy actor dimension {legacy_dim} != {CP114_BASE_SCHEMA.legacy_actor_dim}")
        self.observation_schema = CP114_BASE_SCHEMA.with_critic_dim(critic_dim)
        self.algo_obs_dim_dict["actor_obs_lower"] = self.observation_schema.student_lower_dim
        self.algo_history_length_dict["actor_obs_lower"] = 1
        self.teacher_action_weight = 1.0
        self.l2sp_weight = 1e-4
        self.cp1_14_metrics_path = None
        self.cp1_14_update = 0
        self._contract_evidence = {
            "observation_schema": self.observation_schema.to_dict(),
            "observation_schema_sha256": self.observation_schema.sha256,
            "transition_insertions": 0,
            "storage_no_live_graph": True,
        }

    def _setup_models_and_optimizer(self):
        official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to(self.device).eval()
        official.requires_grad_(False)
        self.teacher_lower = copy.deepcopy(official.lower_body).to(self.device).eval().requires_grad_(False)
        self.teacher_upper = copy.deepcopy(official.upper_body).to(self.device).eval().requires_grad_(False)
        self.teacher_lower_sha256 = state_dict_sha256(self.teacher_lower)
        self.teacher_upper_sha256 = state_dict_sha256(self.teacher_upper)
        self.official_onnx_sha256 = file_sha256(DEFAULT_OFFICIAL_ONNX)
        self.actors = {
            "lower_body": CP114StudentLowerActor(self.teacher_lower).to(self.device),
            "upper_body": CP114FrozenUpperActor(self.teacher_upper).to(self.device),
        }
        for actor in self.actors.values():
            actor.eval()
        self.critics = {key: PPOCritic(self.algo_obs_dim_dict, self.config.module_dict.critic).to(self.device) for key in self.keys}
        self.actor_learning_rates = {"lower_body": 5e-6}
        self.critic_learning_rates = {key: 1e-4 for key in self.keys}
        self.actor_optimizers = {
            "lower_body": torch.optim.AdamW(
                [
                    {"params": self.actors["lower_body"].actor.precision_projection.parameters(), "lr": 1e-4, "name": "precision_projection"},
                    {"params": self.actors["lower_body"].actor.legacy_projection.parameters(), "lr": 5e-6, "name": "legacy_lower"},
                    {"params": [self.actors["lower_body"].std], "lr": 1e-4, "name": "lower_action_std"},
                ], weight_decay=0.0,
            )
        }
        self.critic_optimizers = {key: torch.optim.AdamW(self.critics[key].parameters(), lr=1e-4, weight_decay=0.0) for key in self.keys}
        self._module_metadata = build_cp114_module_metadata(
            self.actor_optimizers, self.critic_optimizers, self.actors, self.teacher_lower
        )
        self._metric_accumulator = []
        self._initial_teacher_lower_sha256 = state_dict_sha256(self.teacher_lower)
        self._initial_teacher_upper_sha256 = state_dict_sha256(self.teacher_upper)
        self._initial_upper_actor_sha256 = state_dict_sha256(self.actors["upper_body"])
        self._initial_student_lower_sha256 = state_dict_sha256(self.actors["lower_body"])
        self._initial_legacy_lower_sha256 = state_dict_sha256(self.actors["lower_body"].actor.legacy_projection)
        self._initial_critic_sha256 = {
            key: state_dict_sha256(critic) for key, critic in self.critics.items()
        }

    def module_metadata(self) -> dict:
        return self._module_metadata

    def _setup_storage(self):
        self.storage = create_cp114_rollout_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            self.device,
            self.observation_schema,
            self.num_act,
        )
        expected = {
            "actor_obs": self.observation_schema.legacy_actor_dim,
            "actor_obs_lower": self.observation_schema.student_lower_dim,
            "critic_obs": self.observation_schema.critic_dim,
        }
        for key, last_dim in expected.items():
            if getattr(self.storage, key).shape[-1] != last_dim:
                raise AssertionError(f"CP1.14 storage {key} dimension mismatch")
        self._contract_evidence["storage_dims"] = expected

    def _multi_actor_critic_rollout_step(self, obs_dict):
        actions_dict = {}
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            actor_obs_key = "actor_obs_lower" if key == "lower_body" else "actor_obs"
            actor_obs = obs_dict[actor_obs_key]
            expected_dim = (
                self.observation_schema.student_lower_dim
                if key == "lower_body"
                else self.observation_schema.legacy_actor_dim
            )
            if tuple(actor_obs.shape) != (self.num_envs, expected_dim):
                raise AssertionError(f"CP1.14 {key} rollout observation shape mismatch")
            if tuple(obs_dict["critic_obs"].shape) != (self.num_envs, self.observation_schema.critic_dim):
                raise AssertionError("CP1.14 critic rollout observation shape mismatch")
            self._contract_evidence[f"{key}_rollout_input_dim"] = actor_obs.shape[-1]
            self._contract_evidence["critic_rollout_input_dim"] = obs_dict["critic_obs"].shape[-1]
            actor = self.actors[key]
            actions = actor.act(actor_obs)
            actions_dict[key] = actions
            transition.actions = actions
            transition.actions_log_prob = actor.get_actions_log_prob(actions).detach().unsqueeze(1)
            transition.action_mean = actor.action_mean.detach()
            transition.action_sigma = actor.action_std.detach()
            transition.values = self.critic_evaluation(obs_dict["critic_obs"], key)
            transition.actor_obs = actor_obs.detach()
            transition.critic_obs = obs_dict["critic_obs"].detach()
        return actions_dict

    def _process_env_step(self, rewards, dones, infos):
        for key in self.keys:
            transition = getattr(self.multi_transitions, f"transition_{key}")
            transition.rewards = rewards[key]
            transition.dones = dones
            if "time_outs" in infos:
                transition.rewards += (
                    self.gamma
                    * transition.values
                    * infos["time_outs"].unsqueeze(1).to(self.device)
                )
        insert_cp114_multi_transitions(
            self.storage,
            self.multi_transitions,
            self.observation_schema,
            self.num_act,
        )
        self._contract_evidence["transition_insertions"] += 1
        for name in self.storage.stored_keys:
            tensor = self.storage.query_key(name)
            self._contract_evidence["storage_no_live_graph"] &= (
                not tensor.requires_grad and tensor.grad_fn is None
            )
        self.multi_transitions.clear()
        for actor in self.actors.values():
            actor.reset(dones)
        for critic in self.critics.values():
            critic.reset(dones)

    def _teacher_weight(self):
        return max(0.25, 1.0 - 0.75 * min(float(self.current_learning_iteration), 100.0) / 100.0)

    def _compute_ppo_loss(self, policy_state_dict, key):
        actions_batch = policy_state_dict["actions_" + key]
        target_values_batch = policy_state_dict["values_" + key]
        advantages_batch = policy_state_dict["advantages_" + key]
        returns_batch = policy_state_dict["returns_" + key]
        old_actions_log_prob_batch = policy_state_dict["actions_log_prob_" + key]
        old_mu_batch = policy_state_dict["action_mean_" + key]
        old_sigma_batch = policy_state_dict["action_sigma_" + key]
        actor_obs_key = "actor_obs_lower" if key == "lower_body" else "actor_obs"
        actor_obs = policy_state_dict[actor_obs_key]
        expected_actor_dim = (
            self.observation_schema.student_lower_dim
            if key == "lower_body"
            else self.observation_schema.legacy_actor_dim
        )
        if actor_obs.shape[-1] != expected_actor_dim:
            raise AssertionError(f"CP1.14 {key} minibatch observation dimension mismatch")
        critic_obs = policy_state_dict["critic_obs"]
        if critic_obs.shape[-1] != self.observation_schema.critic_dim:
            raise AssertionError("CP1.14 critic minibatch observation dimension mismatch")
        self._contract_evidence[f"{key}_batch_input_dim"] = actor_obs.shape[-1]
        self._contract_evidence["critic_batch_input_dim"] = critic_obs.shape[-1]
        actor = self.actors[key]
        actor.update_distribution(actor_obs)
        actions_log_prob_batch = actor.get_actions_log_prob(actions_batch)
        value_batch = self.critics[key].evaluate(critic_obs)
        mu_batch = actor.action_mean
        sigma_batch = actor.action_std
        entropy_batch = actor.entropy
        with torch.inference_mode():
            kl = torch.sum(torch.log(sigma_batch / old_sigma_batch + 1e-5) + (old_sigma_batch.square() + (old_mu_batch - mu_batch).square()) / (2.0 * sigma_batch.square() + 1e-5) - 0.5, dim=-1)
            kl_mean = kl.mean()
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate = -torch.squeeze(advantages_batch) * ratio
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.max((value_batch - returns_batch).square(), (value_clipped - returns_batch).square()).mean()
        else:
            value_loss = (returns_batch - value_batch).square().mean()
        entropy_loss = entropy_batch.mean()
        actor_loss = surrogate_loss - self.entropy_coef * entropy_loss
        teacher_mse = actor_loss.new_zeros(())
        l2sp = actor_loss.new_zeros(())
        if key == "lower_body":
            teacher_obs = actor_obs[..., : self.observation_schema.legacy_actor_dim]
            if teacher_obs.shape[-1] != self.observation_schema.legacy_actor_dim:
                raise AssertionError("CP1.14 teacher observation dimension mismatch")
            self._contract_evidence["teacher_batch_input_dim"] = teacher_obs.shape[-1]
            with torch.no_grad():
                teacher_mu = self.teacher_lower(teacher_obs)
            teacher_mse = (mu_batch - teacher_mu).square().mean()
            l2sp = sum((p - q.detach()).square().sum() for p, q in zip(actor.actor.legacy_parameters(), self.teacher_lower.parameters()))
            actor_loss = actor_loss + self._teacher_weight() * teacher_mse + self.l2sp_weight * l2sp
            batch_metrics = {"teacher_action_mse": float(teacher_mse.detach()), "action_delta_p95": float(torch.quantile((mu_batch - teacher_mu).abs(), 0.95).detach()), "action_delta_p99": float(torch.quantile((mu_batch - teacher_mu).abs(), 0.99).detach()), "action_delta_max": float((mu_batch - teacher_mu).abs().max().detach()), "legacy_parameter_drift": float(torch.sqrt(l2sp.detach().clamp_min(0.0))), "precision_projection_norm": float(actor.actor.precision_projection_norm().detach())}
            self._metric_accumulator.append(batch_metrics)
            self._contract_evidence.update(batch_metrics)
        return actor_loss, self.value_loss_coef * value_loss, value_loss, surrogate_loss, entropy_loss, kl_mean, teacher_mse, l2sp

    @staticmethod
    def _gradient_stats(parameters) -> tuple[bool, float]:
        gradients = [parameter.grad.detach() for parameter in parameters if parameter.grad is not None]
        if not gradients:
            return False, 0.0
        finite = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        norm = float(torch.sqrt(sum(gradient.square().sum() for gradient in gradients)).detach())
        return finite, norm

    def _record_gradient_evidence(self, name: str, parameters) -> None:
        finite, norm = self._gradient_stats(parameters)
        self._contract_evidence[f"{name}_gradient_finite"] = (
            self._contract_evidence.get(f"{name}_gradient_finite", True) and finite
        )
        self._contract_evidence[f"{name}_gradient_norm_max"] = max(
            float(self._contract_evidence.get(f"{name}_gradient_norm_max", 0.0)), norm
        )

    def _update_algo_step(self, policy_state_dict, loss_dict):
        for key in self.keys:
            actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean, teacher_mse, l2sp = self._compute_ppo_loss(policy_state_dict, key)
            self.critic_optimizers[key].zero_grad()
            if key == "lower_body":
                self.actor_optimizers[key].zero_grad()
                actor_loss.backward(retain_graph=False)
                self._record_gradient_evidence(
                    "precision_projection",
                    self.actors[key].actor.precision_projection.parameters(),
                )
                self._record_gradient_evidence(
                    "legacy_lower",
                    self.actors[key].actor.legacy_projection.parameters(),
                )
                self._contract_evidence["teacher_grad_all_none"] = all(
                    parameter.grad is None for parameter in self.teacher_lower.parameters()
                )
                self._contract_evidence["upper_grad_all_none"] = all(
                    parameter.grad is None for parameter in self.actors["upper_body"].parameters()
                )
                nn.utils.clip_grad_norm_(self.actors[key].parameters(), 1.0)
                self.actor_optimizers[key].step()
            critic_loss.backward()
            self._record_gradient_evidence(f"critic_{key}", self.critics[key].parameters())
            nn.utils.clip_grad_norm_(self.critics[key].parameters(), 1.0)
            self.critic_optimizers[key].step()
            loss_dict["Value_" + key] += value_loss.item()
            loss_dict["Surrogate_" + key] += surrogate_loss.item()
            loss_dict["Entropy_" + key] += entropy_loss.item()
            loss_dict["KL_" + key] += kl_mean.item()
        return loss_dict

    def contract_evidence(self) -> dict:
        evidence = dict(self._contract_evidence)
        evidence.update(
            {
                "teacher_lower_hash_unchanged": state_dict_sha256(self.teacher_lower)
                == self._initial_teacher_lower_sha256,
                "teacher_upper_hash_unchanged": state_dict_sha256(self.teacher_upper)
                == self._initial_teacher_upper_sha256,
                "upper_actor_hash_unchanged": state_dict_sha256(self.actors["upper_body"])
                == self._initial_upper_actor_sha256,
                "teacher_optimizer_member": any(
                    id(parameter) == id(optimized)
                    for parameter in self.teacher_lower.parameters()
                    for optimizer in self.actor_optimizers.values()
                    for group in optimizer.param_groups
                    for optimized in group["params"]
                ),
                "upper_optimizer_member": "upper_body" in self.actor_optimizers,
                "teacher_optimizer_member": "teacher_lower" in self.actor_optimizers,
                "student_lower_hash_changed": state_dict_sha256(self.actors["lower_body"])
                != self._initial_student_lower_sha256,
                "legacy_lower_hash_changed": state_dict_sha256(self.actors["lower_body"].actor.legacy_projection)
                != self._initial_legacy_lower_sha256,
                "critic_hash_changed": {
                    key: state_dict_sha256(critic) != self._initial_critic_sha256[key]
                    for key, critic in self.critics.items()
                },
                "precision_projection_norm": float(
                    self.actors["lower_body"].actor.precision_projection_norm().detach()
                ),
                "logger_contract_version": LOGGER_CONTRACT_VERSION,
                "module_metadata": self.module_metadata(),
            }
        )
        return evidence

    def _logging_to_writer(self, log_dict, train_log_dict, env_log_dict):
        """Log only real optimizer-backed rates and explicit frozen metadata."""
        writer = self.writer
        iteration = int(log_dict["it"])

        def emit(name: str, value, step: int = iteration) -> None:
            if writer is not None:
                writer.add_scalar(name, float(value), step)

        for loss_key, loss_value in log_dict["loss_dict"].items():
            emit(f"Loss/{loss_key}", loss_value)
        metadata = self.module_metadata()
        lower = metadata["lower_body"]
        critic = metadata["critic"]
        emit("actor/lower_body/legacy_lr", lower["legacy_lr"])
        emit("actor/lower_body/precision_projection_lr", lower["precision_projection_lr"])
        emit("actor/lower_body/trainable", 1)
        emit("actor/lower_body/optimizer_present", 1)
        emit("actor/upper_body/trainable", 0)
        emit("actor/upper_body/optimizer_present", 0)
        emit("actor/upper_body/frozen", 1)
        emit("actor/upper_body/learning_rate_applicable", 0)
        emit("teacher/lower_body/trainable", 0)
        emit("teacher/lower_body/optimizer_present", 0)
        emit("teacher/lower_body/frozen", 1)
        emit("teacher/lower_body/learning_rate_applicable", 0)
        for key, learning_rate in critic["learning_rates"].items():
            emit(f"critic/{key}/lr", learning_rate)
        emit("critic/lr", next(iter(critic["learning_rates"].values())))
        for key, actor in self.actors.items():
            emit(f"Policy/mean_noise_std_{key}", train_log_dict["mean_std"][key])
            emit(f"Policy/min_noise_std_val_{key}", actor.std.min().item())
            emit(f"Policy/min_noise_std_dim_{key}", torch.argmin(actor.std).item())
            if self.config.get("log_all_action_std", False) and writer is not None:
                for index, std_value in enumerate(actor.std.tolist()):
                    emit(f"Policy/action_std_{key}/dim_{index}", std_value)
        emit("Perf/total_fps", train_log_dict["fps"])
        emit("Perf/collection time", log_dict["collection_time"])
        emit("Perf/learning_time", log_dict["learn_time"])
        if len(log_dict["rewbuffer"]) > 0:
            emit("Train/mean_reward", statistics.mean(log_dict["rewbuffer"]))
            emit("Train/mean_episode_length", statistics.mean(log_dict["lenbuffer"]))
            emit("Train/mean_reward/time", statistics.mean(log_dict["rewbuffer"]), self.tot_time)
            emit("Train/mean_episode_length/time", statistics.mean(log_dict["lenbuffer"]), self.tot_time)
        for key in self.keys:
            if len(self.rewbuffer_decoupled[key]) > 0:
                mean_reward = statistics.mean(self.rewbuffer_decoupled[key])
                emit(f"Train/mean_reward_{key}", mean_reward)
                emit(f"Train/mean_reward_{key}/time", mean_reward, self.tot_time)
        for key, value in env_log_dict.items():
            emit(key, value)
        for name, attribute in (
            ("Env/action_scale_upper_body", "action_scale_upper_body"),
            ("Env/apply_force_scale", "apply_force_scale"),
            ("Env/command_height_scale", "command_height_scale"),
            ("Env/upper_body_tracking_sigma", "upper_body_tracking_sigma"),
        ):
            if hasattr(self.env, attribute):
                emit(name, torch.mean(getattr(self.env, attribute)).item())

        metric = {
            "iteration": iteration,
            "logger_contract_version": LOGGER_CONTRACT_VERSION,
            "module_metadata": metadata,
            "lower_legacy_lr": lower["legacy_lr"],
            "lower_precision_projection_lr": lower["precision_projection_lr"],
            "critic_lr": next(iter(critic["learning_rates"].values())),
            "upper_logging_state": "FROZEN",
            "teacher_logging_state": "FROZEN_TEACHER",
            "writer_enabled": writer is not None,
            "contract_evidence": self.contract_evidence(),
        }
        metrics_path = getattr(self, "cp1_14_metrics_path", None)
        if metrics_path is not None:
            path = Path(metrics_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(json.dumps(metric, sort_keys=True) + "\n")

    def _post_epoch_logging(self, log_dict, width=80, pad=35):
        self.teacher_action_weight = self._teacher_weight()
        super()._post_epoch_logging(log_dict, width=width, pad=pad)
        if self._metric_accumulator and self.writer is not None:
            keys = self._metric_accumulator[0].keys()
            for key in keys:
                value = float(np.mean([row[key] for row in self._metric_accumulator]))
                self.writer.add_scalar("CP1_14/" + key, value, log_dict["it"])
            self.writer.add_scalar("CP1_14/teacher_action_weight", self._teacher_weight(), log_dict["it"])
        self._metric_accumulator.clear()
        if hasattr(self.env, "cp1_14_update"):
            self.env.cp1_14_update = int(log_dict["it"]) + 1

    def save(self, path, infos=None):
        path_name = Path(path).stem
        saved_iteration = int(path_name.split("_", 1)[1]) if path_name.startswith("model_") else int(self.current_learning_iteration)
        payload = {
            "student_lower_actor_state_dict": self.actors["lower_body"].state_dict(),
            "upper_actor_state_dict": self.actors["upper_body"].state_dict(),
            "teacher_lower_state_dict": self.teacher_lower.state_dict(),
            "teacher_upper_state_dict": self.teacher_upper.state_dict(),
            "critic_model_state_dict": {key: self.critics[key].state_dict() for key in self.keys},
            "actor_optimizer_state_dict": {"lower_body": self.actor_optimizers["lower_body"].state_dict()},
            "critic_optimizer_state_dict": {key: self.critic_optimizers[key].state_dict() for key in self.keys},
            "scheduler_state_dict": {"type": "adaptive_kl", "actor_learning_rates": self.actor_learning_rates, "critic_learning_rates": self.critic_learning_rates, "teacher_action_weight": self._teacher_weight(), "managed_actor_keys": ["lower_body"]},
            "logger_contract_version": LOGGER_CONTRACT_VERSION,
            "module_metadata": self.module_metadata(),
            "upper_actor_frozen": True,
            "upper_optimizer_present": False,
            "teacher_lower_frozen": True,
            "teacher_lower_optimizer_present": False,
            "student_lower_optimizer_present": True,
            "critic_optimizer_present": True,
            "lower_optimizer_param_groups": optimizer_group_metadata(self.actor_optimizers["lower_body"]),
            "teacher_lower_sha256": state_dict_sha256(self.teacher_lower),
            "teacher_upper_sha256": state_dict_sha256(self.teacher_upper),
            "upper_actor_sha256": state_dict_sha256(self.actors["upper_body"]),
            "official_onnx_sha256": self.official_onnx_sha256,
            "usd_sha256": getattr(self, "resume_metadata", {}).get("usd_sha256"),
            "action_std": {key: self.actors[key].std.detach().cpu() for key in self.keys},
            "iter": saved_iteration,
            "curriculum_stage": int(getattr(self.env, "cp1_14_update", self.current_learning_iteration)),
            "command_sampler_state": {"resample_round": int(getattr(self.env, "cp1_13_resample_round", 0))},
            "rng_state": {"python": repr(random.getstate()), "numpy": np.random.get_state()[1].tolist(), "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
            "provenance": getattr(self, "resume_metadata", {}),
            "contract_evidence": self.contract_evidence(),
            "infos": infos,
            **checkpoint_schema_fields(self.observation_schema),
        }
        torch.save(payload, path)

    def load(self, ckpt_path):
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        required = ("student_lower_actor_state_dict", "upper_actor_state_dict", "teacher_lower_state_dict", "teacher_upper_state_dict", "critic_model_state_dict", "actor_optimizer_state_dict", "critic_optimizer_state_dict", "scheduler_state_dict", "action_std", "iter", "curriculum_stage", "command_sampler_state", "rng_state", "provenance", "observation_schema", "observation_schema_sha256", "logger_contract_version", "module_metadata", "upper_actor_frozen", "upper_optimizer_present", "teacher_lower_frozen", "teacher_lower_optimizer_present", "student_lower_optimizer_present", "critic_optimizer_present", "lower_optimizer_param_groups", "teacher_lower_sha256", "teacher_upper_sha256", "upper_actor_sha256", "official_onnx_sha256", "usd_sha256")
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError("CP1.14 checkpoint missing: " + ",".join(missing))
        validate_checkpoint_schema(payload, self.observation_schema)
        if payload["logger_contract_version"] != LOGGER_CONTRACT_VERSION:
            raise ValueError("CP1.14 logger contract version mismatch")
        validate_cp114_frozen_metadata(payload, self.module_metadata())
        if payload["student_lower_optimizer_present"] is not True or payload["critic_optimizer_present"] is not True:
            raise ValueError("CP1.14 trainable optimizer metadata invalid")
        self.actors["lower_body"].load_state_dict(payload["student_lower_actor_state_dict"])
        self.actors["upper_body"].load_state_dict(payload["upper_actor_state_dict"])
        self.teacher_lower.load_state_dict(payload["teacher_lower_state_dict"])
        self.teacher_upper.load_state_dict(payload["teacher_upper_state_dict"])
        for key in self.keys:
            self.critics[key].load_state_dict(payload["critic_model_state_dict"][key])
            self.critic_optimizers[key].load_state_dict(payload["critic_optimizer_state_dict"][key])
        self.actor_optimizers["lower_body"].load_state_dict(payload["actor_optimizer_state_dict"]["lower_body"])
        if state_dict_sha256(self.teacher_lower) != payload["teacher_lower_sha256"]:
            raise ValueError("CP1.14 teacher lower hash mismatch after load")
        if state_dict_sha256(self.teacher_upper) != payload["teacher_upper_sha256"]:
            raise ValueError("CP1.14 teacher upper hash mismatch after load")
        if state_dict_sha256(self.actors["upper_body"]) != payload["upper_actor_sha256"]:
            raise ValueError("CP1.14 upper actor hash mismatch after load")
        self.current_learning_iteration = int(payload["iter"])
        if hasattr(self.env, "cp1_14_update"):
            self.env.cp1_14_update = int(payload["curriculum_stage"])
        return payload.get("infos")


def build_static_student():
    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).eval().requires_grad_(False)
    student = CP114NativeLowerNetwork(official.lower_body).eval()
    return official, student
