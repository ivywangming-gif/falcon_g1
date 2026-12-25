"""CP1.10O command-gated pure-yaw residual actor.

The official actor and CP1.10D shared residual are frozen.  Only the new
pure-yaw head and its 15-dimensional log standard deviation are trainable.
"""

from __future__ import annotations

import hashlib
import math
from typing import Mapping

import torch
from torch import nn

from .cp1_10d_residual import (
    ACTION_MAX,
    ACTION_MIN,
    AnchorPreservingResidualActor,
    CandidateAResidualRepair,
    RESIDUAL_SCALE,
    bounded_official_action,
)
from .cp1_7_training import PrivilegedCritic
from .lower_actor_v2 import LOWER_ACTION_DIM, LOWER_OBSERVATION_DIM


PURE_YAW_HEAD_ACTION_STD = 0.05
PURE_YAW_MASK_WZ = 0.05
PURE_YAW_MASK_LINEAR = 0.025


def pure_yaw_mask(command: torch.Tensor) -> torch.Tensor:
    """Return a batch mask for commands that are pure yaw."""
    if command.shape[-1] != 3:
        raise ValueError("command must have three components")
    return (
        (command[..., 2].abs() >= PURE_YAW_MASK_WZ)
        & (command[..., 0].abs() <= PURE_YAW_MASK_LINEAR)
        & (command[..., 1].abs() <= PURE_YAW_MASK_LINEAR)
    )


class PureYawResidualHead(nn.Module):
    """578 -> 128 ELU -> 128 ELU -> 15, zero at initialization."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(LOWER_OBSERVATION_DIM, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, LOWER_ACTION_DIM),
        )
        linears = [layer for layer in self.network if isinstance(layer, nn.Linear)]
        with torch.random.fork_rng(devices=[]):
            for layer in linears[:-1]:
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(linears[-1].weight)
        nn.init.zeros_(linears[-1].bias)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != LOWER_OBSERVATION_DIM:
            raise ValueError(f"expected {LOWER_OBSERVATION_DIM}-D lower observation")
        return self.network(observation)


class CandidateCActor(nn.Module):
    """Frozen base/shared residual plus a command-gated pure-yaw residual."""

    def __init__(self, base_actor: AnchorPreservingResidualActor) -> None:
        super().__init__()
        self.official_lower = base_actor.official_lower
        self.official_upper = base_actor.official_upper
        self.shared_residual = base_actor.residual_adapter
        self.yaw_head = PureYawResidualHead()
        self.register_buffer("residual_scale", torch.tensor(float(RESIDUAL_SCALE)))
        self.official_lower.requires_grad_(False)
        self.official_upper.requires_grad_(False)
        self.shared_residual.requires_grad_(False)

    def components(
        self, observation: torch.Tensor, command: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        legacy = observation[..., :575]
        official = torch.cat(
            (
                bounded_official_action(self.official_lower(legacy)),
                bounded_official_action(self.official_upper(legacy)),
            ),
            dim=-1,
        )
        shared = self.residual_scale * torch.tanh(self.shared_residual(observation))
        mask = pure_yaw_mask(command).unsqueeze(-1)
        yaw = self.residual_scale * torch.tanh(self.yaw_head(observation))
        gated = yaw * mask
        lower = torch.clamp(
            official[..., :15] + shared + gated,
            min=ACTION_MIN,
            max=ACTION_MAX,
        )
        deterministic = torch.cat((lower, official[..., 15:]), dim=-1)
        return deterministic, official, shared, gated

    def deterministic_action(self, observation: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        return self.components(observation, command)[0]

    def yaw_mean(self, observation: torch.Tensor) -> torch.Tensor:
        return self.residual_scale * torch.tanh(self.yaw_head(observation))

    def compose(
        self,
        observation: torch.Tensor,
        command: torch.Tensor,
        sampled_yaw: torch.Tensor,
    ) -> torch.Tensor:
        deterministic, official, shared, _gated = self.components(observation, command)
        mask = pure_yaw_mask(command).unsqueeze(-1)
        lower = torch.clamp(official[..., :15] + shared + sampled_yaw * mask, ACTION_MIN, ACTION_MAX)
        return torch.cat((lower, deterministic[..., 15:]), dim=-1)


class CandidateCActorCritic(nn.Module):
    architecture_name = "CANDIDATE_C_COMMAND_GATED_PURE_YAW_HEAD"

    def __init__(
        self,
        base_actor: AnchorPreservingResidualActor,
        critic: PrivilegedCritic,
        initial_std: float = PURE_YAW_HEAD_ACTION_STD,
    ) -> None:
        super().__init__()
        self.actor = CandidateCActor(base_actor)
        self.critic = critic
        self.yaw_log_std = nn.Parameter(
            torch.full((LOWER_ACTION_DIM,), math.log(initial_std)), requires_grad=True
        )

    def distribution(self, observation: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor.yaw_mean(observation)
        std = self.yaw_log_std.exp().clamp(max=0.30).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def frozen_parameter_names(self) -> list[str]:
        return [
            name for name, parameter in self.named_parameters() if not parameter.requires_grad
        ]

    def trainable_parameter_names(self) -> list[str]:
        return [
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        ]


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_candidate_c_model(
    base_repair: CandidateAResidualRepair,
) -> CandidateCActorCritic:
    """Wrap an I11-loaded Candidate A repair without changing frozen tensors."""
    critic = base_repair.critic
    model = CandidateCActorCritic(base_repair.actor, critic)
    return model


def make_candidate_c_optimizer(
    model: CandidateCActorCritic,
    yaw_actor_lr: float = 1.0e-4,
    critic_lr: float = 3.0e-4,
) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {
                "params": list(model.actor.yaw_head.parameters()) + [model.yaw_log_std],
                "lr": yaw_actor_lr,
                "name": "pure_yaw_head",
            },
            {
                "params": list(model.critic.parameters()),
                "lr": critic_lr,
                "name": "critic",
            },
        ],
        eps=1.0e-5,
        betas=(0.9, 0.999),
    )

