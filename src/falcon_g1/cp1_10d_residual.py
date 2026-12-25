"""Anchor-preserving residual actor contract for CP1.10D."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from .cp1_7_training import PrivilegedCritic
from .lower_actor_v2 import (
    ACTION_DIM,
    DEFAULT_OFFICIAL_ONNX,
    LEGACY_OBSERVATION_DIM,
    LOWER_ACTION_DIM,
    LOWER_OBSERVATION_DIM,
    file_sha256,
    load_official_actor,
)


ACTION_MIN = -5.0
ACTION_MAX = 5.0
NORMAL_ACTION_RANGE = ACTION_MAX - ACTION_MIN
RESIDUAL_SCALE_FRACTION = 0.10
RESIDUAL_SCALE = RESIDUAL_SCALE_FRACTION * NORMAL_ACTION_RANGE
RESIDUAL_HIDDEN_DIMS = (128, 128)


def bounded_official_action(raw_action: torch.Tensor) -> torch.Tensor:
    limit = ACTION_MAX
    return limit * torch.tanh(raw_action / limit)


class ResidualAdapter(nn.Module):
    """578 -> 128 ELU -> 128 ELU -> 15 with an exact-zero last layer."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(LOWER_OBSERVATION_DIM, RESIDUAL_HIDDEN_DIMS[0]),
            nn.ELU(),
            nn.Linear(RESIDUAL_HIDDEN_DIMS[0], RESIDUAL_HIDDEN_DIMS[1]),
            nn.ELU(),
            nn.Linear(RESIDUAL_HIDDEN_DIMS[1], LOWER_ACTION_DIM),
        )
        final = self.network[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, lower_observation: torch.Tensor) -> torch.Tensor:
        if lower_observation.shape[-1] != LOWER_OBSERVATION_DIM:
            raise ValueError(f"expected {LOWER_OBSERVATION_DIM}-D lower observation")
        return self.network(lower_observation)


class AnchorPreservingResidualActor(nn.Module):
    """Frozen official dual actor plus a capped trainable lower residual."""

    outputs_bounded_action = True

    def __init__(self, official_actor: nn.Module) -> None:
        super().__init__()
        self.official_lower = official_actor.lower_body
        self.official_upper = official_actor.upper_body
        self.residual_adapter = ResidualAdapter()
        self.official_lower.requires_grad_(False)
        self.official_upper.requires_grad_(False)
        self.register_buffer("residual_scale", torch.tensor(RESIDUAL_SCALE))

    def base_action(self, lower_observation: torch.Tensor) -> torch.Tensor:
        legacy = lower_observation[..., :LEGACY_OBSERVATION_DIM]
        lower = bounded_official_action(self.official_lower(legacy))
        upper = bounded_official_action(self.official_upper(legacy))
        return torch.cat((lower, upper), dim=-1)

    def forward_with_components(
        self, lower_observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = self.base_action(lower_observation)
        delta = self.residual_adapter(lower_observation)
        residual = self.residual_scale * torch.tanh(delta)
        lower = torch.clamp(
            base[..., :LOWER_ACTION_DIM] + residual,
            min=ACTION_MIN,
            max=ACTION_MAX,
        )
        final = torch.cat((lower, base[..., LOWER_ACTION_DIM:]), dim=-1)
        return final, base, residual

    def forward(self, lower_observation: torch.Tensor) -> torch.Tensor:
        return self.forward_with_components(lower_observation)[0]


class CandidateAResidualRepair(nn.Module):
    """CANDIDATE_A_RESIDUAL_REPAIR actor, critic, and frozen policy std."""

    architecture_name = "CANDIDATE_A_RESIDUAL_REPAIR"

    def __init__(
        self,
        actor: AnchorPreservingResidualActor,
        critic: PrivilegedCritic,
        initial_log_std: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.critic = critic
        if initial_log_std is None:
            initial_log_std = torch.full((ACTION_DIM,), math.log(0.15))
        self.log_std = nn.Parameter(initial_log_std.detach().clone(), requires_grad=False)

    def distribution(self, observation: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor(observation)
        std = self.log_std.exp().clamp(max=0.30).expand_as(mean)
        return torch.distributions.Normal(mean, std)


def build_candidate_a_residual_repair(
    critic_dim: int,
    start_checkpoint: Path,
    official_onnx: Path = DEFAULT_OFFICIAL_ONNX,
) -> tuple[CandidateAResidualRepair, dict[str, Any]]:
    start_checkpoint = Path(start_checkpoint)
    official_onnx = Path(official_onnx)
    payload = torch.load(start_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("iteration") != 0:
        raise ValueError("CP1.10D must start from Candidate A iteration 0000")
    official = load_official_actor(official_onnx)
    critic = PrivilegedCritic(critic_dim)
    if "critic" in payload:
        critic.load_state_dict(payload["critic"], strict=True)
    model = CandidateAResidualRepair(
        AnchorPreservingResidualActor(official),
        critic,
        payload.get("log_std"),
    )
    provenance = {
        "architecture": model.architecture_name,
        "start_checkpoint": str(start_checkpoint.resolve()),
        "start_checkpoint_sha256": file_sha256(start_checkpoint),
        "start_iteration": 0,
        "official_onnx": str(official_onnx.resolve()),
        "official_onnx_sha256": file_sha256(official_onnx),
        "official_lower_frozen": True,
        "upper_actor_frozen": True,
        "residual_only": True,
        "action_min": ACTION_MIN,
        "action_max": ACTION_MAX,
        "normal_action_range": NORMAL_ACTION_RANGE,
        "residual_scale_fraction": RESIDUAL_SCALE_FRACTION,
        "residual_scale": RESIDUAL_SCALE,
    }
    return model, provenance


def make_residual_optimizer(
    model: CandidateAResidualRepair,
    actor_lr: float = 5.0e-6,
    critic_lr: float = 3.0e-4,
) -> torch.optim.Adam:
    model.actor.official_lower.requires_grad_(False)
    model.actor.official_upper.requires_grad_(False)
    model.log_std.requires_grad_(False)
    return torch.optim.Adam(
        [
            {
                "params": model.actor.residual_adapter.parameters(),
                "lr": actor_lr,
                "name": "residual_adapter",
            },
            {"params": model.critic.parameters(), "lr": critic_lr, "name": "critic"},
        ]
    )


def residual_checkpoint_payload(
    model: CandidateAResidualRepair,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    base_provenance: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "architecture": model.architecture_name,
        "iteration": int(iteration),
        "residual_adapter": model.actor.residual_adapter.state_dict(),
        "critic": model.critic.state_dict(),
        "log_std_frozen": model.log_std.detach().clone(),
        "optimizer": optimizer.state_dict(),
        "base_checkpoint_provenance": dict(base_provenance),
        "metrics": dict(metrics or {}),
    }
