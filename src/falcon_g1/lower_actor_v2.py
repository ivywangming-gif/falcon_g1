"""Strict CP1.10B Lower Actor V2 architecture and initialization contracts."""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from .cp1_6_actor import ActorBranch, FalconDualActor
from .cp1_7_training import PrivilegedCritic


LEGACY_OBSERVATION_DIM = 575
CURRENT_BASE_VELOCITY_DIM = 3
LOWER_OBSERVATION_DIM = 578
LOWER_ACTION_DIM = 15
UPPER_ACTION_DIM = 14
ACTION_DIM = 29
OFFICIAL_ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DEFAULT_OFFICIAL_ONNX = Path(
    "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _linear_layers(branch: nn.Module) -> list[nn.Linear]:
    return [layer for layer in branch.modules() if isinstance(layer, nn.Linear)]


class LowerActorV2(nn.Module):
    """578 -> 512 -> 256 -> 128 -> 15 with ELU activations."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(LOWER_OBSERVATION_DIM, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, LOWER_ACTION_DIM),
            ]
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != LOWER_OBSERVATION_DIM:
            raise ValueError(f"expected lower observation dim {LOWER_OBSERVATION_DIM}")
        first = self.layers[0]
        # Keep the legacy GEMM's 575-column accumulation order exact. This makes
        # zero-velocity V2 outputs numerically equivalent to the official branch.
        value = torch.nn.functional.linear(
            observation[..., :LEGACY_OBSERVATION_DIM],
            first.weight[:, :LEGACY_OBSERVATION_DIM],
            first.bias,
        ) + torch.nn.functional.linear(observation[..., LEGACY_OBSERVATION_DIM:], first.weight[:, LEGACY_OBSERVATION_DIM:], None)
        value = self.layers[1](value)
        for layer in self.layers[2:]:
            value = layer(value)
        return value


class FalconActorV2(nn.Module):
    """A 578-D lower branch and a strictly 575-D frozen upper branch."""

    def __init__(self, lower_body: LowerActorV2, upper_body: ActorBranch) -> None:
        super().__init__()
        self.lower_body = lower_body
        self.upper_body = upper_body
        self.upper_body.requires_grad_(False)

    def freeze_upper(self) -> None:
        self.upper_body.requires_grad_(False)

    def forward(self, lower_observation: torch.Tensor) -> torch.Tensor:
        if lower_observation.shape[-1] != LOWER_OBSERVATION_DIM:
            raise ValueError(f"expected actor observation dim {LOWER_OBSERVATION_DIM}")
        lower = self.lower_body(lower_observation)
        upper = self.upper_body(lower_observation[..., :LEGACY_OBSERVATION_DIM])
        return torch.cat((lower, upper), dim=-1)


class ActorCriticV2(nn.Module):
    def __init__(self, actor: FalconActorV2, critic: PrivilegedCritic, initial_std: float = 0.15):
        super().__init__()
        self.actor = actor
        self.critic = critic
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), math.log(initial_std)))


def load_official_actor(onnx_path: Path = DEFAULT_OFFICIAL_ONNX) -> FalconDualActor:
    """Import both official ONNX branches by exact initializer names."""
    import onnx
    from onnx import numpy_helper

    onnx_path = Path(onnx_path)
    actual_sha = file_sha256(onnx_path)
    if actual_sha != OFFICIAL_ONNX_SHA256:
        raise ValueError(f"official ONNX SHA256 mismatch: {actual_sha}")
    graph = onnx.load(onnx_path).graph
    initializers = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    actor = FalconDualActor()
    for branch_name, branch, output_dim in (
        ("lower_body", actor.lower_body, LOWER_ACTION_DIM),
        ("upper_body", actor.upper_body, UPPER_ACTION_DIM),
    ):
        prefix = f"actors.{branch_name}.actor_module.module"
        linears = _linear_layers(branch)
        expected_shapes = [(512, 575), (256, 512), (128, 256), (output_dim, 128)]
        if [tuple(layer.weight.shape) for layer in linears] != expected_shapes:
            raise ValueError(f"unexpected {branch_name} architecture")
        with torch.no_grad():
            for index, layer in enumerate(linears):
                graph_index = index * 2
                weight_name = f"{prefix}.{graph_index}.weight"
                bias_name = f"{prefix}.{graph_index}.bias"
                if weight_name not in initializers or bias_name not in initializers:
                    raise ValueError(f"missing official initializer: {weight_name}")
                layer.weight.copy_(torch.from_numpy(initializers[weight_name].copy()))
                layer.bias.copy_(torch.from_numpy(initializers[bias_name].copy()))
    return actor


def warmstart_zero_column_lower(official_lower: ActorBranch) -> LowerActorV2:
    result = LowerActorV2()
    old_layers = _linear_layers(official_lower)
    new_layers = _linear_layers(result)
    with torch.no_grad():
        new_layers[0].weight.zero_()
        new_layers[0].weight[:, :LEGACY_OBSERVATION_DIM].copy_(old_layers[0].weight)
        new_layers[0].bias.copy_(old_layers[0].bias)
        for old, new in zip(old_layers[1:], new_layers[1:]):
            new.weight.copy_(old.weight)
            new.bias.copy_(old.bias)
    return result


def fresh_lower(seed: int) -> LowerActorV2:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        result = LowerActorV2()
        linears = _linear_layers(result)
        for index, layer in enumerate(linears):
            nn.init.orthogonal_(layer.weight, gain=0.01 if index == len(linears) - 1 else math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
    return result


def fresh_critic(input_dim: int, seed: int) -> PrivilegedCritic:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return PrivilegedCritic(input_dim)


def build_candidate(
    candidate: str,
    critic_dim: int,
    onnx_path: Path = DEFAULT_OFFICIAL_ONNX,
    lower_seed: int = 1701,
    critic_seed: int = 2701,
) -> tuple[ActorCriticV2, FalconDualActor]:
    official = load_official_actor(onnx_path)
    if candidate == "A":
        lower = warmstart_zero_column_lower(official.lower_body)
    elif candidate == "B":
        lower = fresh_lower(lower_seed)
    else:
        raise ValueError("candidate must be A or B")
    upper = copy.deepcopy(official.upper_body)
    actor = FalconActorV2(lower, upper)
    model = ActorCriticV2(actor, fresh_critic(critic_dim, critic_seed))
    return model, official


def build_lower_observation(
    legacy_observation: torch.Tensor,
    root_linear_velocity_world: torch.Tensor,
    root_orientation_wxyz: torch.Tensor,
    velocity_scale: float = 1.0,
) -> torch.Tensor:
    if legacy_observation.shape[-1] != LEGACY_OBSERVATION_DIM:
        raise ValueError("legacy observation must end in 575")
    body_velocity = rotate_world_to_body_wxyz(root_linear_velocity_world, root_orientation_wxyz)
    result = torch.cat((legacy_observation, body_velocity * velocity_scale), dim=-1)
    if not torch.isfinite(result).all():
        raise ValueError("lower observation contains non-finite values")
    return result


def rotate_world_to_body_wxyz(vector_world: torch.Tensor, quaternion_wxyz: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors into the current root body frame using q conjugate."""
    if vector_world.shape[-1] != 3 or quaternion_wxyz.shape[-1] != 4:
        raise ValueError("vector and quaternion dimensions must be 3 and 4")
    if vector_world.shape[:-1] != quaternion_wxyz.shape[:-1]:
        raise ValueError("vector and quaternion batch shapes differ")
    q = quaternion_wxyz / torch.linalg.vector_norm(quaternion_wxyz, dim=-1, keepdim=True).clamp_min(1e-12)
    q_vector = q[..., 1:]
    # q^-1 * v * q: conjugating q changes the cross-product signs.
    cross = torch.cross(-q_vector, vector_world, dim=-1)
    return vector_world + 2.0 * (q[..., :1] * cross + torch.cross(-q_vector, cross, dim=-1))


def make_optimizer(model: ActorCriticV2, actor_lr: float, critic_lr: float) -> torch.optim.Adam:
    model.actor.upper_body.requires_grad_(False)

    def lower_std_only(gradient: torch.Tensor) -> torch.Tensor:
        output = gradient.clone()
        output[LOWER_ACTION_DIM:] = 0.0
        return output

    model.log_std.register_hook(lower_std_only)
    return torch.optim.Adam(
        [
            {"params": model.actor.lower_body.parameters(), "lr": actor_lr, "name": "lower_actor"},
            {"params": [model.log_std], "lr": actor_lr, "name": "lower_action_std"},
            {"params": model.critic.parameters(), "lr": critic_lr, "name": "critic"},
        ]
    )


def state_dict_equal(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def numerical_equivalence(
    model: ActorCriticV2,
    official: FalconDualActor,
    sample_count: int = 1000,
    seed: int = 3701,
) -> dict[str, float | int | str]:
    generator = torch.Generator().manual_seed(seed)
    legacy = torch.randn(sample_count, LEGACY_OBSERVATION_DIM, generator=generator)
    lower_observation = torch.cat((legacy, torch.zeros(sample_count, 3)), dim=-1)
    with torch.no_grad():
        official_lower = official.lower_body(legacy)
        candidate_lower = model.actor.lower_body(lower_observation)
        official_upper = official.upper_body(legacy)
        candidate_upper = model.actor.upper_body(legacy)
    lower_error = (official_lower - candidate_lower).abs()
    upper_error = (official_upper - candidate_upper).abs()
    return {
        "status": "PASS" if lower_error.max() <= 2e-6 and upper_error.max() == 0 else "FAIL",
        "sample_count": sample_count,
        "lower_max_abs_error": float(lower_error.max()),
        "lower_mean_abs_error": float(lower_error.mean()),
        "upper_max_abs_error": float(upper_error.max()),
    }
