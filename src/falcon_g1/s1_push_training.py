"""Trainable S1 Push-FALCON contracts.

This module is intentionally independent of the historical CP1 residual and
VOFA adapters.  It keeps the official 29-D action split and the 5 x 115
proprioceptive history, then appends object/task state to every history frame.
The recovered official actor weights are copied into the old columns and the
new columns are exactly zero-initialized.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import torch
from torch import nn

from .cp1_6_actor import ActorBranch
from .cp1_7_training import build_actor_frame_torch, generalized_advantage_estimate
from .cp1_policy import HISTORY_LENGTH, OBSERVATION_DIMS, OBSERVATION_ORDER, OBSERVATION_SCALES


OFFICIAL_ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
OFFICIAL_FALCON_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
OFFICIAL_FRAME_DIM = 115
OBJECT_FRAME_DIM = 17
S1_FRAME_DIM = OFFICIAL_FRAME_DIM + OBJECT_FRAME_DIM
S1_ACTOR_DIM = HISTORY_LENGTH * S1_FRAME_DIM
LOWER_ACTION_DIM = 15
UPPER_ACTION_DIM = 14
ACTION_DIM = 29

OBJECT_FIELDS = (
    ("desired_box_twist_B", 3, (1.0, 1.0, 1.0)),
    ("actual_box_twist_B", 3, (1.0, 1.0, 1.0)),
    ("box_pose_rel_base", 5, (1.0, 1.0, 1.0, 1.0, 1.0)),
    ("left_ee_rel_box", 3, (1.0, 1.0, 1.0)),
    ("right_ee_rel_box", 3, (1.0, 1.0, 1.0)),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def schema_payload() -> dict:
    return {
        "schema_version": "PUSH_FALCON_S1_V1",
        "history_length": HISTORY_LENGTH,
        "history_order": "oldest_to_newest",
        "official_frame_dim": OFFICIAL_FRAME_DIM,
        "object_frame_dim": OBJECT_FRAME_DIM,
        "actor_frame_dim": S1_FRAME_DIM,
        "actor_observation_dim": S1_ACTOR_DIM,
        "official_fields": {
            "order": list(OBSERVATION_ORDER),
            "dimensions": {name: OBSERVATION_DIMS[name] for name in OBSERVATION_ORDER},
            "scales": {name: OBSERVATION_SCALES[name] for name in OBSERVATION_ORDER},
        },
        "object_fields": [
            {"name": name, "dimension": dim, "scale": list(scale)}
            for name, dim, scale in OBJECT_FIELDS
        ],
        "object_privileged_excluded": [
            "exact_mass", "exact_friction", "raw_physx_contact_force", "privileged_collision_labels"
        ],
        "action": {
            "total": ACTION_DIM,
            "lower": LOWER_ACTION_DIM,
            "upper": UPPER_ACTION_DIM,
            "ordering": "official FALCON ordering; lower first, upper second",
            "action_scale": 0.25,
        },
    }


def schema_sha256() -> str:
    return hashlib.sha256(json.dumps(schema_payload(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_s1_frame(fields: Mapping[str, torch.Tensor], object_fields: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Build one 132-D frame while preserving the official 115-D prefix."""
    official = build_actor_frame_torch(fields)
    expected = {name for name, _dim, _scale in OBJECT_FIELDS}
    if set(object_fields) != expected:
        raise ValueError(f"S1 object fields mismatch: {set(object_fields)} != {expected}")
    pieces = []
    for name, dim, scale in OBJECT_FIELDS:
        value = object_fields[name]
        if value.ndim != 2 or value.shape[1] != dim:
            raise ValueError(f"{name}: expected (*,{dim}), got {tuple(value.shape)}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
        pieces.append(value * torch.as_tensor(scale, device=value.device, dtype=value.dtype))
    result = torch.cat((official, *pieces), dim=-1)
    if result.shape[1] != S1_FRAME_DIM:
        raise RuntimeError(f"S1 frame shape mismatch: {tuple(result.shape)}")
    return result


class S1ActorBranch(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(S1_ACTOR_DIM, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, output_dim),
        ])

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != S1_ACTOR_DIM:
            raise ValueError(f"S1 actor observation must end in {S1_ACTOR_DIM}")
        value = observation
        for layer in self.layers:
            value = layer(value)
        return value


class S1PrivilegedCritic(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation).squeeze(-1)


class S1ActorCritic(nn.Module):
    def __init__(self, critic_dim: int, initial_std: float = 0.35):
        super().__init__()
        self.lower_body = S1ActorBranch(LOWER_ACTION_DIM)
        self.upper_body = S1ActorBranch(UPPER_ACTION_DIM)
        self.critic = S1PrivilegedCritic(critic_dim)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), math.log(initial_std)))

    def actor(self, observation: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.lower_body(observation), self.upper_body(observation)), dim=-1)

    def distribution(self, observation: torch.Tensor, action_limit: float = 5.0):
        raw_mean = self.actor(observation)
        mean = action_limit * torch.tanh(raw_mean / action_limit)
        std = self.log_std.exp().clamp(min=1.0e-3, max=0.8).expand_as(mean)
        return torch.distributions.Normal(mean, std), raw_mean


def _old_linear_layers(actor: ActorBranch):
    return [layer for layer in actor.layers if isinstance(layer, nn.Linear)]


def recovered_actor_branch(payload: dict) -> ActorBranch:
    """Instantiate the exact 575-D recovered actor from a sidecar payload."""
    actor = ActorBranch(int(payload["action_dim"]))
    state = payload["actor_state_dict"]
    mapped = {
        "layers.0.weight": state["actor_module.module.0.weight"],
        "layers.0.bias": state["actor_module.module.0.bias"],
        "layers.2.weight": state["actor_module.module.2.weight"],
        "layers.2.bias": state["actor_module.module.2.bias"],
        "layers.4.weight": state["actor_module.module.4.weight"],
        "layers.4.bias": state["actor_module.module.4.bias"],
        "layers.6.weight": state["actor_module.module.6.weight"],
        "layers.6.bias": state["actor_module.module.6.bias"],
    }
    actor.load_state_dict(mapped, strict=True)
    return actor


def initialize_s1_branch(old_actor: ActorBranch, output_dim: int) -> S1ActorBranch:
    new_actor = S1ActorBranch(output_dim)
    old_layers = _old_linear_layers(old_actor)
    new_layers = _old_linear_layers(new_actor)
    if [tuple(layer.weight.shape) for layer in old_layers] != [(512, 575), (256, 512), (128, 256), (output_dim, 128)]:
        raise ValueError("recovered actor architecture does not match official contract")
    with torch.no_grad():
        new_layers[0].weight.zero_()
        new_layers[0].weight[:, :OFFICIAL_FRAME_DIM * HISTORY_LENGTH].copy_(old_layers[0].weight)
        new_layers[0].bias.copy_(old_layers[0].bias)
        for old_layer, new_layer in zip(old_layers[1:], new_layers[1:]):
            new_layer.weight.copy_(old_layer.weight)
            new_layer.bias.copy_(old_layer.bias)
    return new_actor


def build_s1_from_recovered(lower_path: Path, upper_path: Path, critic_dim: int) -> tuple[S1ActorCritic, dict]:
    lower_payload = torch.load(lower_path, map_location="cpu", weights_only=False)
    upper_payload = torch.load(upper_path, map_location="cpu", weights_only=False)
    if lower_payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256 or upper_payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256:
        raise RuntimeError("RECOVERED_ACTOR_OFFICIAL_ONNX_PROVENANCE_MISMATCH")
    lower_old = recovered_actor_branch(lower_payload)
    upper_old = recovered_actor_branch(upper_payload)
    model = S1ActorCritic(critic_dim)
    model.lower_body = initialize_s1_branch(lower_old, LOWER_ACTION_DIM)
    model.upper_body = initialize_s1_branch(upper_old, UPPER_ACTION_DIM)
    lower_std = lower_payload["actor_state_dict"].get("std")
    upper_std = upper_payload["actor_state_dict"].get("std")
    if lower_std is not None and upper_std is not None:
        with torch.no_grad():
            model.log_std[:15].copy_(torch.log(torch.as_tensor(lower_std).reshape(-1)[:15].clamp_min(1e-3)))
            model.log_std[15:].copy_(torch.log(torch.as_tensor(upper_std).reshape(-1)[:14].clamp_min(1e-3)))
    return model, {
        "lower_source": str(lower_path.resolve()),
        "upper_source": str(upper_path.resolve()),
        "lower_sha256": sha256(lower_path),
        "upper_sha256": sha256(upper_path),
        "official_onnx_sha256": OFFICIAL_ONNX_SHA256,
        "official_falcon_commit": OFFICIAL_FALCON_COMMIT,
        "critic": "fresh S1PrivilegedCritic initialization",
        "optimizer": "fresh Adam initialization",
    }


def regression_check(model: S1ActorCritic, lower_old: ActorBranch, upper_old: ActorBranch, observations: torch.Tensor) -> dict:
    if observations.ndim != 2 or observations.shape[1] != OFFICIAL_FRAME_DIM * HISTORY_LENGTH:
        raise ValueError("regression observations must be N x 575")
    with torch.no_grad():
        expected = torch.cat((lower_old(observations), upper_old(observations)), dim=-1)
        extended = torch.cat((observations, torch.zeros(observations.shape[0], S1_ACTOR_DIM - observations.shape[1], device=observations.device)), dim=-1)
        actual = model.actor(extended)
    delta = (actual - expected).abs()
    return {
        "max_abs": float(delta.max()),
        "mae": float(delta.mean()),
        "rmse": float(torch.sqrt(torch.mean(delta.square()))),
        "pass": bool(float(delta.max()) <= 1.0e-6),
        "samples": int(observations.shape[0]),
        "zero_object_columns": int(S1_ACTOR_DIM - observations.shape[1]),
    }


__all__ = [
    "ACTION_DIM", "LOWER_ACTION_DIM", "UPPER_ACTION_DIM", "S1_ACTOR_DIM", "S1_FRAME_DIM",
    "OFFICIAL_ONNX_SHA256", "OBJECT_FIELDS", "S1ActorCritic", "build_s1_frame", "build_s1_from_recovered",
    "generalized_advantage_estimate", "regression_check", "schema_payload", "schema_sha256", "sha256",
]
