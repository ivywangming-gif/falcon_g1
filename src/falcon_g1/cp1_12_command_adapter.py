"""Pure contracts for the CP1.12 recurrent FALCON command adapter.

This module deliberately has no Isaac Lab dependency.  The trainable policy
changes only the three high-level locomotion commands; the official 29-DoF
FALCON actor remains an opaque, frozen downstream controller.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Mapping, Sequence

import torch
from torch import nn


CONTROL_DT = 0.02
ADAPTER_OBSERVATION_FIELDS = (
    ("desired_body_twist", 3, (1.0, 1.0, 1.0), "m/s,m/s,rad/s"),
    ("measured_body_twist", 3, (1.0, 1.0, 1.0), "m/s,m/s,rad/s"),
    ("signed_twist_error", 3, (1.0, 1.0, 1.0), "m/s,m/s,rad/s"),
    ("bounded_leaky_error", 3, (1.0, 1.0, 1.0), "m/s,m/s,rad/s"),
    ("previous_corrected_command", 3, (1.0, 1.0, 1.0), "m/s,m/s,rad/s"),
    ("previous_adapter_residual", 3, (1.0, 1.0, 1.0), "m/s,m/s,rad/s"),
    ("root_angular_velocity_body", 3, (0.25, 0.25, 0.25), "rad/s"),
    ("projected_gravity_body", 3, (1.0, 1.0, 1.0), "unitless"),
    ("root_height", 1, (1.0,), "m"),
    ("foot_contact_flags", 2, (1.0, 1.0), "bool"),
)
ADAPTER_OBSERVATION_DIM = sum(item[1] for item in ADAPTER_OBSERVATION_FIELDS)
ADAPTER_OBSERVATION_SCHEMA = {
    "frame": "robot_body",
    "signed": True,
    "control_dt_s": CONTROL_DT,
    "dimension": ADAPTER_OBSERVATION_DIM,
    "fields": [
        {"name": name, "dim": dim, "scale": list(scale), "units": units}
        for name, dim, scale, units in ADAPTER_OBSERVATION_FIELDS
    ],
}
ADAPTER_OBSERVATION_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(ADAPTER_OBSERVATION_SCHEMA, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


@dataclass(frozen=True)
class CommandContract:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    residual_limit: tuple[float, float, float]
    rate_limit_per_step: tuple[float, float, float]
    source: str

    def as_dict(self) -> dict:
        return {
            "minimum": list(self.minimum), "maximum": list(self.maximum),
            "residual_limit": list(self.residual_limit),
            "rate_limit_per_step": list(self.rate_limit_per_step),
            "control_dt_s": CONTROL_DT, "source": self.source,
        }


def parse_official_command_contract(path: Path) -> CommandContract:
    """Parse vx/vy/wz limits from the pinned official HumanoidVerse yaml."""
    text = Path(path).read_text()
    aliases = (("lin_vel_x", "vx"), ("lin_vel_y", "vy"), ("ang_vel_yaw", "wz"))
    values: list[tuple[float, float]] = []
    for official_name, short_name in aliases:
        pattern = rf"(?m)^\s*(?:{official_name}|{short_name})\s*:\s*\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]"
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"missing official command limit for {official_name}")
        low, high = float(match.group(1)), float(match.group(2))
        if not math.isfinite(low + high) or low >= high:
            raise ValueError(f"invalid official command range for {official_name}")
        values.append((low, high))
    minimum = tuple(item[0] for item in values)
    maximum = tuple(item[1] for item in values)
    residual = tuple(0.5 * (high - low) for low, high in values)
    return CommandContract(minimum, maximum, residual, (0.04, 0.04, 0.08), str(Path(path).resolve()))


def build_adapter_observation(fields: Mapping[str, torch.Tensor]) -> torch.Tensor:
    expected = {item[0] for item in ADAPTER_OBSERVATION_FIELDS}
    if set(fields) != expected:
        raise ValueError(f"adapter fields differ: missing={expected-set(fields)}, extra={set(fields)-expected}")
    count = next(iter(fields.values())).shape[0]
    pieces = []
    for name, dim, scale, _units in ADAPTER_OBSERVATION_FIELDS:
        value = fields[name]
        if value.shape != (count, dim):
            raise ValueError(f"{name}: expected {(count, dim)}, got {tuple(value.shape)}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains nonfinite values")
        pieces.append(value * torch.as_tensor(scale, dtype=value.dtype, device=value.device))
    result = torch.cat(pieces, dim=-1)
    if result.shape != (count, ADAPTER_OBSERVATION_DIM):
        raise AssertionError(result.shape)
    return result


class FalconRecurrentCommandAdapter(nn.Module):
    """27 -> Linear128/ELU -> GRU128 -> Linear128/ELU -> Linear3."""

    hidden_dim = 128
    output_dim = 3

    def __init__(self, observation_dim: int = ADAPTER_OBSERVATION_DIM) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.input_layer = nn.Linear(self.observation_dim, 128)
        self.activation = nn.ELU()
        self.gru = nn.GRUCell(128, 128)
        self.output_layer = nn.Linear(128, 128)
        self.final = nn.Linear(128, 3)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def initial_hidden(self, count: int, *, device=None, dtype=None) -> torch.Tensor:
        parameter = next(self.parameters())
        return torch.zeros(count, self.hidden_dim, device=device or parameter.device, dtype=dtype or parameter.dtype)

    def forward(self, observation: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if observation.shape[-1] != self.observation_dim or hidden.shape != (*observation.shape[:-1], self.hidden_dim):
            raise ValueError("adapter observation/hidden shape mismatch")
        encoded = self.activation(self.input_layer(observation))
        next_hidden = self.gru(encoded, hidden)
        raw_mean = self.final(self.activation(self.output_layer(next_hidden)))
        return raw_mean, next_hidden


class AdapterState:
    """Per-env recurrent/control state with token-guarded single advancement."""

    def __init__(self, num_envs: int, device: torch.device | str, hidden_dim: int = 128) -> None:
        self.hidden = torch.zeros(num_envs, hidden_dim, device=device)
        self.leaky_error = torch.zeros(num_envs, 3, device=device)
        self.previous_corrected = torch.zeros(num_envs, 3, device=device)
        self.previous_residual = torch.zeros(num_envs, 3, device=device)
        self.advance_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._last_token = -1

    def reset(self, env_ids: torch.Tensor) -> None:
        self.hidden[env_ids] = 0
        self.leaky_error[env_ids] = 0
        self.previous_corrected[env_ids] = 0
        self.previous_residual[env_ids] = 0
        self.advance_count[env_ids] = 0

    def observation_fields(
        self, desired: torch.Tensor, measured: torch.Tensor, root_ang_vel: torch.Tensor,
        projected_gravity: torch.Tensor, root_height: torch.Tensor, foot_contact: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Pure getter: it never changes hidden, integrator, or counters."""
        return {
            "desired_body_twist": desired,
            "measured_body_twist": measured,
            "signed_twist_error": desired - measured,
            "bounded_leaky_error": self.leaky_error,
            "previous_corrected_command": self.previous_corrected,
            "previous_adapter_residual": self.previous_residual,
            "root_angular_velocity_body": root_ang_vel,
            "projected_gravity_body": projected_gravity,
            "root_height": root_height.reshape(-1, 1),
            "foot_contact_flags": foot_contact.float(),
        }

    def advance(
        self, token: int, next_hidden: torch.Tensor, desired: torch.Tensor, measured: torch.Tensor,
        corrected: torch.Tensor, residual: torch.Tensor, active: torch.Tensor | None = None,
    ) -> None:
        if token <= self._last_token:
            raise RuntimeError("adapter hidden may advance only once per official control step")
        if active is None:
            active = torch.ones(self.hidden.shape[0], dtype=torch.bool, device=self.hidden.device)
        error = desired - measured
        # Runtime state is environment-owned, never part of the PPO graph.
        with torch.no_grad():
            self.hidden[active] = next_hidden[active].detach()
            self.leaky_error[active] = torch.clamp(0.96 * self.leaky_error[active] + 0.04 * error[active], -1.0, 1.0).detach()
            self.previous_corrected[active] = corrected[active].detach()
            self.previous_residual[active] = residual[active].detach()
        self.advance_count[active] += 1
        self._last_token = int(token)


def bound_and_rate_limit(
    desired: torch.Tensor, sampled_residual: torch.Tensor, previous_corrected: torch.Tensor,
    contract: CommandContract,
) -> dict[str, torch.Tensor]:
    minimum = torch.as_tensor(contract.minimum, device=desired.device, dtype=desired.dtype)
    maximum = torch.as_tensor(contract.maximum, device=desired.device, dtype=desired.dtype)
    residual_limit = torch.as_tensor(contract.residual_limit, device=desired.device, dtype=desired.dtype)
    rate = torch.as_tensor(contract.rate_limit_per_step, device=desired.device, dtype=desired.dtype)
    bounded = torch.maximum(torch.minimum(sampled_residual, residual_limit), -residual_limit)
    preclip = desired + bounded
    clipped = torch.maximum(torch.minimum(preclip, maximum), minimum)
    delta = clipped - previous_corrected
    after_rate = previous_corrected + torch.maximum(torch.minimum(delta, rate), -rate)
    return {
        "bounded_residual": bounded,
        "corrected_before_rate_limit": clipped,
        "corrected_command": after_rate,
        "command_clipped": torch.any(preclip != clipped, dim=-1),
        "rate_limit_active": torch.any(delta.abs() > rate, dim=-1),
    }


TRACKING_SCALES = (0.10, 0.10, 0.10)
REWARD_WEIGHTS = {
    "twist_tracking": 2.0, "integrated_twist_error": 0.5, "wrong_sign": 0.25,
    "adapter_residual_l2": 0.02, "corrected_command_rate": 0.02,
    "stand_motion": 0.5, "upright": 0.5, "root_height": 0.25,
    "vertical_velocity": 0.05, "roll_pitch_rate": 0.05, "torque_ratio": 0.02,
    "illegal_contact": 1.0, "termination": 5.0,
}


def reward_terms(
    desired: torch.Tensor, measured: torch.Tensor, integrated_error: torch.Tensor,
    residual: torch.Tensor, corrected_rate: torch.Tensor, projected_gravity: torch.Tensor,
    root_height: torch.Tensor, root_linear_velocity: torch.Tensor, root_angular_velocity: torch.Tensor,
    torque_ratio: torch.Tensor, illegal_contact: torch.Tensor, terminated: torch.Tensor,
) -> dict[str, torch.Tensor]:
    scales = torch.as_tensor(TRACKING_SCALES, device=desired.device, dtype=desired.dtype)
    normalized = (measured - desired) / scales
    huber = torch.where(normalized.abs() <= 1.0, 0.5 * normalized.square(), normalized.abs() - 0.5)
    moving = desired.abs() > 1e-6
    wrong = ((measured * desired) < 0.0) & moving
    stand = torch.all(~moving, dim=-1)
    upright_error = torch.square(projected_gravity[:, :2]).sum(-1)
    terms = {
        "twist_tracking": torch.exp(-huber.mean(-1)),
        "integrated_twist_error": -torch.mean(torch.square(integrated_error / scales), dim=-1),
        "wrong_sign": -wrong.float().mean(-1),
        "adapter_residual_l2": -torch.mean(residual.square(), dim=-1),
        "corrected_command_rate": -torch.mean(corrected_rate.square(), dim=-1),
        "stand_motion": -stand.float() * torch.mean(measured.square(), dim=-1),
        "upright": -upright_error,
        "root_height": -torch.square(root_height - 0.75),
        "vertical_velocity": -torch.square(root_linear_velocity[:, 2]),
        "roll_pitch_rate": -torch.mean(root_angular_velocity[:, :2].square(), dim=-1),
        "torque_ratio": -torch.mean(torque_ratio.square(), dim=-1),
        "illegal_contact": -illegal_contact.float(),
        "termination": -terminated.float(),
    }
    return terms


def weighted_reward(terms: Mapping[str, torch.Tensor], step_dt: float = CONTROL_DT) -> torch.Tensor:
    if set(terms) != set(REWARD_WEIGHTS):
        raise ValueError("reward term contract changed")
    return sum(REWARD_WEIGHTS[name] * value for name, value in terms.items()) * float(step_dt)


@dataclass(frozen=True)
class CommandCase:
    name: str
    command: tuple[float, float, float]
    family: str


def command_cases() -> tuple[CommandCase, ...]:
    result = [CommandCase("stand", (0.0, 0.0, 0.0), "stand")]
    for family, axis in (("vx", 0), ("vy", 1), ("yaw", 2)):
        for magnitude in (0.1, 0.2, 0.3, 0.4, 0.5):
            for sign, label in ((1.0, "pos"), (-1.0, "neg")):
                value = [0.0, 0.0, 0.0]; value[axis] = sign * magnitude
                result.append(CommandCase(f"{family}_{label}_{magnitude:.1f}", tuple(value), family))
    for magnitude in (0.1, 0.2, 0.3, 0.4, 0.5):
        for sign, label in ((1.0, "pos"), (-1.0, "neg")):
            result.append(CommandCase(f"arc_{label}_{magnitude:.1f}", (magnitude, 0.0, sign * magnitude), "arc"))
    if len(result) != 41 or len({case.name for case in result}) != 41:
        raise AssertionError("41-case command contract broken")
    return tuple(result)


def active_magnitudes(update: int) -> tuple[float, ...]:
    if not 1 <= update <= 100:
        raise ValueError("formal PPO update must be in [1,100]")
    return (0.1, 0.2) if update <= 30 else ((0.1, 0.2, 0.3, 0.4) if update <= 70 else (0.1, 0.2, 0.3, 0.4, 0.5))


class BalancedCommandCurriculum:
    """Deterministic family/sign/magnitude-balanced transition stream."""

    families = ("stand", "vx", "vy", "yaw", "arc")
    target_proportions = (0.10, 0.225, 0.225, 0.225, 0.225)

    def __init__(self, seed: int = 1212) -> None:
        self.seed = int(seed)
        self.emitted: list[str] = []
        self.family_cursor = 0
        self.family_counts = {name: 0 for name in self.families}
        self.value_cursor = {name: 0 for name in self.families}

    def sample(self, count: int, update: int) -> list[CommandCase]:
        magnitudes = active_magnitudes(update)
        result = []
        for _ in range(count):
            total = sum(self.family_counts.values()) + 1
            family = min(
                self.families,
                key=lambda name: (self.family_counts[name] + 1) / (self.target_proportions[self.families.index(name)] * total),
            )
            if family == "stand":
                case = CommandCase("stand", (0.0, 0.0, 0.0), "stand")
            else:
                cursor = self.value_cursor[family]
                magnitude = magnitudes[(cursor // 2) % len(magnitudes)]
                sign = 1.0 if cursor % 2 == 0 else -1.0
                label = "pos" if sign > 0 else "neg"
                if family == "vx": command = (sign * magnitude, 0.0, 0.0)
                elif family == "vy": command = (0.0, sign * magnitude, 0.0)
                elif family == "yaw": command = (0.0, 0.0, sign * magnitude)
                else: command = (magnitude, 0.0, sign * magnitude)
                case = CommandCase(f"{family}_{label}_{magnitude:.1f}", command, family)
                self.value_cursor[family] += 1
            self.family_counts[family] += 1
            self.emitted.append(case.name)
            result.append(case)
        return result

    def sequence_sha256(self) -> str:
        return hashlib.sha256("\n".join(self.emitted).encode()).hexdigest()


def mirror_command(command: torch.Tensor) -> torch.Tensor:
    result = command.clone(); result[..., 1] *= -1; result[..., 2] *= -1
    return result


def state_dict_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_update_cap(max_updates: int, checkpoints: Sequence[int]) -> None:
    if max_updates != 100 or tuple(checkpoints) != (10, 25, 50, 75, 100):
        raise ValueError("CP1.12 formal campaign is hard capped at exactly 100 PPO updates")
