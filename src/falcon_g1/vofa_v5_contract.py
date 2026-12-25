"""Clean VOFA-G1 privileged-teacher contracts (S2X_V5).

This module is intentionally simulator independent.  It contains only the
stable high-level observation/action/reward boundary used by the V5 runner;
the official 29-DoF FALCON policy remains an opaque downstream controller.
No legacy S1 transforms (``tanh``, hand-written scales, slew limits, or
residual boxes) are implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

try:  # torch is optional for the pure contract layer
    import torch
    from torch import nn
except Exception:  # pragma: no cover - numpy-only installations
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Frozen dimensions and task constants
# ---------------------------------------------------------------------------
ACTOR_DIM = 71
CRITIC_PRIVILEGED_DIM = 14
CRITIC_DIM = ACTOR_DIM + CRITIC_PRIVILEGED_DIM
HIGH_LEVEL_ACTION_DIM = 17
UPPER_DIM = 14
LOWER_COMMAND_DIM = 3
FALCON_ACTION_DIM = 29
PHYSICS_HZ = 200
FALCON_HZ = 50
HIGH_LEVEL_HZ = 50
FALCON_HISTORY_LENGTH = 5
ROOT_HEIGHT_M = 0.75
WALKING_FLAG = 1.0
WAIST_COMMAND = (0.0, 0.0, 0.0)
SPHERE_RADIUS_M = 0.032
BOX_MASS_KG = 5.0
BOX_FRICTION = 0.15
BOX_DIMS_M = (1.40, 0.70, 0.80)
RESET_BASE_TO_BOX_CENTER_M = 1.80
PENALTY_SCHEDULE = (0.2, 1.0, 1000, 10000)
PENALTY_COEF = 0.2  # first <=500 updates; framework-derived schedule metadata

ACTOR_FIELD_SCHEMA: tuple[tuple[str, int], ...] = (
    ("base_linear_velocity_b", 3),
    ("base_angular_velocity_b", 3),
    ("projected_gravity_b", 3),
    ("previous_high_level_action", 17),
    ("upper_q", 14),
    ("upper_dq", 14),
    ("left_right_ee_object_relative_position_b", 6),
    ("object_rotation_matrix_b", 9),
    ("relative_goal_xy_b", 2),
)
PRIVILEGED_FIELD_SCHEMA: tuple[tuple[str, int], ...] = (
    ("object_contact_flag", 1),
    ("object_com_b", 3),
    ("object_mass_kg", 1),
    ("object_dimensions_m", 3),
    ("object_linear_velocity_b", 3),
    ("object_angular_velocity_b", 3),
)

# Friendly aliases make the boundary less error prone while preserving one
# canonical serialized schema.
_ALIASES: dict[str, str] = {
    "base_lin_vel": "base_linear_velocity_b",
    "base_linear_velocity": "base_linear_velocity_b",
    "root_linear_velocity_b": "base_linear_velocity_b",
    "base_ang_vel": "base_angular_velocity_b",
    "base_angular_velocity": "base_angular_velocity_b",
    "root_angular_velocity_b": "base_angular_velocity_b",
    "gravity_b": "projected_gravity_b",
    "previous_action": "previous_high_level_action",
    "upper_position": "upper_q",
    "upper_velocity": "upper_dq",
    "ee_object_relative_position_b": "left_right_ee_object_relative_position_b",
    "ee_object_relative_positions_b": "left_right_ee_object_relative_position_b",
    "object_rotation_b": "object_rotation_matrix_b",
    "object_rot_b": "object_rotation_matrix_b",
    "goal_xy_b": "relative_goal_xy_b",
}


def _canonical_fields(fields: Mapping[str, Any], schema: Sequence[tuple[str, int]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in fields.items():
        canonical = _ALIASES.get(key, key)
        if canonical in out:
            raise ValueError(f"duplicate field after aliasing: {canonical}")
        out[canonical] = value
    expected = {name for name, _ in schema}
    missing = expected - set(out)
    extra = set(out) - expected
    if missing or extra:
        raise ValueError(f"field schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    return out


def _is_torch(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _shape_last(value: Any, dim: int, name: str) -> None:
    shape = tuple(value.shape) if hasattr(value, "shape") else tuple(np.asarray(value).shape)
    if not shape or shape[-1] != dim:
        raise ValueError(f"{name}: expected last dimension {dim}, got {shape}")
    if _is_torch(value):
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
    elif not np.isfinite(np.asarray(value)).all():
        raise ValueError(f"{name} contains non-finite values")


def _cat(values: Sequence[Any], dim: int = -1) -> Any:
    if values and _is_torch(values[0]):
        return torch.cat(list(values), dim=dim)
    return np.concatenate([np.asarray(x, dtype=np.float32) for x in values], axis=dim).astype(np.float32, copy=False)


def build_actor_observation(fields: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
    """Build the exact 71-D actor observation.

    Inputs may be one-dimensional vectors or batched arrays/tensors.  All
    object geometry fields are *already* required to be in the robot-base
    frame; this function deliberately does not perform a hidden transform.
    """
    if fields is None:
        fields = kwargs
    elif kwargs:
        raise ValueError("pass either a field mapping or keyword fields, not both")
    canonical = _canonical_fields(fields, ACTOR_FIELD_SCHEMA)
    values = []
    for name, dim in ACTOR_FIELD_SCHEMA:
        value = canonical[name]
        _shape_last(value, dim, name)
        values.append(value)
    result = _cat(values)
    if result.shape[-1] != ACTOR_DIM:
        raise AssertionError(f"ACTOR_DIM drift: {result.shape}")
    return result


def build_privileged_critic_observation(actor_observation: Any, fields: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
    """Append the 14-D asymmetric-critic state to a 71-D actor vector."""
    if getattr(actor_observation, "shape", None) is None or actor_observation.shape[-1] != ACTOR_DIM:
        raise ValueError(f"actor observation must end in {ACTOR_DIM}, got {getattr(actor_observation, 'shape', None)}")
    if fields is None:
        fields = kwargs
    elif kwargs:
        raise ValueError("pass either a field mapping or keyword privileged fields, not both")
    canonical = _canonical_fields(fields, PRIVILEGED_FIELD_SCHEMA)
    values = []
    for name, dim in PRIVILEGED_FIELD_SCHEMA:
        value = canonical[name]
        _shape_last(value, dim, name)
        values.append(value)
    result = _cat([actor_observation, *values])
    if result.shape[-1] != CRITIC_DIM:
        raise AssertionError(f"CRITIC_DIM drift: {result.shape}")
    return result


# Explicit aliases used by scripts/tests written during earlier V5 planning.
build_v5_actor_observation = build_actor_observation
build_v5_critic_observation = build_privileged_critic_observation
build_teacher_actor_observation = build_actor_observation
V5_ACTOR_OBS_DIM = ACTOR_DIM
V5_CRITIC_OBS_DIM = CRITIC_DIM
VOFA_ACTOR_DIM = ACTOR_DIM
VOFA_CRITIC_DIM = CRITIC_DIM


def observation_schema() -> dict[str, Any]:
    return {
        "actor_dim": ACTOR_DIM,
        "critic_dim": CRITIC_DIM,
        "actor_fields": [{"name": n, "dim": d, "frame": "robot_base" if "object" in n or "goal" in n else "native"} for n, d in ACTOR_FIELD_SCHEMA],
        "critic_privileged_fields": [{"name": n, "dim": d, "frame": "robot_base" if n.endswith("_b") or n == "object_com_b" else "native"} for n, d in PRIVILEGED_FIELD_SCHEMA],
        "geometry_frame": "robot_base",
        "history": {"length": FALCON_HISTORY_LENGTH, "low_level_only": True},
        "assertions": ["ACTOR_DIM=71", "CRITIC_DIM=85"],
    }


# ---------------------------------------------------------------------------
# Direct physical command adapter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OfficialCommandRanges:
    """Ranges parsed from the trusted G1 config (never hand-written)."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {"minimum": list(self.minimum), "maximum": list(self.maximum), "source": self.source}


def parse_official_command_ranges(config_path: str | Path) -> OfficialCommandRanges:
    """Parse ``lin_vel_x``, ``lin_vel_y`` and ``ang_vel_yaw`` from YAML text.

    The parser intentionally accepts equal endpoints (a fixed command is a
    valid official range) and raises when any field is absent; callers cannot
    silently fall back to a project-local scale.
    """
    text = Path(config_path).read_text()
    aliases = (("lin_vel_x", "vx"), ("lin_vel_y", "vy"), ("ang_vel_yaw", "wz"))
    pairs: list[tuple[float, float]] = []
    for primary, alias in aliases:
        match = None
        for name in (primary, alias):
            match = re.search(rf"(?m)^\s*{re.escape(name)}\s*:\s*\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]", text)
            if match:
                break
        if match is None:
            raise ValueError(f"official command range missing: {primary}")
        low, high = float(match.group(1)), float(match.group(2))
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"invalid command range for {primary}: {low},{high}")
        pairs.append((low, high))
    return OfficialCommandRanges(tuple(x[0] for x in pairs), tuple(x[1] for x in pairs), str(Path(config_path).resolve()))


def _clip(value: Any, low: Any, high: Any) -> Any:
    if _is_torch(value):
        return torch.maximum(torch.minimum(value, torch.as_tensor(high, dtype=value.dtype, device=value.device)), torch.as_tensor(low, dtype=value.dtype, device=value.device))
    return np.clip(np.asarray(value, dtype=np.float32), np.asarray(low), np.asarray(high)).astype(np.float32, copy=False)


class DirectPhysicalCommandAdapter:
    """The only V5 high-level action transform.

    First three raw channels are clipped to ranges read from the official G1
    config.  Upper channels are interpreted directly in radians and only the
    resulting reference is clipped by supplied robot joint limits.  There is
    no tanh, scale, rate/slew limiter, or residual box.
    """

    def __init__(self, ranges: OfficialCommandRanges):
        self.ranges = ranges

    @classmethod
    def from_config(cls, config_path: str | Path) -> "DirectPhysicalCommandAdapter":
        return cls(parse_official_command_ranges(config_path))

    def adapt(
        self,
        raw_action: Any,
        old_upper_reference: Any,
        *,
        joint_lower: Any | None = None,
        joint_upper: Any | None = None,
    ) -> dict[str, Any]:
        _shape_last(raw_action, HIGH_LEVEL_ACTION_DIM, "raw_policy_action")
        _shape_last(old_upper_reference, UPPER_DIM, "old_upper_reference")
        if _is_torch(raw_action):
            low = torch.as_tensor(self.ranges.minimum, dtype=raw_action.dtype, device=raw_action.device)
            high = torch.as_tensor(self.ranges.maximum, dtype=raw_action.dtype, device=raw_action.device)
        else:
            low, high = np.asarray(self.ranges.minimum, np.float32), np.asarray(self.ranges.maximum, np.float32)
        command_raw = raw_action[..., :3]
        command = _clip(command_raw, low, high)
        delta_raw = raw_action[..., 3:]
        qref_raw = old_upper_reference + delta_raw
        qref = qref_raw
        if joint_lower is not None or joint_upper is not None:
            if joint_lower is None or joint_upper is None:
                raise ValueError("joint_lower and joint_upper must be supplied together")
            _shape_last(joint_lower, UPPER_DIM, "joint_lower")
            _shape_last(joint_upper, UPPER_DIM, "joint_upper")
            qref = _clip(qref_raw, joint_lower, joint_upper)
        physical = _cat([command, qref - old_upper_reference])
        command_clipped = np.any(np.asarray(command_raw) != np.asarray(command), axis=-1) if not _is_torch(raw_action) else torch.any(command_raw != command, dim=-1)
        qref_clipped = np.any(np.asarray(qref_raw) != np.asarray(qref), axis=-1) if not _is_torch(raw_action) else torch.any(qref_raw != qref, dim=-1)
        if _is_torch(raw_action):
            clip_fraction = (command_clipped.float() + qref_clipped.float()) / 2.0
        else:
            clip_fraction = (command_clipped.astype(np.float32) + qref_clipped.astype(np.float32)) / 2.0
        return {
            "raw_policy_action": raw_action,
            "physical_falcon_command": command,
            "raw_upper_delta": delta_raw,
            "final_q_ref_upper": qref,
            "physical_high_level_action": physical,
            "command_clipped": command_clipped,
            "q_ref_clipped": qref_clipped,
            "clip_fraction": clip_fraction,
            "walking_flag": WALKING_FLAG,
            "root_height_m": ROOT_HEIGHT_M,
            "waist_command": WAIST_COMMAND,
            "legacy_custom_tanh_scale_slew": False,
            "official_high_level_action_scaling": "UNRESOLVED",
        }

    def identity_test(self, old_upper_reference: Any, joint_index: int = 0, delta: float = 0.05) -> bool:
        if getattr(old_upper_reference, "shape", None) != (UPPER_DIM,):
            raise ValueError("identity test expects one 14-D reference")
        raw = np.zeros(HIGH_LEVEL_ACTION_DIM, dtype=np.float32)
        raw[3 + int(joint_index)] = float(delta)
        out = self.adapt(raw, old_upper_reference)
        return bool(np.isclose(out["final_q_ref_upper"][joint_index] - old_upper_reference[joint_index], delta, atol=1e-7))


def direct_physical_command_adapter(
    raw_action: Any, old_upper_reference: Any, command_ranges: OfficialCommandRanges,
    *, joint_lower: Any | None = None, joint_upper: Any | None = None,
) -> dict[str, Any]:
    """Functional convenience wrapper around :class:`DirectPhysicalCommandAdapter`."""
    return DirectPhysicalCommandAdapter(command_ranges).adapt(
        raw_action, old_upper_reference, joint_lower=joint_lower, joint_upper=joint_upper
    )


# ---------------------------------------------------------------------------
# Canonical VOFA reward
# ---------------------------------------------------------------------------
def _norm(x: Any) -> Any:
    if _is_torch(x):
        return torch.linalg.vector_norm(x, dim=-1)
    return np.linalg.norm(np.asarray(x), axis=-1)


def _exp(x: Any) -> Any:
    return torch.exp(x) if _is_torch(x) else np.exp(x)


def _square(x: Any) -> Any:
    return x.square() if _is_torch(x) else np.square(x)


def _sum(x: Any, dim: int = -1) -> Any:
    return x.sum(dim=dim) if _is_torch(x) else np.sum(x, axis=dim)


def _zeros_like(x: Any) -> Any:
    return torch.zeros_like(x) if _is_torch(x) else np.zeros_like(x, dtype=np.float32)


def canonical_reward_terms(
    *,
    ee_object_positions: Any | None = None,
    ee_object_distances: Any | None = None,
    object_goal_vector: Any,
    robot_object_vector: Any,
    lower_command: Any,
    previous_lower_command: Any,
    upper_delta: Any,
    previous_upper_delta: Any,
    object_tilt: Any,
    penalty_coef: float = PENALTY_COEF,
) -> dict[str, Any]:
    """Return raw/weighted canonical terms and total reward.

    ``ee_object_positions`` is expected to end in ``(..., 2, 3)``.  For
    convenience callers may provide the two distances directly.  Alignment
    is VOFA's exponential angular alignment: angle between robot→object and
    object→goal vectors with sigma=.25.  All auxiliary penalties are reported
    both before and after the framework-derived coefficient.
    """
    if ee_object_distances is None:
        if ee_object_positions is None:
            raise ValueError("provide ee_object_positions or ee_object_distances")
        distances = _norm(ee_object_positions)
    else:
        distances = ee_object_distances
    _shape_last(distances, 2, "ee_object_distances")
    reach_each = _exp(-_square(distances) / (2.0 ** 2))
    denom = reach_each[..., 0] + reach_each[..., 1]
    if _is_torch(reach_each):
        reach = 2.0 * reach_each[..., 0] * reach_each[..., 1] / denom.clamp_min(1e-8)
    else:
        reach = 2.0 * reach_each[..., 0] * reach_each[..., 1] / np.maximum(denom, 1e-8)

    goal_dist = _norm(object_goal_vector)
    push = _exp(-_square(goal_dist) / (10.0 ** 2))
    robot_norm = _norm(robot_object_vector)
    goal_norm = _norm(object_goal_vector)
    if _is_torch(robot_object_vector):
        cosine = _sum(robot_object_vector * object_goal_vector) / (robot_norm * goal_norm).clamp_min(1e-8)
        cosine = cosine.clamp(-1.0, 1.0)
        angle = torch.acos(cosine)
    else:
        cosine = np.sum(np.asarray(robot_object_vector) * np.asarray(object_goal_vector), axis=-1) / np.maximum(robot_norm * goal_norm, 1e-8)
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    alignment = _exp(-_square(angle) / (0.25 ** 2))

    lower_delta = lower_command - previous_lower_command
    upper_delta_change = upper_delta - previous_upper_delta
    rate_raw = 2.0 * _sum(_square(lower_delta)) + 0.5 * _sum(_square(upper_delta_change))
    tilt_raw = _sum(_square(object_tilt))
    upper_raw = _sum(_square(upper_delta))
    coef = float(penalty_coef)
    terms = {
        "reach_each_raw": reach_each,
        "reach_raw": reach,
        "reach_weighted": 1.25 * reach,
        "push_raw": push,
        "push_weighted": 2.5 * push,
        "alignment_angle_rad": angle,
        "alignment_raw": alignment,
        "alignment_weighted": 2.0 * alignment,
        "command_smoothness_raw": rate_raw,
        "command_smoothness_penalty": -coef * rate_raw,
        "object_balance_raw": tilt_raw,
        "object_balance_penalty": -0.5 * coef * tilt_raw,
        "upper_action_raw": upper_raw,
        "upper_action_penalty": -0.5 * coef * upper_raw,
        "penalty_coef": coef,
    }
    terms["total"] = (terms["reach_weighted"] + terms["push_weighted"] + terms["alignment_weighted"] + terms["command_smoothness_penalty"] + terms["object_balance_penalty"] + terms["upper_action_penalty"])
    return terms


# Compatibility spelling used by some scripts.
vofa_v5_reward_terms = canonical_reward_terms


# ---------------------------------------------------------------------------
# Fresh teacher networks/config (no checkpoint loading)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V5PPOConfig:
    actor_lr: float = 2.0e-5
    critic_lr: float = 2.0e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    entropy_coef: float = 0.0
    initial_logstd: float = -2.9
    horizon: int = 32
    mini_epochs: int = 10
    mini_batches: int = 4
    clip_param: float = 0.2

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


if nn is not None:
    class VofaG1TeacherActor(nn.Module):
        def __init__(self, obs_dim: int = ACTOR_DIM, action_dim: int = HIGH_LEVEL_ACTION_DIM):
            super().__init__()
            if obs_dim != ACTOR_DIM or action_dim != HIGH_LEVEL_ACTION_DIM:
                raise ValueError("V5 actor dimensions are frozen at 71 -> 17")
            self.network = nn.Sequential(nn.Linear(71, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 17))
            self.log_std = nn.Parameter(torch.full((17,), -2.9))

        def forward(self, observation):
            if observation.shape[-1] != ACTOR_DIM:
                raise ValueError(f"actor expects {ACTOR_DIM}D")
            return self.network(observation)

        def distribution(self, observation):
            mean = self(observation)
            return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


    class VofaG1TeacherCritic(nn.Module):
        def __init__(self, obs_dim: int = CRITIC_DIM):
            super().__init__()
            if obs_dim != CRITIC_DIM:
                raise ValueError("V5 critic dimensions are frozen at 85")
            self.network = nn.Sequential(nn.Linear(85, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))

        def forward(self, observation):
            if observation.shape[-1] != CRITIC_DIM:
                raise ValueError(f"critic expects {CRITIC_DIM}D")
            return self.network(observation).squeeze(-1)
else:  # pragma: no cover
    VofaG1TeacherActor = None  # type: ignore[misc,assignment]
    VofaG1TeacherCritic = None  # type: ignore[misc,assignment]


V5Actor = VofaG1TeacherActor
V5Critic = VofaG1TeacherCritic
PPOConfig = V5PPOConfig
CleanTeacherActor = VofaG1TeacherActor
CleanTeacherCritic = VofaG1TeacherCritic


def v5_contract_snapshot() -> dict[str, Any]:
    return {
        "schema": "S2X_VOFA_G1_CLEAN_TEACHER_V5",
        "actor": {"dimension": ACTOR_DIM, "mlp": [71, 256, 128, 128, 17]},
        "critic": {"dimension": CRITIC_DIM, "mlp": [85, 256, 256, 128, 1], "privileged_extra": CRITIC_PRIVILEGED_DIM},
        "action": {"dimension": HIGH_LEVEL_ACTION_DIM, "fields": ["vx", "vy", "wz", "delta_q_upper14"], "adapter": "DIRECT_PHYSICAL_COMMAND_ADAPTER", "legacy_custom_tanh_scale_slew": "REMOVED", "official_scaling": "UNRESOLVED"},
        "low_level": {"falcon_hz": FALCON_HZ, "physics_hz": PHYSICS_HZ, "history_length": FALCON_HISTORY_LENGTH, "walking_flag": WALKING_FLAG, "root_height_m": ROOT_HEIGHT_M, "waist": list(WAIST_COMMAND)},
        "task": {"box_mass_kg": BOX_MASS_KG, "box_friction": BOX_FRICTION, "box_dimensions_m": list(BOX_DIMS_M), "reset_base_to_box_center_m": RESET_BASE_TO_BOX_CENTER_M, "sphere_radius_m": SPHERE_RADIUS_M, "randomization": "INTENTIONAL_FIXED_TASK_SIMPLIFICATION"},
        "ppo": V5PPOConfig().as_dict(),
        "reward": {"reach_sigma_m": 2.0, "reach_weight": 1.25, "push_sigma_m": 10.0, "push_weight": 2.5, "alignment_sigma_rad": .25, "alignment_weight": 2.0, "head": "REMOVED_AS_VISION_COUPLED_TERM", "penalty_schedule": list(PENALTY_SCHEDULE), "penalty_coef": PENALTY_COEF, "penalty_schedule_source": "FRAMEWORK_DERIVED_NOT_VOFA_EXACT"},
        "observation": observation_schema(),
    }


__all__ = [
    "ACTOR_DIM", "CRITIC_DIM", "HIGH_LEVEL_ACTION_DIM", "UPPER_DIM", "LOWER_COMMAND_DIM", "ACTOR_FIELD_SCHEMA", "PRIVILEGED_FIELD_SCHEMA",
    "build_actor_observation", "build_privileged_critic_observation", "build_v5_actor_observation", "build_v5_critic_observation", "observation_schema",
    "OfficialCommandRanges", "parse_official_command_ranges", "DirectPhysicalCommandAdapter", "direct_physical_command_adapter",
    "canonical_reward_terms", "vofa_v5_reward_terms", "V5PPOConfig", "PPOConfig", "VofaG1TeacherActor", "VofaG1TeacherCritic", "CleanTeacherActor", "CleanTeacherCritic", "V5Actor", "V5Critic", "v5_contract_snapshot",
]
