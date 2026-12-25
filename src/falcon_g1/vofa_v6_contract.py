"""S2X V6 VOFA-G1 high-level interface contract.

V6 intentionally narrows the high-level action to the channels that have a
direct analogue in the VOFA T1 teacher: three locomotion commands and the
eight proximal arm joints.  The six G1 wrist joints are *not* high-level
channels.  They remain at the approved OLD sphere-reference values and are
left to the frozen native FALCON controller.

This module is simulator independent.  It is the single place where V6
observation/action dimensions and the physical command mapping are defined;
the Isaac runner should consume these helpers rather than duplicating index
or frame assumptions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

try:  # The contract is also useful in lightweight audit environments.
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Frozen V6 dimensions and field order
# ---------------------------------------------------------------------------
ACTOR_DIM = 53
CRITIC_PRIVILEGED_DIM = 14
CRITIC_DIM = ACTOR_DIM + CRITIC_PRIVILEGED_DIM
HIGH_LEVEL_ACTION_DIM = 11
LOCOMOTION_COMMAND_DIM = 3
PROXIMAL_ARM_DIM = 8
UPPER_DIM = 14
WRIST_DIM = 6

# Upper14 is the official G1 FALCON order:
# L shoulder (pitch, roll, yaw), L elbow, L wrist (roll, pitch, yaw), then R.
PROXIMAL_ARM_UPPER_INDICES: tuple[int, ...] = (0, 1, 2, 3, 7, 8, 9, 10)
WRIST_UPPER_INDICES: tuple[int, ...] = (4, 5, 6, 11, 12, 13)
PROXIMAL_ARM_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)
WRIST_JOINT_NAMES: tuple[str, ...] = (
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

PHYSICS_HZ = 200
FALCON_HZ = 50
HIGH_LEVEL_HZ = 50
FALCON_HISTORY_LENGTH = 5
ROOT_HEIGHT_M = 0.75
WALKING_FLAG = 1.0
WAIST_COMMAND = (0.0, 0.0, 0.0)
PENALTY_COEF = 0.2
PENALTY_SCHEDULE = (0.2, 1.0, 1000, 10000)


ACTOR_FIELD_SCHEMA: tuple[tuple[str, int], ...] = (
    # All six EE coordinates and the object rotation are expressed in the
    # robot-base frame.  Joint/velocity fields retain native joint units.
    ("left_right_ee_object_relative_position_b", 6),
    ("object_rotation_matrix_b", 9),
    ("controlled_proximal_arm_q", PROXIMAL_ARM_DIM),
    ("controlled_proximal_arm_dq", PROXIMAL_ARM_DIM),
    ("base_linear_velocity_b", 3),
    ("base_angular_velocity_b", 3),
    ("projected_gravity_b", 3),
    ("relative_goal_xy_b", 2),
    ("previous_physical_high_level_action", HIGH_LEVEL_ACTION_DIM),
)

PRIVILEGED_FIELD_SCHEMA: tuple[tuple[str, int], ...] = (
    ("object_contact_flag", 1),
    ("object_com_b", 3),
    ("object_mass_kg", 1),
    ("object_dimensions_m", 3),
    ("object_linear_velocity_b", 3),
    ("object_angular_velocity_b", 3),
)


_ALIASES: dict[str, str] = {
    "ee_object_relative_position_b": "left_right_ee_object_relative_position_b",
    "ee_object_relative_positions_b": "left_right_ee_object_relative_position_b",
    "object_rotation_b": "object_rotation_matrix_b",
    "object_rot_b": "object_rotation_matrix_b",
    "proximal_arm_q": "controlled_proximal_arm_q",
    "proximal_q": "controlled_proximal_arm_q",
    "proximal_arm_dq": "controlled_proximal_arm_dq",
    "proximal_dq": "controlled_proximal_arm_dq",
    "previous_action": "previous_physical_high_level_action",
    "base_lin_vel": "base_linear_velocity_b",
    "base_ang_vel": "base_angular_velocity_b",
    "gravity_b": "projected_gravity_b",
    "goal_xy_b": "relative_goal_xy_b",
}


def _is_torch(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _shape_last(value: Any, dim: int, name: str) -> None:
    shape = tuple(value.shape) if hasattr(value, "shape") else tuple(np.asarray(value).shape)
    if not shape or shape[-1] != dim:
        raise ValueError(f"{name}: expected last dimension {dim}, got {shape}")
    if _is_torch(value):
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains non-finite values")
    elif not np.isfinite(np.asarray(value)).all():
        raise ValueError(f"{name} contains non-finite values")


def _canonical_fields(fields: Mapping[str, Any], schema: Sequence[tuple[str, int]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in fields.items():
        canonical = _ALIASES.get(key, key)
        if canonical in out:
            raise ValueError(f"duplicate field after aliasing: {canonical}")
        out[canonical] = value
    expected = {name for name, _ in schema}
    missing, extra = expected - set(out), set(out) - expected
    if missing or extra:
        raise ValueError(f"field schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    return out


def _cat(values: Sequence[Any]) -> Any:
    if values and _is_torch(values[0]):
        return torch.cat(list(values), dim=-1)
    return np.concatenate([np.asarray(v, dtype=np.float32) for v in values], axis=-1).astype(np.float32, copy=False)


def build_actor_observation(fields: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
    """Build the exact 53-D V6 actor observation.

    Geometry values must already be in the robot-base frame.  No implicit
    world/body transform is performed here, which makes frame mistakes fail
    at the runner boundary rather than silently changing the teacher task.
    """
    if fields is None:
        fields = kwargs
    elif kwargs:
        raise ValueError("pass either a field mapping or keyword fields, not both")
    canonical = _canonical_fields(fields, ACTOR_FIELD_SCHEMA)
    pieces = []
    for name, dim in ACTOR_FIELD_SCHEMA:
        value = canonical[name]
        _shape_last(value, dim, name)
        pieces.append(value)
    result = _cat(pieces)
    if result.shape[-1] != ACTOR_DIM:
        raise AssertionError(f"ACTOR_DIM drift: {result.shape}")
    return result


def build_privileged_critic_observation(actor_observation: Any,
                                        fields: Mapping[str, Any] | None = None,
                                        **kwargs: Any) -> Any:
    """Append the existing 14-D privileged object state to a 53-D actor obs."""
    if getattr(actor_observation, "shape", None) is None or actor_observation.shape[-1] != ACTOR_DIM:
        raise ValueError(f"actor observation must end in {ACTOR_DIM}")
    if fields is None:
        fields = kwargs
    elif kwargs:
        raise ValueError("pass either a field mapping or keyword fields, not both")
    canonical = _canonical_fields(fields, PRIVILEGED_FIELD_SCHEMA)
    pieces = [actor_observation]
    for name, dim in PRIVILEGED_FIELD_SCHEMA:
        value = canonical[name]
        _shape_last(value, dim, name)
        pieces.append(value)
    result = _cat(pieces)
    if result.shape[-1] != CRITIC_DIM:
        raise AssertionError(f"CRITIC_DIM drift: {result.shape}")
    return result


# ---------------------------------------------------------------------------
# V6 action adapter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OfficialCommandRanges:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    source: str


def parse_official_command_ranges(config_path: str | Path) -> OfficialCommandRanges:
    """Parse command limits; no local/default scaling is introduced."""
    text = Path(config_path).read_text()
    pairs: list[tuple[float, float]] = []
    for primary, alias in (("lin_vel_x", "vx"), ("lin_vel_y", "vy"), ("ang_vel_yaw", "wz")):
        match = None
        for name in (primary, alias):
            match = re.search(rf"(?m)^\s*{re.escape(name)}\s*:\s*\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]", text)
            if match:
                break
        if match is None:
            raise ValueError(f"official command range missing: {primary}")
        low, high = float(match.group(1)), float(match.group(2))
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"invalid command range {primary}: {low},{high}")
        pairs.append((low, high))
    return OfficialCommandRanges(tuple(p[0] for p in pairs), tuple(p[1] for p in pairs), str(Path(config_path).resolve()))


def _clip(value: Any, low: Any, high: Any) -> Any:
    if _is_torch(value):
        lo = torch.as_tensor(low, dtype=value.dtype, device=value.device)
        hi = torch.as_tensor(high, dtype=value.dtype, device=value.device)
        return torch.maximum(torch.minimum(value, hi), lo)
    return np.clip(np.asarray(value, dtype=np.float32), np.asarray(low), np.asarray(high)).astype(np.float32, copy=False)


class V6PhysicalCommandAdapter:
    """Map raw 11-D teacher action to official FALCON command/reference.

    ``raw_action[:3]`` is the locomotion command, clipped only to the ranges
    read from the trusted G1 config.  ``raw_action[3:]`` is an 8-D proximal
    joint offset in radians.  Wrist offsets are always exactly zero; the
    supplied OLD upper reference supplies their values.  There is no tanh,
    custom scale, slew limiter, or hidden wrist replacement.
    """

    def __init__(self, ranges: OfficialCommandRanges):
        self.ranges = ranges

    @classmethod
    def from_config(cls, config_path: str | Path) -> "V6PhysicalCommandAdapter":
        return cls(parse_official_command_ranges(config_path))

    def adapt(self, raw_action: Any, old_upper_reference: Any,
              *, joint_lower: Any | None = None,
              joint_upper: Any | None = None) -> dict[str, Any]:
        _shape_last(raw_action, HIGH_LEVEL_ACTION_DIM, "raw_policy_action")
        _shape_last(old_upper_reference, UPPER_DIM, "old_upper_reference")
        if _is_torch(raw_action):
            low = torch.as_tensor(self.ranges.minimum, dtype=raw_action.dtype, device=raw_action.device)
            high = torch.as_tensor(self.ranges.maximum, dtype=raw_action.dtype, device=raw_action.device)
        else:
            low, high = np.asarray(self.ranges.minimum, np.float32), np.asarray(self.ranges.maximum, np.float32)
        command_raw = raw_action[..., :LOCOMOTION_COMMAND_DIM]
        command = _clip(command_raw, low, high)
        proximal_delta = raw_action[..., LOCOMOTION_COMMAND_DIM:]
        # Build a broadcastable zero template while preserving torch/numpy type.
        if _is_torch(old_upper_reference):
            qref_raw = old_upper_reference.clone()
            indices = torch.as_tensor(PROXIMAL_ARM_UPPER_INDICES, dtype=torch.long, device=old_upper_reference.device)
            qref_raw[..., indices] = qref_raw[..., indices] + proximal_delta
            wrist_delta = torch.zeros_like(qref_raw)
        else:
            qref_raw = np.array(old_upper_reference, dtype=np.float32, copy=True)
            qref_raw[..., list(PROXIMAL_ARM_UPPER_INDICES)] += np.asarray(proximal_delta, dtype=np.float32)
            wrist_delta = np.zeros_like(qref_raw, dtype=np.float32)
        qref = qref_raw
        if joint_lower is not None or joint_upper is not None:
            if joint_lower is None or joint_upper is None:
                raise ValueError("joint_lower and joint_upper must be supplied together")
            _shape_last(joint_lower, UPPER_DIM, "joint_lower")
            _shape_last(joint_upper, UPPER_DIM, "joint_upper")
            qref = _clip(qref_raw, joint_lower, joint_upper)
        if _is_torch(raw_action):
            cmd_clipped = torch.any(command_raw != command, dim=-1)
            qref_clipped = torch.any(qref_raw != qref, dim=-1)
            clip_fraction = (cmd_clipped.float() + qref_clipped.float()) / 2.0
            physical = torch.cat((command, proximal_delta), dim=-1)
        else:
            cmd_clipped = np.any(command_raw != command, axis=-1)
            qref_clipped = np.any(qref_raw != qref, axis=-1)
            clip_fraction = (cmd_clipped.astype(np.float32) + qref_clipped.astype(np.float32)) / 2.0
            physical = np.concatenate((command, np.asarray(proximal_delta, dtype=np.float32)), axis=-1)
        # Verify the wrist channels are truly immutable, including after qref
        # clipping.  This catches accidental whole-upper replacement in a
        # runner integration.
        if _is_torch(old_upper_reference):
            wrist_idx = torch.as_tensor(WRIST_UPPER_INDICES, dtype=torch.long, device=old_upper_reference.device)
            if not bool(torch.allclose(qref[..., wrist_idx], old_upper_reference[..., wrist_idx])):
                raise ValueError("V6_WRIST_REFERENCE_MUTATED")
        else:
            if not np.allclose(qref[..., list(WRIST_UPPER_INDICES)], np.asarray(old_upper_reference)[..., list(WRIST_UPPER_INDICES)]):
                raise ValueError("V6_WRIST_REFERENCE_MUTATED")
        return {
            "raw_policy_action": raw_action,
            "physical_falcon_command": command,
            "raw_proximal_arm_delta": proximal_delta,
            "final_q_ref_upper": qref,
            "physical_high_level_action": physical,
            "wrist_delta": wrist_delta[..., list(WRIST_UPPER_INDICES)] if not _is_torch(wrist_delta) else wrist_delta[..., torch.as_tensor(WRIST_UPPER_INDICES, dtype=torch.long, device=wrist_delta.device)],
            "command_clipped": cmd_clipped,
            "q_ref_clipped": qref_clipped,
            "clip_fraction": clip_fraction,
            "walking_flag": WALKING_FLAG,
            "root_height_m": ROOT_HEIGHT_M,
            "waist_command": WAIST_COMMAND,
            "official_high_level_action_scaling": "UNRESOLVED",
            "custom_tanh_scale_slew": False,
        }

    def identity_test(self, old_upper_reference: Any, joint_index: int = 0, delta: float = 0.05) -> bool:
        if getattr(old_upper_reference, "shape", None) is None or old_upper_reference.shape[-1] != UPPER_DIM:
            raise ValueError("identity test expects a 14-D upper reference")
        if joint_index not in PROXIMAL_ARM_UPPER_INDICES:
            raise ValueError("identity test joint must be a proximal-arm index")
        raw = np.zeros(HIGH_LEVEL_ACTION_DIM, dtype=np.float32)
        raw[LOCOMOTION_COMMAND_DIM + PROXIMAL_ARM_UPPER_INDICES.index(joint_index)] = float(delta)
        out = self.adapt(raw, old_upper_reference)
        return bool(np.isclose(out["final_q_ref_upper"][joint_index] - old_upper_reference[joint_index], delta, atol=1e-7))


# ---------------------------------------------------------------------------
# Fresh V6 teacher networks and immutable PPO metadata
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V6PPOConfig:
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
    class V6TeacherActor(nn.Module):
        def __init__(self, obs_dim: int = ACTOR_DIM, action_dim: int = HIGH_LEVEL_ACTION_DIM):
            super().__init__()
            if (obs_dim, action_dim) != (ACTOR_DIM, HIGH_LEVEL_ACTION_DIM):
                raise ValueError("V6 actor dimensions are frozen at 53 -> 11")
            self.network = nn.Sequential(
                nn.Linear(53, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, 128), nn.ELU(),
                nn.Linear(128, 11),
            )
            self.log_std = nn.Parameter(torch.full((11,), -2.9))

        def forward(self, observation):
            if observation.shape[-1] != ACTOR_DIM:
                raise ValueError(f"V6 actor expects {ACTOR_DIM}D")
            return self.network(observation)

        def distribution(self, observation):
            mean = self(observation)
            return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

        def deterministic(self, observation):
            """Evaluation action; deliberately never samples log_std."""
            return self(observation)


    class V6TeacherCritic(nn.Module):
        def __init__(self, obs_dim: int = CRITIC_DIM):
            super().__init__()
            if obs_dim != CRITIC_DIM:
                raise ValueError("V6 critic dimensions are frozen at 67")
            self.network = nn.Sequential(
                nn.Linear(67, 256), nn.ELU(),
                nn.Linear(256, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, 1),
            )

        def forward(self, observation):
            if observation.shape[-1] != CRITIC_DIM:
                raise ValueError(f"V6 critic expects {CRITIC_DIM}D")
            return self.network(observation).squeeze(-1)
else:  # pragma: no cover
    V6TeacherActor = None  # type: ignore[misc,assignment]
    V6TeacherCritic = None  # type: ignore[misc,assignment]


def v6_contract_snapshot() -> dict[str, Any]:
    return {
        "schema": "S2X_VOFA_G1_V6_EE_AND_UPPER_SEMANTICS_LOCK",
        "actor": {"dimension": ACTOR_DIM, "mlp": [53, 256, 128, 128, 11]},
        "critic": {"dimension": CRITIC_DIM, "mlp": [67, 256, 256, 128, 1], "privileged_extra": CRITIC_PRIVILEGED_DIM},
        "action": {
            "dimension": HIGH_LEVEL_ACTION_DIM,
            "fields": ["vx", "vy", "wz", "delta_proximal_arm8"],
            "proximal_arm_joint_names": list(PROXIMAL_ARM_JOINT_NAMES),
            "proximal_arm_upper_indices": list(PROXIMAL_ARM_UPPER_INDICES),
            "wrist_joint_names": list(WRIST_JOINT_NAMES),
            "wrist_upper_indices": list(WRIST_UPPER_INDICES),
            "wrist_channels": "REMOVED_FROM_HIGH_LEVEL_ACTION",
            "wrist_reference": "APPROVED_OLD_SPHERE_REFERENCE_IMMUTABLE",
            "adapter": "DIRECT_COMMAND_CLIP_PLUS_PROXIMAL_RADIAN_OFFSET",
            "custom_tanh_scale_slew": False,
            "official_high_level_action_scaling": "UNRESOLVED",
        },
        "low_level": {
            "falcon_hz": FALCON_HZ, "physics_hz": PHYSICS_HZ,
            "history_length": FALCON_HISTORY_LENGTH, "walking_flag": WALKING_FLAG,
            "root_height_m": ROOT_HEIGHT_M, "waist": list(WAIST_COMMAND),
        },
        "observation": {
            "actor_dim": ACTOR_DIM, "critic_dim": CRITIC_DIM,
            "geometry_frame": "robot_base",
            "actor_fields": [{"name": n, "dim": d} for n, d in ACTOR_FIELD_SCHEMA],
            "privileged_fields": [{"name": n, "dim": d} for n, d in PRIVILEGED_FIELD_SCHEMA],
            "wrist_state_in_high_level_obs": False,
            "wrist_state_for_frozen_falcon_only": True,
        },
        "reward": {
            "reach_sigma_m": 2.0, "reach_weight": 1.25,
            "push_sigma_m": 10.0, "push_weight": 2.5,
            "alignment_sigma_rad": 0.25, "alignment_weight": 2.0,
            "head": "REMOVED_AS_VISION_COUPLED_TERM",
            "penalty_coefficient": PENALTY_COEF,
            "penalty_schedule": list(PENALTY_SCHEDULE),
        },
        "ppo": V6PPOConfig().as_dict(),
        "evaluation": {"action_mode": "MEAN", "training_rollout_action_mode": "STOCHASTIC_NORMAL"},
    }


# Friendly aliases for runner migration and static audits.
V6Actor = V6TeacherActor
V6Critic = V6TeacherCritic
build_v6_actor_observation = build_actor_observation
build_v6_critic_observation = build_privileged_critic_observation


__all__ = [
    "ACTOR_DIM", "CRITIC_DIM", "HIGH_LEVEL_ACTION_DIM", "LOCOMOTION_COMMAND_DIM",
    "PROXIMAL_ARM_DIM", "UPPER_DIM", "WRIST_DIM", "PROXIMAL_ARM_UPPER_INDICES",
    "WRIST_UPPER_INDICES", "PROXIMAL_ARM_JOINT_NAMES", "WRIST_JOINT_NAMES",
    "ACTOR_FIELD_SCHEMA", "PRIVILEGED_FIELD_SCHEMA", "build_actor_observation",
    "build_privileged_critic_observation", "build_v6_actor_observation",
    "build_v6_critic_observation", "OfficialCommandRanges",
    "parse_official_command_ranges", "V6PhysicalCommandAdapter", "V6PPOConfig",
    "V6TeacherActor", "V6TeacherCritic", "V6Actor", "V6Critic", "v6_contract_snapshot",
]
