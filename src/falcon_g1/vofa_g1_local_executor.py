"""Auditable VOFA-style local-push interface for the frozen G1 FALCON ONNX.

This module deliberately contains no PPO implementation.  It defines the
planner-conditioned privileged teacher boundary that a later training stage
can use without changing the deployed FALCON 575 -> 29 contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from .cp1_policy import (
    ACTION_SCALE,
    DEFAULT_JOINT_POS,
    OBSERVATION_DIMS,
    ObservationHistory,
    build_frame,
)


TEMPLATE_REAR_BIMANUAL: Final[str] = "REAR_BIMANUAL"
HIGH_ACTION_DIM: Final[int] = 17
UPPER_ACTION_DIM: Final[int] = 14
FALCON_ACTION_DIM: Final[int] = 29
FALCON_LOWER_ACTION_DIM: Final[int] = 15

# The original VOFA paper's Booster T1 teacher actor is 56-D.  These fields
# are the explicit G1 adaptation, not a claim that the upstream public code
# uses this exact schema.
TEACHER_ACTOR_FIELDS: Final[tuple[tuple[str, int], ...]] = (
    ("base_linear_velocity_b", 3),
    ("base_angular_velocity_b", 3),
    ("projected_gravity_b", 3),
    ("upper_q_official", 14),
    ("upper_qd_official", 14),
    ("previous_high_action", HIGH_ACTION_DIM),
    ("left_legal_hand_relative_box_b", 3),
    ("right_legal_hand_relative_box_b", 3),
    ("box_orientation_rpy_b", 3),
    ("local_goal_box", 3),
    ("template_id_one_hot", 1),
)

PRIVILEGED_CRITIC_EXTRA_FIELDS: Final[tuple[tuple[str, int], ...]] = (
    ("legal_hand_contact_flags", 2),
    ("box_position_b", 3),
    ("box_linear_velocity_b", 3),
    ("box_angular_velocity_b", 3),
    ("box_mass_kg", 1),
    ("box_dimensions_m", 3),
    ("legal_hand_contact_forces_b", 6),
    ("box_collision_flags", 3),
)

TEACHER_ACTOR_DIM: Final[int] = sum(dim for _, dim in TEACHER_ACTOR_FIELDS)
PRIVILEGED_CRITIC_DIM: Final[int] = TEACHER_ACTOR_DIM + sum(
    dim for _, dim in PRIVILEGED_CRITIC_EXTRA_FIELDS
)


@dataclass(frozen=True)
class HighActionBounds:
    """Project-local residual bounds, not new joint limits.

    The velocity residual keeps the benchmark centered on 0.3 m/s.  The
    upper residual is clipped before becoming a FALCON upper reference; the
    existing G1 joint limits still clip the final PD target independently.
    """

    delta_vx_mps: float = 0.05
    delta_vy_mps: float = 0.05
    delta_wz_rps: float = 0.15
    delta_upper_rad: float = 0.20


DEFAULT_HIGH_ACTION_BOUNDS: Final[HighActionBounds] = HighActionBounds()
NOMINAL_LOCOMOTION_COMMAND: Final[np.ndarray] = np.asarray((0.3, 0.0, 0.0), dtype=np.float32)
DEFAULT_ROOT_HEIGHT_M: Final[float] = 0.75
DEFAULT_WAIST_COMMAND: Final[np.ndarray] = np.zeros(3, dtype=np.float32)

# Confirmable VOFA terms and weights reported in the paper.  They are exposed
# here as an un-tuned interface for a later PPO stage, not used for V0 policy
# optimization.
VOFA_PAPER_REWARD_WEIGHTS: Final[dict[str, float]] = {
    "bilateral_reach_harmonic": 1.25,
    "object_goal_push": 2.50,
    "command_smoothness": -1.00,
    "object_balance": -0.50,
    "upper_action_penalty": -0.50,
}


def _as_vector(name: str, value: np.ndarray | Sequence[float], size: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _concat_fields(fields: Mapping[str, np.ndarray | Sequence[float]], schema: tuple[tuple[str, int], ...]) -> np.ndarray:
    expected = {name for name, _ in schema}
    missing = expected - set(fields)
    extra = set(fields) - expected
    if missing or extra:
        raise ValueError(f"schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    values = [_as_vector(name, fields[name], dim) for name, dim in schema]
    return np.concatenate(values).astype(np.float32, copy=False)


def build_teacher_actor_observation(fields: Mapping[str, np.ndarray | Sequence[float]]) -> np.ndarray:
    """Build the 67-D G1 privileged-teacher actor input."""

    result = _concat_fields(fields, TEACHER_ACTOR_FIELDS)
    if result.shape != (TEACHER_ACTOR_DIM,):
        raise AssertionError(result.shape)
    return result


def build_privileged_critic_observation(
    actor_fields: Mapping[str, np.ndarray | Sequence[float]],
    critic_extra_fields: Mapping[str, np.ndarray | Sequence[float]],
) -> np.ndarray:
    """Build the actor input plus the critic-only 24-D physical state."""

    actor = build_teacher_actor_observation(actor_fields)
    extra = _concat_fields(critic_extra_fields, PRIVILEGED_CRITIC_EXTRA_FIELDS)
    result = np.concatenate((actor, extra)).astype(np.float32, copy=False)
    if result.shape != (PRIVILEGED_CRITIC_DIM,):
        raise AssertionError(result.shape)
    return result


def rear_bimanual_template_one_hot(template_id: str) -> np.ndarray:
    """The first V1 interface intentionally exposes no autonomous side switch."""

    if template_id != TEMPLATE_REAR_BIMANUAL:
        raise ValueError(f"unsupported planner template: {template_id}")
    return np.ones(1, dtype=np.float32)


def adapt_high_action(
    high_action: np.ndarray | Sequence[float],
    nominal_upper_q: np.ndarray | Sequence[float],
    bounds: HighActionBounds = DEFAULT_HIGH_ACTION_BOUNDS,
) -> dict[str, np.ndarray | dict[str, float]]:
    """Map a 17-D local-policy action to frozen FALCON command/reference data.

    The high-level policy has no action channel for walking mode, root height,
    or waist command.  Those remain at the trusted FALCON defaults.
    """

    action = _as_vector("high_action", high_action, HIGH_ACTION_DIM)
    nominal_upper = _as_vector("nominal_upper_q", nominal_upper_q, UPPER_ACTION_DIM)
    command_delta = np.clip(
        action[:3],
        (-bounds.delta_vx_mps, -bounds.delta_vy_mps, -bounds.delta_wz_rps),
        (bounds.delta_vx_mps, bounds.delta_vy_mps, bounds.delta_wz_rps),
    ).astype(np.float32, copy=False)
    upper_delta = np.clip(action[3:], -bounds.delta_upper_rad, bounds.delta_upper_rad).astype(np.float32, copy=False)
    locomotion = NOMINAL_LOCOMOTION_COMMAND + command_delta
    result = {
        "locomotion_command_vx_vy_wz": locomotion,
        "upper_reference_q": nominal_upper + upper_delta,
        "walking_mode": np.asarray((1.0,), dtype=np.float32),
        "root_height_command_m": np.asarray((DEFAULT_ROOT_HEIGHT_M,), dtype=np.float32),
        "waist_command_rad": DEFAULT_WAIST_COMMAND.copy(),
        "applied_high_action": np.concatenate((command_delta, upper_delta)).astype(np.float32, copy=False),
        "residual_bounds": {
            "delta_vx_mps": bounds.delta_vx_mps,
            "delta_vy_mps": bounds.delta_vy_mps,
            "delta_wz_rps": bounds.delta_wz_rps,
            "delta_upper_rad": bounds.delta_upper_rad,
        },
    }
    if np.asarray(result["upper_reference_q"]).shape != (UPPER_ACTION_DIM,):
        raise AssertionError("upper reference shape")
    return result


def build_falcon_fields(
    *,
    q29_official: np.ndarray | Sequence[float],
    dq29_official: np.ndarray | Sequence[float],
    base_ang_vel_b: np.ndarray | Sequence[float],
    projected_gravity_b: np.ndarray | Sequence[float],
    previous_falcon_action: np.ndarray | Sequence[float],
    adapted_high_action: Mapping[str, np.ndarray | dict[str, float]],
) -> dict[str, np.ndarray]:
    """Build the exact named 115-D FALCON frame fields before history packing."""

    q29 = _as_vector("q29_official", q29_official, FALCON_ACTION_DIM)
    dq29 = _as_vector("dq29_official", dq29_official, FALCON_ACTION_DIM)
    locomotion = _as_vector(
        "locomotion_command_vx_vy_wz", adapted_high_action["locomotion_command_vx_vy_wz"], 3
    )
    upper_ref = _as_vector("upper_reference_q", adapted_high_action["upper_reference_q"], UPPER_ACTION_DIM)
    walking_mode = _as_vector("walking_mode", adapted_high_action["walking_mode"], 1)
    root_height = _as_vector("root_height_command_m", adapted_high_action["root_height_command_m"], 1)
    waist = _as_vector("waist_command_rad", adapted_high_action["waist_command_rad"], 3)
    fields = {
        "actions": _as_vector("previous_falcon_action", previous_falcon_action, FALCON_ACTION_DIM),
        "base_ang_vel": _as_vector("base_ang_vel_b", base_ang_vel_b, 3),
        "command_ang_vel": locomotion[2:3],
        "command_base_height": root_height,
        "command_lin_vel": locomotion[:2],
        "command_stand": walking_mode,
        "command_waist_dofs": waist,
        "dof_pos": q29 - DEFAULT_JOINT_POS,
        "dof_vel": dq29,
        "projected_gravity": _as_vector("projected_gravity_b", projected_gravity_b, 3),
        "ref_upper_dof_pos": upper_ref,
    }
    if set(fields) != set(OBSERVATION_DIMS):
        raise AssertionError("FALCON field names drifted")
    build_frame(fields)
    return fields


def compose_falcon_pd_target(
    falcon_action: np.ndarray | Sequence[float],
    upper_reference_q: np.ndarray | Sequence[float],
    joint_lower: np.ndarray | Sequence[float],
    joint_upper: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Apply the trusted FALCON residual semantics without modifying its ONNX."""

    action = _as_vector("falcon_action", falcon_action, FALCON_ACTION_DIM)
    reference = _as_vector("upper_reference_q", upper_reference_q, UPPER_ACTION_DIM)
    lower = _as_vector("joint_lower", joint_lower, FALCON_ACTION_DIM)
    upper = _as_vector("joint_upper", joint_upper, FALCON_ACTION_DIM)
    target = DEFAULT_JOINT_POS.astype(np.float32, copy=True) + ACTION_SCALE * action
    target[FALCON_LOWER_ACTION_DIM:] = reference + ACTION_SCALE * action[FALCON_LOWER_ACTION_DIM:]
    return np.clip(target, lower, upper).astype(np.float32, copy=False)


def build_falcon_history_frame(fields: Mapping[str, np.ndarray], history: ObservationHistory) -> np.ndarray:
    """Use the repository's exact 5 x 115 history semantics."""

    return history.push(build_frame(fields))


def vofa_reward_terms(
    *,
    hand_position_error_m: np.ndarray | Sequence[float],
    object_goal_error_m: np.ndarray | Sequence[float],
    high_action_delta: np.ndarray | Sequence[float],
    object_roll_pitch_rad: np.ndarray | Sequence[float],
    upper_action: np.ndarray | Sequence[float],
) -> dict[str, float]:
    """Un-tuned, inspectable reward interface matching the listed VOFA terms."""

    hand_error = _as_vector("hand_position_error_m", hand_position_error_m, 2)
    goal_error = np.asarray(object_goal_error_m, dtype=np.float32).reshape(-1)
    if goal_error.size not in (2, 3) or not np.isfinite(goal_error).all():
        raise ValueError("object_goal_error_m must be finite 2-D or 3-D")
    command_delta = _as_vector("high_action_delta", high_action_delta, HIGH_ACTION_DIM)
    roll_pitch = _as_vector("object_roll_pitch_rad", object_roll_pitch_rad, 2)
    upper = _as_vector("upper_action", upper_action, UPPER_ACTION_DIM)
    hand_score = np.exp(-np.square(hand_error) / (2.0 * 0.10 * 0.10))
    harmonic = float(2.0 * hand_score[0] * hand_score[1] / max(float(hand_score.sum()), 1.0e-8))
    terms = {
        "bilateral_reach_harmonic": harmonic,
        "object_goal_push": float(np.exp(-float(np.dot(goal_error, goal_error)) / 2.0)),
        "command_smoothness": -float(np.dot(command_delta, command_delta)),
        "object_balance": -float(np.dot(roll_pitch, roll_pitch)),
        "upper_action_penalty": -float(np.dot(upper, upper)),
    }
    terms["weighted_total"] = float(
        sum(VOFA_PAPER_REWARD_WEIGHTS[name] * value for name, value in terms.items() if name in VOFA_PAPER_REWARD_WEIGHTS)
    )
    return terms


def termination_flags(
    *,
    fallen: bool,
    illegal_nonhand_box_collision: bool,
    numerical_invalid: bool,
    timeout: bool,
) -> dict[str, bool]:
    """Keep collision ownership explicit for the future privileged teacher."""

    flags = {
        "fall": bool(fallen),
        "illegal_nonhand_box_collision": bool(illegal_nonhand_box_collision),
        "numerical_invalid": bool(numerical_invalid),
        "timeout": bool(timeout),
    }
    flags["terminated"] = any(flags[name] for name in ("fall", "illegal_nonhand_box_collision", "numerical_invalid"))
    flags["truncated"] = flags["timeout"] and not flags["terminated"]
    return flags


def interface_schema() -> dict[str, object]:
    """Serialize the stable public contract used by V0 artifacts and tests."""

    return {
        "planner_input": {
            "name": "g_local",
            "fields": ["dx_box", "dy_box", "d_yaw_box", "template_id"],
            "supported_template_ids": [TEMPLATE_REAR_BIMANUAL],
            "planner_owns_release_walk_reattach": True,
            "vofa_autonomous_box_side_switch": False,
        },
        "teacher_actor": {"fields": list(TEACHER_ACTOR_FIELDS), "dimension": TEACHER_ACTOR_DIM},
        "privileged_critic": {
            "actor_fields_reused": True,
            "extra_fields": list(PRIVILEGED_CRITIC_EXTRA_FIELDS),
            "dimension": PRIVILEGED_CRITIC_DIM,
        },
        "high_action": {
            "fields": ["delta_vx", "delta_vy", "delta_wz", "delta_q_upper[14]"],
            "dimension": HIGH_ACTION_DIM,
            "nominal_locomotion_vx_vy_wz": NOMINAL_LOCOMOTION_COMMAND.tolist(),
            "bounds": DEFAULT_HIGH_ACTION_BOUNDS.__dict__,
        },
        "frozen_falcon": {
            "observation_dimension": 575,
            "action_dimension": 29,
            "control_hz": 50,
            "physics_hz": 200,
            "upper_reference_field": "ref_upper_dof_pos",
            "walking_mode_root_height_waist": "trusted FALCON defaults retained",
            "official_action_scale": float(ACTION_SCALE),
        },
        "reset_contract": {
            "robot": "Free-base G1 reset from a planner-authorized, full-rubber-hand legal precontact state.",
            "box": "Real dynamic rigid 1.40 x 0.70 x 0.80 m box with collision enabled; no kinematic mode, attach, or ghost object.",
            "standoff": "feet-to-box standoff must remain at or above the frozen minimum before the push edge begins.",
            "contact": "No selected-central-patch first-contact requirement; only full rubber-hand collider links may establish legal box contact.",
            "approach": "Planner/navigation owns release-walk-reattach. This local executor begins only on an authorized push-edge reset.",
        },
        "telemetry": {
            "per_high_level_step": [
                "g_local_and_template_id",
                "raw_and_bounded_high_action",
                "frozen_falcon_575_observation_shape",
                "official_falcon_29_action",
                "official_order_pd_target",
                "box_pose_velocity_orientation",
                "left_right_legal_hand_relative_box_state",
                "left_right_legal_hand_contact_force_and_slip",
                "illegal_nonhand_box_collision_flags",
                "termination_flags",
            ],
            "contact_ownership": "Only left_rubber_hand and right_rubber_hand may contribute legal hand-contact telemetry.",
        },
        "vision_or_depth_student": False,
    }
