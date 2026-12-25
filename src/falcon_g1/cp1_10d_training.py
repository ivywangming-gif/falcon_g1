"""Pure reward and safety contracts for CP1.10D residual repair."""

from __future__ import annotations

from typing import Mapping

import torch

from .cp1_10_training import MOVEMENT_MODES


CONTROL_STEP_DT = 0.02
EPISODE_DURATION_S = 10.0
TRACKING_SIGMA_V = 0.10
TRACKING_SIGMA_W = 0.10
STAND_SIGMA_V = 0.10
STAND_SIGMA_W = 0.10
HEIGHT_TERMINATION_THRESHOLD = 0.55
LOW_HEIGHT_BARRIER_START = 0.701809823513031
LOW_HEIGHT_BARRIER_WEIGHT = 2.0
TERMINATION_WEIGHT = 922.0

REWARD_WEIGHTS = {
    "linear_velocity_tracking": 0.75,
    "yaw_rate_tracking": 0.75,
    "stand_linear_tracking": 0.75,
    "stand_yaw_tracking": 0.75,
    "stand_horizontal_speed_penalty": 1.0,
    "stand_yaw_rate_penalty": 1.0,
    "low_height_barrier": LOW_HEIGHT_BARRIER_WEIGHT,
    "upright": 0.50,
    "height": 0.25,
    "action_rate": 0.01,
    "feet_air_time": 0.02,
    "contact_foot_slip": 0.10,
    "support_alternation": 0.05,
    "symmetry": 0.05,
    "vertical_velocity": 0.10,
    "roll_pitch_rate": 0.05,
    "torque_ratio": 0.01,
    "joint_velocity": 1.0e-5,
    "joint_acceleration": 1.0e-8,
    "illegal_contact": 1.0,
    "upper_body_tracking": 0.2,
    "termination": TERMINATION_WEIGHT,
}


def bounded_tracking_kernel(error: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        raise ValueError("tracking sigma must be positive")
    return torch.exp(-torch.square(error / float(sigma)))


def velocity_tracking_components(
    command: torch.Tensor,
    body_velocity: torch.Tensor,
    sigma_v: float = TRACKING_SIGMA_V,
    sigma_w: float = TRACKING_SIGMA_W,
) -> tuple[torch.Tensor, torch.Tensor]:
    if command.shape != body_velocity.shape or command.shape[-1] != 3:
        raise ValueError("command and body_velocity must share shape ending in three")
    linear_error = torch.linalg.vector_norm(
        body_velocity[..., :2] - command[..., :2], dim=-1
    )
    yaw_error = torch.abs(body_velocity[..., 2] - command[..., 2])
    return (
        bounded_tracking_kernel(linear_error, sigma_v),
        bounded_tracking_kernel(yaw_error, sigma_w),
    )


def bounded_low_height_barrier(
    root_height: torch.Tensor,
    threshold: float = HEIGHT_TERMINATION_THRESHOLD,
    activation_height: float = LOW_HEIGHT_BARRIER_START,
) -> torch.Tensor:
    if activation_height <= threshold:
        raise ValueError("barrier activation must be above termination threshold")
    normalized_unclamped = (
        (float(activation_height) - root_height)
        / (float(activation_height) - float(threshold))
    )
    normalized = torch.where(
        root_height <= float(threshold),
        torch.ones_like(root_height),
        torch.clamp(normalized_unclamped, 0.0, 1.0),
    )
    return -torch.square(normalized)


def reward_d_terms(
    mode: torch.Tensor,
    command: torch.Tensor,
    body_velocity: torch.Tensor,
    root_height: torch.Tensor,
    projected_gravity_z: torch.Tensor,
    base_height_error: torch.Tensor,
    action_rate: torch.Tensor,
    valid_gait_terms: Mapping[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if command.shape != body_velocity.shape or command.shape[-1] != 3:
        raise ValueError("command and body_velocity must share shape N x 3")
    stand = mode == MOVEMENT_MODES["STAND"]
    moving = ~stand
    linear_tracking, yaw_tracking = velocity_tracking_components(command, body_velocity)
    stand_linear = bounded_tracking_kernel(
        torch.linalg.vector_norm(body_velocity[..., :2], dim=-1), STAND_SIGMA_V
    )
    stand_yaw = bounded_tracking_kernel(torch.abs(body_velocity[..., 2]), STAND_SIGMA_W)
    terms = {
        "linear_velocity_tracking": linear_tracking * moving.float(),
        "yaw_rate_tracking": yaw_tracking * moving.float(),
        "stand_linear_tracking": stand_linear * stand.float(),
        "stand_yaw_tracking": stand_yaw * stand.float(),
        "stand_horizontal_speed_penalty": (
            -torch.sum(torch.square(body_velocity[..., :2]), dim=-1) * stand.float()
        ),
        "stand_yaw_rate_penalty": -torch.square(body_velocity[..., 2]) * stand.float(),
        "low_height_barrier": bounded_low_height_barrier(root_height),
        "upright": torch.square(projected_gravity_z)
        * (0.35 * moving.float() + stand.float()),
        "height": -torch.square(base_height_error)
        * (0.35 * moving.float() + stand.float()),
        "action_rate": -torch.square(action_rate).mean(dim=-1),
    }
    active = {
        "linear_velocity_tracking": moving,
        "yaw_rate_tracking": moving,
        "stand_linear_tracking": stand,
        "stand_yaw_tracking": stand,
        "stand_horizontal_speed_penalty": stand,
        "stand_yaw_rate_penalty": stand,
        "low_height_barrier": root_height < LOW_HEIGHT_BARRIER_START,
        "upright": torch.ones_like(stand),
        "height": torch.ones_like(stand),
        "action_rate": torch.ones_like(stand),
    }
    if valid_gait_terms is not None:
        for name in ("feet_air_time", "contact_foot_slip", "support_alternation", "symmetry"):
            if name not in valid_gait_terms:
                raise ValueError(f"missing valid gait reward term: {name}")
            terms[name] = valid_gait_terms[name] * moving.float()
            active[name] = moving
    return terms, active


def stand_episode_return(
    horizontal_speed: float = 0.0,
    yaw_rate: float = 0.0,
    root_height: float = 0.75,
    terminated: bool = False,
    duration_s: float = EPISODE_DURATION_S,
) -> float:
    if duration_s <= 0.0 or duration_s > EPISODE_DURATION_S:
        raise ValueError("episode duration must be in (0, EPISODE_DURATION_S]")
    linear = float(
        bounded_tracking_kernel(torch.tensor(horizontal_speed), STAND_SIGMA_V)
    )
    yaw = float(bounded_tracking_kernel(torch.tensor(abs(yaw_rate)), STAND_SIGMA_W))
    barrier = float(bounded_low_height_barrier(torch.tensor(root_height)))
    reward_rate = (
        REWARD_WEIGHTS["stand_linear_tracking"] * linear
        + REWARD_WEIGHTS["stand_yaw_tracking"] * yaw
        - REWARD_WEIGHTS["stand_horizontal_speed_penalty"] * horizontal_speed**2
        - REWARD_WEIGHTS["stand_yaw_rate_penalty"] * yaw_rate**2
        + REWARD_WEIGHTS["low_height_barrier"] * barrier
        + REWARD_WEIGHTS["upright"]
    )
    steps = round(duration_s / CONTROL_STEP_DT)
    result = reward_rate * CONTROL_STEP_DT * steps
    if terminated:
        result -= REWARD_WEIGHTS["termination"] * CONTROL_STEP_DT
    return result
