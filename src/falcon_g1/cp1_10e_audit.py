"""Pure paired-metric and practical-equivalence helpers for CP1.10E."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


HEIGHT_TERMINATION_THRESHOLD = 0.55
ROOT_HEIGHT_MAX_EQUIVALENCE_M = 0.005
ROOT_HEIGHT_SAFETY_MARGIN_FRACTION = 0.75
R0_STAND_THRESHOLD = 0.08
STAND_ABSOLUTE_QUALIFICATION = 0.05
STAND_EQUIVALENCE_FRACTION = 0.25


def finite_float(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def per_env_metrics(
    telemetry: dict[str, np.ndarray],
    audit: dict[str, np.ndarray],
    command: tuple[float, float, float],
    physics_dt: float = 0.005,
    control_dt: float = 0.02,
) -> dict[str, list[float | int | None]]:
    body = np.asarray(telemetry["body_velocity"], dtype=np.float64)
    heights = np.asarray(telemetry["root_height"], dtype=np.float64)
    torque = np.asarray(telemetry["torque_saturation"], dtype=bool)
    clipping = np.asarray(telemetry["action_clip"], dtype=bool)
    terminated = np.asarray(audit["terminated"], dtype=bool)
    linear = np.asarray(command[:2], dtype=np.float64)
    yaw_command = float(command[2])
    linear_magnitude = float(np.linalg.norm(linear))
    if linear_magnitude > 0.0:
        direction = linear / linear_magnitude
        cross_direction = np.array([-direction[1], direction[0]])
        along = np.sum(body[..., :2] * direction, axis=-1)
        cross = np.sum(body[..., :2] * cross_direction, axis=-1)
        along_error = along - linear_magnitude
        cross_error = cross
    elif yaw_command != 0.0:
        along_error = body[..., 2] - yaw_command
        cross_error = np.linalg.norm(body[..., :2], axis=-1)
    else:
        along_error = np.linalg.norm(body[..., :2], axis=-1)
        cross_error = body[..., 2]
    first_termination = []
    for env_id in range(terminated.shape[1]):
        indices = np.flatnonzero(terminated[:, env_id])
        first_termination.append(
            None if len(indices) == 0 else float((indices[0] + 1) * control_dt)
        )
    yaw_error = np.abs(
        np.sum(body[..., 2], axis=0) * physics_dt
        - yaw_command * body.shape[0] * physics_dt
    )
    return {
        "termination_event_count": terminated.sum(axis=0).astype(int).tolist(),
        "unique_env_failure_count": terminated.any(axis=0).astype(int).tolist(),
        "time_to_first_termination_s": first_termination,
        "root_height_min": heights.min(axis=0).tolist(),
        "root_height_p01": np.quantile(heights, 0.01, axis=0).tolist(),
        "root_height_p05": np.quantile(heights, 0.05, axis=0).tolist(),
        "horizontal_speed": np.mean(
            np.linalg.norm(body[..., :2], axis=-1), axis=0
        ).tolist(),
        "abs_yaw_rate": np.abs(np.mean(body[..., 2], axis=0)).tolist(),
        "along_axis_rmse": np.sqrt(np.mean(np.square(along_error), axis=0)).tolist(),
        "cross_axis_rmse": np.sqrt(np.mean(np.square(cross_error), axis=0)).tolist(),
        "integrated_yaw_error": yaw_error.tolist(),
        "torque_saturation_fraction": torque.mean(axis=(0, 2)).tolist(),
        "action_clip_fraction": clipping.mean(axis=(0, 2)).tolist(),
    }


def paired_delta(
    candidate: dict[str, list[float | int | None]],
    baseline: dict[str, list[float | int | None]],
) -> dict[str, list[float | None]]:
    result = {}
    for name, candidate_values in candidate.items():
        baseline_values = baseline[name]
        values = []
        for candidate_value, baseline_value in zip(candidate_values, baseline_values):
            if candidate_value is None or baseline_value is None:
                values.append(None)
            else:
                values.append(float(candidate_value) - float(baseline_value))
        result[name] = values
    return result


def repeat_statistics(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    return {
        "min": float(array.min()),
        "max": float(array.max()),
        "median": median,
        "mad": float(np.median(np.abs(array - median))),
        "maximum_absolute_repeat_delta": float(
            np.max(np.abs(array[:, None] - array[None, :]))
        ),
    }


def root_height_equivalence(
    baseline_p01: float,
    candidate_p01: float,
    evaluator_repeat_noise: float,
) -> dict[str, float | bool]:
    margin_to_termination = baseline_p01 - HEIGHT_TERMINATION_THRESHOLD
    practical_margin = min(
        ROOT_HEIGHT_MAX_EQUIVALENCE_M,
        0.25 * margin_to_termination,
    )
    safety_floor = (
        HEIGHT_TERMINATION_THRESHOLD
        + ROOT_HEIGHT_SAFETY_MARGIN_FRACTION * margin_to_termination
    )
    evaluator_valid = evaluator_repeat_noise <= practical_margin
    return {
        "h_margin_to_termination": margin_to_termination,
        "delta_h_practical": practical_margin,
        "evaluator_repeat_noise": evaluator_repeat_noise,
        "evaluator_valid": evaluator_valid,
        "candidate_floor_from_equivalence": baseline_p01 - practical_margin,
        "candidate_floor_from_safety_margin": safety_floor,
        "preservation_pass": bool(
            evaluator_valid
            and candidate_p01 >= baseline_p01 - practical_margin
            and candidate_p01 >= safety_floor
        ),
    }


def stand_equivalence_margin(evaluator_repeat_variation: float) -> dict[str, float | bool]:
    manual_margin = STAND_EQUIVALENCE_FRACTION * R0_STAND_THRESHOLD
    evaluator_valid = evaluator_repeat_variation <= manual_margin
    return {
        "evaluator_repeat_variation": evaluator_repeat_variation,
        "manual_margin_cap": manual_margin,
        "equivalence_margin": manual_margin,
        "evaluator_valid": evaluator_valid,
    }
