"""Frozen CP1.10C deterministic census case catalog and classification helpers."""

from __future__ import annotations

import math


def census_cases() -> tuple[tuple[str, tuple[float, float, float], int], ...]:
    cases: list[tuple[str, tuple[float, float, float], int]] = [("stand", (0.0, 0.0, 0.0), 0)]
    for speed in (0.1, 0.2, 0.3, 0.4, 0.5):
        cases.extend(
            [
                (f"vx_pos_{speed:.1f}", (speed, 0.0, 0.0), 1),
                (f"vx_neg_{speed:.1f}", (-speed, 0.0, 0.0), 2),
                (f"vy_pos_{speed:.1f}", (0.0, speed, 0.0), 3),
                (f"vy_neg_{speed:.1f}", (0.0, -speed, 0.0), 4),
                (f"yaw_pos_{speed:.1f}", (0.0, 0.0, speed), 6),
                (f"yaw_neg_{speed:.1f}", (0.0, 0.0, -speed), 6),
            ]
        )
    for speed in (0.1, 0.2, 0.3, 0.4, 0.5):
        cases.extend(
            [
                (f"arc_pos_{speed:.1f}", (speed, 0.0, speed), 7),
                (f"arc_neg_{speed:.1f}", (speed, 0.0, -speed), 7),
            ]
        )
    if len(cases) != 41:
        raise AssertionError(f"CP1.10C census requires 41 cases, got {len(cases)}")
    return tuple(cases)


CENSUS_CASES = census_cases()


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def classify_census_row(row: dict) -> str:
    """Classify a five-second row before deciding whether to extend it to ten seconds."""
    if row.get("command_harness_max_abs_error", math.inf) > 1.0e-6:
        return "FAIL_COMMAND_INJECTION"
    if not row.get("all_finite", False):
        return "FAIL_NONFINITE"
    if row.get("termination_event_count", 1) or row.get("unique_env_failure_count", 1):
        return "FAIL_TERMINATION"
    if row.get("action_clip_fraction", math.inf) >= 0.03 or row.get("torque_saturation_fraction", math.inf) >= 0.05:
        return "FAIL_ACTUATOR_QUALITY"
    command = row.get("requested_command", [0.0, 0.0, 0.0])
    linear = math.hypot(float(command[0]), float(command[1]))
    if linear == 0.0 and float(command[2]) == 0.0:
        speed = math.hypot(float(row.get("mean_body_vx", math.inf)), float(row.get("mean_body_vy", math.inf)))
        yaw = abs(float(row.get("mean_yaw_rate", math.inf)))
        if speed <= 0.10 and yaw <= 0.10:
            return "PASS"
        if speed <= 0.20 and yaw <= 0.20:
            return "BORDERLINE"
        return "FAIL_STAND_DRIFT"
    if linear > 0.0:
        utilization = float(row.get("along_axis_utilization", math.nan))
        if utilization > 0.0 and 0.40 <= utilization <= 1.60:
            return "PASS"
        if utilization > 0.0 and 0.20 <= utilization <= 2.00:
            return "BORDERLINE"
        return "FAIL_VELOCITY_RESPONSE"
    utilization = float(row.get("along_axis_utilization", math.nan))
    if _finite(utilization) and utilization > 0.0 and 0.40 <= utilization <= 1.60:
        return "PASS"
    if _finite(utilization) and utilization > 0.0 and 0.20 <= utilization <= 2.00:
        return "BORDERLINE"
    return "FAIL_YAW_RESPONSE"
