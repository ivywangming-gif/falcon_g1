"""Deterministic evaluation accounting and pilot promotion gate for CP1.10B."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math


@dataclass
class TerminationMetrics:
    num_envs: int
    dt: float
    termination_event_count: int = 0
    episodes_completed: int = 0
    first_termination_step: int | None = None
    failed_envs: set[int] = field(default_factory=set)
    reasons: Counter = field(default_factory=Counter)

    def update(self, terminated, truncated, reason_by_env: dict[int, str], step: int) -> None:
        for env_id, value in enumerate(terminated):
            if bool(value):
                self.termination_event_count += 1
                self.failed_envs.add(env_id)
                self.reasons[reason_by_env.get(env_id, "unknown")] += 1
                if self.first_termination_step is None:
                    self.first_termination_step = step
        self.episodes_completed += sum(bool(a) or bool(b) for a, b in zip(terminated, truncated))

    def summary(self) -> dict:
        return {
            "termination_event_count": self.termination_event_count,
            "unique_env_failure_count": len(self.failed_envs),
            "episodes_completed": self.episodes_completed,
            "time_to_first_termination": None if self.first_termination_step is None else self.first_termination_step * self.dt,
            "termination_reason_histogram": dict(sorted(self.reasons.items())),
        }


def _direction_and_range(row: dict, key: str, lower: float, upper: float | None = None) -> bool:
    value = row.get(key)
    return bool(
        isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0.0
        and abs(value) >= lower
        and (upper is None or abs(value) <= upper)
    )


def movement_gate(rows: list[dict]) -> dict:
    by_case = {row["case"]: row for row in rows}
    expected = {
        "stand", "forward_010", "forward_020", "forward_050",
        "lateral_left_010", "lateral_right_010", "lateral_left_020", "lateral_right_020",
        "yaw_left_010", "yaw_right_010", "yaw_left_025", "yaw_right_025",
    }
    missing = sorted(expected - by_case.keys())
    zero_termination = all(
        row.get("termination_event_count") == 0 and row.get("unique_env_failure_count") == 0
        for row in rows
    ) and not missing
    stand = by_case.get("stand", {})
    stand_pass = (
        math.hypot(float(stand.get("mean_body_vx", math.inf)), float(stand.get("mean_body_vy", math.inf))) <= 0.05
        and abs(float(stand.get("mean_yaw_rate", math.inf))) <= 0.05
    )
    moderate = {
        "forward_050": _direction_and_range(by_case.get("forward_050", {}), "along_axis_utilization", 0.50, 1.30),
        "yaw_left_025": _direction_and_range(by_case.get("yaw_left_025", {}), "along_axis_utilization", 0.50, 1.50),
        "yaw_right_025": _direction_and_range(by_case.get("yaw_right_025", {}), "along_axis_utilization", 0.50, 1.50),
        "lateral_left_020": _direction_and_range(by_case.get("lateral_left_020", {}), "along_axis_utilization", 0.35),
        "lateral_right_020": _direction_and_range(by_case.get("lateral_right_020", {}), "along_axis_utilization", 0.35),
    }
    low_speed_names = [name for name in expected if name.endswith("_010") or name.endswith("_020")]
    low_speed = {
        name: float(by_case.get(name, {}).get("along_axis_rmse", math.inf))
        < abs(float(by_case.get(name, {}).get("command_magnitude", 0.0)))
        for name in low_speed_names
    }
    contact_pass = all(bool(row.get("contact_force_nonzero")) for row in rows) and all(
        bool(by_case[name].get("bilateral_contact_liftoff_events")) for name in expected - {"stand"}
    ) if not missing else False
    finite = all(bool(row.get("all_finite")) for row in rows) and not missing
    quality = all(
        float(row.get("action_clip_fraction", math.inf)) < 0.03
        and float(row.get("torque_saturation_fraction", math.inf)) < 0.05
        for row in rows
    ) and not missing
    checks = {
        "zero_termination": zero_termination,
        "stand": stand_pass,
        "moderate_commands": all(moderate.values()),
        "low_speed_signal": all(low_speed.values()),
        "contact": contact_pass,
        "finite": finite,
        "action_torque_quality": quality,
    }
    return {
        "status": "MOVEMENT_RESTORED_PILOT_PASS" if all(checks.values()) else "PILOT_FAIL",
        "checks": checks,
        "moderate_case_checks": moderate,
        "low_speed_case_checks": low_speed,
        "movement_gate_case_count": sum(moderate.values()) + sum(low_speed.values()),
        "missing_cases": missing,
    }

