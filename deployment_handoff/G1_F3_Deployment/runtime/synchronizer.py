"""Timestamp synchronizer for the 50-Hz G1 and 10-Hz semantic streams."""

from __future__ import annotations

from dataclasses import dataclass
import bisect
import math
from typing import Any, Generic, TypeVar

import numpy as np

from .state_input import BoxState, G1State, RobotLocalization


T = TypeVar("T")


@dataclass(frozen=True)
class SynchronizerConfig:
    buffer_length: int = 128
    max_state_age_s: float = 0.20
    max_g1_age_s: float = 0.10
    max_clock_skew_s: float = 0.05
    interpolate_semantic_state: bool = True


@dataclass(frozen=True)
class TimedValue(Generic[T]):
    timestamp_s: float
    value: T


@dataclass(frozen=True)
class PlannerReferenceSample:
    reference: dict[str, Any]
    timestamp_s: float


@dataclass(frozen=True)
class SynchronizedState:
    timestamp_s: float
    robot: RobotLocalization | None
    box: BoxState | None
    g1: G1State | None
    planner_reference: dict[str, Any] | None
    ages_s: dict[str, float]
    alignment_residual_s: float
    valid: bool
    reason: str


class TimestampMonotonicityGuard:
    def __init__(self):
        self.last_by_source: dict[str, float] = {}

    def accept(self, source: str, timestamp_s: float) -> bool:
        timestamp = float(timestamp_s)
        if not np.isfinite(timestamp):
            return False
        previous = self.last_by_source.get(str(source))
        if previous is not None and timestamp <= previous:
            return False
        self.last_by_source[str(source)] = timestamp
        return True


def _angle_lerp(a: float, b: float, weight: float) -> float:
    delta = (float(b) - float(a) + math.pi) % (2 * math.pi) - math.pi
    return float(float(a) + float(weight) * delta)


def _interpolate_robot(a: RobotLocalization, b: RobotLocalization, timestamp_s: float) -> RobotLocalization:
    dt = b.timestamp_s - a.timestamp_s
    w = 0.0 if dt <= 0.0 else np.clip((timestamp_s - a.timestamp_s) / dt, 0.0, 1.0)
    return RobotLocalization(
        float(a.world_x_m + w * (b.world_x_m - a.world_x_m)),
        float(a.world_y_m + w * (b.world_y_m - a.world_y_m)),
        _angle_lerp(a.world_yaw_rad, b.world_yaw_rad, w),
        tuple((1 - w) * np.asarray(a.velocity_world_mps) + w * np.asarray(b.velocity_world_mps)),
        tuple((1 - w) * np.asarray(a.velocity_body_mps) + w * np.asarray(b.velocity_body_mps)),
        float(a.yaw_rate_radps + w * (b.yaw_rate_radps - a.yaw_rate_radps)),
        float(timestamp_s),
        int(a.sequence if w < 0.5 else b.sequence),
        float(min(a.confidence, b.confidence)),
        bool(a.valid and b.valid),
        a.source or b.source,
    )


def _interpolate_box(a: BoxState, b: BoxState, timestamp_s: float) -> BoxState:
    dt = b.timestamp_s - a.timestamp_s
    w = 0.0 if dt <= 0.0 else np.clip((timestamp_s - a.timestamp_s) / dt, 0.0, 1.0)
    return BoxState(
        float(a.center_world_x_m + w * (b.center_world_x_m - a.center_world_x_m)),
        float(a.center_world_y_m + w * (b.center_world_y_m - a.center_world_y_m)),
        _angle_lerp(a.yaw_rad, b.yaw_rad, w),
        tuple((1 - w) * np.asarray(a.velocity_world_mps) + w * np.asarray(b.velocity_world_mps)),
        float(a.yaw_rate_radps + w * (b.yaw_rate_radps - a.yaw_rate_radps)),
        float(timestamp_s),
        int(a.sequence if w < 0.5 else b.sequence),
        float(min(a.confidence, b.confidence)),
        bool(a.valid and b.valid),
        a.source or b.source,
    )


class TimestampSynchronizer:
    def __init__(self, config: SynchronizerConfig | None = None):
        self.config = config or SynchronizerConfig()
        self.guard = TimestampMonotonicityGuard()
        self._robot: list[TimedValue[RobotLocalization]] = []
        self._box: list[TimedValue[BoxState]] = []
        self._g1: list[TimedValue[G1State]] = []
        self._planner: list[TimedValue[dict[str, Any]]] = []

    def _append(self, name: str, buffer: list, timestamp_s: float, value: Any) -> None:
        if not self.guard.accept(name, timestamp_s):
            raise ValueError(f"non-monotonic or non-finite {name} timestamp")
        buffer.append(TimedValue(float(timestamp_s), value))
        del buffer[:-self.config.buffer_length]

    def push_robot(self, value: RobotLocalization) -> None:
        self._append("robot", self._robot, value.timestamp_s, value)

    def push_box(self, value: BoxState) -> None:
        self._append("box", self._box, value.timestamp_s, value)

    def push_g1(self, value: G1State) -> None:
        self._append("g1", self._g1, value.timestamp_s, value)

    def push_planner_reference(self, reference: dict[str, Any], timestamp_s: float) -> None:
        self._append("planner_reference", self._planner, timestamp_s, dict(reference))

    @staticmethod
    def _bracket(buffer: list[TimedValue[T]], timestamp_s: float) -> tuple[TimedValue[T] | None, TimedValue[T] | None]:
        if not buffer:
            return None, None
        times = [item.timestamp_s for item in buffer]
        index = bisect.bisect_right(times, timestamp_s)
        before = buffer[index - 1] if index else None
        after = buffer[index] if index < len(buffer) else None
        return before, after

    def _semantic(self, buffer: list[TimedValue[T]], timestamp_s: float, interpolate) -> T | None:
        before, after = self._bracket(buffer, timestamp_s)
        if before is None:
            return after.value if after is not None else None
        if after is not None and self.config.interpolate_semantic_state:
            return interpolate(before.value, after.value, timestamp_s)
        return before.value

    def _latest(self, buffer: list[TimedValue[T]], timestamp_s: float) -> T | None:
        before, after = self._bracket(buffer, timestamp_s)
        return before.value if before is not None else (after.value if after is not None else None)

    def select(self, timestamp_s: float) -> SynchronizedState:
        target = float(timestamp_s)
        robot = self._semantic(self._robot, target, _interpolate_robot)
        box = self._semantic(self._box, target, _interpolate_box)
        g1 = self._latest(self._g1, target)
        planner = self._latest(self._planner, target)
        source_timestamps = {
            "robot": None if robot is None else robot.timestamp_s,
            "box": None if box is None else box.timestamp_s,
            "g1": None if g1 is None else g1.timestamp_s,
            "planner_reference": None if planner is None else float(planner.get("timestamp_s", target)),
        }
        ages = {name: (float("inf") if value is None else abs(target - float(value))) for name, value in source_timestamps.items()}
        reasons = []
        if robot is None or not robot.valid: reasons.append("ROBOT_LOCALIZATION_INVALID")
        if box is None or not box.valid: reasons.append("BOX_STATE_INVALID")
        if g1 is None: reasons.append("G1_STATE_MISSING")
        elif g1.crc_valid is False or not np.isfinite(g1.joint_position_rad).all() or not np.isfinite(g1.joint_velocity_radps).all(): reasons.append("G1_STATE_INVALID")
        if planner is None: reasons.append("PLANNER_REFERENCE_MISSING")
        if ages["robot"] > self.config.max_state_age_s or ages["box"] > self.config.max_state_age_s: reasons.append("SEMANTIC_STATE_STALE")
        if ages["g1"] > self.config.max_g1_age_s: reasons.append("G1_STATE_STALE")
        if any(age > self.config.max_clock_skew_s for age in ages.values() if np.isfinite(age)): reasons.append("CLOCK_SKEW")
        alignment = max(ages.values()) if ages else float("inf")
        return SynchronizedState(target, robot, box, g1, planner, ages, float(alignment), not reasons, "OK" if not reasons else ";".join(dict.fromkeys(reasons)))

    def clear(self) -> None:
        self._robot.clear(); self._box.clear(); self._g1.clear(); self._planner.clear(); self.guard.last_by_source.clear()
