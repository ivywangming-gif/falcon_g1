"""Pluggable state providers with replay and mock implementations.

Real device adapters are intentionally separate templates.  This module has
no ROS, Vicon, OptiTrack, camera, or Fast-LIO dependency.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from ..state_input import BoxState, RobotLocalization, iter_recorded_states, sample_from_dict


class PendingDeviceBindingError(RuntimeError):
    pass


class RobotLocalizationProvider(ABC):
    name = "ABSTRACT"

    @abstractmethod
    def latest(self, now_s: float | None = None) -> RobotLocalization | None:
        raise NotImplementedError


class BoxStateProvider(ABC):
    name = "ABSTRACT"

    @abstractmethod
    def latest(self, now_s: float | None = None) -> BoxState | None:
        raise NotImplementedError


def _load_samples(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    payload = json.loads(path.read_text())
    return payload if isinstance(payload, list) else payload.get("samples", [payload])


def _robot_from_item(item: dict[str, Any]) -> RobotLocalization:
    if "robot" in item:
        return sample_from_dict(item).robot
    return sample_from_dict({"schema": "G1_BOX_PUSH_STATE_INPUT.v1", "robot": item, "box": {"center_world_x_m": 0, "center_world_y_m": 0, "yaw_rad": 0, "timestamp_s": item["timestamp_s"]}, "g1": {"base_ang_vel_body_radps": [0, 0, 0], "projected_gravity_body": [0, 0, -1], "joint_position_rad": [0] * 29, "joint_velocity_radps": [0] * 29, "timestamp_s": item["timestamp_s"]}}).robot


def _box_from_item(item: dict[str, Any]) -> BoxState:
    if "box" in item:
        return sample_from_dict(item).box
    return sample_from_dict({"schema": "G1_BOX_PUSH_STATE_INPUT.v1", "robot": {"world_x_m": 0, "world_y_m": 0, "world_yaw_rad": 0, "timestamp_s": item["timestamp_s"]}, "box": item, "g1": {"base_ang_vel_body_radps": [0, 0, 0], "projected_gravity_body": [0, 0, -1], "joint_position_rad": [0] * 29, "joint_velocity_radps": [0] * 29, "timestamp_s": item["timestamp_s"]}}).box


class _ReplayBase:
    def __init__(self, values: Iterable[Any]):
        self.values = list(values)
        self.index = 0

    def _next(self) -> Any | None:
        if self.index >= len(self.values):
            return None
        value = self.values[self.index]
        self.index += 1
        return value

    def reset(self) -> None:
        self.index = 0


class ReplayRobotLocalizationProvider(_ReplayBase, RobotLocalizationProvider):
    name = "REPLAY"

    def __init__(self, source: str | Path | Iterable[RobotLocalization]):
        if isinstance(source, (str, Path)):
            values = [_robot_from_item(item) for item in _load_samples(source)]
        else:
            values = list(source)
        super().__init__(values)

    def latest(self, now_s: float | None = None) -> RobotLocalization | None:
        return self._next()


class ReplayBoxStateProvider(_ReplayBase, BoxStateProvider):
    name = "REPLAY"

    def __init__(self, source: str | Path | Iterable[BoxState]):
        if isinstance(source, (str, Path)):
            values = [_box_from_item(item) for item in _load_samples(source)]
        else:
            values = list(source)
        super().__init__(values)

    def latest(self, now_s: float | None = None) -> BoxState | None:
        return self._next()


class MockRobotLocalizationProvider(RobotLocalizationProvider):
    name = "MOCK"

    def __init__(self, trajectory: Callable[[float], RobotLocalization] | None = None):
        self.trajectory = trajectory or (lambda t: RobotLocalization(t, 0.0, 0.0, (1.0, 0.0), (1.0, 0.0), 0.0, t, int(round(t * 50)), 1.0))

    def latest(self, now_s: float | None = None) -> RobotLocalization:
        return self.trajectory(float(0.0 if now_s is None else now_s))


class MockBoxStateProvider(BoxStateProvider):
    name = "MOCK"

    def __init__(self, trajectory: Callable[[float], BoxState] | None = None):
        self.trajectory = trajectory or (lambda t: BoxState(t, 0.0, 0.0, (0.1, 0.0), 0.0, t, int(round(t * 10)), 1.0))

    def latest(self, now_s: float | None = None) -> BoxState:
        return self.trajectory(float(0.0 if now_s is None else now_s))


def create_provider(kind: str, *, source: str | Path | None = None, robot: bool) -> RobotLocalizationProvider | BoxStateProvider:
    name = str(kind).upper()
    if name == "REPLAY":
        if source is None:
            raise ValueError("REPLAY provider requires a source file")
        return ReplayRobotLocalizationProvider(source) if robot else ReplayBoxStateProvider(source)
    if name == "MOCK":
        return MockRobotLocalizationProvider() if robot else MockBoxStateProvider()
    if name in {"MOCAP", "VISION_TAG", "FAST_LIO", "FIXED_CAMERA_APRILTAG"}:
        raise PendingDeviceBindingError(f"{name} provider is a pending device-specific binding")
    raise ValueError(f"unsupported provider kind: {kind}")
