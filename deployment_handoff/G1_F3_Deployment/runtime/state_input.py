"""Versioned, source-agnostic real-world state interfaces and freshness."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np


STATE_SCHEMA = "G1_BOX_PUSH_STATE_INPUT.v1"


@dataclass(frozen=True)
class RobotLocalization:
    world_x_m: float
    world_y_m: float
    world_yaw_rad: float
    velocity_world_mps: tuple[float, float]
    velocity_body_mps: tuple[float, float]
    yaw_rate_radps: float
    timestamp_s: float
    sequence: int
    confidence: float
    valid: bool = True
    source: str = ""


@dataclass(frozen=True)
class BoxState:
    center_world_x_m: float
    center_world_y_m: float
    yaw_rad: float
    velocity_world_mps: tuple[float, float]
    yaw_rate_radps: float
    timestamp_s: float
    sequence: int
    confidence: float
    valid: bool = True
    source: str = ""


@dataclass(frozen=True)
class G1State:
    base_ang_vel_body_radps: np.ndarray
    projected_gravity_body: np.ndarray
    joint_position_rad: np.ndarray
    joint_velocity_radps: np.ndarray
    timestamp_s: float
    sequence: int
    imu_quaternion_wxyz: np.ndarray | None = None
    mode_machine: int | None = None
    mode_pr: int | None = None
    crc_valid: bool | None = None
    source: str = ""


@dataclass(frozen=True)
class StateSample:
    schema: str
    robot: RobotLocalization
    box: BoxState
    g1: G1State
    planner_reference: dict[str, Any] | None = None


class StateFreshnessMonitor:
    def __init__(self, timeouts_s: dict[str, float] | None = None):
        self.timeouts_s = {"robot": 0.20, "localization": 0.20, "box": 0.20, "planner_reference": 0.30, "joint": 0.10}
        if timeouts_s:
            self.timeouts_s.update({str(k): float(v) for k, v in timeouts_s.items()})

    def check(self, sample: StateSample, now_s: float) -> dict[str, bool]:
        def fresh(timestamp: float, key: str) -> bool:
            return np.isfinite(timestamp) and 0.0 <= float(now_s) - float(timestamp) <= self.timeouts_s[key]
        planner_timestamp = float((sample.planner_reference or {}).get("timestamp_s", sample.robot.timestamp_s))
        return {
            "robot": bool(sample.robot.valid) and fresh(sample.robot.timestamp_s, "robot") and np.isfinite(sample.robot.confidence) and 0.0 <= sample.robot.confidence <= 1.0,
            "localization": bool(sample.robot.valid) and fresh(sample.robot.timestamp_s, "localization") and np.isfinite(sample.robot.confidence) and 0.0 <= sample.robot.confidence <= 1.0,
            "box": bool(sample.box.valid) and fresh(sample.box.timestamp_s, "box") and np.isfinite(sample.box.confidence) and 0.0 <= sample.box.confidence <= 1.0,
            "joint": fresh(sample.g1.timestamp_s, "joint") and sample.g1.crc_valid is not False and np.isfinite(sample.g1.joint_position_rad).all() and np.isfinite(sample.g1.joint_velocity_radps).all(),
            "planner_reference": sample.planner_reference is not None and fresh(planner_timestamp, "planner_reference"),
        }

    def safe_for_push(self, sample: StateSample, now_s: float) -> tuple[bool, str]:
        status = self.check(sample, now_s)
        if not status["box"]:
            return False, "BOX_STATE_STALE"
        if not status["robot"] or not status["localization"]:
            return False, "ROBOT_LOCALIZATION_STALE"
        if not status["joint"]:
            return False, "JOINT_STATE_STALE"
        if not status["planner_reference"]:
            return False, "PLANNER_REFERENCE_STALE"
        return True, "OK"


def _tuple(value: Any, size: int, name: str) -> tuple[float, ...]:
    result = tuple(float(v) for v in value)
    if len(result) != size or not np.isfinite(result).all():
        raise ValueError(f"{name} must have {size} finite values")
    return result


def sample_from_dict(payload: dict[str, Any]) -> StateSample:
    if payload.get("schema", STATE_SCHEMA) != STATE_SCHEMA:
        raise ValueError("unsupported state input schema")
    robot = payload["robot"]
    box = payload["box"]
    g1 = payload["g1"]
    robot_velocity_world = _tuple(robot.get("velocity_world_mps", (0.0, 0.0)), 2, "robot.velocity_world_mps")
    robot_velocity_body = _tuple(robot.get("velocity_body_mps", robot_velocity_world), 2, "robot.velocity_body_mps")
    scalar_values = (robot["world_x_m"], robot["world_y_m"], robot["world_yaw_rad"], robot.get("yaw_rate_radps", 0.0), robot["timestamp_s"], robot.get("confidence", 1.0), box["center_world_x_m"], box["center_world_y_m"], box["yaw_rad"], box.get("yaw_rate_radps", 0.0), box["timestamp_s"], box.get("confidence", 1.0), g1["timestamp_s"])
    if not np.isfinite(np.asarray(scalar_values, dtype=np.float64)).all():
        raise ValueError("robot, box, and G1 timestamps/pose fields must be finite")
    if not 0.0 <= float(robot.get("confidence", 1.0)) <= 1.0 or not 0.0 <= float(box.get("confidence", 1.0)) <= 1.0:
        raise ValueError("confidence must be in [0,1]")
    r = RobotLocalization(float(robot["world_x_m"]), float(robot["world_y_m"]), float(robot["world_yaw_rad"]), robot_velocity_world, robot_velocity_body, float(robot.get("yaw_rate_radps", 0.0)), float(robot["timestamp_s"]), int(robot.get("sequence", 0)), float(robot.get("confidence", 1.0)), bool(robot.get("valid", True)), str(robot.get("source", "")))
    b = BoxState(float(box["center_world_x_m"]), float(box["center_world_y_m"]), float(box["yaw_rad"]), _tuple(box.get("velocity_world_mps", (0.0, 0.0)), 2, "box.velocity_world_mps"), float(box.get("yaw_rate_radps", 0.0)), float(box["timestamp_s"]), int(box.get("sequence", 0)), float(box.get("confidence", 1.0)), bool(box.get("valid", True)), str(box.get("source", "")))
    quaternion = g1.get("imu_quaternion_wxyz")
    if quaternion is not None:
        quaternion = np.asarray(_tuple(quaternion, 4, "g1.imu_quaternion_wxyz"), dtype=np.float32)
    gs = G1State(np.asarray(_tuple(g1["base_ang_vel_body_radps"], 3, "g1.base_ang_vel_body_radps"), dtype=np.float32), np.asarray(_tuple(g1["projected_gravity_body"], 3, "g1.projected_gravity_body"), dtype=np.float32), np.asarray(g1["joint_position_rad"], dtype=np.float32).reshape(29), np.asarray(g1["joint_velocity_radps"], dtype=np.float32).reshape(29), float(g1["timestamp_s"]), int(g1.get("sequence", 0)), quaternion, (None if g1.get("mode_machine") is None else int(g1["mode_machine"])), (None if g1.get("mode_pr") is None else int(g1["mode_pr"])), (None if g1.get("crc_valid") is None else bool(g1["crc_valid"])), str(g1.get("source", "")))
    if not np.isfinite(gs.joint_position_rad).all() or not np.isfinite(gs.joint_velocity_radps).all():
        raise ValueError("G1 joint state is not finite")
    return StateSample(STATE_SCHEMA, r, b, gs, payload.get("planner_reference"))


def iter_recorded_states(path: str | Path) -> Iterator[StateSample]:
    """Read JSONL, a JSON list, or a single JSON object for dry-run use."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text().splitlines():
            if line.strip():
                yield sample_from_dict(json.loads(line))
        return
    payload = json.loads(path.read_text())
    items = payload if isinstance(payload, list) else payload.get("samples", [payload])
    for item in items:
        yield sample_from_dict(item)
