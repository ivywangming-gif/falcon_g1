"""Deterministic message-layer sensor envelope for sim-only screening.

This module perturbs pose messages, not the physics state.  It is therefore
safe to run without Isaac and cannot accidentally feed GT velocity or contact
to the actor.  Delays and drops are scheduled in simulation time.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable, Iterable

import numpy as np

from .perception_messages import BoxPoseSample, RobotStateSample
from .transforms import Pose3


def _pose2(x: float, y: float, yaw: float) -> Pose3:
    half = 0.5 * float(yaw)
    return Pose3(np.asarray((x, y, 0.0), dtype=np.float64), np.asarray((0.0, 0.0, math.sin(half), math.cos(half)), dtype=np.float64))


@dataclass(frozen=True)
class SensorEnvelopeProfile:
    name: str
    box_rate_hz: float
    robot_rate_hz: float
    box_position_sigma_m: float
    box_yaw_sigma_rad: float
    box_bias_position_m: float
    box_bias_yaw_rad: float
    robot_position_sigma_m: float
    robot_yaw_sigma_rad: float
    robot_bias_position_m: float
    robot_bias_yaw_rad: float
    delay_box_s: float
    delay_robot_s: float
    drop_probability: float
    occlusion_duration_s: float
    max_extrapolation_s: float = 0.15
    max_box_age_s: float = 0.25
    source_switch: bool = False
    outlier: bool = False
    timestamp_restart: bool = False
    @classmethod
    def c0(cls) -> "SensorEnvelopeProfile":
        return cls("C0_DEPLOY_IDEAL", 30.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    @classmethod
    def c1(cls) -> "SensorEnvelopeProfile":
        return cls("C1_DEPLOY_DESIGN", 30.0, 50.0, 0.01, math.radians(1.0), 0.02, math.radians(1.0), 0.005, math.radians(0.5), 0.01, math.radians(0.5), 0.08, 0.04, 0.02, 0.10)
    @classmethod
    def c2(cls) -> "SensorEnvelopeProfile":
        return cls("C2_FAULT_STRESS", 30.0, 50.0, 0.03, math.radians(3.0), 0.05, math.radians(3.0), 0.005, math.radians(0.5), 0.01, math.radians(0.5), 0.20, 0.04, 0.10, 0.40, source_switch=True, outlier=True, timestamp_restart=True)


@dataclass(frozen=True)
class DeliveredMessage:
    deliver_at_s: float
    kind: str
    sample: BoxPoseSample | RobotStateSample


class SensorEnvelopeStream:
    """Pre-schedules independent box and robot message queues."""

    def __init__(self, profile: SensorEnvelopeProfile, *, seed: int, duration_s: float, box_pose: Callable[[float], tuple[float, float, float]], robot_pose: Callable[[float], tuple[float, float, float]]):
        self.profile = profile
        self.seed = int(seed)
        self.duration_s = float(duration_s)
        self.box_pose = box_pose
        self.robot_pose = robot_pose
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive")
        self.messages: list[DeliveredMessage] = []
        self.events: list[dict[str, object]] = []
        self._build()
        self.messages.sort(key=lambda item: (item.deliver_at_s, float(item.sample.capture_stamp_s if isinstance(item.sample, BoxPoseSample) else item.sample.stamp_s)))

    def _correlated_noise(self, rng: np.random.Generator, previous: np.ndarray, sigma: np.ndarray, dt: float, tau: float = 0.15) -> np.ndarray:
        if not np.any(sigma):
            return np.zeros_like(sigma)
        rho = math.exp(-max(float(dt), 0.0) / tau)
        eta = rng.normal(0.0, sigma)
        return rho * previous + math.sqrt(max(0.0, 1.0 - rho * rho)) * eta

    def _occlusion_windows(self, rng: np.random.Generator) -> list[tuple[float, float]]:
        if self.profile.occlusion_duration_s <= 0.0:
            return []
        windows = []
        start = float(rng.uniform(3.0, max(3.01, self.duration_s - self.profile.occlusion_duration_s)))
        windows.append((start, min(self.duration_s, start + self.profile.occlusion_duration_s)))
        return windows

    @staticmethod
    def _in_window(t: float, windows: Iterable[tuple[float, float]]) -> bool:
        return any(start <= t < end for start, end in windows)

    def _build(self) -> None:
        rng = np.random.default_rng(self.seed)
        p = self.profile
        box_bias = rng.uniform(-p.box_bias_position_m, p.box_bias_position_m, 2)
        box_yaw_bias = float(rng.uniform(-p.box_bias_yaw_rad, p.box_bias_yaw_rad))
        robot_bias = rng.uniform(-p.robot_bias_position_m, p.robot_bias_position_m, 2)
        robot_yaw_bias = float(rng.uniform(-p.robot_bias_yaw_rad, p.robot_bias_yaw_rad))
        box_noise = np.zeros(3, dtype=np.float64)
        robot_noise = np.zeros(3, dtype=np.float64)
        box_windows = self._occlusion_windows(rng)
        self.events.append({"type": "occlusion", "windows_s": box_windows})
        # The bounded drift is generated in a slowly varying direction and is
        # clipped to the specified 60-s envelope; it is never unbounded.
        drift_box = rng.normal(0.0, 1.0, 3); drift_box /= max(np.linalg.norm(drift_box[:2]), 1e-12); drift_box *= rng.uniform(0.0, 0.03)
        drift_robot = rng.normal(0.0, 1.0, 3); drift_robot /= max(np.linalg.norm(drift_robot[:2]), 1e-12); drift_robot *= rng.uniform(0.0, 0.03)
        drift_box[2] = math.copysign(rng.uniform(0.0, math.radians(1.0)), drift_box[2] or 1.0)
        drift_robot[2] = math.copysign(rng.uniform(0.0, math.radians(1.0)), drift_robot[2] or 1.0)
        source_switch_t = 0.55 * self.duration_s if p.source_switch else math.inf
        outlier_t = 0.72 * self.duration_s if p.outlier else math.inf
        restart_t = 0.84 * self.duration_s if p.timestamp_restart else math.inf
        # Separate deterministic streams prevent a box dropout from changing
        # the robot noise sequence.
        for kind, rate in (("box", p.box_rate_hz), ("robot", p.robot_rate_hz)):
            previous_t = 0.0
            n = int(math.floor(self.duration_s * rate)) + 1
            for index in range(n):
                t = index / rate
                if t > self.duration_s + 1e-9:
                    break
                dt = t - previous_t; previous_t = t
                if kind == "box":
                    x, y, yaw = self.box_pose(t)
                    sigma = np.asarray((p.box_position_sigma_m, p.box_position_sigma_m, p.box_yaw_sigma_rad), dtype=np.float64)
                    box_noise = self._correlated_noise(rng, box_noise, sigma, dt)
                    drift = drift_box * min(t / 60.0, 1.0)
                    source = "BOX_CAMERA_A" if t < source_switch_t else "BOX_CAMERA_B"
                    bias = box_bias if t < source_switch_t else -box_bias
                    meas = np.asarray((x, y, yaw), dtype=np.float64) + np.asarray((bias[0] + drift[0], bias[1] + drift[1], box_yaw_bias + drift[2]), dtype=np.float64) + box_noise
                    if abs(t - outlier_t) < 0.5 / rate:
                        meas += np.asarray((0.20, -0.20, math.radians(20.0)))
                        self.events.append({"type": "box_outlier", "capture_stamp_s": t})
                    capture = t - 1.0 if t >= restart_t else t
                    if self._in_window(t, box_windows) or rng.random() < p.drop_probability:
                        continue
                    delay = float(rng.uniform(0.0, p.delay_box_s))
                    sample = BoxPoseSample(capture, t + delay, "WORLD", "box", source, _pose2(*meas), True, index, 1.0)
                else:
                    x, y, yaw = self.robot_pose(t)
                    sigma = np.asarray((p.robot_position_sigma_m, p.robot_position_sigma_m, p.robot_yaw_sigma_rad), dtype=np.float64)
                    robot_noise = self._correlated_noise(rng, robot_noise, sigma, dt)
                    drift = drift_robot * min(t / 60.0, 1.0)
                    meas = np.asarray((x, y, yaw), dtype=np.float64) + np.asarray((robot_bias[0] + drift[0], robot_bias[1] + drift[1], robot_yaw_bias + drift[2]), dtype=np.float64) + robot_noise
                    delay = float(rng.uniform(0.0, p.delay_robot_s))
                    sample = RobotStateSample(t, t + delay, "WORLD", "ROBOT_ROOT", _pose2(*meas), gravity_body=np.asarray((0.0, 0.0, -1.0)), sequence=index, source_id="ROBOT_ODOMETRY")
                self.messages.append(DeliveredMessage(float(sample.receive_stamp_s), kind, sample))

    def deliver_until(self, now_s: float) -> list[DeliveredMessage]:
        now = float(now_s)
        delivered = [item for item in self.messages if item.deliver_at_s <= now + 1.0e-9]
        self.messages = [item for item in self.messages if item.deliver_at_s > now + 1.0e-9]
        return delivered
