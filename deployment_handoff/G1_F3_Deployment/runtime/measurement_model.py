"""Hardware-independent causal measurement model for OBS-DR dry runs.

This module is deliberately NumPy-only.  It is the deployment-side companion
to the CUDA/Torch training layer in ``runtime.observation_domain_randomization``:
both operate on upstream world poses and derive velocity from delivered pose
history.  Neither accepts simulator velocity, contact, or a future sample.

The model is simulation/dry-run tooling, not a claim about measured sensor
accuracy.  Its values are the engineering assumptions in
``ASSUMED_SENSOR_ENVELOPE_V1.json``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


def wrap_angle(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


def _unwrap_delta(current: float, previous: float) -> float:
    return wrap_angle(float(current) - float(previous))


@dataclass(frozen=True)
class MeasurementProfile:
    name: str
    box_bias_xy_m: float
    box_bias_yaw_rad: float
    box_sigma_xy_m: tuple[float, float]
    box_sigma_yaw_rad: tuple[float, float]
    box_latency_s: tuple[float, float]
    box_latency_jitter_s: float
    box_dropout: tuple[float, float]
    box_burst_probability: float
    box_burst_duration_s: tuple[float, float]
    robot_bias_xy_m: float
    robot_bias_yaw_rad: float
    robot_sigma_xy_m: tuple[float, float]
    robot_sigma_yaw_rad: tuple[float, float]
    robot_latency_s: tuple[float, float]
    robot_latency_jitter_s: float
    robot_dropout: tuple[float, float]
    robot_burst_probability: float
    robot_burst_duration_s: tuple[float, float]
    timestamp_skew_s: float
    robot_drift_xy_m: float
    robot_drift_yaw_rad: float
    outlier_probability: float = 0.0
    outlier_xy_m: float = 0.0
    outlier_yaw_rad: float = 0.0

    @classmethod
    def c0(cls) -> "MeasurementProfile":
        z2 = (0.0, 0.0)
        return cls("C0", 0.0, 0.0, z2, z2, z2, 0.0, z2, 0.0, z2, 0.0, 0.0, z2, z2, z2, 0.0, z2, 0.0, z2, 0.0, 0.0, 0.0)

    @classmethod
    def c1(cls, scale: float = 1.0, name: str = "C1") -> "MeasurementProfile":
        s = float(scale)
        return cls(
            name, 0.020 * s, math.radians(1.5) * s,
            (0.003 * s, 0.010 * s), (math.radians(0.2) * s, math.radians(1.0) * s),
            (0.0, 0.080 * s), 0.010 * s, (0.0, 0.030 * s), 0.20 * s, (0.050 * s, 0.200 * s),
            0.015 * s, math.radians(1.0) * s,
            (0.002 * s, 0.008 * s), (math.radians(0.1) * s, math.radians(0.5) * s),
            (0.0, 0.060 * s), 0.010 * s, (0.0, 0.030 * s), 0.20 * s, (0.050 * s, 0.200 * s),
            0.020 * s, 0.020 * s, math.radians(1.0) * s,
        )

    @classmethod
    def c2(cls) -> "MeasurementProfile":
        z2 = (0.0, 0.0)
        return cls(
            "C2", 0.050, math.radians(4.0), z2, z2, (0.0, 0.20), 0.0, (0.0, 0.10), 0.35, (0.30, 0.50),
            0.040, math.radians(3.0), z2, z2, (0.0, 0.20), 0.0, (0.0, 0.10), 0.35, (0.30, 0.50),
            0.020, 0.0, 0.0, 0.10, 0.10, math.radians(8.0),
        )


@dataclass(frozen=True)
class MeasurementParameters:
    profile: str
    box_bias_xy_m: tuple[float, float]
    box_bias_yaw_rad: float
    box_sigma_xy_m: float
    box_sigma_yaw_rad: float
    box_latency_s: float
    box_dropout: float
    box_burst_enabled: bool
    box_burst_start_s: float
    box_burst_end_s: float
    robot_bias_xy_m: tuple[float, float]
    robot_bias_yaw_rad: float
    robot_sigma_xy_m: float
    robot_sigma_yaw_rad: float
    robot_latency_s: float
    robot_dropout: float
    robot_burst_enabled: bool
    robot_burst_start_s: float
    robot_burst_end_s: float
    timestamp_skew_s: float
    robot_drift_target_xy_m: tuple[float, float]
    robot_drift_target_yaw_rad: float

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["box_bias_xy_m"] = list(self.box_bias_xy_m)
        payload["robot_bias_xy_m"] = list(self.robot_bias_xy_m)
        payload["robot_drift_target_xy_m"] = list(self.robot_drift_target_xy_m)
        return payload


@dataclass(frozen=True)
class MeasurementState:
    box_xy_m: np.ndarray
    box_yaw_rad: float
    box_velocity_world_mps: np.ndarray
    box_yaw_rate_radps: float
    robot_xy_m: np.ndarray
    robot_yaw_rad: float
    robot_velocity_world_mps: np.ndarray
    robot_yaw_rate_radps: float
    box_valid: bool
    robot_valid: bool
    box_age_s: float
    robot_age_s: float
    box_new_packet: bool
    robot_new_packet: bool


@dataclass
class _Packet:
    capture_stamp_s: float
    delivery_stamp_s: float
    xy_m: np.ndarray
    yaw_rad: float
    valid: bool


class CausalMeasurementModel:
    """Causal packet simulator for one deployment observation stream."""

    def __init__(self, profile: MeasurementProfile, *, seed: int, max_age_s: float = 0.25, max_extrapolation_s: float = 0.15):
        self.profile = profile
        self.seed = int(seed)
        self.max_age_s = float(max_age_s)
        self.max_extrapolation_s = float(max_extrapolation_s)
        if self.max_age_s <= 0.0 or self.max_extrapolation_s < 0.0:
            raise ValueError("invalid causal estimator horizons")
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self) -> None:
        p = self.profile
        self.rng = np.random.default_rng(self.seed)
        self.parameters = MeasurementParameters(
            p.name,
            tuple(self.rng.uniform(-p.box_bias_xy_m, p.box_bias_xy_m, 2).tolist()),
            float(self.rng.uniform(-p.box_bias_yaw_rad, p.box_bias_yaw_rad)),
            float(self.rng.uniform(*p.box_sigma_xy_m)), float(self.rng.uniform(*p.box_sigma_yaw_rad)),
            float(self.rng.uniform(*p.box_latency_s)), float(self.rng.uniform(*p.box_dropout)),
            bool(self.rng.random() < p.box_burst_probability), 0.0, 0.0,
            tuple(self.rng.uniform(-p.robot_bias_xy_m, p.robot_bias_xy_m, 2).tolist()),
            float(self.rng.uniform(-p.robot_bias_yaw_rad, p.robot_bias_yaw_rad)),
            float(self.rng.uniform(*p.robot_sigma_xy_m)), float(self.rng.uniform(*p.robot_sigma_yaw_rad)),
            float(self.rng.uniform(*p.robot_latency_s)), float(self.rng.uniform(*p.robot_dropout)),
            bool(self.rng.random() < p.robot_burst_probability), 0.0, 0.0,
            float(self.rng.uniform(-p.timestamp_skew_s, p.timestamp_skew_s)),
            tuple(self.rng.uniform(-p.robot_drift_xy_m, p.robot_drift_xy_m, 2).tolist()),
            float(self.rng.uniform(-p.robot_drift_yaw_rad, p.robot_drift_yaw_rad)),
        )
        # A single burst window per stream is sampled once per episode.  The
        # first 0.35 s remains available for causal history initialization.
        start = float(self.rng.uniform(0.35, 2.0))
        duration = float(self.rng.uniform(*p.box_burst_duration_s))
        self.parameters = MeasurementParameters(**{**self.parameters.as_dict(), "box_burst_start_s": start, "box_burst_end_s": start + duration})
        start = float(self.rng.uniform(0.35, 2.0))
        duration = float(self.rng.uniform(*p.robot_burst_duration_s))
        self.parameters = MeasurementParameters(**{**self.parameters.as_dict(), "robot_burst_start_s": start, "robot_burst_end_s": start + duration})
        self.clock_s = -math.inf
        self._packets: dict[str, list[_Packet]] = {"box": [], "robot": []}
        self._last: dict[str, tuple[np.ndarray, float, float] | None] = {"box": None, "robot": None}
        self._previous: dict[str, tuple[np.ndarray, float, float] | None] = {"box": None, "robot": None}
        self._velocity = {"box": np.zeros(2, dtype=np.float64), "robot": np.zeros(2, dtype=np.float64)}
        self._yaw_rate = {"box": 0.0, "robot": 0.0}

    def _stream_parameter(self, kind: str, key: str) -> Any:
        return getattr(self.parameters, f"{kind}_{key}")

    def _packet(self, kind: str, now_s: float, xy_m: np.ndarray, yaw_rad: float) -> _Packet:
        p = self.profile
        xy = np.asarray(xy_m, dtype=np.float64).reshape(2).copy()
        yaw = float(yaw_rad)
        bias_xy = np.asarray(self._stream_parameter(kind, "bias_xy_m"), dtype=np.float64)
        bias_yaw = float(self._stream_parameter(kind, "bias_yaw_rad"))
        sigma_xy = float(self._stream_parameter(kind, "sigma_xy_m"))
        sigma_yaw = float(self._stream_parameter(kind, "sigma_yaw_rad"))
        if kind == "robot":
            fade = min(max(float(now_s) / 2.0, 0.0), 1.0)
            drift_xy = np.asarray(self.parameters.robot_drift_target_xy_m) * fade
            drift_yaw = self.parameters.robot_drift_target_yaw_rad * fade
        else:
            drift_xy = np.zeros(2); drift_yaw = 0.0
        xy += bias_xy + drift_xy + self.rng.normal(0.0, sigma_xy, 2)
        yaw += bias_yaw + drift_yaw + float(self.rng.normal(0.0, sigma_yaw))
        if p.outlier_probability > 0.0 and self.rng.random() < p.outlier_probability:
            xy += self.rng.normal(0.0, p.outlier_xy_m, 2)
            yaw += float(self.rng.normal(0.0, p.outlier_yaw_rad))
        burst_start = float(self._stream_parameter(kind, "burst_start_s"))
        burst_end = float(self._stream_parameter(kind, "burst_end_s"))
        in_burst = bool(self._stream_parameter(kind, "burst_enabled") and burst_start <= now_s <= burst_end)
        dropped = in_burst or bool(self.rng.random() < self._stream_parameter(kind, "dropout"))
        skew = self.parameters.timestamp_skew_s if kind == "box" else 0.0
        capture = float(now_s + skew)
        latency = float(self._stream_parameter(kind, "latency_s"))
        jitter_bound = p.box_latency_jitter_s if kind == "box" else p.robot_latency_jitter_s
        delivery = float(now_s + latency + self.rng.uniform(-jitter_bound, jitter_bound))
        return _Packet(capture, delivery, xy, wrap_angle(yaw), not dropped)

    def _deliver(self, kind: str, now_s: float) -> tuple[np.ndarray, float, bool, float, bool]:
        packets = self._packets[kind]
        eligible = [packet for packet in packets if packet.valid and packet.delivery_stamp_s <= now_s + 1e-9]
        new_packet = False
        if eligible:
            packet = max(eligible, key=lambda item: item.capture_stamp_s)
            previous = self._last[kind]
            if previous is None or packet.capture_stamp_s > previous[2] + 1e-9:
                self._previous[kind] = previous
                self._last[kind] = (packet.xy_m.copy(), packet.yaw_rad, packet.capture_stamp_s)
                new_packet = True
                if previous is not None:
                    dt = packet.capture_stamp_s - previous[2]
                    if 1e-3 <= dt <= 0.20:
                        self._velocity[kind] = (packet.xy_m - previous[0]) / dt
                        self._yaw_rate[kind] = _unwrap_delta(packet.yaw_rad, previous[1]) / dt
                    else:
                        self._velocity[kind].fill(0.0); self._yaw_rate[kind] = 0.0
        last = self._last[kind]
        if last is None:
            return np.zeros(2), 0.0, False, math.inf, False
        age = max(float(now_s - last[2]), 0.0)
        if kind == "box":
            horizon = min(age, self.max_extrapolation_s)
            xy = last[0] + self._velocity[kind] * horizon
            yaw = wrap_angle(last[1] + self._yaw_rate[kind] * horizon)
        else:
            xy, yaw = last[0].copy(), last[1]
        valid = age <= self.max_age_s
        return xy, yaw, bool(valid), age, new_packet

    def step(self, *, now_s: float, box_xy_m: Any, box_yaw_rad: float, robot_xy_m: Any, robot_yaw_rad: float) -> MeasurementState:
        now = float(now_s)
        if not np.isfinite(now) or (np.isfinite(self.clock_s) and now <= self.clock_s):
            raise ValueError("measurement time must be finite and strictly increasing")
        self.clock_s = now
        self._packets["box"].append(self._packet("box", now, np.asarray(box_xy_m), box_yaw_rad))
        self._packets["robot"].append(self._packet("robot", now, np.asarray(robot_xy_m), robot_yaw_rad))
        for kind in ("box", "robot"):
            self._packets[kind] = self._packets[kind][-32:]
        box_xy, box_yaw, box_valid, box_age, box_new = self._deliver("box", now)
        robot_xy, robot_yaw, robot_valid, robot_age, robot_new = self._deliver("robot", now)
        return MeasurementState(
            box_xy.astype(np.float64), float(box_yaw), self._velocity["box"].copy(), float(self._yaw_rate["box"]),
            robot_xy.astype(np.float64), float(robot_yaw), self._velocity["robot"].copy(), float(self._yaw_rate["robot"]),
            box_valid, robot_valid, float(box_age), float(robot_age), bool(box_new), bool(robot_new),
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "profile": self.profile.name,
            "parameters": self.parameters.as_dict(),
            "velocity_source": "causal_finite_difference_of_delivered_pose_packets",
            "future_interpolation": False,
            "ground_truth_velocity_input": False,
            "ground_truth_contact_input": False,
            "contact_deployment_value": [0.0, 0.0, 0.0, 0.0],
            "max_age_s": self.max_age_s,
            "max_extrapolation_s": self.max_extrapolation_s,
        }


def deployment_zero_contact() -> dict[str, float]:
    return {"left_contact": 0.0, "right_contact": 0.0, "left_force_norm": 0.0, "right_force_norm": 0.0}
