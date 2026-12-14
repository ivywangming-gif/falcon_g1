"""Causal, timestamp-aware planar twist estimation from pose."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def wrap_angle(angle: float) -> float:
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def unwrap_near(angle: float, previous_unwrapped: float) -> float:
    return float(previous_unwrapped + wrap_angle(float(angle) - previous_unwrapped))


@dataclass(frozen=True)
class TwistEstimate:
    vx_mps: float
    vy_mps: float
    yaw_rate_radps: float
    timestamp_s: float
    valid: bool
    reason: str


@dataclass(frozen=True)
class TwistEstimatorConfig:
    min_dt_s: float = 0.001
    max_dt_s: float = 0.20
    max_linear_speed_mps: float = 5.0
    max_yaw_rate_radps: float = 8.0
    lowpass_alpha: float = 1.0


class CausalTwistEstimator:
    """Finite-difference estimator with reset-on-gap and optional low-pass.

    ``lowpass_alpha=1`` is the default so no unvalidated aggressive filter is
    introduced before the actual tracker latency/noise is measured.
    """

    def __init__(self, config: TwistEstimatorConfig | None = None):
        self.config = config or TwistEstimatorConfig()
        if not 0.0 < self.config.lowpass_alpha <= 1.0:
            raise ValueError("lowpass_alpha must be in (0,1]")
        self.reset()

    def reset(self) -> None:
        self._previous: tuple[float, float, float, float] | None = None
        self._filtered = np.zeros(3, dtype=np.float64)

    def update(self, timestamp_s: float, x_m: float, y_m: float, yaw_rad: float) -> TwistEstimate:
        values = np.asarray((timestamp_s, x_m, y_m, yaw_rad), dtype=np.float64)
        if not np.isfinite(values).all():
            self.reset()
            return TwistEstimate(0.0, 0.0, 0.0, float(timestamp_s), False, "NONFINITE_POSE")
        current = (float(timestamp_s), float(x_m), float(y_m), float(yaw_rad))
        if self._previous is None:
            self._previous = (current[0], current[1], current[2], current[3])
            return TwistEstimate(0.0, 0.0, 0.0, current[0], False, "INITIALIZE")
        previous = self._previous
        dt = current[0] - previous[0]
        if not self.config.min_dt_s <= dt <= self.config.max_dt_s:
            self._previous = current
            self._filtered.fill(0.0)
            return TwistEstimate(0.0, 0.0, 0.0, current[0], False, "BAD_DT_RESET")
        yaw = unwrap_near(current[3], previous[3])
        raw = np.asarray(((current[1] - previous[1]) / dt, (current[2] - previous[2]) / dt, (yaw - previous[3]) / dt), dtype=np.float64)
        self._previous = (current[0], current[1], current[2], yaw)
        if np.linalg.norm(raw[:2]) > self.config.max_linear_speed_mps or abs(raw[2]) > self.config.max_yaw_rate_radps:
            self._filtered.fill(0.0)
            return TwistEstimate(0.0, 0.0, 0.0, current[0], False, "OUTLIER_RESET")
        alpha = self.config.lowpass_alpha
        self._filtered = alpha * raw + (1.0 - alpha) * self._filtered
        if not np.isfinite(self._filtered).all():
            self._filtered.fill(0.0)
            return TwistEstimate(0.0, 0.0, 0.0, current[0], False, "NONFINITE_ESTIMATE")
        return TwistEstimate(float(self._filtered[0]), float(self._filtered[1]), float(self._filtered[2]), current[0], True, "OK")
