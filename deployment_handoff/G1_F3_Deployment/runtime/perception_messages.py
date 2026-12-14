"""Hardware-neutral messages consumed by the perception deployment graph.

The core runtime deliberately accepts semantic messages rather than ROS or
Unitree objects.  Adapters may populate these messages, but the estimator and
actor runner cannot see simulator ground truth, contact tensors, or future
samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .transforms import Pose3


def _finite(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(shape)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _check_time(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative seconds value")
    return result


@dataclass(frozen=True)
class BoxPoseSample:
    """A timestamped pose of the box *geometric center* in WORLD."""

    capture_stamp_s: float
    receive_stamp_s: float
    frame_id: str
    object_id: str
    source_id: str
    pose_world: Pose3
    valid: bool = True
    sequence: int = 0
    quality: float = 1.0
    covariance: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "capture_stamp_s", _check_time(self.capture_stamp_s, "capture_stamp_s"))
        object.__setattr__(self, "receive_stamp_s", _check_time(self.receive_stamp_s, "receive_stamp_s"))
        if self.receive_stamp_s < self.capture_stamp_s:
            raise ValueError("receive_stamp_s cannot precede capture_stamp_s")
        if not self.frame_id or not self.object_id or not self.source_id:
            raise ValueError("frame_id, object_id, and source_id are required")
        quality = float(self.quality)
        if not np.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError("quality must be in [0,1]")
        if self.covariance is not None:
            covariance = _finite(self.covariance, (6, 6), "covariance")
            object.__setattr__(self, "covariance", covariance)


@dataclass(frozen=True)
class RobotStateSample:
    """Root/pelvis localization plus optional odometry/IMU state."""

    stamp_s: float
    receive_stamp_s: float
    frame_id: str
    child_frame_id: str
    pose_world_root: Pose3
    twist_world_mps: np.ndarray | None = None
    twist_body_mps: np.ndarray | None = None
    yaw_rate_body_radps: float | None = None
    gravity_body: np.ndarray | None = None
    valid: bool = True
    sequence: int = 0
    quality: float = 1.0
    source_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "stamp_s", _check_time(self.stamp_s, "stamp_s"))
        object.__setattr__(self, "receive_stamp_s", _check_time(self.receive_stamp_s, "receive_stamp_s"))
        if self.receive_stamp_s < self.stamp_s:
            raise ValueError("receive_stamp_s cannot precede stamp_s")
        if not self.frame_id or not self.child_frame_id:
            raise ValueError("frame_id and child_frame_id are required")
        quality = float(self.quality)
        if not np.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError("quality must be in [0,1]")
        for name, value, shape in (
            ("twist_world_mps", self.twist_world_mps, (3,)),
            ("twist_body_mps", self.twist_body_mps, (3,)),
            ("gravity_body", self.gravity_body, (3,)),
        ):
            if value is not None:
                object.__setattr__(self, name, _finite(value, shape, name))
        if self.yaw_rate_body_radps is not None and not np.isfinite(float(self.yaw_rate_body_radps)):
            raise ValueError("yaw_rate_body_radps must be finite")


@dataclass(frozen=True)
class PlannerReference:
    """Continuous P1 reference at a 10-Hz planner/actor tick."""

    timestamp_s: float
    face: str
    start_box_se2: np.ndarray
    length_m: float
    curvature_m_inv: float
    interaction_template_xy_m: np.ndarray
    interaction_template_yaw_rad: float
    edge_id: str = ""
    phase: str = "PUSH"
    progress_hint_m: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_s", _check_time(self.timestamp_s, "timestamp_s"))
        if self.face not in {"rear", "front", "right", "left"}:
            raise ValueError(f"unsupported interaction face: {self.face}")
        object.__setattr__(self, "start_box_se2", _finite(self.start_box_se2, (3,), "start_box_se2"))
        object.__setattr__(self, "interaction_template_xy_m", _finite(self.interaction_template_xy_m, (2,), "interaction_template_xy_m"))
        if not np.isfinite((self.length_m, self.curvature_m_inv, self.interaction_template_yaw_rad)).all() or float(self.length_m) <= 0.0:
            raise ValueError("reference length/curvature/yaw must be finite and length positive")
        if self.progress_hint_m is not None and not np.isfinite(float(self.progress_hint_m)):
            raise ValueError("progress_hint_m must be finite")

    def as_mapping(self) -> Mapping[str, object]:
        return {
            "timestamp_s": self.timestamp_s,
            "face": self.face,
            "start_box_se2": self.start_box_se2.tolist(),
            "length_m": float(self.length_m),
            "curvature_m_inv": float(self.curvature_m_inv),
            "edge_id": self.edge_id,
            "phase": self.phase,
        }

