"""Frame-safe rigid transforms for sensor and box geometric-center data.

The convention is explicit: the conventional ``T_AB`` maps coordinates from
frame B into frame A.  ``Transform(frame_from=B, frame_to=A)`` implements that
mapping.  A Pose3 is the pose of a frame expressed in WORLD (its
rotation maps local coordinates into WORLD).  The marker calibration is
stored as MARKER -> BOX_GEOMETRIC_CENTER; therefore the raw WORLD marker pose
is composed with that transform to obtain the world geometric-center pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _finite_vector(value, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(size)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def normalize_quaternion_xyzw(quaternion) -> np.ndarray:
    q = _finite_vector(quaternion, 4, "quaternion_xyzw")
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-12:
        raise ValueError("quaternion norm must be positive")
    return q / norm


def quaternion_xyzw_to_rotation(quaternion) -> np.ndarray:
    x, y, z, w = normalize_quaternion_xyzw(quaternion)
    return np.asarray((
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    ), dtype=np.float64)


def rotation_to_quaternion_xyzw(rotation) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(r).all():
        raise ValueError("rotation must be finite")
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.asarray(((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s))
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.asarray((0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s))
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.asarray(((r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s))
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.asarray(((r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s))
    return normalize_quaternion_xyzw(q)


@dataclass(frozen=True)
class Transform:
    frame_from: str
    frame_to: str
    translation_m: np.ndarray
    quaternion_xyzw: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "translation_m", _finite_vector(self.translation_m, 3, "translation_m"))
        object.__setattr__(self, "quaternion_xyzw", normalize_quaternion_xyzw(self.quaternion_xyzw))

    @property
    def rotation(self) -> np.ndarray:
        return quaternion_xyzw_to_rotation(self.quaternion_xyzw)

    def apply_point(self, point_from) -> np.ndarray:
        return self.rotation @ _finite_vector(point_from, 3, "point_from") + self.translation_m

    def inverse(self) -> "Transform":
        rotation = self.rotation.T
        return Transform(self.frame_to, self.frame_from, -rotation @ self.translation_m, rotation_to_quaternion_xyzw(rotation))


@dataclass(frozen=True)
class Pose3:
    position_m: np.ndarray
    quaternion_xyzw: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_m", _finite_vector(self.position_m, 3, "position_m"))
        object.__setattr__(self, "quaternion_xyzw", normalize_quaternion_xyzw(self.quaternion_xyzw))


def compose_pose_with_transform(pose_world_from: Pose3, transform_from_to: Transform) -> Pose3:
    """Compose a world pose with a coordinate transform from ``from`` to ``to``."""
    if transform_from_to.frame_from == "":
        raise ValueError("transform frame_from is required")
    pose_rotation = quaternion_xyzw_to_rotation(pose_world_from.quaternion_xyzw)
    result_rotation = pose_rotation @ transform_from_to.rotation
    result_position = pose_world_from.position_m + pose_rotation @ transform_from_to.translation_m
    return Pose3(result_position, rotation_to_quaternion_xyzw(result_rotation))


def sensor_pose_to_world_pose(sensor_pose: Pose3, sensor_to_world: Transform) -> Pose3:
    """Apply a configured SENSOR -> WORLD transform to a sensor-frame pose."""
    if sensor_to_world.frame_to != "WORLD":
        raise ValueError("sensor_to_world must terminate at WORLD")
    rotation = sensor_to_world.rotation
    sensor_pose_rotation = quaternion_xyzw_to_rotation(sensor_pose.quaternion_xyzw)
    return Pose3(rotation @ sensor_pose.position_m + sensor_to_world.translation_m, rotation_to_quaternion_xyzw(rotation @ sensor_pose_rotation))


def marker_pose_to_box_center_pose(world_marker_pose: Pose3, marker_to_box_center: Transform) -> Pose3:
    """Convert a WORLD marker pose to WORLD BOX_GEOMETRIC_CENTER pose."""
    if marker_to_box_center.frame_from != "MARKER" or marker_to_box_center.frame_to != "BOX_GEOMETRIC_CENTER":
        raise ValueError("marker calibration must map MARKER to BOX_GEOMETRIC_CENTER")
    # The calibration is a marker-frame pose of the box-center frame.  It is
    # therefore composed directly with the measured world marker pose.
    return compose_pose_with_transform(world_marker_pose, marker_to_box_center)


def yaw_from_quaternion_xyzw(quaternion) -> float:
    x, y, z, w = normalize_quaternion_xyzw(quaternion)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def se2_from_pose(pose: Pose3, *, timestamp_s: float, sequence: int, confidence: float = 1.0, valid: bool = True, source: str = "") -> dict:
    return {
        "center_world_x_m": float(pose.position_m[0]),
        "center_world_y_m": float(pose.position_m[1]),
        "yaw_rad": yaw_from_quaternion_xyzw(pose.quaternion_xyzw),
        "timestamp_s": float(timestamp_s),
        "sequence": int(sequence),
        "confidence": float(confidence),
        "valid": bool(valid),
        "source": str(source),
    }


def marker_pose_to_box_state(world_marker_pose: Pose3, marker_to_box_center: Transform, *, timestamp_s: float, sequence: int, velocity_world_mps=(0.0, 0.0), yaw_rate_radps: float = 0.0, confidence: float = 1.0, valid: bool = True, source: str = ""):
    """Complete raw WORLD-marker-pose -> semantic BoxState conversion."""
    from .state_input import BoxState
    pose = marker_pose_to_box_center_pose(world_marker_pose, marker_to_box_center)
    velocity = _finite_vector((velocity_world_mps[0], velocity_world_mps[1]), 2, "velocity_world_mps")
    if not np.isfinite((yaw_rate_radps, confidence)).all() or not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("yaw rate and confidence must be finite; confidence must be in [0,1]")
    return BoxState(float(pose.position_m[0]), float(pose.position_m[1]), yaw_from_quaternion_xyzw(pose.quaternion_xyzw), (float(velocity[0]), float(velocity[1])), float(yaw_rate_radps), float(timestamp_s), int(sequence), float(confidence), bool(valid), str(source))
