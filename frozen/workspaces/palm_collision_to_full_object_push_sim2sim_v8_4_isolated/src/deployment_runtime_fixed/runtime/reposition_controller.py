"""Robot-only P-control executor for validated reposition semantics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .ppo_actor import HighLevelCommandLimiter


def wrap_angle(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class RepositionConfig:
    settle_box_speed_mps: float = 0.025
    settle_box_yaw_rate_radps: float = 0.05
    settle_command_norm: float = 0.025
    settle_dwell_samples: int = 5
    withdraw_extension_m: float = 0.30
    lookahead_waypoints: int = 6
    waypoint_reached_m: float = 0.12
    align_distance_m: float = 0.08
    align_yaw_rad: float = math.radians(6.0)
    pre_attach_clearance_m: float = 0.16
    pre_attach_tangent_tolerance_m: float = 0.06
    pre_attach_yaw_rad: float = math.radians(6.0)
    pre_attach_stable_samples: int = 3
    engage_inward_m: float = 0.05
    engage_centerline_tangent_m: float = 0.08
    engage_centerline_normal_m: float = 0.15
    engage_yaw_rad: float = math.radians(12.0)
    reattach_progress_m: float = 0.01
    box_contact_threshold_n: float = 1.0


def body_command(root_xy: Sequence[float], root_yaw: float, target_xy: Sequence[float], target_yaw: float) -> np.ndarray:
    error = np.asarray(target_xy, dtype=np.float64) - np.asarray(root_xy, dtype=np.float64)
    c, s = math.cos(float(root_yaw)), math.sin(float(root_yaw))
    body = np.asarray((c * error[0] + s * error[1], -s * error[0] + c * error[1]))
    distance = float(np.linalg.norm(error)); yaw_error = wrap_angle(float(target_yaw) - float(root_yaw))
    if distance <= 0.055 and abs(yaw_error) <= math.radians(2.0):
        return np.zeros(3, dtype=np.float32)
    command = np.clip(np.asarray((1.35 * body[0], 1.35 * body[1], 2.0 * yaw_error)), (-0.36, -0.12, -0.30), (0.36, 0.12, 0.30))
    if abs(body[0]) > 0.08 and 0.0 < abs(command[0]) < 0.24: command[0] = math.copysign(0.24, command[0])
    if abs(body[1]) > 0.06 and 0.0 < abs(command[1]) < 0.08: command[1] = math.copysign(0.08, command[1])
    if abs(yaw_error) > math.radians(8.0) and 0.0 < abs(command[2]) < 0.12: command[2] = math.copysign(0.12, command[2])
    return command.astype(np.float32)


def face_outward_world(face: str, box_yaw: float) -> np.ndarray:
    local = {"rear": (-1.0, 0.0), "front": (1.0, 0.0), "right": (0.0, -1.0), "left": (0.0, 1.0)}[str(face)]
    c, s = math.cos(float(box_yaw)), math.sin(float(box_yaw))
    return np.asarray((c * local[0] - s * local[1], s * local[0] + c * local[1]), dtype=np.float64)


class RepositionExecutor:
    """Phaseful executor; it never calls PPO for reposition commands."""

    PHASES = ("SETTLE", "RELEASE", "REPOSITION", "PRE_ATTACH", "ENGAGE")

    def __init__(self, config: RepositionConfig | None = None):
        self.config = config or RepositionConfig()
        self.phase = "SETTLE"
        self.release_stage = "WITHDRAW"
        self.limiter = HighLevelCommandLimiter()
        self.route = np.empty((0, 2), dtype=np.float64)
        self.route_index = 0
        self.target_face = "rear"
        self.preattach_count = 0
        self.settle_count = 0

    def begin(self, route_xy: np.ndarray, source_face: str, target_face: str) -> None:
        route = np.asarray(route_xy, dtype=np.float64)
        if route.ndim != 2 or route.shape[1] != 2 or len(route) < 1 or not np.isfinite(route).all():
            raise ValueError("reposition route must be finite shape (N,2)")
        self.route = route; self.route_index = 0; self.target_face = str(target_face); self.phase = "SETTLE"; self.release_stage = "WITHDRAW"; self.preattach_count = 0; self.settle_count = 0
        self.source_face = str(source_face)

    def step(self, *, robot_xy: Sequence[float], robot_yaw: float, box_speed_mps: float, box_yaw_rate_radps: float, command: Sequence[float], robot_box_contact_max_n: float, target_xy: Sequence[float] | None = None, target_yaw: float | None = None, template_error: dict[str, float] | None = None, engage_progress_m: float = 0.0) -> tuple[np.ndarray, str, dict]:
        c = self.config
        root = np.asarray(robot_xy, dtype=np.float64)
        if self.phase == "SETTLE":
            settled = float(box_speed_mps) < c.settle_box_speed_mps and abs(float(box_yaw_rate_radps)) < c.settle_box_yaw_rate_radps and np.linalg.norm(command) < c.settle_command_norm and float(robot_box_contact_max_n) <= c.box_contact_threshold_n
            self.settle_count = self.settle_count + 1 if settled else 0
            if self.settle_count >= c.settle_dwell_samples: self.phase = "RELEASE"
            return self._limited(np.zeros(3), False), self.phase, {"settle_count": self.settle_count}
        if self.phase == "RELEASE":
            if target_xy is None or target_yaw is None: raise ValueError("RELEASE requires a staging target")
            out = body_command(root, robot_yaw, target_xy, target_yaw)
            distance = np.linalg.norm(root - np.asarray(target_xy)); yaw_error = abs(wrap_angle(robot_yaw - target_yaw))
            if self.release_stage == "WITHDRAW" and distance <= c.align_distance_m: self.release_stage = "ALIGN_ROUTE"
            elif self.release_stage == "ALIGN_ROUTE" and yaw_error <= c.align_yaw_rad: self.release_stage = "JOIN_ROUTE"
            elif self.release_stage == "JOIN_ROUTE" and distance <= c.align_distance_m and float(robot_box_contact_max_n) <= c.box_contact_threshold_n: self.phase = "REPOSITION"
            return self._limited(out, False), self.phase, {"release_stage": self.release_stage}
        if self.phase == "REPOSITION":
            if float(robot_box_contact_max_n) > c.box_contact_threshold_n: raise RuntimeError("REPOSITION_BOX_CONTACT")
            nearest = int(np.argmin(np.linalg.norm(self.route - root[None, :], axis=1))); self.route_index = max(self.route_index, nearest)
            target_index = min(self.route_index + c.lookahead_waypoints, len(self.route) - 1); target = self.route[target_index]
            direction = self.route[min(target_index + 1, len(self.route) - 1)] - self.route[max(0, target_index - 1)]
            yaw = math.atan2(float(direction[1]), float(direction[0])) if np.linalg.norm(direction) > 1.0e-8 else float(robot_yaw)
            out = body_command(root, robot_yaw, target, yaw)
            if self.route_index >= len(self.route) - c.lookahead_waypoints or np.linalg.norm(root - self.route[-1]) < c.waypoint_reached_m: self.phase = "PRE_ATTACH"; self.preattach_count = 0
            return self._limited(out, False), self.phase, {"route_index": self.route_index, "target_index": target_index}
        if self.phase == "PRE_ATTACH":
            if float(robot_box_contact_max_n) > c.box_contact_threshold_n: raise RuntimeError("PRE_ATTACH_BOX_CONTACT")
            if target_xy is None or target_yaw is None or template_error is None: raise ValueError("PRE_ATTACH target and template error required")
            aligned = np.linalg.norm(root - np.asarray(target_xy)) < c.align_distance_m and abs(wrap_angle(robot_yaw - target_yaw)) < c.pre_attach_yaw_rad and abs(float(template_error["tangent_error_m"])) < c.pre_attach_tangent_tolerance_m
            self.preattach_count = self.preattach_count + 1 if aligned else 0
            if self.preattach_count >= c.pre_attach_stable_samples: self.phase = "ENGAGE"
            return self._limited(body_command(root, robot_yaw, target_xy, target_yaw), False), self.phase, {"preattach_count": self.preattach_count}
        if self.phase == "ENGAGE":
            if target_xy is None or target_yaw is None or template_error is None: raise ValueError("ENGAGE target and template error required")
            if float(engage_progress_m) >= c.reattach_progress_m and abs(float(template_error["tangent_error_m"])) <= c.engage_centerline_tangent_m and abs(float(template_error["normal_error_m"])) <= c.engage_centerline_normal_m and abs(float(template_error["yaw_error_rad"])) <= c.engage_yaw_rad:
                self.phase = "PUSH"
            return self._limited(body_command(root, robot_yaw, target_xy, target_yaw), False), self.phase, {"engage_progress_m": float(engage_progress_m)}
        return self._limited(np.zeros(3), False), self.phase, {}

    def _limited(self, command: Sequence[float], push: bool) -> np.ndarray:
        return self.limiter.apply(np.asarray(command, dtype=np.float32), push=push).effective
