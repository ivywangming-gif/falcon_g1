"""Exact 32-D General-SE2 observation builder for real-world interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np


def wrap_angle(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class RobotPlanarState:
    world_xy_m: np.ndarray
    yaw_rad: float
    velocity_body_mps: np.ndarray
    yaw_rate_radps: float
    gravity_body: np.ndarray
    timestamp_s: float


@dataclass(frozen=True)
class BoxPlanarState:
    center_world_xy_m: np.ndarray
    yaw_rad: float
    velocity_world_mps: np.ndarray
    yaw_rate_radps: float
    timestamp_s: float


@dataclass(frozen=True)
class PushReference:
    start_box_se2: np.ndarray
    length_m: float
    curvature_m_inv: float
    face: str
    robot_box_template_xy_m: np.ndarray
    robot_box_template_yaw_rad: float


class GeneralObservationBuilder:
    """Maintains only the validated observation histories.

    History is oldest-to-newest and is not reset at 0.35/0.70-m planner
    nodes.  Reset is explicit for INITIALIZE/HOLD only.
    """

    FIELD_ORDER = (
        "e_parallel_m", "e_cross_m", "e_theta_sin", "e_theta_cos",
        "box_v_parallel_mps", "box_v_cross_mps", "box_yaw_rate_radps",
        "robot_box_normal_error_m", "robot_box_tangent_error_m",
        "robot_box_relative_yaw_sin", "robot_box_relative_yaw_cos",
        "root_vx_mps", "root_vy_mps", "root_wz_radps", "gravity_x",
        "gravity_y", "gravity_z", "left_contact", "right_contact",
        "left_force_norm", "right_force_norm", "previous_residual_vx",
        "previous_residual_vy", "previous_residual_wz", "gait_phase_sin",
        "gait_phase_cos", "remaining_reference_m", "reference_curvature_m_inv",
        "face_rear", "face_front", "face_right", "face_left",
    )

    def __init__(self):
        self.history = np.zeros((10, 32), dtype=np.float32)
        self.previous_residual = np.zeros(3, dtype=np.float32)
        self.previous_sigma = 0.0
        self.reference: PushReference | None = None

    def reset(self) -> None:
        self.history.fill(0.0)
        self.previous_residual.fill(0.0)
        self.previous_sigma = 0.0
        self.reference = None

    def set_reference(self, reference: PushReference, box: BoxPlanarState) -> None:
        self.reference = reference
        tangent = self._tangent_at(0.0)
        delta = np.asarray(box.center_world_xy_m, dtype=np.float64) - reference.start_box_se2[:2]
        self.previous_sigma = float(np.clip(np.dot(delta, tangent), 0.0, reference.length_m))

    def update_previous_residual(self, raw_action: np.ndarray) -> None:
        value = np.asarray(raw_action, dtype=np.float32).reshape(3)
        if not np.isfinite(value).all():
            raise ValueError("previous residual must be finite")
        self.previous_residual = value.copy()

    def _tangent_at(self, s_m: float) -> np.ndarray:
        assert self.reference is not None
        k = float(self.reference.curvature_m_inv)
        yaw0 = float(self.reference.start_box_se2[2])
        yaw = yaw0 + k * float(s_m)
        return np.asarray((math.cos(yaw), math.sin(yaw)), dtype=np.float64)

    def _reference_projection(self, box: BoxPlanarState) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray]:
        assert self.reference is not None
        ref = self.reference
        p = np.asarray(box.center_world_xy_m, dtype=np.float64)
        start = np.asarray(ref.start_box_se2[:2], dtype=np.float64)
        k = float(ref.curvature_m_inv)
        yaw0 = float(ref.start_box_se2[2])
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        d = p - start
        local = np.asarray((c0 * d[0] + s0 * d[1], -s0 * d[0] + c0 * d[1]))
        if abs(k) <= 1.0e-8:
            tangent0 = np.asarray((math.cos(yaw0), math.sin(yaw0)))
            raw_s = float(np.dot(d, tangent0))
        else:
            grid_s = np.linspace(0.0, ref.length_m, 65, dtype=np.float64)
            grid_x = np.sin(abs(k) * grid_s) / abs(k)
            grid_y = np.sign(k) * (1.0 - np.cos(abs(k) * grid_s)) / abs(k)
            grid = start[None, :] + np.column_stack((c0 * grid_x - s0 * grid_y, s0 * grid_x + c0 * grid_y))
            raw_s = float(grid_s[np.argmin(np.sum((grid - p[None, :]) ** 2, axis=1))])
        sigma = float(np.clip(max(raw_s, self.previous_sigma), 0.0, ref.length_m))
        self.previous_sigma = sigma
        yaw = yaw0 + k * sigma
        if abs(k) <= 1.0e-8:
            ref_xy = start + self._tangent_at(0.0) * sigma
        else:
            lx = math.sin(abs(k) * sigma) / abs(k)
            ly = math.copysign(1.0, k) * (1.0 - math.cos(abs(k) * sigma)) / abs(k)
            ref_xy = start + np.asarray((c0 * lx - s0 * ly, s0 * lx + c0 * ly))
        tangent = np.asarray((math.cos(yaw), math.sin(yaw)), dtype=np.float64)
        normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
        error = p - ref_xy
        return sigma, ref_xy, yaw, tangent, normal

    def build_frame(
        self,
        robot: RobotPlanarState,
        box: BoxPlanarState,
        *,
        gait_phase_fraction: float,
        contact: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        if self.reference is None:
            raise RuntimeError("PPO reference is not configured")
        sigma, _, ref_yaw, tangent, normal = self._reference_projection(box)
        box_error = np.asarray(box.center_world_xy_m, dtype=np.float64) - (
            np.asarray(self.reference.start_box_se2[:2], dtype=np.float64)
        )
        # Recompute the reference-position error from the projected pose.
        k = float(self.reference.curvature_m_inv)
        if abs(k) <= 1.0e-8:
            ref_xy = np.asarray(self.reference.start_box_se2[:2], dtype=np.float64) + tangent * sigma
        else:
            yaw0 = float(self.reference.start_box_se2[2]); c0, s0 = math.cos(yaw0), math.sin(yaw0)
            lx = math.sin(abs(k) * sigma) / abs(k); ly = math.copysign(1.0, k) * (1.0 - math.cos(abs(k) * sigma)) / abs(k)
            ref_xy = np.asarray(self.reference.start_box_se2[:2]) + np.asarray((c0 * lx - s0 * ly, s0 * lx + c0 * ly))
        e = np.asarray(box.center_world_xy_m, dtype=np.float64) - ref_xy
        e_parallel, e_cross = float(np.dot(e, tangent)), float(np.dot(e, normal))
        e_theta = wrap_angle(float(box.yaw_rad) - ref_yaw)
        box_v = np.asarray(box.velocity_world_mps, dtype=np.float64)
        box_v_parallel, box_v_cross = float(np.dot(box_v, tangent)), float(np.dot(box_v, normal))

        yaw0 = float(self.reference.start_box_se2[2]); c0, s0 = math.cos(yaw0), math.sin(yaw0)
        rel_world = np.asarray(robot.world_xy_m, dtype=np.float64) - np.asarray(box.center_world_xy_m, dtype=np.float64)
        rel_x = c0 * rel_world[0] + s0 * rel_world[1]
        rel_y = -s0 * rel_world[0] + c0 * rel_world[1]
        rel_yaw = wrap_angle(float(robot.yaw_rad) - float(box.yaw_rad))
        rel_normal_error = rel_y - float(self.reference.robot_box_template_xy_m[1])
        rel_tangent_error = rel_x - float(self.reference.robot_box_template_xy_m[0])
        rel_yaw_error = wrap_angle(rel_yaw - float(self.reference.robot_box_template_yaw_rad))
        contact = contact or {}
        left_contact = float(contact.get("left_contact", 0.0))
        right_contact = float(contact.get("right_contact", 0.0))
        left_force = float(contact.get("left_force_norm", 0.0))
        right_force = float(contact.get("right_force_norm", 0.0))
        if not all(math.isfinite(x) for x in (left_contact, right_contact, left_force, right_force)):
            raise ValueError("contact compatibility values must be finite")
        face = np.asarray((self.reference.face == "rear", self.reference.face == "front", self.reference.face == "right", self.reference.face == "left"), dtype=np.float32)
        phase = 2.0 * math.pi * float(gait_phase_fraction)
        values = np.asarray((
            e_parallel, e_cross, math.sin(e_theta), math.cos(e_theta),
            box_v_parallel, box_v_cross, float(box.yaw_rate_radps),
            rel_normal_error, rel_tangent_error, math.sin(rel_yaw_error), math.cos(rel_yaw_error),
            float(robot.velocity_body_mps[0]), float(robot.velocity_body_mps[1]), float(robot.yaw_rate_radps),
            *np.asarray(robot.gravity_body, dtype=np.float64).reshape(3),
            left_contact, right_contact, left_force, right_force,
            *self.previous_residual, math.sin(phase), math.cos(phase),
            float(self.reference.length_m - sigma), float(self.reference.curvature_m_inv), *face,
        ), dtype=np.float32)
        if values.shape != (32,) or not np.isfinite(values).all():
            raise FloatingPointError("General-SE2 frame is not finite shape (32,)")
        self.history[:-1] = self.history[1:]
        self.history[-1] = values
        return self.history.reshape(320).copy()

