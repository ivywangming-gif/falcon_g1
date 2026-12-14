"""Causal semantic-state estimation and the deployment 320-D observation path."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .observation import BoxPlanarState, GeneralObservationBuilder, PushReference, RobotPlanarState
from .perception_messages import BoxPoseSample, PlannerReference, RobotStateSample
from .state_input import BoxState, RobotLocalization
from .transforms import yaw_from_quaternion_xyzw
from .twist_estimator import CausalTwistEstimator, TwistEstimatorConfig


def _wrap(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class EstimatedBoxState:
    x_m: float
    y_m: float
    yaw_rad: float
    velocity_world_mps: np.ndarray
    yaw_rate_radps: float
    capture_stamp_s: float
    age_s: float
    sequence: int
    valid: bool
    extrapolated_s: float
    reason: str


@dataclass(frozen=True)
class EstimatedRobotState:
    x_m: float
    y_m: float
    yaw_rad: float
    velocity_body_mps: np.ndarray
    yaw_rate_radps: float
    gravity_body: np.ndarray
    stamp_s: float
    age_s: float
    sequence: int
    valid: bool
    reason: str


@dataclass(frozen=True)
class ObservationTick:
    timestamp_s: float
    observation: np.ndarray | None
    box: EstimatedBoxState | None
    robot: EstimatedRobotState | None
    reference: PlannerReference
    contact_values: dict[str, float]
    valid: bool
    reason: str


class CausalBoxEstimator:
    """Rejects old/outlier samples and never reads a future or GT velocity."""

    def __init__(self, *, max_extrapolation_s: float = 0.15, max_age_s: float = 0.25, twist: TwistEstimatorConfig | None = None):
        self.max_extrapolation_s = float(max_extrapolation_s)
        self.max_age_s = float(max_age_s)
        if self.max_extrapolation_s < 0.0 or self.max_age_s <= 0.0:
            raise ValueError("invalid box estimator horizons")
        self.twist = CausalTwistEstimator(twist or TwistEstimatorConfig(max_dt_s=0.25))
        self.latest: BoxPoseSample | None = None
        self.estimate = np.zeros(3, dtype=np.float64)
        self.estimate_valid = False
        self.last_capture_s = -math.inf
        self.last_rejection = "NONE"

    def ingest(self, sample: BoxPoseSample) -> bool:
        if not sample.valid:
            self.invalidate("INVALID_MEASUREMENT")
            return False
        if sample.frame_id != "WORLD":
            self.last_rejection = "FRAME_MISMATCH"
            return False
        if sample.capture_stamp_s <= self.last_capture_s:
            self.last_rejection = "OLD_OR_DUPLICATE_CAPTURE"
            return False
        yaw = yaw_from_quaternion_xyzw(sample.pose_world.quaternion_xyzw)
        twist = self.twist.update(sample.capture_stamp_s, sample.pose_world.position_m[0], sample.pose_world.position_m[1], yaw)
        if not twist.valid and twist.reason in {"OUTLIER_RESET", "NONFINITE_POSE", "NONFINITE_ESTIMATE"}:
            self.last_capture_s = sample.capture_stamp_s
            self.last_rejection = twist.reason
            return False
        self.last_capture_s = sample.capture_stamp_s
        self.latest = sample
        if twist.valid:
            self.estimate[:] = (twist.vx_mps, twist.vy_mps, twist.yaw_rate_radps)
            self.estimate_valid = True
        else:
            self.estimate.fill(0.0)
            self.estimate_valid = False
        self.last_rejection = "NONE"
        return True

    def invalidate(self, reason: str = "INVALID_MEASUREMENT") -> None:
        """Drop the active box sample so an invalid packet cannot hold PUSH."""
        self.latest = None
        self.estimate.fill(0.0)
        self.estimate_valid = False
        self.last_rejection = str(reason)

    def at(self, now_s: float) -> EstimatedBoxState | None:
        if self.latest is None:
            return None
        now = float(now_s)
        age = now - self.latest.capture_stamp_s
        if age < -1.0e-7:
            return EstimatedBoxState(0.0, 0.0, 0.0, np.zeros(2), 0.0, self.latest.capture_stamp_s, age, self.latest.sequence, False, 0.0, "FUTURE_SAMPLE")
        if age > self.max_age_s:
            return EstimatedBoxState(0.0, 0.0, 0.0, np.zeros(2), 0.0, self.latest.capture_stamp_s, age, self.latest.sequence, False, 0.0, "BOX_AGE_EXCEEDED")
        horizon = min(max(age, 0.0), self.max_extrapolation_s) if self.estimate_valid else 0.0
        xy = self.latest.pose_world.position_m[:2] + self.estimate[:2] * horizon
        yaw = _wrap(yaw_from_quaternion_xyzw(self.latest.pose_world.quaternion_xyzw) + self.estimate[2] * horizon)
        return EstimatedBoxState(float(xy[0]), float(xy[1]), yaw, self.estimate[:2].astype(np.float64), float(self.estimate[2]), self.latest.capture_stamp_s, age, self.latest.sequence, True, float(horizon), "OK" if horizon == 0.0 else "CAUSAL_EXTRAPOLATION")


class CausalRobotEstimator:
    """Root/pelvis pose estimator; odometry twist is optional and causal pose differentiation is the fallback."""

    def __init__(self, *, max_age_s: float = 0.20):
        self.max_age_s = float(max_age_s)
        self.twist = CausalTwistEstimator(TwistEstimatorConfig(max_dt_s=0.25))
        self.latest: RobotStateSample | None = None
        self.last_stamp_s = -math.inf
        self.last_twist = np.zeros(3, dtype=np.float64)
        self.last_twist_valid = False

    def ingest(self, sample: RobotStateSample) -> bool:
        if not sample.valid or sample.frame_id != "WORLD":
            self.invalidate("INVALID_ROBOT_LOCALIZATION")
            return False
        if sample.stamp_s <= self.last_stamp_s:
            return False
        yaw = yaw_from_quaternion_xyzw(sample.pose_world_root.quaternion_xyzw)
        pose_twist = self.twist.update(sample.stamp_s, sample.pose_world_root.position_m[0], sample.pose_world_root.position_m[1], yaw)
        self.last_stamp_s = sample.stamp_s
        self.latest = sample
        if sample.twist_body_mps is not None:
            self.last_twist[:2] = sample.twist_body_mps[:2]
            self.last_twist[2] = float(sample.yaw_rate_body_radps if sample.yaw_rate_body_radps is not None else 0.0)
            self.last_twist_valid = True
        elif pose_twist.valid:
            c, s = math.cos(yaw), math.sin(yaw)
            self.last_twist[:2] = (c * pose_twist.vx_mps + s * pose_twist.vy_mps, -s * pose_twist.vx_mps + c * pose_twist.vy_mps)
            self.last_twist[2] = pose_twist.yaw_rate_radps
            self.last_twist_valid = True
        else:
            self.last_twist_valid = False
        return True

    def invalidate(self, reason: str = "INVALID_ROBOT_LOCALIZATION") -> None:
        """Drop the active root sample so an invalid localization cannot hold PUSH."""
        self.latest = None
        self.last_twist.fill(0.0)
        self.last_twist_valid = False
        self.last_rejection = str(reason)

    def at(self, now_s: float) -> EstimatedRobotState | None:
        if self.latest is None:
            return None
        age = float(now_s) - self.latest.stamp_s
        yaw = yaw_from_quaternion_xyzw(self.latest.pose_world_root.quaternion_xyzw)
        gravity = np.asarray(self.latest.gravity_body if self.latest.gravity_body is not None else (0.0, 0.0, -1.0), dtype=np.float64)
        valid = age >= -1.0e-7 and age <= self.max_age_s and self.last_twist_valid and np.isfinite(gravity).all()
        return EstimatedRobotState(float(self.latest.pose_world_root.position_m[0]), float(self.latest.pose_world_root.position_m[1]), yaw, self.last_twist[:2].copy(), float(self.last_twist[2]), gravity, self.latest.stamp_s, age, self.latest.sequence, bool(valid), "OK" if valid else "ROBOT_STATE_UNUSABLE")


class DeploymentObservationGraph:
    """One exact 10-Hz frame append and the frozen General-SE2 builder."""

    def __init__(self, *, box_max_age_s: float = 0.25, max_extrapolation_s: float = 0.15):
        self.box_estimator = CausalBoxEstimator(max_age_s=box_max_age_s, max_extrapolation_s=max_extrapolation_s)
        self.robot_estimator = CausalRobotEstimator()
        self.builder = GeneralObservationBuilder()
        self.reference: PlannerReference | None = None
        self.last_tick_s = -math.inf
        self.tick_count = 0

    def reset(self) -> None:
        self.box_estimator = CausalBoxEstimator(max_age_s=self.box_estimator.max_age_s, max_extrapolation_s=self.box_estimator.max_extrapolation_s)
        self.robot_estimator = CausalRobotEstimator(max_age_s=self.robot_estimator.max_age_s)
        self.builder.reset()
        self.reference = None
        self.last_tick_s = -math.inf
        self.tick_count = 0

    def ingest_box(self, sample: BoxPoseSample) -> bool:
        return self.box_estimator.ingest(sample)

    def ingest_robot(self, sample: RobotStateSample) -> bool:
        return self.robot_estimator.ingest(sample)

    def invalidate_box(self, reason: str = "INVALID_BOX_STATE") -> None:
        self.box_estimator.invalidate(reason)

    def invalidate_robot(self, reason: str = "INVALID_ROBOT_LOCALIZATION") -> None:
        self.robot_estimator.invalidate(reason)

    def set_reference(self, reference: PlannerReference, box: EstimatedBoxState | None = None) -> None:
        if self.reference is not None:
            if reference.face != self.reference.face or not np.allclose(reference.start_box_se2, self.reference.start_box_se2) or abs(reference.curvature_m_inv - self.reference.curvature_m_inv) > 1.0e-12:
                raise RuntimeError("reference change requires an explicit mode transition; no implicit history re-anchor")
            self.reference = reference
            return
        if box is None:
            box = self.box_estimator.at(reference.timestamp_s)
        if box is None:
            # Reference initialization uses the planner's declared start pose
            # only to initialize the projection cursor.  It is not used as a
            # current measurement and cannot supply velocity/contact to the
            # actor; the first actor tick still requires an estimated state.
            box = EstimatedBoxState(float(reference.start_box_se2[0]), float(reference.start_box_se2[1]), float(reference.start_box_se2[2]), np.zeros(2, dtype=np.float64), 0.0, reference.timestamp_s, 0.0, -1, False, 0.0, "REFERENCE_INITIALIZATION_ONLY")
        self.reference = reference
        self.builder.set_reference(PushReference(reference.start_box_se2, reference.length_m, reference.curvature_m_inv, reference.face, reference.interaction_template_xy_m, reference.interaction_template_yaw_rad), BoxPlanarState(np.asarray((box.x_m, box.y_m)), box.yaw_rad, box.velocity_world_mps, box.yaw_rate_radps, box.capture_stamp_s))

    def tick(self, now_s: float, reference: PlannerReference, *, gait_phase_fraction: float) -> ObservationTick:
        now = float(now_s)
        if now <= self.last_tick_s:
            raise ValueError("10-Hz observation ticks must be strictly increasing")
        self.last_tick_s = now
        if self.reference is None:
            self.set_reference(reference)
        else:
            self.set_reference(reference)
        box = self.box_estimator.at(now)
        robot = self.robot_estimator.at(now)
        contact = {"left_contact": 0.0, "right_contact": 0.0, "left_force_norm": 0.0, "right_force_norm": 0.0}
        if box is None or robot is None or not box.valid or not robot.valid:
            reason = "BOX_STATE_UNUSABLE" if box is None or not box.valid else "ROBOT_STATE_UNUSABLE"
            return ObservationTick(now, None, box, robot, reference, contact, False, reason)
        robot_state = RobotPlanarState(np.asarray((robot.x_m, robot.y_m)), robot.yaw_rad, robot.velocity_body_mps, robot.yaw_rate_radps, robot.gravity_body, robot.stamp_s)
        box_state = BoxPlanarState(np.asarray((box.x_m, box.y_m)), box.yaw_rad, box.velocity_world_mps, box.yaw_rate_radps, box.capture_stamp_s)
        observation = self.builder.build_frame(robot_state, box_state, gait_phase_fraction=gait_phase_fraction, contact=contact)
        self.tick_count += 1
        return ObservationTick(now, observation, box, robot, reference, contact, True, "OK")

    def update_previous_residual(self, raw_actor_mean: np.ndarray) -> None:
        self.builder.update_previous_residual(raw_actor_mean)
