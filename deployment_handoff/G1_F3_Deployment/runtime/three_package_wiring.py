"""Adapters for the three-package G1 sensor wiring.

This module is transport-neutral. ROS callbacks, UDP receive loops, and the
Unitree LowState adapter call these methods; the control graph only receives
validated semantic messages. The AprilTag packet's robot pose is never used
for control. S-FAST_LIO's body pose is never renamed to root or pelvis; a
timestamped body-to-root TF/FK transform is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping

import numpy as np

from .deployment_runtime import PushRuntime, PushRuntimeTick
from .perception_messages import BoxPoseSample, PlannerReference, RobotStateSample
from .state_input import G1State
from .transforms import Pose3, Transform, compose_pose_with_transform


POSE_BUNDLE_SCHEMA = "g1_push.pose_bundle.v1"
SFAST_ODOMETRY_SCHEMA = "G1_SFAST_LIO_ODOMETRY.v1"


def _finite_vector(value: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).reshape(size)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


def _finite_time(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative seconds value")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result != value or result < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return result


def _reported_sequence(payload: Mapping[str, Any], default: int = -1) -> int:
    value = payload.get("sequence", payload.get("seq", default))
    try:
        return _nonnegative_int(value, "sequence")
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _pose(value: Mapping[str, Any], name: str) -> Pose3:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a pose mapping")
    return Pose3(
        _finite_vector(value.get("position_m"), 3, f"{name}.position_m"),
        _finite_vector(value.get("quaternion_xyzw"), 4, f"{name}.quaternion_xyzw"),
    )


def _decode(value: bytes | str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise ValueError("packet must decode to an object")
    return payload


@dataclass(frozen=True)
class PoseBundleEvent:
    valid: bool
    reason: str
    box: BoxPoseSample | None
    capture_stamp_s: float | None
    sequence: int
    tag_id: int | None
    tag_size_m: float | None
    tracker_robot_pose_ignored: bool


class AprilTagPoseBundleAdapter:
    """Validate package-03 ``pose_bundle.v1`` and expose only box geometry."""

    def __init__(
        self,
        *,
        world_frame: str,
        max_age_s: float = 0.20,
        max_future_s: float = 0.03,
        expected_tag_id: int = 0,
        expected_tag_size_m: float = 0.155,
    ):
        self.world_frame = str(world_frame)
        self.max_age_s = float(max_age_s)
        self.max_future_s = float(max_future_s)
        self.expected_tag_id = int(expected_tag_id)
        self.expected_tag_size_m = float(expected_tag_size_m)
        self.session: str | None = None
        self.last_seq = -1
        self.last_capture_s = -math.inf

    def parse(
        self,
        packet: bytes | str | Mapping[str, Any],
        *,
        receive_stamp_s: float,
        now_s: float | None = None,
    ) -> PoseBundleEvent:
        now = _finite_time(receive_stamp_s if now_s is None else now_s, "now_s")
        received = _finite_time(receive_stamp_s, "receive_stamp_s")
        payload: dict[str, Any] = {}
        try:
            payload = _decode(packet)
            if payload.get("schema") != POSE_BUNDLE_SCHEMA:
                raise ValueError("SCHEMA")
            if payload.get("clock_domain") != "unix":
                raise ValueError("CLOCK_DOMAIN")
            if payload.get("world_frame") != self.world_frame:
                raise ValueError("WORLD_FRAME")
            if payload.get("box_frame") != "box_center":
                raise ValueError("BOX_FRAME")
            if payload.get("motor_authorized") is not False:
                raise ValueError("UNEXPECTED_AUTHORIZATION")
            seq = _nonnegative_int(payload["seq"], "seq")
            stamp_ns = _nonnegative_int(payload["stamp_ns"], "stamp_ns")
            if seq < 0 or stamp_ns < 0 or seq <= self.last_seq:
                raise ValueError("DUPLICATE_OR_REORDERED")
            stamp_s = float(stamp_ns) / 1.0e9
            if stamp_s > now + self.max_future_s:
                raise ValueError("FUTURE_CAPTURE")
            if now - stamp_s > self.max_age_s:
                raise ValueError("STALE_CAPTURE")
            session = str(payload["session"])
            if self.session is not None and session != self.session:
                raise ValueError("SOURCE_RESTART_REQUIRES_RECEIVER_RESTART")
            self.session = session
            self.last_seq = seq
            if payload.get("valid") is not True:
                self.last_capture_s = max(self.last_capture_s, stamp_s)
                return PoseBundleEvent(
                    False,
                    str(payload.get("reason", "INVALID_MEASUREMENT")),
                    None,
                    stamp_s,
                    seq,
                    None,
                    None,
                    "robot_pose" in payload,
                )
            if stamp_s <= self.last_capture_s:
                raise ValueError("NONMONOTONIC_CAPTURE")
            tag_id = int(payload.get("tag_id", -1))
            tag_size_m = float(payload.get("tag_size_m", float("nan")))
            if tag_id != self.expected_tag_id:
                raise ValueError("UNEXPECTED_TAG_ID")
            if not math.isfinite(tag_size_m) or abs(tag_size_m - self.expected_tag_size_m) > 1.0e-6:
                raise ValueError("TAG_SIZE_MISMATCH")
            box_pose = _pose(payload.get("box_pose"), "box_pose")
            rmse = payload.get("reprojection_rmse_px")
            quality = 1.0 if rmse is None else float(np.clip(1.0 - float(rmse) / 5.0, 0.0, 1.0))
            sample = BoxPoseSample(
                stamp_s,
                received,
                "WORLD",
                "BOX_GEOMETRIC_CENTER",
                f"APRILTAG_{self.expected_tag_id}_TAG36H11",
                box_pose,
                True,
                seq,
                quality,
            )
            self.last_capture_s = stamp_s
            return PoseBundleEvent(
                True,
                "OK",
                sample,
                stamp_s,
                seq,
                tag_id,
                tag_size_m,
                "robot_pose" in payload,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, OverflowError) as exc:
            return PoseBundleEvent(
                False,
                str(exc),
                None,
                None,
                _reported_sequence(payload, self.last_seq + 1),
                None,
                None,
                False,
            )


@dataclass(frozen=True)
class SFastLioOdometryEvent:
    valid: bool
    reason: str
    stamp_s: float | None
    sequence: int
    world_frame: str
    body_frame: str
    pose_world_body: Pose3 | None
    receive_stamp_s: float | None
    gravity_body: np.ndarray | None


class SFastLioOdometryAdapter:
    """Parse S-FAST_LIO Odometry without relabelling its body frame."""

    def __init__(self, *, expected_world_frame: str, expected_body_frame: str, root_frame: str = "ROBOT_ROOT"):
        self.expected_world_frame = str(expected_world_frame)
        self.expected_body_frame = str(expected_body_frame)
        self.root_frame = str(root_frame)
        self.last_stamp_s = -math.inf
        self.last_sequence = -1

    def parse(
        self,
        payload: Mapping[str, Any],
        *,
        receive_stamp_s: float,
        now_s: float | None = None,
    ) -> SFastLioOdometryEvent:
        if not isinstance(payload, Mapping):
            return SFastLioOdometryEvent(False, "PAYLOAD_NOT_MAPPING", None, -1, "", "", None, None, None)
        try:
            if payload.get("schema", SFAST_ODOMETRY_SCHEMA) != SFAST_ODOMETRY_SCHEMA:
                raise ValueError("SCHEMA")
            stamp_s = _finite_time(payload["timestamp_s"], "timestamp_s")
            received = _finite_time(receive_stamp_s, "receive_stamp_s")
            now = received if now_s is None else _finite_time(now_s, "now_s")
            if stamp_s > now + 0.03:
                raise ValueError("FUTURE_ODOMETRY")
            world_frame = str(payload["world_frame"])
            body_frame = str(payload["child_frame"])
            if world_frame != self.expected_world_frame:
                raise ValueError("LIO_WORLD_FRAME_MISMATCH")
            if body_frame != self.expected_body_frame:
                raise ValueError("LIO_BODY_FRAME_MISMATCH")
            sequence = _nonnegative_int(payload.get("sequence", payload.get("seq", 0)), "sequence")
            if sequence <= self.last_sequence or stamp_s <= self.last_stamp_s:
                raise ValueError("LIO_NONMONOTONIC_TIMESTAMP")
            pose = _pose(
                {
                    "position_m": payload["position_m"],
                    "quaternion_xyzw": payload["quaternion_xyzw"],
                },
                "world_body_pose",
            )
            gravity = None if payload.get("gravity_body") is None else _finite_vector(payload["gravity_body"], 3, "gravity_body")
            self.last_stamp_s = stamp_s
            self.last_sequence = sequence
            return SFastLioOdometryEvent(True, "OK", stamp_s, sequence, world_frame, body_frame, pose, received, gravity)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return SFastLioOdometryEvent(
                False,
                str(exc),
                None,
                _reported_sequence(payload),
                str(payload.get("world_frame", "")),
                str(payload.get("child_frame", "")),
                None,
                None,
                None,
            )

    def to_robot_state(
        self,
        event: SFastLioOdometryEvent,
        *,
        body_to_root: Transform,
        body_to_root_stamp_s: float | None,
        gravity_body: np.ndarray | None = None,
        max_tf_age_s: float = 0.05,
        max_tf_future_s: float = 0.03,
    ) -> RobotStateSample:
        if not event.valid or event.pose_world_body is None or event.stamp_s is None or event.receive_stamp_s is None:
            raise ValueError(f"cannot convert invalid S-FAST_LIO event: {event.reason}")
        if body_to_root.frame_from != event.body_frame or body_to_root.frame_to != self.root_frame:
            raise ValueError("BODY_TO_ROOT_TF_FRAME_MISMATCH")
        if body_to_root_stamp_s is None:
            raise ValueError("BODY_TO_ROOT_TF_TIMESTAMP_MISSING")
        tf_stamp_s = _finite_time(body_to_root_stamp_s, "body_to_root_stamp_s")
        if tf_stamp_s > event.stamp_s + float(max_tf_future_s):
            raise ValueError("BODY_TO_ROOT_TF_FROM_FUTURE")
        if event.stamp_s - tf_stamp_s > float(max_tf_age_s):
            raise ValueError("BODY_TO_ROOT_TF_STALE")
        root_pose = compose_pose_with_transform(event.pose_world_body, body_to_root)
        gravity = event.gravity_body if gravity_body is None else _finite_vector(gravity_body, 3, "gravity_body")
        return RobotStateSample(
            stamp_s=float(event.stamp_s),
            receive_stamp_s=float(event.receive_stamp_s),
            frame_id="WORLD",
            child_frame_id=self.root_frame,
            pose_world_root=root_pose,
            twist_world_mps=None,
            twist_body_mps=None,
            yaw_rate_body_radps=None,
            gravity_body=None if gravity is None else np.asarray(gravity, dtype=np.float64),
            valid=True,
            sequence=int(event.sequence),
            quality=1.0,
            source_id="S_FAST_LIO_ODOMETRY_PLUS_LIVE_BODY_TO_ROOT_TF_FK",
        )


@dataclass(frozen=True)
class ThreePackageStatus:
    last_box_reason: str
    last_robot_reason: str
    box_packets_accepted: int
    robot_packets_accepted: int
    tracker_robot_pose_ignored: int
    lowcmd_sent: bool


class ThreePackageStateProvider:
    """Connect package-02/package-03 streams to the existing runtime."""

    def __init__(
        self,
        *,
        actor_model_path: str,
        world_frame: str,
        lio_body_frame: str,
        root_frame: str = "ROBOT_ROOT",
        tag_id: int = 0,
        tag_size_m: float = 0.155,
    ):
        self.runtime = PushRuntime(actor_model_path)
        self.box_adapter = AprilTagPoseBundleAdapter(
            world_frame=world_frame,
            expected_tag_id=tag_id,
            expected_tag_size_m=tag_size_m,
        )
        self.robot_adapter = SFastLioOdometryAdapter(
            expected_world_frame=world_frame,
            expected_body_frame=lio_body_frame,
            root_frame=root_frame,
        )
        self.last_box_reason = "INITIALIZE"
        self.last_robot_reason = "INITIALIZE"
        self.box_packets_accepted = 0
        self.robot_packets_accepted = 0
        self.tracker_robot_pose_ignored = 0
        self.lowcmd_sent = False

    def ingest_apriltag_packet(
        self,
        packet: bytes | str | Mapping[str, Any],
        *,
        receive_stamp_s: float,
        now_s: float | None = None,
    ) -> PoseBundleEvent:
        event = self.box_adapter.parse(packet, receive_stamp_s=receive_stamp_s, now_s=now_s)
        self.last_box_reason = event.reason
        self.tracker_robot_pose_ignored += int(event.tracker_robot_pose_ignored)
        if event.valid and event.box is not None:
            self.runtime.ingest(event.box, None)
            self.box_packets_accepted += 1
        else:
            self.runtime.graph.invalidate_box(f"APRILTAG_{event.reason}")
        return event

    def ingest_sfast_lio(
        self,
        payload: Mapping[str, Any],
        *,
        receive_stamp_s: float,
        body_to_root: Transform,
        body_to_root_stamp_s: float | None,
        gravity_body: np.ndarray | None = None,
        now_s: float | None = None,
    ) -> SFastLioOdometryEvent:
        event = self.robot_adapter.parse(payload, receive_stamp_s=receive_stamp_s, now_s=now_s)
        self.last_robot_reason = event.reason
        if event.valid:
            try:
                robot = self.robot_adapter.to_robot_state(
                    event,
                    body_to_root=body_to_root,
                    body_to_root_stamp_s=body_to_root_stamp_s,
                    gravity_body=gravity_body,
                )
            except ValueError as exc:
                self.last_robot_reason = str(exc)
                self.runtime.graph.invalidate_robot(self.last_robot_reason)
                return SFastLioOdometryEvent(
                    False,
                    self.last_robot_reason,
                    event.stamp_s,
                    event.sequence,
                    event.world_frame,
                    event.body_frame,
                    None,
                    event.receive_stamp_s,
                    None,
                )
            self.runtime.ingest(None, robot)
            self.robot_packets_accepted += 1
        else:
            self.runtime.graph.invalidate_robot(f"SFAST_LIO_{event.reason}")
        return event

    def ingest_g1_state(self, state: G1State) -> None:
        self.runtime.ingest_g1_state(state)

    def push_tick(
        self,
        now_s: float,
        reference: PlannerReference,
        *,
        gait_phase_fraction: float,
    ) -> PushRuntimeTick:
        return self.runtime.push_tick(now_s, reference, gait_phase_fraction=gait_phase_fraction)

    def status(self) -> ThreePackageStatus:
        return ThreePackageStatus(
            self.last_box_reason,
            self.last_robot_reason,
            self.box_packets_accepted,
            self.robot_packets_accepted,
            self.tracker_robot_pose_ignored,
            self.lowcmd_sent,
        )
