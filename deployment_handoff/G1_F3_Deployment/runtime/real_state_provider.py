"""Hardware-neutral assembly of UWB, LowState, and frozen control inputs.

This is the single boundary used by the offline Shadow commands and by a
future live adapter.  It intentionally stops at a semantic joint target: no
Unitree publisher is created here and no LowCmd can leave this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .observation import BoxPlanarState, RobotPlanarState
from .sdk2_ipc import LowStateSnapshot, projected_gravity_from_quaternion_wxyz
from .uwb_provider import UwbState, _rotation_z, yaw_from_quaternion_wxyz


def _finite_vector(value: Iterable[float], size: int, name: str) -> np.ndarray:
    result = np.asarray(tuple(float(item) for item in value), dtype=np.float64).reshape(size)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


@dataclass
class FreshnessStats:
    """Counters shared by UWB and LowState source guards."""

    received: int = 0
    accepted: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    invalid: int = 0
    estimated_dropped: int = 0
    last_sequence: int | None = None
    last_timestamp_s: float | None = None

    @property
    def effective_rate_hz(self) -> float:
        if self.accepted < 2 or self.last_timestamp_s is None:
            return 0.0
        # The first timestamp is retained privately by the tracker.  This
        # field is populated by ``MonotonicSampleTracker.as_dict``.
        return 0.0

    def as_dict(self, *, first_timestamp_s: float | None = None) -> dict[str, Any]:
        duration = None
        rate = 0.0
        if first_timestamp_s is not None and self.last_timestamp_s is not None:
            duration = max(float(self.last_timestamp_s) - float(first_timestamp_s), 0.0)
            if duration > 1.0e-9 and self.accepted > 1:
                rate = float((self.accepted - 1) / duration)
        return {
            "received": int(self.received),
            "accepted": int(self.accepted),
            "duplicates": int(self.duplicates),
            "out_of_order": int(self.out_of_order),
            "invalid": int(self.invalid),
            "estimated_dropped": int(self.estimated_dropped),
            "last_sequence": self.last_sequence,
            "last_timestamp_s": self.last_timestamp_s,
            "first_timestamp_s": first_timestamp_s,
            "effective_rate_hz": rate,
            "freshness_contract": "strictly increasing source sequence/timestamp; duplicates rejected",
        }


class MonotonicSampleTracker:
    """Reject duplicate or reordered samples before control state assembly."""

    def __init__(self, name: str, *, expected_period_s: float | None = None):
        self.name = str(name)
        self.expected_period_s = None if expected_period_s is None else float(expected_period_s)
        self.stats = FreshnessStats()
        self._first_timestamp_s: float | None = None

    def accept(self, *, sequence: int | None, timestamp_s: float, valid: bool = True) -> bool:
        self.stats.received += 1
        timestamp = float(timestamp_s)
        if not valid or not math.isfinite(timestamp) or timestamp < 0.0:
            self.stats.invalid += 1
            return False
        sequence_value = None if sequence is None else int(sequence)
        if self.stats.last_sequence is not None and sequence_value is not None:
            if sequence_value == self.stats.last_sequence:
                self.stats.duplicates += 1
                return False
            if sequence_value < self.stats.last_sequence:
                self.stats.out_of_order += 1
                return False
            self.stats.estimated_dropped += max(0, sequence_value - self.stats.last_sequence - 1)
        elif self.stats.last_timestamp_s is not None:
            if timestamp == self.stats.last_timestamp_s:
                self.stats.duplicates += 1
                return False
            if timestamp < self.stats.last_timestamp_s:
                self.stats.out_of_order += 1
                return False
            if self.expected_period_s is not None and self.expected_period_s > 0.0:
                gap = int(round((timestamp - self.stats.last_timestamp_s) / self.expected_period_s)) - 1
                self.stats.estimated_dropped += max(0, gap)
        self.stats.accepted += 1
        self.stats.last_sequence = sequence_value
        self.stats.last_timestamp_s = timestamp
        if self._first_timestamp_s is None:
            self._first_timestamp_s = timestamp
        return True

    def is_fresh(self, now_s: float, max_age_s: float) -> bool:
        if self.stats.last_timestamp_s is None:
            return False
        age = float(now_s) - float(self.stats.last_timestamp_s)
        return math.isfinite(age) and 0.0 <= age <= float(max_age_s)

    def as_dict(self) -> dict[str, Any]:
        return self.stats.as_dict(first_timestamp_s=self._first_timestamp_s)


class LowStateFreshnessTracker(MonotonicSampleTracker):
    """LowState-specific CRC/finite and duplicate tick guard."""

    def __init__(self, *, expected_period_s: float = 0.02, max_age_s: float = 0.20):
        super().__init__("G1_LOWSTATE", expected_period_s=expected_period_s)
        self.max_age_s = float(max_age_s)

    def accept_snapshot(self, snapshot: LowStateSnapshot) -> bool:
        valid = bool(
            snapshot.crc_valid
            and snapshot.finite
            and np.isfinite(snapshot.q).all()
            and np.isfinite(snapshot.dq).all()
            and np.isfinite(snapshot.imu_quaternion_wxyz).all()
            and np.isfinite(snapshot.imu_gyroscope).all()
            and np.isfinite(snapshot.imu_accelerometer).all()
        )
        # Unitree tick_ms is a time value, not a one-step sequence counter.
        # Compare it for duplicate/reorder detection, but estimate missing
        # samples from the timestamp period rather than treating 20 ms as 20
        # missing packets.
        tick_ms = int(snapshot.tick_ms)
        if self.stats.last_sequence is not None:
            if tick_ms == self.stats.last_sequence:
                self.stats.received += 1
                self.stats.duplicates += 1
                return False
            if tick_ms < self.stats.last_sequence:
                self.stats.received += 1
                self.stats.out_of_order += 1
                return False
        accepted = self.accept(sequence=None, timestamp_s=float(tick_ms) / 1000.0, valid=valid)
        if accepted:
            self.stats.last_sequence = tick_ms
        return accepted


@dataclass(frozen=True)
class RootFrameTransform:
    """Rigid offset from ROBOT_ROOT/Pelvis to the installed UWB tag.

    ``tag_offset_root_m`` is the tag position expressed in the root frame.
    The runtime computes root = tag - R(root_yaw) * offset, so a configured
    offset is never silently treated as a world-frame translation.
    """

    tag_offset_root_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    root_frame: str = "ROBOT_ROOT"
    tag_frame: str = "UWB_ROBOT_TAG"

    def __post_init__(self) -> None:
        object.__setattr__(self, "tag_offset_root_m", _finite_vector(self.tag_offset_root_m, 3, "tag_offset_root_m"))
        if not self.root_frame or not self.tag_frame:
            raise ValueError("root_frame and tag_frame are required")

    def tag_to_root(self, tag_position_world_m: Iterable[float], tag_velocity_world_mps: Iterable[float], *, root_yaw_rad: float, root_yaw_rate_radps: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        position = _finite_vector(tag_position_world_m, 3, "tag_position_world_m")
        velocity = _finite_vector(tag_velocity_world_mps, 3, "tag_velocity_world_mps")
        yaw = float(root_yaw_rad)
        yaw_rate = float(root_yaw_rate_radps)
        if not np.isfinite((yaw, yaw_rate)).all():
            raise ValueError("root yaw and yaw rate must be finite")
        offset_world = _rotation_z(yaw) @ self.tag_offset_root_m
        root_position = position - offset_world
        rotational_velocity = np.asarray((-yaw_rate * offset_world[1], yaw_rate * offset_world[0], 0.0), dtype=np.float64)
        root_velocity = velocity - rotational_velocity
        return root_position, root_velocity


def load_robot_tag_offset(config: Mapping[str, Any] | str | Path | None) -> np.ndarray:
    """Read the configured root-frame tag offset from either config shape."""
    if config is None:
        return np.zeros(3, dtype=np.float64)
    payload: Mapping[str, Any]
    if isinstance(config, (str, Path)):
        import yaml

        payload = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
    else:
        payload = config
    if isinstance(payload.get("uwb"), Mapping):
        value = payload["uwb"].get("robot_tag_offset_root_m", (0.0, 0.0, 0.0))
    else:
        value = payload.get("robot_tag_offset_root_m", (0.0, 0.0, 0.0))
    return _finite_vector(value, 3, "robot_tag_offset_root_m")


def build_planar_states(uwb_state: UwbState, snapshot: LowStateSnapshot, *, robot_tag_offset_root_m: Iterable[float] = (0.0, 0.0, 0.0)) -> tuple[RobotPlanarState, BoxPlanarState, dict[str, Any]]:
    """Fuse UWB geometry with actual LowState IMU and convert tag -> root."""
    yaw = yaw_from_quaternion_wxyz(snapshot.imu_quaternion_wxyz)
    yaw_rate = float(snapshot.imu_gyroscope[2])
    transform = RootFrameTransform(_finite_vector(robot_tag_offset_root_m, 3, "robot_tag_offset_root_m"))
    root_position, root_velocity = transform.tag_to_root(
        uwb_state.robot_position_m,
        uwb_state.robot_velocity_mps,
        root_yaw_rad=yaw,
        root_yaw_rate_radps=yaw_rate,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    root_velocity_body = np.asarray((c * root_velocity[0] + s * root_velocity[1], -s * root_velocity[0] + c * root_velocity[1]), dtype=np.float64)
    robot = RobotPlanarState(
        world_xy_m=root_position[:2].copy(),
        yaw_rad=yaw,
        velocity_body_mps=root_velocity_body,
        yaw_rate_radps=yaw_rate,
        gravity_body=projected_gravity_from_quaternion_wxyz(snapshot.imu_quaternion_wxyz),
        timestamp_s=float(uwb_state.timestamp_s),
    )
    box = BoxPlanarState(
        center_world_xy_m=uwb_state.box_center_m[:2].copy(),
        yaw_rad=float(uwb_state.box_yaw_rad or 0.0),
        velocity_world_mps=uwb_state.box_velocity_mps[:2].copy(),
        yaw_rate_radps=float(uwb_state.box_yaw_rate_radps),
        timestamp_s=float(uwb_state.timestamp_s),
    )
    return robot, box, {
        "root_frame": transform.root_frame,
        "tag_frame": transform.tag_frame,
        "robot_tag_position_world_m": uwb_state.robot_position_m.tolist(),
        "robot_root_position_world_m": root_position.tolist(),
        "robot_root_velocity_world_mps": root_velocity.tolist(),
        "robot_root_velocity_body_mps": root_velocity_body.tolist(),
        "robot_yaw_rad_from_imu": yaw,
        "robot_yaw_rate_radps_from_imu": yaw_rate,
        "projected_gravity_body": robot.gravity_body.tolist(),
        "tag_offset_root_m": transform.tag_offset_root_m.tolist(),
    }


class ShadowPipeline:
    """UWB + LowState -> C4 -> command map -> FALCON -> joint target."""

    def __init__(self, package_root: str | Path, *, config_path: str | Path | None = None, max_age_s: float = 0.20):
        root = Path(package_root).resolve()
        self.root = root
        self.config_path = Path(config_path) if config_path is not None else root / "config/hardware_config.yaml"
        import yaml

        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        from .c4_runtime import C4Runtime
        from .falcon_runtime import FalconRuntime

        c4 = C4Runtime(root / "models/C4_checkpoint_3100.pt")
        falcon_config = yaml.safe_load((root / "config/g1_29dof_falcon.yaml").read_text(encoding="utf-8"))
        q_upper_payload = __import__("json").loads((root / "config/golden_q_upper.json").read_text(encoding="utf-8"))
        self.c4 = c4
        self.falcon = FalconRuntime(root / "models/falcon_g1_29dof.onnx", np.asarray(q_upper_payload["angles_rad"], dtype=np.float32), falcon_config)
        self.root_offset = load_robot_tag_offset(self.config)
        self.lowstate_tracker = LowStateFreshnessTracker(max_age_s=max_age_s)
        self.uwb_tracker = MonotonicSampleTracker("UWB_AGGREGATED_STATE", expected_period_s=0.02)
        self.reference_configured = False
        self.fault_latched = False
        self.fault_reason = "NONE"
        self.samples = 0

    def configure_reference(self, *, face: str, start_box_se2: Iterable[float], length_m: float, uwb_state: UwbState, snapshot: LowStateSnapshot) -> None:
        robot, box, _ = build_planar_states(uwb_state, snapshot, robot_tag_offset_root_m=self.root_offset)
        self.c4.configure_reference(face=face, start_box_se2=np.asarray(tuple(start_box_se2), dtype=np.float64), length_m=float(length_m), robot=robot, box=box)
        self.reference_configured = True

    def _fault(self, reason: str, *, source_stats: dict[str, Any] | None = None) -> dict[str, Any]:
        self.fault_latched = True
        self.fault_reason = str(reason)
        return {
            "status": "SAFE_STOP",
            "safe_stop": True,
            "safe_stop_reason": str(reason),
            "effective_command": [0.0, 0.0, 0.0],
            "joint_target": None,
            "lowcmd_published": False,
            "source_stats": source_stats or self.stats(),
        }

    def step(self, uwb_state: UwbState, snapshot: LowStateSnapshot, *, gait_phase_fraction: float = 0.0) -> dict[str, Any]:
        if self.fault_latched:
            return self._fault(self.fault_reason)
        if not self.uwb_tracker.accept(sequence=None, timestamp_s=uwb_state.timestamp_s, valid=True):
            return self._fault("UWB_DUPLICATE_OR_OUT_OF_ORDER")
        if not self.lowstate_tracker.accept_snapshot(snapshot):
            return self._fault("LOWSTATE_INVALID_DUPLICATE_OR_OUT_OF_ORDER")
        if not self.reference_configured:
            return self._fault("PUSH_REFERENCE_NOT_CONFIGURED")
        try:
            robot, box, state_meta = build_planar_states(uwb_state, snapshot, robot_tag_offset_root_m=self.root_offset)
            c4_result = self.c4.step(robot, box, gait_phase_fraction=float(gait_phase_fraction))
            falcon_result = self.falcon.infer(
                base_ang_vel_b=snapshot.imu_gyroscope,
                projected_gravity_b=state_meta["projected_gravity_body"],
                command=c4_result["effective_command"],
                joint_position=snapshot.q,
                joint_velocity=snapshot.dq,
            )
            self.samples += 1
            return {
                "status": "PASS_INTERFACE_ONLY",
                "safe_stop": False,
                "safe_stop_reason": "NONE",
                "timestamp_s": float(uwb_state.timestamp_s),
                "observation_320": np.asarray(c4_result["observation_320"]).tolist(),
                "normalized_observation_320": np.asarray(c4_result["normalized_observation_320"]).tolist(),
                "c4_raw_action_3": np.asarray(c4_result["raw_action_3"]).tolist(),
                "c4_requested_command": np.asarray(c4_result["requested_command"]).tolist(),
                "effective_command": np.asarray(c4_result["effective_command"]).tolist(),
                "falcon_observation_575": np.asarray(falcon_result["observation"]).tolist(),
                "falcon_action_29": np.asarray(falcon_result["action"]).tolist(),
                "joint_target": np.asarray(falcon_result["joint_target"]).tolist(),
                "history_shapes": {"c4": [10, 32], "falcon": [5, 115]},
                "contact_slots_raw": np.asarray(c4_result["contact_slots_raw"]).tolist(),
                "state": state_meta,
                "lowcmd_published": False,
            }
        except (FloatingPointError, RuntimeError, ValueError, KeyError) as exc:
            return self._fault(f"SHADOW_INFERENCE_ERROR:{type(exc).__name__}:{exc}")

    def stats(self) -> dict[str, Any]:
        return {
            "lowstate": self.lowstate_tracker.as_dict(),
            "uwb": self.uwb_tracker.as_dict(),
            "samples_inferred": int(self.samples),
            "fault_latched": bool(self.fault_latched),
            "fault_reason": self.fault_reason,
            "lowcmd_published": False,
        }
