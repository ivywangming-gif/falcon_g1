"""Nooploop LinkTrack UWB providers and the deployment state adapter.

The parser follows the public ``nooploop-dev/nlink_parser`` packed layouts.
It supports the single-receiver multi-node protocols used by the deployment:
NodeFrame1 (0x03), AnchorFrame0 (0x00), and the existing NodeFrame2 (0x04).
No serial device is opened during import, mock replay, or package self-check.

The UWB radio supplies positions. A single robot tag does not determine robot
yaw; callers should pass yaw from the G1 IMU when building C4 observations.
The two box tags determine box center and yaw from their calibrated rigid
installation geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import time
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np


FRAME_HEADER = 0x55
NODE_FRAME1_FUNCTION = 0x03
ANCHOR_FRAME0_FUNCTION = 0x00
NODE_FRAME2_FUNCTION = 0x04
NODE_FRAME1_FIXED_LENGTH = 27
NODE_FRAME1_NODE_BYTES = 18
ANCHOR_FRAME0_LENGTH = 896
ANCHOR_FRAME0_NODE_BYTES = 27
NODE_FRAME2_FIXED_LENGTH = 119


def _int24_le(raw: bytes) -> int:
    if len(raw) != 3:
        raise ValueError("int24 requires three bytes")
    value = int.from_bytes(raw, "little", signed=False)
    if value & 0x800000:
        value -= 1 << 24
    return value


def _finite_vector(value: Iterable[float], size: int, name: str) -> np.ndarray:
    result = np.asarray(tuple(float(x) for x in value), dtype=np.float64).reshape(size)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def wrap_angle(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


def yaw_from_quaternion_wxyz(quaternion: Iterable[float]) -> float:
    w, x, y, z = _finite_vector(quaternion, 4, "quaternion")
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass(frozen=True)
class UwbTagSample:
    tag_id: int
    timestamp_s: float
    position_m: np.ndarray
    velocity_mps: np.ndarray
    yaw_rad: float | None = None
    quality: float = 1.0
    source: str = ""
    role: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.timestamp_s)) or float(self.timestamp_s) < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        object.__setattr__(self, "position_m", _finite_vector(self.position_m, 3, "position_m"))
        object.__setattr__(self, "velocity_mps", _finite_vector(self.velocity_mps, 3, "velocity_mps"))
        if self.yaw_rad is not None and not math.isfinite(float(self.yaw_rad)):
            raise ValueError("yaw_rad must be finite when present")
        if not 0.0 <= float(self.quality) <= 1.0:
            raise ValueError("quality must be in [0,1]")


@dataclass(frozen=True)
class LinkTrackMultiNodeFrame:
    """A decoded frame containing zero or more tag/node position samples."""

    protocol: str
    receiver_id: int
    receiver_role: int
    timestamp_s: float
    nodes: tuple[UwbTagSample, ...]
    voltage_v: float | None = None

    def __post_init__(self) -> None:
        if not self.protocol or not math.isfinite(float(self.timestamp_s)) or self.timestamp_s < 0.0:
            raise ValueError("invalid LinkTrack frame metadata")
        object.__setattr__(self, "nodes", tuple(self.nodes))


@dataclass(frozen=True)
class UwbState:
    timestamp_s: float
    robot_position_m: np.ndarray
    robot_velocity_mps: np.ndarray
    robot_yaw_rad: float | None
    box_center_m: np.ndarray
    box_velocity_mps: np.ndarray
    box_yaw_rad: float | None
    box_yaw_rate_radps: float
    robot_tag_id: int
    box_tag_ids: tuple[int, int]
    source: str

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.timestamp_s)) or self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        for name in ("robot_position_m", "robot_velocity_mps", "box_center_m", "box_velocity_mps"):
            object.__setattr__(self, name, _finite_vector(getattr(self, name), 3, name))
        if self.robot_yaw_rad is not None and not math.isfinite(float(self.robot_yaw_rad)):
            raise ValueError("robot_yaw_rad must be finite when present")
        if self.box_yaw_rad is not None and not math.isfinite(float(self.box_yaw_rad)):
            raise ValueError("box_yaw_rad must be finite when present")
        if not math.isfinite(float(self.box_yaw_rate_radps)):
            raise ValueError("box_yaw_rate_radps must be finite")
        if len(tuple(self.box_tag_ids)) != 2:
            raise ValueError("exactly two box tag IDs are required")


class LinkTrackNodeFrame1:
    """Decode official LinkTrack NodeFrame1 (header 0x55, function 0x03)."""

    def __init__(self, *, timestamp_scale_s: float = 1.0e-3):
        self.timestamp_scale_s = float(timestamp_scale_s)
        if not math.isfinite(self.timestamp_scale_s) or self.timestamp_scale_s <= 0.0:
            raise ValueError("timestamp_scale_s must be positive")

    def parse(self, packet: bytes) -> LinkTrackMultiNodeFrame:
        data = bytes(packet)
        if len(data) < NODE_FRAME1_FIXED_LENGTH + 1:
            raise ValueError("NodeFrame1 packet is shorter than its fixed part")
        if data[0] != FRAME_HEADER or data[1] != NODE_FRAME1_FUNCTION:
            raise ValueError("unsupported NodeFrame1 header/function")
        frame_length = int.from_bytes(data[2:4], "little")
        if frame_length < NODE_FRAME1_FIXED_LENGTH + 1 or frame_length > len(data):
            raise ValueError("invalid NodeFrame1 frame length")
        if (sum(data[: frame_length - 1]) & 0xFF) != data[frame_length - 1]:
            raise ValueError("NodeFrame1 checksum mismatch")
        count = int(data[26])
        expected = NODE_FRAME1_FIXED_LENGTH + count * NODE_FRAME1_NODE_BYTES + 1
        if expected != frame_length or count > 256:
            raise ValueError("NodeFrame1 node count does not match frame length")
        timestamp_s = int.from_bytes(data[6:10], "little") * self.timestamp_scale_s
        nodes: list[UwbTagSample] = []
        for index in range(count):
            offset = NODE_FRAME1_FIXED_LENGTH + index * NODE_FRAME1_NODE_BYTES
            role = int(data[offset])
            tag_id = int(data[offset + 1])
            position = np.asarray(
                [_int24_le(data[offset + 2 + 3 * axis:offset + 5 + 3 * axis]) / 1000.0 for axis in range(3)],
                dtype=np.float64,
            )
            nodes.append(UwbTagSample(
                tag_id=tag_id,
                timestamp_s=timestamp_s,
                position_m=position,
                velocity_mps=np.zeros(3, dtype=np.float64),
                quality=1.0,
                source="NOOPLOOP_LINKTRACK_NODEFRAME1",
                role=role,
            ))
        return LinkTrackMultiNodeFrame(
            protocol="NODE_FRAME1",
            receiver_id=int(data[5]),
            receiver_role=int(data[4]),
            timestamp_s=timestamp_s,
            nodes=tuple(nodes),
            voltage_v=int.from_bytes(data[24:26], "little") / 1000.0,
        )


class LinkTrackAnchorFrame0:
    """Decode official LinkTrack AnchorFrame0 (header 0x55, function 0x00)."""

    def __init__(self, *, timestamp_scale_s: float = 1.0e-3):
        self.timestamp_scale_s = float(timestamp_scale_s)
        if not math.isfinite(self.timestamp_scale_s) or self.timestamp_scale_s <= 0.0:
            raise ValueError("timestamp_scale_s must be positive")

    def parse(self, packet: bytes) -> LinkTrackMultiNodeFrame:
        data = bytes(packet)
        if len(data) < ANCHOR_FRAME0_LENGTH:
            raise ValueError("AnchorFrame0 packet is shorter than 896 bytes")
        if data[0] != FRAME_HEADER or data[1] != ANCHOR_FRAME0_FUNCTION:
            raise ValueError("unsupported AnchorFrame0 header/function")
        if data[ANCHOR_FRAME0_LENGTH - 1] != 0xEE:
            raise ValueError("AnchorFrame0 tail marker mismatch")
        timestamp_s = int.from_bytes(data[889:893], "little") * self.timestamp_scale_s
        nodes: list[UwbTagSample] = []
        for index in range(30):
            offset = 2 + index * ANCHOR_FRAME0_NODE_BYTES
            tag_id = int(data[offset])
            if tag_id == 0xFF:
                continue
            role = int(data[offset + 1])
            position = np.asarray(
                [_int24_le(data[offset + 2 + 3 * axis:offset + 5 + 3 * axis]) / 1000.0 for axis in range(3)],
                dtype=np.float64,
            )
            nodes.append(UwbTagSample(
                tag_id=tag_id,
                timestamp_s=timestamp_s,
                position_m=position,
                velocity_mps=np.zeros(3, dtype=np.float64),
                quality=1.0,
                source="NOOPLOOP_LINKTRACK_ANCHORFRAME0",
                role=role,
            ))
        return LinkTrackMultiNodeFrame(
            protocol="ANCHOR_FRAME0",
            receiver_id=int(data[893]),
            receiver_role=int(data[894]),
            timestamp_s=timestamp_s,
            nodes=tuple(nodes),
            voltage_v=int.from_bytes(data[887:889], "little") / 1000.0,
        )


class LinkTrackNodeFrame2:
    """Decode one official ``0x55,0x04`` NodeFrame2 packet."""

    def __init__(self, *, timestamp_scale_s: float = 1.0e-3):
        self.timestamp_scale_s = float(timestamp_scale_s)
        if not math.isfinite(self.timestamp_scale_s) or self.timestamp_scale_s <= 0.0:
            raise ValueError("timestamp_scale_s must be positive")

    def parse(self, packet: bytes) -> UwbTagSample:
        data = bytes(packet)
        if len(data) < NODE_FRAME2_FIXED_LENGTH:
            raise ValueError("NodeFrame2 packet is shorter than its fixed header")
        if data[0] != FRAME_HEADER or data[1] != NODE_FRAME2_FUNCTION:
            raise ValueError("unsupported LinkTrack frame header/function")
        frame_length = int.from_bytes(data[2:4], "little")
        if frame_length < NODE_FRAME2_FIXED_LENGTH or frame_length > len(data):
            raise ValueError("invalid LinkTrack frame length")
        if (sum(data[: frame_length - 1]) & 0xFF) != data[frame_length - 1]:
            raise ValueError("LinkTrack checksum mismatch")
        tag_id = int(data[5])
        system_time = int.from_bytes(data[6:10], "little")
        position = np.asarray([_int24_le(data[13 + 3 * i:16 + 3 * i]) / 1000.0 for i in range(3)])
        velocity = np.asarray([_int24_le(data[22 + 3 * i:25 + 3 * i]) / 10000.0 for i in range(3)])
        quaternion = struct.unpack_from("<4f", data, 82)
        return UwbTagSample(
            tag_id=tag_id,
            timestamp_s=float(system_time) * self.timestamp_scale_s,
            position_m=position,
            velocity_mps=velocity,
            yaw_rad=yaw_from_quaternion_wxyz(quaternion),
            source="NOOPLOOP_LINKTRACK_NODEFRAME2",
            role=int(data[4]),
        )


class LinkTrackStreamParser:
    """Incrementally decode mixed NodeFrame1/2 and AnchorFrame0 bytes."""

    def __init__(self, decoder: LinkTrackNodeFrame2 | None = None, *, timestamp_scale_s: float = 1.0e-3):
        self.nodeframe1 = LinkTrackNodeFrame1(timestamp_scale_s=timestamp_scale_s)
        self.anchorframe0 = LinkTrackAnchorFrame0(timestamp_scale_s=timestamp_scale_s)
        self.nodeframe2 = decoder or LinkTrackNodeFrame2(timestamp_scale_s=timestamp_scale_s)
        self.buffer = bytearray()

    def feed(self, chunk: bytes) -> list[UwbTagSample | LinkTrackMultiNodeFrame]:
        self.buffer.extend(chunk)
        out: list[UwbTagSample | LinkTrackMultiNodeFrame] = []
        while True:
            try:
                start = self.buffer.index(FRAME_HEADER)
            except ValueError:
                self.buffer.clear()
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 2:
                break
            function = int(self.buffer[1])
            if function == ANCHOR_FRAME0_FUNCTION:
                frame_length = ANCHOR_FRAME0_LENGTH
            elif function in {NODE_FRAME1_FUNCTION, NODE_FRAME2_FUNCTION}:
                if len(self.buffer) < 4:
                    break
                frame_length = int.from_bytes(self.buffer[2:4], "little")
                minimum = NODE_FRAME1_FIXED_LENGTH + 1 if function == NODE_FRAME1_FUNCTION else NODE_FRAME2_FIXED_LENGTH
                if frame_length < minimum or frame_length > 65535:
                    del self.buffer[:1]
                    continue
            else:
                del self.buffer[:1]
                continue
            if len(self.buffer) < frame_length:
                break
            packet = bytes(self.buffer[:frame_length])
            del self.buffer[:frame_length]
            try:
                if function == ANCHOR_FRAME0_FUNCTION:
                    out.append(self.anchorframe0.parse(packet))
                elif function == NODE_FRAME1_FUNCTION:
                    out.append(self.nodeframe1.parse(packet))
                else:
                    out.append(self.nodeframe2.parse(packet))
            except ValueError:
                # A safety supervisor should count parser faults; discard only
                # this frame so later frames can be recovered.
                continue
        return out


def _finite_difference(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    if len(values) > 1:
        dt = np.diff(times)
        result[1:] = np.diff(values, axis=0) / np.maximum(dt[:, None], 1.0e-9)
        result[0] = result[1]
    return result


def _rotation_z(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


class LinkTrackTagAggregator:
    """Fuse three tag positions from one receiver into deployment state."""

    def __init__(
        self,
        *,
        robot_tag_id: int,
        box_tag_ids: Sequence[int],
        uwb_to_world_translation_m: Iterable[float] = (0.0, 0.0, 0.0),
        uwb_to_world_yaw_rad: float = 0.0,
        box_tag_offsets_local_m: Mapping[int | str, Iterable[float]] | None = None,
        max_tag_age_s: float = 0.20,
        robot_yaw_provider: Callable[[], float | None] | None = None,
    ):
        ids = tuple(int(value) for value in box_tag_ids)
        if len(ids) != 2 or ids[0] == ids[1]:
            raise ValueError("box_tag_ids must contain two distinct IDs")
        self.robot_tag_id = int(robot_tag_id)
        self.box_tag_ids = ids
        self.translation = _finite_vector(uwb_to_world_translation_m, 3, "uwb_to_world_translation_m")
        self.rotation = _rotation_z(float(uwb_to_world_yaw_rad))
        self.max_tag_age_s = float(max_tag_age_s)
        if not math.isfinite(self.max_tag_age_s) or self.max_tag_age_s <= 0.0:
            raise ValueError("max_tag_age_s must be positive")
        offsets: dict[int, np.ndarray] = {}
        if box_tag_offsets_local_m is None:
            half = 0.28
            offsets = {ids[0]: np.asarray((-half, 0.0, 0.0)), ids[1]: np.asarray((half, 0.0, 0.0))}
        else:
            for tag_id in ids:
                key = tag_id if tag_id in box_tag_offsets_local_m else str(tag_id)
                if key not in box_tag_offsets_local_m:
                    raise ValueError(f"missing calibrated offset for box tag {tag_id}")
                offsets[tag_id] = _finite_vector(box_tag_offsets_local_m[key], 3, f"box_tag_offsets_local_m[{tag_id}]")
        baseline = offsets[ids[1]] - offsets[ids[0]]
        if np.linalg.norm(baseline[:2]) <= 1.0e-6:
            raise ValueError("box tag offsets must define a non-zero planar baseline")
        self.box_offsets = offsets
        self._robot_yaw_provider = robot_yaw_provider
        self._latest: dict[int, UwbTagSample] = {}
        self._previous_positions: dict[int, tuple[float, np.ndarray]] = {}
        self._previous_box_yaw: tuple[float, float] | None = None

    def _world_sample(self, sample: UwbTagSample) -> UwbTagSample:
        velocity = self.rotation @ sample.velocity_mps
        position = self.rotation @ sample.position_m + self.translation
        previous = self._previous_positions.get(sample.tag_id)
        if previous is not None and np.linalg.norm(sample.velocity_mps) <= 1.0e-12:
            previous_t, previous_p = previous
            dt = float(sample.timestamp_s) - previous_t
            if dt > 1.0e-6:
                velocity = (position - previous_p) / dt
        self._previous_positions[sample.tag_id] = (float(sample.timestamp_s), position.copy())
        yaw_offset = math.atan2(self.rotation[1, 0], self.rotation[0, 0])
        yaw = None if sample.yaw_rad is None else wrap_angle(float(sample.yaw_rad) + yaw_offset)
        return UwbTagSample(sample.tag_id, sample.timestamp_s, position, velocity, yaw, sample.quality, sample.source, sample.role)

    @staticmethod
    def _nodes(packet: UwbTagSample | LinkTrackMultiNodeFrame) -> tuple[UwbTagSample, ...]:
        return (packet,) if isinstance(packet, UwbTagSample) else packet.nodes

    def update(self, packet: UwbTagSample | LinkTrackMultiNodeFrame, *, robot_yaw_rad: float | None = None) -> UwbState | None:
        nodes = self._nodes(packet)
        if not nodes:
            return None
        for node in nodes:
            self._latest[int(node.tag_id)] = self._world_sample(node)
        required = (self.robot_tag_id, self.box_tag_ids[0], self.box_tag_ids[1])
        if any(tag_id not in self._latest for tag_id in required):
            return None
        timestamp_s = max(float(self._latest[tag_id].timestamp_s) for tag_id in required)
        if any(timestamp_s - float(self._latest[tag_id].timestamp_s) > self.max_tag_age_s for tag_id in required):
            return None
        robot = self._latest[self.robot_tag_id]
        tag_a = self._latest[self.box_tag_ids[0]]
        tag_b = self._latest[self.box_tag_ids[1]]
        offset_a = self.box_offsets[self.box_tag_ids[0]]
        offset_b = self.box_offsets[self.box_tag_ids[1]]
        baseline = offset_b - offset_a
        measured = tag_b.position_m - tag_a.position_m
        box_yaw = wrap_angle(math.atan2(float(measured[1]), float(measured[0])) - math.atan2(float(baseline[1]), float(baseline[0])))
        box_rotation = _rotation_z(box_yaw)
        center = 0.5 * ((tag_a.position_m - box_rotation @ offset_a) + (tag_b.position_m - box_rotation @ offset_b))
        center_velocity = 0.5 * (tag_a.velocity_mps + tag_b.velocity_mps)
        yaw_rate = 0.0
        if self._previous_box_yaw is not None:
            previous_t, previous_yaw = self._previous_box_yaw
            dt = timestamp_s - previous_t
            if dt > 1.0e-6:
                yaw_rate = wrap_angle(box_yaw - previous_yaw) / dt
        self._previous_box_yaw = (timestamp_s, box_yaw)
        resolved_robot_yaw = robot_yaw_rad
        if resolved_robot_yaw is None and self._robot_yaw_provider is not None:
            resolved_robot_yaw = self._robot_yaw_provider()
        if resolved_robot_yaw is None:
            resolved_robot_yaw = robot.yaw_rad
        return UwbState(
            timestamp_s=timestamp_s,
            robot_position_m=robot.position_m,
            robot_velocity_mps=robot.velocity_mps,
            robot_yaw_rad=None if resolved_robot_yaw is None else wrap_angle(float(resolved_robot_yaw)),
            box_center_m=center,
            box_velocity_mps=center_velocity,
            box_yaw_rad=box_yaw,
            box_yaw_rate_radps=yaw_rate,
            robot_tag_id=self.robot_tag_id,
            box_tag_ids=self.box_tag_ids,
            source="+".join(sorted({node.source for node in nodes if node.source})) or "NOOPLOOP_LINKTRACK",
        )


class LinkTrackSerialProvider:
    """Explicit serial reader; construction does not open the device."""

    def __init__(
        self,
        device: str,
        *,
        baudrate: int = 921600,
        timeout_s: float = 0.10,
        timestamp_scale_s: float = 1.0e-3,
        parser: LinkTrackStreamParser | None = None,
    ):
        if not device or str(device).upper() == "PENDING":
            raise ValueError("a resolved UWB serial device is required")
        self.device = str(device)
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)
        self.parser = parser or LinkTrackStreamParser(timestamp_scale_s=timestamp_scale_s)
        self._serial = None

    def open(self) -> None:
        if self._serial is not None:
            return
        try:
            import serial
        except ImportError as exc:  # pragma: no cover - hardware-only path
            raise RuntimeError("pyserial is required for UWB hardware mode") from exc
        self._serial = serial.Serial(self.device, self.baudrate, timeout=self.timeout_s)

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> "LinkTrackSerialProvider":
        self.open()
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()

    def packets(self, *, duration_s: float | None = None) -> Iterator[UwbTagSample | LinkTrackMultiNodeFrame]:
        self.open()
        assert self._serial is not None
        deadline = None if duration_s is None else time.monotonic() + float(duration_s)
        while deadline is None or time.monotonic() < deadline:
            chunk = self._serial.read(4096)
            if not chunk:
                continue
            yield from self.parser.feed(chunk)

    def states(self, aggregator: LinkTrackTagAggregator, *, duration_s: float | None = None, robot_yaw_provider: Callable[[], float | None] | None = None) -> Iterator[UwbState]:
        for packet in self.packets(duration_s=duration_s):
            state = aggregator.update(packet, robot_yaw_rad=None if robot_yaw_provider is None else robot_yaw_provider())
            if state is not None:
                yield state


def uwb_state_to_planar_states(state: UwbState, *, robot_yaw_rad: float | None = None, gravity_body: Iterable[float] = (0.0, 0.0, -1.0)):
    """Adapt UWB/G1 state to the existing C4 observation builder types."""
    from .observation import BoxPlanarState, RobotPlanarState

    yaw = state.robot_yaw_rad if state.robot_yaw_rad is not None else robot_yaw_rad
    if yaw is None:
        raise ValueError("robot yaw must come from the G1 IMU or another approved provider")
    yaw = float(yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    world_velocity = np.asarray(state.robot_velocity_mps[:2], dtype=np.float64)
    body_velocity = np.asarray((c * world_velocity[0] + s * world_velocity[1], -s * world_velocity[0] + c * world_velocity[1]))
    robot = RobotPlanarState(
        world_xy_m=np.asarray(state.robot_position_m[:2], dtype=np.float64),
        yaw_rad=yaw,
        velocity_body_mps=body_velocity,
        yaw_rate_radps=0.0,
        gravity_body=_finite_vector(gravity_body, 3, "gravity_body"),
        timestamp_s=float(state.timestamp_s),
    )
    box = BoxPlanarState(
        center_world_xy_m=np.asarray(state.box_center_m[:2], dtype=np.float64),
        yaw_rad=float(state.box_yaw_rad or 0.0),
        velocity_world_mps=np.asarray(state.box_velocity_mps[:2], dtype=np.float64),
        yaw_rate_radps=float(state.box_yaw_rate_radps),
        timestamp_s=float(state.timestamp_s),
    )
    return robot, box


class MockUwbProvider:
    """Generate deterministic robot/box states from a MuJoCo trace."""

    def __init__(self, states: list[UwbState]):
        if not states:
            raise ValueError("mock UWB provider requires at least one state")
        self.states = states
        self._index = 0

    @classmethod
    def from_mujoco_trace(
        cls,
        path: str | Path,
        *,
        robot_tag_id: int = 101,
        box_tag_ids: tuple[int, int] = (201, 202),
        box_tag_half_length_m: float = 0.28,
    ) -> "MockUwbProvider":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = payload.get("trace", payload) if isinstance(payload, Mapping) else payload
        if not isinstance(rows, list):
            raise ValueError("MuJoCo trace must be a list or contain trace[]")
        rows = [row for row in rows if isinstance(row, Mapping)]
        times = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
        robot_xy = np.asarray([row["robot_xy"] for row in rows], dtype=np.float64)
        box_xy = np.asarray([row["box_xy"] for row in rows], dtype=np.float64)
        robot_yaw = np.asarray([float(row.get("robot_yaw", 0.0)) for row in rows], dtype=np.float64)
        box_yaw = np.asarray([float(row.get("box_yaw", 0.0)) for row in rows], dtype=np.float64)
        robot_vel = _finite_difference(robot_xy, times)
        box_vel = _finite_difference(box_xy, times)
        box_yaw_unwrapped = np.unwrap(box_yaw)
        box_yaw_rate = _finite_difference(box_yaw_unwrapped[:, None], times)[:, 0]
        states: list[UwbState] = []
        for i, timestamp in enumerate(times):
            states.append(UwbState(
                timestamp_s=float(timestamp),
                robot_position_m=np.asarray((robot_xy[i, 0], robot_xy[i, 1], 0.0)),
                robot_velocity_mps=np.asarray((robot_vel[i, 0], robot_vel[i, 1], 0.0)),
                robot_yaw_rad=float(robot_yaw[i]),
                box_center_m=np.asarray((box_xy[i, 0], box_xy[i, 1], 0.0)),
                box_velocity_mps=np.asarray((box_vel[i, 0], box_vel[i, 1], 0.0)),
                box_yaw_rad=float(box_yaw[i]),
                box_yaw_rate_radps=float(box_yaw_rate[i]),
                robot_tag_id=int(robot_tag_id),
                box_tag_ids=(int(box_tag_ids[0]), int(box_tag_ids[1])),
                source="MOCK_FROM_MUJOCO_TRACE",
            ))
        return cls(states)

    def reset(self) -> None:
        self._index = 0

    def __iter__(self) -> Iterator[UwbState]:
        return iter(self.states)

    def next(self) -> UwbState | None:
        if self._index >= len(self.states):
            return None
        value = self.states[self._index]
        self._index += 1
        return value
