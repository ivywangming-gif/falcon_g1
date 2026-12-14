"""Exact Python implementation of the V2P1 SDK2 bridge wire contract.

The C++ bridge is the only component that touches Unitree DDS types.  This
module deliberately contains only fixed-width serialization and semantic
conversion into the existing :class:`G1State` contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any

import numpy as np


MAGIC = b"G1S2"
VERSION = 1
STATE_MESSAGE = 1
COMMAND_MESSAGE = 2
MOTOR_COUNT = 29
STATE_PAYLOAD_BYTES = 408
COMMAND_PAYLOAD_BYTES = 582
HEADER = struct.Struct("<4sIII")


def _array(value: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.size != size or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite float32 values")
    return result


def _pack_floats(*values: np.ndarray) -> bytes:
    return b"".join(struct.pack(f"<{value.size}f", *value.tolist()) for value in values)


@dataclass
class LowStateSnapshot:
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray
    imu_quaternion_wxyz: np.ndarray
    imu_gyroscope: np.ndarray
    imu_accelerometer: np.ndarray
    imu_rpy: np.ndarray
    tick_ms: int
    mode_machine: int
    mode_pr: int
    crc_valid: bool
    finite: bool

    def __post_init__(self) -> None:
        self.q = _array(self.q, 29, "q")
        self.dq = _array(self.dq, 29, "dq")
        self.tau_est = _array(self.tau_est, 29, "tau_est")
        self.imu_quaternion_wxyz = _array(self.imu_quaternion_wxyz, 4, "imu_quaternion_wxyz")
        self.imu_gyroscope = _array(self.imu_gyroscope, 3, "imu_gyroscope")
        self.imu_accelerometer = _array(self.imu_accelerometer, 3, "imu_accelerometer")
        self.imu_rpy = _array(self.imu_rpy, 3, "imu_rpy")
        self.tick_ms = int(self.tick_ms)
        self.mode_machine = int(self.mode_machine)
        self.mode_pr = int(self.mode_pr)
        self.crc_valid = bool(self.crc_valid)
        self.finite = bool(self.finite)


@dataclass
class LowCmdTarget:
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray
    mode_machine: int = 5
    mode_pr: int = 0

    def __post_init__(self) -> None:
        self.q = _array(self.q, 29, "command.q")
        self.dq = _array(self.dq, 29, "command.dq")
        self.kp = _array(self.kp, 29, "command.kp")
        self.kd = _array(self.kd, 29, "command.kd")
        self.tau = _array(self.tau, 29, "command.tau")
        self.mode_machine = int(self.mode_machine)
        self.mode_pr = int(self.mode_pr)


def _frame(message_type: int, payload: bytes) -> bytes:
    return HEADER.pack(MAGIC, VERSION, int(message_type), len(payload)) + payload


def encode_state(snapshot: LowStateSnapshot) -> bytes:
    payload = _pack_floats(snapshot.q, snapshot.dq, snapshot.tau_est, snapshot.imu_quaternion_wxyz, snapshot.imu_gyroscope, snapshot.imu_accelerometer, snapshot.imu_rpy)
    payload += struct.pack("<IBBBB", snapshot.tick_ms, snapshot.mode_machine, snapshot.mode_pr, int(snapshot.crc_valid), int(snapshot.finite))
    if len(payload) != STATE_PAYLOAD_BYTES:
        raise AssertionError(f"state payload size changed: {len(payload)}")
    return _frame(STATE_MESSAGE, payload)


def encode_command(command: LowCmdTarget) -> bytes:
    payload = _pack_floats(command.q, command.dq, command.kp, command.kd, command.tau)
    payload += struct.pack("<BB", command.mode_machine, command.mode_pr)
    if len(payload) != COMMAND_PAYLOAD_BYTES:
        raise AssertionError(f"command payload size changed: {len(payload)}")
    return _frame(COMMAND_MESSAGE, payload)


def _payload(frame: bytes, message_type: int, payload_bytes: int) -> memoryview:
    if len(frame) < HEADER.size:
        raise ValueError("SDK2 IPC frame is shorter than its header")
    magic, version, actual_type, actual_bytes = HEADER.unpack_from(frame)
    if (magic, version, actual_type, actual_bytes) != (MAGIC, VERSION, message_type, payload_bytes) or len(frame) != HEADER.size + payload_bytes:
        raise ValueError("SDK2 IPC frame header or size mismatch")
    return memoryview(frame)[HEADER.size:]


def _unpack_floats(payload: memoryview, offset: int, count: int) -> tuple[np.ndarray, int]:
    end = offset + 4 * count
    if end > len(payload):
        raise ValueError("SDK2 IPC float field overruns payload")
    return np.asarray(struct.unpack_from(f"<{count}f", payload, offset), dtype=np.float32), end


def decode_state(frame: bytes) -> LowStateSnapshot:
    payload = _payload(frame, STATE_MESSAGE, STATE_PAYLOAD_BYTES)
    offset = 0
    fields = []
    for count in (29, 29, 29, 4, 3, 3, 3):
        value, offset = _unpack_floats(payload, offset, count)
        fields.append(value)
    tick_ms, mode_machine, mode_pr, crc_valid, finite = struct.unpack_from("<IBBBB", payload, offset)
    return LowStateSnapshot(*fields, tick_ms, mode_machine, mode_pr, bool(crc_valid), bool(finite))


def decode_command(frame: bytes) -> LowCmdTarget:
    payload = _payload(frame, COMMAND_MESSAGE, COMMAND_PAYLOAD_BYTES)
    offset = 0
    fields = []
    for _ in range(5):
        value, offset = _unpack_floats(payload, offset, 29)
        fields.append(value)
    mode_machine, mode_pr = struct.unpack_from("<BB", payload, offset)
    return LowCmdTarget(*fields, mode_machine, mode_pr)


def projected_gravity_from_quaternion_wxyz(quaternion: Any) -> np.ndarray:
    """Return world gravity expressed in body coordinates, matching FALCON."""
    w, x, y, z = _array(quaternion, 4, "imu_quaternion_wxyz").astype(np.float64)
    # Match the upstream quat_rotate_inverse(WXYZ, [0, 0, -1]) operation
    # exactly. In particular, the official LowState path does not normalize
    # the received quaternion before building the policy observation.
    return np.asarray(
        (
            2.0 * w * y - 2.0 * x * z,
            -2.0 * w * x - 2.0 * y * z,
            1.0 - 2.0 * w * w - 2.0 * z * z,
        ),
        dtype=np.float64,
    )


def snapshot_to_g1_state(snapshot: LowStateSnapshot, *, source: str = "UNITREE_SDK2_CPP"):
    from .state_input import G1State

    if not snapshot.finite or not np.isfinite(snapshot.q).all() or not np.isfinite(snapshot.dq).all():
        raise ValueError("SDK2 LowStateSnapshot is not finite")
    return G1State(
        base_ang_vel_body_radps=snapshot.imu_gyroscope.copy(),
        projected_gravity_body=projected_gravity_from_quaternion_wxyz(snapshot.imu_quaternion_wxyz),
        joint_position_rad=snapshot.q.copy(),
        joint_velocity_radps=snapshot.dq.copy(),
        timestamp_s=float(snapshot.tick_ms) / 1000.0,
        sequence=int(snapshot.tick_ms),
        imu_quaternion_wxyz=snapshot.imu_quaternion_wxyz.copy(),
        mode_machine=snapshot.mode_machine,
        mode_pr=snapshot.mode_pr,
        crc_valid=snapshot.crc_valid,
        source=source,
    )


def falcon_target_to_low_cmd(joint_target: Any, kp: Any, kd: Any, *, mode_machine: int = 5, mode_pr: int = 0, tau: Any | None = None) -> LowCmdTarget:
    return LowCmdTarget(np.asarray(joint_target, dtype=np.float32).reshape(29), np.zeros(29, dtype=np.float32), _array(kp, 29, "kp"), _array(kd, 29, "kd"), np.zeros(29, dtype=np.float32) if tau is None else _array(tau, 29, "tau"), mode_machine, mode_pr)
