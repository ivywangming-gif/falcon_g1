"""Runtime side of the versioned C++ SDK2 bridge boundary."""

from __future__ import annotations

from collections import deque
import os
import select
import subprocess
import time
from typing import Iterable

from .sdk2_ipc import LowCmdTarget, LowStateSnapshot, decode_state, encode_command, encode_state, snapshot_to_g1_state


class MemoryBridgeTransport:
    """Deterministic transport for replay, tests, and sensor-in-the-loop dry runs."""

    def __init__(self, states: Iterable[LowStateSnapshot] | None = None):
        self.states = deque(states or ())
        self.commands: list[LowCmdTarget] = []

    def push_state(self, snapshot: LowStateSnapshot) -> None:
        self.states.append(snapshot)

    def receive_frame(self, *, timeout_s: float | None = None) -> bytes:
        del timeout_s
        if not self.states:
            raise RuntimeError("SDK2 memory transport has no LowStateSnapshot")
        return encode_state(self.states.popleft())

    def send_frame(self, frame: bytes) -> None:
        from .sdk2_ipc import decode_command

        self.commands.append(decode_command(frame))

    def close(self) -> None:
        return None


class StdioBridgeTransport:
    """Binary framed IPC to a C++ bridge process.

    The subprocess owns SDK2 DDS.  Its stdout is state frames and its stdin is
    command frames.  This transport never enables output by itself; the C++
    process and deployment profile must independently satisfy all safety gates.
    """

    def __init__(self, command: list[str], *, env: dict[str, str] | None = None):
        if not command:
            raise ValueError("bridge command cannot be empty")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env or os.environ.copy(), bufsize=0)

    def _read_exact(self, count: int, *, timeout_s: float | None = None) -> bytes:
        assert self.process.stdout is not None
        result = bytearray()
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        file_descriptor = self.process.stdout.fileno()
        while len(result) < count:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("SDK2 bridge state stream timed out")
                ready, _, _ = select.select([file_descriptor], [], [], remaining)
                if not ready:
                    raise TimeoutError("SDK2 bridge state stream timed out")
            chunk = self.process.stdout.read(count - len(result))
            if not chunk:
                raise RuntimeError("SDK2 bridge process closed its state stream")
            result.extend(chunk)
        return bytes(result)

    def receive_frame(self, *, timeout_s: float | None = None) -> bytes:
        from .sdk2_ipc import HEADER, MAGIC, VERSION, STATE_MESSAGE, STATE_PAYLOAD_BYTES

        header = self._read_exact(HEADER.size, timeout_s=timeout_s)
        magic, version, message_type, payload_bytes = HEADER.unpack(header)
        if (magic, version, message_type, payload_bytes) != (MAGIC, VERSION, STATE_MESSAGE, STATE_PAYLOAD_BYTES):
            raise RuntimeError("SDK2 bridge emitted an invalid LowState frame header")
        return header + self._read_exact(payload_bytes, timeout_s=timeout_s)

    def send_frame(self, frame: bytes) -> None:
        if self.process.stdin is None:
            raise RuntimeError("SDK2 bridge process stdin is unavailable")
        self.process.stdin.write(frame)
        self.process.stdin.flush()

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        self.process.terminate()
        self.process.wait(timeout=2.0)


class Sdk2RuntimeBridge:
    def __init__(self, transport, *, allow_output: bool = False):
        self.transport = transport
        self.allow_output = bool(allow_output)

    def receive_low_state_snapshot(self, *, timeout_s: float | None = None) -> LowStateSnapshot:
        return decode_state(self.transport.receive_frame(timeout_s=timeout_s))

    def receive_g1_state(self):
        return snapshot_to_g1_state(self.receive_low_state_snapshot())

    def send_low_cmd_target(self, target: LowCmdTarget) -> None:
        if not self.allow_output:
            raise RuntimeError("SDK2 command path is disabled: no-motor-output mode")
        self.transport.send_frame(encode_command(target))

    def close(self) -> None:
        self.transport.close()
