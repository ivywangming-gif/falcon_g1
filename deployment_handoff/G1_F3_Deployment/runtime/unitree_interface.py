"""Unitree boundary with explicit multi-gate output disablement."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Sequence

from .hardware_profile import load_hardware_profile, require_real_mode
from .sdk2_bridge_runtime import Sdk2RuntimeBridge, StdioBridgeTransport
from .sdk2_ipc import LowCmdTarget


@dataclass(frozen=True)
class HardwareOutputGates:
    cli_enable: bool = False
    environment_enable: bool = False
    profile_enable: bool = False
    compile_time_enable: bool = False

    @property
    def all_enabled(self) -> bool:
        return self.cli_enable and self.environment_enable and self.profile_enable and self.compile_time_enable


@dataclass
class DryRunUnitreeBackend:
    """Records targets; it never imports DDS/SDK2 and never sends LowCmd."""
    motor_output_enabled: bool = False
    lowcmd_published: bool = False
    last_target: LowCmdTarget | None = None

    def receive_low_state(self) -> None:
        return None

    def send_low_cmd(self, _target: Any) -> None:
        self.lowcmd_published = False
        return None

    def send_low_cmd_target(self, target: LowCmdTarget) -> None:
        # Retain the semantic target for logs/tests; this is not a motor send.
        self.last_target = target
        self.lowcmd_published = False

    def stop(self) -> None:
        self.lowcmd_published = False

    def check_control_mode(self) -> bool: return False
    def release_motion_control(self) -> None: return None
    def remote_stop(self) -> None: return None


class UnitreeSdk2Backend:
    """Runtime-facing SDK2 bridge seam; output remains fail-closed by default.

    The C++ bridge under ``runtime/g1_sdk2_bridge`` contains the official HG
    LowState/LowCmd and MotionSwitcher implementation behind an explicit
    compile-time gate.  State reception and command serialization use the same
    versioned local IPC boundary; Python never constructs DDS messages.
    """

    def __init__(self, profile_path: str | Path, *, cli_enable: bool = False, transport=None, bridge_command: Sequence[str] | None = None, compile_time_enable: bool = False):
        profile = load_hardware_profile(profile_path)
        require_real_mode(profile)
        environment_enable = os.environ.get("G1_ENABLE_LOW_LEVEL_OUTPUT") == "EXPLICITLY_AUTHORIZED"
        profile_enable = bool(profile.get("safety", {}).get("real_mode_authorized", False))
        self.gates = HardwareOutputGates(cli_enable, environment_enable, profile_enable, bool(compile_time_enable))
        if transport is None:
            command = list(bridge_command or profile.get("sdk2", {}).get("bridge_command", ()))
            if not command or any(str(item).upper() == "PENDING" for item in command):
                raise RuntimeError("resolved hardware profile must provide sdk2.bridge_command")
            transport = StdioBridgeTransport(command)
        self._bridge = Sdk2RuntimeBridge(transport, allow_output=self.gates.all_enabled)

    def receive_low_state(self):
        """Receive the C++ LowStateSnapshot and return semantic G1State."""
        return self._bridge.receive_g1_state()

    def receive_low_state_snapshot(self):
        return self._bridge.receive_low_state_snapshot()

    def send_low_cmd_target(self, target: LowCmdTarget) -> None:
        self._bridge.send_low_cmd_target(target)

    def send_falcon_target(self, joint_target: Any, kp: Any, kd: Any, *, mode_machine: int, mode_pr: int) -> None:
        from .sdk2_ipc import falcon_target_to_low_cmd

        self.send_low_cmd_target(falcon_target_to_low_cmd(joint_target, kp, kd, mode_machine=mode_machine, mode_pr=mode_pr))

    def stop(self) -> None:
        self._bridge.close()


def create_backend(*, dry_run: bool = True, no_motor_output: bool = True, interface: str = "lo", profile_path: str | Path | None = None, cli_enable: bool = False):
    if dry_run or no_motor_output:
        return DryRunUnitreeBackend(False)
    if profile_path is None:
        raise RuntimeError("REAL mode requires config/hardware_profile.yaml")
    return UnitreeSdk2Backend(profile_path, cli_enable=cli_enable)
