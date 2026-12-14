#!/usr/bin/env python3
"""Read Unitree SDK2 LowState through the C++ bridge, never publish LowCmd."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.hardware_profile import load_hardware_profile, require_readonly_monitor_mode  # noqa: E402
from runtime.real_state_provider import LowStateFreshnessTracker  # noqa: E402
from runtime.sdk2_bridge_runtime import Sdk2RuntimeBridge, StdioBridgeTransport  # noqa: E402


def _pending(value) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_pending(item) for item in value)
    return value is None or value == "" or str(value).upper().startswith("PENDING")


def _command(profile: dict) -> list[str]:
    command = list(profile.get("sdk2", {}).get("bridge_command", ()))
    if not command or any(_pending(item) for item in command):
        raise RuntimeError("resolved sdk2.bridge_command is required")
    if "--readonly" not in command and "--live-readonly" not in command:
        command.append("--readonly")
    network = profile.get("network", {})
    if "--interface" not in command:
        command.extend(("--interface", str(network["robot_network_interface"])))
    if "--domain" not in command:
        command.extend(("--domain", str(int(network["dds_domain"]))))
    return command


def _summary(snapshot) -> dict:
    return {
        "tick_ms": snapshot.tick_ms,
        "mode_machine": snapshot.mode_machine,
        "mode_pr": snapshot.mode_pr,
        "crc_valid": snapshot.crc_valid,
        "finite": snapshot.finite,
        "q_min": float(np.min(snapshot.q)),
        "q_max": float(np.max(snapshot.q)),
        "dq_max_abs": float(np.max(np.abs(snapshot.dq))),
        "tau_est_max_abs": float(np.max(np.abs(snapshot.tau_est))),
        "imu_quaternion_wxyz": snapshot.imu_quaternion_wxyz.tolist(),
        "imu_gyroscope": snapshot.imu_gyroscope.tolist(),
        "imu_accelerometer": snapshot.imu_accelerometer.tolist(),
        "lowcmd_published": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "config/hardware_profile.yaml")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    try:
        profile = load_hardware_profile(args.profile)
        require_readonly_monitor_mode(profile)
        command = _command(profile)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"G1_READONLY_TEST=NOT_RUN ({exc})", file=sys.stderr)
        print("REAL_MOTOR_TEST=NOT_RUN", file=sys.stderr)
        return 2
    print("G1_READONLY_TEST=RUNNING", flush=True)
    transport = StdioBridgeTransport(command)
    bridge = Sdk2RuntimeBridge(transport, allow_output=False)
    tracker = LowStateFreshnessTracker(
        expected_period_s=1.0 / max(float(profile.get("sdk2", {}).get("lowstate_expected_rate_hz", 50.0)), 1.0),
        max_age_s=float(profile.get("sdk2", {}).get("max_state_age_ms", 200)) / 1000.0,
    )
    expected_mode_machine = profile.get("sdk2", {}).get("expected_mode_machine")
    expected_mode_pr = profile.get("sdk2", {}).get("expected_mode_pr")
    started = time.monotonic()
    raw_count = 0
    accepted_count = 0
    mode_mismatch_count = 0
    try:
        while time.monotonic() - started < float(args.duration):
            try:
                snapshot = bridge.receive_low_state_snapshot(timeout_s=1.0)
            except TimeoutError:
                print("G1_READONLY_TEST=NO_LOWSTATE_TIMEOUT", file=sys.stderr)
                break
            raw_count += 1
            mode_ok = (expected_mode_machine is None or int(snapshot.mode_machine) == int(expected_mode_machine)) and (expected_mode_pr is None or int(snapshot.mode_pr) == int(expected_mode_pr))
            if not mode_ok:
                mode_mismatch_count += 1
                print(json.dumps({"status": "MODE_MISMATCH", **_summary(snapshot)}, separators=(",", ":")), flush=True)
                continue
            if tracker.accept_snapshot(snapshot):
                accepted_count += 1
                print(json.dumps({"status": "ACCEPTED", **_summary(snapshot)}, separators=(",", ":")), flush=True)
            if args.max_samples > 0 and accepted_count >= args.max_samples:
                break
    finally:
        bridge.close()
    duration = max(time.monotonic() - started, 1.0e-9)
    print(json.dumps({"raw_samples": raw_count, "accepted_samples": accepted_count, "effective_update_rate_hz": accepted_count / duration, "mode_mismatch_samples": mode_mismatch_count, "freshness": tracker.as_dict(), "G1_READONLY_TEST": "COMPLETED", "REAL_MOTOR_TEST": "NOT_RUN", "lowcmd_published": False}, separators=(",", ":")))
    return 0 if accepted_count else 2


if __name__ == "__main__":
    raise SystemExit(main())
