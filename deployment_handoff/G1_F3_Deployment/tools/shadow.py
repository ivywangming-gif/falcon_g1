#!/usr/bin/env python3
"""Run the hardware-free real-state -> frozen-control Shadow chain.

Shadow mode consumes deterministic sensor-shaped samples, records the exact
observation and command contracts, and never constructs a Unitree transport.
It is an interface regression, not a claim of walking or pushing success.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Iterable

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.falcon_runtime import FalconRuntime  # noqa: E402
from runtime.real_state_provider import ShadowPipeline, build_planar_states, load_robot_tag_offset  # noqa: E402
from runtime.reposition_controller import RepositionExecutor  # noqa: E402
from runtime.sdk2_ipc import LowStateSnapshot  # noqa: E402
from runtime.sdk2_bridge_runtime import Sdk2RuntimeBridge, StdioBridgeTransport  # noqa: E402
from runtime.uwb_provider import LinkTrackSerialProvider, LinkTrackTagAggregator, UwbState, _rotation_z  # noqa: E402


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.asarray((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy), dtype=np.float32)


def _load_falcon_config() -> tuple[dict[str, Any], np.ndarray]:
    config = yaml.safe_load((ROOT / "config/g1_29dof_falcon.yaml").read_text(encoding="utf-8"))
    q_upper = np.asarray(json.loads((ROOT / "config/golden_q_upper.json").read_text(encoding="utf-8"))["angles_rad"], dtype=np.float32)
    return config, q_upper


def _mock_pair(index: int, *, box_xy: Iterable[float] = (0.0, 0.0), root_xy: Iterable[float] | None = None, box_yaw: float = 0.0, robot_yaw: float | None = None, tick_offset: int = 0, offset_root_m: Iterable[float] = (0.08, 0.0, 0.18)) -> tuple[UwbState, LowStateSnapshot]:
    """Create sensor-shaped samples with nonzero yaw rate and tilt."""
    t = (int(index) + 1) * 0.02
    yaw = 0.10 + 0.025 * math.sin(0.5 * t) if robot_yaw is None else float(robot_yaw)
    yaw_rate = 0.0125 * math.cos(0.5 * t)
    root = np.asarray(tuple(root_xy if root_xy is not None else (float(0.25 * t), 0.01 * math.sin(t))), dtype=np.float64)
    offset = np.asarray(tuple(offset_root_m), dtype=np.float64)
    offset_world = _rotation_z(yaw) @ offset
    root_position = np.asarray((root[0], root[1], 0.82), dtype=np.float64)
    root_velocity = np.asarray((0.25, 0.01 * math.cos(t), 0.0), dtype=np.float64)
    tag_velocity = root_velocity + np.asarray((-yaw_rate * offset_world[1], yaw_rate * offset_world[0], 0.0), dtype=np.float64)
    tag_position = root_position + offset_world
    box = np.asarray(tuple(box_xy), dtype=np.float64)
    box_velocity = np.asarray((0.22, 0.0, 0.0), dtype=np.float64)
    imu = _quat_from_rpy(0.035 * math.sin(t), -0.025 * math.cos(t), yaw)
    config, _ = _load_falcon_config()
    q = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float32)
    dq = (0.01 * np.sin(np.arange(29, dtype=np.float32) + float(t))).astype(np.float32)
    snapshot = LowStateSnapshot(
        q=q,
        dq=dq,
        tau_est=np.zeros(29, dtype=np.float32),
        imu_quaternion_wxyz=imu,
        imu_gyroscope=np.asarray((0.0, 0.0, yaw_rate), dtype=np.float32),
        imu_accelerometer=np.asarray((0.0, 0.0, 9.81), dtype=np.float32),
        imu_rpy=np.asarray((0.035 * math.sin(t), -0.025 * math.cos(t), yaw), dtype=np.float32),
        tick_ms=int(round(t * 1000.0)) + int(tick_offset),
        mode_machine=5,
        mode_pr=0,
        crc_valid=True,
        finite=True,
    )
    state = UwbState(
        timestamp_s=t,
        robot_position_m=tag_position,
        robot_velocity_mps=tag_velocity,
        robot_yaw_rad=None,
        box_center_m=np.asarray((box[0], box[1], 0.40), dtype=np.float64),
        box_velocity_mps=box_velocity,
        box_yaw_rad=float(box_yaw),
        box_yaw_rate_radps=0.01,
        robot_tag_id=101,
        box_tag_ids=(201, 202),
        source="MOCK_SENSOR_SHADOW",
    )
    return state, snapshot


def _summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": row.get("status"),
        "safe_stop": row.get("safe_stop"),
        "safe_stop_reason": row.get("safe_stop_reason"),
        "timestamp_s": row.get("timestamp_s"),
        "effective_command": row.get("effective_command"),
        "joint_target_finite": row.get("joint_target") is not None and bool(np.isfinite(np.asarray(row["joint_target"], dtype=np.float64)).all()),
        "observation_shape": [len(row["observation_320"])] if row.get("observation_320") is not None else None,
        "falcon_observation_shape": [len(row["falcon_observation_575"])] if row.get("falcon_observation_575") is not None else None,
        "history_shapes": row.get("history_shapes"),
        "contact_slots_raw": row.get("contact_slots_raw"),
        "state": row.get("state"),
        "lowcmd_published": False,
    }


def run_full_shadow(*, samples: int, fault_test: bool = False, config_path: Path | None = None) -> dict[str, Any]:
    pipeline = ShadowPipeline(ROOT, config_path=config_path)
    mock_offset = np.asarray((0.08, 0.0, 0.18), dtype=np.float64)
    if config_path is None and str(pipeline.config.get("mode", "")).upper() == "MOCK":
        # The package config deliberately keeps a zero site calibration.  The
        # offline fixture uses a known nonzero offset to prove the transform
        # rather than silently testing tag==root.
        pipeline.root_offset = mock_offset
    first_state, first_snapshot = _mock_pair(0)
    pipeline.configure_reference(face="rear", start_box_se2=(float(first_state.box_center_m[0]), float(first_state.box_center_m[1]), 0.0), length_m=4.2, uwb_state=first_state, snapshot=first_snapshot)
    rows: list[dict[str, Any]] = []
    safe_stop_rows = 0
    for index in range(max(1, int(samples))):
        state, snapshot = _mock_pair(index, box_xy=(0.22 * index * 0.02, 0.0))
        if fault_test and index == max(1, int(samples)) // 2:
            duplicate = dict(snapshot.__dict__)
            snapshot = LowStateSnapshot(**duplicate)
            # Deliberately preserve the previous tick, so the freshness guard
            # sees a duplicate rather than a fabricated new sample.
            snapshot.tick_ms = int(round(((index) * 0.02) * 1000.0))
        result = pipeline.step(state, snapshot, gait_phase_fraction=(index * 0.02 * 1.1) % 1.0)
        rows.append(_summary(result))
        safe_stop_rows += int(bool(result.get("safe_stop")))
        if result.get("safe_stop"):
            break
    return {
        "status": "PASS_INTERFACE_ONLY" if rows and not fault_test and safe_stop_rows == 0 else ("PASS_FAULT_STOP" if fault_test and safe_stop_rows >= 1 else "FAIL"),
        "mode": "full",
        "samples_requested": int(samples),
        "samples_processed": len(rows),
        "rows": rows,
        "source_stats": pipeline.stats(),
        "root_transform_fixture": {"offset_root_m": mock_offset.tolist(), "nonzero_offset_exercised": bool(np.linalg.norm(pipeline.root_offset) > 0.0)},
        "observation_contract": {"c4_dim": 320, "c4_history": [10, 32], "falcon_dim": 575, "falcon_history": [5, 115], "contact_slots": "D-zero before normalizer"},
        "motor_output": {"enabled": False, "lowcmd_published": False},
        "physics_success_claim": False,
    }


def run_straight_walk_shadow(*, samples: int) -> dict[str, Any]:
    config, q_upper = _load_falcon_config()
    falcon = FalconRuntime(ROOT / "models/falcon_g1_29dof.onnx", q_upper, config)
    commands = []
    for index in range(max(2, int(samples))):
        _, snapshot = _mock_pair(index)
        command = np.asarray((0.3, 0.0, 0.0), dtype=np.float32) if index < int(samples) - 3 else np.zeros(3, dtype=np.float32)
        result = falcon.infer(base_ang_vel_b=snapshot.imu_gyroscope, projected_gravity_b=np.asarray((0.0, 0.0, -1.0)), command=command, joint_position=snapshot.q, joint_velocity=snapshot.dq)
        commands.append({"command": command.tolist(), "joint_target_finite": bool(np.isfinite(result["joint_target"]).all()), "joint_target_norm": float(np.linalg.norm(result["joint_target"]))})
    return {"status": "PASS_INTERFACE_ONLY" if all(row["joint_target_finite"] for row in commands) else "FAIL", "mode": "straight-walk", "commands": commands, "requested_command": [0.3, 0.0, 0.0], "stop_command": [0.0, 0.0, 0.0], "lowcmd_published": False, "physical_gait_success_claim": False}


def run_p_control_shadow() -> dict[str, Any]:
    executor = RepositionExecutor()
    route = np.asarray(((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)), dtype=np.float64)
    executor.begin(route, "rear", "right")
    commands: list[list[float]] = []
    phases: list[str] = []
    template_error = {"tangent_error_m": 0.0, "normal_error_m": 0.0, "yaw_error_rad": 0.0}
    for _ in range(40):
        current = executor.phase
        root_xy = route[0] if current in {"SETTLE"} else route[-1]
        kwargs: dict[str, Any] = {
            "robot_xy": root_xy,
            "robot_yaw": 0.0,
            "box_speed_mps": 0.0,
            "box_yaw_rate_radps": 0.0,
            "command": (0.0, 0.0, 0.0),
            "robot_box_contact_max_n": 0.0,
        }
        if current in {"RELEASE", "PRE_ATTACH", "ENGAGE"}:
            kwargs.update(target_xy=route[-1], target_yaw=0.0)
        if current in {"PRE_ATTACH", "ENGAGE"}:
            kwargs["template_error"] = template_error
        if current == "ENGAGE":
            kwargs["engage_progress_m"] = 0.02
        command, phase, _ = executor.step(**kwargs)
        commands.append(np.asarray(command).tolist()); phases.append(phase)
        if executor.phase == "PUSH":
            break
    finite = bool(np.isfinite(np.asarray(commands, dtype=np.float64)).all())
    return {"status": "PASS_INTERFACE_ONLY" if finite and executor.phase == "PUSH" else "FAIL", "mode": "p-control", "phase_after_reacquire": executor.phase, "phases_seen": list(dict.fromkeys(phases)), "command_count": len(commands), "all_commands_finite": finite, "lowcmd_published": False, "physics_waypoint_success_claim": False}


def _segment_face(face: str, box_xy: np.ndarray) -> tuple[np.ndarray, float]:
    if face == "rear":
        return box_xy + np.asarray((-0.82, -0.03)), 0.0
    if face == "right":
        return box_xy + np.asarray((0.0, -0.82)), -math.pi / 2.0
    return box_xy + np.asarray((-0.82, -0.03)), 0.0


def run_f3_supervisor_shadow(*, samples_per_segment: int = 8) -> dict[str, Any]:
    plan = json.loads((ROOT / "plan/F3_3M_ACCESS_AWARE_PLAN.json").read_text(encoding="utf-8"))
    pipeline = ShadowPipeline(ROOT)
    pipeline.root_offset = np.asarray((0.08, 0.0, 0.18), dtype=np.float64)
    segments = (("rear", 4.2, np.asarray((0.0, 0.0))), ("right", 0.7, np.asarray((4.2, 0.0))), ("rear", 3.0, np.asarray((4.2, 0.7))))
    rows = []
    global_index = 0
    repositions = 0
    for segment_index, (face, length, start) in enumerate(segments):
        first_box = start.copy()
        first_root, first_yaw = _segment_face(face, first_box)
        state, snapshot = _mock_pair(global_index, box_xy=first_box, root_xy=first_root, box_yaw=0.0, robot_yaw=first_yaw)
        pipeline.configure_reference(face=face, start_box_se2=(start[0], start[1], 0.0), length_m=length, uwb_state=state, snapshot=snapshot)
        for local_index in range(max(2, int(samples_per_segment))):
            progress = length * local_index / float(max(1, int(samples_per_segment) - 1))
            box_xy = start + (np.asarray((progress, 0.0)) if face != "right" else np.asarray((0.0, progress)))
            root_xy, root_yaw = _segment_face(face, box_xy)
            state, snapshot = _mock_pair(global_index, box_xy=box_xy, root_xy=root_xy, box_yaw=0.0, robot_yaw=root_yaw)
            result = pipeline.step(state, snapshot, gait_phase_fraction=(global_index * 0.02) % 1.0)
            rows.append({"segment": segment_index + 1, "face": face, "phase": "PUSH", "progress_m": progress, "status": result["status"], "safe_stop": result["safe_stop"], "command": result.get("effective_command")})
            global_index += 1
        if segment_index < 2:
            repositions += 1
            case = plan.get("cases", [])[segment_index]
            route = np.asarray(case.get("planned_base_xy", []), dtype=np.float64)
            if len(route) < 2:
                return {"status": "FAIL", "mode": "f3", "reason": "MISSING_REPOSITION_ROUTE", "rows": rows, "lowcmd_published": False}
            executor = RepositionExecutor()
            executor.begin(route, face, segments[segment_index + 1][0])
            template_error = {"tangent_error_m": 0.0, "normal_error_m": 0.0, "yaw_error_rad": 0.0}
            for _ in range(40):
                current = executor.phase
                kwargs: dict[str, Any] = {
                    "robot_xy": route[0] if current == "SETTLE" else route[-1],
                    "robot_yaw": 0.0,
                    "box_speed_mps": 0.0,
                    "box_yaw_rate_radps": 0.0,
                    "command": (0.0, 0.0, 0.0),
                    "robot_box_contact_max_n": 0.0,
                }
                if current in {"RELEASE", "PRE_ATTACH", "ENGAGE"}:
                    kwargs.update(target_xy=route[-1], target_yaw=0.0)
                if current in {"PRE_ATTACH", "ENGAGE"}:
                    kwargs["template_error"] = template_error
                if current == "ENGAGE":
                    kwargs["engage_progress_m"] = 0.02
                command, phase, _ = executor.step(**kwargs)
                rows.append({"segment": segment_index + 1, "phase": phase, "command": np.asarray(command).tolist(), "safe_stop": False})
                if executor.phase == "PUSH":
                    break
            if executor.phase != "PUSH":
                return {"status": "FAIL", "mode": "f3", "reason": f"REPOSITION_{segment_index + 1}_{executor.phase}", "rows": rows, "lowcmd_published": False}
    return {"status": "PASS_INTERFACE_ONLY", "mode": "f3", "push_segments": 3, "reposition_segments": repositions, "rows": rows, "plan_schema": plan.get("schema"), "full_f3_physics_replay": "NOT_RUN", "root_transform_fixture": {"offset_root_m": pipeline.root_offset.tolist(), "nonzero_offset_exercised": True}, "lowcmd_published": False, "physical_task_success_claim": False}


def _pending(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(_pending(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_pending(item) for item in value)
    return value is None or value == "" or str(value).upper().startswith("PENDING")


def _live_uwb_section(payload: Mapping[str, Any]) -> dict[str, Any]:
    section = dict(payload.get("uwb", payload)) if isinstance(payload.get("uwb", payload), Mapping) else {}
    if "provider" not in section:
        section["provider"] = payload.get("uwb_provider", "")
    if "serial_device" not in section:
        section["serial_device"] = payload.get("serial_device", "")
    if "baudrate" not in section:
        section["baudrate"] = payload.get("uwb_baudrate", 921600)
    if "timeout_s" not in section:
        section["timeout_s"] = payload.get("uwb_timeout_s", 0.10)
    if "timestamp_scale_s" not in section:
        section["timestamp_scale_s"] = payload.get("uwb_timestamp_scale_s", 0.001)
    return section


def _live_bridge_command(payload: Mapping[str, Any]) -> list[str]:
    sdk = payload.get("sdk2", {}) if isinstance(payload.get("sdk2", {}), Mapping) else {}
    network = payload.get("network", {}) if isinstance(payload.get("network", {}), Mapping) else {}
    command = list(sdk.get("bridge_command", payload.get("sdk2_bridge_command", ())))
    if not command or _pending(command):
        raise RuntimeError("resolved sdk2.bridge_command is required for live Shadow")
    if "--readonly" not in command and "--live-readonly" not in command:
        command.append("--readonly")
    interface = network.get("robot_network_interface", payload.get("network_interface", ""))
    domain = network.get("dds_domain", payload.get("dds_domain", 0))
    if _pending(interface):
        raise RuntimeError("resolved robot network interface is required for live Shadow")
    if "--interface" not in command:
        command.extend(("--interface", str(interface)))
    if "--domain" not in command:
        command.extend(("--domain", str(int(domain))))
    return [str(item) for item in command]


def run_live_shadow(*, profile_path: Path, duration_s: float, output: Path, face: str = "rear", length_m: float = 4.2, start_box_se2: Iterable[float] = (0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Run the real sensor providers in read-only Shadow mode.

    This function is intentionally never called by offline self-check.  It
    opens only the configured UWB serial reader and SDK2 LowState subscriber;
    the Python side uses ``allow_output=False`` and never sends IPC command
    frames.
    """
    payload = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    section = _live_uwb_section(payload)
    device = section.get("serial_device")
    robot_tag_id = section.get("robot_tag_id")
    box_tag_ids = section.get("box_tag_ids")
    if _pending(device) or _pending(robot_tag_id) or _pending(box_tag_ids) or not isinstance(box_tag_ids, (list, tuple)) or len(box_tag_ids) != 2:
        raise RuntimeError("resolved UWB serial path and three Tag IDs are required")
    offsets = section.get("box_tag_offsets_local_m")
    if isinstance(offsets, Mapping) and not all(str(tag) in offsets for tag in box_tag_ids):
        values = list(offsets.values())
        if len(values) == 2:
            offsets = {str(box_tag_ids[0]): values[0], str(box_tag_ids[1]): values[1]}
    if _pending(offsets):
        raise RuntimeError("resolved calibrated box tag offsets are required")
    translation = section.get("uwb_to_world_translation_m")
    yaw = section.get("uwb_to_world_yaw_rad")
    if _pending(translation) or _pending(yaw):
        raise RuntimeError("resolved UWB-to-WORLD calibration is required")
    aggregator = LinkTrackTagAggregator(
        robot_tag_id=int(robot_tag_id),
        box_tag_ids=(int(box_tag_ids[0]), int(box_tag_ids[1])),
        uwb_to_world_translation_m=translation,
        uwb_to_world_yaw_rad=float(yaw),
        box_tag_offsets_local_m=offsets,
        max_tag_age_s=float(section.get("max_tag_age_s", 0.20)),
    )
    provider = LinkTrackSerialProvider(str(device), baudrate=int(section.get("baudrate", 921600)), timeout_s=float(section.get("timeout_s", 0.10)), timestamp_scale_s=float(section.get("timestamp_scale_s", 0.001)))
    transport = StdioBridgeTransport(_live_bridge_command(payload))
    bridge = Sdk2RuntimeBridge(transport, allow_output=False)
    pipeline = ShadowPipeline(ROOT, config_path=profile_path)
    state_queue: queue.Queue[UwbState] = queue.Queue(maxsize=8)
    lowstate_queue: queue.Queue[LowStateSnapshot] = queue.Queue(maxsize=8)
    stop = threading.Event()
    errors: list[str] = []

    def put_latest(target: queue.Queue, value: Any) -> None:
        try:
            target.put_nowait(value)
        except queue.Full:
            try:
                target.get_nowait()
            except queue.Empty:
                pass
            target.put_nowait(value)

    def read_uwb() -> None:
        try:
            provider.open()
            deadline = time.monotonic() + float(duration_s)
            for packet in provider.packets(duration_s=duration_s):
                if stop.is_set() or time.monotonic() >= deadline:
                    break
                state = aggregator.update(packet)
                if state is not None:
                    put_latest(state_queue, state)
        except Exception as exc:  # pragma: no cover - live hardware path
            errors.append(f"UWB:{type(exc).__name__}:{exc}")
        finally:
            provider.close()

    def read_lowstate() -> None:
        try:
            deadline = time.monotonic() + float(duration_s)
            while not stop.is_set() and time.monotonic() < deadline:
                put_latest(lowstate_queue, bridge.receive_low_state_snapshot(timeout_s=1.0))
        except Exception as exc:  # pragma: no cover - live hardware path
            errors.append(f"LOWSTATE:{type(exc).__name__}:{exc}")

    uwb_thread = threading.Thread(target=read_uwb, name="uwb-shadow-reader", daemon=True)
    lowstate_thread = threading.Thread(target=read_lowstate, name="lowstate-shadow-reader", daemon=True)
    uwb_thread.start(); lowstate_thread.start()
    started = time.monotonic()
    latest_state = None
    latest_snapshot = None
    last_pair: tuple[float, int] | None = None
    rows: list[dict[str, Any]] = []
    try:
        while time.monotonic() - started < float(duration_s):
            try:
                latest_state = state_queue.get(timeout=0.05)
            except queue.Empty:
                pass
            try:
                latest_snapshot = lowstate_queue.get(timeout=0.05)
            except queue.Empty:
                pass
            if latest_state is None or latest_snapshot is None:
                continue
            pair = (float(latest_state.timestamp_s), int(latest_snapshot.tick_ms))
            if pair == last_pair:
                continue
            last_pair = pair
            if not pipeline.reference_configured:
                pipeline.configure_reference(face=face, start_box_se2=start_box_se2, length_m=length_m, uwb_state=latest_state, snapshot=latest_snapshot)
            result = pipeline.step(latest_state, latest_snapshot, gait_phase_fraction=((time.monotonic() - started) * 0.5) % 1.0)
            rows.append(_summary(result))
            if result.get("safe_stop"):
                stop.set()
                break
    finally:
        stop.set()
        uwb_thread.join(timeout=1.0); lowstate_thread.join(timeout=1.0)
        bridge.close()
    status = "PASS_INTERFACE_ONLY" if rows and not any(row.get("safe_stop") for row in rows) else ("SAFE_STOP" if rows else "NOT_RUN_NO_LIVE_SAMPLE")
    report = {
        "schema": "G1_F3_LIVE_SHADOW.v1",
        "status": status,
        "profile": str(profile_path),
        "rows": rows,
        "samples_processed": len(rows),
        "source_stats": pipeline.stats(),
        "errors": errors,
        "lowcmd_published": False,
        "real_motor_test": "NOT_RUN",
        "hardware_observation_test": "LIVE_INTERFACE_ONLY" if rows else "NOT_RUN",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(default_mode: str | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "straight-walk", "p-control", "f3"), default=default_mode or "full")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--samples-per-segment", type=int, default=8)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "results/shadow_report.json")
    parser.add_argument("--fault-test", action="store_true")
    parser.add_argument("--live", action="store_true", help="open configured UWB serial and SDK2 LowState read-only providers")
    parser.add_argument("--profile", type=Path, default=None, help="resolved hardware profile/config for --live")
    parser.add_argument("--duration", type=float, default=30.0, help="live Shadow wall-clock duration")
    parser.add_argument("--face", choices=("rear", "front", "right", "left"), default="rear")
    parser.add_argument("--length-m", type=float, default=4.2)
    parser.add_argument("--start-box-se2", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    args = parser.parse_args()
    if args.live:
        if args.profile is None:
            parser.error("--live requires --profile")
        try:
            report = run_live_shadow(profile_path=args.profile, duration_s=args.duration, output=args.output, face=args.face, length_m=args.length_m, start_box_se2=args.start_box_se2)
        except Exception as exc:
            report = {"schema": "G1_F3_LIVE_SHADOW.v1", "status": "NOT_RUN", "reason": f"{type(exc).__name__}:{exc}", "lowcmd_published": False, "real_motor_test": "NOT_RUN"}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 2
    elif args.mode == "full":
        report = run_full_shadow(samples=args.samples, fault_test=args.fault_test, config_path=args.config)
    elif args.mode == "straight-walk":
        report = run_straight_walk_shadow(samples=args.samples)
    elif args.mode == "p-control":
        report = run_p_control_shadow()
    else:
        report = run_f3_supervisor_shadow(samples_per_segment=args.samples_per_segment)
    report["schema"] = "G1_F3_SHADOW_REGRESSION.v1"
    report["hardware"] = {"uwb": "MOCK_ONLY", "g1": "MOCK_ONLY", "real_lowstate": "NOT_RUN", "lowcmd_published": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if str(report.get("status", "")).startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
