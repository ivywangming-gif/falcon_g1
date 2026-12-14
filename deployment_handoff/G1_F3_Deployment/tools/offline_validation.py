#!/usr/bin/env python3
"""Run all hardware-free deployment checks.

This verifies software contracts only.  It does not start a serial port,
network socket, DDS participant, Unitree SDK, or MuJoCo physics loop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import struct
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.c4_runtime import C4Runtime  # noqa: E402
from runtime.falcon_runtime import FalconRuntime  # noqa: E402
from runtime.observation import BoxPlanarState, RobotPlanarState  # noqa: E402
from runtime.reposition_controller import RepositionExecutor  # noqa: E402
from runtime.real_state_provider import LowStateFreshnessTracker, RootFrameTransform  # noqa: E402
from runtime.sdk2_ipc import decode_state, encode_state  # noqa: E402
from runtime.uwb_provider import (  # noqa: E402
    ANCHOR_FRAME0_LENGTH,
    LinkTrackNodeFrame2,
    LinkTrackStreamParser,
    LinkTrackTagAggregator,
    MockUwbProvider,
    uwb_state_to_planar_states,
)
from shadow import (  # noqa: E402
    _mock_pair,
    run_f3_supervisor_shadow,
    run_full_shadow,
    run_p_control_shadow,
    run_straight_walk_shadow,
)


def _robot_state(state) -> RobotPlanarState:
    yaw = float(state.robot_yaw_rad or 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    world_v = np.asarray(state.robot_velocity_mps[:2], dtype=np.float64)
    body_v = np.asarray((c * world_v[0] + s * world_v[1], -s * world_v[0] + c * world_v[1]))
    return RobotPlanarState(
        world_xy_m=np.asarray(state.robot_position_m[:2], dtype=np.float64),
        yaw_rad=yaw,
        velocity_body_mps=body_v,
        yaw_rate_radps=0.0,
        gravity_body=np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
        timestamp_s=float(state.timestamp_s),
    )


def _box_state(state) -> BoxPlanarState:
    return BoxPlanarState(
        center_world_xy_m=np.asarray(state.box_center_m[:2], dtype=np.float64),
        yaw_rad=float(state.box_yaw_rad or 0.0),
        velocity_world_mps=np.asarray(state.box_velocity_mps[:2], dtype=np.float64),
        yaw_rate_radps=float(state.box_yaw_rate_radps),
        timestamp_s=float(state.timestamp_s),
    )


def _timing_summary(samples_s: list[float], target_hz: float) -> dict:
    values_ms = np.asarray(samples_s, dtype=np.float64) * 1000.0
    if values_ms.size == 0:
        return {
            "samples": 0,
            "target_hz": float(target_hz),
            "measurement": "time.perf_counter wall time around one frozen inference call",
        }
    steady = values_ms[1:] if values_ms.size > 1 else values_ms
    return {
        "samples": int(values_ms.size),
        "warmup_samples_excluded": int(values_ms.size > 1),
        "target_hz": float(target_hz),
        "first_ms": float(values_ms[0]),
        "steady_mean_ms": float(np.mean(steady)),
        "steady_p50_ms": float(np.percentile(steady, 50.0)),
        "steady_p95_ms": float(np.percentile(steady, 95.0)),
        "steady_max_ms": float(np.max(steady)),
        "measurement": "time.perf_counter wall time around one frozen inference call",
    }


def run_c4_replay(trace_path: Path) -> dict:
    provider = MockUwbProvider.from_mujoco_trace(trace_path)
    first = provider.states[0]
    first_robot, first_box = uwb_state_to_planar_states(first)
    c4 = C4Runtime(ROOT / "models/C4_checkpoint_3100.pt")
    c4.configure_reference(
        face="rear",
        start_box_se2=np.asarray((first.box_center_m[0], first.box_center_m[1], first.box_yaw_rad or 0.0)),
        length_m=4.2,
        robot=first_robot,
        box=first_box,
    )
    rows = []
    timings_s: list[float] = []
    for state in provider:
        robot, box = uwb_state_to_planar_states(state)
        started = time.perf_counter()
        output = c4.step(robot, box, gait_phase_fraction=(state.timestamp_s * 0.5) % 1.0)
        timings_s.append(time.perf_counter() - started)
        raw = np.asarray(output["observation_320"])
        normalized = np.asarray(output["normalized_observation_320"])
        action = np.asarray(output["raw_action_3"])
        if raw.shape != (320,) or normalized.shape != (320,) or action.shape != (3,):
            raise AssertionError("C4 shape contract failed")
        if not np.isfinite(raw).all() or not np.isfinite(normalized).all() or not np.isfinite(action).all():
            raise AssertionError("C4 produced non-finite output")
        if not np.array_equal(raw[17:21], np.zeros(4, dtype=np.float32)):
            raise AssertionError("C4 contact/force slots are not D-zero")
        rows.append({
            "timestamp_s": float(state.timestamp_s),
            "observation_shape": list(raw.shape),
            "history_shape": output["history_shape"],
            "contact_slots_raw": raw[17:21].tolist(),
            "command": np.asarray(output["effective_command"]).tolist(),
            "sigma_m": float(output["reference"]["sigma_m"]),
        })
    return {
        "status": "PASS_INTERFACE_ONLY",
        "observation_builder": "runtime.observation.GeneralObservationBuilder",
        "history_shape": [10, 32],
        "flattened_observation_dim": 320,
        "normalizer_applied_once": True,
        "contact_force_contract": "D-zero before frozen normalizer",
        "rows": len(rows),
        "first": rows[0],
        "last": rows[-1],
        "cpu_inference_timing": _timing_summary(timings_s, target_hz=10.0),
        "physics_success_claim": False,
    }


def _put_int24(buffer: bytearray, offset: int, value: int) -> None:
    buffer[offset:offset + 3] = int(value).to_bytes(3, "little", signed=True)


def run_uwb_protocol_check() -> dict:
    frame = bytearray(119)
    frame[0:2] = bytes((0x55, 0x04))
    frame[2:4] = (119).to_bytes(2, "little")
    frame[4] = 1
    frame[5] = 7
    frame[6:10] = (1234).to_bytes(4, "little")
    for i, value in enumerate((1000, -2000, 3000)):
        _put_int24(frame, 13 + 3 * i, value)
    for i, value in enumerate((10000, -20000, 30000)):
        _put_int24(frame, 22 + 3 * i, value)
    struct.pack_into("<4f", frame, 82, 1.0, 0.0, 0.0, 0.0)
    frame[-1] = sum(frame[:-1]) & 0xFF
    decoded = LinkTrackNodeFrame2().parse(bytes(frame))
    stream = LinkTrackStreamParser()
    streamed = stream.feed(bytes(frame[:37])) + stream.feed(bytes(frame[37:]))
    # NodeFrame1 is the normal single-receiver multi-node contract.
    node_positions = {
        101: np.asarray((1.0, 2.0, 0.0)),
        201: np.asarray((3.733, 4.917, 0.0)),
        202: np.asarray((4.267, 5.083, 0.0)),
    }
    node_frame = bytearray(27 + 18 * len(node_positions) + 1)
    node_frame[0:2] = bytes((0x55, 0x03))
    node_frame[2:4] = len(node_frame).to_bytes(2, "little")
    node_frame[4] = 1
    node_frame[5] = 9
    node_frame[6:10] = (2000).to_bytes(4, "little")
    node_frame[10:14] = (2000).to_bytes(4, "little")
    node_frame[24:26] = (5000).to_bytes(2, "little")
    node_frame[26] = len(node_positions)
    for index, (tag_id, position) in enumerate(node_positions.items()):
        offset = 27 + 18 * index
        node_frame[offset] = 2
        node_frame[offset + 1] = tag_id
        for axis, value in enumerate(position):
            _put_int24(node_frame, offset + 2 + 3 * axis, int(round(float(value) * 1000.0)))
    node_frame[-1] = sum(node_frame[:-1]) & 0xFF
    node_decoded = LinkTrackStreamParser().feed(bytes(node_frame))
    node_packet = node_decoded[0]
    aggregator = LinkTrackTagAggregator(
        robot_tag_id=101,
        box_tag_ids=(201, 202),
        box_tag_offsets_local_m={"201": (-0.28, 0.0, 0.0), "202": (0.28, 0.0, 0.0)},
    )
    aggregate_state = aggregator.update(node_packet, robot_yaw_rad=0.1)

    # AnchorFrame0 has no length field; the official parser uses the 0xEE tail.
    anchor_frame = bytearray(ANCHOR_FRAME0_LENGTH)
    anchor_frame[0:2] = bytes((0x55, 0x00))
    for index in range(30):
        anchor_frame[2 + 27 * index] = 0xFF
    for index, (tag_id, position) in enumerate(node_positions.items()):
        offset = 2 + 27 * index
        anchor_frame[offset] = tag_id
        anchor_frame[offset + 1] = 2
        for axis, value in enumerate(position):
            _put_int24(anchor_frame, offset + 2 + 3 * axis, int(round(float(value) * 1000.0)))
    anchor_frame[879:883] = (2000).to_bytes(4, "little")
    anchor_frame[887:889] = (5000).to_bytes(2, "little")
    anchor_frame[889:893] = (2000).to_bytes(4, "little")
    anchor_frame[893] = 9
    anchor_frame[894] = 1
    anchor_frame[-1] = 0xEE
    anchor_stream = LinkTrackStreamParser()
    anchor_streamed = anchor_stream.feed(bytes(anchor_frame[:400])) + anchor_stream.feed(bytes(anchor_frame[400:]))
    pass_value = (
        decoded.tag_id == 7
        and abs(decoded.timestamp_s - 1.234) < 1.0e-9
        and np.allclose(decoded.position_m, (1.0, -2.0, 3.0))
        and np.allclose(decoded.velocity_mps, (1.0, -2.0, 3.0))
        and len(streamed) == 1
        and len(node_decoded) == 1
        and len(node_packet.nodes) == 3
        and aggregate_state is not None
        and np.allclose(aggregate_state.robot_position_m, (1.0, 2.0, 0.0), atol=1.0e-3)
        and np.allclose(aggregate_state.box_center_m[:2], (4.0, 5.0), atol=2.0e-3)
        and abs(float(aggregate_state.robot_yaw_rad) - 0.1) < 1.0e-9
        and len(anchor_streamed) == 1
        and len(anchor_streamed[0].nodes) == 3
    )
    return {
        "status": "PASS_INTERFACE_ONLY" if pass_value else "FAIL",
        "supported_protocols": ["NODE_FRAME1", "ANCHOR_FRAME0", "NODE_FRAME2"],
        "frame_header": [0x55, 0x04],
        "decoded_tag_id": decoded.tag_id,
        "decoded_timestamp_s": decoded.timestamp_s,
        "decoded_position_m": decoded.position_m.tolist(),
        "decoded_velocity_mps": decoded.velocity_mps.tolist(),
        "stream_chunked_decode_count": len(streamed),
        "nodeframe1_nodes": len(node_packet.nodes),
        "anchorframe0_nodes": len(anchor_streamed[0].nodes) if anchor_streamed else 0,
        "aggregated_box_center_m": None if aggregate_state is None else aggregate_state.box_center_m.tolist(),
        "aggregated_box_yaw_rad": None if aggregate_state is None else aggregate_state.box_yaw_rad,
        "robot_yaw_source": "explicit_G1_IMU_argument_in_real_mode",
        "real_serial_test": "NOT_RUN",
    }


def run_falcon_checks() -> dict:
    config = yaml.safe_load((ROOT / "config/g1_29dof_falcon.yaml").read_text(encoding="utf-8"))
    q_upper = np.asarray(json.loads((ROOT / "config/golden_q_upper.json").read_text(encoding="utf-8"))["angles_rad"], dtype=np.float32)
    falcon = FalconRuntime(ROOT / "models/falcon_g1_29dof.onnx", q_upper, config)
    q = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float32)
    dq = np.zeros(29, dtype=np.float32)
    rows = []
    timings_s: list[float] = []
    for command in [np.asarray((0.3, 0.0, 0.0), dtype=np.float32)] * 20 + [np.zeros(3, dtype=np.float32)] * 10:
        started = time.perf_counter()
        result = falcon.infer(
            base_ang_vel_b=np.zeros(3),
            projected_gravity_b=np.asarray((0.0, 0.0, -1.0)),
            command=command,
            joint_position=q,
            joint_velocity=dq,
        )
        timings_s.append(time.perf_counter() - started)
        assert result["observation"].shape == (575,)
        assert result["action"].shape == (29,)
        assert result["joint_target"].shape == (29,)
        assert np.isfinite(result["observation"]).all() and np.isfinite(result["joint_target"]).all()
        rows.append({"command": command.tolist(), "joint_target_max_abs": float(np.max(np.abs(result["joint_target"])))})
    return {
        "status": "PASS_INTERFACE_ONLY",
        "model_input_dim": 575,
        "model_output_dim": 29,
        "ticks": len(rows),
        "zero_stop_ticks": 10,
        "cpu_inference_timing": _timing_summary(timings_s, target_hz=50.0),
        "lowcmd_published": False,
        "physical_gait_success_claim": False,
    }


def run_p_control_check() -> dict:
    executor = RepositionExecutor()
    route = np.asarray(((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)), dtype=np.float64)
    executor.begin(route, "rear", "right")
    commands = []
    for _ in range(5):
        commands.append(executor.step(robot_xy=(0.0, 0.0), robot_yaw=0.0, box_speed_mps=0.0, box_yaw_rate_radps=0.0, command=(0.0, 0.0, 0.0), robot_box_contact_max_n=0.0)[0])
    target = route[-1]
    for _ in range(4):
        commands.append(executor.step(robot_xy=(0.0, 0.0), robot_yaw=0.0, box_speed_mps=0.0, box_yaw_rate_radps=0.0, command=(0.0, 0.0, 0.0), robot_box_contact_max_n=0.0, target_xy=(0.0, 0.0), target_yaw=0.0)[0])
    for _ in range(2):
        commands.append(executor.step(robot_xy=target, robot_yaw=0.0, box_speed_mps=0.0, box_yaw_rate_radps=0.0, command=(0.0, 0.0, 0.0), robot_box_contact_max_n=0.0, target_xy=target, target_yaw=0.0, template_error={"tangent_error_m": 0.0, "normal_error_m": 0.0, "yaw_error_rad": 0.0})[0])
    template_error = {"tangent_error_m": 0.0, "normal_error_m": 0.0, "yaw_error_rad": 0.0}
    for _ in range(3):
        commands.append(executor.step(robot_xy=target, robot_yaw=0.0, box_speed_mps=0.0, box_yaw_rate_radps=0.0, command=(0.0, 0.0, 0.0), robot_box_contact_max_n=0.0, target_xy=target, target_yaw=0.0, template_error=template_error)[0])
    commands.append(executor.step(robot_xy=target, robot_yaw=0.0, box_speed_mps=0.0, box_yaw_rate_radps=0.0, command=(0.0, 0.0, 0.0), robot_box_contact_max_n=0.0, target_xy=target, target_yaw=0.0, template_error=template_error, engage_progress_m=0.02)[0])
    finite = all(np.isfinite(np.asarray(command)).all() for command in commands)
    return {
        "status": "PASS_INTERFACE_ONLY" if finite and executor.phase == "PUSH" else "FAIL",
        "phase_after_reacquire": executor.phase,
        "command_count": len(commands),
        "all_commands_finite": bool(finite),
        "physics_waypoint_success_claim": False,
    }


def run_root_frame_transform_check() -> dict:
    offset = np.asarray((0.20, -0.10, 0.30), dtype=np.float64)
    root = np.asarray((1.25, -0.40, 0.82), dtype=np.float64)
    yaw = 0.73
    root_velocity = np.asarray((0.31, -0.04, 0.0), dtype=np.float64)
    yaw_rate = 0.21
    rotation = np.asarray(((np.cos(yaw), -np.sin(yaw), 0.0), (np.sin(yaw), np.cos(yaw), 0.0), (0.0, 0.0, 1.0)))
    offset_world = rotation @ offset
    tag = root + offset_world
    tag_velocity = root_velocity + np.asarray((-yaw_rate * offset_world[1], yaw_rate * offset_world[0], 0.0))
    recovered_root, recovered_velocity = RootFrameTransform(offset).tag_to_root(tag, tag_velocity, root_yaw_rad=yaw, root_yaw_rate_radps=yaw_rate)
    position_error = float(np.max(np.abs(recovered_root - root)))
    velocity_error = float(np.max(np.abs(recovered_velocity - root_velocity)))
    return {
        "status": "PASS_INTERFACE_ONLY" if position_error < 1.0e-12 and velocity_error < 1.0e-12 else "FAIL",
        "offset_root_m": offset.tolist(),
        "position_error_m": position_error,
        "velocity_error_mps": velocity_error,
        "tag_is_not_root": True,
    }


def run_sdk2_mock_check() -> dict:
    _, snapshot = _mock_pair(0)
    encoded = encode_state(snapshot)
    decoded = decode_state(encoded)
    tracker = LowStateFreshnessTracker()
    first = tracker.accept_snapshot(decoded)
    duplicate = tracker.accept_snapshot(decoded)
    pass_value = first and not duplicate and decoded.q.shape == (29,) and decoded.dq.shape == (29,) and decoded.crc_valid and decoded.finite
    return {
        "status": "PASS_INTERFACE_ONLY" if pass_value else "FAIL",
        "roundtrip_bytes": len(encoded),
        "joint_count": int(decoded.q.size),
        "mode_machine": int(decoded.mode_machine),
        "mode_pr": int(decoded.mode_pr),
        "crc_valid": bool(decoded.crc_valid),
        "duplicate_rejected": int(tracker.stats.duplicates) == 1,
        "freshness": tracker.as_dict(),
        "lowcmd_published": False,
        "real_lowstate_test": "NOT_RUN",
    }


def run_shadow_regression() -> dict:
    full = run_full_shadow(samples=8)
    fault = run_full_shadow(samples=8, fault_test=True)
    walk = run_straight_walk_shadow(samples=8)
    p_control = run_p_control_shadow()
    f3 = run_f3_supervisor_shadow(samples_per_segment=5)
    statuses = {
        "c4_falcon_shadow": full.get("status"),
        "fault_stop_shadow": fault.get("status"),
        "falcon_walk_shadow": walk.get("status"),
        "p_control_shadow": p_control.get("status"),
        "f3_supervisor_shadow": f3.get("status"),
    }
    passed = all(str(value).startswith("PASS") for value in statuses.values())
    return {
        "status": "PASS_INTERFACE_ONLY" if passed else "FAIL",
        "pass": bool(passed),
        "statuses": statuses,
        "c4_falcon_shadow": {"status": full.get("status"), "samples_processed": full.get("samples_processed"), "source_stats": full.get("source_stats"), "observation_contract": full.get("observation_contract"), "lowcmd_published": False},
        "fault_stop_shadow": {"status": fault.get("status"), "safe_stop_rows": sum(bool(row.get("safe_stop")) for row in fault.get("rows", [])), "lowcmd_published": False},
        "falcon_walk_shadow": {"status": walk.get("status"), "ticks": len(walk.get("commands", [])), "lowcmd_published": False},
        "p_control_shadow": {"status": p_control.get("status"), "phase_after_reacquire": p_control.get("phase_after_reacquire"), "lowcmd_published": False},
        "f3_supervisor_shadow": {"status": f3.get("status"), "push_segments": f3.get("push_segments"), "reposition_segments": f3.get("reposition_segments"), "full_f3_physics_replay": f3.get("full_f3_physics_replay"), "lowcmd_published": False},
        "hardware": {"uwb": "MOCK_ONLY", "g1": "MOCK_ONLY", "real_tests": "NOT_RUN"},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, default=ROOT / "data/mock_f3_trace.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/offline_validation_report.json")
    args = parser.parse_args()
    report = {
        "schema": "G1_F3_OFFLINE_VALIDATION.v1",
        "hardware": {"uwb": "NOT_PRESENT", "g1": "NOT_PRESENT", "lowcmd_published": False},
        "c4_observation_replay": run_c4_replay(args.trace),
        "uwb_protocol_mock": run_uwb_protocol_check(),
        "falcon_straight_interface": run_falcon_checks(),
        "p_control_interface": run_p_control_check(),
        "sdk2_mock_interface": run_sdk2_mock_check(),
        "root_frame_transform": run_root_frame_transform_check(),
        "shadow_regression": run_shadow_regression(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    checks = (report["c4_observation_replay"], report["uwb_protocol_mock"], report["falcon_straight_interface"], report["p_control_interface"], report["sdk2_mock_interface"], report["root_frame_transform"], report["shadow_regression"])
    return 0 if all(str(item["status"]).startswith("PASS") for item in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
