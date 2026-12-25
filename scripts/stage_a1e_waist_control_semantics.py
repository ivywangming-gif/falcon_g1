#!/usr/bin/env python3
"""Direct IsaacLab waist-pitch control-path diagnostic.

The recovered FALCON actor controls every joint except waist_pitch_joint.  The
waist target is replaced by an absolute command so that joint order, sign,
actuator gains, effort limits, and the frozen USD can be inspected without
running PPO or a locomotion task.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DT = 0.005
DECIMATION = 4
VIDEO_FPS = 40.0
WAIST_OFFICIAL_INDEX = 14
RAMP_S = 1.5
HOLD_S = 1.25
INITIAL_HOLD_S = 1.0
PROBE_DEGREES = (0.0, 2.0, 4.0, 6.0, -6.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rpy_wxyz(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, q)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    return 3.0 * value * value - 2.0 * value * value * value


def build_schedule() -> tuple[list[dict], float]:
    segments = [{"kind": "HOLD", "name": "HOLD_0deg", "start": 0.0, "end": INITIAL_HOLD_S, "from_deg": 0.0, "to_deg": 0.0}]
    cursor = INITIAL_HOLD_S
    previous = 0.0
    for target in PROBE_DEGREES[1:]:
        segments.append({
            "kind": "RAMP",
            "name": f"RAMP_{previous:g}_TO_{target:g}deg",
            "start": cursor,
            "end": cursor + RAMP_S,
            "from_deg": previous,
            "to_deg": target,
        })
        cursor += RAMP_S
        segments.append({
            "kind": "HOLD",
            "name": f"HOLD_{target:g}deg",
            "start": cursor,
            "end": cursor + HOLD_S,
            "from_deg": target,
            "to_deg": target,
        })
        cursor += HOLD_S
        previous = target
    return segments, cursor


def command_at(time_s: float, segments: list[dict]) -> tuple[str, float, bool, float]:
    for segment in segments:
        if time_s < segment["end"] or segment is segments[-1]:
            duration = max(segment["end"] - segment["start"], 1.0e-9)
            alpha = (time_s - segment["start"]) / duration
            if segment["kind"] == "RAMP":
                value = segment["from_deg"] + (segment["to_deg"] - segment["from_deg"]) * smoothstep(alpha)
            else:
                value = segment["to_deg"]
            return segment["name"], float(value), segment["kind"] == "HOLD", float(segment["to_deg"])
    last = segments[-1]
    return last["name"], float(last["to_deg"]), True, float(last["to_deg"])


def overlay(image, lines, cv2):
    layer = image.copy()
    height = 10 + 18 * len(lines)
    cv2.rectangle(layer, (5, 5), (image.shape[1] - 5, height), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.62, image, 0.38, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 24 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--policy-onnx", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=35)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    policy_path = args.policy_onnx.resolve()
    report_path = run_root / "waist_pd_probe.json"
    video_path = run_root / "side.mp4"
    result = {"status": "FAIL", "stage": "LAUNCHING", "run_root": str(run_root)}
    writer = None
    try:
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
        if not policy_path.is_file() or not FROZEN_USD.is_file():
            raise RuntimeError("POLICY_OR_FROZEN_USD_MISSING")

        sys.path[:0] = [str(REPO / "src"), str(FALCON)]
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=True, enable_cameras=True).app
        import cv2
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.sensors import Camera, CameraCfg
        from falcon_g1.cp1_policy import (
            ACTION_SCALE,
            DEFAULT_JOINT_POS,
            ISAACLAB_JOINT_ORDER,
            ISAACLAB_TO_OFFICIAL,
            JOINT_KD,
            JOINT_KP,
            OFFICIAL_POLICY_JOINT_ORDER,
            OFFICIAL_TO_ISAACLAB,
            ObservationHistory,
            OnnxReferencePolicy,
            build_frame,
        )
        from falcon_g1.cp1_runtime_constants import (
            JOINT_EFFORT_LIMIT,
            JOINT_POS_LOWER,
            JOINT_POS_UPPER,
            JOINT_VELOCITY_LIMIT,
        )

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        segments, total_s = build_schedule()
        total_steps = int(round(total_s / DT))
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/defaultGroundPlane", ground)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name],
                effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]),
                stiffness=float(JOINT_KP[index]),
                damping=float(JOINT_KD[index]),
            )
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD),
                activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True,
                    enabled_self_collisions=True,
                    fix_root_link=False,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial),
            actuators=actuators,
        ))
        camera = Camera(CameraCfg(
            prim_path="/World/StageA1E_WaistProbeCamera",
            update_period=0.0,
            height=480,
            width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=4.5,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 30.0),
            ),
        ))
        sim.reset()
        robot.reset()
        camera.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
            raise RuntimeError("TRUSTED_ISAACLAB_ARTICULATION_CONTRACT_FAILED")
        camera.set_world_poses_from_view(
            torch.tensor([[0.45, 2.8, 1.15]], device=sim.device),
            torch.tensor([[0.25, 0.0, 0.72]], device=sim.device),
        )
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
        if not writer.isOpened():
            raise RuntimeError("VIDEO_WRITER_OPEN_FAILED")

        policy = OnnxReferencePolicy(policy_path)
        if (policy.input_name, policy.output_name) != ("actor_obs", "action"):
            raise RuntimeError("POLICY_ONNX_IO_CONTRACT_FAILED")
        history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        target_official = DEFAULT_JOINT_POS.copy()
        target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
        waist_name = OFFICIAL_POLICY_JOINT_ORDER[WAIST_OFFICIAL_INDEX]
        # OFFICIAL_TO_ISAACLAB is an array-reordering permutation, not an
        # official-index-to-Isaac-index lookup. Resolve the telemetry index by
        # the frozen joint name to avoid reading a neighboring DOF.
        waist_isaac_index = int(ISAACLAB_JOINT_ORDER.index(waist_name))
        body_names = tuple(robot.body_names)
        torso_index = body_names.index("torso_link")
        rows = []
        observations = []
        initial_root = None
        fall_reason = None

        for step in range(total_steps):
            time_s = step * DT
            segment, command_deg, is_hold, final_probe_deg = command_at(time_s, segments)
            command_rad = math.radians(command_deg)
            if step % DECIMATION == 0:
                q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.zeros(1, dtype=np.float32),
                    "command_base_height": np.asarray([0.75], dtype=np.float32),
                    "command_lin_vel": np.zeros(2, dtype=np.float32),
                    "command_stand": np.zeros(1, dtype=np.float32),
                    "command_waist_dofs": np.asarray([0.0, 0.0, command_rad], dtype=np.float32),
                    "dof_pos": q_official - DEFAULT_JOINT_POS,
                    "dof_vel": dq_official,
                    "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": DEFAULT_JOINT_POS[15:].copy(),
                }
                actor_obs = history.push(build_frame(fields))
                action = policy(actor_obs)[0].astype(np.float32)
                previous_action = action.copy()
                observations.append(actor_obs[0].copy())
                target_official = np.clip(
                    DEFAULT_JOINT_POS + ACTION_SCALE * action,
                    JOINT_POS_LOWER,
                    JOINT_POS_UPPER,
                )
                target_official[15:] = np.clip(
                    DEFAULT_JOINT_POS[15:] + ACTION_SCALE * action[15:],
                    JOINT_POS_LOWER[15:],
                    JOINT_POS_UPPER[15:],
                )
                # Direct diagnostic override: command is an absolute waist
                # joint target relative to the trusted default (zero here).
                target_official[WAIST_OFFICIAL_INDEX] = np.clip(
                    DEFAULT_JOINT_POS[WAIST_OFFICIAL_INDEX] + command_rad,
                    JOINT_POS_LOWER[WAIST_OFFICIAL_INDEX],
                    JOINT_POS_UPPER[WAIST_OFFICIAL_INDEX],
                )
                target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
                action_at_control = action.astype(np.float64).copy()
            robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0))
            robot.write_data_to_sim()
            written_target_isaac = robot.data.joint_pos_target[0].detach().cpu().numpy().astype(np.float64)
            sim.step(render=True)
            physics_dt = sim.get_physics_dt()
            robot.update(physics_dt)
            camera.update(physics_dt)

            root_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            root_roll, root_pitch, root_yaw = rpy_wxyz(root_quat)
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            torso_pitch = rpy_wxyz(body_quat[torso_index])[1]
            q_official_now = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float64)
            applied_torque_isaac = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
            # The target permutation selects official values into Isaac order;
            # mapping an Isaac telemetry vector back uses the inverse named
            # permutation.
            applied_torque_official = applied_torque_isaac[np.asarray(ISAACLAB_TO_OFFICIAL)]
            if initial_root is None:
                initial_root = root_pos.copy()
            finite = all(np.isfinite(value).all() for value in (root_pos, root_quat, q_official_now, applied_torque_official, previous_action))
            if not finite:
                fall_reason = fall_reason or "NONFINITE"
            elif root_pos[2] < 0.55:
                fall_reason = fall_reason or "ROOT_HEIGHT_LOW"
            elif abs(root_roll) > 0.6 or abs(root_pitch) > 0.6:
                fall_reason = fall_reason or "ROOT_ORIENTATION_LIMIT"
            row = {
                "time_s": float((step + 1) * DT),
                "segment": segment,
                "probe_target_deg": float(final_probe_deg),
                "is_hold": bool(is_hold),
                "desired_waist_rad": float(command_rad),
                "desired_waist_deg": float(command_deg),
                "pd_target_written_rad": float(target_official[WAIST_OFFICIAL_INDEX]),
                "pd_target_readback_rad": float(written_target_isaac[waist_isaac_index]),
                "actual_waist_rad": float(q_official_now[WAIST_OFFICIAL_INDEX]),
                "actual_waist_deg": float(math.degrees(q_official_now[WAIST_OFFICIAL_INDEX])),
                "waist_torque_Nm": float(applied_torque_official[WAIST_OFFICIAL_INDEX]),
                "waist_torque_abs_Nm": float(abs(applied_torque_official[WAIST_OFFICIAL_INDEX])),
                "waist_action_raw": float(action_at_control[WAIST_OFFICIAL_INDEX]),
                "root_pitch_rad": float(root_pitch),
                "root_pitch_deg": float(math.degrees(root_pitch)),
                "torso_pitch_rad": float(torso_pitch),
                "torso_pitch_deg": float(math.degrees(torso_pitch)),
                "root_x_m": float(root_pos[0]),
                "root_y_m": float(root_pos[1]),
                "root_z_m": float(root_pos[2]),
                "root_yaw_rad": float(root_yaw),
                "finite": bool(finite),
                "fall_reason": fall_reason or "",
            }
            rows.append(row)
            if step % 5 == 0:
                image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR)
                image = overlay(image, [
                    "STAGE_A1E DIRECT WAIST PD | NO BOX / NO PPO",
                    f"{segment}  t={time_s:04.1f}s  requested={command_deg:+.1f} deg",
                    f"PD target={row['pd_target_readback_rad']:+.4f}  actual={row['actual_waist_deg']:+.2f} deg",
                    f"torso pitch={row['torso_pitch_deg']:+.2f} deg  root pitch={row['root_pitch_deg']:+.2f} deg",
                    f"torque={row['waist_torque_Nm']:+.2f} Nm  {waist_name} off={WAIST_OFFICIAL_INDEX} isaac={waist_isaac_index}",
                    "positive torso pitch / +x top displacement = forward",
                ], cv2)
                writer.write(image)
            if fall_reason:
                break
        writer.release()
        writer = None

        hold_rows = [row for row in rows if row["is_hold"]]
        by_probe = {}
        for target in PROBE_DEGREES:
            selected = [row for row in hold_rows if abs(row["probe_target_deg"] - target) < 1.0e-6]
            if not selected:
                continue
            # Use the final 0.75 seconds of each hold to avoid ramp transients.
            end_time = max(row["time_s"] for row in selected)
            stable = [row for row in selected if row["time_s"] >= end_time - 0.75]
            if not stable:
                stable = selected
            actual = np.asarray([row["actual_waist_rad"] for row in stable], dtype=np.float64)
            torso = np.asarray([row["torso_pitch_rad"] for row in stable], dtype=np.float64)
            torque = np.asarray([row["waist_torque_Nm"] for row in stable], dtype=np.float64)
            target_rad = math.radians(target)
            by_probe[str(target)] = {
                "target_deg": float(target),
                "target_rad": float(target_rad),
                "samples": len(stable),
                "desired_waist_median_rad": float(np.median([row["desired_waist_rad"] for row in stable])),
                "pd_target_median_rad": float(np.median([row["pd_target_readback_rad"] for row in stable])),
                "actual_waist_median_rad": float(np.median(actual)),
                "actual_waist_median_deg": float(math.degrees(np.median(actual))),
                "actual_waist_min_deg": float(math.degrees(actual.min())),
                "actual_waist_max_deg": float(math.degrees(actual.max())),
                "absolute_tracking_error_median_rad": float(np.median(np.abs(actual - target_rad))),
                "torso_pitch_median_deg": float(math.degrees(np.median(torso))),
                "torso_pitch_min_deg": float(math.degrees(torso.min())),
                "torso_pitch_max_deg": float(math.degrees(torso.max())),
                "torso_forward_sign_observed": float(np.median(torso)),
                "waist_torque_median_Nm": float(np.median(torque)),
                "waist_torque_abs_max_Nm": float(np.max(np.abs(torque))),
                "waist_torque_effort_ratio_max": float(np.max(np.abs(torque)) / JOINT_EFFORT_LIMIT[WAIST_OFFICIAL_INDEX]),
                "pd_readback_error_max_rad": float(np.max(np.abs(np.asarray([row["pd_target_readback_rad"] for row in stable]) - target_rad))),
            }

        zero = by_probe.get("0.0")
        plus = by_probe.get("6.0")
        minus = by_probe.get("-6.0")
        forward_sign = "UNRESOLVED"
        if zero and plus and minus:
            plus_delta = plus["torso_pitch_median_deg"] - zero["torso_pitch_median_deg"]
            minus_delta = minus["torso_pitch_median_deg"] - zero["torso_pitch_median_deg"]
            if plus_delta > 0.25 and minus_delta < -0.25:
                forward_sign = "+1 (positive waist target produces forward torso lean)"
            elif plus_delta < -0.25 and minus_delta > 0.25:
                forward_sign = "-1 (negative waist target produces forward torso lean)"
            else:
                forward_sign = "UNRESOLVED (torso response is not antisymmetric)"
        control_path = "FAIL"
        if plus and forward_sign.startswith("+1") and plus["absolute_tracking_error_median_rad"] <= 0.035:
            control_path = "PASS"
        result = {
            "status": "PASS" if control_path == "PASS" else "FAIL",
            "stage": "DIRECT_WAIST_PD_PROBE",
            "run_root": str(run_root),
            "official_onnx": str(OFFICIAL_ONNX),
            "official_onnx_sha256": OFFICIAL_SHA,
            "policy_onnx": str(policy_path),
            "policy_onnx_sha256": sha256(policy_path),
            "frozen_usd": str(FROZEN_USD),
            "control_contract": {
                "box": False,
                "contact_task": False,
                "ppo": False,
                "action_scale": float(ACTION_SCALE),
                "dt": DT,
                "decimation": DECIMATION,
                "official_joint_order": list(OFFICIAL_POLICY_JOINT_ORDER),
                "isaaclab_joint_order": list(ISAACLAB_JOINT_ORDER),
                "waist_pitch_joint": waist_name,
                "waist_pitch_official_index": WAIST_OFFICIAL_INDEX,
                "waist_pitch_isaac_index": waist_isaac_index,
                "waist_pitch_default_rad": float(DEFAULT_JOINT_POS[WAIST_OFFICIAL_INDEX]),
                "waist_pitch_kp": float(JOINT_KP[WAIST_OFFICIAL_INDEX]),
                "waist_pitch_kd": float(JOINT_KD[WAIST_OFFICIAL_INDEX]),
                "waist_pitch_effort_limit_Nm": float(JOINT_EFFORT_LIMIT[WAIST_OFFICIAL_INDEX]),
                "official_to_isaac_permutation": list(OFFICIAL_TO_ISAACLAB),
            },
            "schedule": {"segments": segments, "total_s": total_s, "ramp_s": RAMP_S, "hold_s": HOLD_S},
            "probes": by_probe,
            "forward_sign": forward_sign,
            "control_path_status": control_path,
            "video": {"side": str(video_path), "exists": video_path.is_file(), "bytes": video_path.stat().st_size if video_path.is_file() else 0},
            "telemetry_csv": str(run_root / "waist_pd_probe_telemetry.csv"),
            "telemetry_npz": str(run_root / "waist_pd_probe_telemetry.npz"),
            "physics_steps": len(rows),
            "fall": fall_reason is not None,
            "fall_reason": fall_reason,
        }
        with (run_root / "waist_pd_probe_telemetry.csv").open("w", newline="") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        np.savez_compressed(run_root / "waist_pd_probe_telemetry.npz", **{
            "actual_waist_rad": np.asarray([row["actual_waist_rad"] for row in rows], dtype=np.float32),
            "desired_waist_rad": np.asarray([row["desired_waist_rad"] for row in rows], dtype=np.float32),
            "pd_target_rad": np.asarray([row["pd_target_readback_rad"] for row in rows], dtype=np.float32),
            "waist_torque_Nm": np.asarray([row["waist_torque_Nm"] for row in rows], dtype=np.float32),
            "torso_pitch_rad": np.asarray([row["torso_pitch_rad"] for row in rows], dtype=np.float32),
        })
        write_json(report_path, result)
    except Exception as exc:
        if writer is not None:
            writer.release()
        result.update({"status": "FAIL", "stage": "DIRECT_WAIST_PD_PROBE", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        write_json(report_path, result)
    print(json.dumps(clean(result), indent=2), flush=True)
    os._exit(0 if result.get("status") == "PASS" else 1)


if __name__ == "__main__":
    main()
