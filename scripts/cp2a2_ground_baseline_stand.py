#!/usr/bin/env python3
"""Four-second grounded CP2A2 stand regression with two fixed cameras."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import signal
from datetime import datetime, timezone

import numpy as np


REPO = Path(__file__).resolve().parents[1]
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
GROUND_PRIM_PATH = "/World/defaultGroundPlane"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE_STEPS = 5
VIDEO_FPS = 40.0
DURATION_S = 4.0
TOTAL_STEPS = int(round(DURATION_S / DT))
FOOT_FORCE_THRESHOLD_N = 5.0


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def heartbeat(path: Path, phase: str, **fields) -> None:
    atomic_json(path, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                       "pid": os.getpid(), "phase": phase, **fields})


def values(value) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def rpy_wxyz(quaternion: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quaternion)
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def has_api(prim, schema) -> bool | str:
    try:
        return bool(prim and prim.IsValid() and prim.HasAPI(schema))
    except Exception:
        return "UNAVAILABLE"


def collision_count(root_prim, schema, path_prefix: str | None = None) -> int | str:
    try:
        prims = [root_prim, *root_prim.GetDescendants()]
        return sum(1 for prim in prims
                   if (path_prefix is None or str(prim.GetPath()).startswith(path_prefix))
                   and has_api(prim, schema) is True)
    except Exception:
        return "UNAVAILABLE"


def draw_overlay(image: np.ndarray, row: dict, camera_name: str, cv2) -> np.ndarray:
    lines = [
        f"CP2A2 GROUND BASELINE STAND  {camera_name}",
        f"t={row['time_s']:.2f}s  root_z={row['root_height_m']:.3f}m  vz={row['root_vertical_velocity_mps']:+.3f}m/s",
        f"feet force L/R={row['left_foot_contact_force_N']:.1f}/{row['right_foot_contact_force_N']:.1f}N",
        f"foot pitch L/R={row['left_foot_pitch_deg']:+.1f}/{row['right_foot_pitch_deg']:+.1f}deg",
        "command=[0,0,0]  stand=0  upper=DEFAULT_STAND",
        "future contact region: x=-0.60m, z=0.62..0.66m",
        "FULL_WRIST_IK=NO  VIRTUAL_BOX=NO  PHYSICAL_BOX=NO",
    ]
    overlay = image.copy()
    height = 18 * len(lines) + 12
    cv2.rectangle(overlay, (5, 5), (635, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.66, image, 0.34, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 20 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def decode_check(path: Path, cv2) -> dict:
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded = []
    for index in (0, max(0, count // 2), max(0, count - 1)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        decoded.append(bool(ok and frame is not None and frame.size))
    capture.release()
    return {"frame_count": count, "fps": fps, "width": width, "height": height,
            "duration_s": count / fps if fps else 0.0,
            "first_middle_last_decoded": decoded}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    status = {
        "STATUS": "RUNNING", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
        "TRAINING_STARTED": "NO", "FULL_WRIST_IK_STARTED": "NO",
        "CURRENT_STAGE": "GROUND_BASELINE_STAND", "GROUND_PRIM_PATH": GROUND_PRIM_PATH,
        "GROUND_CREATED_BEFORE_SIM_RESET": "YES", "COMMAND": [0.0, 0.0, 0.0],
        "COMMAND_STAND": 0, "BASE_HEIGHT_COMMAND": 0.75, "WAIST_COMMAND": [0.0, 0.0, 0.0],
        "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_USED": "NO", "DURATION_S": DURATION_S,
        "VIDEO_FPS": VIDEO_FPS, "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root),
        "STATUS_PATH": str(args.status_path), "HEARTBEAT_PATH": str(args.heartbeat_path),
        "PID": os.getpid(), "GPU_PROCESS_PID": os.getpid(),
    }
    atomic_json(args.status_path, status)
    heartbeat(args.heartbeat_path, "GROUND_BASELINE_STAND", full_wrist_ik_started="NO")
    signal.signal(signal.SIGUSR1, lambda *_: __import__("faulthandler").dump_traceback(all_threads=True))

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app

    import cv2
    import omni.usd
    import torch
    from pxr import UsdPhysics, PhysxSchema
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from falcon_g1.cp1_policy import (
        ACTION_SCALE, DECIMATION as POLICY_DECIMATION, DEFAULT_JOINT_POS,
        ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP,
        OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy,
        ObservationHistory, build_frame,
    )
    from falcon_g1.cp1_runtime_constants import (
        JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
    )
    if POLICY_DECIMATION != DECIMATION:
        raise RuntimeError("POLICY_DECIMATION_CONTRACT_FAILED")

    enable_extension("isaacsim.asset.importer.urdf")
    usd_dir = run_root / "artifacts/g1_usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    converter = UrdfConverter(UrdfConverterCfg(
        asset_path=str(URDF), usd_dir=str(usd_dir), usd_file_name="g1_29dof_fakehand.usd",
        fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            target_type="position"),
    ))
    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    actuators = {
        name: ImplicitActuatorCfg(
            joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
            velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]),
            damping=float(JOINT_KD[index]))
        for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
    }
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index])
                         for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(
        prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=converter.usd_path, activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                articulation_enabled=True, enabled_self_collisions=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint_pos),
        actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
    right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    def camera_config(prim_path: str):
        return CameraCfg(
            prim_path=prim_path, update_period=0.0, height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0,
                                              horizontal_aperture=20.955,
                                              clipping_range=(0.1, 20.0)))
    overview_camera = Camera(camera_config("/World/CP2A2_GroundBaselineOverviewCamera"))
    side_camera = Camera(camera_config("/World/CP2A2_GroundBaselineSideContactCamera"))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("GROUND_BASELINE_ROBOT_CONTRACT_FAILED")

    stage = omni.usd.get_context().get_stage()
    ground_prim = stage.GetPrimAtPath(GROUND_PRIM_PATH)
    robot_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    ground_contract = {
        "ground_prim_path": GROUND_PRIM_PATH,
        "ground_prim_exists": bool(ground_prim and ground_prim.IsValid()),
        "ground_collision_api_present": has_api(ground_prim, UsdPhysics.CollisionAPI),
        "ground_physx_collision_api_present": has_api(ground_prim, PhysxSchema.PhysxCollisionAPI),
        "ground_collision_enabled": "CONFIGURED_BY_GROUNDPLANE_CFG",
        "left_foot_collider_count": collision_count(robot_prim, UsdPhysics.CollisionAPI,
                                                      "/World/envs/env_0/Robot/left_ankle"),
        "right_foot_collider_count": collision_count(robot_prim, UsdPhysics.CollisionAPI,
                                                       "/World/envs/env_0/Robot/right_ankle"),
        "robot_ground_pair_filter_status": "NO_EXPLICIT_FILTER_CONFIGURED",
        "created_before_sim_reset": True,
    }
    atomic_json(run_root / "ground_contract_runtime.json", ground_contract)
    status.update({"GROUND_CONTRACT_RUNTIME": str(run_root / "ground_contract_runtime.json"),
                   "GROUND_PRIM_EXISTS": ground_contract["ground_prim_exists"],
                   "GROUND_COLLISION_API_PRESENT": ground_contract["ground_collision_api_present"],
                   "GROUND_PHYSX_COLLISION_API_PRESENT": ground_contract["ground_physx_collision_api_present"]})
    atomic_json(args.status_path, status)

    overview_camera.set_world_poses_from_view(
        torch.tensor([[3.0, 3.0, 1.8]], device=sim.device),
        torch.tensor([[0.0, 0.0, 0.65]], device=sim.device))
    side_camera.set_world_poses_from_view(
        torch.tensor([[-2.4, 2.8, 1.6]], device=sim.device),
        torch.tensor([[-0.15, 0.0, 0.75]], device=sim.device))
    overview_path = video_root / "ground_baseline_overview.mp4"
    side_path = video_root / "ground_baseline_side_contact.mp4"
    writers = [cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
               for path in (overview_path, side_path)]
    if not all(writer.isOpened() for writer in writers):
        raise RuntimeError("GROUND_BASELINE_VIDEO_WRITER_FAILED")

    policy = OnnxReferencePolicy()
    history = ObservationHistory.zeros()
    previous_action = np.zeros(29, dtype=np.float32)
    target_official = DEFAULT_JOINT_POS.copy()
    target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
    left_index = robot.body_names.index("left_ankle_roll_link")
    right_index = robot.body_names.index("right_ankle_roll_link")
    rows = []
    video_frame_count = 0
    previous_root = None
    termination_reasons = set()
    heartbeat(args.heartbeat_path, "GROUND_BASELINE_STAND_RUNNING", full_wrist_ik_started="NO")

    try:
        for step in range(TOTAL_STEPS):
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
                    "command_waist_dofs": np.zeros(3, dtype=np.float32),
                    "dof_pos": q_official - DEFAULT_JOINT_POS, "dof_vel": dq_official,
                    "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": DEFAULT_JOINT_POS[15:].copy(),
                }
                previous_action = policy(history.push(build_frame(fields)))[0]
                target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action,
                                          JOINT_POS_LOWER, JOINT_POS_UPPER)
                target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
            robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0))
            robot.write_data_to_sim(); sim.step(render=True)
            dt = sim.get_physics_dt()
            robot.update(dt); left_foot.update(dt); right_foot.update(dt)
            overview_camera.update(dt); side_camera.update(dt)
            root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            roll, pitch, yaw = rpy_wxyz(quat)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            left_foot_pitch = math.degrees(rpy_wxyz(body_quat[left_index])[1])
            right_foot_pitch = math.degrees(rpy_wxyz(body_quat[right_index])[1])
            left_force = float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item())
            right_force = float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item())
            root_velocity = 0.0 if previous_root is None else float((root[2] - previous_root[2]) / DT)
            previous_root = root.copy()
            row = {
                "step": step, "time_s": (step + 1) * DT, "root_height_m": float(root[2]),
                "root_vertical_velocity_mps": root_velocity, "root_roll_deg": math.degrees(roll),
                "root_pitch_deg": math.degrees(pitch), "root_yaw_deg": math.degrees(yaw),
                "root_xy_drift_m": float(np.linalg.norm(root[:2])),
                "left_foot_contact_force_N": left_force, "right_foot_contact_force_N": right_force,
                "both_feet_contact": left_force > FOOT_FORCE_THRESHOLD_N and right_force > FOOT_FORCE_THRESHOLD_N,
                "left_foot_pitch_deg": left_foot_pitch, "right_foot_pitch_deg": right_foot_pitch,
                "tensor_finite": bool(np.isfinite(root).all() and np.isfinite(quat).all() and np.isfinite(previous_action).all()),
            }
            rows.append(row)
            if not row["tensor_finite"]:
                termination_reasons.add("NONFINITE_TENSOR")
            if root[2] < 0.69:
                termination_reasons.add("ROOT_HEIGHT_BELOW_0P69")
            if abs(math.degrees(roll)) >= 8.0 or abs(math.degrees(pitch)) >= 8.0:
                termination_reasons.add("ROOT_TILT_EXCEEDED_8_DEG")
            if step % VIDEO_STRIDE_STEPS == 0:
                overview_image = cv2.cvtColor(overview_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                side_image = cv2.cvtColor(side_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                overview_image = draw_overlay(overview_image, row, "OVERVIEW", cv2)
                side_image = draw_overlay(side_image, row, "SIDE_CONTACT_FIXED_WORLD", cv2)
                writers[0].write(overview_image); writers[1].write(side_image)
                video_frame_count += 1
            if step % 100 == 0:
                heartbeat(args.heartbeat_path, "GROUND_BASELINE_STAND_RUNNING", step=step,
                          video_frames=video_frame_count, full_wrist_ik_started="NO")
    finally:
        for writer in writers:
            writer.release()

    with (run_root / "telemetry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    contact_fraction = float(np.mean([row["both_feet_contact"] for row in rows]))
    summary = {
        "status": "PASS" if not termination_reasons and len(rows) == TOTAL_STEPS and
                  min(row["root_height_m"] for row in rows) >= 0.69 and contact_fraction >= 0.5 else "FAIL",
        "qualification": {
            "video_complete_4s": len(rows) == TOTAL_STEPS and video_frame_count == int(DURATION_S * VIDEO_FPS),
            "root_height_min_ge_0p69": min(row["root_height_m"] for row in rows) >= 0.69,
            "foot_contact_force_nonzero": contact_fraction >= 0.5,
            "no_fall_or_penetration": not termination_reasons,
        },
        "steps_completed": len(rows), "steps_requested": TOTAL_STEPS,
        "video_frame_count": video_frame_count, "video_fps": VIDEO_FPS, "duration_s": video_frame_count / VIDEO_FPS,
        "root_height_min_m": min(row["root_height_m"] for row in rows),
        "root_height_final_m": rows[-1]["root_height_m"],
        "root_vertical_velocity_max_abs_mps": max(abs(row["root_vertical_velocity_mps"]) for row in rows),
        "both_feet_contact_fraction": contact_fraction,
        "left_foot_contact_force_max_N": max(row["left_foot_contact_force_N"] for row in rows),
        "right_foot_contact_force_max_N": max(row["right_foot_contact_force_N"] for row in rows),
        "termination_reasons": sorted(termination_reasons), "ground_contract": ground_contract,
        "full_wrist_ik_started": "NO", "virtual_box_used": "NO", "physical_box_used": "NO",
        "videos": {"overview": str(overview_path), "side_contact": str(side_path)},
        "video_decode": {"overview": decode_check(overview_path, cv2),
                          "side_contact": decode_check(side_path, cv2)},
    }
    atomic_json(run_root / "ground_baseline_summary.json", summary)
    status.update({"STATUS": summary["status"], "CURRENT_STAGE": "GROUND_BASELINE_STAND_COMPLETE",
                   "FULL_WRIST_IK_STARTED": "NO", "VIDEO_FRAME_COUNT": video_frame_count,
                   "ROOT_HEIGHT_MIN_M": summary["root_height_min_m"],
                   "FOOT_CONTACT_FORCE_NONZERO": summary["qualification"]["foot_contact_force_nonzero"],
                   "QUALIFICATION_PASS": summary["status"] == "PASS", "RETURN_CODE": 0})
    atomic_json(args.status_path, status)
    heartbeat(args.heartbeat_path, "GROUND_BASELINE_STAND_COMPLETE", status=summary["status"],
              video_frames=video_frame_count, full_wrist_ik_started="NO")

    for item in (left_foot, right_foot, robot, overview_camera, side_camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance()
    omni.usd.get_context().close_stage()
    for _ in range(5):
        simulation_app.update()
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
