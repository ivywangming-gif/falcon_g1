#!/usr/bin/env python3
"""CP2A7 single no-box diagnostic with fixed overview and side cameras."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
from datetime import datetime, timezone

import numpy as np

import cp2_full_wrist_posture_canary as cp2


REPO = Path(__file__).resolve().parents[1]
FROZEN_USD = cp2.FROZEN_USD
ONNX = cp2.ONNX
GROUND_PRIM_PATH = "/World/defaultGroundPlane"
P1_ID = "CP2A7_BEST_PARTIAL_ORIENTATION_NO_BOX"
VIDEO_FPS = cp2.VIDEO_FPS
DT = cp2.DT
DECIMATION = cp2.DECIMATION
VIDEO_STRIDE_STEPS = cp2.VIDEO_STRIDE_STEPS
TOTAL_STEPS = cp2.TOTAL_STEPS
ROOT_HEIGHT_REFERENCE_M = cp2.ROOT_HEIGHT_REFERENCE_M
BASE_HEIGHT_COMMAND = cp2.BASE_HEIGHT_COMMAND
BOX_DIMS = cp2.BOX_DIMS
FOOT_FORCE_THRESHOLD_N = cp2.FOOT_FORCE_THRESHOLD_N
FFMPEG = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffmpeg")
FFPROBE = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffprobe")
FFMPEG_LIB_DIRS = (FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu",
                   FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu/pulseaudio")

# Optional read-only telemetry hook used by contract audits.  The normal
# runner remains unchanged when no wrapper installs it.
AUDIT_HOOK = None
VIRTUAL_BOX_USED = True
PHYSICAL_BOX_CONFIG = None
PHYSICAL_BOX_HANDLE = None
PHYSICAL_ALL_CONTACTS_HANDLE = None
PHYSICAL_BOX_TELEMETRY_HOOK = None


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


def api_present(prim, schema) -> bool | str:
    try:
        return bool(prim and prim.IsValid() and prim.HasAPI(schema))
    except Exception:
        return "UNAVAILABLE"


def collision_count(root_prim, schema, prefix: str) -> int | str:
    try:
        prims = [root_prim, *root_prim.GetDescendants()]
        return sum(1 for prim in prims if str(prim.GetPath()).startswith(prefix)
                   and api_present(prim, schema) is True)
    except Exception:
        return "UNAVAILABLE"


def draw_p1_overlay(image: np.ndarray, row: dict, camera_name: str, cv2) -> np.ndarray:
    image = cp2.draw_overlay(image, row, P1_ID, cv2)
    extra = [
        f"camera={camera_name}  box={BOX_DIMS[0]:.2f}x{BOX_DIMS[1]:.2f}x{BOX_DIMS[2]:.2f}m",
        f"elbow/hand z L={row['left_elbow_position_W'][2]:.3f}/{row['left_contact_patch_position_W'][2]:.3f} R={row['right_elbow_position_W'][2]:.3f}/{row['right_contact_patch_position_W'][2]:.3f}",
        f"forearm downward L/R={row['left_forearm_downward_angle_deg']:.1f}/{row['right_forearm_downward_angle_deg']:.1f}deg",
        f"palm normal L/R={row['left_palm_normal_error_deg']:.1f}/{row['right_palm_normal_error_deg']:.1f}deg finger L/R={row['left_finger_direction_error_deg']:.1f}/{row['right_finger_direction_error_deg']:.1f}deg",
        f"hand pos err L/R={row['left_position_error_m']:.3f}/{row['right_position_error_m']:.3f}m torque={row['torque_ratio_max']:.2f}",
        f"xyz err L={row['left_xyz_error_W']} R={row['right_xyz_error_W']}",
        "transparent guide box + desired/actual frames + error line; fixed world camera",
    ]
    start_y = 224
    overlay = image.copy()
    height = start_y + 18 * len(extra) + 8
    cv2.rectangle(overlay, (5, start_y - 14), (635, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.64, image, 0.36, 0.0)
    for index, line in enumerate(extra):
        cv2.putText(image, line, (12, start_y + 18 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (245, 245, 245), 1, cv2.LINE_AA)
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


def ffprobe_check(path: Path) -> dict:
    ffmpeg_env = dict(os.environ)
    ffmpeg_env["LD_LIBRARY_PATH"] = ":".join(str(path) for path in FFMPEG_LIB_DIRS) + ":" + ffmpeg_env.get("LD_LIBRARY_PATH", "")
    result = subprocess.run([
        str(FFPROBE), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=index,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ], capture_output=True, text=True, check=False, env=ffmpeg_env)
    payload = json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else {}
    streams = payload.get("streams", [])
    stream = streams[0] if streams else {}
    return {"return_code": result.returncode, "nb_video_streams": len(streams),
            "codec_name": stream.get("codec_name"), "width": stream.get("width"),
            "height": stream.get("height"), "r_frame_rate": stream.get("r_frame_rate"),
            "avg_frame_rate": stream.get("avg_frame_rate"), "nb_frames": stream.get("nb_frames"),
            "duration_s": float(payload.get("format", {}).get("duration", 0.0) or 0.0),
            "stderr": result.stderr[-500:]}


def encode_png_sequence(frame_dir: Path, output: Path) -> None:
    if not FFMPEG.exists() or not FFPROBE.exists():
        raise RuntimeError("FFMPEG_FFPROBE_NOT_FOUND")
    ffmpeg_env = dict(os.environ)
    ffmpeg_env["LD_LIBRARY_PATH"] = ":".join(str(path) for path in FFMPEG_LIB_DIRS) + ":" + ffmpeg_env.get("LD_LIBRARY_PATH", "")
    subprocess.run([
        str(FFMPEG), "-y", "-framerate", str(int(VIDEO_FPS)),
        "-i", str(frame_dir / "frame_%06d.png"), "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ffmpeg_env)


def encode_composite(overview: Path, side: Path, output: Path) -> None:
    ffmpeg_env = dict(os.environ)
    ffmpeg_env["LD_LIBRARY_PATH"] = ":".join(str(path) for path in FFMPEG_LIB_DIRS) + ":" + ffmpeg_env.get("LD_LIBRARY_PATH", "")
    subprocess.run([
        str(FFMPEG), "-y", "-i", str(overview), "-i", str(side),
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]",
        "-r", str(int(VIDEO_FPS)), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ffmpeg_env)


def stop_reason(row: dict) -> str | None:
    if not row["finite"]:
        return "NONFINITE_TENSOR"
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    global PHYSICAL_BOX_HANDLE, PHYSICAL_ALL_CONTACTS_HANDLE
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--target-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    target_payload = json.loads(args.target_path.read_text())
    candidates = target_payload.get("candidates", [])
    if len(candidates) != 1 or candidates[0].get("candidate_id") != P1_ID:
        raise RuntimeError("P1_ONLY_TARGET_CONTRACT_FAILED")
    candidate = candidates[0]
    if int(candidate.get("full_ik_output_dim", 0)) != 14 or candidate.get("full_ik_mapping_round_trip") != "PASS":
        raise RuntimeError("P1_FULL_WRIST_TARGET_CONTRACT_FAILED")

    status = {
        "STATUS": "RUNNING", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
        "TRAINING_STARTED": "NO", "FULL_WRIST_IK": "YES", "FULL_WRIST_IK_RUNTIME_TARGET": "YES",
        "STATIC_FULL_IK_TARGET_STATUS": candidate.get("status"), "CANDIDATE": P1_ID,
        "CANDIDATE_COUNT": 1, "P2_P3_P4_STARTED": "NO", "CP2B_STARTED": "NO",
        "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_USED": "YES" if VIRTUAL_BOX_USED else "NO", "BOX_GEOMETRY_M": [1.20, 0.70, 0.80],
        "COMMAND": [0.0, 0.0, 0.0], "COMMAND_STAND": 0,
        "BASE_HEIGHT_COMMAND": BASE_HEIGHT_COMMAND, "WAIST_COMMAND": [0.0, 0.0, 0.0],
        "GROUND_PRIM_PATH": GROUND_PRIM_PATH, "GROUND_CREATED_BEFORE_SIM_RESET": "YES",
        "OVERVIEW_CAMERA": "YES", "SIDE_CONTACT_CAMERA": "YES",
        "CURRENT_STAGE": "CP2A7_NO_BOX_DIAGNOSTIC", "RUN_ROOT": str(run_root),
        "VIDEO_ROOT": str(video_root), "STATUS_PATH": str(args.status_path),
        "HEARTBEAT_PATH": str(args.heartbeat_path), "PID": os.getpid(),
    }
    atomic_json(args.status_path, status)
    atomic_json(run_root / "full_wrist_candidate_targets.json", target_payload)
    atomic_json(video_root / "full_wrist_candidate_targets.json", target_payload)
    atomic_json(run_root / "upper_ik_mode_audit.json", json.loads(args.audit_path.read_text()))
    atomic_json(video_root / "upper_ik_mode_audit.json", json.loads(args.audit_path.read_text()))
    heartbeat(args.heartbeat_path, "P1_FULL_WRIST_POSTURE", candidate=P1_ID,
              full_wrist_ik="YES", p2_p3_p4_started="NO")
    signal.signal(signal.SIGUSR1, lambda *_: __import__("faulthandler").dump_traceback(all_threads=True))

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app
    import cv2
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import (
        ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL,
        JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
        OnnxReferencePolicy, ObservationHistory, build_frame,
    )
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT

    if cp2.sha256(ONNX) != cp2.EXPECTED_ONNX_SHA or cp2.sha256(FROZEN_USD) != cp2.EXPECTED_USD_SHA:
        raise RuntimeError("FROZEN_ASSET_SHA_MISMATCH")
    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    if float(sim.cfg.gravity[2]) >= -9.0:
        raise RuntimeError("GROUND_GRAVITY_CONTRACT_FAILED")
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
        velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]))
        for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,
                enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint_pos), actuators=actuators))
    physical_box = None
    if PHYSICAL_BOX_CONFIG:
        box = PHYSICAL_BOX_CONFIG
        box_cfg = RigidObjectCfg(
            prim_path=box["prim_path"],
            spawn=sim_utils.CuboidCfg(
                size=tuple(box["size_m"]),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True,
                    kinematic_enabled=bool(box["kinematic_enabled"]),
                    disable_gravity=bool(box["disable_gravity"])),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=float(box["mass_kg"])),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=float(box["static_friction"]),
                    dynamic_friction=float(box["dynamic_friction"]),
                    restitution=0.0, friction_combine_mode="average",
                    restitution_combine_mode="average"),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.45, 0.18)),
                activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(box["center_world_m"]), rot=(1.0, 0.0, 0.0, 0.0)))
        physical_box = RigidObject(box_cfg)
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
    PHYSICAL_BOX_HANDLE = physical_box
    right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
    PHYSICAL_ALL_CONTACTS_HANDLE = all_contacts

    def camera_config(path: str):
        return CameraCfg(prim_path=path, update_period=0.0, height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0,
                horizontal_aperture=20.955, clipping_range=(0.1, 20.0)))
    overview_camera = Camera(camera_config("/World/CP2A2_P1_OverviewCamera"))
    side_camera = Camera(camera_config("/World/CP2A2_P1_SideContactCamera"))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("ISAACLAB_BASELINE_MAPPING_FAILED")

    if physical_box is not None:
        physical_box.reset()
    stage = omni.usd.get_context().get_stage()
    ground_prim = stage.GetPrimAtPath(GROUND_PRIM_PATH)
    robot_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    ground_contract = {
        "ground_prim_path": GROUND_PRIM_PATH, "ground_prim_exists": bool(ground_prim and ground_prim.IsValid()),
        "ground_collision_api_present": api_present(ground_prim, UsdPhysics.CollisionAPI),
        "ground_physx_collision_api_present": api_present(ground_prim, PhysxSchema.PhysxCollisionAPI),
        "ground_created_before_sim_reset": True,
        "left_foot_collider_count": collision_count(robot_prim, UsdPhysics.CollisionAPI, "/World/envs/env_0/Robot/left_ankle"),
        "right_foot_collider_count": collision_count(robot_prim, UsdPhysics.CollisionAPI, "/World/envs/env_0/Robot/right_ankle"),
        "robot_ground_pair_filter_status": "NO_EXPLICIT_FILTER_CONFIGURED",
    }
    box_contract = None
    if physical_box is not None:
        box_prim = stage.GetPrimAtPath(PHYSICAL_BOX_CONFIG["prim_path"])
        box_prims = [box_prim]
        pending_prims = [box_prim]
        while pending_prims:
            pending = pending_prims.pop()
            children = list(pending.GetChildren())
            box_prims.extend(children)
        collision_prim_paths = [str(prim.GetPath()) for prim in box_prims if api_present(prim, UsdPhysics.CollisionAPI) is True]
        box_contract = {
            "prim_path": PHYSICAL_BOX_CONFIG["prim_path"],
            "prim_exists": bool(box_prim and box_prim.IsValid()),
            "collision_api_present": bool(collision_prim_paths),
            "collision_prim_paths": collision_prim_paths,
            "size_m": PHYSICAL_BOX_CONFIG["size_m"],
            "mass_kg": PHYSICAL_BOX_CONFIG["mass_kg"],
            "kinematic_enabled": PHYSICAL_BOX_CONFIG["kinematic_enabled"],
            "disable_gravity": PHYSICAL_BOX_CONFIG["disable_gravity"],
            "created_before_sim_reset": True,
        }
        atomic_json(run_root / "physical_box_contract_runtime.json", box_contract)
    atomic_json(run_root / "ground_contract_runtime.json", ground_contract)
    status.update({"GROUND_PRIM_EXISTS": ground_contract["ground_prim_exists"],
                   "GROUND_CONTRACT_RUNTIME": str(run_root / "ground_contract_runtime.json")})
    atomic_json(args.status_path, status)

    overview_camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device=sim.device),
                                              torch.tensor([[0.0, 0.0, 0.65]], device=sim.device))
    side_camera.set_world_poses_from_view(torch.tensor([[-2.4, 2.8, 1.6]], device=sim.device),
                                          torch.tensor([[0.35, 0.0, 0.75]], device=sim.device))
    overview_path = video_root / "CP2A7_overview.mp4"
    side_path = video_root / "CP2A7_side_contact.mp4"
    composite_path = video_root / "CP2A7_overview_side.mp4"
    overview_frames = run_root / "frames" / "overview"
    side_frames = run_root / "frames" / "side_contact"
    overview_frames.mkdir(parents=True, exist_ok=True)
    side_frames.mkdir(parents=True, exist_ok=True)
    policy = OnnxReferencePolicy(ONNX)
    if policy.input_name != "actor_obs" or policy.output_name != "action":
        raise RuntimeError("ONNX_IO_CONTRACT_FAILED")
    history = ObservationHistory.zeros(); previous_action = np.zeros(29, dtype=np.float32)
    target_official = DEFAULT_JOINT_POS.copy(); target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
    body_names = tuple(robot.body_names)
    hand_indices = (body_names.index(cp2.LEFT_FRAME), body_names.index(cp2.RIGHT_FRAME))
    shoulder_indices = (body_names.index("left_shoulder_yaw_link"), body_names.index("right_shoulder_yaw_link"))
    elbow_indices = (body_names.index("left_elbow_link"), body_names.index("right_elbow_link"))
    wrist_indices = (body_names.index("left_wrist_yaw_link"), body_names.index("right_wrist_yaw_link"))
    foot_indices = (body_names.index("left_ankle_roll_link"), body_names.index("right_ankle_roll_link"))
    illegal_indices = [index for index, name in enumerate(all_contacts.body_names) if name not in {"left_ankle_roll_link", "right_ankle_roll_link"}]
    upper_contact_indices = [index for index, name in enumerate(all_contacts.body_names) if any(token in name for token in ("shoulder", "elbow", "wrist", "rubber_hand", "torso"))]
    effort_isaac = JOINT_EFFORT_LIMIT[np.asarray(ISAACLAB_TO_OFFICIAL)]
    default_upper = DEFAULT_JOINT_POS[15:].copy(); fixed_upper = np.asarray(candidate["upper_joint_target_14d"], dtype=np.float32)
    patches = target_payload["contact_geometry_runtime"]
    cp2.create_visuals(stage, sim_utils, Gf, UsdGeom, candidate, patches)
    for side in ("left", "right"):
        desired = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
        cp2.curve(stage, f"/World/CP2A7_{side}_desired_actual_error", np.vstack((desired, desired)), (0.05, 0.95, 0.95), Gf, UsdGeom, width=0.012)
    rows = []; command_rows = []; video_frame_count = 0; previous_root = None; previous_yaw = None
    termination = None
    heartbeat(args.heartbeat_path, "P1_FULL_WRIST_RUNTIME", candidate=P1_ID, full_wrist_ik="YES")
    for step in range(TOTAL_STEPS):
            t = step * DT
            if t < cp2.DEFAULT_HOLD_S:
                phase = "DEFAULT_HOLD"; q_ref = default_upper.copy()
            elif t < cp2.DEFAULT_HOLD_S + cp2.TRANSITION_S:
                phase = "FULL_WRIST_TRANSITION"
                blend = cp2.smoothstep((t - cp2.DEFAULT_HOLD_S) / cp2.TRANSITION_S)
                q_ref = (1.0 - blend) * default_upper + blend * fixed_upper
            else:
                phase = "CONTACT_POSTURE_HOLD"; q_ref = fixed_upper.copy()
            if step % DECIMATION == 0:
                q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                fields = {"actions": previous_action, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.zeros(1, np.float32), "command_base_height": np.asarray([BASE_HEIGHT_COMMAND], np.float32),
                    "command_lin_vel": np.zeros(2, np.float32), "command_stand": np.zeros(1, np.float32),
                    "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_official - DEFAULT_JOINT_POS,
                    "dof_vel": dq_official, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": q_ref.copy()}
                obs = history.push(build_frame(fields)); previous_action = policy(obs)[0]
                policy_target = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                policy_target[15:] = np.clip(q_ref + ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
                target_official = policy_target; target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
                command_rows.append({"time_s": t, "phase": phase, "command": [0.0, 0.0, 0.0], "command_stand": 0,
                                     "command_base_height": BASE_HEIGHT_COMMAND, "command_waist_dofs": [0.0, 0.0, 0.0],
                                     "observation_shape": list(obs.shape), "ref_upper_dof_pos": cp2.values(q_ref),
                                     "upper_residual_action_enabled": True})
            robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True)
            dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt)
            if physical_box is not None:
                physical_box.update(dt)
            overview_camera.update(dt); side_camera.update(dt)
            forces = (float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()), float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()))
            row, current_root, current_yaw = cp2.make_frame_row(robot, body_names, hand_indices, shoulder_indices, elbow_indices, wrist_indices,
                foot_indices, forces, candidate, patches, q_ref, target_official, all_contacts, illegal_indices, upper_contact_indices,
                effort_isaac, previous_root, previous_yaw, phase, step, torch, np)
            for side in ("left", "right"):
                desired = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
                actual = np.asarray(row[f"{side}_contact_patch_position_W"], dtype=np.float64)
                row[f"{side}_xyz_error_W"] = (actual - desired).tolist()
            if PHYSICAL_BOX_TELEMETRY_HOOK is not None:
                row.update(PHYSICAL_BOX_TELEMETRY_HOOK(row))
            if AUDIT_HOOK is not None and step % VIDEO_STRIDE_STEPS == 0:
                actual_isaac_after = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)
                AUDIT_HOOK({
                    "step": step,
                    "time_s": t,
                    "phase": phase,
                    "q_desired_upper_14d": q_ref.copy(),
                    "q_observation_actual_official_29d": q_official.copy(),
                    "q_actual_isaac_29d": actual_isaac_after.copy(),
                    "q_actual_official_29d": actual_isaac_after[np.asarray(ISAACLAB_TO_OFFICIAL)].copy(),
                    "observation_575d": obs.copy(),
                    "observation_fields": {key: np.asarray(value).copy() for key, value in fields.items()},
                    "onnx_output_action_29d": previous_action.copy(),
                    "final_joint_target_official_29d": target_official.copy(),
                    "final_joint_target_isaac_29d": target_isaac.copy(),
                    "row": row.copy(),
                })
            if not row["finite"] and termination is None: termination = "NONFINITE_TENSOR"
            if termination is None:
                reason = stop_reason(row)
                if reason is not None: termination = reason
            row["termination"] = termination or ""
            previous_root = current_root; previous_yaw = current_yaw
            if step % VIDEO_STRIDE_STEPS == 0:
                for side in ("left", "right"):
                    cp2.update_visuals(stage, side, {"shoulder_position_W": row[f"{side}_shoulder_position_W"], "elbow_position_W": row[f"{side}_elbow_position_W"],
                        "wrist_position_W": row[f"{side}_wrist_position_W"], "contact_patch_position_W": row[f"{side}_contact_patch_position_W"],
                        "actual_contact_rotation_W": row[f"{side}_actual_contact_rotation_W"], "desired_contact_rotation_W": row[f"{side}_desired_contact_rotation_W"]}, Gf, UsdGeom)
                    desired = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
                    actual = np.asarray(row[f"{side}_contact_patch_position_W"], dtype=np.float64)
                    cp2.update_curve(stage, f"/World/CP2A7_{side}_desired_actual_error", np.vstack((desired, actual)), Gf, UsdGeom)
                overview = cv2.cvtColor(overview_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                side = cv2.cvtColor(side_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                overview = draw_p1_overlay(overview, row, "OVERVIEW_FIXED_WORLD", cv2)
                side = draw_p1_overlay(side, row, "SIDE_CONTACT_FIXED_WORLD", cv2)
                overview_path_png = overview_frames / f"frame_{video_frame_count + 1:06d}.png"
                side_path_png = side_frames / f"frame_{video_frame_count + 1:06d}.png"
                if not cv2.imwrite(str(overview_path_png), overview) or not cv2.imwrite(str(side_path_png), side):
                    raise RuntimeError("P1_PNG_FRAME_WRITE_FAILED")
                rows.append(row); video_frame_count += 1
            if step % 100 == 0:
                heartbeat(args.heartbeat_path, "P1_FULL_WRIST_RUNTIME", candidate=P1_ID, step=step,
                          video_frames=video_frame_count, termination=termination, full_wrist_ik="YES")
            if termination is not None:
                break

    if video_frame_count:
        encode_png_sequence(overview_frames, overview_path)
        encode_png_sequence(side_frames, side_path)
        indices = (1, (video_frame_count + 1) // 2, video_frame_count)
        for label, index in zip(("first", "middle", "last"), indices):
            shutil.copy2(overview_frames / f"frame_{index:06d}.png", video_root / f"CP2A7_overview_{label}.png")
            shutil.copy2(side_frames / f"frame_{index:06d}.png", video_root / f"CP2A7_side_contact_{label}.png")
            shutil.copy2(side_frames / f"frame_{index:06d}.png", video_root / f"CP2A7_{label}.png")
        encode_composite(overview_path, side_path, composite_path)

    static_ok = candidate.get("full_ik_mapping_round_trip") == "PASS" and candidate.get("full_ik_finite") == "PASS" and candidate.get("full_ik_joint_limits") == "PASS" and not candidate.get("self_collision", True) and candidate.get("status") == "PASS"
    summary = cp2.gate_summary(rows, candidate, static_ok, command_rows)
    summary.update({"candidate_id": P1_ID, "candidate_classification": summary.get("candidate_classification"),
                    "termination_reason": termination, "command_route": command_rows,
                    "video_overview_path": str(overview_path), "video_side_contact_path": str(side_path),
                    "video_overview": decode_check(overview_path, cv2), "video_side_contact": decode_check(side_path, cv2),
                    "ffprobe_overview": ffprobe_check(overview_path), "ffprobe_side_contact": ffprobe_check(side_path),
                    "full_wrist_ik": "YES", "physical_box_used": "NO", "virtual_box_used": VIRTUAL_BOX_USED,
                    "p2_p3_p4_started": "NO", "cp2b_started": "NO", "training_started": "NO",
                    "ground_contract_runtime": ground_contract})
    summary.update({"video_composite_path": str(composite_path), "video_composite": decode_check(composite_path, cv2),
                    "diagnostic_video_only": True, "transparent_guide_box_only": True})
    atomic_json(run_root / "cp2a7_no_box_diagnostic.json", summary)
    atomic_json(video_root / "cp2a7_no_box_diagnostic.json", summary)
    atomic_json(run_root / "cp2a7_time_series.json", {"candidate_id": P1_ID, "time_series": rows})
    with (run_root / "cp2a7_summary.csv").open("w", newline="") as stream:
        fields = ["candidate_id", "candidate_classification", "steps_completed", "duration_s", "root_height_min_m",
                  "root_vertical_velocity_max_abs_mps", "left_palm_normal_error_p95_deg", "right_palm_normal_error_p95_deg",
                  "left_finger_direction_error_p95_deg", "right_finger_direction_error_p95_deg", "termination_reason"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerow({field: summary.get(field) for field in fields})
    manifest = {"type": "CP2A7_PARTIAL_ORIENTATION_CHECK_AND_NO_BOX_VIDEO", "candidate_count": 1, "candidate_id": P1_ID,
                "fps": VIDEO_FPS, "physical_box_used": False, "virtual_box_used": VIRTUAL_BOX_USED,
                "p2_p3_p4_started": False, "cp2b_started": False, "training_started": False,
                "videos": {"overview": str(overview_path), "side_contact": str(side_path), "overview_side_composite": str(composite_path)},
                "decode_checks": {"overview": summary["video_overview"], "side_contact": summary["video_side_contact"], "overview_side_composite": summary["video_composite"]}}
    atomic_json(video_root / "video_manifest.json", manifest)
    status.update({"STATUS": "COMPLETE", "CURRENT_STAGE": "CP2A7_NO_BOX_DIAGNOSTIC_COMPLETE",
                   "CANDIDATE_CLASSIFICATION": summary.get("candidate_classification"), "P2_P3_P4_STARTED": "NO",
                   "CP2B_STARTED": "NO", "VIDEO_FRAME_COUNT": len(rows), "TERMINATION_REASON": termination,
                   "FULL_WRIST_IK": "YES", "RETURN_CODE": 0})
    atomic_json(args.status_path, status)
    heartbeat(args.heartbeat_path, "CP2A7_NO_BOX_DIAGNOSTIC_COMPLETE", candidate=P1_ID,
              classification=summary.get("candidate_classification"), video_frames=len(rows))
    for item in (left_foot, right_foot, all_contacts, robot, overview_camera, side_camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    for _ in range(5): simulation_app.update()
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
