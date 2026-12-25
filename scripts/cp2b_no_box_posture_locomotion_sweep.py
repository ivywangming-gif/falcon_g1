#!/usr/bin/env python3
"""CP2B no-box posture locomotion sweep with frozen physical-palm posture."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
RANK1_Q = Path("/root/autodl-tmp/robotics/runs/cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json")
FRAME_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")
FORENSIC_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_front_palm_orientation_forensic_20260807_062243/cp2b_front_palm_orientation_forensic.json")
OFFICIAL_COMMIT = "a9676d8494f57777cf8d266a644ac8e45833301"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
GROUND_PRIM_PATH = "/World/defaultGroundPlane"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE = 5
VIDEO_FPS = 40
STAND_A = 3.0
WALK_S = 6.0
STAND_B = 2.0
TOTAL_S = STAND_A + WALK_S + STAND_B
TOTAL_STEPS = int(round(TOTAL_S / DT))
FOOT_FORCE_THRESHOLD_N = 5.0
DEVELOPMENT_CLEARANCE_M = 0.05
FFMPEG = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffmpeg"
FFPROBE = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffprobe"
FFMPEG_LIB_DIRS = (
    FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu",
    FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu/pulseaudio",
)
USD_COLLISION_DIR = Path("/root/autodl-tmp/robotics/runs/cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry")
USD_COLLISION_JSON = USD_COLLISION_DIR / "usd_collision_geometry.json"
USD_COLLISION_NPZ = USD_COLLISION_DIR / "usd_collision_geometry.npz"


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


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def values(value) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def rpy_wxyz(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, q)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def quat_to_rotation_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def put_overlay(image, lines, cv2):
    overlay = image.copy()
    height = 10 + 18 * len(lines)
    cv2.rectangle(overlay, (5, 5), (440, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.58, image, 0.42, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 21 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def ffmpeg_env() -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(item) for item in FFMPEG_LIB_DIRS) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def encode_frames(frame_dir: Path, output: Path) -> None:
    result = subprocess.run([
        str(FFMPEG), "-y", "-framerate", str(VIDEO_FPS),
        "-i", str(frame_dir / "frame_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ], env=ffmpeg_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFMPEG_FAILED:{output}:{result.stderr[-800:]}")


def ffprobe_check(path: Path) -> dict:
    result = subprocess.run([
        str(FFPROBE), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=index,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ], env=ffmpeg_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    payload = json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else {}
    streams = payload.get("streams", [])
    stream = streams[0] if streams else {}
    return {
        "return_code": result.returncode,
        "nb_video_streams": len(streams),
        "codec_name": stream.get("codec_name"),
        "width": stream.get("width"), "height": stream.get("height"),
        "r_frame_rate": stream.get("r_frame_rate"), "avg_frame_rate": stream.get("avg_frame_rate"),
        "nb_frames": stream.get("nb_frames"),
        "duration_s": float(payload.get("format", {}).get("duration", 0.0) or 0.0),
        "stderr": result.stderr[-500:],
    }


def decode_check(path: Path) -> dict:
    import cv2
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
            "duration_s": count / fps if fps else 0.0, "first_middle_last_decoded": decoded}


def recursive_find_rank1(node):
    if isinstance(node, dict):
        if node.get("candidate_id") == "xB0.22_s0.14_zW0.55" and "actual_patch_position_W" in node.get("left", {}):
            return node
        for item in node.values():
            found = recursive_find_rank1(item)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = recursive_find_rank1(item)
            if found is not None:
                return found
    return None


def static_fk_reference() -> dict:
    rank = recursive_find_rank1(json.loads(FORENSIC_JSON.read_text()))
    if rank is None:
        raise RuntimeError("RANK1_FORENSIC_FK_ROW_NOT_FOUND")
    return {
        "source": str(FORENSIC_JSON),
        "candidate_id": rank.get("candidate_id"),
        "q_14d": rank.get("q_14d"),
        "left_actual_patch_position_W": rank["left"]["actual_patch_position_W"],
        "right_actual_patch_position_W": rank["right"]["actual_patch_position_W"],
        "left_palm_height_m": float(rank["left"]["actual_patch_position_W"][2]),
        "right_palm_height_m": float(rank["right"]["actual_patch_position_W"][2]),
        "method": "FK-verified rank-1 physical-palm row from prior forensic run; q and frame are unchanged",
    }


def collider_class(path: str) -> str:
    name = path.lower()
    if any(token in name for token in ("rubber_hand", "wrist", "hand", "finger")):
        return "hand_excluded"
    if "knee" in name:
        return "knee"
    if any(token in name for token in ("ankle", "shin", "lower_leg")):
        return "shin"
    if any(token in name for token in ("hip", "thigh", "upper_leg")):
        return "thigh"
    if any(token in name for token in ("pelvis", "waist", "torso")):
        return "pelvis_torso"
    return "other_nonhand"


def enumerate_colliders(stage, UsdPhysics, PhysxSchema) -> list[dict]:
    rows = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "/Robot" not in path:
            continue
        usd_collision_api = bool(prim.HasAPI(UsdPhysics.CollisionAPI))
        physx_collision_api = bool(prim.HasAPI(PhysxSchema.PhysxCollisionAPI))
        # The converted G1 asset exposes some collision shapes through the
        # link's /collisions hierarchy while Fabric may not report the API on
        # every child prim. Keep the real USD collision hierarchy as evidence.
        hierarchy_collider = "/collisions" in path
        if not (usd_collision_api or physx_collision_api or hierarchy_collider):
            continue
        rows.append({
            "path": path,
            "type": prim.GetTypeName(),
            "class": collider_class(path),
            "collision_api": usd_collision_api,
            "physx_collision_api": physx_collision_api,
            "collision_hierarchy_prim": hierarchy_collider,
            "collision_enabled": True,
        })
    if not rows:
        raise RuntimeError("RUNTIME_USD_COLLIDERS_NOT_FOUND")
    return rows


def load_usd_collision_shapes(body_names: tuple[str, ...]) -> list[dict]:
    """Load the frozen USD physics-layer shapes as local AABB corners."""
    if not USD_COLLISION_JSON.exists() or not USD_COLLISION_NPZ.exists():
        raise RuntimeError("USD_COLLISION_GEOMETRY_DATASET_MISSING")
    metadata = json.loads(USD_COLLISION_JSON.read_text())
    arrays = np.load(USD_COLLISION_NPZ)
    shapes = []
    for item in metadata["shapes"]:
        link = item["link_name"]
        source = item["source_prim"]
        if link not in body_names:
            parts = source.split("/")
            link = parts[2] if len(parts) > 2 and parts[2] in body_names else link
        if link not in body_names:
            continue
        local_rotation = np.asarray(item["local_rotation"], dtype=np.float64)
        local_translation = np.asarray(item["local_translation"], dtype=np.float64)
        if item["type"] == "Mesh":
            points = np.asarray(arrays[item["points_key"]], dtype=np.float64)
            local = points @ local_rotation.T + local_translation
        elif item["type"] == "Sphere":
            radius = float(item["radius_m"])
            local = np.asarray([[sx * radius, sy * radius, sz * radius]
                                for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float64)
            local = local @ local_rotation.T + local_translation
        else:
            radius = float(item["radius_m"])
            half_height = float(item["height_m"]) / 2.0
            local = np.asarray([[sx * radius, sy * radius, sz * half_height]
                                for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float64)
            local = local @ local_rotation.T + local_translation
        lower, upper = local.min(axis=0), local.max(axis=0)
        corners = np.asarray([[x, y, z] for x in (lower[0], upper[0])
                              for y in (lower[1], upper[1]) for z in (lower[2], upper[2])], dtype=np.float64)
        shapes.append({"source_prim": source, "link_name": link, "class": collider_class(source),
                       "local_aabb_corners": corners, "shape_type": item["type"]})
    if not shapes:
        raise RuntimeError("USD_COLLISION_SHAPE_MAPPING_EMPTY")
    return shapes


def collider_bounds(shapes: list[dict], body_names: tuple[str, ...], body_pos: np.ndarray, body_quat: np.ndarray):
    bounds = []
    for shape in shapes:
        index = body_names.index(shape["link_name"])
        rotation = quat_to_rotation_wxyz(body_quat[index])
        world = shape["local_aabb_corners"] @ rotation.T + body_pos[index]
        bounds.append((shape, world.min(axis=0), world.max(axis=0)))
    return bounds

def body_index(robot, name: str) -> int:
    try:
        return tuple(robot.body_names).index(name)
    except ValueError as exc:
        raise RuntimeError(f"BODY_NOT_FOUND:{name}") from exc


def run(args: argparse.Namespace) -> dict:
    run_root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    if sha256(ONNX) != EXPECTED_ONNX_SHA:
        raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")
    if not RANK1_Q.exists() or not FRAME_JSON.exists():
        raise RuntimeError("FROZEN_PHYSICAL_POSTURE_ARTIFACT_MISSING")
    q_payload = json.loads(RANK1_Q.read_text())
    frozen_upper = np.asarray(q_payload["q_14d"], dtype=np.float32)
    if frozen_upper.shape != (14,) or not np.isfinite(frozen_upper).all():
        raise RuntimeError("FROZEN_UPPER_Q_INVALID")
    frame_payload = json.loads(FRAME_JSON.read_text())
    physical_frame = {}
    for side in ("left", "right"):
        frame = np.asarray(frame_payload[side]["frame_from_link"], dtype=np.float64).copy()
        frame[:, 0] *= -1.0
        frame[:, 1] *= -1.0
        physical_frame[side] = {"rotation": frame, "offset": np.asarray(frame_payload[side]["p_palm_local"], dtype=np.float64)}
    static_fk = static_fk_reference()
    atomic_json(run_root / "frozen_upper_q.json", {"source": str(RANK1_Q), "candidate_id": q_payload.get("candidate_id"), "q_14d": frozen_upper})
    atomic_json(run_root / "static_palm_fk.json", static_fk)

    config_audit = {
        "official_falcon_commit": OFFICIAL_COMMIT,
        "deployment_config": str(FALCON / "sim2real/config/g1/g1_29dof_falcon.yaml"),
        "default_root_height_command_m": 0.75,
        "training_base_height_offset_range_m": [-0.25, 0.0],
        "training_base_height_absolute_range_m": [0.50, 0.75],
        "squat_commands_m": [0.70, 0.65],
        "waist_pitch_joint_exists": True,
        "waist_pitch_observation_field_exists": True,
        "waist_pitch_training_range_rad": [-0.0, 0.0],
        "waist_pitch_only_applied_when_stance": True,
        "lean_case": "UNSUPPORTED",
        "lean_reason": "official training contract fixes waist pitch to [0,0]; no ONNX modification permitted",
        "command_route": {"walk_vx_mps": 0.3, "walk_vy_mps": 0.0, "walk_yaw_rate_rps": 0.0},
    }
    atomic_json(run_root / "official_config_audit.json", config_audit)

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True).app
    import cv2
    import omni.usd
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import (
        ACTION_SCALE, DEFAULT_JOINT_POS, HISTORY_LENGTH, ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OBSERVATION_DIMS,
        OBSERVATION_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
        OnnxReferencePolicy, ObservationHistory, SINGLE_FRAME_DIM, build_frame,
    )
    from falcon_g1.cp1_runtime_constants import (
        JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
    )

    state = {"STATUS": "RUNNING", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
             "TRAINING_STARTED": "NO", "PHYSICAL_BOX_USED": "NO", "CONTACT_STARTED": "NO",
             "CP2B_STARTED": "NO", "CURRENT_STAGE": "GROUND_AND_COLLIDER_AUDIT",
             "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root), "LEAN": "UNSUPPORTED"}
    atomic_json(run_root / "status.json", state)
    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func(GROUND_PRIM_PATH, ground_cfg)
    actuators = {
        name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                                  velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]),
                                  damping=float(JOINT_KD[index]))
        for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
    }
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(
        prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(FROZEN_USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint_pos),
        actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
    right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
    camera = Camera(CameraCfg(
        prim_path="/World/CP2B_NoBox_Sweep_SideCamera", update_period=0.0,
        height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0,
                                         horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("PROVEN_ARTICULATION_CONTRACT_FAILED")
    camera.set_world_poses_from_view(torch.tensor([[0.45, 2.8, 1.15]], device=sim.device),
                                     torch.tensor([[0.30, 0.0, 0.75]], device=sim.device))
    stage = omni.usd.get_context().get_stage()
    body_names = tuple(robot.body_names)
    colliders = enumerate_colliders(stage, UsdPhysics, PhysxSchema)
    collision_shapes = load_usd_collision_shapes(body_names)
    atomic_json(run_root / "runtime_usd_collider_manifest.json", {
        "source": "runtime USD collision hierarchy plus frozen USD physics-layer shapes",
        "robot_root": "/World/envs/env_0/Robot", "runtime_hierarchy_count": len(colliders),
        "usd_shape_count": len(collision_shapes), "usd_shape_source": str(USD_COLLISION_JSON),
        "measurement": "world x projection of local AABB corners from actual USD Mesh/Sphere/Cylinder shapes",
        "colliders": colliders,
    })
    state.update({"CURRENT_STAGE": "ROLLOUTS", "GROUND_PRIM_EXISTS": bool(stage.GetPrimAtPath(GROUND_PRIM_PATH).IsValid()),
                  "GROUND_CREATED_BEFORE_SIM_RESET": "YES", "USD_COLLIDER_COUNT": len(collision_shapes)})
    atomic_json(run_root / "status.json", state)
    hand_indices = {side: body_index(robot, f"{side}_rubber_hand") for side in ("left", "right")}
    pelvis_index = body_index(robot, "pelvis")
    torso_index = body_index(robot, "torso_link")
    shoulder_indices = {side: body_index(robot, f"{side}_shoulder_yaw_link") for side in ("left", "right")}
    elbow_indices = {side: body_index(robot, f"{side}_elbow_link") for side in ("left", "right")}
    wrist_indices = {side: body_index(robot, f"{side}_wrist_yaw_link") for side in ("left", "right")}
    foot_indices = {side: body_index(robot, f"{side}_ankle_roll_link") for side in ("left", "right")}
    effort_isaac = JOINT_EFFORT_LIMIT[np.asarray(ISAACLAB_TO_OFFICIAL)]
    obs_slices = {}
    cursor = 0
    for name in OBSERVATION_ORDER:
        obs_slices[name] = (cursor, cursor + OBSERVATION_DIMS[name])
        cursor += OBSERVATION_DIMS[name]
    if cursor != SINGLE_FRAME_DIM or SINGLE_FRAME_DIM * HISTORY_LENGTH != 575:
        raise RuntimeError("OFFICIAL_OBSERVATION_CONTRACT_FAILED")
    last_frame = (HISTORY_LENGTH - 1) * SINGLE_FRAME_DIM
    policy = OnnxReferencePolicy(ONNX)
    if policy.input_name != "actor_obs" or policy.output_name != "action":
        raise RuntimeError("OFFICIAL_ONNX_IO_FAILED")

    cases = [("DEFAULT", 0.75), ("MODERATE_SQUAT_0p70", 0.70), ("MODERATE_SQUAT_0p65", 0.65)]
    summaries = []
    all_case_rows = {}
    for case_name, height_command in cases:
        frame_dir = run_root / "frames" / case_name
        frame_dir.mkdir(parents=True, exist_ok=True)
        history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        target_official = DEFAULT_JOINT_POS.copy()
        rows = []
        observation_samples = []
        routes = []
        fall = False
        fall_reason = None
        previous_root_z = None
        max_knee_reach = []
        max_shin_reach = []
        minimum_clearance = {name: [] for name in ("knee", "shin", "thigh", "pelvis_torso", "other_nonhand")}
        for step in range(TOTAL_STEPS):
            t = step * DT
            if t < STAND_A:
                phase, vx, stand = "STAND_A", 0.0, 0.0
            elif t < STAND_A + WALK_S:
                phase, vx, stand = "WALK", 0.3, 1.0
            else:
                phase, vx, stand = "STAND_B", 0.0, 0.0
            if step % DECIMATION == 0:
                q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.asarray([0.0], dtype=np.float32),
                    "command_base_height": np.asarray([height_command], dtype=np.float32),
                    "command_lin_vel": np.asarray([vx, 0.0], dtype=np.float32),
                    "command_stand": np.asarray([stand], dtype=np.float32),
                    "command_waist_dofs": np.zeros(3, dtype=np.float32),
                    "dof_pos": q_official - DEFAULT_JOINT_POS,
                    "dof_vel": dq_official,
                    "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": frozen_upper.copy(),
                }
                obs = history.push(build_frame(fields))
                previous_action = policy(obs)[0]
                target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action,
                                          JOINT_POS_LOWER, JOINT_POS_UPPER)
                target_official[15:] = np.clip(frozen_upper + ACTION_SCALE * previous_action[15:],
                                               JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
                observation_samples.append({
                    "time_s": t, "phase": phase, "command_base_height": height_command,
                    "command_base_height_observation": float(obs[0, last_frame + obs_slices["command_base_height"][0]]),
                    "command_vx_observation": float(obs[0, last_frame + obs_slices["command_lin_vel"][0]]),
                    "command_stand_observation": float(obs[0, last_frame + obs_slices["command_stand"][0]]),
                    "waist_pitch_observation": float(obs[0, last_frame + obs_slices["command_waist_dofs"][0] + 2]),
                    "ref_upper_dof_pos": values(frozen_upper), "observation_shape": list(obs.shape),
                })
                routes.append({"time_s": t, "phase": phase, "command": [vx, 0.0, 0.0],
                               "command_stand": stand, "command_base_height": height_command,
                               "command_waist_dofs": [0.0, 0.0, 0.0]})
            robot.set_joint_position_target(torch.tensor(target_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device).unsqueeze(0))
            robot.write_data_to_sim(); sim.step(render=True)
            dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt); camera.update(dt)
            root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            roll, root_pitch, yaw = rpy_wxyz(root_quat)
            torso_q = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)[torso_index]
            torso_pitch = rpy_wxyz(torso_q)[1]
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            q_now = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray(ISAACLAB_TO_OFFICIAL)]
            torque = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
            torque_ratio = np.abs(torque) / np.maximum(effort_isaac, 1e-9)
            lf = float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item())
            rf = float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item())
            all_force = all_contacts.data.net_forces_w[0].detach().cpu().numpy().astype(np.float64)
            upper_contact_force = max((float(np.linalg.norm(all_force[index])) for index, name in enumerate(all_contacts.body_names)
                                       if any(token in name for token in ("shoulder", "elbow", "wrist", "rubber_hand"))), default=0.0)
            patches = {}
            for side in ("left", "right"):
                index = hand_indices[side]
                R = quat_to_rotation_wxyz(body_quat[index])
                p = body_pos[index] + R @ physical_frame[side]["offset"]
                Rp = R @ physical_frame[side]["rotation"]
                patches[side] = {"position": p, "rotation": Rp}
            palm_plane_x = min(float(patches["left"]["position"][0]), float(patches["right"]["position"][0]))
            group_max = {name: -np.inf for name in minimum_clearance}
            group_link = {name: None for name in minimum_clearance}
            for collider, lower, upper in collider_bounds(collision_shapes, body_names, body_pos, body_quat):
                group = collider["class"]
                if group == "hand_excluded":
                    continue
                x_max = float(upper[0])
                if x_max > group_max[group]:
                    group_max[group] = x_max
                    group_link[group] = collider.get("path", collider.get("source_prim"))
            clearances = {}
            for group in minimum_clearance:
                value = None if not np.isfinite(group_max[group]) else palm_plane_x - group_max[group]
                clearances[group] = value
                if value is not None:
                    minimum_clearance[group].append(value)
            pelvis_x = float(body_pos[pelvis_index][0])
            knee_reach = None if not np.isfinite(group_max["knee"]) else group_max["knee"] - pelvis_x
            shin_reach = None if not np.isfinite(group_max["shin"]) else group_max["shin"] - pelvis_x
            if knee_reach is not None: max_knee_reach.append(knee_reach)
            if shin_reach is not None: max_shin_reach.append(shin_reach)
            root_vz = 0.0 if previous_root_z is None else (float(root[2]) - previous_root_z) / DT
            previous_root_z = float(root[2])
            finite = bool(all(np.isfinite(np.asarray(item)).all() for item in (root, root_quat, body_pos, body_quat, q_now, torque, previous_action)))
            if not finite and fall_reason is None:
                fall_reason = "NONFINITE_TENSOR"
            if root[2] < 0.55 and fall_reason is None:
                fall_reason = "ROOT_HEIGHT_BELOW_0P55"
            if (abs(roll) > 0.6 or abs(root_pitch) > 0.6) and fall_reason is None:
                fall_reason = "ROOT_ROLL_PITCH_EXCEEDED_0P6"
            if upper_contact_force > 15.0 and fall_reason is None:
                fall_reason = "NONFOOT_CONTACT_FORCE"
            fall = fall or fall_reason is not None
            row = {
                "step": step, "time_s": (step + 1) * DT, "phase": phase, "command_vx_mps": vx,
                "command_base_height_m": height_command, "command_stand": stand,
                "root_height_m": float(root[2]), "root_vertical_velocity_mps": root_vz,
                "root_roll_deg": math.degrees(roll), "root_pitch_deg": math.degrees(root_pitch),
                "torso_pitch_deg": math.degrees(torso_pitch), "root_x_m": float(root[0]), "root_y_m": float(root[1]),
                "left_foot_contact_force_N": lf, "right_foot_contact_force_N": rf,
                "foot_contact_present": bool(lf > FOOT_FORCE_THRESHOLD_N or rf > FOOT_FORCE_THRESHOLD_N),
                "both_feet_contact": bool(lf > FOOT_FORCE_THRESHOLD_N and rf > FOOT_FORCE_THRESHOLD_N),
                "upper_target_14d": values(frozen_upper), "upper_actual_q_14d": values(q_now[15:]),
                "upper_q_tracking_error_max_rad": float(np.max(np.abs(q_now[15:] - frozen_upper))),
                "upper_q_tracking_error_rms_rad": float(np.sqrt(np.mean(np.square(q_now[15:] - frozen_upper)))),
                "final_joint_position_target_29d": values(target_official),
                "torque_ratio_max": float(np.max(torque_ratio)), "upper_contact_force_max_N": upper_contact_force,
                "finite": finite, "fall": fall, "fall_reason": fall_reason,
                "palm_plane_x_W_m": palm_plane_x, "palm_x_relative_pelvis_m": palm_plane_x - pelvis_x,
                "actual_palm_left_z_m": float(patches["left"]["position"][2]),
                "actual_palm_right_z_m": float(patches["right"]["position"][2]),
                "min_knee_clearance_m": clearances["knee"], "min_shin_clearance_m": clearances["shin"],
                "min_thigh_clearance_m": clearances["thigh"], "min_pelvis_torso_clearance_m": clearances["pelvis_torso"],
                "min_other_nonhand_clearance_m": clearances["other_nonhand"],
                "knee_forward_reach_relative_pelvis_m": knee_reach,
                "shin_forward_reach_relative_pelvis_m": shin_reach,
                "knee_forward_link": group_link["knee"], "shin_forward_link": group_link["shin"],
                "patch_left_position_W": values(patches["left"]["position"]),
                "patch_right_position_W": values(patches["right"]["position"]),
            }
            row["palm_lead_over_knee_m"] = None if clearances["knee"] is None else clearances["knee"]
            rows.append(row)
            if step % VIDEO_STRIDE == 0:
                image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR)
                lines = [
                    f"{case_name}  t={(step + 1) * DT:05.2f}s  {phase}",
                    f"height={root[2]:.3f}m  torso_pitch={math.degrees(torso_pitch):+.1f}deg",
                    f"palm_z L/R={patches['left']['position'][2]:.3f}/{patches['right']['position'][2]:.3f}m",
                    f"knee_clearance={clearances['knee'] if clearances['knee'] is not None else float('nan'):+.3f}m",
                    f"torque_ratio={float(np.max(torque_ratio)):.2f}",
                ]
                image = put_overlay(image, lines, cv2)
                cv2.imwrite(str(frame_dir / f"frame_{step // VIDEO_STRIDE + 1:06d}.png"), image)
        all_case_rows[case_name] = rows
        csv_path = run_root / f"{case_name}.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        video_path = video_root / f"{case_name}.mp4"
        encode_frames(frame_dir, video_path)
        arr = lambda key: [float(row[key]) for row in rows if row.get(key) is not None]
        knee_clear = arr("min_knee_clearance_m")
        shin_clear = arr("min_shin_clearance_m")
        thigh_clear = arr("min_thigh_clearance_m")
        torso_clear = arr("min_pelvis_torso_clearance_m")
        other_clear = arr("min_other_nonhand_clearance_m")
        palm_lead = arr("palm_lead_over_knee_m")
        foot_present = [row["foot_contact_present"] for row in rows]
        foot_normal = [row["both_feet_contact"] for row in rows if row["phase"] != "WALK"]
        summary = {
            "case": case_name, "height_command_m": height_command, "status": "PASS" if not fall and len(rows) == TOTAL_STEPS else "FAIL",
            "steps_completed": len(rows), "steps_requested": TOTAL_STEPS, "duration_s": len(rows) * DT,
            "video_path": str(video_path), "raw_frame_dir": str(frame_dir), "video_frame_count": len(list(frame_dir.glob("frame_*.png"))),
            "video_ffprobe": ffprobe_check(video_path), "video_decode": decode_check(video_path),
            "fall": fall, "fall_reason": fall_reason, "stable_walk": not fall and len(rows) == TOTAL_STEPS,
            "foot_contact_normal_phase_fraction": float(np.mean(foot_normal)) if foot_normal else 0.0,
            "foot_contact_present_fraction": float(np.mean(foot_present)) if foot_present else 0.0,
            "root_height_min_m": float(min(row["root_height_m"] for row in rows)),
            "root_height_max_m": float(max(row["root_height_m"] for row in rows)),
            "root_height_tracking_error_abs_max_m": float(max(abs(row["root_height_m"] - height_command) for row in rows)),
            "root_height_tracking_error_abs_p95_m": float(np.percentile([abs(row["root_height_m"] - height_command) for row in rows], 95)),
            "torso_pitch_abs_max_deg": float(max(abs(row["torso_pitch_deg"]) for row in rows)),
            "torso_pitch_mean_deg": float(np.mean([row["torso_pitch_deg"] for row in rows])),
            "actual_palm_z_left_min_m": float(min(row["actual_palm_left_z_m"] for row in rows)),
            "actual_palm_z_right_min_m": float(min(row["actual_palm_right_z_m"] for row in rows)),
            "actual_palm_z_left_max_m": float(max(row["actual_palm_left_z_m"] for row in rows)),
            "actual_palm_z_right_max_m": float(max(row["actual_palm_right_z_m"] for row in rows)),
            "palm_x_relative_pelvis_min_m": float(min(row["palm_x_relative_pelvis_m"] for row in rows)),
            "palm_x_relative_pelvis_max_m": float(max(row["palm_x_relative_pelvis_m"] for row in rows)),
            "min_knee_clearance_m": float(min(knee_clear)) if knee_clear else None,
            "min_shin_clearance_m": float(min(shin_clear)) if shin_clear else None,
            "min_thigh_clearance_m": float(min(thigh_clear)) if thigh_clear else None,
            "min_pelvis_torso_clearance_m": float(min(torso_clear)) if torso_clear else None,
            "min_other_nonhand_clearance_m": float(min(other_clear)) if other_clear else None,
            "max_knee_forward_reach_relative_pelvis_m": float(max(max_knee_reach)) if max_knee_reach else None,
            "max_shin_forward_reach_relative_pelvis_m": float(max(max_shin_reach)) if max_shin_reach else None,
            "palm_lead_over_knee_definition": "min over frames of (min left/right palm-plane x - max knee collider x in same frame)",
            "palm_lead_over_knee_m": float(min(palm_lead)) if palm_lead else None,
            "palm_lead_over_knee_global_m": float(min(row["palm_plane_x_W_m"] for row in rows) - max(
                row["palm_plane_x_W_m"] - (row["palm_lead_over_knee_m"] or 0.0) for row in rows)),
            "development_clearance_margin_m": DEVELOPMENT_CLEARANCE_M,
            "development_knee_margin_pass": bool(knee_clear) and min(knee_clear) >= DEVELOPMENT_CLEARANCE_M,
            "development_shin_margin_pass": bool(shin_clear) and min(shin_clear) >= DEVELOPMENT_CLEARANCE_M,
            "all_nonhand_clearance_positive": bool(all(item > 0 for item in knee_clear + shin_clear + thigh_clear + torso_clear + other_clear)),
            "torque_ratio_max": float(max(row["torque_ratio_max"] for row in rows)),
            "upper_q_tracking_error_max_rad": float(max(row["upper_q_tracking_error_max_rad"] for row in rows)),
            "upper_q_tracking_error_rms_rad_p95": float(np.percentile([row["upper_q_tracking_error_rms_rad"] for row in rows], 95)),
            "upper_target_frozen": True, "upper_residual_policy_enabled": True,
            "policy": "OFFICIAL_ONNX", "physical_box_used": False, "training_started": False,
            "hard_gate": {
                "stable_walk": not fall and len(rows) == TOTAL_STEPS,
                "foot_contact_normal": bool(foot_normal) and all(foot_normal),
                "no_fall": not fall,
                "all_nonhand_clearance_positive": bool(all(item > 0 for item in knee_clear + shin_clear + thigh_clear + torso_clear + other_clear)),
                "torque_below_limit": float(max(row["torque_ratio_max"] for row in rows)) < 1.0,
            },
            "observation_samples": observation_samples, "command_routes": routes,
        }
        summary["hard_gate_pass"] = all(summary["hard_gate"].values())
        atomic_json(run_root / f"{case_name}.json", summary)
        summaries.append(summary)

    manifest = {"fps": VIDEO_FPS, "resolution": [640, 480], "cases": summaries,
                "lean": config_audit, "physical_box_used": False, "contact_started": False,
                "training_started": False, "raw_pngs_saved_before_encoding": True,
                "camera": "fixed world side camera at [0.45,2.8,1.15] targeting [0.30,0,0.75]"}
    atomic_json(run_root / "video_manifest.json", manifest)
    atomic_json(video_root / "video_manifest.json", manifest)
    state.update({"STATUS": "COMPLETE", "CURRENT_STAGE": "STOPPED_NO_BOX_CONTACT", "COMPLETED_CASES": [x["case"] for x in summaries],
                  "CP2B_STARTED": "NO", "TRAINING_STARTED": "NO"})
    atomic_json(run_root / "status.json", state)

    ranking = sorted(summaries, key=lambda item: (not item["hard_gate_pass"], -(item["palm_lead_over_knee_m"] or -np.inf), item["torque_ratio_max"], item["root_height_tracking_error_abs_p95_m"]))
    best = ranking[0] if ranking else None
    report = ["# CP2B No-Box Posture Locomotion Sweep", "", "No box, physical contact, pushing, or training was started.", "",
              f"Frozen upper q source: `{RANK1_Q}`", f"Frozen q: `{values(frozen_upper)}`", "",
              f"Settled-pelvis FK reference palm heights: left `{static_fk['left_palm_height_m']:.10f} m`, right `{static_fk['right_palm_height_m']:.10f} m`.",
              "", "## Official command audit", "",
              f"Default root-height command: `{config_audit['default_root_height_command_m']:.2f} m`; absolute official range: `{config_audit['training_base_height_absolute_range_m']}` m.",
              "Waist pitch field/joint exists, but the pinned training range is `[0, 0] rad`; LEAN is `UNSUPPORTED` and no ONNX change was made.", "",
              "## Results", "", "| Case | Stable | Foot contact | Min knee/shin clearance (m) | Palm lead over knee (m) | Torque max | Hard gate |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    def report_num(value, digits=4):
        return "n/a" if value is None else f"{value:.{digits}f}"
    for item in summaries:
        report.append(f"| {item['case']} | {item['stable_walk']} | {item['foot_contact_normal_phase_fraction']:.2f} | {report_num(item['min_knee_clearance_m'])}/{report_num(item['min_shin_clearance_m'])} | {report_num(item['palm_lead_over_knee_m'])} | {item['torque_ratio_max']:.3f} | {item['hard_gate_pass']} |")
    report += ["", f"Development margin: knee/shin clearance >= `{DEVELOPMENT_CLEARANCE_M:.2f} m`.",
               "`PALM_LEAD_OVER_KNEE = palm-plane x - knee collider x`; positive means the palm plane leads the knee.", "",
               f"Best qualifying comparison row: `{best['case'] if best else 'NONE'}`.",
               "Squat-vs-default and lean-vs-default conclusions are taken from the recorded clearance and reach columns; LEAN has no dynamic row because the official waist-pitch training range is zero.", "",
               f"- Run: `{run_root}`", f"- Videos: `{video_root}`", f"- Manifest: `{run_root / 'video_manifest.json'}`"]
    (run_root / "cp2b_no_box_posture_locomotion_sweep_report.md").write_text("\n".join(report) + "\n")
    atomic_json(run_root / "summary.json", {"stage": "CP2B_NO_BOX_POSTURE_LOCOMOTION_SWEEP", "status": "COMPLETE",
                                               "static_palm_fk": static_fk, "config_audit": config_audit,
                                               "cases": summaries, "best_comparison": best,
                                               "dynamic_contact_started": False, "training_required": "NOT_ESTABLISHED"})

    for item in (left_foot, right_foot, all_contacts, robot, camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    for _ in range(5): app.update()
    left_foot = right_foot = all_contacts = robot = camera = sim = policy = None
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    app.close(wait_for_replicator=False, skip_cleanup=False)
    return json.loads((run_root / "summary.json").read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / f"cp2b_no_box_posture_locomotion_sweep_{stamp}")
    parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / f"cp2b_no_box_posture_locomotion_sweep_{stamp}")
    args = parser.parse_args()
    result = run(args)
    print("CP2B_NO_BOX_POSTURE_LOCOMOTION_SWEEP=COMPLETE", flush=True)
    print(f"RUN_ROOT={args.run_root.resolve()}", flush=True)
    print(f"VIDEO_ROOT={args.video_root.resolve()}", flush=True)
    print("LEAN=UNSUPPORTED", flush=True)
    print("PHYSICAL_BOX_USED=NO", flush=True)
    print("DYNAMIC_CONTACT_STARTED=NO", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
