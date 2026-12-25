#!/usr/bin/env python3
"""Render the persisted CP2B P1 best q without policy or physical contact.

The robot state is written directly every frame.  The box is a USD visual-only
guide with no collision API, and all numeric contact metrics come from the
persisted full-wrist FK/collision result rather than a new IK solve.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
STATIC_RUN = Path("/root/autodl-tmp/robotics/runs/cp2b_p1_real_box_face_contact_search_20260807_025852")
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
ROOT_Z = 0.7984153032302856
VIDEO_FPS = 40
DIAGNOSTIC_S = 4.0
TOTAL_STEPS = int(round(VIDEO_FPS * DIAGNOSTIC_S))
BEST_ID = "d0p28_z0p72_s0p15"
BEST_SEED = "symmetric_bent_elbow_14d"
FFMPEG = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffmpeg"
FFPROBE = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffprobe"
FFMPEG_LIB_DIRS = (FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu",
                   FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu/pulseaudio")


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


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def normalize(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def desired_rotation() -> np.ndarray:
    # Columns are +x palm normal, -y lateral, -z finger semantic direction.
    return np.diag([1.0, -1.0, -1.0])


def load_best(static_path: Path) -> tuple[dict, dict, dict]:
    payload = json.loads(static_path.read_text())
    solution = next(item for item in payload["solutions"] if item["candidate_id"] == BEST_ID)
    seed = next(item for item in solution["seed_solutions"] if item["seed_name"] == BEST_SEED)
    candidate = {
        "candidate_id": BEST_ID,
        "d_m": float(solution["d_m"]),
        "contact_z_m": float(solution["contact_z_m"]),
        "half_separation_m": float(solution["half_separation_m"]),
        "left_contact_world_m": solution["left_contact_world_m"],
        "right_contact_world_m": solution["right_contact_world_m"],
        "left_desired_contact_rotation_W": desired_rotation().tolist(),
        "right_desired_contact_rotation_W": desired_rotation().tolist(),
        "upper_joint_target_14d": seed["q_14d"],
        "status": "STATIC_POSITION_FAIL",
    }
    return payload, candidate, seed


def exact_metrics(candidate: dict, seed: dict, payload: dict) -> dict:
    desired = desired_rotation()
    result = {
        "target_xyz_W": {}, "actual_patch_xyz_W": {}, "error_xyz_W": {},
        "normal_gap_m": {}, "lateral_error_m": {}, "height_error_m": {},
        "palm_normal_error_deg": {}, "finger_direction_W": {},
    }
    for side in ("left", "right"):
        target = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
        actual = np.asarray(seed[side]["contact_patch_position_W"], dtype=np.float64)
        rotation = np.asarray(seed[side]["actual_contact_rotation_W"], dtype=np.float64)
        error = actual - target
        result["target_xyz_W"][side] = target.tolist()
        result["actual_patch_xyz_W"][side] = actual.tolist()
        result["error_xyz_W"][side] = error.tolist()
        result["normal_gap_m"][side] = float(actual[0] - float(candidate["d_m"]))
        result["lateral_error_m"][side] = float(actual[1] - target[1])
        result["height_error_m"][side] = float(actual[2] - target[2])
        result["palm_normal_error_deg"][side] = float(angle_deg(rotation[:, 0], desired[:, 0]))
        result["finger_direction_W"][side] = rotation[:, 2].tolist()
    result["normal_gap_definition"] = "actual_patch_x_W - rear_face_x_W"
    result["lateral_error_definition"] = "actual_patch_y_W - target_y_W"
    result["height_error_definition"] = "actual_patch_z_W - target_z_W"
    result["rear_face_x_W_m"] = float(candidate["d_m"])
    result["finger_target_W"] = [0.0, 0.0, -1.0]
    result["finger_direction_error_deg"] = {
        side: float(seed[side]["finger_direction_error_deg"]) for side in ("left", "right")
    }
    result["box_geometry_m"] = BOX_DIMS.tolist()
    result["contact_geometry_runtime"] = payload["contact_geometry_runtime"]
    pairs = seed["robot_box"]["collision_pairs"]
    result["allowed_hand_collision_pairs"] = pairs
    result["hand_penetration_depth_m"] = {
        item["link_name"]: max(0.0, -float(item["distance_m"]))
        for item in pairs if float(item["distance_m"]) < 0.0
    }
    result["minimum_robot_box_distance_m"] = float(seed["robot_box"]["minimum_robot_box_distance_m"])
    result["minimum_non_hand_robot_box_distance_m"] = float(seed["robot_box"]["minimum_non_hand_robot_box_distance_m"])
    result["decision"] = (
        "PRECONTACT_CANDIDATE"
        if all(abs(result["lateral_error_m"][side]) <= 0.02 and abs(result["height_error_m"][side]) <= 0.02 for side in ("left", "right"))
        and all(-0.06 <= result["normal_gap_m"][side] <= -0.02 for side in ("left", "right"))
        else "NOT_PRECONTACT_CANDIDATE"
    )
    result["next_single_variable"] = "z_decrease" if result["decision"] != "PRECONTACT_CANDIDATE" else None
    return result


def curve(stage, path: str, points: np.ndarray, color, Gf, UsdGeom, width: float = 0.008) -> None:
    item = UsdGeom.BasisCurves.Define(stage, path)
    item.CreateTypeAttr("linear")
    item.CreateCurveVertexCountsAttr([len(points)])
    item.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    item.CreateWidthsAttr([width])
    item.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def update_curve(stage, path: str, points: np.ndarray, Gf, UsdGeom) -> None:
    prim = stage.GetPrimAtPath(path)
    if prim:
        UsdGeom.BasisCurves(prim).GetPointsAttr().Set([Gf.Vec3f(*map(float, p)) for p in points])


def marker_translate(stage, path: str, point: np.ndarray, Gf, UsdGeom) -> None:
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return
    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    if ops:
        ops[0].Set(Gf.Vec3f(*map(float, point)))


def create_visuals(stage, sim_utils, Gf, UsdGeom, candidate: dict, actual: dict) -> None:
    paths = ["/World/CP2B_P1_DiagnosticBox", "/World/CP2B_P1_RearFace"]
    for side in ("left", "right"):
        paths += [f"/World/CP2B_P1_{side}_{kind}" for kind in ("target", "actual")]
        paths += [f"/World/CP2B_P1_{side}_{kind}" for kind in ("target_plane", "actual_plane", "target_normal", "actual_normal", "error")]
    for path in paths:
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)

    d = float(candidate["d_m"])
    center = np.asarray([d + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0])
    box = UsdGeom.Cube.Define(stage, "/World/CP2B_P1_DiagnosticBox")
    box.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(box.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3f(*center))
    xform.AddScaleOp().Set(Gf.Vec3f(*BOX_DIMS))
    box.CreateDisplayColorAttr([Gf.Vec3f(0.10, 0.32, 0.80)])
    box.CreateDisplayOpacityAttr([0.10])
    rear = UsdGeom.Cube.Define(stage, "/World/CP2B_P1_RearFace")
    rear.CreateSizeAttr(1.0)
    rear_xform = UsdGeom.Xformable(rear.GetPrim())
    rear_xform.AddTranslateOp().Set(Gf.Vec3f(d - 0.001, 0.0, BOX_DIMS[2] / 2.0))
    rear_xform.AddScaleOp().Set(Gf.Vec3f(0.002, BOX_DIMS[1], BOX_DIMS[2]))
    rear.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.65, 0.04)])
    rear.CreateDisplayOpacityAttr([0.35])

    desired = desired_rotation()
    for side, color in (("left", (1.0, 0.25, 0.12)), ("right", (0.12, 0.95, 0.32))):
        target = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
        point = np.asarray(actual[side]["position_W"], dtype=np.float64)
        for name, radius, marker_color, position in (
            ("target", 0.028, (1.0, 0.65, 0.05), target),
            ("actual", 0.022, (0.05, 0.95, 0.95), point),
        ):
            cfg = sim_utils.SphereCfg(radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=marker_color))
            cfg.func(f"/World/CP2B_P1_{side}_{name}", cfg, translation=tuple(position))
        target_plane = patch_plane(target, desired, 0.075)
        actual_plane = patch_plane(point, np.asarray(actual[side]["rotation_W"]), 0.075)
        curve(stage, f"/World/CP2B_P1_{side}_target_plane", target_plane, (1.0, 0.65, 0.05), Gf, UsdGeom, 0.009)
        curve(stage, f"/World/CP2B_P1_{side}_actual_plane", actual_plane, (0.05, 0.95, 0.95), Gf, UsdGeom, 0.009)
        curve(stage, f"/World/CP2B_P1_{side}_target_normal", np.vstack((target, target + desired[:, 0] * 0.14)), (1.0, 0.45, 0.02), Gf, UsdGeom, 0.012)
        curve(stage, f"/World/CP2B_P1_{side}_actual_normal", np.vstack((point, point + np.asarray(actual[side]["rotation_W"])[:, 0] * 0.14)), (0.02, 0.80, 1.0), Gf, UsdGeom, 0.012)
        curve(stage, f"/World/CP2B_P1_{side}_error", np.vstack((target, point)), (1.0, 1.0, 1.0), Gf, UsdGeom, 0.006)


def patch_plane(point: np.ndarray, rotation: np.ndarray, half: float) -> np.ndarray:
    return np.vstack((point + half * rotation[:, 1] + half * rotation[:, 2],
                      point - half * rotation[:, 1] + half * rotation[:, 2],
                      point - half * rotation[:, 1] - half * rotation[:, 2],
                      point + half * rotation[:, 1] - half * rotation[:, 2],
                      point + half * rotation[:, 1] + half * rotation[:, 2]))


def actual_from_robot(robot, body_names, patches, cp2) -> dict:
    body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
    body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
    result = {}
    for side in ("left", "right"):
        body_name = "left_rubber_hand" if side == "left" else "right_rubber_hand"
        index = body_names.index(body_name)
        rotation = cp2.quat_to_rotation_wxyz(body_quat[index])
        patch_rotation = rotation @ np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        patch_position = body_pos[index] + rotation @ np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64)
        result[side] = {"position_W": patch_position, "rotation_W": patch_rotation}
    return result


def overlay(image, camera_name: str, metrics: dict, actual: dict, cv2) -> np.ndarray:
    lines = [
        f"CP2B P1 STATIC Q DIAG | {camera_name}",
        f"target x/y/z L {metrics['target_xyz_W']['left']} R {metrics['target_xyz_W']['right']}",
        f"actual x/y/z L {actual['left']['position_W']} R {actual['right']['position_W']}",
        f"err xyz L {metrics['error_xyz_W']['left']} R {metrics['error_xyz_W']['right']}",
        f"gap/lat/height L {metrics['normal_gap_m']['left']:.3f}/{metrics['lateral_error_m']['left']:.3f}/{metrics['height_error_m']['left']:.3f}  R {metrics['normal_gap_m']['right']:.3f}/{metrics['lateral_error_m']['right']:.3f}/{metrics['height_error_m']['right']:.3f}",
        f"normal err L/R {metrics['palm_normal_error_deg']['left']:.2f}/{metrics['palm_normal_error_deg']['right']:.2f} deg | finger rank-only",
        "box 1.20 x 0.70 x 0.80 m | visual-only, no policy, no contact",
    ]
    overlay_image = image.copy()
    height = 16 * len(lines) + 10
    cv2.rectangle(overlay_image, (5, 5), (639, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay_image, 0.55, image, 0.45, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (10, 18 + 16 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def encode_pngs(frame_dir: Path, output: Path) -> None:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(item) for item in FFMPEG_LIB_DIRS) + ":" + env.get("LD_LIBRARY_PATH", "")
    subprocess.run([str(FFMPEG), "-y", "-framerate", str(VIDEO_FPS), "-i", str(frame_dir / "frame_%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                   check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def encode_reel(videos: list[Path], output: Path) -> None:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(item) for item in FFMPEG_LIB_DIRS) + ":" + env.get("LD_LIBRARY_PATH", "")
    subprocess.run([str(FFMPEG), "-y", "-i", str(videos[0]), "-i", str(videos[1]), "-i", str(videos[2]),
                    "-filter_complex", "[0:v][1:v][2:v]hstack=inputs=3[v]", "-map", "[v]", "-r", str(VIDEO_FPS),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                   check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def video_check(path: Path) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(item) for item in FFMPEG_LIB_DIRS) + ":" + env.get("LD_LIBRARY_PATH", "")
    probe = subprocess.run([str(FFPROBE), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration",
                            "-of", "json", str(path)], check=False, capture_output=True, text=True, env=env)
    payload = json.loads(probe.stdout) if probe.stdout.strip() else {}
    stream = payload.get("streams", [{}])[0] if payload.get("streams") else {}
    return {"nb_video_streams": len(payload.get("streams", [])), "codec_name": stream.get("codec_name"),
            "width": stream.get("width"), "height": stream.get("height"), "fps": stream.get("r_frame_rate"),
            "frame_count": stream.get("nb_frames"), "duration_s": float(payload.get("format", {}).get("duration", 0.0) or 0.0),
            "return_code": probe.returncode}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-run", type=Path, default=STATIC_RUN)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--video-root", type=Path, default=None)
    args = parser.parse_args()
    stamp = now_stamp()
    run_root = (args.run_root or (REPO.parent / "runs" / f"cp2b_p1_best_candidate_diagnosis_{stamp}")).resolve()
    video_root = (args.video_root or (REPO.parent / "videos" / f"cp2b_p1_best_candidate_diagnosis_{stamp}")).resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    static_path = args.static_run / "cp2b_p1_real_box_face_contact_search.json"
    payload, candidate, seed = load_best(static_path)
    metrics = exact_metrics(candidate, seed, payload)
    atomic_json(run_root / "best_candidate_metrics.json", {"candidate": candidate, "metrics": metrics, "static_seed": seed})
    atomic_json(video_root / "best_candidate_metrics.json", {"candidate": candidate, "metrics": metrics})
    state = {"STATUS": "RUNNING", "STAGE": "CP2B_P1_BEST_CANDIDATE_DIAGNOSIS", "POLICY_STARTED": "NO",
             "TRAINING_STARTED": "NO", "PHYSICAL_BOX_USED": "NO", "BOX_VISUAL_ONLY": "YES",
             "CANDIDATE": BEST_ID, "SEED": BEST_SEED, "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root),
             "static_search_run": str(args.static_run.resolve())}
    atomic_json(run_root / "status.json", state)

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app
    import cv2
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    import cp2_full_wrist_posture_canary as cp2
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OFFICIAL_POLICY_JOINT_ORDER
    from falcon_g1.cp1_policy import JOINT_KD, JOINT_KP
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT

    sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                 velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]))
                 for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ROOT_Z), joint_pos=initial_joint_pos), actuators=actuators))

    def camera(path: str) -> Camera:
        return Camera(CameraCfg(prim_path=path, update_period=0.0, height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=26.0, focus_distance=3.0, horizontal_aperture=20.955,
                                              clipping_range=(0.05, 20.0))))
    cameras = {"FRONT": camera("/World/CP2B_P1_FrontCamera"),
               "SIDE": camera("/World/CP2B_P1_SideCamera"),
               "HAND_CLOSE": camera("/World/CP2B_P1_HandCloseCamera")}
    sim.reset(); robot.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
        raise RuntimeError("ISAACLAB_JOINT_ORDER_MISMATCH")
    stage = omni.usd.get_context().get_stage()
    fixed_official = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32).copy()
    fixed_official[15:] = np.asarray(candidate["upper_joint_target_14d"], dtype=np.float32)
    fixed_isaac = fixed_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
    root_pose = robot.data.root_pose_w.clone(); root_pose[0, :3] = torch.tensor([0.0, 0.0, ROOT_Z], device=sim.device); root_pose[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=sim.device)
    root_velocity = torch.zeros((1, 6), device=sim.device)
    joints = torch.tensor(fixed_isaac, device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
    robot.write_root_pose_to_sim(root_pose); robot.write_root_velocity_to_sim(root_velocity); robot.write_joint_state_to_sim(joints, torch.zeros_like(joints)); robot.set_joint_position_target(joints); robot.write_data_to_sim(); robot.update(0.0)
    create_visuals(stage, sim_utils, Gf, UsdGeom, candidate, actual_from_robot(robot, tuple(robot.body_names), payload["contact_geometry_runtime"], cp2))
    views = {
        "FRONT": ([-2.25, 0.0, 1.15], [0.43, 0.0, 0.66]),
        "SIDE": ([-1.05, 2.10, 1.25], [0.43, 0.0, 0.70]),
        "HAND_CLOSE": ([-0.62, 0.92, 0.93], [0.27, 0.0, 0.74]),
    }
    for name, (position, target) in views.items():
        cameras[name].set_world_poses_from_view(torch.tensor([position], device=sim.device), torch.tensor([target], device=sim.device))

    frame_dirs = {name: run_root / "frames" / name.lower() for name in cameras}
    for directory in frame_dirs.values(): directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for step in range(TOTAL_STEPS):
        robot.write_root_pose_to_sim(root_pose); robot.write_root_velocity_to_sim(root_velocity)
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints)); robot.set_joint_position_target(joints); robot.write_data_to_sim()
        sim.step(render=True); robot.update(sim.get_physics_dt())
        actual = actual_from_robot(robot, tuple(robot.body_names), payload["contact_geometry_runtime"], cp2)
        row = {"step": step, "time_s": step / VIDEO_FPS, "q_target_14d": candidate["upper_joint_target_14d"],
               "q_actual_14d": robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(OFFICIAL_TO_ISAACLAB)][15:].astype(float).tolist()}
        for side in ("left", "right"):
            target = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
            point = actual[side]["position_W"]
            row[f"{side}_actual_patch_xyz_W"] = point.tolist(); row[f"{side}_error_xyz_W"] = (point - target).tolist()
        rows.append(row)
        if step % 1 == 0:
            for side in ("left", "right"):
                target = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64); point = actual[side]["position_W"]; rotation = actual[side]["rotation_W"]
                marker_translate(stage, f"/World/CP2B_P1_{side}_actual", point, Gf, UsdGeom)
                update_curve(stage, f"/World/CP2B_P1_{side}_actual_plane", patch_plane(point, rotation, 0.075), Gf, UsdGeom)
                update_curve(stage, f"/World/CP2B_P1_{side}_actual_normal", np.vstack((point, point + rotation[:, 0] * 0.14)), Gf, UsdGeom)
                update_curve(stage, f"/World/CP2B_P1_{side}_error", np.vstack((target, point)), Gf, UsdGeom)
            for name, cam in cameras.items():
                cam.update(sim.get_physics_dt())
                image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                image = overlay(image, name, metrics, actual, cv2)
                cv2.imwrite(str(frame_dirs[name] / f"frame_{step + 1:06d}.png"), image)

    videos = []
    for name, directory in frame_dirs.items():
        output = video_root / f"P1_best_{name.lower()}.mp4"; encode_pngs(directory, output); videos.append(output)
        for label, index in (("first", 1), ("middle", TOTAL_STEPS // 2), ("last", TOTAL_STEPS)):
            source = directory / f"frame_{index:06d}.png"
            if source.exists():
                import shutil
                shutil.copy2(source, video_root / f"P1_best_{name.lower()}_{label}.png")
    reel = video_root / "P1_best_diagnosis_reel.mp4"; encode_reel(videos, reel)
    manifest = {"stage": "CP2B_P1_BEST_CANDIDATE_DIAGNOSIS", "policy_started": False, "training_started": False,
                "physical_box_used": False, "box_visual_only": True, "candidate_id": BEST_ID, "seed": BEST_SEED,
                "fps": VIDEO_FPS, "duration_s": DIAGNOSTIC_S, "videos": {name.lower(): str(path) for name, path in zip(cameras, videos)},
                "reel": str(reel), "video_checks": {path.name: video_check(path) for path in [*videos, reel]}}
    atomic_json(run_root / "video_manifest.json", manifest); atomic_json(video_root / "video_manifest.json", manifest)
    with (run_root / "diagnostic_time_series.csv").open("w", newline="") as stream:
        fields = sorted(set().union(*(row.keys() for row in rows))); writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    final = {"stage": "CP2B_P1_BEST_CANDIDATE_DIAGNOSIS", "candidate_id": BEST_ID, "seed": BEST_SEED,
             "policy_started": "NO", "training_started": "NO", "physical_box_used": "NO", "box_visual_only": "YES",
             "metrics": metrics, "video_manifest": str(video_root / "video_manifest.json"), "run_root": str(run_root), "video_root": str(video_root)}
    atomic_json(run_root / "cp2b_p1_best_candidate_diagnosis.json", final); atomic_json(video_root / "cp2b_p1_best_candidate_diagnosis.json", final)
    state.update({"STATUS": "COMPLETE", "VIDEO_MANIFEST": str(video_root / "video_manifest.json"), "DECISION": metrics["decision"], "NEXT_SINGLE_VARIABLE": metrics["next_single_variable"]})
    atomic_json(run_root / "status.json", state)
    for item in (*cameras.values(), robot):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    for _ in range(3): simulation_app.update()
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    print(f"STATUS=CP2B_P1_BEST_CANDIDATE_DIAGNOSIS_COMPLETE\nRUN_ROOT={run_root}\nVIDEO_ROOT={video_root}\nDECISION={metrics['decision']}\nPOLICY_STARTED=NO\nTRAINING_STARTED=NO", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
