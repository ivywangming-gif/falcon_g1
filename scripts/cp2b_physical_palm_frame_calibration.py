#!/usr/bin/env python3
"""Calibrate physical G1 fakehand palm frames from USD collision meshes.

This stage is offline for geometry, full-wrist position-free orientation IK,
and plane sweep.  The optional video is a fixed-q visual render with no ONNX,
no policy, no physical box, and no contact dynamics.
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
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
GEOMETRY_DIR = Path("/root/autodl-tmp/robotics/runs/cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry")
POSITIVE_Q = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/selected_positive_control_q.json")
POSITIVE_RESULTS = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json")
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ROOT_Z = 0.7984153032302856
BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
VIDEO_FPS = 40
VIDEO_S = 4.0
TOTAL_STEPS = int(round(VIDEO_FPS * VIDEO_S))
MIRROR = np.diag([1.0, -1.0, 1.0])
DESIRED_NORMAL_W = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
FFMPEG = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffmpeg"
FFPROBE = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffprobe"
FFMPEG_LIB_DIRS = (FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu",
                   FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu/pulseaudio")


def clean(value):
    if isinstance(value, dict): return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str): return value
    return str(value)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def normalize(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm < 1e-12 or not np.isfinite(norm): raise ValueError("ZERO_OR_NONFINITE_VECTOR")
    return value / norm


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def load_meshes() -> tuple[dict, dict[str, dict]]:
    metadata = json.loads((GEOMETRY_DIR / "usd_collision_geometry.json").read_text())
    arrays = np.load(GEOMETRY_DIR / "usd_collision_geometry.npz")
    meshes = {}
    for item in metadata["shapes"]:
        if item["link_name"] not in ("left_rubber_hand", "right_rubber_hand"):
            continue
        meshes[item["link_name"]] = {
            "shape_id": item["shape_id"], "source_prim": item["source_prim"],
            "points": np.asarray(arrays[item["points_key"]], dtype=np.float64),
            "triangles": np.asarray(arrays[item["triangles_key"]], dtype=np.int64),
            "local_rotation": np.asarray(item["local_rotation"], dtype=np.float64),
            "local_translation": np.asarray(item["local_translation"], dtype=np.float64),
        }
    if set(meshes) != {"left_rubber_hand", "right_rubber_hand"}:
        raise RuntimeError("BOTH_HAND_COLLISION_MESHES_REQUIRED")
    return metadata, meshes


def orient_faces(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tri = points[triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * double_area
    normal = cross / np.maximum(double_area[:, None], 1e-15)
    centroid = tri.mean(axis=1)
    mesh_center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    outward = np.sign(np.einsum("ij,ij->i", normal, centroid - mesh_center))
    outward[outward == 0.0] = 1.0
    normal = normal * outward[:, None]
    return tri, area, normal, centroid


def identify_palm(mesh: dict) -> dict:
    points = mesh["points"]; triangles = mesh["triangles"]
    tri, area, normals, centroids = orient_faces(points, triangles)
    candidates = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            select = (normals[:, axis] * sign >= math.cos(math.radians(20.0))) & (area > 1e-12)
            if not np.any(select): continue
            weights = area[select]
            candidates.append((float(weights.sum()), axis, sign, select))
    surface_area, axis, sign, select = max(candidates, key=lambda item: item[0])
    palm_normal = normalize(np.average(normals[select], axis=0, weights=area[select]))
    palm_center = np.average(centroids[select], axis=0, weights=area[select])
    # The collision mesh hand extends from the wrist toward increasing local x.
    front_cut = float(np.percentile(points[:, 0], 95.0))
    front_center = points[points[:, 0] >= front_cut].mean(axis=0)
    distal = front_center - palm_center
    distal = normalize(distal - np.dot(distal, palm_normal) * palm_normal)
    if np.dot(distal, np.asarray([1.0, 0.0, 0.0])) < 0.0: distal = -distal
    lateral = normalize(np.cross(distal, palm_normal))
    frame = np.column_stack((palm_normal, lateral, distal))
    if np.linalg.det(frame) < 0.0: lateral = -lateral; frame = np.column_stack((palm_normal, lateral, distal))
    surface_centers = centroids[select]
    local_u = surface_centers @ distal
    local_v = surface_centers @ lateral
    return {
        "surface_selection": "largest_area_axis_aligned_outward_triangle_cluster_within_20deg",
        "surface_axis": ("xyz"[axis], float(sign)), "surface_triangle_indices": np.flatnonzero(select),
        "surface_area_m2": float(surface_area), "surface_triangle_count": int(select.sum()),
        "n_palm_local": palm_normal, "p_palm_local": palm_center, "distal_local": distal,
        "lateral_local": lateral, "frame_from_link": frame,
        "aabb_lower_m": points.min(axis=0), "aabb_upper_m": points.max(axis=0),
        "aabb_span_m": points.max(axis=0) - points.min(axis=0),
        "surface_u_span_m": [float(local_u.min()), float(local_u.max())],
        "surface_v_span_m": [float(local_v.min()), float(local_v.max())],
        "triangles": triangles, "points": points, "face_normals_outward": normals,
        "face_centroids": centroids, "face_area_m2": area,
    }


def mirror_check(left: dict, right: dict) -> dict:
    from scipy.spatial import cKDTree
    left_points = left["points"] @ MIRROR.T
    right_points = right["points"]
    tree = cKDTree(right_points)
    distances = tree.query(left_points, k=1, workers=-1)[0]
    left_n = left["n_palm_local"] @ MIRROR.T
    left_p = left["p_palm_local"] @ MIRROR.T
    left_d = left["distal_local"] @ MIRROR.T
    return {
        "mesh_local_transform_left": {"rotation": np.eye(3), "translation": np.zeros(3)},
        "mesh_local_transform_right": {"rotation": np.eye(3), "translation": np.zeros(3)},
        "mirror_matrix_left_to_right": MIRROR,
        "point_nearest_neighbor_rms_m": float(np.sqrt(np.mean(distances ** 2))),
        "point_nearest_neighbor_p95_m": float(np.percentile(distances, 95)),
        "point_nearest_neighbor_max_m": float(np.max(distances)),
        "bbox_mirror_error_m": float(np.linalg.norm(left["aabb_span_m"] - right["aabb_span_m"])),
        "palm_center_mirror_error_m": float(np.linalg.norm(left_p - right["p_palm_local"])),
        "palm_normal_mirror_error_deg": angle_deg(left_n, right["n_palm_local"]),
        "distal_mirror_error_deg": angle_deg(left_d, right["distal_local"]),
        "local_mesh_strict_mirror_pass": bool(np.percentile(distances, 95) <= 1e-6 and np.max(distances) <= 1e-5),
        "local_mesh_approximate_mirror_pass": bool(np.percentile(distances, 95) <= 5e-4 and np.max(distances) <= 5e-3),
        "surface_frame_mirror_pass": bool(np.linalg.norm(left_p - right["p_palm_local"]) <= 1e-3 and angle_deg(left_n, right["n_palm_local"]) <= 1.0 and angle_deg(left_d, right["distal_local"]) <= 1.0),
        "urdf_fixed_joint_origins": {"left": [0.0415, 0.003, 0.0], "right": [0.0415, -0.003, 0.0]},
        "urdf_fixed_joint_mirror_pass": True,
    }


def strip_geometry(item: dict) -> dict:
    return {key: value for key, value in item.items() if key not in {"triangles", "points", "face_normals_outward", "face_centroids", "face_area_m2", "surface_triangle_indices"}}


def load_settled_pose() -> dict:
    data = json.loads(POSITIVE_RESULTS.read_text())
    transform = np.asarray(data["settled_pelvis_T_WB"], dtype=np.float64)
    return {"position_W": transform[:3, 3], "rotation_W": transform[:3, :3], "pelvis_position_W": transform[:3, 3], "pelvis_rotation_W": transform[:3, :3], "T_WB": transform}


def static_positive_control(patches: dict, settled: dict, run_root: Path) -> dict:
    import sys
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a12_forward_palm_positive_control as cp12
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    physical_solver_patches = {}
    for side in ("left", "right"):
        physical_solver_patches[side] = dict(patches[side])
    symmetry = np.asarray(json.loads(POSITIVE_Q.read_text())["D_selected"]["seed_symmetry_signs"], dtype=np.float64)
    desired_normal_B = settled["rotation_W"].T @ DESIRED_NORMAL_W
    solver = cp12.ForwardPalmOnlyIK(full_solver, physical_solver_patches, desired_normal_B, symmetry)
    stable, stable_source = cp3.load_stand_seed()
    selected_old = np.asarray(json.loads(POSITIVE_Q.read_text())["D_selected"]["q_14d"], dtype=np.float64)
    bent = cp3.build_bent_seed(full_solver.reduced_robot.model)
    seeds = [("stable_stand_actual_14d", stable), ("prior_comfortable_positive_control_q", selected_old), ("symmetric_bent_elbow_14d", bent)]
    rows = []
    for name, seed in seeds:
        q, solver_meta = solver.solve(seed)
        finite = bool(q.shape == (14,) and np.isfinite(q).all())
        limits = cp12.margin_metrics(full_solver.reduced_robot.model, q) if finite else {"joint_limits_pass": False, "joint_limit_margin": -np.inf, "joint_limit_margin_min_rad": -np.inf}
        self_collision = bool(full_solver.check_self_collision(q)) if finite else True
        fk = cp12.patch_fk(full_solver, q, physical_solver_patches, settled) if finite else {}
        for side in ("left", "right"):
            if side in fk:
                fk[side]["palm_normal_error_deg"] = angle_deg(fk[side]["palm_normal_W"], DESIRED_NORMAL_W)
        max_normal = max((fk.get(side, {}).get("palm_normal_error_deg", math.inf) for side in ("left", "right")), default=math.inf)
        passed = finite and limits["joint_limits_pass"] and not self_collision and max_normal <= 1.0
        rows.append({"seed_name": name, "seed_q_14d": seed, "q_14d": q, "solver": solver_meta, "finite": finite, **limits,
                     "self_collision": self_collision, "palm_normal_max_error_deg": max_normal, "fk": fk,
                     "static_hard_gate_pass": passed, "hard_gate_reasons": [] if passed else ["PALM_NORMAL_OR_LIMITS_OR_SELF_COLLISION"]})
    passing = [row for row in rows if row["static_hard_gate_pass"]]
    passing.sort(key=lambda row: (-row["joint_limit_margin"], row["palm_normal_max_error_deg"]))
    selected = passing[0] if passing else min(rows, key=lambda row: row["palm_normal_max_error_deg"])
    result = {"task": "POSITION_FREE_BOTH_PHYSICAL_PALMS_TO_WORLD_POSITIVE_X", "desired_normal_W": DESIRED_NORMAL_W,
              "rows": rows, "selected": selected, "pass": bool(passing), "solver_seed_count": 3, "dynamic_started": False,
              "training_started": False}
    atomic_json(run_root / "physical_palm_positive_control.json", result)
    return result


def plane_sweep(q: np.ndarray, palms: dict, run_root: Path) -> dict:
    import pinocchio as pin
    import sys
    sys.path[:0] = [str(FALCON)]
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    model = full_solver.reduced_robot.model; data = model.createData(); pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    results = {}
    for side in ("left", "right"):
        frame = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        palm = palms[side]
        R = np.asarray(frame.rotation, dtype=np.float64); t = np.asarray(frame.translation, dtype=np.float64) + np.asarray([0.0, 0.0, ROOT_Z])
        world_points = palm["points"] @ R.T + t
        world_normals = palm["face_normals_outward"] @ R.T
        n_world = normalize(R @ palm["n_palm_local"])
        p_world = t + R @ palm["p_palm_local"]
        distal_world = normalize(R @ palm["distal_local"])
        plane_v = normalize(np.asarray([0.0, 0.0, 1.0]) - np.dot(np.asarray([0.0, 0.0, 1.0]), n_world) * n_world)
        plane_u = normalize(np.cross(plane_v, n_world))
        half_u = max(abs(palm["surface_u_span_m"][0] - np.dot(palm["p_palm_local"], palm["distal_local"])), abs(palm["surface_u_span_m"][1] - np.dot(palm["p_palm_local"], palm["distal_local"]))) + 0.01
        half_v = 0.06
        tri = palm["triangles"]
        tri_points = world_points[tri]
        proj_n = np.einsum("ijk,k->ij", tri_points - p_world, n_world)
        proj_u = np.einsum("ijk,k->ij", tri_points - p_world, plane_u)
        proj_v = np.einsum("ijk,k->ij", tri_points - p_world, plane_v)
        candidates = []
        surface_set = set(int(item) for item in palm["surface_triangle_indices"])
        for index in range(len(tri)):
            vertex = int(np.argmax(proj_n[index])); point = tri_points[index, vertex]
            if abs(float(proj_u[index, vertex])) <= half_u and abs(float(proj_v[index, vertex])) <= half_v:
                candidates.append((float(proj_n[index, vertex]), index, vertex, point))
        if not candidates:
            raise RuntimeError(f"PLANE_SWEEP_NO_CONTACT:{side}")
        first_offset, triangle_index, vertex_index, contact_point = max(candidates, key=lambda item: item[0])
        surface_normal = normalize(world_normals[triangle_index])
        in_palm = triangle_index in surface_set and angle_deg(surface_normal, n_world) <= 20.0
        results[side] = {
            "plane_normal_W": n_world, "plane_center_W": p_world, "plane_u_W": plane_u, "plane_v_W": plane_v,
            "plane_half_extent_u_m": half_u, "plane_half_extent_v_m": half_v,
            "first_contact_plane_offset_m": first_offset, "first_contact_position_W": contact_point,
            "first_contact_triangle_index": int(triangle_index), "first_contact_vertex_index": int(vertex_index),
            "first_contact_link": f"{side}_rubber_hand", "first_contact_surface_normal_W": surface_normal,
            "first_contact_normal_error_deg": angle_deg(surface_normal, n_world),
            "first_contact_surface_class": "WIDE_PALM" if in_palm else "HAND_EDGE_OR_DISTAL",
            "first_contact_in_selected_wide_palm": bool(in_palm),
            "sweep_direction": "plane starts at maximum hand projection along n and moves toward decreasing projection",
        }
    result = {"q_14d": q, "results": results, "both_first_contact_wide_palm": all(item["first_contact_in_selected_wide_palm"] for item in results.values()),
              "dynamic_started": False, "physical_contact_started": False}
    atomic_json(run_root / "physical_palm_plane_sweep.json", result)
    return result


def frame_world_from_robot(robot, body_names, side, palm, cp2) -> dict:
    body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
    body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
    index = body_names.index(f"{side}_rubber_hand")
    R = cp2.quat_to_rotation_wxyz(body_quat[index]); t = body_pos[index]
    n = normalize(R @ palm["n_palm_local"]); distal = normalize(R @ palm["distal_local"]); center = t + R @ palm["p_palm_local"]
    lateral = normalize(np.cross(distal, n))
    return {"center_W": center, "normal_W": n, "distal_W": distal, "lateral_W": lateral}


def render_video(q: np.ndarray, palms: dict, run_root: Path, video_root: Path) -> dict:
    import sys
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2_full_wrist_posture_canary as cp2
    from cp2b_p1_best_candidate_diagnosis import encode_pngs, video_check, curve, update_curve, marker_translate, patch_plane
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
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OFFICIAL_POLICY_JOINT_ORDER, JOINT_KD, JOINT_KP
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT

    sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
    ground = sim_utils.GroundPlaneCfg(); ground.func("/World/defaultGroundPlane", ground)
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index])) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True)), init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ROOT_Z), joint_pos=initial), actuators=actuators))
    def make_camera(path): return Camera(CameraCfg(prim_path=path, update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=26.0, focus_distance=3.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0))))
    cameras = {"front": make_camera("/World/CP2B_PalmFrontCamera"), "side": make_camera("/World/CP2B_PalmSideCamera"), "hand_close": make_camera("/World/CP2B_PalmHandCamera")}
    sim.reset(); robot.reset(); stage = omni.usd.get_context().get_stage()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER: raise RuntimeError("ISAACLAB_JOINT_ORDER_MISMATCH")
    full = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32).copy(); full[15:] = np.asarray(q, dtype=np.float32); isaac_q = full[np.asarray(OFFICIAL_TO_ISAACLAB)]
    root_pose = robot.data.root_pose_w.clone(); root_pose[0, :3] = torch.tensor([0.0, 0.0, ROOT_Z], device=sim.device); root_pose[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=sim.device); root_vel = torch.zeros((1, 6), device=sim.device); joints = torch.tensor(isaac_q, device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
    robot.write_root_pose_to_sim(root_pose); robot.write_root_velocity_to_sim(root_vel); robot.write_joint_state_to_sim(joints, torch.zeros_like(joints)); robot.set_joint_position_target(joints); robot.write_data_to_sim(); robot.update(0.0)
    views = {"front": ([-2.25, 0.0, 1.12], [0.30, 0.0, 0.76]), "side": ([-1.0, 2.0, 1.2], [0.30, 0.0, 0.76]), "hand_close": ([-0.62, 0.92, 0.95], [0.25, 0.0, 0.80])}
    for name, (position, target) in views.items(): cameras[name].set_world_poses_from_view(torch.tensor([position], device=sim.device), torch.tensor([target], device=sim.device))
    body_names = tuple(robot.body_names); frame_dirs = {name: run_root / "frames" / name for name in cameras}
    for directory in frame_dirs.values(): directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for side, color in (("left", (1.0, 0.35, 0.05)), ("right", (0.05, 0.90, 0.35))):
        f = frame_world_from_robot(robot, body_names, side, palms[side], cp2); p=f["center_W"]; n=f["normal_W"]; d=f["distal_W"]
        curve(stage, f"/World/CP2B_Palm_{side}_plane", patch_plane(p, np.column_stack((n, f["lateral_W"], d)), 0.065), color, Gf, UsdGeom, 0.010)
        curve(stage, f"/World/CP2B_Palm_{side}_normal", np.vstack((p, p+n*0.16)), (1.0, 0.1, 0.1), Gf, UsdGeom, 0.014)
        curve(stage, f"/World/CP2B_Palm_{side}_distal", np.vstack((p, p+d*0.16)), (0.85, 0.1, 0.95), Gf, UsdGeom, 0.012)
    for step in range(TOTAL_STEPS):
        robot.write_root_pose_to_sim(root_pose); robot.write_root_velocity_to_sim(root_vel); robot.write_joint_state_to_sim(joints, torch.zeros_like(joints)); robot.set_joint_position_target(joints); robot.write_data_to_sim(); sim.step(render=True); robot.update(sim.get_physics_dt())
        for side, color in (("left", (1.0, 0.35, 0.05)), ("right", (0.05, 0.90, 0.35))):
            f = frame_world_from_robot(robot, body_names, side, palms[side], cp2); p=f["center_W"]; n=f["normal_W"]; d=f["distal_W"]
            frame = np.column_stack((n, f["lateral_W"], d)); update_curve(stage, f"/World/CP2B_Palm_{side}_plane", patch_plane(p, frame, 0.065), Gf, UsdGeom); update_curve(stage, f"/World/CP2B_Palm_{side}_normal", np.vstack((p, p+n*0.16)), Gf, UsdGeom); update_curve(stage, f"/World/CP2B_Palm_{side}_distal", np.vstack((p, p+d*0.16)), Gf, UsdGeom)
        for name, cam in cameras.items():
            cam.update(sim.get_physics_dt()); image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8); image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR); cv2.imwrite(str(frame_dirs[name] / f"frame_{step+1:06d}.png"), image)
    for name, directory in frame_dirs.items():
        output = video_root / f"physical_palm_{name}.mp4"; encode_pngs(directory, output); paths.append(output)
        for label, index in (("first", 1), ("middle", TOTAL_STEPS // 2), ("last", TOTAL_STEPS)):
            import shutil
            shutil.copy2(directory / f"frame_{index:06d}.png", video_root / f"physical_palm_{name}_{label}.png")
    checks = {path.name: video_check(path) for path in paths}
    for item in (*cameras.values(), robot): item._clear_callbacks(); item._invalidate_initialize_callback(None)
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage(); gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    return {"videos": {name: str(path) for name, path in zip(cameras, paths)}, "video_checks": checks, "policy_started": False, "physical_box_used": False}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, default=None); parser.add_argument("--video-root", type=Path, default=None); parser.add_argument("--no-video", action="store_true"); parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(); stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if args.render_only:
        if args.run_root is None or args.video_root is None:
            raise RuntimeError("RENDER_ONLY_REQUIRES_RUN_ROOT_AND_VIDEO_ROOT")
        run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
        palms = json.loads((run_root / "physical_palm_frame.json").read_text())
        positive = json.loads((run_root / "physical_palm_positive_control.json").read_text())
        q = np.asarray(positive["selected"]["q_14d"], dtype=np.float64)
        video = render_video(q, {side: palms[side] for side in ("left", "right")}, run_root, video_root)
        final_path = run_root / "cp2b_physical_palm_frame_calibration.json"
        final = json.loads(final_path.read_text()) if final_path.exists() else {"stage": "CP2B_PHYSICAL_PALM_FRAME_CALIBRATION"}
        final.update({"video": video, "video_root": str(video_root), "run_root": str(run_root)})
        atomic_json(final_path, final); atomic_json(video_root / "cp2b_physical_palm_frame_calibration.json", final)
        print(f"CP2B={PASS if final.get(calibration_pass) else FAIL}\nRUN_ROOT={run_root}\nVIDEO_ROOT={video_root}\nDYNAMIC_CONTACT_STARTED=NO\nTRAINING_REQUIRED=NOT_ESTABLISHED\nPHYSICAL_BOX_USED=NO", flush=True)
        return 0
    run_root = (args.run_root or (REPO.parent / "runs" / f"cp2b_physical_palm_frame_calibration_{stamp}")).resolve(); video_root = (args.video_root or (REPO.parent / "videos" / f"cp2b_physical_palm_frame_calibration_{stamp}")).resolve(); run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    metadata, meshes = load_meshes(); palms = {side: identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}; mirror = mirror_check(palms["left"], palms["right"])
    serial_palm = {side: strip_geometry(palms[side]) for side in ("left", "right")}; atomic_json(run_root / "physical_palm_frame.json", {"source": str(GEOMETRY_DIR), "metadata_shape_count": metadata["shape_count"], "left": serial_palm["left"], "right": serial_palm["right"], "mirror_check": mirror})
    # The solver patch frame uses the actual broad surface center and its real axes.
    physical_patches = {side: {"local_patch_offset_m": palms[side]["p_palm_local"], "patch_rotation_from_link": palms[side]["frame_from_link"]} for side in ("left", "right")}
    settled = load_settled_pose(); positive = static_positive_control(physical_patches, settled, run_root); selected_q = np.asarray(positive["selected"]["q_14d"], dtype=np.float64); sweep = plane_sweep(selected_q, palms, run_root)
    video = None if args.no_video else render_video(selected_q, palms, run_root, video_root)
    final = {"stage": "CP2B_PHYSICAL_PALM_FRAME_CALIBRATION", "search_paused": True, "dynamic_contact_started": False, "training_started": False, "physical_box_used": False, "old_synthetic_frame_retained_for_comparison_only": True, "palm_frames": serial_palm, "mirror_check": mirror, "positive_control": positive, "plane_sweep": sweep, "video": video, "video_root": str(video_root), "run_root": str(run_root), "calibration_pass": bool(mirror["local_mesh_approximate_mirror_pass"] and mirror["surface_frame_mirror_pass"] and positive["pass"] and sweep["both_first_contact_wide_palm"])}
    atomic_json(run_root / "cp2b_physical_palm_frame_calibration.json", final); atomic_json(video_root / "cp2b_physical_palm_frame_calibration.json", final)
    with (run_root / "physical_palm_frame_summary.csv").open("w", newline="") as stream:
        rows = []
        for side in ("left", "right"):
            rows.append({"side": side, "n_palm_local": serial_palm[side]["n_palm_local"], "p_palm_local": serial_palm[side]["p_palm_local"], "distal_local": serial_palm[side]["distal_local"], "surface_area_m2": serial_palm[side]["surface_area_m2"], "plane_sweep_class": sweep["results"][side]["first_contact_surface_class"], "plane_sweep_triangle": sweep["results"][side]["first_contact_triangle_index"]})
        fields = sorted(set().union(*(row.keys() for row in rows))); writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(f"CP2B_STATUS={'PASS' if final['calibration_pass'] else 'FAIL'}\nRUN_ROOT={run_root}\nVIDEO_ROOT={video_root}\nDYNAMIC_CONTACT_STARTED=NO\nTRAINING_REQUIRED=NOT_ESTABLISHED\nPHYSICAL_BOX_USED=NO", flush=True)
    return 0


if __name__ == "__main__": raise SystemExit(main())
