#!/usr/bin/env python3
"""Render and measure the four fixed Stage A0 torso-lean candidates.

The future box here is a visual-only USD cuboid.  It intentionally has no
RigidBodyAPI or CollisionAPI; exact signed distances are calculated offline
from the frozen USD collision mesh vertices at the rendered robot pose.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
TARGET_Z = 0.72


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.0e-12)


def angle_deg(first, second) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def quat_to_rotation_wxyz(quaternion) -> np.ndarray:
    w, x, y, z = unit(np.asarray(quaternion, dtype=np.float64))
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.asarray([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.asarray([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.asarray([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.asarray([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    return unit(q)


def add_visual_cube(stage, path: str, center, size, color, opacity, Gf, UsdGeom) -> None:
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def static_group(link: str) -> str:
    name = link.lower()
    if "rubber_hand" in name:
        return "physical_hand_full"
    if "shoulder" in name:
        return "upper_arm"
    if "elbow" in name:
        return "elbow"
    if "wrist_yaw" in name:
        return "wrist"
    if "wrist" in name:
        return "forearm"
    if "knee" in name:
        return "knee"
    if "hip" in name or "thigh" in name:
        return "thigh"
    if "ankle_roll" in name or "foot" in name:
        return "foot"
    if "ankle" in name or "shin" in name:
        return "shin"
    if "pelvis" in name:
        return "pelvis"
    if "torso" in name or "waist" in name or "head" in name:
        return "torso"
    return "other_nonpalm"


def update_min(records: dict, group: str, item: dict) -> None:
    if group not in records or float(item["signed_distance_m"]) < float(records[group]["signed_distance_m"]):
        records[group] = item


def support_polygon(points_xy: np.ndarray, com_xy: np.ndarray) -> dict:
    from scipy.spatial import ConvexHull

    points = np.unique(np.round(np.asarray(points_xy, dtype=np.float64), 9), axis=0)
    if len(points) < 3:
        return {"valid": False, "reason": "INSUFFICIENT_FOOT_CONTACT_VERTICES", "vertices_xy_m": points}
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    inside = bool(np.all(hull.equations[:, :2] @ com_xy + hull.equations[:, 2] <= 1.0e-7))
    rear, front = float(vertices[:, 0].min()), float(vertices[:, 0].max())
    return {
        "valid": True,
        "vertices_xy_m": vertices,
        "x_support_rear_m": rear,
        "x_support_front_m": front,
        "x_com_m": float(com_xy[0]),
        "y_com_m": float(com_xy[1]),
        "forward_margin_m": float(front - com_xy[0]),
        "rear_margin_m": float(com_xy[0] - rear),
        "minimum_static_support_margin_m": float(min(front - com_xy[0], com_xy[0] - rear)),
        "com_inside_polygon": inside,
        "method": "convex hull of lowermost frozen-USD ankle_roll collision-mesh vertices projected to ground",
    }


def visual_overlay(image, candidate: dict, measured: dict, view: str, cv2):
    palms = measured["physical_palm"]
    clear = measured["group_min_signed_distance_to_box_m"]
    force = candidate["force_audit"]["per_hand"]
    lines = [
        f"Stage A0 beta={candidate['beta_deg']:.0f} deg | real frozen G1 USD | {view}",
        "VISUAL-ONLY FUTURE BOX: NO COLLIDER / NO CONTACT",
        f"palm z L/R={palms['left']['anchor_xyz_world_m'][2]:.3f}/{palms['right']['anchor_xyz_world_m'][2]:.3f} m; z target=0.720 m",
        f"elbow L/R={candidate['pinocchio_physical_palm_fk']['left']['elbow_geometric_angle_deg']:.1f}/{candidate['pinocchio_physical_palm_fk']['right']['elbow_geometric_angle_deg']:.1f} deg",
        f"rho L/R={candidate['pinocchio_physical_palm_fk']['left']['rho_extend']:.4f}/{candidate['pinocchio_physical_palm_fk']['right']['rho_extend']:.4f}",
        f"torso-box min={clear.get('torso', {}).get('signed_distance_m', float('nan')):+.3f} m; Fback L/R={force['left']['F_back_reaction_capacity_N']:.1f}/{force['right']['F_back_reaction_capacity_N']:.1f} N",
        f"frozen feet-box standoff={measured['d_foot_box_candidate_m']:.3f} m; z=.72 contact markers + rear plane shown",
    ]
    layer = image.copy()
    cv2.rectangle(layer, (5, 5), (635, 8 + 18 * len(lines)), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.60, image, 0.40, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 22 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def render_and_measure(preliminary: dict, run_root: Path, measure_only: bool = False) -> dict:
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=not measure_only).app
    sim = robot = None
    cameras = {}
    try:
        import cv2
        import omni.usd
        import torch
        from pxr import Gf, UsdGeom, UsdPhysics
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        import cp2b_physical_palm_frame_calibration as calibration
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, JOINT_KD, JOINT_KP
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT

        if not FROZEN_USD.exists():
            raise RuntimeError(f"FROZEN_G1_USD_MISSING:{FROZEN_USD}")
        sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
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
                activate_contact_sensors=False,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.75), joint_pos=initial),
            actuators=actuators,
        ))

        def make_camera(path: str):
            return Camera(CameraCfg(
                prim_path=path,
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)),
            ))

        cameras = {} if measure_only else {
            "side": make_camera("/World/StageA0SideCamera"),
            "front": make_camera("/World/StageA0FrontCamera"),
            "3d": make_camera("/World/StageA0OverviewCamera"),
        }
        sim.reset()
        robot.reset()
        for camera in cameras.values():
            camera.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("FROZEN_G1_JOINT_MAPPING_MISMATCH")
        stage = omni.usd.get_context().get_stage()
        rear_x = float(preliminary["target"]["rear_plane_x_m"])
        box_center = np.asarray([rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0])
        add_visual_cube(stage, "/World/StageA0VisualFloor", (0.75, 0.0, -0.03), (4.5, 4.5, 0.04), (0.21, 0.25, 0.30), 1.0, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageA0VisualFutureBox", box_center, BOX_DIMS, (0.55, 0.33, 0.11), 0.28, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageA0RearPlane", (rear_x, 0.0, BOX_DIMS[2] / 2.0), (0.008, BOX_DIMS[1], BOX_DIMS[2]), (0.98, 0.60, 0.04), 0.68, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageA0Z072", (rear_x - 0.015, 0.0, TARGET_Z), (0.035, BOX_DIMS[1], 0.010), (0.96, 0.94, 0.08), 0.92, Gf, UsdGeom)
        for side, y, color in (("left", 0.18, (0.92, 0.10, 0.10)), ("right", -0.18, (0.10, 0.90, 0.25))):
            add_visual_cube(stage, f"/World/StageA0ContactMarker_{side}", (rear_x - 0.012, y, TARGET_Z), (0.025, 0.045, 0.045), color, 0.90, Gf, UsdGeom)
        visual_paths = [
            "/World/StageA0VisualFloor", "/World/StageA0VisualFutureBox", "/World/StageA0RearPlane", "/World/StageA0Z072",
            "/World/StageA0ContactMarker_left", "/World/StageA0ContactMarker_right",
        ]
        visual_schema = {path: {"collision_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI)), "rigid_body_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI))} for path in visual_paths}
        if any(item["collision_api"] or item["rigid_body_api"] for item in visual_schema.values()):
            raise RuntimeError(f"VISUAL_ONLY_BOX_SCHEMA_VIOLATION:{visual_schema}")
        views = {
            "side": ([0.55, 3.0, 1.20], [0.47, 0.0, 0.68]),
            "front": ([2.85, 0.0, 1.18], [0.38, 0.0, 0.68]),
            "3d": ([2.30, 2.55, 1.70], [0.42, 0.0, 0.66]),
        }
        for name, (camera_position, camera_target) in views.items():
            if name in cameras:
                cameras[name].set_world_poses_from_view(torch.tensor([camera_position], device=sim.device), torch.tensor([camera_target], device=sim.device))

        body_names = tuple(robot.body_names)
        if body_names != tuple(cp2c.ROBOT_CONTACT_BODY_NAMES):
            raise RuntimeError("FROZEN_USD_BODY_ORDER_MISMATCH")
        shapes = cp2c.load_collision_shapes(body_names)
        _, meshes = calibration.load_meshes()
        palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
        frame_payload = json.loads(FRAME_JSON.read_text())
        physical_frame = {}
        for side in ("left", "right"):
            rotation = np.asarray(frame_payload[side]["frame_from_link"], dtype=np.float64).copy()
            rotation[:, 0] *= -1.0
            rotation[:, 1] *= -1.0
            physical_frame[side] = {"offset": np.asarray(frame_payload[side]["p_palm_local"], dtype=np.float64), "rotation": rotation}
        root_t = np.asarray(preliminary["frozen_feet_box_standoff"]["robot_root_pelvis"]["T_WB"], dtype=np.float64)
        root_pose = robot.data.root_pose_w.clone()
        root_pose[0, :3] = torch.tensor(root_t[:3, 3], device=sim.device, dtype=root_pose.dtype)
        root_pose[0, 3:7] = torch.tensor(rotation_to_wxyz(root_t[:3, :3]), device=sim.device, dtype=root_pose.dtype)
        root_velocity = torch.zeros((1, 6), device=sim.device, dtype=root_pose.dtype)
        box_lower = np.asarray([rear_x, -BOX_DIMS[1] / 2.0, 0.0], dtype=np.float64)
        box_upper = box_lower + BOX_DIMS
        images, measured = {}, {}
        frozen_standoff = float(preliminary["frozen_feet_box_standoff"]["d_foot_box_current_m"])
        for candidate in preliminary["candidates_pre_render"]:
            q_official = np.asarray(candidate["full_q_29d"], dtype=np.float32)
            q_isaac = torch.tensor(q_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
            for _ in range(4):
                robot.write_root_pose_to_sim(root_pose)
                robot.write_root_velocity_to_sim(root_velocity)
                robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac))
                robot.set_joint_position_target(q_isaac)
                robot.write_data_to_sim()
                sim.step(render=True)
                robot.update(sim.get_physics_dt())
                for camera in cameras.values():
                    camera.update(sim.get_physics_dt())
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            group_records, link_records = {}, {}
            foot_points, foot_front = [], []
            nonpalm_record = None
            for shape in shapes:
                rotation = quat_to_rotation_wxyz(body_quat[shape["body_index"]])
                world = shape["local_points"] @ rotation.T + body_pos[shape["body_index"]]
                distance, point, box_point = cp2c.signed_vertex_distance(world, box_lower, box_upper)
                group = static_group(shape["link_name"])
                item = {
                    "signed_distance_m": float(distance),
                    "link_name": shape["link_name"],
                    "group": group,
                    "shape_id": shape["shape_id"],
                    "source_prim": shape["source_prim"],
                    "robot_closest_vertex_world_m": point,
                    "box_closest_point_world_m": box_point,
                }
                update_min(group_records, group, item)
                update_min(link_records, shape["link_name"], item)
                if group == "foot":
                    foot_points.append(world)
                    foot_front.append(float(rear_x - world[:, 0].max()))
                if group != "physical_hand_full" and (nonpalm_record is None or distance < nonpalm_record["signed_distance_m"]):
                    nonpalm_record = item
            palm_metrics = {}
            for side in ("left", "right"):
                hand_index = body_names.index(f"{side}_rubber_hand")
                rotation = quat_to_rotation_wxyz(body_quat[hand_index])
                anchor = body_pos[hand_index] + rotation @ physical_frame[side]["offset"]
                patch_rotation = rotation @ physical_frame[side]["rotation"]
                indices = np.unique(np.asarray(palms[side]["triangles"])[np.asarray(palms[side]["surface_triangle_indices"])].reshape(-1))
                surface = body_pos[hand_index] + np.asarray(palms[side]["points"])[indices] @ rotation.T
                surface_distance, surface_point, box_point = cp2c.signed_vertex_distance(surface, box_lower, box_upper)
                target = np.asarray(preliminary["target"]["physical_palm_anchor_targets_world_m"][side], dtype=np.float64)
                palm_metrics[side] = {
                    "anchor_xyz_world_m": anchor,
                    "target_xyz_world_m": target,
                    "position_residual_vector_m": anchor - target,
                    "position_residual_m": float(np.linalg.norm(anchor - target)),
                    "normal_world": patch_rotation[:, 0],
                    "distal_world": patch_rotation[:, 2],
                    "normal_error_deg": angle_deg(patch_rotation[:, 0], [1.0, 0.0, 0.0]),
                    "distal_error_deg": angle_deg(patch_rotation[:, 2], [0.0, 0.0, -1.0]),
                    "palm_patch_bottom_z_m": float(surface[:, 2].min()),
                    "palm_patch_top_z_m": float(surface[:, 2].max()),
                    "physical_selected_surface_signed_distance_to_box_m": float(surface_distance),
                    "physical_selected_surface_closest_vertex_world_m": surface_point,
                    "box_closest_point_world_m": box_point,
                    "hands_in_front_of_pelvis": bool(anchor[0] > body_pos[body_names.index("pelvis")][0]),
                }
            all_foot = np.vstack(foot_points) if foot_points else np.empty((0, 3), dtype=np.float64)
            low = all_foot[:, 2].min() if len(all_foot) else np.nan
            support_points = all_foot[all_foot[:, 2] <= low + 0.008, :2] if len(all_foot) else np.empty((0, 2), dtype=np.float64)
            com = np.asarray(candidate["com_world_m"], dtype=np.float64)
            support = support_polygon(support_points, com[:2])
            measured_item = {
                "root_pose_world": {"position_m": root_t[:3, 3], "rotation_wxyz": rotation_to_wxyz(root_t[:3, :3])},
                "physical_palm": palm_metrics,
                "group_min_signed_distance_to_box_m": group_records,
                "link_min_signed_distance_to_box_m": link_records,
                "nonphysical_palm_body_min_signed_distance": nonpalm_record,
                "d_foot_box_candidate_m": float(min(foot_front)) if foot_front else None,
                "frozen_standoff_delta_m": float(min(foot_front) - frozen_standoff) if foot_front else None,
                "support_polygon": support,
                "actual_full_q_29d": robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray([ISAACLAB_JOINT_ORDER.index(name) for name in OFFICIAL_POLICY_JOINT_ORDER])],
            }
            candidate_id = f"BETA{int(round(candidate['beta_deg'])):02d}"
            candidate_images = {view: run_root / "static" / candidate_id / f"robot_{view}.png" for view in ("side", "front", "3d")}
            if not measure_only:
                for view, camera in cameras.items():
                    image = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    image = visual_overlay(image, candidate, measured_item, view, cv2)
                    path = candidate_images[view]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(path), image):
                        raise RuntimeError(f"STATIC_IMAGE_WRITE_FAILED:{path}")
            images[candidate_id] = candidate_images
            measured[candidate_id] = measured_item
        grid_png = run_root / "torso_lean_candidates_grid.png"
        grid_mp4 = run_root / "torso_lean_candidates_grid.mp4"
        if not measure_only:
            side_panels = [cv2.imread(str(images[f"BETA{int(round(item['beta_deg'])):02d}"]["side"])) for item in preliminary["candidates_pre_render"]]
            if any(image is None for image in side_panels):
                raise RuntimeError("STATIC_GRID_SIDE_IMAGE_MISSING")
            height, width = side_panels[0].shape[:2]
            grid = np.zeros((height, width * len(side_panels), 3), dtype=np.uint8)
            for index, image in enumerate(side_panels):
                grid[:, index * width:(index + 1) * width] = image
            cv2.imwrite(str(grid_png), grid)
            writer = cv2.VideoWriter(str(grid_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (grid.shape[1], grid.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f"GRID_VIDEO_WRITER_OPEN_FAILED:{grid_mp4}")
            for _ in range(150):
                writer.write(grid)
            writer.release()
        if not grid_mp4.exists():
            raise RuntimeError(f"STATIC_GRID_VIDEO_MISSING:{grid_mp4}")
        capture = cv2.VideoCapture(str(grid_mp4))
        grid_video = {"path": str(grid_mp4), "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": float(capture.get(cv2.CAP_PROP_FPS)), "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
        capture.release()
        grid_video["decode_pass"] = bool(grid_video["frame_count"] >= 150 and grid_video["fps"] > 0)
        result = {
            "stage": "STAGE_A0_DYNAMIC_AWARE_PUSHING_POSTURE_AUDIT",
            "source_preliminary": str(run_root / "stage_a0_static_preliminary.json"),
            "frozen_g1_usd": str(FROZEN_USD),
            "future_box_visual_only": {"dimensions_m": BOX_DIMS, "rear_plane_x_m": rear_x, "collision_enabled": False, "rigid_body_enabled": False, "schema_audit": visual_schema},
            "candidate_images": images,
            "candidate_usd_static_measurements": measured,
            "torso_lean_candidates_grid_png": grid_png,
            "torso_lean_candidates_grid_mp4": grid_video,
            "physics_contact_or_training_started": False,
            "measure_only_recovery": bool(measure_only),
        }
        write_json(run_root / "stage_a0_static_render.json", result)
        return result
    finally:
        try:
            for camera in cameras.values():
                camera._clear_callbacks()
                camera._invalidate_initialize_callback(None)
            if robot is not None:
                robot._clear_callbacks()
                robot._invalidate_initialize_callback(None)
            if sim is not None:
                sim.stop()
                sim.clear_all_callbacks()
                sim.clear_instance()
        except Exception:
            pass
        gc.collect()
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
        app.close(wait_for_replicator=False, skip_cleanup=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    preliminary_path = run_root / "stage_a0_static_preliminary.json"
    if not preliminary_path.exists():
        raise RuntimeError(f"STAGE_A0_PRELIMINARY_MISSING:{preliminary_path}")
    result = render_and_measure(json.loads(preliminary_path.read_text()), run_root, measure_only=args.measure_only)
    write_json(run_root / "stage_a0_static_render.json", result)
    print(f"RUN_ROOT={run_root}")
    print(f"GRID_MP4={result['torso_lean_candidates_grid_mp4']['path']}")
    print("PHYSICS_OR_CONTACT_STARTED=NO")
    print("TRAINING_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
