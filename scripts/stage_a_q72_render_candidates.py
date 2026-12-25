#!/usr/bin/env python3
"""Render the three saved q72 reach-distance candidates with the frozen G1 USD.

The future box, z=.72 line, and contact markers are USD visual primitives only:
they intentionally have no RigidBodyAPI or CollisionAPI.  This script is a
static pose renderer, not a physics/contact experiment.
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
DEFAULT_RESULT = RUNS / "stage_a_q72_reach_distance_recovery_20260809_043804/result.json"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
POSE_JSON = RUNS / "cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json"
BOX_DIMS_M = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
TARGET_Z_M = 0.72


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


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rotation_to_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.asarray([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.asarray([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.asarray([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.asarray([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / max(float(np.linalg.norm(q)), 1e-12)


def add_visual_cube(stage, path: str, center: np.ndarray, size: np.ndarray, color, opacity: float, Gf, UsdGeom) -> None:
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def overlay(image: np.ndarray, candidate: dict, view: str, cv2) -> np.ndarray:
    fk = candidate["actual_calibrated_physical_palm_fk"]
    gate = candidate["geometry_gate"]
    diag = candidate["ranking_diagnostics"]
    lines = [
        f"{candidate['candidate_id']}  real frozen G1 USD  {view}",
        "VISUAL-ONLY FUTURE BOX: NO COLLIDER / NO CONTACT",
        f"x_B={candidate['x_B_m']:.2f}  root_cmd=0.75  target palm z=0.720m",
        f"actual z L/R={fk['left']['palm_xyz_W'][2]:.3f}/{fk['right']['palm_xyz_W'][2]:.3f}m",
        f"top clearance L/R={gate['top_clearance_m']['left']:+.3f}/{gate['top_clearance_m']['right']:+.3f}m",
        f"rho L/R={fk['left']['rho_extend']:.4f}/{fk['right']['rho_extend']:.4f}  elbow L/R={fk['left']['elbow_bend_angle_deg']:.1f}/{fk['right']['elbow_bend_angle_deg']:.1f}deg",
        f"geometry pass={int(gate['pass'])}  cond={diag['jacobian_condition_number']:.2f}",
    ]
    layer = image.copy()
    cv2.rectangle(layer, (5, 5), (620, 5 + 18 * len(lines) + 6), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.58, image, 0.42, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 22 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def make_grid(images: dict[str, dict[str, Path]], candidates: list[dict], output: Path, cv2) -> np.ndarray:
    views = ("side", "front", "3d")
    panels = []
    for candidate in candidates:
        row = []
        for view in views:
            image = cv2.imread(str(images[candidate["candidate_id"]][view]))
            if image is None:
                raise RuntimeError(f"RENDER_IMAGE_MISSING:{candidate['candidate_id']}:{view}")
            row.append(image)
        panels.append(row)
    height, width = panels[0][0].shape[:2]
    grid = np.zeros((height * len(panels), width * len(views), 3), dtype=np.uint8)
    for r, row in enumerate(panels):
        for c, image in enumerate(row):
            grid[r * height:(r + 1) * height, c * width:(c + 1) * width] = image
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), grid)
    return grid


def write_grid_video(grid: np.ndarray, output: Path, cv2) -> dict:
    fps, seconds = 30.0, 4.0
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (grid.shape[1], grid.shape[0]))
    if not writer.isOpened():
        raise RuntimeError(f"GRID_VIDEO_WRITER_OPEN_FAILED:{output}")
    for _ in range(int(round(fps * seconds))):
        writer.write(grid)
    writer.release()
    capture = cv2.VideoCapture(str(output))
    result = {
        "path": str(output),
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    capture.release()
    result["decode_pass"] = bool(result["frame_count"] >= 100 and result["fps"] > 0.0 and result["width"] > 0 and result["height"] > 0)
    return result


def run(result_path: Path, run_root: Path) -> dict:
    payload = json.loads(result_path.read_text())
    candidates = payload["per_x_selected_candidates"]
    if len(candidates) != 3:
        raise RuntimeError(f"EXPECTED_THREE_CANDIDATES_GOT:{len(candidates)}")
    if not FROZEN_USD.exists():
        raise RuntimeError(f"FROZEN_G1_USD_MISSING:{FROZEN_USD}")
    T_WB = np.asarray(json.loads(POSE_JSON.read_text())["settled_pelvis_T_WB"], dtype=np.float64)
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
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
        from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, JOINT_KD, JOINT_KP
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT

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
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True,
                    enabled_self_collisions=True,
                    fix_root_link=True,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(T_WB[:3, 3]), joint_pos=initial),
            actuators=actuators,
        ))

        def camera_cfg(path: str):
            return Camera(CameraCfg(
                prim_path=path,
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0,
                    focus_distance=4.0,
                    horizontal_aperture=20.955,
                    clipping_range=(0.1, 20.0),
                ),
            ))

        cameras = {
            "side": camera_cfg("/World/StageAQ72SideCamera"),
            "front": camera_cfg("/World/StageAQ72FrontCamera"),
            "3d": camera_cfg("/World/StageAQ72OverviewCamera"),
        }
        sim.reset()
        robot.reset()
        for camera in cameras.values():
            camera.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("FROZEN_G1_JOINT_MAPPING_MISMATCH")
        stage = omni.usd.get_context().get_stage()
        # Purely visual floor/box/markers: no collision or rigid-body schemas.
        add_visual_cube(stage, "/World/StageAQ72VisualFloor", np.asarray([0.45, 0.0, -0.03]), np.asarray([4.0, 4.0, 0.04]), (0.22, 0.25, 0.30), 1.0, Gf, UsdGeom)
        rear_x = float(np.mean([candidate["target"]["left_target_world"][0] + candidate["target"]["right_target_world"][0] for candidate in candidates]) / 2.0)
        add_visual_cube(stage, "/World/StageAQ72VisualBox", np.asarray([rear_x + BOX_DIMS_M[0] / 2.0, 0.0, BOX_DIMS_M[2] / 2.0]), BOX_DIMS_M, (0.58, 0.32, 0.10), 0.27, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageAQ72RearPlane", np.asarray([rear_x, 0.0, BOX_DIMS_M[2] / 2.0]), np.asarray([0.006, BOX_DIMS_M[1], BOX_DIMS_M[2]]), (0.98, 0.58, 0.04), 0.60, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageAQ72Z072", np.asarray([rear_x - 0.02, 0.0, TARGET_Z_M]), np.asarray([0.03, BOX_DIMS_M[1], 0.010]), (0.97, 0.94, 0.05), 0.90, Gf, UsdGeom)
        marker_paths = []
        for candidate in candidates:
            for side, color in (("left", (0.92, 0.12, 0.12)), ("right", (0.12, 0.92, 0.22))):
                target = candidate["target"][f"{side}_target_world"]
                path = f"/World/StageAQ72Marker_{candidate['candidate_id']}_{side}"
                add_visual_cube(stage, path, np.asarray([rear_x - 0.035, target[1], TARGET_Z_M]), np.asarray([0.018, 0.035, 0.035]), color, 0.85, Gf, UsdGeom)
                marker_paths.append(path)
        visual_prim_paths = ["/World/StageAQ72VisualFloor", "/World/StageAQ72VisualBox", "/World/StageAQ72RearPlane", "/World/StageAQ72Z072", *marker_paths]
        visual_contract = {
            path: {
                "collision_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI)),
                "rigid_body_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI)),
            }
            for path in visual_prim_paths
        }
        if any(value["collision_api"] or value["rigid_body_api"] for value in visual_contract.values()):
            raise RuntimeError(f"VISUAL_ONLY_PRIM_PHYSICS_SCHEMA_PRESENT:{visual_contract}")
        camera_views = {
            "side": ([0.20, 2.80, 1.22], [0.33, 0.0, 0.70]),
            "front": ([2.70, 0.0, 1.18], [0.30, 0.0, 0.70]),
            "3d": ([2.25, 2.35, 1.72], [0.36, 0.0, 0.62]),
        }
        for name, (position, target) in camera_views.items():
            cameras[name].set_world_poses_from_view(torch.tensor([position], device=sim.device), torch.tensor([target], device=sim.device))
        root_pose = robot.data.root_pose_w.clone()
        root_pose[0, :3] = torch.tensor(T_WB[:3, 3], device=sim.device, dtype=root_pose.dtype)
        root_pose[0, 3:7] = torch.tensor(rotation_to_wxyz(T_WB[:3, :3]), device=sim.device, dtype=root_pose.dtype)
        root_vel = torch.zeros((1, 6), device=sim.device, dtype=root_pose.dtype)
        images: dict[str, dict[str, Path]] = {}
        for candidate in candidates:
            full_q = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32).copy()
            full_q[15:] = np.asarray(candidate["q_14d_full_precision"], dtype=np.float32)
            joints = torch.tensor(full_q[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
            for _ in range(4):
                robot.write_root_pose_to_sim(root_pose)
                robot.write_root_velocity_to_sim(root_vel)
                robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
                robot.set_joint_position_target(joints)
                robot.write_data_to_sim()
                sim.step(render=True)
                robot.update(sim.get_physics_dt())
                for camera in cameras.values():
                    camera.update(sim.get_physics_dt())
            candidate_images = {}
            for name, camera in cameras.items():
                image = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                image = overlay(image, candidate, name, cv2)
                path = run_root / "static" / candidate["candidate_id"] / f"robot_{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), image)
                candidate_images[name] = path
            images[candidate["candidate_id"]] = candidate_images
        grid_png = run_root / "q72_candidates_grid.png"
        grid = make_grid(images, candidates, grid_png, cv2)
        grid_mp4 = run_root / "q72_candidates_grid.mp4"
        grid_video = write_grid_video(grid, grid_mp4, cv2)
        result = {
            "stage": "STAGE_A_Q72_REACH_DISTANCE_RECOVERY",
            "source_static_result": str(result_path),
            "frozen_g1_usd": str(FROZEN_USD),
            "root_pose_source": str(POSE_JSON) + "#settled_pelvis_T_WB",
            "root_height_command_m": 0.75,
            "visual_only_future_box": {
                "dimensions_m": BOX_DIMS_M,
                "rear_plane_x_m": rear_x,
                "target_z_m": TARGET_Z_M,
                "collision_enabled": False,
                "rigid_body_enabled": False,
                "visual_prim_schema_audit": visual_contract,
            },
            "candidate_images": images,
            "q72_candidates_grid_png": grid_png,
            "q72_candidates_grid_mp4": grid_video,
            "physics_or_contact_started": False,
        }
        write_json(run_root / "static_render_result.json", result)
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
    parser.add_argument("--static-result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.static_result.resolve(), args.run_root.resolve())
    print(f"RENDER_ROOT={args.run_root.resolve()}")
    print(f"GRID_PNG={result['q72_candidates_grid_png']}")
    print(f"GRID_MP4={result['q72_candidates_grid_mp4']['path']}")
    print("PHYSICS_OR_CONTACT_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
