#!/usr/bin/env python3
"""One authorized q0/default-upper no-box rollout for Stage A0 leg clearance.

The legacy q0 telemetry contains root and upper-joint state only, so it cannot
reconstruct true leg collision geometry.  This runner preserves the frozen
FALCON ONNX/ground/PD/mapping contract, records every full-body state, and
uses only a visual-only future box for the requested clearance measurement.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
LEGACY_Q0_CSV = RUNS / "cp2b4_all_physical_palm_dynamic_closure_20260808_155333/dynamic/CP2B4_Q0_REFERENCE/CP2B4_Q0_REFERENCE.csv"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE = 5
STAND_S = 3.0
TRANSITION_S = 2.0
WALK_S = 4.0
FINAL_STAND_S = 2.0
TOTAL_S = STAND_S + TRANSITION_S + WALK_S + FINAL_STAND_S
TOTAL_STEPS = int(round(TOTAL_S / DT))
BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
TARGET_Z = 0.72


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
    if isinstance(value, (bool, str)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def quat_to_rotation_wxyz(quaternion) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1.0e-12)
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rpy_wxyz(quaternion) -> tuple[float, float, float]:
    w, x, y, z = map(float, quaternion)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def add_visual_cube(stage, path, center, size, color, opacity, Gf, UsdGeom):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def clearance_group(link: str) -> str | None:
    name = link.lower()
    if "ankle_roll" in name:
        return "foot"
    if "ankle" in name or "shin" in name:
        return "shin"
    if "knee" in name:
        return "knee"
    if "hip" in name or "thigh" in name:
        return "thigh"
    if "pelvis" in name:
        return "pelvis"
    return None


def update_min(records: dict, group: str, item: dict) -> None:
    if group not in records or float(item["signed_distance_m"]) < float(records[group]["signed_distance_m"]):
        records[group] = item


def overlay(image, phase: str, time_s: float, root: np.ndarray, records: dict, rear_x: float, standoff: float, cv2):
    compact = " ".join(f"{name}={records.get(name, {}).get('signed_distance_m', float('nan')):+.3f}" for name in ("foot", "shin", "knee", "thigh", "pelvis"))
    lines = [
        "q0/default-upper | official frozen FALCON | VISUAL-ONLY FUTURE BOX",
        "NO COLLIDER / NO CONTACT / clearance is exact USD collision-mesh computation",
        f"t={time_s:05.2f}s phase={phase} cmd=(0.30,0,0) root=({root[0]:+.2f},{root[1]:+.2f},{root[2]:.3f})",
        f"box rear x={rear_x:+.3f} z=.72 line | frozen initial foot-box standoff={standoff:.3f}m",
        f"walk min signed m: {compact}",
    ]
    layer = image.copy()
    cv2.rectangle(layer, (5, 5), (635, 11 + 18 * len(lines)), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.60, image, 0.40, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 23 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def run(args: argparse.Namespace) -> dict:
    if sha256(ONNX) != EXPECTED_ONNX_SHA:
        raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
    pre_path = args.stage_a0_run_root / "stage_a0_static_preliminary.json"
    if not pre_path.exists():
        raise RuntimeError(f"STAGE_A0_PRELIMINARY_MISSING:{pre_path}")
    preliminary = json.loads(pre_path.read_text())
    legacy_has_full_lower = False
    if LEGACY_Q0_CSV.exists():
        with LEGACY_Q0_CSV.open(newline="") as stream:
            legacy_fields = set(next(csv.DictReader(stream)).keys())
        legacy_has_full_lower = any(key in legacy_fields for key in ("full_joint_pos_29d", "joint_pos_29d", "body_pos_w"))
    if legacy_has_full_lower:
        raise RuntimeError("LEGACY_Q0_TELEMETRY_UNEXPECTEDLY_SUFFICIENT_DO_NOT_RERUN")
    rear_x = float(preliminary["target"]["rear_plane_x_m"])
    frozen_standoff = float(preliminary["frozen_feet_box_standoff"]["d_foot_box_current_m"])
    run_root, video_root = args.run_root.resolve(), args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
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
        import cp2b_no_box_posture_locomotion_sweep as telemetry
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OBSERVATION_DIMS, OBSERVATION_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, SINGLE_FRAME_DIM, build_frame
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT

        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/defaultGroundPlane", ground)
        stage = omni.usd.get_context().get_stage()
        add_visual_cube(stage, "/World/StageA0Q0VisualBox", (rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0), BOX_DIMS, (0.20, 0.48, 0.90), 0.20, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageA0Q0RearPlane", (rear_x, 0.0, BOX_DIMS[2] / 2.0), (0.008, BOX_DIMS[1], BOX_DIMS[2]), (0.98, 0.61, 0.05), 0.62, Gf, UsdGeom)
        add_visual_cube(stage, "/World/StageA0Q0Z072", (rear_x - 0.015, 0.0, TARGET_Z), (0.035, BOX_DIMS[1], 0.010), (0.96, 0.94, 0.08), 0.90, Gf, UsdGeom)
        visual_paths = ["/World/StageA0Q0VisualBox", "/World/StageA0Q0RearPlane", "/World/StageA0Q0Z072"]
        schema = {path: {"collision_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI)), "rigid_body_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI))} for path in visual_paths}
        if any(item["collision_api"] or item["rigid_body_api"] for item in schema.values()):
            raise RuntimeError(f"VISUAL_ONLY_FUTURE_BOX_SCHEMA_VIOLATION:{schema}")
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]),
                stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]),
            )
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD), activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial), actuators=actuators,
        ))
        side_camera = Camera(CameraCfg(
            prim_path="/World/StageA0Q0SideCamera", update_period=0.0, height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=22.0, focus_distance=5.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)),
        ))
        sim.reset()
        robot.reset()
        side_camera.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
            raise RuntimeError("FROZEN_FALCON_ARTICULATION_CONTRACT_FAILED")
        side_camera.set_world_poses_from_view(torch.tensor([[1.05, 4.1, 1.30]], device=sim.device), torch.tensor([[0.80, 0.0, 0.66]], device=sim.device))
        body_names = tuple(robot.body_names)
        if body_names != tuple(cp2c.ROBOT_CONTACT_BODY_NAMES):
            raise RuntimeError("FROZEN_USD_BODY_ORDER_MISMATCH")
        shapes = [shape for shape in cp2c.load_collision_shapes(body_names) if clearance_group(shape["link_name"]) is not None]
        box_lower = np.asarray([rear_x, -BOX_DIMS[1] / 2.0, 0.0], dtype=np.float64)
        box_upper = box_lower + BOX_DIMS
        policy = OnnxReferencePolicy(ONNX)
        history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        target_official = DEFAULT_JOINT_POS.copy()
        records = {}
        frame_dir = run_root / "frames" / "side"
        frame_dir.mkdir(parents=True, exist_ok=True)
        compact_rows, time_rows, root_rows, root_quat_rows, q_rows, body_pos_rows, body_quat_rows, phase_rows = [], [], [], [], [], [], [], []
        initial_root = initial_yaw = previous_root = previous_yaw = None
        fall, fall_reasons, frames = False, [], 0
        for step in range(TOTAL_STEPS):
            t = step * DT
            if t < STAND_S:
                phase, vx, vy, wz, stand = "DEFAULT_STAND", 0.0, 0.0, 0.0, 0.0
            elif t < STAND_S + TRANSITION_S:
                phase, vx, vy, wz, stand = "Q0_UPPER_TRANSITION", 0.3, 0.0, 0.0, 1.0
            elif t < STAND_S + TRANSITION_S + WALK_S:
                phase, vx, vy, wz, stand = "WALK", 0.3, 0.0, 0.0, 1.0
            else:
                phase, vx, vy, wz, stand = "FINAL_STAND", 0.0, 0.0, 0.0, 0.0
            if step % DECIMATION == 0:
                q_now_official = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                dq_now_official = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.asarray([wz], dtype=np.float32),
                    "command_base_height": np.asarray([0.75], dtype=np.float32),
                    "command_lin_vel": np.asarray([vx, vy], dtype=np.float32),
                    "command_stand": np.asarray([stand], dtype=np.float32),
                    "command_waist_dofs": np.zeros(3, dtype=np.float32),
                    "dof_pos": q_now_official - DEFAULT_JOINT_POS,
                    "dof_vel": dq_now_official,
                    "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": np.zeros(14, dtype=np.float32),
                }
                previous_action = policy(history.push(build_frame(fields)))[0]
                target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                target_official[15:] = np.clip(ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
            robot.set_joint_position_target(torch.tensor(target_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device).unsqueeze(0))
            robot.write_data_to_sim()
            sim.step(render=True)
            sim_dt = sim.get_physics_dt()
            robot.update(sim_dt)
            side_camera.update(sim_dt)
            root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            q_now = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray(ISAACLAB_TO_OFFICIAL)]
            roll, pitch, yaw = rpy_wxyz(root_quat)
            if initial_root is None:
                initial_root, initial_yaw = root.copy(), yaw
            velocity_x = 0.0 if previous_root is None else float((root[0] - previous_root[0]) / DT)
            velocity_y = 0.0 if previous_root is None else float((root[1] - previous_root[1]) / DT)
            yaw_rate = 0.0 if previous_yaw is None else float(wrap(yaw - previous_yaw) / DT)
            previous_root, previous_yaw = root.copy(), yaw
            if root[2] < 0.45 and "ROOT_HEIGHT_BELOW_0P45" not in fall_reasons:
                fall, fall_reasons = True, fall_reasons + ["ROOT_HEIGHT_BELOW_0P45"]
            if max(abs(roll), abs(pitch)) > 1.0 and "ROOT_TILT_OVER_1RAD" not in fall_reasons:
                fall, fall_reasons = True, fall_reasons + ["ROOT_TILT_OVER_1RAD"]
            if phase == "WALK":
                for shape in shapes:
                    rotation = quat_to_rotation_wxyz(body_quat[shape["body_index"]])
                    world = shape["local_points"] @ rotation.T + body_pos[shape["body_index"]]
                    distance, point, box_point = cp2c.signed_vertex_distance(world, box_lower, box_upper)
                    group = clearance_group(shape["link_name"])
                    update_min(records, group, {
                        "signed_distance_m": float(distance), "time_s": float((step + 1) * DT), "link_name": shape["link_name"],
                        "shape_id": shape["shape_id"], "source_prim": shape["source_prim"], "robot_closest_vertex_world_m": point, "box_closest_point_world_m": box_point,
                    })
            time_rows.append((step + 1) * DT)
            phase_rows.append({"DEFAULT_STAND": 0, "Q0_UPPER_TRANSITION": 1, "WALK": 2, "FINAL_STAND": 3}[phase])
            root_rows.append(root)
            root_quat_rows.append(root_quat)
            q_rows.append(q_now)
            body_pos_rows.append(body_pos)
            body_quat_rows.append(body_quat)
            row = {
                "time_s": float((step + 1) * DT), "phase": phase, "root_x_m": float(root[0]), "root_y_m": float(root[1]), "root_z_m": float(root[2]),
                "root_yaw_rad": float(yaw), "root_vx_world_mps": velocity_x, "root_vy_world_mps": velocity_y, "root_yaw_rate_rps": yaw_rate,
                "forward_progress_m": float(root[0] - initial_root[0]), "lateral_drift_m": float(root[1] - initial_root[1]), "yaw_drift_rad": float(wrap(yaw - initial_yaw)),
                "finite": bool(np.isfinite(root).all() and np.isfinite(q_now).all() and np.isfinite(body_pos).all()), "fall": fall,
            }
            compact_rows.append(row)
            if step % VIDEO_STRIDE == 0:
                image = side_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                image = overlay(image, phase, row["time_s"], root, records, rear_x, frozen_standoff, cv2)
                path = frame_dir / f"frame_{frames + 1:06d}.png"
                if not cv2.imwrite(str(path), image):
                    raise RuntimeError(f"Q0_VIDEO_FRAME_WRITE_FAILED:{path}")
                frames += 1
            if step % 200 == 0:
                write_json(run_root / "heartbeat.json", {"time_utc": datetime.now(timezone.utc).isoformat(), "step": step, "total_steps": TOTAL_STEPS, "phase": phase, "frames": frames})
        csv_path = run_root / "q0_full_body_telemetry.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(compact_rows[0]))
            writer.writeheader()
            writer.writerows(compact_rows)
        np.savez_compressed(
            run_root / "q0_full_body_trajectory.npz", time_s=np.asarray(time_rows), phase_code=np.asarray(phase_rows, dtype=np.int8),
            root_pos_w=np.asarray(root_rows), root_quat_wxyz=np.asarray(root_quat_rows), joint_pos_official_29d=np.asarray(q_rows),
            body_pos_w=np.asarray(body_pos_rows), body_quat_wxyz=np.asarray(body_quat_rows),
        )
        video_path = video_root / "q0_dynamic_leg_clearance_side.mp4"
        telemetry.encode_frames(frame_dir, video_path)
        video_check = {"path": str(video_path), "ffprobe": telemetry.ffprobe_check(video_path), "decode": telemetry.decode_check(video_path)}
        minimum = min((value["signed_distance_m"] for value in records.values()), default=float("inf"))
        baseline = {
            "walk_window_s": [STAND_S + TRANSITION_S, STAND_S + TRANSITION_S + WALK_S],
            "exact_collision_mesh_method": "every 5ms WALK physics sample; frozen USD collision vertices transformed by direct Isaac body poses; visual box AABB only",
            "c_leg_q0_m": float(minimum),
            "foot_min": records.get("foot"), "knee_shin_min": min((records[name] for name in ("knee", "shin") if name in records), key=lambda item: item["signed_distance_m"], default=None),
            "thigh_min": records.get("thigh"), "pelvis_min": records.get("pelvis"), "per_group": records,
            "all_required_groups_present": all(name in records for name in ("foot", "shin", "knee", "thigh", "pelvis")),
            "clearance_pass": bool(minimum > 0.0 and all(name in records for name in ("foot", "shin", "knee", "thigh", "pelvis"))),
            "frozen_standoff_m": frozen_standoff,
            "box_transform": {"rear_plane_x_m": rear_x, "dimensions_m": BOX_DIMS},
        }
        result = {
            "stage": "STAGE_A0_DYNAMIC_AWARE_PUSHING_POSTURE_AUDIT",
            "case": "Q0_DEFAULT_UPPER_DYNAMIC_LEG_CLEARANCE_BASELINE",
            "run_root": str(run_root), "video_root": str(video_root),
            "legacy_q0_provenance": {"csv": str(LEGACY_Q0_CSV), "full_lower_or_body_trajectory_available": legacy_has_full_lower, "rerun_reason": "legacy telemetry has no full lower-joint/body trajectory, so true leg collision-mesh FK cannot be reconstructed"},
            "control_contract": {"official_frozen_onnx": str(ONNX), "onnx_sha256": EXPECTED_ONNX_SHA, "root_height_command_m": 0.75, "command": [0.3, 0.0, 0.0], "timeline_s": {"default_stand": STAND_S, "q0_upper_transition": TRANSITION_S, "walk": WALK_S, "final_stand": FINAL_STAND_S}, "upper_target": "q0/default all-zero upper14", "ground": "/World/defaultGroundPlane", "pd_and_mapping": "reused official FALCON Isaac Lab actuator gains and OFFICIAL_TO_ISAACLAB mapping", "physical_box_used": False, "contact_started": False, "training_started": False},
            "future_box_visual_only": {"dimensions_m": BOX_DIMS, "rear_plane_x_m": rear_x, "collision_enabled": False, "rigid_body_enabled": False, "schema_audit": schema},
            "CURRENT_STANDOFF_DYNAMIC_CLEARANCE_BASELINE": baseline,
            "trajectory_npz": str(run_root / "q0_full_body_trajectory.npz"), "telemetry_csv": str(csv_path), "side_video": video_check,
            "fall": fall, "fall_reasons": fall_reasons, "video_frames_written": frames, "expected_video_frames": int(round(TOTAL_S * 40)),
            "training_started": False,
        }
        write_json(run_root / "q0_dynamic_leg_clearance.json", result)
        return result
    except BaseException as exc:
        import traceback
        failure = {"stage": "STAGE_A0_DYNAMIC_AWARE_PUSHING_POSTURE_AUDIT", "case": "Q0_DEFAULT_UPPER_DYNAMIC_LEG_CLEARANCE_BASELINE", "exception_type": type(exc).__name__, "exception": str(exc), "traceback": traceback.format_exc()}
        write_json(args.run_root / "q0_dynamic_leg_clearance_failure.json", failure)
        raise
    finally:
        gc.collect()


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-a0-run-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--video-root", type=Path, default=None)
    args = parser.parse_args()
    args.stage_a0_run_root = args.stage_a0_run_root.resolve()
    args.run_root = (args.run_root or args.stage_a0_run_root / f"q0_dynamic_leg_clearance_{stamp}").resolve()
    args.video_root = (args.video_root or args.run_root / "videos").resolve()
    result = run(args)
    print(f"RUN_ROOT={args.run_root}", flush=True)
    print(f"Q0_DYNAMIC_LEG_CLEARANCE_SIDE_VIDEO={result['side_video']['path']}", flush=True)
    print("PHYSICAL_BOX_USED=NO", flush=True)
    print("TRAINING_STARTED=NO", flush=True)
    # This one-shot process has persisted every artifact.  Avoid the known
    # headless Isaac teardown spin observed in this workspace; process exit
    # releases the simulator resources without running another rollout.
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
