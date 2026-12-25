#!/usr/bin/env python3
"""Root-0.70 physical-palm height and clearance sweep; no box/contact/training."""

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
OFFICIAL_COMMIT = "a9676d8494f57777cf8d266a644ac8e45833301"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
GROUND_PRIM_PATH = "/World/defaultGroundPlane"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE = 5
VIDEO_FPS = 40
SETTLE_S = 3.0
WALK_S = 6.0
FINAL_STAND_S = 2.0
TOTAL_S = SETTLE_S + WALK_S + FINAL_STAND_S
TOTAL_STEPS = int(round(TOTAL_S / DT))
PALM_HEIGHT_W = 0.65
HALF_SEPARATION = 0.14
FORWARD_GRID = (0.26, 0.30, 0.34, 0.38)
ROOT_HEIGHTS = (0.70,)
PALM_HEIGHTS = (0.65, 0.68)
HAND_THIGH_GATE_M = 0.02
PALM_GATE_DEG = 3.0
DISTAL_GATE_DEG = 5.0
POSITION_GATE_M = 0.03
FOOT_FORCE_THRESHOLD_N = 5.0
Q_TRANSITION_S = 1.0
RECOVERY_PALM_GATE_DEG = 7.0
RECOVERY_DISTAL_GATE_DEG = 7.0
RECOVERY_PALM_Z_TOL_M = 0.02
RECOVERY_LATERAL_TOL_M = 0.02
STATIC_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_sim2sim/bin/python")
STATIC_SOLVER_SCRIPT = REPO / "scripts/cp2b_root070_palm_height_static_solver.py"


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


def values(value) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 3.0 * x * x - 2.0 * x * x * x


def remove_visuals(stage):
    for side in ("left", "right"):
        for item in ("target", "actual"):
            stage.RemovePrim(f"/World/CP2B_FixedHeight_{side}_{item}")
        for item in ("target_normal", "target_distal", "actual_normal", "actual_distal"):
            stage.RemovePrim(f"/World/CP2B_FixedHeight_{side}_{item}")


def curve(stage, path, points, color, Gf, UsdGeom, width=0.009):
    item = UsdGeom.BasisCurves.Define(stage, path)
    item.CreateTypeAttr("linear")
    item.CreateCurveVertexCountsAttr([len(points)])
    item.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in points])
    item.CreateWidthsAttr([width])
    item.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def update_curve(stage, path, points, Gf, UsdGeom):
    prim = stage.GetPrimAtPath(path)
    if prim:
        UsdGeom.BasisCurves(prim).GetPointsAttr().Set([Gf.Vec3f(*map(float, point)) for point in points])


def set_marker(stage, path, point, Gf, UsdGeom):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return
    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    if ops:
        ops[0].Set(Gf.Vec3f(*map(float, point)))


def create_visuals(stage, sim_utils, Gf, UsdGeom, target):
    remove_visuals(stage)
    desired_rotation = np.column_stack((np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 1.0, 0.0]), np.asarray([0.0, 0.0, -1.0])))
    for side, color in (("left", (0.95, 0.25, 0.10)), ("right", (0.10, 0.90, 0.25))):
        point = np.asarray(target[f"{side}_target_world"], dtype=np.float64)
        target_cfg = sim_utils.SphereCfg(radius=0.022, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        target_cfg.func(f"/World/CP2B_FixedHeight_{side}_target", target_cfg, translation=tuple(point))
        actual_cfg = sim_utils.SphereCfg(radius=0.016, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.90, 0.05)))
        actual_cfg.func(f"/World/CP2B_FixedHeight_{side}_actual", actual_cfg, translation=tuple(point))
        curve(stage, f"/World/CP2B_FixedHeight_{side}_target_normal", np.vstack((point, point + desired_rotation[:, 0] * 0.14)), (1.0, 0.55, 0.05), Gf, UsdGeom)
        curve(stage, f"/World/CP2B_FixedHeight_{side}_target_distal", np.vstack((point, point + desired_rotation[:, 2] * 0.14)), (0.95, 0.15, 0.85), Gf, UsdGeom)
        curve(stage, f"/World/CP2B_FixedHeight_{side}_actual_normal", np.vstack((point, point)), (0.05, 0.95, 0.95), Gf, UsdGeom, 0.007)
        curve(stage, f"/World/CP2B_FixedHeight_{side}_actual_distal", np.vstack((point, point)), (0.10, 0.45, 1.0), Gf, UsdGeom, 0.007)


def update_visuals(stage, side, point, rotation, Gf, UsdGeom):
    set_marker(stage, f"/World/CP2B_FixedHeight_{side}_actual", point, Gf, UsdGeom)
    update_curve(stage, f"/World/CP2B_FixedHeight_{side}_actual_normal", np.vstack((point, point + rotation[:, 0] * 0.14)), Gf, UsdGeom)
    update_curve(stage, f"/World/CP2B_FixedHeight_{side}_actual_distal", np.vstack((point, point + rotation[:, 2] * 0.14)), Gf, UsdGeom)


def report_num(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def select_recovery_candidate(static_result: dict) -> tuple[list[dict], dict | None]:
    """Apply only the relaxed no-box posture gate to existing FK-verified rows."""
    pelvis_x = float(np.asarray(static_result["settled_pelvis_T_WB"], dtype=np.float64)[0, 3])
    passing = []
    for row in static_result["all_rows"]:
        if not row.get("finite", False) or not row.get("solver", {}).get("success", False):
            continue
        if not row.get("joint_limits_pass", False) or row.get("self_collision", True):
            continue
        if not all(row[side].get("pelvis_front_pass", False) for side in ("left", "right")):
            continue
        left = row["left"]; right = row["right"]
        positions = [np.asarray(left["actual_patch_position_W"], dtype=np.float64), np.asarray(right["actual_patch_position_W"], dtype=np.float64)]
        targets = [np.asarray(left["target_patch_position_W"], dtype=np.float64), np.asarray(right["target_patch_position_W"], dtype=np.float64)]
        max_z_error = max(abs(float(point[2] - PALM_HEIGHT_W)) for point in positions)
        max_lateral_error = max(abs(float(point[1] - target[1])) for point, target in zip(positions, targets))
        max_palm = max(float(left["palm_normal_error_deg"]), float(right["palm_normal_error_deg"]))
        max_distal = max(float(left["distal_direction_error_deg"]), float(right["distal_direction_error_deg"]))
        actual_x = float(np.mean([point[0] for point in positions]))
        row["recovery_metrics"] = {"actual_palm_xyz_W": positions, "actual_palm_x_relative_pelvis_m": actual_x - pelvis_x, "max_z_error_m": max_z_error, "max_lateral_error_m": max_lateral_error, "max_palm_normal_error_deg": max_palm, "max_distal_error_deg": max_distal}
        if max_z_error > RECOVERY_PALM_Z_TOL_M or max_lateral_error > RECOVERY_LATERAL_TOL_M or max_palm > RECOVERY_PALM_GATE_DEG or max_distal > RECOVERY_DISTAL_GATE_DEG:
            continue
        passing.append(row)
    passing.sort(key=lambda row: (-row["recovery_metrics"]["actual_palm_x_relative_pelvis_m"], row["recovery_metrics"]["max_palm_normal_error_deg"], row["recovery_metrics"]["max_distal_error_deg"], row["recovery_metrics"]["max_z_error_m"]))
    return passing, passing[0] if passing else None


def load_static_components():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2b_front_reach_flipped_palm_search as search
    import cp2b_physical_palm_frame_calibration as calibration
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    metadata, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    patches = search.make_patches(palms)
    solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config={"ASSET_FILE": str(FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"), "ASSET_ROOT": str(FALCON / "humanoidverse/data/robots/g1")})
    solver_indices = cp3.model_joint_indices(solver.reduced_robot.model, tuple(search.UPPER_DOF_ORDER))
    rank1_solver_q = np.asarray(json.loads(RANK1_Q.read_text())["q_14d"], dtype=np.float64)
    bent_solver_q = cp3.build_bent_seed(solver.reduced_robot.model)
    return cp3, search, patches, solver, solver_indices, rank1_solver_q, bent_solver_q


def solve_height(height, settle_root, settle_quat, patches, solver, solver_indices, rank1_solver_q, bent_solver_q, cp3, search, stable_official):
    pose = {"position_W": np.asarray(settle_root, dtype=np.float64), "rotation_W": quat_to_rotation_wxyz(settle_quat), "T_WB": np.eye(4)}
    pose["T_WB"][:3, :3] = pose["rotation_W"]; pose["T_WB"][:3, 3] = pose["position_W"]
    stable_solver_q = np.zeros(14, dtype=np.float64)
    for name, index in solver_indices.items():
        stable_solver_q[index] = float(stable_official[list(search.UPPER_DOF_ORDER).index(name)])
    seeds = [("settled_stand_actual_14d", stable_solver_q), ("prior_rank1_physical_palm_q", rank1_solver_q), ("symmetric_bent_elbow_14d", bent_solver_q)]
    all_rows = []
    for x_b in FORWARD_GRID:
        target = search.make_target(x_b, HALF_SEPARATION, PALM_HEIGHT_W, pose, patches)
        candidate_id = f"height{height:.2f}_xB{x_b:.2f}_s0p14_z0p65"
        for seed_name, seed in seeds:
            q, solver_meta = cp3.raw_solve(solver, target["left_target_T_B"], target["right_target_T_B"], seed)
            row = search.evaluate(solver, q, target, patches, pose, solver_meta, seed_name, seed_name)
            row.update({"height_command_m": height, "candidate_id": candidate_id, "x_B_m": x_b,
                        "target": target, "solver_q_14d": q,
                        "upper_q_14d": [float(q[solver_indices[name]]) for name in search.UPPER_DOF_ORDER] if np.asarray(q).shape == (14,) else None})
            max_pos = max(float(row[side]["position_error_m"]) for side in ("left", "right")) if row.get("finite") else float("inf")
            max_normal = max(float(row[side]["palm_normal_error_deg"]) for side in ("left", "right")) if row.get("finite") else float("inf")
            max_distal = max(float(row[side]["distal_direction_error_deg"]) for side in ("left", "right")) if row.get("finite") else float("inf")
            reasons = list(row.get("hard_gate_reasons", []))
            if max_pos > POSITION_GATE_M: reasons.append("POSITION_RESIDUAL")
            if max_normal > PALM_GATE_DEG: reasons.append("PALM_NORMAL_RESIDUAL")
            if max_distal > DISTAL_GATE_DEG: reasons.append("DISTAL_RESIDUAL")
            row["max_position_error_m"] = max_pos; row["max_palm_normal_error_deg"] = max_normal; row["max_distal_error_deg"] = max_distal
            row["hard_gate_reasons"] = sorted(set(reasons)); row["static_hard_gate_pass"] = not row["hard_gate_reasons"]
            all_rows.append(row)
    passing = [row for row in all_rows if row["static_hard_gate_pass"]]
    passing.sort(key=lambda row: (-row["x_B_m"], row["max_position_error_m"], row["max_palm_normal_error_deg"], row["max_distal_error_deg"], -float(row.get("joint_limit_margin_min_rad", -np.inf))))
    selected = passing[0] if passing else None
    return {"height_command_m": height, "settled_pelvis_T_WB": pose["T_WB"], "target_world_z_m": PALM_HEIGHT_W,
            "half_separation_m": HALF_SEPARATION, "forward_grid_m": FORWARD_GRID, "candidate_count": len(all_rows),
            "static_pass_count": len(passing), "selected": selected, "all_rows": all_rows,
            "hard_gates": {"position_m": POSITION_GATE_M, "palm_normal_deg": PALM_GATE_DEG, "distal_deg": DISTAL_GATE_DEG,
                           "joint_limits": True, "self_collision": True}}


def run(args: argparse.Namespace) -> dict:
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    if sha256(ONNX) != EXPECTED_ONNX_SHA: raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")
    if not RANK1_Q.exists() or not FRAME_JSON.exists(): raise RuntimeError("FROZEN_PHYSICAL_FRAME_ARTIFACT_MISSING")
    frozen_frame = json.loads(FRAME_JSON.read_text())
    physical_frame = {}
    for side in ("left", "right"):
        frame = np.asarray(frozen_frame[side]["frame_from_link"], dtype=np.float64).copy(); frame[:, 0] *= -1.0; frame[:, 1] *= -1.0
        physical_frame[side] = {"rotation": frame, "offset": np.asarray(frozen_frame[side]["p_palm_local"], dtype=np.float64)}
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True).app
    import cv2
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, HISTORY_LENGTH, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OBSERVATION_DIMS, OBSERVATION_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, SINGLE_FRAME_DIM, build_frame
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
    import cp2b_no_box_posture_locomotion_sweep as telemetry
    stage_name = "CP2B_ROOT070_PALM_HEIGHT_CLEARANCE_SWEEP"
    state = {"STATUS": "RUNNING", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX", "TRAINING_STARTED": "NO", "PHYSICAL_BOX_USED": "NO", "CONTACT_STARTED": "NO", "CP2B_STARTED": "NO", "LEAN": "UNSUPPORTED", "CURRENT_STAGE": "PER_HEIGHT_SETTLE_AND_RECOVERY_POSTURE_GATE" if args.reuse_static_root else "PER_HEIGHT_SETTLE_AND_STATIC_FULL_WRIST_IK", "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root)}
    atomic_json(run_root / "status.json", state)
    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func(GROUND_PRIM_PATH, ground_cfg)
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index])) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)), init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial), actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link")); right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link")); all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
    camera = Camera(CameraCfg(prim_path="/World/CP2B_FixedHeight_SideCamera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base: raise RuntimeError("PROVEN_ARTICULATION_CONTRACT_FAILED")
    camera.set_world_poses_from_view(torch.tensor([[0.45, 2.8, 1.15]], device=sim.device), torch.tensor([[0.30, 0.0, 0.75]], device=sim.device))
    stage = omni.usd.get_context().get_stage(); body_names = tuple(robot.body_names); colliders = telemetry.enumerate_colliders(stage, UsdPhysics, PhysxSchema); collision_shapes = telemetry.load_usd_collision_shapes(body_names)
    atomic_json(run_root / "runtime_usd_collider_manifest.json", {"runtime_hierarchy_count": len(colliders), "usd_shape_count": len(collision_shapes), "usd_shape_source": str(telemetry.USD_COLLISION_JSON), "measurement": "frozen USD collider local AABB corners transformed by runtime articulation body pose", "colliders": colliders})
    hand_indices = {side: body_names.index(f"{side}_rubber_hand") for side in ("left", "right")}; pelvis_index = body_names.index("pelvis"); torso_index = body_names.index("torso_link")
    foot_indices = {side: body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")}; effort_isaac = JOINT_EFFORT_LIMIT[np.asarray(ISAACLAB_TO_OFFICIAL)]
    obs_slices = {}; cursor = 0
    for name in OBSERVATION_ORDER: obs_slices[name] = (cursor, cursor + OBSERVATION_DIMS[name]); cursor += OBSERVATION_DIMS[name]
    if cursor != SINGLE_FRAME_DIM or SINGLE_FRAME_DIM * HISTORY_LENGTH != 575: raise RuntimeError("OFFICIAL_OBSERVATION_CONTRACT_FAILED")
    last_frame = (HISTORY_LENGTH - 1) * SINGLE_FRAME_DIM; policy = OnnxReferencePolicy(ONNX)
    summaries = []; height_static = {}
    for height, palm_height in ((height, palm) for height in ROOT_HEIGHTS for palm in PALM_HEIGHTS):
        PALM_HEIGHT_W = palm_height
        case = f"ROOT_{height:.2f}_PALM_{palm_height:.2f}".replace(".", "p"); frame_dir = run_root / "frames" / case; frame_dir.mkdir(parents=True, exist_ok=True)
        sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
        history = ObservationHistory.zeros(); previous_action = np.zeros(29, dtype=np.float32); target_official = DEFAULT_JOINT_POS.copy(); rows = []; torque_windows = {"startup_stand": [], "walking": [], "final_stand": []}; q_selected_official = None; selected_target = None; static_result = None; fall_reason = None; previous_z = None; previous_x = None; previous_y = None; previous_yaw = None; start_root_y = None; start_yaw = None
        for step in range(TOTAL_STEPS):
            t = step * DT
            if step == int(round(SETTLE_S / DT)):
                settle_root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64); settle_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
                stable_full_official = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                stable_official = stable_full_official[15:]
                if args.reuse_static_root:
                    raise RuntimeError("ROOT070_REUSE_STATIC_FORBIDDEN")
                    static_path = args.reuse_static_root / f"{case}_static_ik.json"
                    if not static_path.exists():
                        raise RuntimeError(f"MISSING_REUSED_STATIC_RESULT:{static_path}")
                    static_result = json.loads(static_path.read_text())
                    recovery_passing, selected_target = select_recovery_candidate(static_result)
                    static_result["recovery_gate"] = {"palm_normal_deg": RECOVERY_PALM_GATE_DEG, "distal_deg": RECOVERY_DISTAL_GATE_DEG, "palm_z_tolerance_m": RECOVERY_PALM_Z_TOL_M, "lateral_tolerance_m": RECOVERY_LATERAL_TOL_M, "old_static_3deg_gate_used": False}
                    static_result["original_static_pass_count"] = static_result["static_pass_count"]; static_result["recovery_pass_count"] = len(recovery_passing); static_result["recovery_passing"] = recovery_passing; static_result["recovery_selected"] = selected_target
                    static_result["static_pass_count"] = len(recovery_passing); static_result["selected"] = selected_target
                    atomic_json(run_root / f"{case}_recovery_static_ik.json", static_result); height_static[case] = static_result
                else:
                    request_path = run_root / f"{case}_static_request.json"; static_path = run_root / f"{case}_static_ik.json"
                    atomic_json(request_path, {"height": height, "settle_root": settle_root, "settle_quat": settle_quat, "stable_official": stable_official, "stable_full_official": stable_full_official, "palm_height": palm_height, "forward_grid": FORWARD_GRID})
                    static_process = subprocess.run([str(STATIC_PYTHON), str(STATIC_SOLVER_SCRIPT), "--request", str(request_path), "--output", str(static_path), "--palm-height", str(palm_height), "--forward-grid", ",".join(str(x) for x in FORWARD_GRID)], capture_output=True, text=True)
                    if static_process.returncode != 0:
                        raise RuntimeError(f"STATIC_IK_SUBPROCESS_FAILED:{static_process.stderr[-4000:]}")
                    static_result = json.loads(static_path.read_text()); height_static[case] = static_result
                    selected_target = static_result["selected"]
                if selected_target is not None: q_selected_official = np.asarray(selected_target["upper_q_14d"], dtype=np.float32)
                if selected_target is None: break
                create_visuals(stage, sim_utils, Gf, UsdGeom, selected_target["target"])
            if step < int(round(SETTLE_S / DT)):
                phase, vx, stand, q_ref = "STARTUP_STAND", 0.0, 0.0, DEFAULT_JOINT_POS[15:].copy()
            elif t < SETTLE_S + Q_TRANSITION_S:
                phase, vx, stand = "WALK_Q_TRANSITION", 0.3, 1.0; q_ref = (1.0 - smoothstep((t - SETTLE_S) / Q_TRANSITION_S)) * DEFAULT_JOINT_POS[15:] + smoothstep((t - SETTLE_S) / Q_TRANSITION_S) * q_selected_official
            elif t < SETTLE_S + WALK_S:
                phase, vx, stand, q_ref = "WALK", 0.3, 1.0, q_selected_official.copy()
            else:
                phase, vx, stand, q_ref = "FINAL_STAND", 0.0, 0.0, q_selected_official.copy()
            if step % DECIMATION == 0:
                q_now_official = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]; dq_now = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                fields = {"actions": previous_action, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32), "command_ang_vel": np.zeros(1, np.float32), "command_base_height": np.asarray([height], np.float32), "command_lin_vel": np.asarray([vx, 0.0], np.float32), "command_stand": np.asarray([stand], np.float32), "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_now_official - DEFAULT_JOINT_POS, "dof_vel": dq_now, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32), "ref_upper_dof_pos": q_ref.copy()}
                obs = history.push(build_frame(fields)); previous_action = policy(obs)[0]; target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER); target_official[15:] = np.clip(q_ref + ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
            robot.set_joint_position_target(torch.tensor(target_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt); camera.update(dt)
            root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64); root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64); roll, pitch, yaw = rpy_wxyz(root_quat); body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64); body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64); torso_pitch = rpy_wxyz(body_quat[torso_index])[1]; q_now = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray(ISAACLAB_TO_OFFICIAL)]; torque = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64); torque_ratio = np.abs(torque) / np.maximum(effort_isaac, 1e-9); torque_windows["startup_stand" if phase == "STARTUP_STAND" else "walking" if phase in ("WALK_Q_TRANSITION", "WALK") else "final_stand"].append(float(np.max(torque_ratio)))
            lf = float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()); rf = float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()); forces = all_contacts.data.net_forces_w[0].detach().cpu().numpy().astype(np.float64); nonfoot_entries = [(name, float(np.linalg.norm(forces[index]))) for index, name in enumerate(all_contacts.body_names) if name not in ("left_ankle_roll_link", "right_ankle_roll_link") and float(np.linalg.norm(forces[index])) > 15.0]; nonfoot_force = max((force for _, force in nonfoot_entries), default=0.0); torque_joint_index = int(np.argmax(torque_ratio)); torque_joint_name = ISAACLAB_JOINT_ORDER[torque_joint_index]; contact_pairs = [{"robot_link": name, "other": "defaultGroundPlane_or_self_contact_unfiltered", "force_N": force} for name, force in nonfoot_entries]
            patches_now = {}
            for side in ("left", "right"):
                index = hand_indices[side]; R = quat_to_rotation_wxyz(body_quat[index]); point = body_pos[index] + R @ physical_frame[side]["offset"]; patches_now[side] = {"position": point, "rotation": R @ physical_frame[side]["rotation"]}
                update_visuals(stage, side, point, patches_now[side]["rotation"], Gf, UsdGeom)
            palm_plane_x = min(float(patches_now["left"]["position"][0]), float(patches_now["right"]["position"][0])); group_max = {name: -np.inf for name in ("knee", "shin", "thigh", "pelvis_torso", "other_nonhand")}; group_link = {name: None for name in group_max}
            bounds = telemetry.collider_bounds(collision_shapes, body_names, body_pos, body_quat)
            hand_bounds = []; thigh_bounds = []
            for collider, lower, upper in bounds:
                source = collider.get("source_prim", "").lower()
                if "rubber_hand" in source: hand_bounds.append((collider, lower, upper))
                if collider["class"] == "thigh": thigh_bounds.append((collider, lower, upper))
                group = collider["class"]
                if group == "hand_excluded": continue
                if float(upper[0]) > group_max[group]: group_max[group] = float(upper[0]); group_link[group] = collider.get("source_prim")
            def aabb_distance(a_lower, a_upper, b_lower, b_upper):
                gap = np.maximum(np.maximum(a_lower - b_upper, b_lower - a_upper), 0.0)
                return float(np.linalg.norm(gap))
            hand_thigh_candidates = [(aabb_distance(hl, hu, tl, tu), h.get("source_prim"), t.get("source_prim")) for h, hl, hu in hand_bounds for t, tl, tu in thigh_bounds]
            hand_thigh_distance, hand_thigh_hand, hand_thigh_thigh = min(hand_thigh_candidates, key=lambda item: item[0]) if hand_thigh_candidates else (None, None, None)
            clearance = {name: None if not np.isfinite(value) else palm_plane_x - value for name, value in group_max.items()}; pelvis_x = float(body_pos[pelvis_index][0]); root_vz = 0.0 if previous_z is None else (float(root[2]) - previous_z) / DT; previous_z = float(root[2]); root_vx = 0.0 if previous_x is None else (float(root[0]) - previous_x) / DT; root_vy = 0.0 if previous_y is None else (float(root[1]) - previous_y) / DT; previous_x = float(root[0]); previous_y = float(root[1]); yaw_rate = 0.0 if previous_yaw is None else math.atan2(math.sin(yaw - previous_yaw), math.cos(yaw - previous_yaw)) / DT; previous_yaw = float(yaw); start_root_y = float(root[1]) if start_root_y is None else start_root_y; start_yaw = float(yaw) if start_yaw is None else start_yaw; lateral_drift = float(root[1] - start_root_y); yaw_drift = float(math.atan2(math.sin(yaw - start_yaw), math.cos(yaw - start_yaw))); finite = bool(np.isfinite(root).all() and np.isfinite(body_pos).all() and np.isfinite(q_now).all() and np.isfinite(torque).all())
            if nonfoot_force > 15.0 and fall_reason is None: fall_reason = "NONFOOT_CONTACT_FORCE"
            if root[2] < 0.55 and fall_reason is None: fall_reason = "ROOT_HEIGHT_BELOW_0P55"
            row = {"step": step, "time_s": (step + 1) * DT, "phase": phase, "height_command_m": height, "root_height_m": float(root[2]), "root_vertical_velocity_mps": root_vz, "root_vx_mps": root_vx, "root_vy_mps": root_vy, "root_yaw_rate_rps": yaw_rate, "root_lateral_drift_m": lateral_drift, "root_yaw_drift_rad": yaw_drift, "root_roll_deg": math.degrees(roll), "root_pitch_deg": math.degrees(pitch), "torso_pitch_deg": math.degrees(torso_pitch), "left_foot_contact_force_N": lf, "right_foot_contact_force_N": rf, "foot_contact_present": bool(lf > FOOT_FORCE_THRESHOLD_N or rf > FOOT_FORCE_THRESHOLD_N), "both_feet_contact": bool(lf > FOOT_FORCE_THRESHOLD_N and rf > FOOT_FORCE_THRESHOLD_N), "upper_q_reference_14d": values(q_ref), "upper_q_actual_14d": values(q_now[15:]), "upper_q_error_max_rad": float(np.max(np.abs(q_now[15:] - q_ref))), "torque_ratio_max": float(np.max(torque_ratio)), "torque_peak_joint": torque_joint_name, "torque_peak_numerator_applied_Nm": float(torque[torque_joint_index]), "torque_numerator_source": "robot.data.applied_torque (applied/clipped actuator torque)", "torque_ratio_definition": "abs(robot.data.applied_torque in Isaac order) / JOINT_EFFORT_LIMIT mapped to Isaac order", "nonfoot_contact_force_max_N": nonfoot_force, "nonfoot_contact_links": nonfoot_entries, "nonfoot_contact_pairs": contact_pairs, "fall_reason": fall_reason, "finite": finite, "palm_plane_x_W_m": palm_plane_x, "palm_x_relative_pelvis_m": palm_plane_x - pelvis_x, "left_palm_z_m": float(patches_now["left"]["position"][2]), "right_palm_z_m": float(patches_now["right"]["position"][2]), "left_palm_z_error_m": float(patches_now["left"]["position"][2] - PALM_HEIGHT_W), "right_palm_z_error_m": float(patches_now["right"]["position"][2] - PALM_HEIGHT_W), "min_knee_clearance_m": clearance["knee"], "min_shin_clearance_m": clearance["shin"], "min_hand_thigh_distance_m": hand_thigh_distance, "nearest_hand_thigh_hand": hand_thigh_hand, "nearest_hand_thigh_link": hand_thigh_thigh, "min_thigh_clearance_m": clearance["thigh"], "min_pelvis_torso_clearance_m": clearance["pelvis_torso"], "max_knee_forward_reach_relative_pelvis_m": None if not np.isfinite(group_max["knee"]) else group_max["knee"] - pelvis_x, "max_shin_forward_reach_relative_pelvis_m": None if not np.isfinite(group_max["shin"]) else group_max["shin"] - pelvis_x, "palm_lead_over_knee_m": clearance["knee"], "palm_lead_over_shin_m": clearance["shin"], "knee_forward_link": group_link["knee"], "shin_forward_link": group_link["shin"], "left_palm_position_W": values(patches_now["left"]["position"]), "right_palm_position_W": values(patches_now["right"]["position"])}; rows.append(row)
            if step % VIDEO_STRIDE == 0:
                image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR); lines = [f"{case} t={(step + 1) * DT:05.2f}s {phase}", f"height cmd/actual={height:.2f}/{root[2]:.3f}m torso={math.degrees(torso_pitch):+.1f}deg", f"palm z L/R={patches_now['left']['position'][2]:.3f}/{patches_now['right']['position'][2]:.3f} err={np.mean([row['left_palm_z_error_m'], row['right_palm_z_error_m']]):+.3f}m", f"lead knee/shin={report_num(clearance['knee'])}/{report_num(clearance['shin'])}m", f"torque={float(np.max(torque_ratio)):.2f} upper_err={row['upper_q_error_max_rad']:.2f}rad"]; image = telemetry.put_overlay(image, lines, cv2); cv2.imwrite(str(frame_dir / f"frame_{step // VIDEO_STRIDE + 1:06d}.png"), image)
        if selected_target is None:
            summaries.append({"case": case, "height_command_m": height, "static_pass_count": static_result["static_pass_count"], "dynamic_started": False, "status": "NO_STATIC_FEASIBLE_MAX_REACH"}); continue
        csv_path = run_root / f"{case}.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        video_path = video_root / f"{case}_side.mp4"; telemetry.encode_frames(frame_dir, video_path)
        def vals(key, phase=None): return [float(row[key]) for row in rows if row.get(key) is not None and (phase is None or row["phase"] == phase)]
        startup_torque = vals("torque_ratio_max", "STARTUP_STAND"); walking_torque = [row["torque_ratio_max"] for row in rows if row["phase"] in ("WALK_Q_TRANSITION", "WALK")]; final_torque = vals("torque_ratio_max", "FINAL_STAND")
        summary = {"case": case, "height_command_m": height, "static_pass_count": static_result["static_pass_count"], "selected_x_B_m": static_result["selected"]["x_B_m"], "selected_q_solver_14d": static_result["selected"]["solver_q_14d"], "selected_q_upper_14d": q_selected_official, "settled_pelvis_T_WB": static_result["settled_pelvis_T_WB"], "target_world_palm_height_m": PALM_HEIGHT_W, "target_half_separation_m": HALF_SEPARATION, "steps_completed": len(rows), "duration_s": len(rows) * DT, "video_path": str(video_path), "video_ffprobe": telemetry.ffprobe_check(video_path), "video_decode": telemetry.decode_check(video_path), "root_height_min_m": min(row["root_height_m"] for row in rows), "root_height_tracking_error_abs_p95_m": float(np.percentile([abs(row["root_height_m"] - height) for row in rows], 95)), "palm_z_error_abs_p95_m": float(np.percentile([max(abs(row["left_palm_z_error_m"]), abs(row["right_palm_z_error_m"])) for row in rows], 95)), "actual_palm_z_left_min_m": min(row["left_palm_z_m"] for row in rows), "actual_palm_z_right_min_m": min(row["right_palm_z_m"] for row in rows), "palm_x_relative_pelvis_min_m": min(row["palm_x_relative_pelvis_m"] for row in rows), "palm_x_relative_pelvis_max_m": max(row["palm_x_relative_pelvis_m"] for row in rows), "max_knee_forward_reach_relative_pelvis_m": max(vals("max_knee_forward_reach_relative_pelvis_m")), "max_shin_forward_reach_relative_pelvis_m": max(vals("max_shin_forward_reach_relative_pelvis_m")), "palm_lead_over_knee_m": min(vals("palm_lead_over_knee_m")), "palm_lead_over_shin_m": min(vals("palm_lead_over_shin_m")), "torso_pitch_abs_max_deg": max(abs(row["torso_pitch_deg"]) for row in rows), "foot_contact_present_fraction": float(np.mean([row["foot_contact_present"] for row in rows])), "both_feet_contact_startup_fraction": float(np.mean([row["both_feet_contact"] for row in rows if row["phase"] == "STARTUP_STAND"])), "both_feet_contact_final_fraction": float(np.mean([row["both_feet_contact"] for row in rows if row["phase"] == "FINAL_STAND"])), "upper_q_error_max_rad": max(row["upper_q_error_max_rad"] for row in rows), "torque_ratio_definition": "abs(actual torque)/true JOINT_EFFORT_LIMIT, Isaac mapped; no estimated motor margin", "torque_ratio_max_startup_stand": max(startup_torque), "torque_ratio_max_walking": max(walking_torque), "torque_ratio_max_final_stand": max(final_torque), "torque_ratio_max": max(row["torque_ratio_max"] for row in rows), "fall": fall_reason is not None, "fall_reason": fall_reason, "dynamic_status": "PASS" if fall_reason is None and len(rows) == TOTAL_STEPS else "FAIL", "static_ik": static_result, "all_nonhand_clearance_positive": all(row[key] is not None and row[key] > 0.0 for row in rows for key in ("min_knee_clearance_m", "min_shin_clearance_m", "min_thigh_clearance_m", "min_pelvis_torso_clearance_m")), "lean": "UNSUPPORTED"}
        atomic_json(run_root / f"{case}.json", summary); summaries.append(summary)
    manifest = {"stage": stage_name, "fps": VIDEO_FPS, "resolution": [640, 480], "cases": summaries, "physical_box_used": False, "contact_started": False, "training_started": False, "lean": "UNSUPPORTED"}; atomic_json(run_root / "video_manifest.json", manifest); atomic_json(video_root / "video_manifest.json", manifest)
    report = ["# CP2B Fixed Palm Height Body Posture Sweep", "", "No box, contact, pushing, or training was started.", "", f"Palm contract: world height `{PALM_HEIGHT_W:.2f} m`, half separation `{HALF_SEPARATION:.2f} m`, normal `+x`, distal `-z`.", "", "| Height | Max feasible x_B | Palm z error p95 | Knee lead | Shin lead | Knee reach | Torque startup/walk/final | Dynamic |", "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for item in summaries:
        report.append(f"| {item['height_command_m']:.2f} | {report_num(item.get('selected_x_B_m'))} | {report_num(item.get('palm_z_error_abs_p95_m'))} | {report_num(item.get('palm_lead_over_knee_m'))} | {report_num(item.get('palm_lead_over_shin_m'))} | {report_num(item.get('max_knee_forward_reach_relative_pelvis_m'))} | {report_num(item.get('torque_ratio_max_startup_stand'), 2)}/{report_num(item.get('torque_ratio_max_walking'), 2)}/{report_num(item.get('torque_ratio_max_final_stand'), 2)} | {item.get('dynamic_status', 'NOT_STARTED')} |")
    report += ["", "`PALM_LEAD_OVER_KNEE = palm-plane x - maximum knee collider x` in each frame; summary uses the minimum over the episode. Positive means the palm plane leads the knee.", "LEAN is UNSUPPORTED because the official training waist-pitch range is `[0,0]`; only natural torso pitch was recorded.", "", f"- Run: `{run_root}`", f"- Videos: `{video_root}`", f"- Static IK: `{run_root / 'HEIGHT_0p75_static_ik.json'}`"]
    (run_root / "cp2b_fixed_palm_height_body_posture_sweep_report.md").write_text("\n".join(report) + "\n")
    result = {"stage": stage_name, "status": "COMPLETE", "cases": summaries, "height_static": height_static, "dynamic_contact_started": False, "training_required": "NOT_ESTABLISHED", "lean": "UNSUPPORTED"}; atomic_json(run_root / "summary.json", result); state.update({"STATUS": "COMPLETE", "CURRENT_STAGE": "STOPPED_NO_BOX_CONTACT", "COMPLETED_CASES": [item["case"] for item in summaries]}); atomic_json(run_root / "status.json", state)
    for item in (left_foot, right_foot, all_contacts, robot, camera): item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None: sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage();
    for _ in range(5): app.update()
    left_foot = right_foot = all_contacts = robot = camera = sim = policy = None; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); app.close(wait_for_replicator=False, skip_cleanup=False)
    return result


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"); parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / f"cp2b_fixed_palm_height_body_posture_sweep_{stamp}"); parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / f"cp2b_fixed_palm_height_body_posture_sweep_{stamp}"); parser.add_argument("--reuse-static-root", type=Path, default=None); args = parser.parse_args(); run(args); print("CP2B_ROOT070_PALM_HEIGHT_CLEARANCE_SWEEP=COMPLETE"); print(f"RUN_ROOT={args.run_root.resolve()}"); print(f"VIDEO_ROOT={args.video_root.resolve()}"); print("LEAN=UNSUPPORTED"); print("PHYSICAL_BOX_USED=NO"); print("TRAINING_STARTED=NO"); return 0


if __name__ == "__main__": raise SystemExit(main())
