#!/usr/bin/env python3
"""Matched no-box locomotion ablation for root height versus upper posture."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FRAME_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")
CURRENT_Q_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_root070_palm_height_clearance_sweep_20260807_155854/ROOT_0p70_PALM_0p65.json")
OFFICIAL_COMMIT = "a9676d8494f57777cf8d266a644ac8e45833301"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
GROUND_PRIM_PATH = "/World/defaultGroundPlane"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE = 5
VIDEO_FPS = 40
STAND_S = 3.0
WALK_S = 6.0
FINAL_STAND_S = 2.0
TOTAL_S = STAND_S + WALK_S + FINAL_STAND_S
TOTAL_STEPS = int(round(TOTAL_S / DT))
FOOT_FORCE_THRESHOLD_N = 5.0
NONFOOT_CONTACT_THRESHOLD_N = 5.0
UPPER_TRANSITION_S = 1.0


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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def values(value):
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


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 3.0 * x * x - 2.0 * x * x * x


def angle_deg(a, b) -> float:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12), -1.0, 1.0))))


def overlay(image, lines, cv2):
    layer = image.copy()
    height = 10 + 17 * len(lines)
    cv2.rectangle(layer, (5, 5), (465, height), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.55, image, 0.45, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 20 + 17 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def load_frozen_upper(source: Path | None = None) -> tuple[np.ndarray, dict]:
    source = source or CURRENT_Q_JSON
    if not source.exists():
        raise RuntimeError(f"CURRENT_PALM_Q_MISSING:{source}")
    payload = json.loads(source.read_text())
    q_value = next((payload[key] for key in ("upper_q_14d", "selected_q_upper_14d", "q_14d") if key in payload), None)
    if q_value is None:
        raise RuntimeError(f"CURRENT_PALM_Q_FIELD_MISSING:{source}")
    q = np.asarray(q_value, dtype=np.float32)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise RuntimeError("CURRENT_PALM_Q_INVALID")
    return q, {"source": str(source), "case": payload.get("case"), "x_B_m": payload.get("x_B_m"), "palm_height_m": payload.get("palm_height_m")}


def usd_effort_audit(stage, UsdPhysics) -> list[dict]:
    rows = []
    for prim in stage.Traverse():
        if "joint" not in str(prim.GetPath()).lower() and "joint" not in prim.GetTypeName().lower():
            continue
        for attr in prim.GetAttributes():
            name = attr.GetName().lower()
            if "maxforce" not in name and "effort" not in name:
                continue
            try:
                value = attr.Get()
                if isinstance(value, (int, float)):
                    rows.append({"prim_path": str(prim.GetPath()), "attribute": attr.GetName(), "value": float(value)})
            except Exception:
                continue
    # DriveAPI is the canonical USD joint effort field; retain raw attributes
    # above as evidence when inherited properties are exposed differently.
    for prim in stage.Traverse():
        try:
            drive = UsdPhysics.DriveAPI.Get(prim, "angular")
            attr = drive.GetMaxForceAttr()
            if attr and attr.HasValue():
                value = attr.Get()
                rows.append({"prim_path": str(prim.GetPath()), "attribute": "DriveAPI:angular:maxForce", "value": float(value)})
        except Exception:
            continue
    return rows


def projection_metrics(shapes, body_names, body_pos, body_quat, palm_center, forward):
    group_max = {name: (-np.inf, None) for name in ("knee", "shin", "thigh", "pelvis_torso", "other_nonhand")}
    forward = np.asarray(forward, dtype=np.float64)
    for shape in shapes:
        if shape["class"] == "hand_excluded":
            continue
        index = body_names.index(shape["link_name"])
        rotation = quat_to_rotation_wxyz(body_quat[index])
        world = shape["local_aabb_corners"] @ rotation.T + body_pos[index]
        projected = world[:, :2] @ forward
        value = float(projected.max())
        group = shape["class"]
        if value > group_max[group][0]:
            group_max[group] = (value, shape.get("source_prim"))
    palm_projection = float(np.dot(np.asarray(palm_center)[:2], forward))
    return {
        f"palm_lead_over_{group}_m": None if not np.isfinite(value) else palm_projection - value
        for group, (value, _) in group_max.items()
    } | {f"{group}_forward_link": link for group, (_, link) in group_max.items()}


def run(args: argparse.Namespace) -> dict:
    global STAND_S, WALK_S, FINAL_STAND_S, TOTAL_S, TOTAL_STEPS, UPPER_TRANSITION_S
    no_video = bool(getattr(args, "no_video", False))
    cp2c_ghost_box = bool(getattr(args, "cp2c_ghost_box", False))
    cp2c_contact_z = float(getattr(args, "cp2c_contact_z", 0.75))
    cp2c_box_dims = tuple(float(value) for value in getattr(args, "cp2c_box_dims", (1.40, 0.70, 0.80)))
    cp2c_rear_x = float(getattr(args, "cp2c_rear_x", 0.0))
    if args.continuation or args.recovery:
        STAND_S, WALK_S, FINAL_STAND_S, UPPER_TRANSITION_S = 3.0, 6.0, 2.0, 2.0
        TOTAL_S = STAND_S + WALK_S + FINAL_STAND_S
        TOTAL_STEPS = int(round(TOTAL_S / DT))
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    if sha256(ONNX) != EXPECTED_ONNX_SHA:
        raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")
    frozen_upper, q_provenance = load_frozen_upper(args.upper_q_json)
    atomic_json(run_root / "frozen_q_provenance.json", {"official_commit": OFFICIAL_COMMIT, "onnx": str(ONNX), "onnx_sha256": EXPECTED_ONNX_SHA, "current_palm_q": q_provenance, "current_palm_q_14d": frozen_upper})
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=not no_video).app
    import cv2
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    import cp2b_no_box_posture_locomotion_sweep as telemetry
    from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, HISTORY_LENGTH, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OBSERVATION_DIMS, OBSERVATION_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, SINGLE_FRAME_DIM, build_frame
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
    stage_name = "CP2B_MATCHED_LOCOMOTION_ABLATION"
    state = {"STATUS": "RUNNING", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX", "TRAINING_STARTED": "NO", "PHYSICAL_BOX_USED": "NO", "CONTACT_STARTED": "NO", "CP2B_STARTED": "NO", "CP2C_GHOST_BOX_VISUAL_ONLY": "YES" if cp2c_ghost_box else "NO", "CURRENT_STAGE": "CP2C_HIGH_CONTACT_FORWARD_REACH" if cp2c_ghost_box else ("CP2B_DYNAMIC_AWARE_PALM_POSTURE_RECOVERY" if args.recovery else "MATCHED_A_B_C_D"), "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root), "CANDIDATES": [args.recovery_case] if args.recovery else ["A_ROOT075_DEFAULT_UPPER", "B_ROOT070_DEFAULT_UPPER", "C_ROOT070_PALM065_XB026", "D_ROOT075_PALM065_XB026"]}
    atomic_json(run_root / "status.json", state)
    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func(GROUND_PRIM_PATH, ground_cfg)
    if cp2c_ghost_box:
        # Visual-only USD prims: no UsdPhysics or PhysX API is attached.
        stage = omni.usd.get_context().get_stage()
        def visual_cube(path, center, size, color, opacity):
            prim = UsdGeom.Cube.Define(stage, path)
            prim.CreateSizeAttr(1.0)
            xform = UsdGeom.Xformable(prim.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*center))
            xform.AddScaleOp().Set(Gf.Vec3f(*size))
            prim.GetDisplayColorPrimvar().Set([Gf.Vec3f(*color)])
            prim.GetDisplayOpacityPrimvar().Set([float(opacity)])

        box_length, box_width, box_height = cp2c_box_dims
        visual_cube("/World/CP2C_GhostBox", (cp2c_rear_x + box_length * 0.5, 0.0, box_height * 0.5), cp2c_box_dims, (0.18, 0.48, 0.92), 0.18)
        visual_cube("/World/CP2C_GhostRearFace", (cp2c_rear_x, 0.0, box_height * 0.5), (0.012, box_width, box_height), (0.95, 0.65, 0.08), 0.55)
        visual_cube("/World/CP2C_ContactZLine", (cp2c_rear_x, 0.0, cp2c_contact_z), (0.05, box_width, 0.012), (0.98, 0.85, 0.10), 0.80)
        for side, y in (("L", 0.18), ("R", -0.18)):
            marker = UsdGeom.Sphere.Define(stage, f"/World/CP2C_ContactMarker_{side}")
            marker.CreateRadiusAttr(0.035)
            UsdGeom.Xformable(marker.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(cp2c_rear_x, y, cp2c_contact_z))
            marker.GetDisplayColorPrimvar().Set([Gf.Vec3f(0.95, 0.12, 0.08)])
            marker.GetDisplayOpacityPrimvar().Set([0.95])
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index])) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)), init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial), actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link")); right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link")); all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
    side_camera = None
    overview_camera = None
    front_camera = None
    rear_camera = None
    if not no_video:
        side_camera = Camera(CameraCfg(prim_path="/World/CP2B_Matched_SideCamera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
        overview_camera = Camera(CameraCfg(prim_path="/World/CP2B_Matched_OverviewCamera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0))))
        front_camera = Camera(CameraCfg(prim_path="/World/CP2B_Matched_FrontCamera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
        rear_camera = Camera(CameraCfg(prim_path="/World/CP2B_Matched_RearCamera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
    if not no_video:
        side_camera.reset(); overview_camera.reset(); front_camera.reset(); rear_camera.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("PROVEN_ARTICULATION_CONTRACT_FAILED")
    if not no_video:
        side_camera.set_world_poses_from_view(torch.tensor([[0.45, 2.8, 1.15]], device=sim.device), torch.tensor([[0.25, 0.0, 0.72]], device=sim.device))
        overview_camera.set_world_poses_from_view(torch.tensor([[1.9, 2.4, 2.5]], device=sim.device), torch.tensor([[0.25, 0.0, 0.45]], device=sim.device))
        front_camera.set_world_poses_from_view(torch.tensor([[2.8, 0.0, 1.15]], device=sim.device), torch.tensor([[0.25, 0.0, 0.72]], device=sim.device))
        rear_camera.set_world_poses_from_view(torch.tensor([[-2.8, 0.0, 1.15]], device=sim.device), torch.tensor([[0.25, 0.0, 0.72]], device=sim.device))
    stage = omni.usd.get_context().get_stage(); body_names = tuple(robot.body_names); collision_shapes = telemetry.load_usd_collision_shapes(body_names); usd_efforts = usd_effort_audit(stage, UsdPhysics)
    atomic_json(run_root / "effort_limit_audit.json", {"official_joint_order": list(OFFICIAL_POLICY_JOINT_ORDER), "isaac_joint_order": list(ISAACLAB_JOINT_ORDER), "actuator_effort_limit_official_Nm": values(JOINT_EFFORT_LIMIT), "effort_limit_sim_config_official_Nm": values(JOINT_EFFORT_LIMIT), "usd_joint_effort_limit_attributes": usd_efforts, "usd_attribute_status": "FOUND" if usd_efforts else "NOT_EXPOSED_IN_STAGE_ATTRIBUTES"})
    hand_indices = {side: body_names.index(f"{side}_rubber_hand") for side in ("left", "right")}; pelvis_index = body_names.index("pelvis"); torso_index = body_names.index("torso_link")
    # JOINT_EFFORT_LIMIT is in official order. This is official -> Isaac;
    # using ISAACLAB_TO_OFFICIAL here would reverse the permutation contract.
    effort_cfg_isaac = np.asarray(JOINT_EFFORT_LIMIT, dtype=np.float64)[np.asarray(OFFICIAL_TO_ISAACLAB)]
    effort_limit_sim_isaac = np.full(len(ISAACLAB_JOINT_ORDER), np.nan, dtype=np.float64)
    for actuator in robot.actuators.values():
        joint_ids = actuator.joint_indices
        if isinstance(joint_ids, slice):
            ids = np.arange(len(ISAACLAB_JOINT_ORDER), dtype=np.int64)
        else:
            ids = np.asarray(joint_ids.detach().cpu().numpy() if hasattr(joint_ids, "detach") else joint_ids, dtype=np.int64).reshape(-1)
        limits = actuator.effort_limit_sim[0].detach().cpu().numpy().astype(np.float64).reshape(-1)
        effort_limit_sim_isaac[ids] = limits
    if not np.isfinite(effort_limit_sim_isaac).all():
        raise RuntimeError("ACTUATOR_EFFORT_LIMIT_SIM_MAPPING_INCOMPLETE")
    usd_by_joint = {}
    for item in usd_efforts:
        joint_name = item["prim_path"].rsplit("/", 1)[-1]
        usd_by_joint[joint_name] = float(item["value"])
    usd_effort_isaac = np.asarray([usd_by_joint.get(name, np.nan) for name in ISAACLAB_JOINT_ORDER], dtype=np.float64)
    effort_audit = {"effort_limit_sim_runtime_isaac_Nm": values(effort_limit_sim_isaac), "actuator_effort_limit_config_isaac_Nm": values(effort_cfg_isaac), "usd_joint_effort_limit_isaac_Nm": values(usd_effort_isaac), "ratio_denominator_confirmed": bool(np.allclose(effort_limit_sim_isaac, effort_cfg_isaac, rtol=1e-5, atol=1e-5)), "ratio_policy": "diagnostic only; no torque-based FAIL classification", "mapping_contract": "official_to_isaac=OFFICIAL_TO_ISAACLAB; isaac_to_official=ISAACLAB_TO_OFFICIAL"}
    atomic_json(run_root / "effort_limit_audit.json", {**json.loads((run_root / "effort_limit_audit.json").read_text()), **effort_audit})
    physical_frame = {}
    frame_payload = json.loads(FRAME_JSON.read_text())
    for side in ("left", "right"):
        frame = np.asarray(frame_payload[side]["frame_from_link"], dtype=np.float64).copy(); frame[:, 0] *= -1.0; frame[:, 1] *= -1.0
        physical_frame[side] = {"rotation": frame, "offset": np.asarray(frame_payload[side]["p_palm_local"], dtype=np.float64)}
    cursor = 0; obs_slices = {}
    for name in OBSERVATION_ORDER: obs_slices[name] = (cursor, cursor + OBSERVATION_DIMS[name]); cursor += OBSERVATION_DIMS[name]
    if cursor != SINGLE_FRAME_DIM or SINGLE_FRAME_DIM * HISTORY_LENGTH != 575: raise RuntimeError("OFFICIAL_OBSERVATION_CONTRACT_FAILED")
    policy = OnnxReferencePolicy(ONNX); summaries = []
    if args.recovery:
        case_defs = [(args.recovery_case, 0.75, frozen_upper.copy())]
    elif args.continuation:
        case_defs = [(f"ALPHA_{value:.2f}".replace(".", "p"), 0.75, (1.0 - value) * DEFAULT_JOINT_POS[15:] + value * frozen_upper) for value in (0.0, 0.25, 0.50, 0.75, 1.0)]
    else:
        case_defs = [("A_ROOT075_DEFAULT_UPPER", 0.75, DEFAULT_JOINT_POS[15:].copy()), ("B_ROOT070_DEFAULT_UPPER", 0.70, DEFAULT_JOINT_POS[15:].copy()), ("C_ROOT070_PALM065_XB026", 0.70, frozen_upper.copy()), ("D_ROOT075_PALM065_XB026", 0.75, frozen_upper.copy())]
    if args.only_case is not None:
        case_defs = [item for item in case_defs if item[0] == args.only_case]
        if not case_defs:
            raise RuntimeError(f"UNKNOWN_CASE:{args.only_case}")
    for case, height, posture_q in case_defs:
        sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
        if not no_video:
            side_camera.reset(); overview_camera.reset(); front_camera.reset(); rear_camera.reset()
        history = ObservationHistory.zeros(); previous_action = np.zeros(29, dtype=np.float32); target_official = DEFAULT_JOINT_POS.copy(); rows = []; previous_root = None; previous_yaw = None; initial_root = None; initial_yaw = None; fall_reason = None; peak = None; frame_dirs = {"side": run_root / "frames" / case / "side", "overview": run_root / "frames" / case / "overview", "front": run_root / "frames" / case / "front", "rear": run_root / "frames" / case / "rear"}; [path.mkdir(parents=True, exist_ok=True) for path in frame_dirs.values()]
        for step in range(TOTAL_STEPS):
            t = step * DT
            if step < int(round(STAND_S / DT)):
                phase, vx, vy, wz, stand_cmd, q_ref = "STARTUP_STAND", 0.0, 0.0, 0.0, 0.0, DEFAULT_JOINT_POS[15:].copy()
            elif t < STAND_S + UPPER_TRANSITION_S and (args.continuation or args.recovery or case.startswith(("C_", "D_"))):
                alpha = smoothstep((t - STAND_S) / UPPER_TRANSITION_S); phase, vx, vy, wz, stand_cmd = "WALK_Q_TRANSITION", 0.3, 0.0, 0.0, 1.0; q_ref = (1.0 - alpha) * DEFAULT_JOINT_POS[15:] + alpha * posture_q
            elif t < STAND_S + WALK_S:
                phase, vx, vy, wz, stand_cmd, q_ref = "WALK", 0.3, 0.0, 0.0, 1.0, posture_q.copy()
            else:
                phase, vx, vy, wz, stand_cmd, q_ref = "FINAL_STAND", 0.0, 0.0, 0.0, 0.0, posture_q.copy()
            if step % DECIMATION == 0:
                q_now_official = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]; dq_now = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                fields = {"actions": previous_action, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32), "command_ang_vel": np.asarray([wz], np.float32), "command_base_height": np.asarray([height], np.float32), "command_lin_vel": np.asarray([vx, vy], np.float32), "command_stand": np.asarray([stand_cmd], np.float32), "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_now_official - DEFAULT_JOINT_POS, "dof_vel": dq_now, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32), "ref_upper_dof_pos": q_ref.copy()}
                obs = history.push(build_frame(fields)); previous_action = policy(obs)[0]; target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER); target_official[15:] = np.clip(q_ref + ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
            robot.set_joint_position_target(torch.tensor(target_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt)
            if not no_video:
                side_camera.update(dt); overview_camera.update(dt); front_camera.update(dt); rear_camera.update(dt)
            root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64); root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64); roll, pitch, yaw = rpy_wxyz(root_quat); body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64); body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64); pelvis_yaw = rpy_wxyz(body_quat[pelvis_index])[2]; q_now = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray(ISAACLAB_TO_OFFICIAL)]; torque = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64); ratio_cfg = np.abs(torque) / np.maximum(effort_cfg_isaac, 1e-9); ratio_sim = np.abs(torque) / np.maximum(effort_limit_sim_isaac, 1e-9)
            if initial_root is None: initial_root = root.copy(); initial_yaw = yaw
            forward0 = np.asarray([math.cos(initial_yaw), math.sin(initial_yaw)]); lateral0 = np.asarray([-math.sin(initial_yaw), math.cos(initial_yaw)]); delta_xy = root[:2] - initial_root[:2]; pelvis_forward = np.asarray([math.cos(pelvis_yaw), math.sin(pelvis_yaw)])
            root_vx = 0.0 if previous_root is None else float((root[0] - previous_root[0]) / DT); root_vy = 0.0 if previous_root is None else float((root[1] - previous_root[1]) / DT); yaw_rate = 0.0 if previous_yaw is None else float(wrap_angle(yaw - previous_yaw) / DT); previous_root = root.copy(); previous_yaw = yaw
            lf = float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()); rf = float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()); forces = all_contacts.data.net_forces_w[0].detach().cpu().numpy().astype(np.float64); nonfoot_entries = [(name, float(np.linalg.norm(forces[index]))) for index, name in enumerate(all_contacts.body_names) if name not in ("left_ankle_roll_link", "right_ankle_roll_link") and float(np.linalg.norm(forces[index])) > NONFOOT_CONTACT_THRESHOLD_N]; nonfoot_force = max((force for _, force in nonfoot_entries), default=0.0); contact_pairs = [] if not nonfoot_entries else [{"robot_link": name, "other_link": "PAIR_UNAVAILABLE_FROM_NET_FORCE_ONLY_CONTACT_SENSOR", "force_N": force} for name, force in nonfoot_entries]
            patches_now = {}
            for side in ("left", "right"):
                index = hand_indices[side]; R = quat_to_rotation_wxyz(body_quat[index]); point = body_pos[index] + R @ physical_frame[side]["offset"]; patch_R = R @ physical_frame[side]["rotation"]; patches_now[side] = {"position": point, "rotation": patch_R, "palm_normal_W": patch_R[:, 0], "distal_direction_W": patch_R[:, 2], "palm_normal_error_deg": angle_deg(patch_R[:, 0], [1, 0, 0]), "distal_error_deg": angle_deg(patch_R[:, 2], [0, 0, -1])}
            palm_center = np.mean([patches_now["left"]["position"], patches_now["right"]["position"]], axis=0); rel0 = projection_metrics(collision_shapes, body_names, body_pos, body_quat, palm_center, forward0); relp = projection_metrics(collision_shapes, body_names, body_pos, body_quat, palm_center, pelvis_forward)
            torque_index = int(np.argmax(ratio_sim)); torque_peak = {"joint_name": ISAACLAB_JOINT_ORDER[torque_index], "applied_torque_Nm": float(torque[torque_index]), "actuator_effort_limit_Nm": float(effort_cfg_isaac[torque_index]), "effort_limit_sim_Nm": float(effort_limit_sim_isaac[torque_index]), "usd_joint_effort_limit_Nm": None if not np.isfinite(usd_effort_isaac[torque_index]) else float(usd_effort_isaac[torque_index]), "ratio_using_actuator_config": float(ratio_cfg[torque_index]), "ratio_using_effort_limit_sim": float(ratio_sim[torque_index])}; peak = torque_peak if peak is None or torque_peak["ratio_using_effort_limit_sim"] > peak["ratio_using_effort_limit_sim"] else peak
            row = {"step": step, "time_s": (step + 1) * DT, "case": case, "phase": phase, "command_vx_mps": vx, "command_vy_mps": vy, "command_wz_rps": wz, "command_stand": stand_cmd, "root_x_m": root[0], "root_y_m": root[1], "root_z_m": root[2], "root_roll_rad": roll, "root_pitch_rad": pitch, "root_yaw_rad": yaw, "root_vx_world_mps": root_vx, "root_vy_world_mps": root_vy, "root_yaw_rate_rps": yaw_rate, "initial_heading_yaw_rad": initial_yaw, "forward_progress_initial_heading_m": float(np.dot(delta_xy, forward0)), "lateral_drift_initial_heading_m": float(np.dot(delta_xy, lateral0)), "yaw_drift_initial_heading_rad": float(wrap_angle(yaw - initial_yaw)), "palm_forward_direction_initial": values(forward0), "palm_forward_direction_current_pelvis": values(pelvis_forward), "palm_center_xyz_W": values(palm_center), "upper_desired_q_14d": values(q_ref), "upper_actual_q_14d": values(q_now[15:]), "upper_joint_error_14d": values(q_now[15:] - q_ref), "upper_joint_error_max_rad": float(np.max(np.abs(q_now[15:] - q_ref))), "left_foot_contact_force_N": lf, "right_foot_contact_force_N": rf, "left_foot_contact": lf > FOOT_FORCE_THRESHOLD_N, "right_foot_contact": rf > FOOT_FORCE_THRESHOLD_N, "both_feet_contact": lf > FOOT_FORCE_THRESHOLD_N and rf > FOOT_FORCE_THRESHOLD_N, "nonfoot_contact_links": nonfoot_entries, "nonfoot_contact_pairs": contact_pairs, "nonfoot_contact_pair_status": "EMPTY" if not nonfoot_entries else "NET_FORCE_ONLY_PAIR_UNAVAILABLE", "nonfoot_contact_force_max_N": nonfoot_force, "torque_peak": torque_peak, "torque_ratio_is_diagnostic_only": True, "finite": bool(np.isfinite(root).all() and np.isfinite(body_pos).all() and np.isfinite(q_now).all() and np.isfinite(torque).all()), "physical_palm": {side: {"xyz_W": values(patches_now[side]["position"]), "normal_W": values(patches_now[side]["palm_normal_W"]), "distal_W": values(patches_now[side]["distal_direction_W"]), "normal_error_deg": patches_now[side]["palm_normal_error_deg"], "distal_error_deg": patches_now[side]["distal_error_deg"]} for side in ("left", "right")}, "palm_knee_shin_initial_heading": rel0, "palm_knee_shin_current_pelvis_forward": relp, "torque_ratio_max_using_actuator_config": float(np.max(ratio_cfg)), "torque_ratio_max_using_effort_limit_sim": float(np.max(ratio_sim))}
            rows.append(row)
            if not no_video and step % VIDEO_STRIDE == 0:
                lines = [f"{case}  t={(step + 1) * DT:05.2f}s  {phase}", f"cmd=({vx:.2f},{vy:.2f},{wz:.2f})  root=({root[0]:+.2f},{root[1]:+.2f},{root[2]:.3f})", f"progress/lateral={row['forward_progress_initial_heading_m']:+.3f}/{row['lateral_drift_initial_heading_m']:+.3f}m  yaw={row['yaw_drift_initial_heading_rad']:+.3f}rad", f"palm xyz L={palm_center[0]:+.3f},{palm_center[1]:+.3f},{palm_center[2]:.3f}  qerr={row['upper_joint_error_max_rad']:.3f}rad", f"lead0 knee/shin={rel0['palm_lead_over_knee_m']:+.3f}/{rel0['palm_lead_over_shin_m']:+.3f}m", f"leadPelvis knee/shin={relp['palm_lead_over_knee_m']:+.3f}/{relp['palm_lead_over_shin_m']:+.3f}m  foot={int(row['both_feet_contact'])}"]
                if cp2c_ghost_box:
                    lines.append(f"ghost box {box_length:.2f}x{box_width:.2f}x{box_height:.2f} zref={cp2c_contact_z:.3f}")
                    lines.append(f"palm z L/R={patches_now['left']['position'][2]:.3f}/{patches_now['right']['position'][2]:.3f}")
                captured_images = {}
                for name, camera in (("side", side_camera), ("overview", overview_camera), ("front", front_camera), ("rear", rear_camera)):
                    image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR); image = overlay(image, lines, cv2); cv2.imwrite(str(frame_dirs[name] / f"frame_{step // VIDEO_STRIDE + 1:06d}.png"), image)
                    captured_images[name] = image
                if cp2c_ghost_box and abs((step + 1) * DT - 5.0) <= DT:
                    for name, image in captured_images.items():
                        cv2.imwrite(str(run_root / f"walk_start_{name}.png"), image)
                    cv2.imwrite(str(run_root / "robot_pose_side.png"), captured_images["side"])
                    cv2.imwrite(str(run_root / "robot_pose_front.png"), captured_images["front"])
                    cv2.imwrite(str(run_root / "robot_pose_rear.png"), captured_images["rear"])
                    cv2.imwrite(str(run_root / "robot_pose_3d.png"), captured_images["overview"])
        csv_path = run_root / f"{case}.csv"; fieldnames = list(rows[0]);
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames); writer.writeheader(); writer.writerows(rows)
        videos = {}
        if not no_video:
            for name in ("side", "overview", "front", "rear"):
                path = video_root / f"{case}_{name}.mp4"; telemetry.encode_frames(frame_dirs[name], path); videos[name] = {"path": str(path), "ffprobe": telemetry.ffprobe_check(path), "decode": telemetry.decode_check(path)}
        def phase_rows(name): return [row for row in rows if row["phase"] == name]
        walk_rows = phase_rows("WALK"); startup_rows = phase_rows("STARTUP_STAND")
        summary = {"case": case, "root_height_command_m": height, "upper_posture_source": (f"alpha_{case.removeprefix('ALPHA_')}_q0_to_q1" if args.continuation else ("official_default" if case not in ("C_ROOT070_PALM065_XB026", "D_ROOT075_PALM065_XB026") else str(CURRENT_Q_JSON))), "upper_q_14d": values(posture_q), "command": {"vx_mps": 0.3, "vy_mps": 0.0, "wz_rps": 0.0}, "timeline_s": {"stand": STAND_S, "walk": (4.0 if args.continuation else WALK_S), "final_stand": FINAL_STAND_S, "upper_transition_s": UPPER_TRANSITION_S if (args.continuation or case.startswith(("C_", "D_"))) else 0.0}, "steps_completed": len(rows), "duration_s": len(rows) * DT, "videos": videos, "peak_torque": peak, "walking_root_summary": {"root_vx_world_min_mps": min(row["root_vx_world_mps"] for row in walk_rows), "root_vx_world_max_mps": max(row["root_vx_world_mps"] for row in walk_rows), "root_vy_world_min_mps": min(row["root_vy_world_mps"] for row in walk_rows), "root_vy_world_max_mps": max(row["root_vy_world_mps"] for row in walk_rows), "root_yaw_rate_min_rps": min(row["root_yaw_rate_rps"] for row in walk_rows), "root_yaw_rate_max_rps": max(row["root_yaw_rate_rps"] for row in walk_rows), "forward_progress_final_m": walk_rows[-1]["forward_progress_initial_heading_m"], "lateral_drift_final_m": walk_rows[-1]["lateral_drift_initial_heading_m"], "yaw_drift_final_rad": walk_rows[-1]["yaw_drift_initial_heading_rad"]}, "root_height_min_m": min(row["root_z_m"] for row in rows), "foot_contact_fraction": float(np.mean([row["both_feet_contact"] for row in rows])), "nonfoot_contact_pairs": sorted({json.dumps(item, sort_keys=True) for row in rows for item in row["nonfoot_contact_pairs"]}), "physical_palm_walk_xyz_minmax": {side: {axis: [min(row["physical_palm"][side]["xyz_W"][axis] for row in walk_rows), max(row["physical_palm"][side]["xyz_W"][axis] for row in walk_rows)] for axis in range(3)} for side in ("left", "right")}, "upper_joint_error_max_abs_rad": values(np.max(np.abs(np.asarray([row["upper_joint_error_14d"] for row in rows])), axis=0)), "palm_knee_shin_walk_final": {"initial_heading": {key: walk_rows[-1]["palm_knee_shin_initial_heading"][key] for key in ("palm_lead_over_knee_m", "palm_lead_over_shin_m")}, "current_pelvis_forward": {key: walk_rows[-1]["palm_knee_shin_current_pelvis_forward"][key] for key in ("palm_lead_over_knee_m", "palm_lead_over_shin_m")}}, "termination": fall_reason, "status": "COMPLETE"}
        atomic_json(run_root / f"{case}.json", summary); summaries.append(summary)
    manifest = {"stage": stage_name, "fps": VIDEO_FPS, "resolution": [640, 480], "cases": summaries, "physical_box_used": False, "contact_started": False, "training_started": False}
    atomic_json(run_root / "video_manifest.json", manifest); atomic_json(video_root / "video_manifest.json", manifest)
    result = {"stage": stage_name, "status": "COMPLETE", "cases": summaries, "effort_audit": effort_audit, "dynamic_contact_started": False, "training_required": "NOT_ESTABLISHED", "decision_rule": "A/B/C matched ablation; torque is diagnostic only"}
    atomic_json(run_root / "summary.json", result); state.update({"STATUS": "COMPLETE", "CURRENT_STAGE": "STOPPED_NO_BOX_CONTACT", "COMPLETED_CASES": [item["case"] for item in summaries]}); atomic_json(run_root / "status.json", state)
    report = ["# CP2B_MATCHED_LOCOMOTION_ABLATION", "", "No box, contact, pushing, training, or IK was started.", "", "| Case | root | upper q | forward progress | lateral drift | yaw drift | foot contact | status |", "|---|---:|---|---:|---:|---:|---:|---|"]
    for item in summaries:
        w = item["walking_root_summary"]; report.append(f"| {item['case']} | {item['root_height_command_m']:.2f} | {item['upper_posture_source']} | {w['forward_progress_final_m']:+.4f} m | {w['lateral_drift_final_m']:+.4f} m | {w['yaw_drift_final_rad']:+.4f} rad | {item['foot_contact_fraction']:.3f} | {item['status']} |")
    report += ["", "Torque is diagnostic only. The report preserves applied torque, actuator-config effort limit, runtime effort_limit_sim, and raw USD effort-limit attributes separately.", "", f"Run: `{run_root}`", f"Videos: `{video_root}`", "", "PHYSICAL_BOX_USED=NO", "DYNAMIC_CONTACT_STARTED=NO", "TRAINING_REQUIRED=NOT_ESTABLISHED"]
    (run_root / "cp2b_matched_locomotion_ablation_report.md").write_text("\n".join(report) + "\n")
    return result
    for item in (left_foot, right_foot, all_contacts, robot, side_camera, overview_camera): item._clear_callbacks(); item._invalidate_initialize_callback(None)
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage();
    for _ in range(5): app.update()
    left_foot = right_foot = all_contacts = robot = side_camera = overview_camera = sim = policy = None; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); app.close(wait_for_replicator=False, skip_cleanup=True)
    return result


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / f"cp2b_matched_locomotion_ablation_{stamp}")
    parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / f"cp2b_matched_locomotion_ablation_{stamp}")
    parser.add_argument("--only-case", choices=["A_ROOT075_DEFAULT_UPPER", "B_ROOT070_DEFAULT_UPPER", "C_ROOT070_PALM065_XB026", "D_ROOT075_PALM065_XB026"])
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--recovery-case", default="RECOVERY_CANDIDATE")
    parser.add_argument("--upper-q-json", type=Path, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--cp2c-ghost-box", action="store_true")
    parser.add_argument("--cp2c-contact-z", type=float, default=0.75)
    parser.add_argument("--cp2c-box-dims", nargs=3, type=float, default=(1.40, 0.70, 0.80), metavar=("L", "W", "H"))
    parser.add_argument("--cp2c-rear-x", type=float, default=0.0)
    args = parser.parse_args(); run(args); print("CP2B_MATCHED_LOCOMOTION_ABLATION=COMPLETE"); print(f"RUN_ROOT={args.run_root.resolve()}"); print(f"VIDEO_ROOT={args.video_root.resolve()}"); print("PHYSICAL_BOX_USED=NO"); print("TRAINING_STARTED=NO"); return 0


if __name__ == "__main__": raise SystemExit(main())
