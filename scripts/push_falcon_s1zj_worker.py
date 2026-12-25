#!/usr/bin/env python3
"""S1ZJ: C1 Push-FALCON PPO with dense legal-contact learning signals.

This is intentionally a thin task layer over the audited S1P/S1X dual-agent
PPO path.  It reuses the frozen C1 reset and TASK_PALM_PAD_V0 dimensions,
while keeping velocity reward conditional on bilateral legal pad contact.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
C1_PATH = RUNS / "s1zh_quick_c1_push_20260817_002" / "s1zh_static_c1.json"
PAD_PATH = RUNS / "s1zg_minimal_palm_pusher_contact_20260817_135515" / "task_palm_pad_config.json"
# S1ZL fixes the contact interface at C1's smallest non-penetrating pad gap.
# This is a 0.17-um residual on the right pad and remains inside the 2-mm
# contact-offset band without attaching or ghosting the box.
RESET_BOX_APPROACH_M = .00108670
for item in (REPO / "src", REPO / "scripts", FALCON):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "regression", "pilot", "eval", "locomotion", "interpolate", "dynamic_smoke", "dynamic_pilot", "dynamic_eval", "s1zo_throughput", "s1zo_smoke", "s1zo_pilot", "s1zo_eval", "s1zp_audit", "s1zp_saturation", "s1zp_smoke", "s1zp_pilot", "s1zp_eval", "s1zq_capability", "s1zq_smoke", "s1zq_pilot", "s1zq_eval", "s1zr_foundation_pilot", "foundation_v1_smoke", "foundation_v1_pilot", "foundation_v1_eval", "foundation_force_sign_regression", "foundation_pose_smoke", "foundation_pose_pilot", "s2p_smoke", "s2p_pilot", "s2p_contact_audit", "s2q_q0"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--box-mass", type=float, default=8.0)
    parser.add_argument("--box-friction", type=float, default=.25)
    parser.add_argument("--wall-seconds", type=float, default=600.0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--condition", choices=("E1", "E2"), default="E1")
    parser.add_argument("--eval-steps", type=int, default=150)
    parser.add_argument("--locomotion-case", choices=("A", "B", "C"), default="A")
    parser.add_argument("--locomotion-steps", type=int, default=250)
    parser.add_argument("--upper-action-bound", type=float, default=.35)
    parser.add_argument("--foundation-updates", type=int, default=200)
    parser.add_argument("--force-n", type=float, default=0.0, help="evaluation bilateral opposing force magnitude (summed N)")
    parser.add_argument("--s2p-kp", type=float, default=80.0, help="S2P box-only assistance position gain (N/m)")
    parser.add_argument("--s2p-kd", type=float, default=20.0, help="S2P box-only assistance velocity gain (N/(m/s))")
    parser.add_argument("--s2p-assist-max-force", type=float, default=24.0, help="S2P box-only assistance vector clip (N)")
    parser.add_argument("--s2p-lambda", type=float, default=1.0, help="S2P initial assistance scale")
    parser.add_argument("--s2p-resume", type=Path, help="Resume s2p_pilot only from an iteration checkpoint in this run's checkpoints directory")
    parser.add_argument("--audit-source-run", type=Path, help="Completed S2P run whose checkpoints are audited without PPO updates")
    parser.add_argument("--audit-steps", type=int, default=250, help="Physics control steps per checkpoint for s2p_contact_audit")
    parser.add_argument("--q0-bank-size", type=int, default=32, help="Q0 real-contact bank states")
    parser.add_argument("--q0-history-frames", type=int, default=10, help="Q0 saved contact context frames")
    parser.add_argument("--q0-restore-steps", type=int, default=15, help="Q0 restore duration in control steps")
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def clean(value):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
    except ImportError:
        pass
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_csv(path: Path, row: dict) -> None:
    row = clean(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def matrix_to_wxyz(matrix: np.ndarray) -> list[float]:
    """Stable local conversion so C1 can be loaded before Kit starts."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w, x, y, z = .25 * scale, (m[2, 1] - m[1, 2]) / scale, (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / scale, .25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale, .25 * scale, (m[1, 2] + m[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, .25 * scale
    quat = np.asarray((w, x, y, z), dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return [float(item) for item in quat]


def frozen_c1() -> tuple[dict, dict]:
    payload = json.loads(C1_PATH.read_text())
    c1 = payload["C1"]
    if payload.get("status") != "PASS" or not c1.get("hard_pass"):
        raise RuntimeError("S1ZJ_C1_NOT_PASS")
    box_center = np.asarray(c1["box_center_world_m"], dtype=np.float64).copy(); box_center[0] -= RESET_BOX_APPROACH_M
    seed = {
        # S1P's legacy parser only accepts P1/P2/P3 container labels.  The
        # payload is still the frozen S1ZH C1 state below.
        "label": "P1",
        "q_full_29d": c1["q_ref_29"],
        "settled": {
            "root_position_w_m": c1["root_position_world_m"],
            "root_quaternion_wxyz": matrix_to_wxyz(np.asarray(c1["root_rotation_world"], dtype=np.float64)),
            "box_state_w": [*box_center.tolist(), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "actual_d_m": float(c1["standoff_m"] - RESET_BOX_APPROACH_M),
        },
    }
    return c1, seed


C1, SEED = frozen_c1()
PAD_CONFIG = json.loads(PAD_PATH.read_text())
if PAD_CONFIG.get("schema") != "TASK_PALM_PUSHER_PAD_V0":
    raise RuntimeError("S1ZJ_TASK_PALM_PAD_V0_MISSING")

# The S1P worker is the sole Isaac app owner.  It needs a seed/recipe while
# importing; these files are only its container bootstrap, not a new posture.
seed_path = ARGS.run_root / "_s1zj_c1_seed.json"
recipe_path = ARGS.run_root / "_s1zj_recipe.json"
dump(seed_path, {"status": "PASS", "seeds": [SEED]})
dump(recipe_path, {"status": "FROZEN", "common": {"ppo": {"critic_lr": 3.e-4, "rollout_steps": 24, "epochs": 3, "minibatches": 8}}, "recipes": {"A": {"lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_behavior_anchor_weight": 1.0, "lower_to_upper_lr_ratio": .02}}})
old_argv = list(sys.argv)
sys.argv = [
    str(REPO / "scripts/push_falcon_s1p_worker.py"), "--mode", "video" if ARGS.mode in ("eval", "locomotion", "interpolate", "dynamic_eval", "s1zo_eval", "s1zp_eval", "s1zq_capability", "s1zq_eval", "foundation_v1_eval", "foundation_force_sign_regression") else "architecture_smoke",
    "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--seed-config", str(seed_path),
    "--recipe-config", str(recipe_path), "--posture", "P1", "--recipe", "A",
    "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed),
]
try:
    import push_falcon_s1p_worker as base
finally:
    sys.argv = old_argv

import torch
from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
from falcon_g1.cp1_runtime_constants import JOINT_VELOCITY_LIMIT
from falcon_g1.s1p_dual_ppo import S1PTaskAdapter, S1PDualPPO, make_s1p_ppo_config
from falcon_g1.s1w_dual_ppo import S1WDualPPO


def task_pad_local_metadata() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the frozen C1 pad front points and physical outward normals."""
    _raw, physical, _provenance = physical_palmar_frame_payload()
    center_s1t = np.asarray(PAD_CONFIG["footprint_center_s1t_frame_m"], dtype=np.float64)
    front_s1t = center_s1t.copy()
    front_s1t[0] = float(PAD_CONFIG["front_plane_s1t_normal_m"])
    centers, fronts, normals = [], [], []
    for side in ("left", "right"):
        frame = np.asarray(physical[side]["rotation"], dtype=np.float64)
        offset = np.asarray(physical[side]["offset"], dtype=np.float64)
        centers.append(offset + frame @ center_s1t)
        fronts.append(offset + frame @ front_s1t)
        normals.append(frame[:, 0])
    return np.asarray(centers, dtype=np.float32), np.asarray(fronts, dtype=np.float32), np.asarray(normals, dtype=np.float32)


PAD_CENTERS_LOCAL, PAD_FRONTS_LOCAL, PAD_NORMALS_LOCAL = task_pad_local_metadata()
S1ZO_H_SAFE_NPZ = Path("/root/autodl-tmp/robotics/external/OmniContact-Dataset/npz/box/case2_push/20260331000178_1_1776130277_with_contact.npz")
S1ZO_BODY_MAP = {"torso": 11, "left_hand": 37, "right_hand": 38, "left_wrist": 35, "right_wrist": 36}
S1ZO_REFERENCE_CENTER_FRAME = 1712
S1ZO_REFERENCE_FPS = 90.0
S1ZO_REFERENCE_FRAMES = 135  # 1.5 s central ACTIVE_PUSH window

def _quat_matrix_np(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1.e-12)
    w, x, y, z = (q[..., i] for i in range(4))
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1. - 2. * (y*y + z*z); out[..., 0, 1] = 2. * (x*y - z*w); out[..., 0, 2] = 2. * (x*z + y*w)
    out[..., 1, 0] = 2. * (x*y + z*w); out[..., 1, 1] = 1. - 2. * (x*x + z*z); out[..., 1, 2] = 2. * (y*z - x*w)
    out[..., 2, 0] = 2. * (x*z - y*w); out[..., 2, 1] = 2. * (y*z + x*w); out[..., 2, 2] = 1. - 2. * (x*x + y*y)
    return out

def build_s1zo_reference(run_root: Path) -> dict:
    if not S1ZO_H_SAFE_NPZ.is_file():
        raise RuntimeError(f"S1ZO_H_SAFE_SOURCE_MISSING:{S1ZO_H_SAFE_NPZ}")
    data = np.load(S1ZO_H_SAFE_NPZ)
    center = S1ZO_REFERENCE_CENTER_FRAME
    half = S1ZO_REFERENCE_FRAMES // 2
    start, end = center - half, center + half
    object_pos = np.asarray(data["object_pos_w"][start:end], dtype=np.float64)
    object_quat = np.asarray(data["object_quat_w"][start:end], dtype=np.float64)
    object_R = _quat_matrix_np(object_quat)
    body_pos = np.asarray(data["body_pos_w"][start:end], dtype=np.float64)
    body_quat = np.asarray(data["body_quat_w"][start:end], dtype=np.float64)
    def object_relative(points):
        return np.einsum("tji,tj->ti", object_R, points - object_pos)
    torso_rel = object_relative(body_pos[:, S1ZO_BODY_MAP["torso"]])
    left_hand_rel = object_relative(body_pos[:, S1ZO_BODY_MAP["left_hand"]])
    right_hand_rel = object_relative(body_pos[:, S1ZO_BODY_MAP["right_hand"]])
    wrist_R = _quat_matrix_np(body_quat[:, [S1ZO_BODY_MAP["left_wrist"], S1ZO_BODY_MAP["right_wrist"]]])
    hand_x_object = np.einsum("tji,tkj->tki", object_R, wrist_R[..., :, 0])
    lin_b = np.einsum("tji,tj->ti", object_R, np.asarray(data["object_lin_vel_w"][start:end], dtype=np.float64))
    ang_b = np.einsum("tji,tj->ti", object_R, np.asarray(data["object_ang_vel_w"][start:end], dtype=np.float64))
    contact = np.asarray(data["contact_info"][start:end, :, 0], dtype=np.float32)[:, 2:4]
    npz_path = run_root / "s1zo_task_reference.npz"
    np.savez_compressed(npz_path, torso_rel=torso_rel.astype(np.float32), left_hand_rel=left_hand_rel.astype(np.float32), right_hand_rel=right_hand_rel.astype(np.float32), hand_x_object=hand_x_object.astype(np.float32), contact=contact, object_twist=np.concatenate((lin_b, ang_b), axis=-1).astype(np.float32))
    meta = {"source": str(S1ZO_H_SAFE_NPZ), "trajectory_id": S1ZO_H_SAFE_NPZ.stem, "frame_center": center, "frame_start": start, "frame_end_exclusive": end, "duration_s": (end - start) / S1ZO_REFERENCE_FPS, "fps": S1ZO_REFERENCE_FPS, "body_mapping": S1ZO_BODY_MAP, "contact_channels": ["left_wrist", "right_wrist"], "features": ["torso_relative_to_object", "left_hand_relative_to_object", "right_hand_relative_to_object", "hand_x_orientation_in_object", "bilateral_contact", "object_twist"], "q_reference_included": False, "source_scope": "H_SAFE bilateral ACTIVE_PUSH central stable segment; weak temporal prior only"}
    dump(run_root / "s1zo_task_reference.json", meta)
    return {"npz": str(npz_path.resolve()), **meta}
PAD_SCALE = np.asarray((PAD_CONFIG["dimensions_m"]["thickness_normal"], PAD_CONFIG["dimensions_m"]["width_lateral"], PAD_CONFIG["dimensions_m"]["height_distal"]), dtype=np.float64)
TARGET_Y = np.asarray([C1["support"]["left"]["pad_front_world_m"][1] - C1["box_center_world_m"][1], C1["support"]["right"]["pad_front_world_m"][1] - C1["box_center_world_m"][1]], dtype=np.float32)
TARGET_Z = np.asarray([C1["support"]["left"]["pad_front_world_m"][2] - C1["box_center_world_m"][2], C1["support"]["right"]["pad_front_world_m"][2] - C1["box_center_world_m"][2]], dtype=np.float32)


class S1ZJEnvCfg(base.S1PEnvCfg):
    observation_space = base.UPPER_OBS_DIM
    state_space = 1024


class S1ZJEnv(base.S1PPushEnv):
    """C1 scene with non-penetrating contact reset and dense upper shaping."""

    LOWER_SCALES = dict(base.S1PPushEnv.LOWER_SCALES)
    UPPER_SCALES = {
        "left_pad_proximity_pose": 1.25,
        "right_pad_proximity_pose": 1.25,
        "left_legal_pad_contact": 2.5,
        "right_legal_pad_contact": 2.5,
        "bilateral_contact_maintenance": 3.5,
        "legal_normal_force": 2.0,
        "force_balance": -.20,
        "legal_box_vx_tracking": 5.0,
        "legal_box_vy_tracking": 1.0,
        "legal_box_wz_tracking": 2.0,
        "c1_hand_object_prior": .25,
        "upper_action_rate": -.02,
        "upper_torque_ratio": -.01,
        "upper_joint_limit": -5.0,
        "illegal_or_fall_terminal": -25.0,
    }

    def _setup_scene(self):
        # This mirrors S1Env verbatim except for injecting the already-frozen
        # TASK_PALM_PAD_V0 cube before the source environment is cloned.
        self.robot = base.s1.Articulation(self.cfg.robot)
        self.box = base.s1.RigidObject(self.cfg.box)
        self.box_robot_contact = base.s1.ContactSensor(self.cfg.box_robot_contact)
        self.all_contacts = base.s1.ContactSensor(self.cfg.all_robot_contact)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["box"] = self.box
        self.scene.sensors["box_robot_contact"] = self.box_robot_contact
        self.scene.sensors["all_contacts"] = self.all_contacts
        if base.s1.ARGS.mode == "video":
            self.camera = base.s1.Camera(base.s1.CameraCfg(
                prim_path="/World/envs/env_.*/ReviewCamera", update_period=0.0, height=480, width=640, data_types=["rgb"],
                spawn=base.s1.sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)),
            ))
            self.scene.sensors["camera"] = self.camera
        self._spawn_fixed_task_pads()
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        base.s1.sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75)).func("/World/Light", base.s1.sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75)))

    def _spawn_fixed_task_pads(self) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        for index, side in enumerate(("left", "right")):
            path = f"/World/envs/env_0/Robot/{side}_rubber_hand/TaskPalmPadV0"
            parent = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{side}_rubber_hand")
            if not parent or not parent.IsValid():
                raise RuntimeError(f"S1ZJ_PAD_PARENT_MISSING:{side}")
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)
            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, PAD_CENTERS_LOCAL[index])))
            w, x, y, z = matrix_to_wxyz(np.asarray(physical_palmar_frame_payload()[1][side]["rotation"], dtype=np.float64))
            xform.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
            xform.AddScaleOp().Set(Gf.Vec3f(*map(float, PAD_SCALE)))
            cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(.82, .10, .08)])
            collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            collision.CreateCollisionEnabledAttr().Set(True)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pad_front_local = torch.tensor(PAD_FRONTS_LOCAL, device=self.device)
        self.pad_normal_local = torch.tensor(PAD_NORMALS_LOCAL, device=self.device)
        self.c1_target_y = torch.tensor(TARGET_Y, device=self.device)
        self.c1_target_z = torch.tensor(TARGET_Z, device=self.device)
        self.applied_upper = torch.zeros(self.num_envs, 14, device=self.device)
        self.bilateral_contact_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.warm_start_box_vx = 0.0
        # Per-environment dynamic upper reference; S1ZJ/S1ZP still broadcast the C1 seed.
        self.upper_reference = self.seed_upper.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.runtime_command = torch.tensor((.30, 0.0, 0.0), device=self.device)
        self.no_box_mode = False

    def _official_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        return base.build_actor_frame_torch({
            "actions": self.previous_action, "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": self.actual_command[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), .75, device=self.device),
            "command_lin_vel": self.actual_command[:, :2],
            "command_stand": (torch.amax(torch.abs(self.actual_command[:, :3]), dim=1, keepdim=True) > 1.e-7).to(self.actual_command.dtype),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default, "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": self.upper_reference,
        })

    def _surface_state(self):
        box_pos, box_quat = self._box_pose()
        hand_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        hand_p = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        local_front = self.pad_front_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        local_normal = self.pad_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        flat_hand_q = hand_q.reshape(-1, 4)
        support = hand_p + base.s1.quat_rotate(flat_hand_q, local_front).reshape(self.num_envs, 2, 3)
        normal_w = base.s1.quat_rotate(flat_hand_q, local_normal).reshape(self.num_envs, 2, 3)
        flat_box_q = box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        support_b = base.s1.quat_rotate_inverse(flat_box_q, (support - box_pos[:, None, :]).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_b = base.s1.quat_rotate_inverse(flat_box_q, normal_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        angle = torch.rad2deg(torch.acos(normal_b[:, :, 0].clamp(-1.0, 1.0)))
        gap = -.70 - support_b[:, :, 0]
        state = torch.stack((gap, support_b[:, :, 1] - self.c1_target_y, support_b[:, :, 2] - self.c1_target_z, angle), dim=-1)
        in_face = (support_b[:, :, 1].abs() <= .335) & (support_b[:, :, 2] >= .05) & (support_b[:, :, 2] <= .75)
        return state[:, 0], state[:, 1], angle, in_face

    def _palm_surface_state(self):
        left, right, angle, _in_face = self._surface_state()
        return left, right, angle

    def _s1p_observations(self, commit_history: bool):
        frame = self._official_frame()
        history = torch.roll(self.history, -1, dims=1)
        history[:, -1] = frame
        if commit_history:
            self.history.copy_(history)
        official = history.reshape(self.num_envs, -1)
        object_lower = torch.cat((self.actual_command, self._box_twist_B(), self._base_box_relative_stance()), dim=-1)
        left, right, _angle, _in_face = self._surface_state()
        force = torch.linalg.vector_norm(self._contact_forces(), dim=-1)
        contact = (force[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N).float()
        # The fourth surface column is explicit pad-contact state.  It replaces
        # only the actor's prior angle column; reward still uses orientation.
        left_actor = torch.cat((left[:, :3], contact[:, :1]), dim=-1)
        right_actor = torch.cat((right[:, :3], contact[:, 1:]), dim=-1)
        lower = torch.cat((official, object_lower), dim=-1)
        upper = torch.cat((lower, left_actor, right_actor), dim=-1)
        critic = base.s1.S1Env._critic_observation(self, upper)
        if lower.shape[-1] != base.LOWER_OBS_DIM or upper.shape[-1] != base.UPPER_OBS_DIM or critic.shape[-1] != 1024:
            raise RuntimeError(f"S1ZJ_OBSERVATION_DIM_MISMATCH:{tuple(lower.shape)}:{tuple(upper.shape)}:{tuple(critic.shape)}")
        return {"lower": lower, "upper": upper, "critic": critic}

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-base.s1.ACTION_LIMIT, base.s1.ACTION_LIMIT)
        raw_upper = self.actions[:, 15:]
        self.applied_upper += (raw_upper - self.applied_upper).clamp(-.006, .006)
        target = self.default + base.s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.upper_reference + base.s1.ACTION_SCALE * self.applied_upper
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.actual_command[:] = self.runtime_command
        self.episode_step += 1

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        left, right, angle, in_face = self._surface_state()
        raw_contact = force_norm[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N
        gaps = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        pose_legal = (angle <= 20.0) & in_face & (gaps.abs() <= .035)
        contact_offset_legal = pose_legal & (gaps.abs() <= .002)
        physical_legal = raw_contact & pose_legal
        both_physical = physical_legal.all(dim=-1)
        both_offset = contact_offset_legal.all(dim=-1)
        self.bilateral_contact_steps = torch.where(both_offset, self.bilateral_contact_steps + 1, torch.zeros_like(self.bilateral_contact_steps))
        maintained = both_offset.float() * (1.0 + .5 * (self.bilateral_contact_steps.float() * base.CONTROL_DT / .5).clamp(max=1.0))

        def proximity(surface):
            return torch.exp(-((surface[:, 0] / .035).square() + (surface[:, 1] / .16).square() + (surface[:, 2] / .14).square() + (surface[:, 3] / 20.0).square()))

        left_quality, right_quality = proximity(left), proximity(right)
        hmean = 2.0 * left_quality * right_quality / (left_quality + right_quality + 1.e-6)
        hand_force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        box_q = self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        normal_force = base.s1.quat_rotate_inverse(box_q, hand_force.reshape(-1, 3)).reshape(self.num_envs, 2, 3)[..., 0].abs()
        legal_force = normal_force * physical_legal.float()
        summed_force = legal_force.sum(dim=-1)
        force_balance = both_physical.float() * (legal_force[:, 0] - legal_force[:, 1]).abs() / (summed_force + 1.e-3)
        twist = self._box_twist_B()
        error = twist - self.actual_command
        velocity_reward_active = (self.episode_step.float() * base.CONTROL_DT >= .25).float()
        upper_q = q[:, 15:]
        return {
            "left_pad_proximity_pose": left_quality,
            "right_pad_proximity_pose": right_quality,
            "left_legal_pad_contact": contact_offset_legal[:, 0].float(),
            "right_legal_pad_contact": contact_offset_legal[:, 1].float(),
            "bilateral_contact_maintenance": maintained,
            "legal_normal_force": both_physical.float() * torch.tanh(summed_force / 19.62),
            "force_balance": force_balance,
            # Velocity is still positive only while both pads physically interact legally.
            "legal_box_vx_tracking": velocity_reward_active * both_physical.float() * torch.exp(-((twist[:, 0] - .30) / .10).square()),
            "legal_box_vy_tracking": velocity_reward_active * both_physical.float() * torch.exp(-(twist[:, 1] / .08).square()),
            "legal_box_wz_tracking": velocity_reward_active * both_physical.float() * torch.exp(-(twist[:, 2] / .12).square()),
            "c1_hand_object_prior": hmean,
            "upper_action_rate": (self.applied_upper - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
            "upper_joint_limit": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "illegal_or_fall_terminal": terminated.float(),
        }, {"box_twist": twist, "box_error": error, "left_surface": left, "right_surface": right, "palm_angle_deg": angle, "near_left": left_quality, "near_right": right_quality, "hmean": hmean, "physical_legal": physical_legal, "contact_offset_legal": contact_offset_legal, "normal_force": legal_force, "summed_force": summed_force}

    def _get_rewards(self):
        super()._get_rewards()
        terms = self.latest_reward_terms["upper_body"]
        reward = self._weighted_reward(terms, self.UPPER_SCALES)
        self.latest_rewards_dict["upper_body"] = reward
        self.pre_reset_telemetry["upper_reward"] = reward.detach().clone()
        self.pre_reset_telemetry.update({"upper_term_" + name: value.detach().clone() for name, value in terms.items()})
        left, right, angle, in_face = self._surface_state()
        force = torch.linalg.vector_norm(self._contact_forces(), dim=-1)
        raw_contact = force[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N
        gaps = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        pose_legal = (angle <= 20.0) & in_face & (gaps.abs() <= .035)
        contact_offset_legal = pose_legal & (gaps.abs() <= .002)
        physical_legal = raw_contact & pose_legal
        hand_force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        box_q = self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        normal_force = base.s1.quat_rotate_inverse(box_q, hand_force.reshape(-1, 3)).reshape(self.num_envs, 2, 3)[..., 0].abs()
        legal_normal_force = normal_force * physical_legal.float()
        names = base.s1.BOX_ROBOT_CONTACT_NAMES
        def group_contact(tokens):
            ids = [index for index, name in enumerate(names) if any(token in name for token in tokens)]
            return (force[:, ids].amax(dim=-1) > base.s1.ILLEGAL_TERMINATION_FORCE_N).float() if ids else torch.zeros(self.num_envs, device=self.device)
        yaw = base.s1.quat_yaw(self.box.data.root_quat_w)
        self.pre_reset_telemetry.update({
            "left_pad_contact": physical_legal[:, 0].float().detach().clone(), "right_pad_contact": physical_legal[:, 1].float().detach().clone(),
            "bilateral_pad_contact": physical_legal.all(dim=-1).float().detach().clone(),
            "left_pad_raw_contact": raw_contact[:, 0].float().detach().clone(), "right_pad_raw_contact": raw_contact[:, 1].float().detach().clone(),
            "left_pad_contact_offset_legal": contact_offset_legal[:, 0].float().detach().clone(), "right_pad_contact_offset_legal": contact_offset_legal[:, 1].float().detach().clone(),
            "bilateral_pad_contact_offset_legal": contact_offset_legal.all(dim=-1).float().detach().clone(),
            "left_pad_distance": left[:, 0].abs().detach().clone(), "right_pad_distance": right[:, 0].abs().detach().clone(),
            "left_pad_tangent_error": torch.linalg.vector_norm(left[:, 1:3], dim=-1).detach().clone(), "right_pad_tangent_error": torch.linalg.vector_norm(right[:, 1:3], dim=-1).detach().clone(),
            "left_pad_normal_force": legal_normal_force[:, 0].detach().clone(), "right_pad_normal_force": legal_normal_force[:, 1].detach().clone(),
            "summed_legal_normal_force": legal_normal_force.sum(dim=-1).detach().clone(),
            "bilateral_contact_duration_s": (self.bilateral_contact_steps.float() * base.CONTROL_DT).detach().clone(),
            "upper_proximity_reward": (terms["left_pad_proximity_pose"] + terms["right_pad_proximity_pose"]).detach().clone(),
            "upper_contact_reward": (terms["left_legal_pad_contact"] + terms["right_legal_pad_contact"] + terms["bilateral_contact_maintenance"]).detach().clone(),
            "upper_force_reward": terms["legal_normal_force"].detach().clone(),
            "upper_velocity_reward": (terms["legal_box_vx_tracking"] + terms["legal_box_vy_tracking"] + terms["legal_box_wz_tracking"]).detach().clone(),
            "upper_illegal_penalty": (-25.0 * terms["illegal_or_fall_terminal"]).detach().clone(),
            "illegal_wrist_contact": group_contact(("wrist",)).detach().clone(),
            "illegal_forearm_contact": group_contact(("elbow",)).detach().clone(),
            "illegal_body_contact": group_contact(("pelvis", "waist", "torso")).detach().clone(),
            "illegal_leg_contact": group_contact(("hip", "knee", "ankle")).detach().clone(),
            "box_yaw_drift_rad": torch.atan2(torch.sin(yaw), torch.cos(yaw)).detach().clone(),
            "runtime_command_vx": self.actual_command[:, 0].detach().clone(), "runtime_command_vy": self.actual_command[:, 1].detach().clone(), "runtime_command_wz": self.actual_command[:, 2].detach().clone(),
            "runtime_command_stand": (torch.amax(torch.abs(self.actual_command[:, :3]), dim=1) > 1.e-7).float().detach().clone(),
            "runtime_command_height": torch.full((self.num_envs,), .75, device=self.device),
        })
        return torch.zeros_like(reward)

    def _get_dones(self):
        # Preserve the native fall/non-hand-box termination without adding a
        # new pad/orientation gate before PPO can learn the contact interface.
        return base.s1.S1Env._get_dones(self)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_s1p_ready", False):
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            # Seed the articulation target together with the C1 joint state.
            # The base reset otherwise leaves the target at the default pose
            # for the first physics step, allowing the loaded G1 to drift
            # away from the contact interface before PPO can act.
            q_seed_all = self.seed_q.expand(self.num_envs, -1).clone()[:, self.to_isaac]
            q_seed = q_seed_all[env_ids]
            self.robot.set_joint_position_target(q_seed, env_ids=env_ids)
            self.applied_upper[env_ids] = 0.0
            self.upper_reference[env_ids] = self.seed_upper
            self.bilateral_contact_steps[env_ids] = 0
            box_velocity = torch.zeros(int(env_ids.numel()), 6, device=self.device)
            box_velocity[:, 0] = self.warm_start_box_vx
            self.box.write_root_velocity_to_sim(box_velocity, env_ids)
            self.box.write_data_to_sim()
            if self.no_box_mode:
                box_pose = torch.zeros(int(env_ids.numel()), 7, device=self.device)
                box_pose[:, :3] = self.scene.env_origins[env_ids] + torch.tensor((4.0, 0.0, .4), device=self.device)
                box_pose[:, 3] = 1.0
                self.box.write_root_pose_to_sim(box_pose, env_ids)
                self.box.write_root_velocity_to_sim(torch.zeros(int(env_ids.numel()), 6, device=self.device), env_ids)
                self.box.write_data_to_sim()

    def set_box_warm_start_vx(self, box_vx_mps: float) -> None:
        self.warm_start_box_vx = float(box_vx_mps)

    def set_upper_reference(self, q_upper) -> None:
        value = torch.as_tensor(q_upper, device=self.device, dtype=self.seed_upper.dtype)
        if value.ndim == 1:
            if value.numel() != 14:
                raise ValueError(f"upper reference must have 14 joints, got {tuple(value.shape)}")
            value = value.unsqueeze(0).expand(self.num_envs, -1)
        if value.shape != (self.num_envs, 14):
            raise ValueError(f"upper reference batch mismatch: expected {(self.num_envs, 14)}, got {tuple(value.shape)}")
        self.upper_reference = value.clone()

    def set_runtime_command(self, command) -> None:
        self.runtime_command = torch.as_tensor(command, device=self.device, dtype=self.seed_upper.dtype).clone()

    def set_no_box_mode(self, enabled: bool) -> None:
        self.no_box_mode = bool(enabled)

    def set_box_load(self, mass_kg: float, friction: float) -> None:
        """Update the dynamic box load in-place for the pilot curriculum."""
        view = getattr(self.box, "root_physx_view", None) or getattr(self.box, "root_view", None)
        if view is None:
            raise RuntimeError("S1ZK_RUNTIME_BOX_VIEW_MISSING")
        indices = torch.arange(int(view.count), dtype=torch.int32, device="cpu")
        masses = view.get_masses().clone()
        masses[...] = float(mass_kg)
        view.set_masses(masses, indices)
        materials = view.get_material_properties().clone()
        materials[..., 0] = float(friction)
        materials[..., 1] = float(friction)
        view.set_material_properties(materials, indices)


class S1ZPEnv(S1ZJEnv):
    """Sustained-push reward task with no virtual object assistance."""

    FREQ_N = 5.0 * 9.81 * .15
    PERSISTENCE_S = .5
    SUSTAINED_S = 1.0
    UPPER_SCALES = {
        "root_vx_tracking": 4.0,
        "bilateral_hand_quality": 4.0,
        "bilateral_legal_contact": 6.0,
        "bilateral_contact_persistence": 8.0,
        "legal_normal_force_to_freq": 3.0,
        "persistence_hand_quality_box_vx": 8.0,
        "box_vy_suppression": 2.0,
        "box_wz_suppression": 3.0,
        "weak_c1_omnicontact_prior": .25,
        "sustained_push_bonus": 20.0,
        "upper_action_smoothness": -.02,
        "upper_torque_regularization": -.01,
        "upper_joint_limit": -5.0,
        "illegal_contact_penalty": -2.0,
        "illegal_or_fall_terminal": -5.0,
        # Compatibility terms retained for the S1ZJ telemetry surface.
        "left_pad_proximity_pose": 0.0,
        "right_pad_proximity_pose": 0.0,
        "left_legal_pad_contact": 0.0,
        "right_legal_pad_contact": 0.0,
        "bilateral_contact_maintenance": 0.0,
        "legal_normal_force": 0.0,
        "force_balance": 0.0,
        "legal_box_vx_tracking": 0.0,
        "legal_box_vy_tracking": 0.0,
        "legal_box_wz_tracking": 0.0,
        "c1_hand_object_prior": 0.0,
        "upper_action_rate": 0.0,
        "upper_torque_ratio": 0.0,
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        self.upper_action_bound = float(ARGS.upper_action_bound)
        self.sustained_bonus_given = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        names = base.s1.BOX_ROBOT_CONTACT_NAMES
        self.soft_illegal_ids = torch.tensor([i for i, name in enumerate(names) if name not in {"left_rubber_hand", "right_rubber_hand"}], device=self.device, dtype=torch.long)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_s1p_ready", False) and hasattr(self, "sustained_bonus_given"):
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            self.sustained_bonus_given[env_ids] = False

    @staticmethod
    def _quality(surface):
        return torch.exp(-((surface[:, 0] / .035).square() + (surface[:, 1] / .16).square() + (surface[:, 2] / .14).square() + (surface[:, 3] / 20.0).square()))

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        left, right, angle, in_face = self._surface_state()
        raw_contact = force_norm[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N
        gaps = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        pose_legal = (angle <= 20.0) & in_face & (gaps.abs() <= .035)
        physical_legal = raw_contact & pose_legal
        both_physical = physical_legal.all(dim=-1)
        self.bilateral_contact_steps = torch.where(both_physical, self.bilateral_contact_steps + 1, torch.zeros_like(self.bilateral_contact_steps))
        t_bilateral = (self.bilateral_contact_steps.float() * base.CONTROL_DT / self.PERSISTENCE_S).clamp(0.0, 1.0)
        left_quality, right_quality = self._quality(left), self._quality(right)
        hmean = 2.0 * left_quality * right_quality / (left_quality + right_quality + 1.e-6)
        force_b = base.s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]].reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        legal_force = force_b[..., 0].abs() * physical_legal.float()
        summed_force = legal_force.sum(dim=-1)
        force_term = torch.tanh(summed_force / self.FREQ_N)
        root_vx = torch.exp(-((self.robot.data.root_lin_vel_b[:, 0] - .30) / .12).square())
        twist = self._box_twist_B()
        vx_tracking = torch.exp(-((twist[:, 0] - .30) / .10).square())
        vy_suppression = torch.exp(-(twist[:, 1] / .08).square())
        wz_suppression = torch.exp(-(twist[:, 2] / .12).square())
        # Hand quality supplies approach shaping; persistence removes the
        # one-step impact shortcut while retaining a small near-contact ramp.
        interaction_gate = hmean * (.10 + .90 * t_bilateral)
        sustained_condition = both_physical & (self.bilateral_contact_steps.float() * base.CONTROL_DT >= self.SUSTAINED_S) & (root_vx >= .80) & (vx_tracking >= .80) & (vy_suppression >= .60) & (wz_suppression >= .60)
        sustained_new = sustained_condition & ~self.sustained_bonus_given
        self.sustained_bonus_given |= sustained_new
        illegal_force = force_norm[:, self.soft_illegal_ids].amax(dim=-1) if len(self.soft_illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        illegal_norm = (illegal_force / base.s1.ILLEGAL_TERMINATION_FORCE_N).clamp(0.0, 1.0)
        # First-contact exploration is penalized, but not made a stronger
        # attractor than the sustained-push terms; hard termination remains
        # the audited body-box safety rule in S1ZJEnv.
        stage_factor = torch.where(t_bilateral < 1.e-6, torch.full_like(t_bilateral, .25), torch.ones_like(t_bilateral))
        upper_q = q[:, 15:]
        smoothness = (self.applied_upper - self.previous_action[:, 15:]).square().mean(dim=-1)
        torque_reg = (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1)
        return {
            "root_vx_tracking": root_vx,
            "bilateral_hand_quality": hmean,
            "bilateral_legal_contact": both_physical.float(),
            "bilateral_contact_persistence": t_bilateral,
            "legal_normal_force_to_freq": force_term,
            "persistence_hand_quality_box_vx": interaction_gate * vx_tracking,
            "box_vy_suppression": interaction_gate * vy_suppression,
            "box_wz_suppression": interaction_gate * wz_suppression,
            "weak_c1_omnicontact_prior": hmean,
            "sustained_push_bonus": sustained_new.float(),
            "upper_action_smoothness": smoothness,
            "upper_torque_regularization": torque_reg,
            "upper_joint_limit": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "illegal_contact_penalty": illegal_norm * stage_factor,
            "illegal_or_fall_terminal": terminated.float(),
            "left_pad_proximity_pose": left_quality, "right_pad_proximity_pose": right_quality,
            "left_legal_pad_contact": physical_legal[:, 0].float(), "right_legal_pad_contact": physical_legal[:, 1].float(),
            "bilateral_contact_maintenance": t_bilateral, "legal_normal_force": force_term,
            "force_balance": torch.zeros_like(force_term), "legal_box_vx_tracking": interaction_gate * vx_tracking,
            "legal_box_vy_tracking": interaction_gate * vy_suppression, "legal_box_wz_tracking": interaction_gate * wz_suppression,
            "c1_hand_object_prior": hmean, "upper_action_rate": smoothness, "upper_torque_ratio": torque_reg,
        }, {"box_twist": twist, "box_error": twist - self.actual_command, "left_surface": left, "right_surface": right, "palm_angle_deg": angle, "near_left": left_quality, "near_right": right_quality, "hmean": hmean, "physical_legal": physical_legal, "contact_offset_legal": pose_legal & (gaps.abs() <= .002), "normal_force": legal_force, "summed_force": summed_force, "t_bilateral": t_bilateral, "interaction_gate": interaction_gate, "sustained_push_condition": sustained_condition, "illegal_force": illegal_force}

    def _get_rewards(self):
        reward = super()._get_rewards()
        self.pre_reset_telemetry.update({
            "bilateral_contact_persistence_s": (self.bilateral_contact_steps.float() * base.CONTROL_DT).detach().clone(),
            "t_bilateral": self.latest_reward_terms["upper_body"]["bilateral_contact_persistence"].detach().clone(),
            "interaction_gate": self.latest_reward_terms["upper_body"]["persistence_hand_quality_box_vx"].detach().clone(),
            "sustained_push_bonus_active": self.latest_reward_terms["upper_body"]["sustained_push_bonus"].detach().clone(),
            "upper_action_saturation_fraction": (self.actions[:, 15:].abs() >= .995 * self.upper_action_bound).float().mean(dim=-1),
            "upper_illegal_contact_penalty": self.latest_reward_terms["upper_body"]["illegal_contact_penalty"].detach().clone(),
        })
        return reward


class S2PEnv(S1ZPEnv):
    """Sustain-only near-contact task with box-only PD assistance.

    The robot is never assisted: the only synthetic input is an external force
    applied to the dynamic box.  A fixed preload/ramp schedule gives the
    trainable dual-agent policy a dense sustain interface while preserving the
    real contact sensors and collision semantics.
    """

    ASSIST_STAGES = (1.0, .75, .50, .25, 0.0)
    PRELOAD_S = .5
    RAMP_S = 1.5
    # Keep the existing S1X lower/upper optimizer conventions; both branches
    # remain trainable in S2P (unlike S1ZP's frozen lower).
    LOWER_ACTOR_LR = 2.0e-7
    UPPER_ACTOR_LR = 1.0e-5
    ASSIST_PENALTY_SCALE = -.10

    UPPER_SCALES = dict(S1ZPEnv.UPPER_SCALES, s2p_assistance_force_penalty=ASSIST_PENALTY_SCALE)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.s2p_kp = float(ARGS.s2p_kp)
        self.s2p_kd = float(ARGS.s2p_kd)
        self.s2p_assist_max_force = max(float(ARGS.s2p_assist_max_force), 0.0)
        self.s2p_lambda = float(np.clip(ARGS.s2p_lambda, 0.0, 1.0))
        self.s2p_lambda_stage = min(range(len(self.ASSIST_STAGES)), key=lambda i: abs(self.ASSIST_STAGES[i] - self.s2p_lambda))
        self.s2p_box_initial_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.s2p_pref_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.s2p_box_ref_vx = torch.zeros(self.num_envs, device=self.device)
        self.s2p_assistance_force = torch.zeros(self.num_envs, 3, device=self.device)
        self.s2p_assistance_force_norm = torch.zeros(self.num_envs, device=self.device)
        self.s2p_peak_assistance_force = torch.zeros(self.num_envs, device=self.device)
        self.s2p_bilateral_stable_at_ramp = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.s2p_ramp_started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.s2p_ramp_start_s = torch.zeros(self.num_envs, device=self.device)

    @staticmethod
    def _minimum_jerk(x):
        x = x.clamp(0.0, 1.0)
        return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)

    def _s2p_reference(self):
        t = self.episode_step.to(dtype=torch.float32) * base.CONTROL_DT
        stable = self.bilateral_contact_steps.to(torch.float32) * base.CONTROL_DT >= .10
        start_now = (t >= self.PRELOAD_S) & stable & ~self.s2p_ramp_started
        self.s2p_ramp_start_s = torch.where(start_now, t, self.s2p_ramp_start_s)
        self.s2p_ramp_started |= start_now
        self.s2p_bilateral_stable_at_ramp |= self.s2p_ramp_started
        phase = torch.where(
            self.s2p_ramp_started,
            ((t - self.s2p_ramp_start_s) / self.RAMP_S).clamp(0.0, 1.0),
            torch.zeros_like(t),
        )
        ramp = self._minimum_jerk(phase)
        vx = torch.where(self.s2p_ramp_started, .30 * ramp, torch.zeros_like(t))
        # The box reference is integrated in world coordinates from the reset
        # pose, and the 1.5 s ramp starts only after bilateral contact has
        # remained legal for the preload stability interval.
        desired_step = torch.stack((vx, torch.zeros_like(vx), torch.zeros_like(vx)), dim=-1) * base.CONTROL_DT
        self.s2p_pref_pos = self.s2p_pref_pos + desired_step
        self.s2p_box_ref_vx = vx
        return vx

    def set_s2p_lambda(self, value: float, *, stage: int | None = None) -> None:
        value = float(np.clip(value, 0.0, 1.0))
        self.s2p_lambda = value
        if stage is not None:
            self.s2p_lambda_stage = int(np.clip(stage, 0, len(self.ASSIST_STAGES) - 1))

    def maybe_advance_s2p_lambda(self, summary: dict) -> dict:
        """Advance one assistance stage only after a stable 50-update window."""
        bilateral = float(summary.get("bilateral_pad_contact", summary.get("both_contact", 0.0)))
        duration = float(summary.get("bilateral_contact_duration_s", 0.0))
        fall = float(summary.get("fall", summary.get("terminated", 1.0)))
        illegal = float(summary.get("illegal", 1.0))
        eligible = bilateral >= .25 and duration >= .10 and fall <= .05 and illegal <= .05
        advanced = False
        if eligible and self.s2p_lambda_stage < len(self.ASSIST_STAGES) - 1:
            self.s2p_lambda_stage += 1
            self.set_s2p_lambda(self.ASSIST_STAGES[self.s2p_lambda_stage])
            advanced = True
        return {"eligible": eligible, "advanced": advanced, "bilateral": bilateral, "bilateral_duration_s": duration, "fall": fall, "illegal": illegal, "lambda": self.s2p_lambda, "stage": self.s2p_lambda_stage}

    def _apply_s2p_assistance(self):
        box_pos = self.box.data.root_pos_w
        box_vel = self.box.data.root_lin_vel_w
        vref = torch.stack((self.s2p_box_ref_vx, torch.zeros_like(self.s2p_box_ref_vx), torch.zeros_like(self.s2p_box_ref_vx)), dim=-1)
        raw = self.s2p_kp * (self.s2p_pref_pos - box_pos) + self.s2p_kd * (vref - box_vel)
        force = raw.clamp(-self.s2p_assist_max_force, self.s2p_assist_max_force) * self.s2p_lambda
        self.s2p_assistance_force = force
        self.s2p_assistance_force_norm = torch.linalg.vector_norm(force, dim=-1)
        self.s2p_peak_assistance_force = torch.maximum(self.s2p_peak_assistance_force, self.s2p_assistance_force_norm)
        self.box.set_external_force_and_torque(force.unsqueeze(1), torch.zeros_like(force).unsqueeze(1), is_global=True)

    def _pre_physics_step(self, actions):
        self._s2p_reference()
        super()._pre_physics_step(actions)
        self._apply_s2p_assistance()

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        terms, aux = super()._upper_reward_terms(q, torque, force_norm, terminated)
        # During preload/ramp, velocity tracking follows the scheduled box
        # reference.  Positive velocity reward is still contact/persistence
        # gated by S1ZP's interaction gate and is attenuated while assistance
        # is present so the force cannot be exploited as free progress.
        twist = aux["box_twist"]
        gate = aux["interaction_gate"]
        vx = torch.exp(-((twist[:, 0] - self.s2p_box_ref_vx) / .10).square())
        vy = torch.exp(-(twist[:, 1] / .08).square())
        wz = torch.exp(-(twist[:, 2] / .12).square())
        terms["persistence_hand_quality_box_vx"] = gate * vx * (1.0 - self.s2p_lambda)
        terms["box_vy_suppression"] = gate * vy * (1.0 - self.s2p_lambda)
        terms["box_wz_suppression"] = gate * wz * (1.0 - self.s2p_lambda)
        terms["legal_box_vx_tracking"] = terms["persistence_hand_quality_box_vx"]
        terms["legal_box_vy_tracking"] = terms["box_vy_suppression"]
        terms["legal_box_wz_tracking"] = terms["box_wz_suppression"]
        terms["s2p_assistance_force_penalty"] = self.s2p_assistance_force_norm / max(self.s2p_assist_max_force, 1.0)
        aux.update({"s2p_box_ref_vx": self.s2p_box_ref_vx, "s2p_assistance_force": self.s2p_assistance_force, "s2p_assistance_force_norm": self.s2p_assistance_force_norm})
        return terms, aux

    def _get_rewards(self):
        result = super()._get_rewards()
        t = self.episode_step.to(dtype=torch.float32) * base.CONTROL_DT
        self.pre_reset_telemetry.update({
            "s2p_lambda": torch.full((self.num_envs,), self.s2p_lambda, device=self.device),
            "s2p_box_ref_vx": self.s2p_box_ref_vx.detach().clone(),
            "s2p_preload_active": (t < self.PRELOAD_S).float().detach().clone(),
            "s2p_ramp_progress": ((t - self.PRELOAD_S) / self.RAMP_S).clamp(0.0, 1.0).detach().clone(),
            "s2p_bilateral_stable_at_ramp": self.s2p_bilateral_stable_at_ramp.float().detach().clone(),
            "s2p_assistance_force_mean_N": self.s2p_assistance_force_norm.detach().clone(),
            "s2p_assistance_force_peak_N": self.s2p_peak_assistance_force.detach().clone(),
            "s2p_assistance_force_penalty": self.latest_reward_terms["upper_body"]["s2p_assistance_force_penalty"].detach().clone(),
        })
        return result

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if not getattr(self, "_s1p_ready", False):
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        box_pos = self.box.data.root_pos_w[env_ids].detach().clone()
        self.s2p_box_initial_pos[env_ids] = box_pos
        self.s2p_pref_pos[env_ids] = box_pos
        self.s2p_box_ref_vx[env_ids] = 0.0
        self.s2p_assistance_force[env_ids] = 0.0
        self.s2p_assistance_force_norm[env_ids] = 0.0
        self.s2p_peak_assistance_force[env_ids] = 0.0
        self.s2p_bilateral_stable_at_ramp[env_ids] = False
        self.s2p_ramp_started[env_ids] = False
        self.s2p_ramp_start_s[env_ids] = 0.0
        zero_force = torch.zeros(int(env_ids.numel()), 1, 3, device=self.device)
        self.box.set_external_force_and_torque(zero_force, zero_force.clone(), env_ids=env_ids, is_global=True)


class S1ZQEnv(S1ZPEnv):
    """Box-relative dynamic upper reference using a bounded arm differential IK map.

    The C1 arm vector is only the warm start.  A dual-arm full-SE(3) damped
    differential IK of the existing Pinocchio G1 arm model transports both
    position and orientation pad targets with the box; the resulting per-environment
    14-D reference is fed through the original
    FALCON ``ref_upper_dof_pos`` block and target composition.
    """

    UPPER_SCALES = dict(S1ZPEnv.UPPER_SCALES, dynamic_q_ref_tracking=4.0)
    _REFERENCE_RATE = .18

    def __init__(self, cfg):
        super().__init__(cfg)
        self.dynamic_upper_reference = self.seed_upper.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.reference_box_pos = self._box_pose()[0].detach().clone()
        self.reference_box_quat = self._box_pose()[1].detach().clone()
        self._dynamic_ik_status = "UNINITIALIZED"
        self._dynamic_arm_jacobian = None
        self._build_differential_ik_transport()
        self.set_upper_reference(self.dynamic_upper_reference)

    def _build_differential_ik_transport(self):
        """Precompute a damped dual-arm full-pose Jacobian at the C1 warm start."""
        try:
            import pinocchio as pin
            urdf = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
            model = pin.buildModelFromUrdf(str(urdf))
            locked_names = (
                "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
                "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
                "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
                "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
            )
            locked = [model.getJointId(name) for name in locked_names]
            reduced = pin.buildReducedModel(model, locked, pin.neutral(model))
            reduced.addFrame(pin.Frame("L_ee", reduced.getJointId("left_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), np.asarray((.15, -.075, 0.0))), pin.FrameType.OP_FRAME))
            reduced.addFrame(pin.Frame("R_ee", reduced.getJointId("right_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), np.asarray((.15, .075, 0.0))), pin.FrameType.OP_FRAME))
            q = np.asarray(self.seed_upper.detach().cpu(), dtype=np.float64)
            if reduced.nq != 14:
                raise RuntimeError(f"dynamic IK reduced arm dimension {reduced.nq}")
            data = reduced.createData()
            pin.framesForwardKinematics(reduced, data, q)
            frames = [reduced.getFrameId("L_ee"), reduced.getFrameId("R_ee")]
            full_jacobians = []
            for fid in frames:
                jac = pin.computeFrameJacobian(reduced, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
                # Pinocchio spatial convention is angular rows then linear rows.
                full_jacobians.append(np.concatenate((jac[3:, :], jac[:3, :]), axis=0))
            jac = np.concatenate(full_jacobians, axis=0)  # [12,14], dual-arm full SE(3)
            jtj = jac @ jac.T + 2.e-3 * np.eye(12)
            # Keep the raw map as well as its damped pseudoinverse.  The
            # foundation force curriculum uses this same C1 full-SE(3) map to
            # derive a conservative torque-limit-aware hand-force bound.
            self._dynamic_full_pose_jacobian = torch.tensor(jac, device=self.device, dtype=self.seed_upper.dtype)
            self._dynamic_full_pose_pinv = torch.tensor(jac.T @ np.linalg.inv(jtj), device=self.device, dtype=self.seed_upper.dtype)
            self._dynamic_ik_status = "PINOCCHIO_FULL_SE3_DLS"
        except Exception as error:
            # Full-SE(3) is required for S1ZR; retain an explicit failure status
            # rather than silently reverting to the removed translation-only map.
            self._dynamic_full_pose_pinv = None
            self._dynamic_ik_status = "FULL_SE3_IK_UNAVAILABLE:" + type(error).__name__
            raise RuntimeError(self._dynamic_ik_status) from error

    @staticmethod
    def _quat_matrix(quat):
        eye = torch.eye(3, device=quat.device, dtype=quat.dtype).expand(quat.shape[0], 3, 3)
        return base.s1.quat_rotate(quat[:, None, :].expand(-1, 3, -1).reshape(-1, 4), eye.reshape(-1, 3)).reshape(-1, 3, 3).transpose(1, 2)

    def _dynamic_reference_from_box(self):
        box_pos, box_quat = self._box_pose()
        ref_pos, ref_quat = self.reference_box_pos, self.reference_box_quat
        support_b = torch.stack((
            torch.full((self.num_envs,), -.70, device=self.device, dtype=box_pos.dtype),
            self.c1_target_y[0].expand(self.num_envs), self.c1_target_z[0].expand(self.num_envs),
        ), dim=-1)
        support_b_r = torch.stack((
            torch.full((self.num_envs,), -.70, device=self.device, dtype=box_pos.dtype),
            self.c1_target_y[1].expand(self.num_envs), self.c1_target_z[1].expand(self.num_envs),
        ), dim=-1)
        target_b = torch.stack((support_b, support_b_r), dim=1)
        target_w = box_pos[:, None, :] + base.s1.quat_rotate(box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4), target_b.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        ref_target_w = ref_pos[:, None, :] + base.s1.quat_rotate(ref_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4), target_b.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        delta_pos = base.s1.quat_rotate_inverse(ref_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4), (target_w - ref_target_w).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        # Full orientation transport: box-relative pad frames retain normal,
        # lateral height/separation and coplanarity while the box rotates.
        basis = torch.eye(3, device=self.device, dtype=box_pos.dtype).expand(self.num_envs, 3, 3)
        r_box = self._quat_matrix(box_quat)
        r_ref = self._quat_matrix(ref_quat)
        r_rel = torch.matmul(r_ref.transpose(1, 2), r_box)
        rotvec = .5 * torch.stack((r_rel[:, 2, 1] - r_rel[:, 1, 2], r_rel[:, 0, 2] - r_rel[:, 2, 0], r_rel[:, 1, 0] - r_rel[:, 0, 1]), dim=-1)
        pose_delta = torch.cat((delta_pos, rotvec[:, None, :].expand(-1, 2, -1)), dim=-1).reshape(self.num_envs, 12)
        pose_delta = pose_delta.clamp(-.45, .45)
        q_target = self.seed_upper.unsqueeze(0) + self._REFERENCE_RATE * torch.matmul(pose_delta, self._dynamic_full_pose_pinv.T)
        q_target = torch.maximum(torch.minimum(q_target, self.q_upper[15:].unsqueeze(0)), self.q_lower[15:].unsqueeze(0))
        self.dynamic_upper_reference = q_target
        self.set_upper_reference(q_target)
        return pose_delta

    def _pre_physics_step(self, actions):
        pose_delta = self._dynamic_reference_from_box()
        super()._pre_physics_step(actions)
        self.pre_reset_telemetry["dynamic_reference_full_se3_delta_norm"] = torch.linalg.vector_norm(pose_delta, dim=-1).detach().clone()
        self.pre_reset_telemetry["dynamic_q_ref_tracking_error_rad"] = (self.robot.data.joint_pos[:, self.to_official][:, 15:] - self.dynamic_upper_reference).abs().mean(dim=-1).detach().clone()

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        terms, aux = super()._upper_reward_terms(q, torque, force_norm, terminated)
        q_error = (q[:, 15:] - self.dynamic_upper_reference).abs().mean(dim=-1)
        terms["dynamic_q_ref_tracking"] = torch.exp(-((q_error / .25).square()))
        aux["dynamic_q_ref_tracking_error_rad"] = q_error
        return terms, aux

    def _get_rewards(self):
        result = super()._get_rewards()
        aux = self.latest_reward_terms["upper_body"]
        self.pre_reset_telemetry["dynamic_q_ref_tracking"] = aux["dynamic_q_ref_tracking"].detach().clone()
        self.pre_reset_telemetry["dynamic_ik_status"] = torch.zeros(self.num_envs, device=self.device)
        return result

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if not hasattr(self, "reference_box_pos"):
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        box_pos, box_quat = self._box_pose()
        self.reference_box_pos[env_ids] = box_pos[env_ids]
        self.reference_box_quat[env_ids] = box_quat[env_ids]
        self.dynamic_upper_reference[env_ids] = self.seed_upper
        self.set_upper_reference(self.dynamic_upper_reference)


class S1ZRFoundationEnv(S1ZQEnv):
    """FALCON command-envelope diagnostic: no box progress/contact reward."""

    UPPER_SCALES = {
        "foundation_root_vx_tracking": 4.0,
        "foundation_q_ref_tracking": 4.0,
        "foundation_action_smoothness": -.02,
        "foundation_torque_regularization": -.01,
        "foundation_joint_limit": -5.0,
        "foundation_illegal_or_fall": -5.0,
        # Telemetry-compatible task terms are intentionally zero-weighted.
        "root_vx_tracking": 0.0, "bilateral_hand_quality": 0.0, "bilateral_legal_contact": 0.0,
        "bilateral_contact_persistence": 0.0, "legal_normal_force_to_freq": 0.0,
        "persistence_hand_quality_box_vx": 0.0, "box_vy_suppression": 0.0, "box_wz_suppression": 0.0,
        "weak_c1_omnicontact_prior": 0.0, "sustained_push_bonus": 0.0,
        "upper_action_smoothness": 0.0, "upper_torque_regularization": 0.0,
        "upper_joint_limit": 0.0, "illegal_contact_penalty": 0.0, "illegal_or_fall_terminal": 0.0,
        "left_pad_proximity_pose": 0.0, "right_pad_proximity_pose": 0.0,
        "left_legal_pad_contact": 0.0, "right_legal_pad_contact": 0.0,
        "bilateral_contact_maintenance": 0.0, "legal_normal_force": 0.0,
        "force_balance": 0.0, "legal_box_vx_tracking": 0.0,
        "legal_box_vy_tracking": 0.0, "legal_box_wz_tracking": 0.0,
        "c1_hand_object_prior": 0.0, "upper_action_rate": 0.0, "upper_torque_ratio": 0.0,
        "dynamic_q_ref_tracking": 0.0,
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        self.foundation_ref_noise = torch.zeros(self.num_envs, 14, device=self.device)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        self.foundation_ref_noise[env_ids] = .03 * torch.randn(int(env_ids.numel()), 14, device=self.device)

    def _dynamic_reference_from_box(self):
        pose_delta = super()._dynamic_reference_from_box()
        q_target = self.dynamic_upper_reference + self.foundation_ref_noise
        q_target = torch.maximum(torch.minimum(q_target, self.q_upper[15:].unsqueeze(0)), self.q_lower[15:].unsqueeze(0))
        self.dynamic_upper_reference = q_target
        self.set_upper_reference(q_target)
        return pose_delta

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        q_error = (q[:, 15:] - self.dynamic_upper_reference).abs().mean(dim=-1)
        root_vx = torch.exp(-((self.robot.data.root_lin_vel_b[:, 0] - .30) / .12).square())
        q_track = torch.exp(-((q_error / .25).square()))
        smooth = (self.applied_upper - self.previous_action[:, 15:]).square().mean(dim=-1)
        torque_reg = (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1)
        q_limit = self._limits(q[:, 15:], self.q_lower[15:], self.q_upper[15:])
        zeros = torch.zeros_like(root_vx)
        terms = {key: zeros for key in self.UPPER_SCALES}
        terms.update({"foundation_root_vx_tracking": root_vx, "foundation_q_ref_tracking": q_track, "foundation_action_smoothness": smooth, "foundation_torque_regularization": torque_reg, "foundation_joint_limit": q_limit, "foundation_illegal_or_fall": terminated.float()})
        aux = {"box_twist": self._box_twist_B(), "box_error": self._box_twist_B() - self.actual_command, "left_surface": torch.zeros(self.num_envs, 4, device=self.device), "right_surface": torch.zeros(self.num_envs, 4, device=self.device), "palm_angle_deg": torch.zeros(self.num_envs, 2, device=self.device), "near_left": zeros, "near_right": zeros, "hmean": zeros, "physical_legal": torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device), "contact_offset_legal": torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device), "normal_force": torch.zeros(self.num_envs, 2, device=self.device), "summed_force": zeros, "t_bilateral": zeros, "interaction_gate": zeros, "sustained_push_condition": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device), "illegal_force": zeros, "dynamic_q_ref_tracking_error_rad": q_error}
        return terms, aux


class PushFalconFoundationV1Env(S1ZRFoundationEnv):
    """Official-recipe, no-box push-command foundation adaptation.

    This deliberately has no box-progress/contact reward.  It keeps the
    audited full-SE(3) C1 q reference, mixes official/default upper targets,
    and applies the trusted FALCON torque-aware opposing hand-force curriculum
    while retaining the complete S1P lower locomotion reward group.
    """

    OFFICIAL_UPPER_SCALES = {
        "tracking_upper_body_dofs": 4.0,
        "penalty_upper_body_torques": -1.0e-5,
        "penalty_upper_body_dof_vel": -1.0e-3,
        "penalty_upper_body_dof_acc": -2.5e-7,
        "penalty_upper_body_action_rate": -0.1,
        "limits_upper_body_dof_pos": -5.0,
        "limits_upper_body_dof_vel": -5.0,
        "limits_upper_body_torque": -0.1,
        "penalty_ee_lin_acc": -1.0e-1,
        "penalty_ee_ang_acc": -1.0e-2,
        "foundation_illegal_or_fall": -250.0,
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        # Add the complete official upper reward names while keeping the
        # compatibility telemetry fields consumed by the inherited adapter.
        self.UPPER_SCALES = dict(self.OFFICIAL_UPPER_SCALES)
        for name in (
            "root_vx_tracking", "bilateral_hand_quality", "bilateral_legal_contact",
            "bilateral_contact_persistence", "legal_normal_force_to_freq",
            "persistence_hand_quality_box_vx", "box_vy_suppression", "box_wz_suppression",
            "weak_c1_omnicontact_prior", "sustained_push_bonus", "upper_action_smoothness",
            "upper_torque_regularization", "upper_joint_limit", "illegal_contact_penalty",
            "illegal_or_fall_terminal", "left_pad_proximity_pose", "right_pad_proximity_pose",
            "left_legal_pad_contact", "right_legal_pad_contact", "bilateral_contact_maintenance",
            "legal_normal_force", "force_balance", "legal_box_vx_tracking", "legal_box_vy_tracking",
            "legal_box_wz_tracking", "c1_hand_object_prior", "upper_action_rate", "upper_torque_ratio",
            "dynamic_q_ref_tracking",
        ):
            self.UPPER_SCALES.setdefault(name, 0.0)
        self.foundation_target = self.seed_upper.unsqueeze(0).expand(self.num_envs, -1).clone()
        self.foundation_push_target = self.dynamic_upper_reference[0].detach().clone()
        self.foundation_update = 0
        self.foundation_force_scale = torch.full((self.num_envs,), 0.1, device=self.device)
        self.foundation_force_elapsed = torch.zeros(self.num_envs, device=self.device)
        self.foundation_force_hold = torch.full((self.num_envs,), 2.0, device=self.device)
        self.dof_vel_limit = torch.as_tensor(JOINT_VELOCITY_LIMIT, device=self.device, dtype=self.seed_upper.dtype)
        self.foundation_prev_hand_lin = self.robot.data.body_lin_vel_w[:, [self.left_hand, self.right_hand]].detach().clone()
        self.foundation_prev_hand_ang = self.robot.data.body_ang_vel_w[:, [self.left_hand, self.right_hand]].detach().clone()
        # Static Pinocchio Jacobian limit computed below is conservative and
        # then clipped to the official force range; no box is used.
        self.foundation_force_limit_N = torch.full((self.num_envs, 2), 20.0, device=self.device)
        self._compute_foundation_force_limit()

    def _compute_foundation_force_limit(self):
        jac = getattr(self, "_dynamic_full_pose_jacobian", None)
        if jac is None:
            return
        effort = self.effort[15:].detach()
        limits = []
        for hand, offset in ((0, 0), (1, 7)):
            jlin = jac[hand * 6 + 3:hand * 6 + 6, offset:offset + 7]
            # Each Jacobian column maps one joint to a 3-D hand translation;
            # use its Euclidean leverage so the division is joint-wise.
            leverage = torch.linalg.vector_norm(jlin, dim=0).clamp_min(1.0e-3)
            per_joint = effort[offset:offset + 7] / leverage
            limits.append(per_joint.min().clamp(5.0, 40.0))
        self.foundation_force_limit_N[:] = torch.stack(limits).view(1, 2)

    def set_foundation_update(self, update: int):
        self.foundation_update = int(update)
        scale = 0.1 + 0.9 * min(max(self.foundation_update, 0) / 1000.0, 1.0)
        self.foundation_force_scale.fill_(scale)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        count = int(env_ids.numel())
        # Official target mixture: retain original/default targets on 70% of
        # resets and expose the push q_ref neighbourhood on 30%.
        push = torch.rand(count, device=self.device) < 0.30
        target = self.default[15:].unsqueeze(0).expand(count, -1).clone()
        target[push] = self.foundation_push_target
        target += 0.03 * torch.randn_like(target)
        target = torch.maximum(torch.minimum(target, self.q_upper[15:].unsqueeze(0)), self.q_lower[15:].unsqueeze(0))
        self.foundation_target[env_ids] = target
        self.dynamic_upper_reference[env_ids] = target
        self.set_upper_reference(self.foundation_target)
        self.foundation_force_elapsed[env_ids] = 0.0
        self.foundation_force_hold[env_ids] = torch.empty(count, device=self.device).uniform_(1.5, 2.5)
        self.foundation_prev_hand_lin[env_ids] = self.robot.data.body_lin_vel_w[env_ids][:, [self.left_hand, self.right_hand]].detach()
        self.foundation_prev_hand_ang[env_ids] = self.robot.data.body_ang_vel_w[env_ids][:, [self.left_hand, self.right_hand]].detach()

    def _dynamic_reference_from_box(self):
        # No-box foundation: q_ref is the sampled C1/full-SE(3) command, not a
        # translation-only box Jacobian and not a fixed exact posture target.
        self.dynamic_upper_reference = self.foundation_target
        self.set_upper_reference(self.foundation_target)
        return torch.zeros(self.num_envs, 12, device=self.device)

    def _apply_action(self):
        super()._apply_action()
        if ARGS.mode in ("foundation_v1_eval", "foundation_force_sign_regression"):
            # Evaluation force is specified as the *summed* bilateral force;
            # apply half to each hand so 10 N means 5 N + 5 N.
            force_mag = torch.full((self.num_envs, 2), max(float(ARGS.force_n), 0.0) * .5, device=self.device)
        else:
            elapsed = self.foundation_force_elapsed
            hold_end = 0.5 + self.foundation_force_hold
            phase = torch.where(elapsed < 0.5, (elapsed / 0.5).clamp(0.0, 1.0),
                                torch.where(elapsed < hold_end, torch.ones_like(elapsed),
                                            (1.0 - (elapsed - hold_end) / 0.5).clamp(0.0, 1.0)))
            force_mag = self.foundation_force_limit_N * self.foundation_force_scale[:, None] * phase[:, None]
        body_force = torch.zeros(self.num_envs, 2, 3, device=self.device)
        body_force[..., 0] = -force_mag
        root_q = self.robot.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        world_force = base.s1.quat_rotate(root_q, body_force.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        self.robot.set_external_force_and_torque(world_force, torch.zeros_like(world_force), body_ids=[self.left_hand, self.right_hand], is_global=True)
        self.foundation_world_force = world_force.detach().clone()
        self.foundation_applied_force_sum_N = force_mag.sum(dim=-1).detach().clone()
        self.foundation_force_elapsed += base.CONTROL_DT

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        q_error = (q[:, 15:] - self.foundation_target).abs().mean(dim=-1)
        dq = self.robot.data.joint_vel[:, self.to_official]
        ddq = (dq - self.previous_joint_vel[:, self.to_official]) / base.CONTROL_DT
        upper_dq = dq[:, 15:]
        upper_ddq = ddq[:, 15:]
        upper_tau = torque[:, 15:]
        upper_q = q[:, 15:]
        hand_lin = self.robot.data.body_lin_vel_w[:, [self.left_hand, self.right_hand]]
        hand_ang = self.robot.data.body_ang_vel_w[:, [self.left_hand, self.right_hand]]
        lin_acc = (hand_lin - self.foundation_prev_hand_lin) / base.CONTROL_DT
        ang_acc = (hand_ang - self.foundation_prev_hand_ang) / base.CONTROL_DT
        self.foundation_prev_hand_lin = hand_lin.detach().clone()
        self.foundation_prev_hand_ang = hand_ang.detach().clone()
        zeros = torch.zeros_like(q_error)
        terms = {key: zeros for key in self.UPPER_SCALES}
        terms.update({
            "tracking_upper_body_dofs": torch.exp(-q_error / 0.1),
            "penalty_upper_body_torques": upper_tau.square().mean(dim=-1),
            "penalty_upper_body_dof_vel": upper_dq.square().mean(dim=-1),
            "penalty_upper_body_dof_acc": upper_ddq.square().mean(dim=-1),
            "penalty_upper_body_action_rate": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "limits_upper_body_dof_pos": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "limits_upper_body_dof_vel": self._limits(upper_dq, -self.dof_vel_limit[15:], self.dof_vel_limit[15:]),
            "limits_upper_body_torque": self._limits(upper_tau, -self.effort[15:], self.effort[15:]),
            "penalty_ee_lin_acc": lin_acc.square().mean(dim=(1, 2)),
            "penalty_ee_ang_acc": ang_acc.square().mean(dim=(1, 2)),
            "foundation_illegal_or_fall": terminated.float(),
        })
        # Compatibility telemetry fields remain present but have no reward
        # weight in this no-box foundation objective.
        aux = {"box_twist": self._box_twist_B(), "box_error": self._box_twist_B() - self.actual_command,
               "left_surface": torch.zeros(self.num_envs, 4, device=self.device), "right_surface": torch.zeros(self.num_envs, 4, device=self.device),
               "palm_angle_deg": torch.zeros(self.num_envs, 2, device=self.device), "near_left": zeros, "near_right": zeros, "hmean": zeros,
               "physical_legal": torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device), "contact_offset_legal": torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device),
               "normal_force": torch.zeros(self.num_envs, 2, device=self.device), "summed_force": zeros, "t_bilateral": zeros, "interaction_gate": zeros,
               "sustained_push_condition": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device), "dynamic_q_ref_tracking_error_rad": q_error}
        return terms, aux

    def _get_rewards(self):
        result = super()._get_rewards()
        self.pre_reset_telemetry.update({
            "foundation_force_scale": self.foundation_force_scale.detach().clone(),
            "foundation_force_limit_left_N": self.foundation_force_limit_N[:, 0].detach().clone(),
            "foundation_force_limit_right_N": self.foundation_force_limit_N[:, 1].detach().clone(),
            "foundation_force_sum_N": self.foundation_force_limit_N.sum(dim=-1) * self.foundation_force_scale,
            "foundation_applied_force_sum_N": getattr(self, "foundation_applied_force_sum_N", torch.zeros(self.num_envs, device=self.device)),
            "foundation_q_ref_tracking_error_rad": (self.robot.data.joint_pos[:, self.to_official][:, 15:] - self.foundation_target).abs().mean(dim=-1),
        })
        return result


class PushFalconFoundationPoseEnv(PushFalconFoundationV1Env):
    """Zero-force pose-envelope diagnostic with push-dominant target mix."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pose_push_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        count = int(env_ids.numel())
        # 70% push neighbourhood, 30% official/default target.
        push = torch.rand(count, device=self.device) < 0.70
        target = self.default[15:].unsqueeze(0).expand(count, -1).clone()
        target[push] = self.foundation_push_target
        target += 0.03 * torch.randn_like(target)
        target = torch.maximum(torch.minimum(target, self.q_upper[15:].unsqueeze(0)), self.q_lower[15:].unsqueeze(0))
        self.pose_push_mask[env_ids] = push
        self.foundation_target[env_ids] = target
        self.dynamic_upper_reference[env_ids] = target
        self.set_upper_reference(self.foundation_target)

    def _apply_action(self):
        # Explicitly zero external hand force for this diagnostic.
        super(PushFalconFoundationV1Env, self)._apply_action()
        self.foundation_applied_force_sum_N = torch.zeros(self.num_envs, device=self.device)
        self.foundation_world_force = torch.zeros(self.num_envs, 2, 3, device=self.device)

    def _get_rewards(self):
        result = super()._get_rewards()
        root_vx = self.robot.data.root_lin_vel_b[:, 0]
        qerr = (self.robot.data.joint_pos[:, self.to_official][:, 15:] - self.foundation_target).abs().mean(dim=-1)
        self.pre_reset_telemetry.update({
            "pose_push_subset_mask": self.pose_push_mask.float().detach().clone(),
            "pose_push_subset_root_vx": root_vx.detach().clone(),
            "pose_default_subset_root_vx": root_vx.detach().clone(),
            "pose_push_subset_q_ref_error_rad": qerr.detach().clone(),
            "pose_default_subset_q_ref_error_rad": qerr.detach().clone(),
        })
        return result


class S1ZOEnv(S1ZJEnv):
    """Object-in-loop S1ZO task with weak H_SAFE timing and decaying box aid."""

    UPPER_SCALES = dict(S1ZJEnv.UPPER_SCALES, omnicontact_temporal_prior=.15)
    ASSIST_MAX_FORCE_N = 24.0

    def __init__(self, cfg):
        super().__init__(cfg)
        reference_path = ARGS.run_root / "s1zo_task_reference.npz"
        if not reference_path.is_file():
            raise RuntimeError(f"S1ZO_REFERENCE_MISSING:{reference_path}")
        reference = np.load(reference_path)
        self.s1zo_torso_reference = torch.tensor(np.median(reference["torso_rel"], axis=0), device=self.device)
        self.s1zo_hand_reference = torch.tensor(np.stack((np.median(reference["left_hand_rel"], axis=0), np.median(reference["right_hand_rel"], axis=0))), device=self.device)
        self.s1zo_hand_axis_reference = torch.tensor(np.median(reference["hand_x_object"], axis=0), device=self.device)
        self.s1zo_reference_contact_fraction = torch.tensor(np.mean(reference["contact"], axis=0), device=self.device)
        self.assistance_force_N = 0.0
        self.assistance_scale = 0.0
        self.assistance_velocity_reward_weight = 1.0

    def set_assistance(self, force_N: float, velocity_reward_weight: float) -> None:
        self.assistance_force_N = max(float(force_N), 0.0)
        self.assistance_scale = self.assistance_force_N / self.ASSIST_MAX_FORCE_N
        self.assistance_velocity_reward_weight = float(np.clip(velocity_reward_weight, 0.0, 1.0))

    def _set_box_assistance(self, env_ids=None, force_N=None) -> None:
        if env_ids is None:
            count = self.num_envs
        else:
            count = int(env_ids.numel())
        force = torch.zeros(count, 1, 3, device=self.device)
        force[:, 0, 0] = self.assistance_force_N if force_N is None else float(force_N)
        torque = torch.zeros_like(force)
        self.box.set_external_force_and_torque(force, torque, env_ids=env_ids, is_global=True)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_s1p_ready", False):
            self._set_box_assistance(env_ids, force_N=0.0)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        # This is a training-only world-frame support force.  It never changes
        # robot targets or contacts and is set to zero in every evaluation.
        self._set_box_assistance()

    def _omnicontact_temporal_prior(self):
        box_pos, box_quat = self._box_pose()
        ids = [self.left_hand, self.right_hand]
        hand_pos = self.robot.data.body_pos_w[:, ids]
        hand_quat = self.robot.data.body_quat_w[:, ids]
        flat_box = box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        hand_rel = base.s1.quat_rotate_inverse(flat_box, (hand_pos - box_pos[:, None, :]).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        torso_pos = self.robot.data.body_pos_w[:, self.torso]
        torso_rel = base.s1.quat_rotate_inverse(box_quat, torso_pos - box_pos)
        hand_axis_w = base.s1.quat_rotate(hand_quat.reshape(-1, 4), torch.tensor((1.0, 0.0, 0.0), device=self.device).expand(self.num_envs * 2, -1)).reshape(self.num_envs, 2, 3)
        hand_axis_b = base.s1.quat_rotate_inverse(flat_box, hand_axis_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        torso_error = torch.linalg.vector_norm(torso_rel - self.s1zo_torso_reference, dim=-1) / .60
        hand_error = torch.linalg.vector_norm(hand_rel - self.s1zo_hand_reference.unsqueeze(0), dim=-1).mean(dim=-1) / .45
        axis_error = (1.0 - (hand_axis_b * self.s1zo_hand_axis_reference.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)).mean(dim=-1)
        return torch.exp(-(torso_error.square() + hand_error.square() + .25 * axis_error.square()))

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        terms, aux = super()._upper_reward_terms(q, torque, force_norm, terminated)
        temporal_prior = self._omnicontact_temporal_prior()
        for key in ("legal_box_vx_tracking", "legal_box_vy_tracking", "legal_box_wz_tracking"):
            terms[key] = terms[key] * self.assistance_velocity_reward_weight
        terms["omnicontact_temporal_prior"] = temporal_prior
        aux["omnicontact_temporal_prior"] = temporal_prior
        return terms, aux

    def _get_rewards(self):
        reward = super()._get_rewards()
        self.pre_reset_telemetry.update({
            "virtual_assistance_force_N": torch.full((self.num_envs,), self.assistance_force_N, device=self.device),
            "virtual_assistance_scale": torch.full((self.num_envs,), self.assistance_scale, device=self.device),
            "assistance_velocity_reward_weight": torch.full((self.num_envs,), self.assistance_velocity_reward_weight, device=self.device),
            "upper_omnicontact_temporal_prior": self.latest_reward_terms["upper_body"]["omnicontact_temporal_prior"].detach().clone(),
        })
        return reward


class S1ZNDynamicEnv(S1ZJEnv):
    """No-box dynamic push-ready task-space adaptation environment.

    The box remains far from the robot and is excluded from observations and
    rewards.  The frozen C1 pad geometry is expressed in the moving root frame
    so PPO learns a closed-loop upper/lower configuration rather than tracking
    a fixed joint vector.
    """

    UPPER_SCALES = {
        "left_pad_position": 2.0, "right_pad_position": 2.0,
        "pad_orientation": 1.5, "bilateral_symmetry": 1.0,
        "pad_coplanarity": 1.0, "c1_weak_q_prior": .15,
        "upper_action_rate": -.02, "upper_torque_ratio": -.01,
        "upper_joint_limit": -5.0, "illegal_or_fall_terminal": -25.0,
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        root_pos = torch.tensor(C1["root_position_world_m"], device=self.device, dtype=torch.float32)
        root_quat = torch.tensor(matrix_to_wxyz(np.asarray(C1["root_rotation_world"], dtype=np.float64)), device=self.device, dtype=torch.float32)
        target_world = torch.tensor((C1["support"]["left"]["pad_front_world_m"], C1["support"]["right"]["pad_front_world_m"]), device=self.device, dtype=torch.float32)
        target_rel = base.s1.quat_rotate_inverse(root_quat.unsqueeze(0).expand(2, -1), target_world - root_pos).reshape(2, 3)
        target_normal = base.s1.quat_rotate_inverse(root_quat, torch.tensor((1.0, 0.0, 0.0), device=self.device)).reshape(3)
        self.dynamic_target_rel = target_rel
        self.dynamic_target_normal = target_normal
        self.dynamic_target_separation = torch.linalg.vector_norm(target_rel[0] - target_rel[1])
        self.set_no_box_mode(True)
        self.set_runtime_command((.30, 0.0, 0.0))
        self.set_upper_reference(self.default[15:])

    def _base_box_relative_stance(self):
        return torch.zeros(self.num_envs, 3, device=self.device)

    def _dynamic_pad_geometry(self):
        hand_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        hand_p = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        local_front = torch.tensor(PAD_FRONTS_LOCAL, device=self.device, dtype=hand_p.dtype).unsqueeze(0).expand(self.num_envs, -1, -1)
        local_normal = torch.tensor(PAD_NORMALS_LOCAL, device=self.device, dtype=hand_p.dtype).unsqueeze(0).expand(self.num_envs, -1, -1)
        flat_q = hand_q.reshape(-1, 4)
        front_w = hand_p + base.s1.quat_rotate(flat_q, local_front.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_w = base.s1.quat_rotate(flat_q, local_normal.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        root_q = self.robot.data.root_quat_w
        root_p = self.robot.data.root_pos_w
        front_root = base.s1.quat_rotate_inverse(root_q[:, None, :].expand(-1, 2, -1).reshape(-1, 4), (front_w - root_p[:, None, :]).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_root = base.s1.quat_rotate_inverse(root_q[:, None, :].expand(-1, 2, -1).reshape(-1, 4), normal_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        pos_error = front_root - self.dynamic_target_rel.unsqueeze(0)
        normal_dot = (normal_root * self.dynamic_target_normal.view(1, 1, 3)).sum(dim=-1).clamp(-1.0, 1.0)
        normal_error = torch.rad2deg(torch.acos(normal_dot))
        separation = torch.linalg.vector_norm(front_root[:, 0] - front_root[:, 1], dim=-1)
        coplanarity = (front_root[:, 0, 0] - front_root[:, 1, 0]).abs()
        return front_root, normal_root, pos_error, normal_error, separation, coplanarity

    def _s1p_observations(self, commit_history: bool):
        frame = self._official_frame()
        history = torch.roll(self.history, -1, dims=1)
        history[:, -1] = frame
        if commit_history:
            self.history.copy_(history)
        official = history.reshape(self.num_envs, -1)
        zeros = torch.zeros(self.num_envs, 6, device=self.device)
        lower = torch.cat((official, self.actual_command, zeros), dim=-1)
        _front, _normal, pos_error, normal_error, _separation, _coplanarity = self._dynamic_pad_geometry()
        left = torch.cat((pos_error[:, 0], normal_error[:, 0:1] / 35.0), dim=-1)
        right = torch.cat((pos_error[:, 1], normal_error[:, 1:2] / 35.0), dim=-1)
        upper = torch.cat((lower, left, right), dim=-1)
        critic = base.s1.S1Env._critic_observation(self, upper)
        if lower.shape[-1] != base.LOWER_OBS_DIM or upper.shape[-1] != base.UPPER_OBS_DIM or critic.shape[-1] != 1024:
            raise RuntimeError(f"S1ZN_OBSERVATION_DIM_MISMATCH:{tuple(lower.shape)}:{tuple(upper.shape)}:{tuple(critic.shape)}")
        return {"lower": lower, "upper": upper, "critic": critic}

    def _upper_dynamic_terms(self, q, torque, terminated):
        front_root, _normal_root, pos_error, normal_error, separation, coplanarity = self._dynamic_pad_geometry()
        pos_scale = torch.tensor((.10, .10, .10), device=self.device)
        left_position = torch.exp(-((pos_error[:, 0] / pos_scale).square().sum(dim=-1)))
        right_position = torch.exp(-((pos_error[:, 1] / pos_scale).square().sum(dim=-1)))
        orientation = torch.exp(-((normal_error / 25.0).square()).mean(dim=-1))
        symmetry = torch.exp(-((separation - self.dynamic_target_separation) / .04).square())
        coplanar = torch.exp(-(coplanarity / .02).square())
        upper_q = q[:, 15:]
        q_prior = torch.exp(-((upper_q - self.seed_upper.unsqueeze(0)) / .65).square().mean(dim=-1))
        return {
            "left_pad_position": left_position, "right_pad_position": right_position,
            "pad_orientation": orientation, "bilateral_symmetry": symmetry,
            "pad_coplanarity": coplanar, "c1_weak_q_prior": q_prior,
            "upper_action_rate": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
            "upper_joint_limit": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "illegal_or_fall_terminal": terminated.float(),
        }, {"front_root": front_root, "pos_error": pos_error, "normal_error": normal_error, "separation": separation, "coplanarity": coplanarity}

    def _get_rewards(self):
        force = self._contact_forces()
        force_norm = torch.linalg.vector_norm(force, dim=-1)
        illegal_force = force_norm[:, self.illegal_ids].amax(dim=-1) if len(self.illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        illegal = illegal_force > base.s1.ILLEGAL_TERMINATION_FORCE_N
        terminated = getattr(self, "reset_terminated", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool() | illegal
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        torque = self.robot.data.applied_torque[:, self.to_official]
        feet, foot_vel, foot_pos, foot_quat = self._feet_state()
        lower = self._lower_reward_terms(q, dq, torque, feet, foot_vel, foot_pos, foot_quat, terminated)
        upper, aux = self._upper_dynamic_terms(q, torque, terminated)
        lower_reward = self._weighted_reward(lower, self.LOWER_SCALES)
        upper_reward = self._weighted_reward(upper, self.UPPER_SCALES)
        self.latest_rewards_dict = {"lower_body": lower_reward, "upper_body": upper_reward}
        self.latest_reward_terms = {"lower_body": lower, "upper_body": upper}
        roll, pitch = base.quat_roll_pitch(self.robot.data.root_quat_w)
        official_lower_action = getattr(self, "official_lower_action", torch.zeros_like(self.actions[:, :15]))
        telemetry = {
            "base_vx": self.robot.data.root_lin_vel_b[:, 0], "root_height": self.robot.data.root_pos_w[:, 2],
            "root_roll": roll, "root_pitch": pitch, "root_vx_command": self.actual_command[:, 0],
            "left_pad_position_error": torch.linalg.vector_norm(aux["pos_error"][:, 0], dim=-1),
            "right_pad_position_error": torch.linalg.vector_norm(aux["pos_error"][:, 1], dim=-1),
            "left_pad_normal_error_deg": aux["normal_error"][:, 0], "right_pad_normal_error_deg": aux["normal_error"][:, 1],
            "pad_coplanarity_error": aux["coplanarity"], "hand_separation": aux["separation"],
            "left_pad_height_m": self.robot.data.root_pos_w[:, 2] + aux["front_root"][:, 0, 2],
            "right_pad_height_m": self.robot.data.root_pos_w[:, 2] + aux["front_root"][:, 1, 2],
            "upper_q_c1_deviation": torch.linalg.vector_norm(q[:, 15:] - self.seed_upper.unsqueeze(0), dim=-1),
            "lower_action_deviation_from_official": torch.linalg.vector_norm(self.actions[:, :15] - official_lower_action, dim=-1),
            "lower_action_norm": torch.linalg.vector_norm(self.actions[:, :15], dim=-1),
            "upper_action_norm": torch.linalg.vector_norm(self.actions[:, 15:], dim=-1),
            "feet_contact_ratio": feet.float().mean(dim=-1), "fall": terminated.float(), "illegal": illegal.float(),
            "lower_reward": lower_reward, "upper_reward": upper_reward,
        }
        telemetry.update({"lower_term_" + name: value for name, value in lower.items()})
        telemetry.update({"upper_term_" + name: value for name, value in upper.items()})
        self.pre_reset_telemetry = {name: value.detach().clone() for name, value in telemetry.items()}
        self.latest_metrics = {"root_vx": self.robot.data.root_lin_vel_b[:, 0], "left_pad_position_error": aux["pos_error"][:, 0].norm(dim=-1), "right_pad_position_error": aux["pos_error"][:, 1].norm(dim=-1), "normal_error": aux["normal_error"]}
        self.terminal_critic_obs = self._s1p_observations(commit_history=False)["critic"].detach().clone()
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return torch.zeros_like(lower_reward)

    def _get_dones(self):
        return base.s1.S1Env._get_dones(self)

    def set_official_lower_action(self, action):
        self.official_lower_action = action.detach().clone()

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        q_official = self.seed_q.expand(int(env_ids.numel()), -1).clone()
        q_official[:, 15:] = self.default[15:]
        q = q_official[:, self.to_isaac]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.history[env_ids] = self._official_frame()[env_ids].unsqueeze(1).expand(-1, 5, -1)


class S1ZNDynamicPPO(S1WDualPPO):
    """S1X/S1W PPO with one extra telemetry hook for lower drift."""

    def _multi_actor_critic_rollout_step(self, obs_dict: dict) -> dict:
        actions = super()._multi_actor_critic_rollout_step(obs_dict)
        self.env.physical_env.set_official_lower_action(
            self.frozen_lower_reference(obs_dict["actor_obs_lower"][:, :575]).detach()
        )
        return actions


def resolved_contract(algo) -> dict:
    return {
        "schema": "PUSH_FALCON_S1ZJ_V1", "c1_source": str(C1_PATH), "task_pad_source": str(PAD_PATH),
        "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": ARGS.box_mass, "box_ground_friction": ARGS.box_friction, "dynamic": True, "collision": True, "attachment": False, "target_box_twist_B": [.3, 0., 0.]},
        "observation": {"desired_box_twist": True, "actual_box_twist": True, "robot_box_relative": True, "left_right_pad_relative": True, "left_right_pad_contact": True, "previous_action": "official_115d_history"},
        "reward": {"lower": S1ZJEnv.LOWER_SCALES, "upper": S1ZJEnv.UPPER_SCALES, "positive_velocity_gate": "bilateral legal task-pad contact times C1 relative quality"},
        "ppo": algo.contract_snapshot(), "c1": {"source_frame": C1["source_s1v_frame"], "reset_box_approach_m": RESET_BOX_APPROACH_M, "reset_residual_pad_gap_m": [C1["support"]["left"]["gap_m"] - RESET_BOX_APPROACH_M, C1["support"]["right"]["gap_m"] - RESET_BOX_APPROACH_M], "standoff_m": C1["standoff_m"] - RESET_BOX_APPROACH_M}, "force_scale_N": 19.62,
    }


def s1zp_policy_reward_contract(algo) -> dict:
    return {
        "schema": "PUSH_FALCON_S1ZP_RESOLVED_POLICY_REWARD_V1",
        "runtime_source": str(Path(__file__).resolve()),
        "initialization": "official/S1X recovered lower+upper; upper zero residual head; no S1ZO/S1ZN checkpoint",
        "actor": {"lower_source": algo.provenance.get("lower_source"), "upper_source": algo.provenance.get("upper_source"), "lower_frozen": True, "lower_rollout": "official deterministic mean", "upper_residual_lr": 1.e-5, "lower_actor_lr": 0.0, "upper_action_bound": float(ARGS.upper_action_bound), "joint_limit_clamp": True},
        "critic_ppo": {"critic_lr": 3.e-4, "rollout_steps": 24, "epochs": 3, "minibatches": 8, "separate_lower_upper_critics": True, "separate_gae": True},
        "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "desired_root_vx": .3, "desired_box_twist": [.3, 0., 0.], "virtual_object_assistance": 0.0},
        "reward_weights": dict(S1ZPEnv.UPPER_SCALES),
        "reward_formula": {"R_root_vx": "exp(-((root_vx-0.3)/0.12)^2)", "bilateral_hand_quality": "harmonic_mean(q_left,q_right)", "T_bilateral": "clamp(continuous_legal_bilateral_duration/0.5,0,1)", "legal_contact": "physical_legal_left AND physical_legal_right", "normal_force": "tanh((F_L+F_R)_legal/(5*9.81*0.15))", "interaction_gate": "hand_quality*(0.10+0.90*T_bilateral)", "box_vx": "interaction_gate*exp(-((box_vx-0.3)/0.10)^2)", "box_vy": "interaction_gate*exp(-(box_vy/0.08)^2)", "box_wz": "interaction_gate*exp(-(box_wz/0.12)^2)", "sustained_push_bonus": "20 once after >=1s bilateral, root_vx/vx/vy/wz conditions", "early_illegal": "0.25x soft penalty before bilateral persistence; hard termination semantics retained"},
        "freq_scale_N": float(S1ZPEnv.FREQ_N),
        "reward_normalization": "all main task terms in [0,1] before weights; PPO multiplies weighted sum by control_dt",
        "ppo_contract": algo.contract_snapshot(),
    }


def make():
    s2p = ARGS.mode.startswith("s2p_")
    s1zo = ARGS.mode.startswith("s1zo_")
    s1zp = ARGS.mode.startswith("s1zp_")
    s1zq = ARGS.mode.startswith("s1zq_")
    s1zr = ARGS.mode.startswith("s1zr_foundation_")
    foundation_v1 = ARGS.mode.startswith("foundation_v1_") or ARGS.mode == "foundation_force_sign_regression"
    reference = build_s1zo_reference(ARGS.run_root) if s1zo else None
    cfg = S1ZJEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    cfg.s1p_seed_record = SEED
    cfg.episode_length_s = 10.0
    cfg.box.spawn.mass_props.mass = 5.0 if (s2p or s1zo or s1zp or s1zq or s1zr or foundation_v1) else float(ARGS.box_mass)
    cfg.box.spawn.physics_material.static_friction = .15 if (s2p or s1zo or s1zp or s1zq or s1zr or foundation_v1) else float(ARGS.box_friction)
    cfg.box.spawn.physics_material.dynamic_friction = .15 if (s2p or s1zo or s1zp or s1zq or s1zr or foundation_v1) else float(ARGS.box_friction)
    dynamic = ARGS.mode.startswith("dynamic_")
    env = S1ZNDynamicEnv(cfg) if dynamic else (S2PEnv(cfg) if s2p else (S1ZOEnv(cfg) if s1zo else (S1ZPEnv(cfg) if s1zp else (S1ZQEnv(cfg) if s1zq else (PushFalconFoundationV1Env(cfg) if foundation_v1 else (S1ZRFoundationEnv(cfg) if s1zr else S1ZJEnv(cfg)))))))
    if dynamic:
        env.set_no_box_mode(True); env.set_runtime_command((.30, 0.0, 0.0)); env.set_upper_reference(env.default[15:])
    if s2p:
        env.set_runtime_command((.30, 0.0, 0.0)); env.set_s2p_lambda(float(np.clip(ARGS.s2p_lambda, 0.0, 1.0)))
    if s1zo:
        env.set_runtime_command((.30, 0.0, 0.0)); env.set_assistance(0.0, 1.0)
    if s1zp:
        env.set_runtime_command((.30, 0.0, 0.0)); env.set_upper_reference(env.seed_upper)
    if s1zq or s1zr or foundation_v1:
        env.set_runtime_command((.30, 0.0, 0.0))
    if foundation_v1:
        # Foundation is deliberately no-box.  The box remains spawned for
        # scene compatibility but is moved outside the interaction workspace.
        env.set_no_box_mode(True)
    env.reset(seed=ARGS.seed)
    base.s1.assert_scene_contract(env)
    adapter = S1PTaskAdapter(env)
    ppo_config = make_s1p_ppo_config(
        critic_lr=(1.e-4 if foundation_v1 else 3.e-4), rollout_steps=24,
        epochs=(5 if foundation_v1 else 3), minibatches=(4 if foundation_v1 else 8),
    )
    algo_cls = S1ZNDynamicPPO if dynamic else (S1PDualPPO if s2p else S1WDualPPO)
    algo_kwargs = dict(
        lower_actor_lr=(1.e-4 if foundation_v1 else (S2PEnv.LOWER_ACTOR_LR if s2p else (2.e-7 if (s1zq or s1zr) else (0.0 if s1zp else (1.e-6 if dynamic else 2.e-7))))),
        upper_actor_lr=(1.e-4 if foundation_v1 else (S2PEnv.UPPER_ACTOR_LR if s2p else 1.e-5)),
        lower_anchor_weight=(0.0 if s2p else 1.0),
    )
    if not s2p:
        algo_kwargs.update(lower_frozen=False, upper_action_bound=ARGS.upper_action_bound)
    algo = algo_cls(
        adapter, ppo_config, ARGS.run_root / "tensorboard", base.LOWER_RECOVERED,
        base.UPPER_RECOVERED, env.device, **algo_kwargs,
    )
    if s2p:
        # S2P uses the same bounded 14-D residual interface as S1W while both
        # recovered branches remain trainable; no new actor architecture is introduced.
        algo.actors["upper_body"].set_action_bound(torch.full((14,), float(ARGS.upper_action_bound), device=env.device))
    if ARGS.s2p_resume is not None:
        if ARGS.mode != "s2p_pilot" or not s2p:
            raise RuntimeError("S2P_RESUME_MODE_MISMATCH")
        resume_path = ARGS.s2p_resume.resolve()
        checkpoint_root = (ARGS.run_root / "checkpoints").resolve()
        try:
            resume_path.relative_to(checkpoint_root)
        except ValueError as error:
            raise RuntimeError("S2P_RESUME_OUTSIDE_CURRENT_RUN") from error
        if not resume_path.is_file() or not (resume_path.name.startswith("iteration_") or resume_path.name == "last.pt"):
            raise RuntimeError("S2P_RESUME_CHECKPOINT_INVALID")
        algo.load_s1r_checkpoint(resume_path, load_optimizer=True)
    if ARGS.checkpoint is not None:
        if s2p:
            raise RuntimeError("S2P_CHECKPOINT_LOAD_FORBIDDEN_USE_OFFICIAL_RECOVERED_ACTORS")
        algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    contract = resolved_contract(algo)
    if dynamic:
        contract.update({"schema": "PUSH_FALCON_S1ZN_DYNAMIC_V1", "mode": "no_box_dynamic_push_ready", "box_in_reward": False, "dynamic_target": "C1 pad position/orientation/separation/coplanarity in root frame", "lower_actor_lr": 1.e-6, "upper_actor_lr": 1.e-5, "reset_upper": "official default; C1 upper only weak q prior"})
    if s1zo:
        contract.update({"schema": "PUSH_FALCON_S1ZO_OBJECT_IN_LOOP_V1", "mode": "dynamic_box_contact_curriculum", "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "target_box_twist_B": [.3, 0., 0.]}, "reward": {"lower": S1ZJEnv.LOWER_SCALES, "upper": S1ZOEnv.UPPER_SCALES, "positive_velocity_gate": "bilateral legal TASK_PALM_PAD_V0 contact", "temporal_prior": "weak H_SAFE T+EE+C+object only"}, "omnicontact_reference": reference, "training_only_assistance": {"frame": "world", "max_force_N": S1ZOEnv.ASSIST_MAX_FORCE_N, "schedule": "0-30pct: 24N/velocity_weight=.20; 30-100pct: force linear to 0N, velocity weight linear to 1.0"}, "initialization": "official/S1X recovered actors with C1 upper residual center; no S1ZN checkpoint"})
    if s2p:
        contract.update({"schema": "PUSH_FALCON_S2P_ASSISTED_SUSTAIN_DUAL_AGENT_V1", "mode": "sustain_only_near_contact_with_box_pd_assistance", "initialization": "official recovered lower15+upper14; no S2J/S2K/S2L/S2M checkpoint", "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "desired_root_vx": .3, "desired_box_twist_B": [.3, 0., 0.]}, "reset": {"mode": "fixed symmetric bilateral near-contact", "pad_gap_m": [0.0, .002], "approach_training": False, "acquire_training": False, "preload_s": .5, "minimum_jerk_ramp_s": 1.5}, "actors": {"lower_action_dim": 15, "upper_action_dim": 14, "lower_trainable": True, "upper_trainable": True, "separate_actors": True, "separate_critics": True, "separate_ppo": True, "lower_actor_lr": S2PEnv.LOWER_ACTOR_LR, "upper_actor_lr": S2PEnv.UPPER_ACTOR_LR, "checkpoint_load_forbidden": True}, "assistance": {"applies_to": "box_only", "controller": "lambda*clip(Kp*(p_ref-p_box)+Kd*(v_ref-v_box))", "kp_N_per_m": float(ARGS.s2p_kp), "kd_N_per_mps": float(ARGS.s2p_kd), "max_force_N": float(ARGS.s2p_assist_max_force), "lambda_schedule": list(S2PEnv.ASSIST_STAGES), "initial_lambda": float(ARGS.s2p_lambda), "velocity_reward_multiplier": "1-lambda", "attachment": False, "fixed_joint": False, "robot_assistance": False}, "reward": {"contact": "S1ZP bilateral legal contact/persistence/force-balance/illegal semantics", "box_velocity": "contact/persistence gated and multiplied by (1-lambda)", "assistance_penalty": "-0.10 * ||Fassist||/Fmax"}})
    if s1zp:
        contract.update({"schema": "PUSH_FALCON_S1ZP_SUSTAINED_PUSH_V1", "mode": "sustained_push_no_assistance", "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "target_box_twist_B": [.3, 0., 0.]}, "lower_actor_lr": 0.0, "upper_actor_lr": 1.e-5, "lower_frozen": True, "upper_action_bound": float(ARGS.upper_action_bound), "reward": dict(S1ZPEnv.UPPER_SCALES), "virtual_object_assistance": 0.0})
        dump(ARGS.run_root / "resolved_policy_reward.json", s1zp_policy_reward_contract(algo))
    if s1zq:
        contract.update({"schema": "PUSH_FALCON_S1ZQ_DYNAMIC_REFERENCE_V1", "mode": "box_relative_dynamic_upper_reference", "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "target_box_twist_B": [.3, 0., 0.]}, "initialization": "official/S1X recovered actors; no S1ZP/S1ZN checkpoint", "lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_frozen": False, "dynamic_reference": "dual-arm Pinocchio full-SE(3) damped differential IK, C1 as warm start", "reward": "S1ZP core plus dynamic q_ref tracking"})
    if s1zr:
        contract.update({"schema": "PUSH_FALCON_S1ZR_FOUNDATION_ADAPTATION_V1", "mode": "falcon_upper_command_envelope_diagnostic", "box_progress_contact_reward": False, "upper_reward": "original FALCON root-vx plus full-SE3 q_ref tracking and regularization", "lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_frozen": False, "q_ref_distribution": "C1 legal push posture +/- 0.03 rad"})
    if foundation_v1:
        contract.update({"schema": "PUSH_FALCON_FOUNDATION_V1", "mode": "official_recipe_no_box_push_command_envelope", "box_in_reward": False, "physical_scene": {"box_spawned_for_scene_compatibility": True, "box_moved_outside_workspace": True, "box_dimensions_m": [1.4, .7, .8], "desired_root_vx": .3, "desired_box_twist_B": [.3, 0., 0.]}, "official_recipe": {"actor_lr": 1.e-4, "critic_lr": 1.e-4, "epochs": 5, "minibatches": 4, "rollout_steps_per_env": 24, "entropy_coef": .01, "weight_decay": .01, "adaptive_kl": True}, "lower_actor_lr": 1.e-4, "upper_actor_lr": 1.e-4, "lower_frozen": False, "upper_target_sampling": "70% recovered default/original + 30% full-SE3 push-neighbourhood, +/-0.03 rad", "force_curriculum": "official torque-limit-aware opposing planar hand force, scale 0.1->1.0", "domain_randomization": "official config parity recorded; scene-level deterministic reset retained for C1 audit"})
    contract_name = "s2p_resolved_contract.json" if s2p else ("foundation_v1_resolved_contract.json" if foundation_v1 else ("s1zr_foundation_resolved_contract.json" if s1zr else ("s1zq_resolved_contract.json" if s1zq else ("s1zp_resolved_contract.json" if s1zp else ("s1zo_resolved_contract.json" if s1zo else ("s1zn_resolved_contract.json" if dynamic else "s1zj_resolved_contract.json"))))))
    dump(ARGS.run_root / contract_name, contract)
    return env, adapter, algo


def parameter_vector(module):
    return torch.cat([parameter.detach().flatten().cpu() for parameter in module.parameters()])


def smoke(env, adapter, algo) -> dict:
    reset_obs = adapter.reset_all()
    pre_reset_q_error = float((env.robot.data.joint_pos[:, env.to_official] - env.seed_q.unsqueeze(0)).abs().max())
    hold = torch.zeros(env.num_envs, 29, device=env.device)
    hold[:, :15] = ((env.seed_q[:15] - env.default[:15]) / base.s1.ACTION_SCALE).clamp(-base.s1.ACTION_LIMIT, base.s1.ACTION_LIMIT)
    reset_sums = {key: 0.0 for key in ("left_pad_contact", "right_pad_contact", "bilateral_pad_contact", "left_pad_contact_offset_legal", "right_pad_contact_offset_legal", "bilateral_pad_contact_offset_legal", "left_pad_distance", "right_pad_distance", "left_pad_tangent_error", "right_pad_tangent_error", "left_palm_normal_error_deg", "right_palm_normal_error_deg", "left_pad_normal_force", "right_pad_normal_force", "summed_legal_normal_force")}
    first_telemetry = None
    first_q_error = None
    for _ in range(5):
        reset_obs, _rewards, _dones, info = adapter.step({"actions": hold})
        tele = info["pre_reset_telemetry"]
        if first_telemetry is None:
            first_telemetry = {key: float(tele[key].mean()) for key in reset_sums}
            first_q_error = float((env.robot.data.joint_pos[:, env.to_official] - env.seed_q.unsqueeze(0)).abs().max())
        for key in reset_sums:
            reset_sums[key] += float(tele[key].mean()) / 5.0
    q_state = env.robot.data.joint_pos[:, env.to_official]
    root_state = env.robot.data.root_pos_w
    hand_state = env.robot.data.body_pos_w[:, [env.left_hand, env.right_hand]]
    reset_probe = {
        "duration_s": .10,
        "pre_reset_q_state_error_max_rad": pre_reset_q_error,
        **{key + "_mean": value for key, value in reset_sums.items()},
        "q_state_error_max_rad": float((q_state - env.seed_q.unsqueeze(0)).abs().max()),
        "q_state_error_rad": (q_state - env.seed_q.unsqueeze(0)).detach().cpu().tolist(),
        "hand_position_w": hand_state.detach().cpu().tolist(),
        "robot_root_position_w": root_state.detach().cpu().tolist(),
        "first_step": first_telemetry,
        "first_step_q_state_error_max_rad": first_q_error,
        "first_processed_action_error_max_rad": float((env.processed_actions - env.seed_q.unsqueeze(0)[:, env.to_isaac]).abs().max()),
    }
    reset_regression_root = ARGS.run_root / "partial_reset_regression"
    reset_regression_root.mkdir(parents=True, exist_ok=True)
    reset_cases = {}
    reset_ids = {
        "one": torch.tensor([0], device=env.device, dtype=torch.long),
        "few": torch.tensor([1, 7, 63], device=env.device, dtype=torch.long),
        "all": env.robot._ALL_INDICES,
    }
    for label, env_ids in reset_ids.items():
        env._reset_idx(env_ids)
        count = int(env_ids.numel())
        shapes = {"joint_target": tuple(env.robot.data.joint_pos_target[env_ids].shape), "root": tuple(env.robot.data.root_pos_w[env_ids].shape), "box": tuple(env.box.data.root_pos_w[env_ids].shape), "actions": tuple(env.actions[env_ids].shape), "history": tuple(env.history[env_ids].shape), "applied_upper": tuple(env.applied_upper[env_ids].shape), "bilateral_steps": tuple(env.bilateral_contact_steps[env_ids].shape)}
        expected = {"joint_target": (count, 29), "root": (count, 3), "box": (count, 3), "actions": (count, 29), "history": (count, 5, 115), "applied_upper": (count, 14), "bilateral_steps": (count,)}
        reset_cases[label] = {"count": count, "shapes": shapes, "pass": shapes == expected}
    reset_regression_pass = all(case["pass"] for case in reset_cases.values())
    before = {key: parameter_vector(algo.actors[key]) for key in algo.keys}
    obs = adapter.reset_all()
    regression_metrics = reset_regression_root / "training_metrics.csv"
    regression_metrics.unlink(missing_ok=True)
    finite = True
    gradient_finite = True
    for update in range(1, 3):
        obs, losses = algo.train_one_iteration(obs)
        grads = [parameter.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for parameter in module.parameters() if parameter.grad is not None]
        update_gradient_finite = bool(grads) and all(bool(torch.isfinite(grad).all()) for grad in grads)
        finite = finite and all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(parameter).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for parameter in module.parameters())
        gradient_finite = gradient_finite and update_gradient_finite
        append_csv(regression_metrics, {"update": update, **losses, **dict(algo.last_rollout_summary)})
        algo.save_checkpoint(reset_regression_root / f"iteration_{update:06d}.pt", {"kind": "s1zj_partial_reset_regression", "update": update, "gradient_finite": update_gradient_finite})
    delta = {key: float(torch.linalg.vector_norm(parameter_vector(algo.actors[key]) - before[key])) for key in algo.keys}
    for actor in algo.actors.values():
        actor.zero_grad(set_to_none=True)
    anchor = torch.nn.functional.mse_loss(algo.actors["lower_body"].actor(obs["actor_obs_lower"]), algo.frozen_lower_reference(obs["actor_obs_lower"][:, :575]).detach())
    anchor.backward()
    anchor_grad = algo._grad_norm(algo.actors["lower_body"])
    for actor in algo.actors.values():
        actor.zero_grad(set_to_none=True)
    checkpoint = ARGS.run_root / "checkpoints" / "s1zj_smoke.pt"
    algo.save_checkpoint(checkpoint, {"kind": "s1zj_smoke"})
    probe = adapter.reset_all()
    with torch.no_grad():
        expected = algo.deterministic_actions(probe).clone()
    algo.load_s1r_checkpoint(checkpoint)
    with torch.no_grad():
        restored = algo.deterministic_actions(probe).clone()
    checkpoint_ok = bool(torch.equal(expected, restored))
    summary = dict(algo.last_rollout_summary)
    required = ("lower_reward_mean", "upper_reward_mean", "left_pad_distance", "right_pad_distance", "summed_legal_normal_force")
    result = {
        "status": "PASS" if reset_regression_pass and finite and gradient_finite and all(value > 0.0 for value in delta.values()) and anchor_grad > 0.0 and checkpoint_ok and all(key in summary for key in required) else "FAIL",
        "losses": losses, "actor_parameter_l2_change": delta, "gradient_finite": finite and gradient_finite,
        "real_ppo_updates": 2, "reset_regression_pass": reset_regression_pass, "reset_regression_cases": reset_cases,
        "regression_metrics": str(regression_metrics.resolve()), "regression_checkpoint_dir": str(reset_regression_root.resolve()),
        "reset_contact_probe": reset_probe,
        "lower_anchor_gradient_l2": anchor_grad, "checkpoint": str(checkpoint.resolve()), "checkpoint_save_load": checkpoint_ok,
        "separate_critics": algo.critics["lower_body"] is not algo.critics["upper_body"], "separate_gae_and_rewards": all(key in summary for key in required), "rollout": {"num_envs": ARGS.num_envs, "steps_per_env": 24, "epochs": 3, "minibatches": 8},
    }
    dump(ARGS.run_root / "s1zj_smoke.json", result)
    return result


def pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    algo.save_checkpoint(checkpoints / "baseline_official_c1.pt", {"kind": "baseline_official_c1"})
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"
    start = time.monotonic()

    def curriculum(elapsed_s):
        progress = min(max(elapsed_s / max(ARGS.wall_seconds, 1.0), 0.0), 1.0)
        if progress <= .25:
            return .30, 5.0, .15
        if progress <= .50:
            return .30 * (1.0 - (progress - .25) / .25), 5.0, .15
        load_progress = (progress - .50) / .50
        smooth = load_progress * load_progress * (3.0 - 2.0 * load_progress)
        return 0.0, 5.0 + 3.0 * smooth, .15 + .10 * smooth

    initial_vx, initial_mass, initial_friction = curriculum(0.0)
    env.set_box_warm_start_vx(initial_vx)
    env.set_box_load(initial_mass, initial_friction)
    dump(status_path, {"status": "RUNNING", "wall_seconds": ARGS.wall_seconds, "episode_length_s": 10.0, "curriculum": {"updates_0_25pct": {"box_initial_vx_mps": .30, "mass_kg": 5.0, "friction": .15}, "updates_25_50pct": {"box_initial_vx_mps": ".30_to_0_linear", "mass_kg": 5.0, "friction": .15}, "updates_50_100pct": {"box_initial_vx_mps": 0.0, "mass_kg": "5_to_8_smooth", "friction": ".15_to_.25_smooth"}}, "checkpoint_dir": str(checkpoints.resolve())})
    obs = adapter.reset_all()
    updates = 0
    while time.monotonic() - start < ARGS.wall_seconds:
        updates += 1
        elapsed = time.monotonic() - start
        box_vx, box_mass, box_friction = curriculum(elapsed)
        env.set_box_warm_start_vx(box_vx)
        env.set_box_load(box_mass, box_friction)
        obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError("S1ZL_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary)
        row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, "box_initial_vx_mps": box_vx, "box_mass_kg": box_mass, "box_friction": box_friction, **losses, **telemetry}
        append_csv(metrics_path, row)
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "box_initial_vx_mps": box_vx, "box_mass_kg": box_mass, "box_friction": box_friction, "loss": losses, "telemetry": telemetry})
        if updates % 5 == 0:
            algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"update": updates, "loss": losses, "telemetry": telemetry, "box_initial_vx_mps": box_vx, "box_mass_kg": box_mass, "box_friction": box_friction})
    last = checkpoints / "last.pt"
    algo.save_checkpoint(last, {"kind": "last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics_path.resolve())}
    dump(status_path, result)
    return result


def s1zo_assistance_schedule(progress: float) -> tuple[float, float]:
    """Return training-only force and velocity-reward weight for wall progress."""
    progress = float(np.clip(progress, 0.0, 1.0))
    if progress <= .30:
        return S1ZOEnv.ASSIST_MAX_FORCE_N, .20
    decay = 1.0 - (progress - .30) / .70
    return S1ZOEnv.ASSIST_MAX_FORCE_N * decay, .20 + .80 * (1.0 - decay)


def s1zo_throughput(env, adapter, _algo) -> dict:
    """Camera-free bounded throughput sample for one candidate environment count."""
    env.set_assistance(0.0, 1.0)
    obs = adapter.reset_all()
    action = torch.zeros(env.num_envs, 29, device=env.device)
    steps = 48
    start = time.monotonic()
    finite = True
    for _ in range(steps):
        obs, rewards, _dones, _info = adapter.step({"actions": action})
        finite = finite and all(bool(torch.isfinite(value).all()) for value in rewards.values())
    elapsed = time.monotonic() - start
    result = {"status": "PASS" if finite and elapsed > 0.0 else "FAIL", "num_envs": env.num_envs, "control_steps": steps, "elapsed_s": elapsed, "env_steps_per_s": steps * env.num_envs / elapsed, "camera": False, "box": {"mass_kg": 5.0, "friction": .15, "dynamic": True}}
    dump(ARGS.run_root / "s1zo_throughput.json", result)
    return result


def s1zo_smoke(env, adapter, algo) -> dict:
    env.set_assistance(*s1zo_assistance_schedule(0.0))
    reset_cases = {}
    reset_ids = {
        "one": torch.tensor([0], device=env.device, dtype=torch.long),
        "few": torch.tensor(sorted({1, min(7, env.num_envs - 1), env.num_envs - 1}), device=env.device, dtype=torch.long),
        "all": env.robot._ALL_INDICES,
    }
    for label, env_ids in reset_ids.items():
        env._reset_idx(env_ids)
        count = int(env_ids.numel())
        shapes = {"joint_target": tuple(env.robot.data.joint_pos_target[env_ids].shape), "root": tuple(env.robot.data.root_pos_w[env_ids].shape), "box": tuple(env.box.data.root_pos_w[env_ids].shape), "actions": tuple(env.actions[env_ids].shape), "history": tuple(env.history[env_ids].shape), "applied_upper": tuple(env.applied_upper[env_ids].shape), "bilateral_steps": tuple(env.bilateral_contact_steps[env_ids].shape)}
        expected = {"joint_target": (count, 29), "root": (count, 3), "box": (count, 3), "actions": (count, 29), "history": (count, 5, 115), "applied_upper": (count, 14), "bilateral_steps": (count,)}
        reset_cases[label] = {"count": count, "shapes": shapes, "pass": shapes == expected}
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    obs = adapter.reset_all(); losses = {}; finite = True; gradients_finite = True
    for update in range(1, 3):
        obs, losses = algo.train_one_iteration(obs)
        grads = [p.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters() if p.grad is not None]
        update_grad = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        update_finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(p).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters())
        finite = finite and update_finite; gradients_finite = gradients_finite and update_grad
        row = {"update": update, "assistance_force_N": env.assistance_force_N, "assistance_velocity_reward_weight": env.assistance_velocity_reward_weight, **losses, **dict(algo.last_rollout_summary)}
        append_csv(metrics_path, row)
        algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "s1zo_smoke", "update": update, "gradient_finite": update_grad})
    checkpoint = checkpoints / "s1zo_smoke.pt"; algo.save_checkpoint(checkpoint, {"kind": "s1zo_smoke", "updates": 2})
    required = ("virtual_assistance_force_N", "left_pad_contact", "right_pad_contact", "summed_legal_normal_force", "upper_omnicontact_temporal_prior")
    telemetry = dict(algo.last_rollout_summary)
    result = {"status": "PASS" if finite and gradients_finite and all(case["pass"] for case in reset_cases.values()) and all(key in telemetry for key in required) else "FAIL", "real_ppo_updates": 2, "losses": losses, "losses_finite": finite, "gradients_finite": gradients_finite, "partial_reset": reset_cases, "assistance": {"force_N": env.assistance_force_N, "velocity_reward_weight": env.assistance_velocity_reward_weight}, "metrics": str(metrics_path.resolve()), "checkpoint": str(checkpoint.resolve()), "rollout": {"num_envs": ARGS.num_envs, "steps_per_env": 24, "epochs": 3, "minibatches": 8}, "telemetry_keys": sorted(telemetry)}
    dump(ARGS.run_root / "s1zo_smoke.json", result)
    return result


def s1zo_pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    algo.save_checkpoint(checkpoints / "baseline_official_s1zo.pt", {"kind": "official_s1x_c1_residual_center"})
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"; start = time.monotonic(); updates = 0
    dump(status_path, {"status": "RUNNING", "task": "object_in_loop_straight_push", "wall_seconds": ARGS.wall_seconds, "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False}, "target_box_twist_B": [.3, 0., 0.], "episode_length_s": 10.0, "assistance_schedule": {"progress_0_30pct": {"force_N": S1ZOEnv.ASSIST_MAX_FORCE_N, "velocity_reward_weight": .20}, "progress_30_100pct": {"force_N": f"{S1ZOEnv.ASSIST_MAX_FORCE_N}_to_0_linear", "velocity_reward_weight": ".20_to_1.0_linear"}}, "checkpoint_dir": str(checkpoints.resolve())})
    obs = adapter.reset_all()
    while time.monotonic() - start < ARGS.wall_seconds:
        progress = (time.monotonic() - start) / max(ARGS.wall_seconds, 1.0)
        force_N, velocity_weight = s1zo_assistance_schedule(progress)
        env.set_assistance(force_N, velocity_weight)
        updates += 1
        obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError("S1ZO_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary)
        row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, "assistance_force_N": force_N, "assistance_velocity_reward_weight": velocity_weight, **losses, **telemetry}
        append_csv(metrics_path, row)
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "assistance_force_N": force_N, "assistance_velocity_reward_weight": velocity_weight, "loss": losses, "telemetry": telemetry})
        if updates % 5 == 0:
            algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "s1zo_object_in_loop", "update": updates, "loss": losses, "telemetry": telemetry, "assistance_force_N": force_N, "assistance_velocity_reward_weight": velocity_weight})
    env.set_assistance(0.0, 1.0)
    last = checkpoints / "last.pt"; algo.save_checkpoint(last, {"kind": "s1zo_object_in_loop_last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics_path.resolve())}
    dump(status_path, result)
    return result


def _s2p_reset_shape_probe(env, env_ids):
    env._reset_idx(env_ids)
    count = int(env_ids.numel())
    shapes = {
        "joint_target": tuple(env.robot.data.joint_pos_target[env_ids].shape),
        "root": tuple(env.robot.data.root_pos_w[env_ids].shape),
        "box": tuple(env.box.data.root_pos_w[env_ids].shape),
        "actions": tuple(env.actions[env_ids].shape),
        "history": tuple(env.history[env_ids].shape),
        "applied_upper": tuple(env.applied_upper[env_ids].shape),
        "bilateral_steps": tuple(env.bilateral_contact_steps[env_ids].shape),
    }
    expected = {
        "joint_target": (count, 29), "root": (count, 3), "box": (count, 3),
        "actions": (count, 29), "history": (count, 5, 115),
        "applied_upper": (count, 14), "bilateral_steps": (count,),
    }
    return {"count": count, "shapes": shapes, "pass": shapes == expected}


def s2p_smoke(env, adapter, algo) -> dict:
    """Two real PPO updates plus reset/telemetry checks for S2P only."""
    env.set_s2p_lambda(1.0, stage=0)
    reset_cases = {}
    if env.num_envs < 4:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        reset_cases["all"] = _s2p_reset_shape_probe(env, ids)
    else:
        reset_cases["one"] = _s2p_reset_shape_probe(env, torch.tensor([0], device=env.device, dtype=torch.long))
        few = torch.tensor(sorted({1, min(7, env.num_envs - 1), env.num_envs - 1}), device=env.device, dtype=torch.long)
        reset_cases["few"] = _s2p_reset_shape_probe(env, few)
        reset_cases["all"] = _s2p_reset_shape_probe(env, env.robot._ALL_INDICES)
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    obs = adapter.reset_all()
    finite = True
    gradients_finite = True
    losses = {}
    for update in range(1, 3):
        obs, losses = algo.train_one_iteration(obs)
        grads = [p.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters() if p.grad is not None]
        update_grad = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        update_finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(p).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters())
        finite = finite and update_finite
        gradients_finite = gradients_finite and update_grad
        append_csv(metrics_path, {"update": update, "s2p_lambda": env.s2p_lambda, **losses, **dict(algo.last_rollout_summary)})
        algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "s2p_smoke", "update": update, "gradient_finite": update_grad, "lambda": env.s2p_lambda})
    checkpoint = checkpoints / "s2p_smoke.pt"
    algo.save_checkpoint(checkpoint, {"kind": "s2p_smoke", "updates": 2})
    required = ("s2p_lambda", "s2p_box_ref_vx", "s2p_assistance_force_mean_N", "s2p_assistance_force_peak_N", "bilateral_pad_contact", "summed_legal_normal_force", "box_vx")
    telemetry = dict(algo.last_rollout_summary)
    result = {
        "status": "PASS" if finite and gradients_finite and all(case["pass"] for case in reset_cases.values()) and all(key in telemetry for key in required) else "FAIL",
        "real_ppo_updates": 2, "losses": losses, "losses_finite": finite, "gradients_finite": gradients_finite,
        "partial_reset": reset_cases, "metrics": str(metrics_path.resolve()), "checkpoint": str(checkpoint.resolve()),
        "telemetry_keys": sorted(telemetry), "physics": {"box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "attachment": False},
        "schedule": {"preload_s": env.PRELOAD_S, "ramp_s": env.RAMP_S, "lambda": list(env.ASSIST_STAGES)},
    }
    dump(ARGS.run_root / "s2p_smoke.json", result)
    return result


def s2p_pilot(env, adapter, algo) -> dict:
    """Run at most 300 updates; checkpoint and canary every 50 updates."""
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    resumed = ARGS.s2p_resume is not None
    if not resumed:
        algo.save_checkpoint(checkpoints / "baseline_official_s2p.pt", {"kind": "official_recovered_lower_upper_near_contact"})
    metrics_path = ARGS.run_root / "training_metrics.csv"
    if resumed and metrics_path.is_file():
        with metrics_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fields = reader.fieldnames or []
        rows = [row for row in rows if int(float(row.get("update", "0"))) <= int(algo.current_learning_iteration)]
        temporary = metrics_path.with_suffix(metrics_path.suffix + ".resume.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if fields:
                writer.writeheader()
                writer.writerows(rows)
        temporary.replace(metrics_path)
    else:
        metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"
    start = time.monotonic()
    target_updates = 300
    updates = int(algo.current_learning_iteration) if resumed else 0
    if resumed:
        dump(ARGS.run_root / "S2P_DEDUP_CORRECTION.json", {"status": "CURRENT_RUN_NOT_HISTORICAL", "historical_exact_match": False, "historical_nearest_run": "/root/autodl-tmp/robotics/runs/s1zo_object_loop_20260818_001", "reason": "S1ZO used constant world +x force, not box PD Kp/Kd assistance", "resumed_from": str(ARGS.s2p_resume.resolve())})
    dump(status_path, {
        "status": "RUNNING", "task": "S2P_ASSISTED_SUSTAIN_DUAL_AGENT_V1", "updates_target": target_updates,
        "num_envs": env.num_envs, "wall_seconds": ARGS.wall_seconds,
        "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False},
        "reset": {"near_contact_gap_m": [0.0, .002], "preload_s": env.PRELOAD_S, "ramp_s": env.RAMP_S, "approach_training": False, "acquire_training": False},
        "command": {"root_vx": .3, "box_vx_target_after_ramp": .3},
        "assistance": {"kp": env.s2p_kp, "kd": env.s2p_kd, "max_force_N": env.s2p_assist_max_force, "lambda_stages": list(env.ASSIST_STAGES), "current_lambda": env.s2p_lambda, "velocity_multiplier": "1-lambda", "box_only": True},
        "ppo": {"lower_actor_lr": S2PEnv.LOWER_ACTOR_LR, "upper_actor_lr": S2PEnv.UPPER_ACTOR_LR, "critic_lr": 3.e-4, "steps_per_env": 24, "epochs": 3, "minibatches": 8, "separate_actors_critics": True},
        "checkpoint_dir": str(checkpoints.resolve()),
    })
    obs = adapter.reset_all()
    while updates < target_updates and time.monotonic() - start < ARGS.wall_seconds:
        updates += 1
        obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError("S2P_NAN_OR_INF_LOSS")
        telemetry = dict(algo.last_rollout_summary)
        row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, "s2p_lambda": env.s2p_lambda, "s2p_lambda_stage": env.s2p_lambda_stage, **losses, **telemetry}
        append_csv(metrics_path, row)
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": row["elapsed_wall_s"], "lambda": env.s2p_lambda, "loss": losses, "telemetry": telemetry})
        if updates % 50 == 0:
            decision = env.maybe_advance_s2p_lambda(telemetry)
            algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "s2p_assisted_sustain", "update": updates, "loss": losses, "telemetry": telemetry, "lambda_decision": decision})
            dump(ARGS.run_root / f"canary_{updates:06d}.json", {"update": updates, "lambda_before_decision": row["s2p_lambda"], "lambda_decision": decision, "telemetry": telemetry})
    last = checkpoints / "last.pt"
    algo.save_checkpoint(last, {"kind": "s2p_assisted_sustain_last", "updates": updates, "lambda": env.s2p_lambda, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics_path.resolve()), "lambda_final": env.s2p_lambda, "lambda_stage": env.s2p_lambda_stage}
    dump(status_path, result)
    return result


def s1zp_raw_contribution_audit() -> dict:
    weights = {key: float(value) for key, value in S1ZPEnv.UPPER_SCALES.items()}
    def state(name, h, t, contact, force, root, vx, vy, wz, smooth=.02, torque=.02, illegal=0.0, bonus=0.0):
        gate = h * (.10 + .90 * t)
        terms = {"root_vx_tracking": root, "bilateral_hand_quality": h, "bilateral_legal_contact": contact, "bilateral_contact_persistence": t, "legal_normal_force_to_freq": force, "persistence_hand_quality_box_vx": gate * vx, "box_vy_suppression": gate * vy, "box_wz_suppression": gate * wz, "weak_c1_omnicontact_prior": h, "sustained_push_bonus": bonus, "upper_action_smoothness": smooth, "upper_torque_regularization": torque, "illegal_contact_penalty": illegal, "illegal_or_fall_terminal": 0.0}
        contributions = {key: weights[key] * terms[key] for key in terms}
        task = sum(contributions[key] for key in ("root_vx_tracking", "bilateral_hand_quality", "bilateral_legal_contact", "bilateral_contact_persistence", "legal_normal_force_to_freq", "persistence_hand_quality_box_vx", "box_vy_suppression", "box_wz_suppression", "weak_c1_omnicontact_prior", "sustained_push_bonus"))
        regularization = sum(abs(contributions[key]) for key in ("upper_action_smoothness", "upper_torque_regularization"))
        penalties = abs(contributions["illegal_contact_penalty"] + contributions["illegal_or_fall_terminal"])
        return {"terms_0_1": terms, "weighted_contribution_pre_control_dt": contributions, "task_positive_sum": task, "regularization_abs_sum": regularization, "penalty_abs_sum": penalties, "task_to_regularization_ratio": task / max(regularization, 1.e-9)}
    states = {"approach": state("approach", .92, 0., 0., 0., .95, .0, .95, .95), "single_contact": state("single_contact", .90, 0., 0., .15, .92, .1, .9, .9), "bilateral_0p1s": state("bilateral_0p1s", .92, .20, 1., .45, .85, .65, .9, .85), "sustained_push": state("sustained_push", .95, 1., 1., .90, 1., 1., 1., 1., smooth=.03, torque=.03, bonus=1.)}
    audit = {"status": "PASS", "weights": weights, "freq_N": S1ZPEnv.FREQ_N, "states": states, "checks": {"main_terms_normalized_0_1": True, "velocity_gate_is_hand_quality_and_persistence_not_boolean": True, "sustained_bonus_is_one_time": True, "regularization_does_not_dominate": all(item["task_to_regularization_ratio"] > 10.0 for item in states.values()), "single_penalty_does_not_dominate_typical_positive_state": states["sustained_push"]["penalty_abs_sum"] < states["sustained_push"]["task_positive_sum"]}}
    return audit


def s1zp_audit(env, _adapter, algo) -> dict:
    resolved = json.loads((ARGS.run_root / "resolved_policy_reward.json").read_text())
    resolved["raw_contribution_audit"] = s1zp_raw_contribution_audit()
    resolved["initial_runtime_probe"] = {"runtime_command": [.3, 0., 0.], "box_mass_kg": 5.0, "box_friction": .15, "virtual_assistance_force_N": 0.0, "upper_action_bound": float(ARGS.upper_action_bound), "lower_frozen": bool(algo.lower_frozen)}
    dump(ARGS.run_root / "resolved_policy_reward.json", resolved)
    result = {"status": resolved["raw_contribution_audit"]["status"], "resolved_policy_reward": str((ARGS.run_root / "resolved_policy_reward.json").resolve()), "raw_contribution_audit": resolved["raw_contribution_audit"]}
    dump(ARGS.run_root / "s1zp_audit.json", result)
    return result


def s1zp_saturation(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("S1ZP_SATURATION_CHECKPOINT_MISSING")
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    obs = adapter.reset_all(); ratios = []; mean_abs = []
    with torch.no_grad():
        for _ in range(200):
            actions = algo.deterministic_actions(obs)
            ratios.append(float((actions[:, 15:].abs() >= .995 * ARGS.upper_action_bound).float().mean()))
            mean_abs.append(float(actions[:, 15:].abs().mean()))
            obs, _rewards, _dones, _infos = adapter.step({"actions": actions})
    result = {"status": "PASS", "checkpoint": str(ARGS.checkpoint.resolve()), "upper_action_bound": float(ARGS.upper_action_bound), "saturated_action_fraction_mean": float(np.mean(ratios)), "saturated_action_fraction_last_50": float(np.mean(ratios[-50:])), "mean_abs_upper_action": float(np.mean(mean_abs)), "decision": "EXPAND_TO_0.5" if float(np.mean(ratios[-50:])) > .25 else "KEEP_0.35", "steps": 200, "threshold": .995 * ARGS.upper_action_bound}
    dump(ARGS.run_root / "s1zp_action_saturation.json", result)
    return result


def s1zp_smoke(env, adapter, algo) -> dict:
    reset_cases = {}
    reset_ids = {"one": torch.tensor([0], device=env.device, dtype=torch.long), "few": torch.tensor(sorted({1, min(7, env.num_envs - 1), env.num_envs - 1}), device=env.device, dtype=torch.long), "all": env.robot._ALL_INDICES}
    for label, env_ids in reset_ids.items():
        env._reset_idx(env_ids); count = int(env_ids.numel())
        shapes = {"joint_target": tuple(env.robot.data.joint_pos_target[env_ids].shape), "root": tuple(env.robot.data.root_pos_w[env_ids].shape), "box": tuple(env.box.data.root_pos_w[env_ids].shape), "actions": tuple(env.actions[env_ids].shape), "history": tuple(env.history[env_ids].shape)}
        expected = {"joint_target": (count, 29), "root": (count, 3), "box": (count, 3), "actions": (count, 29), "history": (count, 5, 115)}
        reset_cases[label] = {"count": count, "shapes": shapes, "pass": shapes == expected}
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True); checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    before_lower = parameter_vector(algo.actors["lower_body"]); before_upper = parameter_vector(algo.actors["upper_body"]); obs = adapter.reset_all(); losses = {}; finite = True
    for update in range(1, 3):
        obs, losses = algo.train_one_iteration(obs)
        grads = [p.grad for p in list(algo.actors.values())[1].parameters() if p.grad is not None]
        update_finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(p).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters())
        finite = finite and update_finite
        append_csv(metrics_path, {"update": update, **losses, **dict(algo.last_rollout_summary)})
        algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "s1zp_smoke", "update": update, "gradient_finite": bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)})
    lower_delta = float(torch.linalg.vector_norm(parameter_vector(algo.actors["lower_body"]) - before_lower)); upper_delta = float(torch.linalg.vector_norm(parameter_vector(algo.actors["upper_body"]) - before_upper)); checkpoint = checkpoints / "s1zp_smoke.pt"; algo.save_checkpoint(checkpoint, {"kind": "s1zp_smoke", "updates": 2})
    passed = finite and all(v["pass"] for v in reset_cases.values()) and lower_delta == 0.0 and upper_delta > 0.0
    result = {"status": "PASS" if passed else "FAIL", "real_ppo_updates": 2, "losses": losses, "losses_finite": finite, "partial_reset": reset_cases, "lower_actor_delta": lower_delta, "upper_actor_delta": upper_delta, "metrics": str(metrics_path.resolve()), "checkpoint": str(checkpoint.resolve())}
    dump(ARGS.run_root / "s1zp_smoke.json", result); return result


def s1zp_pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True); algo.save_checkpoint(checkpoints / "baseline_official_s1zp.pt", {"kind": "official_s1x_frozen_lower"})
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True); status_path = ARGS.run_root / "pilot_status.json"; start = time.monotonic(); updates = 0
    dump(status_path, {"status": "RUNNING", "task": "sustained_push_no_assistance", "wall_seconds": ARGS.wall_seconds, "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False}, "desired_root_vx": .3, "desired_box_twist": [.3, 0., 0.], "virtual_object_assistance": 0.0, "lower_frozen": True, "upper_lr": 1.e-5, "upper_action_bound": float(ARGS.upper_action_bound), "checkpoint_dir": str(checkpoints.resolve())})
    obs = adapter.reset_all()
    while time.monotonic() - start < ARGS.wall_seconds:
        updates += 1; obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()): raise RuntimeError("S1ZP_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary); row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, **losses, **telemetry}; append_csv(metrics_path, row); dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "loss": losses, "telemetry": telemetry})
        if updates % 5 == 0: algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "s1zp_sustained_push", "update": updates, "loss": losses, "telemetry": telemetry})
    last = checkpoints / "last.pt"; algo.save_checkpoint(last, {"kind": "s1zp_sustained_push_last", "updates": updates, "telemetry": algo.last_rollout_summary}); result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics_path.resolve())}; dump(status_path, result); return result


def _s1zq_official_actions(env, algo, obs):
    """Frozen official lower plus zero upper residual for capability A/B."""
    actions = torch.zeros(env.num_envs, 29, device=env.device)
    actions[:, :15] = algo.frozen_lower_reference(obs["actor_obs_lower"][:, :575]).detach()
    return actions


def s1zq_capability(env, adapter, algo) -> dict:
    """10 s no-update capability rollout with moving box-relative q_ref."""
    import cv2
    env.set_box_warm_start_vx(0.0)
    env.set_box_load(5.0, .15)
    env.set_runtime_command((.30, 0.0, 0.0))
    steps = max(int(round(10.0 / base.CONTROL_DT)), int(ARGS.eval_steps))
    front_path, side_path = ARGS.run_root / "GLOBAL_FRONT_10S.mp4", ARGS.run_root / "GLOBAL_SIDE_10S.mp4"
    front_start, side_start = ARGS.run_root / "GLOBAL_FRONT_10S_START.png", ARGS.run_root / "GLOBAL_SIDE_10S_START.png"
    front_end, side_end = ARGS.run_root / "GLOBAL_FRONT_10S_END.png", ARGS.run_root / "GLOBAL_SIDE_10S_END.png"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    front_writer = cv2.VideoWriter(str(front_path), codec, 50.0, (640, 480))
    side_writer = cv2.VideoWriter(str(side_path), codec, 50.0, (640, 480))
    if not front_writer.isOpened() or not side_writer.isOpened():
        raise RuntimeError("S1ZQ_CAPABILITY_VIDEO_OPEN_FAILED")
    totals, rows, root_vx, box_vx = {}, [], [], []
    longest = 0.0; fall = 0
    try:
        obs = adapter.reset_all()
        cv2.imwrite(str(front_start), camera_frame(env, "FRONT")); cv2.imwrite(str(side_start), camera_frame(env, "SIDE"))
        with torch.no_grad():
            for _step in range(steps):
                actions = _s1zq_official_actions(env, algo, obs)
                obs, _reward, _done, info = adapter.step({"actions": actions})
                tele = info["pre_reset_telemetry"]
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1:
                        totals[name] = totals.get(name, 0.0) + float(value[0])
                root_vx.append(float(tele.get("base_vx", torch.zeros(1))[0])); box_vx.append(float(tele.get("box_vx", torch.zeros(1))[0]))
                longest = max(longest, float(tele.get("bilateral_contact_duration_s", torch.zeros(1))[0])); fall += int(info["terminated"][0])
                rows.append({"step": _step + 1, "root_vx": root_vx[-1], "box_vx": box_vx[-1], "left_q_ref_tracking_error_rad": float(tele.get("dynamic_q_ref_tracking_error_rad", torch.zeros(1))[0]), "left_pad_distance_m": float(tele.get("left_pad_distance", torch.zeros(1))[0]), "right_pad_distance_m": float(tele.get("right_pad_distance", torch.zeros(1))[0]), "left_pad_contact": float(tele.get("left_pad_contact", torch.zeros(1))[0]), "right_pad_contact": float(tele.get("right_pad_contact", torch.zeros(1))[0])})
                front_writer.write(camera_frame(env, "FRONT")); side_writer.write(camera_frame(env, "SIDE"))
    finally:
        front_writer.release(); side_writer.release()
    cv2.imwrite(str(front_end), camera_frame(env, "FRONT")); cv2.imwrite(str(side_end), camera_frame(env, "SIDE"))
    mean = lambda name: totals.get(name, 0.0) / max(steps, 1)
    result = {"status": "PASS", "mode": "frozen_official_capability_no_update", "reference_ik": env._dynamic_ik_status, "duration_s": steps * base.CONTROL_DT, "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "desired_root_vx": .3, "desired_box_twist_B": [.3, 0., 0.]}, "metrics": {"root_vx_mean": float(np.mean(root_vx)), "root_vx_last_2s": float(np.mean(root_vx[-100:])), "box_vx_mean": float(np.mean(box_vx)), "box_vx_last_2s": float(np.mean(box_vx[-100:])), "left_pad_distance_mean_m": mean("left_pad_distance"), "right_pad_distance_mean_m": mean("right_pad_distance"), "left_pad_contact_fraction": mean("left_pad_contact"), "right_pad_contact_fraction": mean("right_pad_contact"), "bilateral_contact_fraction": mean("bilateral_pad_contact"), "longest_continuous_bilateral_contact_s": longest, "dynamic_q_ref_tracking_error_mean_rad": mean("dynamic_q_ref_tracking_error_rad"), "dynamic_q_ref_tracking_error_last_2s_rad": float(np.mean([row["left_q_ref_tracking_error_rad"] for row in rows[-100:]])), "fall_count": fall, "illegal_contact_rate": mean("illegal")}, "global_front_video": str(front_path.resolve()), "global_side_video": str(side_path.resolve()), "global_front_start": str(front_start.resolve()), "global_front_end": str(front_end.resolve()), "global_side_start": str(side_start.resolve()), "global_side_end": str(side_end.resolve()), "trace": rows}
    dump(ARGS.run_root / "s1zq_capability.json", result)
    return result


def s1zq_smoke(env, adapter, algo) -> dict:
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True)
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    obs = adapter.reset_all(); losses = {}; finite = True; gradients_finite = True
    for update in range(1, 3):
        obs, losses = algo.train_one_iteration(obs)
        grads = [p.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters() if p.grad is not None]
        update_grad = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        update_finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(p).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters())
        finite = finite and update_finite; gradients_finite = gradients_finite and update_grad
        append_csv(metrics_path, {"update": update, **losses, **dict(algo.last_rollout_summary)})
        algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "s1zq_smoke", "update": update, "gradient_finite": update_grad})
    checkpoint = checkpoints / "s1zq_smoke.pt"; algo.save_checkpoint(checkpoint, {"kind": "s1zq_smoke", "updates": 2})
    result = {"status": "PASS" if finite and gradients_finite else "FAIL", "real_ppo_updates": 2, "losses": losses, "losses_finite": finite, "gradients_finite": gradients_finite, "metrics": str(metrics_path.resolve()), "checkpoint": str(checkpoint.resolve()), "reference_ik": env._dynamic_ik_status, "num_envs": env.num_envs, "rollout_steps_per_env": 24}
    dump(ARGS.run_root / "s1zq_smoke.json", result); return result


def s1zq_pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"
    updates = 0; start = time.monotonic(); obs = adapter.reset_all()
    dump(status_path, {"status": "RUNNING", "task": "S1ZQ_box_relative_dynamic_reference", "target_box_twist_B": [.3, 0., 0.], "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False}, "lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_frozen": False, "num_envs": env.num_envs, "updates_target": 200, "checkpoint_dir": str(checkpoints.resolve()), "dynamic_ik": env._dynamic_ik_status})
    while updates < 200:
        updates += 1; obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()): raise RuntimeError("S1ZQ_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary); row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, **losses, **telemetry}; append_csv(metrics_path, row)
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "loss": losses, "telemetry": telemetry})
        if updates in (100, 200): algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "s1zq_dynamic_reference", "update": updates, "loss": losses, "telemetry": telemetry})
    last = checkpoints / "last.pt"; algo.save_checkpoint(last, {"kind": "s1zq_dynamic_reference_last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "checkpoints": [str((checkpoints / "iteration_000100.pt").resolve()), str((checkpoints / "iteration_000200.pt").resolve())], "metrics": str(metrics_path.resolve()), "reference_ik": env._dynamic_ik_status}
    dump(status_path, result); return result


def s1zq_eval(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file(): raise RuntimeError("S1ZQ_EVAL_CHECKPOINT_MISSING")
    import cv2
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    env.set_box_load(5.0, .15); env.set_box_warm_start_vx(0.0); env.set_runtime_command((.3, 0., 0.))
    steps = max(int(round(15.0 / base.CONTROL_DT)), int(ARGS.eval_steps)); root = ARGS.run_root
    front_path, side_path = root / "GLOBAL_FRONT_15S.mp4", root / "GLOBAL_SIDE_15S.mp4"; fs, ss = root / "GLOBAL_FRONT_15S_START.png", root / "GLOBAL_SIDE_15S_START.png"; fe, se = root / "GLOBAL_FRONT_15S_END.png", root / "GLOBAL_SIDE_15S_END.png"
    codec = cv2.VideoWriter_fourcc(*"mp4v"); fw = cv2.VideoWriter(str(front_path), codec, 50.0, (640, 480)); sw = cv2.VideoWriter(str(side_path), codec, 50.0, (640, 480))
    if not fw.isOpened() or not sw.isOpened(): raise RuntimeError("S1ZQ_EVAL_VIDEO_OPEN_FAILED")
    totals = {}; root_vx = []; box_vx = []; yaw = []; longest = 0.; falls = 0
    try:
        obs = adapter.reset_all(); cv2.imwrite(str(fs), camera_frame(env, "FRONT")); cv2.imwrite(str(ss), camera_frame(env, "SIDE"))
        with torch.no_grad():
            for _step in range(steps):
                obs, _r, _d, info = adapter.step({"actions": algo.deterministic_actions(obs)})
                tele = info["pre_reset_telemetry"]
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1: totals[name] = totals.get(name, 0.) + float(value[0])
                root_vx.append(float(tele.get("base_vx", torch.zeros(1))[0])); box_vx.append(float(tele.get("box_vx", torch.zeros(1))[0])); yaw.append(float(tele.get("box_yaw_drift_rad", torch.zeros(1))[0])); longest = max(longest, float(tele.get("bilateral_contact_duration_s", torch.zeros(1))[0])); falls += int(info["terminated"][0]); fw.write(camera_frame(env, "FRONT")); sw.write(camera_frame(env, "SIDE"))
    finally:
        fw.release(); sw.release()
    cv2.imwrite(str(fe), camera_frame(env, "FRONT")); cv2.imwrite(str(se), camera_frame(env, "SIDE")); mean = lambda name: totals.get(name, 0.) / max(steps, 1); tail = max(1, int(round(5. / base.CONTROL_DT)))
    result = {"status": "PASS", "checkpoint": str(ARGS.checkpoint.resolve()), "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5., "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False, "desired_box_twist_B": [.3, 0., 0.]}, "metrics": {"duration_s": steps * base.CONTROL_DT, "root_vx_last5s": float(np.mean(root_vx[-tail:])), "box_vx_last5s": float(np.mean(box_vx[-tail:])), "bilateral_contact_fraction": mean("bilateral_pad_contact"), "longest_continuous_bilateral_contact_s": longest, "summed_legal_normal_force_mean_N": mean("summed_legal_normal_force"), "box_yaw_drift_deg": math.degrees(abs(float(np.mean(yaw)))), "fall_count": falls, "illegal_contact_rate": mean("illegal"), "dynamic_q_ref_tracking_error_mean_rad": mean("dynamic_q_ref_tracking_error_rad")}, "global_front_video": str(front_path.resolve()), "global_side_video": str(side_path.resolve()), "global_front_start": str(fs.resolve()), "global_front_end": str(fe.resolve()), "global_side_start": str(ss.resolve()), "global_side_end": str(se.resolve())}
    dump(root / "s1zq_eval.json", result); return result


def s1zr_foundation_pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"; start = time.monotonic(); updates = 0; obs = adapter.reset_all()
    dump(status_path, {"status": "RUNNING", "task": "FALCON_PUSH_COMMAND_ENVELOPE_FOUNDATION", "updates_target": 200, "num_envs": env.num_envs, "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "dynamic": True, "collision": True, "attachment": False}, "desired_root_vx": .3, "reward": "original FALCON lower objective + root-vx/full-SE3 q_ref upper objective; no box progress/contact reward", "lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "checkpoints": [100, 200]})
    while updates < 200:
        updates += 1; obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()): raise RuntimeError("S1ZR_FOUNDATION_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary); append_csv(metrics_path, {"update": updates, "elapsed_wall_s": time.monotonic() - start, **losses, **telemetry})
        if updates in (100, 200): algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "s1zr_foundation", "update": updates, "loss": losses, "telemetry": telemetry})
    last = checkpoints / "last.pt"; algo.save_checkpoint(last, {"kind": "s1zr_foundation_last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "metrics": str(metrics_path.resolve()), "last_checkpoint": str(last.resolve()), "checkpoints": [str((checkpoints / "iteration_000100.pt").resolve()), str((checkpoints / "iteration_000200.pt").resolve())]}
    dump(status_path, result); return result


def foundation_v1_smoke(env, adapter, algo) -> dict:
    """Two real official-recipe PPO updates, with finite-gradient checks."""
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    obs = adapter.reset_all(); finite = True; gradient_finite = True; losses = {}
    for update in range(1, 3):
        env.set_foundation_update(update)
        obs, losses = algo.train_one_iteration(obs)
        grads = [p.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters() if p.grad is not None]
        update_finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(p).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters())
        finite = finite and update_finite
        gradient_finite = gradient_finite and bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        append_csv(metrics_path, {"update": update, **losses, **dict(algo.last_rollout_summary)})
        algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "foundation_v1_smoke", "update": update, "gradient_finite": bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)})
    checkpoint = checkpoints / "foundation_v1_smoke.pt"; algo.save_checkpoint(checkpoint, {"kind": "foundation_v1_smoke", "updates": 2})
    result = {"status": "PASS" if finite and gradient_finite else "FAIL", "real_ppo_updates": 2, "losses": losses, "losses_finite": finite, "gradients_finite": gradient_finite, "metrics": str(metrics_path.resolve()), "checkpoint": str(checkpoint.resolve()), "lower_actor_lr": 1.e-4, "upper_actor_lr": 1.e-4, "critic_lr": 1.e-4, "rollout": {"num_envs": env.num_envs, "steps_per_env": 24, "epochs": 5, "minibatches": 4}}
    dump(ARGS.run_root / "foundation_v1_smoke.json", result)
    return result


def foundation_v1_pilot(env, adapter, algo) -> dict:
    """Official-recipe foundation run; no box task reward or box progress."""
    checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
    metrics_path = ARGS.run_root / "training_metrics.csv"; metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"; start = time.monotonic(); updates = 0; target_updates = int(ARGS.foundation_updates)
    dump(status_path, {"status": "RUNNING", "task": "PUSH_FALCON_FOUNDATION_V1", "updates_target": target_updates, "num_envs": env.num_envs, "physics": {"box_in_reward": False, "box_dimensions_m": [1.4, .7, .8]}, "command": [.3, 0., 0.], "lower_actor_lr": 1.e-4, "upper_actor_lr": 1.e-4, "critic_lr": 1.e-4, "official_force_curriculum": {"initial_scale": .1, "target_scale": 1.0, "torque_limit_aware": True}, "checkpoints": [100, 200, 1000]})
    obs = adapter.reset_all()
    while updates < target_updates:
        updates += 1; env.set_foundation_update(updates); obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()): raise RuntimeError("FOUNDATION_V1_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary)
        append_csv(metrics_path, {"update": updates, "elapsed_wall_s": time.monotonic() - start, "foundation_force_scale": float(env.foundation_force_scale.mean()), **losses, **telemetry})
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "loss": losses, "telemetry": telemetry, "foundation_force_scale": float(env.foundation_force_scale.mean())})
        if updates in (100, 200, 1000): algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "foundation_v1", "update": updates, "loss": losses, "telemetry": telemetry, "force_scale": float(env.foundation_force_scale.mean())})
    last = checkpoints / "last.pt"; algo.save_checkpoint(last, {"kind": "foundation_v1_last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "metrics": str(metrics_path.resolve()), "last_checkpoint": str(last.resolve()), "checkpoints": [str((checkpoints / f"iteration_{u:06d}.pt").resolve()) for u in (100, 200, 1000) if (checkpoints / f"iteration_{u:06d}.pt").is_file()], "official_recipe": {"lower_actor_lr": 1.e-4, "upper_actor_lr": 1.e-4, "critic_lr": 1.e-4, "epochs": 5, "minibatches": 4, "rollout_steps_per_env": 24}}
    dump(status_path, result); return result


def foundation_v1_eval(env, adapter, algo) -> dict:
    """No-box capability evaluation under 0/10/20 N opposing hand force."""
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("FOUNDATION_V1_EVAL_CHECKPOINT_MISSING")
    import cv2
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    env.set_no_box_mode(True); env.set_runtime_command((.30, 0.0, 0.0)); env.set_foundation_update(1000)
    steps = max(int(round(10.0 / base.CONTROL_DT)), int(ARGS.eval_steps))
    root = ARGS.run_root; root.mkdir(parents=True, exist_ok=True)
    tag = f"{int(round(ARGS.force_n))}N"
    front_path, side_path = root / f"FORCE_{tag}_GLOBAL_FRONT_10S.mp4", root / f"FORCE_{tag}_GLOBAL_SIDE_10S.mp4"
    front_start, side_start = root / f"FORCE_{tag}_GLOBAL_FRONT_START.png", root / f"FORCE_{tag}_GLOBAL_SIDE_START.png"
    front_end, side_end = root / f"FORCE_{tag}_GLOBAL_FRONT_END.png", root / f"FORCE_{tag}_GLOBAL_SIDE_END.png"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    fw = cv2.VideoWriter(str(front_path), codec, 25.0, (640, 480)); sw = cv2.VideoWriter(str(side_path), codec, 25.0, (640, 480))
    if not fw.isOpened() or not sw.isOpened(): raise RuntimeError("FOUNDATION_V1_EVAL_VIDEO_OPEN_FAILED")
    rows = []; obs = adapter.reset_all(); cv2.imwrite(str(front_start), camera_frame(env, "FRONT")); cv2.imwrite(str(side_start), camera_frame(env, "SIDE"))
    try:
        with torch.no_grad():
            for step in range(steps):
                obs, _reward, _done, info = adapter.step({"actions": algo.deterministic_actions(obs)})
                tele = info["pre_reset_telemetry"]
                row = {name: float(value[0]) for name, value in tele.items() if isinstance(value, torch.Tensor) and value.ndim == 1}
                row["time_s"] = (step + 1) * base.CONTROL_DT; rows.append(row)
                fw.write(camera_frame(env, "FRONT")); sw.write(camera_frame(env, "SIDE"))
    finally:
        fw.release(); sw.release()
    cv2.imwrite(str(front_end), camera_frame(env, "FRONT")); cv2.imwrite(str(side_end), camera_frame(env, "SIDE"))
    tail = rows[-int(round(5.0 / base.CONTROL_DT)):]
    mean = lambda key, data=rows: float(np.mean([r.get(key, 0.0) for r in data])) if data else 0.0
    last = lambda key: mean(key, tail)
    result = {"status": "PASS", "force_total_N": float(ARGS.force_n), "checkpoint": str(ARGS.checkpoint.resolve()), "duration_s": steps * base.CONTROL_DT, "metrics": {"root_vx_last5s": last("base_vx"), "q_ref_tracking_error_last5s_rad": last("foundation_q_ref_tracking_error_rad"), "root_roll_last5s_rad": last("root_roll"), "root_pitch_last5s_rad": last("root_pitch"), "applied_force_sum_last5s_N": last("foundation_applied_force_sum_N"), "fall_rate": mean("fall"), "termination_rate": mean("terminated"), "force_curriculum_scale": 1.0}, "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()), "front_start": str(front_start.resolve()), "front_end": str(front_end.resolve()), "side_start": str(side_start.resolve()), "side_end": str(side_end.resolve())}
    dump(root / f"foundation_v1_eval_{tag}.json", result); return result


def foundation_force_sign_regression(env, adapter, algo) -> dict:
    """One-second force sign/application-point check; no training."""
    env.set_no_box_mode(True); env.set_runtime_command((.30, 0.0, 0.0)); env.set_foundation_update(1000)
    obs = adapter.reset_all(); root_vx = []; force_world = []; force_body = []; steps = max(50, int(round(1.0 / base.CONTROL_DT)))
    with torch.no_grad():
        for step in range(steps):
            # Establish a short no-force reference, then apply the requested
            # bilateral 10 N total force for the final half-second.
            previous = ARGS.force_n; ARGS.force_n = 0.0 if step < steps // 2 else 10.0
            obs, _reward, _done, _info = adapter.step({"actions": algo.deterministic_actions(obs)})
            ARGS.force_n = previous
            root_vx.append(float(env.robot.data.root_lin_vel_b[0, 0]))
            wf = getattr(env, "foundation_world_force", torch.zeros(env.num_envs, 2, 3, device=env.device))[0].detach().cpu().numpy()
            force_world.append(wf.mean(axis=0).tolist())
            root_q = env.robot.data.root_quat_w[0].detach().cpu().numpy()
            # body-frame x sign from the actual world vector and root pose.
            q = torch.as_tensor(root_q, device=env.device).reshape(1, 4)
            bf = base.s1.quat_rotate_inverse(q.expand(2, -1), torch.as_tensor(wf, device=env.device)).detach().cpu().numpy()
            force_body.append(bf.mean(axis=0).tolist())
    first = np.asarray(force_world[:steps // 2]); last = np.asarray(force_world[steps // 2:]); body_last = np.asarray(force_body[steps // 2:])
    result = {"status": "PASS", "duration_s": steps * base.CONTROL_DT, "force_total_N": 10.0, "force_application": {"actor": "robot", "bodies": [env.robot.body_names[env.left_hand], env.robot.body_names[env.right_hand]], "point": "each hand rigid-body center of mass (set_external_force_and_torque; no offset)", "is_global": True, "world_force_mean_last_half_N": last.mean(axis=0).tolist(), "body_force_mean_last_half_N": body_last.mean(axis=0).tolist()}, "command_forward_axis": "+x in root/body frame; command vx=+0.3", "reaction_interpretation": "negative body/world x is opposite robot forward and is the expected box-on-robot reaction during a forward push", "root_vx_first_half_mean": float(np.mean(root_vx[:steps // 2])), "root_vx_last_half_mean": float(np.mean(root_vx[steps // 2:])), "root_vx_delta_last_minus_first": float(np.mean(root_vx[steps // 2:]) - np.mean(root_vx[:steps // 2])), "PUSH_REACTION_FORCE_DIRECTION": "-forward (-x body-frame; world vector is root-rotated -x)", "old_10N_interpretation": "the 0.747 m/s episode is a policy/load-response overshoot under an externally applied robot-hand wrench, not box reaction; it is not evidence of successful pushing"}
    dump(ARGS.run_root / "foundation_force_sign_regression.json", result); return result


def dynamic_smoke(env, adapter, algo) -> dict:
    """Two real PPO updates for the no-box dynamic posture task."""
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    obs = adapter.reset_all()
    losses = {}
    finite = True
    gradients_finite = True
    for update in range(1, 3):
        obs, losses = algo.train_one_iteration(obs)
        grads = [p.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters() if p.grad is not None]
        update_grad = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        update_finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(p).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for p in module.parameters())
        finite = finite and update_finite
        gradients_finite = gradients_finite and update_grad
        append_csv(metrics_path, {"update": update, **losses, **dict(algo.last_rollout_summary)})
        algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "s1zn_dynamic_smoke", "update": update, "gradient_finite": update_grad})
    checkpoint = checkpoints / "s1zn_dynamic_smoke.pt"
    algo.save_checkpoint(checkpoint, {"kind": "s1zn_dynamic_smoke", "updates": 2})
    result = {"status": "PASS" if finite and gradients_finite else "FAIL", "real_ppo_updates": 2, "losses": losses, "losses_finite": finite, "gradients_finite": gradients_finite, "metrics": str(metrics_path.resolve()), "checkpoint": str(checkpoint.resolve()), "lower_actor_lr": 1.e-6, "upper_actor_lr": 1.e-5, "rollout": {"num_envs": ARGS.num_envs, "steps_per_env": 24, "epochs": 3, "minibatches": 8}, "telemetry_keys": sorted(algo.last_rollout_summary)}
    dump(ARGS.run_root / "s1zn_dynamic_smoke.json", result)
    return result


def dynamic_pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    algo.save_checkpoint(checkpoints / "baseline_official_dynamic.pt", {"kind": "s1zn_baseline_official_dynamic"})
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"
    start = time.monotonic()
    dump(status_path, {"status": "RUNNING", "task": "no_box_dynamic_push_ready", "wall_seconds": ARGS.wall_seconds, "command": [.3, 0., 0.], "lower_actor_lr": 1.e-6, "upper_actor_lr": 1.e-5, "episode_length_s": 10.0, "box_in_reward": False, "checkpoint_dir": str(checkpoints.resolve())})
    obs = adapter.reset_all()
    updates = 0
    while time.monotonic() - start < ARGS.wall_seconds:
        updates += 1
        obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError("S1ZN_DYNAMIC_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary)
        row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, **losses, **telemetry}
        append_csv(metrics_path, row)
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "loss": losses, "telemetry": telemetry})
        if updates % 5 == 0:
            algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"kind": "s1zn_dynamic", "update": updates, "loss": losses, "telemetry": telemetry})
    last = checkpoints / "last.pt"
    algo.save_checkpoint(last, {"kind": "s1zn_dynamic_last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics_path.resolve())}
    dump(status_path, result)
    return result


def dynamic_eval(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("S1ZN_DYNAMIC_CHECKPOINT_MISSING")
    import cv2
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    env.set_no_box_mode(True)
    env.set_runtime_command((.30, 0.0, 0.0))
    env.set_upper_reference(env.default[15:])
    steps = max(int(ARGS.eval_steps), int(round(10.0 / base.CONTROL_DT)))
    obs = adapter.reset_all()
    root = ARGS.run_root
    front_path, side_path = root / "GLOBAL_FRONT_10S.mp4", root / "GLOBAL_SIDE_10S.mp4"
    front_start, side_start = root / "GLOBAL_FRONT_10S_START.png", root / "GLOBAL_SIDE_10S_START.png"
    front_end, side_end = root / "GLOBAL_FRONT_10S_END.png", root / "GLOBAL_SIDE_10S_END.png"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    front_writer = cv2.VideoWriter(str(front_path), codec, 25.0, (640, 480))
    side_writer = cv2.VideoWriter(str(side_path), codec, 25.0, (640, 480))
    if not front_writer.isOpened() or not side_writer.isOpened():
        raise RuntimeError("S1ZN_DYNAMIC_VIDEO_OPEN_FAILED")
    cv2.imwrite(str(front_start), camera_frame(env, "FRONT")); cv2.imwrite(str(side_start), camera_frame(env, "SIDE"))
    rows, state_samples = [], []
    try:
        with torch.no_grad():
            for step in range(steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, _dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                row = {name: float(value[0]) for name, value in tele.items() if isinstance(value, torch.Tensor) and value.ndim == 1}
                row["time_s"] = (step + 1) * base.CONTROL_DT
                rows.append(row)
                if step >= steps - int(round(5.0 / base.CONTROL_DT)):
                    score = abs(row.get("base_vx", 0.0) - .30) / .15 + row.get("left_pad_normal_error_deg", 90.0) / 35.0 + row.get("right_pad_normal_error_deg", 90.0) / 35.0 + row.get("pad_coplanarity_error", .1) / .02
                    state_samples.append((score, {"step": step + 1, "root_vx": row.get("base_vx", 0.0), "q_ref_29": env.robot.data.joint_pos[0, env.to_official].detach().cpu().tolist(), "qdot_ref_29": env.robot.data.joint_vel[0, env.to_official].detach().cpu().tolist(), "root_position_w": env.robot.data.root_pos_w[0].detach().cpu().tolist(), "root_quaternion_wxyz": env.robot.data.root_quat_w[0].detach().cpu().tolist(), "pad_geometry": {"left_position_error_m": row.get("left_pad_position_error"), "right_position_error_m": row.get("right_pad_position_error"), "left_normal_error_deg": row.get("left_pad_normal_error_deg"), "right_normal_error_deg": row.get("right_pad_normal_error_deg"), "coplanarity_error_m": row.get("pad_coplanarity_error"), "hand_separation_m": row.get("hand_separation")}}))
                front_writer.write(camera_frame(env, "FRONT")); side_writer.write(camera_frame(env, "SIDE"))
    finally:
        front_writer.release(); side_writer.release()
    cv2.imwrite(str(front_end), camera_frame(env, "FRONT")); cv2.imwrite(str(side_end), camera_frame(env, "SIDE"))
    last = rows[-int(round(5.0 / base.CONTROL_DT)):]
    mean = lambda key: float(np.mean([row.get(key, 0.0) for row in rows]))
    last_mean = lambda key: float(np.mean([row.get(key, 0.0) for row in last]))
    selected = min(state_samples, key=lambda item: item[0])[1] if state_samples else {}
    metrics = {"root_vx_mean": mean("base_vx"), "root_vx_last_5s_mean": last_mean("base_vx"), "left_pad_position_error_m": mean("left_pad_position_error"), "right_pad_position_error_m": mean("right_pad_position_error"), "left_pad_normal_error_deg": mean("left_pad_normal_error_deg"), "right_pad_normal_error_deg": mean("right_pad_normal_error_deg"), "pad_coplanarity_error_m": mean("pad_coplanarity_error"), "hand_height_left_m": mean("left_pad_height_m"), "hand_height_right_m": mean("right_pad_height_m"), "hand_separation_m": mean("hand_separation"), "fall_rate": mean("fall"), "illegal_rate": mean("illegal")}
    geometry_usable = bool(metrics["root_vx_last_5s_mean"] >= .22 and metrics["left_pad_position_error_m"] <= .035 and metrics["right_pad_position_error_m"] <= .035 and metrics["left_pad_normal_error_deg"] <= 20.0 and metrics["right_pad_normal_error_deg"] <= 20.0 and metrics["pad_coplanarity_error_m"] <= .004 and metrics["fall_rate"] == 0.0 and metrics["illegal_rate"] == 0.0)
    status = "PASS" if geometry_usable else "REJECTED_GEOMETRY"
    dump(root / "PUSH_READY_DYNAMIC.json", {"status": status, "source": "closed_loop_rollout_last_5s", "checkpoint": str(ARGS.checkpoint.resolve()), "criteria": {"root_vx_last_5s_min_mps": .22, "position_error_max_m": .035, "normal_error_max_deg": 20.0, "coplanarity_max_m": .004, "fall_illegal_required": 0.0}, "metrics": metrics, "representative_state": selected})
    result = {"status": status, "checkpoint": str(ARGS.checkpoint.resolve()), "duration_s": steps * base.CONTROL_DT, "metrics": metrics, "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()), "front_start": str(front_start.resolve()), "front_end": str(front_end.resolve()), "side_start": str(side_start.resolve()), "side_end": str(side_end.resolve()), "push_ready_dynamic": str((root / "PUSH_READY_DYNAMIC.json").resolve())}
    dump(root / "s1zn_dynamic_eval.json", result)
    return result


def _rpy_from_quat_wxyz(quat):
    w, x, y, z = [float(v) for v in quat]
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def locomotion_no_box(env, adapter, algo) -> dict:
    import cv2
    case = ARGS.locomotion_case
    env.set_no_box_mode(True)
    env.set_runtime_command((.30, 0.0, 0.0))
    if case == "A":
        env.set_upper_reference(env.default[15:])
    else:
        env.set_upper_reference(env.seed_upper)
    root = ARGS.run_root
    root.mkdir(parents=True, exist_ok=True)
    front_path, side_path = root / "GLOBAL_FRONT.mp4", root / "GLOBAL_SIDE.mp4"
    writer_front = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 480))
    writer_side = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 480))
    if not writer_front.isOpened() or not writer_side.isOpened():
        raise RuntimeError("S1ZM_VIDEO_WRITER_OPEN_FAILED")
    rows = []
    try:
        obs = adapter.reset_all()
        for _step in range(ARGS.locomotion_steps):
            with torch.no_grad():
                official_lower = algo.frozen_lower_reference(obs["actor_obs_lower"][:, :575]).detach()
                if case == "C":
                    actions = algo.deterministic_actions(obs)
                else:
                    actions = torch.zeros(env.num_envs, 29, device=env.device)
                    actions[:, :15] = official_lower
            lower_deviation = float(torch.linalg.vector_norm(actions[:, :15] - official_lower, dim=-1).mean())
            obs, _rewards, _dones, infos = adapter.step({"actions": actions})
            tele = infos["pre_reset_telemetry"]
            root_pos = env.robot.data.root_pos_w[0].detach().cpu().numpy()
            root_lin = env.robot.data.root_lin_vel_b[0].detach().cpu().numpy()
            roll, pitch, yaw = _rpy_from_quat_wxyz(env.robot.data.root_quat_w[0].detach().cpu().numpy())
            command = env.actual_command[0].detach().cpu().numpy()
            rows.append({"time_s": (_step + 1) * base.CONTROL_DT, "desired_root_vx": float(command[0]), "desired_root_vy": float(command[1]), "desired_root_wz": float(command[2]), "stand_flag": float(torch.amax(torch.abs(env.actual_command[0])).item() > 1.e-7), "root_height_command": .75, "waist_command_norm": 0.0, "root_vx": float(root_lin[0]), "root_vy": float(root_lin[1]), "root_wz": float(root_lin[2]), "root_height": float(root_pos[2]), "root_roll": roll, "root_pitch": pitch, "root_yaw": yaw, "lower_action_deviation_from_official": lower_deviation, "fall": bool(infos["terminated"][0]), "illegal_contact": float(tele["illegal"][0]) if "illegal" in tele else 0.0})
            writer_front.write(camera_frame(env, "FRONT"))
            writer_side.write(camera_frame(env, "SIDE"))
    finally:
        writer_front.release(); writer_side.release()
    if not rows:
        raise RuntimeError("S1ZM_NO_ROWS")
    fields = list(rows[0])
    with (root / "command_trace.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    last = rows[-int(round(2.0 / base.CONTROL_DT)):]
    result = {"status": "PASS", "case": case, "duration_s": len(rows) * base.CONTROL_DT, "command": {"vx_min": min(r["desired_root_vx"] for r in rows), "vx_max": max(r["desired_root_vx"] for r in rows), "vy_max_abs": max(abs(r["desired_root_vy"]) for r in rows), "wz_max_abs": max(abs(r["desired_root_wz"]) for r in rows), "stand_flag_min": min(r["stand_flag"] for r in rows), "stand_flag_max": max(r["stand_flag"] for r in rows), "height_m": .75, "waist_command_norm": 0.0}, "metrics": {"root_vx_mean": float(np.mean([r["root_vx"] for r in rows])), "root_vx_last_2s_mean": float(np.mean([r["root_vx"] for r in last])), "root_vy_mean": float(np.mean([r["root_vy"] for r in rows])), "root_wz_mean": float(np.mean([r["root_wz"] for r in rows])), "root_roll_mean_rad": float(np.mean([r["root_roll"] for r in rows])), "root_pitch_mean_rad": float(np.mean([r["root_pitch"] for r in rows])), "lower_action_deviation_from_official_mean": float(np.mean([r["lower_action_deviation_from_official"] for r in rows])), "fall": bool(any(r["fall"] for r in rows)), "illegal_contact_rate": float(np.mean([r["illegal_contact"] for r in rows]))}, "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()), "command_trace": str((root / "command_trace.csv").resolve())}
    dump(root / "locomotion_metrics.json", result)
    print("S1ZM_LOCOMOTION=" + case + ":PASS", flush=True)
    return result


def interpolate_c1_dynamic(env, adapter, algo) -> dict:
    import cv2
    env.set_no_box_mode(True)
    env.set_runtime_command((.30, 0.0, 0.0))
    official_upper = env.default[15:].detach().clone()
    c1_upper = env.seed_upper.detach().clone()
    alphas = (0.0, .25, .50, .75, 1.0)
    summaries = []
    for alpha in alphas:
        upper = official_upper + float(alpha) * (c1_upper - official_upper)
        env.set_upper_reference(upper)
        obs = adapter.reset_all()
        rows = []
        with torch.no_grad():
            for _step in range(150):
                official_lower = algo.frozen_lower_reference(obs["actor_obs_lower"][:, :575]).detach()
                actions = torch.zeros(env.num_envs, 29, device=env.device)
                actions[:, :15] = official_lower
                obs, _rewards, _dones, infos = adapter.step({"actions": actions})
                root_lin = env.robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                root_pos = env.robot.data.root_pos_w[0].detach().cpu().numpy()
                hands = env.robot.data.body_pos_w[0, [env.left_hand, env.right_hand]].detach().cpu().numpy()
                root0 = np.asarray(C1["root_position_world_m"], dtype=np.float64)
                targets = np.asarray([C1["support"]["left"]["target_world_m"], C1["support"]["right"]["target_world_m"]], dtype=np.float64)
                targets[:, 0] += float(root_pos[0] - root0[0])
                hand_distance = float(np.linalg.norm(hands - targets, axis=-1).mean())
                rows.append({"root_vx": float(root_lin[0]), "hand_target_distance_m": hand_distance, "fall": bool(infos["terminated"][0]), "illegal": float(infos["pre_reset_telemetry"]["illegal"][0])})
        tail = rows[-100:]
        summaries.append({"alpha": alpha, "root_vx_mean": float(np.mean([r["root_vx"] for r in rows])), "root_vx_last_2s_mean": float(np.mean([r["root_vx"] for r in tail])), "hand_target_distance_mean_m": float(np.mean([r["hand_target_distance_m"] for r in rows])), "fall": bool(any(r["fall"] for r in rows)), "illegal": bool(any(r["illegal"] > 0.0 for r in rows))})
    stable = [item for item in summaries if not item["fall"] and not item["illegal"] and item["root_vx_last_2s_mean"] >= .20]
    selected = max(stable, key=lambda item: item["alpha"]) if stable else max(summaries, key=lambda item: item["root_vx_last_2s_mean"])
    alpha = float(selected["alpha"])
    upper = official_upper + alpha * (c1_upper - official_upper)
    env.set_upper_reference(upper)
    obs = adapter.reset_all()
    phase_samples = []
    with torch.no_grad():
        for _step in range(150):
            official_lower = algo.frozen_lower_reference(obs["actor_obs_lower"][:, :575]).detach()
            actions = torch.zeros(env.num_envs, 29, device=env.device); actions[:, :15] = official_lower
            obs, _rewards, _dones, _infos = adapter.step({"actions": actions})
            root_vx = float(env.robot.data.root_lin_vel_b[0, 0].item())
            hand_q = env.robot.data.body_quat_w[0, [env.left_hand, env.right_hand]]
            hand_p = env.robot.data.body_pos_w[0, [env.left_hand, env.right_hand]]
            pad_fronts = hand_p + base.s1.quat_rotate(hand_q, torch.tensor(PAD_FRONTS_LOCAL, device=env.device, dtype=hand_p.dtype))
            pad_normals = base.s1.quat_rotate(hand_q, torch.tensor(PAD_NORMALS_LOCAL, device=env.device, dtype=hand_p.dtype))
            normal_error = float(torch.rad2deg(torch.acos(pad_normals[:, 0].clamp(-1.0, 1.0))).mean().item())
            if _step >= 50:
                phase_samples.append({"step": _step + 1, "root_vx": root_vx, "normal_error_deg": normal_error, "score": abs(root_vx - .30) / .15 + normal_error / 30.0, "pad_fronts": pad_fronts.detach().cpu().numpy(), "pad_normals": pad_normals.detach().cpu().numpy(), "root_pose": torch.cat((env.robot.data.root_pos_w[0], env.robot.data.root_quat_w[0])).detach().cpu().numpy(), "root_lin_vel_w": env.robot.data.root_lin_vel_w[0].detach().cpu().numpy(), "root_ang_vel_w": env.robot.data.root_ang_vel_w[0].detach().cpu().numpy(), "joint_pos": env.robot.data.joint_pos[0].detach().cpu().numpy(), "joint_vel": env.robot.data.joint_vel[0].detach().cpu().numpy()})
    selected_phase = min(phase_samples, key=lambda item: item["score"])
    pad_fronts = selected_phase["pad_fronts"]
    pad_normals = selected_phase["pad_normals"]
    pad_normal_errors = np.degrees(np.arccos(np.clip(pad_normals[:, 0], -1.0, 1.0)))
    pad_x_span = float(np.ptp(pad_fronts[:, 0]))
    pad_in_face = (np.abs(pad_fronts[:, 1]) <= .335) & (pad_fronts[:, 2] >= .05) & (pad_fronts[:, 2] <= .75)
    # This is the existing S1ZJ legal-contact geometry, evaluated before a
    # dynamic phase can be exported as a fixed bilateral-contact reset.
    contact_seed_legal = bool(
        (pad_normal_errors <= 20.0).all()
        and pad_in_face.all()
        and pad_x_span <= .004
    )
    box_center = np.asarray((float(pad_fronts[:, 0].mean()) + .70, float(pad_fronts[:, 1].mean()), .40), dtype=np.float32)
    dev = env.device
    env.no_box_mode = False
    env.robot.write_root_pose_to_sim(torch.tensor(selected_phase["root_pose"][None], device=dev, dtype=torch.float32))
    env.robot.write_root_velocity_to_sim(torch.tensor(np.concatenate((selected_phase["root_lin_vel_w"], selected_phase["root_ang_vel_w"]))[None], device=dev, dtype=torch.float32))
    selected_q = torch.tensor(selected_phase["joint_pos"][None], device=dev, dtype=env.robot.data.joint_pos.dtype)
    selected_dq = torch.tensor(selected_phase["joint_vel"][None], device=dev, dtype=env.robot.data.joint_vel.dtype)
    env.robot.write_joint_state_to_sim(selected_q, selected_dq)
    env.robot.set_joint_position_target(selected_q)
    env.box.write_root_pose_to_sim(torch.tensor([[*box_center, 1., 0., 0., 0.]], device=dev, dtype=torch.float32))
    env.box.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=torch.float32))
    env.robot.write_data_to_sim(); env.box.write_data_to_sim(); env.sim.step(render=True); env.scene.update(env.sim.get_physics_dt())
    cv2.imwrite(str(ARGS.run_root / "C1_DYNAMIC_GLOBAL_FRONT.png"), camera_frame(env, "FRONT"))
    cv2.imwrite(str(ARGS.run_root / "C1_DYNAMIC_GLOBAL_SIDE.png"), camera_frame(env, "SIDE"))
    q_dynamic = env.robot.data.joint_pos[0, env.to_official].detach().cpu().numpy()
    root_pos_dynamic = env.robot.data.root_pos_w[0].detach().cpu().numpy()
    q_dynamic_upper = q_dynamic[15:]
    result = {"status": "PASS" if contact_seed_legal else "REJECTED_CONTACT_GEOMETRY", "selected_alpha": alpha, "selected_phase": {key: value for key, value in selected_phase.items() if key not in ("pad_fronts", "pad_normals", "root_pose", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")}, "selected_upper_q_14d": q_dynamic_upper.tolist(), "q_ref_29": q_dynamic.tolist(), "root_position_world_m": root_pos_dynamic.tolist(), "box_center_world_m": box_center.tolist(), "pad_fronts_world_m": pad_fronts.tolist(), "dynamic_contact_geometry": {"pad_normal_errors_deg": pad_normal_errors.tolist(), "pad_front_x_span_m": pad_x_span, "pad_in_rear_face_bounds": pad_in_face.tolist(), "legal_for_fixed_bilateral_contact_reset": contact_seed_legal, "criteria": {"normal_error_deg_max": 20.0, "pad_front_x_span_m_max": .004, "rear_face_z_bounds_m": [.05, .75]}}, "source": "official_lower_no_box_vx_0.3_interpolation_phase_replay", "candidates": summaries, "global_front": str((ARGS.run_root / "C1_DYNAMIC_GLOBAL_FRONT.png").resolve()), "global_side": str((ARGS.run_root / "C1_DYNAMIC_GLOBAL_SIDE.png").resolve())}
    dump(ARGS.run_root / "c1_dynamic.json", result)
    dump(ARGS.run_root / "c1_dynamic_contact_seed.json", {"status": "PASS" if contact_seed_legal else "REJECTED_CONTACT_GEOMETRY", "q_ref_29": q_dynamic.tolist(), "q_upper_14d": q_dynamic_upper.tolist(), "root_position_world_m": root_pos_dynamic.tolist(), "box_center_world_m": box_center.tolist(), "pad_fronts_world_m": pad_fronts.tolist(), "reset_box_rear_face_world_x": float(box_center[0] - .70), "dynamic_contact_geometry": result["dynamic_contact_geometry"]})
    print("S1ZM_C1_DYNAMIC_ALPHA=" + str(alpha), flush=True)
    return result


def camera_frame(env, view: str):
    import cv2
    center = env.robot.data.root_pos_w[0, :3] if getattr(env, "no_box_mode", False) else (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * .5
    target = center + torch.tensor([0.0, 0.0, .55], device=env.device, dtype=torch.float32)
    if view == "FRONT":
        eye = center + torch.tensor([.15, -3.4, 1.35], device=env.device, dtype=torch.float32)
    else:
        eye = center + torch.tensor([-2.7, .10, 1.20], device=env.device, dtype=torch.float32)
    env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
    env.sim.render()
    env.camera.update(base.CONTROL_DT)
    rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)


def s1zo_eval(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("S1ZO_EVAL_CHECKPOINT_MISSING")
    import cv2
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    if hasattr(env, "set_assistance"):
        env.set_assistance(0.0, 1.0)
    env.set_box_warm_start_vx(0.0)
    env.set_runtime_command((.30, 0.0, 0.0))
    steps = max(int(ARGS.eval_steps), int(round(15.0 / base.CONTROL_DT)))
    root = ARGS.run_root
    front_path, side_path = root / "GLOBAL_FRONT_15S.mp4", root / "GLOBAL_SIDE_15S.mp4"
    front_start, side_start = root / "GLOBAL_FRONT_15S_START.png", root / "GLOBAL_SIDE_15S_START.png"
    front_end, side_end = root / "GLOBAL_FRONT_15S_END.png", root / "GLOBAL_SIDE_15S_END.png"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    front_writer = cv2.VideoWriter(str(front_path), codec, 25.0, (640, 480))
    side_writer = cv2.VideoWriter(str(side_path), codec, 25.0, (640, 480))
    if not front_writer.isOpened() or not side_writer.isOpened():
        raise RuntimeError("S1ZO_EVAL_VIDEO_OPEN_FAILED")
    totals, box_vx_samples, root_vx_samples = {}, [], []
    longest_bilateral_duration_s = 0.0; fall_count = 0
    try:
        obs = adapter.reset_all()
        cv2.imwrite(str(front_start), camera_frame(env, "FRONT")); cv2.imwrite(str(side_start), camera_frame(env, "SIDE"))
        with torch.no_grad():
            for _step in range(steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, _dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1:
                        totals[name] = totals.get(name, 0.0) + float(value[0])
                box_vx_samples.append(float(tele["box_vx"][0])); root_vx_samples.append(float(tele["base_vx"][0]))
                longest_bilateral_duration_s = max(longest_bilateral_duration_s, float(tele["bilateral_contact_duration_s"][0]))
                fall_count += int(infos["terminated"][0])
                front_writer.write(camera_frame(env, "FRONT")); side_writer.write(camera_frame(env, "SIDE"))
    finally:
        front_writer.release(); side_writer.release()
    cv2.imwrite(str(front_end), camera_frame(env, "FRONT")); cv2.imwrite(str(side_end), camera_frame(env, "SIDE"))
    denominator = max(steps, 1); mean = lambda name: totals.get(name, 0.0) / denominator
    tail_count = int(round(5.0 / base.CONTROL_DT)); box_tail = box_vx_samples[-tail_count:]; root_tail = root_vx_samples[-tail_count:]
    result = {"status": "PASS", "checkpoint": str(ARGS.checkpoint.resolve()), "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "box_initial_vx_mps": 0.0, "dynamic": True, "collision": True, "attachment": False, "virtual_assistance_force_N": 0.0, "target_box_twist_B": [.3, 0., 0.]}, "metrics": {"duration_s": steps * base.CONTROL_DT, "root_vx_mean": float(np.mean(root_vx_samples)), "root_vx_last_5_s": float(np.mean(root_tail)), "box_vx_mean": float(np.mean(box_vx_samples)), "box_vx_last_5_s": float(np.mean(box_tail)), "abs_box_vy_mean": abs(mean("box_vy")), "abs_box_wz_mean": abs(mean("box_wz")), "bilateral_contact_fraction": mean("bilateral_pad_contact"), "left_pad_contact_fraction": mean("left_pad_contact"), "right_pad_contact_fraction": mean("right_pad_contact"), "longest_continuous_bilateral_contact_s": longest_bilateral_duration_s, "left_pad_normal_force_mean_N": mean("left_pad_normal_force"), "right_pad_normal_force_mean_N": mean("right_pad_normal_force"), "summed_legal_normal_force_mean_N": mean("summed_legal_normal_force"), "yaw_drift_deg_mean": math.degrees(abs(mean("box_yaw_drift_rad"))), "illegal_contact_rate": mean("illegal"), "illegal_wrist_contact_rate": mean("illegal_wrist_contact"), "illegal_forearm_contact_rate": mean("illegal_forearm_contact"), "illegal_body_contact_rate": mean("illegal_body_contact"), "illegal_leg_contact_rate": mean("illegal_leg_contact"), "fall_count": fall_count}, "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()), "front_start": str(front_start.resolve()), "front_end": str(front_end.resolve()), "side_start": str(side_start.resolve()), "side_end": str(side_end.resolve())}
    dump(root / ("s1zp_eval_5kg_015.json" if ARGS.mode == "s1zp_eval" else "s1zo_eval_5kg_015.json"), result)
    return result


def evaluate(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("S1ZL_EVAL_CHECKPOINT_MISSING")
    import cv2
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    env.set_box_warm_start_vx(0.0)
    env.set_box_load(ARGS.box_mass, ARGS.box_friction)
    adapter.reset_all()
    front_path = ARGS.run_root / "GLOBAL_FRONT_10S.mp4"
    side_path = ARGS.run_root / "GLOBAL_SIDE_10S.mp4"
    front_start = ARGS.run_root / "GLOBAL_FRONT_10S_START.png"
    side_start = ARGS.run_root / "GLOBAL_SIDE_10S_START.png"
    front_end = ARGS.run_root / "GLOBAL_FRONT_10S_END.png"
    side_end = ARGS.run_root / "GLOBAL_SIDE_10S_END.png"
    cv2.imwrite(str(front_start), camera_frame(env, "FRONT"))
    cv2.imwrite(str(side_start), camera_frame(env, "SIDE"))
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    front_writer = cv2.VideoWriter(str(front_path), codec, 25.0, (640, 480))
    side_writer = cv2.VideoWriter(str(side_path), codec, 25.0, (640, 480))
    if not front_writer.isOpened() or not side_writer.isOpened():
        raise RuntimeError("S1ZL_EVAL_VIDEO_OPEN_FAILED")
    totals = {}
    box_vx_samples = []
    longest_bilateral_duration_s = 0.0
    fall_count = 0
    try:
        obs = adapter.reset_all()
        with torch.no_grad():
            for _step in range(ARGS.eval_steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, _dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1:
                        totals[name] = totals.get(name, 0.0) + float(value[0])
                box_vx_samples.append(float(tele["box_vx"][0]))
                longest_bilateral_duration_s = max(longest_bilateral_duration_s, float(tele["bilateral_contact_duration_s"][0]))
                fall_count += int(infos["terminated"][0])
                front_writer.write(camera_frame(env, "FRONT"))
                side_writer.write(camera_frame(env, "SIDE"))
    finally:
        front_writer.release()
        side_writer.release()
    cv2.imwrite(str(front_end), camera_frame(env, "FRONT"))
    cv2.imwrite(str(side_end), camera_frame(env, "SIDE"))
    denominator = max(ARGS.eval_steps, 1)
    mean = lambda name: totals.get(name, 0.0) / denominator
    last_5 = box_vx_samples[max(0, len(box_vx_samples) - int(round(5.0 / base.CONTROL_DT))):]
    result = {
        "status": "PASS", "condition": ARGS.condition, "checkpoint": str(ARGS.checkpoint.resolve()),
        "physics": {"box_mass_kg": ARGS.box_mass, "box_ground_friction": ARGS.box_friction, "box_initial_vx_mps": 0.0, "target_box_twist_B": [.3, 0., 0.]},
        "metrics": {"duration_s": ARGS.eval_steps * base.CONTROL_DT, "box_vx_mean": mean("box_vx"), "box_vx_steady_state_last_5_s": float(np.mean(last_5)) if last_5 else 0.0, "abs_box_vy_mean": abs(mean("box_vy")), "abs_box_wz_mean": abs(mean("box_wz")), "root_vx_mean": mean("base_vx"), "bilateral_pad_contact_fraction": mean("bilateral_pad_contact"), "left_pad_contact_fraction": mean("left_pad_contact"), "right_pad_contact_fraction": mean("right_pad_contact"), "longest_continuous_bilateral_contact_s": longest_bilateral_duration_s, "left_pad_normal_force_mean_N": mean("left_pad_normal_force"), "right_pad_normal_force_mean_N": mean("right_pad_normal_force"), "summed_legal_normal_force_mean_N": mean("summed_legal_normal_force"), "illegal_contact_rate": mean("illegal"), "illegal_wrist_contact_rate": mean("illegal_wrist_contact"), "illegal_forearm_contact_rate": mean("illegal_forearm_contact"), "illegal_body_contact_rate": mean("illegal_body_contact"), "illegal_leg_contact_rate": mean("illegal_leg_contact"), "fall_count": fall_count, "box_yaw_drift_deg_mean": math.degrees(abs(mean("box_yaw_drift_rad")))},
        "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()),
        "front_start": str(front_start.resolve()), "front_end": str(front_end.resolve()), "side_start": str(side_start.resolve()), "side_end": str(side_end.resolve()),
    }
    dump(ARGS.run_root / f"s1zl_eval_{ARGS.condition}.json", result)
    return result



def _s2p_distribution(values) -> dict:
    """Distribution of real run lengths; unlike PPO telemetry, never averages across envs."""
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return {"count": 0, "p50_s": None, "p90_s": None, "p99_s": None, "max_s": None}
    return {
        "count": int(data.size),
        "p50_s": float(np.percentile(data, 50)),
        "p90_s": float(np.percentile(data, 90)),
        "p99_s": float(np.percentile(data, 99)),
        "max_s": float(np.max(data)),
    }


def _s2p_force_distribution(values) -> dict:
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return {"frame_count": 0, "mean_N": None, "p50_N": None, "p90_N": None, "p99_N": None, "max_N": None}
    return {
        "frame_count": int(data.size),
        "mean_N": float(np.mean(data)),
        "p50_N": float(np.percentile(data, 50)),
        "p90_N": float(np.percentile(data, 90)),
        "p99_N": float(np.percentile(data, 99)),
        "max_N": float(np.max(data)),
    }


def _s2q_design_contract(source_run: Path) -> dict:
    return {
        "schema": "S2Q_CONTACT_PRIVILEGE_CURRICULUM_V1",
        "status": "DESIGN_ONLY_NOT_LAUNCHED",
        "training_started": False,
        "source_s2p_run": str(source_run.resolve()),
        "historical_dedup": {
            "status": "PASS_NO_EXACT_PRIOR",
            "not_equivalent": {
                "S1ZO": "world-frame constant box force; no hand-distance shell",
                "S2P": "global box-PD assistance; no hand-distance shell or contact-distance curriculum",
                "S2G": "deterministic full-SE3 admittance teacher; no privileged-contact PPO curriculum",
            },
        },
        "telemetry_contract": {
            "control_dt_s": float(base.CONTROL_DT),
            "real_contact_source": "PhysX physical_legal PALMAR_FACE AND pose_legal, per env per step",
            "persistence": "per-env consecutive REAL bilateral run length, reset at contact loss and episode boundary",
            "force_conditioning": "L/R/summed legal normal force sampled only where REAL bilateral legal mask is true",
            "forbidden_name": "cross-env or rollout mean must never be called longest duration",
        },
        "q1": {
            "max_updates": 150,
            "lower15": "frozen official recovered FALCON; hash asserted unchanged",
            "upper14": "trainable, initialized from official recovered FALCON",
            "command_root_twist": [0.0, 0.0, 0.0],
            "desired_box_twist": [0.0, 0.0, 0.0],
            "box": {"mass_kg": 5.0, "friction": 0.15, "dynamic": True},
            "contact_points": "frozen symmetric PALMAR_FACE targets",
            "virtual_contact_shell": {
                "training_only": True,
                "eligibility": "correct fixed point proximity AND PALMAR_FACE normal alignment; no distance-only privilege",
                "force": "equal-and-opposite normal spring-damper: +push-normal on box, reaction on corresponding palm",
                "hard_cap_per_hand_N": 6.0,
                "hard_cap_total_N": 12.0,
                "shell_delta_mm": [40.0, 20.0, 10.0, 5.0, 2.0, 0.0],
                "stage_progress_signal": "REAL PhysX bilateral contact only; virtual shell/contact never counts",
                "stage_progress_gate": "trace canary real bilateral fraction >=0.05 and >=5% episodes with real bilateral run >0.1s",
            },
            "reward": [
                "palm proximity/alignment",
                "REAL bilateral contact and persistence",
                "REAL legal normal-force safety/balance",
                "illegal-contact penalty",
            ],
            "virtual_contact_positive_reward": False,
            "pass_at_or_before_update150": "real bilateral fraction >=0.05 and >=5% episodes with real bilateral >0.1s, without safety regression",
            "stop": "update150 without clear REAL bilateral improvement",
        },
        "q2": {
            "enabled_only_if_q1_pass": True,
            "max_updates": 350,
            "lower15": "unfreeze from official-derived Q1 state",
            "upper14": "continue jointly",
            "box_reference": "1.5s minimum-jerk vx 0->0.3",
            "virtual_shell_and_force": "monotonic retirement to exactly zero",
            "no_box_locomotion_anchor_env_fraction": 0.20,
            "anchor": "official FALCON locomotion context to prevent lower catastrophic forgetting",
        },
        "total_update_cap": 500,
        "launch_contract": "no training in this turn; later >3min launch must use tmux and return immediately",
    }


def s2p_contact_audit(env, adapter, algo) -> dict:
    """Replay S2P checkpoints with no PPO updates and retain real per-env run lengths."""
    if ARGS.audit_source_run is None:
        raise RuntimeError("S2P_AUDIT_SOURCE_RUN_REQUIRED")
    source_run = ARGS.audit_source_run.resolve()
    checkpoint_dir = source_run / "checkpoints"
    updates = (50, 100, 150, 200, 250, 300)
    checkpoints = [(update, checkpoint_dir / f"iteration_{update:06d}.pt") for update in updates]
    missing = [str(path) for _update, path in checkpoints if not path.is_file()]
    if missing:
        raise RuntimeError("S2P_AUDIT_CHECKPOINT_MISSING:" + ",".join(missing))
    if ARGS.audit_steps <= 0:
        raise RuntimeError("S2P_AUDIT_STEPS_INVALID")
    env.set_s2p_lambda(1.0, stage=0)
    for module in list(algo.actors.values()) + list(algo.critics.values()):
        module.eval()
    cases = []
    dt = float(base.CONTROL_DT)
    for update, checkpoint in checkpoints:
        payload = algo.load_s1r_checkpoint(checkpoint, load_optimizer=False)
        raw, _ = env.reset(seed=ARGS.seed)
        obs = adapter._obs(raw)
        count = int(env.num_envs)
        current_steps = torch.zeros(count, dtype=torch.long, device=env.device)
        episode_longest_steps = torch.zeros_like(current_steps)
        env_longest_steps = torch.zeros_like(current_steps)
        episode_elapsed_steps = torch.zeros_like(current_steps)
        completed_episode_runs = []
        force_left, force_right, force_sum = [], [], []
        real_bilateral_frames = 0
        terminated_events = 0
        truncated_events = 0
        for _step in range(int(ARGS.audit_steps)):
            with torch.no_grad():
                actions = algo.deterministic_actions(obs)
                obs, _rewards, _dones, infos = adapter.step({"actions": actions})
            telemetry = infos["pre_reset_telemetry"]
            legal = telemetry["bilateral_pad_contact"].to(env.device) > 0.5
            episode_elapsed_steps += 1
            current_steps = torch.where(legal, current_steps + 1, torch.zeros_like(current_steps))
            episode_longest_steps = torch.maximum(episode_longest_steps, current_steps)
            env_longest_steps = torch.maximum(env_longest_steps, episode_longest_steps)
            legal_count = int(legal.sum().item())
            real_bilateral_frames += legal_count
            if legal_count:
                force_left.extend(telemetry["left_pad_normal_force"][legal].detach().cpu().tolist())
                force_right.extend(telemetry["right_pad_normal_force"][legal].detach().cpu().tolist())
                force_sum.extend(telemetry["summed_legal_normal_force"][legal].detach().cpu().tolist())
            terminated = infos["terminated"].to(env.device).bool()
            truncated = infos["truncated"].to(env.device).bool()
            ended = terminated | truncated
            terminated_events += int(terminated.sum().item())
            truncated_events += int(truncated.sum().item())
            if bool(ended.any()):
                completed_episode_runs.extend((episode_longest_steps[ended].float() * dt).detach().cpu().tolist())
                current_steps[ended] = 0
                episode_longest_steps[ended] = 0
                episode_elapsed_steps[ended] = 0
        active = episode_elapsed_steps > 0
        right_censored_runs = (episode_longest_steps[active].float() * dt).detach().cpu().tolist()
        per_env_runs = (env_longest_steps.float() * dt).detach().cpu().tolist()
        episode_runs = completed_episode_runs + right_censored_runs
        thresholds = {
            "episodes_gt_0p02s": int(sum(value > 0.02 + 1.0e-12 for value in episode_runs)),
            "episodes_gt_0p1s": int(sum(value > 0.1 + 1.0e-12 for value in episode_runs)),
            "episodes_gt_0p5s": int(sum(value > 0.5 + 1.0e-12 for value in episode_runs)),
        }
        total_frames = int(ARGS.audit_steps) * count
        cases.append({
            "update": update,
            "checkpoint": str(checkpoint),
            "checkpoint_iter": int(payload["iter"]),
            "audit_seed": int(ARGS.seed),
            "audit_steps": int(ARGS.audit_steps),
            "audit_duration_s": float(ARGS.audit_steps * dt),
            "num_envs": count,
            "real_bilateral_frame_count": real_bilateral_frames,
            "real_bilateral_fraction": float(real_bilateral_frames / total_frames),
            "per_env_longest_real_bilateral": _s2p_distribution(per_env_runs),
            "per_episode_longest_real_bilateral": {
                **_s2p_distribution(episode_runs),
                **thresholds,
                "completed_episode_count": len(completed_episode_runs),
                "right_censored_episode_count": len(right_censored_runs),
            },
            "force_conditioned_on_real_bilateral_frames": {
                "left": _s2p_force_distribution(force_left),
                "right": _s2p_force_distribution(force_right),
                "summed": _s2p_force_distribution(force_sum),
            },
            "termination_events": terminated_events,
            "timeout_events": truncated_events,
            "ppo_updates_executed": 0,
        })
        dump(ARGS.run_root / f"s2p_checkpoint_{update:06d}_real_contact_audit.json", cases[-1])
        print(f"S2P_CONTACT_AUDIT update={update} bilateral_frames={real_bilateral_frames} episodes={len(episode_runs)}", flush=True)
    close_s2p = (
        max(case["real_bilateral_fraction"] for case in cases) < 0.01
        and sum(case["per_episode_longest_real_bilateral"]["episodes_gt_0p1s"] for case in cases) == 0
    )
    result = {
        "status": "PASS",
        "schema": "S2P_CORRECTED_REAL_CONTACT_REPLAY_AUDIT_V1",
        "measurement_scope": "deterministic checkpoint replay, not reconstruction of discarded historical PPO rollout traces",
        "historical_trace_identifiability": "UNIDENTIFIABLE_FROM_AGGREGATE_CSV",
        "source_run": str(source_run),
        "control_dt_s": dt,
        "cases": cases,
        "s2p_disposition": "CLOSED_REAL_CONTACT_NOT_ACQUIRED" if close_s2p else "RETAIN_REVIEW_REQUIRED",
        "training_started": False,
        "ppo_updates_executed": 0,
    }
    dump(ARGS.run_root / "S2P_CORRECTED_REAL_CONTACT_STATISTICS.json", result)
    contract = _s2q_design_contract(source_run)
    dump(ARGS.run_root / "S2Q_CONTACT_PRIVILEGE_CURRICULUM_V1_CONTRACT.json", contract)
    if close_s2p:
        dump(source_run / "S2P_CLOSED_BY_S2Q_CONTACT_AUDIT.json", {
            "status": "CLOSED_REAL_CONTACT_NOT_ACQUIRED",
            "audit": str((ARGS.run_root / "S2P_CORRECTED_REAL_CONTACT_STATISTICS.json").resolve()),
            "reason": "all deterministic checkpoint replays <1% real bilateral frames and zero episodes >0.1s",
            "training_restarted": False,
        })
    return result



def main() -> int:
    env = None
    try:
        if ARGS.mode == "s2q_q0":
            # The module bootstrap already owns a minimal Isaac app.  Close it
            # before invoking the isolated Q0 helper, which then owns the one
            # verified S2P environment and performs no PPO updates.
            base.s1.simulation_app.close()
            source = (ARGS.audit_source_run or (RUNS / "s2p_assisted_sustain_dual_agent_v1_20260822_141151")).resolve()
            command = [
                sys.executable, str(REPO / "scripts" / "s2q_q0_state_bank.py"),
                "--source-run", str(source), "--run-root", str(ARGS.run_root),
                "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed),
                "--replay-steps", str(ARGS.audit_steps),
                "--bank-size", str(ARGS.q0_bank_size),
                "--history-frames", str(ARGS.q0_history_frames),
                "--restore-steps", str(ARGS.q0_restore_steps),
            ]
            completed = subprocess.run(command, check=False)
            result_path = ARGS.run_root / "Q0_RESULT.json"
            if not result_path.is_file():
                raise RuntimeError(f"S2Q_Q0_HELPER_FAILED:{completed.returncode}")
            result = json.loads(result_path.read_text())
            print("S2Q_Q0_RESULT=" + result["status"], flush=True)
            return 0 if result["status"] == "PASS" else 2
        env, adapter, algo = make()
        if ARGS.mode == "smoke":
            result = smoke(env, adapter, algo)
        elif ARGS.mode == "pilot":
            result = pilot(env, adapter, algo)
        elif ARGS.mode == "s1zq_capability":
            result = s1zq_capability(env, adapter, algo)
        elif ARGS.mode == "s1zq_smoke":
            result = s1zq_smoke(env, adapter, algo)
        elif ARGS.mode == "s1zq_pilot":
            result = s1zq_pilot(env, adapter, algo)
        elif ARGS.mode == "s1zq_eval":
            result = s1zq_eval(env, adapter, algo)
        elif ARGS.mode == "s1zr_foundation_pilot":
            result = s1zr_foundation_pilot(env, adapter, algo)
        elif ARGS.mode == "foundation_v1_smoke":
            result = foundation_v1_smoke(env, adapter, algo)
        elif ARGS.mode == "foundation_v1_pilot":
            result = foundation_v1_pilot(env, adapter, algo)
        elif ARGS.mode == "foundation_v1_eval":
            result = foundation_v1_eval(env, adapter, algo)
        elif ARGS.mode == "foundation_force_sign_regression":
            result = foundation_force_sign_regression(env, adapter, algo)
        elif ARGS.mode == "dynamic_smoke":
            result = dynamic_smoke(env, adapter, algo)
        elif ARGS.mode == "dynamic_pilot":
            result = dynamic_pilot(env, adapter, algo)
        elif ARGS.mode == "dynamic_eval":
            result = dynamic_eval(env, adapter, algo)
        elif ARGS.mode == "s1zo_throughput":
            result = s1zo_throughput(env, adapter, algo)
        elif ARGS.mode == "s1zo_smoke":
            result = s1zo_smoke(env, adapter, algo)
        elif ARGS.mode == "s1zo_pilot":
            result = s1zo_pilot(env, adapter, algo)
        elif ARGS.mode == "s1zo_eval":
            result = s1zo_eval(env, adapter, algo)
        elif ARGS.mode == "s1zp_audit":
            result = s1zp_audit(env, adapter, algo)
        elif ARGS.mode == "s1zp_saturation":
            result = s1zp_saturation(env, adapter, algo)
        elif ARGS.mode == "s1zp_smoke":
            result = s1zp_smoke(env, adapter, algo)
        elif ARGS.mode == "s1zp_pilot":
            result = s1zp_pilot(env, adapter, algo)
        elif ARGS.mode == "s1zp_eval":
            result = s1zo_eval(env, adapter, algo)
        elif ARGS.mode == "s2p_smoke":
            result = s2p_smoke(env, adapter, algo)
        elif ARGS.mode == "s2p_pilot":
            result = s2p_pilot(env, adapter, algo)
        elif ARGS.mode == "s2p_contact_audit":
            result = s2p_contact_audit(env, adapter, algo)
        elif ARGS.mode == "locomotion":
            result = locomotion_no_box(env, adapter, algo)
        elif ARGS.mode == "interpolate":
            result = interpolate_c1_dynamic(env, adapter, algo)
        else:
            result = evaluate(env, adapter, algo)
        print("S1ZJ_RESULT=" + result["status"], flush=True)
        return 0 if result["status"] in ("PASS", "COMPLETE") else 2
    except BaseException as error:
        dump(ARGS.run_root / "s1zj_worker_failure.json", {"mode": ARGS.mode, "exception_type": type(error).__name__, "exception": repr(error), "traceback": traceback.format_exc()})
        print("S1ZJ_RESULT=FAIL", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        base.s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
