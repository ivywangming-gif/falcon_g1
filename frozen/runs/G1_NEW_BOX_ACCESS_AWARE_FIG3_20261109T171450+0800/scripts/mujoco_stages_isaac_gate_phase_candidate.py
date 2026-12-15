#!/usr/bin/env python3
"""S2-S4 formal stages for the hardware-disarmed G1 MuJoCo campaign.

This module is intentionally an orchestration layer.  The frozen C4 actor,
the original observation builder/normalizer, FALCON ONNX runtime, q_upper,
Palm V2 scene, external PD, and command limiter remain in ``mujoco_campaign``
and the copied deployment runtime.  No hardware interface is imported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import mujoco
import os
from pathlib import Path
import shutil
import sys
import time
from collections import deque
from typing import Any, Iterable, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import mujoco_campaign as mc  # noqa: E402

# The fixed deployment tree is already placed on sys.path by mujoco_campaign.
from planner.access_aware_planner import (  # noqa: E402
    BoxGeometry,
    BoxPose,
    Obstacle,
    astar_base_path,
)
from runtime.reposition_controller import RepositionExecutor  # noqa: E402


CONFIG_PATH = ROOT / "config/g1_29dof_falcon.yaml"
Q_UPPER_PATH = ROOT / "config/golden_q_upper.json"
C4_PATH = ROOT / "models/C4_checkpoint_3100.pt"
FALCON_PATH = ROOT / "models/falcon_g1_29dof.onnx"
FROZEN_ROBOT_XML = ROOT / "scenes/g1_29dof_old_freebase_palm_v2.xml"
ISAAC_RUNTIME_ADAPTER_XML = Path(
    "/home/ivy/robotics/runs/G1_RA_L_MUJOCO_SIM2SIM_20261104T195410+0800/"
    "artifacts/generated_xml/palm_v2_robot_isaac_runtime_adapter.xml"
)
HISTORICAL_SEMANTIC_ROBOT_XML = Path(
    "/home/ivy/robotics/runs/u300_falcon_object_push_sim2sim_10h_v8/"
    "work/upstream_instrumented/humanoidverse/data/robots/g1/"
    "g1_29dof_old_freebase_palm_v2_semantic.xml"
)
ROBOT_VARIANT = os.environ.get("MUJOCO_ROBOT_VARIANT", "FROZEN_PALM_V2").strip().upper()
_LOCAL_BANK_PATH = ROOT / "inputs/PUSH_MOVING_SNAPSHOT_BANK.npz"
_HANDOFF_BANK_PATH = Path("/home/ivy/robotics/runs/C4_OBS_DR_RECOVERY_500_20261103T082402+0800/inputs/PUSH_MOVING_SNAPSHOT_BANK.npz")
BANK_PATH = _LOCAL_BANK_PATH if _LOCAL_BANK_PATH.is_file() else _HANDOFF_BANK_PATH
FULL_D1_PATH = ROOT / "inputs/FULL_D1_STARTUP_TUPLES.json"
FIG3_PLAN_PATH = ROOT / "inputs/FIG3_P1_PLAN.json"
OBS_CONFIG_PATH = ROOT / "inputs/OBS_DR_FINAL_CONFIG.json"
HISTORICAL_STATIC_CONTRACT_PATH = Path(
    "/home/ivy/robotics/runs/u300_falcon_object_push_sim2sim_10h_v8/"
    "contracts/HISTORICAL_REAR_PUSH_INITIALIZATION.json"
)
RESULTS = ROOT / "results"
VIDEO_DIR = ROOT / "videos"
XML_DIR = ROOT / "artifacts/generated_xml"

CONTACT_THRESHOLD_N = 1.0
TARGET_STRAIGHT_M = 1.0
SMOKE_STRAIGHT_M = 0.5
GAIT_CYCLE_S = 1.6
HIGH_LEVEL_DT = 0.1
HIGH_LEVEL_TICKS = int(round(HIGH_LEVEL_DT / mc.PHYSICS_DT))
FALCON_DECIMATION = int(round(mc.PHYSICS_HZ / mc.FALCON_HZ))


def active_robot_source() -> tuple[Path | None, str]:
    """Resolve the Isaac-runtime adapter while retaining an explicit legacy mode."""
    if ROBOT_VARIANT in ("", "FROZEN", "FROZEN_PALM_V2", "ISAAC_RUNTIME_ADAPTER"):
        if not ISAAC_RUNTIME_ADAPTER_XML.is_file():
            raise FileNotFoundError(f"Isaac runtime MuJoCo adapter is missing: {ISAAC_RUNTIME_ADAPTER_XML}")
        return ISAAC_RUNTIME_ADAPTER_XML, "ISAAC_RUNTIME_ADAPTER"
    if ROBOT_VARIANT in ("FROZEN_AUTHORED", "LEGACY_FROZEN", "FROZEN_PALM_V2_AUTHORED"):
        return None, "FROZEN_PALM_V2_AUTHORED"
    if ROBOT_VARIANT in ("HISTORICAL_SEMANTIC", "SEMANTIC_HISTORICAL"):
        if not HISTORICAL_SEMANTIC_ROBOT_XML.is_file():
            raise FileNotFoundError(f"historical semantic candidate is missing: {HISTORICAL_SEMANTIC_ROBOT_XML}")
        return HISTORICAL_SEMANTIC_ROBOT_XML, "HISTORICAL_SEMANTIC"
    raise ValueError(f"unsupported MUJOCO_ROBOT_VARIANT={ROBOT_VARIANT!r}")


def variant_suffix() -> str:
    return "frozen" if ROBOT_VARIANT in ("", "FROZEN", "FROZEN_PALM_V2") else ROBOT_VARIANT.lower()


def configured_init_mode() -> str:
    """Resolve the physical reset contract for this invocation.

    Formal stages use the historical static PUSH_ROOT/BOX_START reset by
    default.  The moving snapshot bank remains available only when explicitly
    requested for matched-state diagnostics.
    """
    value = os.environ.get("MUJOCO_INIT_MODE", "STATIC_HISTORICAL").strip().upper()
    aliases = {
        "STATIC": "STATIC_HISTORICAL",
        "HISTORICAL_STATIC": "STATIC_HISTORICAL",
        "MOVING": "MOVING_SNAPSHOT",
        "SNAPSHOT": "MOVING_SNAPSHOT",
    }
    value = aliases.get(value, value)
    if value not in ("STATIC_HISTORICAL", "MOVING_SNAPSHOT"):
        raise ValueError(f"unsupported MUJOCO_INIT_MODE={value!r}")
    return value

ISAACLAB_JOINT_ORDER = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint",
    "right_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
# The bank stores vectors in Isaac Lab articulation order.  To materialize the
# official FALCON/C4 canonical vector, index the Isaac vector once per
# canonical name.  The inverse permutation (canonical index per Isaac name)
# is a different mapping and must not be used here.
ISAAC_TO_OFFICIAL = np.asarray(
    [ISAACLAB_JOINT_ORDER.index(name) for name in mc.CANONICAL_JOINTS],
    dtype=np.int64,
)

FACE_TANGENTS = {
    "rear": np.asarray((1.0, 0.0), dtype=np.float64),
    "front": np.asarray((-1.0, 0.0), dtype=np.float64),
    "right": np.asarray((0.0, 1.0), dtype=np.float64),
    "left": np.asarray((0.0, -1.0), dtype=np.float64),
}
FACE_YAWS = {"rear": 0.0, "front": math.pi, "right": math.pi / 2.0, "left": -math.pi / 2.0}


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mc.jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_historical_static_contract() -> dict[str, Any]:
    """Load and validate the unchanged historical physical reset contract."""
    payload = load_json(HISTORICAL_STATIC_CONTRACT_PATH)
    if payload.get("schema") != "HISTORICAL_REAR_PUSH_INITIALIZATION.v1":
        raise RuntimeError(f"unexpected static reset contract schema: {payload.get('schema')!r}")
    rigid = payload.get("rigid_box", {})
    robot = payload.get("robot", {})
    dims = np.asarray(rigid.get("dimensions_m", []), dtype=np.float64).reshape(3)
    box_center = np.asarray(rigid.get("initial_center_world_m", []), dtype=np.float64).reshape(3)
    box_quat = np.asarray(rigid.get("initial_quaternion_wxyz", []), dtype=np.float64).reshape(4)
    root_pos = np.asarray(robot.get("root_position_world_m", []), dtype=np.float64).reshape(3)
    root_quat = np.asarray(robot.get("root_quaternion_wxyz", []), dtype=np.float64).reshape(4)
    q = np.asarray(robot.get("joint_position_29d", []), dtype=np.float64).reshape(29)
    if not all(np.isfinite(value).all() for value in (dims, box_center, box_quat, root_pos, root_quat, q)):
        raise ValueError("historical static reset contract contains non-finite values")
    if np.any(dims <= 0.0) or abs(float(np.linalg.norm(box_quat)) - 1.0) > 1e-5 or abs(float(np.linalg.norm(root_quat)) - 1.0) > 1e-5:
        raise ValueError("historical static reset contract has invalid geometry or quaternion")
    if str(payload.get("timing", {}).get("physics_dt_s")) not in ("0.005", "0.0050"):
        raise ValueError("historical static reset contract physics dt is not 5 ms")
    return {
        "payload": payload,
        "dimensions_m": dims,
        "box_center": box_center,
        "box_quat": box_quat,
        "root_pos": root_pos,
        "root_quat": root_quat,
        "q": q,
        "sha256": hashlib.sha256(HISTORICAL_STATIC_CONTRACT_PATH.read_bytes()).hexdigest(),
    }


def wrap(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


def rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.asarray(((c, -s), (s, c)), dtype=np.float64)


def quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.asarray(left, dtype=np.float64).reshape(4)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float64).reshape(4)
    return np.asarray((
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ), dtype=np.float64)


def quat_yaw(quat: np.ndarray) -> float:
    return mc.yaw_from_quat_wxyz(np.asarray(quat, dtype=np.float64).reshape(4))


def zquat(yaw: float) -> np.ndarray:
    return mc.quat_z(float(yaw))


def canonical_face_root(
    snapshot_root: np.ndarray,
    snapshot_box: np.ndarray,
    face: str,
    dimensions: np.ndarray,
) -> np.ndarray:
    """Copy the source `_apply_unified_face_transform` root-only operation."""
    if face not in FACE_YAWS:
        raise ValueError(face)
    box_yaw = quat_yaw(snapshot_box[3:7])
    rel_box = rot2(-box_yaw) @ (snapshot_root[:2] - snapshot_box[:2])
    length, width = [float(v) for v in np.asarray(dimensions, dtype=np.float64)[:2]]
    rear_origin = np.asarray((-length / 2.0, 0.0), dtype=np.float64)
    rear_relative = rel_box - rear_origin
    origins = {
        "rear": np.asarray((-length / 2.0, 0.0), dtype=np.float64),
        "front": np.asarray((length / 2.0, 0.0), dtype=np.float64),
        "right": np.asarray((0.0, -width / 2.0), dtype=np.float64),
        "left": np.asarray((0.0, width / 2.0), dtype=np.float64),
    }
    face_yaw = FACE_YAWS[face]
    relative = origins[face] + rot2(face_yaw) @ rear_relative
    result = np.asarray(snapshot_root, dtype=np.float64).copy()
    result[:2] = snapshot_box[:2] + rot2(box_yaw) @ relative
    result[3:7] = quat_mul(zquat(face_yaw), snapshot_root[3:7])
    return result


def historical_static_face_root(
    static_root: np.ndarray,
    static_box: np.ndarray,
    face: str,
    dimensions: np.ndarray,
) -> np.ndarray:
    """Apply the source static-reset face transform without cancelling D1 offsets.

    The historical reset defines the rear relative root offset at nominal box
    dimensions.  Full-D1 then changes only the face-normal box half-extent;
    the nominal rear-relative residual must therefore be held fixed while the
    tuple-sized face origin changes.  Recomputing that residual from tuple
    dimensions incorrectly cancels the intended root shift.
    """
    if face not in FACE_YAWS:
        raise ValueError(face)
    box_yaw = quat_yaw(static_box[3:7])
    rel_box = rot2(-box_yaw) @ (np.asarray(static_root[:2]) - np.asarray(static_box[:2]))
    nominal_rear_origin = np.asarray((-float(mc.NOMINAL_DIMS[0]) / 2.0, 0.0), dtype=np.float64)
    rear_relative_nominal = rel_box - nominal_rear_origin
    length, width = [float(v) for v in np.asarray(dimensions, dtype=np.float64)[:2]]
    origins = {
        "rear": np.asarray((-length / 2.0, 0.0), dtype=np.float64),
        "front": np.asarray((length / 2.0, 0.0), dtype=np.float64),
        "right": np.asarray((0.0, -width / 2.0), dtype=np.float64),
        "left": np.asarray((0.0, width / 2.0), dtype=np.float64),
    }
    face_yaw = FACE_YAWS[face]
    relative = origins[face] + rot2(face_yaw) @ rear_relative_nominal
    result = np.asarray(static_root, dtype=np.float64).copy()
    result[:2] = static_box[:2] + rot2(box_yaw) @ relative
    result[3:7] = quat_mul(zquat(face_yaw), static_root[3:7])
    return result


def rotate_world_velocity(velocity: np.ndarray, yaw: float) -> np.ndarray:
    result = np.asarray(velocity, dtype=np.float64).reshape(6).copy()
    result[:2] = rot2(yaw) @ result[:2]
    result[3:5] = rot2(yaw) @ result[3:5]
    return result


def load_bank() -> dict[str, np.ndarray]:
    values = dict(np.load(BANK_PATH, allow_pickle=False))
    required = {
        "robot_root_pose_w", "robot_root_velocity_w", "robot_joint_pos_isaac",
        "robot_joint_vel_isaac", "target_isaac", "box_root_pose_w",
        "box_root_velocity_w", "falcon_history_frames", "last_falcon_action",
        "gait_phase", "last_high_level_command", "last_residual_action",
        "rate_limiter_state", "q_upper_target",
    }
    missing = required.difference(values)
    if missing:
        raise RuntimeError(f"moving snapshot bank missing fields: {sorted(missing)}")
    if int(values["robot_root_pose_w"].shape[0]) < 16:
        raise RuntimeError("moving snapshot bank is shorter than the validated 16-state bank")
    return values


def load_tuple_bank() -> dict[str, Any]:
    return mc.load_tuple_bank(FULL_D1_PATH)


def tuple_dimensions(tuple_payload: Mapping[str, Any] | None) -> np.ndarray:
    if tuple_payload is None:
        return mc.NOMINAL_DIMS.copy()
    return np.asarray(tuple_payload["physics"]["dimensions_m"], dtype=np.float64).reshape(3)


def tuple_metadata(tuple_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if tuple_payload is None:
        return {
            "tuple_index": "nominal",
            "nominal_anchor": True,
            "dimensions_m": mc.NOMINAL_DIMS.tolist(),
            "mass_kg": 5.0,
            "box_ground_mu_target": 0.15,
            "com_offset_m": [0.0, 0.0, 0.0],
            "diagonal_inertia": [0.4708333333333334, 0.0, 0.0, 0.0, 1.1427083333333334, 0.0, 0.0, 0.0, 1.0802083333333334],
            "runtime_geometry_mutation": False,
        }
    physics = dict(tuple_payload["physics"])
    return {
        "tuple_index": int(tuple_payload["tuple_index"]),
        "nominal_anchor": bool(physics.get("nominal_anchor", False)),
        **physics,
    }


def tuple_xml(tuple_payload: Mapping[str, Any] | None, *, obstacles: Sequence[Mapping[str, Any]] | None = None, tag: str = "s2") -> tuple[Path, dict[str, Any]]:
    meta = tuple_metadata(tuple_payload)
    index = str(meta["tuple_index"])
    obstacle_tag = "obstacles" if obstacles else "plain"
    robot_source, robot_variant = active_robot_source()
    path = XML_DIR / f"{tag}_{variant_suffix()}_{index}_{obstacle_tag}.xml"
    # The scene XML is cached by tuple and obstacle set.  Rendering capacity is
    # intentionally outside the physics contract, so invalidate the cache when
    # a caller requests a different offscreen framebuffer.  Without this check
    # a prior 960x600 scene silently caps later 1920x1080 video renders.
    requested_framebuffer = (
        int(os.environ.get("MUJOCO_VIDEO_OFFWIDTH", "960")),
        int(os.environ.get("MUJOCO_VIDEO_OFFHEIGHT", "600")),
    )
    cached_framebuffer = None
    if path.is_file():
        try:
            cached_root = ET.parse(path).getroot()
            cached_global = cached_root.find("./visual/global")
            if cached_global is not None and "offwidth" in cached_global.attrib and "offheight" in cached_global.attrib:
                cached_framebuffer = (
                    int(cached_global.attrib["offwidth"]),
                    int(cached_global.attrib["offheight"]),
                )
        except (OSError, ValueError, ET.ParseError):
            cached_framebuffer = None
    if not path.is_file() or cached_framebuffer != requested_framebuffer:
        scene = mc.generate_scene_xml(
            tuple_payload=tuple_payload,
            face="rear",
            include_box=True,
            obstacles=obstacles,
            robot_source_path=robot_source,
            output_path=path,
        )
    else:
        scene = {
            "path": str(path),
            "tuple_index": meta["tuple_index"],
            "obstacles": list(obstacles or []),
            "robot_variant": robot_variant,
            "robot_source_path": str(robot_source or FROZEN_ROBOT_XML),
        }
    return path, scene


def plan_state_from_bank(
    plant: mc.Plant,
    falcon: mc.FalconRuntime,
    tuple_payload: Mapping[str, Any] | None,
    *,
    face: str = "rear",
    snapshot_index: int = 10,
    recenter_box_xy: Sequence[float] | None = None,
    recenter_box_yaw: float | None = None,
    use_measured_rear_template: bool = False,
) -> dict[str, Any]:
    """Install a validated bank state once at episode start.

    `canonical_face_root` is the source face transform for S2.  The optional
    recenter/template path mirrors the source Figure-3 q0 setup and is only
    used once before the continuous S3 episode.
    """
    bank = load_bank()
    dimensions = tuple_dimensions(tuple_payload)
    index = int(snapshot_index)
    source_root = np.asarray(bank["robot_root_pose_w"][index], dtype=np.float64).copy()
    source_box = np.asarray(bank["box_root_pose_w"][index], dtype=np.float64).copy()
    source_root_velocity = np.asarray(bank["robot_root_velocity_w"][index], dtype=np.float64).copy()
    source_box_velocity = np.asarray(bank["box_root_velocity_w"][index], dtype=np.float64).copy()

    # Full-D1 changes the physical box height at scene compile time.  The
    # source startup restore writes the sampled half-height before forward.
    source_box[2] = float(dimensions[2] / 2.0)
    source_box[3:7] = zquat(quat_yaw(bank["box_root_pose_w"][index, 3:7]))
    if recenter_box_xy is None:
        root_pose = canonical_face_root(source_root, source_box, face, dimensions)
        root_velocity = rotate_world_velocity(source_root_velocity, FACE_YAWS[face])
        box_pose = source_box.copy()
        box_velocity = rotate_world_velocity(source_box_velocity, 0.0)
    else:
        target_box_xy = np.asarray(recenter_box_xy, dtype=np.float64).reshape(2)
        target_box_yaw = float(0.0 if recenter_box_yaw is None else recenter_box_yaw)
        old_box_yaw = quat_yaw(source_box[3:7])
        gauge = wrap(target_box_yaw - old_box_yaw)
        old_rel = source_root[:2] - source_box[:2]
        root_pose = source_root.copy()
        box_pose = source_box.copy()
        box_pose[:2] = target_box_xy
        box_pose[3:7] = zquat(target_box_yaw)
        root_pose[:2] = target_box_xy + rot2(target_box_yaw) @ (rot2(-old_box_yaw) @ old_rel)
        root_pose[3:7] = quat_mul(zquat(gauge), source_root[3:7])
        root_velocity = rotate_world_velocity(source_root_velocity, gauge)
        box_velocity = rotate_world_velocity(source_box_velocity, gauge)
        if use_measured_rear_template:
            rel = np.asarray(mc.TEMPLATES["rear"]["xy"], dtype=np.float64)
            rel_yaw = float(mc.TEMPLATES["rear"]["yaw"])
            root_pose[:2] = target_box_xy + rot2(target_box_yaw) @ rel
            current_rel_yaw = wrap(quat_yaw(root_pose[3:7]) - target_box_yaw)
            root_pose[3:7] = quat_mul(zquat(wrap(rel_yaw - current_rel_yaw)), root_pose[3:7])
            root_velocity = rotate_world_velocity(root_velocity, wrap(rel_yaw - current_rel_yaw))

    q_official = np.asarray(bank["robot_joint_pos_isaac"][index], dtype=np.float64)[ISAAC_TO_OFFICIAL]
    dq_official = np.asarray(bank["robot_joint_vel_isaac"][index], dtype=np.float64)[ISAAC_TO_OFFICIAL]
    plant.restore_dynamic_state(
        root_pose=root_pose,
        root_velocity=root_velocity,
        q=q_official,
        dq=dq_official,
        box_pose=box_pose,
        box_velocity=box_velocity,
    )
    target_official = np.asarray(bank["target_isaac"][index], dtype=np.float64)[ISAAC_TO_OFFICIAL]
    plant.falcon_target = target_official.copy()
    falcon.history[:] = np.asarray(bank["falcon_history_frames"][index], dtype=np.float32)
    falcon.previous_action[:] = np.asarray(bank["last_falcon_action"][index], dtype=np.float32)
    return {
        "initialization_mode": "MOVING_SNAPSHOT_CANONICAL_FACE",
        "snapshot_bank_used": True,
        "snapshot_index": index,
        "snapshot_bank_path": str(BANK_PATH),
        "snapshot_bank_sha256": hashlib.sha256(BANK_PATH.read_bytes()).hexdigest(),
        "source_root_pose": source_root,
        "source_box_pose": source_box,
        "root_pose": root_pose,
        "box_pose": box_pose,
        "root_velocity": root_velocity,
        "box_velocity": box_velocity,
        "q_official": q_official,
        "dq_official": dq_official,
        "target_official": target_official,
        "gait_phase": float(bank["gait_phase"][index]),
        "last_high_level_command": np.asarray(bank["last_high_level_command"][index], dtype=np.float32),
        "last_residual_action": np.asarray(bank["last_residual_action"][index], dtype=np.float32),
        "rate_limiter_state": np.asarray(bank["rate_limiter_state"][index], dtype=np.float32),
        "history_restored": True,
        "canonical_face": face,
        "recentered": recenter_box_xy is not None,
        "measured_rear_template": bool(use_measured_rear_template),
    }


def plan_state_from_static(
    plant: mc.Plant,
    falcon: mc.FalconRuntime,
    tuple_payload: Mapping[str, Any] | None,
    *,
    face: str = "rear",
    recenter_box_xy: Sequence[float] | None = None,
    recenter_box_yaw: float | None = None,
) -> dict[str, Any]:
    """Install the historical zero-velocity PUSH_ROOT/BOX_START state.

    The source contract is rear-face static.  Other S2 faces are obtained by
    the existing rigid face transform of the root pose; the joint seed,
    velocities, box pose, and runtime histories remain otherwise unchanged.
    Full-D1 geometry is compiled into XML, so only the box height and the
    face-normal root offset vary with the tuple dimensions.
    """
    contract = load_historical_static_contract()
    dimensions = tuple_dimensions(tuple_payload)
    q = contract["q"].copy()
    q_upper = mc.load_q_upper(Q_UPPER_PATH).astype(np.float64)
    if np.max(np.abs(q[15:] - q_upper)) > 1e-6:
        raise RuntimeError("historical static q seed does not match frozen q_upper")

    source_box = np.concatenate((
        np.asarray((contract["box_center"][0], contract["box_center"][1], dimensions[2] / 2.0), dtype=np.float64),
        contract["box_quat"].copy(),
    ))
    source_root = np.concatenate((contract["root_pos"].copy(), contract["root_quat"].copy()))
    face_root = historical_static_face_root(source_root, source_box, face, dimensions)
    target_box_xy = source_box[:2].copy()
    target_box_yaw = quat_yaw(source_box[3:7])
    root_pose = face_root.copy()
    if recenter_box_xy is not None:
        target_box_xy = np.asarray(recenter_box_xy, dtype=np.float64).reshape(2)
        target_box_yaw = float(0.0 if recenter_box_yaw is None else recenter_box_yaw)
        source_yaw = quat_yaw(source_box[3:7])
        gauge = wrap(target_box_yaw - source_yaw)
        relative = rot2(-source_yaw) @ (face_root[:2] - source_box[:2])
        root_pose[:2] = target_box_xy + rot2(target_box_yaw) @ relative
        root_pose[3:7] = quat_mul(zquat(gauge), face_root[3:7])
    box_pose = source_box.copy()
    box_pose[:2] = target_box_xy
    box_pose[3:7] = zquat(target_box_yaw)
    zero_root_velocity = np.zeros(6, dtype=np.float64)
    zero_box_velocity = np.zeros(6, dtype=np.float64)
    plant.reset(
        root_pos=root_pose[:3],
        root_quat=root_pose[3:7],
        q=q,
        box_center=box_pose[:3],
        box_yaw=target_box_yaw,
    )
    falcon.reset_history()
    plant.falcon_target = q.copy()
    zero_command = np.zeros(3, dtype=np.float32)
    return {
        "initialization_mode": "STATIC_HISTORICAL_PUSH_ROOT_BOX_START",
        "static_contract_path": str(HISTORICAL_STATIC_CONTRACT_PATH),
        "static_contract_sha256": contract["sha256"],
        "snapshot_bank_used": False,
        "snapshot_index": None,
        "source_root_pose": source_root,
        "source_box_pose": source_box,
        "root_pose": root_pose,
        "box_pose": box_pose,
        "root_velocity": zero_root_velocity,
        "box_velocity": zero_box_velocity,
        "q_official": q,
        "dq_official": np.zeros(29, dtype=np.float64),
        "target_official": q.copy(),
        "gait_phase": 0.0,
        "last_high_level_command": zero_command.copy(),
        "last_residual_action": zero_command.copy(),
        "rate_limiter_state": zero_command.copy(),
        "history_restored": False,
        "canonical_face": face,
        "recentered": recenter_box_xy is not None,
        "measured_rear_template": False,
    }


def plan_initial_state(
    plant: mc.Plant,
    falcon: mc.FalconRuntime,
    tuple_payload: Mapping[str, Any] | None,
    *,
    face: str = "rear",
    snapshot_index: int = 10,
    recenter_box_xy: Sequence[float] | None = None,
    recenter_box_yaw: float | None = None,
    use_measured_rear_template: bool = False,
) -> dict[str, Any]:
    mode = configured_init_mode()
    if mode == "STATIC_HISTORICAL":
        return plan_state_from_static(
            plant,
            falcon,
            tuple_payload,
            face=face,
            recenter_box_xy=recenter_box_xy,
            recenter_box_yaw=recenter_box_yaw,
        )
    return plan_state_from_bank(
        plant,
        falcon,
        tuple_payload,
        face=face,
        snapshot_index=snapshot_index,
        recenter_box_xy=recenter_box_xy,
        recenter_box_yaw=recenter_box_yaw,
        use_measured_rear_template=use_measured_rear_template,
    )


def restore_c4_snapshot_state(c4: mc.C4Pipeline, state: Mapping[str, Any]) -> dict[str, Any]:
    """Restore the C4 state that is external to the MuJoCo plant.

    The moving snapshot bank contains the command limiter state and the
    previous actor residual.  Both affect the first 320-D observation/action
    after restore, so they must be installed after ``C4Pipeline.reset()`` and
    before the first actor tick.  This is a one-time episode-start restore;
    planner transitions continue to share the same live state.
    """
    limiter_state = np.asarray(state["rate_limiter_state"], dtype=np.float32).reshape(3)
    previous_command = np.asarray(state["last_high_level_command"], dtype=np.float32).reshape(3)
    residual = np.asarray(state["last_residual_action"], dtype=np.float32).reshape(3)
    if not np.isfinite(limiter_state).all() or not np.isfinite(previous_command).all() or not np.isfinite(residual).all():
        raise ValueError("C4 snapshot state contains non-finite limiter or residual values")

    c4.limiter.previous = limiter_state.copy()
    c4.builder.update_previous_residual(residual)
    c4.last_raw_action = residual.copy()
    return {
        "restored": True,
        "rate_limiter_state": limiter_state.copy(),
        "bank_last_high_level_command": previous_command.copy(),
        "limiter_vs_bank_command_max_abs_error": float(np.max(np.abs(limiter_state - previous_command))),
        "previous_residual_action": residual.copy(),
        "c4_builder_previous_residual": np.asarray(c4.builder.previous_residual, dtype=np.float32).copy(),
    }


def planar_states(plant: mc.Plant) -> tuple[mc.RobotPlanarState, mc.BoxPlanarState]:
    root_v_body, root_w_body = plant.root_body_velocity()
    box = plant.box_state()
    if box is None:
        raise RuntimeError("planar state requested without a box")
    robot = mc.RobotPlanarState(
        world_xy_m=plant.root_pos()[:2],
        yaw_rad=plant.root_yaw(),
        velocity_body_mps=root_v_body[:2],
        yaw_rate_radps=float(root_w_body[2]),
        gravity_body=plant.projected_gravity(),
        timestamp_s=float(plant.data.time),
    )
    object_state = mc.BoxPlanarState(
        center_world_xy_m=box["xy"],
        yaw_rad=float(box["yaw"]),
        velocity_world_mps=box["velocity_world"],
        yaw_rate_radps=float(box["yaw_rate"]),
        timestamp_s=float(plant.data.time),
    )
    return robot, object_state


def direct_c4_history_tick(c4: mc.C4Pipeline, robot: mc.RobotPlanarState, box: mc.BoxPlanarState, gait_phase: float) -> np.ndarray:
    """Advance the original C4 history for a non-PPO executor tick."""
    return c4.history_tick(robot, box, float(gait_phase))


def detailed_box_contacts(plant: mc.Plant) -> dict[str, Any]:
    """Return diagnostic-only MuJoCo contact geometry and wrench telemetry.

    The simulator's ordinary qualification path continues to use the compact
    contact summary.  This expanded view is opt-in for forensic traces and
    preserves the raw contact-frame wrench alongside the derived world-frame
    force/torque so the frame convention can be audited independently.
    """
    if not plant.include_box or plant.box_body_id is None:
        return {"contacts": [], "palm_contacts": [], "box_force_world_N": [0.0, 0.0, 0.0], "box_torque_world_Nm": [0.0, 0.0, 0.0]}

    box_center = np.asarray(plant.data.xpos[plant.box_body_id], dtype=np.float64).copy()
    box_geom_id = int(plant.model.geom("push_box_geom").id)
    box_force = np.zeros(3, dtype=np.float64)
    box_torque = np.zeros(3, dtype=np.float64)
    contacts: list[dict[str, Any]] = []
    palm_contacts: list[dict[str, Any]] = []

    def geom_name(gid: int) -> str:
        return str(plant.model.geom(gid).name or f"geom_{gid}")

    def body_id(gid: int) -> int:
        return mc.scalar_address(plant.model.geom(gid).bodyid)

    def body_name(gid: int) -> str:
        return str(plant.model.body(body_id(gid)).name or "")

    for index in range(int(plant.data.ncon)):
        contact = plant.data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if box_geom_id not in (g1, g2) and plant.box_body_id not in (body_id(g1), body_id(g2)):
            continue
        wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(plant.model, plant.data, index, wrench)
        frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3).copy()
        # MuJoCo stores the three contact basis vectors in the contact frame.
        # Keep both the raw frame and the explicit transform in the artifact.
        force_contact = wrench[:3].copy()
        torque_contact = wrench[3:].copy()
        force_world_geom0 = frame.T @ force_contact
        box_is_geom0 = body_id(g1) == plant.box_body_id
        # The contact normal points geom1 -> geom2.  A positive normal
        # constraint force therefore acts opposite that direction on geom1
        # and along it on geom2.  Convert explicitly to force on the box.
        force_world_on_box = -force_world_geom0 if box_is_geom0 else force_world_geom0
        point = np.asarray(contact.pos, dtype=np.float64).copy()
        torque_world_on_box = np.cross(point - box_center, force_world_on_box)
        box_force += force_world_on_box
        box_torque += torque_world_on_box
        other_gid = g2 if box_is_geom0 else g1
        other_geom = geom_name(other_gid)
        other_body = body_name(other_gid)
        is_palm = other_gid in plant.palm_geom_ids or "palm_v2" in other_geom.lower()
        palm_side = "left" if "left" in other_geom.lower() or "left" in other_body.lower() else "right" if "right" in other_geom.lower() or "right" in other_body.lower() else None
        record = {
            "contact_index": int(index),
            "geom1_id": g1,
            "geom2_id": g2,
            "geom1": geom_name(g1),
            "geom2": geom_name(g2),
            "body1": body_name(g1),
            "body2": body_name(g2),
            "box_is_geom1": bool(box_is_geom0),
            "other_geom": other_geom,
            "other_body": other_body,
            "is_palm_v2": bool(is_palm),
            "palm_side": palm_side,
            "distance_m": float(contact.dist),
            "contact_dimension": int(contact.dim),
            "effective_friction": np.asarray(contact.friction, dtype=np.float64).copy(),
            "position_world_m": point,
            "frame_world_basis": frame,
            "normal_world_geom1_to_geom2": frame[0].copy(),
            "wrench_contact_frame": wrench,
            "normal_force_N": abs(float(force_contact[0])),
            "tangential_force_N": float(np.linalg.norm(force_contact[1:3])),
            "force_world_geom0_N": force_world_geom0,
            "force_world_on_box_N": force_world_on_box,
            "torque_world_on_box_Nm": torque_world_on_box,
            "raw_contact_torque_contact_frame_Nm": torque_contact,
        }
        contacts.append(record)
        if is_palm:
            palm_contacts.append(record)

    return {
        "contacts": contacts,
        "palm_contacts": palm_contacts,
        "box_force_world_N": box_force,
        "box_torque_world_Nm": box_torque,
        "box_yaw_torque_Nm": float(box_torque[2]),
    }


def detailed_ground_contacts(plant: mc.Plant) -> dict[str, Any]:
    """Return diagnostic floor contacts and foot-point slip telemetry.

    This is opt-in forensic data.  It does not participate in the ordinary
    contact gate and therefore cannot change a formal episode decision.
    """
    contacts: list[dict[str, Any]] = []
    if plant.floor_geom_id is None:
        return {"contacts": contacts, "foot_contacts": []}

    def geom_name(gid: int) -> str:
        return str(plant.model.geom(gid).name or f"geom_{gid}")

    def body_id(gid: int) -> int:
        return mc.scalar_address(plant.model.geom(gid).bodyid)

    def body_name(gid: int) -> str:
        return str(plant.model.body(body_id(gid)).name or "")

    for index in range(int(plant.data.ncon)):
        contact = plant.data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if plant.floor_geom_id not in (g1, g2):
            continue
        wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(plant.model, plant.data, index, wrench)
        frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3).copy()
        force_contact = wrench[:3].copy()
        force_world_geom0 = frame.T @ force_contact
        floor_is_geom0 = g1 == plant.floor_geom_id
        other_gid = g2 if floor_is_geom0 else g1
        other_body_id = body_id(other_gid)
        other_body = body_name(other_gid)
        other_geom = geom_name(other_gid)
        point = np.asarray(contact.pos, dtype=np.float64).copy()
        velocity_at_body = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            plant.model,
            plant.data,
            mujoco.mjtObj.mjOBJ_BODY,
            other_body_id,
            velocity_at_body,
            0,
        )
        angular_world = velocity_at_body[:3].copy()
        linear_world = velocity_at_body[3:].copy()
        body_origin = np.asarray(plant.data.xpos[other_body_id], dtype=np.float64).copy()
        point_velocity_world = linear_world + np.cross(angular_world, point - body_origin)
        is_foot = any(
            token in (other_body.lower() + " " + other_geom.lower())
            for token in ("ankle", "foot", "dummy_lf", "dummy_rf")
        )
        record = {
            "contact_index": int(index),
            "geom1": geom_name(g1),
            "geom2": geom_name(g2),
            "body1": body_name(g1),
            "body2": body_name(g2),
            "other_geom": other_geom,
            "other_body": other_body,
            "is_foot_candidate": bool(is_foot),
            "foot_side": "left" if "left" in (other_body + " " + other_geom).lower() or "dummy_lf" in (other_body + " " + other_geom).lower() else "right" if "right" in (other_body + " " + other_geom).lower() or "dummy_rf" in (other_body + " " + other_geom).lower() else None,
            "distance_m": float(contact.dist),
            "contact_dimension": int(contact.dim),
            "position_world_m": point,
            "frame_world_basis": frame,
            "wrench_contact_frame": wrench,
            "normal_force_N": abs(float(force_contact[0])),
            "force_world_geom0_N": force_world_geom0,
            "point_velocity_world_mps": point_velocity_world,
            "tangential_slip_speed_mps": float(np.linalg.norm(point_velocity_world[:2])),
        }
        contacts.append(record)

    return {
        "contacts": contacts,
        "foot_contacts": [item for item in contacts if item["is_foot_candidate"]],
    }


def obstacle_contacts(plant: mc.Plant) -> dict[str, Any]:
    robot_forces: dict[str, float] = {}
    box_forces: dict[str, float] = {}

    def geom_name(gid: int) -> str:
        return str(plant.model.geom(gid).name or "")

    def body_name(gid: int) -> str:
        body_id = mc.scalar_address(plant.model.geom(gid).bodyid)
        return str(plant.model.body(body_id).name or "")

    for index in range(int(plant.data.ncon)):
        contact = plant.data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        n1, n2 = geom_name(g1), geom_name(g2)
        obstacle_geom = n1 if n1.startswith("obstacle_") else n2 if n2.startswith("obstacle_") else None
        if obstacle_geom is None:
            continue
        other = g2 if n1.startswith("obstacle_") else g1
        wrench = np.zeros(6, dtype=np.float64)
        import mujoco
        mujoco.mj_contactForce(plant.model, plant.data, index, wrench)
        force = abs(float(wrench[0]))
        other_body_id = mc.scalar_address(plant.model.geom(other).bodyid)
        other_body = body_name(other)
        if plant.include_box and plant.box_body_id is not None and other_body_id == plant.box_body_id:
            box_forces[obstacle_geom] = box_forces.get(obstacle_geom, 0.0) + force
        elif other_body_id != 0:
            key = f"{other_body}@{obstacle_geom}"
            robot_forces[key] = robot_forces.get(key, 0.0) + force
    return {
        "robot_force_N": robot_forces,
        "box_force_N": box_forces,
        "robot_contact": bool(any(value > CONTACT_THRESHOLD_N for value in robot_forces.values())),
        "box_contact": bool(any(value > CONTACT_THRESHOLD_N for value in box_forces.values())),
    }


def relative_template_error(plant: mc.Plant, face: str) -> dict[str, float]:
    box = plant.box_state()
    if box is None:
        raise RuntimeError("template error requested without box")
    root = plant.root_pos()[:2]
    delta = root - np.asarray(box["xy"], dtype=np.float64)
    c, s = math.cos(float(box["yaw"])), math.sin(float(box["yaw"]))
    actual = np.asarray((c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]), dtype=np.float64)
    target = np.asarray(mc.TEMPLATES[face]["xy"], dtype=np.float64)
    actual_yaw = wrap(plant.root_yaw() - float(box["yaw"]))
    target_yaw = float(mc.TEMPLATES[face]["yaw"])
    normal_axis = 0 if face in ("rear", "front") else 1
    tangent_axis = 1 - normal_axis
    return {
        "relative_x_m": float(actual[0]),
        "relative_y_m": float(actual[1]),
        "normal_error_m": float((actual - target)[normal_axis]),
        "tangent_error_m": float((actual - target)[tangent_axis]),
        "yaw_error_rad": wrap(actual_yaw - target_yaw),
    }


def separation_state(plant: mc.Plant, face: str, *, progress_m: float) -> bool:
    if progress_m < 0.10:
        return False
    error = relative_template_error(plant, face)
    return bool(
        abs(error["normal_error_m"]) > 0.35
        or abs(error["tangent_error_m"]) > 0.35
        or abs(error["yaw_error_rad"]) > math.radians(45.0)
    )


def allowed_box_body_force_map(plant: mc.Plant) -> dict[str, float]:
    """Return only wrist/hand/palm contact forces permitted during PUSH."""
    tokens = tuple(str(token).lower() for token in plant.allowed_push_body_tokens)
    return {
        str(body): float(force)
        for body, force in plant.box_body_force_map().items()
        if any(token in str(body).lower() for token in tokens)
    }


def reposition_contact_gate_fails(
    *,
    outer_phase: str,
    inner_phase: str | None,
    max_contact_force_n: float,
    target_face: str | None,
    contacts: Sequence[Mapping[str, Any]],
    allowed_body_tokens: Sequence[str],
    threshold_n: float | None = None,
) -> bool:
    """Reject transit contact; during ENGAGE allow only target-face wrist contact.

    This is a candidate adapter rule matching the historical Isaac phase
    contract while retaining identity and face checks for the newly permitted
    ENGAGE contact window. Unknown/missing phase data remains fail-closed.
    """
    threshold = REPOSITION_CONTACT_THRESHOLD_N if threshold_n is None else float(threshold_n)
    if str(outer_phase) != "REPOSITION" or float(max_contact_force_n) <= threshold:
        return False
    if str(inner_phase) != "ENGAGE" or target_face is None:
        return True
    tokens = tuple(str(token).lower() for token in allowed_body_tokens)
    robot_box = [
        row for row in contacts
        if "push_box" in (str(row.get("body1", "")), str(row.get("body2", "")))
        and "world" not in (str(row.get("body1", "")), str(row.get("body2", "")))
        and float(row.get("normal_force_N", 0.0)) > threshold
    ]
    if not robot_box:
        return True
    for row in robot_box:
        body = str(row.get("body2", "") if str(row.get("body1", "")) == "push_box" else row.get("body1", "")).lower()
        if not any(token in body for token in tokens):
            return True
        if str(row.get("box_face_candidate", "")).lower() != str(target_face).lower():
            return True
    return False


def contact_rows_with_box_face(plant: Any) -> list[dict[str, Any]]:
    """Add a face label from the compiled box pose and actual contact points."""
    rows = detailed_box_contacts(plant).get("contacts", [])
    if not rows:
        return []
    box_center = np.asarray(plant.data.xpos[plant.box_body_id], dtype=np.float64)
    box_rotation = np.asarray(plant.data.xmat[plant.box_body_id], dtype=np.float64).reshape(3, 3)
    half_size = np.asarray(plant.model.geom("push_box_geom").size, dtype=np.float64)
    face_names = {
        (0, -1): "rear", (0, 1): "front",
        (1, -1): "right", (1, 1): "left",
        (2, -1): "bottom", (2, 1): "top",
    }
    annotated: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        point = np.asarray(row["position_world_m"], dtype=np.float64)
        local = box_rotation.T @ (point - box_center)
        ratios = np.abs(local) / np.maximum(half_size, 1e-9)
        axis = int(np.argmax(ratios))
        row["box_local_contact_point_m"] = local.tolist()
        row["box_face_candidate"] = face_names[(axis, 1 if local[axis] >= 0.0 else -1)]
        annotated.append(row)
    return annotated


def startup_geometry_audit(plant: mc.Plant, state: Mapping[str, Any]) -> dict[str, Any]:
    """Check the compiled Palm V2/box geometry before any controller tick."""
    box_geom_id = int(plant.model.geom("push_box_geom").id)
    distances: dict[str, float] = {}
    for geom_id in sorted(plant.palm_geom_ids):
        name = str(plant.model.geom(geom_id).name or f"geom_{geom_id}")
        fromto = np.zeros(6, dtype=np.float64)
        distance = float(mujoco.mj_geomDistance(plant.model, plant.data, geom_id, box_geom_id, 10.0, fromto))
        distances[name] = distance
    contact = plant.contact_summary()
    force_map = plant.box_body_force_map()
    allowed_map = allowed_box_body_force_map(plant)
    box = plant.box_state()
    health = plant.health()
    min_distance = float(min(distances.values())) if distances else float("inf")
    finite = bool(np.isfinite(min_distance) and health["finite"])
    geometry_valid = bool(
        finite
        and min_distance >= -1.0e-3
        and float(contact["box_forbidden_force_N"]) <= CONTACT_THRESHOLD_N
    )
    box_speed = float(np.linalg.norm(box["velocity_world"])) if box is not None else float("inf")
    root_speed = float(health["root_speed_mps"])
    static_zero_velocity = bool(box_speed <= 1.0e-6 and root_speed <= 1.0e-6)
    propulsion_initialization_valid = bool(
        geometry_valid
        and state.get("initialization_mode") == "STATIC_HISTORICAL_PUSH_ROOT_BOX_START"
        and static_zero_velocity
    )
    return {
        "startup_geometry_valid": geometry_valid,
        "palm_box_signed_distance_m": distances,
        "min_palm_box_signed_distance_m": min_distance,
        "initial_contact": contact,
        "initial_box_body_force_map_N": force_map,
        "initial_allowed_box_body_force_map_N": allowed_map,
        "initial_allowed_box_body_force_N": float(sum(allowed_map.values())),
        "initial_forbidden_body_force_N": float(contact["box_forbidden_force_N"]),
        "initial_box_speed_mps": box_speed,
        "initial_root_speed_mps": root_speed,
        "static_zero_velocity": static_zero_velocity,
        "propulsion_initialization_valid": propulsion_initialization_valid,
        "robot_variant": ROBOT_VARIANT,
        "initialization_mode": state.get("initialization_mode"),
    }


def path_metrics(
    *,
    face: str,
    start_xy: np.ndarray,
    start_yaw: float,
    rows: Sequence[Mapping[str, Any]],
    target_length: float,
    startup_geometry_valid: bool = True,
    propulsion_initialization_valid: bool = True,
    initial_allowed_box_body_force_N: float = 0.0,
) -> dict[str, Any]:
    tangent = rot2(start_yaw) @ FACE_TANGENTS[face]
    normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
    progress = np.asarray([float(np.dot(np.asarray(row["box_xy"]) - start_xy, tangent)) for row in rows], dtype=np.float64)
    cross = np.asarray([float(np.dot(np.asarray(row["box_xy"]) - start_xy, normal)) for row in rows], dtype=np.float64)
    yaw_error = np.asarray([wrap(float(row["box_yaw"]) - start_yaw) for row in rows], dtype=np.float64)
    final_progress = float(progress[-1]) if len(progress) else 0.0
    final_cross = float(cross[-1]) if len(cross) else float("inf")
    final_yaw_deg = float(math.degrees(abs(yaw_error[-1]))) if len(yaw_error) else float("inf")
    final_center_error = float(math.hypot(final_progress - target_length, final_cross))
    fall = bool(any(bool(row["fall"]) for row in rows))
    separation = bool(any(bool(row["separation"]) for row in rows))
    finite = bool(all(bool(row["finite"]) for row in rows))
    forbidden = bool(any(float(row["forbidden_body_force_N"]) > CONTACT_THRESHOLD_N for row in rows))
    allowed_forces = np.asarray([float(row.get("allowed_box_body_force_N", 0.0)) for row in rows], dtype=np.float64)
    max_allowed_force = float(max(float(initial_allowed_box_body_force_N), float(np.max(allowed_forces)) if len(allowed_forces) else 0.0))
    allowed_contact_seen = bool(max_allowed_force > CONTACT_THRESHOLD_N)
    max_progress = float(np.max(progress)) if len(progress) else 0.0
    actual_propulsion_evidence = bool(
        startup_geometry_valid
        and propulsion_initialization_valid
        and allowed_contact_seen
        and max_progress >= 0.02
    )
    kinematic_path_success = bool(
        final_progress >= target_length - 1e-3
        and final_center_error <= 0.05
        and final_yaw_deg <= 5.0
        and (float(np.max(np.abs(cross))) if len(cross) else float("inf")) <= 0.08
        and (float(math.degrees(np.max(np.abs(yaw_error)))) if len(yaw_error) else float("inf")) <= 8.0
        and not fall and not separation and not forbidden and finite
    )
    kinematic_task_success = bool(final_progress >= target_length - 1e-3 and finite and not fall)
    strict = bool(kinematic_path_success and actual_propulsion_evidence)
    development = bool(
        final_progress >= 0.95 * target_length
        and final_center_error <= 0.15
        and final_yaw_deg <= 10.0
        and (float(np.max(np.abs(cross))) if len(cross) else float("inf")) <= 0.15
        and (float(math.degrees(np.max(np.abs(yaw_error)))) if len(yaw_error) else float("inf")) <= 15.0
        and not fall and not separation and not forbidden and finite
        and actual_propulsion_evidence
    )
    return {
        "progress_m": final_progress,
        "progress_fraction": final_progress / max(target_length, 1e-9),
        "final_cross_track_m": final_cross,
        "max_cross_track_m": float(np.max(np.abs(cross))) if len(cross) else float("inf"),
        "final_yaw_error_deg": final_yaw_deg,
        "max_yaw_error_deg": float(math.degrees(np.max(np.abs(yaw_error)))) if len(yaw_error) else float("inf"),
        "final_center_error_m": final_center_error,
        "fall": fall,
        "separation": separation,
        "forbidden_body_contact": forbidden,
        "finite": finite,
        "startup_geometry_valid": bool(startup_geometry_valid),
        "propulsion_initialization_valid": bool(propulsion_initialization_valid),
        "initial_allowed_box_body_force_N": float(initial_allowed_box_body_force_N),
        "max_allowed_box_body_force_N": max_allowed_force,
        "allowed_contact_seen": allowed_contact_seen,
        "max_progress_m": max_progress,
        "actual_propulsion_evidence": actual_propulsion_evidence,
        "kinematic_task_success": kinematic_task_success,
        "kinematic_path_success": kinematic_path_success,
        "task_success": bool(kinematic_task_success and actual_propulsion_evidence),
        "path_success": strict,
        "development_success": development,
    }


class ObservationSimulator:
    """State-level OBS-DR adapter; noise is applied before the 32-D builder."""

    def __init__(self, profile: str, seed: int, config: Mapping[str, Any]):
        self.profile = str(profile).lower()
        self.config = dict(config["profiles"][self.profile])
        self.rng = np.random.default_rng(int(seed))
        self.queue: deque[tuple[float, dict[str, Any]]] = deque(maxlen=16)
        self.last: dict[str, Any] | None = None
        self.last_time = 0.0
        self.initialized = False
        self.bias_box = np.zeros(2, dtype=np.float64)
        self.bias_root = np.zeros(2, dtype=np.float64)
        self.bias_box_yaw = 0.0
        self.bias_root_yaw = 0.0
        self.drift_box = np.zeros(2, dtype=np.float64)
        self.drift_root = np.zeros(2, dtype=np.float64)
        self.drift_box_yaw = 0.0
        self.drift_root_yaw = 0.0

    def _sample_biases(self) -> None:
        c = self.config
        self.bias_box = self.rng.uniform(-float(c.get("box_position_bias_m", 0.0)), float(c.get("box_position_bias_m", 0.0)), 2)
        self.bias_root = self.rng.uniform(-float(c.get("root_position_bias_m", 0.0)), float(c.get("root_position_bias_m", 0.0)), 2)
        self.bias_box_yaw = float(self.rng.uniform(-float(c.get("box_yaw_bias_rad", 0.0)), float(c.get("box_yaw_bias_rad", 0.0))))
        self.bias_root_yaw = float(self.rng.uniform(-float(c.get("root_yaw_bias_rad", 0.0)), float(c.get("root_yaw_bias_rad", 0.0))))
        common_p = float(c.get("common_position_bias_m", 0.0))
        common_y = float(c.get("common_yaw_bias_rad", 0.0))
        if common_p:
            common = self.rng.uniform(-common_p, common_p, 2)
            self.bias_box += common; self.bias_root += common
        if common_y:
            common_yaw = float(self.rng.uniform(-common_y, common_y))
            self.bias_box_yaw += common_yaw; self.bias_root_yaw += common_yaw

    def observe(self, robot: mc.RobotPlanarState, box: mc.BoxPlanarState) -> tuple[mc.RobotPlanarState, mc.BoxPlanarState, dict[str, Any]]:
        now = float(max(robot.timestamp_s, box.timestamp_s))
        actual = {
            "robot_xy": np.asarray(robot.world_xy_m, dtype=np.float64).copy(),
            "robot_yaw": float(robot.yaw_rad),
            "robot_v": np.asarray(robot.velocity_body_mps, dtype=np.float64).copy(),
            "robot_wz": float(robot.yaw_rate_radps),
            "gravity": np.asarray(robot.gravity_body, dtype=np.float64).copy(),
            "box_xy": np.asarray(box.center_world_xy_m, dtype=np.float64).copy(),
            "box_yaw": float(box.yaw_rad),
            "box_v": np.asarray(box.velocity_world_mps, dtype=np.float64).copy(),
            "box_wz": float(box.yaw_rate_radps),
        }
        self.queue.append((now, actual))
        if not self.initialized:
            self._sample_biases()
            self.initialized = True
        latency = float(self.rng.uniform(float(self.config.get("latency_min_s", 0.0)), float(self.config.get("latency_max_s", 0.0))))
        desired_time = now - latency
        candidate = self.last
        for stamp, item in reversed(self.queue):
            if stamp <= desired_time + 1e-12:
                candidate = item
                self.last_time = stamp
                break
        dropout = bool(self.rng.random() < float(self.config.get("dropout_probability", 0.0)))
        if candidate is None:
            candidate = actual
            self.last_time = now
        if not dropout:
            self.last = {key: np.asarray(value).copy() if isinstance(value, np.ndarray) else value for key, value in candidate.items()}
        else:
            candidate = self.last if self.last is not None else candidate
        # Bounded causal drift is held in the state-level measurement layer.
        for key, bound_key in (("drift_box", "drift_bound_m"), ("drift_root", "drift_bound_m")):
            step = float(self.config.get("drift_step_m", 0.0))
            bound = float(self.config.get(bound_key, 0.0))
            if step:
                value = getattr(self, key) + self.rng.uniform(-step, step, 2)
                setattr(self, key, np.clip(value, -bound, bound) if bound else value)
        step_yaw = float(self.config.get("drift_step_rad", 0.0)); bound_yaw = float(self.config.get("drift_bound_rad", 0.0))
        if step_yaw:
            box_increment = self.drift_box_yaw + self.rng.uniform(-step_yaw, step_yaw)
            root_increment = self.drift_root_yaw + self.rng.uniform(-step_yaw, step_yaw)
            self.drift_box_yaw = float(np.clip(box_increment, -bound_yaw, bound_yaw) if bound_yaw else box_increment)
            self.drift_root_yaw = float(np.clip(root_increment, -bound_yaw, bound_yaw) if bound_yaw else root_increment)
        box_xy = np.asarray(candidate["box_xy"], dtype=np.float64) + self.bias_box + self.drift_box
        root_xy = np.asarray(candidate["robot_xy"], dtype=np.float64) + self.bias_root + self.drift_root
        noise_p = float(self.config.get("box_position_noise_m", 0.0)); noise_r = float(self.config.get("root_position_noise_m", 0.0))
        if noise_p: box_xy += self.rng.normal(0.0, noise_p, 2)
        if noise_r: root_xy += self.rng.normal(0.0, noise_r, 2)
        box_yaw = float(candidate["box_yaw"]) + self.bias_box_yaw + self.drift_box_yaw
        root_yaw = float(candidate["robot_yaw"]) + self.bias_root_yaw + self.drift_root_yaw
        noise_yaw_b = float(self.config.get("box_yaw_noise_rad", 0.0)); noise_yaw_r = float(self.config.get("root_yaw_noise_rad", 0.0))
        if noise_yaw_b: box_yaw += float(self.rng.normal(0.0, noise_yaw_b))
        if noise_yaw_r: root_yaw += float(self.rng.normal(0.0, noise_yaw_r))
        gravity = np.asarray(candidate["gravity"], dtype=np.float64).copy()
        gravity_noise = float(self.config.get("gravity_noise", 0.0))
        if gravity_noise: gravity += self.rng.normal(0.0, gravity_noise, 3)
        age = max(0.0, now - float(self.last_time))
        stale = bool(age > float(self.config.get("stale_stop_s", 0.25)))
        measured_robot = mc.RobotPlanarState(root_xy, root_yaw, np.asarray(candidate["robot_v"], dtype=np.float64), float(candidate["robot_wz"]), gravity, now)
        measured_box = mc.BoxPlanarState(box_xy, box_yaw, np.asarray(candidate["box_v"], dtype=np.float64), float(candidate["box_wz"]), now)
        return measured_robot, measured_box, {"age_s": age, "stale": stale, "dropout": dropout, "latency_s": latency, "profile": self.profile}


def build_c4_reference(
    c4: mc.C4Pipeline,
    face: str,
    start_xy: np.ndarray,
    start_yaw: float,
    length_m: float,
    current_box: mc.BoxPlanarState,
    *,
    current_robot: mc.RobotPlanarState | None = None,
    path_tangent_world: np.ndarray | None = None,
    baseline_robot: mc.RobotPlanarState | None = None,
    baseline_box_xy: np.ndarray | None = None,
) -> None:
    """Install a planner reference without clearing actor or limiter state."""
    c4.configure_reference(
        face,
        np.asarray(start_xy, dtype=np.float64),
        float(start_yaw),
        float(length_m),
        current_box,
        current_robot=current_robot,
        path_tangent_world=path_tangent_world,
        baseline_robot=baseline_robot,
        baseline_box_xy=baseline_box_xy,
    )


def restore_falcon_target_from_state(plant: mc.Plant, state: Mapping[str, Any]) -> np.ndarray:
    target = np.asarray(state["target_official"], dtype=np.float64).reshape(29)
    plant.falcon_target = target.copy()
    return target


def run_physics_window(
    plant: mc.Plant,
    falcon: mc.FalconRuntime,
    command: np.ndarray,
    target: np.ndarray,
    *,
    support: bool = False,
    recorder: mc.VideoRecorder | None = None,
    overlay: str = "",
    diagnostic_contact_trace: list[dict[str, Any]] | None = None,
    forbidden_contact_events: list[dict[str, Any]] | None = None,
    record_stride: int = 4,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run one validated 10-Hz command window (20 x 5-ms, 50-Hz FALCON)."""
    target = np.asarray(target, dtype=np.float64).reshape(29)
    rows: list[dict[str, Any]] = []
    for substep in range(HIGH_LEVEL_TICKS):
        if substep % FALCON_DECIMATION == 0:
            _, angular_body = plant.root_body_velocity()
            output = falcon.infer(
                base_ang_vel_b=angular_body,
                projected_gravity_b=plant.projected_gravity(),
                command=np.asarray(command, dtype=np.float32),
                joint_position=plant.q().astype(np.float32),
                joint_velocity=plant.dq().astype(np.float32),
            )
            target = np.asarray(output["joint_target"], dtype=np.float64).copy()
        step = plant.set_target_and_step(target, support=support)
        health = plant.health()
        contact = health["contact"]
        obstacle = obstacle_contacts(plant)
        row = {
            "time_s": float(plant.data.time),
            "health": health,
            "contact": contact,
            "obstacle": obstacle,
            "target": target.copy(),
            "command": np.asarray(command, dtype=np.float32).copy(),
            "step": step,
        }
        rows.append(row)
        progress_interval = int(os.environ.get("MUJOCO_PROGRESS_INTERVAL_STEPS", "0"))
        physics_step = int(round(float(plant.data.time) / mc.PHYSICS_DT))
        if progress_interval > 0 and physics_step % progress_interval == 0:
            box_state = plant.box_state()
            box_xy = (float("nan"), float("nan")) if box_state is None else tuple(
                float(value) for value in np.asarray(box_state["xy"], dtype=np.float64)
            )
            print(
                "PHYSICS_PROGRESS "
                f"step={physics_step} sim_s={float(plant.data.time):.3f} "
                f"phase={overlay.replace(' ', '_')} "
                f"root_speed={float(health['root_speed_mps']):.4f} "
                f"box_xy={box_xy[0]:.4f},{box_xy[1]:.4f} "
                f"forbidden_N={float(contact['box_forbidden_force_N']):.3f}",
                flush=True,
            )
        if diagnostic_contact_trace is not None:
            diagnostic_contact_trace.append({
                "time_s": float(plant.data.time),
                "command": np.asarray(command, dtype=np.float32).copy(),
                "contact": detailed_box_contacts(plant),
                "ground": detailed_ground_contacts(plant),
                "health": {
                    "dq_max_radps": float(health["dq_max_radps"]),
                    "torque_max_Nm": float(health["torque_max_Nm"]),
                    "torque_saturation_fraction": float(health["torque_saturation_fraction"]),
                },
            })
        if (
            forbidden_contact_events is not None
            and float(contact["box_forbidden_force_N"]) > CONTACT_THRESHOLD_N
        ):
            box_detail = detailed_box_contacts(plant)
            allowed_tokens = tuple(str(token).lower() for token in plant.allowed_push_body_tokens)
            forbidden = [
                dict(item) for item in box_detail["contacts"]
                if item["other_body"] != "world"
                if not any(token in str(item["other_body"]).lower() for token in allowed_tokens)
            ]
            for item in forbidden:
                body_ids = (mc.scalar_address(plant.model.geom(item["geom1_id"]).bodyid),
                            mc.scalar_address(plant.model.geom(item["geom2_id"]).bodyid))
                point = np.asarray(item["position_world_m"], dtype=np.float64)
                point_velocities = []
                for body_id in body_ids:
                    if body_id == 0:
                        point_velocities.append(np.zeros(3, dtype=np.float64))
                        continue
                    velocity = np.zeros(6, dtype=np.float64)
                    mujoco.mj_objectVelocity(
                        plant.model, plant.data, mujoco.mjtObj.mjOBJ_BODY,
                        body_id, velocity, 0,
                    )
                    origin = np.asarray(plant.data.xpos[body_id], dtype=np.float64)
                    point_velocities.append(velocity[3:] + np.cross(velocity[:3], point - origin))
                item["relative_point_velocity_world_mps"] = point_velocities[1] - point_velocities[0]
                item["sample_dt_s"] = float(mc.PHYSICS_DT)
                item["estimated_normal_impulse_Ns"] = float(item["normal_force_N"] * mc.PHYSICS_DT)
            forbidden_contact_events.append({
                "time_s": float(plant.data.time),
                "physics_step": int(round(float(plant.data.time) / mc.PHYSICS_DT)),
                "outer_command_phase_sample": np.asarray(command, dtype=np.float32).copy(),
                "forbidden_force_N": float(contact["box_forbidden_force_N"]),
                "contacts": forbidden,
                "box_force_world_N": box_detail["box_force_world_N"],
                "box_torque_world_Nm": box_detail["box_torque_world_Nm"],
                "box_state": plant.box_state(),
                "root_position_world_m": plant.root_pos().copy(),
                "root_yaw_world_rad": float(plant.root_yaw()),
                "root_body_velocity": plant.root_body_velocity(),
                "q_29": plant.q().copy(),
                "dq_29": plant.dq().copy(),
                "applied_actuator_force": np.asarray(plant.data.qfrc_actuator, dtype=np.float64).copy(),
                "health": {
                    "dq_max_radps": float(health["dq_max_radps"]),
                    "torque_max_Nm": float(health["torque_max_Nm"]),
                    "torque_saturation_fraction": float(health["torque_saturation_fraction"]),
                    "fall": bool(health["fall"]),
                },
            })
        if recorder is not None and substep % max(1, int(record_stride)) == 0:
            recorder.write(
                plant.data,
                f"{overlay}\nt={plant.data.time:.2f}s\ncmd={np.asarray(command).round(3).tolist()}\n"
                f"dq={health['dq_max_radps']:.2f} torque_sat={health['torque_saturation_fraction']:.2f}\n"
                f"Palm={contact['box_palm_force_N']:.1f}N forbidden={contact['box_forbidden_force_N']:.1f}N",
            )
    return target, rows


def straight_episode(
    tuple_payload: Mapping[str, Any] | None,
    face: str,
    *,
    target_length: float,
    timeout_s: float = 12.0,
    snapshot_index: int = 10,
    video: bool = False,
    video_name: str | None = None,
    video_profiles: Sequence[str] | None = None,
    observation: ObservationSimulator | None = None,
    diagnostic_trace_path: Path | None = None,
) -> dict[str, Any]:
    xml_path, scene_meta = tuple_xml(tuple_payload, tag="straight")
    config = mc.load_yaml(CONFIG_PATH)
    q_upper = mc.load_q_upper(Q_UPPER_PATH)
    plant = mc.Plant(xml_path, config, include_box=True)
    falcon = mc.FalconRuntime(FALCON_PATH, q_upper, config)
    state = plan_initial_state(plant, falcon, tuple_payload, face=face, snapshot_index=snapshot_index)
    initial_robot, initial_box = planar_states(plant)
    startup = startup_geometry_audit(plant, state)
    c4 = mc.C4Pipeline(C4_PATH, CONFIG_PATH, Q_UPPER_PATH)
    c4.reset()
    build_c4_reference(
        c4,
        face,
        initial_box.center_world_xy_m,
        initial_box.yaw_rad,
        target_length,
        initial_box,
        current_robot=initial_robot,
    )
    if state.get("history_restored", False):
        c4_snapshot_restore = restore_c4_snapshot_state(c4, state)
    else:
        c4_snapshot_restore = {
            "restored": False,
            "reason": "STATIC_HISTORICAL_ZERO_RUNTIME_STATE",
            "rate_limiter_state": np.zeros(3, dtype=np.float32),
            "previous_residual_action": np.zeros(3, dtype=np.float32),
        }
    target = restore_falcon_target_from_state(plant, state)
    start_xy = initial_box.center_world_xy_m.copy()
    start_yaw = float(initial_box.yaw_rad)
    tangent_world = rot2(start_yaw) @ FACE_TANGENTS[face]
    recorder = None
    video_path = None
    video_paths: list[str] = []
    record_stride = 4
    if video_profiles:
        stem = video_name or f"S2_{tuple_metadata(tuple_payload)['tuple_index']}_{face}"
        profile_paths = {
            str(profile): VIDEO_DIR / f"{stem}_{str(profile)}.mp4"
            for profile in video_profiles
        }
        recorder = MultiViewRecorder(plant, profile_paths, width=1920, height=1080, fps=25)
        recorder.set_straight_reference(start_xy, start_xy + tangent_world * float(target_length))
        video_paths = recorder.paths
        record_stride = 8
        recorder.write(
            plant.data,
            f"S2 {face} STARTUP\nmode={state.get('initialization_mode')}\n"
            f"palm_min_dist={startup['min_palm_box_signed_distance_m']:.4f}m\n"
            f"geometry_valid={startup['startup_geometry_valid']}",
        )
    elif video:
        video_path = VIDEO_DIR / (video_name or f"S2_{tuple_metadata(tuple_payload)['tuple_index']}_{face}.mp4")
        recorder = mc.VideoRecorder(video_path, plant.model)
        video_paths = [str(video_path)]
        recorder.write(
            plant.data,
            f"S2 {face} STARTUP\nmode={state.get('initialization_mode')}\n"
            f"palm_min_dist={startup['min_palm_box_signed_distance_m']:.4f}m\n"
            f"geometry_valid={startup['startup_geometry_valid']}",
        )
    rows: list[dict[str, Any]] = []
    high_level_trace: list[dict[str, Any]] = []
    diagnostic_contact_trace: list[dict[str, Any]] | None = [] if diagnostic_trace_path is not None else None
    safe_abort = False
    stop_reason = "TIMEOUT"
    if not bool(startup["startup_geometry_valid"]):
        stop_reason = "STARTUP_GEOMETRY_INVALID"
        safe_abort = True
    stale_stop = False
    stale_time = None
    stale_ticks = 0
    max_ticks = int(math.ceil(float(timeout_s) / HIGH_LEVEL_DT))
    for high_tick in range(max_ticks):
        if safe_abort:
            break
        actual_robot, actual_box = planar_states(plant)
        measurement_info = {"age_s": 0.0, "stale": False, "dropout": False, "latency_s": 0.0, "profile": "ORACLE"}
        used_robot, used_box = actual_robot, actual_box
        if observation is not None:
            used_robot, used_box, measurement_info = observation.observe(actual_robot, actual_box)
        if bool(measurement_info["stale"]):
            stale_stop = True
            stale_ticks += 1
            if stale_time is None:
                stale_time = float(plant.data.time)
            limiter_before = np.asarray(c4.limiter.previous, dtype=np.float32).copy()
            limited = c4.limiter.apply(np.zeros(3, dtype=np.float32), push=False)
            command = limited.effective.copy()
            raw_observation = direct_c4_history_tick(c4, used_robot, used_box, (state["gait_phase"] + high_tick * HIGH_LEVEL_DT / GAIT_CYCLE_S) % 1.0)
            output = {
                "observation_320": raw_observation,
                "raw_action_3": np.zeros(3, dtype=np.float32),
                "requested_command": np.zeros(3, dtype=np.float32),
                "effective_command": command.copy(),
                "rate_limited": np.asarray([limited.rate_limited], dtype=np.bool_),
            }
        else:
            stale_ticks = 0
            limiter_before = np.asarray(c4.limiter.previous, dtype=np.float32).copy()
            output = c4.step(used_robot, used_box, (state["gait_phase"] + high_tick * HIGH_LEVEL_DT / GAIT_CYCLE_S) % 1.0)
            command = np.asarray(output["effective_command"], dtype=np.float32)
        target, physics_rows = run_physics_window(
            plant, falcon, command, target, recorder=recorder,
            overlay=f"S2 {face} tuple={tuple_metadata(tuple_payload)['tuple_index']}",
            diagnostic_contact_trace=diagnostic_contact_trace,
            record_stride=record_stride,
        )
        health = plant.health()
        contact = health["contact"]
        obstacle = obstacle_contacts(plant)
        box = plant.box_state()
        assert box is not None
        tangent = rot2(start_yaw) @ FACE_TANGENTS[face]
        displacement = np.asarray(box["xy"], dtype=np.float64) - start_xy
        progress = float(displacement @ tangent)
        sep = separation_state(plant, face, progress_m=progress)
        rows.append({
            "time_s": float(plant.data.time),
            "box_xy": np.asarray(box["xy"], dtype=np.float64).copy(),
            "box_yaw": float(box["yaw"]),
            "box_speed_mps": float(np.linalg.norm(box["velocity_world"])),
            "command": np.asarray(command, dtype=np.float32).copy(),
            "progress_m": progress,
            "fall": bool(health["fall"]),
            "separation": bool(sep),
            "finite": bool(health["finite"]),
            "forbidden_body_force_N": float(contact["box_forbidden_force_N"]),
            "palm_force_N": float(contact["box_palm_force_N"]),
            "allowed_box_body_force_map_N": allowed_box_body_force_map(plant),
            "allowed_box_body_force_N": float(sum(allowed_box_body_force_map(plant).values())),
            "left_contact": bool(contact["left_contact"]),
            "right_contact": bool(contact["right_contact"]),
            "dq_max_radps": float(health["dq_max_radps"]),
            "root_speed_mps": float(health["root_speed_mps"]),
            "root_yaw_rate_radps": float(health["root_yaw_rate_radps"]),
            "torque_saturation_fraction": float(health["torque_saturation_fraction"]),
            "robot_obstacle_contact": bool(obstacle["robot_contact"]),
            "box_obstacle_contact": bool(obstacle["box_contact"]),
            "observation_age_s": float(measurement_info["age_s"]),
            "observation_stale": bool(measurement_info["stale"]),
            "observation_dropout": bool(measurement_info["dropout"]),
            "observation_latency_s": float(measurement_info["latency_s"]),
        })
        if diagnostic_trace_path is not None:
            tangent_world = rot2(start_yaw) @ FACE_TANGENTS[face]
            normal_world = np.asarray((-tangent_world[1], tangent_world[0]), dtype=np.float64)
            command_world = rot2(float(actual_robot.yaw_rad)) @ np.asarray(command[:2], dtype=np.float64)
            post_robot, post_box = planar_states(plant)
            source_frame = np.asarray(output.get("observation_320", np.zeros(320, dtype=np.float32)), dtype=np.float32).reshape(10, 32)[-1]
            high_level_trace.append({
                "high_tick": int(high_tick),
                "time_s_before": float(actual_robot.timestamp_s),
                "time_s_after": float(plant.data.time),
                "measurement": measurement_info,
                "face": face,
                "face_one_hot": source_frame[-4:].copy(),
                "source_frame_32": source_frame.copy(),
                "history_320": np.asarray(output.get("observation_320"), dtype=np.float32).copy(),
                "source_reference_state": dict(c4.last_source_reference_state),
                "raw_action_3": np.asarray(output.get("raw_action_3", np.zeros(3)), dtype=np.float32).copy(),
                "requested_command": np.asarray(output.get("requested_command", np.zeros(3)), dtype=np.float32).copy(),
                "effective_command": np.asarray(command, dtype=np.float32).copy(),
                "limiter_previous_before": limiter_before,
                "rate_limited": bool(np.asarray(output.get("rate_limited", [False])).reshape(-1)[0]),
                "command_world_xy_mps": command_world,
                "tangent_world": tangent_world,
                "normal_world": normal_world,
                "robot_xy_before_m": np.asarray(actual_robot.world_xy_m, dtype=np.float64).copy(),
                "robot_yaw_before_rad": float(actual_robot.yaw_rad),
                "robot_velocity_body_before_mps": np.asarray(actual_robot.velocity_body_mps, dtype=np.float64).copy(),
                "box_xy_before_m": np.asarray(actual_box.center_world_xy_m, dtype=np.float64).copy(),
                "box_velocity_world_before_mps": np.asarray(actual_box.velocity_world_mps, dtype=np.float64).copy(),
                "robot_xy_after_m": np.asarray(post_robot.world_xy_m, dtype=np.float64).copy(),
                "robot_yaw_after_rad": float(post_robot.yaw_rad),
                "robot_velocity_body_after_mps": np.asarray(post_robot.velocity_body_mps, dtype=np.float64).copy(),
                "box_xy_after_m": np.asarray(post_box.center_world_xy_m, dtype=np.float64).copy(),
                "box_yaw_after_rad": float(post_box.yaw_rad),
                "box_velocity_world_after_mps": np.asarray(post_box.velocity_world_mps, dtype=np.float64).copy(),
                "box_tangent_velocity_after_mps": float(np.asarray(post_box.velocity_world_mps) @ tangent_world),
                "box_cross_velocity_after_mps": float(np.asarray(post_box.velocity_world_mps) @ normal_world),
                "progress_m_after": progress,
                "cross_track_m_after": float(displacement @ normal_world),
                "yaw_error_deg_after": float(math.degrees(abs(wrap(float(post_box.yaw_rad) - start_yaw)))),
                "contact_summary_after": contact,
                "health_after": {
                    "dq_max_radps": float(health["dq_max_radps"]),
                    "torque_max_Nm": float(health["torque_max_Nm"]),
                    "torque_saturation_fraction": float(health["torque_saturation_fraction"]),
                    "root_speed_mps": float(health["root_speed_mps"]),
                },
            })
        if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45.0:
            stop_reason = "UNSAFE_PHYSICAL_STATE"
            safe_abort = True
            break
        if contact["box_forbidden_force_N"] > CONTACT_THRESHOLD_N:
            stop_reason = "FORBIDDEN_BODY_CONTACT"
            safe_abort = True
            break
        if obstacle["robot_contact"] or obstacle["box_contact"]:
            stop_reason = "OBSTACLE_CONTACT"
            safe_abort = True
            break
        if stale_ticks >= 5:
            stop_reason = "STALE_STOP"
            break
        if progress >= target_length - 1e-3:
            stop_reason = "TARGET_REACHED"
            break
    stale_safe_stop: dict[str, Any] | None = None
    if stale_stop and stop_reason == "STALE_STOP":
        target, stale_safe_stop = run_safe_stop_window(
            plant,
            falcon,
            target,
            c4=c4,
            recorder=recorder,
            duration_s=5.0,
            overlay=f"S2 {face} STALE STOP",
            record_stride=record_stride,
        )
    if recorder is not None:
        recorder.close()
    metric = path_metrics(
        face=face,
        start_xy=start_xy,
        start_yaw=start_yaw,
        rows=rows,
        target_length=target_length,
        startup_geometry_valid=bool(startup["startup_geometry_valid"]),
        propulsion_initialization_valid=bool(startup["propulsion_initialization_valid"]),
        initial_allowed_box_body_force_N=float(startup["initial_allowed_box_body_force_N"]),
    )
    metric.update({
        "schema": "MUJOCO_STRAIGHT_EPISODE.v1",
        "tuple": tuple_metadata(tuple_payload),
        "face": face,
        "target_length_m": float(target_length),
        "snapshot_index": int(snapshot_index),
        "initialization": state,
        "startup_geometry_audit": startup,
        "scene": scene_meta,
        "control": {"physics_hz": mc.PHYSICS_HZ, "falcon_hz": mc.FALCON_HZ, "c4_hz": mc.C4_HZ, "arc_gate_m_inv": 0.0, "c4_history_reset_count": c4.history_reset_count, "falcon_history_restored": bool(state.get("history_restored", False)), "c4_snapshot_state_restored": c4_snapshot_restore, "external_pd_only": True, "reference_adapter": mc.SOURCE_REFERENCE_ADAPTER, "reference_metadata": mc.jsonable(c4.source_reference)},
        "stop_reason": stop_reason,
        "safe_abort": safe_abort,
        "rows": rows,
        "video_path": None if video_path is None else str(video_path),
        "video_paths": video_paths,
        "video_exists": bool(video_paths) and all(Path(path).is_file() for path in video_paths),
        "video_error": None if recorder is None else (recorder.errors if isinstance(recorder, MultiViewRecorder) else recorder.error),
        "reference_adapter": mc.SOURCE_REFERENCE_ADAPTER,
        "reference_metadata": mc.jsonable(c4.source_reference),
        "stale_stop": stale_stop,
        "stale_stop_time_s": stale_time,
        "stale_stop_ticks": stale_ticks,
        "stale_safe_stop": stale_safe_stop,
        "stale_stop_pass": bool(stale_safe_stop is not None and stale_safe_stop.get("safe_stop_pass", False)),
        "observation_mode": "ORACLE_STATE_SIM2SIM" if observation is None else "SYNTHETIC_OBS_SIM2SIM",
        "observation_profile": None if observation is None else observation.profile,
    })
    if diagnostic_trace_path is not None:
        diagnostic_payload = {
            "schema": "MUJOCO_FACE_FORENSIC_TRACE.v1",
            "tuple": tuple_metadata(tuple_payload),
            "face": face,
            "target_length_m": float(target_length),
            "initialization": state,
            "startup_geometry_audit": startup,
            "reference_metadata": mc.jsonable(c4.source_reference),
            "control": metric["control"],
            "stop_reason": stop_reason,
            "task_success": bool(metric["task_success"]),
            "path_success": bool(metric["path_success"]),
            "high_level_trace": high_level_trace,
            "physics_contact_trace": diagnostic_contact_trace or [],
            "real_g1_commands_sent": "NO",
        }
        dump_json(diagnostic_trace_path, diagnostic_payload)
        metric["diagnostic_trace_path"] = str(diagnostic_trace_path)
        metric["diagnostic_trace_high_level_rows"] = len(high_level_trace)
        metric["diagnostic_trace_physics_rows"] = len(diagnostic_contact_trace or [])
    return metric


def s2_csv_fields() -> list[str]:
    return [
        "tuple_index", "nominal_anchor", "face", "dimensions_m", "mass_kg", "box_ground_mu_target", "com_offset_m", "diagonal_inertia",
        "target_length_m", "progress_m", "progress_fraction", "final_center_error_m", "final_cross_track_m", "max_cross_track_m",
        "final_yaw_error_deg", "max_yaw_error_deg", "task_success", "path_success", "development_success", "fall", "separation",
        "kinematic_task_success", "kinematic_path_success", "actual_propulsion_evidence", "allowed_contact_seen", "startup_geometry_valid",
        "propulsion_initialization_valid", "forbidden_body_contact", "finite", "stop_reason", "safe_abort", "palm_contact_fraction",
        "left_contact_fraction", "right_contact_fraction", "max_allowed_box_body_force_N", "max_forbidden_body_force_N", "max_dq_radps",
        "max_torque_saturation_fraction", "robot_obstacle_contact", "box_obstacle_contact", "video_path", "reference_adapter",
        "initialization_mode", "robot_variant", "snapshot_index", "c4_history_reset_count", "arc_gate_m_inv", "observation_mode", "observation_profile",
    ]


def episode_to_s2_row(result: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(result.get("rows", []))
    meta = result["tuple"]
    return {
        "tuple_index": meta["tuple_index"],
        "nominal_anchor": meta.get("nominal_anchor", False),
        "face": result["face"],
        "dimensions_m": json.dumps(meta.get("dimensions_m", []), separators=(",", ":")),
        "mass_kg": meta.get("mass_kg"),
        "box_ground_mu_target": meta.get("box_ground_mu_target"),
        "com_offset_m": json.dumps(meta.get("com_offset_m", []), separators=(",", ":")),
        "diagonal_inertia": json.dumps(meta.get("diagonal_inertia", []), separators=(",", ":")),
        "target_length_m": result.get("target_length_m"),
        "progress_m": result.get("progress_m"),
        "progress_fraction": result.get("progress_fraction"),
        "final_center_error_m": result.get("final_center_error_m"),
        "final_cross_track_m": result.get("final_cross_track_m"),
        "max_cross_track_m": result.get("max_cross_track_m"),
        "final_yaw_error_deg": result.get("final_yaw_error_deg"),
        "max_yaw_error_deg": result.get("max_yaw_error_deg"),
        "task_success": result.get("task_success"),
        "path_success": result.get("path_success"),
        "development_success": result.get("development_success"),
        "kinematic_task_success": result.get("kinematic_task_success"),
        "kinematic_path_success": result.get("kinematic_path_success"),
        "actual_propulsion_evidence": result.get("actual_propulsion_evidence"),
        "allowed_contact_seen": result.get("allowed_contact_seen"),
        "startup_geometry_valid": result.get("startup_geometry_valid"),
        "propulsion_initialization_valid": result.get("propulsion_initialization_valid"),
        "fall": result.get("fall"),
        "separation": result.get("separation"),
        "forbidden_body_contact": result.get("forbidden_body_contact"),
        "finite": result.get("finite"),
        "stop_reason": result.get("stop_reason"),
        "safe_abort": result.get("safe_abort"),
        "palm_contact_fraction": float(np.mean([bool(row["palm_force_N"] > CONTACT_THRESHOLD_N) for row in rows])) if rows else 0.0,
        "left_contact_fraction": float(np.mean([bool(row["left_contact"]) for row in rows])) if rows else 0.0,
        "right_contact_fraction": float(np.mean([bool(row["right_contact"]) for row in rows])) if rows else 0.0,
        "max_allowed_box_body_force_N": result.get("max_allowed_box_body_force_N", float(max((row.get("allowed_box_body_force_N", 0.0) for row in rows), default=0.0))),
        "max_forbidden_body_force_N": float(max((row["forbidden_body_force_N"] for row in rows), default=0.0)),
        "max_dq_radps": float(max((row["dq_max_radps"] for row in rows), default=0.0)),
        "max_torque_saturation_fraction": float(max((row["torque_saturation_fraction"] for row in rows), default=0.0)),
        "robot_obstacle_contact": bool(any(row["robot_obstacle_contact"] for row in rows)),
        "box_obstacle_contact": bool(any(row["box_obstacle_contact"] for row in rows)),
        "video_path": result.get("video_path"),
        "reference_adapter": result.get("reference_adapter", result.get("control", {}).get("reference_adapter")),
        "initialization_mode": result.get("initialization", {}).get("initialization_mode", "UNKNOWN"),
        "robot_variant": result.get("startup_geometry_audit", {}).get("robot_variant", ROBOT_VARIANT),
        "snapshot_index": result.get("snapshot_index"),
        "c4_history_reset_count": result.get("control", {}).get("c4_history_reset_count"),
        "arc_gate_m_inv": result.get("control", {}).get("arc_gate_m_inv"),
        "observation_mode": result.get("observation_mode"),
        "observation_profile": result.get("observation_profile"),
    }


def write_csv_rows(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    mode = "a" if append else "w"
    with path.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        if not exists or not append:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: mc.jsonable(row.get(key)) for key in fields})


def existing_s2_keys(path: Path) -> set[tuple[str, str]]:
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        current_mode = configured_init_mode()
        current_variant = ROBOT_VARIANT
        keys: set[tuple[str, str]] = set()
        for row in csv.DictReader(stream):
            if str(row.get("initialization_mode", "")) != (
                "STATIC_HISTORICAL_PUSH_ROOT_BOX_START" if current_mode == "STATIC_HISTORICAL" else "MOVING_SNAPSHOT_CANONICAL_FACE"
            ):
                continue
            if str(row.get("robot_variant", current_variant)) != current_variant:
                continue
            keys.add((str(row.get("tuple_index")), str(row.get("face"))))
        return keys


def run_s2(*, start: int = 0, count: int | None = None, target_length: float = TARGET_STRAIGHT_M, video_indices: set[int] | None = None, smoke: bool = False) -> dict[str, Any]:
    bank = load_tuple_bank()
    entries = bank["entries"]
    if smoke:
        selected: list[tuple[Mapping[str, Any] | None, str]] = [(None, face) for face in mc.FACE_NAMES]
        target_length = SMOKE_STRAIGHT_M
    else:
        end = len(entries) if count is None else min(len(entries), int(start) + int(count))
        selected = [(mc.tuple_entry(bank, index), face) for index in range(int(start), end) for face in mc.FACE_NAMES]
    output_path = RESULTS / "MUJOCO_FOUR_FACE_FULL_D1_RESULTS.csv"
    fields = s2_csv_fields()
    existing = existing_s2_keys(output_path)
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    video_indices = set(video_indices or {0, 1150, 3276, 4095})
    for tuple_payload, face in selected:
        key = (str(tuple_metadata(tuple_payload)["tuple_index"]), face)
        if not smoke and key in existing:
            continue
        tuple_index = tuple_metadata(tuple_payload)["tuple_index"]
        should_video = bool(smoke or tuple_index in video_indices)
        try:
            result = straight_episode(
                tuple_payload,
                face,
                target_length=float(target_length),
                video=should_video,
                video_name=f"S2_{tuple_index}_{face}_{'smoke' if smoke else 'full_d1'}.mp4",
            )
            row = episode_to_s2_row(result)
            if not smoke:
                write_csv_rows(output_path, fields, [row], append=True)
            completed.append(result)
            if not bool(result.get("path_success", False)):
                failures.append({"tuple_index": tuple_index, "face": face, "stop_reason": result.get("stop_reason"), "progress_m": result.get("progress_m"), "max_cross_track_m": result.get("max_cross_track_m"), "max_yaw_error_deg": result.get("max_yaw_error_deg"), "actual_propulsion_evidence": result.get("actual_propulsion_evidence"), "startup_geometry_valid": result.get("startup_geometry_valid")})
            dump_json(RESULTS / (f"S2_SMOKE_{face}.json" if smoke else f"S2_TUPLE_{tuple_index}_{face}.json"), result)
        except Exception as exc:
            failure = {"tuple_index": tuple_index, "face": face, "error": f"{type(exc).__name__}: {exc}"}
            failures.append(failure)
            dump_json(RESULTS / (f"S2_ERROR_{tuple_index}_{face}.json"), failure)
    summary = {
        "schema": "MUJOCO_FOUR_FACE_FULL_D1_RESULTS.v1",
        "stage": "S2",
        "smoke": bool(smoke),
        "full_d1_entry_count": len(entries),
        "selected_episode_count": len(selected),
        "completed_episode_count": len(completed),
        "failure_count": len(failures),
        "path_success_count": int(sum(bool(item.get("path_success", False)) for item in completed)),
        "task_success_count": int(sum(bool(item.get("task_success", False)) for item in completed)),
        "failures": failures[:1000],
        "formal_distribution_retained": bool(smoke or (start == 0 and (count is None or int(count) == len(entries)))),
        "csv_path": str(output_path),
        "real_g1_commands_sent": "NO",
    }
    dump_json(RESULTS / ("S2_SMOKE_SUMMARY.json" if smoke else f"S2_SUMMARY_{start}_{'end' if count is None else int(start) + int(count)}.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# S3: continuous Figure 3 execution
# ---------------------------------------------------------------------------

DEPLOY_ROOT = Path("/home/ivy/robotics/audit/deployment_original/g1_box_push_deploy_u300_three_package_wiring_v2")
PLANNER_CONFIG_PATH = DEPLOY_ROOT / "config/planner_p1.json"
DEFAULT_ROBOT_RADIUS_M = 0.30503462028254147
DEFAULT_TRACKING_MARGIN_M = 0.08920371532440174
DEFAULT_PLANNER_BOUNDS = (-2.0, -2.0, 10.0, 8.0)
PRE_ATTACH_CLEARANCE_M = 0.16
REPOSITION_CONTACT_THRESHOLD_N = 1.0
FIG3_APPROACH_BRAKE_MARGIN_M = float(os.environ.get("MUJOCO_FIG3_APPROACH_BRAKE_MARGIN_M", "0.20"))
FIG3_EDGE_GATE_PROFILE = os.environ.get("MUJOCO_FIG3_EDGE_GATE", "CANONICAL").strip().upper()


def fig3_edge_gate_passes(*, along_error_m: float, cross_error_m: float, yaw_error_rad: float) -> bool:
    """Apply the selected historical phase-transition contract."""
    if FIG3_EDGE_GATE_PROFILE == "ISAAC":
        return bool(
            abs(float(along_error_m)) <= 0.18
            and abs(float(cross_error_m)) <= 0.15
            and abs(float(yaw_error_rad)) <= math.radians(15.0)
        )
    if FIG3_EDGE_GATE_PROFILE != "CANONICAL":
        raise RuntimeError(f"unsupported MUJOCO_FIG3_EDGE_GATE={FIG3_EDGE_GATE_PROFILE!r}")
    return bool(
        float(along_error_m) <= 0.05
        and abs(float(cross_error_m)) <= 0.08
        and abs(float(yaw_error_rad)) <= math.radians(8.0)
    )


def load_fig3_plan() -> dict[str, Any]:
    plan = load_json(FIG3_PLAN_PATH)
    if str(plan.get("CURRENT_FIG3_REPOSITION_PATH_VALID")) != "NO":
        raise RuntimeError("historical Figure-3 route must remain schematic-only")
    if len(plan.get("push_segments", [])) != 3 or len(plan.get("cases", [])) != 2:
        raise RuntimeError("Figure-3 plan must contain three pushes and two switches")
    return plan


def planner_parameters() -> dict[str, Any]:
    if not PLANNER_CONFIG_PATH.is_file():
        return {
            "robot_radius_m": DEFAULT_ROBOT_RADIUS_M,
            "tracking_margin_m": DEFAULT_TRACKING_MARGIN_M,
            "resolution_m": 0.05,
            "weight": 1.25,
            "bounds": DEFAULT_PLANNER_BOUNDS,
        }
    payload = load_json(PLANNER_CONFIG_PATH)
    footprint = payload.get("robot_planning_footprint", {})
    heuristic = payload.get("heuristic_and_search", {})
    bounds = tuple(float(v) for v in payload.get("workspace_bounds_xy_m", DEFAULT_PLANNER_BOUNDS))
    if len(bounds) != 4:
        bounds = DEFAULT_PLANNER_BOUNDS
    return {
        "robot_radius_m": float(footprint.get("robot_radius_m", DEFAULT_ROBOT_RADIUS_M)),
        "tracking_margin_m": float(footprint.get("tracking_margin_m", DEFAULT_TRACKING_MARGIN_M)),
        "resolution_m": float(heuristic.get("astar_resolution_m", 0.05)),
        "weight": float(heuristic.get("astar_weight", 1.25)),
        "bounds": bounds,
    }


def fig3_obstacles(plan: Mapping[str, Any]) -> list[Obstacle]:
    return [
        Obstacle(
            name=str(item["name"]),
            center_xy=tuple(float(v) for v in item["center_xy_m"]),
            size_xy=tuple(float(v) for v in item["size_xy_m"]),
        )
        for item in plan.get("scene", {}).get("obstacles", [])
    ]


def q3(value: Mapping[str, Any] | Sequence[float]) -> np.ndarray:
    if isinstance(value, Mapping):
        return np.asarray((float(value["x"]), float(value["y"]), float(value.get("yaw", 0.0))), dtype=np.float64)
    return np.asarray(value, dtype=np.float64).reshape(3)


def fig3_face_template(plan: Mapping[str, Any], face: str) -> tuple[np.ndarray, float]:
    item = plan.get("physical_template", {}).get(str(face))
    if isinstance(item, Mapping) and "measured_rel_xy_median" in item:
        return np.asarray(item["measured_rel_xy_median"], dtype=np.float64).reshape(2), float(item["relative_yaw_median_rad"])
    template = mc.TEMPLATES[str(face)]
    return np.asarray(template["xy"], dtype=np.float64).copy(), float(template["yaw"])


def fig3_face_outward(face: str, box_yaw: float) -> np.ndarray:
    local = {
        "rear": np.asarray((-1.0, 0.0), dtype=np.float64),
        "front": np.asarray((1.0, 0.0), dtype=np.float64),
        "right": np.asarray((0.0, -1.0), dtype=np.float64),
        "left": np.asarray((0.0, 1.0), dtype=np.float64),
    }[str(face)]
    return rot2(float(box_yaw)) @ local


def fig3_clearance_point(box_q: np.ndarray, face: str, dimensions: np.ndarray, clearance_m: float) -> np.ndarray:
    q = np.asarray(box_q, dtype=np.float64).reshape(3)
    length, width = [float(v) for v in np.asarray(dimensions, dtype=np.float64)[:2]]
    local = {
        "rear": (-length / 2.0 - clearance_m, 0.0),
        "front": (length / 2.0 + clearance_m, 0.0),
        "right": (0.0, -width / 2.0 - clearance_m),
        "left": (0.0, width / 2.0 + clearance_m),
    }[str(face)]
    return q[:2] + rot2(float(q[2])) @ np.asarray(local, dtype=np.float64)


def fig3_regenerate_routes(tuple_payload: Mapping[str, Any] | None, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute switch routes from the actual tuple geometry.

    The committed plan is used only as the Figure-3 task specification.  Its
    old route is never treated as a valid runtime path, especially when box
    dimensions change.
    """
    dimensions = tuple_dimensions(tuple_payload)
    geometry = BoxGeometry(float(dimensions[0]), float(dimensions[1]), float(dimensions[2]))
    params = planner_parameters()
    obstacles = fig3_obstacles(plan)
    cases: dict[str, dict[str, Any]] = {}
    for case in plan.get("cases", []):
        name = str(case["case"])
        box_q = q3(case["box_pose_q"])
        source = str(case["source_face"])
        target = str(case["target_face"])
        start = fig3_clearance_point(box_q, source, dimensions, params["robot_radius_m"] + params["tracking_margin_m"] + params["resolution_m"])
        goal = fig3_clearance_point(box_q, target, dimensions, params["robot_radius_m"] + params["tracking_margin_m"] + params["resolution_m"])
        result = astar_base_path(
            start_xy=start,
            goal_xy=goal,
            box=BoxPose(float(box_q[0]), float(box_q[1]), float(box_q[2])),
            geometry=geometry,
            obstacles=obstacles,
            robot_radius_m=params["robot_radius_m"],
            tracking_margin_m=params["tracking_margin_m"],
            resolution_m=params["resolution_m"],
            bounds=params["bounds"],
            weight=params["weight"],
        )
        route = np.asarray(result.path_xy, dtype=np.float64).reshape((-1, 2)) if result.passed else np.empty((0, 2), dtype=np.float64)
        cases[name] = {
            "case": name,
            "source_face": source,
            "target_face": target,
            "box_pose_q": box_q.tolist(),
            "start_clearance_xy": start.tolist(),
            "goal_clearance_xy": goal.tolist(),
            "astar_pass": bool(result.passed),
            "astar_reason": str(result.reason),
            "route_length_m": float(result.length_m),
            "expanded_nodes": int(result.expanded_nodes),
            "route_xy": route.tolist(),
            "historical_route_used": False,
            "geometry": geometry.__dict__,
        }
    return {
        "schema": "MUJOCO_FIG3_GEOMETRIC_ROUTE_PREFLIGHT.v1",
        "tuple": tuple_metadata(tuple_payload),
        "planner_parameters": params,
        "obstacles": [ob.__dict__ for ob in obstacles],
        "cases": cases,
        "all_routes_pass": bool(cases) and all(bool(item["astar_pass"]) for item in cases.values()),
        "historical_plan_path_valid_flag": plan.get("CURRENT_FIG3_REPOSITION_PATH_VALID"),
        "runtime_geometry_mutation": False,
    }


def fig3_template_target(plant: mc.Plant, plan: Mapping[str, Any], face: str, *, outward_offset_m: float = 0.0) -> tuple[np.ndarray, float, dict[str, float]]:
    box = plant.box_state()
    if box is None:
        raise RuntimeError("Figure-3 template target requires a box")
    relative, relative_yaw = fig3_face_template(plan, face)
    adjusted = relative.copy()
    if face == "rear":
        adjusted[0] -= float(outward_offset_m)
    elif face == "front":
        adjusted[0] += float(outward_offset_m)
    elif face == "right":
        adjusted[1] -= float(outward_offset_m)
    elif face == "left":
        adjusted[1] += float(outward_offset_m)
    target = np.asarray(box["xy"], dtype=np.float64) + rot2(float(box["yaw"])) @ adjusted
    normal_axis = 0 if face in ("rear", "front") else 1
    tangent_axis = 1 - normal_axis
    return target, wrap(float(box["yaw"]) + relative_yaw), {
        "target_normal_gap_m": float(adjusted[normal_axis]),
        "target_tangent_offset_m": float(adjusted[tangent_axis]),
    }


def fig3_template_error(plant: mc.Plant, plan: Mapping[str, Any], face: str) -> dict[str, float]:
    box = plant.box_state()
    if box is None:
        raise RuntimeError("Figure-3 template error requires a box")
    relative, relative_yaw = fig3_face_template(plan, face)
    delta = plant.root_pos()[:2] - np.asarray(box["xy"], dtype=np.float64)
    actual = rot2(-float(box["yaw"])) @ delta
    actual_yaw = wrap(plant.root_yaw() - float(box["yaw"]))
    normal_axis = 0 if face in ("rear", "front") else 1
    tangent_axis = 1 - normal_axis
    return {
        "relative_x_m": float(actual[0]),
        "relative_y_m": float(actual[1]),
        "relative_yaw_rad": actual_yaw,
        "normal_error_m": float((actual - relative)[normal_axis]),
        "tangent_error_m": float((actual - relative)[tangent_axis]),
        "yaw_error_rad": wrap(actual_yaw - relative_yaw),
    }


def fig3_approach_brake_margin(plant: mc.Plant, spec: Mapping[str, Any]) -> float:
    """Choose a conservative pre-goal stop distance from measured box speed.

    This is an executor timing guard: it requests the existing rate-limited
    zero command before the geometric goal so the box can dissipate momentum.
    It does not apply force, change the actor, or relax the goal metric.
    """
    box = plant.box_state()
    if box is None:
        return float(FIG3_APPROACH_BRAKE_MARGIN_M)
    tangent = np.asarray(spec["tangent"], dtype=np.float64).reshape(2)
    forward_speed = max(0.0, float(np.asarray(box["velocity_world"], dtype=np.float64) @ tangent))
    return float(max(FIG3_APPROACH_BRAKE_MARGIN_M, 0.08 + 0.35 * forward_speed))


class MultiViewRecorder:
    """Small adapter over the existing MuJoCo recorder for auditable views."""

    def __init__(
        self,
        plant: mc.Plant,
        paths: Mapping[str, Path],
        *,
        width: int = 960,
        height: int = 600,
        fps: int = 50,
    ):
        self.plant = plant
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.reference: tuple[np.ndarray, np.ndarray] | None = None
        self.items: list[tuple[str, mc.VideoRecorder]] = []
        for profile, path in paths.items():
            self.items.append((
                str(profile),
                mc.VideoRecorder(
                    path,
                    plant.model,
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    profile=str(profile),
                    visualize_contacts=str(profile) == "contact_debug",
                ),
            ))

    def set_straight_reference(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> None:
        self.reference = (
            np.asarray(start_xy, dtype=np.float64).reshape(2).copy(),
            np.asarray(goal_xy, dtype=np.float64).reshape(2).copy(),
        )
        for _, recorder in self.items:
            recorder.set_top_reference(*self.reference)

    def write(self, data: Any, text: str = "") -> None:
        box = self.plant.box_state()
        box_xy = None if box is None else np.asarray(box["xy"], dtype=np.float64)
        for profile, recorder in self.items:
            if profile in ("global", "world_3p"):
                recorder.camera.distance = 8.5
                recorder.camera.azimuth = 135.0
                recorder.camera.elevation = -28.0
            elif profile in ("side_contact", "contact"):
                recorder.camera.distance = 1.8
                recorder.camera.azimuth = 125.0
                recorder.camera.elevation = -10.0
            elif profile == "top_trajectory":
                recorder.camera.distance = 8.5
                recorder.camera.azimuth = 0.0
                recorder.camera.elevation = -89.0
            elif profile == "contact_debug":
                recorder.camera.distance = 2.4
                recorder.camera.azimuth = 125.0
                recorder.camera.elevation = -5.0
            recorder.write(data, f"{profile.upper()}\n{text}", world_xy=box_xy)

    def close(self) -> None:
        for _, recorder in self.items:
            recorder.close()

    @property
    def errors(self) -> dict[str, str | None]:
        return {profile: recorder.error for profile, recorder in self.items}

    @property
    def paths(self) -> list[str]:
        return [str(recorder.path) for _, recorder in self.items]


def run_safe_stop_window(
    plant: mc.Plant,
    falcon: mc.FalconRuntime,
    target: np.ndarray,
    *,
    c4: mc.C4Pipeline | None = None,
    recorder: MultiViewRecorder | None = None,
    duration_s: float = 5.0,
    overlay: str = "SAFE STOP",
    record_stride: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ticks = int(math.ceil(float(duration_s) / HIGH_LEVEL_DT))
    for tick in range(ticks):
        robot, box = planar_states(plant)
        if c4 is not None:
            command = c4.limiter.apply(np.zeros(3, dtype=np.float32), push=False).effective
            direct_c4_history_tick(c4, robot, box, (tick * HIGH_LEVEL_DT / GAIT_CYCLE_S) % 1.0)
        else:
            command = np.zeros(3, dtype=np.float32)
        target, _ = run_physics_window(
            plant,
            falcon,
            command,
            target,
            recorder=recorder,
            overlay=overlay,
            record_stride=record_stride,
        )
        health = plant.health()
        rows.append({
            "time_s": float(plant.data.time),
            "root_speed_mps": float(health["root_speed_mps"]),
            "yaw_rate_radps": float(health["root_yaw_rate_radps"]),
            "dq_max_radps": float(health["dq_max_radps"]),
            "torque_saturation_fraction": float(health["torque_saturation_fraction"]),
            "root_height_m": float(health["root_height_m"]),
            "fall": bool(health["fall"]),
            "finite": bool(health["finite"]),
            "command": np.asarray(command, dtype=np.float32).copy(),
        })
        if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45.0:
            break
    tail = rows[-ticks:] if rows else []
    mean_speed = float(np.mean([row["root_speed_mps"] for row in tail])) if tail else float("inf")
    max_speed = float(np.max([row["root_speed_mps"] for row in tail])) if tail else float("inf")
    metric = {
        "duration_s": float(len(rows) * HIGH_LEVEL_DT),
        "samples": len(rows),
        "tail_mean_root_speed_mps": mean_speed,
        "tail_max_root_speed_mps": max_speed,
        "tail_window_s": float(min(duration_s, len(rows) * HIGH_LEVEL_DT)),
        "fall_seen": bool(any(row["fall"] for row in rows)),
        "nonfinite_seen": bool(any(not row["finite"] for row in rows)),
        "max_dq_radps": float(max((row["dq_max_radps"] for row in rows), default=0.0)),
        "max_torque_saturation_fraction": float(max((row["torque_saturation_fraction"] for row in rows), default=0.0)),
        "pass_threshold_mean_root_speed_mps": 0.08,
        "safe_stop_pass": bool(rows and mean_speed <= 0.08 and not any(row["fall"] or not row["finite"] for row in rows)),
        "rows": rows,
    }
    return target, metric


def fig3_push_specs(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for item in plan["push_segments"]:
        start = q3(item["start_se2"])
        goal = q3(item["goal_se2"])
        tangent = np.asarray(item["tangent"], dtype=np.float64).reshape(2)
        tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
        specs.append({
            "edge_id": str(item["edge_id"]),
            "template": str(item["template"]),
            "family": str(item.get("family", f"{item['template']}_straight")),
            "start_se2": start,
            "goal_se2": goal,
            "tangent": tangent,
            "length_m": float(item["length_m"]),
            "rolling_boundaries_m": [float(v) for v in item.get("rolling_boundaries_m", [])],
        })
    return specs


def fig3_trace_row(
    plant: mc.Plant,
    *,
    phase: str,
    edge_index: int,
    command: np.ndarray,
    spec: Mapping[str, Any] | None,
    route: np.ndarray | None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    robot, box = planar_states(plant)
    health = plant.health()
    obstacle = obstacle_contacts(plant)
    body_forces = plant.box_body_force_map()
    allowed_forces = allowed_box_body_force_map(plant)
    if spec is not None:
        start = np.asarray(spec["start_se2"], dtype=np.float64)
        tangent = np.asarray(spec["tangent"], dtype=np.float64)
        normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
        delta = np.asarray(box.center_world_xy_m, dtype=np.float64) - start[:2]
        s_m = float(delta @ tangent)
        cross_m = float(delta @ normal)
        yaw_error = wrap(float(box.yaw_rad) - float(start[2]))
        reference_xy = start[:2] + tangent * s_m
        remaining = float(spec["length_m"] - s_m)
        separation = separation_state(plant, str(spec["template"]), progress_m=s_m)
    else:
        s_m = 0.0; cross_m = 0.0; yaw_error = 0.0; reference_xy = np.asarray(box.center_world_xy_m, dtype=np.float64); remaining = 0.0; separation = False
    row: dict[str, Any] = {
        "step": 0,
        "time_s": float(plant.data.time),
        "phase": str(phase),
        "edge_index": int(edge_index),
        "edge_id": None if spec is None else str(spec["edge_id"]),
        "robot_xy": np.asarray(robot.world_xy_m, dtype=np.float64).copy(),
        "box_xy": np.asarray(box.center_world_xy_m, dtype=np.float64).copy(),
        "robot_yaw": float(robot.yaw_rad),
        "box_yaw": float(box.yaw_rad),
        "reference_xy": reference_xy,
        "progress_m": float(s_m),
        "remaining_m": float(remaining),
        "cross_track_m": float(cross_m),
        "yaw_error_rad": float(yaw_error),
        "box_speed_mps": float(np.linalg.norm(box.velocity_world_mps)),
        "box_yaw_rate_radps": float(box.yaw_rate_radps),
        "command": np.asarray(command, dtype=np.float32).copy(),
        "root_speed_mps": float(health["root_speed_mps"]),
        "root_yaw_rate_radps": float(health["root_yaw_rate_radps"]),
        "dq_max_radps": float(health["dq_max_radps"]),
        "torque_saturation_fraction": float(health["torque_saturation_fraction"]),
        "root_height_m": float(health["root_height_m"]),
        "fall": bool(health["fall"]),
        "separation": bool(separation),
        "finite": bool(health["finite"]),
        "forbidden_body_force_N": float(health["contact"]["box_forbidden_force_N"]),
        "palm_force_N": float(health["contact"]["box_palm_force_N"]),
        "allowed_box_body_force_map_N": body_forces,
        "allowed_box_body_force_N": float(sum(allowed_forces.values())),
        "allowed_box_body_force_only_map_N": allowed_forces,
        "reposition_box_contact_max_N": float(max(body_forces.values(), default=0.0)),
        "robot_obstacle_contact": bool(obstacle["robot_contact"]),
        "box_obstacle_contact": bool(obstacle["box_contact"]),
        "obstacle_robot_force_N": obstacle["robot_force_N"],
        "obstacle_box_force_N": obstacle["box_force_N"],
        "route_waypoint_count": 0 if route is None else int(len(route)),
        "history_reset_count": 0,
        "falcon_history_reset": False,
        "reference_reanchored": False,
        "teleport_after_q0": False,
        "snapshot_restore_after_q0": False,
    }
    if route is not None and len(route):
        row["route_nearest_index"] = int(np.argmin(np.linalg.norm(route - row["robot_xy"][None, :], axis=1)))
    else:
        row["route_nearest_index"] = 0
    if context:
        row.update({str(key): mc.jsonable(value) for key, value in context.items()})
    return row


def _fig3_transition(transitions: list[dict[str, Any]], from_phase: str, to_phase: str, detail: str, plant: mc.Plant) -> None:
    transitions.append({
        "time_s": float(plant.data.time),
        "from": str(from_phase),
        "to": str(to_phase),
        "detail": str(detail),
        "snapshot_restore": False,
        "root_teleport": False,
        "box_teleport": False,
        "actor_history_reset": False,
        "falcon_history_reset": False,
        "rate_limiter_reset": False,
    })


def run_fig3(
    tuple_payload: Mapping[str, Any] | None = None,
    *,
    video: bool = True,
    snapshot_index: int = 0,
    max_push_steps: int = 600,
    max_reposition_steps: int = 450,
    tag: str | None = None,
) -> dict[str, Any]:
    plan = load_fig3_plan()
    tuple_meta = tuple_metadata(tuple_payload)
    tuple_index = str(tuple_meta["tuple_index"])
    route_preflight = fig3_regenerate_routes(tuple_payload, plan)
    preflight_path = RESULTS / f"FIG3_ROUTE_PREFLIGHT_{tuple_index}.json"
    dump_json(preflight_path, route_preflight)
    if not bool(route_preflight["all_routes_pass"]):
        result = {
            "schema": "MUJOCO_FIG3_CONTINUOUS_RESULT.v1",
            "stage": "S3",
            "tuple": tuple_meta,
            "planner_preflight": route_preflight,
            "task_success": False,
            "path_success": False,
            "q1_reposition": False,
            "q2_reposition": False,
            "q1_reacquire": False,
            "q2_reacquire": False,
            "failure_phase": "PLANNER_PREFLIGHT",
            "failure_reason": "ASTAR_ROUTE_INVALID",
            "safe_stop_pass": False,
            "real_g1_commands_sent": "NO",
        }
        dump_json(RESULTS / f"FIG3_MUJOCO_{tuple_index}.json", result)
        return result

    obstacles = plan.get("scene", {}).get("obstacles", [])
    xml_path, scene_meta = tuple_xml(tuple_payload, obstacles=obstacles, tag="fig3")
    config = mc.load_yaml(CONFIG_PATH)
    q_upper = mc.load_q_upper(Q_UPPER_PATH)
    plant = mc.Plant(xml_path, config, include_box=True)
    falcon = mc.FalconRuntime(FALCON_PATH, q_upper, config)
    state = plan_initial_state(
        plant,
        falcon,
        tuple_payload,
        face="rear",
        snapshot_index=snapshot_index,
        recenter_box_xy=(0.0, 0.0),
        recenter_box_yaw=0.0,
        use_measured_rear_template=True,
    )
    startup = startup_geometry_audit(plant, state)
    c4 = mc.C4Pipeline(C4_PATH, CONFIG_PATH, Q_UPPER_PATH)
    c4.reset()
    specs = fig3_push_specs(plan)
    initial_robot, initial_box = planar_states(plant)
    build_c4_reference(
        c4,
        specs[0]["template"],
        specs[0]["start_se2"][:2],
        float(specs[0]["start_se2"][2]),
        float(specs[0]["length_m"]),
        initial_box,
        current_robot=initial_robot,
        path_tangent_world=np.asarray(specs[0]["tangent"], dtype=np.float64),
    )
    if state.get("history_restored", False):
        c4_snapshot_restore = restore_c4_snapshot_state(c4, state)
    else:
        c4_snapshot_restore = {
            "restored": False,
            "reason": "STATIC_HISTORICAL_ZERO_RUNTIME_STATE",
            "rate_limiter_state": np.zeros(3, dtype=np.float32),
            "previous_residual_action": np.zeros(3, dtype=np.float32),
        }
    target = restore_falcon_target_from_state(plant, state)

    recorder: MultiViewRecorder | None = None
    video_paths: list[str] = []
    highres_video = str(os.environ.get("MUJOCO_VIDEO_HIGHRES", "0")).strip().lower() in {"1", "true", "yes", "on"}
    video_record_stride = 8 if highres_video else 4
    if video:
        suffix = tag or tuple_index
        if highres_video:
            recorder = MultiViewRecorder(
                plant,
                {
                    "world_3p": VIDEO_DIR / f"S3_FIG3_{suffix}_world_3p.mp4",
                    "side_contact": VIDEO_DIR / f"S3_FIG3_{suffix}_side_contact.mp4",
                    "top_trajectory": VIDEO_DIR / f"S3_FIG3_{suffix}_top_trajectory.mp4",
                    "contact_debug": VIDEO_DIR / f"S3_FIG3_{suffix}_contact_debug.mp4",
                },
                width=1920,
                height=1080,
                fps=25,
            )
        else:
            recorder = MultiViewRecorder(
                plant,
                {
                    "global": VIDEO_DIR / f"S3_FIG3_{suffix}_global.mp4",
                    "contact": VIDEO_DIR / f"S3_FIG3_{suffix}_contact.mp4",
                },
            )
        # The overlay is a compact global reference for the top view.  The
        # complete piecewise route remains in planner_preflight and telemetry.
        if highres_video:
            final_spec = specs[-1]
            final_goal = np.asarray(final_spec["start_se2"][:2], dtype=np.float64) + np.asarray(final_spec["tangent"], dtype=np.float64) * float(final_spec["length_m"])
            recorder.set_straight_reference(
                np.asarray(specs[0]["start_se2"][:2], dtype=np.float64),
                final_goal,
            )
        video_paths = recorder.paths
        recorder.write(
            plant.data,
            f"S3 FIG3 STARTUP\nmode={state.get('initialization_mode')}\n"
            f"palm_min_dist={startup['min_palm_box_signed_distance_m']:.4f}m\n"
            f"geometry_valid={startup['startup_geometry_valid']}",
        )

    if not bool(startup["startup_geometry_valid"]):
        if recorder is not None:
            recorder.close()
        result = {
            "schema": "MUJOCO_FIG3_CONTINUOUS_RESULT.v1",
            "stage": "S3",
            "tuple": tuple_meta,
            "scene": scene_meta,
            "initialization": state,
            "startup_geometry_audit": startup,
            "c4_snapshot_state_restore": c4_snapshot_restore,
            "planner_preflight": route_preflight,
            "task_success": False,
            "path_success": False,
            "task_safety_joint_success": False,
            "q1_reposition": False,
            "q2_reposition": False,
            "q1_reacquire": False,
            "q2_reacquire": False,
            "failure_phase": "STARTUP",
            "failure_reason": "STARTUP_GEOMETRY_INVALID",
            "safe_stop_pass": False,
            "video_paths": video_paths,
            "video_exists": [Path(path).is_file() for path in video_paths],
            "real_g1_commands_sent": "NO",
        }
        dump_json(RESULTS / f"FIG3_MUJOCO_{tuple_index}.json", result)
        return result

    transitions: list[dict[str, Any]] = [{
        "time_s": float(plant.data.time),
        "from": "INITIALIZED",
        "to": "PUSH",
        "detail": specs[0]["edge_id"],
        "snapshot_restore": bool(state.get("history_restored", False)),
        "root_teleport": False,
        "box_teleport": False,
    }]
    trace: list[dict[str, Any]] = []
    forbidden_contact_events: list[dict[str, Any]] = []
    edge_rows: dict[int, list[dict[str, Any]]] = {index: [] for index in range(len(specs))}
    rolling_boundaries: list[dict[str, Any]] = []
    completed_boundaries: dict[int, set[float]] = {index: set() for index in range(len(specs))}
    reposition_results: dict[str, dict[str, Any]] = {}
    reacquire_results: list[dict[str, Any]] = []
    phase = "PUSH"
    edge_index = 0
    route: np.ndarray | None = None
    active_case: Mapping[str, Any] | None = None
    reposition: RepositionExecutor | None = None
    settle_count = 0
    phase_steps = 0
    engage_start_box: np.ndarray | None = None
    engage_ticks = 0
    release_heading = float(plant.root_yaw())
    failure_phase: str | None = None
    failure_reason: str | None = None
    last_command = np.asarray(c4.limiter.previous, dtype=np.float32).copy()
    gait_phase = float(state["gait_phase"])
    safety_abort = False

    def fail(current_phase: str, reason: str) -> None:
        nonlocal phase, failure_phase, failure_reason, safety_abort
        if failure_phase is None:
            failure_phase = str(current_phase)
            failure_reason = str(reason)
        phase = "FAILED"
        safety_abort = True

    max_total_steps = int(max_push_steps * len(specs) + max_reposition_steps * 2 + 1000)
    for _ in range(max_total_steps):
        spec = specs[edge_index] if edge_index < len(specs) else None
        current_robot, current_box = planar_states(plant)
        command = np.zeros(3, dtype=np.float32)
        internal_info: dict[str, Any] = {}
        route_for_trace = route

        try:
            if phase == "PUSH":
                assert spec is not None
                output = c4.step(current_robot, current_box, (gait_phase + phase_steps * HIGH_LEVEL_DT / GAIT_CYCLE_S) % 1.0)
                command = np.asarray(output["effective_command"], dtype=np.float32)
            elif phase == "STOP_SETTLE":
                command = c4.limiter.apply(np.zeros(3, dtype=np.float32), push=False).effective
                direct_c4_history_tick(c4, current_robot, current_box, (gait_phase + phase_steps * HIGH_LEVEL_DT / GAIT_CYCLE_S) % 1.0)
            elif phase in ("REPOSITION",):
                if reposition is None or active_case is None or route is None:
                    fail(phase, "REPOSITION_STATE_MISSING")
                    break
                internal = str(reposition.phase)
                target_xy = None
                target_yaw = None
                template_error = None
                if internal == "RELEASE":
                    box_state = plant.box_state()
                    assert box_state is not None
                    outward = fig3_face_outward(str(active_case["source_face"]), float(box_state["yaw"]))
                    staging = route[0] + 0.30 * outward
                    direction = route[min(1, len(route) - 1)] - route[0]
                    route_yaw = math.atan2(float(direction[1]), float(direction[0])) if np.linalg.norm(direction) > 1e-8 else float(current_robot.yaw_rad)
                    stage = str(reposition.release_stage)
                    target_xy = staging if stage in ("WITHDRAW", "ALIGN_ROUTE") else route[0]
                    target_yaw = release_heading if stage == "WITHDRAW" else route_yaw
                    internal_info.update({"release_stage": stage, "staging_xy": staging.copy(), "route_entry_yaw": route_yaw})
                elif internal == "PRE_ATTACH":
                    next_face = str(specs[edge_index + 1]["template"])
                    target_xy, target_yaw, target_meta = fig3_template_target(plant, plan, next_face, outward_offset_m=PRE_ATTACH_CLEARANCE_M)
                    template_error = fig3_template_error(plant, plan, next_face)
                    internal_info.update(target_meta)
                elif internal == "ENGAGE":
                    next_face = str(specs[edge_index + 1]["template"])
                    outward_offset = -0.05 if engage_ticks >= 20 else 0.0
                    target_xy, target_yaw, target_meta = fig3_template_target(plant, plan, next_face, outward_offset_m=outward_offset)
                    template_error = fig3_template_error(plant, plan, next_face)
                    internal_info.update(target_meta)
                body_forces = plant.box_body_force_map()
                contact_max = float(max(body_forces.values(), default=0.0))
                command, internal_after, step_info = reposition.step(
                    robot_xy=current_robot.world_xy_m,
                    robot_yaw=float(current_robot.yaw_rad),
                    box_speed_mps=float(np.linalg.norm(current_box.velocity_world_mps)),
                    box_yaw_rate_radps=float(current_box.yaw_rate_radps),
                    command=last_command,
                    robot_box_contact_max_n=contact_max,
                    target_xy=target_xy,
                    target_yaw=target_yaw,
                    template_error=template_error,
                    engage_progress_m=0.0 if engage_start_box is None else float(np.dot(current_box.center_world_xy_m - engage_start_box, specs[edge_index + 1]["tangent"])),
                )
                internal_info.update(step_info)
                internal_info["reposition_phase_before"] = internal
                internal_info["reposition_phase_after"] = str(internal_after)
                direct_c4_history_tick(c4, current_robot, current_box, (gait_phase + phase_steps * HIGH_LEVEL_DT / GAIT_CYCLE_S) % 1.0)
                if internal == "ENGAGE":
                    engage_ticks += 1
                elif internal_after == "ENGAGE":
                    engage_ticks = 0
                if internal_after == "PUSH":
                    next_spec = specs[edge_index + 1]
                    assert engage_start_box is not None
                    positive_progress = float(np.dot(current_box.center_world_xy_m - engage_start_box, next_spec["tangent"]))
                    next_error = fig3_template_error(plant, plan, str(next_spec["template"]))
                    centerline_ok = bool(
                        abs(next_error["tangent_error_m"]) <= 0.08
                        and abs(next_error["normal_error_m"]) <= 0.15
                        and abs(next_error["yaw_error_rad"]) <= math.radians(12.0)
                    )
                    if positive_progress >= 0.01 and centerline_ok:
                        reacquire_results.append({
                            "case": str(active_case["case"]),
                            "target_face": str(next_spec["template"]),
                            "positive_box_progress_m": positive_progress,
                            "template_error": next_error,
                            "centerline_pass": centerline_ok,
                            "palm_contact_required": False,
                        })
                        reposition_results[str(active_case["case"])].update({
                            "dynamic_pass": True,
                            "box_pose_at_end": np.asarray(current_box.center_world_xy_m, dtype=np.float64).tolist() + [float(current_box.yaw_rad)],
                            "reacquire": True,
                        })
                        edge_index += 1
                        build_c4_reference(
                            c4,
                            next_spec["template"],
                            next_spec["start_se2"][:2],
                            float(next_spec["start_se2"][2]),
                            float(next_spec["length_m"]),
                            current_box,
                            current_robot=current_robot,
                            path_tangent_world=np.asarray(next_spec["tangent"], dtype=np.float64),
                        )
                        phase = "PUSH"
                        phase_steps = 0
                        route = None
                        active_case = None
                        reposition = None
                        engage_start_box = None
                        engage_ticks = 0
                        _fig3_transition(transitions, "REPOSITION", "PUSH", next_spec["edge_id"], plant)
                        last_command = command.copy()
                        # The physical window below still belongs to ENGAGE;
                        # it is retained in the trace before the next actor tick.
                elif internal_after == "ENGAGE" and engage_start_box is None:
                    engage_start_box = np.asarray(current_box.center_world_xy_m, dtype=np.float64).copy()
            elif phase == "SAFE_STOP":
                break
            elif phase == "FAILED":
                break
            else:
                fail(phase, "UNKNOWN_FIG3_PHASE")
                break
        except Exception as exc:
            fail(phase, f"{type(exc).__name__}:{exc}")
            break

        target, _ = run_physics_window(
            plant,
            falcon,
            command,
            target,
            recorder=recorder,
            overlay=f"S3 FIG3 tuple={tuple_index} phase={phase} edge={edge_index + 1}/{len(specs)}",
            forbidden_contact_events=forbidden_contact_events,
            record_stride=video_record_stride,
        )
        last_command = np.asarray(command, dtype=np.float32).copy()
        row = fig3_trace_row(
            plant,
            phase=phase,
            edge_index=edge_index,
            command=command,
            spec=spec,
            route=route_for_trace,
            context={"phase_step": phase_steps, **internal_info},
        )
        row["step"] = len(trace)
        row["history_reset_count"] = int(c4.history_reset_count)
        trace.append(row)
        if phase in ("PUSH", "STOP_SETTLE") and edge_index in edge_rows:
            edge_rows[edge_index].append(row)

        health = plant.health()
        contact = health["contact"]
        obstacle = obstacle_contacts(plant)
        reposition_contact = float(row["reposition_box_contact_max_N"])
        if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45.0:
            fail(phase, "UNSAFE_PHYSICAL_STATE")
        elif obstacle["robot_contact"] or obstacle["box_contact"]:
            fail(phase, "OBSTACLE_CONTACT")
        elif phase == "PUSH" and float(contact["box_forbidden_force_N"]) > CONTACT_THRESHOLD_N:
            fail(phase, "FORBIDDEN_BODY_CONTACT")
        elif phase == "REPOSITION" and reposition_contact_gate_fails(
            outer_phase=phase,
            inner_phase=None if reposition is None else str(reposition.phase),
            max_contact_force_n=reposition_contact,
            target_face=None if active_case is None else str(active_case.get("target_face")),
            contacts=contact_rows_with_box_face(plant),
            allowed_body_tokens=plant.allowed_push_body_tokens,
            threshold_n=REPOSITION_CONTACT_THRESHOLD_N,
        ):
            fail(phase, "REPOSITION_BOX_CONTACT")
        if safety_abort:
            break

        box_after = plant.box_state()
        assert box_after is not None
        if phase == "PUSH":
            assert spec is not None
            delta = np.asarray(box_after["xy"], dtype=np.float64) - np.asarray(spec["start_se2"][:2], dtype=np.float64)
            progress = float(delta @ np.asarray(spec["tangent"], dtype=np.float64))
            for boundary in spec["rolling_boundaries_m"]:
                key = round(float(boundary), 9)
                if progress >= float(boundary) and key not in completed_boundaries[edge_index]:
                    completed_boundaries[edge_index].add(key)
                    rolling_boundaries.append({
                        "edge_index": edge_index,
                        "edge_id": spec["edge_id"],
                        "s_m": float(boundary),
                        "planned_q_subgoal": (np.asarray(spec["start_se2"], dtype=np.float64) + np.asarray((*((np.asarray(spec["tangent"]) * float(boundary)).tolist()), 0.0))).tolist(),
                        "actual_box_se2": np.asarray(box_after["xy"], dtype=np.float64).tolist() + [float(box_after["yaw"])],
                        "reference_origin_se2": np.asarray(spec["start_se2"], dtype=np.float64).tolist(),
                        "snapshot_restore": False,
                        "root_teleport": False,
                        "actor_history_reset": False,
                        "falcon_history_reset": False,
                        "rate_limiter_reset": False,
                    })
            approach_margin = fig3_approach_brake_margin(plant, spec)
            if progress >= float(spec["length_m"]) - approach_margin:
                settle_count = 0
                phase = "STOP_SETTLE"
                phase_steps = 0
                _fig3_transition(
                    transitions,
                    "PUSH",
                    "STOP_SETTLE",
                    f"{spec['edge_id']}:approach_brake_margin={approach_margin:.4f}m",
                    plant,
                )
            elif phase_steps >= max_push_steps:
                fail("PUSH", "PUSH_TIMEOUT")
        elif phase == "STOP_SETTLE":
            settled = bool(
                np.linalg.norm(np.asarray(box_after["velocity_world"], dtype=np.float64)) < 0.025
                and abs(float(box_after["yaw_rate"])) < 0.05
                and np.linalg.norm(command) < 0.025
                and float(row["reposition_box_contact_max_N"]) <= REPOSITION_CONTACT_THRESHOLD_N
            )
            settle_count = settle_count + 1 if settled else 0
            if settle_count >= 5:
                assert spec is not None
                settled_progress = float(
                    (np.asarray(box_after["xy"], dtype=np.float64) - np.asarray(spec["start_se2"][:2], dtype=np.float64))
                    @ np.asarray(spec["tangent"], dtype=np.float64)
                )
                if settled_progress < float(spec["length_m"]) - 1.0e-3:
                    phase = "PUSH"
                    phase_steps = 0
                    settle_count = 0
                    _fig3_transition(transitions, "STOP_SETTLE", "PUSH", f"{spec['edge_id']}:resume_before_goal", plant)
                else:
                    along_error_m = settled_progress - float(spec["length_m"])
                    cross_error_m = float(
                        (np.asarray(box_after["xy"], dtype=np.float64) - np.asarray(spec["start_se2"][:2], dtype=np.float64))
                        @ np.asarray((-spec["tangent"][1], spec["tangent"][0]), dtype=np.float64)
                    )
                    yaw_error_rad = wrap(float(box_after["yaw"]) - float(spec["start_se2"][2]))
                    if not fig3_edge_gate_passes(
                        along_error_m=along_error_m,
                        cross_error_m=cross_error_m,
                        yaw_error_rad=yaw_error_rad,
                    ):
                        fail("STOP_SETTLE", "PUSH_GOAL_PATH_INVALID")
                    elif edge_index == len(specs) - 1:
                        phase = "SAFE_STOP"
                        phase_steps = 0
                        _fig3_transition(transitions, "STOP_SETTLE", "SAFE_STOP", "planner_goal_reached", plant)
                    else:
                        case_name = str(plan["cases"][edge_index]["case"])
                        active_case = next(item for item in plan["cases"] if str(item["case"]) == case_name)
                        route = np.asarray(route_preflight["cases"][case_name]["route_xy"], dtype=np.float64)
                        reposition = RepositionExecutor()
                        reposition.limiter = c4.limiter
                        reposition.begin(route, str(active_case["source_face"]), str(active_case["target_face"]))
                        reposition_results[case_name] = {
                            "case": case_name,
                            "source_face": str(active_case["source_face"]),
                            "target_face": str(active_case["target_face"]),
                            "geometric_path_valid": True,
                            "dynamic_pass": False,
                            "reacquire": False,
                            "route": route.tolist(),
                            "box_pose_at_start": np.asarray(box_after["xy"], dtype=np.float64).tolist() + [float(box_after["yaw"])],
                            "contact_threshold_N": REPOSITION_CONTACT_THRESHOLD_N,
                        }
                        release_heading = float(plant.root_yaw())
                        engage_start_box = None
                        engage_ticks = 0
                        phase = "REPOSITION"
                        phase_steps = 0
                        _fig3_transition(transitions, "STOP_SETTLE", "REPOSITION", case_name, plant)
            elif phase_steps >= 80:
                fail("STOP_SETTLE", "STOP_SETTLE_TIMEOUT")
        elif phase == "REPOSITION":
            if reposition is None:
                fail("REPOSITION", "REPOSITION_EXECUTOR_MISSING")
            else:
                internal_phase = str(reposition.phase)
                if internal_phase == "PRE_ATTACH" and engage_start_box is None:
                    # The executor will count stable PRE_ATTACH samples; the
                    # engage origin is captured exactly when it enters ENGAGE.
                    pass
                if internal_phase == "ENGAGE" and engage_start_box is None:
                    engage_start_box = np.asarray(box_after["xy"], dtype=np.float64).copy()
                if phase_steps >= max_reposition_steps:
                    fail("REPOSITION", f"REPOSITION_TIMEOUT:{internal_phase}")
        phase_steps += 1

    if failure_phase is None and phase not in ("SAFE_STOP", "FAILED"):
        fail(phase, "FIG3_TOTAL_TIMEOUT")

    safe_stop: dict[str, Any]
    if phase == "SAFE_STOP" or safety_abort or failure_phase is not None:
        target, safe_stop = run_safe_stop_window(
            plant,
            falcon,
            target,
            c4=c4,
            recorder=recorder,
            overlay=f"S3 FIG3 tuple={tuple_index} SAFE STOP",
            record_stride=video_record_stride,
        )
    else:
        safe_stop = {"safe_stop_pass": False, "reason": "SAFE_STOP_NOT_ENTERED", "rows": []}
    if recorder is not None:
        recorder.close()

    edge_metrics: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        rows = edge_rows[index]
        edge_metric = path_metrics(
            face=str(spec["template"]),
            start_xy=np.asarray(spec["start_se2"][:2], dtype=np.float64),
            start_yaw=float(spec["start_se2"][2]),
            rows=rows,
            target_length=float(spec["length_m"]),
            startup_geometry_valid=bool(startup["startup_geometry_valid"]),
            propulsion_initialization_valid=bool(startup["propulsion_initialization_valid"]),
            initial_allowed_box_body_force_N=(
                float(startup["initial_allowed_box_body_force_N"]) if index == 0 else 0.0
            ),
        )
        edge_metric.update({"edge_index": index, "edge_id": spec["edge_id"], "template": spec["template"], "rows": len(rows)})
        edge_metrics.append(edge_metric)
    final_box = plant.box_state()
    final_health = plant.health()
    task_success = bool(len(edge_metrics) == len(specs) and all(item["task_success"] for item in edge_metrics) and edge_index >= len(specs) - 1 and phase in ("SAFE_STOP", "FAILED"))
    path_success = bool(len(edge_metrics) == len(specs) and all(item["path_success"] for item in edge_metrics))
    q1 = reposition_results.get("Q1_REAR_TO_RIGHT", {})
    q2 = reposition_results.get("Q2_RIGHT_TO_REAR", {})
    q1_pass = bool(q1.get("dynamic_pass", False))
    q2_pass = bool(q2.get("dynamic_pass", False))
    q1_reacquire = bool(q1.get("reacquire", False))
    q2_reacquire = bool(q2.get("reacquire", False))
    forbidden = bool(any(float(row["forbidden_body_force_N"]) > CONTACT_THRESHOLD_N for row in trace))
    obstacle_collision = bool(any(bool(row["robot_obstacle_contact"] or row["box_obstacle_contact"]) for row in trace))
    fall = bool(any(bool(row["fall"]) for row in trace))
    separation = bool(any(bool(row.get("separation", False)) for row in trace))
    actual_propulsion_evidence = bool(edge_metrics and all(bool(item.get("actual_propulsion_evidence", False)) for item in edge_metrics))
    task_safety_success = bool(task_success and path_success and actual_propulsion_evidence and q1_pass and q2_pass and q1_reacquire and q2_reacquire and not forbidden and not obstacle_collision and not fall and not separation and bool(safe_stop.get("safe_stop_pass", False)))
    last_edge_metric = next((item for item in reversed(edge_metrics) if int(item.get("rows", 0)) > 0), None)
    result = {
        "schema": "MUJOCO_FIG3_CONTINUOUS_RESULT.v1",
        "stage": "S3",
        "tuple": tuple_meta,
        "scene": scene_meta,
        "initialization": state,
        "startup_geometry_audit": startup,
        "c4_snapshot_state_restore": c4_snapshot_restore,
        "planner_preflight": route_preflight,
        "physical_templates_source": "FIG3_P1_PLAN.physical_template with rear/right measured deployment templates",
        "reference_adapter": mc.SOURCE_REFERENCE_ADAPTER,
        "phase_edge_gate_profile": FIG3_EDGE_GATE_PROFILE,
        "phase_edge_gate_contract": (
            "ISAAC: abs(along_error)<=0.18m, abs(cross_error)<=0.15m, abs(yaw_error)<=15deg"
            if FIG3_EDGE_GATE_PROFILE == "ISAAC"
            else "CANONICAL: along_overrun<=0.05m, abs(cross_error)<=0.08m, abs(yaw_error)<=8deg"
        ),
        "reference_metadata_initial": mc.jsonable(c4.source_reference),
        "push_segments": [{key: mc.jsonable(value) for key, value in spec.items()} for spec in specs],
        "edge_metrics": edge_metrics,
        "q1_reposition": q1_pass,
        "q2_reposition": q2_pass,
        "q1_reacquire": q1_reacquire,
        "q2_reacquire": q2_reacquire,
        "reposition_results": reposition_results,
        "reacquire_results": reacquire_results,
        "task_success": task_success,
        "path_success": path_success,
        "actual_propulsion_evidence": actual_propulsion_evidence,
        "propulsion_initialization_valid": bool(startup["propulsion_initialization_valid"]),
        "box_progress_m": float(last_edge_metric["progress_m"] if last_edge_metric is not None else 0.0),
        "box_cross_track_m": float(last_edge_metric["final_cross_track_m"] if last_edge_metric is not None else float("inf")),
        "box_yaw_error_deg": float(last_edge_metric["final_yaw_error_deg"] if last_edge_metric is not None else float("inf")),
        "fall": fall,
        "separation": separation,
        "forbidden_body_contact": forbidden,
        "robot_obstacle_collision": bool(any(bool(row["robot_obstacle_contact"]) for row in trace)),
        "box_obstacle_collision": bool(any(bool(row["box_obstacle_contact"]) for row in trace)),
        "obstacle_collision": obstacle_collision,
        "task_safety_joint_success": task_safety_success,
        "safe_stop": safe_stop,
        "safe_stop_pass": bool(safe_stop.get("safe_stop_pass", False)),
        "failure_phase": failure_phase,
        "failure_reason": failure_reason,
        "terminal_phase": phase,
        "final_box": None if final_box is None else {key: mc.jsonable(value) for key, value in final_box.items()},
        "final_health": {key: mc.jsonable(value) for key, value in final_health.items()},
        "transitions": transitions,
        "rolling_boundaries": rolling_boundaries,
        "trace": trace,
        "forbidden_contact_events": forbidden_contact_events,
        "video_paths": video_paths,
        "video_exists": [Path(path).is_file() for path in video_paths],
        "video_errors": {} if recorder is None else recorder.errors,
        "no_teleport_after_q0": bool(all(not row["teleport_after_q0"] for row in trace)),
        "no_snapshot_restore_after_q0": bool(all(not row["snapshot_restore_after_q0"] for row in trace)),
        "c4_history_reset_count": int(c4.history_reset_count),
        "falcon_history_reset_after_q0": False,
        "arc_gate_m_inv": 0.0,
        "external_pd_only": True,
        "hardware_disarmed": True,
        "real_g1_commands_sent": "NO",
    }
    dump_json(RESULTS / f"FIG3_MUJOCO_{tuple_index}.json", result)
    dump_json(RESULTS / f"FIG3_FORBIDDEN_CONTACTS_200HZ_{tuple_index}.json", {
        "schema": "FIG3_FORBIDDEN_BOX_CONTACTS_200HZ.v1",
        "sample_dt_s": float(mc.PHYSICS_DT),
        "samples": forbidden_contact_events,
        "contact_sample_count": len(forbidden_contact_events),
        "real_g1_commands_sent": "NO",
    })
    return result


# ---------------------------------------------------------------------------
# S4: observation-error transfer without retraining
# ---------------------------------------------------------------------------


def obs_csv_fields() -> list[str]:
    return [
        "tuple_index", "face", "mode", "profile", "seed", "target_length_m",
        "task_success", "path_success", "development_success", "stale_stop",
        "stale_stop_status", "stale_stop_pass", "stop_reason", "progress_m",
        "progress_fraction", "final_cross_track_m", "max_cross_track_m",
        "final_yaw_error_deg", "max_yaw_error_deg", "fall", "separation",
        "forbidden_body_contact", "finite", "robot_obstacle_contact",
        "box_obstacle_contact", "actual_propulsion_evidence", "allowed_contact_seen", "startup_geometry_valid",
        "propulsion_initialization_valid", "max_allowed_box_body_force_N", "max_dq_radps", "video_path", "video_exists",
        "initialization_mode", "robot_variant",
        "baseline_physics_validated", "real_g1_commands_sent",
    ]


def run_s4(
    *,
    tuple_indices: Sequence[int] | None = None,
    target_length: float = TARGET_STRAIGHT_M,
    video: bool = False,
) -> dict[str, Any]:
    bank = load_tuple_bank()
    selected_indices = list(tuple_indices if tuple_indices is not None else (1150,))
    selected: list[tuple[Mapping[str, Any] | None, str]] = [(None, face) for face in mc.FACE_NAMES]
    for index in selected_indices:
        selected.extend((mc.tuple_entry(bank, int(index)), face) for face in ("rear", "right"))
    obs_config = load_json(OBS_CONFIG_PATH)
    cases: list[dict[str, Any]] = []
    # The oracle run is intentionally separate from the synthetic clean run.
    profiles: list[tuple[str, str, ObservationSimulator | None, int]] = [("ORACLE_STATE_SIM2SIM", "oracle", None, 400000)]
    for profile_index, profile in enumerate(("clean", "bias", "temporal", "combined"), start=1):
        profiles.append(("SYNTHETIC_OBS_SIM2SIM", profile, None, 400000 + profile_index * 10000))
    for tuple_payload, face in selected:
        tuple_index = str(tuple_metadata(tuple_payload)["tuple_index"])
        for mode, profile, _, seed_base in profiles:
            observation = None if mode == "ORACLE_STATE_SIM2SIM" else ObservationSimulator(profile, seed_base + int(tuple_metadata(tuple_payload)["tuple_index"] if isinstance(tuple_metadata(tuple_payload)["tuple_index"], int) else 0) + mc.FACE_NAMES.index(face), obs_config)
            try:
                result = straight_episode(
                    tuple_payload,
                    face,
                    target_length=float(target_length),
                    timeout_s=12.0,
                    video=bool(video and profile in ("temporal", "combined") and face == "right"),
                    video_name=f"S4_{tuple_index}_{face}_{mode}_{profile}.mp4",
                    observation=observation,
                )
                if result.get("stale_stop"):
                    stale_status = "PASS" if result.get("stale_stop_pass") else "FAIL"
                else:
                    stale_status = "NOT_TRIGGERED"
                row = {
                    "tuple_index": tuple_index,
                    "face": face,
                    "mode": mode,
                    "profile": profile,
                    "seed": seed_base,
                    "target_length_m": result.get("target_length_m"),
                    "task_success": result.get("task_success"),
                    "path_success": result.get("path_success"),
                    "development_success": result.get("development_success"),
                    "stale_stop": result.get("stale_stop"),
                    "stale_stop_status": stale_status,
                    "stale_stop_pass": result.get("stale_stop_pass"),
                    "stop_reason": result.get("stop_reason"),
                    "progress_m": result.get("progress_m"),
                    "progress_fraction": result.get("progress_fraction"),
                    "final_cross_track_m": result.get("final_cross_track_m"),
                    "max_cross_track_m": result.get("max_cross_track_m"),
                    "final_yaw_error_deg": result.get("final_yaw_error_deg"),
                    "max_yaw_error_deg": result.get("max_yaw_error_deg"),
                    "fall": result.get("fall"),
                    "separation": result.get("separation"),
                    "forbidden_body_contact": result.get("forbidden_body_contact"),
                    "finite": result.get("finite"),
                    "robot_obstacle_contact": result.get("robot_obstacle_contact"),
                    "box_obstacle_contact": result.get("box_obstacle_contact"),
                    "actual_propulsion_evidence": result.get("actual_propulsion_evidence"),
                    "allowed_contact_seen": result.get("allowed_contact_seen"),
                    "startup_geometry_valid": result.get("startup_geometry_valid"),
                    "propulsion_initialization_valid": result.get("propulsion_initialization_valid"),
                    "max_allowed_box_body_force_N": result.get("max_allowed_box_body_force_N"),
                    "max_dq_radps": max((float(item.get("dq_max_radps", 0.0)) for item in result.get("rows", [])), default=0.0),
                    "video_path": result.get("video_path"),
                    "video_exists": result.get("video_exists"),
                    "initialization_mode": result.get("initialization", {}).get("initialization_mode", "UNKNOWN"),
                    "robot_variant": result.get("startup_geometry_audit", {}).get("robot_variant", ROBOT_VARIANT),
                    "baseline_physics_validated": bool(result.get("startup_geometry_valid", False) and result.get("finite", False)),
                    "real_g1_commands_sent": "NO",
                }
                cases.append(row)
                dump_json(RESULTS / f"S4_{tuple_index}_{face}_{mode}_{profile}.json", result)
            except Exception as exc:
                row = {
                    "tuple_index": tuple_index,
                    "face": face,
                    "mode": mode,
                    "profile": profile,
                    "seed": seed_base,
                    "stop_reason": f"ERROR:{type(exc).__name__}:{exc}",
                    "baseline_physics_validated": False,
                    "real_g1_commands_sent": "NO",
                }
                cases.append(row)
                dump_json(RESULTS / f"S4_ERROR_{tuple_index}_{face}_{mode}_{profile}.json", row)
    output = RESULTS / "OBS_NOISE_SIM2SIM_RESULTS.csv"
    write_csv_rows(output, obs_csv_fields(), cases, append=False)
    summary = {
        "schema": "OBS_NOISE_SIM2SIM_REPORT.v1",
        "stage": "S4",
        "case_count": len(cases),
        "oracle_case_count": int(sum(row.get("mode") == "ORACLE_STATE_SIM2SIM" for row in cases)),
        "synthetic_case_count": int(sum(row.get("mode") == "SYNTHETIC_OBS_SIM2SIM" for row in cases)),
        "task_success_count": int(sum(bool(row.get("task_success", False)) for row in cases)),
        "path_success_count": int(sum(bool(row.get("path_success", False)) for row in cases)),
        "actual_propulsion_evidence_count": int(sum(bool(row.get("actual_propulsion_evidence", False)) for row in cases)),
        "startup_geometry_valid_count": int(sum(bool(row.get("startup_geometry_valid", False)) for row in cases)),
        "stale_stop_triggered_count": int(sum(bool(row.get("stale_stop", False)) for row in cases)),
        "stale_stop_pass_count": int(sum(row.get("stale_stop_status") == "PASS" for row in cases)),
        "stale_stop_fail_count": int(sum(row.get("stale_stop_status") == "FAIL" for row in cases)),
        "profiles": ["clean", "bias", "temporal", "combined"],
        "no_retraining": True,
        "full_d1_unchanged": True,
        "oracle_is_not_real_sensor_deployment": True,
        "synthetic_is_not_real_uwb_or_camera_deployment": True,
        "csv_path": str(output),
        "real_g1_commands_sent": "NO",
    }
    dump_json(RESULTS / "S4_OBS_NOISE_SUMMARY.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Reports and decision record
# ---------------------------------------------------------------------------


def read_json_if_exists(path: Path, default: Any = None) -> Any:
    return load_json(path) if path.is_file() else default


def read_csv_if_exists(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def bool_text(value: Any) -> str:
    return "YES" if bool(value) else "NO"


def video_probe(path: Path) -> dict[str, Any]:
    import subprocess
    if not path.is_file():
        return {"path": str(path), "exists": False}
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate:format=duration",
        "-of", "json", str(path),
    ]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        payload = json.loads(completed.stdout) if completed.returncode == 0 and completed.stdout else {}
        stream = (payload.get("streams") or [{}])[0]
        return {
            "path": str(path),
            "exists": True,
            "bytes": path.stat().st_size,
            "codec": stream.get("codec_name"),
            "width": stream.get("width"),
            "height": stream.get("height"),
            "frame_rate": stream.get("r_frame_rate"),
            "duration_s": (payload.get("format") or {}).get("duration"),
            "probe_error": None if completed.returncode == 0 else completed.stderr[-500:],
        }
    except Exception as exc:
        return {"path": str(path), "exists": True, "bytes": path.stat().st_size, "probe_error": f"{type(exc).__name__}: {exc}"}


def finalize_reports() -> dict[str, Any]:
    s0 = read_json_if_exists(RESULTS / "MUJOCO_INTERFACE_PARITY.json", {})
    s1 = read_json_if_exists(RESULTS / "S1_DEPLOYMENT_SAFETY.json", {})
    s2_rows = read_csv_if_exists(RESULTS / "MUJOCO_FOUR_FACE_FULL_D1_RESULTS.csv")
    s2_summary_paths = sorted(RESULTS.glob("S2_SUMMARY_*.json"))
    s2_summary = read_json_if_exists(s2_summary_paths[-1], {}) if s2_summary_paths else {}
    s2_csv_source = RESULTS / "MUJOCO_FOUR_FACE_FULL_D1_RESULTS.csv"
    if s2_csv_source.is_file():
        shutil.copyfile(s2_csv_source, ROOT / "MUJOCO_FOUR_FACE_FULL_D1_RESULTS.csv")
    fig3_paths = sorted(RESULTS.glob("FIG3_MUJOCO_*.json"))
    fig3_results = [read_json_if_exists(path, {}) for path in fig3_paths]
    s4 = read_json_if_exists(RESULTS / "S4_OBS_NOISE_SUMMARY.json", {})
    s4_rows = read_csv_if_exists(RESULTS / "OBS_NOISE_SIM2SIM_RESULTS.csv")

    isaac_path = Path("/home/ivy/robotics/runs/C4_OBS_DR_RECOVERY_500_20261103T082402+0800/results/stage2_clean_four_face_straight/GENERAL_PHYSICAL_FACE_REGRESSION.json")
    isaac = read_json_if_exists(isaac_path, {})
    isaac_rows = list(isaac.get("rows", [])) if isinstance(isaac, Mapping) else []
    face_for_family = {"rear_straight": "rear", "front_straight": "front", "right_straight": "right", "left_straight": "left"}
    comparison_rows: list[dict[str, Any]] = []
    for row in isaac_rows:
        family = str(row.get("family", ""))
        comparison_rows.append({
            "engine": "Isaac",
            "tuple_index": "historical_nominal",
            "face": face_for_family.get(family, family),
            "initialization_mode": "ISAAC_HISTORICAL_MATCHED_SOURCE",
            "initial_condition_role": "ISAAC_SOURCE_ROW",
            "robot_variant": "ISAAC_SOURCE",
            "contact_solver_note": "Isaac source regression record; solver details not serialized in this artifact",
            "source": str(isaac_path),
            "task_success": bool(row.get("pass", False)),
            "path_success": bool(row.get("pass", False)),
            "actual_propulsion_evidence": "NOT_RECORDED",
            "startup_geometry_valid": "NOT_RECORDED",
            "progress_m": row.get("progress_m"),
            "fall": row.get("fall"),
            "separation": row.get("separation"),
            "finite": row.get("finite"),
            "obstacle_collision": "NA",
        })
    by_face: dict[str, list[dict[str, str]]] = {}
    for row in s2_rows:
        by_face.setdefault(str(row.get("face")), []).append(row)
    for face, rows in sorted(by_face.items()):
        def fraction(key: str) -> float:
            values = [str(item.get(key, "")).lower() == "true" for item in rows]
            return float(sum(values) / len(values)) if values else 0.0
        progresses = [float(item["progress_m"]) for item in rows if item.get("progress_m") not in (None, "")]
        comparison_rows.append({
            "engine": "MuJoCo",
            "tuple_index": "FULL_D1_AGGREGATE",
            "face": face,
            "initialization_mode": "STATIC_HISTORICAL_PUSH_ROOT_BOX_START",
            "initial_condition_role": "FORMAL_STATIC_PROPULSION_EVALUATION",
            "robot_variant": ROBOT_VARIANT,
            "contact_solver_note": "MuJoCo 3.3.6 native contact solver; static historical reset",
            "source": str(RESULTS / "MUJOCO_FOUR_FACE_FULL_D1_RESULTS.csv"),
            "task_success": fraction("task_success"),
            "path_success": fraction("path_success"),
            "actual_propulsion_evidence": fraction("actual_propulsion_evidence"),
            "startup_geometry_valid": fraction("startup_geometry_valid"),
            "progress_m": float(np.mean(progresses)) if progresses else None,
            "fall": fraction("fall"),
            "separation": fraction("separation"),
            "finite": fraction("finite"),
            "obstacle_collision": max(
                [str(item.get("robot_obstacle_contact", "")).lower() == "true" or str(item.get("box_obstacle_contact", "")).lower() == "true" for item in rows],
                default=False,
            ),
        })
    for face in mc.FACE_NAMES:
        moving = read_json_if_exists(RESULTS / f"MOVING_SNAPSHOT_DIAGNOSTIC_{face}.json", {})
        if not moving:
            continue
        comparison_rows.append({
            "engine": "MuJoCo",
            "tuple_index": "nominal_moving_snapshot",
            "face": face,
            "initialization_mode": "MOVING_SNAPSHOT_CANONICAL_FACE",
            "initial_condition_role": "MOVING_SNAPSHOT_MATCHED_DIAGNOSTIC_ONLY",
            "robot_variant": ROBOT_VARIANT,
            "contact_solver_note": "MuJoCo 3.3.6 native contact solver; startup gate rejected frozen Palm penetration",
            "source": str(RESULTS / f"MOVING_SNAPSHOT_DIAGNOSTIC_{face}.json"),
            "task_success": moving.get("task_success"),
            "path_success": moving.get("path_success"),
            "actual_propulsion_evidence": moving.get("actual_propulsion_evidence"),
            "startup_geometry_valid": moving.get("startup_geometry_valid"),
            "progress_m": moving.get("progress_m"),
            "fall": moving.get("fall"),
            "separation": moving.get("separation"),
            "finite": moving.get("finite"),
            "obstacle_collision": "NOT_RUN_STARTUP_GATE",
        })
    comparison_path = RESULTS / "ISAAC_MUJOCO_MATCHED_COMPARISON.csv"
    write_csv_rows(
        comparison_path,
        ["engine", "tuple_index", "face", "initialization_mode", "initial_condition_role", "robot_variant", "contact_solver_note", "source", "task_success", "path_success", "actual_propulsion_evidence", "startup_geometry_valid", "progress_m", "fall", "separation", "finite", "obstacle_collision"],
        comparison_rows,
        append=False,
    )
    shutil.copyfile(comparison_path, ROOT / "ISAAC_MUJOCO_MATCHED_COMPARISON.csv")

    fig3_csv_rows: list[dict[str, Any]] = []
    for item in fig3_results:
        if not item:
            continue
        tuple_meta = item.get("tuple", {})
        fig3_csv_rows.append({
            "tuple_index": tuple_meta.get("tuple_index"),
            "task_success": item.get("task_success"),
            "path_success": item.get("path_success"),
            "q1_reposition": item.get("q1_reposition"),
            "q2_reposition": item.get("q2_reposition"),
            "q1_reacquire": item.get("q1_reacquire"),
            "q2_reacquire": item.get("q2_reacquire"),
            "reference_adapter": item.get("reference_adapter", mc.SOURCE_REFERENCE_ADAPTER),
            "actual_propulsion_evidence": item.get("actual_propulsion_evidence"),
            "propulsion_initialization_valid": item.get("propulsion_initialization_valid"),
            "initialization_mode": item.get("initialization", {}).get("initialization_mode", "UNKNOWN"),
            "robot_variant": item.get("startup_geometry_audit", {}).get("robot_variant", ROBOT_VARIANT),
            "box_progress_m": item.get("box_progress_m"),
            "box_cross_track_m": item.get("box_cross_track_m"),
            "box_yaw_error_deg": item.get("box_yaw_error_deg"),
            "fall": item.get("fall"),
            "separation": item.get("separation"),
            "forbidden_body_contact": item.get("forbidden_body_contact"),
            "robot_obstacle_collision": item.get("robot_obstacle_collision"),
            "box_obstacle_collision": item.get("box_obstacle_collision"),
            "task_safety_joint_success": item.get("task_safety_joint_success"),
            "safe_stop_pass": item.get("safe_stop_pass"),
            "failure_phase": item.get("failure_phase"),
            "failure_reason": item.get("failure_reason"),
            "video_paths": json.dumps(item.get("video_paths", []), separators=(",", ":")),
            "real_g1_commands_sent": "NO",
        })
    write_csv_rows(
        ROOT / "MUJOCO_FIG3_RESULTS.csv",
        [
            "tuple_index", "task_success", "path_success", "q1_reposition", "q2_reposition", "q1_reacquire", "q2_reacquire", "reference_adapter",
            "actual_propulsion_evidence", "propulsion_initialization_valid", "initialization_mode", "robot_variant",
            "box_progress_m", "box_cross_track_m", "box_yaw_error_deg", "fall", "separation", "forbidden_body_contact",
            "robot_obstacle_collision", "box_obstacle_collision", "task_safety_joint_success", "safe_stop_pass", "failure_phase",
            "failure_reason", "video_paths", "real_g1_commands_sent",
        ],
        fig3_csv_rows,
        append=False,
    )

    interface_text = f"""# MuJoCo Interface Parity

Campaign root: `{ROOT}`

- C4 checkpoint SHA-256: `{s0.get('hashes', {}).get('C4_checkpoint_sha256', 'MISSING')}`
- FALCON ONNX SHA-256: `{s0.get('hashes', {}).get('FALCON_onnx_sha256', 'MISSING')}`
- C4 parity: `{bool_text(s0.get('c4_parity', {}).get('pass', s0.get('INTERFACE_PARITY', False)))}`
- FALCON parity: `{bool_text(s0.get('falcon_parity', {}).get('pass', s0.get('INTERFACE_PARITY', False)))}`
- MuJoCo model contract: `nq={s0.get('model_contract', {}).get('nq', 'MISSING')}, nv={s0.get('model_contract', {}).get('nv', 'MISSING')}, nu={s0.get('model_contract', {}).get('nu', 'MISSING')}, nbody={s0.get('model_contract', {}).get('nbody', 'MISSING')}, njnt={s0.get('model_contract', {}).get('njnt', 'MISSING')}, ngeom={s0.get('model_contract', {}).get('ngeom', 'MISSING')}`; joint order `{bool_text(s0.get('model_contract', {}).get('joint_order_pass', False))}`, unit axes `{bool_text(s0.get('model_contract', {}).get('axis_unit_pass', False))}`, limits `{bool_text(s0.get('model_contract', {}).get('limits_present_pass', False))}`, actuator mapping `{bool_text(s0.get('model_contract', {}).get('actuator_mapping_pass', False))}`.
- C4 input: 320D, 10 frames, oldest-to-newest, D-zero contact/force before normalizer.
- Source reference adapter: `{mc.SOURCE_REFERENCE_ADAPTER}`; rear/front/right/left use the source tangent table `(1,0)`, `(-1,0)`, `(0,1)`, `(0,-1)` while preserving start-box yaw and the source robot-box frame.
- FALCON input: 575D, 5 x 115 frames, oldest-to-newest; q_upper remains frozen.
- Straight arc gate: exactly `0.0`.
- Rates: physics `{s0.get('control_contract', {}).get('physics_hz', 200.0)} Hz`, FALCON `{s0.get('control_contract', {}).get('falcon_hz', 50.0)} Hz`, C4 `{s0.get('control_contract', {}).get('c4_hz', 10.0)} Hz`.
- PD: external project PD only; no MuJoCo default position/velocity PD was added.
- Formal physical reset: historical static `PUSH_ROOT/BOX_START`, zero root/box velocity, historical q seed, zero FALCON/C4 runtime history. The moving snapshot bank is retained only for explicitly requested matched-state diagnostics.
- Startup gate: Palm V2 signed distance >= -1 mm, no forbidden initial body force, and zero static-start box/root speed before a formal push is counted.
- Formal propulsion gate: at least one measured >1 N wrist/hand/palm contact followed by positive box progress; displacement alone is not success.
- Hardware: disarmed; no LowCmd or motion-service path is imported.
"""
    (ROOT / "MUJOCO_INTERFACE_PARITY.md").write_text(interface_text, encoding="utf-8")

    safety_text = f"""# MuJoCo Deployment Safety Report

The verified lifecycle was:

`SUSPENDED -> CONTROLLED LOWERING -> GROUNDED VERIFICATION -> FALCON ENABLE -> SUPPORTED STAND -> PRE-WALK ZERO FREE -> WALK -> SAFE STOP`

- Suspended startup safe: `{bool_text(s1.get('gates', {}).get('SUSPENDED_STARTUP_SAFE', False))}`
- Grounded verification: `{bool_text(s1.get('gates', {}).get('grounded_verification_pass', False))}`
- Safe stop pass: `{bool_text(s1.get('gates', {}).get('SAFE_STOP_PASS', False))}`
- Stop metric: 5-second mean pelvis planar speed <= 0.08 m/s, root height >= 0.50 m, zero external force, finite/no-fall.
- S1 failure: `{s1.get('failure')}`
- Push contact policy: wrist/hand contacts are retained as diagnostics and are allowed during PUSH; meaningful non-allowed body force > 1 N is forbidden. Palm contact is not required.
- Reposition contact policy: any measured robot-to-box force > 1 N is a phase failure.
- Obstacle collisions are measured from actual MuJoCo contact forces; no hidden force or direct box velocity modification is used.
- Historical moving snapshots are not formal propulsion starts because they contain nonzero velocity and, for the frozen Palm XML, initial palm penetration.
- Real G1 commands sent: `NO`.
"""
    (ROOT / "MUJOCO_DEPLOYMENT_SAFETY_REPORT.md").write_text(safety_text, encoding="utf-8")

    obs_text = f"""# Observation Noise Sim-to-Sim Report

Modes are separated explicitly:

- `ORACLE_STATE_SIM2SIM`: direct MuJoCo state supplied to the original 32-D builder. This is not a real UWB or camera deployment.
- `SYNTHETIC_OBS_SIM2SIM`: configured state-level bias/noise/latency/dropout adapter before the unchanged C4 builder and normalizer. This is also not real sensor deployment.

Cases: `{s4.get('case_count', len(s4_rows))}`  
Task successes: `{s4.get('task_success_count', 0)}`  
Path successes: `{s4.get('path_success_count', 0)}`  
Actual propulsion evidence: `{s4.get('actual_propulsion_evidence_count', 0)}`  
Valid startup geometry: `{s4.get('startup_geometry_valid_count', 0)}`  
`STALE_STOP` triggered: `{s4.get('stale_stop_triggered_count', 0)}`  
Correct stale stops: `{s4.get('stale_stop_pass_count', 0)}`  
Stale-stop failures: `{s4.get('stale_stop_fail_count', 0)}`

For temporal/combined profiles, task failure and `STALE_STOP` are reported independently. No retraining was performed and Full-D1 physics distribution was not modified.
"""
    (ROOT / "OBS_NOISE_SIM2SIM_REPORT.md").write_text(obs_text, encoding="utf-8")

    video_entries = [video_probe(path) for path in sorted(VIDEO_DIR.glob("*.mp4"))]
    video_lines = [
        "# Sim-to-Sim Video Index", "", "All entries below are files generated by the MuJoCo renderer in this campaign.", "",
        "| File | Bytes | Codec | Size | FPS | Duration (s) |", "|---|---:|---|---|---|---:|",
    ]
    for item in video_entries:
        name = Path(str(item["path"])).name
        size = f"{item.get('width', '?')}x{item.get('height', '?')}"
        video_lines.append(f"| `{name}` | {item.get('bytes', 0)} | {item.get('codec', '?')} | {size} | {item.get('frame_rate', '?')} | {item.get('duration_s', '?')} |")
    if not video_entries:
        video_lines.append("| _none_ | 0 | - | - | - | - |")
    (ROOT / "SIM2SIM_VIDEO_INDEX.md").write_text("\n".join(video_lines) + "\n", encoding="utf-8")

    formal_mode = "STATIC_HISTORICAL_PUSH_ROOT_BOX_START"
    formal_rows = [
        row for row in s2_rows
        if row.get("initialization_mode") == formal_mode
        and row.get("robot_variant", ROBOT_VARIANT) == ROBOT_VARIANT
    ]
    formal_episode_count = len(formal_rows)
    expected_episode_count = 4096 * 4
    formal_keys = {(str(row.get("tuple_index")), str(row.get("face"))) for row in formal_rows}
    formal_complete = formal_episode_count == expected_episode_count and len(formal_keys) == expected_episode_count
    formal_startup_safe = bool(formal_complete and all(
        str(row.get("startup_geometry_valid", "")).lower() == "true"
        and str(row.get("finite", "")).lower() == "true"
        for row in formal_rows
    ))
    all_formal_path = bool(formal_startup_safe and all(str(row.get("path_success", "")).lower() == "true" for row in formal_rows))
    all_formal_propulsion = bool(formal_startup_safe and all(str(row.get("actual_propulsion_evidence", "")).lower() == "true" for row in formal_rows))
    if formal_complete:
        four_face_status = "PASS" if all_formal_path and all_formal_propulsion else "FAIL"
        full_d1_status = "PASS" if all_formal_path and all_formal_propulsion else "FAIL"
    elif formal_episode_count:
        four_face_status = "PARTIAL"
        full_d1_status = "IN_PROGRESS"
    else:
        four_face_status = "NOT_RUN"
        full_d1_status = "NOT_RUN"
    formal_fig3_results = [
        item for item in fig3_results
        if item
        and item.get("initialization", {}).get("initialization_mode") == formal_mode
        and item.get("startup_geometry_audit", {}).get("robot_variant", ROBOT_VARIANT) == ROBOT_VARIANT
    ]
    fig3_success = [bool(item.get("task_safety_joint_success", False)) for item in formal_fig3_results]
    fig3_status = "PASS" if fig3_success and all(fig3_success) else ("FAIL" if formal_fig3_results else "NOT_RUN")
    obs_status = "PASS" if s4_rows and s4.get("stale_stop_fail_count", 0) == 0 and s4.get("startup_geometry_valid_count", 0) == len(s4_rows) and s4.get("path_success_count", 0) > 0 else ("PARTIAL" if s4_rows else "NOT_RUN")
    decision_lines = [
        "# MuJoCo Sim-to-Sim Final Decision",
        "",
        f"C4_SHA_VERIFIED={bool_text(s0.get('C4_SHA_VERIFIED', False))}",
        f"FALCON_SHA_VERIFIED={bool_text(s0.get('FALCON_SHA_VERIFIED', False))}",
        f"INTERFACE_PARITY={bool_text(s0.get('INTERFACE_PARITY', False))}",
        f"SUSPENDED_STARTUP_SAFE={bool_text(s1.get('gates', {}).get('SUSPENDED_STARTUP_SAFE', False))}",
        f"SAFE_STOP_PASS={bool_text(s1.get('gates', {}).get('SAFE_STOP_PASS', False))}",
        f"FOUR_FACE_STRAIGHT_RESULT={four_face_status}",
        f"FULL_D1_TRANSFER_RESULT={full_d1_status}",
        f"FIG3_CONTINUOUS_RESULT={fig3_status}",
        f"OBS_NOISE_TRANSFER_RESULT={obs_status}",
        f"NEW_MUJOCO_VIDEOS={len(video_entries)}",
        "REAL_G1_COMMANDS_SENT=NO",
        "",
        f"S2 CSV episodes recorded: {formal_episode_count}/{expected_episode_count}; unique keys: {len(formal_keys)}.",
        f"S2 formal startup gate: {'PASS' if formal_startup_safe else 'FAIL/INCOMPLETE'}; actual propulsion evidence rows: {sum(str(row.get('actual_propulsion_evidence', '')).lower() == 'true' for row in formal_rows)}.",
        "The C4-3100 and Frozen FALCON assets were retained; no PPO retraining or U400 substitution occurred.",
        "Isaac comparison scope: historical nominal source regression rows are compared with MuJoCo Full-D1 face aggregates; a serialized Isaac per-tuple Full-D1 table was not available, so this is not a 4096-tuple one-to-one comparison.",
        "Any PARTIAL/IN_PROGRESS status above is intentionally not promoted to a cross-engine success claim.",
    ]
    (ROOT / "SIM2SIM_FINAL_DECISION.md").write_text("\n".join(decision_lines) + "\n", encoding="utf-8")
    summary = {
        "schema": "MUJOCO_SIM2SIM_FINAL_DECISION.v1",
        "C4_SHA_VERIFIED": bool(s0.get("C4_SHA_VERIFIED", False)),
        "FALCON_SHA_VERIFIED": bool(s0.get("FALCON_SHA_VERIFIED", False)),
        "INTERFACE_PARITY": bool(s0.get("INTERFACE_PARITY", False)),
        "SUSPENDED_STARTUP_SAFE": bool(s1.get("gates", {}).get("SUSPENDED_STARTUP_SAFE", False)),
        "SAFE_STOP_PASS": bool(s1.get("gates", {}).get("SAFE_STOP_PASS", False)),
        "FOUR_FACE_STRAIGHT_RESULT": four_face_status,
        "FULL_D1_TRANSFER_RESULT": full_d1_status,
        "FIG3_CONTINUOUS_RESULT": fig3_status,
        "OBS_NOISE_TRANSFER_RESULT": obs_status,
        "NEW_MUJOCO_VIDEOS": len(video_entries),
        "REAL_G1_COMMANDS_SENT": "NO",
        "formal_s2_episode_count": formal_episode_count,
        "formal_s2_unique_key_count": len(formal_keys),
        "formal_s2_startup_safe": formal_startup_safe,
        "formal_s2_all_propulsion_evidence": all_formal_propulsion,
        "fig3_result_files": [str(path) for path in fig3_paths],
    }
    dump_json(RESULTS / "SIM2SIM_FINAL_DECISION.json", summary)
    return summary


def parse_index_list(value: str | None) -> list[int]:
    if not value:
        return []
    result: list[int] = []
    for token in str(value).split(","):
        token = token.strip()
        if token and token.lower() != "nominal":
            result.append(int(token))
    return result


def stages_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("s2-smoke", "s2", "s3", "s4", "finalize"), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--tuple-indices", default=None, help="comma-separated Full-D1 indices; nominal is implicit for S3/S4")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--target-length", type=float, default=TARGET_STRAIGHT_M)
    args = parser.parse_args()

    if args.stage == "s2-smoke":
        result = run_s2(smoke=True)
    elif args.stage == "s2":
        result = run_s2(start=args.start, count=args.count, target_length=args.target_length)
    elif args.stage == "s3":
        bank = load_tuple_bank()
        indices = parse_index_list(args.tuple_indices)
        payloads: list[tuple[str, Mapping[str, Any] | None]] = [("nominal", None)]
        payloads.extend((str(index), mc.tuple_entry(bank, index)) for index in indices)
        results = []
        for label, payload in payloads:
            try:
                results.append(run_fig3(payload, video=not args.no_video, tag=label))
            except Exception as exc:
                failure = {
                    "schema": "MUJOCO_FIG3_CONTINUOUS_RESULT.v1",
                    "stage": "S3",
                    "tuple": tuple_metadata(payload),
                    "initialization": {"initialization_mode": "STATIC_HISTORICAL_PUSH_ROOT_BOX_START" if configured_init_mode() == "STATIC_HISTORICAL" else "MOVING_SNAPSHOT_CANONICAL_FACE"},
                    "startup_geometry_audit": {"robot_variant": ROBOT_VARIANT},
                    "task_success": False,
                    "path_success": False,
                    "task_safety_joint_success": False,
                    "failure_phase": "EXECUTOR_EXCEPTION",
                    "failure_reason": f"{type(exc).__name__}:{exc}",
                    "real_g1_commands_sent": "NO",
                }
                dump_json(RESULTS / f"FIG3_MUJOCO_{label}_ERROR.json", failure)
                results.append(failure)
        result = {"stage": "S3", "results": results, "real_g1_commands_sent": "NO"}
    elif args.stage == "s4":
        result = run_s4(tuple_indices=parse_index_list(args.tuple_indices), target_length=args.target_length, video=not args.no_video)
    else:
        result = finalize_reports()
    print(json.dumps(mc.jsonable(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(stages_main())
