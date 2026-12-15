#!/usr/bin/env python3
"""Formal, hardware-disarmed MuJoCo sim-to-sim campaign runner.

The runner intentionally keeps the deployment contracts in their existing
modules and only supplies a MuJoCo adapter around them.  It is written as an
isolated campaign artifact so the frozen C4/FALCON assets and the historical
deployment tree are never modified in place.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

# Headless renderers must be selected before importing MuJoCo.
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import torch
import torch.nn as nn
import yaml


RUN_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = Path("/home/ivy/robotics/audit/deployment_original/g1_box_push_deploy_u300_three_package_wiring_v2")
FIXED_RUNTIME_ROOT = Path("/home/ivy/robotics/workspaces/palm_collision_to_full_object_push_sim2sim_v8_4_isolated/src/deployment_runtime_fixed")
ISAAC_RUNTIME_ADAPTER_XML = RUN_ROOT / "artifacts/generated_xml/palm_v2_robot_isaac_runtime_adapter.xml"
ISAAC_RUNTIME_ADAPTER_XML_SHA256 = "f3cb2fccfa029e37da1f6a94eba1f003e89b145534d946657b158479147d30f0"
if str(FIXED_RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(FIXED_RUNTIME_ROOT))
if str(DEPLOY_ROOT) not in sys.path:
    # The original deployment tree is authoritative for FALCON telemetry and
    # masking semantics; the fixed tree remains available for planner assets.
    sys.path.insert(0, str(DEPLOY_ROOT))

from runtime.falcon_runtime import FalconRuntime  # noqa: E402
from runtime.observation import (  # noqa: E402
    BoxPlanarState,
    GeneralObservationBuilder,
    PushReference,
    RobotPlanarState,
)
from planner.general_se2_contract import general_action_to_command  # noqa: E402
from runtime.ppo_actor import HighLevelCommandLimiter  # noqa: E402


PHYSICS_HZ = 200.0
FALCON_HZ = 50.0
C4_HZ = 10.0
PHYSICS_DT = 1.0 / PHYSICS_HZ
FALCON_DT = 1.0 / FALCON_HZ
C4_DT = 1.0 / C4_HZ

C4_SHA_EXPECTED = "1af2fec531d3d1898ff2594b972c57605a49d848126ab7694997b37c71122d71"
FALCON_SHA_EXPECTED = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
PALM_XML_SHA_EXPECTED = "6abdb2b389297005b7a68538eb8cfc9506420e18e0567a9882c9d30e9f5f8a85"
SCENE_XML_SHA_EXPECTED = "f458de8bf1e63cd5d127419f210de8c531860ae7f777a994b66fb4a8279407a0"

CANONICAL_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

FACE_NAMES = ("rear", "front", "right", "left")
# This is the source-training family table, not a yaw substitution.  The
# source General-SE(2) contract keeps the initial box yaw as the reference
# yaw while translating along a face-specific tangent expressed in the box
# frame.
SOURCE_REFERENCE_ADAPTER = "SOURCE_GENERAL_SE2_TANGENT_TABLE_V1"
SOURCE_FACE_TANGENTS = {
    "rear": np.asarray((1.0, 0.0), dtype=np.float64),
    "front": np.asarray((-1.0, 0.0), dtype=np.float64),
    "right": np.asarray((0.0, 1.0), dtype=np.float64),
    "left": np.asarray((0.0, -1.0), dtype=np.float64),
}
NOMINAL_DIMS = np.asarray((1.4, 0.7, 0.8), dtype=np.float64)
NOMINAL_BOX_CENTER = np.asarray((1.8, 0.0, 0.4), dtype=np.float64)
HISTORICAL_ROOT = np.asarray((0.740036129951477, -0.0004372163093648851, 0.7556158304214478), dtype=np.float64)
HISTORICAL_ROOT_QUAT = np.asarray((1.0, -3.755e-16, -5.3649e-12, 2.9498e-5), dtype=np.float64)
TEMPLATES = {
    "rear": {"xy": np.asarray((-0.9608421921730042, -0.026755942031741142)), "yaw": -0.029198371083235086},
    "front": {"xy": np.asarray((0.9608421032918844, 0.02675604444745863)), "yaw": 3.108993660658598},
    "right": {"xy": np.asarray((0.028139279065304074, -0.6102306267225821)), "yaw": 1.5361341573297977},
    "left": {"xy": np.asarray((-0.030535778895835655, 0.611183042217609)), "yaw": -1.5999254491180182},
}


def rot2(yaw: float) -> np.ndarray:
    """Return the planar world rotation used by the source contract."""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.asarray(((c, -s), (s, c)), dtype=np.float64)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_max_abs(value: Any) -> float:
    array = np.asarray(value)
    if array.size == 0:
        return 0.0
    if not np.isfinite(array).all():
        return float("inf")
    return float(np.max(np.abs(array)))


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def dump_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def scalar_address(value: Any) -> int:
    return int(np.asarray(value).reshape(-1)[0])


def wrap_angle(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


def quat_z(yaw: float) -> np.ndarray:
    return np.asarray((math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)), dtype=np.float64)


def yaw_from_quat_wxyz(quat: Iterable[float]) -> float:
    w, x, y, z = [float(v) for v in np.asarray(quat, dtype=np.float64).reshape(4)]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_q_upper(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = np.asarray(payload["angles_rad"], dtype=np.float32).reshape(14)
    if not np.isfinite(value).all():
        raise ValueError("q_upper is non-finite")
    return value


def load_tuple_bank(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("entry_count", -1)) != len(payload.get("entries", [])):
        raise ValueError("Full-D1 entry count mismatch")
    if int(payload.get("entry_count", 0)) != 4096:
        raise ValueError("Full-D1 formal bank must retain 4096 entries")
    return payload


def tuple_entry(bank: Mapping[str, Any], index: int) -> dict[str, Any]:
    entries = bank["entries"]
    if index < 0 or index >= len(entries):
        raise IndexError(index)
    entry = entries[index]
    physics = dict(entry["physics"])
    dims = np.asarray(physics["dimensions_m"], dtype=np.float64).reshape(3)
    inertia = np.asarray(physics["diagonal_inertia"], dtype=np.float64).reshape(9)
    if not np.isfinite(dims).all() or np.any(dims <= 0.0) or not np.isfinite(inertia).all():
        raise ValueError(f"invalid Full-D1 tuple {index}")
    if bool(physics.get("runtime_geometry_mutation", True)):
        raise ValueError(f"tuple {index} permits runtime geometry mutation")
    return {"tuple_index": int(entry["tuple_index"]), "physics": physics}


def face_root_pose(face: str, box_xy: np.ndarray, box_yaw: float, dims: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale only the face-normal component of the measured template."""
    if face not in TEMPLATES:
        raise ValueError(face)
    template = TEMPLATES[face]
    rel = np.asarray(template["xy"], dtype=np.float64).copy()
    if face == "rear":
        rel[0] += -(dims[0] / 2.0 - NOMINAL_DIMS[0] / 2.0)
    elif face == "front":
        rel[0] += dims[0] / 2.0 - NOMINAL_DIMS[0] / 2.0
    elif face == "right":
        rel[1] += -(dims[1] / 2.0 - NOMINAL_DIMS[1] / 2.0)
    elif face == "left":
        rel[1] += dims[1] / 2.0 - NOMINAL_DIMS[1] / 2.0
    c, s = math.cos(box_yaw), math.sin(box_yaw)
    world_rel = np.asarray((c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]))
    root_xy = np.asarray(box_xy, dtype=np.float64) + world_rel
    return root_xy, quat_z(box_yaw + float(template["yaw"]))


class FrozenC4Actor(nn.Module):
    """Exact 320 -> 256 -> 128 -> 64 -> 3 deterministic C4 actor."""

    def __init__(self) -> None:
        super().__init__()
        self.logstd = nn.Parameter(torch.zeros(3))
        self.body = nn.Sequential(
            nn.Linear(320, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
        )
        self.mean = nn.Linear(64, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.mean(self.body(value))


class C4Pipeline:
    """Frozen C4 actor, observation history, map, and one high-level limiter."""

    def __init__(self, checkpoint_path: Path, config_path: Path, q_upper_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self.payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if int(self.payload.get("update", -1)) != 3100:
            raise ValueError("C4 checkpoint update is not 3100")
        self.actor = FrozenC4Actor()
        self.actor.load_state_dict(self.payload["actor"], strict=True)
        self.actor.eval()
        norm = self.payload["actor_norm"]
        count = float(torch.as_tensor(norm["count"]).item())
        self.norm_mean = torch.as_tensor(norm["mean"], dtype=torch.float32).reshape(320)
        self.norm_std = (torch.as_tensor(norm["m2"], dtype=torch.float32).reshape(320) / max(count, 1.0)).clamp_min(1e-6).sqrt()
        self.count = count
        self.config = load_yaml(config_path)
        self.q_upper = load_q_upper(q_upper_path)
        self.builder = GeneralObservationBuilder()
        self.limiter = HighLevelCommandLimiter()
        self.last_raw_action = np.zeros(3, dtype=np.float32)
        self.reference: PushReference | None = None
        self.source_reference: dict[str, Any] | None = None
        self.source_previous_sigma = 0.0
        self.last_source_reference_state: dict[str, Any] = {}
        self.history_reset_count = 0

    def reset(self) -> None:
        self.builder.reset()
        self.limiter = HighLevelCommandLimiter()
        self.last_raw_action.fill(0.0)
        self.reference = None
        self.source_reference = None
        self.source_previous_sigma = 0.0
        self.last_source_reference_state = {}
        self.history_reset_count += 1

    def set_straight_reference(self, face: str, box_xy: np.ndarray, box_yaw: float, length_m: float) -> None:
        """Install a source-contract straight reference for parity probes."""
        if face not in FACE_NAMES:
            raise ValueError(face)
        template = TEMPLATES[face]
        box_xy = np.asarray(box_xy, dtype=np.float64).reshape(2)
        box = BoxPlanarState(box_xy, float(box_yaw), np.zeros(2), 0.0, 0.0)
        robot = RobotPlanarState(
            box_xy + rot2(float(box_yaw)) @ np.asarray(template["xy"], dtype=np.float64),
            wrap_angle(float(box_yaw) + float(template["yaw"])),
            np.zeros(2),
            0.0,
            np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
            0.0,
        )
        self.configure_reference(
            face,
            box_xy,
            float(box_yaw),
            float(length_m),
            box,
            current_robot=robot,
        )

    def configure_reference(
        self,
        face: str,
        start_xy: np.ndarray,
        start_yaw: float,
        length_m: float,
        current_box: BoxPlanarState,
        *,
        current_robot: RobotPlanarState | None = None,
        path_tangent_world: np.ndarray | None = None,
        curvature_m_inv: float = 0.0,
        baseline_robot: RobotPlanarState | None = None,
        baseline_box_xy: np.ndarray | None = None,
    ) -> None:
        """Configure the original reference plus the source training frame.

        ``GeneralObservationBuilder`` remains the retained deployment object
        for schema/history ownership.  The source training snapshot adds the
        face tangent and reset metadata that the copied deployment builder
        does not expose explicitly.  No actor, normalizer, limiter, or plant
        state is changed here.
        """
        if face not in FACE_NAMES:
            raise ValueError(face)
        start_xy = np.asarray(start_xy, dtype=np.float64).reshape(2)
        start_yaw = float(start_yaw)
        length_m = float(length_m)
        curvature_m_inv = float(curvature_m_inv)
        if not np.isfinite(start_xy).all() or not math.isfinite(start_yaw) or not math.isfinite(length_m) or length_m <= 0.0:
            raise ValueError("reference pose/length must be finite and length positive")
        if not math.isfinite(curvature_m_inv):
            raise ValueError("reference curvature must be finite")

        template = TEMPLATES[face]
        self.reference = PushReference(
            start_box_se2=np.asarray((start_xy[0], start_xy[1], start_yaw), dtype=np.float64),
            length_m=length_m,
            curvature_m_inv=curvature_m_inv,
            face=face,
            robot_box_template_xy_m=np.asarray(template["xy"], dtype=np.float64),
            robot_box_template_yaw_rad=float(template["yaw"]),
        )
        self.builder.set_reference(self.reference, current_box)

        if path_tangent_world is None:
            tangent_local = np.asarray(SOURCE_FACE_TANGENTS[face], dtype=np.float64).copy()
        else:
            tangent_world = np.asarray(path_tangent_world, dtype=np.float64).reshape(2)
            norm = float(np.linalg.norm(tangent_world))
            if not math.isfinite(norm) or norm <= 1.0e-12:
                raise ValueError("path tangent must be finite and nonzero")
            tangent_local = rot2(-start_yaw) @ (tangent_world / norm)
        tangent_norm = float(np.linalg.norm(tangent_local))
        tangent_local = tangent_local / max(tangent_norm, 1.0e-12)

        if current_robot is None:
            current_robot = RobotPlanarState(
                start_xy + rot2(start_yaw) @ np.asarray(template["xy"], dtype=np.float64),
                wrap_angle(start_yaw + float(template["yaw"])),
                np.zeros(2),
                0.0,
                np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
                float(current_box.timestamp_s),
            )
        if baseline_robot is None:
            baseline_robot = current_robot
        baseline_box_xy = (
            np.asarray(current_box.center_world_xy_m, dtype=np.float64).reshape(2)
            if baseline_box_xy is None else np.asarray(baseline_box_xy, dtype=np.float64).reshape(2)
        )
        baseline_rel_world = np.asarray(baseline_robot.world_xy_m, dtype=np.float64).reshape(2) - baseline_box_xy
        baseline_rel_box = rot2(-start_yaw) @ baseline_rel_world
        baseline_rel_yaw = wrap_angle(float(baseline_robot.yaw_rad) - start_yaw)

        self.source_reference = {
            "adapter": SOURCE_REFERENCE_ADAPTER,
            "face": face,
            "start_box_xy": start_xy.copy(),
            "start_box_yaw": start_yaw,
            "path_start_yaw": start_yaw,
            "tangent_local": tangent_local.copy(),
            "tangent_world": (rot2(start_yaw) @ tangent_local).copy(),
            "length_m": length_m,
            "curvature_m_inv": curvature_m_inv,
            "baseline_robot_rel_box": baseline_rel_box.copy(),
            "baseline_robot_rel_yaw": baseline_rel_yaw,
            "baseline_box_xy": baseline_box_xy.copy(),
        }
        # The copied builder projects with start-yaw +X.  Override only its
        # sigma memory so source face tangents are used without replacing the
        # original history container or previous-residual state.
        self.source_previous_sigma = self._source_raw_sigma(current_box)
        self.builder.previous_sigma = float(self.source_previous_sigma)
        self.last_source_reference_state = {}

    def _source_raw_sigma(self, box: BoxPlanarState) -> float:
        if self.source_reference is None:
            raise RuntimeError("source reference is not configured")
        meta = self.source_reference
        delta_local = rot2(-float(meta["start_box_yaw"])) @ (
            np.asarray(box.center_world_xy_m, dtype=np.float64).reshape(2) - np.asarray(meta["start_box_xy"], dtype=np.float64)
        )
        tangent_local = np.asarray(meta["tangent_local"], dtype=np.float64)
        curvature = float(meta["curvature_m_inv"])
        if abs(curvature) <= 1.0e-8:
            return float(delta_local @ tangent_local)
        # Formal S2/S3 references are straight.  Keep the arc branch source-
        # compatible for diagnostic callers without changing that gate.
        theta0 = math.atan2(float(tangent_local[1]), float(tangent_local[0]))
        grid_s = np.linspace(0.0, float(meta["length_m"]), 65, dtype=np.float64)
        k = curvature
        grid_local = np.column_stack((
            (np.sin(theta0 + k * grid_s) - math.sin(theta0)) / k,
            (math.cos(theta0) - np.cos(theta0 + k * grid_s)) / k,
        ))
        return float(grid_s[np.argmin(np.sum((grid_local - delta_local[None, :]) ** 2, axis=1))])

    def _source_reference_frame(
        self,
        robot: RobotPlanarState,
        box: BoxPlanarState,
        gait_phase: float,
    ) -> np.ndarray:
        """Build one exact 32-D frame from the frozen source contract."""
        if self.source_reference is None:
            raise RuntimeError("source reference is not configured")
        meta = self.source_reference
        start_xy = np.asarray(meta["start_box_xy"], dtype=np.float64)
        start_yaw = float(meta["start_box_yaw"])
        length = float(meta["length_m"])
        curvature = float(meta["curvature_m_inv"])
        tangent_local0 = np.asarray(meta["tangent_local"], dtype=np.float64)
        delta_local = rot2(-start_yaw) @ (np.asarray(box.center_world_xy_m, dtype=np.float64).reshape(2) - start_xy)
        theta0 = math.atan2(float(tangent_local0[1]), float(tangent_local0[0]))

        if abs(curvature) <= 1.0e-8:
            raw_sigma = float(delta_local @ tangent_local0)
            sigma = float(np.clip(max(raw_sigma, self.source_previous_sigma), 0.0, length))
            ref_local = tangent_local0 * sigma
            tangent_local = tangent_local0
        else:
            raw_sigma = self._source_raw_sigma(box)
            sigma = float(np.clip(max(raw_sigma, self.source_previous_sigma), 0.0, length))
            tangent_angle = theta0 + curvature * sigma
            tangent_local = np.asarray((math.cos(tangent_angle), math.sin(tangent_angle)), dtype=np.float64)
            ref_local = np.asarray((
                (math.sin(theta0 + curvature * sigma) - math.sin(theta0)) / curvature,
                (math.cos(theta0) - math.cos(theta0 + curvature * sigma)) / curvature,
            ), dtype=np.float64)

        ref_xy = start_xy + rot2(start_yaw) @ ref_local
        tangent_world = rot2(start_yaw) @ tangent_local
        normal_world = np.asarray((-tangent_world[1], tangent_world[0]), dtype=np.float64)
        error = np.asarray(box.center_world_xy_m, dtype=np.float64).reshape(2) - ref_xy
        e_parallel = float(error @ tangent_world)
        e_cross = float(error @ normal_world)
        ref_yaw = start_yaw + curvature * sigma
        e_theta = wrap_angle(float(box.yaw_rad) - ref_yaw)
        box_velocity = np.asarray(box.velocity_world_mps, dtype=np.float64).reshape(2)
        box_v_long = float(box_velocity @ tangent_world)
        box_v_lat = float(box_velocity @ normal_world)

        rel_world = np.asarray(robot.world_xy_m, dtype=np.float64).reshape(2) - np.asarray(box.center_world_xy_m, dtype=np.float64).reshape(2)
        rel_box = rot2(-start_yaw) @ rel_world
        rel_yaw = wrap_angle(float(robot.yaw_rad) - float(box.yaw_rad))
        baseline_rel_box = np.asarray(meta["baseline_robot_rel_box"], dtype=np.float64)
        rel_normal_error = float(rel_box[1] - baseline_rel_box[1])
        rel_tangent_error = float(rel_box[0] - baseline_rel_box[0])
        rel_yaw_error = wrap_angle(rel_yaw - float(meta["baseline_robot_rel_yaw"]))

        face = np.asarray((
            meta["face"] == "rear", meta["face"] == "front",
            meta["face"] == "right", meta["face"] == "left",
        ), dtype=np.float32)
        phase = 2.0 * math.pi * float(gait_phase)
        values = np.asarray((
            e_parallel, e_cross, math.sin(e_theta), math.cos(e_theta),
            box_v_long, box_v_lat, float(box.yaw_rate_radps),
            rel_normal_error, rel_tangent_error,
            math.sin(rel_yaw_error), math.cos(rel_yaw_error),
            float(np.asarray(robot.velocity_body_mps, dtype=np.float64).reshape(2)[0]),
            float(np.asarray(robot.velocity_body_mps, dtype=np.float64).reshape(2)[1]),
            float(robot.yaw_rate_radps),
            *np.asarray(robot.gravity_body, dtype=np.float64).reshape(3),
            0.0, 0.0, 0.0, 0.0,
            *np.asarray(self.builder.previous_residual, dtype=np.float32).reshape(3),
            math.sin(phase), math.cos(phase), length - sigma, curvature, *face,
        ), dtype=np.float32)
        if values.shape != (32,) or not np.isfinite(values).all():
            raise FloatingPointError("source General-SE2 frame is not finite shape (32,)")
        self.builder.history[:-1] = self.builder.history[1:]
        self.builder.history[-1] = values
        self.source_previous_sigma = sigma
        self.builder.previous_sigma = sigma
        self.last_source_reference_state = {
            "sigma_m": sigma,
            "raw_sigma_m": raw_sigma,
            "e_parallel_m": e_parallel,
            "e_cross_m": e_cross,
            "e_theta_rad": e_theta,
            "box_v_long_mps": box_v_long,
            "box_v_lat_mps": box_v_lat,
            "remaining_m": length - sigma,
            "tangent_world": tangent_world.copy(),
        }
        return self.builder.history.reshape(320).copy()

    def history_tick(self, robot: RobotPlanarState, box: BoxPlanarState, gait_phase: float = 0.0) -> np.ndarray:
        """Advance C4 history without an actor action (STOP/settle path)."""
        if self.source_reference is not None:
            raw = self._source_reference_frame(robot, box, float(gait_phase))
        else:
            raw = self.builder.build_frame(
                robot, box, gait_phase_fraction=float(gait_phase),
                contact={"left_contact": 0.0, "right_contact": 0.0, "left_force_norm": 0.0, "right_force_norm": 0.0},
            )
        self.builder.update_previous_residual(np.zeros(3, dtype=np.float32))
        self.last_raw_action.fill(0.0)
        return raw

    def raw_actor_mean(self, raw_observation: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_observation, dtype=np.float32).reshape(320)
        if not np.isfinite(raw).all():
            raise ValueError("C4 raw observation is non-finite")
        with torch.no_grad():
            normalized = (torch.from_numpy(raw) - self.norm_mean) / self.norm_std
            output = self.actor(normalized.reshape(1, 320))[0].cpu().numpy().astype(np.float32)
        if not np.isfinite(output).all():
            raise FloatingPointError("C4 actor output is non-finite")
        return output

    def step(self, robot: RobotPlanarState, box: BoxPlanarState, gait_phase: float = 0.0) -> dict[str, np.ndarray]:
        if self.reference is None:
            raise RuntimeError("C4 reference is not configured")
        # Contact/force are deliberately D-zero before the original actor
        # normalizer.  MuJoCo contact telemetry is retained separately.
        if self.source_reference is not None:
            raw_obs = self._source_reference_frame(robot, box, float(gait_phase))
        else:
            raw_obs = self.builder.build_frame(
                robot, box, gait_phase_fraction=float(gait_phase),
                contact={"left_contact": 0.0, "right_contact": 0.0, "left_force_norm": 0.0, "right_force_norm": 0.0},
            )
        raw_action = self.raw_actor_mean(raw_obs)
        requested = np.asarray(general_action_to_command(raw_action), dtype=np.float32)
        limited = self.limiter.apply(requested, push=True)
        self.builder.update_previous_residual(raw_action)
        self.last_raw_action = raw_action.copy()
        return {
            "observation_320": raw_obs,
            "raw_action_3": raw_action,
            "requested_command": requested,
            "effective_command": limited.effective.copy(),
            "rate_limited": np.asarray([limited.rate_limited], dtype=np.bool_),
            "curvature_m_inv": np.asarray([self.reference.curvature_m_inv], dtype=np.float32),
        }


class PDController:
    """External project PD; MuJoCo motor actuators remain torque actuators."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.kp = np.asarray(config["JOINT_KP"], dtype=np.float64).reshape(29)
        self.kd = np.asarray(config["JOINT_KD"], dtype=np.float64).reshape(29)
        self.lower = np.asarray(config["motor_pos_lower_limit_list"], dtype=np.float64).reshape(29)
        self.upper = np.asarray(config["motor_pos_upper_limit_list"], dtype=np.float64).reshape(29)
        self.effort = np.asarray(config["motor_effort_limit_list"], dtype=np.float64).reshape(29)
        self.default = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64).reshape(29)

    def compute(self, target: np.ndarray, q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        target = np.asarray(target, dtype=np.float64).reshape(29)
        q = np.asarray(q, dtype=np.float64).reshape(29)
        dq = np.asarray(dq, dtype=np.float64).reshape(29)
        unclipped = self.kp * (target - q) - self.kd * dq
        torque = np.clip(unclipped, -self.effort, self.effort)
        return torque, unclipped


class ElasticBand:
    """The upstream spring/damper law and key-8/key-9 semantics."""

    def __init__(self) -> None:
        self.stiffness = 200.0
        self.damping = 100.0
        self.point = np.asarray((0.0, 0.0, 3.0), dtype=np.float64)
        self.length = 0.0
        self.enable = True

    def advance(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        delta = self.point - np.asarray(x, dtype=np.float64).reshape(3)
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-12:
            return np.zeros(3, dtype=np.float64)
        direction = delta / distance
        v = float(np.dot(np.asarray(dx, dtype=np.float64).reshape(3), direction))
        return (self.stiffness * (distance - self.length) - self.damping * v) * direction

    def key8(self) -> None:
        self.length += 0.1

    def key9(self) -> None:
        self.enable = not self.enable


def generate_scene_xml(
    *,
    tuple_payload: Mapping[str, Any] | None,
    face: str,
    include_box: bool,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
    robot_source_path: Path | None = None,
    output_path: Path,
) -> dict[str, Any]:
    """Freeze tuple geometry/materials in XML before model compilation."""
    base_scene = RUN_ROOT / "scenes/scene_g1_29dof_freebase_palm_v2.xml"
    authored_robot_xml = RUN_ROOT / "scenes/g1_29dof_old_freebase_palm_v2.xml"
    if robot_source_path is None:
        # The authored XML is retained as a forensic legacy asset.  Normal
        # campaign construction must use the separately generated adapter
        # whose hand actor frames and live PhysX inertial contract were
        # verified against the Isaac runtime.  This prevents an old visual
        # orientation from silently re-entering a dynamic scene.
        robot_xml = ISAAC_RUNTIME_ADAPTER_XML
        source_tag = "isaac_runtime_adapter"
        if not robot_xml.is_file():
            raise FileNotFoundError(
                "ISAAC_RUNTIME_ADAPTER_MISSING: generate the evidence-backed adapter "
                f"before compiling a campaign scene: {robot_xml}"
            )
        actual_adapter_sha = sha256(robot_xml)
        if actual_adapter_sha != ISAAC_RUNTIME_ADAPTER_XML_SHA256:
            raise RuntimeError(
                "ISAAC_RUNTIME_ADAPTER_SHA_FAIL: "
                f"expected {ISAAC_RUNTIME_ADAPTER_XML_SHA256}, got {actual_adapter_sha}"
            )
    else:
        robot_xml = Path(robot_source_path)
        source_tag = robot_xml.stem
    if not robot_xml.is_file():
        raise FileNotFoundError(f"robot source XML does not exist: {robot_xml}")
    generated_robot_xml = RUN_ROOT / "artifacts/generated_xml" / f"palm_v2_robot_absolute_meshes_{source_tag}.xml"
    generated_robot_xml.parent.mkdir(parents=True, exist_ok=True)
    robot_tree = ET.parse(robot_xml)
    robot_root = robot_tree.getroot()
    robot_compiler = robot_root.find("compiler")
    if robot_compiler is not None:
        robot_compiler.attrib.pop("meshdir", None)
    asset = robot_root.find("asset")
    if asset is not None:
        for mesh in asset.findall("mesh"):
            if "file" in mesh.attrib:
                mesh.set("file", str((RUN_ROOT / "scenes/meshes" / mesh.attrib["file"]).resolve()))
    ET.indent(robot_tree, space="  ")
    robot_tree.write(generated_robot_xml, encoding="utf-8", xml_declaration=True)
    tree = ET.parse(base_scene)
    root = tree.getroot()
    include = root.find("include")
    if include is None:
        raise RuntimeError("base scene has no robot include")
    include.set("file", str(generated_robot_xml.resolve()))
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    # MuJoCo resolves the include's meshdir against the generated scene root
    # in this version; pin it explicitly so the preserved Palm V2 XML is not
    # edited and every generated tuple uses the same mesh assets.
    compiler.set("meshdir", str((RUN_ROOT / "scenes/meshes").resolve()))
    compiler.set("angle", "radian")
    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(0, option)
    option.set("timestep", f"{PHYSICS_DT:.12g}")
    # Preserve the official deployment scene's compiled/runtime integrator.
    # The historical runner overrides only the timestep to 5 ms; it does not
    # replace the source Euler integrator with implicitfast.
    option.set("integrator", "Euler")
    option.set("cone", "elliptic")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    # Rendering-only framebuffer capacity.  The historical formal default is
    # unchanged; high-resolution video sets these explicitly before startup.
    global_visual.set("offwidth", str(int(os.environ.get("MUJOCO_VIDEO_OFFWIDTH", "960"))))
    global_visual.set("offheight", str(int(os.environ.get("MUJOCO_VIDEO_OFFHEIGHT", "600"))))
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("base scene has no worldbody")
    floor = worldbody.find("geom[@name='floor']")
    if floor is None:
        raise RuntimeError("base scene has no named floor")

    metadata: dict[str, Any] = {
        "path": str(output_path),
        "tuple_index": None,
        "face": face,
        "runtime_geometry_mutation": False,
        "compiled_from": str(robot_xml),
        "compiled_robot_adapter": str(generated_robot_xml),
        "robot_source_sha256": sha256(robot_xml),
        "authored_robot_source": str(authored_robot_xml),
        "authored_robot_source_sha256": sha256(authored_robot_xml),
        "adapter_source_sha256": sha256(robot_xml),
        "adapter_provenance": (
            "ISAAC_RUNTIME_HAND_FRAME_AND_LIVE_PHYSX_INERTIAL_CONTRACT"
            if robot_source_path is None else "EXPLICIT_ROBOT_SOURCE"
        ),
        "robot_variant": "ISAAC_RUNTIME_ADAPTER" if robot_source_path is None else source_tag,
    }
    if tuple_payload is not None:
        physics = tuple_payload["physics"]
        dims = np.asarray(physics["dimensions_m"], dtype=np.float64).reshape(3)
        mass = float(physics["mass_kg"])
        mu = float(physics.get("box_ground_mu_target", physics.get("dynamic_friction", 0.15)))
        com = np.asarray(physics["com_offset_m"], dtype=np.float64).reshape(3)
        inertia = np.asarray(physics["diagonal_inertia"], dtype=np.float64).reshape(9)
        metadata.update({"tuple_index": int(tuple_payload["tuple_index"]), "physics": physics})
    else:
        dims = NOMINAL_DIMS.copy()
        mass = 5.0
        mu = 0.15
        com = np.zeros(3, dtype=np.float64)
        # Isaac's historical nominal contract is BOX_DIMS=(1.40, 0.70,
        # 0.80), mass=5 kg.  Keep the full diagonal inertia consistent with
        # that exact box, rather than the stale 1.45 m value used by an old
        # MuJoCo scene generator.
        inertia = np.asarray((0.4708333333333334, 0.0, 0.0, 0.0, 1.0833333333333334, 0.0, 0.0, 0.0, 1.0208333333333334), dtype=np.float64)
        metadata.update({"tuple_index": "nominal", "physics": {"dimensions_m": dims.tolist(), "mass_kg": mass, "box_ground_mu_target": mu, "com_offset_m": com.tolist(), "diagonal_inertia": inertia.tolist(), "runtime_geometry_mutation": False}})
    # The frozen training contract keeps the global ground material fixed.
    # Only the box material/pair receives the sampled box-ground coefficient.
    # MuJoCo's default floor friction compiles to [1.0, 0.005, 0.0001],
    # matching the archived source scene; writing `mu` to the floor would
    # unintentionally randomize robot-foot contact as well.
    floor.attrib.pop("friction", None)
    if include_box:
        box = ET.SubElement(worldbody, "body", {
            "name": "push_box",
            "pos": f"{NOMINAL_BOX_CENTER[0]:.12g} {NOMINAL_BOX_CENTER[1]:.12g} {dims[2] / 2.0:.12g}",
            "quat": "1 0 0 0",
        })
        ET.SubElement(box, "freejoint", {"name": "push_box_joint"})
        ET.SubElement(box, "inertial", {
            "pos": " ".join(f"{v:.12g}" for v in com),
            "mass": f"{mass:.12g}",
            "diaginertia": f"{inertia[0]:.12g} {inertia[4]:.12g} {inertia[8]:.12g}",
        })
        geom = ET.SubElement(box, "geom", {
            "name": "push_box_geom",
            "type": "box",
            "size": " ".join(f"{v / 2.0:.12g}" for v in dims),
            "friction": f"{mu:.12g} 0.005 0.0001",
            "condim": "3",
            "contype": "1",
            "conaffinity": "1",
            "rgba": "0.72 0.42 0.18 1",
            "solref": "0.02 1",
            "solimp": "0.9 0.95 0.001",
        })
        del geom
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        ET.SubElement(contact, "pair", {
            "name": "floor_push_box",
            "geom1": "floor",
            "geom2": "push_box_geom",
            "friction": f"{mu:.12g} 0.005 0.0001",
        })
        metadata["ground_contract"] = {
            "geometry": "fixed global plane",
            "floor_geom_friction": [1.0, 0.005, 0.0001],
            "box_geom_friction": [float(mu), 0.005, 0.0001],
            "explicit_pair": "floor_push_box",
            "pair_friction": [float(mu), 0.005, 0.0001],
            "tuple_writes_ground_material": False,
        }
    else:
        metadata["ground_contract"] = {
            "geometry": "fixed global plane",
            "floor_geom_friction": [1.0, 0.005, 0.0001],
            "tuple_writes_ground_material": False,
        }
    obstacle_metadata: list[dict[str, Any]] = []
    if obstacles:
        for index, item in enumerate(obstacles):
            name = str(item["name"])
            center = np.asarray(item["center_xy_m"], dtype=np.float64).reshape(2)
            size = np.asarray(item["size_xy_m"], dtype=np.float64).reshape(2)
            if not np.isfinite(center).all() or not np.isfinite(size).all() or np.any(size <= 0.0):
                raise ValueError(f"invalid obstacle geometry: {item}")
            geom_name = f"obstacle_{index}_{name}"
            ET.SubElement(worldbody, "geom", {
                "name": geom_name,
                "type": "box",
                "pos": f"{center[0]:.12g} {center[1]:.12g} 1.0",
                "size": f"{size[0] / 2.0:.12g} {size[1] / 2.0:.12g} 1.0",
                "contype": "1",
                "conaffinity": "1",
                "friction": "1 0.005 0.0001",
                "rgba": "0.25 0.30 0.34 1",
                "solref": "0.02 1",
                "solimp": "0.9 0.95 0.001",
            })
            obstacle_metadata.append({"name": name, "geom_name": geom_name, "center_xy_m": center.tolist(), "size_xy_m": size.tolist()})
    metadata["obstacles"] = obstacle_metadata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return metadata


class VideoRecorder:
    def __init__(
        self,
        path: Path,
        model: mujoco.MjModel,
        width: int = 960,
        height: int = 600,
        fps: int = 50,
        *,
        profile: str = "default",
        visualize_contacts: bool = False,
    ) -> None:
        self.path = path
        self.model = model
        self.width = width
        self.height = height
        self.fps = int(fps)
        self.profile = str(profile)
        self.visualize_contacts = bool(visualize_contacts)
        self.top_reference: tuple[np.ndarray, np.ndarray] | None = None
        self.top_trace: list[np.ndarray] = []
        self.writer: cv2.VideoWriter | None = None
        self.renderer: mujoco.Renderer | None = None
        self._box_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "push_box_geom"))
        self._palm_geom_ids = {
            int(geom_id)
            for geom_id in range(int(model.ngeom))
            if "palm_v2" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
        }
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = np.asarray((1.5, 0.0, 0.65), dtype=np.float64)
        self.camera.distance = 4.6
        self.camera.azimuth = 135.0
        self.camera.elevation = -18.0
        self.error: str | None = None
        try:
            self.renderer = mujoco.Renderer(model, height=height, width=width)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), (width, height))
            if not self.writer.isOpened():
                raise RuntimeError("OpenCV VideoWriter did not open")
        except Exception as exc:  # pragma: no cover - depends on host GL/codec
            self.error = f"{type(exc).__name__}: {exc}"
            self.close()

    def set_top_reference(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> None:
        self.top_reference = (
            np.asarray(start_xy, dtype=np.float64).reshape(2).copy(),
            np.asarray(goal_xy, dtype=np.float64).reshape(2).copy(),
        )

    def _draw_top_trajectory(self, frame: np.ndarray) -> None:
        if self.profile != "top_trajectory" or self.top_reference is None:
            return
        start, goal = self.top_reference
        points = list(self.top_trace)
        all_points = [start, goal, *points]
        cloud = np.asarray(all_points, dtype=np.float64).reshape((-1, 2))
        margin = 0.65
        low = cloud.min(axis=0) - margin
        high = cloud.max(axis=0) + margin
        panel_w, panel_h = min(860, self.width - 40), min(300, self.height - 40)
        x0, y0 = 20, self.height - panel_h - 20
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (15, 20, 25), -1)
        frame[:] = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0.0)

        def pixel(point: np.ndarray) -> tuple[int, int]:
            u = (float(point[0]) - float(low[0])) / max(float(high[0] - low[0]), 1e-9)
            v = (float(point[1]) - float(low[1])) / max(float(high[1] - low[1]), 1e-9)
            return int(x0 + 16 + np.clip(u, 0.0, 1.0) * (panel_w - 32)), int(y0 + panel_h - 16 - np.clip(v, 0.0, 1.0) * (panel_h - 32))

        cv2.line(frame, pixel(start), pixel(goal), (70, 220, 90), 3, cv2.LINE_AA)
        if len(points) >= 2:
            for left, right in zip(points[:-1], points[1:]):
                cv2.line(frame, pixel(left), pixel(right), (0, 220, 240), 3, cv2.LINE_AA)
        if points:
            cv2.circle(frame, pixel(points[-1]), 7, (0, 80, 255), -1, cv2.LINE_AA)
        label = "TOP TRAJECTORY  green=reference  cyan=MuJoCo box  red=current"
        cv2.putText(frame, label, (x0 + 14, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)

    def _contact_debug_lines(self, data: mujoco.MjData) -> list[str]:
        """Summarize live contact points and wrenches without changing dynamics."""
        if not self.visualize_contacts:
            return []
        palm_count = 0
        max_force = 0.0
        max_force_cf = np.zeros(3, dtype=np.float64)
        max_point = np.zeros(3, dtype=np.float64)
        box_palm_count = 0
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            palm_involved = geom1 in self._palm_geom_ids or geom2 in self._palm_geom_ids
            if not palm_involved:
                continue
            force6 = np.zeros(6, dtype=np.float64)
            try:
                mujoco.mj_contactForce(self.model, data, index, force6)
            except Exception:
                continue
            magnitude = float(np.linalg.norm(force6[:3]))
            palm_count += 1
            if self._box_geom_id in (geom1, geom2):
                box_palm_count += 1
            if magnitude >= max_force:
                max_force = magnitude
                max_force_cf = force6[:3].copy()
                max_point = np.asarray(contact.pos, dtype=np.float64).copy()
        return [
            f"contact_points={palm_count} box_palm={box_palm_count} max_force={max_force:.1f}N",
            f"force_contact_frame=[{max_force_cf[0]:.1f},{max_force_cf[1]:.1f},{max_force_cf[2]:.1f}]N",
            f"max_contact_point_world=[{max_point[0]:.3f},{max_point[1]:.3f},{max_point[2]:.3f}]m",
            "contact force markers=MuJoCo mjVIS_CONTACTPOINT/mjVIS_CONTACTFORCE",
        ]

    def write(self, data: mujoco.MjData, text: str = "", world_xy: np.ndarray | None = None) -> None:
        if self.renderer is None or self.writer is None:
            return
        try:
            self.camera.lookat[:] = np.asarray((float(data.qpos[0]) + 1.1, float(data.qpos[1]), 0.65), dtype=np.float64)
            if self.visualize_contacts:
                try:
                    self.renderer.scene.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
                    self.renderer.scene.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
                except Exception:
                    pass
            self.renderer.update_scene(data, self.camera)
            if self.visualize_contacts:
                try:
                    # Keep the flags enabled after update_scene as well; the
                    # renderer implementation differs across MuJoCo builds.
                    self.renderer.scene.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
                    self.renderer.scene.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
                except Exception:
                    pass
            frame = np.asarray(self.renderer.render())
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if world_xy is not None:
                self.top_trace.append(np.asarray(world_xy, dtype=np.float64).reshape(2).copy())
                self._draw_top_trajectory(frame)
            if text:
                y = 24
                for line in [*text.split("\n"), *self._contact_debug_lines(data)]:
                    cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 2, cv2.LINE_AA)
                    cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (25, 25, 25), 1, cv2.LINE_AA)
                    y += 22
            self.writer.write(frame)
        except Exception as exc:  # pragma: no cover
            self.error = f"{type(exc).__name__}: {exc}"
            self.close()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
        self.writer = None
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer = None


class Plant:
    def __init__(self, xml_path: Path, config: Mapping[str, Any], include_box: bool) -> None:
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.metric_data = mujoco.MjData(self.model)
        self.config = config
        self.include_box = include_box
        self.base_id = int(self.model.body("pelvis").id)
        self.joint_qadr = {name: scalar_address(self.model.joint(name).qposadr) for name in CANONICAL_JOINTS}
        self.joint_dadr = {name: scalar_address(self.model.joint(name).dofadr) for name in CANONICAL_JOINTS}
        self.box_body_id = int(self.model.body("push_box").id) if include_box else None
        self.box_joint = self.model.joint("push_box_joint") if include_box else None
        self.box_qadr = scalar_address(self.box_joint.qposadr) if include_box else None
        self.box_dadr = scalar_address(self.box_joint.dofadr) if include_box else None
        self.floor_geom_id = int(self.model.geom("floor").id)
        self.palm_geom_ids = {int(self.model.geom(name).id) for name in ("left_rubber_hand_collision_palm_v2", "right_rubber_hand_collision_palm_v2")}
        # The persisted push-contact contract permits wrist/hand contact as a
        # diagnostic during PUSH.  Only meaningful (>1 N) contact from the
        # remaining robot bodies is a forbidden-body event.  Contact
        # manifolds with zero reported normal force are retained in telemetry
        # but never promoted to a safety failure.
        self.allowed_push_body_tokens = (
            "wrist", "rubber_hand", "hand_", "hand_link", "palm",
        )
        self.pd = PDController(config)
        self.last_torque = np.zeros(29, dtype=np.float64)
        self.last_unclipped = np.zeros(29, dtype=np.float64)
        self.falcon_target = self.pd.default.copy()
        self.band = ElasticBand()
        # Preserve the upstream sim2sim attachment point.  Applying the same
        # spring force at the free-joint pelvis changes the torque arm and is
        # a different physical controller.
        self.support_body_id = int(self.model.body("torso_link").id)

    def reset(self, root_pos: np.ndarray, root_quat: np.ndarray, q: np.ndarray, *, box_center: np.ndarray | None = None, box_yaw: float = 0.0) -> None:
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[:3] = np.asarray(root_pos, dtype=np.float64).reshape(3)
        self.data.qpos[3:7] = np.asarray(root_quat, dtype=np.float64).reshape(4)
        for index, name in enumerate(CANONICAL_JOINTS):
            self.data.qpos[self.joint_qadr[name]] = float(q[index])
        if self.include_box:
            if box_center is None:
                box_center = NOMINAL_BOX_CENTER
            self.data.qpos[self.box_qadr:self.box_qadr + 3] = np.asarray(box_center, dtype=np.float64).reshape(3)
            self.data.qpos[self.box_qadr + 3:self.box_qadr + 7] = quat_z(float(box_yaw))
            self.data.qvel[self.box_dadr:self.box_dadr + 6] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.band.enable = True
        self.band.length = 0.0
        self.band.point = np.asarray((float(root_pos[0]), float(root_pos[1]), 3.0), dtype=np.float64)
        self.falcon_target = np.asarray(q, dtype=np.float64).copy()
        self.last_torque.fill(0.0)
        self.last_unclipped.fill(0.0)
        mujoco.mj_forward(self.model, self.data)

    def restore_dynamic_state(
        self,
        *,
        root_pose: np.ndarray,
        root_velocity: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        box_pose: np.ndarray | None = None,
        box_velocity: np.ndarray | None = None,
    ) -> None:
        """Restore one external moving snapshot without changing model data.

        This is used only for the documented initial-condition bank.  It is
        deliberately not called at rolling boundaries or planner transitions.
        """
        pose = np.asarray(root_pose, dtype=np.float64).reshape(7)
        velocity = np.asarray(root_velocity, dtype=np.float64).reshape(6)
        q = np.asarray(q, dtype=np.float64).reshape(29)
        dq = np.asarray(dq, dtype=np.float64).reshape(29)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[:7] = pose
        self.data.qvel[:6] = velocity
        for index, name in enumerate(CANONICAL_JOINTS):
            self.data.qpos[self.joint_qadr[name]] = q[index]
            self.data.qvel[self.joint_dadr[name]] = dq[index]
        if self.include_box:
            if box_pose is None or box_velocity is None:
                raise ValueError("box pose and velocity are required for a box scene")
            self.data.qpos[self.box_qadr:self.box_qadr + 7] = np.asarray(box_pose, dtype=np.float64).reshape(7)
            self.data.qvel[self.box_dadr:self.box_dadr + 6] = np.asarray(box_velocity, dtype=np.float64).reshape(6)
        self.data.xfrc_applied[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.band.enable = True
        self.band.length = 0.0
        self.band.point = np.asarray((float(pose[0]), float(pose[1]), 3.0), dtype=np.float64)
        self.falcon_target = q.copy()
        self.last_torque.fill(0.0)
        self.last_unclipped.fill(0.0)
        mujoco.mj_forward(self.model, self.data)

    def q(self) -> np.ndarray:
        return np.asarray([self.data.qpos[self.joint_qadr[name]] for name in CANONICAL_JOINTS], dtype=np.float64)

    def dq(self) -> np.ndarray:
        return np.asarray([self.data.qvel[self.joint_dadr[name]] for name in CANONICAL_JOINTS], dtype=np.float64)

    def root_pos(self) -> np.ndarray:
        return self.data.xpos[self.base_id].copy()

    def root_rot(self) -> np.ndarray:
        return self.data.xmat[self.base_id].reshape(3, 3).copy()

    def root_yaw(self) -> float:
        rot = self.root_rot()
        return float(math.atan2(rot[1, 0], rot[0, 0]))

    def root_body_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        # Match the accepted lifecycle metric/observation contract: pelvis
        # center-of-mass spatial velocity, expressed in pelvis-link axes.
        metric = self.metric_data
        metric.time = self.data.time
        metric.qpos[:] = self.data.qpos
        metric.qvel[:] = self.data.qvel
        mujoco.mj_kinematics(self.model, metric)
        mujoco.mj_comPos(self.model, metric)
        mujoco.mj_comVel(self.model, metric)
        rotation = metric.xmat[self.base_id].reshape(3, 3)
        com_velocity = metric.cvel[self.base_id]
        angular_body = rotation.T @ com_velocity[:3]
        linear_body = rotation.T @ com_velocity[3:]
        return linear_body.copy(), angular_body.copy()

    def root_world_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base_id, velocity, 0)
        return velocity[3:].copy(), velocity[:3].copy()

    def projected_gravity(self) -> np.ndarray:
        return self.root_rot().T @ np.asarray((0.0, 0.0, -1.0), dtype=np.float64)

    def box_state(self) -> dict[str, Any] | None:
        if not self.include_box or self.box_body_id is None:
            return None
        rot = self.data.xmat[self.box_body_id].reshape(3, 3)
        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.box_body_id, velocity, 0)
        ang = velocity[:3].copy()
        lin = velocity[3:].copy()
        return {
            "xy": self.data.xpos[self.box_body_id][:2].copy(),
            "z": float(self.data.xpos[self.box_body_id][2]),
            "yaw": float(math.atan2(rot[1, 0], rot[0, 0])),
            "velocity_world": lin[:2],
            "yaw_rate": float(ang[2]),
        }

    def apply_support(self) -> np.ndarray:
        self.data.xfrc_applied[:] = 0.0
        if not self.band.enable:
            return np.zeros(3, dtype=np.float64)
        root_linear_world, _ = self.root_world_velocity()
        force = self.band.advance(self.root_pos(), root_linear_world)
        self.data.xfrc_applied[self.support_body_id, :3] = force
        return force

    def disable_support(self) -> None:
        if self.band.enable:
            self.band.key9()
        self.data.xfrc_applied[:] = 0.0

    def set_target_and_step(self, target: np.ndarray, *, support: bool, dt: float = PHYSICS_DT) -> dict[str, Any]:
        target = np.asarray(target, dtype=np.float64).reshape(29)
        q, dq = self.q(), self.dq()
        torque, unclipped = self.pd.compute(target, q, dq)
        self.falcon_target = target.copy()
        self.last_torque = torque.copy()
        self.last_unclipped = unclipped.copy()
        self.data.ctrl[:] = 0.0
        self.data.ctrl[6:35] = torque
        support_force = self.apply_support() if support else np.zeros(3, dtype=np.float64)
        if not support:
            self.data.xfrc_applied[:] = 0.0
        mujoco.mj_step(self.model, self.data)
        return {
            "time_s": float(self.data.time),
            "q": self.q(),
            "dq": self.dq(),
            "target": target.copy(),
            "torque": torque.copy(),
            "unclipped_torque": unclipped.copy(),
            "support_force": support_force.copy(),
        }

    def contact_summary(self) -> dict[str, Any]:
        left_force = 0.0
        right_force = 0.0
        left_contact = False
        right_contact = False
        box_palm_force = 0.0
        box_forbidden_force = 0.0
        box_contacts: list[dict[str, Any]] = []
        forbidden_body_contacts: list[dict[str, Any]] = []
        floor_contacts: list[dict[str, Any]] = []

        def geom_name(gid: int) -> str:
            return str(self.model.geom(gid).name or f"geom_{gid}")

        def body_name(gid: int) -> str:
            body_id = scalar_address(self.model.geom(gid).bodyid)
            return str(self.model.body(body_id).name or "")

        for index in range(int(self.data.ncon)):
            contact = self.data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            nforce = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, self.data, index, nforce)
            normal = abs(float(nforce[0]))
            names = {geom_name(g1), geom_name(g2)}
            bodies = {body_name(g1), body_name(g2)}
            record = {"geom1": geom_name(g1), "geom2": geom_name(g2), "body1": body_name(g1), "body2": body_name(g2), "normal_force_N": normal}
            if self.floor_geom_id in (g1, g2):
                floor_contacts.append(record)
                if any("left_ankle" in b or "dummy_lf" in b for b in bodies):
                    left_contact = True
                    left_force += normal
                if any("right_ankle" in b or "dummy_rf" in b for b in bodies):
                    right_contact = True
                    right_force += normal
            if self.include_box and self.box_body_id is not None and any(int(self.model.geom(g).bodyid) == self.box_body_id for g in (g1, g2)):
                box_contacts.append(record)
                other_geom = g2 if int(self.model.geom(g1).bodyid) == self.box_body_id else g1
                other_name = geom_name(other_geom)
                other_body = body_name(other_geom)
                if other_geom in self.palm_geom_ids or "palm_v2" in other_name:
                    box_palm_force += normal
                elif self.floor_geom_id not in (g1, g2):
                    allowed_push_contact = any(
                        token in other_body.lower() or token in other_name.lower()
                        for token in self.allowed_push_body_tokens
                    )
                    if allowed_push_contact:
                        record["allowed_push_wrist_or_hand_contact"] = True
                    if normal > 1.0 and not allowed_push_contact:
                        box_forbidden_force += normal
                        forbidden_body_contacts.append(record)
        return {
            "left_contact": bool(left_contact),
            "right_contact": bool(right_contact),
            "left_force_N": float(left_force),
            "right_force_N": float(right_force),
            "box_palm_force_N": float(box_palm_force),
            "box_forbidden_force_N": float(box_forbidden_force),
            "box_contacts": box_contacts,
            "forbidden_body_contacts": forbidden_body_contacts,
            "floor_contacts": floor_contacts,
        }

    def box_body_force_map(self) -> dict[str, float]:
        """Aggregate actual normal force by robot body on the box."""
        forces: dict[str, float] = {}
        if not self.include_box or self.box_body_id is None:
            return forces

        def name(gid: int) -> str:
            body_id = scalar_address(self.model.geom(gid).bodyid)
            return str(self.model.body(body_id).name or "")

        for index in range(int(self.data.ncon)):
            contact = self.data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self.floor_geom_id in (g1, g2):
                continue
            b1 = scalar_address(self.model.geom(g1).bodyid)
            b2 = scalar_address(self.model.geom(g2).bodyid)
            if self.box_body_id not in (b1, b2):
                continue
            other = g2 if b1 == self.box_body_id else g1
            wrench = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            forces[name(other)] = forces.get(name(other), 0.0) + abs(float(wrench[0]))
        return forces

    def health(self) -> dict[str, Any]:
        linear_body, angular_body = self.root_body_velocity()
        rot = self.root_rot()
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), math.sqrt(float(rot[2, 1] ** 2 + rot[2, 2] ** 2)))
        contact = self.contact_summary()
        torque_sat = np.abs(self.last_torque) >= self.pd.effort - 1e-6
        q, dq = self.q(), self.dq()
        return {
            "root_pos": self.root_pos(),
            "root_height_m": float(self.root_pos()[2]),
            "root_roll_rad": float(roll),
            "root_pitch_rad": float(pitch),
            "root_linear_body": linear_body,
            "root_angular_body": angular_body,
            "root_speed_mps": float(np.linalg.norm(linear_body[:2])),
            "root_yaw_rate_radps": float(angular_body[2]),
            "gravity_body": self.projected_gravity(),
            "q": q,
            "dq": dq,
            "dq_max_radps": float(np.max(np.abs(dq))),
            "torque_max_Nm": float(np.max(np.abs(self.last_torque))),
            "torque_saturation_fraction": float(np.mean(torque_sat)),
            "external_force_max_N": finite_max_abs(self.data.xfrc_applied),
            "contact": contact,
            "finite": bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()),
            # Keep the historical lifecycle orientation/height gate.  The
            # projected-gravity value is telemetry for FALCON, not a second
            # fall classifier; using it as one creates a false early abort
            # during the supported handoff transient.
            "fall": bool((not np.isfinite(self.data.qpos).all()) or self.root_pos()[2] < 0.35 or abs(roll) > 1.25 or abs(pitch) > 1.25),
        }


def fixed_c4_numpy_forward(payload: Mapping[str, Any], raw: np.ndarray) -> np.ndarray:
    norm = payload["actor_norm"]
    count = float(torch.as_tensor(norm["count"]).item())
    mean = np.asarray(norm["mean"], dtype=np.float32).reshape(320)
    std = np.sqrt(np.maximum(np.asarray(norm["m2"], dtype=np.float32).reshape(320) / max(count, 1.0), 1e-6))
    x = (np.asarray(raw, dtype=np.float32).reshape(320) - mean) / std
    actor = payload["actor"]
    x = np.asarray(actor["body.0.weight"], dtype=np.float32) @ x + np.asarray(actor["body.0.bias"], dtype=np.float32)
    x = np.where(x >= 0.0, x, np.expm1(x))
    x = np.asarray(actor["body.2.weight"], dtype=np.float32) @ x + np.asarray(actor["body.2.bias"], dtype=np.float32)
    x = np.where(x >= 0.0, x, np.expm1(x))
    x = np.asarray(actor["body.4.weight"], dtype=np.float32) @ x + np.asarray(actor["body.4.bias"], dtype=np.float32)
    x = np.where(x >= 0.0, x, np.expm1(x))
    return (np.asarray(actor["mean.weight"], dtype=np.float32) @ x + np.asarray(actor["mean.bias"], dtype=np.float32)).astype(np.float32)


def independent_falcon_frame(runtime: FalconRuntime, *, base_ang_vel_b: np.ndarray, gravity_b: np.ndarray, command: np.ndarray, q: np.ndarray, dq: np.ndarray, q_upper: np.ndarray, previous_action: np.ndarray) -> np.ndarray:
    default = runtime.default
    frame = np.concatenate((
        np.asarray(previous_action, dtype=np.float32).reshape(29),
        np.asarray(base_ang_vel_b, dtype=np.float32).reshape(3) * 0.25,
        np.asarray((float(command[2]),), dtype=np.float32),
        np.asarray((1.5,), dtype=np.float32),
        np.asarray(command[:2], dtype=np.float32),
        np.asarray((1.0,), dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.asarray(q, dtype=np.float32).reshape(29) - default,
        np.asarray(dq, dtype=np.float32).reshape(29) * 0.05,
        np.asarray(gravity_b, dtype=np.float32).reshape(3),
        np.asarray(q_upper, dtype=np.float32).reshape(14),
    ))
    return frame


def run_s0() -> dict[str, Any]:
    results: dict[str, Any] = {"schema": "MUJOCO_INTERFACE_PARITY.v1", "stage": "S0", "hardware_disarmed": True, "real_g1_commands_sent": "NO"}
    model_path = RUN_ROOT / "models/falcon_g1_29dof.onnx"
    checkpoint_path = RUN_ROOT / "models/C4_checkpoint_3100.pt"
    palm_path = RUN_ROOT / "scenes/g1_29dof_old_freebase_palm_v2.xml"
    scene_path = RUN_ROOT / "scenes/scene_g1_29dof_freebase_palm_v2.xml"
    hashes = {
        "C4_checkpoint_sha256": sha256(checkpoint_path),
        "FALCON_onnx_sha256": sha256(model_path),
        "Palm_V2_robot_xml_sha256": sha256(palm_path),
        "Palm_V2_scene_xml_sha256": sha256(scene_path),
    }
    results["hashes"] = hashes
    results["C4_SHA_VERIFIED"] = hashes["C4_checkpoint_sha256"] == C4_SHA_EXPECTED
    results["FALCON_SHA_VERIFIED"] = hashes["FALCON_onnx_sha256"] == FALCON_SHA_EXPECTED
    results["Palm_V2_SHA_VERIFIED"] = hashes["Palm_V2_robot_xml_sha256"] == PALM_XML_SHA_EXPECTED and hashes["Palm_V2_scene_xml_sha256"] == SCENE_XML_SHA_EXPECTED

    config = load_yaml(RUN_ROOT / "config/g1_29dof_falcon.yaml")
    q_upper = load_q_upper(RUN_ROOT / "config/golden_q_upper.json")
    contract = json.loads((RUN_ROOT / "config/g1_29dof_joint_contract.json").read_text(encoding="utf-8"))
    xml_path = RUN_ROOT / "artifacts/generated_xml/s0_nominal_robot.xml"
    generate_scene_xml(tuple_payload=None, face="rear", include_box=False, output_path=xml_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model_checks: dict[str, Any] = {
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu), "nbody": int(model.nbody), "ngeom": int(model.ngeom), "njnt": int(model.njnt),
        "expected_nq_nv_nu": [36, 35, 35],
        "dimensions_pass": [int(model.nq), int(model.nv), int(model.nu)] == [36, 35, 35],
    }
    joint_rows = []
    joint_order_pass = True
    axis_pass = True
    limit_pass = True
    for index, name in enumerate(CANONICAL_JOINTS):
        joint = model.joint(name)
        axis = np.asarray(joint.axis, dtype=np.float64).copy()
        expected_name = contract["canonical_joint_names"][index]
        row = {"index": index, "name": name, "contract_name": expected_name, "qposadr": scalar_address(joint.qposadr), "dofadr": scalar_address(joint.dofadr), "axis": axis.tolist(), "range": np.asarray(joint.range, dtype=np.float64).tolist(), "limited": bool(joint.limited)}
        joint_rows.append(row)
        joint_order_pass &= name == expected_name and scalar_address(joint.qposadr) == 7 + index and scalar_address(joint.dofadr) == 6 + index
        axis_pass &= np.isfinite(axis).all() and abs(float(np.linalg.norm(axis)) - 1.0) <= 1e-6
        limit_pass &= bool(joint.limited) and np.isfinite(np.asarray(joint.range)).all()
    actuator_rows = []
    actuator_pass = int(model.nu) == 35
    for index in range(int(model.nu)):
        trn = int(model.actuator_trnid[index, 0])
        name = str(model.actuator(index).name or f"actuator_{index}")
        ctrlrange = np.asarray(model.actuator_ctrlrange[index], dtype=np.float64).tolist() if bool(model.actuator_ctrllimited[index]) else None
        actuator_rows.append({"index": index, "name": name, "joint_id": trn, "ctrlrange": ctrlrange, "ctrllimited": bool(model.actuator_ctrllimited[index])})
        if index >= 6:
            actuator_pass &= trn == int(model.joint(CANONICAL_JOINTS[index - 6]).id)
    model_checks.update({"joint_rows": joint_rows, "joint_order_pass": bool(joint_order_pass), "axis_unit_pass": bool(axis_pass), "limits_present_pass": bool(limit_pass), "actuator_rows": actuator_rows, "actuator_mapping_pass": bool(actuator_pass), "root_actuators_zero_control_path": True, "external_pd_required": True})
    results["model_contract"] = model_checks

    palm_ids = [int(model.geom(name).id) for name in ("left_rubber_hand_collision_palm_v2", "right_rubber_hand_collision_palm_v2")]
    results["palm_collision"] = {"left_geom_id": palm_ids[0], "right_geom_id": palm_ids[1], "active_collision": True, "contype_conaffinity": [[int(model.geom(g).contype), int(model.geom(g).conaffinity)] for g in palm_ids], "body_collision_policy": "Palm V2 active collision only for hand geoms; body contacts are telemetry/qualification failures, never hidden forces"}

    # Exact runtime FALCON parity against an independent frame/history call.
    runtime = FalconRuntime(model_path, q_upper, config)
    ort = runtime.session
    input_name, output_name = runtime.input_name, runtime.output_name
    previous = np.zeros(29, dtype=np.float32)
    history = np.zeros((5, 115), dtype=np.float32)
    falcon_rows = []
    for tick in range(4):
        base_ang = np.asarray((0.013 * tick, -0.021, 0.037), dtype=np.float32)
        gravity = np.asarray((0.02, -0.03, -0.999), dtype=np.float32)
        command = np.asarray((0.30, 0.01 * tick, -0.02), dtype=np.float32)
        q = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float32) + np.float32(0.002 * tick)
        dq = np.linspace(-0.4, 0.4, 29, dtype=np.float32) * np.float32(0.1 + 0.02 * tick)
        independent = independent_falcon_frame(runtime, base_ang_vel_b=base_ang, gravity_b=gravity, command=command, q=q, dq=dq, q_upper=q_upper, previous_action=previous)
        history[:-1] = history[1:]
        history[-1] = independent
        observation = np.clip(history.reshape(1, 575), -100.0, 100.0).astype(np.float32)
        direct_action = np.asarray(ort.run([output_name], {input_name: observation})[0], dtype=np.float32).reshape(29)
        direct_action[15:] = 0.0
        direct_action = np.clip(direct_action, -100.0, 100.0)
        direct_target = np.clip(runtime.default + 0.25 * direct_action, runtime.lower, runtime.upper)
        direct_target[15:] = q_upper
        got = runtime.infer(base_ang_vel_b=base_ang, projected_gravity_b=gravity, command=command, joint_position=q, joint_velocity=dq)
        falcon_rows.append({"tick": tick, "frame_max_abs_error": finite_max_abs(got["observation"] - observation.reshape(575)), "action_max_abs_error": finite_max_abs(got["action"] - direct_action), "target_max_abs_error": finite_max_abs(got["joint_target"] - direct_target), "upper_target_error": finite_max_abs(got["joint_target"][15:] - q_upper), "input_shape": list(observation.shape), "output_shape": [1, 29]})
        previous = direct_action.copy()
    falcon_max_frame = max(row["frame_max_abs_error"] for row in falcon_rows)
    falcon_max_action = max(row["action_max_abs_error"] for row in falcon_rows)
    falcon_max_target = max(row["target_max_abs_error"] for row in falcon_rows)
    falcon_max_upper = max(row["upper_target_error"] for row in falcon_rows)
    results["falcon_parity"] = {"input_name": input_name, "output_name": output_name, "expected_input_shape": [1, 575], "expected_output_shape": [1, 29], "history_length": 5, "frame_dim": 115, "rows": falcon_rows, "max_frame_error": falcon_max_frame, "max_action_error": falcon_max_action, "max_target_error": falcon_max_target, "max_upper_target_error": falcon_max_upper, "float32_tolerance": 1e-5, "pass": bool(falcon_max_frame <= 1e-5 and falcon_max_action <= 1e-5 and falcon_max_target <= 1e-5 and falcon_max_upper == 0.0)}

    # Exact C4 actor/normalizer parity and the immutable 10x32 history shape.
    c4 = C4Pipeline(RUN_ROOT / "models/C4_checkpoint_3100.pt", RUN_ROOT / "config/g1_29dof_falcon.yaml", RUN_ROOT / "config/golden_q_upper.json")
    fixed_obs = np.linspace(-0.75, 0.75, 320, dtype=np.float32)
    torch_action = c4.raw_actor_mean(fixed_obs)
    numpy_action = fixed_c4_numpy_forward(c4.payload, fixed_obs)
    c4.builder.reset()
    c4.set_straight_reference("rear", np.asarray((0.0, 0.0)), 0.0, 2.0)
    robot = RobotPlanarState(np.asarray((-0.9608422, -0.0267559)), -0.02919837, np.asarray((0.0, 0.0)), 0.0, np.asarray((0.0, 0.0, -1.0)), 0.0)
    box = BoxPlanarState(np.asarray((0.0, 0.0)), 0.0, np.asarray((0.0, 0.0)), 0.0, 0.0)
    built = c4.step(robot, box)
    mapped_expected = np.asarray(general_action_to_command(torch_action), dtype=np.float32)
    source_adapter_rows: list[dict[str, Any]] = []
    source_adapter_pass = True
    for face in FACE_NAMES:
        probe = C4Pipeline(RUN_ROOT / "models/C4_checkpoint_3100.pt", RUN_ROOT / "config/g1_29dof_falcon.yaml", RUN_ROOT / "config/golden_q_upper.json")
        probe.reset()
        probe.set_straight_reference(face, np.zeros(2, dtype=np.float64), 0.0, 2.0)
        tangent = np.asarray(SOURCE_FACE_TANGENTS[face], dtype=np.float64)
        probe_box = BoxPlanarState(0.125 * tangent, 0.0, 0.20 * tangent, 0.03, 0.1)
        template = TEMPLATES[face]
        probe_robot = RobotPlanarState(
            probe_box.center_world_xy_m + np.asarray(template["xy"], dtype=np.float64),
            float(template["yaw"]),
            np.asarray((0.1, -0.02), dtype=np.float64),
            0.04,
            np.asarray((0.01, -0.02, -0.999), dtype=np.float64),
            0.1,
        )
        source_frame = probe._source_reference_frame(probe_robot, probe_box, 0.25)
        last = source_frame[-32:]
        legacy = GeneralObservationBuilder()
        legacy.set_reference(probe.reference, BoxPlanarState(np.zeros(2), 0.0, np.zeros(2), 0.0, 0.0))
        legacy_frame = legacy.build_frame(
            probe_robot,
            probe_box,
            gait_phase_fraction=0.25,
            contact={"left_contact": 0.0, "right_contact": 0.0, "left_force_norm": 0.0, "right_force_norm": 0.0},
        )[-32:]
        expected = {
            "e_parallel_m": 0.0,
            "e_cross_m": 0.0,
            "box_v_long_mps": 0.20,
            "box_v_lat_mps": 0.0,
            "remaining_m": 1.875,
            "curvature_m_inv": 0.0,
            "face_one_hot": [float(face == name) for name in FACE_NAMES],
        }
        row = {
            "face": face,
            "adapter": SOURCE_REFERENCE_ADAPTER,
            "tangent_local": tangent.tolist(),
            "box_yaw_preserved_rad": float(probe.source_reference["path_start_yaw"]),
            "source_e_parallel_error": float(last[0] - expected["e_parallel_m"]),
            "source_e_cross_error": float(last[1] - expected["e_cross_m"]),
            "source_box_v_long_error": float(last[4] - expected["box_v_long_mps"]),
            "source_box_v_lat_error": float(last[5] - expected["box_v_lat_mps"]),
            "source_remaining_error": float(last[26] - expected["remaining_m"]),
            "source_curvature": float(last[27]),
            "source_face_one_hot": last[28:32].tolist(),
            "source_robot_box_error_max_abs": float(np.max(np.abs(last[7:11] - np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32)))),
            "history_shape": list(probe.builder.history.shape),
            "legacy_frame_max_abs_difference": finite_max_abs(last - legacy_frame),
        }
        row_pass = bool(
            abs(row["source_e_parallel_error"]) <= 2e-6
            and abs(row["source_e_cross_error"]) <= 2e-6
            and abs(row["source_box_v_long_error"]) <= 2e-6
            and abs(row["source_box_v_lat_error"]) <= 2e-6
            and abs(row["source_remaining_error"]) <= 2e-6
            and row["source_curvature"] == 0.0
            and np.max(np.abs(np.asarray(row["source_face_one_hot"]) - np.asarray(expected["face_one_hot"]))) <= 2e-6
            and row["source_robot_box_error_max_abs"] <= 2e-6
            and row["history_shape"] == [10, 32]
        )
        row["pass"] = row_pass
        source_adapter_rows.append(row)
        source_adapter_pass &= row_pass
    c4_parity = {"checkpoint_update": int(c4.payload["update"]), "input_dim": 320, "history_length": 10, "frame_dim": 32, "history_layout": "oldest_to_newest", "normalizer_count": c4.count, "actor_max_abs_error_torch_vs_numpy": finite_max_abs(torch_action - numpy_action), "first_builder_observation_shape": list(built["observation_320"].shape), "mapped_command_max_abs_error": finite_max_abs(built["requested_command"] - np.asarray(general_action_to_command(built["raw_action_3"]), dtype=np.float32)), "contact_force_slots_before_normalizer": "D-zero", "source_reference_adapter": {"name": SOURCE_REFERENCE_ADAPTER, "face_tangent_table": {name: SOURCE_FACE_TANGENTS[name].tolist() for name in FACE_NAMES}, "box_yaw_preserved_for_side_faces": True, "robot_box_frame_remains_box_yaw_frame": True, "rows": source_adapter_rows, "pass": source_adapter_pass}, "pass": bool(finite_max_abs(torch_action - numpy_action) <= 2e-6 and built["observation_320"].shape == (320,) and c4.builder.history.shape == (10, 32) and source_adapter_pass)}
    results["c4_parity"] = c4_parity
    limiter = HighLevelCommandLimiter()
    limiter_rows = []
    previous_command = np.zeros(3, dtype=np.float32)
    for requested in (np.asarray((0.30, 0.0, 0.0), dtype=np.float32), np.asarray((0.36, 0.12, 0.30), dtype=np.float32), np.asarray((0.24, -0.12, -0.30), dtype=np.float32)):
        limited = limiter.apply(requested, push=True)
        limiter_rows.append({"requested": requested.tolist(), "effective": limited.effective.tolist(), "delta": (limited.effective - previous_command).tolist(), "rate_limited": limited.rate_limited})
        previous_command = limited.effective.copy()
    results["control_contract"] = {"physics_hz": PHYSICS_HZ, "falcon_hz": FALCON_HZ, "c4_hz": C4_HZ, "physics_dt_s": PHYSICS_DT, "falcon_dt_s": FALCON_DT, "c4_dt_s": C4_DT, "action_limiter_and_rate_limiter": limiter_rows, "rate_limits_per_0p1s": [0.03, 0.04, 0.08], "straight_arc_gate_exact_zero": True, "quaternion_convention": "MuJoCo wxyz; yaw from body x-axis; root velocity and projected gravity are body-frame for FALCON/C4 fields", "history_update": "FALCON oldest-to-newest 5x115; C4 oldest-to-newest 10x32; no planner-boundary reset", "pd_contract": "external kp/kd torque, clipped to effort; no MuJoCo position/velocity actuator and no second PD"}
    results["INTERFACE_PARITY"] = bool(results["C4_SHA_VERIFIED"] and results["FALCON_SHA_VERIFIED"] and results["Palm_V2_SHA_VERIFIED"] and model_checks["dimensions_pass"] and model_checks["joint_order_pass"] and model_checks["actuator_mapping_pass"] and results["falcon_parity"]["pass"] and c4_parity["pass"])
    dump_json(RUN_ROOT / "results/MUJOCO_INTERFACE_PARITY.json", results)
    return results


def _phase_record(name: str, start_s: float, end_s: float, rows: list[dict[str, Any]], *, falcon_count: int, support_count: int) -> dict[str, Any]:
    health_rows = [row["health"] for row in rows]
    return {
        "phase": name,
        "start_time_s": float(start_s),
        "end_time_s": float(end_s),
        "duration_s": float(max(0.0, end_s - start_s)),
        "physics_ticks": len(rows),
        "falcon_inference_count": int(falcon_count),
        "support_enabled_ticks": int(support_count),
        "max_dq_radps": None if not health_rows else float(max(item["dq_max_radps"] for item in health_rows)),
        "max_torque_saturation_fraction": None if not health_rows else float(max(item["torque_saturation_fraction"] for item in health_rows)),
        "max_external_force_N": None if not health_rows else float(max(item["external_force_max_N"] for item in health_rows)),
        "fall_seen": bool(any(item["fall"] for item in health_rows)),
    }


def run_s1(*, duration_scale: float = 1.0, video: bool = True) -> dict[str, Any]:
    """Run the full hardware-disarmed deployment lifecycle on a robot-only scene."""
    duration_scale = float(duration_scale)
    if duration_scale <= 0.0:
        raise ValueError("duration_scale must be positive")
    config = load_yaml(RUN_ROOT / "config/g1_29dof_falcon.yaml")
    q_upper = load_q_upper(RUN_ROOT / "config/golden_q_upper.json")
    q_ready = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64).reshape(29)
    q_ready[15:] = q_upper.astype(np.float64)
    xml_path = RUN_ROOT / "artifacts/generated_xml/s1_robot_lifecycle.xml"
    scene_meta = generate_scene_xml(tuple_payload=None, face="rear", include_box=False, output_path=xml_path)
    plant = Plant(xml_path, config, include_box=False)
    root_suspended = np.asarray((HISTORICAL_ROOT[0], HISTORICAL_ROOT[1], 0.90), dtype=np.float64)
    plant.reset(root_suspended, HISTORICAL_ROOT_QUAT, q_ready)
    total_mass = float(np.sum(plant.model.body_mass))
    static_weight = total_mass * 9.81
    root_distance = float(np.linalg.norm(plant.band.point - root_suspended))
    preload_target = max(0.0, root_distance - static_weight / plant.band.stiffness)
    preload_key8 = max(0, int(round(preload_target / 0.1)))
    for _ in range(preload_key8):
        plant.band.key8()
    preload_force = plant.band.advance(root_suspended, np.zeros(3, dtype=np.float64))

    falcon = FalconRuntime(RUN_ROOT / "models/falcon_g1_29dof.onnx", q_upper, config)
    falcon.reset_history()
    recorder = VideoRecorder(RUN_ROOT / "videos/S1_LIFECYCLE.mp4", plant.model) if video else None
    trace_path = RUN_ROOT / "logs/S1_LIFECYCLE_TRACE.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_handle = trace_path.open("w", encoding="utf-8")

    phase = "SUSPENDED"
    phase_start = 0.0
    phase_rows: dict[str, list[dict[str, Any]]] = {phase: []}
    phase_falcon_counts: dict[str, int] = {phase: 0}
    phase_support_counts: dict[str, int] = {phase: 0}
    transitions: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    all_rows: list[dict[str, Any]] = []
    falcon_target = q_ready.copy()
    handoff_anchor = q_ready.copy()
    handoff_first_target: np.ndarray | None = None
    handoff_start_s: float | None = None
    stop_start_s: float | None = None
    next_falcon_s = 0.0
    next_lower_adjust_s = 0.0
    grounded_stable_s = 0.0
    supported_stand_start_s: float | None = None
    walk_start_s: float | None = None
    prewalk_zero_duration = 10.0 * duration_scale
    # Retain the audited lifecycle timing: 10 s free zero-command settling,
    # 3 s walk ramp + 20 s hold, then a 10 s free stop with a final 5 s gate.
    walk_duration = 23.0 * duration_scale
    safe_stop_duration = 10.0 * duration_scale
    safe_stop_metric_window = 5.0 * duration_scale
    max_sim_time = 60.0 * duration_scale + 12.0
    safe_stop_samples: list[dict[str, Any]] = []
    first_falcon_continuity: dict[str, Any] | None = None
    # The historical executor updates the high-level body command at 10 Hz
    # and holds that effective command for the 50 Hz FALCON ticks.  Keep this
    # as the only command limiter in the lifecycle; FALCON has no second
    # command-rate limiter.
    command_limiter = HighLevelCommandLimiter(initial=np.zeros(3, dtype=np.float32))
    requested_command = np.zeros(3, dtype=np.float32)
    applied_command = np.zeros(3, dtype=np.float32)
    next_command_s = 0.0
    command_limiter_events: list[dict[str, Any]] = []

    def transition(to_phase: str, reason: str) -> None:
        nonlocal phase, phase_start, next_falcon_s, handoff_anchor, handoff_start_s, stop_start_s, supported_stand_start_s, walk_start_s
        now = float(plant.data.time)
        transitions.append({"from": phase, "to": to_phase, "time_s": now, "reason": reason})
        phase = to_phase
        phase_start = now
        phase_rows.setdefault(phase, [])
        phase_falcon_counts.setdefault(phase, 0)
        phase_support_counts.setdefault(phase, 0)
        next_falcon_s = now
        if to_phase == "FALCON ENABLE":
            falcon.reset_history()
            handoff_anchor = plant.q().copy()
            handoff_start_s = now
        elif to_phase == "SUPPORTED STAND":
            supported_stand_start_s = now
        elif to_phase == "WALK":
            walk_start_s = now
        elif to_phase == "SAFE STOP":
            # Match the audited deployment lifecycle: keep the same FALCON
            # history and 50-Hz target path, but request a zero body command.
            # The command is only an input to FALCON; the independent physical
            # stop gate below decides whether the robot actually stopped.
            stop_start_s = now
            plant.disable_support()

    def requested_command_for_phase() -> np.ndarray:
        if phase in {"FALCON ENABLE", "SUPPORTED STAND", "PRE-WALK ZERO FREE", "SAFE STOP"}:
            return np.zeros(3, dtype=np.float32)
        if phase == "WALK":
            elapsed = 0.0 if walk_start_s is None else max(0.0, float(plant.data.time) - walk_start_s)
            return np.asarray((min(0.30, elapsed / 3.0 * 0.30), 0.0, 0.0), dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def update_command_limiter() -> None:
        nonlocal requested_command, applied_command, next_command_s
        now = float(plant.data.time)
        requested_command = requested_command_for_phase()
        while now + 1e-10 >= next_command_s:
            previous = applied_command.copy()
            limited = command_limiter.apply(requested_command, push=False)
            applied_command = limited.effective.copy()
            command_limiter_events.append({
                "sim_time_s": now,
                "scheduled_update_s": float(next_command_s),
                "phase": phase,
                "requested_command": requested_command.copy(),
                "previous_applied_command": previous,
                "applied_command": applied_command.copy(),
                "rate_limited": bool(limited.rate_limited),
            })
            next_command_s += 0.1

    def infer_if_due(command: np.ndarray) -> None:
        nonlocal next_falcon_s, falcon_target, handoff_first_target, first_falcon_continuity
        if phase not in {"FALCON ENABLE", "SUPPORTED STAND", "PRE-WALK ZERO FREE", "WALK", "SAFE STOP"}:
            return
        now = float(plant.data.time)
        while now + 1e-10 >= next_falcon_s:
            lin_b, ang_b = plant.root_body_velocity()
            output = falcon.infer(
                base_ang_vel_b=ang_b,
                projected_gravity_b=plant.projected_gravity(),
                command=command,
                joint_position=plant.q().astype(np.float32),
                joint_velocity=plant.dq().astype(np.float32),
            )
            falcon_target = np.asarray(output["joint_target"], dtype=np.float64).copy()
            phase_falcon_counts[phase] += 1
            if phase == "FALCON ENABLE" and handoff_first_target is None:
                handoff_first_target = falcon_target.copy()
                first_falcon_continuity = {
                    "first_inference_time_s": now,
                    "handoff_anchor_max_abs_q_error_to_ready": finite_max_abs(handoff_anchor - q_ready),
                    "first_target_max_step_from_anchor_rad": finite_max_abs(falcon_target - handoff_anchor),
                    "first_target_upper_error_rad": finite_max_abs(falcon_target[15:] - q_upper),
                    "history_reset_count_at_enable": 1,
                }
            next_falcon_s += FALCON_DT

    try:
        while float(plant.data.time) < max_sim_time and failure is None:
            now = float(plant.data.time)
            elapsed = now - phase_start
            if phase == "SUSPENDED" and elapsed >= 0.8 * duration_scale:
                transition("CONTROLLED LOWERING", "suspended_hold_complete")
            if phase == "CONTROLLED LOWERING" and now + 1e-10 >= next_lower_adjust_s:
                # Only the official key-8 rest-length operation is used to
                # lower the robot; anchor, stiffness, and damping are fixed.
                desired = max(0.0, float(np.linalg.norm(plant.band.point - plant.root_pos())) - 0.04)
                if plant.band.length + 0.05 <= desired:
                    plant.band.key8()
                next_lower_adjust_s = now + 0.20

            update_command_limiter()
            command = applied_command.copy()
            infer_if_due(command)
            support = phase in {"SUSPENDED", "CONTROLLED LOWERING", "GROUNDED VERIFICATION", "FALCON ENABLE", "SUPPORTED STAND"}
            target = q_ready.copy()
            if phase == "FALCON ENABLE":
                alpha = 1.0 if handoff_start_s is None else np.clip((now - handoff_start_s) / max(0.01, 1.5 * duration_scale), 0.0, 1.0)
                target = handoff_anchor + float(alpha) * (falcon_target - handoff_anchor)
            elif phase in {"SUPPORTED STAND", "PRE-WALK ZERO FREE", "WALK", "SAFE STOP"}:
                target = falcon_target.copy()
            step = plant.set_target_and_step(target, support=support)
            health = plant.health()
            contact = health["contact"]
            if support:
                phase_support_counts[phase] += 1
            row = {"time_s": float(plant.data.time), "phase": phase, "requested_command": requested_command.copy(), "command": command.copy(), "falcon_target": falcon_target.copy(), "target": target.copy(), "support_enabled": support, "support_force": step["support_force"].copy(), "health": health, "falcon_count_total": int(sum(phase_falcon_counts.values()))}
            all_rows.append(row)
            phase_rows[phase].append(row)
            trace_handle.write(json.dumps(jsonable(row), separators=(",", ":")) + "\n")
            if recorder is not None and (len(all_rows) % 4 == 0 or phase == "SAFE STOP"):
                recorder.write(plant.data, f"phase={phase}\nt={plant.data.time:.2f}s\nFALCON ticks={sum(phase_falcon_counts.values())}\nsupport={np.linalg.norm(step['support_force']):.1f}N\ndq max={health['dq_max_radps']:.2f} rad/s\ntorque sat={health['torque_saturation_fraction']:.2f}")

            # Health gates are intentionally independent of old full-lifecycle
            # summary metrics.  A fall or clearly abnormal joint velocity stops
            # the current physical phase immediately.
            if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45.0:
                failure = {"reason": "UNSAFE_PHYSICAL_STATE", "time_s": float(plant.data.time), "phase": phase, "health": health}
                plant.data.xfrc_applied[:] = 0.0
                break

            both_feet = bool(contact["left_contact"] and contact["right_contact"] and contact["left_force_N"] > 1.0 and contact["right_force_N"] > 1.0)
            if phase == "CONTROLLED LOWERING":
                grounded_stable_s = grounded_stable_s + PHYSICS_DT if both_feet else 0.0
                if grounded_stable_s >= 0.5 * duration_scale:
                    transition("GROUNDED VERIFICATION", "both_feet_normal_force_stable_0p5s")
                elif elapsed > 8.0 * duration_scale:
                    failure = {"reason": "GROUNDED_VERIFICATION_TIMEOUT", "time_s": float(plant.data.time), "phase": phase, "health": health}
            elif phase == "GROUNDED VERIFICATION":
                grounded_stable_s = grounded_stable_s + PHYSICS_DT if both_feet else 0.0
                if elapsed >= 0.6 * duration_scale and grounded_stable_s >= 0.5 * duration_scale:
                    transition("FALCON ENABLE", "grounded_verification_pass")
                elif elapsed > 4.0 * duration_scale:
                    failure = {"reason": "GROUNDED_VERIFICATION_STABILITY_TIMEOUT", "time_s": float(plant.data.time), "phase": phase, "health": health}
            elif phase == "FALCON ENABLE":
                if elapsed >= 1.5 * duration_scale:
                    transition("SUPPORTED STAND", "handoff_ramp_complete")
            elif phase == "SUPPORTED STAND":
                # Official transfer operation: lengthen the same spring until
                # its measured force is small, then disable and clear xfrc.
                if now + 1e-10 >= next_lower_adjust_s:
                    desired = max(0.0, float(np.linalg.norm(plant.band.point - plant.root_pos())) - 0.02)
                    if plant.band.length + 0.05 <= desired:
                        plant.band.key8()
                    next_lower_adjust_s = now + 0.20
                if elapsed >= 1.5 * duration_scale and np.linalg.norm(step["support_force"]) <= 10.0:
                    plant.disable_support()
                    transition("PRE-WALK ZERO FREE", "supported_stand_transfer_force_below_10N")
                elif elapsed > 5.0 * duration_scale:
                    failure = {"reason": "SUPPORT_TRANSFER_TIMEOUT", "time_s": float(plant.data.time), "phase": phase, "support_force_N": float(np.linalg.norm(step["support_force"])), "health": health}
            elif phase == "PRE-WALK ZERO FREE":
                if elapsed >= prewalk_zero_duration:
                    transition("WALK", "free_zero_10s_complete")
            elif phase == "WALK":
                if walk_start_s is not None and now - walk_start_s >= walk_duration:
                    transition("SAFE STOP", "bounded_walk_window_complete")
            elif phase == "SAFE STOP":
                safe_stop_samples.append({"time_s": float(plant.data.time), "root_speed_mps": health["root_speed_mps"], "yaw_rate_radps": health["root_yaw_rate_radps"], "dq_max_radps": health["dq_max_radps"], "torque_saturation_fraction": health["torque_saturation_fraction"], "root_height_m": health["root_height_m"], "external_force_max_N": health["external_force_max_N"], "fall": health["fall"], "finite": health["finite"]})
                if stop_start_s is not None and now - stop_start_s >= safe_stop_duration:
                    break
    finally:
        trace_handle.close()
        if recorder is not None:
            recorder.close()

    # If the run reached SAFE STOP, evaluate a separate full-window gate.  A
    # command-level zero alone never sets this pass bit.
    stop_metrics: dict[str, Any]
    if safe_stop_samples:
        metric_count = max(1, int(round(safe_stop_metric_window / PHYSICS_DT)))
        metric_rows = safe_stop_samples[-metric_count:]
        speeds = np.asarray([item["root_speed_mps"] for item in metric_rows], dtype=np.float64)
        yaw_rates = np.asarray([abs(item["yaw_rate_radps"]) for item in metric_rows], dtype=np.float64)
        dqs = np.asarray([item["dq_max_radps"] for item in metric_rows], dtype=np.float64)
        sats = np.asarray([item["torque_saturation_fraction"] for item in metric_rows], dtype=np.float64)
        heights = np.asarray([item["root_height_m"] for item in metric_rows], dtype=np.float64)
        external = np.asarray([item["external_force_max_N"] for item in metric_rows], dtype=np.float64)
        falls = np.asarray([item["fall"] for item in metric_rows], dtype=bool)
        finite_rows = np.asarray([item["finite"] for item in metric_rows], dtype=bool)
        stop_metrics = {
            "samples": int(len(metric_rows)),
            "window_duration_s": float(len(metric_rows) * PHYSICS_DT),
            "total_safe_stop_samples": int(len(safe_stop_samples)),
            "metric_window": "final_5s_of_10s_safe_stop",
            "mean_planar_speed_mps": float(np.mean(speeds)),
            "max_planar_speed_mps": float(np.max(speeds)),
            "max_abs_yaw_rate_radps": float(np.max(yaw_rates)),
            "max_dq_radps": float(np.max(dqs)),
            "mean_torque_saturation_fraction": float(np.mean(sats)),
            "max_torque_saturation_fraction": float(np.max(sats)),
            "min_root_height_m": float(np.min(heights)),
            "max_external_force_N": float(np.max(external)),
            "fall_seen": bool(np.any(falls)),
            "finite_state": bool(np.all(finite_rows)),
        }
        stop_metrics["criteria"] = {
            "historical_mean_planar_speed_mps_le": 0.08,
            "historical_window_duration_s_ge": 5.0,
            "min_root_height_m_ge": 0.50,
            "max_external_force_N_eq": 0.0,
            "no_fall": True,
            "finite_state": True,
            "max_values_are_diagnostics_only": True,
        }
        stop_metrics["pass"] = bool(
            stop_metrics["window_duration_s"] >= 5.0
            and stop_metrics["mean_planar_speed_mps"] <= 0.08
            and stop_metrics["min_root_height_m"] >= 0.50
            and stop_metrics["max_external_force_N"] == 0.0
            and not stop_metrics["fall_seen"]
            and stop_metrics["finite_state"]
        )
    else:
        stop_metrics = {"samples": 0, "pass": False, "reason": "SAFE_STOP_NOT_REACHED"}

    phase_list = []
    phase_order = ["SUSPENDED", "CONTROLLED LOWERING", "GROUNDED VERIFICATION", "FALCON ENABLE", "SUPPORTED STAND", "PRE-WALK ZERO FREE", "WALK", "SAFE STOP"]
    transition_times = {item["to"]: float(item["time_s"]) for item in transitions}
    transition_times["SUSPENDED"] = 0.0
    for index, name in enumerate(phase_order):
        if name not in phase_rows:
            continue
        start = transition_times.get(name, 0.0)
        end = transition_times.get(phase_order[index + 1], float(plant.data.time)) if index + 1 < len(phase_order) else float(plant.data.time)
        phase_list.append(_phase_record(name, start, end, phase_rows[name], falcon_count=phase_falcon_counts.get(name, 0), support_count=phase_support_counts.get(name, 0)))

    zero_falcon_before_enable = sum(phase_falcon_counts.get(name, 0) for name in ("SUSPENDED", "CONTROLLED LOWERING", "GROUNDED VERIFICATION")) == 0
    reached_safe_stop = any(item["to"] == "SAFE STOP" for item in transitions)
    suspended_startup_safe = bool(
        zero_falcon_before_enable
        and phase_falcon_counts.get("SUSPENDED", 0) == 0
        and phase_falcon_counts.get("CONTROLLED LOWERING", 0) == 0
        and phase_falcon_counts.get("GROUNDED VERIFICATION", 0) == 0
    )
    result = {
        "schema": "MUJOCO_DEPLOYMENT_SAFETY.v1",
        "stage": "S1",
        "hardware_disarmed": True,
        "real_g1_commands_sent": "NO",
        "scene": scene_meta,
        "model_dimensions": {"nq": int(plant.model.nq), "nv": int(plant.model.nv), "nu": int(plant.model.nu)},
        "lifecycle_order": ["SUSPENDED", "CONTROLLED LOWERING", "GROUNDED VERIFICATION", "FALCON ENABLE", "SUPPORTED STAND", "PRE-WALK ZERO FREE", "WALK", "SAFE STOP"],
        "transitions": transitions,
        "phases": phase_list,
        "failure": failure,
        "falcon": {"model_sha256": sha256(RUN_ROOT / "models/falcon_g1_29dof.onnx"), "history_length": 5, "frame_dim": 115, "q_upper_error_last": finite_max_abs(falcon_target[15:] - q_upper), "inference_count_total": int(sum(phase_falcon_counts.values()))},
        "suspended_startup": {"FALCON_ENABLE_BEFORE_GROUND": bool(any(item["to"] == "FALCON ENABLE" and item["time_s"] < transition_times.get("GROUNDED VERIFICATION", float("inf")) for item in transitions)), "falcon_count_before_enable": int(sum(phase_falcon_counts.get(name, 0) for name in ("SUSPENDED", "CONTROLLED LOWERING", "GROUNDED VERIFICATION"))), "lowering_only_official_elastic_band_key8": True, "preload": {"total_mass_kg": total_mass, "static_weight_N": static_weight, "target_rest_length_m": preload_target, "key8_presses": preload_key8, "actual_rest_length_m": plant.band.length, "estimated_force_N": preload_force.tolist()}},
        "handoff": {"first_frame_continuity": first_falcon_continuity, "q_upper_frozen": True, "handoff_target_interpolation": "ready target to first FALCON target over 1.5s while support remains enabled"},
        "safe_stop": {"reached": bool(reached_safe_stop), "control_mode": "FALCON inference continues at 50 Hz with the held output of the single historical 10-Hz high-level command limiter; zero requested body command is rate-limited to zero, unchanged history, and the same external PD; physical metrics are authoritative", "command_zero_not_sufficient": True, "command_limiter": {"update_hz": 10.0, "limits_per_0p1s": [0.03, 0.04, 0.08], "events": command_limiter_events}, "metrics": stop_metrics},
        "gates": {"SUSPENDED_STARTUP_SAFE": suspended_startup_safe, "grounded_verification_pass": bool(any(item["to"] == "FALCON ENABLE" for item in transitions)), "handoff_pass": bool(first_falcon_continuity is not None and first_falcon_continuity["first_target_upper_error_rad"] == 0.0), "SAFE_STOP_PASS": bool(stop_metrics.get("pass", False)), "S1_PASS": bool(suspended_startup_safe and reached_safe_stop and stop_metrics.get("pass", False) and failure is None)},
        "video": {"path": str(RUN_ROOT / "videos/S1_LIFECYCLE.mp4"), "exists": bool((RUN_ROOT / "videos/S1_LIFECYCLE.mp4").is_file()), "renderer_error": None if recorder is None else recorder.error},
    }
    dump_json(RUN_ROOT / "results/S1_DEPLOYMENT_SAFETY.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("s0", "s1", "s0s1"), default="s0s1")
    parser.add_argument("--duration-scale", type=float, default=1.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.stage == "s0":
        result = run_s0()
        print(json.dumps({"stage": "S0", "INTERFACE_PARITY": result["INTERFACE_PARITY"], "C4_SHA_VERIFIED": result["C4_SHA_VERIFIED"], "FALCON_SHA_VERIFIED": result["FALCON_SHA_VERIFIED"]}, indent=2))
        return 0 if result["INTERFACE_PARITY"] else 2
    if args.stage == "s1":
        result = run_s1(duration_scale=args.duration_scale, video=not args.no_video)
        print(json.dumps(jsonable({"stage": "S1", "SUSPENDED_STARTUP_SAFE": result["gates"]["SUSPENDED_STARTUP_SAFE"], "SAFE_STOP_PASS": result["gates"]["SAFE_STOP_PASS"], "S1_PASS": result["gates"]["S1_PASS"], "failure": result["failure"]}), indent=2))
        return 0 if result["gates"]["S1_PASS"] else 3
    s0 = run_s0()
    if not s0["INTERFACE_PARITY"]:
        print(json.dumps({"stage": "S0", "INTERFACE_PARITY": False}, indent=2))
        return 2
    s1 = run_s1(duration_scale=args.duration_scale, video=not args.no_video)
    print(json.dumps({"stage": "S0S1", "INTERFACE_PARITY": s0["INTERFACE_PARITY"], "SUSPENDED_STARTUP_SAFE": s1["gates"]["SUSPENDED_STARTUP_SAFE"], "SAFE_STOP_PASS": s1["gates"]["SAFE_STOP_PASS"], "S1_PASS": s1["gates"]["S1_PASS"]}, indent=2))
    return 0 if s1["gates"]["S1_PASS"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
