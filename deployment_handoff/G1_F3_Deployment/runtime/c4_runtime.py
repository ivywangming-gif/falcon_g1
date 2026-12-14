"""Portable frozen C4-3100 replay using the validated 32-D builder.

This module deliberately reuses ``runtime.observation.GeneralObservationBuilder``
and preserves the source 10x32 history.  Contact and force fields are filled
with raw D-zero values before normalization, matching the MuJoCo deployment
contract.  It is an inference/replay component, not a training module.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

from planner.general_se2_contract import general_action_to_command
from runtime.observation import BoxPlanarState, GeneralObservationBuilder, PushReference, RobotPlanarState
from runtime.ppo_actor import HighLevelCommandLimiter


FACE_TANGENTS = {
    "rear": np.asarray((1.0, 0.0), dtype=np.float64),
    "front": np.asarray((-1.0, 0.0), dtype=np.float64),
    "right": np.asarray((0.0, 1.0), dtype=np.float64),
    "left": np.asarray((0.0, -1.0), dtype=np.float64),
}


def _rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.asarray(((c, -s), (s, c)), dtype=np.float64)


def _wrap(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


class FrozenC4Actor(nn.Module):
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


class C4Runtime:
    """Frozen checkpoint, normalizer, source reference, and command mapping."""

    def __init__(self, checkpoint_path: str | Path, templates_path: str | Path | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        if int(self.payload.get("update", -1)) != 3100:
            raise ValueError("C4 checkpoint must be frozen update 3100")
        self.actor = FrozenC4Actor()
        self.actor.load_state_dict(self.payload["actor"], strict=True)
        self.actor.eval()
        norm = self.payload["actor_norm"]
        count = max(float(torch.as_tensor(norm["count"]).item()), 1.0)
        self.norm_mean = torch.as_tensor(norm["mean"], dtype=torch.float32).reshape(320)
        self.norm_std = (torch.as_tensor(norm["m2"], dtype=torch.float32).reshape(320) / count).clamp_min(1.0e-6).sqrt()
        self.normalizer_count = count
        self.builder = GeneralObservationBuilder()
        self.limiter = HighLevelCommandLimiter()
        self.previous_residual = np.zeros(3, dtype=np.float32)
        self.reference_meta: dict[str, Any] | None = None
        self.history_reset_count = 0
        self.templates = self._load_templates(templates_path)

    @staticmethod
    def _load_templates(path: str | Path | None) -> dict[str, dict[str, Any]]:
        if path is None:
            path = Path(__file__).resolve().parents[1] / "config" / "interaction_templates.json"
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return dict(payload["templates"])

    def reset(self) -> None:
        self.builder.reset()
        self.limiter = HighLevelCommandLimiter()
        self.previous_residual.fill(0.0)
        self.reference_meta = None
        self.history_reset_count += 1

    def configure_reference(self, *, face: str, start_box_se2: np.ndarray, length_m: float, robot: RobotPlanarState, box: BoxPlanarState) -> None:
        if face not in FACE_TANGENTS:
            raise ValueError(f"unsupported face: {face}")
        start = np.asarray(start_box_se2, dtype=np.float64).reshape(3)
        template = self.templates[face]
        self.builder.set_reference(PushReference(
            start_box_se2=start,
            length_m=float(length_m),
            curvature_m_inv=0.0,
            face=face,
            robot_box_template_xy_m=np.asarray(template["robot_root_relative_box_xy_m"], dtype=np.float64),
            robot_box_template_yaw_rad=float(template["relative_yaw_rad"]),
        ), box)
        rel_world = np.asarray(robot.world_xy_m, dtype=np.float64) - np.asarray(box.center_world_xy_m, dtype=np.float64)
        baseline_rel = _rot2(-float(start[2])) @ rel_world
        self.reference_meta = {
            "face": face,
            "start_box_xy": start[:2].copy(),
            "start_box_yaw": float(start[2]),
            "length_m": float(length_m),
            "tangent_local": FACE_TANGENTS[face].copy(),
            "baseline_robot_rel_box": baseline_rel,
            "baseline_robot_rel_yaw": _wrap(float(robot.yaw_rad) - float(box.yaw_rad)),
        }

    def _frame(self, robot: RobotPlanarState, box: BoxPlanarState, gait_phase_fraction: float) -> tuple[np.ndarray, dict[str, float]]:
        if self.reference_meta is None:
            raise RuntimeError("C4 reference is not configured")
        meta = self.reference_meta
        start_xy = np.asarray(meta["start_box_xy"], dtype=np.float64)
        start_yaw = float(meta["start_box_yaw"])
        tangent_local = np.asarray(meta["tangent_local"], dtype=np.float64)
        delta_local = _rot2(-start_yaw) @ (np.asarray(box.center_world_xy_m, dtype=np.float64) - start_xy)
        raw_sigma = float(delta_local @ tangent_local)
        previous_sigma = float(getattr(self.builder, "previous_sigma", 0.0))
        sigma = float(np.clip(max(raw_sigma, previous_sigma), 0.0, float(meta["length_m"])))
        ref_local = tangent_local * sigma
        ref_xy = start_xy + _rot2(start_yaw) @ ref_local
        tangent_world = _rot2(start_yaw) @ tangent_local
        normal_world = np.asarray((-tangent_world[1], tangent_world[0]), dtype=np.float64)
        error = np.asarray(box.center_world_xy_m, dtype=np.float64) - ref_xy
        e_parallel = float(error @ tangent_world)
        e_cross = float(error @ normal_world)
        e_theta = _wrap(float(box.yaw_rad) - start_yaw)
        box_velocity = np.asarray(box.velocity_world_mps, dtype=np.float64)
        box_v_parallel = float(box_velocity @ tangent_world)
        box_v_cross = float(box_velocity @ normal_world)
        rel_world = np.asarray(robot.world_xy_m, dtype=np.float64) - np.asarray(box.center_world_xy_m, dtype=np.float64)
        rel_box = _rot2(-start_yaw) @ rel_world
        baseline_rel = np.asarray(meta["baseline_robot_rel_box"], dtype=np.float64)
        rel_normal_error = float(rel_box[1] - baseline_rel[1])
        rel_tangent_error = float(rel_box[0] - baseline_rel[0])
        rel_yaw_error = _wrap(float(robot.yaw_rad) - float(box.yaw_rad) - float(meta["baseline_robot_rel_yaw"]))
        face = np.asarray(tuple(meta["face"] == value for value in ("rear", "front", "right", "left")), dtype=np.float32)
        phase = 2.0 * math.pi * float(gait_phase_fraction)
        # Contact and force slots are deliberately raw zeros (D-zero).
        values = np.asarray((
            e_parallel, e_cross, math.sin(e_theta), math.cos(e_theta),
            box_v_parallel, box_v_cross, float(box.yaw_rate_radps),
            rel_normal_error, rel_tangent_error, math.sin(rel_yaw_error), math.cos(rel_yaw_error),
            float(robot.velocity_body_mps[0]), float(robot.velocity_body_mps[1]), float(robot.yaw_rate_radps),
            *np.asarray(robot.gravity_body, dtype=np.float64).reshape(3),
            0.0, 0.0, 0.0, 0.0,
            *self.previous_residual, math.sin(phase), math.cos(phase),
            float(meta["length_m"]) - sigma, 0.0, *face,
        ), dtype=np.float32)
        if values.shape != (32,) or not np.isfinite(values).all():
            raise FloatingPointError("C4 frame is not finite shape (32,)")
        self.builder.history[:-1] = self.builder.history[1:]
        self.builder.history[-1] = values
        self.builder.previous_sigma = sigma
        return self.builder.history.reshape(320).copy(), {"sigma_m": sigma, "e_cross_m": e_cross, "remaining_m": float(meta["length_m"]) - sigma}

    def step(self, robot: RobotPlanarState, box: BoxPlanarState, *, gait_phase_fraction: float = 0.0) -> dict[str, Any]:
        raw, reference = self._frame(robot, box, gait_phase_fraction)
        with torch.no_grad():
            normalized = (torch.from_numpy(raw) - self.norm_mean) / self.norm_std
            action = self.actor(normalized.reshape(1, 320))[0].cpu().numpy().astype(np.float32)
        if not np.isfinite(action).all():
            raise FloatingPointError("C4 action is not finite")
        requested = np.asarray(general_action_to_command(action), dtype=np.float32)
        limited = self.limiter.apply(requested, push=True)
        self.previous_residual = action.copy()
        return {
            "observation_320": raw,
            "normalized_observation_320": normalized.cpu().numpy().astype(np.float32),
            "raw_action_3": action,
            "requested_command": requested,
            "effective_command": limited.effective.copy(),
            "rate_limited": bool(limited.rate_limited),
            "reference": reference,
            "history_shape": list(self.builder.history.shape),
            "contact_slots_raw": raw[17:21].copy(),
        }

