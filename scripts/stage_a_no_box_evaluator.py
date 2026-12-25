#!/usr/bin/env python3
"""Case-isolated Stage-A deployment evaluation under the frozen 575->29 contract.

This uses the pinned FALCON target mapping: lower/waist targets are
``default_joint_pos + 0.25 * action`` and the 14 arm targets are
``ref_upper_dof_pos + 0.25 * upper_action``.  An explicit diagnostic flag can
switch only the waist in an adaptation canary to
``waist_command + 0.25 * waist_residual``; no box, contact task, external
force, or posture search is instantiated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FRAME_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")
POSTURE_SOURCE = Path(
    "/root/autodl-tmp/robotics/runs/stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)
V5_Q0_GAIT_BANK = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a_v3b_sim_native_dynamics_fast_policy_prep_20260810_152500/"
    "q0_official_raw_physx_raw_physx_trace.npz"
)
V5_RECOVERY_ROOT = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
)
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE = 5
VIDEO_FPS = 40.0
STAND_S, TRANSITION_S, WALK_S, FINAL_STAND_S = 3.0, 2.0, 4.0, 2.0
TOTAL_STEPS = int(round((STAND_S + TRANSITION_S + WALK_S + FINAL_STAND_S) / DT))
LBOX, WBOX = 1.40, 0.70
RBOX = 0.5 * math.sqrt(LBOX * LBOX + WBOX * WBOX)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def tensor_numpy(value):
    """Copy a torch/warp/numpy buffer without losing the raw shape."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy()).copy()
    return np.asarray(value).copy()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def rpy_wxyz(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, q)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def quat_to_rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = unit(np.asarray(quaternion, dtype=np.float64))
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return 3.0 * value * value - 2.0 * value * value * value


def minimum_jerk(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return 10.0 * value**3 - 15.0 * value**4 + 6.0 * value**5


def s2i_staged_transition_duration(delta_upper: np.ndarray, envelope_path: Path) -> dict:
    """Select the shortest minimum-jerk transition inside the registered S2H envelope."""
    payload = json.loads(envelope_path.resolve().read_text())
    limits = payload.get("safe_limits", {})
    names = (
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    )
    if len(delta_upper) != len(names) or any(name not in limits for name in names):
        raise RuntimeError("S2I_STAGED_SAFE_ENVELOPE_INCOMPLETE")
    vlim = np.asarray([float(limits[name]["velocity_candidates_rad_s"]["1.0"]) for name in names], dtype=np.float64)
    alim = np.asarray([float(limits[name]["acceleration_candidates_rad_s2"]["1.0"]) for name in names], dtype=np.float64)
    if not np.isfinite(vlim).all() or not np.isfinite(alim).all() or np.any(vlim <= 0.0) or np.any(alim <= 0.0):
        raise RuntimeError("S2I_STAGED_SAFE_ENVELOPE_INVALID")
    delta = np.abs(np.asarray(delta_upper, dtype=np.float64))
    # For s(u)=10u^3-15u^4+6u^5, max |ds/du|=1.875 and
    # max |d2s/du2|=10/sqrt(3) ~= 5.7735.
    rate_times = 1.875 * delta / vlim
    acc_times = np.sqrt((10.0 / math.sqrt(3.0)) * delta / alim)
    required = float(max(np.max(rate_times), np.max(acc_times), 0.5))
    # Align to the 200 Hz physics step; this is the actual commanded q_ref timeline.
    transition_s = float(math.ceil(required / DT - 1.0e-12) * DT)
    return {
        "envelope_path": str(envelope_path.resolve()),
        "selected_multiplier": float(payload.get("selected_campaign_multiplier", 1.0)),
        "transition_s": transition_s,
        "rate_required_s": float(np.max(rate_times)),
        "acc_required_s": float(np.max(acc_times)),
        "max_rate_bound_rad_s": float(np.max(vlim)),
        "max_acc_bound_rad_s2": float(np.max(alim)),
        "predicted_max_rate_rad_s": float(np.max(1.875 * delta / transition_s)),
        "predicted_max_acc_rad_s2": float(np.max((10.0 / math.sqrt(3.0)) * delta / (transition_s**2))),
    }


def load_posture(posture_id: str) -> dict:
    if posture_id == "Q0":
        return {
            "posture_id": "Q0",
            "upper14": np.zeros(14, dtype=np.float32),
            "upper14_source": np.zeros(14, dtype=np.float64),
            "full_q29": None,
            "waist_pitch_rad": 0.0,
            "static_palm_z_m": None,
            "static_palm_xyz_m": None,
            "source": "official default upper q0",
        }
    source = json.loads(POSTURE_SOURCE.read_text())
    for entry in source.get("ranked_candidates", []):
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") != posture_id:
            continue
        q_source = np.asarray(candidate.get("upper_q_14d"), dtype=np.float64)
        if q_source.shape != (14,) or not np.isfinite(q_source).all():
            raise RuntimeError(f"POSTURE_UPPER14_INVALID:{posture_id}")
        q = q_source.astype(np.float32)
        palm = candidate.get("pinocchio_physical_palm_fk", {})
        static_xyz = {side: np.asarray(palm[side]["palm_anchor_xyz_world_m"], dtype=np.float64) for side in ("left", "right")}
        if any(value.shape != (3,) or not np.isfinite(value).all() for value in static_xyz.values()):
            raise RuntimeError(f"POSTURE_STATIC_CALIBRATED_PALM_MISSING:{posture_id}")
        full_q29 = np.asarray(candidate.get("full_q_29d"), dtype=np.float64)
        if full_q29.shape != (29,) or not np.isfinite(full_q29).all() or not np.allclose(full_q29[15:], q_source, atol=1.0e-12):
            raise RuntimeError(f"POSTURE_FULL_Q29_INVALID:{posture_id}")
        return {
            "posture_id": posture_id,
            "upper14": q,
            "upper14_source": q_source,
            "full_q29": full_q29,
            "waist_pitch_rad": float(candidate["waist_pitch_joint_rad"]),
            "static_palm_z_m": {side: float(value[2]) for side, value in static_xyz.items()},
            "static_palm_xyz_m": static_xyz,
            "source": str(POSTURE_SOURCE),
        }
    raise RuntimeError(f"POSTURE_ID_NOT_FOUND:{posture_id}")


def apply_alpha_target(posture: dict, alpha: float, alpha_targets_path: Path | None) -> dict:
    """Apply the V2 q(alpha) reference and optional calibrated FK target."""
    if not (0.0 <= alpha <= 1.0):
        raise RuntimeError("ALPHA_OUT_OF_RANGE")
    result = dict(posture)
    result["alpha"] = float(alpha)
    result["upper14"] = (float(alpha) * np.asarray(posture["upper14"], dtype=np.float32)).astype(np.float32)
    result["upper14_source"] = float(alpha) * np.asarray(posture["upper14_source"], dtype=np.float64)
    result["waist_pitch_rad"] = float(alpha) * float(posture["waist_pitch_rad"])
    if alpha_targets_path is None:
        return result
    payload = json.loads(alpha_targets_path.resolve().read_text())
    grid = np.asarray(payload["alpha_grid"], dtype=np.float64)
    index = int(np.argmin(np.abs(grid - alpha)))
    if abs(float(grid[index]) - alpha) > 1.0e-8:
        raise RuntimeError("ALPHA_FK_TARGET_GRID_MISSING_REQUESTED_ALPHA")
    target = np.asarray(payload["target_xyz_world"], dtype=np.float64)[index]
    result["static_palm_xyz_m"] = {"left": target[0], "right": target[1]}
    result["static_palm_z_m"] = {"left": float(target[0, 2]), "right": float(target[1, 2])}
    result["alpha_fk_target_provenance"] = str(alpha_targets_path.resolve())
    return result


def physical_frame() -> dict:
    payload = json.loads(FRAME_JSON.read_text())
    result = {}
    for side in ("left", "right"):
        rotation = np.asarray(payload[side]["frame_from_link"], dtype=np.float64).copy()
        # Established calibration conversion, matching the Stage-A0 and CP2B4
        # runtime physical-palm FK, not a synthetic hand frame.
        rotation[:, 0] *= -1.0
        rotation[:, 1] *= -1.0
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2.0e-6) or np.linalg.det(rotation) <= 0.0:
            raise RuntimeError(f"CALIBRATED_PHYSICAL_PALM_FRAME_INVALID:{side}")
        result[side] = {
            "offset": np.asarray(payload[side]["p_palm_local"], dtype=np.float64),
            "rotation": rotation,
        }
    return result


class DynamicBodyRelativePushIK:
    """Runtime body-relative full-SE(3) arm correction around accepted V5 target."""

    def __init__(self, q_static: np.ndarray, calibration: dict) -> None:
        import pinocchio as pin
        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"))
        self.data = self.model.createData()
        self.frame_ids = {side: self.model.getFrameId(f"{side}_rubber_hand") for side in ("left", "right")}
        self.offsets = {side: np.asarray(calibration[side]["offset"], dtype=np.float64) for side in ("left", "right")}
        self.patch_rot = {side: np.asarray(calibration[side]["rotation"], dtype=np.float64) for side in ("left", "right")}
        q_static = np.asarray(q_static, dtype=np.float64)
        if q_static.shape != (29,) or not np.isfinite(q_static).all():
            raise RuntimeError("DYNAMIC_PUSH_IK_STATIC_Q_INVALID")
        self.targets = {}
        pin.forwardKinematics(self.model, self.data, q_static)
        pin.updateFramePlacements(self.model, self.data)
        for side in ("left", "right"):
            frame = self.data.oMf[self.frame_ids[side]]
            self.targets[side] = {"position": frame.translation + frame.rotation @ self.offsets[side], "rotation": frame.rotation @ self.patch_rot[side]}
        self.arm_lower = np.asarray(self.model.lowerPositionLimit[15:29], dtype=np.float64)
        self.arm_upper = np.asarray(self.model.upperPositionLimit[15:29], dtype=np.float64)
        self.last = q_static[15:].copy()
        self.last_error = {side: {"position_m": float("nan"), "orientation_rad": float("nan")} for side in ("left", "right")}

    @staticmethod
    def _skew(vector: np.ndarray) -> np.ndarray:
        x, y, z = map(float, vector)
        return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)

    def solve(self, q_live: np.ndarray) -> np.ndarray:
        q_live = np.asarray(q_live, dtype=np.float64)
        if q_live.shape != (29,) or not np.isfinite(q_live).all():
            raise RuntimeError("DYNAMIC_PUSH_IK_LIVE_Q_INVALID")
        q = q_live.copy(); q[15:] = self.last
        for _ in range(3):
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            blocks, errors = [], []
            for side in ("left", "right"):
                frame = self.data.oMf[self.frame_ids[side]]
                offset_w = frame.rotation @ self.offsets[side]
                position = frame.translation + offset_w
                rotation = frame.rotation @ self.patch_rot[side]
                e_rot = np.asarray(self.pin.log3(self.targets[side]["rotation"] @ rotation.T), dtype=np.float64).reshape(3)
                e_pos = np.asarray(self.targets[side]["position"] - position, dtype=np.float64)
                J = np.asarray(self.pin.computeFrameJacobian(self.model, self.data, q, self.frame_ids[side], self.pin.LOCAL_WORLD_ALIGNED), dtype=np.float64)
                if J.shape != (6, 29):
                    raise RuntimeError(f"DYNAMIC_PUSH_IK_JACOBIAN_SHAPE:{J.shape}")
                # Pinocchio Motion/Jacobian rows are linear then angular.
                J_pos = J[:3, 15:] - self._skew(offset_w) @ J[3:, 15:]
                blocks.append(np.vstack((J[3:, 15:], J_pos)))
                errors.append(np.concatenate((e_rot, e_pos)))
                self.last_error[side] = {"position_m": float(np.linalg.norm(e_pos)), "orientation_rad": float(np.linalg.norm(e_rot))}
            jacobian = np.vstack(blocks); error = np.concatenate(errors)
            damped = jacobian @ jacobian.T + (3.0e-4 ** 2) * np.eye(jacobian.shape[0], dtype=np.float64)
            delta = jacobian.T @ np.linalg.solve(damped, error)
            delta = np.clip(delta, -0.045, 0.045)
            q[15:] = np.clip(q[15:] + 0.65 * delta, self.arm_lower, self.arm_upper)
        self.last = q[15:].copy()
        return self.last.astype(np.float32)


def v5_gait_bank_frame(index: int) -> dict:
    """Load one verified q0 vx=.3 gait phase, matching the V5 task reset."""

    if not V5_Q0_GAIT_BANK.is_file():
        raise RuntimeError(f"V5_Q0_GAIT_BANK_MISSING:{V5_Q0_GAIT_BANK}")
    with np.load(V5_Q0_GAIT_BANK, allow_pickle=False) as payload:
        required = (
            "state__time_s", "state__q29_official", "state__dq29_official",
            "state__root_pos_w", "state__root_quat_w", "state__root_lin_vel_w", "state__root_ang_vel_w",
        )
        missing = [name for name in required if name not in payload]
        if missing:
            raise RuntimeError(f"V5_Q0_GAIT_BANK_FIELDS_MISSING:{missing}")
        time_s = np.asarray(payload["state__time_s"], dtype=np.float32)
        valid = (time_s >= 5.0) & (time_s <= 9.0)
        if int(valid.sum()) < 32:
            raise RuntimeError("V5_Q0_GAIT_BANK_VALID_WINDOW_TOO_SHORT")
        source_indices = np.flatnonzero(valid)
        selected = int(source_indices[int(index) % len(source_indices)])
        origin = np.asarray(payload["state__root_pos_w"], dtype=np.float32)[source_indices[0], :2]
        return {
            "source_index": selected,
            "time_s": float(time_s[selected]),
            "q29_official": np.asarray(payload["state__q29_official"], dtype=np.float32)[selected].copy(),
            "dq29_official": np.asarray(payload["state__dq29_official"], dtype=np.float32)[selected].copy(),
            "root_pos_w": np.asarray(payload["state__root_pos_w"], dtype=np.float32)[selected].copy(),
            "root_quat_w": np.asarray(payload["state__root_quat_w"], dtype=np.float32)[selected].copy(),
            "root_lin_vel_w": np.asarray(payload["state__root_lin_vel_w"], dtype=np.float32)[selected].copy(),
            "root_ang_vel_w": np.asarray(payload["state__root_ang_vel_w"], dtype=np.float32)[selected].copy(),
            "origin_xy": origin.copy(),
            "path": str(V5_Q0_GAIT_BANK),
            "window_s": [5.0, 9.0],
        }


def build_v5_moe_policy(checkpoint_path: Path, device, torch):
    """Recreate V5's exact hard-routed actors from checkpoint state only."""

    # The recovered FALCON PPO modules import legacy IsaacGym utility names.
    # This existing project shim maps that import surface to the trusted
    # IsaacLab runtime used by both the V5 trainer and this evaluator.
    import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
    from omegaconf import OmegaConf
    from humanoidverse.agents.modules.ppo_modules import PPOActor
    from falcon_g1.stage_a_v5_moe import HardRoutedMoELowerActor, HardRoutedV5UpperActor

    def recovered_actor(path: Path, action_dim: int, init_std: float):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("provenance") != "RECOVERED_DIRECTLY_FROM_FROZEN_OFFICIAL_ONNX":
            raise RuntimeError(f"V5_RECOVERED_ACTOR_PROVENANCE_INVALID:{path}")
        module = OmegaConf.create({
            "input_dim": ["actor_obs"],
            "history_length": {"actor_obs": 5, "critic_obs": 1},
            "output_dim": [int(action_dim)],
            "layer_config": {"type": "MLP", "hidden_dims": [512, 256, 128], "activation": "ELU"},
        })
        actor = PPOActor({"actor_obs": 115}, module, int(action_dim), float(init_std))
        actor.load_state_dict(payload["actor_state_dict"], strict=True)
        return actor

    lower = HardRoutedMoELowerActor(recovered_actor(V5_RECOVERY_ROOT / "lower_actor_recovered.pt", 15, 0.8))
    upper = HardRoutedV5UpperActor(recovered_actor(V5_RECOVERY_ROOT / "upper_actor_recovered.pt", 14, 0.6))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_state = checkpoint.get("actor_model_state_dict", {})
    if set(actor_state) != {"lower_body", "upper_body"}:
        raise RuntimeError("V5_CHECKPOINT_ACTOR_STATE_MISSING")
    lower.load_state_dict(actor_state["lower_body"], strict=True)
    upper_result = upper.load_state_dict(actor_state["upper_body"], strict=False)
    # V5 iter20/50 predate the trainable PUSH upper residual.  Treat only its
    # four zero-initialized parameters as a valid backward-compatible absence;
    # any other state mismatch would invalidate deployment provenance.
    allowed_missing = {
        "push_residual.0.weight", "push_residual.0.bias",
        "push_residual.2.weight", "push_residual.2.bias",
    }
    missing = set(upper_result.missing_keys)
    unexpected = set(upper_result.unexpected_keys)
    if missing - allowed_missing or unexpected:
        raise RuntimeError(
            "V5_EVALUATOR_UPPER_CHECKPOINT_COMPATIBILITY_INVALID:"
            f"missing={sorted(missing)},unexpected={sorted(unexpected)}"
        )
    return lower.to(device).eval(), upper.to(device).eval(), int(checkpoint.get("iter", -1))


def build_v6_joint_policy(checkpoint_path: Path, device, torch):
    """Recreate V6's hard-routed complete lower+upper PUSH pair.

    This is intentionally not an ONNX replacement: it is the existing
    IsaacLab deployment wrapper around immutable exact q0 actors and the V6
    trainable PUSH actors.  The frozen official ONNX stays untouched.
    """

    import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
    from omegaconf import OmegaConf
    from humanoidverse.agents.modules.ppo_modules import PPOActor
    from falcon_g1.stage_a_v5_moe import HardRoutedMoELowerActor
    from falcon_g1.stage_a_v6_joint import HardRoutedV6UpperActor

    def recovered_actor(path: Path, action_dim: int, init_std: float):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("provenance") != "RECOVERED_DIRECTLY_FROM_FROZEN_OFFICIAL_ONNX":
            raise RuntimeError(f"V6_RECOVERED_ACTOR_PROVENANCE_INVALID:{path}")
        module = OmegaConf.create({
            "input_dim": ["actor_obs"],
            "history_length": {"actor_obs": 5, "critic_obs": 1},
            "output_dim": [int(action_dim)],
            "layer_config": {"type": "MLP", "hidden_dims": [512, 256, 128], "activation": "ELU"},
        })
        actor = PPOActor({"actor_obs": 115}, module, int(action_dim), float(init_std))
        actor.load_state_dict(payload["actor_state_dict"], strict=True)
        return actor

    lower = HardRoutedMoELowerActor(recovered_actor(V5_RECOVERY_ROOT / "lower_actor_recovered.pt", 15, 0.8))
    upper = HardRoutedV6UpperActor(recovered_actor(V5_RECOVERY_ROOT / "upper_actor_recovered.pt", 14, 0.6))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_state = checkpoint.get("actor_model_state_dict", {})
    if set(actor_state) != {"lower_body", "upper_body"}:
        raise RuntimeError("V6_CHECKPOINT_ACTOR_STATE_MISSING")
    lower.load_state_dict(actor_state["lower_body"], strict=True)
    upper.load_state_dict(actor_state["upper_body"], strict=True)
    return lower.to(device).eval(), upper.to(device).eval(), int(checkpoint.get("iter", -1))


def build_v6r_joint_policy(checkpoint_path: Path, device, torch):
    """Load V6R's identical hard-routed actor state without a V6 resume.

    V6R deliberately reuses the same complete lower/upper actor containers as
    V6, but its execution contract is 50 Hz for both actors.  Loading is kept
    as a distinct entry point so a V6R report can never silently claim the
    old 100-Hz upper schedule.
    """

    return build_v6_joint_policy(checkpoint_path, device, torch)


def v5_stability_from_robot(robot, contact_sensor, foot_body_indices, foot_contact_indices, torch):
    """The live 11-D V5 stability state, using the same source fields as training."""

    from falcon_g1.stage_a_v5_moe import _quat_wxyz_to_matrix

    data = robot.data
    body_com = data.body_com_pos_w
    masses = data.default_mass.to(device=body_com.device, dtype=body_com.dtype)
    if masses.ndim == 1:
        masses = masses.unsqueeze(0).expand(body_com.shape[0], -1)
    total_mass = masses.sum(dim=1).clamp_min(1.0e-6)
    com = (body_com * masses.unsqueeze(-1)).sum(dim=1) / total_mass.unsqueeze(-1)
    body_vel = getattr(data, "body_com_vel_w", None)
    if body_vel is None:
        body_vel = data.body_lin_vel_w
    if body_vel.shape[-1] != 3:
        body_vel = body_vel[..., :3]
    dcom = (body_vel * masses.unsqueeze(-1)).sum(dim=1) / total_mass.unsqueeze(-1)
    rel = body_com - com[:, None, :]
    cam = torch.sum(torch.cross(rel, masses.unsqueeze(-1) * body_vel, dim=-1), dim=1)
    inertia = getattr(data, "default_inertia", None)
    angular = getattr(data, "body_ang_vel_w", None)
    quat = getattr(data, "body_quat_w", None)
    if inertia is not None and angular is not None and quat is not None:
        inertia = inertia.to(device=body_com.device, dtype=body_com.dtype)
        if inertia.ndim == 3 and inertia.shape[-1] == 9:
            inertia = inertia.reshape(*inertia.shape[:2], 3, 3)
        if angular.shape[-1] != 3:
            angular = angular[..., -3:]
        if tuple(inertia.shape) == (*body_com.shape[:2], 3, 3) and tuple(angular.shape) == tuple(body_com.shape):
            rotation = _quat_wxyz_to_matrix(quat)
            cam = cam + torch.matmul(rotation @ inertia @ rotation.transpose(-1, -2), angular.unsqueeze(-1)).squeeze(-1).sum(dim=1)
    feet_pos = torch.stack([data.body_pos_w[:, index, :3] for index in foot_body_indices], dim=1)
    forces = torch.stack([contact_sensor.data.net_forces_w[:, index, :3] for index in foot_contact_indices], dim=1)
    contact = torch.linalg.vector_norm(forces, dim=-1) > 1.0
    midpoint = feet_pos.mean(dim=1)
    half_width = 0.5 * torch.abs(feet_pos[:, 0, 1] - feet_pos[:, 1, 1])
    support_margin = half_width - torch.abs(com[:, 1] - midpoint[:, 1])
    result = torch.cat((com - midpoint, dcom[:, :2], cam, contact.to(com.dtype), support_margin.unsqueeze(-1)), dim=-1)
    return torch.nan_to_num(result, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-10.0, 10.0), com, dcom, cam


def phase_at(
    time_s: float,
    posture: dict,
    default_upper: np.ndarray,
    command: tuple[float, float, float] = (0.3, 0.0, 0.0),
    stance_only: bool = False,
    waist_ramp_s: float = 0.0,
) -> tuple[str, float, float, float, float, np.ndarray, float]:
    target_upper, target_waist = posture["upper14"], posture["waist_pitch_rad"]
    if stance_only:
        if waist_ramp_s > 0.0:
            target_waist = target_waist * smoothstep(time_s / waist_ramp_s)
        return "STANCE", 0.0, 0.0, 0.0, 0.0, target_upper, target_waist
    command_vx, command_vy, command_wz = (float(value) for value in command)
    if time_s < STAND_S:
        return "DEFAULT_STAND", 0.0, 0.0, 0.0, 0.0, default_upper, 0.0
    if time_s < STAND_S + TRANSITION_S:
        alpha = smoothstep((time_s - STAND_S) / TRANSITION_S)
        return "UPPER_TRANSITION", command_vx, command_vy, command_wz, 1.0, (1.0 - alpha) * default_upper + alpha * target_upper, alpha * target_waist
    if time_s < STAND_S + TRANSITION_S + WALK_S:
        return "WALK", command_vx, command_vy, command_wz, 1.0, target_upper, target_waist
    return "FINAL_STAND", 0.0, 0.0, 0.0, 0.0, target_upper, target_waist


def overlay(image, lines, cv2):
    layer = image.copy()
    cv2.rectangle(layer, (5, 5), (image.shape[1] - 5, 12 + 18 * len(lines)), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.60, image, 0.40, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 24 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--policy-onnx", required=True, type=Path)
    parser.add_argument("--posture-id", required=True, choices=("Q0", "Z074_BETA08", "Z074_BETA06", "Z072_BETA08", "Z072_BETA06"))
    parser.add_argument("--alpha", type=float, default=1.0, help="V2 q0->posture interpolation factor")
    parser.add_argument("--alpha-fk-targets", type=Path, default=None)
    parser.add_argument(
        "--waist-pitch-rad", type=float, default=None,
        help="Override only the waist pitch command/reference; upper14 posture remains the selected posture.",
    )
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--views", default="overview,side,front")
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--stance-only", action="store_true", help="Hold the selected upper target and waist command for the full rollout with zero locomotion command.")
    parser.add_argument(
        "--waist-reference-residual", action="store_true",
        help="Adaptation diagnostic: use waist_command + 0.25 * waist action residual; anchors are not represented by this standalone runner.",
    )
    parser.add_argument(
        "--waist-ramp-s", type=float, default=0.0,
        help="For --stance-only, smoothly ramp the waist reference from zero over this many seconds.",
    )
    parser.add_argument("--zero-upper-residual", action="store_true", help="Diagnostic only: zero the actor's upper 14-D residual action after inference.")
    parser.add_argument("--s2i-qref-json", type=Path, default=None, help="Use the frozen S2I qpush upper14 reference directly; no IK or posture search.")
    parser.add_argument("--s2i-duration-s", type=float, default=10.0, help="Duration for direct S2I no-box video.")
    parser.add_argument("--s2i-alpha-target", type=float, default=1.0, help="S2I diagnostic target alpha; q_ref is smoothstepped from q0 to this value.")
    parser.add_argument("--s2i-transition-s", type=float, default=2.0, help="S2I smoothstep transition duration.")
    parser.add_argument("--s2i-hold-s", type=float, default=2.0, help="S2I hold duration after the smoothstep transition.")
    parser.add_argument("--s2i-staged", action="store_true", help="S2I-B staged minimum-jerk posture-to-walk qualification timeline.")
    parser.add_argument("--s2i-safe-envelope", type=Path, default=None, help="Registered S2H q-target rate/acc envelope for --s2i-staged.")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--record-foot-contact-trace",
        action="store_true",
        help="Diagnostic only: append left/right ankle-roll ContactSensor net forces to telemetry.",
    )
    parser.add_argument(
        "--record-gait-forensic",
        action="store_true",
        help=("Diagnostic only: append the mapped 29-D applied torque and per-joint effort ratio to "
              "the normal physics-step telemetry; it does not alter the policy, PD, mapping, or simulation."),
    )
    parser.add_argument(
        "--record-raw-physx-trace",
        action="store_true",
        help="Diagnostic only: capture per-physics-step PhysX RigidContactView patch buffers and native torque/acceleration tensors.",
    )
    parser.add_argument(
        "--allow-partial-report", action="store_true",
        help="Keep a diagnostic report when a non-forensic rollout falls before WALK; gates must reject it.",
    )
    parser.add_argument(
        "--forensic-target-injection", action="store_true",
        help="Run one forced Z074_BETA08 adaptation target for target-path forensic only.",
    )
    parser.add_argument(
        "--residual-adapter-reference-canary", action="store_true",
        help="Adapter=0 canary: run the frozen actor on neutralized refs and verify direct custom waist/upper PD references.",
    )
    parser.add_argument(
        "--residual-adapter-policy", action="store_true",
        help="Evaluate a combined residual-adapter ONNX with frozen-base cancellation on custom reference channels.",
    )
    parser.add_argument(
        "--v5-diagnostic-mode", choices=("existing_transition", "direct_final_reset"), default=None,
        help=("Stage-A V5 no-training diagnosis: genuine custom 575-D observations, direct upper/waist references, "
              "vx from t=0, and either a q0-to-target transition or a direct full-pose reset."),
    )
    parser.add_argument("--v5-transition-s", type=float, default=2.5)
    parser.add_argument("--v5-duration-s", type=float, default=10.0)
    parser.add_argument(
        "--v5-moe-checkpoint", type=Path, default=None,
        help="Evaluate the V5 hard-routed MoE checkpoint on a direct q0-gait-bank reset; no transition is used.",
    )
    parser.add_argument("--v5-moe-mode", choices=("push", "q0"), default="push")
    parser.add_argument("--v5-dynamic-body-target", action="store_true", help="Keep the accepted physical-palm SE(3) target body-relative with bounded runtime arm DLS.")
    parser.add_argument("--external-force-n", type=float, default=0.0, help="Optional smooth bilateral body-frame -x hand resistance for P5 evaluation.")
    parser.add_argument("--v5-gait-bank-index", type=int, default=400)
    parser.add_argument(
        "--v6-joint-checkpoint", type=Path, default=None,
        help="Evaluate a V6 hard-routed joint lower+upper checkpoint from the same direct q0-gait reset.",
    )
    parser.add_argument("--v6-duration-s", type=float, default=10.0)
    parser.add_argument(
        "--v6r-joint-checkpoint", type=Path, default=None,
        help="Evaluate a V6R 50-Hz/50-Hz hard-routed joint checkpoint from the direct q0-gait reset.",
    )
    parser.add_argument("--v6r-duration-s", type=float, default=10.0)
    parser.add_argument(
        "--deployment-label",
        default=None,
        help="Optional video-overlay provenance label only; it never changes policy routing, physics, or PD targets.",
    )
    args = parser.parse_args()
    if args.external_force_n < 0.0:
        parser.error("--external-force-n must be nonnegative")
    if args.s2i_duration_s <= 0.0:
        parser.error("--s2i-duration-s must be positive")
    if args.s2i_qref_json is not None and not args.s2i_qref_json.is_file():
        parser.error("--s2i-qref-json does not exist")
    if not (0.0 <= args.s2i_alpha_target <= 1.0):
        parser.error("--s2i-alpha-target must be in [0, 1]")
    if args.s2i_transition_s <= 0.0 or args.s2i_hold_s <= 0.0:
        parser.error("S2I transition and hold durations must be positive")
    if args.s2i_staged and (args.s2i_qref_json is None or args.s2i_safe_envelope is None or not args.s2i_safe_envelope.is_file()):
        parser.error("--s2i-staged requires --s2i-qref-json and an existing --s2i-safe-envelope")
    if args.waist_ramp_s < 0.0:
        parser.error("--waist-ramp-s must be nonnegative")
    if not (0.0 <= args.alpha <= 1.0):
        parser.error("--alpha must be in [0, 1]")
    if args.v5_diagnostic_mode is not None:
        if args.posture_id != "Z072_BETA06" or abs(float(args.alpha) - 1.0) > 1.0e-8:
            parser.error("V5 diagnosis requires full Z072_BETA06 and alpha=1")
        if args.v5_transition_s <= 0.0 or args.v5_duration_s <= args.v5_transition_s + 1.0:
            parser.error("V5 duration must exceed its transition by at least 1s")
        if args.residual_adapter_reference_canary or args.residual_adapter_policy or args.stance_only:
            parser.error("V5 diagnosis owns its direct-reference path; incompatible option supplied")
    v5_moe = args.v5_moe_checkpoint is not None
    legacy_v6_joint = args.v6_joint_checkpoint is not None
    v6r_joint = args.v6r_joint_checkpoint is not None
    v6_joint = legacy_v6_joint or v6r_joint
    if sum((bool(v5_moe), bool(legacy_v6_joint), bool(v6r_joint))) > 1:
        parser.error("choose exactly one of --v5-moe-checkpoint, --v6-joint-checkpoint, or --v6r-joint-checkpoint")
    if v5_moe:
        if args.v5_diagnostic_mode is not None or args.residual_adapter_reference_canary or args.residual_adapter_policy:
            parser.error("V5 MoE evaluation has its own hard-routed direct-reset control path")
        if args.stance_only or args.waist_reference_residual or args.zero_upper_residual:
            parser.error("V5 MoE evaluation must preserve its native direct reference/residual semantics")
        if args.v5_dynamic_body_target and args.v5_moe_mode != "push":
            parser.error("dynamic body target requires V5 push route")
        if args.v5_moe_mode == "push" and (args.posture_id != "Z072_BETA06" or abs(float(args.alpha) - 1.0) > 1.0e-8):
            parser.error("V5 push evaluation requires full Z072_BETA06")
        if args.v5_moe_mode == "q0" and args.posture_id != "Q0":
            parser.error("V5 q0 retention evaluation requires posture-id Q0")
        if not args.v5_moe_checkpoint.is_file():
            parser.error("--v5-moe-checkpoint does not exist")
    if v6_joint:
        if args.v5_diagnostic_mode is not None or args.residual_adapter_reference_canary or args.residual_adapter_policy:
            parser.error("V6 joint evaluation has its own hard-routed direct-reset control path")
        if args.stance_only or args.waist_reference_residual or args.zero_upper_residual:
            parser.error("V6 joint evaluation must preserve native direct reference/residual semantics")
        if args.posture_id != "Z072_BETA06" or abs(float(args.alpha) - 1.0) > 1.0e-8:
            parser.error("V6 joint evaluation requires full Z072_BETA06")
        joint_duration_s = float(args.v6r_duration_s) if v6r_joint else float(args.v6_duration_s)
        joint_checkpoint = args.v6r_joint_checkpoint if v6r_joint else args.v6_joint_checkpoint
        if joint_duration_s <= 1.0:
            parser.error("joint duration must exceed 1 second")
        if joint_checkpoint is None or not joint_checkpoint.is_file():
            parser.error("joint checkpoint does not exist")
    else:
        joint_duration_s = None
        joint_checkpoint = None
    run_root, policy_path = args.run_root.resolve(), args.policy_onnx.resolve()
    report_path = run_root / f"{args.label}.json"
    result = {"label": args.label, "status": "FAIL", "stage": "LAUNCHING"}
    writers = {}
    try:
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
        if not policy_path.is_file() or not FROZEN_USD.is_file() or not FRAME_JSON.is_file():
            raise RuntimeError("POLICY_USD_OR_CALIBRATION_MISSING")
        run_root.mkdir(parents=True, exist_ok=True)
        requested_views = tuple(name for name in args.views.split(",") if name)
        if not args.no_video and any(name not in ("overview", "side", "front") for name in requested_views):
            raise RuntimeError("UNKNOWN_CAMERA_VIEW")
        sys.path[:0] = [str(REPO / "src"), str(FALCON)]
        import cv2
        import torch
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=not args.no_video).app
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from falcon_g1.cp1_policy import (
            ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL,
            JOINT_KD, JOINT_KP, OBSERVATION_DIMS, OBSERVATION_ORDER, OBSERVATION_SCALES,
            SINGLE_FRAME_DIM, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
            OnnxReferencePolicy, ObservationHistory, build_frame,
        )
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT

        waist_official_index = OFFICIAL_POLICY_JOINT_ORDER.index("waist_pitch_joint")
        waist_isaac_index = ISAACLAB_JOINT_ORDER.index("waist_pitch_joint")

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        posture = apply_alpha_target(load_posture(args.posture_id), args.alpha, args.alpha_fk_targets)
        if args.s2i_qref_json is not None:
            s2i_q = json.loads(args.s2i_qref_json.resolve().read_text())
            qpush = np.asarray(s2i_q["qpush_upper14"], dtype=np.float32)
            if qpush.shape != (14,) or not np.isfinite(qpush).all():
                raise RuntimeError("S2I_QREF_UPPER14_INVALID")
            posture["upper14"] = qpush.copy()
            posture["upper14_source"] = qpush.astype(np.float64)
            posture["waist_pitch_rad"] = 0.0
            posture["full_q29"] = DEFAULT_JOINT_POS.copy()
            posture["full_q29"][15:] = qpush
            posture["posture_id"] = "S2I_QPUSH"
            posture["source"] = str(args.s2i_qref_json.resolve())
        if args.waist_pitch_rad is not None:
            posture["waist_pitch_rad"] = float(args.waist_pitch_rad)
            posture["waist_pitch_override_rad"] = float(args.waist_pitch_rad)
        s2i_staged_meta = None
        if args.s2i_staged:
            s2i_staged_meta = s2i_staged_transition_duration(
                float(args.s2i_alpha_target) * np.asarray(posture["upper14"], dtype=np.float64),
                args.s2i_safe_envelope,
            )
        total_steps = int(round((
            float(joint_duration_s) if v6_joint else
            float(args.v5_duration_s) if (args.v5_diagnostic_mode is not None or v5_moe) else
            (float(s2i_staged_meta["transition_s"]) + 5.0) if args.s2i_staged else
            (float(args.s2i_transition_s) + float(args.s2i_hold_s)) if args.s2i_qref_json is not None else
            (STAND_S + TRANSITION_S + WALK_S + FINAL_STAND_S)
        ) / DT))
        control_decimation = (4 if v6r_joint else 2) if v6_joint else DECIMATION
        calibration = physical_frame()
        dynamic_push_ik = None
        if args.v5_dynamic_body_target:
            if not v5_moe or posture.get("full_q29") is None:
                raise RuntimeError("DYNAMIC_PUSH_IK_REQUIRES_V5_PUSH_FULL_Q")
            dynamic_push_ik = DynamicBodyRelativePushIK(posture["full_q29"], calibration)
        # Isaac Sim 5.1 reports that GPU contact filtering is unsupported for
        # the static GroundPlane collider.  Raw per-patch contact evidence
        # therefore uses the same PhysX/IsaacLab contract on the CPU backend;
        # ordinary video/telemetry evaluations retain the pinned CUDA path.
        sim_device = "cpu" if args.record_raw_physx_trace else "cuda:0"
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device=sim_device))
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/defaultGroundPlane", ground)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]),
                stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]),
            )
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD), activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial),
            actuators=actuators,
        ))
        all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
        raw_foot_sensors = {}
        if args.record_raw_physx_trace:
            # IsaacLab filtered contact reporting requires one sensor body per
            # view.  The underlying contact_physx_view is PhysX
            # RigidContactView and is queried directly below.
            for side in ("left", "right"):
                raw_foot_sensors[side] = ContactSensor(ContactSensorCfg(
                    prim_path=f"/World/envs/env_0/Robot/{side}_ankle_roll_link",
                    filter_prim_paths_expr=["/World/defaultGroundPlane.*"],
                    max_contact_data_count_per_prim=32,
                    history_length=0,
                ))
        cameras = {}
        positions = {
            "side": ([0.45, 2.8, 1.15], [0.25, 0.0, 0.72]),
            "overview": ([1.9, 2.4, 2.5], [0.25, 0.0, 0.45]),
            "front": ([2.8, 0.0, 1.15], [0.25, 0.0, 0.72]),
        }
        # V6's direct gait-bank reset is intentionally a moving locomotion
        # evaluation, not an in-place pose video.  Keep its visual evidence
        # centered on the real G1 for the entire rollout; this affects only
        # camera transforms, never physics, observations, actions, or PD.
        v6_camera_track_offsets = {
            "side": (np.asarray([0.20, 2.80, 0.40]), np.asarray([0.00, 0.00, 0.00])),
            "overview": (np.asarray([1.35, 2.40, 1.75]), np.asarray([-0.30, 0.00, -0.30])),
            "front": (np.asarray([2.25, 0.00, 0.40]), np.asarray([-0.30, 0.00, -0.03])),
        }
        if not args.no_video:
            for view in requested_views:
                cameras[view] = Camera(CameraCfg(
                    prim_path=f"/World/StageAEval_{view}_Camera", update_period=0.0, height=480, width=640,
                    data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
                        focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0),
                    ),
                ))
        sim.reset(); robot.reset(); all_contacts.reset()
        for sensor in raw_foot_sensors.values():
            sensor.reset()
        for camera in cameras.values():
            camera.reset()
        v5_reset = None
        if v5_moe or v6_joint:
            v5_reset = v5_gait_bank_frame(int(args.v5_gait_bank_index))
            source_q = np.asarray(v5_reset["q29_official"], dtype=np.float32).copy()
            source_dq = np.asarray(v5_reset["dq29_official"], dtype=np.float32).copy()
            if v6_joint or args.v5_moe_mode == "push":
                source_q[waist_official_index] = float(posture["waist_pitch_rad"])
                source_q[15:] = np.asarray(posture["upper14"], dtype=np.float32)
                source_dq[waist_official_index:] = 0.0
            root = robot.data.default_root_state.clone()
            root_xy = np.asarray(v5_reset["root_pos_w"], dtype=np.float32)[:2] - np.asarray(v5_reset["origin_xy"], dtype=np.float32)
            root[:, :3] = torch.as_tensor(
                [[float(root_xy[0]), float(root_xy[1]), float(v5_reset["root_pos_w"][2])]],
                dtype=root.dtype, device=sim.device,
            )
            root[:, 3:7] = torch.as_tensor(v5_reset["root_quat_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
            root[:, 7:10] = torch.as_tensor(v5_reset["root_lin_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
            root[:, 10:13] = torch.as_tensor(v5_reset["root_ang_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
            joint_pos = torch.as_tensor(
                source_q[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_pos.dtype, device=sim.device,
            ).unsqueeze(0)
            joint_vel = torch.as_tensor(
                source_dq[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_vel.dtype, device=sim.device,
            ).unsqueeze(0)
            robot.write_root_pose_to_sim(root[:, :7])
            robot.write_root_velocity_to_sim(root[:, 7:])
            robot.write_joint_state_to_sim(joint_pos, joint_vel)
        elif args.v5_diagnostic_mode == "direct_final_reset":
            # Exact accepted static Stage-A0 q at root=.75, zero velocity.
            # This is only a reset state for the V5 steady-gait diagnosis;
            # it is neither a new posture solve nor a target interpolation.
            root = robot.data.default_root_state.clone()
            root[:, :3] = torch.tensor([[0.0, 0.0, 0.75]], dtype=root.dtype, device=sim.device)
            root[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=root.dtype, device=sim.device)
            root[:, 7:] = 0.0
            source_q = np.asarray(posture["full_q29"], dtype=np.float32)
            if source_q.shape != (29,):
                raise RuntimeError("V5_DIRECT_RESET_FULL_Q29_MISSING")
            joint_pos = torch.as_tensor(
                source_q[np.asarray(OFFICIAL_TO_ISAACLAB)],
                dtype=robot.data.joint_pos.dtype, device=sim.device,
            ).unsqueeze(0)
            robot.write_root_pose_to_sim(root[:, :7])
            robot.write_root_velocity_to_sim(root[:, 7:])
            robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
            raise RuntimeError("TRUSTED_ISAACLAB_ARTICULATION_CONTRACT_FAILED")
        body_names = tuple(robot.body_names)
        raw_physx_contract = None
        raw_contact_records = {side: {name: [] for name in (
            "normal_force_scalar", "contact_points_w", "contact_normals_w", "separation_m",
            "contact_count", "contact_start_indices", "friction_force_w", "friction_points_w",
            "friction_count", "friction_start_indices",
        )} for side in ("left", "right")}
        raw_state_records = {name: [] for name in (
            "time_s", "q29_official", "dq29_official", "joint_acc29_official",
            "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
            "root_lin_acc_w", "root_ang_acc_w", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w", "body_lin_acc_w", "body_ang_acc_w",
            "computed_torque29_official", "applied_torque29_official",
        )}
        if args.record_raw_physx_trace:
            raw_physx_contract = {
                "backend": "IsaacLab ContactSensor.contact_physx_view (omni.physics.tensors RigidContactView)",
                "physics_dt_s": DT,
                "query_dt_s": DT,
                "sensor_filter_semantics": "each ankle-roll rigid body filtered against /World/defaultGroundPlane.*",
                "sensor_body_order": {}, "sensor_paths": {}, "filter_paths": {},
                "sensor_count": {}, "filter_count": {}, "max_contact_data_count": {},
                "buffer_layout": {
                    "contact_data": "force scalar (normal magnitude), point W, normal W, separation; count/start index per sensor-filter pair",
                    "friction_data": "tangential force vector W and point W; count/start index per sensor-filter pair",
                },
                "robot_body_order_isaaclab": list(body_names),
                "robot_joint_order_isaaclab": list(ISAACLAB_JOINT_ORDER),
                "robot_joint_order_official": list(OFFICIAL_POLICY_JOINT_ORDER),
                "mapping_isaaclab_to_official": list(ISAACLAB_TO_OFFICIAL),
                "mapping_official_to_isaaclab": list(OFFICIAL_TO_ISAACLAB),
            }
            for side, sensor in raw_foot_sensors.items():
                view = sensor.contact_physx_view
                raw_physx_contract["sensor_body_order"][side] = list(sensor.body_names)
                raw_physx_contract["sensor_paths"][side] = [str(path) for path in view.sensor_paths]
                raw_physx_contract["filter_paths"][side] = [str(path) for path in view.filter_paths]
                raw_physx_contract["sensor_count"][side] = int(view.sensor_count)
                raw_physx_contract["filter_count"][side] = int(view.filter_count)
                raw_physx_contract["max_contact_data_count"][side] = int(view.max_contact_data_count)
                if int(view.sensor_count) != 1 or int(view.filter_count) < 1:
                    raise RuntimeError(f"RAW_PHYSX_CONTACT_VIEW_CONTRACT_FAILED:{side}:{raw_physx_contract}")
        for view, camera in cameras.items():
            eye, target = positions[view]
            camera.set_world_poses_from_view(torch.tensor([eye], device=sim.device), torch.tensor([target], device=sim.device))
            video_path = run_root / "videos" / f"{args.label}_{view}.mp4"
            video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
            if not writer.isOpened():
                raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{view}")
            writers[view] = (writer, video_path)

        hand_indices = {side: body_names.index(f"{side}_rubber_hand") for side in ("left", "right")}
        pelvis_index = body_names.index("pelvis")
        foot_body_indices = {side: body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")}
        foot_contact_indices = {side: all_contacts.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")}
        policy = OnnxReferencePolicy(policy_path)
        if (policy.input_name, policy.output_name) != ("actor_obs", "action"):
            raise RuntimeError("POLICY_ONNX_IO_CONTRACT_FAILED")
        base_policy = OnnxReferencePolicy(OFFICIAL_ONNX) if args.residual_adapter_policy else None
        if base_policy is not None and (base_policy.input_name, base_policy.output_name) != ("actor_obs", "action"):
            raise RuntimeError("OFFICIAL_BASE_ONNX_IO_CONTRACT_FAILED")
        v5_lower = v5_upper = None
        v5_checkpoint_iteration = None
        if v5_moe:
            v5_lower, v5_upper, v5_checkpoint_iteration = build_v5_moe_policy(
                args.v5_moe_checkpoint.resolve(), sim.device, torch
            )
        else:
            v5_lower = v5_upper = None
            v5_checkpoint_iteration = None
        if v6_joint:
            if joint_checkpoint is None:
                raise RuntimeError("JOINT_CHECKPOINT_MISSING_AFTER_ARGUMENT_AUDIT")
            policy_builder = build_v6r_joint_policy if v6r_joint else build_v6_joint_policy
            v6_lower, v6_upper, v6_checkpoint_iteration = policy_builder(
                joint_checkpoint.resolve(), sim.device, torch
            )
        else:
            v6_lower = v6_upper = None
            v6_checkpoint_iteration = None
        history = ObservationHistory.zeros()
        neutral_history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        last_raw_policy_action = previous_action.copy()
        last_base_neutral_action = previous_action.copy()
        last_adapter_delta = previous_action.copy()
        last_custom_reference_active = False
        target_official = DEFAULT_JOINT_POS.copy()
        target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
        rows, observations, forensic_trace = [], [], []
        fall_reason, initial_root, initial_yaw = None, None, None
        desired_upper_source = np.asarray(posture.get("upper14_source", posture["upper14"]), dtype=np.float64)
        desired_upper_applied = desired_upper_source.astype(np.float32).astype(np.float64)
        desired_waist = float(posture["waist_pitch_rad"])
        last_ref_upper = desired_upper_applied.copy()
        last_waist_command = np.asarray([0.0, 0.0, desired_waist], dtype=np.float64)
        last_actor_obs = history.flatten().copy()
        last_obs_ref_upper = np.zeros(14, dtype=np.float32)
        last_obs_waist = np.zeros(3, dtype=np.float32)
        last_policy_action = previous_action.copy()
        last_pd_target_upper = target_official[15:].astype(np.float64).copy()
        last_pd_target_lower = target_official[:15].astype(np.float64).copy()
        last_waist_pd_target = float(target_official[waist_official_index])
        last_waist_torque = 0.0
        last_external_force_world = {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}
        last_v5_stability = np.zeros(11, dtype=np.float64)
        last_v5_route_push = False
        last_v6_route_push = False
        v6_cached_lower_action = None
        v6_control_tick = 0
        v6_lower_sample_count = 0
        v6_upper_sample_count = 0
        v6_lower_hold_count = 0
        obs_offsets = {}
        cursor = 0
        for name in OBSERVATION_ORDER:
            width = int(OBSERVATION_DIMS[name])
            obs_offsets[name] = (cursor, cursor + width)
            cursor += width
        for step in range(total_steps):
            time_s = step * DT
            if v5_moe:
                if args.v5_moe_mode == "push":
                    phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                        "V5_MOE_PUSH_DIRECT_FINAL_RESET", args.vx, args.vy, args.wz, 1.0,
                        posture["upper14"], desired_waist,
                    )
                else:
                    phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                        "V5_MOE_Q0_DIRECT_GAIT_RESET", args.vx, args.vy, args.wz, 1.0,
                        np.zeros(14, dtype=np.float32), 0.0,
                    )
            elif v6_joint:
                phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                    "V6R_JOINT_PUSH_DIRECT_FINAL_RESET" if v6r_joint else "V6_JOINT_PUSH_DIRECT_FINAL_RESET",
                    args.vx, args.vy, args.wz, 1.0,
                    posture["upper14"], desired_waist,
                )
            elif args.v5_diagnostic_mode == "existing_transition":
                alpha = smoothstep(time_s / float(args.v5_transition_s))
                phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                    "V5_EXISTING_TRANSITION", args.vx, args.vy, args.wz, 1.0,
                    alpha * posture["upper14"], alpha * desired_waist,
                )
            elif args.v5_diagnostic_mode == "direct_final_reset":
                phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                    "V5_DIRECT_FINAL_RESET", args.vx, args.vy, args.wz, 1.0,
                    posture["upper14"], desired_waist,
                )
            elif args.forensic_target_injection:
                forensic_stand = 0.0 if abs(args.vx) + abs(args.vy) + abs(args.wz) <= 1.0e-8 else 1.0
                phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                    "FORENSIC_ADAPTATION", args.vx, args.vy, args.wz, forensic_stand, posture["upper14"], desired_waist
                )
            elif args.s2i_qref_json is not None and args.s2i_staged:
                transition_s = float(s2i_staged_meta["transition_s"])
                if time_s < transition_s:
                    alpha_now = float(args.s2i_alpha_target) * minimum_jerk(time_s / transition_s)
                    phase, vx, vy, wz, stand = "S2I_B_STANCE_TRANSITION", 0.0, 0.0, 0.0, 0.0
                elif time_s < transition_s + 0.5:
                    alpha_now = float(args.s2i_alpha_target)
                    phase, vx, vy, wz, stand = "S2I_B_TARGET_HOLD", 0.0, 0.0, 0.0, 0.0
                elif time_s < transition_s + 1.0:
                    alpha_now = float(args.s2i_alpha_target)
                    phase, vx, vy, wz, stand = "S2I_B_ZERO_VX_WALK_HOLD", 0.0, 0.0, 0.0, 1.0
                elif time_s < transition_s + 2.0:
                    alpha_now = float(args.s2i_alpha_target)
                    phase, vx, vy, wz, stand = "S2I_B_VX_RAMP", args.vx * smoothstep((time_s - transition_s - 1.0) / 1.0), args.vy, args.wz, 1.0
                else:
                    alpha_now = float(args.s2i_alpha_target)
                    phase, vx, vy, wz, stand = "WALK", args.vx, args.vy, args.wz, 1.0
                phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                    phase, vx, vy, wz, stand, alpha_now * posture["upper14"], 0.0
                )
            elif args.s2i_qref_json is not None:
                s2i_progress = smoothstep(time_s / float(args.s2i_transition_s))
                s2i_alpha = float(args.s2i_alpha_target) * s2i_progress
                if time_s >= float(args.s2i_transition_s):
                    s2i_alpha = float(args.s2i_alpha_target)
                phase, vx, vy, wz, stand, upper_ref, waist_ref = (
                    "S2I_SMOOTH_TRANSITION" if time_s < float(args.s2i_transition_s) else "S2I_HOLD",
                    args.vx, args.vy, args.wz, 1.0, s2i_alpha * posture["upper14"], 0.0
                )
            else:
                phase, vx, vy, wz, stand, upper_ref, waist_ref = phase_at(
                    time_s, posture, DEFAULT_JOINT_POS[15:],
                    command=(args.vx, args.vy, args.wz), stance_only=args.stance_only,
                    waist_ramp_s=args.waist_ramp_s,
                )
            if step % control_decimation == 0:
                q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                if dynamic_push_ik is not None:
                    upper_ref = dynamic_push_ik.solve(q_official)
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.asarray([wz], dtype=np.float32),
                    "command_base_height": np.asarray([0.75], dtype=np.float32),
                    "command_lin_vel": np.asarray([vx, vy], dtype=np.float32),
                    "command_stand": np.asarray([stand], dtype=np.float32),
                    "command_waist_dofs": np.asarray([0.0, 0.0, waist_ref], dtype=np.float32),
                    "dof_pos": q_official - DEFAULT_JOINT_POS,
                    "dof_vel": dq_official,
                    "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": np.asarray(upper_ref, dtype=np.float32),
                }
                actor_obs = history.push(build_frame(fields))
                neutral_obs = None
                if args.residual_adapter_reference_canary or args.residual_adapter_policy:
                    neutral_fields = dict(fields)
                    neutral_fields["command_waist_dofs"] = np.zeros(3, dtype=np.float32)
                    neutral_fields["ref_upper_dof_pos"] = np.zeros(14, dtype=np.float32)
                    neutral_obs = neutral_history.push(build_frame(neutral_fields))
                if args.residual_adapter_reference_canary:
                    policy_obs = neutral_obs
                else:
                    policy_obs = actor_obs
                if v5_moe:
                    if v5_lower is None or v5_upper is None:
                        raise RuntimeError("V5_MOE_POLICY_NOT_LOADED")
                    stability_tensor, _, _, _ = v5_stability_from_robot(
                        robot, all_contacts,
                        (foot_body_indices["left"], foot_body_indices["right"]),
                        (foot_contact_indices["left"], foot_contact_indices["right"]),
                        torch,
                    )
                    with torch.no_grad():
                        obs_tensor = torch.as_tensor(actor_obs, dtype=torch.float32, device=sim.device)
                        lower_action = v5_lower.act_inference(obs_tensor, stability_state=stability_tensor)
                        upper_action = v5_upper.act_inference(obs_tensor)
                    raw_policy_action = torch.cat((lower_action, upper_action), dim=-1)[0].detach().cpu().numpy().astype(np.float32)
                    last_v5_stability = stability_tensor[0].detach().cpu().numpy().astype(np.float64)
                    last_v5_route_push = bool(v5_lower._last_route_push[0].item())
                    if args.v5_moe_mode == "push" and not last_v5_route_push:
                        raise RuntimeError("V5_MOE_PUSH_ROUTE_NOT_ACTIVE")
                    if args.v5_moe_mode == "q0" and last_v5_route_push:
                        raise RuntimeError("V5_MOE_Q0_ROUTE_NOT_ACTIVE")
                elif v6_joint:
                    if v6_lower is None or v6_upper is None:
                        raise RuntimeError("V6_JOINT_POLICY_NOT_LOADED")
                    stability_tensor, _, _, _ = v5_stability_from_robot(
                        robot, all_contacts,
                        (foot_body_indices["left"], foot_body_indices["right"]),
                        (foot_contact_indices["left"], foot_contact_indices["right"]),
                        torch,
                    )
                    with torch.no_grad():
                        obs_tensor = torch.as_tensor(actor_obs, dtype=torch.float32, device=sim.device)
                        if v6r_joint:
                            # V6R restores the original FALCON 50-Hz timing:
                            # both policies receive one fresh 575-D history
                            # frame per common 20-ms action tick.
                            v6_cached_lower_action = v6_lower.act_inference(
                                obs_tensor, stability_state=stability_tensor
                            )
                            upper_action = v6_upper.act_inference(obs_tensor)
                            v6_lower_sample_count += 1
                            v6_upper_sample_count += 1
                        else:
                            if v6_control_tick % 2 == 0 or v6_cached_lower_action is None:
                                v6_cached_lower_action = v6_lower.act_inference(
                                    obs_tensor, stability_state=stability_tensor
                                )
                                v6_lower_sample_count += 1
                            else:
                                v6_lower_hold_count += 1
                            upper_action = v6_upper.act_inference(obs_tensor)
                            v6_upper_sample_count += 1
                    raw_policy_action = torch.cat((v6_cached_lower_action, upper_action), dim=-1)[0].detach().cpu().numpy().astype(np.float32)
                    last_v5_stability = stability_tensor[0].detach().cpu().numpy().astype(np.float64)
                    last_v6_route_push = bool(v6_lower._last_route_push[0].item())
                    if not last_v6_route_push:
                        raise RuntimeError("V6_JOINT_PUSH_ROUTE_NOT_ACTIVE")
                    v6_control_tick += 1
                else:
                    raw_policy_action = policy(policy_obs)[0]
                previous_action = raw_policy_action.copy()
                if args.zero_upper_residual:
                    previous_action[15:] = 0.0
                if base_policy is not None:
                    if neutral_obs is None:
                        raise RuntimeError("RESIDUAL_ADAPTER_NEUTRAL_OBSERVATION_MISSING")
                    base_neutral_action = base_policy(neutral_obs)[0]
                    adapter_delta = previous_action - base_neutral_action
                    custom_reference_active = bool(
                        abs(float(fields["command_waist_dofs"][2])) > 1.0e-5
                        or float(np.max(np.abs(fields["ref_upper_dof_pos"]))) > 1.0e-5
                    )
                    # The combined wrapper cancels the frozen base only on
                    # absolute-reference channels. Recover the actual
                    # trainable adapter delta exactly for evidence overlays.
                    if custom_reference_active:
                        adapter_delta[14] = previous_action[14]
                        adapter_delta[15:] = previous_action[15:]
                    last_base_neutral_action = base_neutral_action.astype(np.float64).copy()
                    last_adapter_delta = adapter_delta.astype(np.float64).copy()
                    last_custom_reference_active = custom_reference_active
                else:
                    last_base_neutral_action = np.zeros(29, dtype=np.float64)
                    last_adapter_delta = np.zeros(29, dtype=np.float64)
                    last_custom_reference_active = False
                last_raw_policy_action = raw_policy_action.astype(np.float64).copy()
                observations.append(actor_obs[0].copy())
                # Match the pinned FALCON training contract for every rollout.
                target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                if v5_moe or v6_joint:
                    # Exact V5 direct-reference semantics: lower retains the
                    # FALCON default+residual mapping, while custom waist and
                    # arms are their absolute target reference plus the MoE
                    # residual.  Before upper training this residual is
                    # exactly zero; later V5 checkpoints may apply a small
                    # PUSH-only correction around the same direct reference.
                    target_official[15:] = np.clip(
                        fields["ref_upper_dof_pos"] + ACTION_SCALE * previous_action[15:],
                        JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:],
                    )
                    target_official[waist_official_index] = np.clip(
                        waist_ref + ACTION_SCALE * previous_action[waist_official_index],
                        JOINT_POS_LOWER[waist_official_index], JOINT_POS_UPPER[waist_official_index],
                    )
                elif args.v5_diagnostic_mode is not None:
                    # The V5 diagnosis isolates lower gait response with its
                    # full upper/waist reference held directly.  The frozen
                    # actor receives the genuine custom-reference 575-D obs;
                    # only OOD residual actuation is zeroed at the PD path.
                    target_official[15:] = np.clip(
                        fields["ref_upper_dof_pos"], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:]
                    )
                    target_official[waist_official_index] = np.clip(
                        waist_ref, JOINT_POS_LOWER[waist_official_index], JOINT_POS_UPPER[waist_official_index]
                    )
                elif args.residual_adapter_reference_canary and time_s >= STAND_S:
                    target_official[15:] = np.clip(
                        fields["ref_upper_dof_pos"],
                        JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:],
                    )
                else:
                    target_official[15:] = np.clip(
                        fields["ref_upper_dof_pos"] + ACTION_SCALE * previous_action[15:],
                        JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:],
                    )
                if args.residual_adapter_reference_canary and time_s >= STAND_S:
                    target_official[waist_official_index] = np.clip(
                        waist_ref,
                        JOINT_POS_LOWER[waist_official_index], JOINT_POS_UPPER[waist_official_index],
                    )
                elif args.residual_adapter_policy and time_s >= STAND_S:
                    target_official[waist_official_index] = np.clip(
                        waist_ref + ACTION_SCALE * previous_action[waist_official_index],
                        JOINT_POS_LOWER[waist_official_index], JOINT_POS_UPPER[waist_official_index],
                    )
                elif args.waist_reference_residual:
                    target_official[waist_official_index] = np.clip(
                        waist_ref + ACTION_SCALE * previous_action[waist_official_index],
                        JOINT_POS_LOWER[waist_official_index], JOINT_POS_UPPER[waist_official_index],
                    )
                target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
                last_ref_upper = fields["ref_upper_dof_pos"].astype(np.float64).copy()
                last_waist_command = fields["command_waist_dofs"].astype(np.float64).copy()
                last_actor_obs = actor_obs[0].copy()
                last_frame = actor_obs[0, -SINGLE_FRAME_DIM:]
                ref_start, ref_end = obs_offsets["ref_upper_dof_pos"]
                waist_start, waist_end = obs_offsets["command_waist_dofs"]
                last_obs_ref_upper = last_frame[ref_start:ref_end].copy()
                last_obs_waist = last_frame[waist_start:waist_end].copy()
                last_policy_action = previous_action.astype(np.float64).copy()
                last_pd_target_upper = target_official[15:].astype(np.float64).copy()
                last_pd_target_lower = target_official[:15].astype(np.float64).copy()
                last_waist_pd_target = float(target_official[waist_official_index])
            robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0))
            if args.external_force_n > 0.0:
                force_scale = min(1.0, max(0.0, time_s / 0.5))
                root_rotation = quat_to_rotation_wxyz(robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
                force_body = np.asarray([-float(args.external_force_n) * force_scale, 0.0, 0.0], dtype=np.float64)
                force_world = root_rotation @ force_body
                force_tensor = torch.zeros((1, len(body_names), 3), dtype=torch.float32, device=sim.device)
                force_tensor[0, hand_indices["left"]] = torch.as_tensor(force_world, dtype=torch.float32, device=sim.device)
                force_tensor[0, hand_indices["right"]] = torch.as_tensor(force_world, dtype=torch.float32, device=sim.device)
                robot.set_external_force_and_torque(force_tensor, torch.zeros_like(force_tensor), is_global=True)
                last_external_force_world["left"] = force_world.copy()
                last_external_force_world["right"] = force_world.copy()
            else:
                last_external_force_world["left"].fill(0.0)
                last_external_force_world["right"].fill(0.0)
            robot.write_data_to_sim(); sim.step(render=not args.no_video)
            physics_dt = sim.get_physics_dt(); robot.update(physics_dt); all_contacts.update(physics_dt)
            if args.record_raw_physx_trace:
                # Query immediately after the post-step state update. Keep
                # fixed-size raw buffers plus count/start index arrays so the
                # original PhysX patch layout remains auditable offline.
                for side, sensor in raw_foot_sensors.items():
                    sensor.update(physics_dt)
                    contact_data = sensor.contact_physx_view.get_contact_data(dt=physics_dt)
                    friction_data = sensor.contact_physx_view.get_friction_data(dt=physics_dt)
                    (
                        normal_force_scalar, contact_points_w, contact_normals_w,
                        separation_m, contact_count, contact_start_indices,
                    ) = contact_data
                    (
                        friction_force_w, friction_points_w, friction_count,
                        friction_start_indices,
                    ) = friction_data
                    for name, value in (
                        ("normal_force_scalar", normal_force_scalar),
                        ("contact_points_w", contact_points_w),
                        ("contact_normals_w", contact_normals_w),
                        ("separation_m", separation_m),
                        ("contact_count", contact_count),
                        ("contact_start_indices", contact_start_indices),
                        ("friction_force_w", friction_force_w),
                        ("friction_points_w", friction_points_w),
                        ("friction_count", friction_count),
                        ("friction_start_indices", friction_start_indices),
                    ):
                        raw_contact_records[side][name].append(tensor_numpy(value))
                raw_state_records["time_s"].append(float((step + 1) * DT))
                raw_state_records["q29_official"].append(
                    robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].copy()
                )
                raw_state_records["dq29_official"].append(
                    robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].copy()
                )
                raw_state_records["joint_acc29_official"].append(
                    robot.data.joint_acc[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].copy()
                )
                raw_state_records["root_pos_w"].append(robot.data.root_pos_w[0].detach().cpu().numpy().copy())
                raw_state_records["root_quat_w"].append(robot.data.root_quat_w[0].detach().cpu().numpy().copy())
                raw_state_records["root_lin_vel_w"].append(robot.data.root_lin_vel_w[0].detach().cpu().numpy().copy())
                raw_state_records["root_ang_vel_w"].append(robot.data.root_ang_vel_w[0].detach().cpu().numpy().copy())
                # IsaacLab 5.1 exposes link accelerations through body_acc_w;
                # body index 0 is the articulation root/pelvis in the
                # validated G1 body mapping.
                root_body_acc = robot.data.body_acc_w[0, 0]
                raw_state_records["root_lin_acc_w"].append(root_body_acc[:3].detach().cpu().numpy().copy())
                raw_state_records["root_ang_acc_w"].append(root_body_acc[3:6].detach().cpu().numpy().copy())
                raw_state_records["body_pos_w"].append(robot.data.body_pos_w[0].detach().cpu().numpy().copy())
                raw_state_records["body_quat_w"].append(robot.data.body_quat_w[0].detach().cpu().numpy().copy())
                raw_state_records["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0].detach().cpu().numpy().copy())
                raw_state_records["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0].detach().cpu().numpy().copy())
                raw_state_records["body_lin_acc_w"].append(robot.data.body_lin_acc_w[0].detach().cpu().numpy().copy())
                raw_state_records["body_ang_acc_w"].append(robot.data.body_ang_acc_w[0].detach().cpu().numpy().copy())
                raw_state_records["computed_torque29_official"].append(
                    robot.data.computed_torque[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].copy()
                )
                raw_state_records["applied_torque29_official"].append(
                    robot.data.applied_torque[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].copy()
                )
            for camera in cameras.values():
                camera.update(physics_dt)
            root_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            if (v6_joint or args.s2i_qref_json is not None) and cameras:
                # Apply to the next rendered step.  The one-physics-step lag
                # is negligible at 200 Hz and avoids a camera-only extra
                # render.  It makes the requested side/overview/front MP4s
                # inspectable even when forward tracking overshoots.
                for view, camera in cameras.items():
                    eye_offset, target_offset = v6_camera_track_offsets[view]
                    camera.set_world_poses_from_view(
                        torch.as_tensor((root_pos + eye_offset)[None, :], dtype=torch.float32, device=sim.device),
                        torch.as_tensor((root_pos + target_offset)[None, :], dtype=torch.float32, device=sim.device),
                    )
            roll, pitch, yaw = rpy_wxyz(root_quat)
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            q_now = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float64)
            dq_now = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float64)
            lin = robot.data.root_lin_vel_b[0].detach().cpu().numpy().astype(np.float64)
            ang = robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float64)
            applied_torque_isaac = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
            applied_torque_official = applied_torque_isaac[np.asarray(ISAACLAB_TO_OFFICIAL)]
            last_waist_torque = float(applied_torque_official[waist_official_index])
            palms = {}
            for side in ("left", "right"):
                hand = hand_indices[side]
                rotation = quat_to_rotation_wxyz(body_quat[hand])
                anchor = body_pos[hand] + rotation @ calibration[side]["offset"]
                patch_rotation = rotation @ calibration[side]["rotation"]
                palms[side] = {
                    "xyz_W": anchor,
                    "normal_W": patch_rotation[:, 0],
                    "distal_W": patch_rotation[:, 2],
                    "normal_error_deg": angle_deg(patch_rotation[:, 0], [1.0, 0.0, 0.0]),
                    "distal_error_deg": angle_deg(patch_rotation[:, 2], [0.0, 0.0, -1.0]),
                    "front_of_pelvis_x_m": float(anchor[0] - body_pos[pelvis_index, 0]),
                }
            forces = all_contacts.data.net_forces_w[0].detach().cpu().numpy().astype(np.float64)
            foot_contact_force = {
                side: forces[foot_contact_indices[side]].copy()
                for side in ("left", "right")
            }
            # Exact body-CoM data is preferred. ContactSensor only exposes
            # body net force here, so CoP/support is explicitly a documented
            # foot-center/net-normal-force proxy rather than a patch CoP.
            com = root_pos.copy()
            com_source = "root_proxy_fallback"
            try:
                body_com = getattr(robot.data, "body_com_pos_w", None)
                masses = getattr(robot.data, "default_mass", None)
                if body_com is not None and masses is not None:
                    body_com_np = body_com[0].detach().cpu().numpy().astype(np.float64)
                    masses_np = masses[0].detach().cpu().numpy().astype(np.float64) if masses.ndim == 2 else masses.detach().cpu().numpy().astype(np.float64)
                    if body_com_np.shape[0] == masses_np.shape[0] and float(np.sum(masses_np)) > 1.0e-8:
                        com = np.sum(body_com_np * masses_np[:, None], axis=0) / float(np.sum(masses_np))
                        com_source = "IsaacLab ArticulationData.body_com_pos_w weighted by default_mass"
            except Exception:
                pass
            com_velocity = robot.data.root_lin_vel_w[0].detach().cpu().numpy().astype(np.float64)
            cam = np.zeros(3, dtype=np.float64)
            cam_source = "root_velocity_fallback"
            try:
                body_com_t = robot.data.body_com_pos_w[0]
                masses_t = robot.data.default_mass
                masses_t = masses_t[0] if masses_t.ndim == 2 else masses_t
                mass_np = masses_t.detach().cpu().numpy().astype(np.float64)
                com_np = body_com_t.detach().cpu().numpy().astype(np.float64)
                body_vel_t = getattr(robot.data, "body_com_vel_w", None)
                if body_vel_t is None:
                    body_vel_t = robot.data.body_lin_vel_w
                body_vel_np = body_vel_t[0].detach().cpu().numpy().astype(np.float64)[..., :3]
                if com_np.shape[0] == mass_np.shape[0] == body_vel_np.shape[0] and float(np.sum(mass_np)) > 1.0e-8:
                    com_velocity = np.sum(body_vel_np * mass_np[:, None], axis=0) / float(np.sum(mass_np))
                    cam = np.sum(np.cross(com_np - com[None, :], mass_np[:, None] * body_vel_np), axis=0)
                    inertia_t = getattr(robot.data, "default_inertia", None)
                    angular_t = getattr(robot.data, "body_ang_vel_w", None)
                    quat_t = getattr(robot.data, "body_quat_w", None)
                    if inertia_t is not None and angular_t is not None and quat_t is not None:
                        inertia_np = inertia_t[0].detach().cpu().numpy().astype(np.float64)
                        if inertia_np.ndim == 2 and inertia_np.shape[-1] == 9:
                            inertia_np = inertia_np.reshape(-1, 3, 3)
                        angular_np = angular_t[0].detach().cpu().numpy().astype(np.float64)[..., -3:]
                        quat_np = quat_t[0].detach().cpu().numpy().astype(np.float64)
                        if inertia_np.shape == (com_np.shape[0], 3, 3) and angular_np.shape == com_np.shape:
                            spin = np.asarray([
                                quat_to_rotation_wxyz(quat_np[index]) @ inertia_np[index] @ quat_to_rotation_wxyz(quat_np[index]).T @ angular_np[index]
                                for index in range(com_np.shape[0])
                            ], dtype=np.float64)
                            cam += np.sum(spin, axis=0)
                            cam_source = "IsaacLab ArticulationData COM/mass/velocity + default_inertia/body_ang_vel"
                        else:
                            cam_source = "IsaacLab ArticulationData translational centroidal angular momentum"
                    else:
                        cam_source = "IsaacLab ArticulationData translational centroidal angular momentum"
            except Exception:
                pass
            capture_height = max(float(com[2]), 0.05)
            capture_point = com[:2] + com_velocity[:2] / math.sqrt(9.81 / capture_height)
            foot_positions = np.stack([body_pos[foot_body_indices[side]] for side in ("left", "right")], axis=0)
            body_lin_vel = robot.data.body_lin_vel_w[0].detach().cpu().numpy().astype(np.float64)
            foot_velocities = np.stack([body_lin_vel[foot_body_indices[side]] for side in ("left", "right")], axis=0)
            foot_forces = np.stack([foot_contact_force[side] for side in ("left", "right")], axis=0)
            foot_force_norm = np.linalg.norm(foot_forces, axis=1)
            foot_contact = foot_force_norm > 1.0
            normal_force = np.maximum(foot_forces[:, 2], 0.0)
            midpoint = np.mean(foot_positions, axis=0)
            if float(np.sum(normal_force)) > 1.0e-8:
                cop_proxy = np.sum(foot_positions * normal_force[:, None], axis=0) / float(np.sum(normal_force))
            else:
                cop_proxy = midpoint.copy()
            support_half_width = 0.5 * abs(float(foot_positions[0, 1] - foot_positions[1, 1]))
            support_margin_proxy = support_half_width - abs(float(com[1] - midpoint[1]))
            active_count = max(int(np.count_nonzero(foot_contact)), 1)
            foot_slip = float(np.sum(np.linalg.norm(foot_velocities[:, :2], axis=1) * foot_contact) / active_count)
            com_cop_distance = float(np.linalg.norm(com[:2] - cop_proxy[:2]))
            torque_ratio = np.abs(applied_torque_official) / np.maximum(np.asarray(JOINT_EFFORT_LIMIT, dtype=np.float64), 1.0e-8)
            nonfoot = [
                (str(name), float(np.linalg.norm(forces[index])))
                for index, name in enumerate(all_contacts.body_names)
                if name not in ("left_ankle_roll_link", "right_ankle_roll_link") and float(np.linalg.norm(forces[index])) > 5.0
            ]
            if initial_root is None:
                initial_root, initial_yaw = root_pos.copy(), yaw
            finite = all(np.isfinite(value).all() for value in (root_pos, root_quat, q_now, lin, ang, previous_action))
            if not finite:
                fall_reason = fall_reason or "NONFINITE"
            elif root_pos[2] < 0.55:
                fall_reason = fall_reason or "ROOT_HEIGHT_LOW"
            elif abs(roll) > 0.6 or abs(pitch) > 0.6:
                fall_reason = fall_reason or "ROOT_ORIENTATION_LIMIT"
            upper_error = q_now[15:] - np.asarray(upper_ref, dtype=np.float64)
            row = {
                "time_s": float((step + 1) * DT), "phase": phase,
                "root_x_m": float(root_pos[0]), "root_y_m": float(root_pos[1]), "root_z_m": float(root_pos[2]),
                "root_pos_w_m": root_pos.tolist(), "root_quat_wxyz": root_quat.tolist(),
                "root_roll_rad": float(roll), "root_pitch_rad": float(pitch), "root_yaw_rad": float(yaw),
                "vx_mps": float(lin[0]), "vy_mps": float(lin[1]), "wz_rps": float(ang[2]),
                "root_lin_vel_b_mps": lin.tolist(), "root_ang_vel_b_rps": ang.tolist(),
                "q29_official_rad": q_now.tolist(), "dq29_official_rps": dq_now.tolist(),
                "cmd_vx_mps": float(vx), "cmd_vy_mps": float(vy), "cmd_wz_rps": float(wz),
                "external_force_body_xyz_N": {side: [float(-args.external_force_n * min(1.0, max(0.0, time_s / 0.5))), 0.0, 0.0] for side in ("left", "right")},
                "external_force_world_xyz_N": {side: last_external_force_world[side].tolist() for side in ("left", "right")},
                "upper_target_14d": np.asarray(upper_ref, dtype=float).tolist(),
                "upper_actual_14d": q_now[15:].tolist(), "upper_error_14d": upper_error.tolist(),
                "waist_pitch_actual_rad": float(q_now[waist_official_index]), "waist_pitch_ref_rad": float(waist_ref),
                "waist_pd_target_rad": float(last_waist_pd_target),
                "waist_torque_Nm": last_waist_torque,
                "com_world_m": com.tolist(), "com_velocity_world_mps": com_velocity.tolist(), "com_source": com_source,
                "centroidal_angular_momentum_world_Nms": cam.tolist(), "cam_source": cam_source,
                "capture_point_world_xy_m": capture_point.tolist(),
                "cop_proxy_world_m": cop_proxy.tolist(), "com_cop_xy_distance_m": com_cop_distance,
                "support_margin_proxy_m": float(support_margin_proxy), "foot_slip_mps": foot_slip,
                "foot_contact_state": {"left": bool(foot_contact[0]), "right": bool(foot_contact[1])},
                "foot_normal_force_N": {"left": float(normal_force[0]), "right": float(normal_force[1])},
                "foot_position_w_m": {"left": foot_positions[0].tolist(), "right": foot_positions[1].tolist()},
                "foot_velocity_w_mps": {"left": foot_velocities[0].tolist(), "right": foot_velocities[1].tolist()},
                "foot_net_force_w_N": {"left": foot_forces[0].tolist(), "right": foot_forces[1].tolist()},
                "applied_torque_effort_ratio_mean": float(np.mean(torque_ratio)),
                "applied_torque_effort_ratio_max": float(np.max(torque_ratio)),
                "waist_official_index": int(waist_official_index),
                "waist_isaac_index": int(waist_isaac_index),
                "desired_upper_q_14d": desired_upper_source.tolist() if args.forensic_target_injection else np.asarray(upper_ref, dtype=float).tolist(),
                "actual_ref_upper_dof_pos_14d": last_ref_upper.tolist(),
                "ref_upper_error_14d": (last_ref_upper - desired_upper_applied).tolist() if args.forensic_target_injection else [],
                "desired_waist_pitch_cmd_rad": desired_waist if args.forensic_target_injection else float(waist_ref),
                "actual_waist_pitch_cmd_rad": float(last_waist_command[2]),
                "waist_command_error_rad": float(last_waist_command[2] - desired_waist) if args.forensic_target_injection else float(last_waist_command[2] - waist_ref),
                "policy_action_29d": last_policy_action.tolist(),
                "raw_policy_action_29d": last_raw_policy_action.tolist(),
                "base_neutral_action_29d": last_base_neutral_action.tolist(),
                "adapter_delta_29d": last_adapter_delta.tolist(),
                "adapter_delta_mean_abs": float(np.mean(np.abs(last_adapter_delta))),
                "adapter_delta_max_abs": float(np.max(np.abs(last_adapter_delta))),
                "custom_reference_active": bool(last_custom_reference_active),
                "v5_moe_route_push": bool(last_v5_route_push) if v5_moe else None,
                "v5_stability_state_11d": last_v5_stability.tolist() if v5_moe else [],
                "v6_joint_route_push": bool(last_v6_route_push) if v6_joint else None,
                "v6_stability_state_11d": last_v5_stability.tolist() if v6_joint else [],
                "v6_lower_action_hz": 50 if v6_joint else None,
                "v6_upper_action_hz": 50 if v6r_joint else (100 if v6_joint else None),
                "v6_lower_action_held": bool(v6_joint and not v6r_joint and (v6_control_tick > 0) and ((v6_control_tick - 1) % 2 == 1)) if v6_joint else None,
                "upper_residual_zeroed": bool(args.zero_upper_residual),
                "lower_pd_target_15d": last_pd_target_lower.tolist(),
                "upper_pd_target_14d": last_pd_target_upper.tolist(),
                "pd_target_provenance": (
                    (
                        "V6R hard-routed joint dual-agent: lower+upper fresh 50Hz PUSH residuals; "
                        "custom waist = +6deg reference + 0.25 * lower residual; "
                        "custom upper = Z072_BETA06 reference + 0.25 * full PUSH upper residual; "
                        "both held for four physics steps, clipped then OFFICIAL_TO_ISAACLAB"
                        if v6r_joint else
                        "V6 hard-routed joint dual-agent: lower default_joint_pos + 0.25 * held-or-fresh 50Hz PUSH residual; "
                        "custom waist = +6deg reference + 0.25 * lower residual; "
                        "custom upper = Z072_BETA06 reference + 0.25 * fresh 100Hz full PUSH upper residual; "
                        "clipped then OFFICIAL_TO_ISAACLAB"
                    )
                    if v6_joint else
                    "V5 hard-routed MoE: lower default_joint_pos + 0.25 * PUSH/Q0 expert action; "
                    "custom waist = +6deg reference + 0.25 * lower residual; "
                    "custom upper = Z072_BETA06 reference + 0.25 * PUSH-only upper residual; "
                    "clipped then OFFICIAL_TO_ISAACLAB"
                    if v5_moe else
                    "adapter canary: custom reference - signed residual (-0.25 * neutral official action); "
                    "lower default_joint_pos + 0.25 * action; clipped, then OFFICIAL_TO_ISAACLAB"
                    if args.residual_adapter_reference_canary and time_s >= STAND_S else
                    "official residual mapping: upper ref_upper_dof_pos + 0.25 * upper policy action; "
                    "lower/waist default_joint_pos + 0.25 * policy action; clipped, then OFFICIAL_TO_ISAACLAB"
                ),
                "obs_ref_upper_slice_14d": last_obs_ref_upper.tolist(),
                "obs_command_waist_slice_3d": last_obs_waist.tolist(),
                "physical_palm": {side: clean(value) for side, value in palms.items()},
                "nonfoot_contact_over5N": nonfoot,
                "nonfoot_contact_max_N": float(max((value for _, value in nonfoot), default=0.0)),
                "finite": bool(finite), "fall_reason": fall_reason or "",
            }
            if args.record_foot_contact_trace:
                row["left_foot_net_contact_force_w_N"] = foot_contact_force["left"].tolist()
                row["right_foot_net_contact_force_w_N"] = foot_contact_force["right"].tolist()
            if args.record_gait_forensic:
                # Preserve the native applied torque after the named IsaacLab
                # -> official mapping.  This is deliberately telemetry only:
                # V6S gait analysis must distinguish asymmetric gait from
                # effort saturation without changing the trusted rollout.
                row["applied_torque_29d_Nm"] = applied_torque_official.tolist()
                row["applied_torque_effort_ratio_29d"] = torque_ratio.tolist()
            rows.append(row)
            if args.forensic_target_injection and step % DECIMATION == 0:
                forensic_trace.append({
                    "time_s": float((step + 1) * DT),
                    "desired_upper_q_14d": desired_upper_source.copy(),
                    "actual_ref_upper_dof_pos_14d": last_ref_upper.copy(),
                    "desired_waist_pitch_cmd_rad": desired_waist,
                    "actual_waist_pitch_cmd_rad": float(last_waist_command[2]),
                    "obs_575d": last_actor_obs.copy(),
                    "obs_ref_upper_slice_14d": last_obs_ref_upper.copy(),
                    "obs_command_waist_slice_3d": last_obs_waist.copy(),
                    "policy_action_29d": last_policy_action.copy(),
                    "raw_policy_action_29d": last_raw_policy_action.copy(),
                    "upper_residual_zeroed": bool(args.zero_upper_residual),
                    "upper_pd_target_14d": last_pd_target_upper.copy(),
                    "actual_upper_q_14d": q_now[15:].copy(),
                    "actual_waist_pitch_rad": float(q_now[14]),
                })
            if writers and step % VIDEO_STRIDE == 0:
                if args.forensic_target_injection:
                    ref_error_max = float(np.max(np.abs(last_ref_upper - desired_upper_applied)))
                    lines = [
                        "STAGE_A_TARGET_INJECTION_FORENSIC | OFFICIAL ACTOR | NO TRAINING",
                        f"phase={phase} t={time_s:04.1f}s vx={vx:+.2f} waist_cmd={last_waist_command[2]:+.3f}",
                        f"desired waist={desired_waist:+.3f} actual waist={q_now[14]:+.3f} cmd_err={last_waist_command[2]-desired_waist:+.2e}",
                        f"upper residual zeroed={args.zero_upper_residual} raw/action upper max={np.max(np.abs(last_raw_policy_action[15:])):.3f}/{np.max(np.abs(last_policy_action[15:])):.3f}",
                        f"Z074 ref maxerr={ref_error_max:.2e} PD upper max={np.max(np.abs(last_pd_target_upper)):.3f}",
                        f"palm z L/R={palms['left']['xyz_W'][2]:.3f}/{palms['right']['xyz_W'][2]:.3f}",
                        f"palm n/d L={palms['left']['normal_error_deg']:.1f}/{palms['left']['distal_error_deg']:.1f} R={palms['right']['normal_error_deg']:.1f}/{palms['right']['distal_error_deg']:.1f}",
                        f"CoM-CoP={com_cop_distance:.3f}m support={support_margin_proxy:.3f}m slip={foot_slip:.3f}m/s",
                        f"root z={root_pos[2]:.3f} yaw={yaw:+.2f} fall={fall_reason or 'NO'}",
                    ]
                elif v5_moe:
                    lines = [
                        f"STAGE_A_V5 MoE | {args.v5_moe_mode.upper()} direct q0-gait reset | NO BOX / NO FORCE",
                        f"phase={phase} t={time_s:04.1f}s cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) route={'PUSH' if last_v5_route_push else 'Q0'}",
                        f"waist ref/PD/actual={waist_ref:+.3f}/{last_waist_pd_target:+.3f}/{q_now[waist_official_index]:+.3f} lower |a|={np.mean(np.abs(last_policy_action[:15])):.3f}",
                        f"palm z L/R={palms['left']['xyz_W'][2]:.3f}/{palms['right']['xyz_W'][2]:.3f} n/d L={palms['left']['normal_error_deg']:.1f}/{palms['left']['distal_error_deg']:.1f}",
                        f"CoM=({com[0]:+.2f},{com[1]:+.2f},{com[2]:.2f}) CAMxy=({cam[0]:+.2f},{cam[1]:+.2f}) support={support_margin_proxy:.3f}",
                        f"root=({root_pos[0]:+.2f},{root_pos[1]:+.2f},{root_pos[2]:.3f}) yaw={yaw:+.2f} slip={foot_slip:.3f} fall={fall_reason or 'NO'}",
                    ]
                elif v6_joint:
                    lower_held = bool(not v6r_joint and (v6_control_tick - 1) % 2 == 1)
                    lateral_from_start = 0.0
                    if initial_root is not None and initial_yaw is not None:
                        displacement_xy = root_pos[:2] - initial_root[:2]
                        lateral_from_start = float(
                            -math.sin(initial_yaw) * displacement_xy[0] + math.cos(initial_yaw) * displacement_xy[1]
                        )
                    deployment_label = args.deployment_label or (
                        "STAGE_A_V6R FAITHFUL JOINT DUAL-AGENT | 200Hz PhysX / lower 50Hz / upper 50Hz | NO BOX / NO FORCE"
                        if v6r_joint else
                        "STAGE_A_V6 JOINT DUAL-AGENT | 200Hz PhysX / lower 50Hz / upper 100Hz | NO BOX / NO FORCE"
                    )
                    lines = [
                        deployment_label,
                        f"phase={phase} t={time_s:04.1f}s cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) PUSH route={last_v6_route_push}",
                        f"vx cmd/actual={vx:+.2f}/{lin[0]:+.2f} yaw={yaw:+.2f} lateral(start-heading)={lateral_from_start:+.3f}m",
                        f"waist ref/PD/actual={waist_ref:+.3f}/{last_waist_pd_target:+.3f}/{q_now[waist_official_index]:+.3f} lower={'HOLD' if lower_held else 'NEW'}",
                        f"L/R stance={int(foot_contact[0])}/{int(foot_contact[1])} palm z L/R={palms['left']['xyz_W'][2]:.3f}/{palms['right']['xyz_W'][2]:.3f} n/d L={palms['left']['normal_error_deg']:.1f}/{palms['left']['distal_error_deg']:.1f}",
                        f"upper |q-ref| MAE={np.mean(np.abs(upper_error)):.3f} max={np.max(np.abs(upper_error)):.3f} upper |a|={np.mean(np.abs(last_policy_action[15:])):.3f}",
                        f"CoM=({com[0]:+.2f},{com[1]:+.2f},{com[2]:.2f}) support={support_margin_proxy:.3f} slip={foot_slip:.3f}m/s",
                        f"root=({root_pos[0]:+.2f},{root_pos[1]:+.2f},{root_pos[2]:.3f}) roll/pitch={roll:+.3f}/{pitch:+.3f} fall={fall_reason or 'NO'}",
                    ]
                elif args.residual_adapter_reference_canary or args.residual_adapter_policy:
                    residual_upper = float(np.max(np.abs(last_pd_target_upper - np.asarray(upper_ref, dtype=np.float64))))
                    residual_waist = float(last_waist_pd_target - waist_ref)
                    lines = [
                        f"STAGE_A_RESIDUAL_ADAPTER | alpha={posture.get('alpha', 1.0):.2f} | {'adapter=0' if args.residual_adapter_reference_canary else 'combined policy'} | NO BOX",
                        f"phase={phase} t={time_s:04.1f}s vx={vx:+.2f} {'neutral_base=YES' if args.residual_adapter_reference_canary else 'base-cancel=YES'}",
                        f"desired waist={waist_ref:+.3f} PD/actual={last_waist_pd_target:+.3f}/{q_now[waist_official_index]:+.3f} residual={residual_waist:+.3f}",
                        f"upper ref-PD max={residual_upper:.3f} rad | policy action max={np.max(np.abs(last_raw_policy_action)):.3f}",
                        f"adapter |delta| mean/max={np.mean(np.abs(last_adapter_delta)):.3f}/{np.max(np.abs(last_adapter_delta)):.3f}",
                        f"palm z L/R={palms['left']['xyz_W'][2]:.3f}/{palms['right']['xyz_W'][2]:.3f} nerr={palms['left']['normal_error_deg']:.1f}/{palms['right']['normal_error_deg']:.1f}",
                        f"CoM-CoP={com_cop_distance:.3f}m support={support_margin_proxy:.3f}m slip={foot_slip:.3f}m/s",
                        f"root=({root_pos[0]:+.2f},{root_pos[1]:+.2f},{root_pos[2]:.3f}) yaw={yaw:+.2f} fall={fall_reason or 'NO'}",
                    ]
                else:
                    lines = [
                        f"{args.label} | alpha={posture.get('alpha', 1.0):.2f} | frozen USD/PD | NO BOX / NO CONTACT TASK",
                        f"phase={phase} t={time_s:04.1f}s cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) waist_ref={waist_ref:+.3f}",
                        f"waist target/actual={last_waist_pd_target:+.3f}/{q_now[waist_official_index]:+.3f} ref={waist_ref:+.3f} torque={last_waist_torque:+.1f}Nm",
                        f"waist mapping={'command+residual' if args.waist_reference_residual else 'default+action'} upper_residual_zeroed={args.zero_upper_residual}",
                        f"root=({root_pos[0]:+.2f},{root_pos[1]:+.2f},{root_pos[2]:.3f}) yaw={yaw:+.2f} qerr_max={np.max(np.abs(upper_error)):.3f}",
                        f"palm z L/R={palms['left']['xyz_W'][2]:.3f}/{palms['right']['xyz_W'][2]:.3f} nerr={palms['left']['normal_error_deg']:.1f}/{palms['right']['normal_error_deg']:.1f}",
                        f"palm derr={palms['left']['distal_error_deg']:.1f}/{palms['right']['distal_error_deg']:.1f} nonfoot>5N={row['nonfoot_contact_max_N']:.1f}",
                        f"CoM-CoP={com_cop_distance:.3f}m support={support_margin_proxy:.3f}m slip={foot_slip:.3f}m/s",
                    ]
                for view, (writer, _) in writers.items():
                    image = cv2.cvtColor(cameras[view].data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR)
                    writer.write(overlay(image, lines, cv2))
            if fall_reason and not args.forensic_target_injection:
                break
        for writer, _ in writers.values():
            writer.release()
        writers.clear()
        if not rows:
            raise RuntimeError("EMPTY_ROLLOUT")
        if v5_moe or v6_joint:
            walk = rows
        elif args.v5_diagnostic_mode == "existing_transition":
            walk = [row for row in rows if row["time_s"] >= float(args.v5_transition_s)]
        elif args.v5_diagnostic_mode == "direct_final_reset":
            walk = rows
        elif args.stance_only:
            walk = rows
        elif args.forensic_target_injection:
            walk = rows
        else:
            walk = [row for row in rows if row["phase"] == "WALK"]
        walk_window_valid = bool(walk)
        walk_window_reason = None
        if not walk:
            if not args.allow_partial_report:
                raise RuntimeError("WALK_WINDOW_MISSING")
            # A fall during stand/transition is a valid negative canary
            # observation, but its stand-only metrics must never satisfy a
            # locomotion gate. Keep the rows for forensic diagnosis.
            walk = rows
            walk_window_reason = "FELL_BEFORE_WALK_WINDOW"
        upper_abs = np.abs(np.asarray([row["upper_error_14d"] for row in walk], dtype=np.float64))
        dx = float(walk[-1]["root_x_m"] - walk[0]["root_x_m"])
        dy = float(walk[-1]["root_y_m"] - walk[0]["root_y_m"])
        dyaw = wrap(float(walk[-1]["root_yaw_rad"] - walk[0]["root_yaw_rad"]))
        d_yaw = float(2.0 * RBOX * math.sin(abs(dyaw) / 2.0))
        root_errors = np.asarray([
            math.sqrt((row["vx_mps"] - args.vx) ** 2 + (row["vy_mps"] - args.vy) ** 2 + (row["wz_rps"] - args.wz) ** 2)
            for row in walk
        ], dtype=np.float64)
        palm_summary = {}
        palm_semantics = True
        # The Stage-A final task uses an absolute calibrated world-z target.
        # Do not reuse a static FK value as the reference in this metric.
        palm_target_z_m = 0.72 if posture["posture_id"] == "Z072_BETA06" and abs(float(posture.get("alpha", 1.0)) - 1.0) <= 1.0e-8 else None
        ddrop = 0.0 if palm_target_z_m is not None else None
        for side in ("left", "right"):
            xyz = np.asarray([row["physical_palm"][side]["xyz_W"] for row in walk], dtype=np.float64)
            normal = np.asarray([row["physical_palm"][side]["normal_error_deg"] for row in walk], dtype=np.float64)
            distal = np.asarray([row["physical_palm"][side]["distal_error_deg"] for row in walk], dtype=np.float64)
            front = np.asarray([row["physical_palm"][side]["front_of_pelvis_x_m"] for row in walk], dtype=np.float64)
            palm_summary[side] = {
                "xyz_median_m": np.median(xyz, axis=0), "xyz_min_m": np.min(xyz, axis=0), "xyz_max_m": np.max(xyz, axis=0),
                "z_median_m": float(np.median(xyz[:, 2])), "z_min_m": float(np.min(xyz[:, 2])), "z_max_m": float(np.max(xyz[:, 2])),
                "normal_error_deg": {"median": float(np.median(normal)), "worst": float(np.max(normal))},
                "distal_error_deg": {"median": float(np.median(distal)), "worst": float(np.max(distal))},
                "front_of_pelvis_x_m": {"median": float(np.median(front)), "worst_min": float(np.min(front))},
            }
            palm_semantics = palm_semantics and bool(np.max(normal) <= 10.0 and np.max(distal) <= 10.0 and np.min(front) > 0.0)
            if palm_target_z_m is not None:
                ddrop = max(float(ddrop), float(np.max(np.maximum(palm_target_z_m - xyz[:, 2], 0.0))))
        unexpected_contact = sorted({name for row in rows for name, _ in row["nonfoot_contact_over5N"]})
        stability_summary = {
            "cop_provenance": "foot-center/net-normal-force proxy from ContactSensor body forces; not contact-patch CoP",
            "com_source": walk[-1]["com_source"],
            "com_cop_xy_distance_m": {
                "median": float(np.median([row["com_cop_xy_distance_m"] for row in walk])),
                "max": float(np.max([row["com_cop_xy_distance_m"] for row in walk])),
            },
            "support_margin_proxy_m": {
                "median": float(np.median([row["support_margin_proxy_m"] for row in walk])),
                "min": float(np.min([row["support_margin_proxy_m"] for row in walk])),
            },
            "foot_slip_mps": {
                "mean": float(np.mean([row["foot_slip_mps"] for row in walk])),
                "max": float(np.max([row["foot_slip_mps"] for row in walk])),
            },
            "root_roll_rad": {"median": float(np.median([row["root_roll_rad"] for row in walk])), "max_abs": float(np.max(np.abs([row["root_roll_rad"] for row in walk])))},
            "root_pitch_rad": {"median": float(np.median([row["root_pitch_rad"] for row in walk])), "max_abs": float(np.max(np.abs([row["root_pitch_rad"] for row in walk])))} ,
            "foot_contact_fraction": {
                side: float(np.mean([float(row["foot_contact_state"][side]) for row in walk]))
                for side in ("left", "right")
            },
            "capture_point_world_xy_m": {
                "median": np.median(np.asarray([row["capture_point_world_xy_m"] for row in walk], dtype=np.float64), axis=0),
                "min": np.min(np.asarray([row["capture_point_world_xy_m"] for row in walk], dtype=np.float64), axis=0),
                "max": np.max(np.asarray([row["capture_point_world_xy_m"] for row in walk], dtype=np.float64), axis=0),
            },
            "centroidal_angular_momentum_world_Nms": {
                "source": walk[-1]["cam_source"],
                "median": np.median(np.asarray([row["centroidal_angular_momentum_world_Nms"] for row in walk], dtype=np.float64), axis=0),
                "max_abs": np.max(np.abs(np.asarray([row["centroidal_angular_momentum_world_Nms"] for row in walk], dtype=np.float64)), axis=0),
            },
        }
        foot_positions_walk = np.asarray([
            [row["foot_position_w_m"][side] for side in ("left", "right")] for row in walk
        ], dtype=np.float64)
        root_positions_walk = np.asarray([row["root_pos_w_m"] for row in walk], dtype=np.float64)
        foot_relative_walk = foot_positions_walk - root_positions_walk[:, None, :]
        foot_contacts_walk = np.asarray([
            [row["foot_contact_state"][side] for side in ("left", "right")] for row in walk
        ], dtype=bool)
        window_duration = max(float(walk[-1]["time_s"] - walk[0]["time_s"]), DT)
        touchdown_placements = {}
        step_frequency_hz = {}
        for side_index, side in enumerate(("left", "right")):
            touchdown = foot_contacts_walk[1:, side_index] & ~foot_contacts_walk[:-1, side_index]
            placement = foot_relative_walk[1:, side_index, 0][touchdown]
            touchdown_placements[side] = {
                "count": int(placement.size),
                "x_relative_root_m": placement,
            }
            step_frequency_hz[side] = float(placement.size / window_duration)
        gait_summary = {
            "provenance": "direct measured foot-center/contact-state proxy; not an imposed joint-action teacher loss",
            "window_duration_s": window_duration,
            "foot_relative_to_root_m": {
                side: {
                    "x_median": float(np.median(foot_relative_walk[:, side_index, 0])),
                    "x_min": float(np.min(foot_relative_walk[:, side_index, 0])),
                    "x_max": float(np.max(foot_relative_walk[:, side_index, 0])),
                    "z_median": float(np.median(foot_relative_walk[:, side_index, 2])),
                    "z_max": float(np.max(foot_relative_walk[:, side_index, 2])),
                }
                for side_index, side in enumerate(("left", "right"))
            },
            "touchdown_foot_placement": touchdown_placements,
            "step_frequency_hz": step_frequency_hz,
            "step_length_proxy_m": float(
                max(
                    float(np.ptp(foot_relative_walk[:, 0, 0])),
                    float(np.ptp(foot_relative_walk[:, 1, 0])),
                )
            ),
        }
        torque_summary = {
            "applied_torque_source": "IsaacLab ArticulationData.applied_torque mapped ISAACLAB_TO_OFFICIAL",
            "effort_limit_source": "frozen cp1_runtime_constants.JOINT_EFFORT_LIMIT",
            "effort_ratio_mean": float(np.mean([row["applied_torque_effort_ratio_mean"] for row in walk])),
            "effort_ratio_max": float(np.max([row["applied_torque_effort_ratio_max"] for row in walk])),
        }
        videos = {view: {"path": str(path), "exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else 0} for view, (_, path) in writers.items()}
        # writers is empty after release; derive paths deterministically.
        videos = {} if args.no_video else {
            view: {"path": str(run_root / "videos" / f"{args.label}_{view}.mp4"), "exists": (run_root / "videos" / f"{args.label}_{view}.mp4").is_file(), "bytes": (run_root / "videos" / f"{args.label}_{view}.mp4").stat().st_size if (run_root / "videos" / f"{args.label}_{view}.mp4").is_file() else 0}
            for view in requested_views
        }
        forensic_npz_path = run_root / f"{args.label}_forensic_trace.npz"
        if args.forensic_target_injection:
            if not forensic_trace:
                raise RuntimeError("FORENSIC_TRACE_EMPTY")
            trace_ref = np.asarray([item["actual_ref_upper_dof_pos_14d"] for item in forensic_trace], dtype=np.float64)
            trace_desired = np.asarray([item["desired_upper_q_14d"] for item in forensic_trace], dtype=np.float64)
            trace_waist = np.asarray([item["actual_waist_pitch_cmd_rad"] for item in forensic_trace], dtype=np.float64)
            trace_obs_ref = np.asarray([item["obs_ref_upper_slice_14d"] for item in forensic_trace], dtype=np.float32)
            trace_obs_waist = np.asarray([item["obs_command_waist_slice_3d"] for item in forensic_trace], dtype=np.float32)
            trace_action = np.asarray([item["policy_action_29d"] for item in forensic_trace], dtype=np.float64)
            trace_raw_action = np.asarray([item["raw_policy_action_29d"] for item in forensic_trace], dtype=np.float64)
            trace_pd = np.asarray([item["upper_pd_target_14d"] for item in forensic_trace], dtype=np.float64)
            trace_actual_upper = np.asarray([item["actual_upper_q_14d"] for item in forensic_trace], dtype=np.float64)
            trace_actual_waist = np.asarray([item["actual_waist_pitch_rad"] for item in forensic_trace], dtype=np.float64)
            ref_error = trace_ref - desired_upper_applied[None, :]
            obs_ref_error = trace_obs_ref.astype(np.float64) - desired_upper_applied[None, :]
            waist_error = trace_waist - desired_waist
            obs_waist_error = trace_obs_waist.astype(np.float64) - np.asarray([0.0, 0.0, desired_waist])[None, :]
            max_ref_error = float(np.max(np.abs(ref_error)))
            max_obs_ref_error = float(np.max(np.abs(obs_ref_error)))
            max_waist_error = float(np.max(np.abs(waist_error)))
            max_obs_waist_error = float(np.max(np.abs(obs_waist_error)))
            expected_controls = int(total_steps // DECIMATION)
            target_assertions = {
                "expected_control_steps": expected_controls,
                "observed_control_steps": int(len(forensic_trace)),
                "full_phase_covered": bool(len(forensic_trace) == expected_controls),
                "max_abs_ref_upper_vs_float32_target_rad": max_ref_error,
                "max_abs_obs_ref_slice_vs_float32_target_rad": max_obs_ref_error,
                "max_abs_waist_command_error_rad": max_waist_error,
                "max_abs_obs_waist_slice_error_rad": max_obs_waist_error,
                "tolerance_rad": 2.0e-6,
                "ref_upper_persistent": bool(max_ref_error <= 2.0e-6 and max_obs_ref_error <= 2.0e-6),
                "waist_command_persistent": bool(max_waist_error <= 2.0e-6 and max_obs_waist_error <= 2.0e-6),
            }
            target_assertions["pass"] = bool(
                target_assertions["full_phase_covered"]
                and target_assertions["ref_upper_persistent"]
                and target_assertions["waist_command_persistent"]
            )
            np.savez_compressed(
                forensic_npz_path,
                time_s=np.asarray([item["time_s"] for item in forensic_trace], dtype=np.float64),
                desired_upper_q_14d=trace_desired,
                actual_ref_upper_dof_pos_14d=trace_ref,
                desired_waist_pitch_cmd_rad=np.full(len(forensic_trace), desired_waist, dtype=np.float64),
                actual_waist_pitch_cmd_rad=trace_waist,
                obs_575d=np.asarray([item["obs_575d"] for item in forensic_trace], dtype=np.float32),
                obs_ref_upper_slice_14d=trace_obs_ref,
                obs_command_waist_slice_3d=trace_obs_waist,
                policy_action_29d=trace_action,
                raw_policy_action_29d=trace_raw_action,
                upper_residual_zeroed=np.asarray([item["upper_residual_zeroed"] for item in forensic_trace], dtype=np.bool_),
                upper_pd_target_14d=trace_pd,
                actual_upper_q_14d=trace_actual_upper,
                actual_waist_pitch_rad=trace_actual_waist,
            )
            forensic_summary = {
                "mode": "ONE_ENV_FORCED_ADAPTATION_TARGET",
                "target_phase": "all 11.0 seconds; no reset-only assignment",
                "desired_upper_q_source_full_precision": desired_upper_source,
                "desired_upper_q_float32_value_used_by_frame": desired_upper_applied,
                "desired_waist_pitch_rad": desired_waist,
                "target_assertions": target_assertions,
                "pd_target_provenance": (
                    "official residual mapping: upper ref_upper_dof_pos + 0.25 * upper policy action; "
                    "lower/waist default_joint_pos + 0.25 * policy action; clipped, then named OFFICIAL_TO_ISAACLAB mapping; "
                    "Articulation.set_joint_position_target"
                ),
                "observation_frame_order": list(OBSERVATION_ORDER),
                "observation_slices_last_frame": {
                    name: {"start": int(start), "end": int(end), "scale": float(OBSERVATION_SCALES[name])}
                    for name, (start, end) in obs_offsets.items()
                },
                "trace_npz": str(forensic_npz_path),
            }
            forensic_status = "PASS" if target_assertions["pass"] and len(rows) == total_steps else "FAIL"
        else:
            forensic_summary = {"mode": "DISABLED"}
            forensic_status = None
        waist_actual = np.asarray([row["waist_pitch_actual_rad"] for row in walk], dtype=np.float64)
        waist_command = np.asarray([row["waist_pitch_ref_rad"] for row in walk], dtype=np.float64)
        waist_reference_canary = {"enabled": bool(args.waist_reference_residual and args.stance_only)}
        if waist_reference_canary["enabled"]:
            hold_start_s = max(float(args.waist_ramp_s), 0.0) + 1.0
            hold_rows = [row for row in rows if row["time_s"] >= hold_start_s]
            if not hold_rows:
                raise RuntimeError("WAIST_REFERENCE_HOLD_WINDOW_MISSING")
            hold_actual = np.asarray([row["waist_pitch_actual_rad"] for row in hold_rows], dtype=np.float64)
            hold_command = np.asarray([row["waist_pitch_ref_rad"] for row in hold_rows], dtype=np.float64)
            hold_error = np.abs(hold_actual - hold_command)
            hold_pd = np.asarray([row["waist_pd_target_rad"] for row in hold_rows], dtype=np.float64)
            hold_actions = np.asarray(
                [row["policy_action_29d"][waist_official_index] for row in hold_rows], dtype=np.float64
            )
            waist_reference_canary.update({
                "window_s": {"start": hold_start_s, "end": float(hold_rows[-1]["time_s"]), "rows": len(hold_rows)},
                "command_rad_median": float(np.median(hold_command)),
                "actual_rad_median": float(np.median(hold_actual)),
                "actual_deg_median": float(np.degrees(np.median(hold_actual))),
                "actual_rad_min": float(np.min(hold_actual)),
                "actual_rad_max": float(np.max(hold_actual)),
                "E_waist_pitch_rad": float(np.mean(hold_error)),
                "max_abs_command_error_rad": float(np.max(hold_error)),
                "pd_target_rad_median": float(np.median(hold_pd)),
                "waist_residual_action_median": float(np.median(hold_actions)),
                "waist_residual_contribution_rad_median": float(ACTION_SCALE * np.median(hold_actions)),
                "hold_error_threshold_rad": 0.035,
                "no_fall": bool(fall_reason is None),
                "pass": bool(fall_reason is None and np.mean(hold_error) <= 0.035),
            })
        else:
            waist_reference_canary["pass"] = None
        reference_shift_canary = {"enabled": bool(args.residual_adapter_reference_canary), "pass": None}
        if reference_shift_canary["enabled"]:
            ref_rows = [row for row in rows if row["time_s"] >= STAND_S]
            if not ref_rows:
                raise RuntimeError("RESIDUAL_ADAPTER_REFERENCE_PHASE_MISSING")
            upper_residual = np.asarray(
                [np.asarray(row["upper_pd_target_14d"], dtype=np.float64) - np.asarray(row["upper_target_14d"], dtype=np.float64) for row in ref_rows],
                dtype=np.float64,
            )
            waist_residual = np.asarray(
                [float(row["waist_pd_target_rad"] - row["waist_pitch_ref_rad"]) for row in ref_rows],
                dtype=np.float64,
            )
            actual_waist_error = np.asarray(
                [float(row["waist_pitch_actual_rad"] - row["waist_pitch_ref_rad"]) for row in ref_rows],
                dtype=np.float64,
            )
            target_path_pass = bool(
                len(ref_rows) > 0
                and float(np.max(np.abs(upper_residual))) <= 0.10
                and float(np.max(np.abs(waist_residual))) <= 0.05
            )
            reference_shift_canary.update({
                "phase_window_s": [float(ref_rows[0]["time_s"]), float(ref_rows[-1]["time_s"])],
                "rows": len(ref_rows),
                "upper_pd_minus_reference_max_abs_rad": float(np.max(np.abs(upper_residual))),
                "upper_pd_minus_reference_mae_rad": float(np.mean(np.abs(upper_residual))),
                "waist_pd_minus_reference_max_abs_rad": float(np.max(np.abs(waist_residual))),
                "waist_pd_minus_reference_mae_rad": float(np.mean(np.abs(waist_residual))),
                "actual_waist_error_mae_rad": float(np.mean(np.abs(actual_waist_error))),
                "thresholds": {"upper_pd_max_abs_rad": 0.10, "waist_pd_max_abs_rad": 0.05},
                "target_path_pass": target_path_pass,
                "rollout_stability_pass": bool(fall_reason is None and len(rows) == total_steps),
                "pass": target_path_pass,
            })
        rollout_status = "PASS" if fall_reason is None and len(rows) == total_steps else "FAIL"
        if waist_reference_canary["enabled"]:
            rollout_status = "PASS" if waist_reference_canary["pass"] else "FAIL"
        if reference_shift_canary["enabled"]:
            rollout_status = "PASS" if reference_shift_canary["pass"] else "FAIL"
        summary = {
            "label": args.label,
            "status": (forensic_status if args.forensic_target_injection else rollout_status),
            "policy_onnx": str(policy_path), "policy_onnx_sha256": sha256(policy_path),
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "posture": {**posture, "upper14": posture["upper14"]},
            "control_contract": {
                "actor_obs": 575, "actions": 29, "lower": 15, "upper": 14, "dt": DT, "decimation": control_decimation,
                "s2i_staged": bool(args.s2i_staged),
                "s2i_staged_schedule": s2i_staged_meta,
                "root_height_command_m": 0.75,
                "target_mapping": (
                    (
                        "V6R faithful hard-routed joint dual agent: exact frozen q0 pair / trainable PUSH lower+upper pair; "
                        "both PUSH actions 50Hz (hold 4 physics steps); lower default+0.25*action, "
                        "waist +6deg+0.25*action, upper Z072_BETA06+0.25*action"
                        if v6r_joint else
                        "V6 hard-routed joint dual agent: exact frozen q0 pair / trainable PUSH lower+upper pair; "
                        "PUSH lower 50Hz (hold 4 physics steps), upper 100Hz (hold 2 physics steps); "
                        "lower default+0.25*action, waist +6deg+0.25*action, upper Z072_BETA06+0.25*action"
                    )
                    if v6_joint else
                    "V5 hard-routed MoE: PUSH lower expert from direct q0 vx=.3 gait-bank state; "
                    "lower default+0.25*action, waist +6deg+0.25*action, upper Z072_BETA06+0.25*PUSH-only upper residual"
                    if v5_moe else
                    "V5 diagnosis: genuine custom 575-D observation; lower default + 0.25 * frozen official action; upper/waist direct custom reference (zero residual)"
                    if args.v5_diagnostic_mode is not None else
                    "adapter canary: custom absolute upper/waist reference; lower default + 0.25 * neutral official action"
                    if args.residual_adapter_reference_canary else
                    "combined residual adapter: custom upper/waist reference + 0.25 * effective adapter action; lower default + 0.25 * action"
                    if args.residual_adapter_policy else
                    "adaptation waist: waist_command + 0.25 * waist residual; "
                    "other lower: default + 0.25 * action; upper: ref_upper_dof_pos + 0.25 * action"
                    if args.waist_reference_residual else
                    "official residual upper: ref_upper_dof_pos + 0.25 * upper action; lower/waist default + 0.25 * action"
                ),
                "camera_provenance": (
                    ("S2I direct no-box root-following render camera; camera pose is updated from the simulated root after each physics step" if args.s2i_qref_json is not None else
                     "V6R root-following render camera only; camera pose is updated from the simulated root after each physics step"
                     if v6r_joint else
                     "V6 root-following render camera only; camera pose is updated from the simulated root after each physics step")
                    if v6_joint and not args.no_video else "static camera / no video"
                ),
                "residual_upper_body_action": True,
                "box": False, "external_ee_force": bool(args.external_force_n > 0.0),
                "external_force_body_frame": "body-frame -x on both rubber hands with 0.5s ramp" if args.external_force_n > 0.0 else "none",
                "external_force_per_hand_N": float(args.external_force_n),
                "dynamic_body_relative_target": bool(dynamic_push_ik is not None),
                "timeline_s": (
                    {"v6r_duration_s": float(joint_duration_s), "direct_final_reset": True, "vx_from_episode_start": True}
                    if v6r_joint else
                    {"v6_duration_s": float(joint_duration_s), "direct_final_reset": True, "vx_from_episode_start": True}
                    if v6_joint else
                    {"v5_moe_mode": args.v5_moe_mode, "v5_duration_s": float(args.v5_duration_s), "direct_final_reset": True, "vx_from_episode_start": True}
                    if v5_moe else
                    {"v5_mode": args.v5_diagnostic_mode, "v5_transition_s": float(args.v5_transition_s), "v5_duration_s": float(args.v5_duration_s), "vx_from_episode_start": True}
                    if args.v5_diagnostic_mode is not None else
                    {"default_stand": STAND_S, "upper_transition": TRANSITION_S, "walk": WALK_S, "final_stand": FINAL_STAND_S}
                ),
                "v5_diagnostic_mode": args.v5_diagnostic_mode,
                "v5_moe": bool(v5_moe),
                "v6_joint_dual_agent": bool(v6_joint),
                "v6r_faithful_joint_dual_agent": bool(v6r_joint),
                "forensic_forced_target": bool(args.forensic_target_injection),
                "residual_adapter_reference_canary": bool(args.residual_adapter_reference_canary),
                "residual_adapter_policy": bool(args.residual_adapter_policy),
                "stance_only": bool(args.stance_only),
                "waist_reference_residual": bool(args.waist_reference_residual),
                "waist_ramp_s": float(args.waist_ramp_s),
                "zero_upper_residual": bool(args.zero_upper_residual),
                "record_foot_contact_trace": bool(args.record_foot_contact_trace),
                "record_raw_physx_trace": bool(args.record_raw_physx_trace),
                "command": [float(args.vx), float(args.vy), float(args.wz)],
            },
            "walk_window": {
                "phase": ("V6R_JOINT_PUSH_DIRECT_FINAL_RESET" if v6r_joint else "V6_JOINT_DIRECT_FINAL_RESET") if v6_joint else ("V5_MOE_DIRECT_FINAL_RESET" if v5_moe else ("STANCE" if args.stance_only else ("FORENSIC_ADAPTATION" if args.forensic_target_injection else "WALK"))),
                "t0_s": walk[0]["time_s"], "t1_s": walk[-1]["time_s"], "rows": len(walk),
                "valid": walk_window_valid, "reason": walk_window_reason,
            },
            "forensic_target_injection": forensic_summary,
            "displacement": {"delta_x_m": dx, "delta_y_m": dy, "delta_yaw_rad": dyaw},
            "root_tracking": {
                "mean_vx_mps": float(np.mean([row["vx_mps"] for row in walk])),
                "E_vx": float(np.mean([abs(row["vx_mps"] - args.vx) for row in walk])),
                "E_vy": float(np.mean([abs(row["vy_mps"] - args.vy) for row in walk])),
                "E_wz": float(np.mean([abs(row["wz_rps"] - args.wz) for row in walk])),
                "E_root": float(np.mean(root_errors)),
            },
            "upper_tracking": {"E_q_MAE_rad": float(np.mean(upper_abs)), "E_q_P95_rad": float(np.percentile(upper_abs, 95)), "max_q_error_rad": float(np.max(upper_abs))},
            "waist_tracking": {
                "command_rad_median": float(np.median(waist_command)),
                "actual_rad_median": float(np.median(waist_actual)),
                "actual_rad_min": float(np.min(waist_actual)),
                "actual_rad_max": float(np.max(waist_actual)),
                "E_waist_pitch_rad": float(np.mean(np.abs(waist_actual - waist_command))),
                "pd_target_rad_median": float(np.median([row["waist_pd_target_rad"] for row in walk])),
                "pd_target_rad_min": float(np.min([row["waist_pd_target_rad"] for row in walk])),
                "pd_target_rad_max": float(np.max([row["waist_pd_target_rad"] for row in walk])),
                "torque_Nm_median": float(np.median([row["waist_torque_Nm"] for row in walk])),
                "torque_abs_Nm_max": float(np.max(np.abs([row["waist_torque_Nm"] for row in walk]))),
            },
            "waist_reference_canary": waist_reference_canary,
            "reference_shift_canary": reference_shift_canary,
            "pushing_geometry": {"Lbox_m": LBOX, "Wbox_m": WBOX, "d_yaw_m": d_yaw, "e_push_line_m": float(abs(dy) + d_yaw)},
            "physical_palm": {"calibration": str(FRAME_JSON), "target_world_z_m": palm_target_z_m, "walk": palm_summary, "semantic_valid_existing_10deg_and_front": palm_semantics, "Ddrop_m": ddrop},
            "stability": stability_summary,
            "gait": gait_summary,
            "v5_moe_checkpoint": (
                {
                    "path": str(args.v5_moe_checkpoint.resolve()),
                    "sha256": sha256(args.v5_moe_checkpoint.resolve()),
                    "iteration": v5_checkpoint_iteration,
                    "mode": args.v5_moe_mode,
                    "direct_reset": v5_reset,
                    "route_push_all_control_steps": bool(all(bool(row["v5_moe_route_push"]) == (args.v5_moe_mode == "push") for row in rows)),
                    "upper_residual_max_abs": float(np.max(np.abs(np.asarray([row["policy_action_29d"][15:] for row in rows], dtype=np.float64)))),
                    "stability_state_provenance": "same calibrated 11-D COM/dCOM/CAM/contact/support state as StageAV5MoEPushTask",
                }
                if v5_moe else None
            ),
            "v6_joint_checkpoint": (
                {
                    "path": str(joint_checkpoint.resolve()),
                    "sha256": sha256(joint_checkpoint.resolve()),
                    "iteration": v6_checkpoint_iteration,
                    "direct_reset": v5_reset,
                    "route_push_all_control_steps": bool(all(bool(row["v6_joint_route_push"]) for row in rows)),
                    "timing": {
                        "physics_hz": 200,
                        "upper_action_hz": 50 if v6r_joint else 100,
                        "lower_action_hz": 50,
                        "control_observations": int(len(observations)),
                        "lower_samples": int(v6_lower_sample_count),
                        "lower_holds": int(v6_lower_hold_count),
                        "upper_samples": int(v6_upper_sample_count),
                        "expected_lower_samples": int(len(observations) if v6r_joint else (len(observations) + 1) // 2),
                        "hold_contract_pass": bool(
                            (v6_upper_sample_count == len(observations)
                             and v6_lower_sample_count == len(observations)
                             and v6_lower_hold_count == 0)
                            if v6r_joint else
                            (v6_upper_sample_count == len(observations)
                             and v6_lower_sample_count == (len(observations) + 1) // 2
                             and v6_lower_hold_count == len(observations) // 2)
                        ),
                        "actor_history_frames": 5,
                        "actor_history_span_s": 0.100 if v6r_joint else 0.050,
                    },
                    "upper_full_actor_action_mean_abs": float(np.mean(np.abs(np.asarray([row["policy_action_29d"][15:] for row in rows], dtype=np.float64)))),
                    "stability_state_provenance": "same calibrated 11-D COM/dCOM/CAM/contact/support state as StageAV6JointPushTask",
                    "variant": "V6R_50HZ_50HZ" if v6r_joint else "V6_50HZ_100HZ",
                }
                if v6_joint else None
            ),
            "torque": torque_summary,
            "fall": fall_reason is not None, "fall_reason": fall_reason,
            "unexpected_nonfoot_contact_over5N": {"links": unexpected_contact, "present": bool(unexpected_contact), "threshold_N": 5.0},
            "videos": videos,
            "telemetry_csv": str(run_root / f"{args.label}_telemetry.csv"),
            "actor_obs_npz": str(run_root / f"{args.label}_actor_obs.npz"),
            "physics_steps": len(rows), "control_observations": len(observations),
            "forensic_control_steps": len(forensic_trace) if args.forensic_target_injection else 0,
            "seed": args.seed,
        }
        with (run_root / f"{args.label}_telemetry.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        np.savez_compressed(run_root / f"{args.label}_actor_obs.npz", actor_obs=np.asarray(observations, dtype=np.float32))
        if args.record_raw_physx_trace:
            raw_npz = run_root / f"{args.label}_raw_physx_trace.npz"
            arrays = {}
            for name, values in raw_state_records.items():
                arrays[f"state__{name}"] = np.asarray(values)
            for side in ("left", "right"):
                for name, values in raw_contact_records[side].items():
                    arrays[f"{side}__{name}"] = np.asarray(values)
            np.savez_compressed(raw_npz, **arrays)
            raw_contract_path = run_root / f"{args.label}_raw_physx_contract.json"
            write_json(raw_contract_path, raw_physx_contract)
            summary["raw_physx_trace"] = {
                "npz": str(raw_npz),
                "contract": str(raw_contract_path),
                "physics_steps": int(len(raw_state_records["time_s"])),
                "physics_dt_s": DT,
            }
        write_json(report_path, summary)
        result = summary
    except Exception as exc:
        for writer, _ in writers.values():
            writer.release()
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        write_json(report_path, result)
    print(json.dumps(clean(result), indent=2), flush=True)
    os._exit(0 if result.get("status") == "PASS" else 1)


if __name__ == "__main__":
    main()
