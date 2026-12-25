#!/usr/bin/env python3
"""Stage B0: real rigid-box bilateral physical-palm contact canary.

This is deliberately a small, deployment-only bridge from the completed
Stage-A V6S route to a real PhysX box.  It does *not* train, alter the frozen
official ONNX, attach the hands, or introduce an approach phase.  Both B0
cases reset directly from the accepted q0 gait-bank state to a bilateral
surface-contact configuration.  The box is a dynamic RigidObject with a real
collider and gravity enabled.

The important distinction from the old visual canaries is that the upper
reference is not a fixed 14-D posture.  At every 50-Hz FALCON control tick we
read the actual box transform, reconstruct the two box-frame contact
transforms, and run a warm-started local calibrated physical-palm IK update.
The resulting q_upper_ref is the observation reference and the PD reference.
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
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
FROZEN_STANDOFF_JSON = RUNS / "stage_a0_dynamic_aware_pushing_posture_audit_20260809_061500/frozen_feet_box_standoff.json"
POSTURE_JSON = RUNS / "stage_a0_final_pushing_posture_selection_20260809_063251/stage_a0_final_pushing_posture_selection.json"
PUSH_CHECKPOINT = RUNS / "stage_a_v6s_straight_gait_and_palm_recovery_20260811_131156/checkpoints/v6s_quatfix_joint_05_joint_iter0005.pt"
PUSH_CHECKPOINT_META = PUSH_CHECKPOINT.with_suffix(PUSH_CHECKPOINT.suffix + ".json")

OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DT = 0.005
CONTROL_DECIMATION = 4
CONTROL_HZ = 50
VIDEO_STRIDE = 5
VIDEO_FPS = 40.0
ROLLOUT_S = 10.0
TOTAL_STEPS = int(round(ROLLOUT_S / DT))
ROOT_HEIGHT_COMMAND_M = 0.75
COMMAND = (0.3, 0.0, 0.0)
WAIST_REFERENCE_RAD = math.radians(6.0)
BOX_DIMS_M = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_MASS_KG = 2.0
BOX_FRICTION = 0.15
BOX_PRIM = "/World/envs/env_0/Box"
GROUND_PRIM = "/World/defaultGroundPlane"
CONTACT_LOCAL = {
    "left": np.asarray([-BOX_DIMS_M[0] / 2.0, +0.18, 0.72 - BOX_DIMS_M[2] / 2.0], dtype=np.float64),
    "right": np.asarray([-BOX_DIMS_M[0] / 2.0, -0.18, 0.72 - BOX_DIMS_M[2] / 2.0], dtype=np.float64),
}
CONTACT_FORCE_EPS_N = 0.25
NONPALM_CONTACT_EPS_N = 1.0
FROZEN_STANDOFF_TOL_M = 1.0e-4
# These are deliberately runtime-configurable only for the later B2 worker.
# Defaults preserve the completed B0 evidence exactly.
RESET_STANDOFF_MARGIN_M = 0.0
REQUIRE_FROZEN_STANDOFF = False
CONTACT_PRELOAD_TARGET_N: float | None = None
PRELOAD_OFFSET_LIMIT_M = 0.006
PRELOAD_INTEGRAL_GAIN_M_PER_N_PER_CONTROL = 2.0e-5
# B2 opts into a verified static real-collider warm start.  The historical B0
# q0-gait-bank reset stays unchanged unless the B2 worker explicitly enables
# this contract.
B2_LEGAL_DIRECT_CONTACT_RESET = False
B2_DIRECT_RESET_MAX_POSITION_ERROR_M = 0.005
B2_DIRECT_RESET_MAX_AXIS_ERROR_DEG = 2.0
B2_IK_NOMINAL_REGULARIZATION_SCALE: float | None = None
# B2 contact-geometry resolution may authorize the already audited
# collision-free precontact state.  The following phase is deliberately not
# a locomotion approach: lower/root targets are held at the legal reset while
# only the two physical-palm surface targets advance along the box normal for
# a bounded duration.  The controller matrix begins only after this gate.
B2_PRECONTACT_CONTACT_ACQUISITION = False
B2_PRECONTACT_UPPER_Q: np.ndarray | None = None
B2_PRECONTACT_TARGET_UPPER_Q: np.ndarray | None = None
B2_PRECONTACT_DURATION_S = 0.70
B2_PRECONTACT_GAP_M = 0.0069264362789908974
B2_PRECONTACT_ROOT_TRANSLATION_MAX_M = 0.005
B2_PRECONTACT_CONTACT_FORCE_EPS_N = 0.25
B2_PRECONTACT_VIDEO_ONLY = False
# S2B real-box approach/acquire/sustain mode.  It starts from a lawful finite
# hand-to-box gap and ramps the realtime box-relative IK target to contact.
# No penetration, attach, fixed joint, or ghost object is used.
B2_APPROACH_ACQUIRE = False
B2_APPROACH_INITIAL_GAP_M = 0.08
B2_APPROACH_DURATION_S = 2.00
B2_APPROACH_RESET_HISTORY = True
ROUTE_BOX_VX_MIN_MPS = 0.02
ROUTE_BOX_DX_MIN_M = 0.05
ROUTE_DUAL_CONTACT_FRACTION_MIN = 0.40


# Exact frozen runtime body names from the accepted CP2C real-collider run.
ROBOT_CONTACT_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_rubber_hand",
    "right_rubber_hand",
)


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy()).copy()
    return np.asarray(value).copy()


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def skew(value: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(value, dtype=np.float64)
    return np.asarray(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=np.float64)


def quat_to_rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = unit(np.asarray(quaternion, dtype=np.float64))
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def rpy_wxyz(quaternion: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quaternion)
    return (
        math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))),
        math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)),
    )


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def box_local(point_w: np.ndarray, box_pos_w: np.ndarray, box_quat_wxyz: np.ndarray) -> np.ndarray:
    return quat_to_rotation_wxyz(box_quat_wxyz).T @ (np.asarray(point_w, dtype=np.float64) - box_pos_w)


def box_world(point_b: np.ndarray, box_pos_w: np.ndarray, box_quat_wxyz: np.ndarray) -> np.ndarray:
    return box_pos_w + quat_to_rotation_wxyz(box_quat_wxyz) @ np.asarray(point_b, dtype=np.float64)


def box_signed_distance_local(points_b: np.ndarray) -> np.ndarray:
    """Signed point-to-box distance in the real cuboid's local frame."""

    lower = -BOX_DIMS_M / 2.0
    upper = BOX_DIMS_M / 2.0
    points_b = np.asarray(points_b, dtype=np.float64)
    below = np.maximum(lower[None, :] - points_b, 0.0)
    above = np.maximum(points_b - upper[None, :], 0.0)
    outside = np.linalg.norm(below + above, axis=1)
    inside = np.all((points_b >= lower[None, :]) & (points_b <= upper[None, :]), axis=1)
    signed = outside.copy()
    if np.any(inside):
        signed[inside] = -np.min(
            np.minimum(points_b[inside] - lower[None, :], upper[None, :] - points_b[inside]), axis=1
        )
    return signed


def selected_surface_reference(cp2c, palms: dict, physical_frame: dict) -> dict:
    """Return a true selected physical-surface support point for each hand.

    The point is expressed in the established calibrated palm frame.  It is
    selected from the actual collision-mesh surface, so a rear-face target
    never silently treats a wrist/link origin as a palm contact point.
    """

    result = {}
    for side in ("left", "right"):
        vertices_link = cp2c.surface_vertices(palms[side])
        rotation = np.asarray(physical_frame[side]["rotation"], dtype=np.float64)
        offset = np.asarray(physical_frame[side]["offset"], dtype=np.float64)
        vertices_patch = (vertices_link - offset[None, :]) @ rotation
        forward = float(np.max(vertices_patch[:, 0]))
        # Mesh tessellation can split the same physical support plane by a few
        # microns.  Average only that plane, not an arbitrary palm centroid.
        support = vertices_patch[np.abs(vertices_patch[:, 0] - forward) <= 5.0e-4]
        if len(support) == 0:
            raise RuntimeError(f"PHYSICAL_SURFACE_SUPPORT_EMPTY:{side}")
        result[side] = {
            "support_point_in_calibrated_palm_frame_m": np.mean(support, axis=0),
            "support_plane_forward_extent_m": forward,
            "support_plane_vertex_count": int(len(support)),
            "selected_surface_patch_bounds_m": {"min": vertices_patch.min(axis=0), "max": vertices_patch.max(axis=0)},
            "surface_source": "CP2B calibrated selected collision-mesh palm surface",
        }
    return result


def load_nominal_upper() -> np.ndarray:
    payload = json.loads(POSTURE_JSON.read_text())
    for entry in payload.get("ranked_candidates", []):
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") == "Z072_BETA06":
            value = np.asarray(candidate.get("upper_q_14d"), dtype=np.float64)
            if value.shape == (14,) and np.isfinite(value).all():
                return value
    raise RuntimeError("Z072_BETA06_FULL_PRECISION_UPPER_MISSING")


def load_z072_real_collider_contact_seed() -> dict:
    """Load the accepted, fixed-standoff Z072_BETA06 real-collider seed.

    This is not a new pose search.  It is the already measured static
    real-collider state whose feet-to-box distance met the frozen constraint.
    B2 uses it solely to ensure its direct reset begins at a solvable physical
    palm surface contact rather than at an arbitrary walking-frame yaw.
    """

    payload = json.loads(POSTURE_JSON.read_text())
    for entry in payload.get("ranked_candidates", []):
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") != "Z072_BETA06":
            continue
        measured = entry.get("real_collider_measurement", {})
        q = np.asarray(measured.get("actual_full_q_29d"), dtype=np.float64)
        root = measured.get("root_pose_world", {})
        position = np.asarray(root.get("position_m"), dtype=np.float64)
        rotation = np.asarray(root.get("rotation_wxyz"), dtype=np.float64)
        if q.shape != (29,) or position.shape != (3,) or rotation.shape != (4,):
            raise RuntimeError("B2_Z072_REAL_COLLIDER_CONTACT_SEED_SHAPE_INVALID")
        if not (np.isfinite(q).all() and np.isfinite(position).all() and np.isfinite(rotation).all()):
            raise RuntimeError("B2_Z072_REAL_COLLIDER_CONTACT_SEED_NONFINITE")
        standoff = float(measured.get("d_foot_box_candidate_m", float("nan")))
        if not np.isfinite(standoff) or standoff < frozen_standoff_m():
            raise RuntimeError("B2_Z072_REAL_COLLIDER_CONTACT_SEED_STANDOFF_INVALID")
        return {
            "candidate_id": "Z072_BETA06",
            "source": str(POSTURE_JSON),
            "actual_full_q_29d": q,
            "root_position_m": position,
            "root_rotation_wxyz": rotation,
            "measured_static_standoff_m": standoff,
            "static_palm_provenance": measured.get("physical_palm"),
        }
    raise RuntimeError("B2_Z072_REAL_COLLIDER_CONTACT_SEED_MISSING")


def frozen_standoff_m() -> float:
    payload = json.loads(FROZEN_STANDOFF_JSON.read_text())
    value = float(payload["d_foot_box_current_m"])
    if not np.isfinite(value) or value <= 0.0:
        raise RuntimeError("FROZEN_FEET_BOX_STANDOFF_INVALID")
    return value


class RealtimeCalibratedPalmIK:
    """Warm-started local full-chain physical-palm IK.

    This is intentionally a differential local solver around an existing
    target, not a posture search.  The live lower body and waist are held to
    their actual measured state; only the fourteen arm coordinates are
    updated.  It reuses the full G1 Pinocchio model plus the established CP2B
    calibrated physical-palm frame and selected collision surface.
    """

    def __init__(
        self, pin, cp2c, physical_frame: dict, palms: dict, nominal_upper: np.ndarray, q_lower, q_upper,
        nominal_regularization_scale: float = 1.20,
        position_scale_m: float = 0.010,
        orientation_scale_rad: float = 0.12,
    ):
        self.pin = pin
        self.cp2c = cp2c
        self.model = pin.buildModelFromUrdf(str(URDF))
        if self.model.nq != 29 or self.model.nv != 29:
            raise RuntimeError("FULL_G1_PINOCCHIO_29D_CONTRACT_FAILED")
        self.data = self.model.createData()
        self.physical_frame = physical_frame
        self.palms = palms
        self.nominal_upper = np.asarray(nominal_upper, dtype=np.float64)
        self.q_lower = np.asarray(q_lower, dtype=np.float64)
        self.q_upper = np.asarray(q_upper, dtype=np.float64)
        self.nominal_regularization_scale = float(nominal_regularization_scale)
        self.position_scale_m = float(position_scale_m)
        self.orientation_scale_rad = float(orientation_scale_rad)
        if not np.isfinite(self.nominal_regularization_scale) or self.nominal_regularization_scale <= 0.0:
            raise RuntimeError("REALTIME_IK_NOMINAL_REGULARIZATION_INVALID")
        if not np.isfinite(self.position_scale_m) or self.position_scale_m <= 0.0:
            raise RuntimeError("REALTIME_IK_POSITION_SCALE_INVALID")
        if not np.isfinite(self.orientation_scale_rad) or self.orientation_scale_rad <= 0.0:
            raise RuntimeError("REALTIME_IK_ORIENTATION_SCALE_INVALID")
        if self.nominal_upper.shape != (14,) or self.q_lower.shape != (29,) or self.q_upper.shape != (29,):
            raise RuntimeError("REALTIME_IK_JOINT_LIMIT_SHAPE_INVALID")
        self.surface = selected_surface_reference(cp2c, palms, physical_frame)
        self.hand_frame_ids = {side: self.model.getFrameId(f"{side}_rubber_hand") for side in ("left", "right")}
        if any(value == len(self.model.frames) for value in self.hand_frame_ids.values()):
            raise RuntimeError("REALTIME_IK_HAND_FRAME_MISSING")

    @staticmethod
    def _orientation_error(actual: np.ndarray, desired: np.ndarray) -> np.ndarray:
        # Small-angle world-frame error: rotating ``actual`` by this vector
        # takes it toward ``desired``.  Three frame axes suppress ambiguity
        # when the physical normal and distal are both constrained.
        return 0.5 * sum(np.cross(actual[:, axis], desired[:, axis]) for axis in range(3))

    def targets(
        self,
        box_pos_w: np.ndarray,
        box_quat_wxyz: np.ndarray,
        normal_offset_m=0.0,
        contact_local: dict | None = None,
    ) -> dict:
        rotation_box = quat_to_rotation_wxyz(box_quat_wxyz)
        normal = rotation_box[:, 0]
        distal = -rotation_box[:, 2]
        lateral = unit(np.cross(distal, normal))
        patch_rotation = np.column_stack((normal, lateral, distal))
        if np.linalg.det(patch_rotation) <= 0.0:
            raise RuntimeError("BOX_CONTACT_PATCH_ROTATION_INVALID")
        targets = {}
        for side in ("left", "right"):
            # A nonzero offset is a virtual target only.  Positive offset is
            # along the physical-palm normal, into the rear face; PhysX stays
            # fully collision-enabled and resolves the actual surface contact.
            offset = float(normal_offset_m.get(side, 0.0)) if isinstance(normal_offset_m, dict) else float(normal_offset_m)
            # ``CONTACT_LOCAL`` remains the B0 default.  S1K supplies its
            # already-selected rear interaction template here, which is a
            # target change only: collision geometry and the physical-palm
            # calibration remain identical.
            local_contact = np.asarray(
                CONTACT_LOCAL[side] if contact_local is None else contact_local[side], dtype=np.float64
            ).copy()
            local_contact[0] += offset
            contact_world = box_pos_w + rotation_box @ local_contact
            support = np.asarray(self.surface[side]["support_point_in_calibrated_palm_frame_m"], dtype=np.float64)
            anchor_world = contact_world - patch_rotation @ support
            targets[side] = {
                "box_frame_contact_point_m": local_contact,
                "normal_preload_virtual_offset_m": offset,
                "contact_point_world_m": contact_world,
                "anchor_target_world_m": anchor_world,
                "desired_patch_rotation_world": patch_rotation,
                "desired_normal_world": normal,
                "desired_distal_world": distal,
                "support_point_in_calibrated_palm_frame_m": support,
            }
        return targets

    def state(self, q29: np.ndarray, pelvis_pos_w: np.ndarray, pelvis_quat_wxyz: np.ndarray, targets: dict) -> tuple[dict, np.ndarray]:
        q29 = np.asarray(q29, dtype=np.float64)
        rotation_wb = quat_to_rotation_wxyz(pelvis_quat_wxyz)
        pelvis_pos_w = np.asarray(pelvis_pos_w, dtype=np.float64)
        self.pin.forwardKinematics(self.model, self.data, q29)
        self.pin.computeJointJacobians(self.model, self.data, q29)
        self.pin.updateFramePlacements(self.model, self.data)
        result, jacobians = {}, []
        for side in ("left", "right"):
            hand = self.data.oMf[self.hand_frame_ids[side]]
            local_offset = np.asarray(self.physical_frame[side]["offset"], dtype=np.float64)
            patch_from_link = np.asarray(self.physical_frame[side]["rotation"], dtype=np.float64)
            anchor_b = hand.translation + hand.rotation @ local_offset
            anchor_w = pelvis_pos_w + rotation_wb @ anchor_b
            patch_rotation_w = rotation_wb @ hand.rotation @ patch_from_link
            desired = targets[side]
            position_error = np.asarray(desired["anchor_target_world_m"], dtype=np.float64) - anchor_w
            orientation_error = self._orientation_error(patch_rotation_w, desired["desired_patch_rotation_world"])
            frame_jacobian = self.pin.getFrameJacobian(
                self.model, self.data, self.hand_frame_ids[side], self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            lever_b = hand.rotation @ local_offset
            linear_anchor_b = frame_jacobian[:3, :] - skew(lever_b) @ frame_jacobian[3:, :]
            angular_b = frame_jacobian[3:, :]
            jacobians.append(np.vstack((rotation_wb @ linear_anchor_b[:, 15:], rotation_wb @ angular_b[:, 15:])))
            support_world = anchor_w + patch_rotation_w @ np.asarray(
                self.surface[side]["support_point_in_calibrated_palm_frame_m"], dtype=np.float64
            )
            result[side] = {
                "anchor_world_m": anchor_w,
                "support_world_m": support_world,
                "patch_rotation_world": patch_rotation_w,
                "normal_world": patch_rotation_w[:, 0],
                "distal_world": patch_rotation_w[:, 2],
                "position_error_world_m": position_error,
                "position_error_norm_m": float(np.linalg.norm(position_error)),
                "orientation_error_axis_rad_proxy": orientation_error,
                "normal_error_deg": angle_deg(patch_rotation_w[:, 0], desired["desired_normal_world"]),
                "distal_error_deg": angle_deg(patch_rotation_w[:, 2], desired["desired_distal_world"]),
                "desired": desired,
            }
        return result, np.vstack(jacobians)

    def solve(
        self,
        q_actual: np.ndarray,
        pelvis_pos_w: np.ndarray,
        pelvis_quat_wxyz: np.ndarray,
        box_pos_w: np.ndarray,
        box_quat_wxyz: np.ndarray,
        previous_upper: np.ndarray,
        iterations: int,
        normal_offset_m=0.0,
        contact_local: dict | None = None,
    ) -> dict:
        targets = self.targets(
            box_pos_w,
            box_quat_wxyz,
            normal_offset_m=normal_offset_m,
            contact_local=contact_local,
        )
        q_work = np.asarray(q_actual, dtype=np.float64).copy()
        q_work[15:] = np.asarray(previous_upper, dtype=np.float64)
        q_work = np.clip(q_work, self.q_lower, self.q_upper)
        position_scale = self.position_scale_m
        orientation_scale = self.orientation_scale_rad
        weak_nominal_scale = self.nominal_regularization_scale
        last_error = None
        for _ in range(max(1, int(iterations))):
            state, jacobian = self.state(q_work, pelvis_pos_w, pelvis_quat_wxyz, targets)
            residual, scaled_jacobian = [], []
            for side_index, side in enumerate(("left", "right")):
                residual.extend(np.asarray(state[side]["position_error_world_m"], dtype=np.float64) / position_scale)
                residual.extend(np.asarray(state[side]["orientation_error_axis_rad_proxy"], dtype=np.float64) / orientation_scale)
                start = 6 * side_index
                scaled_jacobian.append(np.vstack((jacobian[start:start + 3] / position_scale, jacobian[start + 3:start + 6] / orientation_scale)))
            # Z072_BETA06 is only an initialization/weak regularizer, never a
            # substitute for the real box-frame palm target.
            residual.extend((self.nominal_upper - q_work[15:]) / weak_nominal_scale)
            scaled_jacobian.append(np.eye(14, dtype=np.float64) / weak_nominal_scale)
            matrix = np.vstack(scaled_jacobian)
            vector = np.asarray(residual, dtype=np.float64)
            damping = 0.08
            delta = matrix.T @ np.linalg.solve(matrix @ matrix.T + damping * np.eye(matrix.shape[0]), vector)
            q_work[15:] += np.clip(delta, -0.10, 0.10)
            q_work[15:] = np.clip(q_work[15:], self.q_lower[15:], self.q_upper[15:])
            last_error = float(np.linalg.norm(vector))
            if float(np.linalg.norm(delta)) < 2.0e-5:
                break
        state, _ = self.state(q_work, pelvis_pos_w, pelvis_quat_wxyz, targets)
        return {
            "q_upper_ref": q_work[15:].copy(),
            "targets": targets,
            "state": state,
            "iterations_requested": int(iterations),
            "residual_l2_scaled": last_error,
            "max_position_error_m": float(max(state[side]["position_error_norm_m"] for side in ("left", "right"))),
            "max_axis_error_deg": float(max(
                state[side][axis]
                for side in ("left", "right")
                for axis in ("normal_error_deg", "distal_error_deg")
            )),
        }


def collision_groups(cp2c, body_names: tuple[str, ...]) -> list[dict]:
    return cp2c.load_collision_shapes(body_names)


def group_name(link: str) -> str:
    value = link.lower()
    if "rubber_hand" in value or "finger" in value or "hand" in value:
        return "physical_palm_hand"
    if "wrist" in value or "elbow" in value or "forearm" in value:
        return "wrist_forearm_elbow"
    if "knee" in value:
        return "knee"
    if "ankle" in value or "shin" in value or "lower_leg" in value:
        return "shin"
    if "hip" in value or "thigh" in value or "upper_leg" in value:
        return "thigh"
    if "pelvis" in value:
        return "pelvis"
    if "torso" in value or "waist" in value or "head" in value:
        return "torso"
    return "other"


def update_minimum(records: dict, group: str, link: str, distance: float, time_s: float) -> None:
    item = records.get(group)
    if item is None or float(distance) < float(item["signed_distance_m"]):
        records[group] = {"signed_distance_m": float(distance), "link": str(link), "time_s": float(time_s)}


def dynamic_link_clearance(
    shapes: list[dict], body_pos: np.ndarray, body_quat: np.ndarray, box_pos: np.ndarray, box_quat: np.ndarray, time_s: float, records: dict
) -> None:
    rotation_box = quat_to_rotation_wxyz(box_quat)
    for shape in shapes:
        # The extracted shape points are collision geometry, not visual mesh
        # vertices.  Transform them to current box coordinates before testing
        # the actual oriented rigid cuboid.
        rotation_link = quat_to_rotation_wxyz(body_quat[shape["body_index"]])
        points_w = np.asarray(shape["local_points"], dtype=np.float64) @ rotation_link.T + body_pos[shape["body_index"]]
        points_b = (points_w - box_pos[None, :]) @ rotation_box
        distance = float(np.min(box_signed_distance_local(points_b)))
        update_minimum(records, group_name(shape["link_name"]), shape["link_name"], distance, time_s)


def contact_patch_payload(sensor, filter_names: tuple[str, ...], dt: float) -> tuple[dict, dict]:
    """Read raw PhysX RigidContactView patches and preserve its raw layout."""

    contact_data = sensor.contact_physx_view.get_contact_data(dt=dt)
    friction_data = sensor.contact_physx_view.get_friction_data(dt=dt)
    (
        normal_force_scalar,
        contact_points_w,
        contact_normals_w,
        separation_m,
        contact_count,
        contact_start_indices,
    ) = contact_data
    friction_force_w, friction_points_w, friction_count, friction_start_indices = friction_data
    raw = {
        "normal_force_scalar": tensor_numpy(normal_force_scalar),
        "contact_points_w": tensor_numpy(contact_points_w),
        "contact_normals_w": tensor_numpy(contact_normals_w),
        "separation_m": tensor_numpy(separation_m),
        "contact_count": tensor_numpy(contact_count),
        "contact_start_indices": tensor_numpy(contact_start_indices),
        "friction_force_w": tensor_numpy(friction_force_w),
        "friction_points_w": tensor_numpy(friction_points_w),
        "friction_count": tensor_numpy(friction_count),
        "friction_start_indices": tensor_numpy(friction_start_indices),
    }
    count = np.asarray(raw["contact_count"]).reshape(-1)
    starts = np.asarray(raw["contact_start_indices"]).reshape(-1)
    fcount = np.asarray(raw["friction_count"]).reshape(-1)
    fstarts = np.asarray(raw["friction_start_indices"]).reshape(-1)
    normal = np.asarray(raw["normal_force_scalar"], dtype=np.float64).reshape(-1)
    points = np.asarray(raw["contact_points_w"], dtype=np.float64).reshape(-1, 3)
    normals = np.asarray(raw["contact_normals_w"], dtype=np.float64).reshape(-1, 3)
    separation = np.asarray(raw["separation_m"], dtype=np.float64).reshape(-1)
    friction = np.asarray(raw["friction_force_w"], dtype=np.float64).reshape(-1, 3)
    friction_points = np.asarray(raw["friction_points_w"], dtype=np.float64).reshape(-1, 3)
    parsed = {}
    for index, name in enumerate(filter_names):
        n = int(count[index]) if index < len(count) else 0
        start = int(starts[index]) if index < len(starts) else -1
        if n > 0 and start >= 0:
            indices = slice(start, start + n)
            contact_points = points[indices].copy()
            contact_normals = normals[indices].copy()
            contact_force = np.abs(normal[indices]).copy()
            contact_sep = separation[indices].copy()
        else:
            contact_points = np.zeros((0, 3), dtype=np.float64)
            contact_normals = np.zeros((0, 3), dtype=np.float64)
            contact_force = np.zeros(0, dtype=np.float64)
            contact_sep = np.zeros(0, dtype=np.float64)
        fn = int(fcount[index]) if index < len(fcount) else 0
        fstart = int(fstarts[index]) if index < len(fstarts) else -1
        friction_vectors = friction[slice(fstart, fstart + fn)].copy() if fn > 0 and fstart >= 0 else np.zeros((0, 3), dtype=np.float64)
        friction_pts = friction_points[slice(fstart, fstart + fn)].copy() if fn > 0 and fstart >= 0 else np.zeros((0, 3), dtype=np.float64)
        parsed[name] = {
            "contact_point_count": int(n),
            "normal_force_N": float(np.sum(contact_force)),
            "normal_force_samples_N": contact_force,
            "contact_points_world_m": contact_points,
            "contact_normals_world": contact_normals,
            "separation_m": contact_sep,
            "friction_force_world_N": friction_vectors,
            "friction_points_world_m": friction_pts,
            "tangential_force_N": float(np.sum(np.linalg.norm(friction_vectors, axis=1))) if len(friction_vectors) else 0.0,
        }
    return parsed, raw


def validate_box_contact_view(sensor, expected_filter_names: tuple[str, ...]) -> dict:
    view = sensor.contact_physx_view
    record = {
        "backend": "IsaacLab ContactSensor.contact_physx_view / PhysX RigidContactView",
        "sensor_paths": [str(path) for path in view.sensor_paths],
        "filter_paths": [str(path) for path in view.filter_paths],
        "sensor_count": int(view.sensor_count),
        "filter_count": int(view.filter_count),
        "max_contact_data_count": int(view.max_contact_data_count),
        "body_names": list(sensor.body_names),
        "filter_index_to_robot_link": list(expected_filter_names),
    }
    record["exact_pair_contract_pass"] = bool(
        record["sensor_count"] == 1
        and record["filter_count"] == len(expected_filter_names)
        and tuple(sensor.body_names) == ("Box",)
    )
    if not record["exact_pair_contract_pass"]:
        raise RuntimeError(f"B0_BOX_ROBOT_RIGIDCONTACTVIEW_CONTRACT_FAILED:{record}")
    return record


def force_matrix_pairs(sensor, time_s: float) -> dict:
    matrix = sensor.data.force_matrix_w
    if matrix is None:
        raise RuntimeError("B0_BOX_ROBOT_FORCE_MATRIX_MISSING")
    values = tensor_numpy(matrix)[0, 0].astype(np.float64)
    if values.shape != (len(ROBOT_CONTACT_BODY_NAMES), 3):
        raise RuntimeError(f"B0_BOX_ROBOT_FORCE_MATRIX_SHAPE_INVALID:{values.shape}")
    return {
        link: {
            "force_vector_world_N": values[index],
            "force_norm_N": float(np.linalg.norm(values[index])),
            "time_s": float(time_s),
            "pair": f"{BOX_PRIM}<->/World/envs/env_0/Robot/{link}",
        }
        for index, link in enumerate(ROBOT_CONTACT_BODY_NAMES)
    }


def make_box_contract(stage, UsdPhysics, PhysxSchema) -> dict:
    box = stage.GetPrimAtPath(BOX_PRIM)
    collider = stage.GetPrimAtPath(BOX_PRIM + "/geometry/mesh")
    if not box.IsValid() or not collider.IsValid():
        raise RuntimeError("B0_BOX_OR_COLLIDER_PRIM_MISSING")
    rigid = UsdPhysics.RigidBodyAPI.Get(stage, box.GetPath())
    collision = UsdPhysics.CollisionAPI.Get(stage, collider.GetPath())
    def present(prim, api):
        return bool(prim and prim.IsValid() and prim.HasAPI(api))
    def value(api, name):
        try:
            attribute = getattr(api, name)()
            return attribute.Get() if attribute and attribute.HasValue() else None
        except Exception:
            return None
    return {
        "type": "IsaacLab RigidObjectCfg + sim_utils.CuboidCfg",
        "box_prim": BOX_PRIM,
        "collider_prim": str(collider.GetPath()),
        "dimensions_m": BOX_DIMS_M,
        "mass_kg": BOX_MASS_KG,
        "friction": {"static": BOX_FRICTION, "dynamic": BOX_FRICTION, "combine": "average"},
        "collision_enabled_config": True,
        "collision_api_present": present(collider, UsdPhysics.CollisionAPI),
        "collider_contact_enabled_runtime": value(collision, "GetCollisionEnabledAttr"),
        "rigid_body_enabled_config": True,
        "rigid_body_schema_present": present(box, UsdPhysics.RigidBodyAPI),
        "physx_rigid_body_schema_present": present(box, PhysxSchema.PhysxRigidBodyAPI),
        "kinematic_enabled_config": False,
        "kinematic_enabled_runtime": value(rigid, "GetKinematicEnabledAttr"),
        "disable_gravity_config": False,
        "disable_gravity_runtime": value(rigid, "GetDisableGravityAttr"),
        "real_dynamic_box": True,
        "ghost_box_used": False,
        "attach_used": False,
        "required_physics_contract": {
            "collision_enabled_yes": bool(present(collider, UsdPhysics.CollisionAPI)),
            "dynamic_rigid_schema_yes": bool(present(box, UsdPhysics.RigidBodyAPI) and present(box, PhysxSchema.PhysxRigidBodyAPI)),
            "kinematic_disabled_yes": value(rigid, "GetKinematicEnabledAttr") is False,
            "visual_only_ghost_not_used": True,
        },
    }


def add_markers(stage, Gf, UsdGeom) -> list[str]:
    """Visual-only target markers; the Cuboid RigidObject is the collider."""

    paths = []
    def cube(path: str, center, size, color):
        if stage.GetPrimAtPath(path).IsValid():
            stage.RemovePrim(path)
        primitive = UsdGeom.Cube.Define(stage, path)
        primitive.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(primitive.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        primitive.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
        primitive.GetDisplayOpacityPrimvar().Set([0.78])
        paths.append(path)
    # These transforms are updated by the runner as the dynamic box moves.
    cube("/World/StageB0_TargetLeft", (0.0, .18, .72), (.018, .040, .040), (0.90, 0.15, 0.15))
    cube("/World/StageB0_TargetRight", (0.0, -.18, .72), (.018, .040, .040), (0.15, 0.90, 0.20))
    cube("/World/StageB0_Z72", (0.0, 0.0, .72), (.024, .70, .010), (0.95, 0.84, 0.08))
    return paths


def update_markers(stage, marker_paths: list[str], box_pos: np.ndarray, box_quat: np.ndarray, Gf, UsdGeom) -> None:
    rotation = quat_to_rotation_wxyz(box_quat)
    for side, path in (("left", marker_paths[0]), ("right", marker_paths[1])):
        point = box_pos + rotation @ CONTACT_LOCAL[side]
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        # The only translate op is created above.
        xform.GetOrderedXformOps()[0].Set(Gf.Vec3d(*map(float, point)))
    point = box_pos + rotation @ np.asarray([-BOX_DIMS_M[0] / 2.0 - 0.014, 0.0, CONTACT_LOCAL["left"][2]], dtype=np.float64)
    xform = UsdGeom.Xformable(stage.GetPrimAtPath(marker_paths[2]))
    xform.GetOrderedXformOps()[0].Set(Gf.Vec3d(*map(float, point)))


def camera_pose(root_pos: np.ndarray, box_pos: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    center = 0.5 * (np.asarray(root_pos, dtype=np.float64) + np.asarray(box_pos, dtype=np.float64))
    target = center + np.asarray([0.20, 0.0, 0.02], dtype=np.float64)
    offsets = {
        "side": np.asarray([0.15, 2.85, 1.18]),
        "overview": np.asarray([1.85, 2.35, 2.15]),
        "front": np.asarray([-2.45, 0.0, 1.15]),
    }
    return center + offsets[view], target


def palm_measurement(
    side: str,
    body_pos: np.ndarray,
    body_quat: np.ndarray,
    body_names: tuple[str, ...],
    physical_frame: dict,
    support: dict,
    box_pos: np.ndarray,
    box_quat: np.ndarray,
) -> dict:
    hand_index = body_names.index(f"{side}_rubber_hand")
    rotation_hand = quat_to_rotation_wxyz(body_quat[hand_index])
    anchor = body_pos[hand_index] + rotation_hand @ np.asarray(physical_frame[side]["offset"], dtype=np.float64)
    patch_rotation = rotation_hand @ np.asarray(physical_frame[side]["rotation"], dtype=np.float64)
    support_world = anchor + patch_rotation @ np.asarray(support[side]["support_point_in_calibrated_palm_frame_m"], dtype=np.float64)
    rotation_box = quat_to_rotation_wxyz(box_quat)
    desired_normal = rotation_box[:, 0]
    desired_distal = -rotation_box[:, 2]
    support_local = rotation_box.T @ (support_world - box_pos)
    target_local = CONTACT_LOCAL[side]
    return {
        "anchor_world_m": anchor,
        "support_world_m": support_world,
        "support_box_frame_m": support_local,
        "target_box_frame_m": target_local,
        "contact_point_error_box_frame_m": support_local - target_local,
        "contact_point_error_norm_m": float(np.linalg.norm(support_local - target_local)),
        "normal_world": patch_rotation[:, 0],
        "distal_world": patch_rotation[:, 2],
        "normal_error_deg": angle_deg(patch_rotation[:, 0], desired_normal),
        "distal_error_deg": angle_deg(patch_rotation[:, 2], desired_distal),
    }


def contact_slip_velocity(
    contact_points: np.ndarray,
    body_pos: np.ndarray,
    body_lin_vel: np.ndarray,
    body_ang_vel: np.ndarray,
    hand_index: int,
    box_pos: np.ndarray,
    box_lin_vel: np.ndarray,
    box_ang_vel: np.ndarray,
    box_quat: np.ndarray,
) -> tuple[float | None, np.ndarray | None]:
    if len(contact_points) == 0:
        return None, None
    point = np.mean(np.asarray(contact_points, dtype=np.float64), axis=0)
    hand_velocity = body_lin_vel[hand_index] + np.cross(body_ang_vel[hand_index], point - body_pos[hand_index])
    box_velocity = box_lin_vel + np.cross(box_ang_vel, point - box_pos)
    relative = hand_velocity - box_velocity
    normal = quat_to_rotation_wxyz(box_quat)[:, 0]
    tangential = relative - np.dot(relative, normal) * normal
    return float(np.linalg.norm(tangential)), tangential


def policy_and_mapping_imports():
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    import torch
    import stage_a_no_box_evaluator as eval_runner
    from falcon_g1.cp1_policy import (
        ACTION_SCALE,
        DEFAULT_JOINT_POS,
        ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL,
        JOINT_KD,
        JOINT_KP,
        OBSERVATION_DIMS,
        OBSERVATION_ORDER,
        OFFICIAL_POLICY_JOINT_ORDER,
        OFFICIAL_TO_ISAACLAB,
        ObservationHistory,
        build_frame,
    )
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
    return {
        "torch": torch,
        "eval_runner": eval_runner,
        "ACTION_SCALE": ACTION_SCALE,
        "DEFAULT_JOINT_POS": DEFAULT_JOINT_POS,
        "ISAACLAB_JOINT_ORDER": ISAACLAB_JOINT_ORDER,
        "ISAACLAB_TO_OFFICIAL": ISAACLAB_TO_OFFICIAL,
        "JOINT_KD": JOINT_KD,
        "JOINT_KP": JOINT_KP,
        "OBSERVATION_DIMS": OBSERVATION_DIMS,
        "OBSERVATION_ORDER": OBSERVATION_ORDER,
        "OFFICIAL_POLICY_JOINT_ORDER": OFFICIAL_POLICY_JOINT_ORDER,
        "OFFICIAL_TO_ISAACLAB": OFFICIAL_TO_ISAACLAB,
        "ObservationHistory": ObservationHistory,
        "build_frame": build_frame,
        "JOINT_EFFORT_LIMIT": JOINT_EFFORT_LIMIT,
        "JOINT_POS_LOWER": JOINT_POS_LOWER,
        "JOINT_POS_UPPER": JOINT_POS_UPPER,
        "JOINT_VELOCITY_LIMIT": JOINT_VELOCITY_LIMIT,
    }


def summarize_case(case: dict) -> dict:
    rows = case["rows"]
    if not rows:
        return {"status": "FAIL", "reason": "NO_TELEMETRY_ROWS"}
    analysis = [row for row in rows if row["time_s"] >= 1.0]
    if not analysis:
        analysis = rows
    initial_robot = np.asarray(rows[0]["root_pos_w_m"], dtype=np.float64)
    final_robot = np.asarray(rows[-1]["root_pos_w_m"], dtype=np.float64)
    initial_box = np.asarray(rows[0]["box_pos_w_m"], dtype=np.float64)
    final_box = np.asarray(rows[-1]["box_pos_w_m"], dtype=np.float64)
    normals = {side: np.asarray([row["physical_palm"][side]["normal_error_deg"] for row in analysis], dtype=np.float64) for side in ("left", "right")}
    distals = {side: np.asarray([row["physical_palm"][side]["distal_error_deg"] for row in analysis], dtype=np.float64) for side in ("left", "right")}
    contact_error = {side: np.asarray([row["physical_palm"][side]["contact_point_error_norm_m"] for row in analysis], dtype=np.float64) for side in ("left", "right")}
    force = {side: np.asarray([row["palm_contact"][side]["normal_force_N"] for row in analysis], dtype=np.float64) for side in ("left", "right")}
    slip = {side: np.asarray([row["palm_contact"][side]["tangential_slip_mps"] for row in analysis if row["palm_contact"][side]["tangential_slip_mps"] is not None], dtype=np.float64) for side in ("left", "right")}
    contact = {side: np.asarray([row["palm_contact"][side]["in_contact"] for row in analysis], dtype=bool) for side in ("left", "right")}
    dual = np.asarray([row["palm_contact"]["left"]["in_contact"] and row["palm_contact"]["right"]["in_contact"] for row in analysis], dtype=bool)
    nonpalm_events = [event for row in rows for event in row["nonpalm_box_contacts"]]
    no_fall = not any(bool(row["fall"]) for row in rows)
    result = {
        "robot": {
            "delta_x_m": float(final_robot[0] - initial_robot[0]),
            "delta_y_m": float(final_robot[1] - initial_robot[1]),
            "mean_vx_mps": float(np.mean([row["robot_vx_mps"] for row in analysis])),
        },
        "box": {
            "delta_x_m": float(final_box[0] - initial_box[0]),
            "delta_y_m": float(final_box[1] - initial_box[1]),
            "mean_vx_mps": float(np.mean([row["box_lin_vel_w_mps"][0] for row in analysis])),
            "yaw_median_rad": float(np.median([row["box_rpy_rad"][2] for row in analysis])),
            "yaw_abs_max_rad": float(np.max(np.abs([row["box_rpy_rad"][2] for row in analysis]))),
            "roll_abs_max_rad": float(np.max(np.abs([row["box_rpy_rad"][0] for row in analysis]))),
            "pitch_abs_max_rad": float(np.max(np.abs([row["box_rpy_rad"][1] for row in analysis]))),
            "ground_slip_mps_median": float(np.median([row["box_ground"]["slip_proxy_mps"] for row in analysis])),
        },
        "physical_palm": {
            side: {
                "contact_fraction": float(np.mean(contact[side])),
                "contact_point_error_box_frame_median": float(np.median(contact_error[side])),
                "contact_point_error_box_frame_p95": float(np.percentile(contact_error[side], 95)),
                "normal_force_N_median": float(np.median(force[side])),
                "normal_force_N_max": float(np.max(force[side])),
                "tangential_slip_mps_median": float(np.median(slip[side])) if len(slip[side]) else None,
                "tangential_slip_mps_p95": float(np.percentile(slip[side], 95)) if len(slip[side]) else None,
                "normal_error_deg_median": float(np.median(normals[side])),
                "normal_error_deg_worst": float(np.max(normals[side])),
                "distal_error_deg_median": float(np.median(distals[side])),
                "distal_error_deg_worst": float(np.max(distals[side])),
            }
            for side in ("left", "right")
        },
        "dual_palm_contact_fraction": float(np.mean(dual)),
        "fall": not no_fall,
        "nonpalm_box_contact": bool(nonpalm_events),
        "nonpalm_box_contacts": nonpalm_events,
        "min_clearance": case["min_clearance"],
        "initial": case["initialization"],
        "raw_contact_telemetry": case["raw_contact_telemetry"],
    }
    result["route_established"] = bool(
        no_fall
        and not nonpalm_events
        and result["box"]["mean_vx_mps"] > ROUTE_BOX_VX_MIN_MPS
        and result["box"]["delta_x_m"] > ROUTE_BOX_DX_MIN_M
        and result["dual_palm_contact_fraction"] >= ROUTE_DUAL_CONTACT_FRACTION_MIN
    )
    result["B0_status"] = "CONTACT_PUSH_EVIDENCE" if result["route_established"] else "FAIL"
    return result


def rollout_case(args, case_name: str, zero_upper_residual: bool, run_root: Path) -> dict:
    """Run one B0 case in a fresh Isaac Lab process context."""

    app = sim = None
    objects = []
    case_root = run_root / case_name
    case_root.mkdir(parents=True, exist_ok=True)
    status_path = case_root / "status.json"
    started = time.time()
    output = {"case": case_name, "status": "FAIL", "rows": []}
    try:
        imports = policy_and_mapping_imports()
        torch = imports["torch"]
        eval_runner = imports["eval_runner"]
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
        if not PUSH_CHECKPOINT.is_file() or not FRAME_JSON.is_file() or not FROZEN_STANDOFF_JSON.is_file():
            raise RuntimeError("B0_REQUIRED_ASSET_MISSING")

        sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
        import cv2
        import pinocchio as pin
        from isaaclab.app import AppLauncher
        # Omni modules only become importable after the Isaac application is
        # launched.  Importing them earlier produces a Python bootstrap error
        # before any PhysX scene, sensor, or rollout exists.
        app = AppLauncher(headless=True, enable_cameras=True).app
        import omni.usd
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c

        # CPU PhysX is intentional here: it preserves the same IsaacLab G1
        # asset/ground/PD/mapping contract while exposing real RigidContactView
        # patch positions and friction for both box<->robot and box<->ground.
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cpu"))
        ground = sim_utils.GroundPlaneCfg()
        ground.func(GROUND_PRIM, ground)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name],
                effort_limit_sim=float(imports["JOINT_EFFORT_LIMIT"][index]),
                velocity_limit_sim=float(imports["JOINT_VELOCITY_LIMIT"][index]),
                stiffness=float(imports["JOINT_KP"][index]),
                damping=float(imports["JOINT_KD"][index]),
            )
            for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])
        }
        initial_joint = {name: float(imports["DEFAULT_JOINT_POS"][index]) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD),
                activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint),
            actuators=actuators,
        ))
        box = RigidObject(RigidObjectCfg(
            prim_path=BOX_PRIM,
            spawn=sim_utils.CuboidCfg(
                size=tuple(BOX_DIMS_M),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS_KG),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=BOX_FRICTION,
                    dynamic_friction=BOX_FRICTION,
                    restitution=0.0,
                    friction_combine_mode="average",
                    restitution_combine_mode="average",
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(4.0, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0)),
        ))
        all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
        # Reuse the accepted CP2C exact one-box-body -> explicit G1 rigid-body
        # filter list.  This is one controlled initialization, not a new
        # iterative ContactSensor filter experiment.
        box_robot_contacts = ContactSensor(ContactSensorCfg(
            prim_path=BOX_PRIM,
            filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name}" for name in ROBOT_CONTACT_BODY_NAMES],
            max_contact_data_count_per_prim=32,
            history_length=0,
        ))
        box_ground_contacts = ContactSensor(ContactSensorCfg(
            prim_path=BOX_PRIM,
            filter_prim_paths_expr=[f"{GROUND_PRIM}.*"],
            max_contact_data_count_per_prim=32,
            history_length=0,
        ))
        cameras = {}
        for view in ("side", "overview", "front"):
            cameras[view] = Camera(CameraCfg(
                prim_path=f"/World/StageB0_{case_name}_{view}_Camera",
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0),
                ),
            ))
        objects = [robot, box, all_contacts, box_robot_contacts, box_ground_contacts, *cameras.values()]
        sim.reset()
        for item in objects:
            item.reset()
        if tuple(robot.joint_names) != tuple(imports["ISAACLAB_JOINT_ORDER"]) or robot.is_fixed_base:
            raise RuntimeError("B0_FROZEN_G1_PD_MAPPING_CONTRACT_FAILED")
        if tuple(robot.body_names) != ROBOT_CONTACT_BODY_NAMES:
            raise RuntimeError("B0_FROZEN_G1_BODY_ORDER_CONTRACT_FAILED")
        stage = omni.usd.get_context().get_stage()
        marker_paths = add_markers(stage, Gf, UsdGeom)
        box_contract = make_box_contract(stage, UsdPhysics, PhysxSchema)
        if not all(box_contract["required_physics_contract"].values()):
            raise RuntimeError(f"B0_REAL_DYNAMIC_BOX_PHYSICS_CONTRACT_FAILED:{box_contract}")
        contact_contract = validate_box_contact_view(box_robot_contacts, ROBOT_CONTACT_BODY_NAMES)
        ground_contract = validate_box_contact_view(box_ground_contacts, ("ground",))
        write_json(case_root / "box_physics_collider_provenance.json", box_contract)
        write_json(case_root / "contact_view_contract.json", {"box_robot": contact_contract, "box_ground": ground_contract})

        frame_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
        palms = cp2c.load_calibrated_palms(frame_payload)
        nominal_upper = load_nominal_upper()
        ik = RealtimeCalibratedPalmIK(
            pin, cp2c, physical_frame, palms, nominal_upper,
            np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64),
            np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64),
            nominal_regularization_scale=(
                B2_IK_NOMINAL_REGULARIZATION_SCALE
                if B2_IK_NOMINAL_REGULARIZATION_SCALE is not None else 1.20
            ),
        )
        shapes = collision_groups(cp2c, tuple(robot.body_names))
        frozen_standoff = frozen_standoff_m()
        waist_official = tuple(imports["OFFICIAL_POLICY_JOINT_ORDER"]).index("waist_pitch_joint")
        foot_indices = {side: robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")}
        hand_indices = {side: robot.body_names.index(f"{side}_rubber_hand") for side in ("left", "right")}
        pelvis_index = robot.body_names.index("pelvis")

        if B2_PRECONTACT_CONTACT_ACQUISITION and not B2_LEGAL_DIRECT_CONTACT_RESET:
            raise RuntimeError("B2_PRECONTACT_REQUIRES_STATIC_B2_RESET_SEED")
        if B2_PRECONTACT_CONTACT_ACQUISITION and (B2_PRECONTACT_UPPER_Q is None or B2_PRECONTACT_TARGET_UPPER_Q is None):
            raise RuntimeError("B2_PRECONTACT_UPPER_Q_MISSING")

        # B2 must reset into a lawful bilateral physical-palm configuration.
        # Its accepted real-collider static state is already at the frozen
        # foot-to-box standoff and differs from the historic gait-bank state
        # only as a reset seed; it does not alter the subsequent FALCON
        # 50-Hz command/PD/mapping contract or introduce an approach phase.
        gait = None
        direct_contact_seed = None
        root = robot.data.default_root_state.clone()
        if B2_LEGAL_DIRECT_CONTACT_RESET:
            direct_contact_seed = load_z072_real_collider_contact_seed()
            source_q = np.asarray(direct_contact_seed["actual_full_q_29d"], dtype=np.float32).copy()
            source_dq = np.zeros(29, dtype=np.float32)
            root[:, :3] = torch.as_tensor(
                direct_contact_seed["root_position_m"], dtype=root.dtype, device=sim.device
            ).unsqueeze(0)
            root[:, 3:7] = torch.as_tensor(
                direct_contact_seed["root_rotation_wxyz"], dtype=root.dtype, device=sim.device
            ).unsqueeze(0)
            root[:, 7:13] = 0.0
        else:
            # Reuse the trusted direct q0 gait-bank reset employed by the V6S
            # deployment evaluator.  It is only an initialization state; no
            # approach trajectory is run.
            gait = eval_runner.v5_gait_bank_frame(400)
            source_q = np.asarray(gait["q29_official"], dtype=np.float32).copy()
            source_dq = np.asarray(gait["dq29_official"], dtype=np.float32).copy()
            source_q[waist_official] = WAIST_REFERENCE_RAD
            source_q[15:] = nominal_upper.astype(np.float32)
            source_dq[waist_official:] = 0.0
            root_xy = np.asarray(gait["root_pos_w"], dtype=np.float32)[:2] - np.asarray(gait["origin_xy"], dtype=np.float32)
            root[:, :3] = torch.as_tensor(
                [[float(root_xy[0]), float(root_xy[1]), float(gait["root_pos_w"][2])]], dtype=root.dtype, device=sim.device
            )
            root[:, 3:7] = torch.as_tensor(gait["root_quat_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
            root[:, 7:10] = torch.as_tensor(gait["root_lin_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
            root[:, 10:13] = torch.as_tensor(gait["root_ang_vel_w"], dtype=root.dtype, device=sim.device).unsqueeze(0)
        if B2_APPROACH_ACQUIRE:
            # Stage-A/ACQUIRE is stationary: preserve the gait-phase pose but
            # remove its seeded velocity so the arms can settle before walking.
            source_dq[:] = 0.0
            root[:, 7:13] = 0.0
        joint_pos = torch.as_tensor(source_q[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
        joint_vel = torch.as_tensor(source_dq[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])], dtype=robot.data.joint_vel.dtype, device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        robot.set_joint_position_target(joint_pos)
        box_far_pose = torch.as_tensor([[4.0, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]], dtype=robot.data.root_state_w.dtype, device=sim.device)
        box.write_root_pose_to_sim(box_far_pose)
        box.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=box_far_pose.dtype, device=sim.device))
        robot.write_data_to_sim()
        sim.step(render=False)
        step_dt = sim.get_physics_dt()
        for item in objects:
            item.update(step_dt)

        # Compute the required rear plane from the actual current collision
        # geometry, preserving (not shortening) the frozen CP2C foot standoff.
        body_pos = tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64)
        body_quat = tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64)
        foot_front_x = -np.inf
        for shape in shapes:
            if shape["link_name"] not in ("left_ankle_roll_link", "right_ankle_roll_link"):
                continue
            rotation = quat_to_rotation_wxyz(body_quat[shape["body_index"]])
            vertices = np.asarray(shape["local_points"], dtype=np.float64) @ rotation.T + body_pos[shape["body_index"]]
            foot_front_x = max(foot_front_x, float(np.max(vertices[:, 0])))
        if not np.isfinite(foot_front_x):
            raise RuntimeError("B0_FOOT_COLLISION_GEOMETRY_MISSING")
        rear_x = foot_front_x + frozen_standoff + float(RESET_STANDOFF_MARGIN_M)
        if B2_APPROACH_ACQUIRE:
            # Place the rear face a finite distance in front of the measured
            # physical-palm support surfaces.  This is a reset placement, not
            # a new posture search.
            support_world = []
            for side in ("left", "right"):
                hand_index = tuple(robot.body_names).index(f"{side}_rubber_hand")
                rotation_hand = quat_to_rotation_wxyz(body_quat[hand_index])
                anchor = body_pos[hand_index] + rotation_hand @ np.asarray(physical_frame[side]["offset"], dtype=np.float64)
                patch_rotation = rotation_hand @ np.asarray(physical_frame[side]["rotation"], dtype=np.float64)
                support_world.append(anchor + patch_rotation @ np.asarray(ik.surface[side]["support_point_in_calibrated_palm_frame_m"], dtype=np.float64))
            support_world = np.asarray(support_world, dtype=np.float64)
            # The gait seed can have a forward/backward asymmetry between the
            # two palms.  Use the most-forward support, not the mean, so both
            # physical palm surfaces begin with the requested positive gap.
            initial_rear_x = float(np.max(support_world[:, 0]) + B2_APPROACH_INITIAL_GAP_M)
            initial_box_pos = np.asarray([
                initial_rear_x + BOX_DIMS_M[0] / 2.0,
                float(np.mean(support_world[:, 1])),
                BOX_DIMS_M[2] / 2.0,
            ], dtype=np.float64)
        else:
            initial_box_pos = np.asarray([rear_x + BOX_DIMS_M[0] / 2.0, 0.0, BOX_DIMS_M[2] / 2.0], dtype=np.float64)
        initial_box_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        q_now = tensor_numpy(robot.data.joint_pos[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64)
        init_ik = ik.solve(
            q_now, body_pos[pelvis_index], body_quat[pelvis_index], initial_box_pos, initial_box_quat,
            nominal_upper, iterations=64,
        )
        if B2_LEGAL_DIRECT_CONTACT_RESET and not B2_PRECONTACT_CONTACT_ACQUISITION and (
            float(init_ik["max_position_error_m"]) > B2_DIRECT_RESET_MAX_POSITION_ERROR_M
            or float(init_ik["max_axis_error_deg"]) > B2_DIRECT_RESET_MAX_AXIS_ERROR_DEG
        ):
            raise RuntimeError(
                "B2_LEGAL_DIRECT_CONTACT_RESET_IK_FAILED:"
                f"position={init_ik['max_position_error_m']:.6f},axis_deg={init_ik['max_axis_error_deg']:.6f}"
            )
        q_start = q_now.copy()
        # The initial 6.93 mm clearance is an existing audited solution, not
        # a new IK result.  The exact contact reference remains available for
        # the bounded normal-only acquisition interpolation below.
        q_start[15:] = (
            np.asarray(B2_PRECONTACT_UPPER_Q, dtype=np.float64)
            if B2_PRECONTACT_CONTACT_ACQUISITION else np.asarray(init_ik["q_upper_ref"], dtype=np.float64)
        )
        # The full collision check is evidence only. It never triggers a
        # hidden fallback posture or a new search.
        geometry_model = pin.buildGeomFromUrdf(ik.model, str(URDF), pin.GeometryType.COLLISION, str(URDF.parent))
        geometry_model.addAllCollisionPairs()
        adjacent = {(ik.model.parents[index], index) for index in range(1, ik.model.njoints)}
        geometry_model.collisionPairs[:] = [
            pair for pair in geometry_model.collisionPairs
            if (geometry_model.geometryObjects[pair.first].parentJoint, geometry_model.geometryObjects[pair.second].parentJoint) not in adjacent
            and (geometry_model.geometryObjects[pair.second].parentJoint, geometry_model.geometryObjects[pair.first].parentJoint) not in adjacent
        ]
        geometry_data = pin.GeometryData(geometry_model)
        pin.computeCollisions(ik.model, ik.data, geometry_model, geometry_data, q_start, False)
        initial_self_collisions = [
            {
                "first": geometry_model.geometryObjects[pair.first].name,
                "second": geometry_model.geometryObjects[pair.second].name,
            }
            for index, pair in enumerate(geometry_model.collisionPairs)
            if geometry_data.collisionResults[index].isCollision()
        ]
        initial_limits_pass = bool(np.all(q_start >= ik.q_lower) and np.all(q_start <= ik.q_upper))

        # Direct contact reset: write both the calibrated upper reference and
        # the real dynamic box state before the B0 clock begins.  There is no
        # approach or commanded penetration phase.
        joint_start = torch.as_tensor(q_start[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(joint_start, joint_vel)
        robot.set_joint_position_target(joint_start)
        box_pose = torch.as_tensor([np.r_[initial_box_pos, initial_box_quat]], dtype=robot.data.root_state_w.dtype, device=sim.device)
        box.write_root_pose_to_sim(box_pose)
        box.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=box_pose.dtype, device=sim.device))
        robot.write_data_to_sim()
        sim.step(render=False)
        for item in objects:
            item.update(sim.get_physics_dt())
        initial_box_state = tensor_numpy(box.data.root_state_w[0]).astype(np.float64)
        initial_body_pos = tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64)
        initial_body_quat = tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64)
        initial_palm_measurements = {
            side: palm_measurement(
                side, initial_body_pos, initial_body_quat, tuple(robot.body_names), physical_frame, ik.surface,
                initial_box_state[:3], initial_box_state[3:7],
            )
            for side in ("left", "right")
        }
        approach_initial_ik = None
        if B2_APPROACH_ACQUIRE:
            # Seed the first controller frame directly at the signed
            # pre-contact target.  Without this, init_ik is the contact target
            # and the first 50-Hz tick can command a large reference jump.
            approach_initial_ik = ik.solve(
                q_start, initial_body_pos[pelvis_index], initial_body_quat[pelvis_index],
                initial_box_state[:3], initial_box_state[3:7], nominal_upper, iterations=64,
                normal_offset_m={side: -float(B2_APPROACH_INITIAL_GAP_M) for side in ("left", "right")},
            )
        initial_link_clearance = {}
        dynamic_link_clearance(
            shapes, initial_body_pos, initial_body_quat, initial_box_state[:3], initial_box_state[3:7], 0.0,
            initial_link_clearance,
        )
        initial_nonpalm_clearance_pass = all(
            float(item["signed_distance_m"]) > 0.0
            for group, item in initial_link_clearance.items()
            if group != "physical_palm_hand"
        )
        # ``init_ik`` is the commanded direct-reset state immediately before
        # PhysX resolves the intentionally real palm/box collision.  The
        # first 5 ms solver response is retained below as a diagnostic, but
        # is not confused with a new IK target or an approach motion.
        commanded_direct_contact_pass = bool(
            float(init_ik["max_position_error_m"]) <= B2_DIRECT_RESET_MAX_POSITION_ERROR_M
            and float(init_ik["max_axis_error_deg"]) <= B2_DIRECT_RESET_MAX_AXIS_ERROR_DEG
            and initial_limits_pass
            and not initial_self_collisions
        )
        precontact_reset_pass = bool(initial_limits_pass and not initial_self_collisions)
        initial_contact_geometry_pass = bool(
            (precontact_reset_pass if B2_PRECONTACT_CONTACT_ACQUISITION else commanded_direct_contact_pass)
            and initial_nonpalm_clearance_pass
        )
        # Measured collision-geometry standoff in the actual initialized pose.
        max_foot_local_x = -np.inf
        initial_box_rotation = quat_to_rotation_wxyz(initial_box_state[3:7])
        for shape in shapes:
            if shape["link_name"] not in ("left_ankle_roll_link", "right_ankle_roll_link"):
                continue
            rotation = quat_to_rotation_wxyz(initial_body_quat[shape["body_index"]])
            vertices_w = np.asarray(shape["local_points"], dtype=np.float64) @ rotation.T + initial_body_pos[shape["body_index"]]
            vertices_b = (vertices_w - initial_box_state[:3][None, :]) @ initial_box_rotation
            max_foot_local_x = max(max_foot_local_x, float(np.max(vertices_b[:, 0])))
        measured_standoff = -BOX_DIMS_M[0] / 2.0 - max_foot_local_x
        initialization = {
            "direct_reset": True,
            "no_approach": not bool(B2_APPROACH_ACQUIRE),
            "approach_acquire_sustain": bool(B2_APPROACH_ACQUIRE),
            "approach_initial_gap_m": float(B2_APPROACH_INITIAL_GAP_M) if B2_APPROACH_ACQUIRE else None,
            "approach_duration_s": float(B2_APPROACH_DURATION_S) if B2_APPROACH_ACQUIRE else 0.0,
            "precontact_contact_acquisition": bool(B2_PRECONTACT_CONTACT_ACQUISITION),
            "q0_gait_bank": gait,
            "b2_legal_direct_contact_reset": bool(B2_LEGAL_DIRECT_CONTACT_RESET),
            "direct_contact_seed": direct_contact_seed,
            "direct_contact_reset_contract": {
                "max_surface_position_error_m": B2_DIRECT_RESET_MAX_POSITION_ERROR_M,
                "max_axis_error_deg": B2_DIRECT_RESET_MAX_AXIS_ERROR_DEG,
                "commanded_pre_physx_physical_palm": init_ik["state"],
                "commanded_pre_physx_pass": commanded_direct_contact_pass,
                "precontact_reset_pass": precontact_reset_pass,
                "post_physx_first_step_physical_palm_diagnostic": initial_palm_measurements,
                "all_robot_link_min_clearance": initial_link_clearance,
                "nonpalm_clearance_pass": initial_nonpalm_clearance_pass,
                "pass": initial_contact_geometry_pass,
            },
            "frozen_feet_box_standoff_m": frozen_standoff,
            "configured_reset_standoff_margin_m": float(RESET_STANDOFF_MARGIN_M),
            "actual_initial_feet_to_rear_face_standoff_m": measured_standoff,
            "standoff_not_shortened": bool(measured_standoff >= frozen_standoff - FROZEN_STANDOFF_TOL_M),
            "box_rear_plane_world_x_m": rear_x,
            "box_initial_pose_wxyz": initial_box_state[:7],
            "contact_local_box_frame": CONTACT_LOCAL,
            "initial_ik": init_ik,
            "approach_initial_ik": approach_initial_ik,
            "joint_limits_pass": initial_limits_pass,
            "self_collision_pairs": initial_self_collisions,
            "calibrated_frame_provenance": frame_provenance,
            "contact_surface_provenance": ik.surface,
        }
        write_json(case_root / "initialization.json", initialization)
        if REQUIRE_FROZEN_STANDOFF and not initialization["standoff_not_shortened"]:
            raise RuntimeError(
                "B2_FROZEN_STANDOFF_CONTRACT_FAILED:"
                f"measured={measured_standoff:.9f},frozen={frozen_standoff:.9f}"
            )
        if B2_LEGAL_DIRECT_CONTACT_RESET and not B2_PRECONTACT_CONTACT_ACQUISITION and not initial_contact_geometry_pass:
            palm_errors = {
                side: float(initial_palm_measurements[side]["contact_point_error_norm_m"])
                for side in ("left", "right")
            }
            raise RuntimeError(
                "B2_LEGAL_DIRECT_CONTACT_RESET_GEOMETRY_FAILED:"
                f"commanded_pass={commanded_direct_contact_pass},post_physx_palm_errors={palm_errors},"
                f"nonpalm_clear={initial_nonpalm_clearance_pass}"
            )

        lower, upper, checkpoint_iter = eval_runner.build_v6r_joint_policy(PUSH_CHECKPOINT, sim.device, torch)
        history = imports["ObservationHistory"].zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        q_upper_ref = np.asarray(
            (approach_initial_ik["q_upper_ref"] if B2_APPROACH_ACQUIRE and approach_initial_ik is not None else init_ik["q_upper_ref"]),
            dtype=np.float64,
        )
        if B2_APPROACH_ACQUIRE and approach_initial_ik is not None:
            last_ik = approach_initial_ik
        precontact_upper = np.asarray(B2_PRECONTACT_UPPER_Q, dtype=np.float64) if B2_PRECONTACT_CONTACT_ACQUISITION else None
        precontact_target_upper = np.asarray(B2_PRECONTACT_TARGET_UPPER_Q, dtype=np.float64) if B2_PRECONTACT_CONTACT_ACQUISITION else None
        if B2_PRECONTACT_CONTACT_ACQUISITION:
            q_upper_ref = precontact_upper.copy()
        acquisition_rows = []
        approach_rows = []
        acquisition_complete = not B2_PRECONTACT_CONTACT_ACQUISITION
        approach_complete = not B2_APPROACH_ACQUIRE
        acquisition_start_root = tensor_numpy(robot.data.root_pos_w[0]).astype(np.float64).copy()
        target_official = q_start.copy()
        body_names = tuple(robot.body_names)
        min_clearance = {}
        rows = []
        raw_box_robot, raw_box_ground = [], []
        contact_failures = []
        writers = {}
        video_paths = {}
        for view in ("side", "overview", "front"):
            path = case_root / "videos" / f"{case_name}_{view}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
            if not writer.isOpened():
                raise RuntimeError(f"B0_VIDEO_WRITER_OPEN_FAILED:{path}")
            writers[view] = writer
            video_paths[view] = str(path)
        fall = False
        last_ik = init_ik
        last_lower = np.zeros(15, dtype=np.float64)
        last_upper = np.zeros(14, dtype=np.float64)
        last_stability = np.zeros(11, dtype=np.float64)
        preload_offsets = {"left": 0.0, "right": 0.0}
        last_palm_normal_force = {"left": 0.0, "right": 0.0}
        next_heartbeat = 0
        for step in range(TOTAL_STEPS):
            time_s = step * DT
            box_state_pre = tensor_numpy(box.data.root_state_w[0]).astype(np.float64)
            body_pos_pre = tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64)
            body_quat_pre = tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64)
            in_acquisition = bool(B2_PRECONTACT_CONTACT_ACQUISITION and time_s < B2_PRECONTACT_DURATION_S)
            in_approach = bool(B2_APPROACH_ACQUIRE and time_s < B2_APPROACH_DURATION_S)
            if step % CONTROL_DECIMATION == 0:
                q_current = tensor_numpy(robot.data.joint_pos[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64)
                dq_current = tensor_numpy(robot.data.joint_vel[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64)
                if in_acquisition:
                    # The start q and collision-free contact-end q were
                    # already produced by the bounded local IK audit.  A
                    # smooth joint interpolation moves the *measured
                    # physical-palm support surface* only along the contact
                    # normal to the front (the y/z/orientation residuals are
                    # fixed endpoint properties).  It avoids a new live IK
                    # search during the physics acquisition.
                    alpha = float(np.clip((time_s + DT) / B2_PRECONTACT_DURATION_S, 0.0, 1.0))
                    q_upper_ref = (1.0 - alpha) * precontact_upper + alpha * precontact_target_upper
                    last_ik = {
                        "q_upper_ref": q_upper_ref.copy(),
                        "max_position_error_m": float((1.0 - alpha) * B2_PRECONTACT_GAP_M),
                        "max_axis_error_deg": float(B2_DIRECT_RESET_MAX_AXIS_ERROR_DEG),
                        "residual_l2_scaled": None,
                    }
                elif B2_PRECONTACT_CONTACT_ACQUISITION and not acquisition_complete:
                    raise RuntimeError("B2_CONTACT_ACQUISITION_NO_LEGAL_BILATERAL_CONTACT")
                if CONTACT_PRELOAD_TARGET_N is not None:
                    for side in ("left", "right"):
                        force_error = float(CONTACT_PRELOAD_TARGET_N) - float(last_palm_normal_force[side])
                        preload_offsets[side] = float(np.clip(
                            preload_offsets[side] + PRELOAD_INTEGRAL_GAIN_M_PER_N_PER_CONTROL * force_error,
                            -PRELOAD_OFFSET_LIMIT_M,
                            PRELOAD_OFFSET_LIMIT_M,
                        ))
                if not in_acquisition:
                    approach_offset = float(max(0.0, B2_APPROACH_INITIAL_GAP_M * (1.0 - (time_s / max(B2_APPROACH_DURATION_S, DT))))) if B2_APPROACH_ACQUIRE else 0.0
                    goal_ik = ik.solve(
                        q_current, body_pos_pre[pelvis_index], body_quat_pre[pelvis_index], box_state_pre[:3], box_state_pre[3:7],
                        q_upper_ref, iterations=3,
                        # Realtime IK defines positive offset as into the
                        # box.  Approach must stay in front of the rear face,
                        # so the virtual target uses the negative gap.
                        normal_offset_m={side: float(preload_offsets[side] - approach_offset) for side in ("left", "right")},
                    )
                    if B2_APPROACH_ACQUIRE:
                        # Smoothly move the upper PD target from the gait seed
                        # to the signed pre-contact IK goal.  This prevents a
                        # one-frame arm torque impulse from driving the torso
                        # into the box during stationary acquisition.
                        approach_alpha = float(np.clip((time_s + DT) / max(B2_APPROACH_DURATION_S, DT), 0.0, 1.0))
                        q_upper_ref = (1.0 - approach_alpha) * q_start[15:] + approach_alpha * np.asarray(goal_ik["q_upper_ref"], dtype=np.float64)
                    else:
                        q_upper_ref = np.asarray(goal_ik["q_upper_ref"], dtype=np.float64)
                    last_ik = goal_ik
                control_vx = 0.0 if in_approach else float(COMMAND[0])
                control_vy = 0.0 if in_approach else float(COMMAND[1])
                control_wz = 0.0 if in_approach else float(COMMAND[2])
                control_stand = 0.0 if in_approach else 1.0
                fields = {
                    "actions": previous_action,
                    "base_ang_vel": tensor_numpy(robot.data.root_ang_vel_b[0]).astype(np.float32),
                    "command_ang_vel": np.asarray([control_wz], dtype=np.float32),
                    "command_base_height": np.asarray([ROOT_HEIGHT_COMMAND_M], dtype=np.float32),
                    "command_lin_vel": np.asarray([control_vx, control_vy], dtype=np.float32),
                    "command_stand": np.asarray([control_stand], dtype=np.float32),
                    "command_waist_dofs": np.asarray([0.0, 0.0, WAIST_REFERENCE_RAD], dtype=np.float32),
                    "dof_pos": q_current.astype(np.float32) - np.asarray(imports["DEFAULT_JOINT_POS"], dtype=np.float32),
                    "dof_vel": dq_current.astype(np.float32),
                    "projected_gravity": tensor_numpy(robot.data.projected_gravity_b[0]).astype(np.float32),
                    "ref_upper_dof_pos": q_upper_ref.astype(np.float32),
                }
                if in_acquisition or in_approach:
                    previous_action[:] = 0.0
                    last_lower[:] = 0.0
                    last_upper[:] = 0.0
                    target_official = q_start.copy()
                    target_official[15:] = q_upper_ref
                    last_stability[:] = 0.0
                else:
                    actor_obs = history.push(imports["build_frame"](fields))
                    stability_tensor, _, _, _ = eval_runner.v5_stability_from_robot(
                        robot, all_contacts, (foot_indices["left"], foot_indices["right"]),
                        (all_contacts.body_names.index("left_ankle_roll_link"), all_contacts.body_names.index("right_ankle_roll_link")), torch,
                    )
                    with torch.no_grad():
                        observation_tensor = torch.as_tensor(actor_obs, dtype=torch.float32, device=sim.device)
                        lower_action = lower.act_inference(observation_tensor, stability_state=stability_tensor)
                        upper_action = upper.act_inference(observation_tensor)
                    last_lower = tensor_numpy(lower_action[0]).astype(np.float64)
                    last_upper = tensor_numpy(upper_action[0]).astype(np.float64)
                    if not bool(lower._last_route_push[0].item()):
                        raise RuntimeError("B0_PUSH_LOWER_ROUTE_NOT_ACTIVE")
                    if zero_upper_residual:
                        last_upper[:] = 0.0
                    previous_action = np.concatenate((last_lower, last_upper)).astype(np.float32)
                    target_official = np.clip(
                        np.asarray(imports["DEFAULT_JOINT_POS"], dtype=np.float64) + float(imports["ACTION_SCALE"]) * previous_action,
                        np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64),
                        np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64),
                    )
                    target_official[waist_official] = np.clip(
                        WAIST_REFERENCE_RAD + float(imports["ACTION_SCALE"]) * previous_action[waist_official],
                        float(imports["JOINT_POS_LOWER"][waist_official]), float(imports["JOINT_POS_UPPER"][waist_official]),
                    )
                    target_official[15:] = np.clip(
                        q_upper_ref + float(imports["ACTION_SCALE"]) * previous_action[15:],
                        np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64)[15:],
                        np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64)[15:],
                    )
                    last_stability = tensor_numpy(stability_tensor[0]).astype(np.float64)
            target_isaac = target_official[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])]
            robot.set_joint_position_target(torch.as_tensor(target_isaac, dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0))
            robot.write_data_to_sim()
            sim.step(render=True)
            physics_dt = sim.get_physics_dt()
            for item in objects:
                item.update(physics_dt)
            box_state = tensor_numpy(box.data.root_state_w[0]).astype(np.float64)
            root_state = tensor_numpy(robot.data.root_state_w[0]).astype(np.float64)
            body_pos = tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64)
            body_quat = tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64)
            body_lin_vel = tensor_numpy(robot.data.body_lin_vel_w[0]).astype(np.float64)
            body_ang_vel = tensor_numpy(robot.data.body_ang_vel_w[0]).astype(np.float64)
            q_actual = tensor_numpy(robot.data.joint_pos[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64)
            dq_actual = tensor_numpy(robot.data.joint_vel[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64)
            try:
                parsed_robot, raw_robot = contact_patch_payload(box_robot_contacts, ROBOT_CONTACT_BODY_NAMES, physics_dt)
                parsed_ground, raw_ground = contact_patch_payload(box_ground_contacts, ("ground",), physics_dt)
                raw_box_robot.append(raw_robot)
                raw_box_ground.append(raw_ground)
            except BaseException as error:
                # One failed backend initialization is terminal for contact
                # attribution; do not iterate through alternate pair filters.
                contact_failures.append({"time_s": float(time_s + DT), "exception": repr(error), "traceback": traceback.format_exc()})
                raise RuntimeError("B0_CONTACT_RIGIDCONTACTVIEW_READ_FAILED") from error
            pair_matrix = force_matrix_pairs(box_robot_contacts, time_s + DT)
            palms_now = {
                side: palm_measurement(side, body_pos, body_quat, body_names, physical_frame, ik.surface, box_state[:3], box_state[3:7])
                for side in ("left", "right")
            }
            palm_contact = {}
            for side in ("left", "right"):
                link = f"{side}_rubber_hand"
                patch = parsed_robot[link]
                slip, tangent = contact_slip_velocity(
                    patch["contact_points_world_m"], body_pos, body_lin_vel, body_ang_vel, hand_indices[side],
                    box_state[:3], box_state[7:10], box_state[10:13], box_state[3:7],
                )
                palm_contact[side] = {
                    "in_contact": bool(patch["normal_force_N"] > CONTACT_FORCE_EPS_N),
                    "normal_force_N": patch["normal_force_N"],
                    "tangential_force_N": patch["tangential_force_N"],
                    "tangential_slip_mps": slip,
                    "tangential_slip_vector_world_mps": tangent,
                    "contact_points_world_m": patch["contact_points_world_m"],
                    "contact_points_box_frame_m": np.asarray([
                        box_local(point, box_state[:3], box_state[3:7]) for point in patch["contact_points_world_m"]
                    ], dtype=np.float64),
                    "contact_separation_m": patch["separation_m"],
                    "matrix_pair_force_norm_N": pair_matrix[link]["force_norm_N"],
                }
                last_palm_normal_force[side] = float(patch["normal_force_N"])
            if in_acquisition:
                root_xy_drift = float(np.linalg.norm(root_state[:2] - acquisition_start_root[:2]))
                acquisition_row = {
                    "time_s": float(time_s + DT),
                    "root_xy_drift_m": root_xy_drift,
                    "left_contact": bool(palm_contact["left"]["in_contact"]),
                    "right_contact": bool(palm_contact["right"]["in_contact"]),
                    "left_force_N": float(palm_contact["left"]["normal_force_N"]),
                    "right_force_N": float(palm_contact["right"]["normal_force_N"]),
                }
                acquisition_rows.append(acquisition_row)
                if root_xy_drift > B2_PRECONTACT_ROOT_TRANSLATION_MAX_M:
                    raise RuntimeError(f"B2_CONTACT_ACQUISITION_ROOT_TRANSLATION:{root_xy_drift:.6f}")
            if in_approach:
                approach_rows.append({
                    "time_s": float(time_s + DT),
                    "root_x_m": float(root_state[0]),
                    "box_x_m": float(box_state[0]),
                    "gap_target_m": float(max(0.0, B2_APPROACH_INITIAL_GAP_M * (1.0 - (time_s / max(B2_APPROACH_DURATION_S, DT))))),
                    "left_contact": bool(palm_contact["left"]["in_contact"]),
                    "right_contact": bool(palm_contact["right"]["in_contact"]),
                    "left_force_N": float(palm_contact["left"]["normal_force_N"]),
                    "right_force_N": float(palm_contact["right"]["normal_force_N"]),
                })
            if B2_APPROACH_ACQUIRE and not approach_complete and time_s + DT >= B2_APPROACH_DURATION_S:
                approach_complete = True
                if B2_APPROACH_RESET_HISTORY:
                    history = imports["ObservationHistory"].zeros()
                    previous_action[:] = 0.0
            nonpalm = [
                {
                    "link": link,
                    "force_N": item["normal_force_N"],
                    "matrix_force_norm_N": pair_matrix[link]["force_norm_N"],
                    "time_s": float(time_s + DT),
                }
                for link, item in parsed_robot.items()
                if link not in ("left_rubber_hand", "right_rubber_hand") and item["normal_force_N"] > NONPALM_CONTACT_EPS_N
            ]
            if in_acquisition and nonpalm:
                raise RuntimeError(f"B2_CONTACT_ACQUISITION_NONPALM_CONTACT:{nonpalm}")
            if B2_PRECONTACT_CONTACT_ACQUISITION and not acquisition_complete and time_s + DT >= B2_PRECONTACT_DURATION_S:
                bilateral = bool(palm_contact["left"]["in_contact"] and palm_contact["right"]["in_contact"])
                if not bilateral:
                    raise RuntimeError("B2_CONTACT_ACQUISITION_BILATERAL_PALM_CONTACT_NOT_REACHED")
                acquisition_complete = True
                # Reset the FALCON history at the controller boundary.  The
                # acquisition used static zero residuals and must not leak
                # those previous-action frames into the 50-Hz matrix policy.
                history = imports["ObservationHistory"].zeros()
                previous_action[:] = 0.0
            if step % VIDEO_STRIDE == 0:
                dynamic_link_clearance(shapes, body_pos, body_quat, box_state[:3], box_state[3:7], time_s + DT, min_clearance)
            root_roll, root_pitch, root_yaw = rpy_wxyz(root_state[3:7])
            box_roll, box_pitch, box_yaw = rpy_wxyz(box_state[3:7])
            forces = tensor_numpy(all_contacts.data.net_forces_w[0]).astype(np.float64)
            foot_force = {side: forces[all_contacts.body_names.index(f"{side}_ankle_roll_link")] for side in ("left", "right")}
            foot_contact = {side: bool(np.linalg.norm(foot_force[side]) > 1.0) for side in ("left", "right")}
            # Ground RigidContactView provides friction vectors.  Its contact
            # point error is intentionally not conflated with a robot pair.
            ground_patch = parsed_ground["ground"]
            box_ground_slip = float(np.linalg.norm(box_state[7:9]))
            fall_now = bool(
                not np.isfinite(root_state).all()
                or root_state[2] < 0.55
                or abs(root_roll) > 0.75
                or abs(root_pitch) > 0.75
            )
            fall = fall or fall_now
            row = {
                "time_s": float(time_s + DT),
                "phase": "B2_CONTACT_ACQUISITION" if in_acquisition else ("B2_APPROACH" if in_approach else ("B2_SUSTAIN" if B2_APPROACH_ACQUIRE else "B0_DIRECT_BILATERAL_CONTACT_PUSH")),
                "root_pos_w_m": root_state[:3],
                "root_quat_wxyz": root_state[3:7],
                "robot_vx_mps": float(robot.data.root_lin_vel_b[0, 0].item()),
                "robot_vy_mps": float(robot.data.root_lin_vel_b[0, 1].item()),
                "robot_wz_rps": float(robot.data.root_ang_vel_b[0, 2].item()),
                "root_rpy_rad": np.asarray([root_roll, root_pitch, root_yaw]),
                "box_pos_w_m": box_state[:3],
                "box_quat_wxyz": box_state[3:7],
                "box_lin_vel_w_mps": box_state[7:10],
                "box_ang_vel_w_rps": box_state[10:13],
                "box_rpy_rad": np.asarray([box_roll, box_pitch, box_yaw]),
                "q29_official": q_actual,
                "dq29_official": dq_actual,
                "q_upper_ref": q_upper_ref,
                "upper_pd_target": target_official[15:],
                "waist_pd_target_rad": float(target_official[waist_official]),
                "upper_residual_zeroed": bool(zero_upper_residual),
                "precontact_contact_acquisition": bool(B2_PRECONTACT_CONTACT_ACQUISITION),
                "approach_acquire_sustain": bool(B2_APPROACH_ACQUIRE),
                "approach_target_gap_m": float(max(0.0, B2_APPROACH_INITIAL_GAP_M * (1.0 - (time_s / max(B2_APPROACH_DURATION_S, DT))))) if B2_APPROACH_ACQUIRE else 0.0,
                "preload_target_N_per_hand": CONTACT_PRELOAD_TARGET_N,
                "preload_virtual_normal_offset_m": preload_offsets,
                "lower_action15": last_lower,
                "upper_action14": last_upper,
                "stability11": last_stability,
                "ik_max_position_error_m": last_ik["max_position_error_m"],
                "ik_residual_l2_scaled": last_ik["residual_l2_scaled"],
                "physical_palm": palms_now,
                "palm_contact": palm_contact,
                "box_ground": {
                    "in_contact": bool(ground_patch["normal_force_N"] > CONTACT_FORCE_EPS_N),
                    "normal_force_N": ground_patch["normal_force_N"],
                    "tangential_force_N": ground_patch["tangential_force_N"],
                    "slip_proxy_mps": box_ground_slip,
                    "contact_points_world_m": ground_patch["contact_points_world_m"],
                },
                "foot_contact": foot_contact,
                "nonpalm_box_contacts": nonpalm,
                "fall": fall_now,
            }
            rows.append(row)
            update_markers(stage, marker_paths, box_state[:3], box_state[3:7], Gf, UsdGeom)
            for view, camera in cameras.items():
                eye, target = camera_pose(root_state[:3], box_state[:3], view)
                if np.isfinite(eye).all() and np.isfinite(target).all() and float(np.linalg.norm(eye - target)) > 1.0e-5:
                    try:
                        camera.set_world_poses_from_view(
                            torch.as_tensor(eye[None, :], dtype=torch.float32, device=sim.device),
                            torch.as_tensor(target[None, :], dtype=torch.float32, device=sim.device),
                        )
                    except ValueError:
                        # Rendering is supplementary; preserve physics/contact
                        # telemetry if a transient invalid pose is produced.
                        pass
                camera.update(physics_dt)
            if step % VIDEO_STRIDE == 0:
                for view, writer in writers.items():
                    image = cv2.cvtColor(tensor_numpy(cameras[view].data.output["rgb"][0])[..., :3], cv2.COLOR_RGB2BGR)
                    lines = [
                        f"REAL DYNAMIC COLLIDER BOX | B0 {case_name} | m={BOX_MASS_KG:.1f}kg mu={BOX_FRICTION:.2f} | no attach",
                        f"robot vx={row['robot_vx_mps']:+.3f}  box vx={row['box_lin_vel_w_mps'][0]:+.3f}  box yaw={box_yaw:+.3f}",
                        f"L contact={int(palm_contact['left']['in_contact'])} F={palm_contact['left']['normal_force_N']:.1f}N err={palms_now['left']['contact_point_error_norm_m']:.3f} slip={palm_contact['left']['tangential_slip_mps'] if palm_contact['left']['tangential_slip_mps'] is not None else float('nan'):.3f}",
                        f"R contact={int(palm_contact['right']['in_contact'])} F={palm_contact['right']['normal_force_N']:.1f}N err={palms_now['right']['contact_point_error_norm_m']:.3f} slip={palm_contact['right']['tangential_slip_mps'] if palm_contact['right']['tangential_slip_mps'] is not None else float('nan'):.3f}",
                        f"palm normal/distal L={palms_now['left']['normal_error_deg']:.1f}/{palms_now['left']['distal_error_deg']:.1f} R={palms_now['right']['normal_error_deg']:.1f}/{palms_now['right']['distal_error_deg']:.1f}  nonpalm={','.join(item['link'] for item in nonpalm) or 'NONE'}",
                    ]
                    layer = image.copy()
                    cv2.rectangle(layer, (4, 4), (636, 17 + 18 * len(lines)), (0, 0, 0), -1)
                    image = cv2.addWeighted(layer, 0.66, image, 0.34, 0.0)
                    for index, line in enumerate(lines):
                        cv2.putText(image, line, (10, 20 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
                    writer.write(image)
            if step >= next_heartbeat:
                write_json(status_path, {
                    "STATUS": "RUNNING", "stage": "STAGE_B0_B1_RIGID_BOX_CONTACT_PUSH", "case": case_name,
                    "step": step, "total_steps": TOTAL_STEPS, "elapsed_s": time.time() - started,
                    "contact_backend": "PhysX RigidContactView", "box_dynamic": True, "training_started": False,
                })
                next_heartbeat = step + 200
        for writer in writers.values():
            writer.release()
        compact_rows = []
        for row in rows:
            compact_rows.append({
                "time_s": row["time_s"], "robot_vx_mps": row["robot_vx_mps"], "box_x_m": row["box_pos_w_m"][0],
                "box_vx_mps": row["box_lin_vel_w_mps"][0], "box_yaw_rad": row["box_rpy_rad"][2],
                "left_contact": row["palm_contact"]["left"]["in_contact"], "right_contact": row["palm_contact"]["right"]["in_contact"],
                "left_normal_force_N": row["palm_contact"]["left"]["normal_force_N"], "right_normal_force_N": row["palm_contact"]["right"]["normal_force_N"],
                "left_contact_error_m": row["physical_palm"]["left"]["contact_point_error_norm_m"], "right_contact_error_m": row["physical_palm"]["right"]["contact_point_error_norm_m"],
                "left_normal_error_deg": row["physical_palm"]["left"]["normal_error_deg"], "right_normal_error_deg": row["physical_palm"]["right"]["normal_error_deg"],
                "left_distal_error_deg": row["physical_palm"]["left"]["distal_error_deg"], "right_distal_error_deg": row["physical_palm"]["right"]["distal_error_deg"],
                "nonpalm_box_contact_count": len(row["nonpalm_box_contacts"]), "fall": row["fall"],
            })
        with (case_root / "telemetry_200hz.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(compact_rows[0]))
            writer.writeheader()
            writer.writerows(compact_rows)
        raw_arrays = {}
        for source, values in (("box_robot", raw_box_robot), ("box_ground", raw_box_ground)):
            if values:
                for key in values[0]:
                    raw_arrays[f"{source}__{key}"] = np.asarray([entry[key] for entry in values])
        np.savez_compressed(case_root / "raw_physx_rigid_contact_trace.npz", **raw_arrays)
        raw_contact_telemetry = {
            "backend": "PhysX RigidContactView.get_contact_data/get_friction_data",
            "trace": str(case_root / "raw_physx_rigid_contact_trace.npz"),
            "robot_filter_mapping": contact_contract,
            "ground_filter_mapping": ground_contract,
            "read_failures": contact_failures,
        }
        acquisition_summary = {
            "enabled": bool(B2_PRECONTACT_CONTACT_ACQUISITION),
            "duration_s": float(B2_PRECONTACT_DURATION_S) if B2_PRECONTACT_CONTACT_ACQUISITION else 0.0,
            "completed": bool(acquisition_complete),
            "rows": acquisition_rows,
            "root_xy_translation_max_m": float(max((item["root_xy_drift_m"] for item in acquisition_rows), default=0.0)),
            "legal_bilateral_contact": bool(
                acquisition_complete
                and any(item["left_contact"] and item["right_contact"] for item in acquisition_rows)
            ),
        }
        approach_summary = {
            "enabled": bool(B2_APPROACH_ACQUIRE),
            "initial_gap_m": float(B2_APPROACH_INITIAL_GAP_M) if B2_APPROACH_ACQUIRE else 0.0,
            "duration_s": float(B2_APPROACH_DURATION_S) if B2_APPROACH_ACQUIRE else 0.0,
            "completed": bool(approach_complete),
            "rows": approach_rows,
            "left_contact_fraction": float(np.mean([row["left_contact"] for row in approach_rows])) if approach_rows else 0.0,
            "right_contact_fraction": float(np.mean([row["right_contact"] for row in approach_rows])) if approach_rows else 0.0,
            "first_bilateral_contact_s": next((float(row["time_s"]) for row in approach_rows if row["left_contact"] and row["right_contact"]), None),
        }
        output.update({
            "status": "COMPLETE", "rows": rows, "initialization": initialization, "min_clearance": min_clearance,
            "raw_contact_telemetry": raw_contact_telemetry, "box_contract": box_contract, "videos": video_paths,
            "contact_acquisition": acquisition_summary, "approach": approach_summary,
            "checkpoint": {"path": str(PUSH_CHECKPOINT), "sha256": sha256(PUSH_CHECKPOINT), "iteration": checkpoint_iter},
        })
        summary = summarize_case(output)
        output["summary"] = summary
        serializable = dict(output)
        serializable["rows"] = rows[::VIDEO_STRIDE]
        write_json(case_root / f"{case_name}_summary.json", serializable)
        write_json(status_path, {
            "STATUS": "COMPLETE", "stage": "STAGE_B0_B1_RIGID_BOX_CONTACT_PUSH", "case": case_name,
            "B0_STATUS": summary["B0_status"], "route_established": summary["route_established"],
            "training_started": False, "box_dynamic": True,
        })
        return output
    except BaseException as error:
        failure = {
            "stage": "STAGE_B0_B1_RIGID_BOX_CONTACT_PUSH", "case": case_name,
            "exception_type": type(error).__name__, "exception": str(error), "traceback": traceback.format_exc(),
        }
        write_json(case_root / "failure.json", failure)
        write_json(status_path, {"STATUS": "FAILED", "stage": "STAGE_B0_B1_RIGID_BOX_CONTACT_PUSH", "case": case_name, "failure": failure})
        output.update({"status": "FAILED", "failure": failure})
        return output
    finally:
        for writer in locals().get("writers", {}).values():
            try:
                writer.release()
            except Exception:
                pass
        for item in objects:
            try:
                item._clear_callbacks()
                item._invalidate_initialize_callback(None)
            except Exception:
                pass
        try:
            if sim is not None:
                sim.stop()
                sim.clear_all_callbacks()
                sim.clear_instance()
        except Exception:
            pass
        try:
            if app is not None:
                app.close(wait_for_replicator=False, skip_cleanup=False)
        except Exception:
            pass
        gc.collect()


def classify_b0(case_a: dict, case_b: dict) -> dict:
    incomplete = {
        name: case
        for name, case in (("B0_A_CURRENT_LEARNED_UPPER", case_a), ("B0_B_ZERO_UPPER_RESIDUAL", case_b))
        if case.get("status") != "COMPLETE"
    }
    if incomplete:
        return {
            "classification": "B0_EXECUTION_FAILED_NO_PHYSICS_EVIDENCE",
            "reason": "one or more B0 cases failed before completing a real-collider rollout; no upper/lower contact-push conclusion is valid",
            "failed_cases": {
                name: {
                    "exception_type": item.get("failure", {}).get("exception_type"),
                    "exception": item.get("failure", {}).get("exception"),
                }
                for name, item in incomplete.items()
            },
        }
    a = case_a.get("summary", {})
    b = case_b.get("summary", {})
    if a.get("route_established") or b.get("route_established"):
        return {
            "classification": "CONTACT_PUSH_ALREADY_WORKS",
            "reason": "at least one direct real-collider B0 case produced sustained bilateral physical-palm contact and clear positive box motion without fall/non-palm contact",
            "route_case": "B0_A_CURRENT_LEARNED_UPPER" if a.get("route_established") else "B0_B_ZERO_UPPER_RESIDUAL",
        }
    a_dual, b_dual = float(a.get("dual_palm_contact_fraction", 0.0)), float(b.get("dual_palm_contact_fraction", 0.0))
    a_box, b_box = float(a.get("box", {}).get("delta_x_m", 0.0)), float(b.get("box", {}).get("delta_x_m", 0.0))
    if b_dual > a_dual + 0.10 or b_box > a_box + 0.03:
        return {
            "classification": "UPPER_POLICY_LIMIT",
            "reason": "zeroing only the learned upper residual improved the realtime calibrated contact-reference outcome relative to the same lower route",
            "comparison": {"A_dual_contact_fraction": a_dual, "B_dual_contact_fraction": b_dual, "A_box_dx_m": a_box, "B_box_dx_m": b_box},
        }
    return {
        "classification": "LOWER_FORCE_LIMIT",
        "reason": "the shared PUSH lower route did not establish clear forward real-box motion after the zero-upper-residual diagnostic removed learned-upper residual interference",
        "comparison": {"A_dual_contact_fraction": a_dual, "B_dual_contact_fraction": b_dual, "A_box_dx_m": a_box, "B_box_dx_m": b_box},
    }


def load_completed_case(run_root: Path, case_name: str) -> dict | None:
    """Reuse a completed B0 case when A/B need isolated Isaac processes.

    Isaac Sim teardown is not reliably reusable in the same Python process on
    this host.  This helper reads the already-finalized summary only; it never
    reruns or alters that case's telemetry, videos, or contact contract.
    """

    path = run_root / case_name / f"{case_name}_summary.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        return None
    return {"case": case_name, "status": "COMPLETE", "summary": summary, "reused_completed_evidence": True}


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"stage_b0_b1_rigid_box_contact_push_{stamp}")
    parser.add_argument("--only", choices=("A", "B", "both"), default="both")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    status = {
        "STATUS": "RUNNING", "stage": "STAGE_B0_B1_RIGID_BOX_CONTACT_PUSH", "RUN_ROOT": str(run_root),
        "training_started": False, "box": {"dynamic": True, "mass_kg": BOX_MASS_KG, "friction": BOX_FRICTION},
        "forbidden": {"ghost_box": True, "attach": True, "approach": True, "turning": True, "force_curriculum": True},
    }
    write_json(run_root / "status.json", status)
    cases = {}
    if args.only in ("A", "both"):
        cases["B0_A_CURRENT_LEARNED_UPPER"] = rollout_case(args, "B0_A_CURRENT_LEARNED_UPPER", False, run_root)
    if args.only in ("B", "both"):
        if args.only == "B":
            completed_a = load_completed_case(run_root, "B0_A_CURRENT_LEARNED_UPPER")
            if completed_a is not None:
                cases["B0_A_CURRENT_LEARNED_UPPER"] = completed_a
        cases["B0_B_ZERO_UPPER_RESIDUAL"] = rollout_case(args, "B0_B_ZERO_UPPER_RESIDUAL", True, run_root)
    if {"B0_A_CURRENT_LEARNED_UPPER", "B0_B_ZERO_UPPER_RESIDUAL"}.issubset(cases):
        classification = classify_b0(cases["B0_A_CURRENT_LEARNED_UPPER"], cases["B0_B_ZERO_UPPER_RESIDUAL"])
    else:
        classification = {"classification": "PENDING_SECOND_B0_CASE", "reason": "single-case debug invocation"}
    result = {
        "stage": "STAGE_B0_B1_RIGID_BOX_CONTACT_PUSH", "run_root": str(run_root),
        "B0_cases": cases, "B0_classification": classification,
        "B1_started": False,
        "B1_start_condition": "only after a B0 case establishes clear real bilateral-palm forward box motion",
        "NEXT": "START_B1_JOINT_TRAINING" if classification.get("classification") == "CONTACT_PUSH_ALREADY_WORKS" else "STOP_AFTER_B0_EVIDENCE",
    }
    write_json(run_root / "stage_b0_result.json", result)
    status.update({"STATUS": "COMPLETE", "B0_classification": classification, "B1_started": False})
    write_json(run_root / "status.json", status)
    print(f"RUN_ROOT={run_root}")
    print(f"B0_CLASSIFICATION={classification.get('classification')}")
    print("B1_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
