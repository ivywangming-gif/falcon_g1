#!/usr/bin/env python3
"""Offline Stage-A V3 physics and frozen-base policy diagnosis.

This program is deliberately read-only with respect to FALCON policy assets.
It reuses the accepted Z072_BETA06 posture, saved q0/V2 telemetry, the frozen
official ONNX, the official 575-D observation contract, and calibrated palm
frame.  It creates no Isaac simulation, box, contact task, IK solve, or PPO
update.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import osqp
import scipy.sparse as sp
from scipy.spatial import ConvexHull


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
POSTURE = RUNS / "stage_a0_final_pushing_posture_selection_20260809_063251/stage_a0_final_pushing_posture_selection.json"
PALM_FRAME = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
V2_ROOT = RUNS / "stage_a_v2_progressive_push_posture_adapter_20260810_095555"
V2_CONFIG = V2_ROOT / "training/level1_adjusted_std30/resolved_config.yaml"
V2_STATS = V2_ROOT / "training/level1_adjusted_std30/iteration_stats.json"
Q0_CONTACT_TRACE_ROOT = RUNS / "stage_a_v3_physics_and_base_policy_diagnosis_20260810_134246"

OFFICIAL_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DT_CONTROL = 0.020
WALK_START_S = 5.0
WALK_END_S = 9.0
MU_GROUND = 1.0
ROOT_HEIGHT_M = 0.75
WAIST_PITCH_RAD = math.radians(6.0)

DEFAULT_Q = np.asarray(
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0]
    + [0.0] * 14,
    dtype=np.float64,
)
JOINT_NAMES = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)
LOWER_CRITICAL = (0, 3, 4, 6, 9, 10)
FIELD_DIMS = {
    "actions": 29,
    "base_ang_vel": 3,
    "command_ang_vel": 1,
    "command_base_height": 1,
    "command_lin_vel": 2,
    "command_stand": 1,
    "command_waist_dofs": 3,
    "dof_pos": 29,
    "dof_vel": 29,
    "projected_gravity": 3,
    "ref_upper_dof_pos": 14,
}
FRAME_DIM = sum(FIELD_DIMS.values())
HISTORY = 5
FIELD_OFFSETS: dict[str, tuple[int, int]] = {}
_cursor = 0
for _field in sorted(FIELD_DIMS):
    FIELD_OFFSETS[_field] = (_cursor, _cursor + FIELD_DIMS[_field])
    _cursor += FIELD_DIMS[_field]
assert FRAME_DIM == 115 and _cursor == FRAME_DIM


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.asarray(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=np.float64)


def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp_ = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        ((cy * cp, cy * sp_ * sr - sy * cr, cy * sp_ * cr + sy * sr),
         (sy * cp, sy * sp_ * sr + cy * cr, sy * sp_ * cr - cy * sr),
         (-sp_, cp * sr, cp * cr)),
        dtype=np.float64,
    )


def polygon_margin(point: np.ndarray, polygon: np.ndarray) -> float:
    """Positive inside, negative outside; distance is in metres."""
    point = np.asarray(point, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(polygon) < 3:
        return float("nan")
    signs, distances = [], []
    for index in range(len(polygon)):
        a, b = polygon[index], polygon[(index + 1) % len(polygon)]
        edge = b - a
        cross = edge[0] * (point[1] - a[1]) - edge[1] * (point[0] - a[0])
        length = max(float(np.linalg.norm(edge)), 1.0e-12)
        signs.append(cross / length)
        distances.append(abs(cross) / length)
    # ConvexHull provides CCW points. A point inside then has nonnegative
    # cross products for every directed edge.
    inside = min(signs) >= -1.0e-9
    return float(min(distances) if inside else -min(distances))


def hull_polygon(points: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(points) < 3:
        return points
    hull = ConvexHull(points)
    return points[hull.vertices]


def load_candidate() -> dict[str, Any]:
    payload = json.loads(POSTURE.read_text())
    for entry in payload.get("ranked_candidates", []):
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") == "Z072_BETA06":
            return candidate
    raise RuntimeError("Z072_BETA06_NOT_FOUND")


def load_palm_frame() -> dict[str, dict[str, np.ndarray]]:
    payload = json.loads(PALM_FRAME.read_text())
    result = {}
    for side in ("left", "right"):
        rotation = np.asarray(payload[side]["frame_from_link"], dtype=np.float64).copy()
        # This is the already calibrated physical-palm sign convention used in
        # Stage A0/V2, not a newly synthesized palm frame.
        rotation[:, 0] *= -1.0
        rotation[:, 1] *= -1.0
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2.0e-6) or np.linalg.det(rotation) <= 0.0:
            raise RuntimeError(f"INVALID_CALIBRATED_PALM_FRAME:{side}")
        result[side] = {"offset": np.asarray(payload[side]["p_palm_local"], dtype=np.float64), "rotation": rotation}
    return result


def collision_pairs(pin, model, geometry_model, q: np.ndarray) -> set[tuple[str, str]]:
    data, geometry_data = model.createData(), pin.GeometryData(geometry_model)
    pin.computeCollisions(model, data, geometry_model, geometry_data, q, False)
    result: set[tuple[str, str]] = set()
    for index, pair in enumerate(geometry_model.collisionPairs):
        if geometry_data.collisionResults[index].isCollision():
            first = geometry_model.geometryObjects[pair.first].name
            second = geometry_model.geometryObjects[pair.second].name
            result.add(tuple(sorted((first, second))))
    return result


@dataclass
class ContactPoint:
    side: str
    position: np.ndarray
    foot_origin: np.ndarray
    frame_id: int


@dataclass
class QPResult:
    feasible: bool
    status: str
    tau: np.ndarray | None
    forces: np.ndarray | None
    contact_points: list[ContactPoint]
    residual_inf: float | None
    metrics: dict[str, Any]


class G1Dynamics:
    """Pinocchio/OSQP contact-feasibility model using actual foot spheres."""

    def __init__(self) -> None:
        sys.path.insert(0, str(REPO / "src"))
        import pinocchio as pin
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.geometry_model = pin.buildGeomFromUrdf(
            self.model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)]
        )
        self.geometry_data = pin.GeometryData(self.geometry_model)
        self.frame_ids = {side: self.model.getFrameId(f"{side}_ankle_roll_link") for side in ("left", "right")}
        self.hand_frame_ids = {side: self.model.getFrameId(f"{side}_rubber_hand") for side in ("left", "right")}
        self.joint_q = []
        self.joint_v = []
        for name in JOINT_NAMES:
            joint_id = self.model.getJointId(f"{name}_joint")
            self.joint_q.append(self.model.joints[joint_id].idx_q)
            self.joint_v.append(self.model.joints[joint_id].idx_v)
        self.joint_q = np.asarray(self.joint_q, dtype=np.int64)
        self.joint_v = np.asarray(self.joint_v, dtype=np.int64)
        urdf_effort = np.asarray([self.model.effortLimit[index] for index in self.joint_v], dtype=np.float64)
        falcon_effort = np.asarray(JOINT_EFFORT_LIMIT, dtype=np.float64)
        self.falcon_effort_90 = 0.90 * falcon_effort
        self.effort_limit = np.minimum(urdf_effort, self.falcon_effort_90)
        self.urdf_effort = urdf_effort
        self.selection = np.zeros((self.model.nv, 29), dtype=np.float64)
        for official_index, velocity_index in enumerate(self.joint_v):
            self.selection[velocity_index, official_index] = 1.0

    def q_free(self, q29: np.ndarray, root_position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        q = self.pin.neutral(self.model)
        q[:3] = np.asarray(root_position, dtype=np.float64)
        q[3:7] = self.pin.Quaternion(np.asarray(rotation, dtype=np.float64)).coeffs()
        q[self.joint_q] = np.asarray(q29, dtype=np.float64)
        return q

    def v_free(self, qd29: np.ndarray, root_linear_body: np.ndarray | None = None, root_angular_body: np.ndarray | None = None) -> np.ndarray:
        v = np.zeros(self.model.nv, dtype=np.float64)
        if root_linear_body is not None:
            v[:3] = root_linear_body
        if root_angular_body is not None:
            v[3:6] = root_angular_body
        v[self.joint_v] = np.asarray(qd29, dtype=np.float64)
        return v

    def a_free(self, qdd29: np.ndarray, root_linear_body: np.ndarray | None = None, root_angular_body: np.ndarray | None = None) -> np.ndarray:
        a = np.zeros(self.model.nv, dtype=np.float64)
        if root_linear_body is not None:
            a[:3] = root_linear_body
        if root_angular_body is not None:
            a[3:6] = root_angular_body
        a[self.joint_v] = np.asarray(qdd29, dtype=np.float64)
        return a

    def _update(self, q: np.ndarray, v: np.ndarray | None = None, a: np.ndarray | None = None) -> None:
        if v is None:
            v = np.zeros(self.model.nv, dtype=np.float64)
        if a is None:
            a = np.zeros(self.model.nv, dtype=np.float64)
        self.pin.forwardKinematics(self.model, self.data, q, v, a)
        self.pin.computeJointJacobians(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        self.pin.updateGeometryPlacements(self.model, self.data, self.geometry_model, self.geometry_data, q)

    def contact_points(self, q: np.ndarray, enabled_sides: tuple[str, ...]) -> list[ContactPoint]:
        self._update(q)
        result: list[ContactPoint] = []
        for side in enabled_sides:
            frame_id = self.frame_ids[side]
            foot = self.data.oMf[frame_id]
            prefix = f"{side}_ankle_roll_link_"
            for index, geometry in enumerate(self.geometry_model.geometryObjects):
                if not geometry.name.startswith(prefix) or not hasattr(geometry.geometry, "radius"):
                    continue
                placement = self.geometry_data.oMg[index]
                radius = float(geometry.geometry.radius)
                point = placement.translation + placement.rotation @ np.asarray((0.0, 0.0, -radius))
                result.append(ContactPoint(side, point, foot.translation.copy(), frame_id))
        if not result:
            raise RuntimeError(f"FOOT_COLLISION_POINTS_MISSING:{enabled_sides}")
        return result

    def _point_force_map(self, frame_id: int, point: np.ndarray) -> np.ndarray:
        frame = self.data.oMf[frame_id]
        jacobian = self.pin.getFrameJacobian(
            self.model, self.data, frame_id, self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        # Pinocchio's LOCAL_WORLD_ALIGNED frame Jacobian is [linear; angular],
        # matching the existing Stage-A FK Jacobian use. A force at an offset
        # contributes the associated moment r x f to virtual work.
        return jacobian[:3].T + jacobian[3:].T @ skew(np.asarray(point) - frame.translation)

    def palm_force_map(self, q: np.ndarray, palm_frame: dict[str, dict[str, np.ndarray]], side: str) -> np.ndarray:
        self._update(q)
        frame_id = self.hand_frame_ids[side]
        hand = self.data.oMf[frame_id]
        point = hand.translation + hand.rotation @ palm_frame[side]["offset"]
        return self._point_force_map(frame_id, point)

    def com_and_support(self, q: np.ndarray, contact_points: list[ContactPoint]) -> tuple[np.ndarray, np.ndarray, float]:
        self._update(q)
        com = self.pin.centerOfMass(self.model, self.data, q).copy()
        polygon = hull_polygon(np.asarray([point.position[:2] for point in contact_points], dtype=np.float64))
        return com, polygon, polygon_margin(com[:2], polygon)

    def solve(
        self,
        q: np.ndarray,
        v: np.ndarray,
        a: np.ndarray,
        enabled_sides: tuple[str, ...],
        known_force_maps: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> QPResult:
        self._update(q, v, a)
        contacts = self.contact_points(q, enabled_sides)
        force_maps = [self._point_force_map(point.frame_id, point.position) for point in contacts]
        contact_matrix = np.concatenate(force_maps, axis=1)
        rhs = self.pin.rnea(self.model, self.data, q, v, a).copy()
        for force_map, force in known_force_maps or []:
            rhs -= force_map @ np.asarray(force, dtype=np.float64)

        variable_count = 29 + 3 * len(contacts)
        equality = np.concatenate((self.selection, contact_matrix), axis=1)
        p_diag = np.concatenate((1.0 / np.square(np.maximum(self.effort_limit, 1.0)), np.full(3 * len(contacts), 1.0e-6)))
        p_matrix = sp.diags(p_diag, format="csc")
        q_linear = np.zeros(variable_count, dtype=np.float64)

        lower = np.full(variable_count, -np.inf, dtype=np.float64)
        upper = np.full(variable_count, np.inf, dtype=np.float64)
        lower[:29] = -self.effort_limit
        upper[:29] = self.effort_limit
        for index in range(len(contacts)):
            lower[29 + 3 * index + 2] = 0.0

        rows = [equality, np.eye(variable_count)]
        lows = [rhs, lower]
        highs = [rhs, upper]
        friction_rows = []
        for index in range(len(contacts)):
            base = 29 + 3 * index
            for axis in (0, 1):
                for sign in (-1.0, 1.0):
                    row = np.zeros(variable_count, dtype=np.float64)
                    row[base + axis] = sign
                    row[base + 2] = -MU_GROUND
                    friction_rows.append(row)
        if friction_rows:
            rows.append(np.vstack(friction_rows))
            lows.append(np.full(len(friction_rows), -np.inf, dtype=np.float64))
            highs.append(np.zeros(len(friction_rows), dtype=np.float64))
        a_matrix = sp.csc_matrix(np.vstack(rows))
        lower_bound = np.concatenate(lows)
        upper_bound = np.concatenate(highs)

        solver = osqp.OSQP()
        solver.setup(P=p_matrix, q=q_linear, A=a_matrix, l=lower_bound, u=upper_bound, eps_abs=1.0e-6, eps_rel=1.0e-6, max_iter=20000, polish=True, verbose=False)
        answer = solver.solve()
        status = str(answer.info.status)
        if answer.x is None or "solved" not in status.lower():
            return QPResult(False, status, None, None, contacts, None, {"solver_status": status})
        result = np.asarray(answer.x, dtype=np.float64)
        tau = result[:29]
        forces = result[29:].reshape(len(contacts), 3)
        residual = float(np.max(np.abs(equality @ result - rhs)))
        metrics = self.contact_metrics(q, contacts, forces, tau)
        metrics.update({"solver_status": status, "equality_residual_inf": residual})
        return QPResult(residual <= 2.0e-4, status, tau, forces, contacts, residual, metrics)

    def contact_metrics(self, q: np.ndarray, contacts: list[ContactPoint], forces: np.ndarray, tau: np.ndarray) -> dict[str, Any]:
        com, support_polygon, support_margin = self.com_and_support(q, contacts)
        by_side: dict[str, dict[str, Any]] = {}
        friction_margins = []
        cop_margins = []
        for side in ("left", "right"):
            ids = [index for index, item in enumerate(contacts) if item.side == side]
            if not ids:
                continue
            points = np.asarray([contacts[index].position for index in ids], dtype=np.float64)
            local_forces = forces[ids]
            resultant = local_forces.sum(axis=0)
            fz = local_forces[:, 2]
            if float(fz.sum()) > 1.0e-8:
                cop = (points[:, :2] * fz[:, None]).sum(axis=0) / float(fz.sum())
            else:
                cop = np.asarray((np.nan, np.nan))
            polygon = hull_polygon(points[:, :2])
            cop_margin = polygon_margin(cop, polygon) if np.isfinite(cop).all() else float("nan")
            cop_margins.append(cop_margin)
            for force in local_forces:
                friction_margins.extend((MU_GROUND * force[2] - abs(force[0]), MU_GROUND * force[2] - abs(force[1])))
            by_side[side] = {
                "ground_reaction_N": resultant,
                "cop_world_xy_m": cop,
                "cop_margin_m": cop_margin,
                "contact_polygon_world_xy_m": polygon,
                "corner_forces_N": local_forces,
            }
        torque_margin = self.effort_limit - np.abs(tau)
        limiting = int(np.argmin(torque_margin))
        return {
            "com_world_m": com,
            "support_polygon_world_xy_m": support_polygon,
            "com_support_margin_m": support_margin,
            "by_foot": by_side,
            "min_cop_margin_m": float(np.nanmin(cop_margins)) if cop_margins else float("nan"),
            "min_friction_margin_N": float(min(friction_margins)) if friction_margins else float("nan"),
            "torque_margin_Nm": torque_margin,
            "min_torque_margin_Nm": float(torque_margin[limiting]),
            "min_torque_margin_fraction": float(torque_margin[limiting] / max(self.effort_limit[limiting], 1.0e-9)),
            "limiting_joint": JOINT_NAMES[limiting],
            "tau_Nm": tau,
        }


def static_kinematic_recheck(candidate: dict[str, Any], palm_frame: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO / "src"))
    import pinocchio as pin
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER

    q = np.asarray(candidate["full_q_29d"], dtype=np.float64)
    upper = np.asarray(candidate["upper_q_14d"], dtype=np.float64)
    if q.shape != (29,) or upper.shape != (14,) or not np.allclose(q[15:], upper, atol=1.0e-12):
        raise RuntimeError("Z072_BETA06_FULL_Q_PROVENANCE_MISMATCH")
    limits_ok = bool(np.all(q >= np.asarray(JOINT_POS_LOWER, dtype=np.float64)) and np.all(q <= np.asarray(JOINT_POS_UPPER, dtype=np.float64)))
    model = pin.buildModelFromUrdf(str(URDF))
    geometry = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)])
    geometry.addAllCollisionPairs()
    baseline = collision_pairs(pin, model, geometry, DEFAULT_Q)
    current = collision_pairs(pin, model, geometry, q)
    new_pairs = sorted(current - baseline)
    source_fk = candidate["pinocchio_physical_palm_fk"]
    jacobian = candidate["jacobian"]
    return {
        "candidate_id": candidate["candidate_id"],
        "full_q_29d": q,
        "upper_q_14d": upper,
        "waist_pitch_rad": float(q[14]),
        "joint_limits_pass": limits_ok and bool(candidate.get("joint_limits_pass")),
        "minimum_joint_margin_rad": float(candidate["joint_limit_margin_min_rad"]),
        "self_collision_pass": not new_pairs and bool(candidate.get("self_collision_pass")),
        "new_self_collision_pairs": new_pairs,
        "calibrated_physical_palm_fk_source": str(POSTURE),
        "calibrated_palm_frame": str(PALM_FRAME),
        "palm": source_fk,
        "jacobian": jacobian,
        "static_pose_contract": "Stage A0 full_q_29d for static QP; no new IK/search. Dynamic analysis substitutes only waist+upper into q0 gait lower/base trajectory.",
        "palm_frame_loaded": {side: {"offset_local_m": palm_frame[side]["offset"], "rotation_from_link": palm_frame[side]["rotation"]} for side in ("left", "right")},
    }


def static_dynamics(dynamics: G1Dynamics, candidate: dict[str, Any], palm_frame: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    q29 = np.asarray(candidate["full_q_29d"], dtype=np.float64)
    q = dynamics.q_free(q29, np.asarray((0.0, 0.0, ROOT_HEIGHT_M)), np.eye(3))
    zero = np.zeros(dynamics.model.nv, dtype=np.float64)
    load_rows = []
    for load_per_hand in (0.0, 10.0, 20.0, 30.0, 40.0):
        known = []
        if load_per_hand > 0.0:
            for side in ("left", "right"):
                known.append((dynamics.palm_force_map(q, palm_frame, side), np.asarray((-load_per_hand, 0.0, 0.0))))
        result = dynamics.solve(q, zero, zero, ("left", "right"), known)
        row: dict[str, Any] = {
            "symmetric_minus_x_reaction_per_hand_N": load_per_hand,
            "feasible": result.feasible,
            "solver_status": result.status,
            "equality_residual_inf": result.residual_inf,
        }
        if result.feasible:
            row.update(result.metrics)
        load_rows.append(row)
    no_load = load_rows[0]
    feasible_levels = [row["symmetric_minus_x_reaction_per_hand_N"] for row in load_rows if row["feasible"]]
    return {
        "equilibrium_equation": "h(q) = S^T tau + J_L^T f_L + J_R^T f_R; each physical foot collision sphere is a unilateral friction-cone contact point.",
        "ground_friction_mu": MU_GROUND,
        "ground_friction_provenance": str(FALCON / "humanoidverse/config/terrain/terrain_locomotion_plane.yaml"),
        "contact_geometry": "Four actual ankle-roll collision spheres per foot, from g1_29dof_fakehand.urdf; sphere-bottom contact points form the support polygon/CoP constraints.",
        "effort_limits": {
            "urdf_Nm": dynamics.urdf_effort,
            "falcon_0p9_Nm": dynamics.falcon_effort_90,
            "effective_Nm": dynamics.effort_limit,
            "rule": "min(URDF effort limit, 0.9 * CP1 FALCON effort limit)",
            "joint_order": JOINT_NAMES,
        },
        "no_hand_load": no_load,
        "symmetric_palm_reaction_sweep": load_rows,
        "max_feasible_symmetric_minus_x_per_hand_N": max(feasible_levels) if feasible_levels else None,
        "static_status": "FEASIBLE" if bool(no_load.get("feasible")) else "INFEASIBLE",
    }


def parse_vector(value: str, expected: int | None = None) -> np.ndarray:
    result = np.asarray(json.loads(value), dtype=np.float64)
    if expected is not None and result.shape != (expected,):
        raise RuntimeError(f"TELEMETRY_VECTOR_SHAPE:{result.shape}:expected={expected}")
    return result


def load_rollout(actor_obs_path: Path, telemetry_path: Path, label: str) -> dict[str, Any]:
    actor_obs = np.asarray(np.load(actor_obs_path)["actor_obs"], dtype=np.float64)
    if actor_obs.ndim != 2 or actor_obs.shape[1] != FRAME_DIM * HISTORY:
        raise RuntimeError(f"ACTOR_OBS_CONTRACT_INVALID:{actor_obs_path}:{actor_obs.shape}")
    with telemetry_path.open(newline="") as stream:
        telemetry = list(csv.DictReader(stream))
    # Telemetry is recorded every 5 ms and observation snapshots every four
    # physics steps. These are the same 11 s rollout timestamps.
    sampled = telemetry[::4]
    if len(sampled) != len(actor_obs):
        raise RuntimeError(f"TELEMETRY_OBS_ALIGNMENT_FAILURE:{label}:{len(sampled)}!={len(actor_obs)}")
    frames = actor_obs.reshape(len(actor_obs), HISTORY, FRAME_DIM)[:, -1, :]
    pos_start, pos_end = FIELD_OFFSETS["dof_pos"]
    vel_start, vel_end = FIELD_OFFSETS["dof_vel"]
    q29 = frames[:, pos_start:pos_end] + DEFAULT_Q[None, :]
    # The deployed FALCON observation scale for dof_vel is 0.05.
    qd29 = frames[:, vel_start:vel_end] / 0.05
    root_position = np.asarray(
        [[float(row["root_x_m"]), float(row["root_y_m"]), float(row["root_z_m"])] for row in sampled], dtype=np.float64
    )
    rpy = np.asarray(
        [[float(row["root_roll_rad"]), float(row["root_pitch_rad"]), float(row["root_yaw_rad"])] for row in sampled], dtype=np.float64
    )
    rotation = np.asarray([rpy_to_rotation(*item) for item in rpy], dtype=np.float64)
    time_s = np.asarray([float(row["time_s"]) for row in sampled], dtype=np.float64)
    action = np.asarray([parse_vector(row["policy_action_29d"], 29) for row in sampled], dtype=np.float64)
    delta = np.asarray([parse_vector(row["adapter_delta_29d"], 29) for row in sampled], dtype=np.float64)
    foot_contact_force = None
    if "left_foot_net_contact_force_w_N" in sampled[0]:
        foot_contact_force = {
            side: np.asarray([parse_vector(row[f"{side}_foot_net_contact_force_w_N"], 3) for row in sampled], dtype=np.float64)
            for side in ("left", "right")
        }
    return {
        "label": label,
        "actor_obs_path": str(actor_obs_path),
        "telemetry_path": str(telemetry_path),
        "actor_obs": actor_obs,
        "frames": frames,
        "time_s": time_s,
        "phase": np.asarray([row["phase"] for row in sampled]),
        "q29": q29,
        "qd29": qd29,
        "root_position": root_position,
        "rpy": rpy,
        "rotation": rotation,
        "root_vx": np.asarray([float(row["vx_mps"]) for row in sampled], dtype=np.float64),
        "root_vy": np.asarray([float(row["vy_mps"]) for row in sampled], dtype=np.float64),
        "root_wz": np.asarray([float(row["wz_rps"]) for row in sampled], dtype=np.float64),
        "action": action,
        "adapter_delta": delta,
        "foot_contact_force_w": foot_contact_force,
        "lower_pd_target": np.asarray([parse_vector(row["lower_pd_target_15d"], 15) for row in sampled], dtype=np.float64),
        "pd_target_waist": np.asarray([float(row["waist_pd_target_rad"]) for row in sampled], dtype=np.float64),
        "waist_actual": np.asarray([float(row["waist_pitch_actual_rad"]) for row in sampled], dtype=np.float64),
        "waist_torque": np.asarray([float(row["waist_torque_Nm"]) for row in sampled], dtype=np.float64),
    }


def finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.gradient(values, dt, axis=0, edge_order=1)


def world_angular_velocity(rotations: np.ndarray, dt: float) -> np.ndarray:
    result = np.zeros((len(rotations), 3), dtype=np.float64)
    for index in range(len(rotations)):
        low = max(0, index - 1)
        high = min(len(rotations) - 1, index + 1)
        delta_t = max((high - low) * dt, 1.0e-9)
        r_delta = rotations[high] @ rotations[low].T
        # First-order skew extraction is stable at the small control-step yaw
        # increments in the saved locomotion telemetry.
        result[index] = np.asarray((r_delta[2, 1] - r_delta[1, 2], r_delta[0, 2] - r_delta[2, 0], r_delta[1, 0] - r_delta[0, 1])) / (2.0 * delta_t)
    return result


def free_trajectory(dynamics: G1Dynamics, rollout: dict[str, Any], q29: np.ndarray, qd29: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q29 = np.asarray(q29, dtype=np.float64)
    qd29 = np.asarray(rollout["qd29"] if qd29 is None else qd29, dtype=np.float64)
    positions = rollout["root_position"]
    rotations = rollout["rotation"]
    linear_world = finite_difference(positions, DT_CONTROL)
    angular_world = world_angular_velocity(rotations, DT_CONTROL)
    linear_body = np.einsum("nij,nj->ni", np.transpose(rotations, (0, 2, 1)), linear_world)
    angular_body = np.einsum("nij,nj->ni", np.transpose(rotations, (0, 2, 1)), angular_world)
    linear_accel_body = finite_difference(linear_body, DT_CONTROL)
    angular_accel_body = finite_difference(angular_body, DT_CONTROL)
    qdd29 = finite_difference(qd29, DT_CONTROL)
    q = np.asarray([dynamics.q_free(q29[index], positions[index], rotations[index]) for index in range(len(q29))])
    v = np.asarray([dynamics.v_free(qd29[index], linear_body[index], angular_body[index]) for index in range(len(q29))])
    a = np.asarray([dynamics.a_free(qdd29[index], linear_accel_body[index], angular_accel_body[index]) for index in range(len(q29))])
    return q, v, a


def contact_schedule(
    dynamics: G1Dynamics,
    q: np.ndarray,
    time_s: np.ndarray,
    measured_forces: dict[str, np.ndarray] | None = None,
) -> tuple[list[tuple[str, ...]], dict[str, Any]]:
    if measured_forces is not None:
        schedule = []
        for index in range(len(q)):
            enabled = tuple(side for side in ("left", "right") if float(measured_forces[side][index, 2]) > 1.0)
            if not enabled:
                # Preserve a conservative unilateral support assumption for a
                # numerically zero-force transition frame.
                enabled = ("left",) if measured_forces["left"][index, 2] >= measured_forces["right"][index, 2] else ("right",)
            schedule.append(enabled)
        return schedule, {
            "source": "exact saved q0 ContactSensor net_forces_w trace",
            "contact_threshold": "vertical net force Fz > 1 N, matching FALCON stance contact logic",
            "measured_force_fields": ["left_foot_net_contact_force_w_N", "right_foot_net_contact_force_w_N"],
            "walk_contact_counts": {side: int(sum(side in schedule[index] for index in np.flatnonzero((time_s >= WALK_START_S) & (time_s <= WALK_END_S)))) for side in ("left", "right")},
        }
    heights = {side: np.zeros(len(q), dtype=np.float64) for side in ("left", "right")}
    for index, state in enumerate(q):
        for side in ("left", "right"):
            points = dynamics.contact_points(state, (side,))
            heights[side][index] = min(point.position[2] for point in points)
    walk = (time_s >= WALK_START_S) & (time_s <= WALK_END_S)
    thresholds = {side: float(np.percentile(heights[side][walk], 35.0) + 0.012) for side in ("left", "right")}
    schedule: list[tuple[str, ...]] = []
    for index in range(len(q)):
        enabled = tuple(side for side in ("left", "right") if heights[side][index] <= thresholds[side])
        if not enabled:
            enabled = ("left",) if heights["left"][index] <= heights["right"][index] else ("right",)
        schedule.append(enabled)
    provenance = {
        "source": "trusted official q0 vx=0.3 trajectory foot collision geometry",
        "rule": "Each foot is scheduled when its actual collision-sphere bottom is within percentile35(walk height)+12mm; at least the lower foot remains enabled.",
        "height_thresholds_m": thresholds,
        "left_height_min_max_m": [float(heights["left"].min()), float(heights["left"].max())],
        "right_height_min_max_m": [float(heights["right"].min()), float(heights["right"].max())],
        "walk_contact_counts": {side: int(sum(side in schedule[index] for index in np.flatnonzero(walk))) for side in ("left", "right")},
    }
    return schedule, provenance


def frame_feasibility(
    dynamics: G1Dynamics,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    schedule: list[tuple[str, ...]],
    time_s: np.ndarray,
    phase: np.ndarray,
    label: str,
) -> dict[str, Any]:
    walk_ids = np.flatnonzero((time_s >= WALK_START_S) & (time_s <= WALK_END_S))
    rows = []
    for index in walk_ids:
        result = dynamics.solve(q[index], v[index], a[index], schedule[index])
        row: dict[str, Any] = {
            "index": int(index), "time_s": float(time_s[index]), "phase": str(phase[index]),
            "support": "+".join(schedule[index]), "feasible": result.feasible, "solver_status": result.status,
        }
        if result.feasible:
            row.update(result.metrics)
        rows.append(row)
    feasible = [row for row in rows if row["feasible"]]
    if feasible:
        min_tau = min(feasible, key=lambda row: row["min_torque_margin_Nm"])
        min_friction = min(feasible, key=lambda row: row["min_friction_margin_N"])
        min_cop = min(feasible, key=lambda row: row["min_cop_margin_m"])
        min_support = min(feasible, key=lambda row: row["com_support_margin_m"])
        difficult_counts: dict[str, int] = {}
        for row in feasible:
            difficult_counts[row["limiting_joint"]] = difficult_counts.get(row["limiting_joint"], 0) + 1
        hard_joint = max(difficult_counts, key=difficult_counts.get)
    else:
        min_tau = min_friction = min_cop = min_support = None
        difficult_counts, hard_joint = {}, None
    return {
        "label": label,
        "analysis": "Offline inverse-dynamics/contact-wrench feasibility. The q0 base/lower trajectory and its derived foot-contact schedule are held fixed; only waist+upper are replaced for the target case. This is not a claim that a future learned policy must keep the original gait.",
        "walk_window_s": [WALK_START_S, WALK_END_S],
        "frames": rows,
        "frame_count": len(rows),
        "feasible_frame_fraction": float(len(feasible) / max(len(rows), 1)),
        "min_torque_margin_Nm": None if min_tau is None else float(min_tau["min_torque_margin_Nm"]),
        "min_torque_margin_fraction": None if min_tau is None else float(min_tau["min_torque_margin_fraction"]),
        "limiting_joint_at_min_torque": None if min_tau is None else min_tau["limiting_joint"],
        "min_friction_margin_N": None if min_friction is None else float(min_friction["min_friction_margin_N"]),
        "min_cop_margin_m": None if min_cop is None else float(min_cop["min_cop_margin_m"]),
        "min_com_support_margin_m": None if min_support is None else float(min_support["com_support_margin_m"]),
        "most_frequent_limiting_joint": hard_joint,
        "limiting_joint_frame_counts": difficult_counts,
    }


def dynamic_target_feasibility(dynamics: G1Dynamics, candidate: dict[str, Any], q0: dict[str, Any]) -> dict[str, Any]:
    q0_free, q0_v, q0_a = free_trajectory(dynamics, q0, q0["q29"])
    schedule, schedule_provenance = contact_schedule(dynamics, q0_free, q0["time_s"], q0.get("foot_contact_force_w"))
    target_q29 = q0["q29"].copy()
    target_q29[:, 14] = WAIST_PITCH_RAD
    target_q29[:, 15:] = np.asarray(candidate["upper_q_14d"], dtype=np.float64)
    target_qd = q0["qd29"].copy()
    target_qd[:, 14:] = 0.0
    target_q, target_v, target_a = free_trajectory(dynamics, q0, target_q29, target_qd)
    # Holding the prescribed upper body at a fixed target gives zero upper
    # velocity/acceleration. Lower/base derivatives remain from trusted q0.
    q0_result = frame_feasibility(dynamics, q0_free, q0_v, q0_a, schedule, q0["time_s"], q0["phase"], "q0_reconstruction")
    target_result = frame_feasibility(dynamics, target_q, target_v, target_a, schedule, q0["time_s"], q0["phase"], "q0_gait_plus_Z072_BETA06_waist6")
    return {
        "q0_reconstruction": q0_result,
        "target": target_result,
        "contact_schedule_provenance": schedule_provenance,
        "target_upper_q_14d": candidate["upper_q_14d"],
        "target_waist_pitch_rad": WAIST_PITCH_RAD,
        "target_com_world_m": np.asarray([row["com_world_m"] if row["feasible"] else [np.nan, np.nan, np.nan] for row in target_result["frames"]]),
        "q0_com_world_m": np.asarray([row["com_world_m"] if row["feasible"] else [np.nan, np.nan, np.nan] for row in q0_result["frames"]]),
    }


def support_foot_slip(dynamics: G1Dynamics, q: np.ndarray, schedule: list[tuple[str, ...]]) -> np.ndarray:
    positions = np.zeros((len(q), 2), dtype=np.float64)
    for index, state in enumerate(q):
        contacts = dynamics.contact_points(state, schedule[index])
        positions[index] = np.mean([point.position[:2] for point in contacts], axis=0)
    return np.linalg.norm(finite_difference(positions, DT_CONTROL), axis=1)


def forensic_rollout(dynamics: G1Dynamics, rollout: dict[str, Any]) -> dict[str, Any]:
    q, v, a = free_trajectory(dynamics, rollout, rollout["q29"])
    schedule, schedule_provenance = contact_schedule(dynamics, q, rollout["time_s"])
    feasibility = frame_feasibility(dynamics, q, v, a, schedule, rollout["time_s"], rollout["phase"], rollout["label"])
    by_index = {row["index"]: row for row in feasibility["frames"]}
    slip = support_foot_slip(dynamics, q, schedule)
    walk_ids = np.flatnonzero((rollout["time_s"] >= WALK_START_S) & (rollout["time_s"] <= WALK_END_S))
    reverse_ids = [int(index) for index in walk_ids if rollout["root_vx"][index] < -0.02]
    reverse_index = reverse_ids[0] if reverse_ids else None
    event_times: dict[str, float | None] = {"balance": None, "torque_saturation": None, "friction": None, "foot_contact_slip": None}
    for index in walk_ids:
        row = by_index[index]
        if not row["feasible"]:
            if event_times["balance"] is None:
                event_times["balance"] = float(rollout["time_s"][index])
            continue
        if event_times["balance"] is None and (row["com_support_margin_m"] < -0.005 or row["min_cop_margin_m"] < -0.005):
            event_times["balance"] = float(rollout["time_s"][index])
        if event_times["torque_saturation"] is None and row["min_torque_margin_fraction"] <= 0.02:
            event_times["torque_saturation"] = float(rollout["time_s"][index])
        if event_times["friction"] is None and row["min_friction_margin_N"] < -1.0e-4:
            event_times["friction"] = float(rollout["time_s"][index])
        if event_times["foot_contact_slip"] is None and slip[index] > 0.20:
            event_times["foot_contact_slip"] = float(rollout["time_s"][index])
    before_reverse = {key: value for key, value in event_times.items() if value is not None and (reverse_index is None or value <= rollout["time_s"][reverse_index])}
    if before_reverse:
        first = min(before_reverse, key=before_reverse.get)
        classification = {
            "balance": "BALANCE_OR_COP_FIRST",
            "torque_saturation": "TORQUE_SATURATION_FIRST",
            "friction": "FOOT_CONTACT_FRICTION_FIRST",
            "foot_contact_slip": "FOOT_CONTACT_SLIP_FIRST",
        }[first]
    else:
        classification = "POLICY_ACTION_FIRST_OR_UNOBSERVED_PHYSX_CONTACT"
    command_error = rollout["lower_pd_target"] - rollout["q29"][:, :15]
    row: dict[str, Any] = {
        "label": rollout["label"],
        "contact_schedule_provenance": schedule_provenance,
        "dynamic_feasibility": feasibility,
        "first_reverse_time_s": None if reverse_index is None else float(rollout["time_s"][reverse_index]),
        "first_events_before_or_at_reverse": event_times,
        "first_loss_classification": classification,
        "support_foot_slip_mps_walk_median_max": [float(np.median(slip[walk_ids])), float(np.max(slip[walk_ids]))],
        "root_sagittal_momentum_kg_mps_walk_min_max": [
            float(dynamics.pin.computeTotalMass(dynamics.model) * np.min(finite_difference(rollout["root_position"][:, 0], DT_CONTROL)[walk_ids])),
            float(dynamics.pin.computeTotalMass(dynamics.model) * np.max(finite_difference(rollout["root_position"][:, 0], DT_CONTROL)[walk_ids])),
        ],
        "waist_target_actual_error_rad_walk": {
            "target_median": float(np.median(rollout["lower_pd_target"][walk_ids, 14])),
            "actual_median": float(np.median(rollout["q29"][walk_ids, 14])),
            "error_mae": float(np.mean(np.abs(command_error[walk_ids, 14]))),
        },
        "sagittal_joint_pd_error_rad_walk": {
            JOINT_NAMES[index]: {
                "target_median": float(np.median(rollout["lower_pd_target"][walk_ids, index])),
                "actual_median": float(np.median(rollout["q29"][walk_ids, index])),
                "mae": float(np.mean(np.abs(command_error[walk_ids, index]))),
                "max": float(np.max(np.abs(command_error[walk_ids, index]))),
            }
            for index in (0, 3, 4, 6, 9, 10, 14)
        },
        "estimated_tau_saturation_percent_walk": 100.0 * float(sum(
            row.get("min_torque_margin_fraction", 1.0) <= 0.02 for row in feasibility["frames"]
        ) / max(len(feasibility["frames"]), 1)),
        "combined_action_delta_l2_walk_median_max": [
            float(np.median(np.linalg.norm(np.diff(rollout["action"][walk_ids], axis=0), axis=1))),
            float(np.max(np.linalg.norm(np.diff(rollout["action"][walk_ids], axis=0), axis=1))),
        ],
        "adapter_delta_action_l2_walk_median_max": [
            float(np.median(np.linalg.norm(np.diff(rollout["adapter_delta"][walk_ids], axis=0), axis=1))),
            float(np.max(np.linalg.norm(np.diff(rollout["adapter_delta"][walk_ids], axis=0), axis=1))),
        ],
        "notes": "Torque/CoP/slip are offline Pinocchio reconstructions from saved telemetry, not a replacement for PhysX contact impulses. The classification is limited to signals observable from the saved rollout.",
    }
    return row


def neutralize_refs(observation: np.ndarray) -> np.ndarray:
    result = np.asarray(observation, dtype=np.float32).copy()
    waist_start, waist_end = FIELD_OFFSETS["command_waist_dofs"]
    upper_start, upper_end = FIELD_OFFSETS["ref_upper_dof_pos"]
    for frame in range(HISTORY):
        offset = frame * FRAME_DIM
        result[offset + waist_start:offset + waist_end] = 0.0
        result[offset + upper_start:offset + upper_end] = 0.0
    return result


def defaultize_frozen_base_proprioception(observation: np.ndarray) -> np.ndarray:
    """Only for frozen-base C; the adapter never receives this altered state."""
    result = neutralize_refs(observation)
    pos_start, _ = FIELD_OFFSETS["dof_pos"]
    vel_start, _ = FIELD_OFFSETS["dof_vel"]
    for frame in range(HISTORY):
        offset = frame * FRAME_DIM
        # dof_pos is q - default_q, so q0/default is zero. dof_vel is scaled
        # but its default value is also zero.
        result[offset + pos_start + 14:offset + pos_start + 29] = 0.0
        result[offset + vel_start + 14:offset + vel_start + 29] = 0.0
    return result


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(denom, 1.0e-12)


def base_ood_sensitivity(q0: dict[str, Any], trials: list[dict[str, Any]]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO / "src"))
    from falcon_g1.cp1_policy import OnnxReferencePolicy

    policy = OnnxReferencePolicy(ONNX)
    walk = np.flatnonzero((q0["time_s"] >= WALK_START_S) & (q0["time_s"] <= WALK_END_S))

    def infer(rows: np.ndarray) -> np.ndarray:
        return np.asarray([policy(np.asarray(row, dtype=np.float32).reshape(1, -1))[0] for row in rows], dtype=np.float64)

    q0_action = infer(q0["actor_obs"][walk])[:, :15]
    output_trials = []
    for trial in trials:
        real = trial["actor_obs"][walk]
        a = infer(real)[:, :15]
        b = infer(np.asarray([neutralize_refs(row) for row in real], dtype=np.float32))[:, :15]
        c = infer(np.asarray([defaultize_frozen_base_proprioception(row) for row in real], dtype=np.float32))[:, :15]

        def compare(name: str, action: np.ndarray) -> dict[str, Any]:
            diff = action - q0_action
            critical = diff[:, LOWER_CRITICAL]
            return {
                "case": name,
                "lower15_mae_to_q0_action": float(np.mean(np.abs(diff))),
                "sagittal_mae_to_q0_action": float(np.mean(np.abs(critical))),
                "lower15_cosine_to_q0_action": float(np.mean(cosine_rows(action, q0_action))),
                "mean_lower15_action": np.mean(action, axis=0),
                "mean_sagittal_action": {JOINT_NAMES[index]: float(np.mean(action[:, index])) for index in LOWER_CRITICAL},
                "mean_sagittal_delta_from_q0": {JOINT_NAMES[index]: float(np.mean(diff[:, index])) for index in LOWER_CRITICAL},
            }

        summary = {name: compare(name, action) for name, action in (("A_real_obs", a), ("B_neutralized_ref_command", b), ("C_B_plus_default_upper_waist_proprio", c))}
        b_error = summary["B_neutralized_ref_command"]["sagittal_mae_to_q0_action"]
        c_error = summary["C_B_plus_default_upper_waist_proprio"]["sagittal_mae_to_q0_action"]
        recovery = float((b_error - c_error) / max(b_error, 1.0e-12))
        confirmed = recovery >= 0.20 and summary["C_B_plus_default_upper_waist_proprio"]["lower15_cosine_to_q0_action"] > summary["B_neutralized_ref_command"]["lower15_cosine_to_q0_action"]
        output_trials.append({
            "trial": trial["label"], "walk_sample_count": int(len(walk)), "cases": summary,
            "C_sagittal_error_recovery_from_B_fraction": recovery,
            "base_whole_body_ood_coupling_confirmed": confirmed,
        })
    return {
        "official_onnx": str(ONNX), "official_onnx_sha256": sha256(ONNX),
        "method": "A uses saved real pushing observations. B neutralizes only waist/upper references for frozen base as V2 does. C additionally replaces only upper14 q/dq and waist pitch/qdot proprioception with q0/default for frozen base; adapter is not evaluated or trained.",
        "q0_reference": str(q0["actor_obs_path"]),
        "trials": output_trials,
        "classification": "BASE_WHOLE_BODY_OOD_COUPLING_CONFIRMED" if any(item["base_whole_body_ood_coupling_confirmed"] for item in output_trials) else "BASE_WHOLE_BODY_OOD_COUPLING_NOT_CONFIRMED",
    }


def find_reward_config(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if "reward_scales" in value and "reward_penalty_curriculum" in value:
            return value
        for item in value.values():
            result = find_reward_config(item)
            if result is not None:
                return result
    elif isinstance(value, list):
        for item in value:
            result = find_reward_config(item)
            if result is not None:
                return result
    return None


def action_rate_stats(actions: np.ndarray, lower_scale: float, upper_scale: float) -> dict[str, Any]:
    difference = np.diff(np.asarray(actions, dtype=np.float64), axis=0)
    lower = np.sum(np.square(difference[:, :15]), axis=1)
    upper = np.sum(np.square(difference[:, 15:]), axis=1)

    def summarize(raw: np.ndarray, scale: float) -> dict[str, float]:
        return {
            "raw_mean": float(np.mean(raw)), "raw_p95": float(np.percentile(raw, 95.0)), "raw_max": float(np.max(raw)),
            "weighted_mean_at_config_scale": float(scale * np.mean(raw)),
            "weighted_p95_at_config_scale": float(scale * np.percentile(raw, 95.0)),
        }
    return {"lower": summarize(lower, lower_scale), "upper": summarize(upper, upper_scale)}


def reward_forensic(trials: list[dict[str, Any]]) -> dict[str, Any]:
    import yaml

    config_payload = yaml.safe_load(V2_CONFIG.read_text())
    rewards = find_reward_config(config_payload)
    if rewards is None:
        raise RuntimeError("V2_REWARD_CONFIG_MISSING")
    scales = rewards["reward_scales"]
    lower_scale = float(scales["penalty_lower_body_action_rate"])
    upper_scale = float(scales["penalty_upper_body_action_rate"])
    results = []
    for trial in trials:
        walk = (trial["time_s"] >= WALK_START_S) & (trial["time_s"] <= WALK_END_S)
        combined = action_rate_stats(trial["action"][walk], lower_scale, upper_scale)
        delta = action_rate_stats(trial["adapter_delta"][walk], lower_scale, upper_scale)
        results.append({
            "trial": trial["label"],
            "walk_samples": int(np.count_nonzero(walk)),
            "current_combined_action_rate": combined,
            "counterfactual_adapter_delta_action_rate": delta,
            "lower_raw_ratio_delta_over_combined": float(delta["lower"]["raw_mean"] / max(combined["lower"]["raw_mean"], 1.0e-12)),
            "upper_raw_ratio_delta_over_combined": float(delta["upper"]["raw_mean"] / max(combined["upper"]["raw_mean"], 1.0e-12)),
        })
    observed_stats: Any = None
    if V2_STATS.exists():
        try:
            observed_stats = json.loads(V2_STATS.read_text())
        except Exception as error:  # Keep source provenance even if historic log shape changed.
            observed_stats = {"read_error": repr(error)}
    return {
        "source_code_provenance": {
            "combined_action_submission": str(FALCON / "humanoidverse/envs/legged_base_task/legged_robot_base_ma.py:197-219"),
            "action_rate_definition": str(FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py:516-524"),
            "V2_combined_wrapper": str(REPO / "src/falcon_g1/stage_a_residual_adapter.py:174-201"),
            "finding": "The environment receives the residual wrapper's effective combined action as self.actions. Both lower and upper action-rate terms square self.last_actions - self.actions; they are not adapter-delta-only penalties.",
        },
        "V2_POLICY_OBJECTIVE_BUG": "YES",
        "configuration": {
            "resolved_config": str(V2_CONFIG),
            "lower_action_rate_scale": lower_scale,
            "upper_action_rate_scale": upper_scale,
            "termination_scale": float(scales["termination"]),
            "termination_note": "Stage-A backend applies termination separately after reward-penalty curriculum scaling; its configured scale is not altered by the penalty curriculum loop.",
            "FALCON_penalty_curriculum": {
                "enabled": bool(rewards["reward_penalty_curriculum"]),
                "initial_scale": float(rewards["reward_initial_penalty_scale"]),
                "min_scale": float(rewards["reward_min_penalty_scale"]),
                "max_scale": float(rewards["reward_max_penalty_scale"]),
                "episode_length_down_threshold": float(rewards["reward_penalty_level_down_threshold"]),
                "episode_length_up_threshold": float(rewards["reward_penalty_level_up_threshold"]),
                "multiplicative_degree": float(rewards["reward_penalty_degree"]),
                "official_yaml": str(FALCON / "humanoidverse/config/rewards/dec_loco/reward_dec_loco_stand_height_ma_diff_force.yaml"),
            },
        },
        "telemetry_counterfactuals": results,
        "iteration25_historic_log": observed_stats,
        "counterfactual_definition": "sum_j (delta_a[t,j] - delta_a[t-1,j])^2 on the saved deterministic walk window, with the same configured action-rate scales. This is a telemetry diagnostic, not a replayed PPO objective.",
    }


def metric_series(result: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [row for row in result["frames"] if row.get("feasible")]
    if not rows:
        return np.empty(0), np.empty(0)
    return np.asarray([row["time_s"] for row in rows], dtype=np.float64), np.asarray([row[key] for row in rows], dtype=np.float64)


def make_plots(run_root: Path, dynamic: dict[str, Any], forensic: list[dict[str, Any]]) -> dict[str, str]:
    plots = run_root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    q0 = dynamic["q0_reconstruction"]
    target = dynamic["target"]
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for label, result, color in (("q0 gait reconstruction", q0, "#147d9b"), ("q0 gait + waist6/Z072", target, "#c34b38")):
        rows = [row for row in result["frames"] if row.get("feasible")]
        if rows:
            time = np.asarray([row["time_s"] for row in rows])
            com = np.asarray([row["com_world_m"] for row in rows])
            axes[0].plot(time, com[:, 0], label=f"{label} CoM x", color=color)
            axes[1].plot(time, com[:, 1], label=f"{label} CoM y", color=color)
            for side, style in (("left", "--"), ("right", ":")):
                cop = np.asarray([row["by_foot"].get(side, {}).get("cop_world_xy_m", [np.nan, np.nan]) for row in rows])
                axes[0].plot(time, cop[:, 0], style, color=color, alpha=0.55, label=f"{label} {side} CoP x")
                axes[1].plot(time, cop[:, 1], style, color=color, alpha=0.55, label=f"{label} {side} CoP y")
    axes[0].set_ylabel("world x [m]")
    axes[1].set_ylabel("world y [m]")
    axes[1].set_xlabel("time [s], walk window")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
    figure.suptitle("Offline Pinocchio CoM and contact-wrench CoP")
    figure.tight_layout()
    com_path = plots / "com_cop_dynamic_feasibility.png"
    figure.savefig(com_path, dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    groups = [("q0", q0, "#147d9b"), ("target", target, "#c34b38")]
    groups.extend((item["label"], item["dynamic_feasibility"], color) for item, color in zip(forensic, ("#8864ab", "#d28d27")))
    for label, result, color in groups:
        time, margin = metric_series(result, "min_torque_margin_fraction")
        _, friction = metric_series(result, "min_friction_margin_N")
        if len(time):
            axes[0].plot(time, margin, label=label, color=color)
            axes[1].plot(time, friction, label=label, color=color)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("minimum torque margin / limit")
    axes[1].set_ylabel("minimum friction margin [N]")
    axes[1].set_xlabel("time [s], walk window")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Offline contact-feasibility torque and friction margins")
    figure.tight_layout()
    torque_path = plots / "torque_friction_margin.png"
    figure.savefig(torque_path, dpi=160)
    plt.close(figure)
    return {"com_cop": str(com_path), "torque_margin": str(torque_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args()
    for path in (URDF, ONNX, POSTURE, PALM_FRAME, V2_CONFIG):
        if not path.is_file():
            raise RuntimeError(f"REQUIRED_PROVENANCE_INPUT_MISSING:{path}")
    if sha256(ONNX) != OFFICIAL_ONNX_SHA:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_root = args.run_root.resolve() if args.run_root else RUNS / f"stage_a_v3_physics_and_base_policy_diagnosis_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=False)

    candidate = load_candidate()
    palm_frame = load_palm_frame()
    kinematic = static_kinematic_recheck(candidate, palm_frame)
    dynamics = G1Dynamics()
    static = static_dynamics(dynamics, candidate, palm_frame)

    q0 = load_rollout(
        Q0_CONTACT_TRACE_ROOT / "q0_contact_trace_official_actor_obs.npz",
        Q0_CONTACT_TRACE_ROOT / "q0_contact_trace_official_telemetry.csv",
        "official_q0_vx03_contact_trace",
    )
    alpha025 = load_rollout(
        V2_ROOT / "level1_adjusted_std30_combined_alpha025_actor_obs.npz",
        V2_ROOT / "level1_adjusted_std30_combined_alpha025_telemetry.csv",
        "V2_adjusted_alpha025",
    )
    alpha050 = load_rollout(
        V2_ROOT / "level1_adjusted_std30_combined_alpha050_actor_obs.npz",
        V2_ROOT / "level1_adjusted_std30_combined_alpha050_telemetry.csv",
        "V2_adjusted_alpha050",
    )
    dynamic = dynamic_target_feasibility(dynamics, candidate, q0)
    forensic = [forensic_rollout(dynamics, trial) for trial in (alpha025, alpha050)]
    sensitivity = base_ood_sensitivity(q0, [alpha025, alpha050])
    reward = reward_forensic([alpha025, alpha050])
    plot_paths = make_plots(run_root, dynamic, forensic)

    static_ok = bool(kinematic["joint_limits_pass"] and kinematic["self_collision_pass"] and static["no_hand_load"].get("feasible"))
    q0_fraction = float(dynamic["q0_reconstruction"]["feasible_frame_fraction"])
    target_fraction = float(dynamic["target"]["feasible_frame_fraction"])
    dynamic["strict_qp_baseline_calibration"] = {
        "q0_contact_trace_rollout_status": "PASS",
        "q0_strict_qp_feasible_frame_fraction": q0_fraction,
        "target_strict_qp_feasible_frame_fraction": target_fraction,
        "target_minus_q0_fraction": target_fraction - q0_fraction,
        "interpretation": "The strict point-contact inverse-dynamics reconstruction is not calibrated as an absolute feasibility oracle because it does not reproduce the verified q0 rollout. The target-vs-q0 delta remains available only as a matched offline diagnostic.",
    }
    if not static_ok:
        failure_classification = "STATIC_DYNAMICS_OR_KINEMATICS_INFEASIBLE"
        ready = "NO"
    elif q0_fraction < 0.99:
        failure_classification = "DYNAMIC_QP_BASELINE_NOT_REPRODUCING_VERIFIED_Q0"
        ready = "NOT_ESTABLISHED"
    elif target_fraction < 0.99:
        failure_classification = "ORIGINAL_GAIT_PLUS_NEW_UPPER_DYNAMIC_FEASIBILITY_CONFLICT"
        ready = "NOT_ESTABLISHED"
    else:
        forensic_classes = [item["first_loss_classification"] for item in forensic]
        failure_classification = "POLICY_OBJECTIVE_AND_FROZEN_BASE_OOD_DIAGNOSIS:" + "+".join(forensic_classes)
        ready = "YES" if reward["V2_POLICY_OBJECTIVE_BUG"] == "YES" else "NOT_ESTABLISHED"

    report = {
        "stage": "STAGE_A_V3_PHYSICS_AND_BASE_POLICY_DIAGNOSIS",
        "run_root": str(run_root),
        "control_contract": {
            "official_frozen_onnx": str(ONNX), "official_frozen_onnx_sha256": sha256(ONNX),
            "vx_vy_wz": [0.3, 0.0, 0.0], "waist_forward_pitch_deg": 6.0,
            "upper_target": "Z072_BETA06", "physical_palm_world_z_target_m": 0.72,
            "box": "NO", "contact_task": "NO", "IK_search": "NO", "PPO": "NO",
        },
        "input_provenance": {
            "posture": str(POSTURE), "posture_sha256": sha256(POSTURE),
            "palm_frame": str(PALM_FRAME), "palm_frame_sha256": sha256(PALM_FRAME),
            "v2_root": str(V2_ROOT), "v2_resolved_config": str(V2_CONFIG),
            "q0_rollout": {"actor_obs": q0["actor_obs_path"], "telemetry": q0["telemetry_path"], "contact_trace": bool(q0.get("foot_contact_force_w") is not None)},
        },
        "kinematic_recheck": kinematic,
        "static_dynamics_qp": static,
        "dynamic_feasibility": dynamic,
        "failed_rollout_forensic": forensic,
        "frozen_base_ood_sensitivity": sensitivity,
        "reward_forensic": reward,
        "plots": plot_paths,
        "FAILURE_CLASSIFICATION": failure_classification,
        "READY_FOR_STAGE_A_V3_FAST_STYLE_ADAPTER": ready,
        "next_design_only_if_ready": [
            "frozen exact FALCON", "residual adapter", "adapter-delta action-rate", "CoM/CoP stability reward",
            "Parseval regularization", "lower-only KL/teacher preservation", "same Z072_BETA06+6deg+vx0.3 task",
        ],
    }
    write_json(run_root / "stage_a_v3_report.json", report)
    write_json(run_root / "tables/static_dynamics.json", static)
    write_json(run_root / "tables/dynamic_feasibility.json", dynamic)
    write_json(run_root / "tables/failed_rollout_forensic.json", forensic)
    write_json(run_root / "tables/base_ood_sensitivity.json", sensitivity)
    write_json(run_root / "tables/reward_forensic.json", reward)
    print(json.dumps({
        "RUN_ROOT": str(run_root), "STATIC": static["static_status"],
        "DYNAMIC_TARGET_FEASIBLE_FRACTION": target_fraction,
        "FAILURE_CLASSIFICATION": failure_classification,
        "READY_FOR_STAGE_A_V3_FAST_STYLE_ADAPTER": ready,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
