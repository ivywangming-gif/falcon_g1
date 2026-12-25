#!/usr/bin/env python3
"""B2R: bounded physical-palm contact manifold and real-collider acquisition.

This program is deliberately a contact-geometry/controller closure.  It does
not train or alter either recovered official FALCON actor.  The only static
search coordinate is the requested symmetric contact half-separation; the
small distal tilt is a face-boundary correction derived from the measured
calibrated palm patch, not a new posture search.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
POSTURE_JSON = RUNS / "stage_a0_final_pushing_posture_selection_20260809_063251/stage_a0_final_pushing_posture_selection.json"
PRIOR_PHASE = RUNS / "stage_b2_5kg_object_relative_contact_push_20260811_164706/phase_0_direct_contact_reset_audit/phase_analysis.json"
RECOVERY_ROOT = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
RECOVERED_LOWER = RECOVERY_ROOT / "lower_actor_recovered.pt"
RECOVERED_UPPER = RECOVERY_ROOT / "upper_actor_recovered.pt"

BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_MASS_KG = 5.0
BOX_FRICTION = 0.15
DT = 0.005
CONTROL_DECIMATION = 4
VIDEO_STRIDE = 5
VIDEO_FPS = 40.0
FROZEN_STANDOFF_M = 0.19599676778985733
COMMAND = (0.3, 0.0, 0.0)
ROOT_HEIGHT_COMMAND_M = 0.75
BOX_PRIM = "/World/envs/env_0/Box"
GROUND_PRIM = "/World/defaultGroundPlane"
ROBOT_BODY_NAMES = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link", "left_hip_roll_link", "right_hip_roll_link",
    "waist_roll_link", "left_hip_yaw_link", "right_hip_yaw_link", "torso_link", "left_knee_link", "right_knee_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link", "right_elbow_link",
    "left_wrist_roll_link", "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand",
)
MIRROR_SIGNS = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)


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


def unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def rpy_wxyz(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quat)
    return (
        math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
        math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)),
        math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)),
    )


def rotate_about_normal(angle_rad: float) -> np.ndarray:
    """World +x rotation: keeps palm normal +x and changes distal only."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)


def load_context(b0):
    if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
        raise RuntimeError("B2R_OFFICIAL_ONNX_SHA_MISMATCH")
    for path in (POSTURE_JSON, PRIOR_PHASE, RECOVERED_LOWER, RECOVERED_UPPER, FROZEN_USD):
        if not path.is_file():
            raise RuntimeError(f"B2R_REQUIRED_ASSET_MISSING:{path}")
    posture = json.loads(POSTURE_JSON.read_text())
    entry = next(item for item in posture["ranked_candidates"] if item["candidate"]["candidate_id"] == "Z072_BETA06")
    measurement = entry["real_collider_measurement"]
    q = np.asarray(measurement["actual_full_q_29d"], dtype=np.float64)
    root = measurement["root_pose_world"]
    root_pos = np.asarray(root["position_m"], dtype=np.float64)
    root_quat = np.asarray(root["rotation_wxyz"], dtype=np.float64)
    phase = json.loads(PRIOR_PHASE.read_text())
    rear_x = float(phase["frozen_task"]["rear_plane_world_x_m"])
    if q.shape != (29,) or root_pos.shape != (3,) or root_quat.shape != (4,):
        raise RuntimeError("B2R_STATIC_SEED_SHAPE_INVALID")
    if float(measurement["d_foot_box_candidate_m"]) < FROZEN_STANDOFF_M:
        raise RuntimeError("B2R_FROZEN_STANDOFF_SEED_INVALID")
    return entry, q, root_pos, root_quat, rear_x


def build_collision_model(pin, model):
    geometry = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, str(URDF.parent))
    geometry.addAllCollisionPairs()
    adjacent = {(model.parents[index], index) for index in range(1, model.njoints)}
    geometry.collisionPairs[:] = [
        pair for pair in geometry.collisionPairs
        if (geometry.geometryObjects[pair.first].parentJoint, geometry.geometryObjects[pair.second].parentJoint) not in adjacent
        and (geometry.geometryObjects[pair.second].parentJoint, geometry.geometryObjects[pair.first].parentJoint) not in adjacent
    ]
    return geometry, pin.GeometryData(geometry)


def self_collision(pin, model, data, geometry, geometry_data, q):
    pin.computeCollisions(model, data, geometry, geometry_data, q, False)
    rows = []
    for index, pair in enumerate(geometry.collisionPairs):
        result = geometry_data.collisionResults[index]
        if not result.isCollision():
            continue
        first, second = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
        depths = [float(contact.penetration_depth) for contact in result.getContacts()]
        rows.append({
            "first_geometry": first.name,
            "second_geometry": second.name,
            "first_link": model.names[first.parentJoint],
            "second_link": model.names[second.parentJoint],
            "max_penetration_m": max(depths, default=0.0),
        })
    return rows


def foot_poses(pin, model, data, q, root_pos, root_rot):
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = []
    for name in ("left_ankle_roll_link", "right_ankle_roll_link"):
        transform = data.oMf[model.getFrameId(name)]
        result.append((root_pos + root_rot @ transform.translation, root_rot @ transform.rotation))
    return result


def palm_surface_world(pin, model, data, cp2c, palms, q, root_pos, root_rot, side):
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
    vertices = cp2c.surface_vertices(palms[side])
    return root_pos + (hand.translation[None, :] + vertices @ hand.rotation.T) @ root_rot.T


def candidate_targets(ik, b0, box_pos, box_quat, s, z, distal_tilt_deg, normal_offset_m):
    original = {side: np.asarray(b0.CONTACT_LOCAL[side], dtype=np.float64).copy() for side in ("left", "right")}
    try:
        b0.CONTACT_LOCAL["left"] = np.asarray([-0.70, s, z - BOX_DIMS[2] / 2.0], dtype=np.float64)
        b0.CONTACT_LOCAL["right"] = np.asarray([-0.70, -s, z - BOX_DIMS[2] / 2.0], dtype=np.float64)
        targets = ik.targets(box_pos, box_quat, normal_offset_m=normal_offset_m)
    finally:
        b0.CONTACT_LOCAL.update(original)
    for side, sign in (("left", +1.0), ("right", -1.0)):
        rotation = rotate_about_normal(math.radians(sign * distal_tilt_deg)) @ targets[side]["desired_patch_rotation_world"]
        support = np.asarray(targets[side]["support_point_in_calibrated_palm_frame_m"], dtype=np.float64)
        contact = np.asarray(targets[side]["contact_point_world_m"], dtype=np.float64)
        targets[side].update({
            "anchor_target_world_m": contact - rotation @ support,
            "desired_patch_rotation_world": rotation,
            "desired_normal_world": rotation[:, 0],
            "desired_distal_world": rotation[:, 2],
            "distal_tilt_about_normal_deg": float(sign * distal_tilt_deg),
        })
    return targets


def solve_upper_local(ik, q_seed, root_pos, root_quat, targets, q_lower, q_upper):
    from scipy.optimize import least_squares

    def residual(upper):
        q = q_seed.copy()
        q[15:] = upper
        state, _ = ik.state(q, root_pos, root_quat, targets)
        values = []
        for side in ("left", "right"):
            values.extend(np.asarray(state[side]["position_error_world_m"], dtype=np.float64) / 0.0025)
            values.extend(np.asarray(state[side]["orientation_error_axis_rad_proxy"], dtype=np.float64) / 0.025)
        values.extend((upper - q_seed[15:]) / 1.50)
        values.extend((upper[:7] - MIRROR_SIGNS * upper[7:]) / 0.80)
        return np.asarray(values, dtype=np.float64)

    result = least_squares(
        residual, q_seed[15:], bounds=(q_lower[15:], q_upper[15:]), max_nfev=220,
        xtol=1e-10, ftol=1e-10, gtol=1e-10,
    )
    q = q_seed.copy()
    q[15:] = result.x
    return q, {"success": bool(result.success), "nfev": int(result.nfev), "cost": float(result.cost), "message": str(result.message)}


def solve_whole_body_local(pin, ik, model, data, geometry, geometry_data, q_seed, q_upper_seed, root_pos_seed, root_quat, root_rot, targets, q_lower, q_upper):
    """One foot-pose constrained local solve, with no random/multistart path."""
    from scipy.optimize import least_squares

    feet = foot_poses(pin, model, data, q_seed, root_pos_seed, root_rot)

    def unpack(vector):
        q = q_seed.copy()
        q[:12] = vector[:12]
        q[14] = vector[12]
        q[15:] = vector[13:27]
        root_pos = root_pos_seed.copy()
        root_pos[2] = vector[27]
        return q, root_pos

    def residual(vector):
        q, root_pos = unpack(vector)
        state, _ = ik.state(q, root_pos, root_quat, targets)
        values = []
        for side in ("left", "right"):
            values.extend(np.asarray(state[side]["position_error_world_m"], dtype=np.float64) / 0.0025)
            values.extend(np.asarray(state[side]["orientation_error_axis_rad_proxy"], dtype=np.float64) / 0.025)
        for (actual_pos, actual_rot), (target_pos, target_rot) in zip(foot_poses(pin, model, data, q, root_pos, root_rot), feet):
            values.extend((actual_pos - target_pos) / 0.0015)
            values.extend(pin.log3(actual_rot.T @ target_rot) / 0.020)
        values.extend((q[:12] - q_seed[:12]) / 0.16)
        values.append((q[14] - q_seed[14]) / 0.10)
        values.extend((q[15:] - q_upper_seed[15:]) / 0.50)
        values.append((root_pos[2] - root_pos_seed[2]) / 0.010)
        pin.computeCollisions(model, data, geometry, geometry_data, q, False)
        for collision in geometry_data.collisionResults:
            depth = max((float(item.penetration_depth) for item in collision.getContacts()), default=0.0)
            values.append(max(depth - 5.0e-5, 0.0) / 2.0e-4 * 2.0)
        return np.asarray(values, dtype=np.float64)

    x0 = np.r_[q_upper_seed[:12], q_upper_seed[14], q_upper_seed[15:], root_pos_seed[2]]
    lower = np.r_[q_lower[:12], q_lower[14], q_lower[15:], root_pos_seed[2] - 0.020]
    upper = np.r_[q_upper[:12], q_upper[14], q_upper[15:], root_pos_seed[2] + 0.020]
    result = least_squares(residual, x0, bounds=(lower, upper), max_nfev=100, diff_step=0.002, xtol=1e-9, ftol=1e-9, gtol=1e-9)
    q, root_pos = unpack(result.x)
    return q, root_pos, {"success": bool(result.success), "nfev": int(result.nfev), "cost": float(result.cost), "message": str(result.message)}


def box_clearance_metrics(pin, b0, cp2c, model, data, palms, shapes, q, root_pos, root_rot, rear_x):
    box_pos = np.asarray([rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0], dtype=np.float64)
    records, patches = {}, {}
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    for side in ("left", "right"):
        surface = palm_surface_world(pin, model, data, cp2c, palms, q, root_pos, root_rot, side)
        front_gap = float(rear_x - np.max(surface[:, 0]))
        patches[side] = {
            "surface_front_gap_to_rear_plane_m": front_gap,
            "surface_x_min_max_m": [float(np.min(surface[:, 0])), float(np.max(surface[:, 0]))],
            "surface_y_min_max_m": [float(np.min(surface[:, 1])), float(np.max(surface[:, 1]))],
            "surface_z_min_max_m": [float(np.min(surface[:, 2])), float(np.max(surface[:, 2]))],
            "inside_rear_face_yz": bool(np.min(surface[:, 1]) >= -0.35 and np.max(surface[:, 1]) <= 0.35 and np.min(surface[:, 2]) >= 0.0 and np.max(surface[:, 2]) <= 0.80),
        }
    for shape in shapes:
        link = shape["link_name"]
        if not model.existFrame(link):
            continue
        transform = data.oMf[model.getFrameId(link)]
        points = root_pos + (transform.translation[None, :] + np.asarray(shape["local_points"], dtype=np.float64) @ transform.rotation.T) @ root_rot.T
        signed = b0.box_signed_distance_local(points - box_pos[None, :])
        distance = float(np.min(signed))
        group = b0.group_name(link)
        if group not in records or distance < records[group]["signed_distance_m"]:
            index = int(np.argmin(signed))
            records[group] = {"signed_distance_m": distance, "link": link, "closest_point_world_m": points[index]}
    nonpalm = {key: value for key, value in records.items() if key != "physical_palm_hand"}
    return patches, records, bool(all(item["signed_distance_m"] > 0.0 for item in nonpalm.values()))


def static_metrics(pin, b0, cp2c, a0, model, data, geometry, geometry_data, ik, palms, patches, shapes, q, root_pos, root_quat, root_rot, targets, rear_x, q_lower, q_upper):
    state, _ = ik.state(q, root_pos, root_quat, targets)
    collisions = self_collision(pin, model, data, geometry, geometry_data, q)
    patch_metrics, clearance, nonpalm_clearance = box_clearance_metrics(pin, b0, cp2c, model, data, palms, shapes, q, root_pos, root_rot, rear_x)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    jacobian = a0.jacobian_metrics(pin, model, data, q, patches, root_rot)
    force = a0.force_audit(pin, model, data, q, patches, root_rot, q_upper * 0.0 + np.asarray(q_upper * 0.0))
    # force_audit's effort input is replaced below by the caller to retain the original official limit provenance.
    del force
    return {
        "palm_state": state,
        "self_collision_pairs": collisions,
        "self_collision_pass": not collisions,
        "joint_limits_pass": bool(np.all(q >= q_lower) and np.all(q <= q_upper)),
        "joint_limit_margin_min_rad": float(np.min(np.minimum(q - q_lower, q_upper - q))),
        "patch": patch_metrics,
        "box_clearance": clearance,
        "nonpalm_box_clearance_pass": nonpalm_clearance,
        "jacobian": jacobian,
    }


def make_candidate_id(s, z, distal_tilt_deg):
    return f"Z{z:.3f}_S{s:.3f}_T{distal_tilt_deg:.1f}".replace(".", "p")


def pose_metrics(pin, b0, cp2c, a0, model, data, geometry, geometry_data, ik, palms, patches, shapes, q, root_pos, root_quat, root_rot, targets, rear_x, q_lower, q_upper, effort):
    base = static_metrics(pin, b0, cp2c, a0, model, data, geometry, geometry_data, ik, palms, patches, shapes, q, root_pos, root_quat, root_rot, targets, rear_x, q_lower, q_upper)
    base["force_audit"] = a0.force_audit(pin, model, data, q, patches, root_rot, effort)
    # Use the complete calibrated surface rather than an arbitrary anchor for face clearance.
    base["max_surface_position_error_m"] = float(max(base["palm_state"][side]["position_error_norm_m"] for side in ("left", "right")))
    base["max_normal_error_deg"] = float(max(base["palm_state"][side]["normal_error_deg"] for side in ("left", "right")))
    base["max_distal_error_deg"] = float(max(base["palm_state"][side]["distal_error_deg"] for side in ("left", "right")))
    return base


def search_manifold(run_root: Path):
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import stage_b0_rigid_box_contact_push as b0
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import stage_a0_static_audit as a0
    import cp2b_front_reach_flipped_palm_search as search

    entry, q_seed, root_pos, root_quat, rear_x = load_context(b0)
    root_rot = b0.quat_to_rotation_wxyz(root_quat)
    imports = b0.policy_and_mapping_imports()
    q_lower = np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64)
    q_upper = np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64)
    effort = np.asarray(imports["JOINT_EFFORT_LIMIT"], dtype=np.float64)
    frame_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
    palms = cp2c.load_calibrated_palms(frame_payload)
    ik = b0.RealtimeCalibratedPalmIK(pin, cp2c, physical_frame, palms, np.asarray(entry["candidate"]["upper_q_14d"], dtype=np.float64), q_lower, q_upper, 100.0)
    model = ik.model
    data = model.createData()
    geometry, geometry_data = build_collision_model(pin, model)
    shape_list = b0.collision_groups(cp2c, ROBOT_BODY_NAMES)
    patches = search.make_patches(palms)
    box_pos = np.asarray([rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0], dtype=np.float64)
    box_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # The calibrated patch at z=.72 exceeds the 0.80 m face under an exactly
    # vertical distal.  A signed 9 degree local tilt makes the entire real
    # selected patch lie inside the face while retaining the requested normal.
    distal_tilt_deg = 9.0
    scan_s = [round(value, 3) for value in np.arange(0.120, 0.2401, 0.010)]
    rows, previous_upper = [], q_seed[15:].copy()
    for s in scan_s:
        targets = candidate_targets(ik, b0, box_pos, box_quat, s, 0.72, distal_tilt_deg, 0.0)
        upper_q, upper_meta = solve_upper_local(ik, q_seed, root_pos, root_quat, targets, q_lower, q_upper)
        q, solved_root, whole_meta = solve_whole_body_local(
            pin, ik, model, data, geometry, geometry_data, q_seed, upper_q, root_pos, root_quat, root_rot,
            targets, q_lower, q_upper,
        )
        previous_upper = q[15:].copy()
        metrics = pose_metrics(pin, b0, cp2c, a0, model, data, geometry, geometry_data, ik, palms, patches, shape_list, q, solved_root, root_quat, root_rot, targets, rear_x, q_lower, q_upper, effort)
        patch_pass = bool(all(item["inside_rear_face_yz"] for item in metrics["patch"].values()))
        exact = bool(metrics["max_surface_position_error_m"] <= 0.003 and metrics["max_normal_error_deg"] <= 5.0 and metrics["max_distal_error_deg"] <= 15.0)
        legal = bool(
            exact and metrics["joint_limits_pass"] and metrics["self_collision_pass"]
            and metrics["nonpalm_box_clearance_pass"] and patch_pass
        )
        rows.append({
            "candidate_id": make_candidate_id(s, 0.72, distal_tilt_deg), "z_m": 0.72, "half_separation_m": s,
            "distal_tilt_about_normal_deg": {"left": distal_tilt_deg, "right": -distal_tilt_deg},
            "q29": q, "root_position_m": solved_root, "root_rotation_wxyz": root_quat,
            "upper_local_solve": upper_meta, "whole_body_local_solve": whole_meta,
            "metrics": metrics, "patch_inside_rear_face_pass": patch_pass, "exact_contact_kinematic_pass": exact,
            "legal_static_contact": legal,
            "rank_keys": {
                "distance_to_nominal_s_m": abs(s - 0.18),
                "min_nonpalm_clearance_m": min((item["signed_distance_m"] for item in metrics["box_clearance"].values() if item["link"] not in ("left_rubber_hand", "right_rubber_hand")), default=-np.inf),
                "max_rho_extend": max(float(metrics["palm_state"][side].get("rho_extend", np.nan)) for side in ("left", "right")),
                "combined_jacobian_condition": float(metrics["jacobian"]["combined"]["condition_number"]),
                "min_backward_force_capacity_N": min(float(metrics["force_audit"]["per_hand"][side]["F_back_reaction_capacity_N"]) for side in ("left", "right")),
            },
        })

    # Explicitly retain no more than three Pareto representatives.  The
    # primary rank is closest legal s to .18; candidates more distant must
    # improve either clearance or manipulability to survive.
    legal = [row for row in rows if row["legal_static_contact"]]
    legal.sort(key=lambda row: (
        row["rank_keys"]["distance_to_nominal_s_m"], -row["rank_keys"]["min_nonpalm_clearance_m"],
        row["rank_keys"]["combined_jacobian_condition"], -row["rank_keys"]["min_backward_force_capacity_N"],
    ))
    selected = legal[:3]
    result = {
        "stage": "B2R_CONTACT_MANIFOLD_AND_SCENE_PUSH",
        "contact_manifold_contract": {
            "fixed": {"box_dimensions_m": BOX_DIMS, "mass_kg": BOX_MASS_KG, "friction": BOX_FRICTION, "vx": COMMAND[0], "root_height_command_m": ROOT_HEIGHT_COMMAND_M, "rear_plane_world_x_m": rear_x, "frozen_standoff_m": FROZEN_STANDOFF_M},
            "continuous_search": "symmetric half separation continuation s=.12:.01:.24; every row uses one bounded local upper solve followed by one foot-pose-constrained whole-body solve; no global or random multistart",
            "z": "0.72 m only",
            "distal_face_boundary_correction": "symmetric +/-9 deg roll about physical palm normal, preserving normal +x; selected because measured true patch otherwise has z_top about .809 m at z=.72",
            "box_contact_frame": "calibrated selected physical-palm support point on rear face, not wrist/synthetic anchor",
        },
        "provenance": {
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "frozen_usd": str(FROZEN_USD), "static_seed": str(POSTURE_JSON), "prior_rear_plane": str(PRIOR_PHASE),
            "calibrated_palm_frame": frame_provenance, "recovered_official_actors": {"lower": str(RECOVERED_LOWER), "upper": str(RECOVERED_UPPER)},
        },
        "all_static_rows": rows,
        "pareto_candidates": selected,
        "CONTACT_MANIFOLD_STATUS": "PASS" if selected else "FAIL_NO_LEGAL_Z072_CONTACT_MANIFOLD_POINT",
    }
    write_json(run_root / "contact_manifold_static.json", result)
    return result


def add_cube(stage, path, center, size, color, opacity, Gf, UsdGeom):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def camera_pose(root, box, view):
    middle = 0.5 * (np.asarray(root) + np.asarray(box))
    if view == "side":
        return middle + np.asarray([0.0, 2.8, 0.75]), middle + np.asarray([0.05, 0.0, 0.10])
    if view == "front":
        return middle + np.asarray([2.6, 0.0, 0.75]), middle + np.asarray([0.0, 0.0, 0.10])
    return middle + np.asarray([2.1, 2.3, 1.40]), middle + np.asarray([0.0, 0.0, 0.10])


def render_static_candidates(run_root: Path, result: dict):
    """Render selected real G1 poses with a non-dynamic visual box only.

    Real collider evidence is generated separately in `run_precontact`; this
    renderer never represents its visual cuboid as a collision test.
    """
    if not result["pareto_candidates"]:
        return {}
    app = sim = None
    objects = []
    paths = {}
    try:
        sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
        import cv2
        import torch
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True).app
        import omni.usd
        from pxr import Gf, UsdGeom
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import Camera, CameraCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        import stage_b0_rigid_box_contact_push as b0
        imports = b0.policy_and_mapping_imports()
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cpu"))
        actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(imports["JOINT_EFFORT_LIMIT"][index]), velocity_limit_sim=float(imports["JOINT_VELOCITY_LIMIT"][index]), stiffness=float(imports["JOINT_KP"][index]), damping=float(imports["JOINT_KD"][index])) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])}
        initial = {name: float(imports["DEFAULT_JOINT_POS"][index]) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])}
        robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True)), init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.80), joint_pos=initial), actuators=actuators))
        cameras = {view: Camera(CameraCfg(prim_path=f"/World/B2RStatic{view}", update_period=0.0, height=540, width=720, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)))) for view in ("side", "front")}
        objects = [robot, *cameras.values()]
        sim.reset()
        for obj in objects:
            obj.reset()
        stage = omni.usd.get_context().get_stage()
        rear_x = float(result["contact_manifold_contract"]["fixed"]["rear_plane_world_x_m"])
        add_cube(stage, "/World/B2RVisualBox", [rear_x + .70, 0.0, .40], BOX_DIMS, (.57, .31, .10), .42, Gf, UsdGeom)
        add_cube(stage, "/World/B2RRearPlane", [rear_x, 0.0, .40], [.006, .70, .80], (.98, .58, .05), .75, Gf, UsdGeom)
        add_cube(stage, "/World/B2RZ072", [rear_x - .014, 0.0, .72], [.025, .70, .008], (.95, .95, .08), .85, Gf, UsdGeom)
        for index, row in enumerate(result["pareto_candidates"]):
            q = np.asarray(row["q29"], dtype=np.float64)
            root = np.asarray(row["root_position_m"], dtype=np.float64)
            quat = np.asarray(row["root_rotation_wxyz"], dtype=np.float64)
            root_state = robot.data.default_root_state.clone()
            root_state[:, :3] = torch.as_tensor(root, dtype=root_state.dtype, device=sim.device).unsqueeze(0)
            root_state[:, 3:7] = torch.as_tensor(quat, dtype=root_state.dtype, device=sim.device).unsqueeze(0)
            root_state[:, 7:] = 0.0
            joint = torch.as_tensor(q[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
            robot.write_root_pose_to_sim(root_state[:, :7]); robot.write_root_velocity_to_sim(root_state[:, 7:]); robot.write_joint_state_to_sim(joint, torch.zeros_like(joint)); robot.set_joint_position_target(joint); robot.write_data_to_sim(); sim.step(render=True)
            for obj in objects: obj.update(sim.get_physics_dt())
            item_paths = {}
            for view, camera in cameras.items():
                eye, target = camera_pose(root, [rear_x + .70, 0.0, .40], view)
                camera.set_world_poses_from_view(torch.as_tensor(eye[None, :], dtype=torch.float32, device=sim.device), torch.as_tensor(target[None, :], dtype=torch.float32, device=sim.device)); camera.update(sim.get_physics_dt())
                image = cv2.cvtColor(tensor_numpy(camera.data.output["rgb"][0])[..., :3], cv2.COLOR_RGB2BGR)
                lines = ["B2R contact-manifold static view | real G1 USD", "VISUAL BOX ONLY: real-collider validation follows", f"{row['candidate_id']} z=.720 s={row['half_separation_m']:.3f}", "selected calibrated physical-palm patch | rear plane + z=.72 marker"]
                layer = image.copy(); cv2.rectangle(layer, (4, 4), (716, 20 + 20 * len(lines)), (0, 0, 0), -1); image = cv2.addWeighted(layer, .64, image, .36, 0)
                for line_index, line in enumerate(lines): cv2.putText(image, line, (10, 20 + 20 * line_index), cv2.FONT_HERSHEY_SIMPLEX, .45, (245,245,245), 1, cv2.LINE_AA)
                output = run_root / "static_images" / row["candidate_id"] / f"{view}.png"; output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), image); item_paths[view] = str(output)
            paths[row["candidate_id"]] = item_paths
        write_json(run_root / "static_images.json", {"images": paths, "renderer": "frozen real G1 USD; visual box used only for static image composition"})
        return paths
    finally:
        for obj in objects:
            try: obj._clear_callbacks(); obj._invalidate_initialize_callback(None)
            except Exception: pass
        try:
            if sim is not None: sim.stop(); sim.clear_all_callbacks(); sim.clear_instance()
        except Exception: pass
        try:
            if app is not None: app.close(wait_for_replicator=False, skip_cleanup=False)
        except Exception: pass
        gc.collect()


def load_official_actors(device, torch):
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import stage_a_no_box_evaluator as evaluator
    # V5's q0 subactors are the exact recovered official pair.  No learned
    # V5 route or residual is called or loaded into the control path.
    checkpoint = RUNS / "stage_a_v5_moe_pushing_locomotion_expert_20260811_071408/checkpoints/v5_push_lower_iter020_to050_iter0050.pt"
    lower_container, upper_container, _ = evaluator.build_v5_moe_policy(checkpoint, device, torch)
    return lower_container.q0_actor.to(device).eval(), upper_container.q0_actor.to(device).eval()


def precontact_and_canary(run_root: Path, selected: dict):
    """Single real-collider acquisition, then conditional 10-s frozen canary."""
    app = sim = None
    objects = []
    writers = {}
    output = {"status": "FAILED"}
    try:
        sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
        import cv2
        import torch
        import pinocchio as pin
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True).app
        import omni.usd
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        import stage_b0_rigid_box_contact_push as b0
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c

        imports = b0.policy_and_mapping_imports()
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cpu"))
        ground = sim_utils.GroundPlaneCfg(); ground.func(GROUND_PRIM, ground)
        actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(imports["JOINT_EFFORT_LIMIT"][index]), velocity_limit_sim=float(imports["JOINT_VELOCITY_LIMIT"][index]), stiffness=float(imports["JOINT_KP"][index]), damping=float(imports["JOINT_KD"][index])) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])}
        initial = {name: float(imports["DEFAULT_JOINT_POS"][index]) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])}
        robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)), init_state=ArticulationCfg.InitialStateCfg(pos=(0.0,0.0,.80), joint_pos=initial), actuators=actuators))
        box = RigidObject(RigidObjectCfg(prim_path=BOX_PRIM, spawn=sim_utils.CuboidCfg(size=tuple(BOX_DIMS), rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False), collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=.002, rest_offset=.0), mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS_KG), physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=BOX_FRICTION,dynamic_friction=BOX_FRICTION,restitution=.0,friction_combine_mode="average",restitution_combine_mode="average"), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.58,.31,.12)), activate_contact_sensors=True), init_state=RigidObjectCfg.InitialStateCfg(pos=(4.,0.,.4), rot=(1.,0.,0.,0))))
        box_robot = ContactSensor(ContactSensorCfg(prim_path=BOX_PRIM, filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name}" for name in ROBOT_BODY_NAMES], max_contact_data_count_per_prim=32, history_length=0))
        all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
        cameras = {view: Camera(CameraCfg(prim_path=f"/World/B2R{view}Camera", update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0,focus_distance=4.0,horizontal_aperture=20.955,clipping_range=(.1,30.)))) for view in ("side","overview","front")}
        objects = [robot, box, box_robot, all_contacts, *cameras.values()]
        sim.reset()
        for obj in objects: obj.reset()
        if tuple(robot.body_names) != ROBOT_BODY_NAMES: raise RuntimeError("B2R_BODY_ORDER_MISMATCH")
        if tuple(robot.joint_names) != tuple(imports["ISAACLAB_JOINT_ORDER"]): raise RuntimeError("B2R_JOINT_ORDER_MISMATCH")
        stage = omni.usd.get_context().get_stage()
        box_contract = b0.make_box_contract(stage, UsdPhysics, PhysxSchema)
        if not all(box_contract["required_physics_contract"].values()): raise RuntimeError(f"B2R_REAL_DYNAMIC_COLLIDER_CONTRACT_FAILED:{box_contract}")
        contact_contract = b0.validate_box_contact_view(box_robot, ROBOT_BODY_NAMES)
        write_json(run_root / "box_physics_collider_provenance.json", {"box": box_contract, "rigidcontactview": contact_contract})

        entry, _seed_q, _seed_root, _seed_quat, rear_x = load_context(b0)
        q_contact = np.asarray(selected["q29"], dtype=np.float64); root_pos = np.asarray(selected["root_position_m"], dtype=np.float64); root_quat = np.asarray(selected["root_rotation_wxyz"], dtype=np.float64)
        q_pre = q_contact.copy()
        # Precontact is generated by re-solving the same selected contact
        # manifold with its support plane 13mm robot-side of the rear face.
        frame_payload, physical_frame, _ = cp2c.physical_frame_payload(); palms = cp2c.load_calibrated_palms(frame_payload)
        q_lower=np.asarray(imports["JOINT_POS_LOWER"],dtype=np.float64);q_upper=np.asarray(imports["JOINT_POS_UPPER"],dtype=np.float64)
        ik=b0.RealtimeCalibratedPalmIK(pin,cp2c,physical_frame,palms,np.asarray(entry["candidate"]["upper_q_14d"],dtype=np.float64),q_lower,q_upper,100.0)
        box_pos=np.asarray([rear_x+.70,0.,.40]);box_quat=np.asarray([1.,0.,0.,0.])
        targets_pre=candidate_targets(ik,b0,box_pos,box_quat,float(selected["half_separation_m"]),float(selected["z_m"]),9.0,-.013)
        q_pre, pre_meta = solve_upper_local(ik, q_contact, root_pos, root_quat, targets_pre, q_lower, q_upper)
        geometry, geometry_data=build_collision_model(pin,ik.model); data=ik.model.createData(); root_rot=b0.quat_to_rotation_wxyz(root_quat); shapes=b0.collision_groups(cp2c,ROBOT_BODY_NAMES); patches={side:{"local_patch_offset_m":physical_frame[side]["offset"]} for side in ("left","right")}
        pre_metrics=pose_metrics(pin,b0,cp2c,__import__('stage_a0_static_audit'),ik.model,data,geometry,geometry_data,ik,palms,patches,shapes,q_pre,root_pos,root_quat,root_rot,targets_pre,rear_x,q_lower,q_upper,np.asarray(imports["JOINT_EFFORT_LIMIT"],dtype=np.float64))
        if not (pre_metrics["self_collision_pass"] and pre_metrics["nonpalm_box_clearance_pass"] and all(item["surface_front_gap_to_rear_plane_m"] >= .010 for item in pre_metrics["patch"].values())):
            raise RuntimeError(f"B2R_PRECONTACT_STATIC_GATE_FAILED:{pre_metrics}")

        root_state=robot.data.default_root_state.clone(); root_state[:,:3]=torch.as_tensor(root_pos,dtype=root_state.dtype,device=sim.device).unsqueeze(0);root_state[:,3:7]=torch.as_tensor(root_quat,dtype=root_state.dtype,device=sim.device).unsqueeze(0);root_state[:,7:]=0.0
        joint=torch.as_tensor(q_pre[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])],dtype=robot.data.joint_pos.dtype,device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root_state[:,:7]);robot.write_root_velocity_to_sim(root_state[:,7:]);robot.write_joint_state_to_sim(joint,torch.zeros_like(joint));robot.set_joint_position_target(joint)
        box_pose=torch.as_tensor([np.r_[box_pos,box_quat]],dtype=box.data.root_state_w.dtype,device=sim.device);box.write_root_pose_to_sim(box_pose);box.write_root_velocity_to_sim(torch.zeros((1,6),dtype=box_pose.dtype,device=sim.device));robot.write_data_to_sim();sim.step(render=True)
        for obj in objects: obj.update(sim.get_physics_dt())
        writers={}
        videos={}
        for view in cameras:
            path=run_root/"videos"/f"selected_precontact_acquisition_{view}.mp4";path.parent.mkdir(parents=True,exist_ok=True);writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),VIDEO_FPS,(640,480));
            if not writer.isOpened(): raise RuntimeError(f"B2R_VIDEO_OPEN_FAILED:{path}")
            writers[view]=writer;videos[view]=str(path)
        q_ref=q_pre[15:].copy();start_root=tensor_numpy(robot.data.root_pos_w[0]).astype(np.float64).copy(); acquisition=[];raw=[];legal_contact=False;failure_reason=None
        # 0.8 s normal-only acquisition.  Root/feet have no commanded forward motion.
        for step in range(int(round(.8/DT))):
            t=step*DT
            if step%CONTROL_DECIMATION==0:
                alpha=float(np.clip((t+DT)/.8,0,1));q_ref=(1-alpha)*q_pre[15:]+alpha*q_contact[15:]; target=q_pre.copy();target[15:]=q_ref
            robot.set_joint_position_target(torch.as_tensor(target[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])],dtype=robot.data.joint_pos.dtype,device=sim.device).unsqueeze(0));robot.write_data_to_sim();sim.step(render=True)
            for obj in objects: obj.update(sim.get_physics_dt())
            parsed,raw_item=b0.contact_patch_payload(box_robot,ROBOT_BODY_NAMES,sim.get_physics_dt());raw.append(raw_item); matrix=b0.force_matrix_pairs(box_robot,t+DT);root_now=tensor_numpy(robot.data.root_pos_w[0]).astype(np.float64);body_pos=tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64);body_quat=tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64);box_state=tensor_numpy(box.data.root_state_w[0]).astype(np.float64)
            palms_now={side:b0.palm_measurement(side,body_pos,body_quat,tuple(robot.body_names),physical_frame,ik.surface,box_state[:3],box_state[3:7]) for side in ("left","right")}
            left=parsed["left_rubber_hand"];right=parsed["right_rubber_hand"];nonpalm=[{"link":name,"normal_force_N":item["normal_force_N"],"matrix_force_N":matrix[name]["force_norm_N"]} for name,item in parsed.items() if name not in ("left_rubber_hand","right_rubber_hand") and item["normal_force_N"]>.25]
            row={"time_s":t+DT,"root_xy_drift_m":float(np.linalg.norm(root_now[:2]-start_root[:2])),"left_force_N":left["normal_force_N"],"right_force_N":right["normal_force_N"],"left_contact":bool(left["normal_force_N"]>.25),"right_contact":bool(right["normal_force_N"]>.25),"nonpalm":nonpalm,"palms":palms_now,"box_pos":box_state[:3]};acquisition.append(row)
            if row["root_xy_drift_m"]>.005 or nonpalm:
                failure_reason="ROOT_STANDOFF_OR_NONPALM_CONTACT";break
            if step%VIDEO_STRIDE==0:
                for view,camera in cameras.items():
                    eye,target_view=camera_pose(root_now,box_state[:3],view);camera.set_world_poses_from_view(torch.as_tensor(eye[None,:],dtype=torch.float32,device=sim.device),torch.as_tensor(target_view[None,:],dtype=torch.float32,device=sim.device));camera.update(sim.get_physics_dt());image=cv2.cvtColor(tensor_numpy(camera.data.output["rgb"][0])[...,:3],cv2.COLOR_RGB2BGR);lines=["B2R REAL DYNAMIC COLLIDER | PRECONTACT -> NORMAL-ONLY ACQUISITION",f"t={t+DT:.2f}s gap reference 13mm -> 0mm | s={selected['half_separation_m']:.3f} z=.720",f"L contact={int(row['left_contact'])} F={row['left_force_N']:.2f}N  R contact={int(row['right_contact'])} F={row['right_force_N']:.2f}N",f"nonpalm={','.join(x['link'] for x in nonpalm) or 'NONE'} root_xy_drift={row['root_xy_drift_m']:.4f}m",f"palm normal L/R={palms_now['left']['normal_error_deg']:.1f}/{palms_now['right']['normal_error_deg']:.1f} distal={palms_now['left']['distal_error_deg']:.1f}/{palms_now['right']['distal_error_deg']:.1f}"];layer=image.copy();cv2.rectangle(layer,(4,4),(636,20+18*len(lines)),(0,0,0),-1);image=cv2.addWeighted(layer,.65,image,.35,0);[cv2.putText(image,line,(10,20+18*i),cv2.FONT_HERSHEY_SIMPLEX,.38,(245,245,245),1,cv2.LINE_AA) for i,line in enumerate(lines)];writers[view].write(image)
        legal_contact=bool(acquisition and acquisition[-1]["left_contact"] and acquisition[-1]["right_contact"] and not acquisition[-1]["nonpalm"] and failure_reason is None)
        for writer in writers.values():writer.release()
        writers={}
        raw_arrays={}
        if raw:
            for key in raw[0]:raw_arrays[key]=np.asarray([item[key] for item in raw])
        np.savez_compressed(run_root/"precontact_acquisition_raw_rigidcontact.npz",**raw_arrays)
        acq={"selected":selected["candidate_id"],"precontact_offset_m":.013,"precontact_static":pre_metrics,"precontact_upper_solver":pre_meta,"duration_s":float(len(acquisition)*DT),"legal_bilateral_contact":legal_contact,"failure_reason":failure_reason,"rows":acquisition,"raw_trace":str(run_root/"precontact_acquisition_raw_rigidcontact.npz"),"videos":videos}
        write_json(run_root/"precontact_acquisition.json",acq)
        if not legal_contact:
            return {"status":"FAILED", "precontact":acq, "videos":videos}

        # Conditional canary: frozen official pair plus online box-relative IK
        # after the real bilateral contact has been established.
        lower,upper=load_official_actors(sim.device,torch);history=imports["ObservationHistory"].zeros();previous_action=np.zeros(29,dtype=np.float32);q_ref=q_contact[15:].copy(); rows=[];canary_videos={}
        for view in cameras:
            path=run_root/"videos"/f"5kg_frozen_official_canary_{view}.mp4";writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),VIDEO_FPS,(640,480));
            if not writer.isOpened(): raise RuntimeError(f"B2R_CANARY_VIDEO_OPEN_FAILED:{path}")
            writers[view]=writer;canary_videos[view]=str(path)
        waist_idx=tuple(imports["OFFICIAL_POLICY_JOINT_ORDER"]).index("waist_pitch_joint");foot_idx={s:robot.body_names.index(f"{s}_ankle_roll_link") for s in ("left","right")};contact_idx={s:all_contacts.body_names.index(f"{s}_ankle_roll_link") for s in ("left","right")};fall=False
        for step in range(int(round(10.0/DT))):
            t=step*DT;box_state=tensor_numpy(box.data.root_state_w[0]).astype(np.float64);body_pos=tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64);body_quat=tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64)
            if step%CONTROL_DECIMATION==0:
                qnow=tensor_numpy(robot.data.joint_pos[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64);dq=tensor_numpy(robot.data.joint_vel[0])[np.asarray(imports["ISAACLAB_TO_OFFICIAL"])].astype(np.float64)
                live_targets=candidate_targets(ik,b0,box_state[:3],box_state[3:7],float(selected["half_separation_m"]),.72,9.0,0.0)
                sol=ik.solve(qnow,body_pos[robot.body_names.index("pelvis")],body_quat[robot.body_names.index("pelvis")],box_state[:3],box_state[3:7],q_ref,iterations=3,normal_offset_m=0.0)
                q_ref=np.asarray(sol["q_upper_ref"],dtype=np.float64)
                fields={"actions":previous_action,"base_ang_vel":tensor_numpy(robot.data.root_ang_vel_b[0]).astype(np.float32),"command_ang_vel":np.asarray([0.],dtype=np.float32),"command_base_height":np.asarray([ROOT_HEIGHT_COMMAND_M],dtype=np.float32),"command_lin_vel":np.asarray([.3,0.],dtype=np.float32),"command_stand":np.asarray([1.],dtype=np.float32),"command_waist_dofs":np.zeros(3,dtype=np.float32),"dof_pos":qnow.astype(np.float32)-np.asarray(imports["DEFAULT_JOINT_POS"],dtype=np.float32),"dof_vel":dq.astype(np.float32),"projected_gravity":tensor_numpy(robot.data.projected_gravity_b[0]).astype(np.float32),"ref_upper_dof_pos":q_ref.astype(np.float32)}
                actor_obs=history.push(imports["build_frame"](fields));obs=torch.as_tensor(actor_obs,dtype=torch.float32,device=sim.device)
                with torch.no_grad():la=tensor_numpy(lower.act_inference(obs)[0]).astype(np.float64);ua=tensor_numpy(upper.act_inference(obs)[0]).astype(np.float64)
                previous_action=np.r_[la,ua].astype(np.float32);target=np.clip(np.asarray(imports["DEFAULT_JOINT_POS"],dtype=np.float64)+float(imports["ACTION_SCALE"])*previous_action,q_lower,q_upper);target[15:]=np.clip(q_ref+float(imports["ACTION_SCALE"])*previous_action[15:],q_lower[15:],q_upper[15:])
            robot.set_joint_position_target(torch.as_tensor(target[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])],dtype=robot.data.joint_pos.dtype,device=sim.device).unsqueeze(0));robot.write_data_to_sim();sim.step(render=True)
            for obj in objects:obj.update(sim.get_physics_dt())
            parsed,_raw=b0.contact_patch_payload(box_robot,ROBOT_BODY_NAMES,sim.get_physics_dt());root_state=tensor_numpy(robot.data.root_state_w[0]).astype(np.float64);box_state=tensor_numpy(box.data.root_state_w[0]).astype(np.float64);body_pos=tensor_numpy(robot.data.body_pos_w[0]).astype(np.float64);body_quat=tensor_numpy(robot.data.body_quat_w[0]).astype(np.float64);palms_now={s:b0.palm_measurement(s,body_pos,body_quat,tuple(robot.body_names),physical_frame,ik.surface,box_state[:3],box_state[3:7]) for s in ("left","right")};nonpalm=[name for name,item in parsed.items() if name not in ("left_rubber_hand","right_rubber_hand") and item["normal_force_N"]>.25];rr,pp,yy=rpy_wxyz(root_state[3:7]);fall=fall or root_state[2]<.55 or abs(rr)>.75 or abs(pp)>.75
            row={"time_s":t+DT,"robot_vx":float(robot.data.root_lin_vel_b[0,0].item()),"box_vx":float(box_state[7]),"box_yaw":yy,"left_contact":bool(parsed["left_rubber_hand"]["normal_force_N"]>.25),"right_contact":bool(parsed["right_rubber_hand"]["normal_force_N"]>.25),"left_force":parsed["left_rubber_hand"]["normal_force_N"],"right_force":parsed["right_rubber_hand"]["normal_force_N"],"left_error":palms_now["left"]["contact_point_error_norm_m"],"right_error":palms_now["right"]["contact_point_error_norm_m"],"nonpalm":nonpalm,"fall":fall};rows.append(row)
            if step%VIDEO_STRIDE==0:
                for view,camera in cameras.items():
                    eye,tv=camera_pose(root_state[:3],box_state[:3],view);camera.set_world_poses_from_view(torch.as_tensor(eye[None,:],dtype=torch.float32,device=sim.device),torch.as_tensor(tv[None,:],dtype=torch.float32,device=sim.device));camera.update(sim.get_physics_dt());image=cv2.cvtColor(tensor_numpy(camera.data.output["rgb"][0])[...,:3],cv2.COLOR_RGB2BGR);lines=["B2R 5kg REAL DYNAMIC BOX | EXACT OFFICIAL FALCON PAIR FROZEN",f"robot vx={row['robot_vx']:+.3f} box vx={row['box_vx']:+.3f} yaw={row['box_yaw']:+.3f}",f"L C/F/E={int(row['left_contact'])}/{row['left_force']:.1f}/{row['left_error']:.3f} R C/F/E={int(row['right_contact'])}/{row['right_force']:.1f}/{row['right_error']:.3f}",f"nonpalm={','.join(nonpalm) or 'NONE'} fall={int(fall)} online calibrated box-relative upper IK"] ;layer=image.copy();cv2.rectangle(layer,(4,4),(636,20+18*len(lines)),(0,0,0),-1);image=cv2.addWeighted(layer,.65,image,.35,0);[cv2.putText(image,line,(10,20+18*i),cv2.FONT_HERSHEY_SIMPLEX,.38,(245,245,245),1,cv2.LINE_AA) for i,line in enumerate(lines)];writers[view].write(image)
        for writer in writers.values():writer.release()
        analysis=rows[int(1/DT):] if len(rows)>int(1/DT) else rows
        summary={"robot_mean_vx_mps":float(np.mean([x['robot_vx'] for x in analysis])),"box_mean_vx_mps":float(np.mean([x['box_vx'] for x in analysis])),"box_delta_x_m":float(box_state[0]-box_pos[0]),"box_yaw_abs_max_rad":float(np.max(np.abs([x['box_yaw'] for x in rows]))),"left_contact_fraction":float(np.mean([x['left_contact'] for x in analysis])),"right_contact_fraction":float(np.mean([x['right_contact'] for x in analysis])),"left_force_median_N":float(np.median([x['left_force'] for x in analysis])),"right_force_median_N":float(np.median([x['right_force'] for x in analysis])),"nonpalm":sorted({n for x in rows for n in x['nonpalm']}),"fall":bool(fall)}
        canary={"status":"PASS" if not summary["nonpalm"] and not fall else "FAIL", "summary":summary,"rows":rows[::VIDEO_STRIDE],"videos":canary_videos,"controller":"exact recovered official lower + exact recovered official upper; frozen; online calibrated box-relative IK upper reference"}
        write_json(run_root/"5kg_frozen_official_canary.json",canary)
        return {"status":"PASS" if canary["status"]=="PASS" else "FAILED","precontact":acq,"canary":canary,"videos":{**videos,**canary_videos}}
    except BaseException as error:
        failure={"exception_type":type(error).__name__,"exception":str(error),"traceback":traceback.format_exc()};write_json(run_root/"b2r_runtime_failure.json",failure);return {"status":"FAILED","failure":failure}
    finally:
        for writer in writers.values():
            try:writer.release()
            except Exception:pass
        for obj in objects:
            try:obj._clear_callbacks();obj._invalidate_initialize_callback(None)
            except Exception:pass
        try:
            if sim is not None:sim.stop();sim.clear_all_callbacks();sim.clear_instance()
        except Exception:pass
        try:
            if app is not None:app.close(wait_for_replicator=False,skip_cleanup=False)
        except Exception:pass
        gc.collect()


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"b2r_contact_manifold_and_scene_push_{stamp}")
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    write_json(root / "status.json", {"STATUS":"RUNNING","stage":"B2R_CONTACT_MANIFOLD_AND_SCENE_PUSH","training_started":False,"low_level_falcon_modified":False,"box":"real dynamic collider only in precontact/canary; no ghost collider"})
    static = search_manifold(root)
    images = render_static_candidates(root, static)
    runtime = None
    if static["pareto_candidates"] and not args.static_only:
        runtime = precontact_and_canary(root, static["pareto_candidates"][0])
    final = {"RUN_ROOT":str(root),"CONTACT_MANIFOLD_STATUS":static["CONTACT_MANIFOLD_STATUS"],"SELECTED_CONTACT_POINT":static["pareto_candidates"][0] if static["pareto_candidates"] else None,"static_images":images,"runtime":runtime,"PRECONTACT_ACQUISITION_STATUS":("PASS" if runtime and runtime.get("precontact",{}).get("legal_bilateral_contact") else ("NOT_RUN" if args.static_only else "FAIL")),"5KG_CANARY_STATUS":(runtime.get("canary",{}).get("status") if runtime and runtime.get("canary") else "NOT_RUN"),"STAGE_B_STATUS":"CONTACT_GEOMETRY_FAIL" if not static["pareto_candidates"] else ("B2R_CANARY_FAIL" if runtime and runtime.get("status")!="PASS" else ("B2R_CANARY_PASS_HIGH_LEVEL_NOT_STARTED" if runtime else "STATIC_ONLY")),"high_level_training_started":False}
    write_json(root / "b2r_result.json", final);write_json(root / "status.json", {"STATUS":"COMPLETE","stage":"B2R_CONTACT_MANIFOLD_AND_SCENE_PUSH",**final});print(f"RUN_ROOT={root}");print(f"CONTACT_MANIFOLD_STATUS={final['CONTACT_MANIFOLD_STATUS']}");print(f"PRECONTACT_ACQUISITION_STATUS={final['PRECONTACT_ACQUISITION_STATUS']}");print(f"5KG_CANARY_STATUS={final['5KG_CANARY_STATUS']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
