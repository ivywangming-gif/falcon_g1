#!/usr/bin/env python3
"""S1L true-PALMAR_FACE rear-push posture qualification.

This file is deliberately qualification-only.  It does not contain PPO,
reward, planner, randomization, or lower-body learning.  The static stage
solves only the fourteen upper joints while the official lower/root state is
held fixed.  The physical stage is a separate opt-in command and is not
started by the default entry point; the static figures must be inspected
first.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
S1H_DIAG = RUNS / "s1h_relative_stance_20260813_1345/relative_stance_diagnosis.json"
S1G_PAYLOAD = RUNS / "s1g_legal_hand_only_20260813_1330/s1g_candidate_payloads.json"
POSITIVE_RESULTS = RUNS / "cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json"
GEOMETRY_DIR = RUNS / "cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry"

ROOT_HEIGHT_M = 0.7984153032302856
BOX_DIMS_M = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_HALF = BOX_DIMS_M / 2.0
EDGE_MARGIN_M = 0.02
PALM_NORMAL_GATE_DEG = 15.0
STATIC_CLEARANCE_MIN_M = 0.005
Y_HALF_SEPARATION_M = 0.18
HEIGHTS_WORLD_M = (0.68, 0.72, 0.76)
STANDOFF_DELTAS_M = (0.0, 0.03, 0.06, 0.09)
TARGET_FINGER_WORLD = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
TARGET_NORMAL_WORLD = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)

for path in (REPO / "scripts", REPO / "src", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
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


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm < 1e-12 or not np.isfinite(norm):
        raise RuntimeError("S1L_ZERO_OR_NONFINITE_VECTOR")
    return value / norm


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def contact_rotation(normal: np.ndarray, finger: np.ndarray) -> np.ndarray:
    normal = unit(normal)
    finger = unit(finger)
    lateral = unit(np.cross(finger, normal))
    rotation = np.column_stack((normal, lateral, finger))
    if np.linalg.det(rotation) < 0.0:
        rotation[:, 1] *= -1.0
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or np.linalg.det(rotation) < .99:
        raise RuntimeError("S1L_CONTACT_FRAME_NOT_RIGHT_HANDED")
    return rotation


def load_context():
    import cp2b_physical_palm_frame_calibration as calibration

    metadata, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"])
             for side in ("left", "right")}
    # This is intentional: S1L uses the audited PALMAR_FACE frame directly.
    # It must not call cp2c.physical_frame_payload(), which flips col0/col1
    # for the old runtime convention rejected by S1K1.
    patches = {
        side: {
            "patch_rotation_from_link": np.asarray(palms[side]["frame_from_link"], dtype=np.float64),
            "local_patch_offset_m": np.asarray(palms[side]["p_palm_local"], dtype=np.float64),
        }
        for side in ("left", "right")
    }
    surface_vertices = {}
    dorsal_vertices = {}
    for side in ("left", "right"):
        palm = palms[side]
        tri = np.asarray(palm["triangles"], dtype=np.int64)
        surface_triangles = np.asarray(palm["surface_triangle_indices"], dtype=np.int64)
        surface_indices = np.unique(tri[surface_triangles].reshape(-1))
        surface_vertices[side] = np.asarray(palm["points"], dtype=np.float64)[surface_indices]
        normals = np.asarray(palm["face_normals_outward"], dtype=np.float64)
        n = np.asarray(palm["n_palm_local"], dtype=np.float64)
        dorsal_triangles = np.flatnonzero((normals @ (-n)) >= math.cos(math.radians(20.0)))
        dorsal_indices = np.unique(tri[dorsal_triangles].reshape(-1))
        dorsal_vertices[side] = np.asarray(palm["points"], dtype=np.float64)[dorsal_indices]
    if not np.allclose(palms["left"]["n_palm_local"], [0, 1, 0], atol=.05):
        raise RuntimeError("S1L_CALIBRATED_LEFT_PALMAR_FRAME_UNEXPECTED")
    if not np.allclose(palms["right"]["n_palm_local"], [0, -1, 0], atol=.05):
        raise RuntimeError("S1L_CALIBRATED_RIGHT_PALMAR_FRAME_UNEXPECTED")
    return calibration, metadata, meshes, palms, patches, surface_vertices, dorsal_vertices


def convention_audit(palms: dict) -> dict:
    box_inward = np.asarray([1.0, 0.0, 0.0])
    box_outward = -box_inward
    rows = []
    for side in ("left", "right"):
        n = unit(np.asarray(palms[side]["n_palm_local"], dtype=np.float64))
        rows.append({
            "side": side,
            "n_palm_out_local": n,
            "box_rear_face_inward_normal_B": box_inward,
            "box_rear_face_outward_normal_B": box_outward,
            "angle_n_palm_out_to_box_inward_deg": angle_deg(n, box_inward),
            "angle_n_palm_out_to_box_outward_deg": angle_deg(n, box_outward),
            "provenance": "physical_palm_frame.json frame_from_link[:,0], audited broad PALMAR_FACE outward normal",
        })
    return {
        "stage": "S1L_PHASE_1_PALMAR_CONTACT_CONVENTION",
        "box_frame_definition": "rear face is x_B=-0.70; robot is at negative x_B; +X_B points into box",
        "palm_definition": "n_palm_out points from PALMAR_FACE interior through the palmar surface to its exterior",
        "physical_push_requirement": "n_palm_out aligns with box rear-face inward +X_B; the palm face points from robot toward the box",
        "not_used": ["wrist frame axes", "whole-hand arbitrary leading axis", "dorsal/back normal"],
        "sign_check": "PASS: target pair is n_palm_out=+X_B, while box outward is -X_B",
        "sides": rows,
    }


def load_root_and_lower() -> tuple[np.ndarray, np.ndarray, str]:
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS

    # The official frozen lower/root contract uses the recovered standing
    # root height and official default lower coordinates.  The upper q from
    # D_LEGAL is never a target or regularizer center; it is only a warm-start
    # seed for the upper-only solve.
    root_pos = np.asarray([0.0, 0.0, ROOT_HEIGHT_M], dtype=np.float64)
    lower = np.asarray(DEFAULT_JOINT_POS[:15], dtype=np.float64)
    return root_pos, lower, "official FALCON DEFAULT_JOINT_POS lower[0:15], fixed pelvis root [0,0,0.7984153]"


def build_reduced_fk_model():
    """Build the exact fixed-lower kinematic model used by G1_29_ArmIK.

    Static FK must use the same reduced model as the IK solve.  Evaluating the
    returned 14-D arm vector in the unreduced 29-DOF model silently assigns
    different locked-joint coordinates and can make a valid target appear to
    miss the box by many centimetres.
    """
    import pinocchio as pin

    robot = pin.RobotWrapper.BuildFromURDF(str(URDF), str(URDF.parent))
    locked = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    ]
    return robot.buildReducedRobot(
        list_of_joints_to_lock=locked,
        reference_configuration=np.zeros(robot.model.nq, dtype=np.float64),
    ).model


def load_seeds() -> list[tuple[str, np.ndarray, str]]:
    import cp2a3_static_feasible_contact_pose_search as cp3
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS

    stable, stable_source = cp3.load_stand_seed()
    dlegal = np.asarray(json.loads(S1G_PAYLOAD.read_text())["0.15"]["static"]["q_14d"], dtype=np.float64)
    positive = np.asarray(json.loads(POSITIVE_RESULTS.read_text())["D"]["rows"][0]["q_14d"], dtype=np.float64)
    if dlegal.shape != (14,) or positive.shape != (14,):
        raise RuntimeError("S1L_WARM_START_SHAPE_FAILED")
    return [
        ("official_stand_upper", np.asarray(stable, dtype=np.float64), str(stable_source)),
        ("D_LEGAL_warm_start_only", dlegal, str(S1G_PAYLOAD) + "#0.15.static.q_14d"),
        ("official_positive_control_warm_start", positive, str(POSITIVE_RESULTS) + "#D.rows[0].q_14d"),
    ]


def make_candidates(d_current: float) -> list[dict]:
    rows = []
    for delta in STANDOFF_DELTAS_M:
        for height in HEIGHTS_WORLD_M:
            rows.append({
                "candidate_id": f"S1L_D{d_current + delta:.3f}_H{height:.2f}".replace(".", "p"),
                "d_current_m": d_current,
                "d_delta_m": delta,
                "d_ref_m": d_current + delta,
                "contact_height_world_m": height,
                "half_y_separation_m": Y_HALF_SEPARATION_M,
            })
    if len(rows) > 12:
        raise RuntimeError("S1L_CANDIDATE_LIMIT_EXCEEDED")
    return rows


def true_palmar_ee_target(side: str, contact_local: np.ndarray, target_rotation_local: np.ndarray,
                          palm: dict, model) -> np.ndarray:
    """Map a desired calibrated palm pose to the synthetic IK EE frame.

    ``L_ee/R_ee`` are auxiliary frames used by the official arm solver.  The
    calibrated mesh, however, is attached to the real ``*_rubber_hand`` fixed
    frame.  Solve the desired rubber-hand SE(3) first, then transport it
    through the exact fixed-frame transforms in the reduced Pinocchio model.
    This avoids reusing the historical EE-offset shortcut for a physical palm
    qualification.
    """
    import pinocchio as pin

    hand_name = f"{side}_rubber_hand"
    ee_name = "L_ee" if side == "left" else "R_ee"
    hand_frame = model.frames[model.getFrameId(hand_name)].placement
    ee_frame = model.frames[model.getFrameId(ee_name)].placement
    palm_R = np.asarray(target_rotation_local, dtype=np.float64) @ np.asarray(palm["frame_from_link"], dtype=np.float64).T
    palm_p = np.asarray(contact_local, dtype=np.float64) - palm_R @ np.asarray(palm["p_palm_local"], dtype=np.float64)
    desired_hand = pin.SE3(palm_R, palm_p)
    desired_ee = desired_hand * hand_frame.inverse() * ee_frame
    return desired_ee.homogeneous


def make_target(candidate: dict, root_pos: np.ndarray, root_rotation: np.ndarray, palms: dict, model) -> dict:

    rear_world = root_pos + root_rotation[:, 0] * candidate["d_ref_m"]
    # The contact height is world z, while d/y are in the fixed root frame.
    target_rotation_world = contact_rotation(TARGET_NORMAL_WORLD, TARGET_FINGER_WORLD)
    target_rotation_local = root_rotation.T @ target_rotation_world
    targets = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        contact_world = rear_world + root_rotation[:, 1] * (sign * candidate["half_y_separation_m"])
        contact_world = contact_world.copy(); contact_world[2] = candidate["contact_height_world_m"]
        contact_local = root_rotation.T @ (contact_world - root_pos)
        target_T = true_palmar_ee_target(side, contact_local, target_rotation_local, palms[side], model)
        targets[side] = {
            "contact_world_m": contact_world,
            "contact_local_m": contact_local,
            "target_T_local": target_T,
        }
    # The box is grounded in world coordinates.  Do not add the root/palm
    # height to its centre: rear_world is a contact-plane reference, not the
    # box bottom.  The previous expression placed the box centre at roughly
    # z=1.20 m and invalidated the face-margin audit.
    box_center = rear_world + root_rotation[:, 0] * BOX_HALF[0]
    box_center = np.asarray(box_center, dtype=np.float64)
    box_center[2] = BOX_HALF[2]
    # Root is upright in this frozen contract; keep the box body frame
    # explicit so the evaluator cannot silently use a world-z approximation.
    box_rotation = np.eye(3, dtype=np.float64)
    return {
        "target_rotation_world": target_rotation_world,
        "target_mapping": "desired calibrated PALMAR_FACE pose transported through rubber_hand-to-L_ee fixed transform",
        "rear_plane_point_world_m": rear_world,
        "box_center_world_m": box_center,
        "box_rotation_world": box_rotation,
        "left": targets["left"], "right": targets["right"],
    }


def run_full_fk(model, data, q: np.ndarray, root_pos: np.ndarray, root_rotation: np.ndarray,
                palms: dict, surface_vertices: dict, dorsal_vertices: dict, box_center: np.ndarray) -> dict:
    import pinocchio as pin

    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    box_R = np.eye(3)
    result = {"sides": {}, "body_frames": {}}
    for side in ("left", "right"):
        hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        hand_pos = root_pos + root_rotation @ hand.translation
        hand_R = root_rotation @ hand.rotation
        points = np.asarray(palms[side]["points"], dtype=np.float64) @ hand_R.T + hand_pos
        surface = np.asarray(surface_vertices[side], dtype=np.float64) @ hand_R.T + hand_pos
        dorsal = np.asarray(dorsal_vertices[side], dtype=np.float64) @ hand_R.T + hand_pos
        points_B = (points - box_center) @ box_R
        surface_B = (surface - box_center) @ box_R
        dorsal_B = (dorsal - box_center) @ box_R
        patch_R = hand_R @ np.asarray(palms[side]["frame_from_link"], dtype=np.float64)
        result["sides"][side] = {
            "hand_origin_world_m": hand_pos,
            "palm_center_world_m": root_pos + root_rotation @ (hand.translation + hand.rotation @ palms[side]["p_palm_local"]),
            "palm_normal_world": patch_R[:, 0],
            "distal_world": patch_R[:, 2],
            "palm_normal_error_deg": angle_deg(patch_R[:, 0], TARGET_NORMAL_WORLD),
            "distal_error_deg": angle_deg(patch_R[:, 2], TARGET_FINGER_WORLD),
            "full_bounds_B_m": {"min": np.min(points_B, axis=0), "max": np.max(points_B, axis=0)},
            "palmar_support_bounds_B_m": {"min": np.min(surface_B, axis=0), "max": np.max(surface_B, axis=0)},
            "dorsal_bounds_B_m": {"min": np.min(dorsal_B, axis=0), "max": np.max(dorsal_B, axis=0)},
            "full_B": points_B,
            "surface_B": surface_B,
            "dorsal_B": dorsal_B,
        }
    for name in ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_elbow_link", "right_elbow_link",
                 "left_knee_link", "right_knee_link", "pelvis", "torso_link"):
        if model.existFrame(name):
            frame = data.oMf[model.getFrameId(name)]
            result["body_frames"][name] = {
                "position_world_m": root_pos + root_rotation @ frame.translation,
                "rotation_world": root_rotation @ frame.rotation,
            }
    return result


def collision_audit(full_model, full_geom, full_geom_data, q: np.ndarray, body_names: tuple[str, ...],
                    root_pos: np.ndarray, root_rotation: np.ndarray, box_center: np.ndarray) -> dict:
    import pinocchio as pin
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c

    data = full_model.createData()
    pin.forwardKinematics(full_model, data, q)
    pin.updateFramePlacements(full_model, data)
    pin.computeCollisions(full_model, data, full_geom, full_geom_data, q, False)
    self_pairs = []
    for index, pair in enumerate(full_geom.collisionPairs):
        if not full_geom_data.collisionResults[index].isCollision():
            continue
        a = full_geom.geometryObjects[pair.first]; b = full_geom.geometryObjects[pair.second]
        self_pairs.append({"first": a.name, "second": b.name})
    shapes = cp2c.load_collision_shapes(body_names)
    records = {}
    box_lower = np.asarray([-BOX_HALF[0], -BOX_HALF[1], -BOX_HALF[2]])
    box_upper = -box_lower
    # Use FK frame placements from the same fixed-root Pinocchio model.
    for shape in shapes:
        link = shape["link_name"]
        if not full_model.existFrame(link):
            continue
        placement = data.oMf[full_model.getFrameId(link)]
        R = root_rotation @ placement.rotation
        p = root_pos + root_rotation @ placement.translation
        points_w = np.asarray(shape["local_points"], dtype=np.float64) @ R.T + p
        points_B = (points_w - box_center[None, :])
        gap = np.maximum(box_lower[None, :] - points_B, 0.0)
        above = np.maximum(points_B - box_upper[None, :], 0.0)
        dist = np.linalg.norm(gap + above, axis=1)
        inside = np.all((points_B >= box_lower) & (points_B <= box_upper), axis=1)
        if np.any(inside):
            margins = np.minimum(points_B[inside] - box_lower, box_upper - points_B[inside]).min(axis=1)
            dist[inside] = -margins
        value = float(np.min(dist))
        group = cp2c.link_group(link)
        if link not in records or value < records[link]["signed_distance_m"]:
            records[link] = {"signed_distance_m": value, "group": group}
    forbidden = {k: v for k, v in records.items() if v["group"] != "hand_full"}
    groups = {}
    for link, item in forbidden.items():
        group = item["group"]
        if group not in groups or item["signed_distance_m"] < groups[group]["signed_distance_m"]:
            groups[group] = {"link": link, **item}
    return {
        "self_collision": bool(self_pairs), "self_collision_pairs": self_pairs,
        "per_link_box_clearance": records, "per_group_box_clearance": groups,
        "nonhand_clearance_pass": bool(all(item["signed_distance_m"] >= STATIC_CLEARANCE_MIN_M for item in forbidden.values())),
        "wrist_forearm_clearance_pass": bool(all(item["signed_distance_m"] >= STATIC_CLEARANCE_MIN_M for link, item in forbidden.items() if "wrist" in link or "elbow" in link)),
        "knee_body_clearance_pass": bool(all(item["signed_distance_m"] >= STATIC_CLEARANCE_MIN_M for link, item in forbidden.items() if any(x in link for x in ("knee", "pelvis", "torso", "shoulder")))),
    }


def evaluate(full_solver, full_model, full_data, full_geom, full_geom_data, candidate: dict, target: dict,
             q_upper: np.ndarray, solver_meta: dict, seed_name: str, seed_source: str,
             root_pos: np.ndarray, root_rotation: np.ndarray, lower: np.ndarray,
             palms: dict, surface_vertices: dict, dorsal_vertices: dict, body_names: tuple[str, ...]) -> dict:
    import pinocchio as pin

    q_upper = np.asarray(q_upper, dtype=np.float64)
    q_full = np.concatenate((lower, q_upper))
    # Use the same 14-DOF reduced model that generated q_upper.  The
    # unreduced model is retained in the caller only for provenance; using it
    # here was a coordinate-contract bug in the first S1L pass.
    model = full_solver.reduced_robot.model
    data = model.createData()
    fk = run_full_fk(model, data, q_upper, root_pos, root_rotation, palms, surface_vertices, dorsal_vertices, target["box_center_world_m"])
    collision = collision_audit(model, full_solver.geom_model, full_solver.geom_data, q_upper, body_names, root_pos, root_rotation, target["box_center_world_m"])
    finite = bool(np.asarray(q_upper).shape == (14,) and np.isfinite(q_upper).all())
    limits = bool(finite and np.all(q_upper >= model.lowerPositionLimit) and np.all(q_upper <= model.upperPositionLimit))
    limit_margin = float(np.min(np.minimum(q_upper - model.lowerPositionLimit, model.upperPositionLimit - q_upper))) if finite else -math.inf
    support = {}
    dorsal_leading = {}
    for side in ("left", "right"):
        s = fk["sides"][side]
        sb = s["palmar_support_bounds_B_m"]
        db = s["dorsal_bounds_B_m"]
        support[side] = {
            "inside_rear_face_2cm_margin": bool(
                sb["min"][1] >= -BOX_HALF[1] + EDGE_MARGIN_M and sb["max"][1] <= BOX_HALF[1] - EDGE_MARGIN_M
                and sb["min"][2] >= -BOX_HALF[2] + EDGE_MARGIN_M and sb["max"][2] <= BOX_HALF[2] - EDGE_MARGIN_M
            ),
            "bounds_B_m": sb,
        }
        dorsal_leading[side] = {
            "dorsal_max_x_B_m": float(db["max"][0]),
            "palmar_support_max_x_B_m": float(sb["max"][0]),
            "dorsal_not_leading_pass": bool(db["max"][0] <= sb["max"][0] + .002),
        }
    max_normal = max(fk["sides"][s]["palm_normal_error_deg"] for s in ("left", "right"))
    max_distal = max(fk["sides"][s]["distal_error_deg"] for s in ("left", "right"))
    max_position = max(float(np.linalg.norm(fk["sides"][s]["palm_center_world_m"] - target[s]["contact_world_m"])) for s in ("left", "right"))
    reasons = []
    if not solver_meta.get("success", False): reasons.append("SOLVER_NOT_SUCCESSFUL")
    if not finite: reasons.append("NONFINITE_UPPER_Q")
    if not limits: reasons.append("JOINT_LIMITS")
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if max_normal > PALM_NORMAL_GATE_DEG: reasons.append("PALM_NORMAL_OVER_15DEG")
    if not all(support[s]["inside_rear_face_2cm_margin"] for s in ("left", "right")): reasons.append("PALMAR_SUPPORT_FACE_MARGIN")
    if not all(dorsal_leading[s]["dorsal_not_leading_pass"] for s in ("left", "right")): reasons.append("DORSAL_SURFACE_LEADING")
    if not collision["wrist_forearm_clearance_pass"]: reasons.append("WRIST_FOREARM_BOX_CLEARANCE")
    if not collision["knee_body_clearance_pass"]: reasons.append("KNEE_BODY_BOX_CLEARANCE")
    return {
        "candidate_id": candidate["candidate_id"], "seed_name": seed_name, "seed_source": seed_source,
        "q_upper_14d": q_upper, "q_full_29d": q_full, "solver": solver_meta, "finite": finite,
        "joint_limits_pass": limits, "joint_limit_margin_min_rad": limit_margin,
        "palm_normal_max_error_deg": float(max_normal), "distal_error_max_deg_soft": float(max_distal),
        "max_palm_center_position_error_m": max_position,
        "target": target, "fk": fk, "palmar_support": support, "dorsal_leading": dorsal_leading,
        "collision": collision, "static_hard_gate_pass": not reasons, "hard_gate_reasons": reasons,
    }


def compact_evaluation(row: dict) -> dict:
    """Keep qualification JSON small; geometry is regenerated for figures."""
    drop = {"full_B", "surface_B", "dorsal_B", "q_full_29d"}

    def strip(value):
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if key not in drop}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    return strip(row)


def solve_static(run_root: Path) -> dict:
    import contextlib
    import io
    import pinocchio as pin
    import cp2a3_static_feasible_contact_pose_search as cp3
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    calibration, metadata, meshes, palms, patches, surface_vertices, dorsal_vertices = load_context()
    convention = convention_audit(palms)
    atomic_json(run_root / "palmar_contact_convention.json", convention)
    if convention["sign_check"] != "PASS: target pair is n_palm_out=+X_B, while box outward is -X_B":
        raise RuntimeError("S1L_PALMAR_SIGN_CONVENTION_FAILED")
    root_pos, lower, lower_source = load_root_and_lower()
    root_rotation = np.eye(3, dtype=np.float64)
    d_current = float(json.loads(S1H_DIAG.read_text())["legal_4s_reference"]["standoff_ref_m"])
    candidates = make_candidates(d_current)
    seeds = load_seeds()
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    full_model = pin.buildModelFromUrdf(str(URDF))
    full_geom = pin.buildGeomFromUrdf(full_model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)])
    full_geom.addAllCollisionPairs()
    adjacent_pairs = {(full_model.parents[i], i) for i in range(1, full_model.njoints)}
    full_geom.collisionPairs[:] = [
        pair for pair in full_geom.collisionPairs
        if (full_geom.geometryObjects[pair.first].parentJoint,
            full_geom.geometryObjects[pair.second].parentJoint) not in adjacent_pairs
        and (full_geom.geometryObjects[pair.second].parentJoint,
             full_geom.geometryObjects[pair.first].parentJoint) not in adjacent_pairs
    ]
    full_geom_data = pin.GeometryData(full_geom)
    # The frozen USD audit stores link names, while Pinocchio's joint-name
    # list stores the corresponding joints.  Use the exact shape link names
    # for the box-clearance lookup and resolve each as a Pinocchio frame.
    body_names = tuple(sorted({item["link_name"] for item in json.loads((GEOMETRY_DIR / "usd_collision_geometry.json").read_text())["shapes"]}))
    all_rows = []
    for candidate in candidates:
        target = make_target(candidate, root_pos, root_rotation, palms, full_solver.reduced_robot.model)
        candidate_rows = []
        for seed_name, seed, seed_source in seeds:
            with contextlib.redirect_stdout(io.StringIO()):
                q, meta = cp3.raw_solve(full_solver, target["left"]["target_T_local"], target["right"]["target_T_local"], seed)
            candidate_rows.append(evaluate(full_solver, full_model, full_model.createData(), full_geom, full_geom_data,
                                           candidate, target, q, meta, seed_name, seed_source, root_pos,
                                           root_rotation, lower, palms, surface_vertices, dorsal_vertices, body_names))
        # D_LEGAL is a warm start only. Pick the best solved row by hard-safe
        # status, orientation, clearance, then joint comfort.
        candidate_rows.sort(key=lambda row: (
            not row["static_hard_gate_pass"], row["palm_normal_max_error_deg"],
            -row["joint_limit_margin_min_rad"], row["max_palm_center_position_error_m"],
        ))
        selected = candidate_rows[0]
        all_rows.append({
            "candidate": candidate,
            "selected": compact_evaluation(selected),
            "seed_rows": [compact_evaluation(row) for row in candidate_rows],
        })
    passing = [row for row in all_rows if row["selected"]["static_hard_gate_pass"]]
    ranking = sorted(all_rows, key=lambda row: (
        not row["selected"]["static_hard_gate_pass"], row["selected"]["palm_normal_max_error_deg"],
        -row["selected"]["joint_limit_margin_min_rad"], row["selected"]["max_palm_center_position_error_m"],
    ))
    top3 = ranking[:3]
    payload = {
        "stage": "S1L_TRUE_PALMAR_REAR_PUSH_POSTURE_QUALIFICATION",
        "S1L_STATUS": "STATIC_PASS_CANDIDATES_EXIST" if passing else "NO_TRUE_PALM_REAR_PUSH_POSTURE",
        "dynamic_started": False, "training_started": False, "ppo_started": False,
        "physics_modified": False, "lower_finetune_started": False,
        "true_palmar_frame_source": str(FRAME_JSON), "geometry_source": str(GEOMETRY_DIR),
        "palmar_contact_convention": convention,
        "fixed_lower_root": {"root_position_world_m": root_pos, "root_rotation_world": root_rotation, "lower_q_15d": lower, "source": lower_source},
        "d_current_source": str(S1H_DIAG), "d_current_m": d_current,
        "grid": {"d_ref_m": [d_current + x for x in STANDOFF_DELTAS_M], "contact_height_world_m": list(HEIGHTS_WORLD_M), "candidate_count": len(candidates), "half_y_separation_m": Y_HALF_SEPARATION_M},
        "hard_gates": {"palmar_normal_error_deg_max": PALM_NORMAL_GATE_DEG, "palmar_support_edge_margin_m": EDGE_MARGIN_M, "joint_limits": True, "self_collision": True, "dorsal_not_leading": True, "wrist_forearm_clearance_min_m": STATIC_CLEARANCE_MIN_M, "knee_body_clearance_min_m": STATIC_CLEARANCE_MIN_M},
        "pass_count": len(passing), "top3_candidate_ids": [row["candidate"]["candidate_id"] for row in top3],
        "candidates": all_rows,
    }
    atomic_json(run_root / "s1l_static_candidates.json", payload)
    fields = ["candidate_id", "d_ref_m", "contact_height_world_m", "static_hard_gate_pass", "palm_normal_max_error_deg", "distal_error_max_deg_soft", "joint_limit_margin_min_rad", "max_palm_center_position_error_m", "hard_gate_reasons"]
    with (run_root / "s1l_static_candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in all_rows:
            c, s = row["candidate"], row["selected"]
            writer.writerow({"candidate_id": c["candidate_id"], "d_ref_m": c["d_ref_m"], "contact_height_world_m": c["contact_height_world_m"], "static_hard_gate_pass": s["static_hard_gate_pass"], "palm_normal_max_error_deg": s["palm_normal_max_error_deg"], "distal_error_max_deg_soft": s["distal_error_max_deg_soft"], "joint_limit_margin_min_rad": s["joint_limit_margin_min_rad"], "max_palm_center_position_error_m": s["max_palm_center_position_error_m"], "hard_gate_reasons": ";".join(s["hard_gate_reasons"])})
    return payload


def draw_arrow(ax, origin, direction, color, label, scale=.12):
    origin = np.asarray(origin, dtype=float); direction = unit(direction) * scale
    ax.arrow(origin[0], origin[1], direction[0], direction[1], width=.0025, head_width=.018, head_length=.025, length_includes_head=True, color=color, zorder=8)
    ax.text(origin[0] + direction[0] * 1.08, origin[1] + direction[1] * 1.08, label, color=color, fontsize=7, weight="bold", bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none", "pad": 1.5}, zorder=9)


def render_candidate_images(payload: dict, run_root: Path, video_root: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    video_root.mkdir(parents=True, exist_ok=True)
    images = {}
    top3 = payload["top3_candidate_ids"]
    for rank, cid in enumerate(top3, 1):
        row = next(item for item in payload["candidates"] if item["candidate"]["candidate_id"] == cid)
        selected = row["selected"]; target = selected["target"]
        # Recreate exact FK geometry from the compactly stored q.  This keeps
        # the static JSON auditable without embedding tens of millions of
        # repeated mesh vertices for every warm-start row.
        _, _, _, palms, _, surface_vertices, dorsal_vertices = load_context()
        import pinocchio as pin
        root_pos, _, _ = load_root_and_lower()
        reduced_model = build_reduced_fk_model(); reduced_data = reduced_model.createData()
        q_upper = np.asarray(selected["q_upper_14d"], dtype=np.float64)
        fk = run_full_fk(reduced_model, reduced_data, q_upper, root_pos, np.eye(3), palms, surface_vertices, dorsal_vertices, np.asarray(target["box_center_world_m"], dtype=np.float64))
        root = video_root / f"rank{rank}_{cid}"; root.mkdir(parents=True, exist_ok=True)
        for view in ("front", "side", "overview"):
            fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
            if view == "front":
                ax.add_patch(Rectangle((-.35, -.4), .70, .80, facecolor="#d9902f", alpha=.25, edgecolor="#8a4f00", linewidth=2, label="box rear face"))
                project = lambda p: (p[:, 1], p[:, 2])
                xlabel, ylabel = "box B y (m)", "box B z (m)"
            elif view == "side":
                ax.axvline(-.70, color="#8a4f00", linewidth=3, label="box rear plane x_B=-0.70")
                ax.axvspan(-.70, -.54, color="#d9902f", alpha=.12, label="box interior")
                project = lambda p: (p[:, 0], p[:, 2])
                xlabel, ylabel = "box B x (m), +X into box", "box B z (m)"
            else:
                project = lambda p: (p[:, 0], p[:, 1])
                xlabel, ylabel = "world x (m)", "world y (m)"
            for side, color in (("left", "#d62728"), ("right", "#2ca02c")):
                s = fk["sides"][side]
                pts = np.asarray(s["full_B"], dtype=float); sup = np.asarray(s["surface_B"], dtype=float); dors = np.asarray(s["dorsal_B"], dtype=float)
                x, y = project(pts); sx, sy = project(sup); dx, dy = project(dors)
                ax.scatter(x, y, s=1, alpha=.08, color=color, label=f"{side} full hand")
                ax.scatter(dx, dy, s=2, alpha=.08, color="#202020", label=f"{side} dorsum")
                ax.scatter(sx, sy, s=11, color=color, label=f"{side} PALMAR_CONTACT_SUPPORT")
                center = np.mean(sup, axis=0)
                box_R = np.eye(3)
                normal_B = box_R.T @ np.asarray(s["palm_normal_world"], dtype=float)
                if view == "side":
                    draw_arrow(ax, (center[0], center[2]), (normal_B[0], normal_B[2]), "#e31a1c", f"{side} PALMAR normal")
                    draw_arrow(ax, (center[0], center[2]), (1, 0), "#1555d6", f"{side} box inward +X_B")
                elif view == "front":
                    ax.annotate("", xy=(center[1], center[2] + .12), xytext=(center[1], center[2]), arrowprops={"arrowstyle": "-|>", "color": "#1555d6", "lw": 2})
                    ax.text(center[1] + .015, center[2] + .13, f"{side} +X_B (out of plane)", color="#1555d6", fontsize=7, bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none"})
                # Wrist collider and knee clearance markers use exact FK body
                # positions, not a visual proxy.
                wrist = fk["body_frames"].get(f"{side}_wrist_yaw_link")
                if wrist is not None:
                    wp = np.asarray(wrist["position_world_m"]); wpB = wp - np.asarray(target["box_center_world_m"])
                    wx, wy = (wpB[1], wpB[2]) if view == "front" else ((wpB[0], wpB[2]) if view == "side" else (wp[0], wp[1]))
                    ax.scatter([wx], [wy], marker="x", s=55, color="#ff8c00", label=f"{side} wrist collider")
            for name, item in fk["body_frames"].items():
                if "knee" not in name: continue
                p = np.asarray(item["position_world_m"]); pB = p - np.asarray(target["box_center_world_m"])
                kx, ky = (pB[1], pB[2]) if view == "front" else ((pB[0], pB[2]) if view == "side" else (p[0], p[1]))
                ax.scatter([kx], [ky], marker="s", s=28, color="#7b3294", label="knee FK")
            if view == "overview":
                # Overview is a clean robot/box-frame footprint projection
                # with the support patches visible and the box rear line.
                ax.axvline(float(target["rear_plane_point_world_m"][0]), color="#8a4f00", linewidth=3, label="box rear plane")
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=.25)
            ax.set_title(f"S1L rank {rank} {cid} — true PALMAR_FACE static FK\npass={selected['static_hard_gate_pass']} normal={selected['palm_normal_max_error_deg']:.2f}° reasons={','.join(selected['hard_gate_reasons']) or 'none'}")
            handles, labels = ax.get_legend_handles_labels(); uniq = dict(zip(labels, handles)); ax.legend(uniq.values(), uniq.keys(), fontsize=6, ncol=2, loc="upper left")
            ax.text(.01, .01, "red: PALMAR_FACE normal/support | blue: box inward | black: dorsum | orange x: wrist | purple square: knee\nexact FK geometry; no physics/contact simulation", transform=ax.transAxes, fontsize=7, va="bottom", bbox={"facecolor": "white", "alpha": .85, "edgecolor": "#555"})
            path = root / f"{view}.png"; fig.savefig(path, bbox_inches="tight"); plt.close(fig); images.setdefault(cid, {})[view] = str(path)
    atomic_json(run_root / "s1l_static_image_manifest.json", {"mode": "pure_fk_static_visual_audit", "top3": images, "physics_modified": False})
    return images


def write_report(payload: dict, images: dict, run_root: Path, video_root: Path) -> None:
    lines = [
        "# S1L True Palmar-Face Rear-Push Posture Qualification", "",
        f"`S1L_STATUS={payload['S1L_STATUS']}`", "",
        "No PPO, lower fine-tune, planner, physics, randomization, or dynamic rollout was started. D_LEGAL upper q was used only as one IK warm start and never as a target or regularization center.", "",
        "## Convention", "",
        "The calibrated `PALMAR_FACE` outward normal is used directly from `physical_palm_frame.json frame_from_link[:,0]`; the old S1K runtime sign-flipped frame is not used. For a robot behind the box, box rear-face inward is `+X_B`, so the required push convention is `n_palm_out ≈ +X_B`.", "",
        f"The fixed candidate grid contains `{payload['grid']['candidate_count']}` candidates: d={payload['grid']['d_ref_m']} m and world contact heights={payload['grid']['contact_height_world_m']} m, with y half separation {payload['grid']['half_y_separation_m']} m.", "",
        "## Static result", "",
        f"Static hard-gate pass count: `{payload['pass_count']}/{payload['grid']['candidate_count']}`. The gate requires true PALMAR_CONTACT_SUPPORT with 2 cm face margin, dorsal not leading, palm normal ≤15°, joint limits, self-collision, wrist/forearm clearance, and knee/body box clearance.", "",
        "## Top-three visual audit", "",
    ]
    for rank, cid in enumerate(payload["top3_candidate_ids"], 1):
        row = next(item["selected"] for item in payload["candidates"] if item["candidate"]["candidate_id"] == cid)
        lines.append(f"{rank}. `{cid}` pass={row['static_hard_gate_pass']} normal={row['palm_normal_max_error_deg']:.3f} deg, reasons=`{','.join(row['hard_gate_reasons']) or 'none'}`")
        for view, path in images.get(cid, {}).items(): lines.append(f"   - {view}: `{path}`")
    if payload["pass_count"]:
        lines += ["", "Static candidates exist, but this execution intentionally stops after producing the images so the visual requirement ('palm, not dorsum') can be inspected before the maximum three 4 s physical tests."]
    else:
        lines += ["", "No candidate passed the true-palmar static gate. Per S1L, no physical test is authorized and the run stops."]
    (run_root / "s1l_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--render-existing", action="store_true")
    args = parser.parse_args()
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve(); run_root.mkdir(parents=True, exist_ok=True)
    if args.render_existing:
        payload = json.loads((run_root / "s1l_static_candidates.json").read_text())
        images = render_candidate_images(payload, run_root, video_root)
        write_report(payload, images, run_root, video_root)
        print("S1L_STATIC_IMAGES=COMPLETE")
        print(f"RUN_ROOT={run_root}")
        print(f"VIDEO_ROOT={video_root}")
        return 0
    payload = solve_static(run_root)
    images = {} if args.skip_images else render_candidate_images(payload, run_root, video_root)
    write_report(payload, images, run_root, video_root)
    print(f"S1L_STATUS={payload['S1L_STATUS']}")
    print(f"S1L_STATIC_PASS_COUNT={payload['pass_count']}")
    print("S1L_DYNAMIC_STARTED=NO")
    print("S1L_TRAINING_STARTED=NO")
    print(f"RUN_ROOT={run_root}")
    print(f"VIDEO_ROOT={video_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
