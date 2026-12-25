#!/usr/bin/env python3
"""S1V corrected-palmar dynamic push-reference discovery.

The outer search is deliberately five-dimensional.  It samples only physical
interaction variables and delegates all 29 joints to a bounded whole-body
least-squares solve.  No historical S1S pose is loaded or used as an anchor:
the only warm starts are states recorded from the official v_x=.3 gait in
S1V phase 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for _item in (REPO / "src", REPO / "scripts", FALCON):
    if str(_item) not in sys.path:
        sys.path.insert(0, str(_item))

BOX_HALF = np.asarray((.70, .35, .40), dtype=np.float64)
BOX_DIMS = BOX_HALF * 2.0
PRECONTACT_GAP_M = .008
LEG_MARGIN_M = .030
N_OUTER = 128
N_TOP_REFINED = 12
N_REFINEMENT_MULTISTART = 3
CONTACT_Z_BOUNDS = (.60, .75)
SEPARATION_BOUNDS = (.28, .52)
LEAN_BOUNDS_RAD = (0.0, math.radians(20.0))
ROOT_HEIGHT_BOUNDS = (.70, .76)
EFFORT_LIMITS = np.asarray((88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50, 25, 25, 25, 25, 5, 5, 5, 25, 25, 25, 25, 5, 5, 5), dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict): return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (str, bool)) or value is None: return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def unit(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.0e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(unit(first) @ unit(second)), -1.0, 1.0))))


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.asarray(((c, 0., s), (0., 1., 0.), (-s, 0., c)), dtype=np.float64)


def yaw_only(rotation: np.ndarray) -> np.ndarray:
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)), dtype=np.float64)


def rpy(rotation: np.ndarray) -> np.ndarray:
    import pinocchio as pin
    return np.asarray(pin.rpy.matrixToRpy(np.asarray(rotation, dtype=np.float64)), dtype=np.float64)


def signed_point_box(points: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    below, above = np.maximum(lower[None, :] - points, 0.0), np.maximum(points - upper[None, :], 0.0)
    distance = np.linalg.norm(below + above, axis=-1)
    inside = np.all((points >= lower[None, :]) & (points <= upper[None, :]), axis=-1)
    if np.any(inside):
        depth = np.minimum(points[inside] - lower[None, :], upper[None, :] - points[inside]).min(axis=-1)
        distance = distance.copy(); distance[inside] = -depth
    return distance


def support_margin(point: np.ndarray, feet: dict[str, tuple[np.ndarray, np.ndarray]]) -> float:
    from scipy.spatial import ConvexHull
    corners = []
    for position, rotation in feet.values():
        for sx in (-1., 1.):
            for sy in (-1., 1.):
                corners.append(position[:2] + sx * .090 * rotation[:2, 0] + sy * .050 * rotation[:2, 1])
    hull = ConvexHull(np.asarray(corners, dtype=np.float64))
    equations = hull.equations
    distance = -(equations[:, :2] @ point[:2] + equations[:, 2]) / np.maximum(np.linalg.norm(equations[:, :2], axis=1), 1.0e-12)
    return float(distance.min())


@dataclass
class Context:
    root: Path
    model: object
    policy_indices: tuple[int, ...]
    geom: object
    body_names: tuple[str, ...]
    auditor: object
    support_local: dict[str, np.ndarray]
    surface_vertices: dict[str, np.ndarray]
    physical: dict
    q_low: np.ndarray
    q_high: np.ndarray
    gait: dict[str, np.ndarray]
    steady_indices: np.ndarray
    gait_points: np.ndarray
    d_min: float


def load_context(root: Path) -> Context:
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER
    from push_falcon_s1s_morphology_atlas import CollisionAuditor

    envelope = json.loads((root / "s1v_gait_swept_envelope.json").read_text())
    if envelope.get("status") != "PASS":
        raise RuntimeError("S1V_GAIT_SWEEP_NOT_PASS")
    d_min = float(envelope["gait_envelope"]["d_min_surface_to_pelvis_m"])
    archive = np.load(root / "s1v_official_vx030_gait_cycle.npz", allow_pickle=False)
    gait = {name: np.asarray(archive[name]) for name in archive.files}
    archive.close()
    time = gait["time_s"]
    steady = np.flatnonzero(time >= 2.0)
    if len(steady) < 32:
        raise RuntimeError("S1V_GAIT_STEADY_SAMPLES_INSUFFICIENT")
    components = s1n.load_components()
    _raw, physical, _provenance = physical_palmar_frame_payload()
    palms = cp2c.load_calibrated_palms(_raw)
    support_local, surface_vertices = {}, {}
    for side in ("left", "right"):
        surface = cp2c.surface_vertices(palms[side])
        surface_vertices[side] = surface
        frame, offset = np.asarray(physical[side]["rotation"], dtype=np.float64), np.asarray(physical[side]["offset"], dtype=np.float64)
        in_palm = (surface - offset[None, :]) @ frame
        leading = float(np.max(in_palm[:, 0]))
        support_local[side] = np.mean(surface[np.abs(in_palm[:, 0] - leading) <= 5.e-4], axis=0)
    body_names = tuple(str(item) for item in gait["body_names"].tolist())
    if "pelvis" not in body_names or any(name not in body_names for name in ("left_ankle_roll_link", "right_ankle_roll_link")):
        raise RuntimeError("S1V_GAIT_BODY_NAME_CONTRACT_FAILED")
    return Context(
        root=root, model=components["model"], policy_indices=components["policy_q_indices"], geom=components["geom"],
        body_names=body_names, auditor=CollisionAuditor(components), support_local=support_local, surface_vertices=surface_vertices, physical=physical,
        q_low=np.asarray(JOINT_POS_LOWER, dtype=np.float64), q_high=np.asarray(JOINT_POS_UPPER, dtype=np.float64),
        gait=gait, steady_indices=steady, gait_points=np.asarray(gait["leg_collider_points_pelvis"], dtype=np.float64), d_min=d_min,
    )


def phase_source(context: Context, index: int) -> dict:
    from falcon_g1.verified_push_executor import rotation_wxyz
    index = int(index)
    q = np.asarray(context.gait["joint_pos_29"][index], dtype=np.float64)
    root = np.asarray(context.gait["root_position_world"][index], dtype=np.float64)
    root_R = rotation_wxyz(np.asarray(context.gait["root_quaternion_wxyz"][index], dtype=np.float64))
    positions = np.asarray(context.gait["body_position_world"][index], dtype=np.float64)
    rotations = [rotation_wxyz(item) for item in np.asarray(context.gait["body_quaternion_wxyz"][index], dtype=np.float64)]
    feet = {side: (positions[context.body_names.index(f"{side}_ankle_roll_link")], rotations[context.body_names.index(f"{side}_ankle_roll_link")]) for side in ("left", "right")}
    return {"index": index, "time_s": float(context.gait["time_s"][index]), "q": q, "root": root, "root_R": root_R, "feet": feet}


def hand_state(context: Context, q: np.ndarray, root: np.ndarray, root_R: np.ndarray, box_center: np.ndarray) -> tuple[dict, dict, object]:
    import pinocchio as pin
    data = context.model.createData()
    model_q = np.zeros(context.model.nq, dtype=np.float64); model_q[list(context.policy_indices)] = q
    pin.forwardKinematics(context.model, data, model_q); pin.updateFramePlacements(context.model, data)
    out, transforms = {}, {}
    for side in ("left", "right"):
        hand = data.oMf[context.model.getFrameId(f"{side}_rubber_hand")]
        R, p = root_R @ hand.rotation, root + root_R @ hand.translation
        support = p + R @ context.support_local[side]
        patch = R @ np.asarray(context.physical[side]["rotation"], dtype=np.float64)
        surface = context.surface_vertices[side] @ R.T + p
        out[side] = {
            "support_world_m": support, "normal_world": patch[:, 0], "distal_world": patch[:, 2],
            "support_box_m": support - box_center, "surface_box_m": surface - box_center,
        }
        transforms[side] = (p, R, hand)
    return out, transforms, data


def elbow_angles(context: Context, data, root: np.ndarray, root_R: np.ndarray) -> dict[str, float]:
    def point(name: str) -> np.ndarray:
        return root + root_R @ data.oMf[context.model.getFrameId(name)].translation
    return {side: angle_deg(point(f"{side}_shoulder_pitch_link") - point(f"{side}_elbow_link"), point(f"{side}_wrist_yaw_link") - point(f"{side}_elbow_link")) for side in ("left", "right")}


def torso_metrics(context: Context, data, root_R: np.ndarray) -> tuple[float, float, float]:
    torso_R = root_R @ data.oMf[context.model.getFrameId("torso_link")].rotation
    pelvis_pitch = float(rpy(root_R)[1]); torso_pitch = float(rpy(torso_R)[1])
    return torso_pitch, pelvis_pitch, float(rpy(root_R.T @ torso_R)[1])


def force_margin(context: Context, q: np.ndarray, data, transforms: dict, root_R: np.ndarray) -> dict:
    import pinocchio as pin
    model_q = np.zeros(context.model.nq, dtype=np.float64); model_q[list(context.policy_indices)] = q
    gravity = pin.rnea(context.model, data, model_q, np.zeros(context.model.nv), np.zeros(context.model.nv))
    push = np.zeros(context.model.nv, dtype=np.float64)
    for side in ("left", "right"):
        frame_id = context.model.getFrameId(f"{side}_rubber_hand")
        J = pin.computeFrameJacobian(context.model, data, model_q, frame_id, pin.ReferenceFrame.LOCAL)
        _p, hand_R, _hand = transforms[side]
        force_local = hand_R.T @ np.asarray((7.5, 0., 0.), dtype=np.float64)
        push += J[:3].T @ force_local
    policy_gravity = gravity[np.asarray(context.policy_indices)]
    policy_push = push[np.asarray(context.policy_indices)]
    available = np.maximum(EFFORT_LIMITS - np.abs(policy_gravity), 0.0)
    ratio = np.abs(policy_gravity + policy_push) / np.maximum(EFFORT_LIMITS, 1.e-6)
    nonzero = np.abs(policy_push) > 1.e-5
    scale = float(np.min(available[nonzero] / np.abs(policy_push[nonzero]))) if np.any(nonzero) else 0.0
    singular = []
    for side in ("left", "right"):
        frame_id = context.model.getFrameId(f"{side}_rubber_hand")
        J = pin.computeFrameJacobian(context.model, data, model_q, frame_id, pin.ReferenceFrame.LOCAL)[:3]
        singular.append(np.linalg.svd(J, compute_uv=False))
    return {
        "method": "Pinocchio fixed-base gravity + J^T*(7.5N per true palm); ranking estimate, not a full contact-dynamics certificate",
        "total_push_force_N": 15.0, "max_torque_ratio_at_15N": float(np.max(ratio)),
        "available_forward_push_force_N": float(15.0 * scale),
        "min_translational_jacobian_singular_value": float(min(np.min(item) for item in singular)),
        "max_translational_jacobian_condition": float(max(np.max(item) / max(np.min(item), 1.e-9) for item in singular)),
    }


def dynamic_clearance(context: Context, eta: np.ndarray) -> float:
    # Phase-1 vertices are in the measured pelvis-forward frame.  A reference
    # box is co-moving with that frame during walking, so this is the direct
    # sweep test, not a static knee-origin proxy.
    d, _z, _sep, _lean, root_height = map(float, eta)
    lower = np.asarray((d, -.35, -root_height), dtype=np.float64)
    upper = lower + BOX_DIMS
    return float(np.min(signed_point_box(context.gait_points, lower, upper)))


def solve_pose(context: Context, eta: np.ndarray, source: dict, *, q_start: np.ndarray | None = None, max_nfev: int = 90) -> dict:
    from scipy.optimize import least_squares
    import pinocchio as pin

    d, z_contact, separation, lean, root_height = map(float, eta)
    q_reference = np.asarray(source["q"], dtype=np.float64)
    base_root = np.asarray(source["root"], dtype=np.float64)
    base_R = yaw_only(np.asarray(source["root_R"], dtype=np.float64)) @ rotation_y(lean)
    initial_q = q_reference if q_start is None else np.asarray(q_start, dtype=np.float64)
    low = np.concatenate((np.asarray((-.08, -.04, -.025)), context.q_low + 1.e-5))
    high = np.concatenate((np.asarray((+.08, +.04, +.025)), context.q_high - 1.e-5))
    initial = np.concatenate((np.zeros(3, dtype=np.float64), np.clip(initial_q, context.q_low + 1.e-5, context.q_high - 1.e-5)))
    data = context.model.createData()
    target_feet = source["feet"]

    def unpack(vector: np.ndarray):
        root = base_root + np.asarray((vector[0], vector[1], vector[2]), dtype=np.float64)
        root[2] = root_height + vector[2]
        q = np.asarray(vector[3:], dtype=np.float64)
        model_q = np.zeros(context.model.nq, dtype=np.float64); model_q[list(context.policy_indices)] = q
        rear = np.asarray((root[0] + d, root[1], 0.0), dtype=np.float64)
        box_center = rear + np.asarray((.70, 0., .40), dtype=np.float64)
        return root, q, model_q, rear, box_center

    def residual(vector: np.ndarray) -> np.ndarray:
        root, q, model_q, rear, box_center = unpack(vector)
        pin.forwardKinematics(context.model, data, model_q); pin.updateFramePlacements(context.model, data)
        values = []
        for sign, side in ((1., "left"), (-1., "right")):
            hand = data.oMf[context.model.getFrameId(f"{side}_rubber_hand")]
            R, p = base_R @ hand.rotation, root + base_R @ hand.translation
            support = p + R @ context.support_local[side]
            patch = R @ np.asarray(context.physical[side]["rotation"], dtype=np.float64)
            target = np.asarray((rear[0] - PRECONTACT_GAP_M, rear[1] + sign * separation * .5, z_contact), dtype=np.float64)
            values.extend((support - target) / .012)
            values.extend((patch[:, 0] - np.asarray((1., 0., 0.))) / .08)
            values.extend((patch[:, 2] - np.asarray((0., 0., -1.))) / .18)
        feet = {}
        for side in ("left", "right"):
            frame = data.oMf[context.model.getFrameId(f"{side}_ankle_roll_link")]
            p, R = root + base_R @ frame.translation, base_R @ frame.rotation
            feet[side] = (p, R)
            target_p, target_R = target_feet[side]
            values.extend(((p[:2] - target_p[:2]) / .090))
            values.extend(((p[2:] - target_p[2:]) / .006))
            values.extend(pin.log3(R @ target_R.T) / .18)
        pin.centerOfMass(context.model, data, model_q)
        com = root + base_R @ np.asarray(data.com[0], dtype=np.float64)
        center = .5 * (feet["left"][0] + feet["right"][0])
        values.extend((com[:2] - center[:2]) / .08)
        torso_pitch, _pelvis_pitch, relative_pitch = torso_metrics(context, data, base_R)
        values.append((torso_pitch - lean) / .14)
        values.append(relative_pitch / .30)
        elbows = elbow_angles(context, data, root, base_R)
        values.extend((np.asarray((elbows["left"], elbows["right"])) - 115.) / 26.)
        values.extend((q[:15] - q_reference[:15]) / 1.10)
        values.extend((q[15:] - q_reference[15:]) / 1.55)
        return np.asarray(values, dtype=np.float64)

    solve = least_squares(residual, np.clip(initial, low, high), bounds=(low, high), max_nfev=max_nfev, ftol=2.e-7, xtol=2.e-7, gtol=2.e-7)
    root, q, model_q, rear, box_center = unpack(solve.x)
    hands, transforms, data = hand_state(context, q, root, base_R, box_center)
    elbows = elbow_angles(context, data, root, base_R)
    torso_pitch, pelvis_pitch, relative_pitch = torso_metrics(context, data, base_R)
    collision = context.auditor.audit(model_q, root, base_R, box_center)
    wrist = min((float(record["signed_distance_m"]) for name, record in collision["per_link_box_clearance"].items() if any(token in name for token in ("wrist", "elbow", "forearm"))), default=float("inf"))
    body = min((float(record["signed_distance_m"]) for name, record in collision["per_link_box_clearance"].items() if any(token in name for token in ("knee", "thigh", "pelvis", "torso", "hip", "shoulder", "ankle"))), default=float("inf"))
    feet = {}
    for side in ("left", "right"):
        frame = data.oMf[context.model.getFrameId(f"{side}_ankle_roll_link")]
        feet[side] = (root + base_R @ frame.translation, base_R @ frame.rotation)
    import pinocchio as pin
    pin.centerOfMass(context.model, data, model_q)
    com = root + base_R @ np.asarray(data.com[0], dtype=np.float64)
    force = force_margin(context, q, data, transforms, base_R)
    hand_metrics, hard_reasons = {}, []
    for sign, side in ((1., "left"), (-1., "right")):
        support, normal, distal = hands[side]["support_world_m"], hands[side]["normal_world"], hands[side]["distal_world"]
        target = np.asarray((rear[0] - PRECONTACT_GAP_M, rear[1] + sign * separation * .5, z_contact), dtype=np.float64)
        before = abs(rear[0] - support[0]); after = abs(rear[0] - (support + .010 * normal)[0])
        normal_error, distal_error = angle_deg(normal, np.asarray((1., 0., 0.))), angle_deg(distal, np.asarray((0., 0., -1.)))
        surface = hands[side]["surface_box_m"]
        inside = bool(surface[:, 1].min() >= -.35 + .020 and surface[:, 1].max() <= .35 - .020 and support[2] <= .75 + 1.e-6 and support[2] >= .60 - 1.e-6)
        hand_metrics[side] = {
            "support_world_m": support, "target_world_m": target, "support_error_m": float(np.linalg.norm(support - target)),
            "palm_normal_world": normal, "finger_distal_world": distal, "palm_normal_error_deg": normal_error, "finger_down_error_deg": distal_error,
            "palm_support_inside_rear_face": inside, "palm_facing_arrow_start_world_m": support,
            "palm_facing_arrow_end_world_m": support + .010 * normal,
            "palm_facing_plus10mm_closer_to_rear_plane": bool(after < before - 1.e-5),
            "distance_to_rear_plane_before_m": before, "distance_to_rear_plane_after_m": after,
        }
    dyn = dynamic_clearance(context, eta)
    if collision["self_collision"]: hard_reasons.append("SELF_COLLISION")
    if max(value["palm_normal_error_deg"] for value in hand_metrics.values()) > 15.: hard_reasons.append("PALM_NORMAL_OVER_15DEG")
    if max(value["finger_down_error_deg"] for value in hand_metrics.values()) > 25.: hard_reasons.append("FINGER_DOWN_OVER_25DEG")
    if any(not value["palm_facing_plus10mm_closer_to_rear_plane"] for value in hand_metrics.values()): hard_reasons.append("PALM_DIRECTION_ARROW_INVALID")
    if any(not value["palm_support_inside_rear_face"] for value in hand_metrics.values()): hard_reasons.append("PALMAR_SUPPORT_OUTSIDE_ALLOWED_REGION")
    if any(value > 150. for value in elbows.values()): hard_reasons.append("ELBOW_STRAIGHT_OVER_150DEG")
    if min(elbows.values()) < 90.: hard_reasons.append("ELBOW_TOO_CLOSED")
    if wrist < .005: hard_reasons.append("WRIST_FOREARM_BOX_CLEARANCE_LT_5MM")
    if body < .005: hard_reasons.append("NONHAND_BODY_BOX_CLEARANCE_LT_5MM")
    if dyn < LEG_MARGIN_M: hard_reasons.append("DYNAMIC_LEG_CLEARANCE_LT_30MM")
    margin = support_margin(com, feet)
    if margin < .005: hard_reasons.append("COM_OUTSIDE_GROUND_SUPPORT")
    if abs(relative_pitch) > math.radians(25.): hard_reasons.append("EXCESSIVE_WAIST_HUNCH")
    preferred_penalty = (
        max(0., 5. - math.degrees(torso_pitch)) + max(0., math.degrees(torso_pitch) - 15.)
        + max(0., 100. - min(elbows.values())) / 8. + max(0., max(elbows.values()) - 130.) / 8.
        + max(0., .07 - force["min_translational_jacobian_singular_value"]) * 20.
        + max(0., force["max_torque_ratio_at_15N"] - .75) * 8.
    )
    objective = float(solve.cost + 100. * len(hard_reasons) + preferred_penalty + 8. * max(0., .030 - dyn))
    return {
        "eta": {"d_surface_to_body_m": d, "z_contact_m": z_contact, "hand_separation_m": separation, "torso_forward_lean_rad": lean, "torso_forward_lean_deg": math.degrees(lean), "root_height_m": root_height},
        "source_gait_index": int(source["index"]), "source_gait_time_s": float(source["time_s"]),
        "q_ref_29": q, "root_position_world_m": root, "root_rotation_world": base_R,
        "box_rear_plane_world_x": float(rear[0]), "box_center_world_m": box_center,
        "hands": hand_metrics, "elbow_angle_deg": elbows,
        "torso_world_pitch_deg": math.degrees(torso_pitch), "pelvis_world_pitch_deg": math.degrees(pelvis_pitch), "torso_pelvis_relative_pitch_deg": math.degrees(relative_pitch),
        "support_margin_m": margin, "dynamic_min_leg_clearance_m": dyn,
        "wrist_forearm_clearance_m": wrist, "nonhand_body_clearance_m": body,
        "force_margin": force, "self_collision": bool(collision["self_collision"]),
        "solver": {"success": bool(solve.success), "cost": float(solve.cost), "nfev": int(solve.nfev), "message": str(solve.message)},
        "hard_reasons": hard_reasons, "hard_pass": not hard_reasons, "objective": objective,
    }


def eta_bounds(context: Context):
    return np.asarray(((context.d_min, context.d_min + .15), CONTACT_Z_BOUNDS, SEPARATION_BOUNDS, LEAN_BOUNDS_RAD, ROOT_HEIGHT_BOUNDS), dtype=np.float64)


def eta_vector(candidate: dict) -> np.ndarray:
    eta = candidate["eta"]
    return np.asarray((eta["d_surface_to_body_m"], eta["z_contact_m"], eta["hand_separation_m"], eta["torso_forward_lean_rad"], eta["root_height_m"]), dtype=np.float64)


def candidate_summary(identifier: str, candidate: dict, provenance: str) -> dict:
    hands = candidate["hands"]
    return {
        "candidate_id": identifier, "provenance": provenance, "hard_pass": candidate["hard_pass"], "hard_reasons": ";".join(candidate["hard_reasons"]), "objective": candidate["objective"],
        **candidate["eta"], "torso_world_pitch_deg": candidate["torso_world_pitch_deg"], "torso_pelvis_relative_pitch_deg": candidate["torso_pelvis_relative_pitch_deg"],
        "palm_angle_left_deg": hands["left"]["palm_normal_error_deg"], "palm_angle_right_deg": hands["right"]["palm_normal_error_deg"],
        "finger_down_left_deg": hands["left"]["finger_down_error_deg"], "finger_down_right_deg": hands["right"]["finger_down_error_deg"],
        "elbow_left_deg": candidate["elbow_angle_deg"]["left"], "elbow_right_deg": candidate["elbow_angle_deg"]["right"],
        "dynamic_min_leg_clearance_m": candidate["dynamic_min_leg_clearance_m"], "wrist_forearm_clearance_m": candidate["wrist_forearm_clearance_m"],
        "nonhand_body_clearance_m": candidate["nonhand_body_clearance_m"], "support_margin_m": candidate["support_margin_m"],
        "max_torque_ratio": candidate["force_margin"]["max_torque_ratio_at_15N"], "available_push_force_N": candidate["force_margin"]["available_forward_push_force_N"],
        "jacobian_sigma_min": candidate["force_margin"]["min_translational_jacobian_singular_value"],
    }


def select_diverse(candidates: list[tuple[str, dict]], count: int) -> list[tuple[str, dict]]:
    selected: list[tuple[str, dict]] = []
    for item in candidates:
        eta = item[1]["eta"]
        if all(abs(eta["d_surface_to_body_m"] - other[1]["eta"]["d_surface_to_body_m"]) > .015 or abs(eta["z_contact_m"] - other[1]["eta"]["z_contact_m"]) > .012 or abs(eta["hand_separation_m"] - other[1]["eta"]["hand_separation_m"]) > .020 or abs(eta["torso_forward_lean_deg"] - other[1]["eta"]["torso_forward_lean_deg"]) > 2.5 for other in selected):
            selected.append(item)
        if len(selected) == count:
            break
    if len(selected) < count:
        for item in candidates:
            if item not in selected:
                selected.append(item)
            if len(selected) == count:
                break
    return selected


def choose_cycle(context: Context) -> np.ndarray:
    indices = context.steady_indices
    q = context.gait["joint_pos_29"][indices]
    scores = {}
    for lag in range(18, min(80, len(indices) // 2)):
        scores[lag] = float(np.mean((q[:-lag] - q[lag:]) ** 2))
    lag = min(scores, key=scores.get)
    return indices[-lag:]


def build_reference(context: Context, candidate: dict, label: str) -> dict:
    cycle = choose_cycle(context)
    phase_ids = np.linspace(0, len(cycle), 16, endpoint=False, dtype=int)
    q_refs, roots, rotations, palm_targets, contact_points, rows = [], [], [], [], [], []
    eta = eta_vector(candidate)
    for ordinal, phase_index in enumerate(phase_ids):
        source = phase_source(context, int(cycle[phase_index]))
        q_start = candidate["q_ref_29"] if ordinal == 0 else q_refs[-1]
        solved = solve_pose(context, eta, source, q_start=q_start, max_nfev=140)
        q_refs.append(solved["q_ref_29"]); roots.append(solved["root_position_world_m"]); rotations.append(solved["root_rotation_world"])
        palm_targets.append(np.asarray([solved["hands"][side]["target_world_m"] for side in ("left", "right")]))
        contact_points.append(np.asarray([solved["hands"][side]["support_world_m"] for side in ("left", "right")]))
        rows.append({"phase": ordinal / 16., "source_gait_index": source["index"], "hard_pass": solved["hard_pass"], "hard_reasons": solved["hard_reasons"], "dynamic_min_leg_clearance_m": solved["dynamic_min_leg_clearance_m"], "palm_normal_max_deg": max(solved["hands"][side]["palm_normal_error_deg"] for side in ("left", "right"))})
    q_refs_a = np.asarray(q_refs); roots_a = np.asarray(roots); rotations_a = np.asarray(rotations)
    wrap_q = float(np.max(np.abs(q_refs_a[0] - q_refs_a[-1]))); max_delta = float(np.max(np.abs(np.diff(q_refs_a, axis=0))))
    npz_path = context.root / f"S1V_{label}_reference.npz"
    np.savez_compressed(npz_path, phase=np.arange(16, dtype=np.float64) / 16., q_ref_29=q_refs_a, root_ref=roots_a, root_rotation_ref=rotations_a, palm_ref=np.asarray(palm_targets), contact_points=np.asarray(contact_points), source_gait_indices=np.asarray([row["source_gait_index"] for row in rows], dtype=np.int64))
    return {"path": str(npz_path), "phase_count": 16, "cycle_source_indices": cycle, "retarget_rows": rows, "periodic_wrap_max_joint_delta_rad": wrap_q, "max_adjacent_joint_delta_rad": max_delta, "all_phase_hard_pass": bool(all(row["hard_pass"] for row in rows))}


def render_sixway(context: Context, selected: list[tuple[str, dict]]) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pinocchio as pin
    fig, axes = plt.subplots(len(selected), 2, figsize=(14, 3.8 * len(selected)), constrained_layout=True)
    if len(selected) == 1: axes = np.asarray([axes])
    edges = (("pelvis", "left_hip_pitch_link"), ("left_hip_pitch_link", "left_knee_link"), ("left_knee_link", "left_ankle_roll_link"), ("pelvis", "right_hip_pitch_link"), ("right_hip_pitch_link", "right_knee_link"), ("right_knee_link", "right_ankle_roll_link"), ("torso_link", "left_shoulder_pitch_link"), ("left_shoulder_pitch_link", "left_elbow_link"), ("left_elbow_link", "left_wrist_yaw_link"), ("torso_link", "right_shoulder_pitch_link"), ("right_shoulder_pitch_link", "right_elbow_link"), ("right_elbow_link", "right_wrist_yaw_link"))
    for row, (identifier, item) in enumerate(selected):
        q, root, R = item["q_ref_29"], item["root_position_world_m"], item["root_rotation_world"]
        model_q = np.zeros(context.model.nq); model_q[list(context.policy_indices)] = q
        data = context.model.createData(); pin.forwardKinematics(context.model, data, model_q); pin.updateFramePlacements(context.model, data)
        points = {name: root + R @ data.oMf[context.model.getFrameId(name)].translation for edge in edges for name in edge}
        box = item["box_center_world_m"]; rear = box[0] - .70
        for axis, projection, title in ((axes[row, 0], (1, 2), "front: y/z"), (axes[row, 1], (0, 2), "side: x/z")):
            for first, second in edges:
                a, b = points[first], points[second]
                axis.plot([a[projection[0]], b[projection[0]]], [a[projection[1]], b[projection[1]]], "-o", color="#273746", ms=2.5, lw=1.5)
            if projection[0] == 1:
                axis.add_patch(plt.Rectangle((-.35, 0.), .70, .80, fill=False, ec="#a04000", lw=2))
            else:
                axis.add_patch(plt.Rectangle((rear, 0.), 1.40, .80, fill=False, ec="#a04000", lw=2))
            for side, color in (("left", "#0b6e99"), ("right", "#b03a2e")):
                hand = item["hands"][side]; support = np.asarray(hand["support_world_m"]); normal = np.asarray(hand["palm_normal_world"]); distal = np.asarray(hand["finger_distal_world"])
                axis.arrow(support[projection[0]], support[projection[1]], .09 * normal[projection[0]], .09 * normal[projection[1]], color=color, width=.0015, head_width=.015, length_includes_head=True)
                axis.arrow(support[projection[0]], support[projection[1]], .07 * distal[projection[0]], .07 * distal[projection[1]], color="#27ae60", width=.0012, head_width=.012, length_includes_head=True)
            axis.set_aspect("equal", adjustable="box"); axis.set_xlabel(title.split(": ")[1].split("/")[0] + " (m)"); axis.set_ylabel(title.split("/")[1] + " (m)")
            axis.grid(alpha=.2)
        metrics = f"d={item['eta']['d_surface_to_body_m']:.3f} z={item['eta']['z_contact_m']:.3f} sep={item['eta']['hand_separation_m']:.3f} lean={item['torso_world_pitch_deg']:.1f}deg | palm={item['hands']['left']['palm_normal_error_deg']:.1f}/{item['hands']['right']['palm_normal_error_deg']:.1f} finger={item['hands']['left']['finger_down_error_deg']:.1f}/{item['hands']['right']['finger_down_error_deg']:.1f} elbow={item['elbow_angle_deg']['left']:.0f}/{item['elbow_angle_deg']['right']:.0f} clr={item['dynamic_min_leg_clearance_m']*1000:.0f}mm torque={item['force_margin']['max_torque_ratio_at_15N']:.2f}"
        axes[row, 0].set_title(f"{identifier} | {metrics}", fontsize=8, loc="left")
    path = context.root / "S1V_POSTURE_6WAY.png"; fig.savefig(path, dpi=180); plt.close(fig)
    return str(path)


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    try:
        from scipy.stats import qmc
        from scipy.optimize import minimize
        context = load_context(root)
        bounds = eta_bounds(context); sampler = qmc.LatinHypercube(d=5, seed=20260815)
        samples = qmc.scale(sampler.random(N_OUTER), bounds[:, 0], bounds[:, 1])
        outer = []
        for index, eta in enumerate(samples):
            source = phase_source(context, int(context.steady_indices[index % len(context.steady_indices)]))
            result = solve_pose(context, eta, source)
            outer.append((f"LHS_{index:03d}", result))
        ranked = sorted(outer, key=lambda item: item[1]["objective"])
        refined = []
        for ordinal, (_identifier, initial) in enumerate(ranked[:N_TOP_REFINED]):
            start_eta = eta_vector(initial)
            source = phase_source(context, int(initial["source_gait_index"]))
            cache: dict[tuple[float, ...], dict] = {}
            def objective(eta):
                key = tuple(np.round(np.asarray(eta, dtype=np.float64), 7))
                if key not in cache: cache[key] = solve_pose(context, np.asarray(eta, dtype=np.float64), source, max_nfev=75)
                return cache[key]["objective"]
            local = minimize(objective, start_eta, method="SLSQP", bounds=[tuple(item) for item in bounds], options={"maxiter": 5, "ftol": 1.e-4, "disp": False})
            eta_refined = np.asarray(local.x, dtype=np.float64)
            starts = [source["q"], initial["q_ref_29"], phase_source(context, int(context.steady_indices[(ordinal * 17 + 37) % len(context.steady_indices)]))["q"]]
            trials = [solve_pose(context, eta_refined, source, q_start=start, max_nfev=180) for start in starts]
            best = min(trials, key=lambda item: item["objective"])
            best["refinement"] = {"method": "SLSQP outer eta + bounded least_squares whole-body inner", "SLSQP_success": bool(local.success), "SLSQP_message": str(local.message), "SLSQP_nit": int(local.nit), "multistarts": len(trials)}
            refined.append((f"REF_{ordinal:02d}", best))
        all_candidates = outer + refined
        hard = sorted([item for item in all_candidates if item[1]["hard_pass"]], key=lambda item: item[1]["objective"])
        if len(hard) < 6:
            write_json(root / "s1v_posture_ranking.json", {"status": "FAIL", "reason": "FEWER_THAN_SIX_HARD_SAFE_CORRECTED_PALMAR_REFERENCES", "hard_safe_count": len(hard), "gait_d_min_m": context.d_min, "candidates": {identifier: candidate for identifier, candidate in all_candidates}})
            with (root / "s1v_posture_candidates.csv").open("w", newline="") as stream:
                rows = [candidate_summary(identifier, candidate, "LHS" if identifier.startswith("LHS") else "REFINED") for identifier, candidate in all_candidates]
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            print("S1V_POSTURE_DISCOVERY=FAIL", flush=True); return 2
        selected = select_diverse(hard, 6)
        labeled = []
        for ordinal, (_identifier, candidate) in enumerate(selected, start=1):
            label = f"C{ordinal}"; candidate["candidate_id"] = label; candidate["source_candidate_id"] = _identifier
            labeled.append((label, candidate))
        references = {label: build_reference(context, candidate, label) for label, candidate in labeled[:3]}
        image = render_sixway(context, labeled)
        csv_rows = [candidate_summary(identifier, candidate, "LHS" if identifier.startswith("LHS") else "REFINED") for identifier, candidate in all_candidates]
        with (root / "s1v_posture_candidates.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0])); writer.writeheader(); writer.writerows(csv_rows)
        ranking = {
            "status": "PASS", "S1T_old_postures": {"OLD_P1": "INVALID", "OLD_P2": "INVALID", "used_as_warm_start": False},
            "search": {"outer": "128-point Latin hypercube in eta", "eta_order": ["d_surface_to_body", "z_contact", "hand_separation", "torso_forward_lean", "root_height"], "bounds": bounds, "top_refined": N_TOP_REFINED, "max_multistarts_per_refinement": N_REFINEMENT_MULTISTART, "gait_derived_d_min_m": context.d_min},
            "palm_frame": "S1T canonical physical PALMAR_FACE; +10mm normal arrow must approach the box rear plane", "postures": {label: candidate for label, candidate in labeled},
            "references": references, "all_candidate_count": len(all_candidates), "hard_safe_count": len(hard), "sixway_image": image,
        }
        write_json(root / "s1v_posture_ranking.json", ranking)
        print("S1V_POSTURE_DISCOVERY=PASS", flush=True)
        return 0
    except BaseException as exc:
        write_json(root / "s1v_posture_discovery_failure.json", {"exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
