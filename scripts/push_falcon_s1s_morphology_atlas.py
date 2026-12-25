#!/usr/bin/env python3
"""S1S: bounded morphology-first whole-body ergonomic pre-push atlas.

This is deliberately an offline Pinocchio/SciPy posture study.  It never
calls a policy, creates physics, learns PPO, or moves the box.  The two S1N
settled foot poses are held fixed while the root, lower 15-D, and upper 14-D
coordinates jointly solve real palmar pre-contact targets.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1N_ROOT = Path("/root/autodl-tmp/robotics/runs/s1n_natural_stance_20260814_030730")
S1Q = Path("/root/autodl-tmp/robotics/runs/push_falcon_s1q_20260814_065837/s1q_seed_candidates.json")
BOX_HALF = np.asarray((.70, .35, .40), dtype=np.float64)
FOOT_HALF_LENGTH_M = .090
FOOT_HALF_WIDTH_M = .050
FOOT_MARGIN_M = .015
TARGET_GAP_M = .040
HEIGHTS_M = (.68, .72, .75)
NOMINAL_HALF_SEPARATION_M = .180
SEPARATION_DELTAS_M = (-.050, .0, .050)
MAX_SEEDS = 4
MIRROR_SIGNS = np.asarray((1., -1., -1., 1., -1., 1., -1.), dtype=np.float64)

for location in (REPO / "src", REPO / "scripts", FALCON):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rotation_y(angle: float) -> np.ndarray:
    cosine, sine = math.cos(float(angle)), math.sin(float(angle))
    return np.asarray(((cosine, 0., sine), (0., 1., 0.), (-sine, 0., cosine)), dtype=np.float64)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    product = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1.0e-12)
    return float(np.degrees(np.arccos(np.clip(float(first @ second) / product, -1., 1.))))


def rpy_from_rotation(rotation: np.ndarray) -> np.ndarray:
    import pinocchio as pin

    return np.asarray(pin.rpy.matrixToRpy(np.asarray(rotation, dtype=np.float64)), dtype=np.float64)


def support_margin(point_xy: np.ndarray, foot_positions: dict[str, np.ndarray], foot_rotations: dict[str, np.ndarray]) -> tuple[float, np.ndarray]:
    """Conservative two-foot rectangle hull margin, in metres."""
    from scipy.spatial import ConvexHull

    corners = []
    for side in ("left", "right"):
        center, rotation = foot_positions[side], foot_rotations[side]
        forward, lateral = rotation[:2, 0], rotation[:2, 1]
        for sx in (-1., 1.):
            for sy in (-1., 1.):
                corners.append(center[:2] + sx * FOOT_HALF_LENGTH_M * forward + sy * FOOT_HALF_WIDTH_M * lateral)
    polygon = np.asarray(corners, dtype=np.float64)
    hull = ConvexHull(polygon)
    equations = hull.equations
    distances = -(equations[:, :2] @ np.asarray(point_xy, dtype=np.float64) + equations[:, 2]) / np.maximum(np.linalg.norm(equations[:, :2], axis=1), 1.0e-12)
    return float(np.min(distances)), polygon[hull.vertices]


@dataclass
class Stance:
    stance_id: str
    d_init_m: float
    q_policy: np.ndarray
    root_pos: np.ndarray
    root_rotation: np.ndarray
    box_center: np.ndarray
    foot_positions: dict[str, np.ndarray]
    foot_rotations: dict[str, np.ndarray]


def load_stance(d_init: float, components: dict) -> Stance:
    import pinocchio as pin
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n

    payload = json.loads((S1N_ROOT / f"settled_stance_{d_init:.3f}.json").read_text())["settled"]
    q_policy = np.concatenate((np.asarray(payload["q_lower_15d"], dtype=np.float64), np.asarray(payload["q_upper_14d"], dtype=np.float64)))
    q_model = s1m.compose_model_q(components["model"], components["policy_q_indices"], q_policy[:15], q_policy[15:])
    root_pos = np.asarray(payload["root_position_w_m"], dtype=np.float64)
    root_rotation = s1n.rotation_wxyz(np.asarray(payload["root_quaternion_wxyz"], dtype=np.float64))
    data = components["model"].createData()
    pin.forwardKinematics(components["model"], data, q_model)
    pin.updateFramePlacements(components["model"], data)
    foot_positions, foot_rotations = {}, {}
    for side in ("left", "right"):
        frame = data.oMf[components["model"].getFrameId(f"{side}_ankle_roll_link")]
        foot_positions[side] = root_pos + root_rotation @ frame.translation
        foot_rotations[side] = root_rotation @ frame.rotation
    observed = {side: np.asarray(payload["feet_world_m"][side], dtype=np.float64) for side in ("left", "right")}
    if max(float(np.linalg.norm(foot_positions[side] - observed[side])) for side in observed) > 1.e-5:
        raise RuntimeError("S1S_S1N_FOOT_FK_REPLAY_MISMATCH")
    return Stance(
        stance_id=f"STANCE_{'A' if abs(d_init-.365) < 1.e-9 else 'B'}",
        d_init_m=float(d_init), q_policy=q_policy, root_pos=root_pos, root_rotation=root_rotation,
        box_center=np.asarray(payload["box_state_w"], dtype=np.float64)[:3],
        foot_positions=foot_positions, foot_rotations=foot_rotations,
    )


def upper_seeds(stance: Stance) -> list[tuple[str, np.ndarray]]:
    source = json.loads(S1Q.read_text())
    bent = np.asarray(next(row for row in source["candidates"] if row["candidate_id"] == "S1Q_D0p365_Z0p68")["q_upper_14d"], dtype=np.float64)
    mirrored = np.concatenate((MIRROR_SIGNS * bent[7:], MIRROR_SIGNS * bent[:7]))
    rng = np.random.default_rng(9137 + int(round(1000 * stance.d_init_m)))
    random_small = np.asarray(bent + rng.normal(0., .10, size=14), dtype=np.float64)
    # The known bent reference is tried first because it is closest to the
    # requested elbow regime.  Remaining named starts are only consumed when
    # the preceding one fails a hard geometric gate; this remains within the
    # S1S maximum of four starts per target rather than doing gratuitous
    # duplicate local solves.
    return [("s1q_best_bent_arm", bent), ("neutral", np.zeros(14, dtype=np.float64)), ("mirrored_ergonomic", mirrored), ("random_small_perturbation", random_small)]


def policy_limits(components: dict) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(components["policy_q_indices"], dtype=np.int64)
    model = components["model"]
    return np.asarray(model.lowerPositionLimit[indices], dtype=np.float64), np.asarray(model.upperPositionLimit[indices], dtype=np.float64)


def hand_state(model, data, q_model: np.ndarray, root_pos: np.ndarray, root_rotation: np.ndarray, components: dict, box_center: np.ndarray) -> dict:
    import pinocchio as pin
    from falcon_g1.physical_palmar_frame import get_physical_palmar_frame

    pin.forwardKinematics(model, data, q_model)
    pin.updateFramePlacements(model, data)
    result = {}
    for side in ("left", "right"):
        hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        hand_position, hand_rotation = root_pos + root_rotation @ hand.translation, root_rotation @ hand.rotation
        physical = get_physical_palmar_frame(side)
        palm_frame = np.asarray(physical["rotation"], dtype=np.float64)
        support = hand_position + hand_rotation @ np.asarray(physical["offset"], dtype=np.float64)
        normal, distal = hand_rotation @ palm_frame[:, 0], hand_rotation @ palm_frame[:, 2]
        surface = np.asarray(components["surface_vertices"][side], dtype=np.float64) @ hand_rotation.T + hand_position
        dorsal = np.asarray(components["dorsal_vertices"][side], dtype=np.float64) @ hand_rotation.T + hand_position
        full = np.asarray(components["palms"][side]["points"], dtype=np.float64) @ hand_rotation.T + hand_position
        result[side] = {
            "support_world_m": support, "normal_world": normal, "distal_world": distal,
            "support_B": support - box_center, "surface_B": surface - box_center,
            "dorsal_B": dorsal - box_center, "full_B": full - box_center,
            "normal_error_deg": angle_deg(normal, np.asarray((1., 0., 0.))),
            "gap_m": float(-BOX_HALF[0] - (support - box_center)[0]),
        }
    return result


def signed_point_box_min(points_B: np.ndarray) -> float:
    points = np.asarray(points_B, dtype=np.float64)
    below = np.maximum(-BOX_HALF[None, :] - points, 0.)
    above = np.maximum(points - BOX_HALF[None, :], 0.)
    distance = np.linalg.norm(below + above, axis=1)
    inside = np.all((points >= -BOX_HALF) & (points <= BOX_HALF), axis=1)
    if np.any(inside):
        depth = np.min(np.minimum(points[inside] + BOX_HALF, BOX_HALF - points[inside]), axis=1)
        distance[inside] = -depth
    return float(np.min(distance))


def elbow_angles(model, data, q_model: np.ndarray, root_pos: np.ndarray, root_rotation: np.ndarray) -> dict[str, float]:
    import pinocchio as pin

    pin.forwardKinematics(model, data, q_model)
    pin.updateFramePlacements(model, data)
    def point(name: str) -> np.ndarray:
        return root_pos + root_rotation @ data.oMf[model.getFrameId(name)].translation
    output = {}
    for side in ("left", "right"):
        output[side] = angle_deg(point(f"{side}_shoulder_pitch_link") - point(f"{side}_elbow_link"), point(f"{side}_wrist_yaw_link") - point(f"{side}_elbow_link"))
    return output


class CollisionAuditor:
    """Exact S1L box-clearance semantics with USD shapes loaded only once."""

    def __init__(self, components: dict):
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c

        self.model, self.geom, self.body_names = components["model"], components["geom"], components["body_names"]
        self.shapes = cp2c.load_collision_shapes(self.body_names)
        self.link_group = cp2c.link_group

    def audit(self, q: np.ndarray, root_pos: np.ndarray, root_rotation: np.ndarray, box_center: np.ndarray) -> dict:
        import pinocchio as pin

        data, geom_data = self.model.createData(), pin.GeometryData(self.geom)
        pin.forwardKinematics(self.model, data, q); pin.updateFramePlacements(self.model, data)
        pin.computeCollisions(self.model, data, self.geom, geom_data, q, False)
        self_pairs = []
        for index, pair in enumerate(self.geom.collisionPairs):
            if geom_data.collisionResults[index].isCollision():
                first, second = self.geom.geometryObjects[pair.first], self.geom.geometryObjects[pair.second]
                self_pairs.append({"first": first.name, "second": second.name})
        records = {}
        for shape in self.shapes:
            link = shape["link_name"]
            if not self.model.existFrame(link):
                continue
            frame = data.oMf[self.model.getFrameId(link)]
            rotation, position = root_rotation @ frame.rotation, root_pos + root_rotation @ frame.translation
            points_B = np.asarray(shape["local_points"], dtype=np.float64) @ rotation.T + position - box_center[None, :]
            value = signed_point_box_min(points_B)
            if link not in records or value < records[link]["signed_distance_m"]:
                records[link] = {"signed_distance_m": value, "group": self.link_group(link)}
        forbidden = {name: value for name, value in records.items() if value["group"] != "hand_full"}
        groups = {}
        for link, value in forbidden.items():
            group = value["group"]
            if group not in groups or value["signed_distance_m"] < groups[group]["signed_distance_m"]:
                groups[group] = {"link": link, **value}
        return {
            "self_collision": bool(self_pairs), "self_collision_pairs": self_pairs,
            "per_link_box_clearance": records, "per_group_box_clearance": groups,
            "nonhand_clearance_pass": bool(all(value["signed_distance_m"] >= .005 for value in forbidden.values())),
        }


def solve_one(components: dict, auditor: CollisionAuditor, stance: Stance, height: float, half_separation: float, seed_name: str, seed_upper: np.ndarray) -> dict:
    """Joint root/lower/upper solve subject to fixed full ankle poses."""
    from scipy.optimize import least_squares
    import pinocchio as pin
    import s1m_command_space_wholebody_qualification as s1m

    model, policy_indices = components["model"], components["policy_q_indices"]
    q_lower_bound, q_upper_bound = policy_limits(components)
    low = np.concatenate((np.asarray((-.14, -.030, -.10, -.38)), q_lower_bound + 1.e-6))
    high = np.concatenate((np.asarray((+.14, +.030, +.10, +.42)), q_upper_bound - 1.e-6))
    q0 = stance.q_policy.copy(); q0[15:] = np.clip(seed_upper, q_lower_bound[15:] + 1.e-5, q_upper_bound[15:] - 1.e-5)
    initial = np.concatenate((np.zeros(4, dtype=np.float64), q0))
    target_support = {
        "left": stance.box_center + np.asarray((-BOX_HALF[0] - TARGET_GAP_M, +half_separation, height - stance.box_center[2]), dtype=np.float64),
        "right": stance.box_center + np.asarray((-BOX_HALF[0] - TARGET_GAP_M, -half_separation, height - stance.box_center[2]), dtype=np.float64),
    }
    reference_q, data = stance.q_policy.copy(), model.createData()
    support_center_xy = .5 * (stance.foot_positions["left"][:2] + stance.foot_positions["right"][:2])

    def unpack(vector: np.ndarray):
        root = stance.root_pos + np.asarray((vector[0], vector[1], vector[2]), dtype=np.float64)
        rotation = stance.root_rotation @ rotation_y(float(vector[3]))
        q_policy = np.asarray(vector[4:], dtype=np.float64)
        q_model = s1m.compose_model_q(model, policy_indices, q_policy[:15], q_policy[15:])
        return root, rotation, q_policy, q_model

    def residual(vector: np.ndarray) -> np.ndarray:
        root, rotation, q_policy, q_model = unpack(vector)
        pin.forwardKinematics(model, data, q_model)
        pin.updateFramePlacements(model, data)
        values: list[float] = []
        # Fixed contact pose: position and orientation of both ankle-roll links.
        for side in ("left", "right"):
            foot = data.oMf[model.getFrameId(f"{side}_ankle_roll_link")]
            position, orient = root + rotation @ foot.translation, rotation @ foot.rotation
            values.extend((position - stance.foot_positions[side]) / .002)
            values.extend(pin.log3(orient @ stance.foot_rotations[side].T) / .025)
        hands = hand_state(model, data, q_model, root, rotation, components, stance.box_center)
        for side in ("left", "right"):
            item = hands[side]
            values.extend((item["support_world_m"] - target_support[side]) / .012)
            values.extend((item["normal_world"] - np.asarray((1., 0., 0.))) / .10)
            values.extend((item["distal_world"] - np.asarray((0., 0., -1.))) / .45)
        elbows = elbow_angles(model, data, q_model, root, rotation)
        values.extend((np.asarray((elbows["left"], elbows["right"])) - 115.) / 18.)
        # Balance is a real feasibility requirement, not merely a final
        # ranking feature.  Center it softly in the fixed two-foot support
        # region; the later exact hull margin remains the hard gate.
        pin.centerOfMass(model, data, q_model)
        com_world = root + rotation @ np.asarray(data.com[0], dtype=np.float64)
        values.extend((com_world[:2] - support_center_xy) / .030)
        # Naturalness is a soft preference only: no lower q is exact-tracked.
        values.extend((q_policy[:15] - reference_q[:15]) / 1.75)
        values.extend((q_policy[15:] - seed_upper) / 1.45)
        values.extend(np.asarray((vector[0] / .12, vector[1] / .025, vector[2] / .09, (vector[3] - .14) / .28)))
        return np.asarray(values, dtype=np.float64)

    # This is a bounded atlas, not an open-ended global search.  A small,
    # deterministic numerical budget keeps all 72 permitted solves short.
    result = least_squares(residual, np.clip(initial, low, high), bounds=(low, high), max_nfev=45, ftol=2.e-7, xtol=2.e-7, gtol=2.e-7)
    root, rotation, q_policy, q_model = unpack(result.x)
    data_eval = model.createData()
    hands = hand_state(model, data_eval, q_model, root, rotation, components, stance.box_center)
    collision = auditor.audit(q_model, root, rotation, stance.box_center)
    elbows = elbow_angles(model, model.createData(), q_model, root, rotation)
    pin.forwardKinematics(model, data_eval, q_model); pin.updateFramePlacements(model, data_eval)
    feet = {}
    for side in ("left", "right"):
        foot = data_eval.oMf[model.getFrameId(f"{side}_ankle_roll_link")]
        position, orient = root + rotation @ foot.translation, rotation @ foot.rotation
        feet[side] = {"position_world_m": position, "position_error_m": float(np.linalg.norm(position - stance.foot_positions[side])), "orientation_error_deg": angle_deg(orient[:, 0], stance.foot_rotations[side][:, 0])}
    pin.centerOfMass(model, data_eval, q_model)
    com = root + rotation @ np.asarray(data_eval.com[0], dtype=np.float64)
    com_margin, support_polygon = support_margin(com[:2], stance.foot_positions, stance.foot_rotations)
    wrist = min((float(item["signed_distance_m"]) for name, item in collision["per_link_box_clearance"].items() if "wrist" in name or "elbow" in name), default=float("inf"))
    knee = min((float(item["signed_distance_m"]) for name, item in collision["per_link_box_clearance"].items() if any(token in name for token in ("knee", "pelvis", "torso", "shoulder"))), default=float("inf"))
    full_hand_clearance = {side: signed_point_box_min(hands[side]["full_B"]) for side in ("left", "right")}
    surface_inside = {}
    dorsal_leads = {}
    for side in ("left", "right"):
        support = hands[side]["surface_B"]
        dorsal = hands[side]["dorsal_B"]
        surface_inside[side] = bool(np.min(support[:, 1]) >= -BOX_HALF[1] + .020 and np.max(support[:, 1]) <= BOX_HALF[1] - .020 and np.min(support[:, 2]) >= -BOX_HALF[2] + .015 and np.max(support[:, 2]) <= BOX_HALF[2] - .015)
        dorsal_leads[side] = bool(np.max(dorsal[:, 0]) > np.max(support[:, 0]) + .002)
    torso = rotation @ data_eval.oMf[model.getFrameId("torso_link")].rotation
    root_pitch, torso_pitch = float(rpy_from_rotation(rotation)[1]), float(rpy_from_rotation(torso)[1])
    reasons = []
    if max(item["position_error_m"] for item in feet.values()) > .004 or max(item["orientation_error_deg"] for item in feet.values()) > 3.: reasons.append("FIXED_FOOT_POSE_ERROR")
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if min(full_hand_clearance.values()) < -.001: reasons.append("HAND_OR_BOX_PENETRATION")
    if wrist < .020: reasons.append("WRIST_FOREARM_CLEARANCE_LT_20MM")
    if knee < .080: reasons.append("KNEE_BODY_CLEARANCE_LT_80MM")
    if max(hands[side]["normal_error_deg"] for side in hands) > 20.: reasons.append("PALM_NORMAL_OVER_20DEG")
    if any(not surface_inside[side] for side in surface_inside): reasons.append("PALMAR_SUPPORT_OUTSIDE_REAR_FACE")
    if any(dorsal_leads.values()): reasons.append("HAND_BACK_GEOMETRY_LEADS")
    if any(not (.030 <= hands[side]["gap_m"] <= .050) for side in hands): reasons.append("PALM_GAP_OUTSIDE_30_TO_50MM")
    if max(elbows.values()) > 155.: reasons.append("ELBOW_STRAIGHT_OVER_155DEG")
    if com_margin < FOOT_MARGIN_M: reasons.append("COM_SUPPORT_MARGIN_LT_15MM")
    natural = {
        "palm_gap_error": float(np.mean([abs(hands[side]["gap_m"] - TARGET_GAP_M) for side in hands]) / .010),
        "palm_normal_error": float(max(hands[side]["normal_error_deg"] for side in hands) / 20.),
        "elbow_error": float(np.mean([abs(elbows[side] - 115.) for side in elbows]) / 30.),
        "wrist_clearance_cost": float(max(0., .050 - wrist) / .050),
        "knee_clearance_cost": float(max(0., .120 - knee) / .120),
        "torso_pitch_cost": float(abs(torso_pitch - .15) / .35),
        "symmetry_cost": float((abs(elbows["left"] - elbows["right"]) / 35.) + abs(hands["left"]["gap_m"] - hands["right"]["gap_m"]) / .020),
        "com_margin_cost": float(max(0., .040 - com_margin) / .040),
    }
    score = float(sum(natural.values()))
    return {
        "stance_id": stance.stance_id, "d_init_m": stance.d_init_m, "z_contact_m": float(height), "half_hand_separation_m": float(half_separation), "hand_separation_m": float(2 * half_separation), "seed": seed_name,
        "solver": {"success": bool(result.success), "status": int(result.status), "message": str(result.message), "nfev": int(result.nfev), "cost": float(result.cost), "residual_l2": float(np.linalg.norm(residual(result.x)))},
        "root_position_w_m": root, "root_rotation_w": rotation, "root_pitch_rad": root_pitch, "torso_pitch_rad": torso_pitch,
        "q_full_29d": q_policy, "q_lower_15d": q_policy[:15], "q_upper_14d": q_policy[15:], "box_center_w_m": stance.box_center,
        "target_support_world_m": target_support, "hands": hands, "elbow_deg": elbows, "collision": collision, "feet": feet,
        "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee, "full_hand_clearance_m": full_hand_clearance,
        "palmar_support_inside_rear_face": surface_inside, "dorsal_leads": dorsal_leads,
        "com_world_m": com, "com_support_margin_m": com_margin, "support_polygon_xy_m": support_polygon,
        "ergonomic_cost_terms": natural, "ergonomic_push_score": score, "hard_gate_reasons": reasons, "hard_safety_pass": not reasons,
    }


def attempt_key(row: dict) -> tuple:
    return (not row["hard_safety_pass"], row["ergonomic_push_score"], row["solver"]["cost"], row["solver"]["nfev"])


def candidate_id(row: dict) -> str:
    return f"S1S_{row['stance_id']}_Z{row['z_contact_m']:.2f}_SEP{row['hand_separation_m']:.2f}".replace(".", "p")


def compact(row: dict) -> dict:
    return {
        "candidate_id": candidate_id(row), "stance_id": row["stance_id"], "d_init_m": row["d_init_m"], "z_contact_m": row["z_contact_m"], "hand_separation_m": row["hand_separation_m"], "seed": row["seed"],
        "hard_safety_pass": row["hard_safety_pass"], "hard_gate_reasons": row["hard_gate_reasons"], "ergonomic_push_score": row["ergonomic_push_score"],
        "palm_gap_m": {side: row["hands"][side]["gap_m"] for side in ("left", "right")}, "palm_normal_error_deg": {side: row["hands"][side]["normal_error_deg"] for side in ("left", "right")},
        "elbow_deg": row["elbow_deg"], "root_pitch_rad": row["root_pitch_rad"], "torso_pitch_rad": row["torso_pitch_rad"], "wrist_forearm_clearance_m": row["wrist_forearm_clearance_m"], "knee_body_clearance_m": row["knee_body_clearance_m"], "com_support_margin_m": row["com_support_margin_m"], "full_hand_clearance_m": row["full_hand_clearance_m"],
    }


def training_reference(row: dict) -> dict:
    """Persist enough detail to reproduce a candidate, never mesh clouds."""
    return {
        **compact(row), "q_full_29d": row["q_full_29d"], "q_lower_15d": row["q_lower_15d"], "q_upper_14d": row["q_upper_14d"],
        "root_position_w_m": row["root_position_w_m"], "root_rotation_w": row["root_rotation_w"], "box_center_w_m": row["box_center_w_m"], "target_support_world_m": row["target_support_world_m"],
        "hands": {side: {key: value for key, value in row["hands"][side].items() if key not in {"surface_B", "dorsal_B", "full_B"}} for side in ("left", "right")},
        "feet": row["feet"], "collision": row["collision"], "com_world_m": row["com_world_m"], "support_polygon_xy_m": row["support_polygon_xy_m"], "ergonomic_cost_terms": row["ergonomic_cost_terms"], "solver": row["solver"],
    }


def diverse_top_six(rows: list[dict]) -> list[dict]:
    # Two foot stances are part of the scientific question.  Reserve three
    # images for each, then make height and lateral separation distinct within
    # each stance before falling back to score.  This prevents six nearly
    # identical A-stance variants from crowding out the B evidence.
    eligible = [row for row in rows if row["hard_safety_pass"]]
    chosen: list[dict] = []
    for stance_id in ("STANCE_A", "STANCE_B"):
        pool = [row for row in eligible if row["stance_id"] == stance_id]
        used_height, used_sep = set(), set()
        while pool and sum(row["stance_id"] == stance_id for row in chosen) < 3:
            def diversity_key(row: dict):
                new = int(row["z_contact_m"] not in used_height) + int(row["hand_separation_m"] not in used_sep)
                return (-new, *attempt_key(row))
            best = min(pool, key=diversity_key)
            chosen.append(best); pool.remove(best)
            used_height.add(best["z_contact_m"]); used_sep.add(best["hand_separation_m"])
    return sorted(chosen, key=attempt_key)


def render_pose(row: dict, destination: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import pinocchio as pin
    import s1m_command_space_wholebody_qualification as s1m

    destination.mkdir(parents=True, exist_ok=True)
    components = render_pose.components
    model, data = components["model"], components["model"].createData()
    q = s1m.compose_model_q(model, components["policy_q_indices"], np.asarray(row["q_lower_15d"]), np.asarray(row["q_upper_14d"]))
    root, rotation, box = np.asarray(row["root_position_w_m"]), np.asarray(row["root_rotation_w"]), np.asarray(row["box_center_w_m"])
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    def point(name: str): return root + rotation @ data.oMf[model.getFrameId(name)].translation
    links = {name: point(name) for name in ("pelvis", "torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")}
    views = {"side": (0, 2, "world x", "world z"), "front": (1, 2, "world y", "world z")}
    output = {}
    for name, (first, second, xlabel, ylabel) in views.items():
        figure, axis = plt.subplots(figsize=(8, 6), dpi=150)
        if name == "side":
            axis.axvline(box[0] - BOX_HALF[0], color="#a9621d", linewidth=3, label="box rear face")
            axis.axvspan(box[0] - BOX_HALF[0], box[0] + BOX_HALF[0], color="#d9902f", alpha=.15)
        else:
            axis.add_patch(Rectangle((box[1] - BOX_HALF[1], box[2] - BOX_HALF[2]), 2 * BOX_HALF[1], 2 * BOX_HALF[2], facecolor="#d9902f", alpha=.15, edgecolor="#a9621d", linewidth=2))
        for side, color in (("left", "#c62f2f"), ("right", "#1674b5")):
            chain = [links["pelvis"], links[f"{side}_shoulder_pitch_link"], links[f"{side}_elbow_link"], links[f"{side}_wrist_yaw_link"], np.asarray(row["hands"][side]["support_world_m"])]
            axis.plot([item[first] for item in chain], [item[second] for item in chain], "o-", color=color, linewidth=2.5, label=f"{side} arm")
            knee_chain = [links["pelvis"], links[f"{side}_knee_link"], links[f"{side}_ankle_roll_link"]]
            axis.plot([item[first] for item in knee_chain], [item[second] for item in knee_chain], "s-", color=color, alpha=.8, linewidth=2.)
            normal = np.asarray(row["hands"][side]["normal_world"])
            support = np.asarray(row["hands"][side]["support_world_m"])
            axis.arrow(support[first], support[second], .10 * normal[first], .10 * normal[second], color=color, width=.0025, head_width=.015)
        title = candidate_id(row)
        overlay = (f"z={row['z_contact_m']:.2f} sep={row['hand_separation_m']:.2f}m | score={row['ergonomic_push_score']:.2f}\n"
                   f"gap L/R={row['hands']['left']['gap_m']*1000:.0f}/{row['hands']['right']['gap_m']*1000:.0f}mm; normal={row['hands']['left']['normal_error_deg']:.1f}/{row['hands']['right']['normal_error_deg']:.1f}deg\n"
                   f"elbow={row['elbow_deg']['left']:.0f}/{row['elbow_deg']['right']:.0f}deg; torso={math.degrees(row['torso_pitch_rad']):+.1f}deg\n"
                   f"knee={row['knee_body_clearance_m']*1000:.0f}mm wrist={row['wrist_forearm_clearance_m']*1000:.0f}mm CoM={row['com_support_margin_m']*1000:.0f}mm")
        axis.text(.01, .99, overlay, transform=axis.transAxes, va="top", fontsize=8, bbox={"facecolor": "white", "alpha": .9, "edgecolor": "#555"})
        axis.set_title(title); axis.set_xlabel(xlabel); axis.set_ylabel(ylabel); axis.grid(alpha=.25); axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="lower right", fontsize=7)
        path = destination / f"{name}.png"; figure.savefig(path, bbox_inches="tight"); plt.close(figure); output[name] = str(path)
    return output


def atlas_image(rows: list[dict], image_paths: dict[str, dict], path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    tile_w, tile_h = 600, 380
    canvas = Image.new("RGB", (tile_w * 2, tile_h * 3), "#111820")
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default()
    for index, row in enumerate(rows):
        x0, y0 = (index % 2) * tile_w, (index // 2) * tile_h
        image = Image.open(image_paths[candidate_id(row)]["side"]).convert("RGB")
        image.thumbnail((tile_w - 12, tile_h - 38)); canvas.paste(image, (x0 + 6, y0 + 30))
        draw.text((x0 + 7, y0 + 6), f"#{index+1} {candidate_id(row)} | score={row['ergonomic_push_score']:.2f}", fill="#edf3fb", font=font)
        draw.text((x0 + 7, y0 + 18), f"elbow {row['elbow_deg']['left']:.0f}/{row['elbow_deg']['right']:.0f} | torso {math.degrees(row['torso_pitch_rad']):+.1f}deg", fill="#cbd8e6", font=font)
    canvas.save(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["candidate_id", "stance_id", "d_init_m", "z_contact_m", "hand_separation_m", "seed", "hard_safety_pass", "hard_gate_reasons", "ergonomic_push_score", "gap_left_m", "gap_right_m", "normal_left_deg", "normal_right_deg", "elbow_left_deg", "elbow_right_deg", "root_pitch_deg", "torso_pitch_deg", "wrist_clearance_m", "knee_clearance_m", "com_support_margin_m", "foot_pos_max_error_m", "foot_ori_max_error_deg", "solver_cost", "solver_nfev"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({"candidate_id": candidate_id(row), "stance_id": row["stance_id"], "d_init_m": row["d_init_m"], "z_contact_m": row["z_contact_m"], "hand_separation_m": row["hand_separation_m"], "seed": row["seed"], "hard_safety_pass": row["hard_safety_pass"], "hard_gate_reasons": ";".join(row["hard_gate_reasons"]), "ergonomic_push_score": row["ergonomic_push_score"], "gap_left_m": row["hands"]["left"]["gap_m"], "gap_right_m": row["hands"]["right"]["gap_m"], "normal_left_deg": row["hands"]["left"]["normal_error_deg"], "normal_right_deg": row["hands"]["right"]["normal_error_deg"], "elbow_left_deg": row["elbow_deg"]["left"], "elbow_right_deg": row["elbow_deg"]["right"], "root_pitch_deg": math.degrees(row["root_pitch_rad"]), "torso_pitch_deg": math.degrees(row["torso_pitch_rad"]), "wrist_clearance_m": row["wrist_forearm_clearance_m"], "knee_clearance_m": row["knee_body_clearance_m"], "com_support_margin_m": row["com_support_margin_m"], "foot_pos_max_error_m": max(item["position_error_m"] for item in row["feet"].values()), "foot_ori_max_error_deg": max(item["orientation_error_deg"] for item in row["feet"].values()), "solver_cost": row["solver"]["cost"], "solver_nfev": row["solver"]["nfev"]})


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", required=True, type=Path); parser.add_argument("--max-targets", type=int, default=None, help="diagnostic bounded prefix only") ; args = parser.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    import s1n_natural_stance_true_palm_qualification as s1n

    components = s1n.load_components(); render_pose.components = components
    auditor = CollisionAuditor(components)
    stances = [load_stance(value, components) for value in (.365, .405)]
    attempts, target_rows = [], []
    stopped = False
    for stance in stances:
        for height in HEIGHTS_M:
            for separation_delta in SEPARATION_DELTAS_M:
                if args.max_targets is not None and len(target_rows) >= args.max_targets:
                    stopped = True; break
                nominal = NOMINAL_HALF_SEPARATION_M + separation_delta / 2.
                half_separation = min(nominal, BOX_HALF[1] - .020 - .040)
                rows = []
                for seed_name, seed in upper_seeds(stance)[:MAX_SEEDS]:
                    row = solve_one(components, auditor, stance, height, half_separation, seed_name, seed)
                    attempts.append(row); rows.append(row)
                    if row["hard_safety_pass"]:
                        break
                best = min(rows, key=attempt_key)
                target_rows.append({"target_id": candidate_id(best), "stance_id": stance.stance_id, "d_init_m": stance.d_init_m, "z_contact_m": height, "hand_separation_m": 2*half_separation, "attempts": [compact(row) for row in rows], "selected": best})
            if stopped: break
        if stopped: break
    selected_rows = [item["selected"] for item in target_rows]
    top6 = diverse_top_six(selected_rows)
    image_paths = {candidate_id(row): render_pose(row, root / "atlas_images" / candidate_id(row)) for row in top6}
    atlas_path = root / "S1S_POSTURE_ATLAS.png"; atlas_image(top6, image_paths, atlas_path)
    ranking = {
        "stage": "S1S_G1_MORPHOLOGY_FIRST_ERGONOMIC_PUSH_POSTURE_ATLAS", "S1S_RESULT": "POSTURES_FOUND" if top6 else "G1_GEOMETRIC_TEMPLATE_INFEASIBLE_UNDER_CURRENT_BOX_CONTACT_DEFINITION",
        "protocol": {"stance_sources": [str(S1N_ROOT / "settled_stance_0.365.json"), str(S1N_ROOT / "settled_stance_0.405.json")], "fixed": "full left/right ankle-roll world positions and orientations replayed from S1N settled states", "variables": "root x/y/z + root local pitch + all 29 real G1 joint coordinates", "targets": {"heights_m": list(HEIGHTS_M), "separations_m": [2*(NOMINAL_HALF_SEPARATION_M + delta/2.) for delta in SEPARATION_DELTAS_M], "gap_m": TARGET_GAP_M}, "max_initial_seeds": MAX_SEEDS, "policy_or_ppo": "not instantiated"},
        "hard_constraints": {"joint_limits": True, "self_collision_free": True, "wrist_forearm_clearance_m": .020, "knee_body_clearance_m": .080, "palm_normal_max_deg": 20., "palm_gap_m": [.030, .050], "com_support_margin_m": FOOT_MARGIN_M, "foot_pose": {"position_m": .004, "orientation_deg": 3.}},
        "target_families": [{**{key: value for key, value in item.items() if key != "selected"}, "selected": compact(item["selected"])} for item in target_rows],
        "all_attempts": [compact(row) for row in attempts], "top6": [compact(row) | {"images": image_paths[candidate_id(row)]} for row in top6], "posture_candidates_full": {candidate_id(row): training_reference(row) for row in top6}, "atlas_image": str(atlas_path),
    }
    write_csv(root / "s1s_morphology_atlas.csv", attempts)
    write_json(root / "s1s_posture_ranking.json", ranking)
    print(f"S1S_RESULT={ranking['S1S_RESULT']}")
    print("TOP6=" + ",".join(candidate_id(row) for row in top6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
