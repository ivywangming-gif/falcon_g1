#!/usr/bin/env python3
"""S1Y M3 mesh-patch audit and bounded Edge-Support static qualification.

This is deliberately a geometry-only stage.  It reads the authoritative S1X
M2_A selection and the captured official-lower S0 state, marks real G1 hand
collision triangles, and solves only the fourteen upper joints for M3.  It
does not launch PPO, alter box physics, or modify lower joints.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for _path in (REPO / "src", REPO / "scripts", FALCON):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


BOX_HALF = np.asarray((.70, .35, .40), dtype=np.float64)
REAR_GAP_M = .020
TOP_GAP_M = .002
TOP_INWARD_M = .020
PATCH_COS_REAR = math.cos(math.radians(25.0))
PATCH_COS_TOP = math.cos(math.radians(70.0))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def angle(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(unit(first) @ unit(second)), -1.0, 1.0))))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--s1x-root", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--refine", type=int, default=8)
    return parser.parse_args()


def _mesh_patch(side: str) -> dict:
    """Build exact triangle sets rather than allowing a complete hand link."""
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

    raw, physical, provenance = physical_palmar_frame_payload()
    palm = cp2c.load_calibrated_palms(raw)[side]
    points = np.asarray(palm["points"], dtype=np.float64)
    triangles = np.asarray(palm["triangles"], dtype=np.int64)
    normals = np.asarray(palm["face_normals_outward"], dtype=np.float64)
    centers = points[triangles].mean(axis=1)
    frame = np.asarray(physical[side]["rotation"], dtype=np.float64)
    offset = np.asarray(physical[side]["offset"], dtype=np.float64)
    local = (centers - offset[None, :]) @ frame
    palm_ids = np.asarray(palm["surface_triangle_indices"], dtype=np.int64)
    oriented_palm_ids = palm_ids[(normals[palm_ids] @ frame[:, 0]) >= PATCH_COS_REAR]
    # The calibrated broad-palmar triangle set is authoritative even when its USD
    # collision winding is opposite the physical outward-frame convention.
    palm_ids = oriented_palm_ids if oriented_palm_ids.size else palm_ids
    if palm_ids.size == 0:
        raise RuntimeError(f"S1Y_M3_PALM_PATCH_EMPTY:{side}")
    distal = local[:, 2]
    top_mask = (distal >= np.quantile(distal, .68)) & ((normals @ (-frame[:, 2])) >= PATCH_COS_TOP)
    top_ids = np.flatnonzero(top_mask)
    # A real hand can have a shallow distal underside.  The fallback remains
    # mesh-local and explicit; it is accepted only if its aggregate normal is
    # genuinely downward enough for unilateral top support.
    selection = "distal_q68_and_downward_normal_le_70deg"
    if top_ids.size == 0:
        top_mask = distal >= np.quantile(distal, .82)
        pool = np.flatnonzero(top_mask)
        scores = normals[pool] @ (-frame[:, 2])
        top_ids = pool[np.argsort(scores)[-max(1, min(24, pool.size)):]]
        selection = "distal_q82_mesh_local_downward_normal_fallback"
    top_ids = np.setdiff1d(top_ids, palm_ids, assume_unique=False)
    if top_ids.size == 0:
        raise RuntimeError(f"S1Y_M3_TOP_PATCH_EMPTY_OR_OVERLAPS_PALM:{side}")
    rear_center = points[np.unique(triangles[palm_ids].reshape(-1))].mean(axis=0)
    top_center = points[np.unique(triangles[top_ids].reshape(-1))].mean(axis=0)
    top_normal = unit(normals[top_ids].mean(axis=0))
    return {
        "side": side,
        "points": points,
        "triangles": triangles,
        "triangle_centers": centers,
        "face_normals": normals,
        "frame": frame,
        "offset": offset,
        "rear_ids": palm_ids,
        "top_ids": top_ids,
        "rear_center": rear_center,
        "top_center": top_center,
        "top_normal": top_normal,
        "top_normal_dot_minus_distal": float(top_normal @ (-frame[:, 2])),
        "selection": selection,
        "physical_frame_provenance": provenance,
    }


def _render_patch(path: Path, patch: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centers = patch["triangle_centers"]
    frame, offset = patch["frame"], patch["offset"]
    local = (centers - offset[None, :]) @ frame
    colors = np.full(len(centers), "#4a4a4a", dtype=object)
    colors[patch["rear_ids"]] = "#e76f51"       # allowed PALM_REAR
    colors[patch["top_ids"]] = "#2a9d8f"        # allowed FINGER_TOP
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    axes[0].scatter(local[:, 1], local[:, 2], c=colors, s=7, alpha=.8)
    axes[0].set(xlabel="palm lateral [m]", ylabel="palm distal [m]", title=f"{patch['side']} real-hand triangle classes")
    axes[1].scatter(local[:, 0], local[:, 2], c=colors, s=7, alpha=.8)
    axes[1].set(xlabel="palmar normal [m]", ylabel="palm distal [m]", title="orange=PALM_REAR, green=FINGER_TOP, grey=HAND_OTHER")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.set_aspect("equal", adjustable="box")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def patch_audit(root: Path) -> dict:
    from falcon_g1.s1y_cv2_render import render_patch
    patches = {side: _mesh_patch(side) for side in ("left", "right")}
    for side, patch in patches.items():
        render_patch(root / f"{side}_hand_patch.png", patch)
    sides = {}
    for side, patch in patches.items():
        triangles = patch["triangles"]
        points = patch["points"]
        frame, offset = patch["frame"], patch["offset"]
        local_points = (points - offset[None, :]) @ frame
        def bounds(ids):
            vertices = np.unique(triangles[ids].reshape(-1))
            values = local_points[vertices]
            return {"min_m": values.min(axis=0), "max_m": values.max(axis=0), "center_m": values.mean(axis=0)}
        sides[side] = {
            "collision_link": f"{side}_rubber_hand",
            "PALM_REAR": {"triangle_indices": patch["rear_ids"], "local_bounds": bounds(patch["rear_ids"]), "center_link_m": patch["rear_center"], "normal_link": patch["frame"][:, 0]},
            "FINGER_TOP": {"triangle_indices": patch["top_ids"], "local_bounds": bounds(patch["top_ids"]), "center_link_m": patch["top_center"], "normal_link": patch["top_normal"], "mean_dot_desired_downward": patch["top_normal_dot_minus_distal"], "selection": patch["selection"]},
            "HAND_OTHER": {"triangle_count": int(len(patch["triangles"]) - len(np.union1d(patch["rear_ids"], patch["top_ids"])))},
            "WRIST": {"link_name_patterns": [f"{side}_wrist_roll_link", f"{side}_wrist_pitch_link", f"{side}_wrist_yaw_link"]},
            "FOREARM": {"link_name_patterns": [f"{side}_elbow_link"]},
        }
    result = {
        "status": "PASS" if all(len(value["PALM_REAR"]["triangle_indices"]) > 0 and len(value["FINGER_TOP"]["triangle_indices"]) > 0 for value in sides.values()) else "FAIL",
        "classifier": {
            "PALM_REAR": "real *_rubber_hand mesh triangle membership in audited palmar patch",
            "FINGER_TOP": "real *_rubber_hand mesh triangle membership in distal downward-support patch",
            "HAND_OTHER": "all remaining real hand-mesh triangles",
            "WRIST": "explicit wrist rigid-body links",
            "FOREARM": "explicit elbow/forearm rigid-body link",
            "runtime_rule": "contact force is legal only when its measured support geometry maps to an allowed patch; any WRIST/FOREARM/HAND_OTHER or front/underside/wrap contact is illegal",
        },
        "M3_semantics": "multi-surface unilateral non-prehensile push; PALM_REAR is primary +X propulsion and FINGER_TOP is auxiliary support only",
        "sides": sides,
        "files": {side: str((root / f"{side}_hand_patch.png").resolve()) for side in patches},
        "physical_frame_provenance": patches["left"]["physical_frame_provenance"],
    }
    dump(root / "s1y_m3_contact_patch_audit.json", result)
    return {"audit": result, "patches": patches}


def _edge_state(context, patch_by_side: dict, q_model, root, root_rotation, box):
    import pinocchio as pin
    data = context.model.createData()
    pin.forwardKinematics(context.model, data, q_model)
    pin.updateFramePlacements(context.model, data)
    hands = {}
    for side in ("left", "right"):
        pose = data.oMf[context.model.getFrameId(f"{side}_rubber_hand")]
        rotation = root_rotation @ pose.rotation
        position = root + root_rotation @ pose.translation
        patch = patch_by_side[side]
        physical = context.physical[side]
        surface_b = patch["points"] @ rotation.T + position - box[None, :]
        hands[side] = {
            "rear_world": position + rotation @ patch["rear_center"],
            "top_world": position + rotation @ patch["top_center"],
            "rear_normal_world": rotation @ np.asarray(physical["rotation"], dtype=np.float64)[:, 0],
            "top_normal_world": rotation @ patch["top_normal"],
            "distal_world": rotation @ np.asarray(physical["rotation"], dtype=np.float64)[:, 2],
            "surface_B": surface_b,
        }
    return hands, data


def _candidate(context, patches, snapshot, eta, start=None, nfev=320):
    from scipy.optimize import least_squares
    from push_falcon_s1w_attach import clearance, compose, dynamic_leg_clearance, elbows

    d, zpalm, separation, edge_pitch_deg = map(float, eta)
    root = np.asarray(snapshot["root"], dtype=np.float64)
    root_rotation = np.asarray(snapshot["root_R"], dtype=np.float64)
    lower = np.asarray(snapshot["q_lower"], dtype=np.float64)
    prior = np.asarray(snapshot["q_upper"], dtype=np.float64)
    rear = np.asarray((root[0] + d, root[1], 0.), dtype=np.float64)
    box = rear + np.asarray((.70, 0., .40), dtype=np.float64)
    top_normal_target = unit(np.asarray((math.sin(math.radians(edge_pitch_deg)), 0., -math.cos(math.radians(edge_pitch_deg)))))
    targets = {}
    for side, sign in (("left", 1.), ("right", -1.)):
        targets[side] = {
            "rear": np.asarray((rear[0] - REAR_GAP_M, rear[1] + sign * separation * .5, zpalm)),
            "top": np.asarray((rear[0] + TOP_INWARD_M, rear[1] + sign * separation * .5, .80 + TOP_GAP_M)),
        }

    def residual(q_upper):
        q_model = compose(context, lower, q_upper)
        hands, data = _edge_state(context, patches, q_model, root, root_rotation, box)
        values = []
        for side in ("left", "right"):
            hand = hands[side]
            values.extend((hand["rear_world"] - targets[side]["rear"]) / .011)
            values.extend((hand["top_world"] - targets[side]["top"]) / .014)
            values.extend((hand["rear_normal_world"] - np.asarray((1., 0., 0.))) / .075)
            values.extend((hand["top_normal_world"] - top_normal_target) / .16)
        elbow = elbows(context, data, root, root_rotation)
        values.extend((np.asarray((elbow["left"], elbow["right"])) - 115.) / 22.)
        values.extend((q_upper - prior) / 1.8)
        return np.asarray(values, dtype=np.float64)

    initial = prior if start is None else np.asarray(start, dtype=np.float64)
    solution = least_squares(
        residual, np.clip(initial, context.lower_limits + 1.e-6, context.upper_limits - 1.e-6),
        bounds=(context.lower_limits + 1.e-6, context.upper_limits - 1.e-6), max_nfev=nfev,
        ftol=2.e-8, xtol=2.e-8, gtol=2.e-8,
    )
    upper = solution.x
    q_model = compose(context, lower, upper)
    hands, data = _edge_state(context, patches, q_model, root, root_rotation, box)
    collision = context.auditor.audit(q_model, root, root_rotation, box)
    elbow = elbows(context, data, root, root_rotation)
    wrist = clearance(collision, ("wrist", "elbow", "forearm"))
    nonhand = min((float(value["signed_distance_m"]) for value in collision["per_link_box_clearance"].values() if value["group"] != "hand_full"), default=float("inf"))
    dynamic = dynamic_leg_clearance(context, d, float(root[2]))
    metrics, reasons = {}, []
    for side in ("left", "right"):
        hand = hands[side]
        rear_error = float(np.linalg.norm(hand["rear_world"] - targets[side]["rear"]))
        top_error = float(np.linalg.norm(hand["top_world"] - targets[side]["top"]))
        rear_angle = angle(hand["rear_normal_world"], (1., 0., 0.))
        top_angle = angle(hand["top_normal_world"], top_normal_target)
        front_or_under = bool(hand["top_world"][0] > rear[0] + .040 + .004 or hand["top_world"][0] < rear[0] + .005 - .004 or hand["top_world"][2] < .795)
        metrics[side] = {
            "rear_center_world_m": hand["rear_world"], "top_center_world_m": hand["top_world"],
            "rear_target_error_m": rear_error, "top_target_error_m": top_error,
            "palm_rear_normal_error_deg": rear_angle, "finger_top_normal_error_deg": top_angle,
            "rear_gap_m": float(rear[0] - hand["rear_world"][0]),
            "top_inward_from_rear_m": float(hand["top_world"][0] - rear[0]),
            "top_height_m": float(hand["top_world"][2]), "front_or_underside_geometry": front_or_under,
        }
        if rear_error > .030: reasons.append(f"{side.upper()}_PALM_REAR_TARGET_MISS")
        if top_error > .035: reasons.append(f"{side.upper()}_FINGER_TOP_TARGET_MISS")
        if rear_angle > 15.: reasons.append(f"{side.upper()}_PALM_NORMAL_OVER_15")
        if top_angle > 50.: reasons.append(f"{side.upper()}_TOP_SUPPORT_NORMAL_BAD")
        if front_or_under: reasons.append(f"{side.upper()}_TOP_PATCH_OUTSIDE_REAR_EDGE_BAND")
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if min(elbow.values()) < 90. or max(elbow.values()) > 145.: reasons.append("ELBOW_OUTSIDE_90_145")
    if wrist < 0.: reasons.append("WRIST_OR_FOREARM_PENETRATION")
    if nonhand < .005: reasons.append("NONHAND_CLEARANCE_LT_5MM")
    if dynamic < .030: reasons.append("DYNAMIC_LEG_CLEARANCE_LT_30MM")
    if not (.68 <= zpalm <= .75): reasons.append("PALM_HEIGHT_OUT_OF_RANGE")
    objective = float(solution.cost + 1000. * len(set(reasons)) + max(0., .012 - wrist) * 100. + max(0., .035 - dynamic) * 100.)
    return {
        "mode": "M3", "eta": {"d_surface_m": d, "z_palm_m": zpalm, "hand_separation_m": separation, "edge_pitch_deg": edge_pitch_deg, "finger_top_inward_m": TOP_INWARD_M},
        "q_upper_14d": upper, "q_lower_15d": lower, "q_ref_29": np.concatenate((lower, upper)),
        "root_position_world_m": root, "root_rotation_world": root_rotation, "box_center_world_m": box, "box_rear_plane_world_x": float(rear[0]),
        "hands": metrics, "elbow_angle_deg": elbow, "wrist_forearm_clearance_m": wrist,
        "nonhand_clearance_m": nonhand, "dynamic_min_leg_clearance_m": dynamic,
        "self_collision": bool(collision["self_collision"]), "hard_reasons": sorted(set(reasons)),
        "hard_pass": not reasons, "objective": objective,
        "solver": {"success": bool(solution.success), "cost": float(solution.cost), "nfev": int(solution.nfev)},
    }


def _rank(item):
    return (not item["hard_pass"], item["objective"], -item["wrist_forearm_clearance_m"], -item["dynamic_min_leg_clearance_m"])


def _render_static(path: Path, context, candidates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pinocchio as pin
    from push_falcon_s1w_attach import compose

    figure, axes = plt.subplots(len(candidates), 2, figsize=(14, max(3.5, 3.7 * len(candidates))), constrained_layout=True)
    if len(candidates) == 1:
        axes = np.asarray([axes])
    edges = (("pelvis", "left_hip_pitch_link"), ("left_hip_pitch_link", "left_knee_link"), ("left_knee_link", "left_ankle_roll_link"), ("pelvis", "right_hip_pitch_link"), ("right_hip_pitch_link", "right_knee_link"), ("right_knee_link", "right_ankle_roll_link"), ("torso_link", "left_shoulder_pitch_link"), ("left_shoulder_pitch_link", "left_elbow_link"), ("left_elbow_link", "left_wrist_yaw_link"), ("torso_link", "right_shoulder_pitch_link"), ("right_shoulder_pitch_link", "right_elbow_link"), ("right_elbow_link", "right_wrist_yaw_link"))
    for row, candidate in enumerate(candidates):
        q = compose(context, np.asarray(candidate["q_lower_15d"]), np.asarray(candidate["q_upper_14d"]))
        data = context.model.createData(); pin.forwardKinematics(context.model, data, q); pin.updateFramePlacements(context.model, data)
        root, rotation = np.asarray(candidate["root_position_world_m"]), np.asarray(candidate["root_rotation_world"])
        points = {name: root + rotation @ data.oMf[context.model.getFrameId(name)].translation for first, second in edges for name in (first, second)}
        box, rear = np.asarray(candidate["box_center_world_m"]), float(candidate["box_rear_plane_world_x"])
        for axis, projection, label in ((axes[row, 0], (1, 2), "front"), (axes[row, 1], (0, 2), "side")):
            for first, second in edges:
                axis.plot([points[first][projection[0]], points[second][projection[0]]], [points[first][projection[1]], points[second][projection[1]]], "-o", color="#263238", ms=2.5, lw=1.4)
            if label == "front":
                axis.add_patch(plt.Rectangle((box[1] - .35, 0.), .70, .80, fill=False, ec="#a04000", lw=2))
            else:
                axis.add_patch(plt.Rectangle((rear, 0.), 1.40, .80, fill=False, ec="#a04000", lw=2))
            for side, color in (("left", "#e76f51"), ("right", "#2a9d8f")):
                hand = candidate["hands"][side]
                for point_name, marker in (("rear_center_world_m", "o"), ("top_center_world_m", "^")):
                    point = np.asarray(hand[point_name]); axis.scatter(point[projection[0]], point[projection[1]], color=color, marker=marker, s=28)
            axis.grid(alpha=.25); axis.set_aspect("equal", adjustable="box"); axis.set_title(label)
        eta, elbows = candidate["eta"], candidate["elbow_angle_deg"]
        axes[row, 0].set_title(f"{candidate['candidate_id']} | d={eta['d_surface_m']:.3f} zpalm={eta['z_palm_m']:.3f} sep={eta['hand_separation_m']:.3f} | elbows={elbows['left']:.0f}/{elbows['right']:.0f} | wrist={candidate['wrist_forearm_clearance_m']*1000:.1f} mm", fontsize=8, loc="left")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _m2_reference(s1x_root: Path) -> dict:
    selection = json.loads((s1x_root / "s1x_mode_selection.json").read_text())
    if selection.get("status") != "PASS":
        raise RuntimeError("S1Y_S1X_SELECTION_NOT_PASS")
    records = [item for item in selection["H1_MODES"] if item["mode"] == "M2"]
    if len(records) != 1 or records[0]["candidate"]["candidate_id"] != "M2_A":
        raise RuntimeError("S1Y_M2_A_REFERENCE_MISSING")
    return records[0]["candidate"]


def main() -> int:
    args = parse_args()
    root, s1x_root = args.run_root.resolve(), args.s1x_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.samples != 48 or args.refine != 8:
        raise RuntimeError("S1Y_STATIC_SEARCH_BOUNDS_FROZEN_TO_48_PLUS_TOP8")
    audit = patch_audit(root)
    if audit["audit"]["status"] != "PASS":
        raise RuntimeError("S1Y_M3_PATCH_AUDIT_FAIL")
    from scipy.stats import qmc
    from push_falcon_s1w_attach import context_from_frozen_geometry

    snapshot_path = s1x_root / "s1x_attach_lower_s0.json"
    if not snapshot_path.exists():
        raise RuntimeError("S1Y_OFFICIAL_S0_SNAPSHOT_MISSING")
    snapshot = json.loads(snapshot_path.read_text())
    context = context_from_frozen_geometry()
    bounds = np.asarray(((.285, .345), (.68, .75), (.28, .52), (-12., 12.)), dtype=np.float64)
    unit_points = qmc.Sobol(4, scramble=True, seed=20260816).random_base2(6)[:48]
    candidates = [_candidate(context, audit["patches"], snapshot, bounds[:, 0] + row * (bounds[:, 1] - bounds[:, 0])) for row in unit_points]
    for candidate in sorted(candidates, key=_rank)[:8]:
        refined = _candidate(context, audit["patches"], snapshot, np.asarray((candidate["eta"]["d_surface_m"], candidate["eta"]["z_palm_m"], candidate["eta"]["hand_separation_m"], candidate["eta"]["edge_pitch_deg"])), start=np.asarray(candidate["q_upper_14d"]), nfev=720)
        refined["local_refinement_of"] = candidate["eta"]
        candidates.append(refined)
    candidates.sort(key=_rank)
    selected = [candidate for candidate in candidates if candidate["hard_pass"]][:2]
    if not selected:
        selected = candidates[:2]
    for index, candidate in enumerate(selected):
        candidate["candidate_id"] = f"M3_{chr(65 + index)}"
        np.savez_compressed(root / f"{candidate['candidate_id']}_reference.npz", q_upper_14d=np.asarray(candidate["q_upper_14d"]), q_lower_15d=np.asarray(candidate["q_lower_15d"]), eta=np.asarray((candidate["eta"]["d_surface_m"], candidate["eta"]["z_palm_m"], candidate["eta"]["hand_separation_m"], candidate["eta"]["edge_pitch_deg"])))
    from falcon_g1.s1y_cv2_render import render_static
    render_static(root / "S1Y_M3_STATIC_FRONT_SIDE.png", context, selected)
    m2 = _m2_reference(s1x_root)
    payload = {
        "status": "PASS" if any(item["hard_pass"] for item in selected) else "FAIL",
        "HDMI_FACT_BOUNDARY": {"robot_type": "g1_29dof_nohand-feet_sphere-eef_L-body_capsule", "contact_target_semantics": "wrist/eef, not real G1 finger mesh", "M3": "engineering Edge-Support candidate; not an HDMI hand-pose reproduction"},
        "search": {"upper_dof_only": 14, "lower_source": "authoritative S1X official-lower S0", "samples": 48, "local_refine_top": 8, "bounds": {"d_surface_m": [.285, .345], "z_palm_m": [.68, .75], "hand_separation_m": [.28, .52], "edge_pitch_deg": [-12., 12.], "finger_top_inward_m": [0.005, .040]}, "no_whole_body_atlas": True},
        "m2_control": m2,
        "m3_selected": selected,
        "m3_all_candidates": candidates,
        "patch_audit": str((root / "s1y_m3_contact_patch_audit.json").resolve()),
        "visualization": str((root / "S1Y_M3_STATIC_FRONT_SIDE.png").resolve()),
        "static_training_permitted": bool(any(item["hard_pass"] for item in selected)),
    }
    dump(root / "s1y_static_candidates.json", payload)
    dump(root / "s1y_references.json", {"status": "PASS" if payload["static_training_permitted"] else "FAIL", "M2_A": m2, "M3": selected, "S1X_source": str(s1x_root)})
    print("S1Y_M3_STATIC=" + payload["status"], flush=True)
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
