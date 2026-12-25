#!/usr/bin/env python3
"""Close the B2R contact geometry question without training or contact motion.

The preceding B2R local solves are reused verbatim.  This closure deliberately
does not call the old scene runner: its purpose is to audit the calibrated
selected palm patch against the complete frozen USD rubber-hand collider and
the wrist/forearm colliders before a real-collider acquisition is authorized.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
POSTURE_JSON = RUNS / "stage_a0_final_pushing_posture_selection_20260809_063251/stage_a0_final_pushing_posture_selection.json"
PRIOR_STATIC = RUNS / "b2r_contact_manifold_and_scene_push_20260812_101500/contact_manifold_static.json"
USD_COLLISION_JSON = RUNS / "cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry/usd_collision_geometry.json"
USD_COLLISION_NPZ = USD_COLLISION_JSON.with_suffix(".npz")
REAR_X_SOURCE = RUNS / "stage_b2_5kg_object_relative_contact_push_20260811_164706/phase_0_direct_contact_reset_audit/phase_analysis.json"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"

BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_MASS_KG = 5.0
BOX_MU = 0.15
CONTACT_Z = 0.72
S_NOMINAL = 0.18
FROZEN_STANDOFF = 0.19599676778985733
S_VALUES = tuple(round(float(x), 3) for x in np.arange(0.12, 0.2401, 0.01))
FACE_TOL = 1.0e-6
FIRST_TIE_TOL = 0.0005  # numerical tie tolerance, not a physical clearance limit
NORMAL_GATE_DEG = 5.0

ROBOT_BODIES = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link", "left_shoulder_pitch_link",
    "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link",
    "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link", "left_wrist_roll_link",
    "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand",
    "right_rubber_hand",
)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1.0e-12)


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def quat_to_rotation(q):
    w, x, y, z = unit(np.asarray(q, dtype=np.float64))
    return np.asarray(((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), (
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), (
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))), dtype=np.float64)


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_sources():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import stage_b0_rigid_box_contact_push as b0
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import stage_a0_static_audit as a0

    for p in (PRIOR_STATIC, POSTURE_JSON, REAR_X_SOURCE, FRAME_JSON, USD_COLLISION_JSON, USD_COLLISION_NPZ, FROZEN_USD):
        if not p.is_file():
            raise RuntimeError(f"B2R_REQUIRED_ASSET_MISSING:{p}")
    if sha256(OFFICIAL_ONNX) != OFFICIAL_ONNX_SHA:
        raise RuntimeError("B2R_OFFICIAL_ONNX_SHA_MISMATCH")
    prior = json.loads(PRIOR_STATIC.read_text())
    rows = prior.get("all_static_rows", [])
    if len(rows) != len(S_VALUES) or {round(float(x["half_separation_m"]), 3) for x in rows} != set(S_VALUES):
        raise RuntimeError("B2R_PRIOR_LOCAL_MANIFOLD_ROWS_INCOMPLETE")
    posture = json.loads(POSTURE_JSON.read_text())
    entry = next(x for x in posture["ranked_candidates"] if x["candidate"]["candidate_id"] == "Z072_BETA06")
    phase = json.loads(REAR_X_SOURCE.read_text())
    rear_x = float(phase["frozen_task"]["rear_plane_world_x_m"])
    imports = b0.policy_and_mapping_imports()
    q_lower = np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64)
    q_upper = np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64)
    effort = np.asarray(imports["JOINT_EFFORT_LIMIT"], dtype=np.float64)
    frame_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
    palms = cp2c.load_calibrated_palms(frame_payload)
    shapes = cp2c.load_collision_shapes(ROBOT_BODIES)
    model = pin.buildModelFromUrdf(str(b0.URDF))
    data = model.createData()
    geometry = pin.buildGeomFromUrdf(model, str(b0.URDF), pin.GeometryType.COLLISION, str(b0.URDF.parent))
    geometry.addAllCollisionPairs()
    adjacent = {(model.parents[i], i) for i in range(1, model.njoints)}
    geometry.collisionPairs[:] = [
        pair for pair in geometry.collisionPairs
        if (geometry.geometryObjects[pair.first].parentJoint, geometry.geometryObjects[pair.second].parentJoint) not in adjacent
        and (geometry.geometryObjects[pair.second].parentJoint, geometry.geometryObjects[pair.first].parentJoint) not in adjacent
    ]
    return locals()


def box_signed(points, lower, upper):
    points = np.asarray(points, dtype=np.float64)
    below = np.maximum(lower[None, :] - points, 0.0)
    above = np.maximum(points - upper[None, :], 0.0)
    dist = np.linalg.norm(below + above, axis=1)
    inside = np.all((points >= lower[None, :]) & (points <= upper[None, :]), axis=1)
    if np.any(inside):
        dist = dist.copy()
        dist[inside] = -np.min(np.minimum(points[inside] - lower, upper - points[inside]), axis=1)
    return dist


def front_record(points, rear_x, name, source=None, restrict_face=True):
    points = np.asarray(points, dtype=np.float64)
    if restrict_face:
        mask = ((points[:, 1] >= -0.35 - FACE_TOL) & (points[:, 1] <= 0.35 + FACE_TOL)
                & (points[:, 2] >= -FACE_TOL) & (points[:, 2] <= 0.80 + FACE_TOL))
    else:
        mask = np.ones(len(points), dtype=bool)
    if not np.any(mask):
        return {"signed_distance_m": None, "contact_point_world_m": None, "eligible_point_count": 0,
                "geometry_name": name, "source_prim": source, "face_projection_defined": False}
    indices = np.flatnonzero(mask)
    idx = int(indices[np.argmax(points[indices, 0])])
    return {"signed_distance_m": float(rear_x - points[idx, 0]),
            "contact_point_world_m": points[idx], "eligible_point_count": int(mask.sum()),
            "geometry_name": name, "source_prim": source, "face_projection_defined": True,
            "global_signed_distance_m": float(rear_x - points[:, 0].max()),
            "global_leading_point_world_m": points[int(np.argmax(points[:, 0]))]}


def transform_link_points(pin, model, data, q, root_pos, root_rot, link, local_points):
    tf = data.oMf[model.getFrameId(link)]
    return root_pos + (tf.translation[None, :] + np.asarray(local_points) @ tf.rotation.T) @ root_rot.T


def collision_rows(pin, model, data, geometry, q):
    pin.computeCollisions(model, data, geometry, pin.GeometryData(geometry), q, False)
    # Use a fresh GeometryData because computeCollisions does not retain a
    # convenient pair list when this helper is called repeatedly.
    gd = pin.GeometryData(geometry)
    pin.computeCollisions(model, data, geometry, gd, q, False)
    out = []
    for i, pair in enumerate(geometry.collisionPairs):
        result = gd.collisionResults[i]
        if not result.isCollision():
            continue
        a, b = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
        out.append({"first_geometry": a.name, "second_geometry": b.name,
                    "first_link": model.names[a.parentJoint], "second_link": model.names[b.parentJoint],
                    "max_penetration_m": max((float(c.penetration_depth) for c in result.getContacts()), default=0.0)})
    return out


def category(link):
    n = link.lower()
    if "rubber_hand" in n or "hand" in n or "finger" in n: return "full_rubber_hand"
    if "wrist" in n or "forearm" in n: return "wrist_forearm"
    if "elbow" in n: return "elbow"
    if "torso" in n or "waist" in n: return "torso"
    if "pelvis" in n: return "pelvis"
    if "knee" in n: return "knee"
    if "ankle" in n or "shin" in n: return "shin"
    if "hip" in n or "thigh" in n: return "thigh"
    return "other"


def compute_fk_and_audit(ctx, row):
    pin, b0, cp2c, a0 = ctx["pin"], ctx["b0"], ctx["cp2c"], ctx["a0"]
    model, data = ctx["model"], ctx["data"]
    q = np.asarray(row["q29"], dtype=np.float64)
    root_pos = np.asarray(row["root_position_m"], dtype=np.float64)
    root_quat = np.asarray(row["root_rotation_wxyz"], dtype=np.float64)
    root_rot = quat_to_rotation(root_quat)
    rear_x = ctx["rear_x"]
    lower = np.asarray([rear_x, -0.35, 0.0])
    upper = lower + BOX_DIMS
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    patches_for_a0 = {s: {"local_patch_offset_m": np.asarray(ctx["physical_frame"][s]["offset"], dtype=np.float64)} for s in ("left", "right")}
    palm, full, wrists, all_links = {}, {}, {}, {}
    target = {"left": np.asarray([rear_x, float(row["half_separation_m"]), CONTACT_Z]),
              "right": np.asarray([rear_x, -float(row["half_separation_m"]), CONTACT_Z])}
    for side in ("left", "right"):
        link = f"{side}_rubber_hand"
        tf = data.oMf[model.getFrameId(link)]
        frame = ctx["physical_frame"][side]
        anchor = root_pos + (tf.translation + tf.rotation @ np.asarray(frame["offset"])) @ root_rot.T
        patch_rot = root_rot @ tf.rotation @ np.asarray(frame["rotation"])
        selected = transform_link_points(pin, model, data, q, root_pos, root_rot, link, cp2c.surface_vertices(ctx["palms"][side]))
        full_points = transform_link_points(pin, model, data, q, root_pos, root_rot, link, ctx["palms"][side]["points"])
        selected_front = front_record(selected, rear_x, "selected_calibrated_palm_patch", "CP2B calibrated selected collision-mesh triangle cluster")
        full_front = front_record(full_points, rear_x, f"{side}_rubber_hand_full_collision", next(x["source_prim"] for x in ctx["shapes"] if x["link_name"] == link))
        selected_signed = box_signed(selected, lower, upper)
        full_signed = box_signed(full_points, lower, upper)
        support = selected[int(np.argmax(selected[:, 0]))]
        palm[side] = {
            "target_box_rear_contact_xyz_world_m": target[side],
            "calibrated_anchor_xyz_world_m": anchor,
            "selected_patch_leading_contact_point_world_m": selected_front["contact_point_world_m"],
            "selected_patch_support_xyz_world_m": support,
            "selected_patch_contact_box_frame_error_m": support - target[side],
            "selected_patch_z_min_max_m": [float(selected[:, 2].min()), float(selected[:, 2].max())],
            "normal_error_to_plus_x_deg": angle_deg(patch_rot[:, 0], [1, 0, 0]),
            "distal_error_to_minus_z_deg": angle_deg(patch_rot[:, 2], [0, 0, -1]),
            "selected_patch_front": selected_front,
            "selected_patch_min_signed_distance_to_box_m": float(selected_signed.min()),
            "selected_patch_face_inside_pass": bool(selected_front["face_projection_defined"] and np.all((selected[:, 1] >= -.35-FACE_TOL) & (selected[:, 1] <= .35+FACE_TOL) & (selected[:, 2] >= -FACE_TOL) & (selected[:, 2] <= .80+FACE_TOL))),
        }
        full[side] = {"full_hand_front": full_front, "full_hand_min_signed_distance_to_box_m": float(full_signed.min()),
                      "leading_shape_id": next(x["shape_id"] for x in ctx["shapes"] if x["link_name"] == link),
                      "leading_geometry_name": f"{side}_rubber_hand_full_collision"}
        side_wrist = []
        side_elbow = []
        for shape in ctx["shapes"]:
            if shape["link_name"].startswith(f"{side}_wrist"):
                pts = transform_link_points(pin, model, data, q, root_pos, root_rot, shape["link_name"], shape["local_points"])
                item = front_record(pts, rear_x, shape["link_name"], shape["source_prim"])
                item.update({"shape_id": shape["shape_id"], "min_signed_distance_to_box_m": float(box_signed(pts, lower, upper).min())})
                side_wrist.append(item)
            if shape["link_name"] == f"{side}_elbow_link":
                pts = transform_link_points(pin, model, data, q, root_pos, root_rot, shape["link_name"], shape["local_points"])
                item = front_record(pts, rear_x, shape["link_name"], shape["source_prim"])
                item.update({"shape_id": shape["shape_id"], "min_signed_distance_to_box_m": float(box_signed(pts, lower, upper).min())})
                side_elbow.append(item)
        wrists[side] = {"per_shape": side_wrist, "leading": min(side_wrist, key=lambda x: float(x["signed_distance_m"]) if x["signed_distance_m"] is not None else np.inf),
                        "min_signed_distance_to_box_m": min(x["min_signed_distance_to_box_m"] for x in side_wrist)}
        wrists[side]["elbow"] = {"per_shape": side_elbow, "leading": side_elbow[0]}
    for shape in ctx["shapes"]:
        pts = transform_link_points(pin, model, data, q, root_pos, root_rot, shape["link_name"], shape["local_points"])
        signed = float(box_signed(pts, lower, upper).min())
        item = {"link": shape["link_name"], "shape_id": shape["shape_id"], "source_prim": shape["source_prim"],
                "group": category(shape["link_name"]), "min_signed_distance_to_box_m": signed,
                "leading": front_record(pts, rear_x, shape["link_name"], shape["source_prim"])}
        if shape["link_name"] not in all_links or signed < all_links[shape["link_name"]]["min_signed_distance_to_box_m"]:
            all_links[shape["link_name"]] = item
    foot = [x for x in all_links.values() if x["link"] in ("left_ankle_roll_link", "right_ankle_roll_link")]
    standoff = min(float(rear_x - x["leading"]["global_leading_point_world_m"][0]) for x in foot)
    collisions = collision_rows(pin, model, data, ctx["geometry"], q)
    jac = a0.jacobian_metrics(pin, model, data, q, patches_for_a0, root_rot)
    force = a0.force_audit(pin, model, data, q, patches_for_a0, root_rot, ctx["effort"])
    # Existing checks are retained for reporting only; no new posture limit is
    # introduced here.
    hand_y = [float(palm[s]["selected_patch_support_xyz_world_m"][1]) for s in ("left", "right")]
    symmetry = {"actual_support_y_separation_m": abs(hand_y[0]-hand_y[1]), "support_y_midpoint_abs_m": abs(sum(hand_y)/2),
                "hands_in_front_of_pelvis": all(float(palm[s]["calibrated_anchor_xyz_world_m"][0]) > root_pos[0] for s in ("left","right"))}
    for side in ("left", "right"):
        shoulder = data.oMf[model.getFrameId(f"{side}_shoulder_yaw_link")].translation
        elbow = data.oMf[model.getFrameId(f"{side}_elbow_link")].translation
        wrist = data.oMf[model.getFrameId(f"{side}_wrist_yaw_link")].translation
        # Coordinates are in the robot base; use the same calibrated root
        # transform as all FK evidence.
        shoulder_w, elbow_w, wrist_w = (root_pos + x @ root_rot.T for x in (shoulder, elbow, wrist))
        a = np.linalg.norm(wrist_w-shoulder_w); b = np.linalg.norm(elbow_w-shoulder_w); c = np.linalg.norm(wrist_w-elbow_w)
        palm[side]["rho_extend"] = float(a/max(b+c,1e-12))
        cosine = np.dot(shoulder_w - elbow_w, wrist_w - elbow_w) / max(
            np.linalg.norm(shoulder_w - elbow_w) * np.linalg.norm(wrist_w - elbow_w), 1e-12
        )
        palm[side]["elbow_geometric_angle_deg"] = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    first = {}
    for side in ("left", "right"):
        sg = palm[side]["selected_patch_front"]["signed_distance_m"]
        fg = full[side]["full_hand_front"]["signed_distance_m"]
        wg = wrists[side]["leading"]["signed_distance_m"]
        first[side] = {"selected_patch_is_first_or_tied": bool(fg is not None and fg >= sg-FIRST_TIE_TOL and (wg is None or wg >= sg-FIRST_TIE_TOL)),
                       "full_hand_ahead_of_selected_m": float(sg-fg),
                       "wrist_forearm_ahead_of_selected_m": None if wg is None else float(sg-wg),
                       "leading_geometry": min(((sg,"selected_calibrated_palm_patch"),(fg,full[side]["leading_geometry_name"]),(wg,wrists[side]["leading"]["geometry_name"])), key=lambda x:x[0] if x[0] is not None else np.inf)[1]}
    nonhand = [x for x in all_links.values() if x["group"] not in ("full_rubber_hand",)]
    nonpalm_pass = bool(all(float(x["min_signed_distance_to_box_m"]) >= -FIRST_TIE_TOL for x in nonhand))
    return {
        "candidate_id": row["candidate_id"], "s_m": float(row["half_separation_m"]), "z_m": CONTACT_Z,
        "q29": q, "root_position_m": root_pos, "root_rotation_wxyz": root_quat,
        "palm": palm, "full_hand": full, "wrist_forearm": wrists, "all_robot_link_minimums": all_links,
        "first_contact": first, "self_collision_pass": not collisions, "self_collision_pairs": collisions,
        "joint_limits_pass": bool(np.all(q >= ctx["q_lower"]) and np.all(q <= ctx["q_upper"])),
        "joint_limit_margin_min_rad": float(np.min(np.minimum(q-ctx["q_lower"],ctx["q_upper"]-q))),
        "feet_box_standoff_m": standoff, "standoff_pass": bool(standoff >= FROZEN_STANDOFF-1e-4),
        "symmetry": symmetry, "jacobian": jac, "force_audit": force,
        "nonpalm_box_clearance_pass": nonpalm_pass,
        "full_hand_palm_first_pass": bool(all(first[s]["selected_patch_is_first_or_tied"] for s in ("left","right"))),
        "static_hard_pass_excluding_palm_first": bool(not collisions and np.all(q >= ctx["q_lower"]) and np.all(q <= ctx["q_upper"]) and standoff >= FROZEN_STANDOFF-1e-4 and nonpalm_pass and all(palm[s]["selected_patch_face_inside_pass"] for s in ("left","right"))),
    }


def solve_directional_invariant(ctx):
    """Mesh-only necessary condition: vary hand orientation, not q or z."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    out = {}
    M0 = np.diag([1.0, -1.0, -1.0])
    for side in ("left", "right"):
        p = (np.asarray(ctx["palms"][side]["points"]) - np.asarray(ctx["physical_frame"][side]["offset"])) @ np.asarray(ctx["physical_frame"][side]["rotation"])
        sidx = np.unique(np.asarray(ctx["palms"][side]["triangles"])[np.asarray(ctx["palms"][side]["surface_triangle_indices"])].reshape(-1))
        s = p[sidx]
        def evalv(rv):
            M = Rotation.from_rotvec(np.asarray(rv)).as_matrix() @ M0
            lead = float(np.max(p @ M[0]) - np.max(s @ M[0]))
            normal = angle_deg(M[:,0], [1,0,0]); distal = angle_deg(M[:,2], [0,0,-1])
            return lead, normal, distal, M
        starts = [np.zeros(3), np.asarray([-0.09,0.07,-0.05]), np.asarray([-.09,.19,-.015]), np.asarray([.32,.19,.04])]
        best = None
        for start in starts:
            r = minimize(lambda rv: evalv(rv)[0], start, method="SLSQP", bounds=[(-.6,.6)]*3,
                         constraints=[{"type":"ineq", "fun":lambda rv: NORMAL_GATE_DEG-evalv(rv)[1]}],
                         options={"maxiter":1000,"ftol":1e-14,"disp":False})
            val = evalv(r.x)
            if val[1] <= NORMAL_GATE_DEG+1e-5 and (best is None or val[0] < best[0]):
                best = val
        if best is None:
            best = evalv(starts[0])
        out[side] = {"normal_gate_deg": NORMAL_GATE_DEG, "minimum_full_minus_selected_lead_m": best[0],
                     "minimum_full_minus_selected_lead_mm": best[0]*1000, "normal_error_deg": best[1], "distal_error_deg": best[2],
                     "method":"bounded orientation-only necessary-condition solve; calibrated full hand and selected patch mesh; no IK"}
    # Find the approximate smallest normal error at which both hands can tie.
    def maxlead(rv):
        values=[]
        for side in ("left","right"):
            p=(np.asarray(ctx["palms"][side]["points"])-np.asarray(ctx["physical_frame"][side]["offset"]))@np.asarray(ctx["physical_frame"][side]["rotation"])
            idx=np.unique(np.asarray(ctx["palms"][side]["triangles"])[np.asarray(ctx["palms"][side]["surface_triangle_indices"])].reshape(-1));s=p[idx]
            M=Rotation.from_rotvec(np.asarray(rv)).as_matrix()@M0;values.append(float(np.max(p@M[0])-np.max(s@M[0])))
        M=Rotation.from_rotvec(np.asarray(rv)).as_matrix()@M0
        return max(values),angle_deg(M[:,0],[1,0,0]),angle_deg(M[:,2],[0,0,-1])
    # This is a diagnostic only; allowing the normal to move is not a legal
    # fallback. It documents the orientation cost of removing the blocker.
    rr=minimize(lambda rv:maxlead(rv)[0], np.asarray([-.005,.205,-.001]), method="Nelder-Mead", options={"maxiter":2000,"xatol":1e-11,"fatol":1e-12})
    out["bilateral_zero_lead_diagnostic"]={"max_lead_m":maxlead(rr.x)[0],"normal_error_deg":maxlead(rr.x)[1],"distal_error_deg":maxlead(rr.x)[2],"status":"diagnostic_only_no_fallback"}
    return out


def near_rank(audit):
    return (not audit["static_hard_pass_excluding_palm_first"],
            not audit["self_collision_pass"], not audit["standoff_pass"],
            not all(audit["palm"][s]["selected_patch_face_inside_pass"] for s in ("left","right")),
            -min(audit["palm"][s]["selected_patch_front"]["signed_distance_m"] for s in ("left","right")),
            -min(audit["wrist_forearm"][s]["min_signed_distance_to_box_m"] for s in ("left","right")),
            abs(audit["s_m"]-S_NOMINAL),
            max(audit["palm"][s]["selected_patch_contact_box_frame_error_m"].dot(audit["palm"][s]["selected_patch_contact_box_frame_error_m"]) for s in ("left","right")))


def add_cube(stage, path, center, size, color, opacity, Gf, UsdGeom):
    cube=UsdGeom.Cube.Define(stage,path);cube.CreateSizeAttr(1.0);x=UsdGeom.Xformable(cube.GetPrim());x.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));x.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float,color))]);cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def add_sphere(stage,path,point,radius,color,Gf,UsdGeom):
    sph=UsdGeom.Sphere.Define(stage,path);sph.CreateRadiusAttr(float(radius));x=UsdGeom.Xformable(sph.GetPrim());x.AddTranslateOp().Set(Gf.Vec3d(*map(float,point)));sph.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float,color))])


def camera_pose(root, rear, view):
    target=np.asarray([rear+.15,0,.48],float)
    if view=="side": eye=np.asarray([rear-.25,2.65,1.0])
    elif view=="front": eye=np.asarray([rear+2.15,0,1.0])
    else: eye=np.asarray([rear+1.65,2.1,1.45])
    return eye,target


def render_top3(ctx, audits, run_root):
    if not audits:return {}
    sys.path[:0]=[str(REPO/'scripts'),str(REPO/'src'),str(FALCON)]
    import cv2, torch
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app;sim=None;objects=[];paths={}
    try:
        import omni.usd
        from pxr import Gf,UsdGeom
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg,SimulationContext
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation,ArticulationCfg
        from isaaclab.sensors import Camera,CameraCfg
        imports=ctx['b0'].policy_and_mapping_imports()
        sim=SimulationContext(SimulationCfg(dt=.005,render_interval=1,device='cuda:0'))
        acts={n:ImplicitActuatorCfg(joint_names_expr=[n],effort_limit_sim=float(imports['JOINT_EFFORT_LIMIT'][i]),velocity_limit_sim=float(imports['JOINT_VELOCITY_LIMIT'][i]),stiffness=float(imports['JOINT_KP'][i]),damping=float(imports['JOINT_KD'][i])) for i,n in enumerate(imports['OFFICIAL_POLICY_JOINT_ORDER'])}
        init={n:float(imports['DEFAULT_JOINT_POS'][i]) for i,n in enumerate(imports['OFFICIAL_POLICY_JOINT_ORDER'])}
        robot=Articulation(ArticulationCfg(prim_path='/World/envs/env_0/Robot',spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD),articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,enabled_self_collisions=True,fix_root_link=True)),init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,.8),joint_pos=init),actuators=acts))
        cams={v:Camera(CameraCfg(prim_path=f'/World/B2RClosure{v}',update_period=0.,height=540,width=720,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=24.,focus_distance=4.,horizontal_aperture=20.955,clipping_range=(.1,20.)))) for v in ('side','front','overview')}
        objects=[robot,*cams.values()];sim.reset();[o.reset() for o in objects]
        stage=omni.usd.get_context().get_stage();rear=ctx['rear_x'];add_cube(stage,'/World/B2RClosureVisualBox',[rear+.7,0,.4],BOX_DIMS,[.58,.32,.10],.35,Gf,UsdGeom);add_cube(stage,'/World/B2RClosureRearPlane',[rear,0,.4],[.008,.7,.8],[.95,.60,.04],.75,Gf,UsdGeom);add_cube(stage,'/World/B2RClosureZ072',[rear-.012,0,.72],[.025,.7,.008],[.96,.90,.08],.9,Gf,UsdGeom)
        for ai,a in enumerate(audits):
            q=np.asarray(a['q29']);root=np.asarray(a['root_position_m']);quat=np.asarray(a['root_rotation_wxyz']); rs=robot.data.default_root_state.clone();rs[:,:3]=torch.as_tensor(root,dtype=rs.dtype,device=sim.device).unsqueeze(0);rs[:,3:7]=torch.as_tensor(quat,dtype=rs.dtype,device=sim.device).unsqueeze(0);rs[:,7:]=0.;jq=torch.as_tensor(q[np.asarray(imports['OFFICIAL_TO_ISAACLAB'])],dtype=robot.data.joint_pos.dtype,device=sim.device).unsqueeze(0);robot.write_root_pose_to_sim(rs[:,:7]);robot.write_root_velocity_to_sim(rs[:,7:]);robot.write_joint_state_to_sim(jq,torch.zeros_like(jq));robot.set_joint_position_target(jq);robot.write_data_to_sim()
            # Mark selected leading points in green and full-hand leading
            # points in red; these are visual diagnostics only.
            for side,col in (('left',[.1,.9,.1]),('right',[.1,.9,.1])):
                p=a['palm'][side]['selected_patch_front']['contact_point_world_m'];add_sphere(stage,f'/World/B2RClosureSel{ai}{side}',p,.012,col,Gf,UsdGeom)
                p=a['full_hand'][side]['full_hand_front']['contact_point_world_m'];add_sphere(stage,f'/World/B2RClosureFull{ai}{side}',p,.014,[.95,.08,.08],Gf,UsdGeom)
                lead=a['wrist_forearm'][side]['leading'];
                if lead['contact_point_world_m'] is not None:add_sphere(stage,f'/World/B2RClosureWrist{ai}{side}',lead['contact_point_world_m'],.010,[1.,.55,.05],Gf,UsdGeom)
            sim.step(render=True);robot.update(sim.get_physics_dt());[c.update(sim.get_physics_dt()) for c in cams.values()]
            item={}
            for view,cam in cams.items():
                eye,tgt=camera_pose(root,rear,view);cam.set_world_poses_from_view(torch.as_tensor(eye[None,:],dtype=torch.float32,device=sim.device),torch.as_tensor(tgt[None,:],dtype=torch.float32,device=sim.device));cam.update(sim.get_physics_dt());img=tensor_to_np(cam.data.output['rgb'][0]);img=cv2.cvtColor(img[...,:3].astype(np.uint8),cv2.COLOR_RGB2BGR)
                lines=[f'B2R FULL-HAND FIRST-CONTACT AUDIT | {a["candidate_id"]}', 'REAL G1 USD | box shown for geometry reference; no contact rollout',f'z=.720 s={a["s_m"]:.3f} | standoff={a["feet_box_standoff_m"]:.4f}m',f'L/R palm normal={a["palm"]["left"]["normal_error_to_plus_x_deg"]:.2f}/{a["palm"]["right"]["normal_error_to_plus_x_deg"]:.2f} deg',f'L/R distal-down={a["palm"]["left"]["distal_error_to_minus_z_deg"]:.2f}/{a["palm"]["right"]["distal_error_to_minus_z_deg"]:.2f} deg',f'green selected gap L/R={a["palm"]["left"]["selected_patch_front"]["signed_distance_m"]*1000:.2f}/{a["palm"]["right"]["selected_patch_front"]["signed_distance_m"]*1000:.2f}mm',f'red full-hand lead L/R={a["full_hand"]["left"]["full_hand_front"]["signed_distance_m"]*1000:.2f}/{a["full_hand"]["right"]["full_hand_front"]["signed_distance_m"]*1000:.2f}mm',f'orange wrist/forearm min={a["wrist_forearm"]["left"]["min_signed_distance_to_box_m"]*1000:.2f}/{a["wrist_forearm"]["right"]["min_signed_distance_to_box_m"]*1000:.2f}mm',f'PALM-FIRST={"PASS" if a["full_hand_palm_first_pass"] else "FAIL"} | self={"PASS" if a["self_collision_pass"] else "FAIL"}']
                layer=img.copy();cv2.rectangle(layer,(3,3),(717,12+18*len(lines)),(0,0,0),-1);img=cv2.addWeighted(layer,.68,img,.32,0);[cv2.putText(img,line,(8,19+18*i),cv2.FONT_HERSHEY_SIMPLEX,.38,(245,245,245),1,cv2.LINE_AA) for i,line in enumerate(lines)];out=run_root/'static_images'/a['candidate_id']/f'{view}.png';out.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(out),img);item[view]=str(out)
            paths[a['candidate_id']]=item
        write_json(run_root/'static_images.json',{'images':paths,'real_robot_usd':str(FROZEN_USD),'box_render_mode':'visual_reference_only_no_rigid_collider'})
        return paths
    finally:
        for o in objects:
            try:o._clear_callbacks();o._invalidate_initialize_callback(None)
            except Exception:pass
        try:
            if sim is not None:sim.stop();sim.clear_all_callbacks();sim.clear_instance()
        except Exception:pass
        try:app.close(wait_for_replicator=False,skip_cleanup=False)
        except Exception:pass
        gc.collect()


def tensor_to_np(v):
    return v.detach().cpu().numpy().copy() if hasattr(v,'detach') else np.asarray(v).copy()


def render_summary_png(run_root, audits, invariant):
    import cv2
    w,h=1500,900;img=np.full((h,w,3),245,np.uint8);font=cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img,'B2R FULL-HAND FIRST-CONTACT AUDIT', (35,45),font,.95,(20,20,20),2,cv2.LINE_AA)
    lines=['Box rear plane normal +x | z=.720 m | s=.120-.240 m | frozen standoff >= .195997 m','Selected patch (green) must be first/tied; full rubber-hand (red) may not lead it.']
    for i,line in enumerate(lines):cv2.putText(img,line,(35,78+28*i),font,.55,(40,40,40),1,cv2.LINE_AA)
    y=160;heads=['candidate','s (m)','sel gap L/R (mm)','full gap L/R (mm)','wrist min L/R (mm)','self','standoff','palm-first']
    xs=[35,270,390,610,830,1050,1160,1310]
    for x,head in zip(xs,heads):cv2.putText(img,head,(x,y),font,.47,(10,10,10),1,cv2.LINE_AA)
    for a in audits:
        y+=42; vals=[a['candidate_id'],f'{a["s_m"]:.3f}',f'{a["palm"]["left"]["selected_patch_front"]["signed_distance_m"]*1000:+.2f}/{a["palm"]["right"]["selected_patch_front"]["signed_distance_m"]*1000:+.2f}',f'{a["full_hand"]["left"]["full_hand_front"]["signed_distance_m"]*1000:+.2f}/{a["full_hand"]["right"]["full_hand_front"]["signed_distance_m"]*1000:+.2f}',f'{a["wrist_forearm"]["left"]["min_signed_distance_to_box_m"]*1000:+.2f}/{a["wrist_forearm"]["right"]["min_signed_distance_to_box_m"]*1000:+.2f}','PASS' if a['self_collision_pass'] else 'FAIL','PASS' if a['standoff_pass'] else 'FAIL','PASS' if a['full_hand_palm_first_pass'] else 'FAIL']
        for x,val in zip(xs,vals):cv2.putText(img,val,(x,y),font,.48,(20,100,20) if val=='PASS' else ((20,20,180) if val=='FAIL' else (30,30,30)),1,cv2.LINE_AA)
    y+=72;cv2.putText(img,f'orientation-only necessary bound (normal <=5 deg): full-hand lead >= {max(invariant["left"]["minimum_full_minus_selected_lead_mm"],invariant["right"]["minimum_full_minus_selected_lead_mm"]):.2f} mm', (35,y),font,.58,(15,15,150),2,cv2.LINE_AA)
    cv2.putText(img,f'approx bilateral zero-lead requires normal ~{invariant["bilateral_zero_lead_diagnostic"]["normal_error_deg"]:.2f} deg and distal error ~{invariant["bilateral_zero_lead_diagnostic"]["distal_error_deg"]:.2f} deg (diagnostic only)',(35,y+34),font,.52,(15,15,150),1,cv2.LINE_AA)
    out=run_root/'full_hand_first_contact_overlay.png';cv2.imwrite(str(out),img);return str(out)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-root',type=Path,default=None);args=ap.parse_args();stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S');root=(args.run_root or RUNS/f'b2r_contact_geometry_closure_{stamp}').resolve();root.mkdir(parents=True,exist_ok=True)
    ctx=load_sources();ctx['rear_x']=float(json.loads(REAR_X_SOURCE.read_text())['frozen_task']['rear_plane_world_x_m'])
    audits=[compute_fk_and_audit(ctx,row) for row in ctx['rows']]
    audits.sort(key=near_rank);top=audits[:3]
    invariant=solve_directional_invariant(ctx)
    for i,a in enumerate(top,1):a['near_rank']=i;a['near_rank_reason']='reused prior bounded local WBC solution; corrected full-hand first-contact audit'
    payload={'stage':'B2R_CONTACT_GEOMETRY_CLOSURE','training_started':False,'scene_contact_started':False,'provenance':{'prior_local_manifold':str(PRIOR_STATIC),'calibrated_frame':str(FRAME_JSON),'usd_collision_geometry':str(USD_COLLISION_JSON),'frozen_usd':str(FROZEN_USD),'official_onnx':str(OFFICIAL_ONNX),'official_onnx_sha256':OFFICIAL_ONNX_SHA,'box':{'dimensions_m':BOX_DIMS,'mass_kg':BOX_MASS_KG,'mu':BOX_MU,'rear_plane_x_m':ctx['rear_x'],'contact_z_m':CONTACT_Z,'standoff_min_m':FROZEN_STANDOFF}},'orientation_invariant':invariant,'all_candidates':audits,'top3':top}
    write_json(root/'full_hand_first_contact_audit.json',payload)
    with (root/'contact_manifold_candidates.csv').open('w',newline='') as f:
        fields=['rank','candidate_id','s_m','selected_gap_left_mm','selected_gap_right_mm','full_gap_left_mm','full_gap_right_mm','wrist_min_left_mm','wrist_min_right_mm','normal_left_deg','normal_right_deg','distal_left_deg','distal_right_deg','feet_standoff_m','self_collision_pass','palm_first_pass'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for a in top:w.writerow({'rank':a['near_rank'],'candidate_id':a['candidate_id'],'s_m':a['s_m'],'selected_gap_left_mm':a['palm']['left']['selected_patch_front']['signed_distance_m']*1000,'selected_gap_right_mm':a['palm']['right']['selected_patch_front']['signed_distance_m']*1000,'full_gap_left_mm':a['full_hand']['left']['full_hand_front']['signed_distance_m']*1000,'full_gap_right_mm':a['full_hand']['right']['full_hand_front']['signed_distance_m']*1000,'wrist_min_left_mm':a['wrist_forearm']['left']['min_signed_distance_to_box_m']*1000,'wrist_min_right_mm':a['wrist_forearm']['right']['min_signed_distance_to_box_m']*1000,'normal_left_deg':a['palm']['left']['normal_error_to_plus_x_deg'],'normal_right_deg':a['palm']['right']['normal_error_to_plus_x_deg'],'distal_left_deg':a['palm']['left']['distal_error_to_minus_z_deg'],'distal_right_deg':a['palm']['right']['distal_error_to_minus_z_deg'],'feet_standoff_m':a['feet_box_standoff_m'],'self_collision_pass':a['self_collision_pass'],'palm_first_pass':a['full_hand_palm_first_pass']})
    overlay=render_summary_png(root,top,invariant);images={}
    try: images=render_top3(ctx,top,root)
    except Exception as e:
        write_json(root/'render_failure.json',{'type':type(e).__name__,'error':str(e)})
    status='PASS' if any(a['full_hand_palm_first_pass'] and a['static_hard_pass_excluding_palm_first'] for a in audits) else 'FAIL_NO_LEGAL_Z072_FULL_HAND_PALM_FIRST_CONTACT'
    result={'RUN_ROOT':str(root),'FULL_HAND_FIRST_CONTACT_AUDIT':str(root/'full_hand_first_contact_audit.json'),'summary_overlay_png':overlay,'top3_images':images,'CONTACT_MANIFOLD_STATUS':status,'SELECTED_CONTACT':None,'PRECONTACT_ACQUISITION_STATUS':'NOT_RUN_NO_LEGAL_CANDIDATE','contact_acquisition_videos':[],'B2_SCENE_CANARY_READY':'NO','training_started':False,'scene_canary_started':False}
    write_json(root/'b2r_geometry_closure_result.json',result);write_json(root/'status.json',result)
    print('RUN_ROOT='+str(root));print('CONTACT_MANIFOLD_STATUS='+status);print('B2_SCENE_CANARY_READY=NO')


if __name__=='__main__':main()
