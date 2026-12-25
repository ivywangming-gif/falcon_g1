#!/usr/bin/env python3
"""S1M command-space whole-body pre-push qualification.

The official FALCON lower actor remains frozen.  This stage exposes only the
native lower command fields already present in the policy observation and
lets the lower policy produce the resulting leg/waist configuration.  An
upper-only calibrated PALMAR_FACE solve is then evaluated on that measured
whole-body state.  No PPO, reward, physics parameter, or external lower IK is
used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DLLEGAL_WARM_START = RUNS / "s1g_legal_hand_only_20260813_1330/s1g_candidate_payloads.json"
POSITIVE_WARM_START = RUNS / "cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json"

BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_HALF = BOX_DIMS / 2.0
PALM_NORMAL_GATE_DEG = 15.0
SUPPORT_EDGE_MARGIN_M = 0.02
SUPPORT_GAP_MAX_M = 0.015
SUPPORT_PENETRATION_MAX_M = 0.002
SETTLE_S = 2.0
CONTROL_DT = 0.020
HAND_CONTACT_N = 0.25
ILLEGAL_CONTACT_N = 5.0
FOOT_CONTACT_N = 5.0
STATIC_FOOT_DRIFT_MAX_M = 0.035
ROOT_DRIFT_MAX_M = 0.060
STATIC_STAND_COMMAND = 0.0

# Twelve lower command candidates.  d is the base-to-rear-face stance, not a
# direct pelvis target.  Legs and waist joint positions remain policy output.
STANDOFFS_M = (0.330, 0.360, 0.405)
HEIGHT_COMMANDS_M = (0.700, 0.750)
WAIST_PITCH_COMMANDS_RAD = (0.0, 0.0523598776)
CONTACT_HEIGHTS_M = (0.64, 0.68, 0.72)

for path in (REPO / "src", REPO / "scripts", FALCON):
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


def compact(value):
    """Remove repeated mesh point clouds from the auditable JSON."""
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items() if key not in {"surface_B", "dorsal_B"}}
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm < 1.0e-12 or not np.isfinite(norm):
        raise RuntimeError("S1M_ZERO_VECTOR")
    return value / norm


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_geometry():
    import cp2b_physical_palm_frame_calibration as calibration
    import pinocchio as pin
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c

    _, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"])
             for side in ("left", "right")}
    surface_vertices = {}
    dorsal_vertices = {}
    support_local = {}
    for side in ("left", "right"):
        palm = palms[side]
        triangles = np.asarray(palm["triangles"], dtype=np.int64)
        surface_triangles = np.asarray(palm["surface_triangle_indices"], dtype=np.int64)
        indices = np.unique(triangles[surface_triangles].reshape(-1))
        surface = np.asarray(palm["points"], dtype=np.float64)[indices]
        surface_vertices[side] = surface
        normals = np.asarray(palm["face_normals_outward"], dtype=np.float64)
        n = np.asarray(palm["n_palm_local"], dtype=np.float64)
        dorsal_triangles = np.flatnonzero((normals @ (-n)) >= math.cos(math.radians(20.0)))
        dorsal_indices = np.unique(triangles[dorsal_triangles].reshape(-1))
        dorsal_vertices[side] = np.asarray(palm["points"], dtype=np.float64)[dorsal_indices]
        # Support is defined from the calibrated palmar surface, not from a
        # wrist axis or an arbitrary leading mesh direction.
        frame = np.asarray(palm["frame_from_link"], dtype=np.float64)
        offset = np.asarray(palm["p_palm_local"], dtype=np.float64)
        surface_in_palm = (surface - offset[None, :]) @ frame
        leading = float(np.max(surface_in_palm[:, 0]))
        support_local[side] = np.mean(surface[np.abs(surface_in_palm[:, 0] - leading) <= 5.0e-4], axis=0)
    model = pin.buildModelFromUrdf(str(URDF))
    geom = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)])
    geom.addAllCollisionPairs()
    adjacent = {(model.parents[i], i) for i in range(1, model.njoints)}
    geom.collisionPairs[:] = [
        pair for pair in geom.collisionPairs
        if (geom.geometryObjects[pair.first].parentJoint, geom.geometryObjects[pair.second].parentJoint) not in adjacent
        and (geom.geometryObjects[pair.second].parentJoint, geom.geometryObjects[pair.first].parentJoint) not in adjacent
    ]
    body_names = tuple(sorted({item["link_name"] for item in json.loads(
        (RUNS / "cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry/usd_collision_geometry.json"
         ).read_text())["shapes"]}))
    from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER

    policy_q_indices = tuple(
        int(model.joints[model.getJointId(name)].idx_q)
        for name in OFFICIAL_POLICY_JOINT_ORDER
    )
    if model.nq != 29 or len(set(policy_q_indices)) != 29 or set(policy_q_indices) != set(range(model.nq)):
        raise RuntimeError(f"S1M_PINOCCHIO_POLICY_ORDER_INVALID:nq={model.nq}:indices={policy_q_indices}")
    return palms, surface_vertices, dorsal_vertices, support_local, model, geom, pin.GeometryData(geom), body_names, policy_q_indices


def compose_model_q(model, policy_q_indices: tuple[int, ...], q_lower: np.ndarray, q_upper: np.ndarray) -> np.ndarray:
    """Place policy-order lower/upper vectors into Pinocchio's named q layout."""
    lower = np.asarray(q_lower, dtype=np.float64)
    upper = np.asarray(q_upper, dtype=np.float64)
    if lower.shape != (15,) or upper.shape != (14,) or len(policy_q_indices) != 29:
        raise RuntimeError(f"S1M_POLICY_Q_SHAPE_INVALID:lower={lower.shape}:upper={upper.shape}")
    q = np.zeros(model.nq, dtype=np.float64)
    q[list(policy_q_indices[:15])] = lower
    q[list(policy_q_indices[15:])] = upper
    return q


def make_candidates(standoffs: tuple[float, ...] = STANDOFFS_M,
                    heights: tuple[float, ...] = HEIGHT_COMMANDS_M,
                    waist_pitches: tuple[float, ...] = WAIST_PITCH_COMMANDS_RAD) -> list[dict]:
    rows = []
    for d in standoffs:
        for height in heights:
            for pitch in waist_pitches:
                rows.append({
                    "candidate_id": f"S1M_D{d:.3f}_H{height:.2f}_WP{math.degrees(pitch):.1f}".replace(".", "p"),
                    "standoff_m": d,
                    "base_height_command_m": height,
                    "waist_dofs_command_rad": [0.0, 0.0, pitch],
                })
    if not rows or not all(np.isfinite([row["standoff_m"], row["base_height_command_m"], row["waist_dofs_command_rad"][2]]).all() for row in rows):
        raise RuntimeError("S1M_COMMAND_GRID_INVALID")
    return rows


def palm_state(model, data, q: np.ndarray, root_pos: np.ndarray, root_R: np.ndarray,
               palms: dict, surface_vertices: dict, dorsal_vertices: dict,
               support_local: dict, box_center: np.ndarray) -> dict:
    import pinocchio as pin

    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    output = {}
    for side in ("left", "right"):
        frame = np.asarray(palms[side]["frame_from_link"], dtype=np.float64)
        hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        hand_pos = root_pos + root_R @ hand.translation
        hand_R = root_R @ hand.rotation
        surface = surface_vertices[side] @ hand_R.T + hand_pos
        dorsal = dorsal_vertices[side] @ hand_R.T + hand_pos
        support = support_local[side] @ hand_R.T + hand_pos
        center = root_pos + root_R @ (hand.translation + hand.rotation @ palms[side]["p_palm_local"])
        normal = hand_R @ frame[:, 0]
        distal = hand_R @ frame[:, 2]
        surface_B = surface - box_center[None, :]
        dorsal_B = dorsal - box_center[None, :]
        support_B = support - box_center
        output[side] = {
            "palm_center_world_m": center,
            "support_world_m": support,
            "palm_normal_world": normal,
            "distal_world": distal,
            "palm_normal_error_deg": angle_deg(normal, [1.0, 0.0, 0.0]),
            "distal_error_deg_soft": angle_deg(distal, [0.0, 0.0, -1.0]),
            "surface_B": surface_B,
            "dorsal_B": dorsal_B,
            "support_B": support_B,
            "support_gap_m": float(-BOX_HALF[0] - float(support_B[0])),
            "support_bounds_B_m": {"min": np.min(surface_B, axis=0), "max": np.max(surface_B, axis=0)},
            "dorsal_bounds_B_m": {"min": np.min(dorsal_B, axis=0), "max": np.max(dorsal_B, axis=0)},
        }
    return output


def solve_upper(model, data, q_lower: np.ndarray, q_upper_start: np.ndarray, q_upper_prior: np.ndarray,
                root_pos: np.ndarray, root_R: np.ndarray, box_center: np.ndarray,
                contact_height: float, palms: dict, support_local: dict,
                joint_names: tuple[str, ...], policy_q_indices: tuple[int, ...],
                distal_scale: float) -> tuple[np.ndarray, dict]:
    from scipy.optimize import least_squares
    import pinocchio as pin

    upper_indices = [model.joints[model.getJointId(name)].idx_q for name in joint_names]
    lower_q = np.asarray(q_lower, dtype=np.float64)
    base_rotation = np.column_stack(([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]))
    target_world = {
        "left": box_center + np.asarray([-BOX_HALF[0], 0.18, contact_height - BOX_HALF[2]]),
        "right": box_center + np.asarray([-BOX_HALF[0], -0.18, contact_height - BOX_HALF[2]]),
    }
    # box_center is at z=.4; contact_height is a world height.
    target_world["left"][2] = contact_height
    target_world["right"][2] = contact_height

    def evaluate_q(q_upper):
        q = compose_model_q(model, policy_q_indices, lower_q, q_upper)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        states = {}
        for side in ("left", "right"):
            hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
            R = root_R @ hand.rotation
            p = root_pos + root_R @ hand.translation
            support = p + R @ support_local[side]
            normal = R @ np.asarray(palms[side]["frame_from_link"], dtype=np.float64)[:, 0]
            distal = R @ np.asarray(palms[side]["frame_from_link"], dtype=np.float64)[:, 2]
            states[side] = (support, normal, distal)
        return states

    def residual(q_upper):
        states = evaluate_q(q_upper)
        values = []
        for side in ("left", "right"):
            support, normal, distal = states[side]
            values.extend((support - target_world[side]) / 0.035)
            values.extend((normal - np.asarray([1.0, 0.0, 0.0])) / 0.12)
            values.extend((distal - np.asarray([0.0, 0.0, -1.0])) / distal_scale)
        # All multistarts share the actual settled official upper state as
        # their sole natural-posture prior.  Historical poses may seed the
        # optimizer but must never become a hidden posture target.
        values.extend((np.asarray(q_upper) - q_upper_prior) / 2.0)
        return np.asarray(values, dtype=np.float64)

    lower_limits = np.asarray([model.lowerPositionLimit[index] for index in upper_indices], dtype=np.float64)
    upper_limits = np.asarray([model.upperPositionLimit[index] for index in upper_indices], dtype=np.float64)
    result = least_squares(
        residual,
        np.clip(np.asarray(q_upper_start, dtype=np.float64), lower_limits + 1e-6, upper_limits - 1e-6),
        bounds=(lower_limits, upper_limits), max_nfev=800, ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    return result.x, {
        "success": bool(result.success), "status": int(result.status), "message": str(result.message),
        "nfev": int(result.nfev), "cost": float(result.cost), "optimality": float(result.optimality),
        "target_contact_height_m": contact_height, "distal_soft_scale": distal_scale,
        "target_support_world": target_world,
    }


def upper_start_specs(current_upper: np.ndarray, *, multistart: bool) -> list[tuple[str, str, np.ndarray]]:
    current = np.asarray(current_upper, dtype=np.float64)
    if current.shape != (14,):
        raise RuntimeError("S1M_CURRENT_UPPER_SHAPE_INVALID")
    starts = [("current_official_upper", "measured settled official FALCON upper state", current)]
    if not multistart:
        return starts
    dlegal = np.asarray(json.loads(DLLEGAL_WARM_START.read_text())["0.15"]["static"]["q_14d"], dtype=np.float64)
    positive = np.asarray(json.loads(POSITIVE_WARM_START.read_text())["q_14d"], dtype=np.float64)
    for name, source, value in (
        ("D_LEGAL_warm_start_only", str(DLLEGAL_WARM_START) + "#0.15.static.q_14d", dlegal),
        ("positive_warm_start_only", str(POSITIVE_WARM_START) + "#q_14d", positive),
    ):
        if value.shape != (14,) or not np.isfinite(value).all():
            raise RuntimeError(f"S1M_WARM_START_INVALID:{name}")
        starts.append((name, source, value))
    return starts


def evaluate_static(candidate: dict, q_full: np.ndarray, root_pos: np.ndarray, root_R: np.ndarray,
                    box_center: np.ndarray, q_lower: np.ndarray, feet_start: dict,
                    palms: dict, surface_vertices: dict, dorsal_vertices: dict, support_local: dict,
                    model, data, geom, geom_data, body_names: tuple[str, ...], solve_meta: dict) -> dict:
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import s1l_true_palmar_posture_qualification as s1l

    fk = palm_state(model, data, q_full, root_pos, root_R, palms, surface_vertices, dorsal_vertices, support_local, box_center)
    collision = s1l.collision_audit(model, geom, geom_data, q_full, body_names, root_pos, root_R, box_center)
    reasons = []
    max_normal = max(fk[s]["palm_normal_error_deg"] for s in ("left", "right"))
    max_gap = max(fk[s]["support_gap_m"] for s in ("left", "right"))
    min_gap = min(fk[s]["support_gap_m"] for s in ("left", "right"))
    max_center_error = max(float(np.linalg.norm(fk[s]["support_world_m"] - solve_meta["target_support_world"][s])) for s in ("left", "right"))
    support_margin_pass = True
    dorsal_pass = True
    for side in ("left", "right"):
        bounds = fk[side]["support_bounds_B_m"]
        support_margin_pass = support_margin_pass and bool(
            bounds["min"][1] >= -BOX_HALF[1] + SUPPORT_EDGE_MARGIN_M
            and bounds["max"][1] <= BOX_HALF[1] - SUPPORT_EDGE_MARGIN_M
            and bounds["min"][2] >= -BOX_HALF[2] + SUPPORT_EDGE_MARGIN_M
            and bounds["max"][2] <= BOX_HALF[2] - SUPPORT_EDGE_MARGIN_M
        )
        dorsal_pass = dorsal_pass and bool(
            fk[side]["dorsal_bounds_B_m"]["max"][0] <= fk[side]["support_bounds_B_m"]["max"][0] + 0.002
        )
    if max_normal > PALM_NORMAL_GATE_DEG: reasons.append("PALM_NORMAL_OVER_15DEG")
    if min_gap < -SUPPORT_PENETRATION_MAX_M or max_gap > SUPPORT_GAP_MAX_M: reasons.append("PALMAR_SUPPORT_NOT_AT_REAR_FACE")
    if not support_margin_pass: reasons.append("PALMAR_SUPPORT_FACE_MARGIN")
    if not dorsal_pass: reasons.append("DORSAL_SURFACE_LEADING")
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if not collision["wrist_forearm_clearance_pass"]: reasons.append("WRIST_FOREARM_BOX_CLEARANCE")
    if not collision["knee_body_clearance_pass"]: reasons.append("KNEE_BODY_BOX_CLEARANCE")
    if max_center_error > 0.04: reasons.append("SUPPORT_TARGET_ERROR")
    foot_drift = {}
    for side in ("left", "right"):
        index = feet_start["indices"][side]
        now = np.asarray(fk_body_position(model, data, q_full, index, root_pos, root_R), dtype=np.float64)
        drift = float(np.linalg.norm(now - feet_start["positions"][side]))
        foot_drift[side] = drift
    if max(foot_drift.values()) > STATIC_FOOT_DRIFT_MAX_M: reasons.append("FOOT_DRIFT_IN_SETTLED_STATE")
    limits = all(model.lowerPositionLimit[i] <= q_full[i] <= model.upperPositionLimit[i] for i in range(model.nq))
    if not limits: reasons.append("JOINT_LIMITS")
    return {
        "candidate_id": candidate["candidate_id"], "q_full_29d": q_full, "q_lower_15d": q_lower,
        "solve": solve_meta, "fk": fk, "collision": collision, "foot_drift_m": foot_drift,
        "joint_limits_pass": limits, "palm_normal_max_error_deg": float(max_normal),
        "support_gap_min_m": float(min_gap), "support_gap_max_m": float(max_gap),
        "support_target_error_max_m": float(max_center_error),
        "static_hard_gate_pass": not reasons, "hard_gate_reasons": reasons,
    }


def fk_body_position(model, data, q, frame_name_or_index, root_pos, root_R):
    import pinocchio as pin
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    if isinstance(frame_name_or_index, str):
        frame = data.oMf[model.getFrameId(frame_name_or_index)]
    else:
        frame = data.oMf[model.getFrameId(frame_name_or_index)] if isinstance(frame_name_or_index, str) else None
        if frame is None:
            raise RuntimeError("S1M_FOOT_FRAME_NAME_REQUIRED")
    return root_pos + root_R @ frame.translation


def render_images(rows: list[dict], video_root: Path, palms, surface_vertices, dorsal_vertices, support_local, model, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    selected = sorted(rows, key=lambda r: (not r["static_hard_gate_pass"], r["palm_normal_max_error_deg"], r["support_target_error_max_m"]))[:3]
    manifest = {}
    for rank, row in enumerate(selected, 1):
        root = video_root / f"rank{rank}_{row['candidate_id']}"
        root.mkdir(parents=True, exist_ok=True)
        fk = row["fk"]
        for view in ("front", "side", "overview"):
            fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
            if view == "front":
                ax.add_patch(Rectangle((-.35, -.4), .70, .80, facecolor="#d9902f", alpha=.25, edgecolor="#8a4f00", linewidth=2, label="box rear face"))
                project = lambda p: (p[:, 1], p[:, 2]); xlabel, ylabel = "box B y (m)", "box B z (m)"
            elif view == "side":
                ax.axvline(-.70, color="#8a4f00", linewidth=3, label="box rear plane x_B=-0.70")
                ax.axvspan(-.70, -.54, color="#d9902f", alpha=.12, label="box interior")
                project = lambda p: (p[:, 0], p[:, 2]); xlabel, ylabel = "box B x (m), +X into box", "box B z (m)"
            else:
                project = lambda p: (p[:, 0], p[:, 1]); xlabel, ylabel = "world x (m)", "world y (m)"
            for side, color in (("left", "#d62728"), ("right", "#2ca02c")):
                item = fk[side]; pts = np.asarray(item["surface_B"]); dors = np.asarray(item["dorsal_B"])
                x, y = project(pts); dx, dy = project(dors)
                ax.scatter(dx, dy, s=2, alpha=.08, color="#202020", label=f"{side} dorsum")
                ax.scatter(x, y, s=10, color=color, label=f"{side} PALMAR_CONTACT_SUPPORT")
                center = np.asarray(item["support_B"]); normal = np.asarray(item["palm_normal_world"])
                if view == "side":
                    ax.arrow(center[0], center[2], normal[0] * .12, normal[2] * .12, color="#e31a1c", width=.0025, head_width=.018, label=f"{side} PALMAR normal")
                    ax.arrow(center[0], center[2], .12, 0, color="#1555d6", width=.0025, head_width=.018, label=f"{side} box inward +X_B")
                elif view == "front":
                    ax.text(center[1], center[2] + .08, f"{side} +X_B out of plane", fontsize=7, color="#1555d6")
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=.25)
            ax.set_title(f"S1M rank {rank} {row['candidate_id']}\npass={row['static_hard_gate_pass']} normal={row['palm_normal_max_error_deg']:.2f}° reasons={','.join(row['hard_gate_reasons']) or 'none'}")
            handles, labels = ax.get_legend_handles_labels(); unique = dict(zip(labels, handles)); ax.legend(unique.values(), unique.keys(), fontsize=6, ncol=2, loc="upper left")
            ax.text(.01, .01, "red/green: PALMAR support | blue: box inward | black: dorsum\ncommand-space lower outcome; no external lower IK", transform=ax.transAxes, fontsize=7, va="bottom", bbox={"facecolor": "white", "alpha": .85, "edgecolor": "#555"})
            path = root / f"{view}.png"; fig.savefig(path, bbox_inches="tight"); plt.close(fig)
            manifest.setdefault(row["candidate_id"], {})[view] = str(path)
    return manifest


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["candidate_id", "standoff_m", "base_height_command_m", "waist_pitch_command_rad", "settle_fall", "settle_illegal_contact", "settle_root_drift_m", "settle_foot_drift_max_m", "static_hard_gate_pass", "palm_normal_max_error_deg", "support_gap_min_m", "support_gap_max_m", "support_target_error_max_m", "hard_gate_reasons"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({
                "candidate_id": row["candidate_id"], "standoff_m": row["candidate"]["standoff_m"],
                "base_height_command_m": row["candidate"]["base_height_command_m"], "waist_pitch_command_rad": row["candidate"]["waist_dofs_command_rad"][2],
                "settle_fall": row["settle"]["fall"], "settle_illegal_contact": row["settle"]["illegal_contact"],
                "settle_root_drift_m": row["settle"]["root_drift_m"], "settle_foot_drift_max_m": row["settle"]["foot_drift_max_m"],
                "static_hard_gate_pass": row["static"]["static_hard_gate_pass"], "palm_normal_max_error_deg": row["static"]["palm_normal_max_error_deg"],
                "support_gap_min_m": row["static"]["support_gap_min_m"], "support_gap_max_m": row["static"]["support_gap_max_m"],
                "support_target_error_max_m": row["static"]["support_target_error_max_m"], "hard_gate_reasons": ";".join(row["static"]["hard_gate_reasons"]),
            })


def run_static(args, run_root: Path, video_root: Path) -> tuple[dict, list[dict], object]:
    from falcon_g1.verified_push_executor import VerifiedPushExecutor, PushReset
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER

    palms, surface_vertices, dorsal_vertices, support_local, model, geom, geom_data, body_names, policy_q_indices = load_geometry()
    upper_names = tuple(OFFICIAL_POLICY_JOINT_ORDER[15:])
    # The executor creates camera prims even when rendering is disabled.
    candidates = make_candidates(tuple(args.standoffs), tuple(args.heights), tuple(args.waist_pitches))
    progress_path = run_root / "s1m_progress.json"
    progress = {"stage": "LAUNCHING_APP", "candidate_count": len(candidates)}
    atomic_json(progress_path, progress)
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(run_root, render=False, camera_views=False)
    rows = []
    try:
        progress["stage"] = "CONSTRUCTING_EXECUTOR"; atomic_json(progress_path, progress)
        executor.construct()
        progress["stage"] = "EXECUTOR_CONSTRUCTED"; atomic_json(progress_path, progress)
        for candidate in candidates:
            progress.update(stage="RESETTING_CANDIDATE", candidate=candidate, completed_count=len(rows)); atomic_json(progress_path, progress)
            state0 = executor.reset(PushReset(upper_q_14d=DEFAULT_JOINT_POS[15:].copy(), standoff_m=candidate["standoff_m"]))
            feet_start = {"indices": {side: f"{side}_ankle_roll_link" for side in ("left", "right")}, "positions": {}}
            for side in ("left", "right"):
                feet_start["positions"][side] = np.asarray(state0["body_pos_w"][executor.robot.body_names.index(feet_start["indices"][side])], dtype=np.float64).copy()
            root_start = np.asarray(state0["root_pos_w"], dtype=np.float64).copy()
            last = state0
            steps = int(round(SETTLE_S / CONTROL_DT))
            for _ in range(steps):
                last = executor.step((0.0, 0.0, 0.0), DEFAULT_JOINT_POS[15:].copy(), base_height_command=candidate["base_height_command_m"], waist_dofs_command=candidate["waist_dofs_command_rad"], stand_command=STATIC_STAND_COMMAND)
            root_pos = np.asarray(last["root_pos_w"], dtype=np.float64)
            root_R = np.asarray(__import__("falcon_g1.verified_push_executor", fromlist=["rotation_wxyz"]).rotation_wxyz(last["root_quat_wxyz"]), dtype=np.float64)
            box_center = np.asarray(last["box_state_w"][:3], dtype=np.float64)
            q_lower = np.asarray(last["joint_pos_official_29"][:15], dtype=np.float64)
            q_upper_seed = np.asarray(last["joint_pos_official_29"][15:], dtype=np.float64)
            settle_feet = {side: np.asarray(last["body_pos_w"][executor.robot.body_names.index(feet_start["indices"][side])], dtype=np.float64) for side in ("left", "right")}
            feet_drift = {side: float(np.linalg.norm(settle_feet[side] - feet_start["positions"][side])) for side in ("left", "right")}
            q_best, solve_meta = None, None
            static_options = []
            for contact_height in CONTACT_HEIGHTS_M:
                for distal_scale in args.distal_scales:
                    if not np.isfinite(distal_scale) or distal_scale <= 0.0:
                        raise RuntimeError("S1M_DISTAL_SOFT_SCALE_INVALID")
                    for seed_name, seed_source, q_upper_start in upper_start_specs(q_upper_seed, multistart=args.upper_multistart):
                        q_upper, meta = solve_upper(model, model.createData(), q_lower, q_upper_start, q_upper_seed, root_pos, root_R, box_center, contact_height, palms, support_local, upper_names, policy_q_indices, distal_scale)
                        q_full = compose_model_q(model, policy_q_indices, q_lower, q_upper)
                        evaluated = evaluate_static(candidate, q_full, root_pos, root_R, box_center, q_lower, {"indices": feet_start["indices"], "positions": settle_feet}, palms, surface_vertices, dorsal_vertices, support_local, model, model.createData(), geom, geom_data, body_names, meta)
                        evaluated["contact_height_world_m"] = contact_height
                        evaluated["upper_seed_name"] = seed_name
                        evaluated["upper_seed_source"] = seed_source
                        evaluated["distal_soft_scale"] = distal_scale
                        static_options.append(evaluated)
            static_options.sort(key=lambda item: (not item["static_hard_gate_pass"], len(item["hard_gate_reasons"]), item["palm_normal_max_error_deg"], item["support_target_error_max_m"]))
            selected = static_options[0]
            settle = {
                "fall": bool(last["fall"]), "illegal_contact": bool(last["illegal_contact"]),
                "root_drift_m": float(np.linalg.norm(root_pos - root_start)), "foot_drift_max_m": max(feet_drift.values()),
                "root_height_m": float(last["root_height"]), "roll_rad": float(last["roll"]), "pitch_rad": float(last["pitch"]),
                "actual_standoff_m": float(last["standoff_m"]), "root_pos_w": root_pos, "box_center_w": box_center,
                "command_echo": last.get("route", {}), "q_lower_15d": q_lower, "q_upper_policy_14d": q_upper_seed,
            }
            rows.append({"candidate": candidate, "candidate_id": candidate["candidate_id"], "settle": settle, "static": selected, "static_options": static_options})
            progress.update(stage="CANDIDATE_COMPLETE", candidate=candidate, completed_count=len(rows)); atomic_json(progress_path, progress)
        payload = {
            "stage": "S1M_COMMAND_SPACE_WHOLEBODY_QUALIFICATION", "S1M_STATUS": "STATIC_PASS_CANDIDATES_EXIST" if any(row["static"]["static_hard_gate_pass"] for row in rows) else "NO_COMMAND_SPACE_TRUE_PALM_POSTURE",
            "ppo_started": False, "training_started": False, "physics_modified": False, "lower_weights_modified": False,
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": sha256(OFFICIAL_ONNX), "official_onnx_sha256_expected": OFFICIAL_ONNX_SHA256,
            "native_command_contract": {"command_lin_vel": [0.0, 0.0], "command_ang_vel": 0.0, "command_stand": STATIC_STAND_COMMAND, "command_base_height": list(args.heights), "command_waist_dofs": [[0.0, 0.0, x] for x in args.waist_pitches], "lower_action_source": "official ONNX 15D output", "external_lower_ik": False},
            "grid": {"candidate_count": len(rows), "standoffs_m": list(args.standoffs), "height_commands_m": list(args.heights), "waist_pitch_commands_rad": list(args.waist_pitches), "contact_height_search_m": list(CONTACT_HEIGHTS_M), "upper_multistart": bool(args.upper_multistart), "upper_posture_prior": "measured settled official FALCON upper state only", "distal_soft_scales": list(args.distal_scales)},
            "static_pass_count": sum(bool(row["static"]["static_hard_gate_pass"]) for row in rows), "rows": compact(rows),
        }
        atomic_json(run_root / "s1m_command_space_qualification.json", payload)
        write_csv(run_root / "s1m_command_space_candidates.csv", rows)
        images = render_images([row["static"] for row in rows], video_root, palms, surface_vertices, dorsal_vertices, support_local, model, model.createData())
        atomic_json(run_root / "s1m_static_image_manifest.json", {"images": images, "physics_modified": False})
        write_report(run_root, payload, images)
        progress.update(stage="STATIC_COMPLETE", completed_count=len(rows)); atomic_json(progress_path, progress)
        return payload, rows, images
    except BaseException as exc:
        atomic_json(run_root / "s1m_exception.json", {
            "stage": progress.get("stage"), "candidate": progress.get("candidate"),
            "exception_type": type(exc).__name__, "exception": repr(exc),
            "traceback": traceback.format_exc(),
        })
        raise
    finally:
        executor.close()
        for _ in range(5):
            app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def write_report(run_root: Path, payload: dict, images: dict, dynamic: dict | None = None) -> None:
    passing = [row for row in payload["rows"] if row["static"]["static_hard_gate_pass"]]
    lines = ["# S1M Command-Space Whole-Body Qualification", "", f"`S1M_STATUS={payload['S1M_STATUS']}`", "", "The official FALCON ONNX and lower action semantics were frozen. Only native command fields were varied; no external lower IK, PPO, reward, physics, or planner was used.", "", f"Static hard-gate pass count: `{len(passing)}/{len(payload['rows'])}`.", ""]
    for rank, row in enumerate(sorted(payload["rows"], key=lambda r: (not r["static"]["static_hard_gate_pass"], r["static"]["palm_normal_max_error_deg"], r["static"]["support_target_error_max_m"]))[:3], 1):
        static = row["static"]
        lines.append(f"{rank}. `{row['candidate_id']}` command=(height {row['candidate']['base_height_command_m']:.3f}, waist_pitch {row['candidate']['waist_dofs_command_rad'][2]:+.4f}) d={row['candidate']['standoff_m']:.3f}; pass={static['static_hard_gate_pass']}; normal={static['palm_normal_max_error_deg']:.2f} deg; gap=[{static['support_gap_min_m']:.3f},{static['support_gap_max_m']:.3f}] m; reasons=`{','.join(static['hard_gate_reasons']) or 'none'}`")
        for view, path in images.get(row["candidate_id"], {}).items(): lines.append(f"   - {view}: `{path}`")
    if passing:
        lines += ["", "Static candidates exist. Physical validation is limited to the selected candidates and is recorded separately; no learning is authorized by this stage."]
    else:
        lines += ["", "No command-space candidate passed the true-palmar hard gate. No 4 s or 10 s interaction rollout was authorized."]
    if dynamic is not None:
        lines += ["", f"Dynamic zero-learning result: `{dynamic.get('status')}`."]
    (run_root / "s1m_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--standoffs", type=float, nargs="+", default=STANDOFFS_M)
    parser.add_argument("--heights", type=float, nargs="+", default=HEIGHT_COMMANDS_M)
    parser.add_argument("--waist-pitches", type=float, nargs="+", default=WAIST_PITCH_COMMANDS_RAD)
    parser.add_argument("--upper-multistart", action="store_true")
    parser.add_argument("--distal-scales", type=float, nargs="+", default=(0.40,))
    args = parser.parse_args()
    run_root, video_root = args.run_root.resolve(), args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    payload, rows, images = run_static(args, run_root, video_root)
    print(f"S1M_STATUS={payload['S1M_STATUS']}")
    print(f"S1M_STATIC_PASS_COUNT={payload['static_pass_count']}")
    print("S1M_DYNAMIC_STARTED=NO")
    print("S1M_TRAINING_STARTED=NO")
    print(f"RUN_ROOT={run_root}")
    print(f"VIDEO_ROOT={video_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
