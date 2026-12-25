#!/usr/bin/env python3
"""CP2C high-contact forward-reach static evidence and no-box dynamics."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
MOTION = FALCON / "humanoidverse/data/motions/g1_29dof/v1/accad_all.pkl"
POSE_JSON = RUNS / "cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json"
Q0_CSV = RUNS / "cp2b4_all_physical_palm_dynamic_closure_20260808_155333/dynamic/CP2B4_Q0_REFERENCE/CP2B4_Q0_REFERENCE.csv"
Q0_VIDEO = VIDEOS / "cp2b4_all_physical_palm_dynamic_closure_20260808_155333/CP2B4_Q0_REFERENCE"
ISAACLAB_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
CP2C_X_B = (0.28, 0.34, 0.40)
SEPARATION = 0.18
CONTACT_Z = 0.75
BOX_DIMS = (1.40, 0.70, 0.80)
DESIRED_NORMAL = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_DISTAL = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
EE_OFFSETS = {"left": np.asarray([0.15, -0.075, 0.0]), "right": np.asarray([0.15, 0.075, 0.0])}
MIRROR_SIGNS = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str): return value
    return str(value)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def unit(value):
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def angle_deg(first, second):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def motion_seeds():
    try:
        import joblib
    except ModuleNotFoundError:
        sys.path.append("/root/autodl-tmp/conda/envs/falcon_isaaclab/lib/python3.11/site-packages")
        import joblib
    data = joblib.load(MOTION)
    records = []
    for clip in sorted(data):
        dof = np.asarray(data[clip]["dof"], dtype=np.float64)
        if dof.ndim != 2 or dof.shape[1] != 29: continue
        for frame in sorted(set((0, dof.shape[0] // 2, dof.shape[0] - 1))):
            q = dof[frame, 15:29]
            if q.shape == (14,) and np.isfinite(q).all():
                records.append({"clip": clip, "frame": int(frame), "frame_count": int(dof.shape[0]), "q": q, "norm": float(np.linalg.norm(q)), "max_abs": float(np.max(np.abs(q)))})
    records.sort(key=lambda x: (x["norm"], x["max_abs"], x["clip"], x["frame"]))
    selected, seen = [], set()
    for item in records:
        key = tuple(np.round(item["q"], 5))
        if key in seen: continue
        seen.add(key); selected.append(item)
        if len(selected) == 3: break
    return selected


def static_fk(search, solver, q, patches, pose, palms, target):
    import pinocchio as pin
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    model = solver.reduced_robot.model; data = model.createData()
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    result = {"q_14d": q, "finite": bool(q.shape == (14,) and np.isfinite(q).all())}
    Rwb, pwb = np.asarray(pose["rotation_W"]), np.asarray(pose["position_W"])
    pelvis_forward = Rwb[:, 0]; points = {}
    extension, bends = [], []
    for side, prefix in (("left", "L"), ("right", "R")):
        ee = data.oMf[model.getFrameId(f"{prefix}_ee")]
        patch_local = np.asarray(patches[side]["local_patch_offset_m"])
        patch_R = Rwb @ ee.rotation @ np.asarray(patches[side]["patch_rotation_from_link"])
        patch_B = ee.translation + ee.rotation @ (patch_local - EE_OFFSETS[side])
        patch_W = pwb + Rwb @ patch_B
        shoulder = pwb + Rwb @ data.oMf[model.getFrameId(f"{side}_shoulder_yaw_link")].translation
        elbow = pwb + Rwb @ data.oMf[model.getFrameId(f"{side}_elbow_link")].translation
        wrist = pwb + Rwb @ data.oMf[model.getFrameId(f"{side}_wrist_yaw_link")].translation
        se, ew, sp = elbow - shoulder, wrist - elbow, patch_W - shoulder
        upper_len, fore_len = np.linalg.norm(se), np.linalg.norm(ew)
        rho = float(np.linalg.norm(wrist - shoulder) / max(upper_len + fore_len, 1e-12))
        bend = float(np.degrees(np.arccos(np.clip(np.dot(unit(shoulder - elbow), unit(wrist - elbow)), -1.0, 1.0))))
        surface_tri = np.asarray(palms[side]["triangles"])[np.asarray(palms[side]["surface_triangle_indices"])]
        surface = np.asarray(palms[side]["points"])[np.unique(surface_tri.reshape(-1))]
        surface_W = pwb + (ee.translation[None, :] + (surface - EE_OFFSETS[side][None, :]) @ ee.rotation.T) @ Rwb.T
        relz = surface_W[:, 2] - patch_W[2]
        target_W = np.asarray(target[f"{side}_target_world"])
        points[side] = patch_W
        extension.append(rho); bends.append(bend)
        result[side] = {"palm_xyz_W": patch_W, "normal_W": patch_R[:, 0], "distal_W": patch_R[:, 2], "palm_normal_error_deg": angle_deg(patch_R[:, 0], DESIRED_NORMAL), "distal_error_deg": angle_deg(patch_R[:, 2], DESIRED_DISTAL), "target_xyz_W": target_W, "position_error_m": float(np.linalg.norm(patch_W - target_W)), "hands_in_front": bool(np.dot(patch_W - pwb, pelvis_forward) > 0.0), "shoulder_xyz_W": shoulder, "elbow_xyz_W": elbow, "wrist_xyz_W": wrist, "shoulder_to_elbow_W": se, "elbow_to_wrist_W": ew, "shoulder_to_palm_W": sp, "F_forward": float(np.dot(sp, pelvis_forward) / max(np.linalg.norm(sp), 1e-12)), "rho_extend": rho, "elbow_bend_angle_deg": bend, "wrist_normal_error_deg": angle_deg(patch_R[:, 0], DESIRED_NORMAL), "wrist_distal_error_deg": angle_deg(patch_R[:, 2], DESIRED_DISTAL), "palm_surface_relative_z_min_m": float(relz.min()), "palm_surface_relative_z_max_m": float(relz.max()), "palm_surface_top_z_W": float(patch_W[2] + relz.max())}
    mirror_left = np.asarray([points["right"][0], -points["right"][1], points["right"][2]])
    max_normal = max(result[s]["palm_normal_error_deg"] for s in ("left", "right")); max_distal = max(result[s]["distal_error_deg"] for s in ("left", "right"))
    limits = bool(result["finite"] and np.all(q >= model.lowerPositionLimit) and np.all(q <= model.upperPositionLimit))
    margin = float(np.min(np.minimum(q - model.lowerPositionLimit, model.upperPositionLimit - q))) if result["finite"] else -np.inf
    collisions = search.collision_pairs(solver, q) if result["finite"] else []
    y_mid = abs(float((points["left"][1] + points["right"][1]) / 2.0)); xyz_mirror = float(np.linalg.norm(points["left"] - mirror_left))
    semantic = bool(result["finite"] and limits and not collisions and max_normal <= 10.0 and max_distal <= 10.0 and all(result[s]["hands_in_front"] for s in ("left", "right")) and y_mid <= 0.03 and xyz_mirror <= 0.04)
    result.update({"joint_limits_pass": limits, "joint_limit_margin_min_rad": margin, "self_collision": bool(collisions), "self_collision_pairs": collisions, "max_normal_error_deg": max_normal, "max_distal_error_deg": max_distal, "hand_separation_m": float(np.linalg.norm(points["left"] - points["right"])), "hand_y_separation_m": abs(float(points["left"][1] - points["right"][1])), "hand_y_midpoint_abs_m": y_mid, "hand_xyz_mirror_error_m": xyz_mirror, "q_mirror_error_l2_rad": float(np.linalg.norm(q[:7] - MIRROR_SIGNS * q[7:])), "mean_F_forward": float(np.mean([result[s]["F_forward"] for s in ("left", "right")])), "mean_rho_extend": float(np.mean(extension)), "min_rho_extend": float(np.min(extension)), "max_rho_extend": float(np.max(extension)), "elbow_bend_angle_mean_deg": float(np.mean(bends)), "natural_penalty": float(np.linalg.norm(q) + sum(max(0.0, value - 0.93) * 25.0 for value in extension)), "static_semantics_pass": semantic, "top_edge_risk": bool(any(result[s]["palm_surface_top_z_W"] > BOX_DIMS[2] for s in ("left", "right")))})
    return result


def draw_box(ax, rear_x, view):
    length, width, height = BOX_DIMS; x0, x1 = rear_x, rear_x + length; y0, y1 = -width / 2, width / 2; z0, z1 = 0, height
    vertices = np.asarray([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    edges = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
    if view == "side":
        for i, j in edges: ax.plot(vertices[[i, j], 0], vertices[[i, j], 2], color="#5279a8", alpha=.35)
        ax.axhline(CONTACT_Z, color="#d99b12", linestyle="--"); ax.set_xlabel("world x (m)"); ax.set_ylabel("world z (m)")
    elif view == "rear":
        for i, j in edges: ax.plot(vertices[[i, j], 1], vertices[[i, j], 2], color="#5279a8", alpha=.35)
        ax.axhline(CONTACT_Z, color="#d99b12", linestyle="--"); ax.set_xlabel("world y (m)"); ax.set_ylabel("world z (m)")
    else:
        for i, j in edges: ax.plot(vertices[[i, j], 0], vertices[[i, j], 1], color="#5279a8", alpha=.35)
        ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)")
    ax.set_title(f"ghost box {length:.2f}x{width:.2f}x{height:.2f}; rear x={rear_x:+.3f}"); ax.grid(alpha=.18)


def _project(point, view, rear_x, width=760, height=560):
    point = np.asarray(point, dtype=float)
    if view == "side": u, v, lo, hi = point[0], point[2], (rear_x - .30, rear_x + 1.50), (0.0, 1.10)
    elif view == "rear": u, v, lo, hi = point[1], point[2], (-.55, .55), (0.0, 1.10)
    elif view == "front": u, v, lo, hi = point[0], point[1], (rear_x - .30, rear_x + 1.50), (-.55, .55)
    else: u, v = point[0] + .32 * point[1], point[2] - .22 * point[1]; lo, hi = (rear_x - .50, rear_x + 1.70), (-.20, 1.20)
    px = int(60 + (u - lo[0]) / (lo[1] - lo[0]) * (width - 90))
    py = int(30 + (hi[1] - v) / (hi[1] - hi[0]) * (height - 75))
    return px, py


def _draw_box_cv(image, rear_x, view):
    import cv2
    length, width, height = BOX_DIMS; x0, x1 = rear_x, rear_x + length; y0, y1 = -width / 2, width / 2; z0, z1 = 0.0, height
    vertices = np.asarray([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    edges = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
    for i, j in edges: cv2.line(image, _project(vertices[i], view, rear_x), _project(vertices[j], view, rear_x), (150, 145, 90), 2, cv2.LINE_AA)
    if view in ("side", "rear"): cv2.line(image, _project(np.asarray([rear_x, 0, CONTACT_Z]), view, rear_x), _project(np.asarray([rear_x + length, 0, CONTACT_Z]), view, rear_x), (30, 165, 215), 2, cv2.LINE_AA)
    cv2.line(image, _project(np.asarray([rear_x, y0, z0]), view, rear_x), _project(np.asarray([rear_x, y1, z0]), view, rear_x), (20, 180, 240), 4, cv2.LINE_AA)


def plot_candidate(row, palms, path, view):
    import cv2
    width, height = 760, 560; image = np.full((height, width, 3), 248, dtype=np.uint8); rear_x = float(np.mean([row["left"]["target_xyz_W"][0], row["right"]["target_xyz_W"][0]])); _draw_box_cv(image, rear_x, view)
    colors = {"left": (75, 70, 205), "right": (190, 105, 35)}
    for side in ("left", "right"):
        item = row[side]
        for a, b in (("shoulder_xyz_W", "elbow_xyz_W"), ("elbow_xyz_W", "wrist_xyz_W"), ("wrist_xyz_W", "palm_xyz_W")):
            cv2.line(image, _project(item[a], view, rear_x), _project(item[b], view, rear_x), colors[side], 4, cv2.LINE_AA)
        cv2.circle(image, _project(item["palm_xyz_W"], view, rear_x), 8, colors[side], -1, cv2.LINE_AA)
        cv2.putText(image, f"{side} palm", tuple(np.asarray(_project(item["palm_xyz_W"], view, rear_x)) + (8, -8)), cv2.FONT_HERSHEY_SIMPLEX, .50, colors[side], 1, cv2.LINE_AA)
    cv2.putText(image, f"{row['candidate_id']}  zc={CONTACT_Z:.2f}  rear={rear_x:+.3f}", (18, 24), cv2.FONT_HERSHEY_SIMPLEX, .60, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(image, f"normal={row['max_normal_error_deg']:.1f}deg distal={row['max_distal_error_deg']:.1f}deg F={row['mean_F_forward']:.3f} rho={row['mean_rho_extend']:.3f}", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, .46, (25, 25, 25), 1, cv2.LINE_AA)
    if view in ("side", "front"): cv2.arrowedLine(image, _project(np.asarray([rear_x + .05, 0, .12]), view, rear_x), _project(np.asarray([rear_x + .45, 0, .12]), view, rear_x), (35, 35, 35), 2, cv2.LINE_AA, tipLength=.2); cv2.putText(image, "+x_B", _project(np.asarray([rear_x + .48, 0, .12]), view, rear_x), cv2.FONT_HERSHEY_SIMPLEX, .48, (35, 35, 35), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), image)


def contact_geometry_png(path):
    import cv2
    image = np.full((560, 2280, 3), 248, dtype=np.uint8)
    for index, view in enumerate(("side", "rear", "3d")):
        panel = image[:, index * 760:(index + 1) * 760]; _draw_box_cv(panel, -.70, view)
        if view == "side":
            cv2.circle(panel, _project(np.asarray([-.70, 0, CONTACT_Z]), view, -.70), 9, (25, 35, 220), -1); cv2.arrowedLine(panel, _project(np.asarray([-.55, 0, .12]), view, -.70), _project(np.asarray([-.10, 0, .12]), view, -.70), (35, 35, 35), 3, cv2.LINE_AA, tipLength=.18); label = "SIDE: rear x=-0.70, z=0.75"
        elif view == "rear":
            for y, color in ((.18, (75, 70, 205)), (-.18, (190, 105, 35))): cv2.circle(panel, _project(np.asarray([-.70, y, CONTACT_Z]), view, -.70), 9, color, -1)
            label = "REAR: L/R y=+/-0.18, z=0.75"
        else:
            for y, color in ((.18, (75, 70, 205)), (-.18, (190, 105, 35))): cv2.circle(panel, _project(np.asarray([-.70, y, CONTACT_Z]), view, -.70), 9, color, -1)
            label = "3D: rear face + contact anchors"
        cv2.putText(panel, label, (18, 24), cv2.FONT_HERSHEY_SIMPLEX, .56, (25, 25, 25), 1, cv2.LINE_AA); cv2.putText(panel, "box 1.40 x 0.70 x 0.80 | top z=0.80 | +x push", (18, 49), cv2.FONT_HERSHEY_SIMPLEX, .44, (25, 25, 25), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), image)


def make_static_grid(rows, output):
    import cv2
    images = []
    for row in rows: images.extend([cv2.imread(str(row["static_images"]["side"])), cv2.imread(str(row["static_images"]["rear"]))])
    height = max(image.shape[0] for image in images); width = max(image.shape[1] for image in images); canvas = np.zeros((height * 2, width * len(rows), 3), dtype=np.uint8)
    for index, image in enumerate(images):
        r, c = divmod(index, len(rows)); canvas[r * height:(r + 1) * height, c * width:(c + 1) * width] = cv2.resize(image, (width, height))
    output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), canvas)


def repeat_png_video(image_path, output, seconds=4.0):
    import cv2
    image = cv2.imread(str(image_path)); height, width = image.shape[:2]; output.parent.mkdir(parents=True, exist_ok=True); writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    for _ in range(int(seconds * 30)): writer.write(image)
    writer.release()


def parse_value(value):
    try: return json.loads(value)
    except Exception:
        try: return ast.literal_eval(value)
        except Exception:
            try: return float(value)
            except Exception: return value


def read_csv(path):
    with path.open(newline="") as stream: return [{key: parse_value(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def dynamic_metrics(csv_path, q, candidate_id, q0=None):
    rows = read_csv(csv_path); walk = [row for row in rows if row.get("phase") == "WALK"]
    if not walk: raise RuntimeError(f"WALK_PHASE_MISSING:{csv_path}")
    dx = float(walk[-1]["root_x_m"]) - float(walk[0]["root_x_m"]); dy = float(walk[-1]["root_y_m"]) - float(walk[0]["root_y_m"]); dpsi = wrap(float(walk[-1]["root_yaw_rad"]) - float(walk[0]["root_yaw_rad"]))
    vx = np.asarray([float(row["root_vx_world_mps"]) for row in walk]); vy = np.asarray([float(row["root_vy_world_mps"]) for row in walk]); wz = np.asarray([float(row["root_yaw_rate_rps"]) for row in walk]); qerr = np.abs(np.asarray([row["upper_joint_error_14d"] for row in walk], dtype=np.float64))
    rbox = .5 * math.sqrt(BOX_DIMS[0] ** 2 + BOX_DIMS[1] ** 2); dyaw = 2 * rbox * math.sin(abs(dpsi) / 2); eline = abs(dy) + dyaw
    palm = {}; normals = []; distals = []; zall = []
    for side in ("left", "right"):
        normal = np.asarray([float(row["physical_palm"][side]["normal_error_deg"]) for row in walk]); distal = np.asarray([float(row["physical_palm"][side]["distal_error_deg"]) for row in walk]); z = np.asarray([float(row["physical_palm"][side]["xyz_W"][2]) for row in walk])
        palm[side] = {"normal_median_deg": float(np.median(normal)), "normal_worst_deg": float(normal.max()), "distal_median_deg": float(np.median(distal)), "distal_worst_deg": float(distal.max()), "z_median_m": float(np.median(z)), "z_min_m": float(z.min()), "z_max_m": float(z.max())}; normals.extend(normal); distals.extend(distal); zall.append(z)
    zall = np.asarray(zall).T; nonfoot = [float(row.get("nonfoot_contact_force_max_N", 0.0)) for row in rows]; root_z = np.asarray([float(row["root_z_m"]) for row in rows]); roll = np.asarray([float(row["root_roll_rad"]) for row in rows]); pitch = np.asarray([float(row["root_pitch_rad"]) for row in rows])
    fall = bool(not all(bool(row.get("finite", True)) for row in rows) or root_z.min() < .45 or np.abs(roll).max() > 1.0 or np.abs(pitch).max() > 1.0)
    result = {"candidate_id": candidate_id, "q_14d": np.asarray(q), "walk_window_s": [float(walk[0]["time_s"]), float(walk[-1]["time_s"])], "delta_x_m": dx, "delta_y_m": dy, "delta_psi_rad": dpsi, "E_vx": float(np.mean(np.abs(vx - .3))), "E_vy": float(np.mean(np.abs(vy))), "E_wz": float(np.mean(np.abs(wz))), "E_root": float(np.mean(np.sqrt((vx - .3) ** 2 + vy ** 2 + wz ** 2))), "E_q_MAE": float(qerr.mean()), "E_q_P95": float(np.percentile(qerr, 95)), "E_q_max": float(qerr.max()), "r_box_m": rbox, "d_yaw_m": dyaw, "e_push_line_m": eline, "palm_hold_Ez_m": float(np.mean(np.abs(zall - CONTACT_Z))), "palm_hold_Ddrop_m": float(np.maximum(0, CONTACT_Z - zall).max()), "palm_hold_Dup_m": float(np.maximum(0, zall - CONTACT_Z).max()), "palm": palm, "dynamic_normal_median_deg": float(np.median(normals)), "dynamic_normal_worst_deg": float(np.max(normals)), "dynamic_distal_median_deg": float(np.median(distals)), "dynamic_distal_worst_deg": float(np.max(distals)), "max_nonfoot_contact_force_N": max(nonfoot, default=0.0), "unexpected_nonfoot_contact": bool(max(nonfoot, default=0.0) > 5.0), "fall": fall, "status_from_telemetry": "FALL" if fall else "COMPLETE"}
    if q0 is not None:
        result["R_x"] = dx / q0["delta_x_m"]; result["R_upper"] = result["E_q_MAE"] / q0["E_q_MAE"]; result["R_root"] = result["E_root"] / q0["E_root"]; result["R_line"] = eline / q0["e_push_line_m"]
    return result


def run_child(args, row, run_root, video_root):
    case = row["candidate_id"]; qpath = run_root / "candidate_q" / f"{case}.json"; write_json(qpath, {"stage": "CP2C_HIGH_CONTACT_FORWARD_REACH", "candidate_id": case, "upper_q_14d": row["q_14d"], "q_14d": row["q_14d"]})
    child_run = run_root / "dynamic" / case; child_video = video_root / case; child_run.mkdir(parents=True, exist_ok=True); child_video.mkdir(parents=True, exist_ok=True)
    rear_x = float(np.mean([row["left"]["palm_xyz_W"][0], row["right"]["palm_xyz_W"][0]])); log_path = child_run / "runner.log"
    command = [str(args.isaac_python), str(REPO / "scripts/cp2b_matched_locomotion_ablation.py"), "--recovery", "--recovery-case", case, "--upper-q-json", str(qpath), "--run-root", str(child_run), "--video-root", str(child_video), "--cp2c-ghost-box", "--cp2c-contact-z", str(CONTACT_Z), "--cp2c-box-dims", *map(str, BOX_DIMS), "--cp2c-rear-x", str(rear_x)]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT); deadline = time.time() + args.dynamic_timeout_s
        while process.poll() is None and time.time() < deadline: time.sleep(2)
        if process.poll() is None:
            process.terminate()
            try: process.wait(timeout=20)
            except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=20)
    csv_path = child_run / f"{case}.csv"
    if not csv_path.exists(): raise RuntimeError(f"DYNAMIC_CSV_MISSING:{case}; see {log_path}")
    return csv_path


def comparison_grid(items, output):
    import cv2
    captures = [(label, cv2.VideoCapture(str(path)), text) for label, path, text in items if path.exists()]
    if not captures: return None
    width, height, fps = 640, 480, 40; frame_count = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for _, cap, _ in captures); output.parent.mkdir(parents=True, exist_ok=True); writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 2, height * 2))
    for frame_no in range(max(1, frame_count)):
        canvas = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)
        for slot, (label, cap, text) in enumerate(captures):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no); ok, image = cap.read(); image = image if ok else np.zeros((height, width, 3), dtype=np.uint8); image = cv2.resize(image, (width, height)); cv2.rectangle(image, (0, 0), (width, 66), (0, 0, 0), -1); cv2.putText(image, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .60, (255, 255, 255), 1, cv2.LINE_AA); cv2.putText(image, text[:78], (10, 46), cv2.FONT_HERSHEY_SIMPLEX, .43, (230, 230, 230), 1, cv2.LINE_AA); x, y = (slot % 2) * width, (slot // 2) * height; canvas[y:y + height, x:x + width] = image
        writer.write(canvas)
    writer.release()
    for _, cap, _ in captures: cap.release()
    return output


def run(args):
    if sha256(ONNX) != ONNX_SHA256: raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")
    if not MOTION.exists(): raise RuntimeError(f"MOTION_ASSET_MISSING:{MOTION}")
    run_root, video_root = args.run_root.resolve(), args.video_root.resolve(); run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2b_front_reach_flipped_palm_search as search
    import cp2b_physical_palm_frame_calibration as calibration
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    _, meshes = calibration.load_meshes(); palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}; patches = search.make_patches(palms)
    settled = json.loads(POSE_JSON.read_text()); T = np.asarray(settled["settled_pelvis_T_WB"]); pose = {"position_W": T[:3, 3], "rotation_W": T[:3, :3]}
    solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config={"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)})
    seeds = [("official_q0_zero_upper", np.zeros(14), "CP2B4_Q0_REFERENCE q0 definition")]
    for index, item in enumerate(motion_seeds(), 1): seeds.append((f"motion_natural_seed_{index}", item["q"], {"motion_asset": str(MOTION), "clip": item["clip"], "frame": item["frame"], "frame_count": item["frame_count"]}))
    rows = []
    for x_b in CP2C_X_B:
        target = search.make_target(x_b, SEPARATION, CONTACT_Z, pose, patches); solved = []
        for seed_name, seed, source in seeds:
            q, meta = cp3.raw_solve(solver, target["left_target_T_B"], target["right_target_T_B"], seed); item = static_fk(search, solver, q, patches, pose, palms, target); item.update({"candidate_id": f"CP2C_XB{x_b:.2f}".replace(".", "p"), "x_B_m": x_b, "half_separation_m": SEPARATION, "contact_z_m": CONTACT_Z, "seed_name": seed_name, "seed_source": source, "solver": meta, "target": target}); solved.append(item)
        solved.sort(key=lambda item: (not item["static_semantics_pass"], item["max_normal_error_deg"] + item["max_distal_error_deg"], max(abs(item[s]["palm_xyz_W"][2] - CONTACT_Z) for s in ("left", "right")), -item["mean_F_forward"], item["natural_penalty"], item["q_mirror_error_l2_rad"])); rows.append(solved[0])
    geometry_png = run_root / "static" / "contact_geometry.png"; contact_geometry_png(geometry_png)
    for row in rows:
        images = {}
        for view in ("side", "rear", "front"):
            actual_view = "side" if view == "front" else view; path = run_root / "static" / f"{row['candidate_id']}_{view}.png"; plot_candidate(row, palms, path, actual_view); images[view] = path
        row["static_images"] = images
    grid_png = run_root / "static" / "static_candidates_grid.png"; make_static_grid(rows, grid_png); grid_mp4 = video_root / "static_candidates_grid.mp4"; repeat_png_video(grid_png, grid_mp4)
    write_json(run_root / "static_candidates.json", {"stage": "CP2C_HIGH_CONTACT_FORWARD_REACH", "official_commit": OFFICIAL_COMMIT, "onnx": str(ONNX), "onnx_sha256": ONNX_SHA256, "motion_asset_for_natural_seeds": str(MOTION), "contact_geometry_png": geometry_png, "contact_geometry": {"box_dims_m": BOX_DIMS, "rear_face_local_x_m": -BOX_DIMS[0] / 2, "contact_z_m": CONTACT_Z, "half_separation_m": SEPARATION, "anchor": "calibrated physical-palm p_palm_local"}, "seeds": seeds, "candidates": rows})
    if args.static_only:
        result = {"stage": "CP2C_HIGH_CONTACT_FORWARD_REACH", "run_root": run_root, "video_root": video_root, "contact_geometry_png": geometry_png, "static_candidates": rows, "static_grid_png": grid_png, "static_grid_mp4": grid_mp4, "dynamic_started": False, "physical_box_used": False, "training_started": False, "CP2C_STATUS": "STATIC_READY_FOR_USER_REVIEW"}
        write_json(run_root / "cp2c_static_only_result.json", result)
        return result
    selected = [row for row in rows if row["static_semantics_pass"]][:2] or rows[:2]; selected.sort(key=lambda row: (max(row["max_normal_error_deg"], row["max_distal_error_deg"]), -row["mean_F_forward"], row["natural_penalty"]))
    q0 = dynamic_metrics(Q0_CSV, np.zeros(14), "Q0_REFERENCE"); dynamics = []
    for row in selected:
        csv_path = run_child(args, row, run_root, video_root); metrics = dynamic_metrics(csv_path, row["q_14d"], row["candidate_id"], q0=q0); metrics["run_csv"] = csv_path; metrics["overview_video"] = video_root / row["candidate_id"] / f"{row['candidate_id']}_overview.mp4"; metrics["side_video"] = video_root / row["candidate_id"] / f"{row['candidate_id']}_side.mp4"; metrics["provisional_gate"] = {"no_fall": not metrics["fall"], "no_unexpected_nonfoot_contact": not metrics["unexpected_nonfoot_contact"], "R_x_ge_0p90": metrics["R_x"] >= .90, "R_root_le_1p25": metrics["R_root"] <= 1.25, "R_upper_le_2p0": metrics["R_upper"] <= 2.0, "R_line_le_1p25": metrics["R_line"] <= 1.25, "Ddrop_le_0p03": metrics["palm_hold_Ddrop_m"] <= .03, "physical_palm_reasonable": metrics["dynamic_normal_worst_deg"] <= 15 and metrics["dynamic_distal_worst_deg"] <= 15}; metrics["provisional_pass"] = all(metrics["provisional_gate"].values()); dynamics.append(metrics)
    items = [(m["candidate_id"], m["overview_video"], f"dx={m['delta_x_m']:.2f} Rx={m['R_x']:.2f} Rline={m['R_line']:.2f} Ddrop={m['palm_hold_Ddrop_m']:.3f}") for m in dynamics]; items.append(("Q0_REFERENCE", Q0_VIDEO / "CP2B4_Q0_REFERENCE_overview.mp4", f"dx={q0['delta_x_m']:.2f} Eroot={q0['E_root']:.3f} eline={q0['e_push_line_m']:.3f}")); comparison = comparison_grid(items, video_root / "comparison_grid.mp4")
    q0["reference_video_overview"] = Q0_VIDEO / "CP2B4_Q0_REFERENCE_overview.mp4"; q0["reference_video_side"] = Q0_VIDEO / "CP2B4_Q0_REFERENCE_side.mp4"
    result = {"stage": "CP2C_HIGH_CONTACT_FORWARD_REACH", "run_root": run_root, "video_root": video_root, "control_contract": {"official_frozen_onnx": str(ONNX), "root_command_m": .75, "command": [.3, 0, 0], "timeline_s": {"stand": 3, "upper_transition": 2, "walk": 4, "final_stand": 2}, "physical_box_used": False, "ghost_box_visual_only": True}, "contact_geometry": {"box_dims_m": BOX_DIMS, "rear_face_local_x_m": -.70, "contact_z_m": CONTACT_Z, "half_separation_m": SEPARATION, "anchor": "calibrated p_palm_local FK surface anchor"}, "palm_top_edge_geometry": {"box_top_z_m": BOX_DIMS[2], "per_candidate": [{"candidate_id": row["candidate_id"], "left_top_z_W_m": row["left"]["palm_surface_top_z_W"], "right_top_z_W_m": row["right"]["palm_surface_top_z_W"], "future_top_edge_risk": row["top_edge_risk"]} for row in rows]}, "static_candidates": rows, "selected_candidates": [row["candidate_id"] for row in selected], "static_grid_png": grid_png, "static_grid_mp4": grid_mp4, "q0_reference": q0, "dynamic": dynamics, "comparison_grid_mp4": comparison, "CP2C_STATUS": "HIGH_CONTACT_FORWARD_REACH_PROMISING" if any(m["provisional_pass"] for m in dynamics) else "HIGH_CONTACT_FORWARD_REACH_FAIL", "training_started": False, "physical_box_used": False}
    write_json(run_root / "cp2c_result.json", result); return result


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"); parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, default=RUNS / f"cp2c_high_contact_forward_reach_{stamp}"); parser.add_argument("--video-root", type=Path, default=VIDEOS / f"cp2c_high_contact_forward_reach_{stamp}"); parser.add_argument("--isaac-python", type=Path, default=ISAACLAB_PYTHON); parser.add_argument("--dynamic-timeout-s", type=float, default=900); parser.add_argument("--static-only", action="store_true"); args = parser.parse_args(); result = run(args); print(f"RUN_ROOT={result['run_root']}\nVIDEO_ROOT={result['video_root']}\nCP2C_STATUS={result['CP2C_STATUS']}\nPHYSICAL_BOX_USED=NO\nTRAINING_STARTED=NO", flush=True); return 0


if __name__ == "__main__": raise SystemExit(main())
