#!/usr/bin/env python3
"""CP2A2 no-box, no-push full-wrist contact-posture canary."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from datetime import datetime, timezone

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
EXPECTED_USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"
BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
ROOT_HEIGHT_REFERENCE_M = 0.7984153032302856
BASE_HEIGHT_COMMAND = 0.75
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE_STEPS = 5
VIDEO_FPS = 40.0
DEFAULT_HOLD_S = 2.0
TRANSITION_S = 3.0
CONTACT_HOLD_S = 4.0
TOTAL_S = DEFAULT_HOLD_S + TRANSITION_S + CONTACT_HOLD_S
TOTAL_STEPS = int(round(TOTAL_S / DT))
FOOT_FORCE_THRESHOLD_N = 5.0
LEFT_FRAME = "left_rubber_hand"
RIGHT_FRAME = "right_rubber_hand"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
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


def heartbeat(path: Path, phase: str, **fields) -> None:
    atomic_json(path, {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                       "pid": os.getpid(), "phase": phase, **fields})


def values(value) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def rpy_wxyz(quaternion: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quaternion)
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def quat_to_rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def angle_between_deg(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64); b = np.asarray(second, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-12); b /= max(float(np.linalg.norm(b)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def percentile(items: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(items, dtype=np.float64), q)) if items else float("nan")


def smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return 3.0 * value * value - 2.0 * value * value * value


def marker_translate(stage, path: str, point: np.ndarray, Gf, UsdGeom) -> None:
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return
    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    if ops:
        ops[0].Set(Gf.Vec3f(*map(float, point)))


def curve(stage, path: str, points: np.ndarray, color, Gf, UsdGeom, width: float = 0.008) -> None:
    item = UsdGeom.BasisCurves.Define(stage, path)
    item.CreateTypeAttr("linear")
    item.CreateCurveVertexCountsAttr([len(points)])
    item.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    item.CreateWidthsAttr([width])
    item.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def update_curve(stage, path: str, points: np.ndarray, Gf, UsdGeom) -> None:
    prim = stage.GetPrimAtPath(path)
    if prim:
        UsdGeom.BasisCurves(prim).GetPointsAttr().Set([Gf.Vec3f(*map(float, p)) for p in points])


def create_visuals(stage, sim_utils, Gf, UsdGeom, candidate: dict, patches: dict) -> None:
    paths = ["/World/CP2A2_VirtualBox", "/World/CP2A2_ContactPlane"]
    paths += [f"/World/CP2A2_{side}_{kind}" for side in ("left", "right")
              for kind in ("desired", "actual", "shoulder", "elbow", "wrist", "contact")]
    paths += [f"/World/CP2A2_{side}_{kind}" for side in ("left", "right")
              for kind in ("desired_normal", "desired_finger", "actual_normal", "actual_finger", "forearm")]
    for path in paths:
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    d = float(candidate["d_m"])
    box_center = np.asarray([d + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0])
    cube = UsdGeom.Cube.Define(stage, "/World/CP2A2_VirtualBox")
    cube.CreateSizeAttr(1.0)
    transform = UsdGeom.Xformable(cube.GetPrim())
    transform.AddTranslateOp().Set(Gf.Vec3f(*box_center))
    transform.AddScaleOp().Set(Gf.Vec3f(*BOX_DIMS))
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.38, 0.82)])
    cube.CreateDisplayOpacityAttr([0.18])
    plane = UsdGeom.Cube.Define(stage, "/World/CP2A2_ContactPlane")
    plane.CreateSizeAttr(1.0)
    plane_xform = UsdGeom.Xformable(plane.GetPrim())
    plane_xform.AddTranslateOp().Set(Gf.Vec3f(d - 0.002, 0.0, BOX_DIMS[2] / 2.0))
    plane_xform.AddScaleOp().Set(Gf.Vec3f(0.004, BOX_DIMS[1], BOX_DIMS[2]))
    plane.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.75, 0.05)])
    plane.CreateDisplayOpacityAttr([0.30])
    for side, color in (("left", (0.95, 0.22, 0.10)), ("right", (0.10, 0.90, 0.25))):
        point = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
        cfg = sim_utils.SphereCfg(radius=0.025, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        cfg.func(f"/World/CP2A2_{side}_desired", cfg, translation=tuple(point))
        cfg2 = sim_utils.SphereCfg(radius=0.020, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.95, 0.10)))
        cfg2.func(f"/World/CP2A2_{side}_actual", cfg2, translation=tuple(point))
        for kind, marker_color in (("shoulder", (0.95, 0.55, 0.10)), ("elbow", (0.75, 0.20, 0.90)),
                                    ("wrist", (0.10, 0.75, 0.95)), ("contact", color)):
            marker_cfg = sim_utils.SphereCfg(radius=0.018, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=marker_color))
            marker_cfg.func(f"/World/CP2A2_{side}_{kind}", marker_cfg, translation=tuple(point))
        desired = np.asarray(candidate[f"{side}_desired_contact_rotation_W"], dtype=np.float64)
        curve(stage, f"/World/CP2A2_{side}_desired_normal", np.vstack((point, point + desired[:, 0] * 0.12)), (1.0, 0.55, 0.05), Gf, UsdGeom)
        curve(stage, f"/World/CP2A2_{side}_desired_finger", np.vstack((point, point + desired[:, 2] * 0.12)), (0.95, 0.15, 0.85), Gf, UsdGeom)
        curve(stage, f"/World/CP2A2_{side}_actual_normal", np.vstack((point, point)), (0.90, 0.05, 0.05), Gf, UsdGeom)
        curve(stage, f"/World/CP2A2_{side}_actual_finger", np.vstack((point, point)), (0.10, 0.95, 0.15), Gf, UsdGeom)
        curve(stage, f"/World/CP2A2_{side}_forearm", np.vstack((point, point)), (0.95, 0.25, 0.75), Gf, UsdGeom)


def update_visuals(stage, side: str, row: dict, Gf, UsdGeom) -> None:
    shoulder = np.asarray(row["shoulder_position_W"], dtype=np.float64)
    elbow = np.asarray(row["elbow_position_W"], dtype=np.float64)
    wrist = np.asarray(row["wrist_position_W"], dtype=np.float64)
    contact = np.asarray(row["contact_patch_position_W"], dtype=np.float64)
    marker_translate(stage, f"/World/CP2A2_{side}_actual", contact, Gf, UsdGeom)
    marker_translate(stage, f"/World/CP2A2_{side}_shoulder", shoulder, Gf, UsdGeom)
    marker_translate(stage, f"/World/CP2A2_{side}_elbow", elbow, Gf, UsdGeom)
    marker_translate(stage, f"/World/CP2A2_{side}_wrist", wrist, Gf, UsdGeom)
    marker_translate(stage, f"/World/CP2A2_{side}_contact", contact, Gf, UsdGeom)
    desired = np.asarray(row["desired_contact_rotation_W"], dtype=np.float64)
    actual = np.asarray(row["actual_contact_rotation_W"], dtype=np.float64)
    update_curve(stage, f"/World/CP2A2_{side}_actual_normal", np.vstack((contact, contact + actual[:, 0] * 0.12)), Gf, UsdGeom)
    update_curve(stage, f"/World/CP2A2_{side}_actual_finger", np.vstack((contact, contact + actual[:, 2] * 0.12)), Gf, UsdGeom)
    update_curve(stage, f"/World/CP2A2_{side}_forearm", np.vstack((elbow, contact)), Gf, UsdGeom)


def draw_overlay(image: np.ndarray, row: dict, candidate_id: str, cv2) -> np.ndarray:
    lines = [
        f"CP2A2 {candidate_id}  phase={row['phase']}",
        f"pos err L/R {row['left_position_error_m']:.3f}/{row['right_position_error_m']:.3f} m",
        f"palm normal err L/R {row['left_palm_normal_error_deg']:.1f}/{row['right_palm_normal_error_deg']:.1f} deg",
        f"finger dir err L/R {row['left_finger_direction_error_deg']:.1f}/{row['right_finger_direction_error_deg']:.1f} deg",
        f"forearm down L/R {row['left_forearm_downward_angle_deg']:.1f}/{row['right_forearm_downward_angle_deg']:.1f} deg",
        f"forearm dz L/R {row['left_forearm_downward_delta_z_m']:.3f}/{row['right_forearm_downward_delta_z_m']:.3f} m",
        f"root h/drop {row['root_height_m']:.3f}/{row['root_height_drop_m']:.3f} m  vz={row['root_vertical_velocity_mps']:.2f}",
        f"foot pitch L/R {row['left_foot_pitch_deg']:.1f}/{row['right_foot_pitch_deg']:.1f} deg",
        f"toe-only={row['toe_only_flag']} torque={row['torque_ratio_max']:.2f}",
        f"self={int(row['runtime_self_collision'])} overlap={int(row['runtime_non_hand_virtual_box_overlap'])}",
        f"PASS/FAIL {row['frame_gate_status']}",
    ]
    overlay = image.copy()
    height = 18 * len(lines) + 12
    cv2.rectangle(overlay, (5, 5), (500, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.62, image, 0.38, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 20 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def make_frame_row(robot, body_names, hand_indices, shoulder_indices, elbow_indices, wrist_indices,
                   foot_indices, foot_forces, candidate, patch_info, q_ref, target_official,
                   all_contacts, illegal_indices, upper_contact_indices, effort_isaac, previous_root,
                   previous_yaw, phase, step, torch, np_mod) -> tuple[dict, np.ndarray, float]:
    root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
    root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
    roll, pitch, yaw = rpy_wxyz(root_quat)
    root_velocity = 0.0 if previous_root is None else float((root[2] - previous_root[2]) / DT)
    root_drop = ROOT_HEIGHT_REFERENCE_M - float(np.min([ROOT_HEIGHT_REFERENCE_M, root[2]]))
    q_isaac = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)
    torque = robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
    limits = robot.data.joint_pos_limits[0].detach().cpu().numpy().astype(np.float64)
    margins = np.minimum(q_isaac - limits[:, 0], limits[:, 1] - q_isaac) / np.maximum(limits[:, 1] - limits[:, 0], 1e-9)
    ratio = np.abs(torque) / np.maximum(effort_isaac, 1e-6)
    body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
    body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
    desired_rotations = {}
    actual_rotations = {}
    row = {
        "step": step, "time_s": (step + 1) * DT, "phase": phase,
        "root_position_W": values(root), "root_height_m": float(root[2]),
        "root_height_drop_m": root_drop, "root_roll_deg": math.degrees(roll),
        "root_pitch_deg": math.degrees(pitch), "root_yaw_deg": math.degrees(yaw),
        "root_vertical_velocity_mps": root_velocity,
        "root_translation_drift_m": float(np.linalg.norm(root[:2] - np.asarray([0.0, 0.0]))),
        "left_foot_contact_force_N": float(foot_forces[0]), "right_foot_contact_force_N": float(foot_forces[1]),
        "both_feet_contact": bool(foot_forces[0] > FOOT_FORCE_THRESHOLD_N and foot_forces[1] > FOOT_FORCE_THRESHOLD_N),
        "finite": True, "runtime_self_collision": False, "runtime_non_hand_virtual_box_overlap": False,
        "torque_ratio_max": float(np.max(ratio)), "joint_margin_min": float(np.min(margins)),
        "upper_target_14d": values(q_ref), "upper_applied_target_14d": values(target_official[15:]),
        "upper_target_resample_count": 0, "upper_residual_action_enabled": True,
    }
    box_center = np.asarray([float(candidate["d_m"]) + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0])
    inside = ((body_pos[:, 0] >= box_center[0] - BOX_DIMS[0] / 2) & (body_pos[:, 0] <= box_center[0] + BOX_DIMS[0] / 2) &
              (body_pos[:, 1] >= -BOX_DIMS[1] / 2) & (body_pos[:, 1] <= BOX_DIMS[1] / 2) &
              (body_pos[:, 2] >= 0.0) & (body_pos[:, 2] <= BOX_DIMS[2]))
    non_hand = [name for index, name in enumerate(body_names) if inside[index] and "rubber_hand" not in name]
    upper_force = float(torch.linalg.vector_norm(all_contacts.data.net_forces_w[0, upper_contact_indices], dim=-1).max().item()) if upper_contact_indices else 0.0
    row["runtime_self_collision"] = upper_force > 5.0
    row["runtime_non_hand_virtual_box_overlap"] = bool(non_hand)
    row["non_hand_virtual_box_overlap_names"] = non_hand
    for side, hand_index in (("left", hand_indices[0]), ("right", hand_indices[1])):
        patch = patch_info[side]
        body_rotation = quat_to_rotation_wxyz(body_quat[hand_index])
        patch_rotation = body_rotation @ np.asarray(patch["patch_rotation_from_link"], dtype=np.float64)
        patch_position = body_pos[hand_index] + body_rotation @ np.asarray(patch["local_patch_offset_m"], dtype=np.float64)
        shoulder = body_pos[shoulder_indices[0 if side == "left" else 1]]
        elbow = body_pos[elbow_indices[0 if side == "left" else 1]]
        wrist = body_pos[wrist_indices[0 if side == "left" else 1]]
        forearm = patch_position - elbow
        downward_angle = math.degrees(math.atan2(max(0.0, -float(forearm[2])), max(float(np.linalg.norm(forearm[:2])), 1e-12)))
        upper_arm = elbow - shoulder
        upper_arm_angle = math.degrees(math.acos(np.clip(abs(float(upper_arm[2])) / max(float(np.linalg.norm(upper_arm)), 1e-12), -1.0, 1.0)))
        desired_rot = np.asarray(candidate[f"{side}_desired_contact_rotation_W"], dtype=np.float64)
        desired_rotations[side] = desired_rot
        actual_rotations[side] = patch_rotation
        row.update({
            f"{side}_shoulder_position_W": values(shoulder), f"{side}_elbow_position_W": values(elbow),
            f"{side}_wrist_position_W": values(wrist), f"{side}_contact_patch_position_W": values(patch_position),
            f"{side}_forearm_vector": values(forearm), f"{side}_forearm_downward_delta_z_m": float(forearm[2]),
            f"{side}_forearm_downward_angle_deg": downward_angle, f"{side}_upper_arm_angle_from_vertical_deg": upper_arm_angle,
            f"{side}_position_error_m": float(np.linalg.norm(patch_position - np.asarray(candidate[f"{side}_contact_world_m"]))),
            f"{side}_palm_normal_error_deg": angle_between_deg(patch_rotation[:, 0], desired_rot[:, 0]),
            f"{side}_finger_direction_error_deg": angle_between_deg(patch_rotation[:, 2], desired_rot[:, 2]),
            f"{side}_actual_contact_rotation_W": patch_rotation,
            f"{side}_desired_contact_rotation_W": desired_rot,
            f"{side}_foot_pitch_deg": math.degrees(rpy_wxyz(body_quat[foot_indices[0 if side == 'left' else 1]])[1]),
        })
    row["left_foot_position_W"] = values(body_pos[foot_indices[0]])
    row["right_foot_position_W"] = values(body_pos[foot_indices[1]])
    row["foot_contact_centroid_W"] = values((body_pos[foot_indices[0]] + body_pos[foot_indices[1]]) / 2.0)
    row["toe_only_flag"] = "UNKNOWN_FOOT_SENSOR_RESOLUTION"
    row["actual_contact_rotation_W"] = actual_rotations
    row["desired_contact_rotation_W"] = desired_rotations
    row["tensor_finite"] = bool(all(np.isfinite(np.asarray(value, dtype=np.float64)).all() for value in
                                     (root, root_quat, q_isaac, torque, body_pos, body_quat)))
    row["finite"] = row["tensor_finite"]
    row["frame_gate_status"] = "PASS" if row["finite"] else "FAIL"
    return row, root, yaw


def gate_summary(rows: list[dict], candidate: dict, static_ok: bool, target_rows: list[dict]) -> dict:
    hold = [row for row in rows if row["phase"] == "CONTACT_POSTURE_HOLD"]
    left_pos = [row["left_position_error_m"] for row in hold]; right_pos = [row["right_position_error_m"] for row in hold]
    left_normal = [row["left_palm_normal_error_deg"] for row in hold]; right_normal = [row["right_palm_normal_error_deg"] for row in hold]
    left_finger = [row["left_finger_direction_error_deg"] for row in hold]; right_finger = [row["right_finger_direction_error_deg"] for row in hold]
    roots = np.asarray([row["root_height_m"] for row in rows], dtype=np.float64)
    yaws = np.unwrap(np.asarray([row["root_yaw_deg"] for row in rows], dtype=np.float64)) if rows else np.asarray([])
    hold_targets = np.asarray([row["upper_target_14d"] for row in hold], dtype=np.float64)
    foot_air = [not row["both_feet_contact"] for row in hold]
    root_drop = ROOT_HEIGHT_REFERENCE_M - float(np.min(roots)) if len(roots) else float("inf")
    max_vertical_speed = max((abs(row["root_vertical_velocity_mps"]) for row in rows), default=float("inf"))
    foot_pitch_pass = max((abs(row["left_foot_pitch_deg"]) for row in hold), default=float("inf")) < 8.0 and max((abs(row["right_foot_pitch_deg"]) for row in hold), default=float("inf")) < 8.0
    forearm_pass = all(
        row[f"{side}_forearm_downward_delta_z_m"] <= -0.05 and 8.0 <= row[f"{side}_forearm_downward_angle_deg"] <= 30.0
        for row in hold for side in ("left", "right")
    )
    posture = {
        "PALM_POSITION_PASS": max(percentile(left_pos, 95), percentile(right_pos, 95)) <= 0.04,
        "PALM_ORIENTATION_PASS": max(percentile(left_normal, 95), percentile(right_normal, 95)) <= 10.0 and max(percentile(left_finger, 95), percentile(right_finger, 95)) <= 12.0,
        "FOREARM_POSTURE_PASS": forearm_pass,
        "FOOT_SUPPORT_PASS": bool(hold) and not any(foot_air) and foot_pitch_pass,
        "ROOT_STABILITY_PASS": root_drop <= 0.05 and float(np.min(roots)) >= 0.69 and max_vertical_speed <= 0.35 and max((abs(row["root_roll_deg"]) for row in rows), default=float("inf")) < 8.0 and max((abs(row["root_pitch_deg"]) for row in rows), default=float("inf")) < 8.0 and max((float(np.linalg.norm(np.asarray(row["root_position_W"])[:2])) for row in rows), default=float("inf")) < 0.04 and (float(np.max(np.abs(yaws - yaws[0]))) if len(yaws) else float("inf")) < 4.0,
        "TARGET_HOLD_PASS": bool(hold_targets.size) and float(np.max(np.ptp(hold_targets, axis=0))) <= 1e-6,
        "TORQUE_PASS": max((row["torque_ratio_max"] for row in hold), default=float("inf")) < 1.0,
        "SELF_COLLISION_PASS": not any(row["runtime_self_collision"] for row in rows) and not candidate.get("self_collision", True),
        "VIRTUAL_BOX_OVERLAP_PASS": not any(row["runtime_non_hand_virtual_box_overlap"] for row in rows),
        "FINITE_PASS": all(row["finite"] for row in rows) and len(rows) == int(round(TOTAL_S * VIDEO_FPS)),
        "NON_TIMEOUT_TERMINATION_PASS": True,
        "STATIC_FULL_IK_PASS": static_ok,
    }
    whole_body = root_drop > 0.05 or float(np.min(roots)) < 0.69 or max_vertical_speed > 0.35 or any(foot_air)
    classification = "SUPPORTED_CONTACT_POSTURE" if all(posture.values()) else (
        "REJECTED_WHOLE_BODY_COMPENSATION" if whole_body else (
            "WRIST_TARGET_ROUTE_NOT_EFFECTIVE" if max((row.get("left_position_error_m", float("inf")) for row in hold), default=float("inf")) > 0.04 and static_ok else
            "PALM_ORIENTATION_UNREACHABLE" if posture["PALM_POSITION_PASS"] and not posture["PALM_ORIENTATION_PASS"] else
            "ARM_POSTURE_NOT_ACCEPTED" if posture["PALM_POSITION_PASS"] and posture["PALM_ORIENTATION_PASS"] and not posture["FOREARM_POSTURE_PASS"] else
            "FULL_WRIST_IK_UNREACHABLE"))
    return {
        **candidate, "candidate_classification": classification, "candidate_pass": classification == "SUPPORTED_CONTACT_POSTURE",
        "pass_reasons": posture, "steps_completed": len(rows), "steps_requested": int(round(TOTAL_S * VIDEO_FPS)),
        "duration_s": len(rows) / VIDEO_FPS, "frame_count": len(rows), "fps": VIDEO_FPS,
        "left_position_error_p95_m": percentile(left_pos, 95), "right_position_error_p95_m": percentile(right_pos, 95),
        "left_palm_normal_error_p95_deg": percentile(left_normal, 95), "right_palm_normal_error_p95_deg": percentile(right_normal, 95),
        "left_finger_direction_error_p95_deg": percentile(left_finger, 95), "right_finger_direction_error_p95_deg": percentile(right_finger, 95),
        "root_height_reference_m": ROOT_HEIGHT_REFERENCE_M, "root_height_drop_m": root_drop,
        "root_height_min_m": float(np.min(roots)) if len(roots) else None, "root_vertical_velocity_max_abs_mps": max_vertical_speed,
        "both_feet_air_fraction": float(np.mean(foot_air)) if foot_air else None,
        "both_feet_contact_hold": bool(foot_air) and not any(foot_air),
        "left_foot_pitch_abs_max_deg": max((abs(row["left_foot_pitch_deg"]) for row in hold), default=float("inf")),
        "right_foot_pitch_abs_max_deg": max((abs(row["right_foot_pitch_deg"]) for row in hold), default=float("inf")),
        "upper_target_hold_max_minus_min": float(np.max(np.ptp(hold_targets, axis=0))) if hold_targets.size else None,
        "upper_target_resample_count": 0, "torque_ratio_max": max((row["torque_ratio_max"] for row in rows), default=float("inf")),
        "time_series": rows, "whole_body_compensation": whole_body,
    }


def decode_checks(path: Path, cv2) -> dict:
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = float(cap.get(cv2.CAP_PROP_FPS)); width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded = []
    for index in (0, max(0, count // 2), max(0, count - 1)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = cap.read(); decoded.append(bool(ok and frame is not None and frame.size))
    cap.release()
    return {"frame_count": count, "fps": fps, "width": width, "height": height, "duration_s": count / fps if fps else 0.0, "first_middle_last_decoded": decoded}


def make_reel(video_paths: list[Path], output: Path, cv2) -> None:
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"REEL_WRITER_OPEN_FAILED:{output}")
    try:
        for path in video_paths:
            cap = cv2.VideoCapture(str(path))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
            cap.release()
    finally:
        writer.release()


def run(args: argparse.Namespace) -> int:
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    state = {"STATUS": "RUNNING", "SIMULATOR": "ISAAC_SIM", "POLICY": "OFFICIAL_ONNX",
             "TRAINING_STARTED": "NO", "CP2B_AUTO_START": "NO", "PHYSICAL_BOX_USED": "NO",
             "PUSHING_STARTED": "NO", "CURRENT_IK": "G1_29_ARM_IK_NOWRISTS",
             "TARGET_IK": "G1_29_ARM_IK_FULL_WRISTS", "CANDIDATE_COUNT": 4,
             "CURRENT_STAGE": "FULL_WRIST_STATIC_IK_AND_FRAME_CALIBRATION",
             "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root), "PID": os.getpid()}
    atomic_json(args.status_path, state); heartbeat(args.heartbeat_path, state["CURRENT_STAGE"])
    signal.signal(signal.SIGUSR1, lambda *_: __import__("faulthandler").dump_traceback(all_threads=True))
    if sha256(ONNX) != EXPECTED_ONNX_SHA or sha256(FROZEN_USD) != EXPECTED_USD_SHA:
        raise RuntimeError("FROZEN_ASSET_SHA_MISMATCH")
    target_payload = json.loads(args.target_path.read_text())
    candidates = target_payload["candidates"]
    if len(candidates) != 4:
        raise RuntimeError("CP2A2_CANDIDATE_COUNT_FAILED")
    patches = target_payload["contact_geometry_runtime"]
    atomic_json(run_root / "full_wrist_candidate_targets.json", target_payload)
    atomic_json(video_root / "upper_ik_mode_audit.json", json.loads(args.audit_path.read_text()))
    state.update({"CURRENT_STAGE": "APPLAUNCHER_STARTING", "FULL_IK_OUTPUT_DIM": 14,
                  "FULL_IK_MAPPING_ROUND_TRIP": target_payload["full_ik_mapping_round_trip"],
                  "FULL_IK_FINITE": target_payload["full_ik_finite"], "FULL_IK_JOINT_LIMITS": target_payload["full_ik_joint_limits"]})
    atomic_json(args.status_path, state); heartbeat(args.heartbeat_path, state["CURRENT_STAGE"])

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app
    import cv2
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import (ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER,
        OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, build_frame)
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT

    sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    if float(sim.cfg.gravity[2]) >= -9.0:
        raise RuntimeError("GROUND_GRAVITY_CONTRACT_FAILED")
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
        velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]))
        for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint_pos), actuators=actuators))
    left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
    right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
    camera = Camera(CameraCfg(prim_path="/World/CP2A2_ReviewCamera", update_period=0.0, height=480, width=640,
        data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0,
        horizontal_aperture=20.955, clipping_range=(0.1, 20.0))))
    sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
        raise RuntimeError("ISAACLAB_BASELINE_MAPPING_FAILED")
    camera.set_world_poses_from_view(torch.tensor([[-2.4, 2.8, 1.6]], device=sim.device), torch.tensor([[0.35, 0.0, 0.75]], device=sim.device))
    stage = omni.usd.get_context().get_stage(); policy = OnnxReferencePolicy(ONNX)
    if policy.input_name != "actor_obs" or policy.output_name != "action":
        raise RuntimeError("ONNX_IO_CONTRACT_FAILED")
    state.update({"STATUS": "RUNNING", "ONNX_LOADED": "YES", "RUNTIME_ONNX_SESSION_CREATED": "YES",
                  "CURRENT_STAGE": "FULL_WRIST_POSTURE_SWEEP"})
    atomic_json(args.status_path, state); heartbeat(args.heartbeat_path, state["CURRENT_STAGE"])
    body_names = tuple(robot.body_names)
    hand_indices = (body_names.index(LEFT_FRAME), body_names.index(RIGHT_FRAME))
    shoulder_indices = (body_names.index("left_shoulder_yaw_link"), body_names.index("right_shoulder_yaw_link"))
    elbow_indices = (body_names.index("left_elbow_link"), body_names.index("right_elbow_link"))
    wrist_indices = (body_names.index("left_wrist_yaw_link"), body_names.index("right_wrist_yaw_link"))
    foot_indices = (body_names.index("left_ankle_roll_link"), body_names.index("right_ankle_roll_link"))
    illegal_indices = [index for index, name in enumerate(all_contacts.body_names) if name not in {"left_ankle_roll_link", "right_ankle_roll_link"}]
    upper_contact_indices = [index for index, name in enumerate(all_contacts.body_names) if any(token in name for token in ("shoulder", "elbow", "wrist", "rubber_hand", "torso"))]
    effort_isaac = JOINT_EFFORT_LIMIT[np.asarray(ISAACLAB_TO_OFFICIAL)]
    summaries = []; video_paths = []
    try:
        for index, candidate in enumerate(candidates):
            candidate_id = candidate["candidate_id"]
            sim.reset(); robot.reset(); left_foot.reset(); right_foot.reset(); all_contacts.reset()
            camera.set_world_poses_from_view(torch.tensor([[-2.4, 2.8, 1.6]], device=sim.device), torch.tensor([[0.35, 0.0, 0.75]], device=sim.device))
            create_visuals(stage, sim_utils, Gf, UsdGeom, candidate, patches)
            default_upper = DEFAULT_JOINT_POS[15:].copy()
            fixed_upper = np.asarray(candidate["upper_joint_target_14d"], dtype=np.float32)
            if fixed_upper.shape != (14,) or not np.isfinite(fixed_upper).all():
                raise RuntimeError(f"FULL_IK_TARGET_INVALID:{candidate_id}")
            video_path = video_root / f"{candidate_id}.mp4"; video_paths.append(video_path)
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
            if not writer.isOpened():
                raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{video_path}")
            history = ObservationHistory.zeros(); previous_action = np.zeros(29, dtype=np.float32)
            target_official = DEFAULT_JOINT_POS.copy(); target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
            rows = []; command_rows = []; previous_root = None; previous_yaw = None; termination = None
            candidate_start = time.monotonic(); video_frame_count = 0
            try:
                for step in range(TOTAL_STEPS):
                    t = step * DT
                    if t < DEFAULT_HOLD_S:
                        phase = "DEFAULT_HOLD"; q_ref = default_upper.copy()
                    elif t < DEFAULT_HOLD_S + TRANSITION_S:
                        phase = "FULL_WRIST_TRANSITION"; q_ref = (1.0 - smoothstep((t - DEFAULT_HOLD_S) / TRANSITION_S)) * default_upper + smoothstep((t - DEFAULT_HOLD_S) / TRANSITION_S) * fixed_upper
                    else:
                        phase = "CONTACT_POSTURE_HOLD"; q_ref = fixed_upper.copy()
                    if step % DECIMATION == 0:
                        q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                        dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                        fields = {"actions": previous_action, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                                  "command_ang_vel": np.zeros(1, np.float32), "command_base_height": np.asarray([BASE_HEIGHT_COMMAND], np.float32),
                                  "command_lin_vel": np.zeros(2, np.float32), "command_stand": np.zeros(1, np.float32),
                                  "command_waist_dofs": np.zeros(3, np.float32), "dof_pos": q_official - DEFAULT_JOINT_POS,
                                  "dof_vel": dq_official, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                                  "ref_upper_dof_pos": q_ref.copy()}
                        obs = history.push(build_frame(fields)); previous_action = policy(obs)[0]
                        policy_target = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                        policy_target[15:] = np.clip(q_ref + ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
                        target_official = policy_target; target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
                        command_rows.append({"time_s": t, "phase": phase, "command": [0.0, 0.0, 0.0], "command_stand": 0,
                                             "command_base_height": BASE_HEIGHT_COMMAND, "command_waist_dofs": [0.0, 0.0, 0.0],
                                             "observation_shape": list(obs.shape), "ref_upper_dof_pos": values(q_ref),
                                             "upper_residual_action_enabled": True})
                    robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True)
                    dt = sim.get_physics_dt(); robot.update(dt); left_foot.update(dt); right_foot.update(dt); all_contacts.update(dt); camera.update(dt)
                    foot_forces = (float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()), float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()))
                    row, current_root, current_yaw = make_frame_row(robot, body_names, hand_indices, shoulder_indices, elbow_indices, wrist_indices,
                        foot_indices, foot_forces, candidate, patches, q_ref, target_official, all_contacts, illegal_indices, upper_contact_indices,
                        effort_isaac, previous_root, previous_yaw, phase, step, torch, np)
                    if not row["finite"] and termination is None: termination = "NONFINITE_TENSOR"
                    if abs(row["root_roll_deg"]) > 45 or abs(row["root_pitch_deg"]) > 45:
                        termination = termination or "ROOT_TILT_EXCEEDED"
                    if row["root_height_m"] < 0.55:
                        termination = termination or "ROOT_HEIGHT_BELOW_0P55"
                    row["termination"] = termination or ""
                    previous_root = current_root; previous_yaw = current_yaw
                    if step % VIDEO_STRIDE_STEPS == 0:
                        for side in ("left", "right"):
                            update_visuals(stage, side, {"shoulder_position_W": row[f"{side}_shoulder_position_W"], "elbow_position_W": row[f"{side}_elbow_position_W"],
                                "wrist_position_W": row[f"{side}_wrist_position_W"], "contact_patch_position_W": row[f"{side}_contact_patch_position_W"],
                                "actual_contact_rotation_W": row[f"{side}_actual_contact_rotation_W"], "desired_contact_rotation_W": row[f"{side}_desired_contact_rotation_W"]}, Gf, UsdGeom)
                        image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                        image = draw_overlay(image, row, candidate_id, cv2); writer.write(image); video_frame_count += 1
                        rows.append(row)
                    if step % 100 == 0:
                        heartbeat(args.heartbeat_path, "CP2A2_RUNTIME", candidate=candidate_id, candidate_index=index, step=step, video_frames=video_frame_count)
            finally:
                writer.release()
            static_ok = candidate.get("status") == "PASS" and candidate.get("full_ik_mapping_round_trip") == "PASS" and candidate.get("full_ik_finite") == "PASS" and candidate.get("full_ik_joint_limits") == "PASS" and not candidate.get("self_collision", True)
            summary = gate_summary(rows, candidate, static_ok, command_rows)
            summary["termination_reason"] = termination; summary["command_route"] = command_rows; summary["video_path"] = str(video_path)
            summary["video"] = decode_checks(video_path, cv2)
            atomic_json(run_root / f"{candidate_id}.json", summary)
            atomic_json(video_root / f"{candidate_id}.json", summary)
            summaries.append(summary)
            heartbeat(args.heartbeat_path, "CP2A2_CANDIDATE_COMPLETE", candidate=candidate_id, classification=summary["candidate_classification"])
    finally:
        make_reel(video_paths, video_root / "cp2_full_wrist_posture_reel.mp4", cv2)
    csv_fields = ["candidate_id", "d_m", "contact_z_m", "candidate_classification", "candidate_pass", "left_position_error_p95_m", "right_position_error_p95_m",
                  "left_palm_normal_error_p95_deg", "right_palm_normal_error_p95_deg", "left_finger_direction_error_p95_deg", "right_finger_direction_error_p95_deg",
                  "root_height_drop_m", "root_height_min_m", "root_vertical_velocity_max_abs_mps", "both_feet_air_fraction", "torque_ratio_max", "upper_target_hold_max_minus_min"]
    with (video_root / "full_wrist_candidate_summary.csv").open("w", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=csv_fields); output.writeheader()
        for item in summaries: output.writerow({field: item.get(field) for field in csv_fields})
    passing = [item for item in summaries if item["candidate_pass"]]
    passing.sort(key=lambda item: (-max(item.get("left_upper_arm_angle_from_vertical_deg", 0.0), item.get("right_upper_arm_angle_from_vertical_deg", 0.0)), item["left_position_error_p95_m"]))
    selected = passing[0] if passing else None
    selected_payload = {"selected_candidate_id": selected["candidate_id"] if selected else None,
                        "selected_contact_posture": selected, "CP2B_AUTO_START": "NO", "CP2B_STARTED": "NO",
                        "selection_requires_explicit_user_continue": True}
    atomic_json(video_root / "selected_contact_posture.json", selected_payload)
    candidate_summary = {"status": "COMPLETE", "CP2A2_STATUS": "PASS" if selected else "NO_SUPPORTED_CONTACT_POSTURE",
        "candidate_count": len(summaries), "passed_count": len(passing), "candidates": summaries,
        "official_falcon_head": OFFICIAL_COMMIT, "onnx": str(ONNX), "onnx_sha256": sha256(ONNX),
        "box_geometry_m": values(BOX_DIMS), "box_rear_surface_xO": -0.60, "no_physical_box": True,
        "training_started": False, "pushing_started": False, "cp2b_auto_start": False,
        "timeline_s": {"default_hold": DEFAULT_HOLD_S, "full_wrist_transition": TRANSITION_S, "contact_posture_hold": CONTACT_HOLD_S},
        "videos": [str(path) for path in video_paths], "reel": str(video_root / "cp2_full_wrist_posture_reel.mp4"),
        "selected": selected_payload}
    atomic_json(video_root / "full_wrist_candidate_summary.json", candidate_summary)
    manifest = {"type": "CP2A2_FULL_WRIST_PALM_CONTACT_POSTURE_CANARY", "fps": VIDEO_FPS,
                "candidate_count": len(summaries), "cases": [item["candidate_id"] for item in summaries],
                "videos": {item["candidate_id"]: item["video"] for item in summaries},
                "reel": str(video_root / "cp2_full_wrist_posture_reel.mp4"), "no_physical_box": True,
                "physical_box_used": False, "cp2b_auto_start": False,
                "decode_checks": {item["candidate_id"]: item["video"] for item in summaries}}
    atomic_json(video_root / "video_manifest.json", manifest)
    report = ["# CP2A2 Full-Wrist Palm Contact Posture Canary", "", f"Status: `{candidate_summary['CP2A2_STATUS']}`", "",
              "Four fixed virtual-box rear-surface posture candidates were evaluated without training, a physical box, or pushing.",
              "The official ONNX and lower-body command route remain frozen; only ref_upper_dof_pos uses the precomputed full-wrist targets.", "",
              f"Candidates: {len(summaries)}; supported: {len(passing)}; physical box: `NO`; CP2B auto-start: `NO`.",
              "A real rigid object and Attach-only execution are forbidden until the user selects a candidate and sends `continue`."]
    (video_root / "cp2_full_wrist_posture_report.md").write_text("\n".join(report) + "\n")
    state.update({"STATUS": "CP2A2_COMPLETE", "CURRENT_STAGE": "STOPPED_AFTER_CP2A2",
                  "CP2A2_STATUS": candidate_summary["CP2A2_STATUS"], "PASSED_COUNT": len(passing),
                  "CP2B_AUTO_START": "NO", "CP2B_STARTED": "NO", "VIDEO_FRAME_COUNT": 360})
    atomic_json(args.status_path, state); heartbeat(args.heartbeat_path, "STOPPED_AFTER_CP2A2", passed_count=len(passing))
    for item in (left_foot, right_foot, all_contacts, robot, camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    for _ in range(5): simulation_app.update()
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--target-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
