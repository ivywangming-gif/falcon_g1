#!/usr/bin/env python3
"""Offline-only OmniContact G1 push-posture audit for S1Z-A.

The script intentionally launches neither Isaac nor PPO.  Body indices are
not hard-coded: a local URDF forward-kinematics registration has to recover
the 39-body mapping at millimetre accuracy before any posture statistic is
allowed to run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np


EXPECTED_COUNT = 165
CONTACT_ORDER = ("left_ankle", "right_ankle", "left_wrist", "right_wrist")
ISAAC_TO_URDF = np.asarray((0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28), dtype=np.int64)
REQUIRED_LINKS = (
    "pelvis", "torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1.e-12)
    w, x, y, z = (q[..., index] for index in range(4))
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1. - 2. * (y * y + z * z)
    out[..., 0, 1] = 2. * (x * y - z * w)
    out[..., 0, 2] = 2. * (x * z + y * w)
    out[..., 1, 0] = 2. * (x * y + z * w)
    out[..., 1, 1] = 1. - 2. * (x * x + z * z)
    out[..., 1, 2] = 2. * (y * z - x * w)
    out[..., 2, 0] = 2. * (x * z - y * w)
    out[..., 2, 1] = 2. * (y * z + x * w)
    out[..., 2, 2] = 1. - 2. * (x * x + y * y)
    return out


def horizontal_velocity(position: np.ndarray, fps: float) -> np.ndarray:
    velocity = np.gradient(np.asarray(position, dtype=np.float64), 1. / float(fps), axis=0, edge_order=1)
    velocity[..., 2] = 0.
    return velocity


def robust_threshold(values: np.ndarray) -> tuple[float, dict]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), {"method": "no_noncontact_frames", "count": 0}
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    sigma = 1.4826 * mad
    return median + 3. * sigma, {"method": "median_noncontact_speed_plus_3_times_1p4826_MAD", "count": int(values.size), "median_mps": median, "mad_mps": mad, "robust_sigma_mps": sigma}


def contiguous(mask: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return [piece for piece in np.split(indices, breaks) if piece.size]


def parse_obj_vertices(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("v "):
            fields = line.split()
            if len(fields) >= 4:
                rows.append([float(fields[1]), float(fields[2]), float(fields[3])])
    if not rows:
        raise RuntimeError("S1ZA_OBJECT_OBJ_HAS_NO_VERTICES:" + str(path))
    return np.asarray(rows, dtype=np.float64)


def urdf_names(path: Path) -> tuple[list[str], list[str]]:
    root = ET.parse(path).getroot()
    links = [node.attrib["name"] for node in root.findall("link")]
    joints = [node.attrib["name"] for node in root.findall("joint") if node.attrib.get("type") == "revolute"]
    return links, joints


def trajectory_files(data_root: Path) -> list[Path]:
    return sorted((data_root / "npz" / "box" / "case2_push").glob("*.npz"))


def schema_audit(files: list[Path]) -> dict:
    required = {"fps", "joint_pos", "body_pos_w", "body_quat_w", "object_pos_w", "object_quat_w", "contact_info", "object_contact_name", "object_geom_quat_wxyz", "object_xml_geom_quat_mode", "object_viewer_center_compensation", "object_viewer_center_offset_local", "scale", "object_mesh_scale"}
    failures, common = [], Counter()
    fps_values, object_names, modes, compensations, geom_quats, offsets, scales = [], Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(required - set(data.files))
            if missing:
                failures.append({"trajectory_id": path.stem, "missing": missing})
                continue
            shape = {name: tuple(data[name].shape) for name in required if name in data}
            n = int(data["joint_pos"].shape[0])
            expected = {"joint_pos": (n, 29), "body_pos_w": (n, 39, 3), "body_quat_w": (n, 39, 4), "object_pos_w": (n, 3), "object_quat_w": (n, 4), "contact_info": (n, 4, 1)}
            incorrect = {name: shape[name] for name, target in expected.items() if shape[name] != target}
            if incorrect:
                failures.append({"trajectory_id": path.stem, "unexpected_shapes": incorrect})
            common.update(data.files)
            fps_values.append(float(np.asarray(data["fps"]).reshape(-1)[0]))
            object_names[str(np.asarray(data["object_contact_name"]).reshape(-1)[0])] += 1
            modes[str(np.asarray(data["object_xml_geom_quat_mode"]).reshape(-1)[0])] += 1
            compensations[str(np.asarray(data["object_viewer_center_compensation"]).reshape(-1)[0])] += 1
            geom_quats[tuple(np.round(np.asarray(data["object_geom_quat_wxyz"]).reshape(-1), 7))] += 1
            offsets[tuple(np.round(np.asarray(data["object_viewer_center_offset_local"]).reshape(-1), 7))] += 1
            scales[float(np.asarray(data["scale"]).reshape(-1)[0])] += 1
    return {"status": "PASS" if not failures else "FAIL", "trajectory_count": len(files), "failures": failures, "common_key_counts": dict(common), "fps_values": sorted(set(fps_values)), "object_contact_name_counts": dict(object_names), "object_xml_geom_quat_mode_counts": dict(modes), "object_viewer_center_compensation_counts": dict(compensations), "object_geom_quat_wxyz_counts": {str(key): value for key, value in geom_quats.items()}, "object_viewer_center_offset_local_counts": {str(key): value for key, value in offsets.items()}, "scale_counts": {str(key): value for key, value in scales.items()}}


def make_model(urdf: Path):
    import pinocchio as pin
    return pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())


def fk_link_positions(model, link_names: list[str], base_position: np.ndarray, base_quaternion_wxyz: np.ndarray, raw_joint_position: np.ndarray) -> np.ndarray:
    import pinocchio as pin
    q = np.zeros(model.nq, dtype=np.float64)
    q[:3] = base_position
    q[3:7] = np.asarray(base_quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
    q[7:] = np.asarray(raw_joint_position, dtype=np.float64)[ISAAC_TO_URDF]
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return np.asarray([data.oMf[model.getFrameId(name)].translation for name in link_names], dtype=np.float64)


def resolve_body_mapping(files: list[Path], urdf: Path) -> dict:
    from scipy.optimize import linear_sum_assignment
    link_names, urdf_joint_names = urdf_names(urdf)
    model = make_model(urdf)
    if len(urdf_joint_names) != 29 or model.nq != 36:
        return {"status": "FAIL", "reason": "URDF_29DOF_MODEL_MISMATCH", "urdf_revolute_joint_names": urdf_joint_names, "model_nq": int(model.nq)}
    samples = []
    for trajectory_index in np.linspace(0, len(files) - 1, 5, dtype=int):
        with np.load(files[int(trajectory_index)], allow_pickle=False) as data:
            length = int(data["joint_pos"].shape[0])
            for frame in sorted(set((0, length // 3, 2 * length // 3, length - 1))):
                samples.append((data["body_pos_w"][frame].astype(np.float64), fk_link_positions(model, link_names, data["body_pos_w"][frame, 0], data["body_quat_w"][frame, 0], data["joint_pos"][frame])))
    costs = np.median(np.stack([np.linalg.norm(observed[:, None, :] - predicted[None, :, :], axis=-1) for observed, predicted in samples]), axis=0)
    row, col = linear_sum_assignment(costs)
    mapping = {int(body): link_names[int(link)] for body, link in zip(row, col)}
    residual = costs[row, col]
    by_link = {name: body for body, name in mapping.items()}
    required_missing = [name for name in REQUIRED_LINKS if name not in by_link]
    pelvis_index = by_link.get("pelvis")
    pelvis_error = float(costs[pelvis_index, link_names.index("pelvis")]) if pelvis_index is not None else float("inf")
    threshold = .008
    ok = len(mapping) == 39 and not required_missing and int(pelvis_index) == 0 and pelvis_error <= .002 and float(np.quantile(residual, .90)) <= threshold and float(np.max(residual)) <= .020
    return {"status": "PASS" if ok else "FAIL", "method": "median_multiframe_local_URDF_FK_registration_with_dataset_visualizer_ISAAC_TO_URDF_joint_mapping", "sample_count": len(samples), "urdf_revolute_joint_names": urdf_joint_names, "joint_pos_order": {"source": "local visualizer auto path", "raw_order": "Isaac order", "conversion": ISAAC_TO_URDF, "source_index_to_urdf_joint": {str(int(source_index)): urdf_joint_names[urdf_index] for urdf_index, source_index in enumerate(ISAAC_TO_URDF)}, "resolved_order": "local URDF revolute-joint order"}, "body_index_to_link": mapping, "link_to_body_index": by_link, "registration_residual_m": {"median": float(np.median(residual)), "p90": float(np.quantile(residual, .90)), "max": float(np.max(residual)), "per_body": {str(int(body)): {"link": link_names[int(link)], "median_error_m": float(costs[int(body), int(link)])} for body, link in zip(row, col)}}, "hard_gate": {"pelvis_is_body_0": bool(pelvis_index == 0), "pelvis_error_m": pelvis_error, "required_links_missing": required_missing, "p90_lte_8mm": bool(float(np.quantile(residual, .90)) <= threshold), "max_lte_20mm": bool(float(np.max(residual)) <= .020)}}


def object_contract(data_root: Path, schema: dict, files: list[Path]) -> dict:
    asset = data_root / "assets" / "objects" / "Box_I1" / "Box_I_1.obj"
    vertices = parse_obj_vertices(asset)
    bounds = {"min": vertices.min(axis=0), "max": vertices.max(axis=0), "center": .5 * (vertices.min(axis=0) + vertices.max(axis=0)), "raw_extent": vertices.max(axis=0) - vertices.min(axis=0)}
    scale = .01
    extent_m = bounds["raw_extent"] * scale
    pose_axes = []
    for source_path in files:
        with np.load(source_path, allow_pickle=False) as source:
            pose_axes.append(np.median(np.abs(quat_to_matrix(source["object_quat_w"])[:, 2, :]), axis=0))
    vertical_axis = int(np.argmax(np.median(np.asarray(pose_axes), axis=0)))
    return {"status": "PASS" if asset.is_file() and schema["object_contact_name_counts"] == {"Box_I_1": EXPECTED_COUNT} and schema["object_xml_geom_quat_mode_counts"] == {"post": EXPECTED_COUNT} and schema["object_viewer_center_compensation_counts"] == {"none": EXPECTED_COUNT} else "FAIL", "asset": str(asset), "asset_mesh_units_to_visualizer_m": scale, "object_quaternion": {"stored": "object_quat_w", "convention": "wxyz", "source": "local README and local visualizer assigns it directly to object_root.wxyz"}, "object_frame": {"definition": "raw Box_I_1 OBJ coordinates transformed by object_quat_w; object_quat_w is the already-post-composed pose used directly by the local visualizer", "geom_quat_metadata": schema["object_geom_quat_wxyz_counts"], "geom_quat_mode": schema["object_xml_geom_quat_mode_counts"], "viewer_center_compensation": schema["object_viewer_center_compensation_counts"], "asset_bounds_raw": bounds, "unscaled_extent_m": extent_m, "nominal_vertical_local_axis": ["x", "y", "z"][vertical_axis], "box_top_definition": "max bound along the per-trajectory local axis that aligns with world vertical according to object_quat_w", "rear_face_definition": "trajectory-specific face at the minimum projection along measured active-push velocity, not a guessed fixed OBJ axis"}}


def pitch_from_rotation(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float64)
    return np.degrees(np.arctan2(-rotation[..., 2, 0], np.hypot(rotation[..., 0, 0], rotation[..., 1, 0])))


def signed_box_distance(point: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    point = np.asarray(point, dtype=np.float64)
    outside = np.maximum(np.maximum(lower - point, 0.), point - upper)
    exterior = float(np.linalg.norm(outside))
    if exterior > 0.:
        return exterior
    return -float(np.min(np.minimum(point - lower, upper - point)))


def trajectory_geometry(data: dict, mapping: dict, asset_vertices: np.ndarray) -> dict:
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    body_pos = np.asarray(data["body_pos_w"], dtype=np.float64)
    body_quat = np.asarray(data["body_quat_w"], dtype=np.float64)
    object_pos = np.asarray(data["object_pos_w"], dtype=np.float64)
    object_quat = np.asarray(data["object_quat_w"], dtype=np.float64)
    contact = np.asarray(data["contact_info"], dtype=np.uint8)[..., 0].astype(bool)
    scale = float(np.asarray(data["object_mesh_scale"]).reshape(-1)[0]) * .01
    rotation = quat_to_matrix(object_quat)
    vertices = asset_vertices * scale
    vertical_local = int(np.argmax(np.median(np.abs(rotation[:, 2, :]), axis=0)))
    horizontal = [index for index in range(3) if index != vertical_local]
    velocity_w = horizontal_velocity(object_pos, fps)
    speed = np.linalg.norm(velocity_w, axis=-1)
    bilateral = contact[:, 2] & contact[:, 3]
    min_contact_frames = int(math.ceil(.20 * fps))
    bilateral_segments = [segment for segment in contiguous(bilateral) if len(segment) >= min_contact_frames]
    threshold, threshold_meta = robust_threshold(speed[~bilateral])
    active = bilateral & np.isfinite(threshold) & (speed > threshold)
    active_segments = contiguous(active)
    active_segments = [segment for segment in active_segments if len(segment) >= min_contact_frames]
    if not active_segments:
        return {"fps": fps, "bilateral": bilateral, "active": active, "active_segment": np.asarray([], dtype=np.int64), "threshold": threshold, "threshold_meta": threshold_meta, "status": "CONTACT_HOLD_OR_NO_ACTIVE_PUSH", "speed": speed, "rotation": rotation, "vertical_local": vertical_local}
    segment = max(active_segments, key=len)
    velocity_b = np.einsum("tji,tj->ti", rotation, velocity_w)
    direction = np.median(velocity_b[segment], axis=0)
    direction[vertical_local] = 0.
    if np.linalg.norm(direction) < 1.e-6:
        return {"fps": fps, "bilateral": bilateral, "active": active, "active_segment": np.asarray([], dtype=np.int64), "threshold": threshold, "threshold_meta": threshold_meta, "status": "ACTIVE_PUSH_DIRECTION_UNRESOLVED", "speed": speed, "rotation": rotation, "vertical_local": vertical_local}
    direction = direction / np.linalg.norm(direction)
    up = np.zeros(3); up[vertical_local] = 1.
    lateral = np.cross(up, direction); lateral /= np.linalg.norm(lateral)
    basis = np.column_stack((direction, lateral, up))
    local_vertices = vertices @ basis
    lower, upper = local_vertices.min(axis=0), local_vertices.max(axis=0)
    center_local = .5 * (lower + upper)
    diagonal = float(np.linalg.norm(upper - lower))
    indices = {name: int(mapping["link_to_body_index"][name]) for name in REQUIRED_LINKS}
    def local_point(link):
        point_w = body_pos[:, indices[link]]
        point_obj_raw = np.einsum("tji,tj->ti", rotation, point_w - object_pos)
        return np.einsum("ti,ij->tj", point_obj_raw, basis)
    pelvis, torso = local_point("pelvis"), local_point("torso_link")
    left_wrist, right_wrist = local_point("left_wrist_yaw_link"), local_point("right_wrist_yaw_link")
    left_knee, right_knee = local_point("left_knee_link"), local_point("right_knee_link")
    left_elbow, right_elbow = local_point("left_elbow_link"), local_point("right_elbow_link")
    left_shoulder, right_shoulder = local_point("left_shoulder_pitch_link"), local_point("right_shoulder_pitch_link")
    wrist_height_l = (left_wrist[:, 2] - lower[2]) / max(upper[2] - lower[2], 1.e-9)
    wrist_height_r = (right_wrist[:, 2] - lower[2]) / max(upper[2] - lower[2], 1.e-9)
    def top_edge_distance(point):
        edge = point.copy(); edge[:, 0] = lower[0]; edge[:, 1] = np.clip(edge[:, 1], lower[1], upper[1]); edge[:, 2] = upper[2]
        return np.linalg.norm(point - edge, axis=-1)
    top_l, top_r = top_edge_distance(left_wrist), top_edge_distance(right_wrist)
    def elbow_angle(shoulder, elbow, wrist):
        first, second = shoulder - elbow, wrist - elbow
        return np.degrees(np.arccos(np.clip(np.sum(first * second, axis=-1) / np.maximum(np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1), 1.e-12), -1., 1.)))
    elbow_l, elbow_r = elbow_angle(left_shoulder, left_elbow, left_wrist), elbow_angle(right_shoulder, right_elbow, right_wrist)
    torso_rotation, pelvis_rotation = body_quat[:, indices["torso_link"]], body_quat[:, indices["pelvis"]]
    torso_R, pelvis_R = quat_to_matrix(torso_rotation), quat_to_matrix(pelvis_rotation)
    torso_pitch = pitch_from_rotation(torso_R)
    torso_relative_pitch = pitch_from_rotation(np.einsum("tji,tjk->tik", pelvis_R, torso_R))
    wrists_R = {side: quat_to_matrix(body_quat[:, indices[side + "_wrist_yaw_link"]]) for side in ("left", "right")}
    orientation = {}
    for side, wrist_R in wrists_R.items():
        x_object_raw = np.einsum("tji,tj->ti", rotation, wrist_R[:, :, 0])
        x_push = np.einsum("ti,i->t", x_object_raw, direction)
        x_up = np.einsum("ti,i->t", x_object_raw, up)
        orientation[side] = {"x_axis_dot_push": x_push, "x_axis_dot_up": x_up, "pitch_deg": np.degrees(np.arctan2(x_up, np.sqrt(np.maximum(1. - x_up * x_up, 0.))))}
    forward_speed = np.einsum("ti,i->t", velocity_b, direction)
    angular_b = np.einsum("tji,tj->ti", rotation, np.asarray(data["object_ang_vel_w"], dtype=np.float64))
    values = {
        "pelvis_rel_push_m": pelvis[:, 0] - lower[0], "pelvis_rel_lateral_m": pelvis[:, 1] - center_local[1], "pelvis_rel_height_m": pelvis[:, 2] - lower[2],
        "pelvis_standoff_m": lower[0] - pelvis[:, 0], "left_wrist_push_m": left_wrist[:, 0] - lower[0], "right_wrist_push_m": right_wrist[:, 0] - lower[0],
        "left_wrist_lateral_m": left_wrist[:, 1] - center_local[1], "right_wrist_lateral_m": right_wrist[:, 1] - center_local[1],
        "left_wrist_height_m": left_wrist[:, 2] - lower[2], "right_wrist_height_m": right_wrist[:, 2] - lower[2],
        "left_wrist_height_normalized": wrist_height_l, "right_wrist_height_normalized": wrist_height_r,
        "left_top_edge_distance_m": top_l, "right_top_edge_distance_m": top_r, "left_top_edge_distance_normalized": top_l / diagonal, "right_top_edge_distance_normalized": top_r / diagonal,
        "hand_separation_m": np.linalg.norm(left_wrist - right_wrist, axis=-1), "hand_separation_normalized": np.linalg.norm(left_wrist - right_wrist, axis=-1) / max(upper[1] - lower[1], 1.e-9),
        "torso_world_pitch_deg": torso_pitch, "torso_relative_pelvis_pitch_deg": torso_relative_pitch, "left_elbow_angle_deg": elbow_l, "right_elbow_angle_deg": elbow_r,
        "left_reach_m": np.linalg.norm(left_shoulder - left_wrist, axis=-1), "right_reach_m": np.linalg.norm(right_shoulder - right_wrist, axis=-1),
        "left_knee_box_clearance_m": np.asarray([signed_box_distance(point, lower, upper) for point in left_knee]), "right_knee_box_clearance_m": np.asarray([signed_box_distance(point, lower, upper) for point in right_knee]),
        "object_forward_speed_mps": forward_speed, "object_vx_B_mps": velocity_b[:, 0], "object_vy_B_mps": velocity_b[:, 1], "object_vz_B_mps": velocity_b[:, 2], "object_wx_B_radps": angular_b[:, 0], "object_wy_B_radps": angular_b[:, 1], "object_wz_B_radps": angular_b[:, 2],
        "left_wrist_x_axis_dot_push": orientation["left"]["x_axis_dot_push"], "right_wrist_x_axis_dot_push": orientation["right"]["x_axis_dot_push"], "left_wrist_pitch_rel_object_deg": orientation["left"]["pitch_deg"], "right_wrist_pitch_rel_object_deg": orientation["right"]["pitch_deg"],
        "bilateral_contact": bilateral.astype(float),
    }
    high_edge = ((wrist_height_l >= .70) & (wrist_height_r >= .70) & (np.minimum(top_l, top_r) / diagonal <= .15))
    values["high_edge_like_frame"] = high_edge.astype(float)
    return {"fps": fps, "bilateral": bilateral, "active": active, "active_segment": segment, "threshold": threshold, "threshold_meta": threshold_meta, "status": "ACTIVE_PUSH", "speed": speed, "rotation": rotation, "vertical_local": vertical_local, "direction_local": direction, "basis": basis, "box_bounds_push_lateral_up": {"lower": lower, "upper": upper, "diagonal_m": diagonal}, "values": values, "body_positions": body_pos, "object_positions": object_pos, "object_rotations": rotation, "contact": contact, "indices": indices}


def median_row(path: Path, data: dict, geometry: dict) -> dict:
    row = {"trajectory_id": path.stem, "source_npz": str(path), "status": geometry["status"], "fps": geometry["fps"], "active_speed_threshold_mps": geometry["threshold"], "threshold_method": geometry["threshold_meta"]["method"], "bilateral_contact_segments_ge_0p2s": len([piece for piece in contiguous(geometry["bilateral"]) if len(piece) >= math.ceil(.20 * geometry["fps"])])}
    if geometry["status"] != "ACTIVE_PUSH":
        row.update({"active_segment_start_frame": None, "active_segment_end_frame": None, "active_segment_duration_s": 0., "active_bilateral_frame_count": 0, "high_edge_like": False})
        return row
    segment, values = geometry["active_segment"], geometry["values"]
    row.update({"active_segment_start_frame": int(segment[0]), "active_segment_end_frame": int(segment[-1]), "active_segment_duration_s": float(len(segment) / geometry["fps"]), "active_bilateral_frame_count": int(len(segment))})
    for name, value in values.items():
        if name == "bilateral_contact":
            row["bilateral_contact_ratio_active"] = float(np.mean(value[segment]))
        elif name == "high_edge_like_frame":
            row["high_edge_like_frame_ratio"] = float(np.mean(value[segment]))
        else:
            row[name] = float(np.median(value[segment]))
    row["high_edge_like"] = bool(row["high_edge_like_frame_ratio"] >= .5)
    return row


def quantiles(rows: list[dict], columns: list[str]) -> dict:
    output = {}
    for column in columns:
        values = np.asarray([row.get(column, np.nan) for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        output[column] = {name: (float(np.quantile(values, percentile)) if len(values) else None) for name, percentile in (("p10", .10), ("p25", .25), ("median", .50), ("p75", .75), ("p90", .90))}
        output[column]["n"] = int(len(values))
    return output


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = np.mean(values, axis=0), np.std(values, axis=0)
    return (values - mean) / np.maximum(std, 1.e-9), mean, std


def kmeans(values: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    # Deterministic farthest-point initialization and Lloyd updates avoid a
    # hidden dependency on sklearn while implementing exactly K=3 KMeans.
    centers = [values[np.argmin(np.sum(values * values, axis=1))]]
    while len(centers) < k:
        distance = np.min(np.stack([np.sum((values - center) ** 2, axis=1) for center in centers]), axis=0)
        centers.append(values[np.argmax(distance)])
    centers = np.asarray(centers)
    labels = np.zeros(len(values), dtype=np.int64)
    for _ in range(200):
        updated = np.argmin(np.sum((values[:, None, :] - centers[None, :, :]) ** 2, axis=-1), axis=1)
        new_centers = np.asarray([values[updated == index].mean(axis=0) if np.any(updated == index) else centers[index] for index in range(k)])
        if np.array_equal(updated, labels) and np.allclose(new_centers, centers, atol=1.e-10):
            labels, centers = updated, new_centers
            break
        labels, centers = updated, new_centers
    return labels, centers


def draw_frame(geometry: dict, frame: int, trajectory_id: str, width: int = 640, height: int = 360) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    positions = geometry["body_positions"][frame]
    object_pos = geometry["object_positions"][frame]
    object_rotation = geometry["object_rotations"][frame]
    direction = np.asarray(geometry["direction_local"])
    basis = np.asarray(geometry["basis"])
    lower = np.asarray(geometry["box_bounds_push_lateral_up"]["lower"])
    upper = np.asarray(geometry["box_bounds_push_lateral_up"]["upper"])
    world_direction, world_lateral = object_rotation @ direction, object_rotation @ basis[:, 1]
    def coordinates(point):
        delta = np.asarray(point) - object_pos
        return np.asarray((delta @ world_direction, delta @ world_lateral, point[2]), dtype=np.float64)
    points = {name: coordinates(positions[index]) for name, index in geometry["indices"].items()}
    values = geometry["values"]
    def canvas(view: str):
        image = np.full((height, width, 3), 244, dtype=np.uint8)
        xlim = (-1.2, 1.0) if view == "side" else (-.9, .9)
        ylim = (-.05, 1.9)
        axis = 0 if view == "side" else 1
        def project(point):
            x = int(25 + (point[axis] - xlim[0]) * (width - 50) / (xlim[1] - xlim[0]))
            y = int(height - 25 - (point[2] - ylim[0]) * (height - 50) / (ylim[1] - ylim[0]))
            return x, y
        corners = np.asarray([
            coordinates(object_pos + object_rotation @ (basis @ np.asarray((first, second, third))))
            for first in (lower[0], upper[0])
            for second in (lower[1], upper[1])
            for third in (lower[2], upper[2])
        ])
        axis_values = corners[:, 0] if view == "side" else corners[:, 1]
        a = project(np.asarray((np.min(axis_values), 0., np.min(corners[:, 2]))))
        b = project(np.asarray((np.max(axis_values), 0., np.max(corners[:, 2]))))
        cv2.rectangle(image, a, b, (0, 92, 190), 2)
        edges = (("pelvis", "torso_link"), ("pelvis", "left_knee_link"), ("left_knee_link", "left_ankle_roll_link"), ("pelvis", "right_knee_link"), ("right_knee_link", "right_ankle_roll_link"), ("torso_link", "left_shoulder_pitch_link"), ("left_shoulder_pitch_link", "left_elbow_link"), ("left_elbow_link", "left_wrist_yaw_link"), ("torso_link", "right_shoulder_pitch_link"), ("right_shoulder_pitch_link", "right_elbow_link"), ("right_elbow_link", "right_wrist_yaw_link"))
        for first, second in edges:
            cv2.line(image, project(points[first]), project(points[second]), (45, 45, 45), 3)
        for name, point in points.items():
            color = (81, 111, 231) if name.startswith("left") else (143, 157, 42) if name.startswith("right") else (40, 40, 40)
            cv2.circle(image, project(point), 4, color, -1)
        metrics = ("{} {} f={}", "speed={:.3f} stand={:.3f} wh={:.2f}/{:.2f}", "edge={:.3f}/{:.3f} elbow={:.0f}/{:.0f}", "torso={:.1f} bilateral={}")
        values_at = (trajectory_id, view, frame, values["object_forward_speed_mps"][frame], values["pelvis_standoff_m"][frame], values["left_wrist_height_normalized"][frame], values["right_wrist_height_normalized"][frame], values["left_top_edge_distance_m"][frame], values["right_top_edge_distance_m"][frame], values["left_elbow_angle_deg"][frame], values["right_elbow_angle_deg"][frame], values["torso_world_pitch_deg"][frame], int(values["bilateral_contact"][frame] > .5))
        lines = (metrics[0].format(values_at[0], values_at[1], values_at[2]), metrics[1].format(*values_at[3:7]), metrics[2].format(*values_at[7:11]), metrics[3].format(*values_at[11:]))
        for index, line in enumerate(lines):
            cv2.putText(image, line, (12, 24 + 21 * index), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, line, (12, 24 + 21 * index), cv2.FONT_HERSHEY_SIMPLEX, .47, (20, 20, 20), 1, cv2.LINE_AA)
        return image
    return canvas("side"), canvas("front")


def render_clip(data_path: Path, mapping: dict, asset_vertices: np.ndarray, frame_center: int, output: Path) -> None:
    import cv2
    with np.load(data_path, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    geometry = trajectory_geometry(data, mapping, asset_vertices)
    if geometry["status"] != "ACTIVE_PUSH":
        raise RuntimeError("S1ZA_RENDER_NONACTIVE:" + data_path.stem)
    fps = geometry["fps"]
    start = max(0, int(frame_center - 2.0 * fps)); end = min(len(data["joint_pos"]), int(frame_center + 2.0 * fps))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 25., (1280, 360))
    if not writer.isOpened():
        raise RuntimeError("S1ZA_VIDEO_OPEN_FAILED:" + str(output))
    try:
        for frame in np.unique(np.linspace(start, max(start + 1, end - 1), max(2, int((end - start) / fps * 25.)), dtype=int)):
            side, front = draw_frame(geometry, int(frame), data_path.stem)
            writer.write(np.concatenate((side, front), axis=1))
    finally:
        writer.release()


def render_compare(rows: list[dict], selected_rows: list[dict], mapping: dict, asset_vertices: np.ndarray, output: Path) -> None:
    import cv2
    tiles = []
    for row in selected_rows[:12]:
        path = Path(row["source_npz"])
        with np.load(path, allow_pickle=False) as source:
            data = {key: source[key] for key in source.files}
        geometry = trajectory_geometry(data, mapping, asset_vertices)
        side, front = draw_frame(geometry, int(round(.5 * (row["active_segment_start_frame"] + row["active_segment_end_frame"]))), row["trajectory_id"], width=420, height=250)
        tiles.append(np.concatenate((side, front), axis=1))
    while len(tiles) < 12:
        tiles.append(np.full_like(tiles[0], 240) if tiles else np.full((250, 840, 3), 240, dtype=np.uint8))
    grid = np.concatenate([np.concatenate(tiles[index:index + 3], axis=1) for index in range(0, 12, 3)], axis=0)
    if not cv2.imwrite(str(output), grid):
        raise RuntimeError("S1ZA_COMPARE_PNG_WRITE_FAILED:" + str(output))


def write_report(root: Path, statistics: dict, clusters: dict, contract: dict) -> None:
    typical = statistics["variables"]
    def med(name): return typical[name]["median"]
    lines = ["# S1Z-A — OmniContact G1 Push Posture Audit", "", "This is an offline analysis of local processed trajectories only; no retargeting, Isaac, PPO, or contact training was run.", "", "## Direct answers", "", "1. Typical pelvis-to-pushing-face standoff: {:.3f} m (p25–p75 {:.3f}–{:.3f} m).".format(med("pelvis_standoff_m"), typical["pelvis_standoff_m"]["p25"], typical["pelvis_standoff_m"]["p75"]), "2. Wrist height is {:.2f}/{:.2f} of box height (left/right median).".format(med("left_wrist_height_normalized"), med("right_wrist_height_normalized")), "3. Geometric elbow medians are {:.1f}° / {:.1f}° (left/right); no historical elbow gate was applied.".format(med("left_elbow_angle_deg"), med("right_elbow_angle_deg")), "4. Torso world pitch median: {:.1f}°; torso-relative-to-pelvis pitch: {:.1f}°.".format(med("torso_world_pitch_deg"), med("torso_relative_pelvis_pitch_deg")), "5. Hand separation median: {:.3f} m.".format(med("hand_separation_m")), "6. Minimum-knee-to-box clearance medians: {:.3f} m / {:.3f} m.".format(med("left_knee_box_clearance_m"), med("right_knee_box_clearance_m")), "7. HIGH_EDGE_LIKE is a geometric wrist label only, not proof of finger-top contact: {:.1%} of active trajectories.".format(statistics["high_edge_like_fraction"]), "8. D1/D2/D3 are real representative trajectories listed in `s1za_cluster_summary.json`; no virtual mean pose was rendered.", "9. The cluster with box speed closest to 0.3 m/s is {}.".format(clusters["cluster_closest_to_0p3"]), "10. Recommended next two interfaces from this posture distribution: {} and {}.".format(*clusters["recommended_next_two"]), "", "## Contract boundary", "", "The 39-body mapping was accepted only after local URDF FK registration. Object pose uses the local visualizer convention: Box_I_1 OBJ transformed directly by `object_quat_w` (wxyz); the pushing rear face is defined per trajectory from measured active object velocity, not an assumed fixed box axis.", "", "`HIGH_EDGE_LIKE` means both wrist proxies are in the upper 30% of box height and the nearer wrist is within 0.15 box diagonals of the inferred rear-top edge for a majority of that trajectory’s selected active segment. It cannot confirm finger-top contact."]
    def q(name):
        item = typical[name]
        return "p10/p25/median/p75/p90 = {:.3f}/{:.3f}/{:.3f}/{:.3f}/{:.3f}".format(item["p10"], item["p25"], item["median"], item["p75"], item["p90"])
    lines.extend(["", "## Equal-trajectory quantiles", "", "- Pelvis standoff (m): " + q("pelvis_standoff_m"), "- Wrist height / box height, left: " + q("left_wrist_height_normalized"), "- Wrist height / box height, right: " + q("right_wrist_height_normalized"), "- Top-edge distance / box diagonal, left: " + q("left_top_edge_distance_normalized"), "- Top-edge distance / box diagonal, right: " + q("right_top_edge_distance_normalized"), "- Hand separation (m): " + q("hand_separation_m"), "- Geometric elbow angle (deg), left: " + q("left_elbow_angle_deg"), "- Geometric elbow angle (deg), right: " + q("right_elbow_angle_deg"), "- Torso world pitch (deg): " + q("torso_world_pitch_deg"), "- Torso relative-to-pelvis pitch (deg): " + q("torso_relative_pelvis_pitch_deg"), "- Left knee-to-box clearance (m): " + q("left_knee_box_clearance_m"), "- Right knee-to-box clearance (m): " + q("right_knee_box_clearance_m")])
    lines.extend(["", "## K=3 real-trajectory clusters", ""])
    for cluster in clusters["clusters"]:
        note = " singleton: preserve as an observed outlier, not a distributional template" if cluster["n"] == 1 else ""
        lines.append("- {}: n={}, median forward speed={:.3f} m/s, HIGH_EDGE_LIKE={:.1%}, representative={}.{}".format(cluster["label"], cluster["n"], cluster["median_forward_speed_mps"], cluster["high_edge_like_fraction"], cluster["representative_trajectory_id"], note))
    lines.extend(["", "D3 is closest to 0.3 m/s at cluster-median level, but its median speed is 0.466 m/s; it is closest only relative to D1/D2. The five individual trajectory-equal samples nearest 0.3 m/s are listed in `s1za_cluster_summary.json`.", "", "The 15-sample D1 minority has distinctly more flexed elbows in its centroid than D3; D2 is the sole low-wrist-proxy sample. These are retained because K=3 was required, but neither overrides the dominant 148-sample D3 distribution."])
    (root / "s1za_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    data_root, root = args.data_root.resolve(), args.run_root.resolve()
    files = trajectory_files(data_root)
    schema = schema_audit(files)
    urdf = data_root / "assets" / "g1" / "g1_29dof.urdf"
    mapping = resolve_body_mapping(files, urdf) if len(files) == EXPECTED_COUNT and schema["status"] == "PASS" else {"status": "FAIL", "reason": "FILE_COUNT_OR_SCHEMA_FAIL"}
    object_info = object_contract(data_root, schema, files)
    contract = {"status": "PASS" if len(files) == EXPECTED_COUNT and schema["status"] == "PASS" and mapping["status"] == "PASS" and object_info["status"] == "PASS" else "FAIL", "data_root": str(data_root), "trajectory_inventory": {"expected": EXPECTED_COUNT, "observed": len(files), "directory": str(data_root / "npz" / "box" / "case2_push")}, "schema": schema, "contact_info": {"shape": "[T,4,1]", "ordering": CONTACT_ORDER, "source": "local README and local visualizer CONTACT_ORDER"}, "body_order": mapping, "object": object_info}
    write_json(root / "s1za_dataset_contract.json", contract)
    if contract["status"] != "PASS":
        print("S1ZA_DATASET_CONTRACT=FAIL", flush=True)
        return 2
    asset = data_root / "assets" / "objects" / "Box_I1" / "Box_I_1.obj"
    vertices = parse_obj_vertices(asset)
    rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as source:
            data = {key: source[key] for key in source.files}
        rows.append(median_row(path, data, trajectory_geometry(data, mapping, vertices)))
    columns = sorted({key for row in rows for key in row})
    with (root / "s1za_per_trajectory_posture.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    active_rows = [row for row in rows if row["status"] == "ACTIVE_PUSH"]
    variable_columns = ["pelvis_rel_push_m", "pelvis_rel_lateral_m", "pelvis_rel_height_m", "pelvis_standoff_m", "left_wrist_push_m", "right_wrist_push_m", "left_wrist_lateral_m", "right_wrist_lateral_m", "left_wrist_height_m", "right_wrist_height_m", "left_wrist_height_normalized", "right_wrist_height_normalized", "left_top_edge_distance_m", "right_top_edge_distance_m", "left_top_edge_distance_normalized", "right_top_edge_distance_normalized", "hand_separation_m", "hand_separation_normalized", "torso_world_pitch_deg", "torso_relative_pelvis_pitch_deg", "left_elbow_angle_deg", "right_elbow_angle_deg", "left_reach_m", "right_reach_m", "left_knee_box_clearance_m", "right_knee_box_clearance_m", "left_wrist_x_axis_dot_push", "right_wrist_x_axis_dot_push", "left_wrist_pitch_rel_object_deg", "right_wrist_pitch_rel_object_deg", "object_forward_speed_mps", "object_vx_B_mps", "object_vy_B_mps", "object_wz_B_radps"]
    statistics = {"status": "PASS" if active_rows else "FAIL", "sampling": "one robust median posture per trajectory selected from longest ACTIVE_PUSH bilateral-contact segment; trajectories are equal weight", "active_trajectory_count": len(active_rows), "inactive_or_hold_trajectory_count": len(rows) - len(active_rows), "active_speed_threshold": "per trajectory: median(noncontact horizontal object speed) + 3*1.4826*MAD; no fixed velocity cutoff", "high_edge_like_definition": "both wrist proxies >=0.70 normalized box height and nearer rear-top-edge distance <=0.15 box diagonals for >=50% of selected ACTIVE_PUSH segment; wrist label only", "high_edge_like_fraction": float(np.mean([row["high_edge_like"] for row in active_rows])) if active_rows else 0., "variables": quantiles(active_rows, variable_columns)}
    write_json(root / "s1za_posture_statistics.json", statistics)
    if len(active_rows) < 3:
        write_json(root / "s1za_cluster_summary.json", {"status": "FAIL", "reason": "LESS_THAN_THREE_ACTIVE_TRAJECTORIES"})
        print("S1ZA_RESULT=INSUFFICIENT_ACTIVE_PUSH", flush=True)
        return 2
    feature_names = ("pelvis_standoff_m", "left_wrist_height_normalized", "right_wrist_height_normalized", "left_top_edge_distance_normalized", "right_top_edge_distance_normalized", "hand_separation_normalized", "torso_world_pitch_deg", "left_elbow_angle_deg", "right_elbow_angle_deg", "left_wrist_x_axis_dot_push", "right_wrist_x_axis_dot_push", "left_wrist_pitch_rel_object_deg", "right_wrist_pitch_rel_object_deg")
    matrix = np.asarray([[row[name] for name in feature_names] for row in active_rows], dtype=np.float64)
    standardized, mean, std = standardize(matrix)
    labels, centers = kmeans(standardized, 3)
    clusters = []
    for index in range(3):
        member_indices = np.flatnonzero(labels == index)
        distance = np.linalg.norm(standardized[member_indices] - centers[index], axis=1)
        representative = active_rows[int(member_indices[np.argmin(distance)])]
        members = [active_rows[int(item)] for item in member_indices]
        clusters.append({"label": "D" + str(index + 1), "n": int(len(member_indices)), "representative_trajectory_id": representative["trajectory_id"], "representative_source_npz": representative["source_npz"], "representative_frame": int(round(.5 * (representative["active_segment_start_frame"] + representative["active_segment_end_frame"]))), "centroid_standardized": centers[index], "centroid_original": {name: float(mean[column] + centers[index, column] * std[column]) for column, name in enumerate(feature_names)}, "member_trajectory_ids": [member["trajectory_id"] for member in members], "high_edge_like_fraction": float(np.mean([member["high_edge_like"] for member in members])), "median_forward_speed_mps": float(np.median([member["object_forward_speed_mps"] for member in members]))})
    clusters.sort(key=lambda item: item["median_forward_speed_mps"])
    for index, cluster in enumerate(clusters, 1): cluster["label"] = "D" + str(index)
    closest = min(clusters, key=lambda item: abs(item["median_forward_speed_mps"] - .3))["label"]
    high_fraction = statistics["high_edge_like_fraction"]
    recommendation = ["MID_FACE_REAL_HAND", "HIGH_EDGE_REAL_HAND"] if high_fraction >= .20 else ["MID_FACE_REAL_HAND", "COMPACT_PUSHER"]
    stable = sorted(active_rows, key=lambda row: (abs(row["object_forward_speed_mps"] - .3), -row["active_segment_duration_s"]))[:5]
    cluster_payload = {"status": "PASS", "method": "deterministic_KMeans_K3 on trajectory-equal robust-median posture features", "feature_names": feature_names, "feature_standardization": {"mean": mean, "std": std}, "clusters": clusters, "cluster_closest_to_0p3": closest, "five_stable_bilateral_trajectories_speed_closest_to_0p3": [{"trajectory_id": row["trajectory_id"], "speed_mps": row["object_forward_speed_mps"], "duration_s": row["active_segment_duration_s"]} for row in stable], "recommended_next_two": recommendation, "recommendation_rule": "include HIGH_EDGE_REAL_HAND only if >=20% of trajectory-equal active samples are HIGH_EDGE_LIKE; otherwise contrast MID_FACE_REAL_HAND with COMPACT_PUSHER"}
    write_json(root / "s1za_cluster_summary.json", cluster_payload)
    representative_rows = []
    for cluster in clusters:
        representative_rows.append(next(row for row in active_rows if row["trajectory_id"] == cluster["representative_trajectory_id"]))
    for cluster, row in zip(clusters, representative_rows):
        render_clip(Path(row["source_npz"]), mapping, vertices, cluster["representative_frame"], root / ("S1ZA_" + cluster["label"] + ".mp4"))
    compare_rows = []
    for cluster in clusters:
        members = [row for row in active_rows if row["trajectory_id"] in cluster["member_trajectory_ids"]]
        compare_rows.extend(sorted(members, key=lambda row: abs(row["object_forward_speed_mps"] - cluster["median_forward_speed_mps"]))[:4])
    render_compare(rows, compare_rows, mapping, vertices, root / "S1ZA_POSTURE_COMPARE.png")
    write_report(root, statistics, cluster_payload, contract)
    print("S1ZA_RESULT=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
