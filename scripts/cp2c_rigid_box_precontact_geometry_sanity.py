#!/usr/bin/env python3
"""CP2C rigid-box, no-locomotion physical-palm precontact geometry sanity.

This is deliberately a single-candidate, no-search closure.  It reuses the
accepted CP2C_XB0p34 14-D upper target, the frozen official FALCON ONNX
control path, the existing Isaac Lab G1 USD/PD/mapping, and the calibrated
physical-palm collision-mesh frame.  The only added scene object is a real,
fixed kinematic RigidObject collider.  No attachment, push, IK, training, or
locomotion command is present in this stage.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
STATIC_CANDIDATES = RUNS / "cp2c_high_contact_forward_reach_20260809_static/static_candidates.json"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
USD_COLLISION_DIR = RUNS / "cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry"
USD_COLLISION_JSON = USD_COLLISION_DIR / "usd_collision_geometry.json"
USD_COLLISION_NPZ = USD_COLLISION_DIR / "usd_collision_geometry.npz"
FFMPEG = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffmpeg"
FFPROBE = REPO / ".cache/tools/ffprobe_ubuntu/extracted/usr/bin/ffprobe"
FFMPEG_LIB_DIRS = (
    FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu",
    FFMPEG.parents[2] / "usr/lib/x86_64-linux-gnu/pulseaudio",
)

OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
EXPECTED_USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"

# Exact runtime rigid-body names from the frozen fake-hand G1 USD. The list is
# deliberately explicit: this GPU backend requires every contact filter pattern
# to resolve to exactly one rigid body (a Robot/.* wildcard resolves to 34).
ROBOT_CONTACT_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_rubber_hand",
    "right_rubber_hand",
)

CANDIDATE_ID = "CP2C_XB0p34"
DT = 0.005
DECIMATION = 4
VIDEO_STRIDE = 5
VIDEO_FPS = 40.0
DEFAULT_STAND_S = 3.0
TRANSITION_S = 3.0
HOLD_S = 3.0
TOTAL_S = DEFAULT_STAND_S + TRANSITION_S + HOLD_S
TOTAL_STEPS = int(round(TOTAL_S / DT))
ROOT_HEIGHT_COMMAND_M = 0.75
BOX_DIMS_M = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
BOX_PRIM = "/World/envs/env_0/Box"
BOX_COLLIDER_PRIM = BOX_PRIM + "/geometry/mesh"
GROUND_PRIM = "/World/defaultGroundPlane"
CONTACT_Z_M = 0.75
NOMINAL_PRECONTACT_SURFACE_GAP_M = 0.020
CONTACT_EPS_N = 1.0e-4
PHYSICAL_PATCH_CONTACT_NEAR_M = 0.025
EXACT_DISTANCE_CAPTURE_STRIDE = 4
DESIRED_NORMAL = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_DISTAL = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, float(value)))
    return 3.0 * value * value - 2.0 * value * value * value


def quat_to_rotation_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = unit(np.asarray(quat, dtype=np.float64))
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rpy_wxyz(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quat)
    return (
        math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))),
        math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)),
    )


def ffmpeg_env() -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(item) for item in FFMPEG_LIB_DIRS) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def encode_frames(frame_dir: Path, output: Path) -> None:
    result = subprocess.run(
        [
            str(FFMPEG), "-y", "-framerate", str(int(VIDEO_FPS)),
            "-i", str(frame_dir / "frame_%06d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        env=ffmpeg_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFMPEG_FAILED:{output}:{result.stderr[-1000:]}")


def ffprobe_check(path: Path) -> dict:
    result = subprocess.run(
        [
            str(FFPROBE), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=index,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(path),
        ],
        env=ffmpeg_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
    )
    payload = json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else {}
    stream = payload.get("streams", [{}])[0] if payload.get("streams") else {}
    return {
        "return_code": int(result.returncode), "codec_name": stream.get("codec_name"),
        "width": stream.get("width"), "height": stream.get("height"),
        "r_frame_rate": stream.get("r_frame_rate"), "avg_frame_rate": stream.get("avg_frame_rate"),
        "nb_frames": stream.get("nb_frames"),
        "duration_s": float(payload.get("format", {}).get("duration", 0.0) or 0.0),
        "stderr": result.stderr[-500:],
    }


def decode_check(path: Path, cv2) -> dict:
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded = []
    for index in (0, max(0, count // 2), max(0, count - 1)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        decoded.append(bool(ok and image is not None and image.size))
    capture.release()
    return {
        "frame_count": count, "fps": fps, "width": width, "height": height,
        "duration_s": count / fps if fps else 0.0, "first_middle_last_decoded": decoded,
    }


def surface_vertices(palm: dict) -> np.ndarray:
    triangle_indices = np.asarray(palm["surface_triangle_indices"], dtype=np.int64)
    vertices = np.unique(np.asarray(palm["triangles"], dtype=np.int64)[triangle_indices].reshape(-1))
    return np.asarray(palm["points"], dtype=np.float64)[vertices]


def physical_frame_payload() -> tuple[dict, dict, dict]:
    # Shared with the morphology atlas and Push-FALCON runtime.  The sign
    # convention must be applied exactly once, only in this source module.
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

    return physical_palmar_frame_payload()


def load_calibrated_palms(frame_payload: dict) -> dict:
    """Reconstruct the previous calibrated selected surface and verify it."""
    sys.path[:0] = [str(REPO / "scripts")]
    import cp2b_physical_palm_frame_calibration as calibration
    _, meshes = calibration.load_meshes()
    palms = {}
    for side in ("left", "right"):
        mesh = dict(meshes[f"{side}_rubber_hand"])
        mesh["points"] = (
            np.asarray(mesh["points"], dtype=np.float64) @ np.asarray(mesh["local_rotation"], dtype=np.float64).T
            + np.asarray(mesh["local_translation"], dtype=np.float64)
        )
        palm = calibration.identify_palm(mesh)
        expected = frame_payload[side]
        if not np.allclose(palm["p_palm_local"], np.asarray(expected["p_palm_local"], dtype=np.float64), atol=2e-7):
            raise RuntimeError(f"CALIBRATED_PALM_ANCHOR_RECONSTRUCTION_MISMATCH:{side}")
        if not np.allclose(palm["frame_from_link"], np.asarray(expected["frame_from_link"], dtype=np.float64), atol=2e-6):
            raise RuntimeError(f"CALIBRATED_PALM_FRAME_RECONSTRUCTION_MISMATCH:{side}")
        palms[side] = palm
    return palms


def load_candidate() -> dict:
    payload = json.loads(STATIC_CANDIDATES.read_text())
    selected = next((item for item in payload.get("candidates", []) if item.get("candidate_id") == CANDIDATE_ID), None)
    if selected is None:
        raise RuntimeError(f"CP2C_XB0P34_STATIC_ROW_MISSING:{STATIC_CANDIDATES}")
    q = np.asarray(selected.get("q_14d"), dtype=np.float64)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise RuntimeError("CP2C_XB0P34_Q_INVALID")
    if not bool(selected.get("joint_limits_pass")) or bool(selected.get("self_collision")):
        raise RuntimeError("CP2C_XB0P34_ACCEPTED_STATIC_SAFETY_CONTRACT_MISMATCH")
    return selected


def build_box_placement(candidate: dict, palms: dict, physical_frame: dict) -> tuple[dict, dict]:
    """Place rear plane 20 mm past the closest calibrated selected palm surface."""
    expected = {}
    max_surface_x = -np.inf
    for side in ("left", "right"):
        normal = unit(np.asarray(candidate[side]["normal_W"], dtype=np.float64))
        distal = unit(np.asarray(candidate[side]["distal_W"], dtype=np.float64))
        lateral = unit(np.cross(distal, normal))
        patch_rotation = np.column_stack((normal, lateral, distal))
        if np.linalg.det(patch_rotation) <= 0.0:
            raise RuntimeError(f"STATIC_PHYSICAL_PATCH_ROTATION_INVALID:{side}")
        body_rotation = patch_rotation @ physical_frame[side]["rotation"].T
        anchor = np.asarray(candidate[side]["palm_xyz_W"], dtype=np.float64)
        body_position = anchor - body_rotation @ physical_frame[side]["offset"]
        surface_world = body_position + surface_vertices(palms[side]) @ body_rotation.T
        closest_index = int(np.argmax(surface_world[:, 0]))
        max_surface_x = max(max_surface_x, float(surface_world[closest_index, 0]))
        expected[side] = {
            "anchor_world_m": anchor,
            "body_position_world_m": body_position,
            "body_rotation_world_from_link": body_rotation,
            "surface_world_min_xyz_m": surface_world.min(axis=0),
            "surface_world_max_xyz_m": surface_world.max(axis=0),
            "surface_relative_to_anchor_min_xyz_m": (surface_world - anchor).min(axis=0),
            "surface_relative_to_anchor_max_xyz_m": (surface_world - anchor).max(axis=0),
            "closest_surface_point_to_rear_plane_world_m": surface_world[closest_index],
            "surface_top_z_m": float(surface_world[:, 2].max()),
            "surface_bottom_z_m": float(surface_world[:, 2].min()),
            "reference_center_z_0p75_top_m": float(CONTACT_Z_M + (surface_world[:, 2] - anchor[2]).max()),
            "reference_center_z_0p75_bottom_m": float(CONTACT_Z_M + (surface_world[:, 2] - anchor[2]).min()),
        }
    rear_x = float(max_surface_x + NOMINAL_PRECONTACT_SURFACE_GAP_M)
    for side in ("left", "right"):
        anchor = np.asarray(expected[side]["anchor_world_m"], dtype=np.float64)
        closest = np.asarray(expected[side]["closest_surface_point_to_rear_plane_world_m"], dtype=np.float64)
        expected[side]["surface_signed_distance_to_rear_plane_m"] = float(rear_x - closest[0])
        expected[side]["anchor_signed_distance_to_rear_plane_m"] = float(rear_x - anchor[0])
        expected[side]["box_closest_point_world_m"] = np.asarray(
            [rear_x, np.clip(closest[1], -BOX_DIMS_M[1] / 2.0, BOX_DIMS_M[1] / 2.0),
             np.clip(closest[2], 0.0, BOX_DIMS_M[2])]
        )
        expected[side]["top_edge_at_z_contact_0p75"] = bool(expected[side]["reference_center_z_0p75_top_m"] > BOX_DIMS_M[2])
    placement = {
        "candidate_id": CANDIDATE_ID,
        "box_dimensions_m": BOX_DIMS_M,
        "box_rear_plane_x_m": rear_x,
        "box_center_world_m": np.asarray([rear_x + BOX_DIMS_M[0] / 2.0, 0.0, BOX_DIMS_M[2] / 2.0]),
        "rear_face_facing_robot": "negative_world_x; robot starts on negative-x side and faces +x",
        "surface_anchor_placement_method": (
            "rear_x=max(calibrated selected physical-palm surface x at accepted XB0p34 FK)+0.020m; "
            "20mm is enforced at the closest real selected palm-surface vertex, not at a link origin"
        ),
        "nominal_precontact_surface_gap_m": NOMINAL_PRECONTACT_SURFACE_GAP_M,
        "contact_center_reference_z_m": CONTACT_Z_M,
        "box_top_z_m": float(BOX_DIMS_M[2]),
        "grounded": True,
        "box_bottom_z_m": 0.0,
    }
    return placement, expected


def link_group(link_name: str) -> str:
    name = link_name.lower()
    if "rubber_hand" in name or "finger" in name or "hand" in name:
        return "hand_full"
    if "wrist" in name or "elbow" in name or "forearm" in name:
        return "wrist_forearm"
    if "knee" in name:
        return "knee"
    if "ankle" in name or "shin" in name or "lower_leg" in name:
        return "shin"
    if "hip" in name or "thigh" in name or "upper_leg" in name:
        return "thigh"
    if "pelvis" in name:
        return "pelvis"
    if "torso" in name or "waist" in name or "head" in name or "logo" in name:
        return "torso"
    return "other_nonphysical"


def load_collision_shapes(body_names: tuple[str, ...]) -> list[dict]:
    metadata = json.loads(USD_COLLISION_JSON.read_text())
    archive = np.load(USD_COLLISION_NPZ)
    shapes = []
    try:
        for item in metadata["shapes"]:
            link = item["link_name"]
            source = item["source_prim"]
            if link not in body_names:
                parts = source.split("/")
                link = parts[2] if len(parts) > 2 and parts[2] in body_names else link
            if link not in body_names:
                continue
            if item["type"] == "Mesh":
                points = np.asarray(archive[item["points_key"]], dtype=np.float64).copy()
            elif item["type"] == "Sphere":
                radius = float(item["radius_m"])
                points = np.asarray([[sx * radius, sy * radius, sz * radius] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float64)
            else:
                radius = float(item["radius_m"])
                half_height = float(item["height_m"]) / 2.0
                points = np.asarray([[sx * radius, sy * radius, sz * half_height] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float64)
            local = points @ np.asarray(item["local_rotation"], dtype=np.float64).T + np.asarray(item["local_translation"], dtype=np.float64)
            lower, upper = local.min(axis=0), local.max(axis=0)
            corners = np.asarray([[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])], dtype=np.float64)
            shapes.append({
                "shape_id": item["shape_id"], "source_prim": source, "link_name": link,
                "body_index": int(body_names.index(link)), "group": link_group(link), "shape_type": item["type"],
                "local_points": local, "local_aabb_corners": corners,
            })
    finally:
        archive.close()
    if not shapes:
        raise RuntimeError("FROZEN_USD_COLLISION_SHAPE_MAPPING_EMPTY")
    return shapes


def signed_aabb_distance(lower: np.ndarray, upper: np.ndarray, box_lower: np.ndarray, box_upper: np.ndarray) -> float:
    gap = np.maximum(np.maximum(box_lower - upper, lower - box_upper), 0.0)
    if np.any(gap > 0.0):
        return float(np.linalg.norm(gap))
    overlap = np.minimum(upper, box_upper) - np.maximum(lower, box_lower)
    return -float(np.min(overlap))


def signed_vertex_distance(points_world: np.ndarray, box_lower: np.ndarray, box_upper: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    below = np.maximum(box_lower[None, :] - points_world, 0.0)
    above = np.maximum(points_world - box_upper[None, :], 0.0)
    distance = np.linalg.norm(below + above, axis=1)
    inside = np.all((points_world >= box_lower[None, :]) & (points_world <= box_upper[None, :]), axis=1)
    if np.any(inside):
        margin = np.minimum(points_world[inside] - box_lower[None, :], box_upper[None, :] - points_world[inside]).min(axis=1)
        distance = distance.copy()
        distance[inside] = -margin
    index = int(np.argmin(distance))
    point = points_world[index]
    return float(distance[index]), point, np.clip(point, box_lower, box_upper)


def init_distance_record() -> dict:
    return {"signed_distance_m": float("inf"), "time_s": None, "link_name": None, "source_prim": None}


def update_record(record: dict, distance: float, time_s: float, link_name: str, source_prim: str) -> None:
    if distance < record["signed_distance_m"]:
        record.update({"signed_distance_m": float(distance), "time_s": float(time_s), "link_name": str(link_name), "source_prim": str(source_prim)})


def add_visual_cube(stage, path: str, center: np.ndarray, size: np.ndarray, color, opacity: float, Gf, UsdGeom):
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def add_visual_markers(stage, placement: dict, expected: dict, Gf, UsdGeom) -> list[str]:
    rear_x = float(placement["box_rear_plane_x_m"])
    marker_paths = ["/World/CP2C3_RearPlaneVisual", "/World/CP2C3_ZContactVisual", "/World/CP2C3_TargetLeftVisual", "/World/CP2C3_TargetRightVisual"]
    add_visual_cube(stage, marker_paths[0], np.asarray([rear_x, 0.0, BOX_DIMS_M[2] / 2.0]), np.asarray([0.006, BOX_DIMS_M[1], BOX_DIMS_M[2]]), (0.98, 0.58, 0.06), 0.36, Gf, UsdGeom)
    add_visual_cube(stage, marker_paths[1], np.asarray([rear_x - 0.012, 0.0, CONTACT_Z_M]), np.asarray([0.030, BOX_DIMS_M[1], 0.010]), (0.97, 0.94, 0.08), 0.88, Gf, UsdGeom)
    for side, path, color in (("left", marker_paths[2], (0.92, 0.12, 0.12)), ("right", marker_paths[3], (0.12, 0.92, 0.22))):
        anchor = np.asarray(expected[side]["anchor_world_m"], dtype=np.float64)
        add_visual_cube(stage, path, np.asarray([rear_x - 0.016, anchor[1], CONTACT_Z_M]), np.asarray([0.018, 0.040, 0.040]), color, 0.82, Gf, UsdGeom)
    return marker_paths


def api_present(prim, api) -> bool:
    try:
        return bool(prim and prim.IsValid() and prim.HasAPI(api))
    except Exception:
        return False


def prim_tree(root) -> list:
    result, pending = [], [root]
    while pending:
        prim = pending.pop()
        if not prim or not prim.IsValid():
            continue
        result.append(prim)
        pending.extend(list(prim.GetChildren()))
    return result


def attr_value(api, getter: str):
    try:
        attr = getattr(api, getter)()
        return attr.Get() if attr and attr.HasValue() else None
    except Exception:
        return None


def box_contract(stage, UsdPhysics, PhysxSchema, placement: dict, marker_paths: list[str]) -> dict:
    box_prim = stage.GetPrimAtPath(BOX_PRIM)
    collider_prim = stage.GetPrimAtPath(BOX_COLLIDER_PRIM)
    all_prims = prim_tree(box_prim)
    collision_paths = [str(prim.GetPath()) for prim in all_prims if api_present(prim, UsdPhysics.CollisionAPI)]
    rigid_paths = [str(prim.GetPath()) for prim in all_prims if api_present(prim, UsdPhysics.RigidBodyAPI)]
    physx_rigid_paths = [str(prim.GetPath()) for prim in all_prims if api_present(prim, PhysxSchema.PhysxRigidBodyAPI)]
    contact_report_paths = [str(prim.GetPath()) for prim in all_prims if api_present(prim, PhysxSchema.PhysxContactReportAPI)]
    rigid_api = UsdPhysics.RigidBodyAPI.Get(stage, box_prim.GetPath())
    collision_api = UsdPhysics.CollisionAPI.Get(stage, collider_prim.GetPath())
    marker_schemas = {path: {"collision_api": api_present(stage.GetPrimAtPath(path), UsdPhysics.CollisionAPI), "rigid_body_api": api_present(stage.GetPrimAtPath(path), UsdPhysics.RigidBodyAPI)} for path in marker_paths}
    return {
        "type": "IsaacLab RigidObjectCfg + sim_utils.CuboidCfg",
        "box_prim_path": BOX_PRIM, "box_collider_prim_path": BOX_COLLIDER_PRIM,
        "box_prim_exists": bool(box_prim and box_prim.IsValid()), "box_collider_prim_exists": bool(collider_prim and collider_prim.IsValid()),
        "dimensions_m": BOX_DIMS_M, "center_world_m": placement["box_center_world_m"], "rear_plane_x_m": placement["box_rear_plane_x_m"],
        "grounded_bottom_z_m": 0.0, "collision_enabled_config": True, "collision_api_present": bool(collision_paths), "collision_prim_paths": collision_paths,
        "rigid_body_enabled_config": True, "rigid_body_schema_present": bool(rigid_paths), "rigid_body_prim_paths": rigid_paths,
        "physx_rigid_body_schema_present": bool(physx_rigid_paths), "physx_rigid_body_prim_paths": physx_rigid_paths,
        "kinematic_enabled_config": True, "kinematic_enabled_runtime": attr_value(rigid_api, "GetKinematicEnabledAttr"),
        "disable_gravity_config": True, "disable_gravity_runtime": attr_value(rigid_api, "GetDisableGravityAttr"),
        "contact_reporter_paths": contact_report_paths, "collider_contact_enabled_runtime": attr_value(collision_api, "GetCollisionEnabledAttr"),
        "robot_box_penetration_target_commanded": False, "attach_used": False, "push_used": False,
        "visual_only_markers_not_colliders": marker_schemas,
        "required_physics_contract": {
            "collision_enabled_yes": bool(collision_paths),
            "rigid_or_kinematic_schema_yes": bool(rigid_paths) and bool(physx_rigid_paths),
            "kinematic_yes": attr_value(rigid_api, "GetKinematicEnabledAttr") is True,
            "no_visual_only_box_used_as_collider": True,
        },
    }


def current_box_pairs(sensor, robot_filter_body_names: tuple[str, ...], time_s: float) -> list[dict]:
    """Read exact Box-root -> individual Robot rigid-body PhysX contacts.

    A Robot/.* wildcard resolves to multiple bodies and is rejected by this GPU
    contact-filter backend. The filter list is therefore the explicit, frozen
    runtime G1 body list. This preserves true box-to-link attribution without
    using a visual-only or synthetic collision object.
    """
    matrix = sensor.data.force_matrix_w
    if matrix is None:
        raise RuntimeError("BOX_ROBOT_FORCE_MATRIX_UNAVAILABLE")
    force_matrix = matrix[0].detach().cpu().numpy().astype(np.float64)
    if force_matrix.shape[1] != len(robot_filter_body_names):
        raise RuntimeError("BOX_ROBOT_FILTER_BODY_COUNT_MISMATCH")
    pairs = []
    for body_index, body_name in enumerate(sensor.body_names):
        for filter_index, robot_link in enumerate(robot_filter_body_names):
            vector = force_matrix[body_index, filter_index]
            force = float(np.linalg.norm(vector))
            if force <= CONTACT_EPS_N:
                continue
            pairs.append({
                "time_s": float(time_s), "box_body": str(body_name), "robot_link": str(robot_link),
                "contact_pair": f"{BOX_PRIM} <-> /World/envs/env_0/Robot/{robot_link}",
                "other_collider": f"/World/envs/env_0/Robot/{robot_link}",
                "filter_index": int(filter_index), "normal_force_N": force, "force_vector_world_N": vector,
                "link_attribution": "BOX_ROOT_FILTERED_TO_EXACT_ROBOT_RIGID_BODY",
                "physical_selected_palm_patch_contact": None,
                "contact_point_world_m": None,
            })
    return pairs


def exact_vertex_distance_audit(collision_shapes: list[dict], snapshots: list[dict], box_lower: np.ndarray, box_upper: np.ndarray) -> dict:
    per_link, per_group = {}, {}
    selected_indices = sorted(set(range(0, len(snapshots), EXACT_DISTANCE_CAPTURE_STRIDE)) | {max(0, len(snapshots) - 1)})
    for frame_index in selected_indices:
        snapshot = snapshots[frame_index]
        for shape in collision_shapes:
            rotation = quat_to_rotation_wxyz(snapshot["body_quat"][shape["body_index"]])
            world = shape["local_points"] @ rotation.T + snapshot["body_pos"][shape["body_index"]]
            distance, point, box_point = signed_vertex_distance(world, box_lower, box_upper)
            link, group = shape["link_name"], shape["group"]
            candidate = {
                "signed_distance_m": distance, "time_s": snapshot["time_s"], "source_prim": shape["source_prim"],
                "shape_id": shape["shape_id"], "group": group, "link_name": link,
                "robot_closest_vertex_world_m": point, "box_closest_point_world_m": box_point,
            }
            if link not in per_link or distance < per_link[link]["signed_distance_m"]:
                per_link[link] = candidate
            if group not in per_group or distance < per_group[group]["signed_distance_m"]:
                per_group[group] = candidate
    return {
        "method": "exact frozen USD collision-mesh vertices at 10Hz capture samples; 200Hz oriented-AABB monitor retained separately",
        "sample_count": len(selected_indices), "per_link": per_link, "per_group": per_group,
    }


def phase_stats(rows: list[dict], side: str) -> dict:
    values_by_key = {
        "surface_signed_distance_to_rear_plane_m": [row["palms"][side]["surface_signed_distance_to_rear_plane_m"] for row in rows],
        "normal_error_deg": [row["palms"][side]["normal_error_deg"] for row in rows],
        "distal_error_deg": [row["palms"][side]["distal_error_deg"] for row in rows],
        "patch_top_z_m": [row["palms"][side]["patch_top_z_m"] for row in rows],
        "patch_bottom_z_m": [row["palms"][side]["patch_bottom_z_m"] for row in rows],
    }
    return {key: {"median": float(np.median(values_)), "min": float(np.min(values_)), "max": float(np.max(values_))} for key, values_ in values_by_key.items()}


def overlay(image: np.ndarray, row: dict, box_contract_pass: bool, cv2) -> np.ndarray:
    left, right = row["palms"]["left"], row["palms"]["right"]
    pair_text = "NONE" if not row["box_pairs"] else ",".join(pair["robot_link"] for pair in row["box_pairs"])
    lines = [
        "REAL COLLIDER BOX | collision=YES rigid/kinematic=YES",
        f"t={row['time_s']:05.2f}s phase={row['phase']} cmd=(0,0,0)",
        f"box rear plane x={row['box_rear_plane_x_m']:+.3f}m z_contact=0.750m top=0.800m",
        f"L/R palm signed gap={left['surface_signed_distance_to_rear_plane_m']:+.3f}/{right['surface_signed_distance_to_rear_plane_m']:+.3f}m",
        f"L normal/distal={left['normal_error_deg']:.1f}/{left['distal_error_deg']:.1f}deg R={right['normal_error_deg']:.1f}/{right['distal_error_deg']:.1f}deg",
        f"L patch z={left['patch_bottom_z_m']:.3f}..{left['patch_top_z_m']:.3f} R={right['patch_bottom_z_m']:.3f}..{right['patch_top_z_m']:.3f}",
        f"box contact pair={pair_text} box disp={row['box_displacement_m']:.6f}m",
        f"root z={row['root_z_m']:.3f} qerr-max={row['upper_tracking_max_abs_rad']:.3f} contract={int(box_contract_pass)}",
        "PRECONTACT ONLY - no attach, push, or locomotion",
    ]
    panel = image.copy()
    cv2.rectangle(panel, (5, 5), (635, 13 + 17 * len(lines)), (0, 0, 0), -1)
    image = cv2.addWeighted(panel, 0.66, image, 0.34, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 21 + 17 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (85, 240, 85) if index == 0 else (245, 245, 245), 1, cv2.LINE_AA)
    return image


def run(args: argparse.Namespace) -> dict:
    run_root, video_root = args.run_root.resolve(), args.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    if sha256(ONNX) != EXPECTED_ONNX_SHA:
        raise RuntimeError("OFFICIAL_FROZEN_ONNX_SHA_MISMATCH")
    if sha256(FROZEN_USD) != EXPECTED_USD_SHA:
        raise RuntimeError("FROZEN_G1_USD_SHA_MISMATCH")

    candidate = load_candidate()
    frame_payload, physical_frame, frame_provenance = physical_frame_payload()
    palms = load_calibrated_palms(frame_payload)
    placement, expected = build_box_placement(candidate, palms, physical_frame)
    target_q = np.asarray(candidate["q_14d"], dtype=np.float32)
    placement_artifact = {
        "candidate_id": CANDIDATE_ID, "target_q_14d_full_precision": target_q,
        "candidate_static_provenance": str(STATIC_CANDIDATES),
        "physical_palm_calibration_provenance": frame_provenance,
        "placement": placement, "expected_static_target_surface": expected,
    }
    atomic_json(run_root / "calibrated_surface_box_placement.json", placement_artifact)

    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True).app
    sim, objects_to_clear = None, []
    try:
        import cv2
        import omni.usd
        import torch
        from pxr import Gf, PhysxSchema, UsdPhysics, UsdGeom
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, build_frame
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT

        status = {
            "STATUS": "RUNNING", "CURRENT_STAGE": "CP2C_RIGID_BOX_PRECONTACT_GEOMETRY_SANITY",
            "CANDIDATE": CANDIDATE_ID, "RUN_ROOT": str(run_root), "VIDEO_ROOT": str(video_root),
            "OFFICIAL_ONNX_FROZEN": "YES", "ONNX_SHA256": EXPECTED_ONNX_SHA,
            "PHYSICAL_BOX_USED": "YES", "VISUAL_ONLY_GHOST_BOX_USED_AS_COLLIDER": "NO",
            "BOX_ATTACH_USED": "NO", "PUSHING_STARTED": "NO", "TRAINING_STARTED": "NO", "IK_SEARCH_STARTED": "NO",
            "LOCOMOTION_COMMAND": [0.0, 0.0, 0.0], "ROOT_HEIGHT_COMMAND_M": ROOT_HEIGHT_COMMAND_M,
            "TIMELINE_S": {"default_stand": DEFAULT_STAND_S, "upper_transition": TRANSITION_S, "hold": HOLD_S},
        }
        atomic_json(run_root / "status.json", status)
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func(GROUND_PRIM, ground_cfg)
        actuators = {
            name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]))
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(FROZEN_USD), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
            # Same grounded FALCON initialization; the root command remains exactly 0.75.
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.80), joint_pos=initial_joint_pos), actuators=actuators,
        ))
        box_center = np.asarray(placement["box_center_world_m"], dtype=np.float64)
        box = RigidObject(RigidObjectCfg(
            prim_path=BOX_PRIM,
            spawn=sim_utils.CuboidCfg(
                size=tuple(BOX_DIMS_M),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.60, dynamic_friction=0.50, restitution=0.0, friction_combine_mode="average", restitution_combine_mode="average"),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.61, 0.36, 0.13)), activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(box_center), rot=(1.0, 0.0, 0.0, 0.0)),
        ))
        left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
        right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
        all_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/.*"))
        # Box-root filters are genuine PhysX contact reporters. The backend requires
        # exact one-body expressions rather than a Robot/.* wildcard.
        box_robot_contacts = ContactSensor(ContactSensorCfg(
            prim_path=BOX_PRIM,
            filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name}" for name in ROBOT_CONTACT_BODY_NAMES],
            history_length=1,
        ))

        def camera_cfg(path: str) -> CameraCfg:
            return CameraCfg(prim_path=path, update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)))

        overview_camera = Camera(camera_cfg("/World/CP2C3_OverviewCamera"))
        side_camera = Camera(camera_cfg("/World/CP2C3_SideCamera"))
        front_camera = Camera(camera_cfg("/World/CP2C3_FrontCamera"))
        objects_to_clear = [robot, box, left_foot, right_foot, all_contacts, box_robot_contacts, overview_camera, side_camera, front_camera]
        stage = omni.usd.get_context().get_stage()
        marker_paths = add_visual_markers(stage, placement, expected, Gf, UsdGeom)
        sim.reset()
        for item in objects_to_clear:
            item.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
            raise RuntimeError("FALCON_ARTICULATION_MAPPING_OR_ROOT_CONTRACT_FAILED")
        overview_camera.set_world_poses_from_view(torch.tensor([[2.55, 2.65, 1.85]], device=sim.device), torch.tensor([[0.55, 0.0, 0.55]], device=sim.device))
        side_camera.set_world_poses_from_view(torch.tensor([[0.25, 2.85, 1.20]], device=sim.device), torch.tensor([[0.55, 0.0, 0.68]], device=sim.device))
        front_camera.set_world_poses_from_view(torch.tensor([[-2.55, 0.0, 1.18]], device=sim.device), torch.tensor([[0.48, 0.0, 0.67]], device=sim.device))
        initial_box_state = box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
        box_contract_record = box_contract(stage, UsdPhysics, PhysxSchema, placement, marker_paths)
        force_matrix = box_robot_contacts.data.force_matrix_w
        if force_matrix is None:
            raise RuntimeError("BOX_ROBOT_CONTACT_SENSOR_FORCE_MATRIX_MISSING")
        sensor_audit = {
            "measurement": "real PhysX ContactReporter at RigidObject root Box filtered to robot hierarchy",
            "box_robot_sensor_prim_path": box_robot_contacts.cfg.prim_path,
            "box_robot_filter_paths": list(box_robot_contacts.cfg.filter_prim_paths_expr),
            "box_robot_body_names": list(box_robot_contacts.body_names),
            "box_robot_force_matrix_shape": list(force_matrix.shape),
            "box_robot_backend_filter_count": int(box_robot_contacts.contact_physx_view.filter_count),
            "box_robot_contact_positions_available": box_robot_contacts.data.contact_pos_w is not None,
            "gpu_mesh_collider_reverse_filter_supported": False,
            "filter_index_to_robot_link": list(ROBOT_CONTACT_BODY_NAMES),
            "per_robot_link_attribution": "EXACT_FROZEN_G1_RIGID_BODY_FILTERS",
        }
        sensor_audit["box_root_to_robot_per_link_pair_resolution"] = bool(
            sensor_audit["box_robot_backend_filter_count"] == len(ROBOT_CONTACT_BODY_NAMES)
            and sensor_audit["box_robot_body_names"] == ["Box"]
            and sensor_audit["box_robot_force_matrix_shape"] == [1, 1, len(ROBOT_CONTACT_BODY_NAMES), 3]
        )
        if not sensor_audit["box_root_to_robot_per_link_pair_resolution"]:
            raise RuntimeError(f"BOX_ROBOT_PER_LINK_SENSOR_CONTRACT_FAILED:{sensor_audit}")
        atomic_json(run_root / "box_contact_sensor_audit.json", sensor_audit)
        atomic_json(run_root / "box_physics_collider_provenance.json", box_contract_record)

        body_names = tuple(robot.body_names)
        if body_names != ROBOT_CONTACT_BODY_NAMES:
            raise RuntimeError(f"FROZEN_G1_CONTACT_BODY_ORDER_MISMATCH:{body_names}")
        collision_shapes = load_collision_shapes(body_names)
        hand_indices = {side: body_names.index(f"{side}_rubber_hand") for side in ("left", "right")}
        pelvis_index = body_names.index("pelvis")
        box_lower = np.asarray([placement["box_rear_plane_x_m"], -BOX_DIMS_M[1] / 2.0, 0.0], dtype=np.float64)
        box_upper = box_lower + BOX_DIMS_M
        frame_dirs = {name: run_root / "frames" / name for name in ("overview", "side", "front")}
        for path in frame_dirs.values():
            path.mkdir(parents=True, exist_ok=True)
        policy = OnnxReferencePolicy(ONNX)
        if policy.input_name != "actor_obs" or policy.output_name != "action":
            raise RuntimeError("OFFICIAL_ONNX_IO_CONTRACT_FAILED")
        history, previous_action, target_official = ObservationHistory.zeros(), np.zeros(29, dtype=np.float32), DEFAULT_JOINT_POS.copy()
        captured_rows, snapshots, contact_events = [], [], []
        group_aabb_min = {group: init_distance_record() for group in ("hand_full", "wrist_forearm", "knee", "shin", "thigh", "pelvis", "torso", "other_nonphysical")}
        link_aabb_min, per_pair_peak = {}, {}
        fall, fall_reasons, box_displacements, frames_written, upper_error_max = False, [], [], 0, 0.0

        for step in range(TOTAL_STEPS):
            t = step * DT
            if t < DEFAULT_STAND_S:
                phase, q_ref = "DEFAULT_STAND", DEFAULT_JOINT_POS[15:].copy()
            elif t < DEFAULT_STAND_S + TRANSITION_S:
                phase = "SLOW_UPPER_TRANSITION"
                alpha = smoothstep((t - DEFAULT_STAND_S) / TRANSITION_S)
                q_ref = (1.0 - alpha) * DEFAULT_JOINT_POS[15:] + alpha * target_q
            else:
                phase, q_ref = "XB0P34_PRECONTACT_HOLD", target_q.copy()
            if step % DECIMATION == 0:
                q_now_official = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                dq_now_official = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)[np.asarray(ISAACLAB_TO_OFFICIAL)]
                fields = {
                    "actions": previous_action, "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                    "command_ang_vel": np.zeros(1, dtype=np.float32), "command_base_height": np.asarray([ROOT_HEIGHT_COMMAND_M], dtype=np.float32),
                    "command_lin_vel": np.zeros(2, dtype=np.float32), "command_stand": np.zeros(1, dtype=np.float32),
                    "command_waist_dofs": np.zeros(3, dtype=np.float32), "dof_pos": q_now_official - DEFAULT_JOINT_POS,
                    "dof_vel": dq_now_official, "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                    "ref_upper_dof_pos": np.asarray(q_ref, dtype=np.float32),
                }
                previous_action = policy(history.push(build_frame(fields)))[0]
                target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                target_official[15:] = np.clip(np.asarray(q_ref, dtype=np.float32) + ACTION_SCALE * previous_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
            robot.set_joint_position_target(torch.tensor(target_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device).unsqueeze(0))
            robot.write_data_to_sim()
            sim.step(render=True)
            step_dt = sim.get_physics_dt()
            for item in (robot, box, left_foot, right_foot, all_contacts, box_robot_contacts, overview_camera, side_camera, front_camera):
                item.update(step_dt)
            root = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            roll, pitch, _ = rpy_wxyz(root_quat)
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            q_actual = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray(ISAACLAB_TO_OFFICIAL)]
            upper_error = q_actual[15:] - np.asarray(q_ref, dtype=np.float64)
            upper_error_max = max(upper_error_max, float(np.max(np.abs(upper_error))))
            actual_box_state = box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
            box_displacement = float(np.linalg.norm(actual_box_state[:3] - initial_box_state[:3]))
            box_displacements.append(box_displacement)
            if root[2] < 0.55 and "ROOT_HEIGHT_BELOW_0P55" not in fall_reasons:
                fall, fall_reasons = True, fall_reasons + ["ROOT_HEIGHT_BELOW_0P55"]
            if max(abs(roll), abs(pitch)) > math.radians(45.0) and "ROOT_TILT_OVER_45DEG" not in fall_reasons:
                fall, fall_reasons = True, fall_reasons + ["ROOT_TILT_OVER_45DEG"]

            palms_now, selected_surface_world = {}, {}
            for side in ("left", "right"):
                hand_index = hand_indices[side]
                body_rotation = quat_to_rotation_wxyz(body_quat[hand_index])
                anchor = body_pos[hand_index] + body_rotation @ physical_frame[side]["offset"]
                patch_rotation = body_rotation @ physical_frame[side]["rotation"]
                surface_world = body_pos[hand_index] + surface_vertices(palms[side]) @ body_rotation.T
                selected_surface_world[side] = surface_world
                closest = surface_world[int(np.argmax(surface_world[:, 0]))]
                box_point = np.asarray([box_lower[0], np.clip(closest[1], box_lower[1], box_upper[1]), np.clip(closest[2], box_lower[2], box_upper[2])], dtype=np.float64)
                palms_now[side] = {
                    "anchor_xyz_world_m": anchor, "palm_normal_world": patch_rotation[:, 0], "distal_world": patch_rotation[:, 2],
                    "normal_error_deg": angle_deg(patch_rotation[:, 0], DESIRED_NORMAL), "distal_error_deg": angle_deg(patch_rotation[:, 2], DESIRED_DISTAL),
                    "surface_signed_distance_to_rear_plane_m": float(box_lower[0] - closest[0]),
                    "surface_closest_point_world_m": closest, "box_closest_point_world_m": box_point,
                    "patch_top_z_m": float(surface_world[:, 2].max()), "patch_bottom_z_m": float(surface_world[:, 2].min()),
                    "hands_in_front": bool(anchor[0] > body_pos[pelvis_index][0]),
                }
            box_pairs = current_box_pairs(box_robot_contacts, ROBOT_CONTACT_BODY_NAMES, (step + 1) * DT)
            for pair in box_pairs:
                key = (pair["robot_link"], pair["filter_index"])
                if key not in per_pair_peak or pair["normal_force_N"] > per_pair_peak[key]["normal_force_N"]:
                    per_pair_peak[key] = dict(pair)
                contact_events.append(pair)
            for shape in collision_shapes:
                rotation = quat_to_rotation_wxyz(body_quat[shape["body_index"]])
                corners = shape["local_aabb_corners"] @ rotation.T + body_pos[shape["body_index"]]
                distance = signed_aabb_distance(corners.min(axis=0), corners.max(axis=0), box_lower, box_upper)
                update_record(group_aabb_min[shape["group"]], distance, (step + 1) * DT, shape["link_name"], shape["source_prim"])
                link_aabb_min.setdefault(shape["link_name"], init_distance_record())
                update_record(link_aabb_min[shape["link_name"]], distance, (step + 1) * DT, shape["link_name"], shape["source_prim"])
            if step % VIDEO_STRIDE == 0:
                row = {
                    "time_s": (step + 1) * DT, "step": step, "phase": phase, "root_xyz_m": root, "root_z_m": float(root[2]),
                    "root_roll_rad": float(roll), "root_pitch_rad": float(pitch), "command_vx_vy_wz": [0.0, 0.0, 0.0],
                    "root_height_command_m": ROOT_HEIGHT_COMMAND_M, "upper_q_ref_14d": np.asarray(q_ref, dtype=np.float64),
                    "upper_q_actual_14d": q_actual[15:], "upper_tracking_max_abs_rad": float(np.max(np.abs(upper_error))),
                    "palms": palms_now, "box_pairs": box_pairs, "box_rear_plane_x_m": float(box_lower[0]), "box_displacement_m": box_displacement,
                    "box_state_world": actual_box_state, "left_foot_force_N": float(torch.linalg.vector_norm(left_foot.data.net_forces_w[0]).item()),
                    "right_foot_force_N": float(torch.linalg.vector_norm(right_foot.data.net_forces_w[0]).item()),
                    "group_aabb_signed_distance_m": {key: value["signed_distance_m"] for key, value in group_aabb_min.items()},
                    "fall": fall, "finite": bool(np.isfinite(root).all() and np.isfinite(body_pos).all() and np.isfinite(q_actual).all() and np.isfinite(actual_box_state).all()),
                }
                captured_rows.append(row)
                snapshots.append({"time_s": row["time_s"], "body_pos": body_pos.copy(), "body_quat": body_quat.copy()})
                for name, camera in (("overview", overview_camera), ("side", side_camera), ("front", front_camera)):
                    image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3], cv2.COLOR_RGB2BGR)
                    image = overlay(image, row, all(box_contract_record["required_physics_contract"].values()), cv2)
                    output = frame_dirs[name] / f"frame_{frames_written + 1:06d}.png"
                    if not cv2.imwrite(str(output), image):
                        raise RuntimeError(f"VIDEO_FRAME_WRITE_FAILED:{output}")
                frames_written += 1
            if step % 200 == 0:
                atomic_json(run_root / "heartbeat.json", {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": phase, "step": step, "total_steps": TOTAL_STEPS, "frames_written": frames_written, "box_contact_pairs": len(contact_events)})

        np.savez_compressed(run_root / "capture_body_pose_snapshots.npz", time_s=np.asarray([item["time_s"] for item in snapshots], dtype=np.float64), body_pos=np.asarray([item["body_pos"] for item in snapshots], dtype=np.float64), body_quat=np.asarray([item["body_quat"] for item in snapshots], dtype=np.float64))
        exact_distances = exact_vertex_distance_audit(collision_shapes, snapshots, box_lower, box_upper)
        atomic_json(run_root / "robot_box_collision_distance_audit.json", {"aabb_200hz_minimums": {"per_group": group_aabb_min, "per_link": link_aabb_min}, "exact_vertex_10hz_minimums": exact_distances})
        videos = {}
        for name in ("overview", "side", "front"):
            output = video_root / f"{name}.mp4"
            encode_frames(frame_dirs[name], output)
            videos[name] = {"path": str(output), "ffprobe": ffprobe_check(output), "decode": decode_check(output, cv2)}
        video_complete = all(item["decode"]["frame_count"] == int(round(TOTAL_S * VIDEO_FPS)) and all(item["decode"]["first_middle_last_decoded"]) for item in videos.values())
        hold_rows = [row for row in captured_rows if row["phase"] == "XB0P34_PRECONTACT_HOLD"]
        if not hold_rows:
            raise RuntimeError("PRECONTACT_HOLD_ROWS_MISSING")
        palm_summary = {side: phase_stats(hold_rows, side) for side in ("left", "right")}
        palm_min_gap = min(palm_summary[side]["surface_signed_distance_to_rear_plane_m"]["min"] for side in ("left", "right"))
        per_group_exact = exact_distances["per_group"]
        nonphysical_groups = ("wrist_forearm", "knee", "shin", "thigh", "pelvis", "torso", "other_nonphysical")
        nearer_nonphysical = {group: per_group_exact[group] for group in nonphysical_groups if group in per_group_exact and per_group_exact[group]["signed_distance_m"] < palm_min_gap}
        unexpected_pairs = [{
            **pair,
            "reason": "PRECONTACT_TARGET_IS_20MM_OUTSIDE_REAL_PALM_SURFACE; any measured box contact is unexpected",
        } for pair in per_pair_peak.values()]
        physical_hand_pairs = [
            pair for pair in per_pair_peak.values()
            if pair["robot_link"] in ("left_rubber_hand", "right_rubber_hand")
        ]
        target_z_top_risk = {side: bool(expected[side]["top_edge_at_z_contact_0p75"]) for side in ("left", "right")}
        surface_penetration = any(palm_summary[side]["surface_signed_distance_to_rear_plane_m"]["min"] < -1.0e-4 for side in ("left", "right"))
        actual_semantics = all(np.dot(np.asarray(row["palms"][side]["palm_normal_world"]), DESIRED_NORMAL) > 0.0 and np.dot(np.asarray(row["palms"][side]["distal_world"]), DESIRED_DISTAL) > 0.0 and row["palms"][side]["hands_in_front"] for row in hold_rows for side in ("left", "right"))
        status_reasons = []
        if not all(box_contract_record["required_physics_contract"].values()):
            status_reasons.append("BOX_COLLIDER_OR_KINEMATIC_SCHEMA_CONTRACT_FAILED")
        if frames_written != int(round(TOTAL_S * VIDEO_FPS)) or not video_complete:
            status_reasons.append("FULL_9S_VIDEO_EVIDENCE_INCOMPLETE")
        if fall:
            status_reasons.append("ROBOT_FALL_OR_BAD_TILT")
        if surface_penetration:
            status_reasons.append("PHYSICAL_PALM_SURFACE_PENETRATED_REAR_PLANE")
        if unexpected_pairs:
            status_reasons.append("UNEXPECTED_REAL_BOX_ROBOT_CONTACT_DURING_PRECONTACT")
        if nearer_nonphysical:
            status_reasons.append("NONPHYSICAL_LINK_GEOMETRICALLY_CLOSER_THAN_PALM_SURFACE")
        if any(target_z_top_risk.values()):
            status_reasons.append("Z_CONTACT_0P75_PALM_PATCH_TOP_EXCEEDS_BOX_TOP")
        if not actual_semantics:
            status_reasons.append("PHYSICAL_PALM_FACING_OR_FRONT_SEMANTICS_LOST")
        if max(box_displacements, default=float("inf")) > 1e-5:
            status_reasons.append("KINEMATIC_BOX_MOVED")
        geometry_status = "PASS" if not status_reasons else "FAIL"
        compact_rows = [{
            "time_s": row["time_s"], "phase": row["phase"], "root_z_m": row["root_z_m"], "upper_tracking_max_abs_rad": row["upper_tracking_max_abs_rad"],
            "left_surface_signed_distance_m": row["palms"]["left"]["surface_signed_distance_to_rear_plane_m"], "right_surface_signed_distance_m": row["palms"]["right"]["surface_signed_distance_to_rear_plane_m"],
            "left_normal_error_deg": row["palms"]["left"]["normal_error_deg"], "right_normal_error_deg": row["palms"]["right"]["normal_error_deg"],
            "left_distal_error_deg": row["palms"]["left"]["distal_error_deg"], "right_distal_error_deg": row["palms"]["right"]["distal_error_deg"],
            "left_patch_bottom_z_m": row["palms"]["left"]["patch_bottom_z_m"], "left_patch_top_z_m": row["palms"]["left"]["patch_top_z_m"],
            "right_patch_bottom_z_m": row["palms"]["right"]["patch_bottom_z_m"], "right_patch_top_z_m": row["palms"]["right"]["patch_top_z_m"],
            "box_pair_count": len(row["box_pairs"]), "box_displacement_m": row["box_displacement_m"], "fall": row["fall"],
        } for row in captured_rows]
        with (run_root / "precontact_telemetry_40hz.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(compact_rows[0]))
            writer.writeheader()
            writer.writerows(compact_rows)
        atomic_json(run_root / "precontact_telemetry_40hz.json", {"rows": captured_rows})
        summary = {
            "stage": "CP2C_RIGID_BOX_PRECONTACT_GEOMETRY_SANITY", "candidate_id": CANDIDATE_ID, "target_q_14d_full_precision": target_q,
            "run_root": str(run_root), "video_root": str(video_root), "official_frozen_onnx": str(ONNX), "official_onnx_sha256": EXPECTED_ONNX_SHA,
            "official_commit": OFFICIAL_COMMIT, "frozen_g1_usd": str(FROZEN_USD), "frozen_g1_usd_sha256": EXPECTED_USD_SHA,
            "control_contract": {
                "root_height_command_m": ROOT_HEIGHT_COMMAND_M, "locomotion_command_vx_vy_wz": [0.0, 0.0, 0.0],
                "timeline_s": {"default_stand": DEFAULT_STAND_S, "upper_transition": TRANSITION_S, "hold": HOLD_S},
                "pd_and_mapping": "reused official FALCON Isaac Lab actuator gains and OFFICIAL_TO_ISAACLAB mapping",
                "no_attach": True, "no_push": True, "no_training": True, "no_ik_search": True,
            },
            "box_physics_collider_provenance": box_contract_record, "box_contact_sensor_provenance": sensor_audit,
            "calibrated_surface_box_placement": placement_artifact, "physical_palm_hold_summary": palm_summary,
            "palm_patch_reference_at_z_contact_0p75": {side: {"top_z_m": expected[side]["reference_center_z_0p75_top_m"], "bottom_z_m": expected[side]["reference_center_z_0p75_bottom_m"], "top_exceeds_box_top": target_z_top_risk[side]} for side in ("left", "right")},
            "all_robot_link_min_distances_to_box": exact_distances["per_link"],
            "required_group_min_distances_to_box": {group: exact_distances["per_group"].get(group) for group in ("wrist_forearm", "knee", "shin", "thigh", "pelvis", "torso")},
            "robot_link_aabb_200hz_minimums": link_aabb_min, "group_aabb_200hz_minimums": group_aabb_min,
            "nonphysical_links_closer_than_palm_surface": nearer_nonphysical, "real_box_contact_pair_peaks": list(per_pair_peak.values()),
            "unexpected_contact_pairs": unexpected_pairs, "physical_selected_palm_contact_pairs": physical_hand_pairs,
            "contact_event_count_200hz": len(contact_events), "box_displacement_max_m": max(box_displacements, default=float("nan")),
            "fall": fall, "fall_reasons": fall_reasons, "upper_tracking_max_abs_rad": upper_error_max,
            "videos": videos, "video_frames_expected": int(round(TOTAL_S * VIDEO_FPS)), "video_frames_written": frames_written,
            "PRECONTACT_GEOMETRY_STATUS": geometry_status, "status_reasons": status_reasons,
        }
        atomic_json(run_root / "cp2c_rigid_box_precontact_geometry_sanity.json", summary)
        atomic_json(video_root / "cp2c_rigid_box_precontact_geometry_sanity.json", summary)
        status.update({"STATUS": "COMPLETE", "PRECONTACT_GEOMETRY_STATUS": geometry_status, "STATUS_REASONS": status_reasons, "VIDEO_FRAMES_WRITTEN": frames_written, "BOX_CONTACT_EVENT_COUNT": len(contact_events)})
        atomic_json(run_root / "status.json", status)
        print(f"RUN_ROOT={run_root}\nOVERVIEW_VIDEO={videos['overview']['path']}\nSIDE_VIDEO={videos['side']['path']}\nFRONT_VIDEO={videos['front']['path']}\nPRECONTACT_GEOMETRY_STATUS={geometry_status}", flush=True)
        return summary
    except BaseException as exc:
        # Persist the precise failure before Isaac Sim cleanup, whose teardown can
        # otherwise obscure Python stderr in headless execution.
        failure = {
            "stage": "CP2C_RIGID_BOX_PRECONTACT_GEOMETRY_SANITY",
            "candidate_id": CANDIDATE_ID,
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }
        atomic_json(run_root / "failure.json", failure)
        try:
            existing_status = json.loads((run_root / "status.json").read_text()) if (run_root / "status.json").exists() else {}
            existing_status.update({"STATUS": "FAILED", "FAILURE": f"{type(exc).__name__}:{exc}"})
            atomic_json(run_root / "status.json", existing_status)
        except Exception:
            pass
        raise
    finally:
        for item in objects_to_clear:
            try:
                item._clear_callbacks()
                item._invalidate_initialize_callback(None)
            except Exception:
                pass
        try:
            if sim is not None:
                sim.stop()
                sim.clear_all_callbacks()
                sim.clear_instance()
        except Exception:
            pass
        try:
            app.close(wait_for_replicator=False, skip_cleanup=False)
        except Exception:
            pass
        gc.collect()


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"cp2c_rigid_box_precontact_geometry_sanity_{stamp}")
    parser.add_argument("--video-root", type=Path, default=VIDEOS / f"cp2c_rigid_box_precontact_geometry_sanity_{stamp}")
    args = parser.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
