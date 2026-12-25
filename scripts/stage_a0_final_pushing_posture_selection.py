#!/usr/bin/env python3
"""Final bounded static Stage-A pushing-posture selection.

Exactly the 12 user-approved combinations are considered:
  z in {0.70, 0.72, 0.74} m and beta in {0, 4, 6, 8} degrees.

The CP2C real-box/world/root transform is immutable.  The only optimized
variables are the 14 arm joints for each fixed waist pitch.  A real Isaac Lab
kinematic RigidObject cuboid is then instantiated at that same frozen pose
with collision enabled.  This program starts neither locomotion nor pushing
nor training.  It uses a 20 mm physical-palm precontact gap, exactly as the
CP2C placement did, so the candidate target is a calibrated real selected
palm surface rather than a synthetic link frame.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"

BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
HALF_SEPARATION = 0.18
ROOT_HEIGHT_COMMAND_M = 0.75
PRECONTACT_SURFACE_GAP_M = 0.020
Z_VALUES_M = (0.70, 0.72, 0.74)
BETA_VALUES_DEG = (0.0, 4.0, 6.0, 8.0)
Q72_HEIGHT_TOLERANCE_M = 0.010  # inherited Stage-A Q72 provisional requirement
PHYSICAL_AXIS_TOLERANCE_DEG = 10.0  # existing physical-palm hard semantic gate
VIDEO_FPS = 30.0
GRID_SECONDS = 6.0
TOP_VIDEO_SECONDS = 3.0


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (bool, str)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.0e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def quat_to_rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = unit(np.asarray(quaternion, dtype=np.float64))
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return unit(np.asarray([
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ]))
    index = int(np.argmax(np.diag(matrix)))
    if index == 0:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        q = np.asarray([(matrix[2, 1] - matrix[1, 2]) / scale, 0.25 * scale, (matrix[0, 1] + matrix[1, 0]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale])
    elif index == 1:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        q = np.asarray([(matrix[0, 2] - matrix[2, 0]) / scale, (matrix[0, 1] + matrix[1, 0]) / scale, 0.25 * scale, (matrix[1, 2] + matrix[2, 1]) / scale])
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        q = np.asarray([(matrix[1, 0] - matrix[0, 1]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale, (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale])
    return unit(q)


def selected_surface_indices(palm: dict) -> np.ndarray:
    triangles = np.asarray(palm["triangles"], dtype=np.int64)
    selected = np.asarray(palm["surface_triangle_indices"], dtype=np.int64)
    return np.unique(triangles[selected].reshape(-1))


def physical_target_definition(palms: dict, patches: dict, rear_x: float, z_target: float) -> dict:
    """Target calibrated patch centres so their forwardmost real vertices are
    nominally 20 mm outside the immutable rear plane under the requested
    +x/-z palm orientation.  This is a deterministic geometry conversion, not
    a third search variable.
    """
    per_side = {}
    for side, y in (("left", HALF_SEPARATION), ("right", -HALF_SEPARATION)):
        ids = selected_surface_indices(palms[side])
        points = np.asarray(palms[side]["points"], dtype=np.float64)[ids]
        center = np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64)
        frame = np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        local = (points - center[None, :]) @ frame
        forward_extent = float(local[:, 0].max())
        per_side[side] = {
            "anchor_target_world_m": np.asarray([rear_x - PRECONTACT_SURFACE_GAP_M - forward_extent, y, z_target], dtype=np.float64),
            "selected_surface_forward_extent_from_anchor_m": forward_extent,
            "selected_surface_patch_coordinates_min_m": local.min(axis=0),
            "selected_surface_patch_coordinates_max_m": local.max(axis=0),
            "nominal_forwardmost_surface_gap_to_rear_plane_m": PRECONTACT_SURFACE_GAP_M,
        }
    return {
        "target_z_m": float(z_target),
        "rear_plane_x_m": float(rear_x),
        "half_separation_m": HALF_SEPARATION,
        "precontact_surface_gap_m": PRECONTACT_SURFACE_GAP_M,
        "method": "fixed rear-plane physical-palm selected-surface support extent under requested +x normal; no box/root/feet translation",
        "left": per_side["left"],
        "right": per_side["right"],
    }


def candidate_id(z: float, beta: float) -> str:
    return f"Z{int(round(z * 100)):03d}_BETA{int(round(beta)):02d}"


def build_preliminary(run_root: Path) -> dict:
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import cp2b_physical_palm_frame_calibration as calibration
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import stage_a0_static_audit as a0

    if not ONNX.exists() or sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_FROZEN_ONNX_SHA_MISMATCH")
    pin_module, search, _calib, cp2c_from_a0, default_q, body_order, joint_order, effort_raw, _qlo, _qhi = a0.import_context()
    if pin_module is not pin or cp2c_from_a0 is not cp2c:
        raise RuntimeError("STAGE_A0_IMPORTED_CONTEXT_MISMATCH")
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    if model.nq != 29 or tuple(model.names[1:]) != tuple(joint_order):
        raise RuntimeError("FULL_G1_PINOCCHIO_JOINT_ORDER_MISMATCH")
    body_names = tuple(cp2c.ROBOT_CONTACT_BODY_NAMES)
    frozen = a0.load_frozen_geometry(cp2c, body_names)
    lower_q, lower_recovery = a0.solve_frozen_leg_configuration(pin, model, data, frozen, default_q)
    r_wb = np.asarray(frozen["robot_root_pelvis"]["T_WB"], dtype=np.float64)[:3, :3]
    p_wb = np.asarray(frozen["robot_root_pelvis"]["position_world_m"], dtype=np.float64)
    _, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    patches = search.make_patches(palms)
    geom, geom_data = a0.build_full_collision_model(pin, model)
    a0.EFFORT_RAW_PLACEHOLDER = effort_raw
    seed = a0.load_xb034_seed()
    rear_x = float(frozen["box"]["rear_plane_x_m"])

    candidates = []
    for z_target in Z_VALUES_M:
        geometry_target = physical_target_definition(palms, patches, rear_x, z_target)
        target = {
            "left": np.asarray(geometry_target["left"]["anchor_target_world_m"], dtype=np.float64),
            "right": np.asarray(geometry_target["right"]["anchor_target_world_m"], dtype=np.float64),
        }
        for beta in BETA_VALUES_DEG:
            row = a0.solve_beta(
                pin,
                model,
                data,
                geom,
                geom_data,
                lower_q,
                math.radians(beta),
                seed,
                patches,
                palms,
                r_wb,
                p_wb,
                target,
            )
            row.update({
                "candidate_id": candidate_id(z_target, beta),
                "target_z_m": float(z_target),
                "target_beta_deg": float(beta),
                "physical_palm_precontact_target": geometry_target,
                "local_ik_budget": "exactly one bounded upper-arm local solve from existing CP2C_XB0p34 full-precision upper14 seed",
            })
            candidates.append(row)

    for z_target in Z_VALUES_M:
        control = next(item for item in candidates if item["target_z_m"] == z_target and item["target_beta_deg"] == 0.0)
        for item in (row for row in candidates if row["target_z_m"] == z_target):
            item["shoulder_forward_displacement_relative_same_z_beta0_m"] = {
                side: float(item["pinocchio_physical_palm_fk"][side]["shoulder_xyz_world_m"][0] - control["pinocchio_physical_palm_fk"][side]["shoulder_xyz_world_m"][0])
                for side in ("left", "right")
            }

    frozen_compact = dict(frozen)
    frozen_compact.pop("body_snapshot")
    return {
        "stage": "STAGE_A0_FINAL_PUSHING_POSTURE_SELECTION",
        "run_root": str(run_root),
        "control_contract": {
            "candidate_count": 12,
            "allowed_z_m": list(Z_VALUES_M),
            "allowed_beta_deg": list(BETA_VALUES_DEG),
            "box_dimensions_m": BOX_DIMS,
            "box_motion": False,
            "locomotion_started": False,
            "pushing_started": False,
            "attach_started": False,
            "training_started": False,
            "root_height_command_m": ROOT_HEIGHT_COMMAND_M,
            "feet_pelvis_root_transform": "frozen from CP2C initial real-collider snapshot",
            "box_transform": "frozen from CP2C real kinematic collider placement",
            "ik_scope": "one local upper-arm solve per fixed (z,beta); no global/grid/multistart IK",
            "official_frozen_onnx_sha256": ONNX_SHA256,
        },
        "frozen_feet_box_standoff": frozen_compact,
        "lower_body_freeze_recovery": lower_recovery,
        "calibrated_palm_frame": {
            "source": str(FRAME_JSON),
            "convention": "existing sign-disambiguated physical frame used by Stage A0 and CP2C; no synthetic palm frame",
        },
        "hard_gate_provenance": {
            "height_tolerance_m": Q72_HEIGHT_TOLERANCE_M,
            "height_tolerance_note": "Inherited from the immediately preceding Stage-A Q72 provisional geometry criterion.",
            "axis_tolerance_deg": PHYSICAL_AXIS_TOLERANCE_DEG,
            "axis_tolerance_note": "Existing physical-palm semantic gate reused; not newly invented.",
            "real_box_precontact_gap_m": PRECONTACT_SURFACE_GAP_M,
        },
        "candidates_pre_real_collider": candidates,
        "physics_started": False,
        "training_started": False,
    }


def add_visual_cube(stage, path: str, center, size, color, opacity, Gf, UsdGeom):
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    translate = xform.AddTranslateOp()
    translate.Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])
    return translate


def static_group(link: str) -> str:
    name = link.lower()
    if "rubber_hand" in name:
        return "physical_hand_full"
    if "shoulder" in name:
        return "upper_arm"
    if "elbow" in name:
        return "elbow"
    if "wrist_yaw" in name:
        return "wrist"
    if "wrist" in name:
        return "forearm"
    if "knee" in name:
        return "knee"
    if "hip" in name or "thigh" in name:
        return "thigh"
    if "ankle_roll" in name or "foot" in name:
        return "foot"
    if "ankle" in name or "shin" in name:
        return "shin"
    if "pelvis" in name:
        return "pelvis"
    if "torso" in name or "waist" in name or "head" in name:
        return "torso"
    return "other_nonpalm"


def update_min(records: dict, key: str, item: dict) -> None:
    if key not in records or float(item["signed_distance_m"]) < float(records[key]["signed_distance_m"]):
        records[key] = item


def create_physical_frame() -> dict:
    payload = json.loads(FRAME_JSON.read_text())
    result = {}
    for side in ("left", "right"):
        frame = np.asarray(payload[side]["frame_from_link"], dtype=np.float64).copy()
        frame[:, 0] *= -1.0
        frame[:, 1] *= -1.0
        if not np.allclose(frame.T @ frame, np.eye(3), atol=2e-6) or np.linalg.det(frame) <= 0.0:
            raise RuntimeError(f"CALIBRATED_PHYSICAL_FRAME_INVALID:{side}")
        result[side] = {"offset": np.asarray(payload[side]["p_palm_local"], dtype=np.float64), "rotation": frame}
    return result


def physical_palm_measurement(
    side: str,
    body_pos: np.ndarray,
    body_quat: np.ndarray,
    body_names: tuple[str, ...],
    palms: dict,
    frame: dict,
    cp2c,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    target: np.ndarray,
) -> tuple[dict, np.ndarray]:
    hand_index = body_names.index(f"{side}_rubber_hand")
    rotation = quat_to_rotation_wxyz(body_quat[hand_index])
    anchor = body_pos[hand_index] + rotation @ frame[side]["offset"]
    patch_rotation = rotation @ frame[side]["rotation"]
    ids = selected_surface_indices(palms[side])
    surface = body_pos[hand_index] + np.asarray(palms[side]["points"], dtype=np.float64)[ids] @ rotation.T
    distance, point, box_point = cp2c.signed_vertex_distance(surface, box_lower, box_upper)
    return {
        "anchor_xyz_world_m": anchor,
        "target_anchor_xyz_world_m": target,
        "position_residual_vector_m": anchor - target,
        "position_residual_m": float(np.linalg.norm(anchor - target)),
        "normal_world": patch_rotation[:, 0],
        "distal_world": patch_rotation[:, 2],
        "normal_error_deg": angle_deg(patch_rotation[:, 0], np.asarray([1.0, 0.0, 0.0])),
        "distal_error_deg": angle_deg(patch_rotation[:, 2], np.asarray([0.0, 0.0, -1.0])),
        "surface_signed_distance_to_box_m": float(distance),
        "surface_closest_vertex_world_m": point,
        "box_closest_point_world_m": box_point,
        "surface_x_min_m": float(surface[:, 0].min()),
        "surface_x_max_m": float(surface[:, 0].max()),
        "surface_y_min_m": float(surface[:, 1].min()),
        "surface_y_max_m": float(surface[:, 1].max()),
        "palm_patch_bottom_z_m": float(surface[:, 2].min()),
        "palm_patch_top_z_m": float(surface[:, 2].max()),
        "hands_in_front_of_pelvis": bool(anchor[0] > body_pos[body_names.index("pelvis")][0]),
    }, surface


def overlay(image: np.ndarray, candidate: dict, measured: dict, cv2) -> np.ndarray:
    palms = measured["physical_palm"]
    groups = measured["group_min_signed_distance_to_box_m"]
    gate = measured["hard_gate"]
    force = candidate["force_audit"]["per_hand"]
    lines = [
        "REAL KINEMATIC COLLIDER BOX | collision=YES | box fixed | no walking/push/train",
        f"{candidate['candidate_id']}  z={candidate['target_z_m']:.2f} m  beta={candidate['target_beta_deg']:.0f} deg",
        f"palm anchor z L/R={palms['left']['anchor_xyz_world_m'][2]:.3f}/{palms['right']['anchor_xyz_world_m'][2]:.3f}; surface gap L/R={palms['left']['surface_signed_distance_to_box_m']:+.3f}/{palms['right']['surface_signed_distance_to_box_m']:+.3f} m",
        f"wrist/forearm min={min(groups.get('wrist', {}).get('signed_distance_m', float('inf')), groups.get('forearm', {}).get('signed_distance_m', float('inf'))):+.3f} m | rho L/R={candidate['pinocchio_physical_palm_fk']['left']['rho_extend']:.4f}/{candidate['pinocchio_physical_palm_fk']['right']['rho_extend']:.4f}",
        f"Fback L/R={force['left']['F_back_reaction_capacity_N']:.1f}/{force['right']['F_back_reaction_capacity_N']:.1f} N | gate={'PASS' if gate['all_hard_gates_pass'] else 'FAIL'}",
    ]
    layer = image.copy()
    cv2.rectangle(layer, (5, 5), (image.shape[1] - 5, 12 + 19 * len(lines)), (0, 0, 0), -1)
    image = cv2.addWeighted(layer, 0.64, image, 0.36, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 24 + 19 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def evaluate_gates(candidate: dict, measured: dict, frozen_standoff_m: float) -> dict:
    left, right = measured["physical_palm"]["left"], measured["physical_palm"]["right"]
    max_height_error = max(abs(left["anchor_xyz_world_m"][2] - candidate["target_z_m"]), abs(right["anchor_xyz_world_m"][2] - candidate["target_z_m"]))
    max_orientation = max(left["normal_error_deg"], right["normal_error_deg"], left["distal_error_deg"], right["distal_error_deg"])
    patch_in_face = all(
        item["surface_y_min_m"] >= -BOX_DIMS[1] / 2.0
        and item["surface_y_max_m"] <= BOX_DIMS[1] / 2.0
        and item["palm_patch_bottom_z_m"] >= 0.0
        and item["palm_patch_top_z_m"] <= BOX_DIMS[2]
        and item["surface_x_max_m"] <= measured["rear_plane_x_m"] + 1.0e-9
        for item in (left, right)
    )
    palm_nonpenetrating = all(item["surface_signed_distance_to_box_m"] > 0.0 for item in (left, right))
    nonpalm = measured["nonphysical_palm_body_min_signed_distance"]
    nonpalm_positive = bool(nonpalm and nonpalm["signed_distance_m"] > 0.0)
    palm_closest = all(item["surface_signed_distance_to_box_m"] <= nonpalm["signed_distance_m"] + 1.0e-3 for item in (left, right)) if nonpalm else False
    hand_nonpalm = measured["full_hand_collision_min_signed_distance"]
    selected_palm_matches_hand = bool(hand_nonpalm is None or hand_nonpalm["signed_distance_m"] >= min(left["surface_signed_distance_to_box_m"], right["surface_signed_distance_to_box_m"]) - 1.0e-3)
    frozen_standoff = measured["d_foot_box_candidate_m"] >= frozen_standoff_m - 1.0e-6
    support = measured["support_polygon"]
    support_inside = bool(support["valid"] and support["com_inside_polygon"])
    semantic = bool(
        max_orientation <= PHYSICAL_AXIS_TOLERANCE_DEG
        and left["hands_in_front_of_pelvis"]
        and right["hands_in_front_of_pelvis"]
    )
    limits_self = bool(candidate["joint_limits_pass"] and candidate["self_collision_pass"])
    height = max_height_error <= Q72_HEIGHT_TOLERANCE_M
    checks = {
        "frozen_feet_box_standoff_not_shortened": frozen_standoff,
        "actual_palm_height_within_inherited_10mm": height,
        "physical_palm_semantics_existing_10deg": semantic,
        "physical_palm_patch_complete_within_box_face": patch_in_face,
        "physical_palm_surface_nonpenetrating_precontact": palm_nonpenetrating,
        "physical_palm_is_closest_legal_contact_surface": palm_closest and selected_palm_matches_hand,
        "joint_limits_and_self_collision_pass": limits_self,
        "all_nonphysical_links_positive_clearance": nonpalm_positive,
        "com_inside_support_polygon": support_inside,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return {
        **checks,
        "max_actual_palm_height_error_m": max_height_error,
        "max_actual_orientation_error_deg": max_orientation,
        "all_hard_gates_pass": not reasons,
        "hard_fail_reasons": reasons,
    }


def ranking_key(row: dict) -> tuple:
    measured = row["real_collider_measurement"]
    gate = measured["hard_gate"]
    candidate = row["candidate"]
    force = candidate["force_audit"]["per_hand"]
    left, right = measured["physical_palm"]["left"], measured["physical_palm"]["right"]
    groups = measured["group_min_signed_distance_to_box_m"]
    wrist_forearm = min(groups.get("wrist", {}).get("signed_distance_m", -math.inf), groups.get("forearm", {}).get("signed_distance_m", -math.inf))
    failure_count = len(gate["hard_fail_reasons"])
    return (
        0 if gate["all_hard_gates_pass"] else 1,
        failure_count,
        max(candidate["pinocchio_physical_palm_fk"]["left"]["rho_extend"], candidate["pinocchio_physical_palm_fk"]["right"]["rho_extend"]),
        max(left["position_residual_m"], right["position_residual_m"]),
        gate["max_actual_orientation_error_deg"],
        -wrist_forearm,
        -min(force["left"]["F_back_reaction_capacity_N"], force["right"]["F_back_reaction_capacity_N"]),
        -measured["support_polygon"]["minimum_static_support_margin_m"],
        candidate["candidate_id"],
    )


def write_video_from_image(image: np.ndarray, path: Path, seconds: float, cv2) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{path}")
    for _ in range(int(round(seconds * VIDEO_FPS))):
        writer.write(image)
    writer.release()
    capture = cv2.VideoCapture(str(path))
    metadata = {
        "path": str(path),
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    ok_first, _ = capture.read()
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, metadata["frame_count"] // 2))
    ok_middle, _ = capture.read()
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, metadata["frame_count"] - 1))
    ok_last, _ = capture.read()
    capture.release()
    metadata["decode_pass"] = bool(ok_first and ok_middle and ok_last and metadata["frame_count"] >= int(round(seconds * VIDEO_FPS)))
    return metadata


def render_real_collider(preliminary: dict, run_root: Path) -> dict:
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    sim = None
    try:
        import cv2
        import omni.usd
        import torch
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        import cp2b_physical_palm_frame_calibration as calibration
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, JOINT_KD, JOINT_KP
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT

        if not FROZEN_USD.exists():
            raise RuntimeError(f"FROZEN_G1_USD_MISSING:{FROZEN_USD}")
        sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name],
                effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]),
                stiffness=float(JOINT_KP[index]),
                damping=float(JOINT_KD[index]),
            )
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD),
                activate_contact_sensors=False,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ROOT_HEIGHT_COMMAND_M), joint_pos=initial),
            actuators=actuators,
        ))
        frozen_box = preliminary["frozen_feet_box_standoff"]["box"]
        box_center = np.asarray(frozen_box["center_world_m"], dtype=np.float64)
        box = RigidObject(RigidObjectCfg(
            prim_path=cp2c.BOX_PRIM,
            spawn=sim_utils.CuboidCfg(
                size=tuple(BOX_DIMS),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.60, dynamic_friction=0.50, restitution=0.0, friction_combine_mode="average", restitution_combine_mode="average"),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.61, 0.36, 0.13)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(box_center), rot=(1.0, 0.0, 0.0, 0.0)),
        ))
        side_camera = Camera(CameraCfg(
            prim_path="/World/StageA0FinalSideCamera",
            update_period=0.0,
            height=480,
            width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)),
        ))
        sim.reset()
        for item in (robot, box, side_camera):
            item.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("FROZEN_G1_JOINT_MAPPING_MISMATCH")
        stage = omni.usd.get_context().get_stage()
        rear_x = float(frozen_box["rear_plane_x_m"])
        marker_paths = []
        marker_paths.append("/World/StageA0FinalRearPlane")
        add_visual_cube(stage, marker_paths[-1], (rear_x, 0.0, BOX_DIMS[2] / 2.0), (0.008, BOX_DIMS[1], BOX_DIMS[2]), (0.98, 0.60, 0.04), 0.72, Gf, UsdGeom)
        marker_paths.append("/World/StageA0FinalContactLeft")
        left_marker = add_visual_cube(stage, marker_paths[-1], (rear_x - 0.012, HALF_SEPARATION, 0.72), (0.025, 0.045, 0.045), (0.92, 0.10, 0.10), 0.92, Gf, UsdGeom)
        marker_paths.append("/World/StageA0FinalContactRight")
        right_marker = add_visual_cube(stage, marker_paths[-1], (rear_x - 0.012, -HALF_SEPARATION, 0.72), (0.025, 0.045, 0.045), (0.10, 0.90, 0.25), 0.92, Gf, UsdGeom)
        marker_paths.append("/World/StageA0FinalZReference")
        z_marker = add_visual_cube(stage, marker_paths[-1], (rear_x - 0.016, 0.0, 0.72), (0.034, BOX_DIMS[1], 0.008), (0.96, 0.94, 0.08), 0.86, Gf, UsdGeom)
        marker_schema = {
            path: {"collision_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI)), "rigid_body_api": bool(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI))}
            for path in marker_paths
        }
        if any(item["collision_api"] or item["rigid_body_api"] for item in marker_schema.values()):
            raise RuntimeError(f"VISUAL_MARKER_SCHEMA_VIOLATION:{marker_schema}")
        placement = {
            "box_center_world_m": box_center,
            "box_rear_plane_x_m": rear_x,
        }
        physics_provenance = cp2c.box_contract(stage, UsdPhysics, PhysxSchema, placement, marker_paths)
        if not all(physics_provenance["required_physics_contract"].values()):
            raise RuntimeError(f"REAL_KINEMATIC_BOX_PHYSICS_CONTRACT_FAILED:{physics_provenance}")
        side_camera.set_world_poses_from_view(
            torch.tensor([[0.20, 2.95, 1.18]], device=sim.device),
            torch.tensor([[0.48, 0.0, 0.66]], device=sim.device),
        )
        body_names = tuple(robot.body_names)
        if body_names != tuple(cp2c.ROBOT_CONTACT_BODY_NAMES):
            raise RuntimeError(f"FROZEN_G1_BODY_ORDER_MISMATCH:{body_names}")
        collision_shapes = cp2c.load_collision_shapes(body_names)
        _, meshes = calibration.load_meshes()
        palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
        frame = create_physical_frame()
        root_t = np.asarray(preliminary["frozen_feet_box_standoff"]["robot_root_pelvis"]["T_WB"], dtype=np.float64)
        root_pose = robot.data.root_pose_w.clone()
        root_pose[0, :3] = torch.tensor(root_t[:3, 3], device=sim.device, dtype=root_pose.dtype)
        root_pose[0, 3:7] = torch.tensor(rotation_to_wxyz(root_t[:3, :3]), device=sim.device, dtype=root_pose.dtype)
        root_velocity = torch.zeros((1, 6), device=sim.device, dtype=root_pose.dtype)
        box_lower = np.asarray([rear_x, -BOX_DIMS[1] / 2.0, 0.0], dtype=np.float64)
        box_upper = box_lower + BOX_DIMS
        frozen_standoff = float(preliminary["frozen_feet_box_standoff"]["d_foot_box_current_m"])
        initial_box_state = box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
        artifacts = {}
        rows = []
        max_box_displacement = 0.0
        for candidate in preliminary["candidates_pre_real_collider"]:
            z = float(candidate["target_z_m"])
            left_marker.Set(Gf.Vec3d(rear_x - 0.012, HALF_SEPARATION, z))
            right_marker.Set(Gf.Vec3d(rear_x - 0.012, -HALF_SEPARATION, z))
            z_marker.Set(Gf.Vec3d(rear_x - 0.016, 0.0, z))
            q_official = np.asarray(candidate["full_q_29d"], dtype=np.float32)
            q_isaac = torch.tensor(q_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
            for _ in range(3):
                robot.write_root_pose_to_sim(root_pose)
                robot.write_root_velocity_to_sim(root_velocity)
                robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac))
                robot.set_joint_position_target(q_isaac)
                robot.write_data_to_sim()
                sim.step(render=True)
                robot.update(sim.get_physics_dt())
                box.update(sim.get_physics_dt())
                side_camera.update(sim.get_physics_dt())
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            target = candidate["physical_palm_precontact_target"]
            palm_metrics, selected_surfaces = {}, {}
            for side in ("left", "right"):
                measurement, surface = physical_palm_measurement(
                    side,
                    body_pos,
                    body_quat,
                    body_names,
                    palms,
                    frame,
                    cp2c,
                    box_lower,
                    box_upper,
                    np.asarray(target[side]["anchor_target_world_m"], dtype=np.float64),
                )
                palm_metrics[side], selected_surfaces[side] = measurement, surface
            groups, links = {}, {}
            nonpalm = None
            hand_full = None
            foot_points, foot_front = [], []
            for shape in collision_shapes:
                rotation = quat_to_rotation_wxyz(body_quat[shape["body_index"]])
                points = shape["local_points"] @ rotation.T + body_pos[shape["body_index"]]
                distance, point, box_point = cp2c.signed_vertex_distance(points, box_lower, box_upper)
                group = static_group(shape["link_name"])
                item = {
                    "signed_distance_m": float(distance),
                    "link_name": shape["link_name"],
                    "group": group,
                    "shape_id": shape["shape_id"],
                    "source_prim": shape["source_prim"],
                    "robot_closest_vertex_world_m": point,
                    "box_closest_point_world_m": box_point,
                }
                update_min(groups, group, item)
                update_min(links, shape["link_name"], item)
                if group == "physical_hand_full":
                    if hand_full is None or distance < hand_full["signed_distance_m"]:
                        hand_full = item
                else:
                    if nonpalm is None or distance < nonpalm["signed_distance_m"]:
                        nonpalm = item
                if group == "foot":
                    foot_points.append(points)
                    foot_front.append(float(rear_x - points[:, 0].max()))
            all_foot = np.vstack(foot_points) if foot_points else np.empty((0, 3), dtype=np.float64)
            low = float(all_foot[:, 2].min()) if len(all_foot) else float("nan")
            support_points = all_foot[all_foot[:, 2] <= low + 0.008, :2] if len(all_foot) else np.empty((0, 2), dtype=np.float64)
            # Pinocchio CoM was already calculated at the exact fixed full-q.
            from stage_a0_render_static_candidates import support_polygon
            support = support_polygon(support_points, np.asarray(candidate["com_world_m"], dtype=np.float64)[:2])
            actual_box = box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
            box_displacement = float(np.linalg.norm(actual_box[:3] - initial_box_state[:3]))
            max_box_displacement = max(max_box_displacement, box_displacement)
            measured = {
                "rear_plane_x_m": rear_x,
                "box_dimensions_m": BOX_DIMS,
                "root_pose_world": {"position_m": root_t[:3, 3], "rotation_wxyz": rotation_to_wxyz(root_t[:3, :3])},
                "physical_palm": palm_metrics,
                "group_min_signed_distance_to_box_m": groups,
                "link_min_signed_distance_to_box_m": links,
                "nonphysical_palm_body_min_signed_distance": nonpalm,
                "full_hand_collision_min_signed_distance": hand_full,
                "d_foot_box_candidate_m": float(min(foot_front)) if foot_front else None,
                "frozen_standoff_delta_m": float(min(foot_front) - frozen_standoff) if foot_front else None,
                "support_polygon": support,
                "actual_full_q_29d": robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)[np.asarray([ISAACLAB_JOINT_ORDER.index(name) for name in OFFICIAL_POLICY_JOINT_ORDER])],
                "box_displacement_m": box_displacement,
                "measurement_method": "real kinematic collider scene; exact frozen USD collision vertices transformed by direct Isaac body poses",
            }
            measured["hard_gate"] = evaluate_gates(candidate, measured, frozen_standoff)
            image = side_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image = overlay(image, candidate, measured, cv2)
            image_path = run_root / "static" / candidate["candidate_id"] / "side.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(image_path), image):
                raise RuntimeError(f"STATIC_IMAGE_WRITE_FAILED:{image_path}")
            artifacts[candidate["candidate_id"]] = {"side_png": str(image_path), "side_image": image}
            rows.append({"candidate": candidate, "real_collider_measurement": measured})

        rows.sort(key=ranking_key)
        best_four = rows[:4]
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        for rank, row in enumerate(best_four, 1):
            cid = row["candidate"]["candidate_id"]
            video = write_video_from_image(artifacts[cid]["side_image"], run_root / "videos" / f"rank{rank:02d}_{cid}_side.mp4", TOP_VIDEO_SECONDS, cv2)
            artifacts[cid]["side_mp4"] = video
        # z-major / beta-minor grid, exactly matching the instructed 3 x 4 set.
        ordered_ids = [candidate_id(z, beta) for z in Z_VALUES_M for beta in BETA_VALUES_DEG]
        panels = [artifacts[cid]["side_image"] for cid in ordered_ids]
        h, w = panels[0].shape[:2]
        grid = np.zeros((h * len(Z_VALUES_M), w * len(BETA_VALUES_DEG), 3), dtype=np.uint8)
        for index, panel in enumerate(panels):
            r, c = divmod(index, len(BETA_VALUES_DEG))
            grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = panel
        grid_png = run_root / "stage_a0_12_candidate_static_grid.png"
        cv2.imwrite(str(grid_png), grid)
        grid_video = write_video_from_image(grid, run_root / "stage_a0_12_candidate_static_grid.mp4", GRID_SECONDS, cv2)
        compact_artifacts = {
            cid: {key: value for key, value in item.items() if key != "side_image"}
            for cid, item in artifacts.items()
        }
        return {
            "real_box_physics_collider_provenance": physics_provenance,
            "visual_markers_not_colliders": marker_schema,
            "static_rows_ranked": rows,
            "best_four_side_videos": [{"rank": index + 1, "candidate_id": row["candidate"]["candidate_id"], "video": compact_artifacts[row["candidate"]["candidate_id"]].get("side_mp4")} for index, row in enumerate(best_four)],
            "candidate_artifacts": compact_artifacts,
            "twelve_candidate_static_grid_png": str(grid_png),
            "twelve_candidate_static_grid_mp4": grid_video,
            "max_box_displacement_m": max_box_displacement,
            "physics_started": True,
            "locomotion_started": False,
            "pushing_started": False,
            "training_started": False,
        }
    finally:
        # Do not call SimulationContext.stop() here: this exact teardown has
        # deadlocked after all camera artifacts were written on this host.  The
        # successful main path atomically writes its report and then exits the
        # process, releasing Isaac resources without a second candidate solve.
        pass


def tabular_row(row: dict) -> dict:
    candidate = row["candidate"]
    measurement = row["real_collider_measurement"]
    palm = measurement["physical_palm"]
    gate = measurement["hard_gate"]
    groups = measurement["group_min_signed_distance_to_box_m"]
    force = candidate["force_audit"]["per_hand"]
    return {
        "rank": row["rank"],
        "candidate_id": candidate["candidate_id"],
        "z_target_m": candidate["target_z_m"],
        "beta_deg": candidate["target_beta_deg"],
        "palm_z_L_m": palm["left"]["anchor_xyz_world_m"][2],
        "palm_z_R_m": palm["right"]["anchor_xyz_world_m"][2],
        "normal_error_L_deg": palm["left"]["normal_error_deg"],
        "normal_error_R_deg": palm["right"]["normal_error_deg"],
        "distal_error_L_deg": palm["left"]["distal_error_deg"],
        "distal_error_R_deg": palm["right"]["distal_error_deg"],
        "palm_gap_L_m": palm["left"]["surface_signed_distance_to_box_m"],
        "palm_gap_R_m": palm["right"]["surface_signed_distance_to_box_m"],
        "palm_top_clearance_L_m": BOX_DIMS[2] - palm["left"]["palm_patch_top_z_m"],
        "palm_top_clearance_R_m": BOX_DIMS[2] - palm["right"]["palm_patch_top_z_m"],
        "rho_L": candidate["pinocchio_physical_palm_fk"]["left"]["rho_extend"],
        "rho_R": candidate["pinocchio_physical_palm_fk"]["right"]["rho_extend"],
        "elbow_L_deg": candidate["pinocchio_physical_palm_fk"]["left"]["elbow_geometric_angle_deg"],
        "elbow_R_deg": candidate["pinocchio_physical_palm_fk"]["right"]["elbow_geometric_angle_deg"],
        "jacobian_condition": candidate["jacobian"]["combined"]["condition_number"],
        "wrist_min_m": groups.get("wrist", {}).get("signed_distance_m"),
        "forearm_min_m": groups.get("forearm", {}).get("signed_distance_m"),
        "elbow_min_m": groups.get("elbow", {}).get("signed_distance_m"),
        "torso_min_m": groups.get("torso", {}).get("signed_distance_m"),
        "pelvis_min_m": groups.get("pelvis", {}).get("signed_distance_m"),
        "knee_min_m": groups.get("knee", {}).get("signed_distance_m"),
        "shin_min_m": groups.get("shin", {}).get("signed_distance_m"),
        "foot_standoff_m": measurement["d_foot_box_candidate_m"],
        "support_min_margin_m": measurement["support_polygon"]["minimum_static_support_margin_m"],
        "F_back_L_N": force["left"]["F_back_reaction_capacity_N"],
        "F_back_R_N": force["right"]["F_back_reaction_capacity_N"],
        "hard_pass": gate["all_hard_gates_pass"],
        "fail_reasons": ";".join(gate["hard_fail_reasons"]),
    }


def write_report(run_root: Path, preliminary: dict, rendered: dict) -> dict:
    rows = rendered["static_rows_ranked"]
    passed = [item for item in rows if item["real_collider_measurement"]["hard_gate"]["all_hard_gates_pass"]]
    top = passed[:2]
    status = "PASS_CANDIDATE_FOUND" if top else "NO_GOOD_CANDIDATE"
    best = top[0] if top else None
    second = top[1] if len(top) > 1 else None
    summary = {
        "stage": preliminary["stage"],
        "RUN_ROOT": str(run_root),
        "control_contract": preliminary["control_contract"],
        "frozen_feet_box_standoff": preliminary["frozen_feet_box_standoff"],
        "real_box_physics_collider_provenance": rendered["real_box_physics_collider_provenance"],
        "candidate_count": len(rows),
        "ranked_candidates": rows,
        "BEST_STAGE_A_POSTURE": None if best is None else {
            "candidate_id": best["candidate"]["candidate_id"],
            "waist_pitch_joint_rad": best["candidate"]["waist_pitch_joint_rad"],
            "upper_q_14d_full_precision": best["candidate"]["upper_q_14d"],
            "full_q_29d": best["candidate"]["full_q_29d"],
            "rank": best["rank"],
        },
        "SECOND_POSTURE": None if second is None else {
            "candidate_id": second["candidate"]["candidate_id"],
            "waist_pitch_joint_rad": second["candidate"]["waist_pitch_joint_rad"],
            "upper_q_14d_full_precision": second["candidate"]["upper_q_14d"],
            "full_q_29d": second["candidate"]["full_q_29d"],
            "rank": second["rank"],
        },
        "candidate_artifacts": rendered["candidate_artifacts"],
        "twelve_candidate_static_grid_png": rendered["twelve_candidate_static_grid_png"],
        "twelve_candidate_static_grid_mp4": rendered["twelve_candidate_static_grid_mp4"],
        "best_four_side_videos": rendered["best_four_side_videos"],
        "box_displacement_max_m": rendered["max_box_displacement_m"],
        "STAGE_A0_STATUS": status,
        "training_started": False,
        "locomotion_started": False,
        "pushing_started": False,
        "attach_started": False,
    }
    write_json(run_root / "stage_a0_final_pushing_posture_selection.json", summary)
    fields = list(tabular_row(rows[0]).keys())
    with (run_root / "stage_a0_final_pushing_posture_selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(tabular_row(row))
    report = [
        "# STAGE_A0_FINAL_PUSHING_POSTURE_SELECTION",
        "",
        f"STAGE_A0_STATUS={status}",
        f"Candidates: {len(rows)}. Frozen foot-box standoff: {preliminary['frozen_feet_box_standoff']['d_foot_box_current_m']:.6f} m.",
        "",
        "|rank|candidate|z|beta|palm z L/R|rho L/R|wrist min|forearm min|Fback L/R|hard pass|",
        "|---:|---|---:|---:|---|---|---:|---:|---|---|",
    ]
    for row in rows:
        table = tabular_row(row)
        report.append(
            f"|{table['rank']}|{table['candidate_id']}|{table['z_target_m']:.2f}|{table['beta_deg']:.0f}|"
            f"{table['palm_z_L_m']:.3f}/{table['palm_z_R_m']:.3f}|{table['rho_L']:.4f}/{table['rho_R']:.4f}|"
            f"{table['wrist_min_m']:+.4f}|{table['forearm_min_m']:+.4f}|{table['F_back_L_N']:.1f}/{table['F_back_R_N']:.1f}|"
            f"{'YES' if table['hard_pass'] else 'NO'}|"
        )
    report += ["", f"Grid video: `{rendered['twelve_candidate_static_grid_mp4']['path']}`", ""]
    (run_root / "stage_a0_final_pushing_posture_selection_report.md").write_text("\n".join(report))
    return summary


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"stage_a0_final_pushing_posture_selection_{stamp}")
    parser.add_argument("--preliminary-json", type=Path, default=None, help="Reuse an already-computed 12-candidate preliminary artifact; do not run IK again.")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.preliminary_json is None:
            preliminary = build_preliminary(run_root)
            write_json(run_root / "stage_a0_final_selection_preliminary.json", preliminary)
        else:
            preliminary = json.loads(args.preliminary_json.resolve().read_text())
            candidate_ids = [item.get("candidate_id") for item in preliminary.get("candidates_pre_real_collider", [])]
            expected_ids = [candidate_id(z, beta) for z in Z_VALUES_M for beta in BETA_VALUES_DEG]
            if candidate_ids != expected_ids:
                raise RuntimeError(f"MEASUREMENT_ONLY_PRELIMINARY_CANDIDATE_SET_MISMATCH:{candidate_ids}")
            preliminary["measurement_only_recovery"] = True
        rendered = render_real_collider(preliminary, run_root)
        summary = write_report(run_root, preliminary, rendered)
        print(f"RUN_ROOT={run_root}", flush=True)
        print(f"STAGE_A0_STATUS={summary['STAGE_A0_STATUS']}", flush=True)
        print(f"GRID_VIDEO={summary['twelve_candidate_static_grid_mp4']['path']}", flush=True)
        # Avoid a known Isaac cleanup deadlock only after all outputs are durable.
        sys.stdout.flush()
        os._exit(0)
    except BaseException as exc:
        write_json(run_root / "failure.json", {
            "stage": "STAGE_A0_FINAL_PUSHING_POSTURE_SELECTION",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
            "training_started": False,
            "locomotion_started": False,
            "pushing_started": False,
        })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
