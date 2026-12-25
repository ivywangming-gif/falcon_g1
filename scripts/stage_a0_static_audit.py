#!/usr/bin/env python3
"""Bounded Stage A0 torso-lean posture audit, offline/static portion only.

This program intentionally evaluates only beta={0,4,6,8} degrees.  It first
recovers the frozen CP2C feet/pelvis/box transform from the already completed
real-collider run, then performs one arm-only local solve per beta while
holding the recovered lower body and root transform fixed.  It starts no
physics scene, policy rollout, contact, box, or training.
"""

from __future__ import annotations

import argparse
import hashlib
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
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
CP2C_ROOT = RUNS / "cp2c_rigid_box_precontact_geometry_sanity_final4_20260809_034900"
CP2C_RESULT = CP2C_ROOT / "cp2c_rigid_box_precontact_geometry_sanity.json"
CP2C_PLACEMENT = CP2C_ROOT / "calibrated_surface_box_placement.json"
CP2C_SNAPSHOTS = CP2C_ROOT / "capture_body_pose_snapshots.npz"
XB034_STATIC = RUNS / "cp2c_high_contact_forward_reach_20260809_static/static_candidates.json"
ROBOT_CFG = FALCON / "humanoidverse/config/robot/g1/g1_29dof_waist_fakehand.yaml"
ENV_CFG = FALCON / "humanoidverse/config/env/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml"
OBS_CFG = FALCON / "humanoidverse/config/obs/dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma.yaml"
REWARD_CFG = FALCON / "humanoidverse/config/rewards/dec_loco/reward_dec_loco_stand_height_ma_diff_force.yaml"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"

BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
TARGET_Z = 0.72
HALF_SEPARATION = 0.18
BETA_DEG = (0.0, 4.0, 6.0, 8.0)
POSITION_SCALE_M = 0.008
AXIS_SCALE = 0.12
SEED_REGULARIZATION_RAD = 0.35
SYMMETRY_REGULARIZATION_RAD = 0.25
MAX_NFEV = 220
MIRROR_SIGNS = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)


def clean(value):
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
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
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


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.0e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))))


def quat_to_rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    q = unit(np.asarray(quaternion, dtype=np.float64))
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def import_context():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import cp2b_front_reach_flipped_palm_search as search
    import cp2b_physical_palm_frame_calibration as calibration
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, OFFICIAL_BODY_ORDER, OFFICIAL_POLICY_JOINT_ORDER
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER

    return pin, search, calibration, cp2c, DEFAULT_JOINT_POS.astype(np.float64), OFFICIAL_BODY_ORDER, OFFICIAL_POLICY_JOINT_ORDER, JOINT_EFFORT_LIMIT.astype(np.float64), JOINT_POS_LOWER.astype(np.float64), JOINT_POS_UPPER.astype(np.float64)


def load_xb034_seed() -> np.ndarray:
    payload = json.loads(XB034_STATIC.read_text())
    row = next(item for item in payload["candidates"] if item["candidate_id"] == "CP2C_XB0p34")
    q = np.asarray(row["q_14d"], dtype=np.float64)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise RuntimeError("XB0P34_FULL_PRECISION_SEED_INVALID")
    return q


def load_frozen_geometry(cp2c, body_names: tuple[str, ...]) -> dict:
    for path in (CP2C_RESULT, CP2C_PLACEMENT, CP2C_SNAPSHOTS):
        if not path.exists():
            raise RuntimeError(f"FROZEN_CP2C_ARTIFACT_MISSING:{path}")
    result = json.loads(CP2C_RESULT.read_text())
    placement_payload = json.loads(CP2C_PLACEMENT.read_text())
    placement = placement_payload["placement"]
    archive = np.load(CP2C_SNAPSHOTS)
    try:
        time_s = np.asarray(archive["time_s"], dtype=np.float64)
        body_pos = np.asarray(archive["body_pos"], dtype=np.float64)
        body_quat = np.asarray(archive["body_quat"], dtype=np.float64)
    finally:
        archive.close()
    if body_pos.shape[1] != len(body_names) or body_quat.shape[1] != len(body_names):
        raise RuntimeError("FROZEN_CP2C_BODY_ORDER_OR_SNAPSHOT_SHAPE_MISMATCH")
    snapshot = {"time_s": float(time_s[0]), "body_pos": body_pos[0], "body_quat": body_quat[0]}
    pelvis_index = body_names.index("pelvis")
    p_wb = snapshot["body_pos"][pelvis_index].copy()
    r_wb = quat_to_rotation_wxyz(snapshot["body_quat"][pelvis_index])
    t_wb = np.eye(4, dtype=np.float64)
    t_wb[:3, :3] = r_wb
    t_wb[:3, 3] = p_wb
    rear_x = float(placement["box_rear_plane_x_m"])
    shapes = cp2c.load_collision_shapes(body_names)
    foot_records = {}
    for side in ("left", "right"):
        link = f"{side}_ankle_roll_link"
        items = []
        for shape in shapes:
            if shape["link_name"] != link:
                continue
            rotation = quat_to_rotation_wxyz(snapshot["body_quat"][shape["body_index"]])
            world = shape["local_points"] @ rotation.T + snapshot["body_pos"][shape["body_index"]]
            index = int(np.argmax(world[:, 0]))
            items.append({
                "link_name": link,
                "shape_id": shape["shape_id"],
                "source_prim": shape["source_prim"],
                "frontmost_collision_point_world_m": world[index],
                "frontmost_x_world_m": float(world[index, 0]),
                "rear_plane_to_foot_front_distance_m": float(rear_x - world[index, 0]),
            })
        if not items:
            raise RuntimeError(f"FROZEN_FOOT_COLLISION_SHAPE_MISSING:{link}")
        foot_records[side] = min(items, key=lambda item: item["rear_plane_to_foot_front_distance_m"])
    d_current = min(item["rear_plane_to_foot_front_distance_m"] for item in foot_records.values())
    box_center = np.asarray(placement["box_center_world_m"], dtype=np.float64)
    t_w_box = np.eye(4, dtype=np.float64)
    t_w_box[:3, 3] = box_center
    return {
        "source_real_collider_run": str(CP2C_ROOT),
        "source_result": str(CP2C_RESULT),
        "source_snapshot": str(CP2C_SNAPSHOTS),
        "snapshot_time_s": snapshot["time_s"],
        "box": {
            "rear_plane_x_m": rear_x,
            "center_world_m": box_center,
            "dimensions_m": np.asarray(placement["box_dimensions_m"], dtype=np.float64),
            "collision_provenance": result["box_physics_collider_provenance"],
        },
        "robot_root_pelvis": {
            "position_world_m": p_wb,
            "quaternion_wxyz": snapshot["body_quat"][pelvis_index],
            "T_WB": t_wb,
            "T_BW": np.linalg.inv(t_wb),
        },
        "T_WBox": t_w_box,
        "T_BBox": np.linalg.inv(t_wb) @ t_w_box,
        "initial_actual_foot_collision_geometry": foot_records,
        "d_foot_box_current_m": float(d_current),
        "definition": "rear plane x minus the maximum +x vertex of either frozen initial ankle_roll_link collision mesh",
        "body_snapshot": snapshot,
        "body_names": list(body_names),
    }


def load_stock_audit(default_q: np.ndarray, model, data, r_wb: np.ndarray) -> dict:
    import yaml

    robot_cfg = yaml.safe_load(ROBOT_CFG.read_text())["robot"]
    env_cfg = yaml.safe_load(ENV_CFG.read_text())["env"]["config"]
    obs_text = OBS_CFG.read_text()
    reward_text = REWARD_CFG.read_text()
    waist_index = list(robot_cfg["dof_names"]).index("waist_pitch_joint")
    shoulder_ids = [model.getFrameId(name) for name in ("left_shoulder_yaw_link", "right_shoulder_yaw_link")]
    delta = math.radians(1.0)
    samples = {}
    for sign, value in (("plus", delta), ("minus", -delta)):
        q = default_q.copy()
        q[14] = value
        import pinocchio as pin
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        samples[sign] = [float((r_wb @ data.oMf[item].translation)[0]) for item in shoulder_ids]
    zero_mean = 0.0
    forward_sign = "+" if float(np.mean(samples["plus"]) - zero_mean) > float(np.mean(samples["minus"]) - zero_mean) else "-"
    plus_delta = float(np.mean(samples["plus"]) - zero_mean)
    minus_delta = float(np.mean(samples["minus"]) - zero_mean)
    # The zero reference is directly recomputed so the provenance includes the
    # actual FK values rather than an assumption based on a joint name.
    import pinocchio as pin
    pin.forwardKinematics(model, data, default_q)
    pin.updateFramePlacements(model, data)
    zero = [float((r_wb @ data.oMf[item].translation)[0]) for item in shoulder_ids]
    plus_delta = float(np.mean(samples["plus"]) - np.mean(zero))
    minus_delta = float(np.mean(samples["minus"]) - np.mean(zero))
    if plus_delta <= 0.0 or minus_delta >= 0.0:
        raise RuntimeError("WAIST_PITCH_FORWARD_SIGN_FK_DISAMBIGUATION_FAILED")
    return {
        "official_pinned_sources": {
            "robot_config": str(ROBOT_CFG),
            "training_env_config": str(ENV_CFG),
            "observation_config": str(OBS_CFG),
            "reward_config": str(REWARD_CFG),
            "force_implementation": str(FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.py") + ":146-257",
            "waist_observation_reward_implementation": str(FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py") + ":541-579",
        },
        "waist_pitch_joint_range_rad": [float(robot_cfg["dof_pos_lower_limit_list"][waist_index]), float(robot_cfg["dof_pos_upper_limit_list"][waist_index])],
        "training_locomotion_command_range": env_cfg["locomotion_command_ranges"],
        "training_waist_contract": {
            "fix_waist_pitch": bool(env_cfg["fix_waist_pitch"]),
            "fix_waist_pitch_range_rad": env_cfg["fix_waist_pitch_range"],
            "zero_fix_waist_pitch_probability": float(env_cfg["zero_fix_waist_pitch_prob"]),
            "apply_waist_pitch_only_when_stance": bool(env_cfg["apply_waist_pitch_only_when_stance"]),
            "command_waist_dofs_observation_present": "command_waist_dofs" in obs_text,
            "tracking_waist_reward_present": "tracking_waist_dofs" in reward_text,
        },
        "released_frozen_onnx_runtime": {
            "command_waist_dofs_input_shape": 3,
            "current_runner_contract": "existing frozen-FALCON runners pass command_waist_dofs=zeros(3)",
            "STOCK_TORSO_LEAN_COMMAND": "UNSUPPORTED",
            "reason": "Pinned training config fixes waist_pitch to [0,0] with probability 1; no nonzero waist-pitch stock-policy execution is authorized.",
        },
        "fk_forward_sign_disambiguation": {
            "test_delta_rad": delta,
            "shoulder_x_at_zero_world_m": zero,
            "shoulder_x_at_plus_1deg_world_m": samples["plus"],
            "shoulder_x_at_minus_1deg_world_m": samples["minus"],
            "mean_delta_plus_1deg_m": plus_delta,
            "mean_delta_minus_1deg_m": minus_delta,
            "forward_lean_joint_sign": forward_sign,
            "definition": "positive waist_pitch is forward because FK moves both shoulders toward +world-x with pelvis/root fixed",
        },
    }


def solve_frozen_leg_configuration(pin, model, data, frozen: dict, default_q: np.ndarray) -> tuple[np.ndarray, dict]:
    """Recover only the fixed lower-leg pose from saved CP2C body transforms."""
    from scipy.optimize import least_squares

    r_wb = np.asarray(frozen["robot_root_pelvis"]["T_WB"], dtype=np.float64)[:3, :3]
    p_wb = np.asarray(frozen["robot_root_pelvis"]["position_world_m"], dtype=np.float64)
    target_pos_w = frozen["body_snapshot"]["body_pos"]
    target_quat_w = frozen["body_snapshot"]["body_quat"]
    target_index = {name: index for index, name in enumerate(frozen["body_names"])}
    links = (
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    )
    target = {}
    for link in links:
        index = target_index[link]
        target[link] = {
            "p_b": r_wb.T @ (target_pos_w[index] - p_wb),
            "r_b": r_wb.T @ quat_to_rotation_wxyz(target_quat_w[index]),
        }

    def residual(lower_leg_q):
        q = default_q.copy()
        q[:12] = lower_leg_q
        q[12:15] = 0.0
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        items = []
        for link in links:
            actual = data.oMf[model.getFrameId(link)]
            items.extend((actual.translation - target[link]["p_b"]) / 0.004)
            items.extend(pin.log3(actual.rotation @ target[link]["r_b"].T) / 0.08)
        return np.asarray(items, dtype=np.float64)

    lower = np.asarray(model.lowerPositionLimit[:12], dtype=np.float64)
    upper = np.asarray(model.upperPositionLimit[:12], dtype=np.float64)
    result = least_squares(residual, default_q[:12], bounds=(lower, upper), max_nfev=180, xtol=1e-11, ftol=1e-11, gtol=1e-11)
    q = default_q.copy()
    q[:12] = result.x
    q[12:15] = 0.0
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    link_errors = {}
    for link in links:
        actual = data.oMf[model.getFrameId(link)]
        link_errors[link] = {
            "position_residual_m": float(np.linalg.norm(actual.translation - target[link]["p_b"])),
            "orientation_residual_deg": angle_deg(actual.rotation[:, 0], target[link]["r_b"][:, 0]),
        }
    return q, {
        "method": "local_inverse_recovery_from_saved_CP2C_initial_leg_link_transforms",
        "solved_dofs": ["left/right hip, knee, ankle only"],
        "waist_yaw_roll_pitch_forced_rad": [0.0, 0.0, 0.0],
        "success": bool(result.success),
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "residual_l2": float(np.linalg.norm(residual(result.x))),
        "recovered_lower_q_15d": q[:15],
        "link_residuals": link_errors,
    }


def build_full_collision_model(pin, model):
    geom = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, str(URDF.parent))
    geom.addAllCollisionPairs()
    adjacent = {(model.parents[index], index) for index in range(1, model.njoints)}
    geom.collisionPairs[:] = [
        pair for pair in geom.collisionPairs
        if (geom.geometryObjects[pair.first].parentJoint, geom.geometryObjects[pair.second].parentJoint) not in adjacent
        and (geom.geometryObjects[pair.second].parentJoint, geom.geometryObjects[pair.first].parentJoint) not in adjacent
    ]
    return geom, pin.GeometryData(geom)


def palm_state(pin, model, data, q: np.ndarray, patches: dict, palms: dict, r_wb: np.ndarray, p_wb: np.ndarray, target: dict) -> dict:
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result, points, extension, elbows = {}, {}, [], []
    for side in ("left", "right"):
        hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        patch_rotation_b = hand.rotation @ np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        anchor_b = hand.translation + hand.rotation @ np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64)
        anchor_w = p_wb + r_wb @ anchor_b
        patch_rotation_w = r_wb @ patch_rotation_b
        shoulder_b = data.oMf[model.getFrameId(f"{side}_shoulder_yaw_link")].translation
        elbow_b = data.oMf[model.getFrameId(f"{side}_elbow_link")].translation
        wrist_b = data.oMf[model.getFrameId(f"{side}_wrist_yaw_link")].translation
        shoulder_w, elbow_w, wrist_w = (p_wb + r_wb @ shoulder_b, p_wb + r_wb @ elbow_b, p_wb + r_wb @ wrist_b)
        se, ew, sp = elbow_w - shoulder_w, wrist_w - elbow_w, anchor_w - shoulder_w
        rho = float(np.linalg.norm(wrist_w - shoulder_w) / max(np.linalg.norm(se) + np.linalg.norm(ew), 1.0e-12))
        elbow_angle = float(np.degrees(np.arccos(np.clip(np.dot(unit(shoulder_w - elbow_w), unit(wrist_w - elbow_w)), -1.0, 1.0))))
        surface_indices = np.unique(np.asarray(palms[side]["triangles"])[np.asarray(palms[side]["surface_triangle_indices"])].reshape(-1))
        surface_b = hand.translation[None, :] + np.asarray(palms[side]["points"])[surface_indices] @ hand.rotation.T
        surface_w = p_wb + surface_b @ r_wb.T
        target_w = np.asarray(target[side], dtype=np.float64)
        result[side] = {
            "palm_anchor_xyz_world_m": anchor_w,
            "target_xyz_world_m": target_w,
            "position_residual_vector_m": anchor_w - target_w,
            "position_residual_m": float(np.linalg.norm(anchor_w - target_w)),
            "normal_world": patch_rotation_w[:, 0],
            "distal_world": patch_rotation_w[:, 2],
            "normal_error_deg": angle_deg(patch_rotation_w[:, 0], np.asarray([1.0, 0.0, 0.0])),
            "distal_error_deg": angle_deg(patch_rotation_w[:, 2], np.asarray([0.0, 0.0, -1.0])),
            "palm_patch_bottom_z_m": float(surface_w[:, 2].min()),
            "palm_patch_top_z_m": float(surface_w[:, 2].max()),
            "palm_patch_surface_rear_signed_distance_m": float(np.min(target_w[0] - surface_w[:, 0])),
            "shoulder_xyz_world_m": shoulder_w,
            "elbow_xyz_world_m": elbow_w,
            "wrist_xyz_world_m": wrist_w,
            "F_forward": float(np.dot(sp, np.asarray([1.0, 0.0, 0.0])) / max(np.linalg.norm(sp), 1.0e-12)),
            "rho_extend": rho,
            "elbow_geometric_angle_deg": elbow_angle,
            "hands_in_front_of_pelvis": bool(anchor_w[0] > p_wb[0]),
        }
        points[side] = anchor_w
        extension.append(rho)
        elbows.append(elbow_angle)
    mirror_right = np.asarray([points["right"][0], -points["right"][1], points["right"][2]])
    result["symmetry"] = {
        "hand_xyz_mirror_error_m": float(np.linalg.norm(points["left"] - mirror_right)),
        "hand_y_midpoint_abs_m": abs(float((points["left"][1] + points["right"][1]) / 2.0)),
        "hand_y_separation_m": abs(float(points["left"][1] - points["right"][1])),
        "mean_rho_extend": float(np.mean(extension)),
        "max_rho_extend": float(np.max(extension)),
        "max_elbow_geometric_angle_deg": float(np.max(elbows)),
        "q_mirror_error_l2_rad": float(np.linalg.norm(q[15:22] - MIRROR_SIGNS * q[22:29])),
    }
    return result


def point_jacobian_world(pin, model, data, q: np.ndarray, side: str, local_point: np.ndarray, r_wb: np.ndarray) -> np.ndarray:
    frame_id = model.getFrameId(f"{side}_rubber_hand")
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    hand = data.oMf[frame_id]
    jacobian_b = pin.getFrameJacobian(model, data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    lever_b = hand.rotation @ np.asarray(local_point, dtype=np.float64)
    linear_b = jacobian_b[:3, :] - skew(lever_b) @ jacobian_b[3:, :]
    return r_wb @ linear_b


def jacobian_metrics(pin, model, data, q: np.ndarray, patches: dict, r_wb: np.ndarray) -> dict:
    components, combined = {}, []
    for side, indices in (("left", np.arange(15, 22)), ("right", np.arange(22, 29))):
        jacobian = point_jacobian_world(pin, model, data, q, side, patches[side]["local_patch_offset_m"], r_wb)[:, indices]
        singular = np.linalg.svd(jacobian, compute_uv=False)
        components[side] = {
            "sigma_min": float(singular.min()),
            "sigma_max": float(singular.max()),
            "condition_number": float(singular.max() / max(singular.min(), 1.0e-12)),
            "linear_jacobian_3x7": jacobian,
        }
        combined.append(jacobian)
    block = np.zeros((6, 14), dtype=np.float64)
    block[:3, :7] = combined[0]
    block[3:, 7:] = combined[1]
    singular = np.linalg.svd(block, compute_uv=False)
    return {
        **components,
        "combined": {
            "sigma_min": float(singular.min()),
            "sigma_max": float(singular.max()),
            "condition_number": float(singular.max() / max(singular.min(), 1.0e-12)),
            "linear_jacobian_block_6x14": block,
        },
    }


def force_interval(jx: np.ndarray, tau_g: np.ndarray, tau_limit: np.ndarray, indices: np.ndarray, names: list[str]) -> dict:
    lower, upper = -np.inf, np.inf
    infeasible = None
    for index in indices:
        coefficient = float(jx[index])
        gravity = float(tau_g[index])
        limit = float(tau_limit[index])
        if abs(coefficient) < 1.0e-12:
            if abs(gravity) > limit + 1.0e-9:
                infeasible = names[index]
                break
            continue
        first = (-limit - gravity) / coefficient
        second = (limit - gravity) / coefficient
        lower = max(lower, min(first, second))
        upper = min(upper, max(first, second))
    if infeasible is not None or lower > upper:
        return {"f_x_min_N": None, "f_x_max_N": None, "back_reaction_capacity_N": 0.0, "limiting_joint": infeasible or "INTERVAL_EMPTY", "feasible": False}
    capacity = max(0.0, -lower)
    f_at_limit = -capacity
    tau = tau_g + jx * f_at_limit
    margins = tau_limit[indices] - np.abs(tau[indices])
    limiting = int(indices[int(np.argmin(margins))])
    return {
        "f_x_min_N": float(lower),
        "f_x_max_N": float(upper),
        "back_reaction_capacity_N": float(capacity),
        "limiting_joint": names[limiting],
        "limiting_joint_margin_Nm": float(np.min(margins)),
        "feasible": True,
    }


def force_audit(pin, model, data, q: np.ndarray, patches: dict, r_wb: np.ndarray, effort_raw: np.ndarray) -> dict:
    zeros = np.zeros(model.nv, dtype=np.float64)
    tau_g = pin.rnea(model, data, q, zeros, zeros)
    names = list(model.names[1:])
    tau_limit = np.asarray(effort_raw, dtype=np.float64) * 0.8
    arm_sets = {"left": np.arange(15, 22), "right": np.arange(22, 29)}
    waist = np.arange(12, 15)
    result = {
        "formula": "-tau_lim <= tau_g + J_EE^T f_ee <= tau_lim",
        "reaction_direction": "box reaction on each hand is -world_x; capacity is max |f_x| for f_x<=0",
        "tau_limit_source": "pinned FALCON robot config dof_effort_limit_list * training force estimator dof_effort_limit_scale=0.8",
        "tau_limit_scaled_Nm": tau_limit,
        "tau_limit_raw_Nm": effort_raw,
        "tau_gravity_Nm": tau_g,
        "official_source_behavior": {
            "joint_subset": "left/right 7-DOF arm subsets; waist Jacobian is computed but its post-processing is commented out",
            "source": str(FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.py") + ":146-257",
            "joint_effort_est_behavior": "source explicitly zeros joint_effort_est before arm-only force ranges",
        },
        "per_hand": {},
        "shared_waist_warning": "Per-hand capacities are solo-load values. They are not summed because waist_yaw/roll/pitch are shared DOFs.",
    }
    for side in ("left", "right"):
        jacobian = point_jacobian_world(pin, model, data, q, side, patches[side]["local_patch_offset_m"], r_wb)
        jx = jacobian[0, :]
        arm = arm_sets[side]
        strict_indices = np.concatenate((waist, arm))
        official_zero_g = force_interval(jx, np.zeros_like(tau_g), tau_limit, arm, names)
        strict = force_interval(jx, tau_g, tau_limit, strict_indices, names)
        result["per_hand"][side] = {
            "official_arm_only_reproduction": {"joint_indices": arm, **official_zero_g},
            "strict_eq34_chain_with_shared_waist": {"joint_indices": strict_indices, **strict},
            "F_back_reaction_capacity_N": strict["back_reaction_capacity_N"],
            "f_x_min_N": strict["f_x_min_N"],
            "f_x_max_N": strict["f_x_max_N"],
            "limiting_joint": strict["limiting_joint"],
            "J_EE_linear_world_3x29": jacobian,
        }
    return result


def self_collision(pin, model, data, geom, geom_data, q: np.ndarray) -> list[dict]:
    pin.computeCollisions(model, data, geom, geom_data, q, False)
    result = []
    for index, pair in enumerate(geom.collisionPairs):
        if not geom_data.collisionResults[index].isCollision():
            continue
        first, second = geom.geometryObjects[pair.first], geom.geometryObjects[pair.second]
        result.append({
            "first_geometry": first.name,
            "second_geometry": second.name,
            "first_link": model.names[first.parentJoint],
            "second_link": model.names[second.parentJoint],
        })
    return result


def solve_beta(pin, model, data, geom, geom_data, lower_q: np.ndarray, beta_rad: float, seed_upper: np.ndarray, patches: dict, palms: dict, r_wb: np.ndarray, p_wb: np.ndarray, target: dict) -> dict:
    from scipy.optimize import least_squares

    fixed = lower_q.copy()
    fixed[12:15] = (0.0, 0.0, beta_rad)

    def full(upper_q):
        q = fixed.copy()
        q[15:] = upper_q
        return q

    def residual(upper_q):
        q = full(upper_q)
        state = palm_state(pin, model, data, q, patches, palms, r_wb, p_wb, target)
        values = []
        for side in ("left", "right"):
            values.extend(state[side]["position_residual_vector_m"] / POSITION_SCALE_M)
            values.extend((state[side]["normal_world"] - np.asarray([1.0, 0.0, 0.0])) / AXIS_SCALE)
            values.extend((state[side]["distal_world"] - np.asarray([0.0, 0.0, -1.0])) / AXIS_SCALE)
        values.extend((upper_q - seed_upper) / SEED_REGULARIZATION_RAD)
        values.extend((upper_q[:7] - MIRROR_SIGNS * upper_q[7:]) / SYMMETRY_REGULARIZATION_RAD)
        return np.asarray(values, dtype=np.float64)

    lower = np.asarray(model.lowerPositionLimit[15:], dtype=np.float64)
    upper = np.asarray(model.upperPositionLimit[15:], dtype=np.float64)
    solver = least_squares(residual, seed_upper, bounds=(lower, upper), max_nfev=MAX_NFEV, xtol=1.0e-10, ftol=1.0e-10, gtol=1.0e-10)
    q = full(np.asarray(solver.x, dtype=np.float64))
    state = palm_state(pin, model, data, q, patches, palms, r_wb, p_wb, target)
    collisions = self_collision(pin, model, data, geom, geom_data, q)
    jacobian = jacobian_metrics(pin, model, data, q, patches, r_wb)
    force = force_audit(pin, model, data, q, patches, r_wb, EFFORT_RAW_PLACEHOLDER)
    pin.centerOfMass(model, data, q)
    com_world = p_wb + r_wb @ np.asarray(data.com[0], dtype=np.float64)
    limits = bool(np.all(q >= model.lowerPositionLimit) and np.all(q <= model.upperPositionLimit))
    return {
        "beta_deg": float(np.degrees(beta_rad)),
        "beta_rad": float(beta_rad),
        "full_q_29d": q,
        "waist_pitch_joint_rad": float(q[14]),
        "upper_q_14d": q[15:],
        "local_arm_ik": {
            "method": "one_seed_bounded_physical_palm_surface_least_squares_per_fixed_beta",
            "seed": "CP2C_XB0p34_full_precision_upper14",
            "success": bool(solver.success),
            "status": int(solver.status),
            "message": str(solver.message),
            "nfev": int(solver.nfev),
            "cost": float(solver.cost),
            "residual_l2": float(np.linalg.norm(residual(q[15:]))),
            "new_variable_scope": "only fixed waist_pitch beta; lower legs/root/feet/box target unchanged",
        },
        "pinocchio_physical_palm_fk": state,
        "joint_limits_pass": limits,
        "joint_limit_margin_min_rad": float(np.min(np.minimum(q - model.lowerPositionLimit, model.upperPositionLimit - q))),
        "self_collision_pass": not bool(collisions),
        "self_collision_pairs": collisions,
        "jacobian": jacobian,
        "force_audit": force,
        "com_world_m": com_world,
        "mass_kg": float(pin.computeTotalMass(model)),
    }


def build(args: argparse.Namespace) -> dict:
    global EFFORT_RAW_PLACEHOLDER
    if not ONNX.exists() or sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_FROZEN_ONNX_SHA_MISMATCH")
    pin, search, calibration, cp2c, default_q, official_body_order, official_joint_order, effort_raw, _, _ = import_context()
    EFFORT_RAW_PLACEHOLDER = effort_raw
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    if model.nq != 29 or tuple(model.names[1:]) != tuple(official_joint_order):
        raise RuntimeError("FULL_G1_PINOCCHIO_JOINT_ORDER_MISMATCH")
    frozen_body_order = tuple(cp2c.ROBOT_CONTACT_BODY_NAMES)
    if len(frozen_body_order) != 32 or frozen_body_order[0] != "pelvis":
        raise RuntimeError("FROZEN_G1_BODY_ORDER_INVALID")
    frozen = load_frozen_geometry(cp2c, frozen_body_order)
    lower_q, lower_recovery = solve_frozen_leg_configuration(pin, model, data, frozen, default_q)
    r_wb = np.asarray(frozen["robot_root_pelvis"]["T_WB"], dtype=np.float64)[:3, :3]
    p_wb = np.asarray(frozen["robot_root_pelvis"]["position_world_m"], dtype=np.float64)
    stock = load_stock_audit(default_q, model, data, r_wb)
    if stock["fk_forward_sign_disambiguation"]["forward_lean_joint_sign"] != "+":
        raise RuntimeError("EXPECTED_POSITIVE_WAIST_PITCH_FORWARD_FK_SIGN_MISMATCH")
    _, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    patches = search.make_patches(palms)
    seed = load_xb034_seed()
    geom, geom_data = build_full_collision_model(pin, model)
    rear_x = float(frozen["box"]["rear_plane_x_m"])
    target = {"left": np.asarray([rear_x, HALF_SEPARATION, TARGET_Z]), "right": np.asarray([rear_x, -HALF_SEPARATION, TARGET_Z])}
    candidates = []
    for beta in BETA_DEG:
        candidates.append(solve_beta(pin, model, data, geom, geom_data, lower_q, math.radians(beta), seed, patches, palms, r_wb, p_wb, target))
    beta_zero = candidates[0]
    for item in candidates:
        item["shoulder_forward_displacement_relative_beta0_m"] = {
            side: float(item["pinocchio_physical_palm_fk"][side]["shoulder_xyz_world_m"][0] - beta_zero["pinocchio_physical_palm_fk"][side]["shoulder_xyz_world_m"][0])
            for side in ("left", "right")
        }
    frozen_compact = dict(frozen)
    frozen_compact.pop("body_snapshot")
    return {
        "stage": "STAGE_A0_DYNAMIC_AWARE_PUSHING_POSTURE_AUDIT",
        "run_root": str(args.run_root),
        "control_contract": {
            "official_frozen_onnx": str(ONNX),
            "official_onnx_sha256": ONNX_SHA256,
            "official_commit": "a9676d8494f57777cf8d266a644ac8e45833301",
            "root_height_command_m": 0.75,
            "root_and_pelvis_world_transform": "frozen from CP2C initial real-collider snapshot",
            "box_motion": "NO",
            "physical_box_spawned": "NO (later renderer uses a verified visual-only box)",
            "locomotion_started": "NO",
            "training_started": "NO",
            "allowed_beta_deg": list(BETA_DEG),
            "x_B_changed": False,
            "z_sweep": False,
            "s_sweep": False,
            "root_height_sweep": False,
            "ik_search": "one local arm solve per specified beta from one existing XB0p34 seed",
        },
        "frozen_feet_box_standoff": frozen_compact,
        "lower_body_freeze_recovery": lower_recovery,
        "stock_torso_command_audit": stock,
        "target": {
            "box_dimensions_m": BOX_DIMS,
            "rear_plane_x_m": rear_x,
            "physical_palm_anchor_targets_world_m": target,
            "contact_height_m": TARGET_Z,
            "half_separation_m": HALF_SEPARATION,
            "palm_semantics": {"normal_world": [1.0, 0.0, 0.0], "distal_world": [0.0, 0.0, -1.0]},
        },
        "candidates_pre_render": candidates,
        "STOCK_TORSO_LEAN_COMMAND": "UNSUPPORTED",
        "training_started": False,
        "physics_or_contact_started": False,
    }


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"stage_a0_dynamic_aware_pushing_posture_audit_{stamp}")
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=True)
    result = build(args)
    write_json(args.run_root / "stage_a0_static_preliminary.json", result)
    write_json(args.run_root / "frozen_feet_box_standoff.json", result["frozen_feet_box_standoff"])
    write_json(args.run_root / "stock_torso_command_audit.json", result["stock_torso_command_audit"])
    print(f"RUN_ROOT={args.run_root}")
    print("STOCK_TORSO_LEAN_COMMAND=UNSUPPORTED")
    print("DYNAMIC_STARTED=NO")
    print("TRAINING_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
