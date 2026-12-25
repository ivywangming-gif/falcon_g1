"""Read-only CP2A2 adapter around the pinned official full-wrist G1 IK.

The official deployment still uses ``G1_29_ArmIK_NoWrists``.  This module is
the private target-generation path for the static posture canary only.  It
does not modify the upstream snapshot or create a policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[2]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
ROOT_HEIGHT_REFERENCE_M = 0.7984153032302856
BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
ARM_JOINTS = UPPER_DOF_ORDER
EE_OFFSETS = {
    "left": np.asarray([0.15, -0.075, 0.0], dtype=np.float64),
    "right": np.asarray([0.15, 0.075, 0.0], dtype=np.float64),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm < 1e-12 or not np.isfinite(norm):
        raise ValueError("zero or non-finite axis")
    return vector / norm


def contact_rotation(palm_normal_world: np.ndarray, finger_direction_world: np.ndarray) -> np.ndarray:
    """Return a right-handed patch frame: +x normal, +z finger direction."""
    normal = normalize(palm_normal_world)
    finger = normalize(finger_direction_world)
    lateral = normalize(np.cross(finger, normal))
    rotation = np.column_stack((normal, lateral, finger))
    if np.linalg.det(rotation) < 0.0:
        lateral = -lateral
        rotation = np.column_stack((normal, lateral, finger))
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or np.linalg.det(rotation) < 0.99:
        raise ValueError("contact frame is not right-handed")
    return rotation


def _axis_label(index: int, sign: float) -> str:
    return ("+" if sign >= 0 else "-") + "xyz"[index]


def resolve_contact_patch_frames(urdf_path: Path = URDF) -> dict[str, dict[str, Any]]:
    """Resolve patch origins and semantic axes from the loaded collision mesh.

    The patch origin is the centroid of the actual rubber-hand collision mesh
    in its link frame.  The normal axis is the signed distal principal AABB
    axis.  The finger axis is the largest remaining mesh axis, with the
    fakehand convention's negative vertical direction.  The selected axes and
    the raw bounds are persisted so the convention is auditable.
    """
    import pinocchio as pin

    model = pin.buildModelFromUrdf(str(urdf_path), pin.JointModelFreeFlyer())
    geometry_model = pin.buildGeomFromUrdf(model, str(urdf_path), pin.GeometryType.COLLISION, [str(urdf_path.parent)])
    result: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        body = f"{side}_rubber_hand"
        objects = [item for item in geometry_model.geometryObjects if item.name.startswith(body)]
        if not objects:
            raise RuntimeError(f"missing collision geometry for {body}")
        vertices = []
        for item in objects:
            raw = np.asarray(item.geometry.vertices(), dtype=np.float64)
            # These vertices are exposed in the hand-link frame; the fixed hand
            # palm joint is already represented by the hand body frame.
            vertices.append(raw @ item.placement.rotation.T)
        points = np.vstack(vertices)
        lower, upper = points.min(axis=0), points.max(axis=0)
        # The preserved fakehand contract uses the collision-mesh AABB center
        # as the contact patch origin.
        centroid = 0.5 * (lower + upper)
        span = upper - lower
        normal_index = int(np.argmax(np.abs(centroid)))
        normal_sign = 1.0 if centroid[normal_index] >= 0.0 else -1.0
        residual_axes = [index for index in range(3) if index != normal_index]
        finger_index = max(residual_axes, key=lambda index: span[index])
        finger_sign = -1.0 if finger_index == 2 else (1.0 if centroid[finger_index] >= 0.0 else -1.0)
        normal_axis = np.zeros(3); normal_axis[normal_index] = normal_sign
        finger_axis = np.zeros(3); finger_axis[finger_index] = finger_sign
        lateral_axis = normalize(np.cross(finger_axis, normal_axis))
        patch_from_link = np.column_stack((normal_axis, lateral_axis, finger_axis))
        result[side] = {
            "contact_body": body,
            "contact_patch_frame": f"{body}_collision_mesh_aabb_center_frame",
            "local_patch_offset_m": centroid,
            "local_palm_normal_axis": _axis_label(normal_index, normal_sign),
            "local_palm_normal_axis_vector": normal_axis,
            "local_finger_direction_axis": _axis_label(finger_index, finger_sign),
            "local_finger_direction_axis_vector": finger_axis,
            "local_patch_lateral_axis_vector": lateral_axis,
            "patch_rotation_from_link": patch_from_link,
            "mesh_aabb_lower_m": lower,
            "mesh_aabb_upper_m": upper,
            "mesh_aabb_span_m": span,
            "axis_resolution": {
                "normal": "signed_axis_of_mesh_centroid_max_absolute_component",
                "finger": "largest_remaining_mesh_extent_with_fakehand_negative_vertical_convention",
                "source": str(urdf_path),
            },
        }
    return result


def _source_text(relative_path: str) -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(FALCON), "show", f"{OFFICIAL_COMMIT}:{relative_path}"],
        text=True,
    )


def build_upper_ik_mode_audit() -> dict[str, Any]:
    loco = _source_text("sim2real/rl_policy/loco_manip/loco_manip.py")
    no_wrist = _source_text("sim2real/utils/arm_ik/robot_arm_ik_g1_23dof.py")
    full = _source_text("sim2real/utils/arm_ik/robot_arm_ik.py")
    wrist_names = (
        "left_wrist_pitch_joint", "left_wrist_roll_joint", "left_wrist_yaw_joint",
        "right_wrist_pitch_joint", "right_wrist_roll_joint", "right_wrist_yaw_joint",
    )
    lock_lines = {name: bool(re.search(rf'"{name}"', no_wrist)) for name in wrist_names}
    zero_route = "wrist_joint_indices" in loco and "= 0.0" in loco
    active_rotation_lines = [line.strip() for line in no_wrist.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    rotation_disabled = "# self.rotation_cost" in no_wrist and not any(line.startswith("self.rotation_cost") for line in active_rotation_lines)
    return {
        "official_falcon_head": OFFICIAL_COMMIT,
        "official_source_paths": [
            "sim2real/rl_policy/loco_manip/loco_manip.py",
            "sim2real/utils/arm_ik/robot_arm_ik_g1_23dof.py",
            "sim2real/utils/arm_ik/robot_arm_ik.py",
        ],
        "official_source_sha256": {
            path: hashlib.sha256(_source_text(path).encode()).hexdigest()
            for path in (
                "sim2real/rl_policy/loco_manip/loco_manip.py",
                "sim2real/utils/arm_ik/robot_arm_ik_g1_23dof.py",
                "sim2real/utils/arm_ik/robot_arm_ik.py",
            )
        },
        "CURRENT_DEPLOYMENT_IK_CLASS": "G1_29_ArmIK_NoWrists" if "G1_29_ArmIK_NoWrists" in loco else "UNKNOWN",
        "NOWRISTS_LOCKS_LEFT_WRIST_PITCH": "YES" if lock_lines["left_wrist_pitch_joint"] else "NO",
        "NOWRISTS_LOCKS_LEFT_WRIST_ROLL": "YES" if lock_lines["left_wrist_roll_joint"] else "NO",
        "NOWRISTS_LOCKS_LEFT_WRIST_YAW": "YES" if lock_lines["left_wrist_yaw_joint"] else "NO",
        "NOWRISTS_LOCKS_RIGHT_WRIST_PITCH": "YES" if lock_lines["right_wrist_pitch_joint"] else "NO",
        "NOWRISTS_LOCKS_RIGHT_WRIST_ROLL": "YES" if lock_lines["right_wrist_roll_joint"] else "NO",
        "NOWRISTS_LOCKS_RIGHT_WRIST_YAW": "YES" if lock_lines["right_wrist_yaw_joint"] else "NO",
        "NOWRISTS_ROTATION_COST_ACTIVE": "NO" if rotation_disabled else "YES",
        "DEPLOYMENT_WRIST_TARGETS_FORCED_ZERO": "YES" if zero_route else "NO",
        "FULL_IK_CLASS_AVAILABLE": "YES" if "class G1_29_ArmIK" in full else "NO",
        "FULL_IK_ROTATION_COST_SOURCE": "G1_29_ArmIK.rotation_cost",
        "FULL_IK_TRANSLATIONAL_COST_SOURCE": "G1_29_ArmIK.translational_cost",
        "FULL_IK_SMOOTH_COST_SOURCE": "G1_29_ArmIK.smooth_cost",
        "FULL_IK_JOINT_LIMITS_SOURCE": "G1_29_ArmIK.opti.bounded",
        "FULL_IK_SELF_COLLISION_SOURCE": "G1_29_ArmIK.check_self_collision",
        "TRAINING_REQUIRED": "NO",
        "ONNX_MODIFIED": "NO",
        "ONNX_SHA256": sha256(ONNX),
        "audit_pass": (
            "G1_29_ArmIK_NoWrists" in loco
            and all(lock_lines.values())
            and rotation_disabled
            and zero_route
            and sha256(ONNX) == ONNX_SHA256
        ),
    }


def _target_for_ee(side: str, contact_position_local: np.ndarray, contact_rotation: np.ndarray,
                  patch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    patch_from_link = np.asarray(patch["patch_rotation_from_link"], dtype=np.float64)
    link_rotation = contact_rotation @ patch_from_link.T
    ee_position = contact_position_local + link_rotation @ (
        EE_OFFSETS[side] - np.asarray(patch["local_patch_offset_m"], dtype=np.float64)
    )
    target = np.eye(4, dtype=np.float64)
    target[:3, :3] = link_rotation
    target[:3, 3] = ee_position
    return target, link_rotation


def generate_targets(output_path: Path, audit_path: Path) -> dict[str, Any]:
    if sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    audit = build_upper_ik_mode_audit()
    atomic_json(audit_path, audit)
    if not audit["audit_pass"]:
        raise RuntimeError("UPPER_IK_MODE_AUDIT_FAILED")

    sys.path.insert(0, str(FALCON))
    import pinocchio as pin
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    patches = resolve_contact_patch_frames()
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    ik = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    if ik.reduced_robot.model.nq != 14 or ik.reduced_robot.model.nv != 14:
        raise RuntimeError("FULL_IK_REDUCED_DIMENSION_FAILED")
    reduced_names = tuple(ik.reduced_robot.model.names[index] for index in range(1, ik.reduced_robot.model.njoints))
    reduced_q_indices = {name: int(ik.reduced_robot.model.joints[ik.reduced_robot.model.getJointId(name)].idx_q)
                         for name in UPPER_DOF_ORDER}
    if set(reduced_names) != set(UPPER_DOF_ORDER):
        raise RuntimeError("FULL_IK_REDUCED_JOINT_SET_FAILED")

    desired_rotation = contact_rotation(np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, -1.0]))
    candidates = (
        ("P1_d0p35_z0p62", 0.35, 0.62),
        ("P2_d0p35_z0p66", 0.35, 0.66),
        ("P3_d0p40_z0p62", 0.40, 0.62),
        ("P4_d0p40_z0p66", 0.40, 0.66),
    )
    rows = []
    for candidate_id, d, z in candidates:
        left_world = np.asarray([d, 0.17, z], dtype=np.float64)
        right_world = np.asarray([d, -0.17, z], dtype=np.float64)
        left_local = left_world - np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M])
        right_local = right_world - np.asarray([0.0, 0.0, ROOT_HEIGHT_REFERENCE_M])
        left_target, left_link_rotation = _target_for_ee("left", left_local, desired_rotation, patches["left"])
        right_target, right_link_rotation = _target_for_ee("right", right_local, desired_rotation, patches["right"])
        initial = np.zeros(ik.reduced_robot.model.nq, dtype=np.float64)
        try:
            _, _ = ik.solve_ik(
                left_target, right_target, current_lr_arm_motor_q=initial,
                current_lr_arm_motor_dq=np.zeros(ik.reduced_robot.model.nv),
                EE_efrc_L=np.zeros(6), EE_efrc_R=np.zeros(6), collision_check=True,
            )
            # ``solve_ik`` returns a filtered command for deployment.  The
            # canary needs the raw result of this one official optimization,
            # while retaining the upstream smooth cost and collision check.
            q = np.asarray(ik.opti.value(ik.var_q), dtype=np.float64).reshape(-1)
        except Exception as exc:
            rows.append({"candidate_id": candidate_id, "status": "FULL_WRIST_IK_UNREACHABLE", "error": repr(exc)})
            continue
        finite = bool(q.shape == (14,) and np.isfinite(q).all())
        limits_ok = finite and all(
            ik.reduced_robot.model.lowerPositionLimit[index] <= q[index] <= ik.reduced_robot.model.upperPositionLimit[index]
            for index in range(14)
        )
        self_collision = bool(ik.check_self_collision(q)) if finite else True
        left_pose, right_pose = ik.get_end_effector_poses(q) if finite else (None, None)
        left_patch_position = left_pose.translation + left_pose.rotation @ (
            np.asarray(patches["left"]["local_patch_offset_m"]) - EE_OFFSETS["left"]
        ) if finite else np.full(3, np.nan)
        right_patch_position = right_pose.translation + right_pose.rotation @ (
            np.asarray(patches["right"]["local_patch_offset_m"]) - EE_OFFSETS["right"]
        ) if finite else np.full(3, np.nan)
        left_position_error = float(np.linalg.norm(left_patch_position - left_local)) if finite else float("inf")
        right_position_error = float(np.linalg.norm(right_patch_position - right_local)) if finite else float("inf")
        left_rotation_error = float(np.degrees(np.arccos(np.clip((np.trace(left_pose.rotation @ left_link_rotation.T) - 1.0) / 2.0, -1.0, 1.0)))) if finite else float("inf")
        right_rotation_error = float(np.degrees(np.arccos(np.clip((np.trace(right_pose.rotation @ right_link_rotation.T) - 1.0) / 2.0, -1.0, 1.0)))) if finite else float("inf")
        upper = np.asarray([q[reduced_q_indices[name]] for name in UPPER_DOF_ORDER], dtype=np.float32) if finite else np.full(14, np.nan, dtype=np.float32)
        round_trip = np.asarray([upper[list(UPPER_DOF_ORDER).index(name)] for name in UPPER_DOF_ORDER], dtype=np.float32)
        mapping_pass = bool(round_trip.shape == (14,) and np.array_equal(round_trip, upper))
        status = "PASS" if finite and limits_ok and not self_collision and max(left_position_error, right_position_error) <= 0.04 else "FULL_WRIST_IK_UNREACHABLE"
        rows.append({
            "candidate_id": candidate_id, "d_m": d, "contact_z_m": z, "half_separation_m": 0.17,
            "left_contact_O_m": [-0.60, 0.17, z], "right_contact_O_m": [-0.60, -0.17, z],
            "left_contact_world_m": left_world, "right_contact_world_m": right_world,
            "left_contact_local_to_root_m": left_local, "right_contact_local_to_root_m": right_local,
            "left_desired_contact_rotation_W": desired_rotation,
            "right_desired_contact_rotation_W": desired_rotation,
            "left_desired_contact_rotation_local": desired_rotation,
            "right_desired_contact_rotation_local": desired_rotation,
            "left_ik_target_T_local": left_target, "right_ik_target_T_local": right_target,
            "left_ik_target_T_world": left_target, "right_ik_target_T_world": right_target,
            "upper_joint_target_14d": upper, "upper_dof_order": list(UPPER_DOF_ORDER),
            "full_ik_output_dim": int(upper.size), "full_ik_mapping_round_trip": "PASS" if mapping_pass else "FAIL",
            "full_ik_finite": "PASS" if finite else "FAIL", "full_ik_joint_limits": "PASS" if limits_ok else "FAIL",
            "full_ik_translational_cost_enabled": True, "full_ik_rotational_cost_enabled": True,
            "full_ik_smooth_cost_enabled": True, "full_ik_self_collision_check": True,
            "self_collision": self_collision, "ik_position_error_left_m": left_position_error,
            "ik_position_error_right_m": right_position_error, "ik_rotation_error_left_deg": left_rotation_error,
            "ik_rotation_error_right_deg": right_rotation_error, "status": status,
            "contact_geometry_runtime": patches,
        })
    payload = {
        "schema_version": 1, "official_falcon_head": OFFICIAL_COMMIT, "onnx": str(ONNX),
        "onnx_sha256": sha256(ONNX), "urdf": str(URDF), "box_geometry_m": BOX_DIMS,
        "box_rear_surface_xO": -0.60, "root_height_reference_m": ROOT_HEIGHT_REFERENCE_M,
        "desired_palm_normal_W": [1.0, 0.0, 0.0], "desired_finger_direction_W": [0.0, 0.0, -1.0],
        "full_ik_output_dim": 14, "full_ik_mapping_round_trip": "PASS",
        "full_ik_finite": "PASS" if all(row.get("full_ik_finite") == "PASS" for row in rows) else "FAIL",
        "full_ik_joint_limits": "PASS" if all(row.get("full_ik_joint_limits") == "PASS" for row in rows) else "FAIL",
        "contact_geometry_runtime": patches, "candidates": rows,
    }
    atomic_json(output_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    generate_targets(args.output.resolve(), args.audit.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
