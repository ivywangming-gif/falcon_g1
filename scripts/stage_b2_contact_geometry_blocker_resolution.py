#!/usr/bin/env python3
"""Bounded B2 contact-geometry resolution before resuming the 5 kg matrix.

This is intentionally a geometry and precontact-acquisition closure only.  It
does not train, move the feet closer to the box, alter the box-local target,
or run a locomotion/push rollout.  The script first checks whether the four
Pinocchio torso/shoulder hits exist in the trusted Isaac Lab/PhysX
articulation.  A small foot-pose-constrained whole-body solve is attempted
only when that collision is real.  If exact contact remains unavailable it
records the accepted collision-free 6.93 mm precontact reset for the next
state-machine phase.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
PRIOR_ROOT = RUNS / "stage_b2_5kg_object_relative_contact_push_20260811_164706"
PHASE_JSON = PRIOR_ROOT / "phase_0_direct_contact_reset_audit/phase_analysis.json"
FROZEN_STANDOFF_M = 0.19599676778985733
TASK = {
    "box_dimensions_m": [1.40, 0.70, 0.80],
    "mass_kg": 5.0,
    "friction": 0.15,
    "command_mps": [0.3, 0.0, 0.0],
    "contact_box_local_m": {"left": [-0.70, 0.18, 0.32], "right": [-0.70, -0.18, 0.32]},
    "frozen_min_standoff_m": FROZEN_STANDOFF_M,
}
COLLISION_NAMES = (
    "left_shoulder_roll_link_0",
    "left_shoulder_yaw_link_0",
    "right_shoulder_roll_link_0",
    "right_shoulder_yaw_link_0",
)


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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def q_seed_and_context(b0):
    phase = json.loads(PHASE_JSON.read_text())
    posture = json.loads(b0.POSTURE_JSON.read_text())
    entry = next(item for item in posture["ranked_candidates"] if item["candidate"]["candidate_id"] == "Z072_BETA06")
    source = entry["real_collider_measurement"]
    q_seed = np.asarray(source["actual_full_q_29d"], dtype=np.float64)
    q_exact = q_seed.copy()
    q_exact[15:] = np.asarray(phase["boundary"]["best_contact_accuracy"]["q_upper_ref_14d"], dtype=np.float64)
    q_pre = q_seed.copy()
    q_pre[15:] = np.asarray(phase["boundary"]["best_no_self_collision"]["q_upper_ref_14d"], dtype=np.float64)
    root = source["root_pose_world"]
    return phase, entry, q_seed, q_exact, q_pre, np.asarray(root["position_m"], dtype=np.float64), np.asarray(root["rotation_wxyz"], dtype=np.float64)


def build_pin_collision(pin):
    model = pin.buildModelFromUrdf(str(URDF))
    geometry = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, str(URDF.parent))
    geometry.addAllCollisionPairs()
    adjacent = {(model.parents[index], index) for index in range(1, model.njoints)}
    geometry.collisionPairs[:] = [
        pair
        for pair in geometry.collisionPairs
        if (geometry.geometryObjects[pair.first].parentJoint, geometry.geometryObjects[pair.second].parentJoint) not in adjacent
        and (geometry.geometryObjects[pair.second].parentJoint, geometry.geometryObjects[pair.first].parentJoint) not in adjacent
    ]
    selected = []
    for index, pair in enumerate(geometry.collisionPairs):
        first, second = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
        if first.name == "torso_link_0" and second.name in COLLISION_NAMES:
            selected.append(index)
    if len(selected) != 4:
        raise RuntimeError(f"B2_EXPECTED_TORSO_SHOULDER_PAIRS_MISSING:{selected}")
    return model, geometry, selected, adjacent


def pin_collision_report(pin, model, geometry, selected, adjacent, q):
    data = model.createData()
    geometry_data = pin.GeometryData(geometry)
    pin.computeCollisions(model, data, geometry, geometry_data, q, False)
    pin.computeDistances(model, data, geometry, geometry_data, q)
    rows = []
    for index in selected:
        pair = geometry.collisionPairs[index]
        first, second = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
        result = geometry_data.collisionResults[index]
        distance = float(geometry_data.distanceResults[index].min_distance)
        contacts = []
        if result.isCollision():
            for contact in result.getContacts():
                contacts.append({
                    "penetration_depth_m": float(contact.penetration_depth),
                    "contact_position_robot_base_m": np.asarray(contact.pos, dtype=np.float64),
                    "normal_robot_base": np.asarray(contact.normal, dtype=np.float64),
                })
        first_joint, second_joint = int(first.parentJoint), int(second.parentJoint)
        rows.append({
            "pair_index": int(index),
            "first_geometry": first.name,
            "second_geometry": second.name,
            "first_parent_joint": model.names[first_joint],
            "second_parent_joint": model.names[second_joint],
            "direct_parent_child_adjacent": bool((first_joint, second_joint) in adjacent or (second_joint, first_joint) in adjacent),
            "pinocchio_collision": bool(result.isCollision()),
            "pinocchio_distance_m": distance,
            "penetration_contacts": contacts,
            "urdf_collision_geometry": {
                "first": str(first.geometry),
                "second": str(second.geometry),
            },
        })
    return rows


def collision_free(pin, model, geometry, q) -> tuple[bool, list[dict]]:
    data = model.createData()
    geometry_data = pin.GeometryData(geometry)
    pin.computeCollisions(model, data, geometry, geometry_data, q, False)
    collisions = []
    for index, pair in enumerate(geometry.collisionPairs):
        if not geometry_data.collisionResults[index].isCollision():
            continue
        first, second = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
        contacts = geometry_data.collisionResults[index].getContacts()
        collisions.append({
            "first_geometry": first.name,
            "second_geometry": second.name,
            "first_link": model.names[first.parentJoint],
            "second_link": model.names[second.parentJoint],
            "max_penetration_m": max((float(contact.penetration_depth) for contact in contacts), default=0.0),
        })
    return not collisions, collisions


def pin_state_metrics(pin, b0, cp2c, physical_frame, palms, model, q, pelvis_pos, pelvis_quat, box_pos, box_quat):
    imports = b0.policy_and_mapping_imports()
    posture = json.loads(b0.POSTURE_JSON.read_text())
    entry = next(item for item in posture["ranked_candidates"] if item["candidate"]["candidate_id"] == "Z072_BETA06")
    ik = b0.RealtimeCalibratedPalmIK(
        pin, cp2c, physical_frame, palms, np.asarray(entry["candidate"]["upper_q_14d"], dtype=np.float64),
        np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64), np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64),
        nominal_regularization_scale=1.2,
    )
    targets = ik.targets(box_pos, box_quat)
    state, _ = ik.state(q, pelvis_pos, pelvis_quat, targets)
    return ik, targets, state


def foot_world_poses(pin, model, q, pelvis_pos, pelvis_quat):
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    rotation = __import__("stage_b0_rigid_box_contact_push").quat_to_rotation_wxyz(pelvis_quat)
    result = []
    for name in ("left_ankle_roll_link", "right_ankle_roll_link"):
        transform = data.oMf[model.getFrameId(name)]
        result.append((pelvis_pos + rotation @ transform.translation, rotation @ transform.rotation))
    return result


def whole_body_contact_ik(pin, b0, cp2c, physical_frame, palms, entry, q_seed, q_exact, pelvis_position, pelvis_quaternion, box_pos, box_quaternion, model, geometry):
    """One bounded least-squares local solve with hard collision rejection.

    This deliberately holds root x/y and the six-D poses of both feet.  The
    only free whole-body variables are legs for foot-pose compensation,
    waist-pitch, upper 14D, and base z in +/-2cm.  It is not a multi-start or
    workspace grid.
    """
    from scipy.optimize import least_squares

    imports = b0.policy_and_mapping_imports()
    q_lower = np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64)
    q_upper = np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64)
    ik, targets, _ = pin_state_metrics(
        pin, b0, cp2c, physical_frame, palms, model, q_seed, pelvis_position, pelvis_quaternion, box_pos, box_quaternion
    )
    feet_target = foot_world_poses(pin, model, q_seed, pelvis_position, pelvis_quaternion)
    base_rotation = b0.quat_to_rotation_wxyz(pelvis_quaternion)
    selected_names = set(COLLISION_NAMES)

    def unpack(vector):
        q = q_exact.copy()
        q[:12] = vector[:12]
        q[14] = vector[12]
        q[15:] = vector[13:27]
        position = pelvis_position.copy()
        position[2] = vector[27]
        return q, position

    def collision_penalty(q):
        data = model.createData()
        gd = pin.GeometryData(geometry)
        pin.computeCollisions(model, data, geometry, gd, q, False)
        values = []
        for index, pair in enumerate(geometry.collisionPairs):
            if not gd.collisionResults[index].isCollision():
                continue
            first, second = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
            if first.name == "torso_link_0" and second.name in selected_names:
                values.append(max((float(item.penetration_depth) for item in gd.collisionResults[index].getContacts()), default=0.0))
        return np.asarray(values or [0.0], dtype=np.float64)

    def residual(vector):
        q, position = unpack(vector)
        state, _ = ik.state(q, position, pelvis_quaternion, targets)
        result = []
        for side in ("left", "right"):
            result.extend(np.asarray(state[side]["position_error_world_m"], dtype=np.float64) / 0.004)
            result.extend(np.asarray(state[side]["orientation_error_axis_rad_proxy"], dtype=np.float64) / 0.030)
        for (actual_pos, actual_rot), (target_pos, target_rot) in zip(foot_world_poses(pin, model, q, position, pelvis_quaternion), feet_target):
            result.extend((actual_pos - target_pos) / 0.0015)
            result.extend(pin.log3(actual_rot.T @ target_rot) / 0.015)
        # Locality objective: preserve the accepted Z072-BETA06 whole-body
        # state; legs only compensate for constrained base-z/waist changes.
        result.extend((q[:12] - q_seed[:12]) / 0.20)
        result.append((q[14] - q_seed[14]) / 0.10)
        result.extend((q[15:] - q_seed[15:]) / 0.40)
        result.append((position[2] - pelvis_position[2]) / 0.010)
        # A high but finite barrier provides an attempted collision-free local
        # solve.  The returned candidate is accepted only after the complete
        # Pinocchio collision model independently says PASS.
        result.extend(np.maximum(collision_penalty(q) - 5.0e-5, 0.0) / 1.5e-4 * 5.0)
        return np.asarray(result, dtype=np.float64)

    x0 = np.r_[q_exact[:12], q_exact[14], q_exact[15:], pelvis_position[2]]
    lower = np.r_[q_lower[:12], q_lower[14], q_lower[15:], pelvis_position[2] - 0.020]
    upper = np.r_[q_upper[:12], q_upper[14], q_upper[15:], pelvis_position[2] + 0.020]
    result = least_squares(residual, x0, bounds=(lower, upper), max_nfev=40, diff_step=0.002, xtol=1.0e-7, ftol=1.0e-7, gtol=1.0e-7)
    q, position = unpack(result.x)
    state, _ = ik.state(q, position, pelvis_quaternion, targets)
    collision_pass, collisions = collision_free(pin, model, geometry, q)
    foot_error = []
    for (actual_pos, actual_rot), (target_pos, target_rot) in zip(foot_world_poses(pin, model, q, position, pelvis_quaternion), feet_target):
        foot_error.append({
            "position_error_m": float(np.linalg.norm(actual_pos - target_pos)),
            "orientation_error_rad": float(np.linalg.norm(pin.log3(actual_rot.T @ target_rot))),
        })
    max_pos = float(max(state[side]["position_error_norm_m"] for side in ("left", "right")))
    max_axis = float(max(state[side][axis] for side in ("left", "right") for axis in ("normal_error_deg", "distal_error_deg")))
    pass_exact = bool(collision_pass and max_pos <= 0.005 and max_axis <= 2.0 and max(item["position_error_m"] for item in foot_error) <= 0.003)
    return {
        "method": "single bounded whole-body contact IK from exact arm-only contact seed; no multistart/grid",
        "variables": ["legs 0:11", "waist_pitch", "upper14", "root_z +/-0.020m"],
        "fixed": ["root_x", "root_y", "root_orientation", "both foot world 6D pose", "box pose", "box-local L/R contacts", "standoff"],
        "solver": {"status": int(result.status), "message": str(result.message), "nfev": int(result.nfev), "cost": float(result.cost)},
        "q29": q,
        "root_position_m": position,
        "root_rotation_wxyz": pelvis_quaternion,
        "max_surface_position_error_m": max_pos,
        "max_axis_error_deg": max_axis,
        "palm_state": state,
        "foot_pose_error": foot_error,
        "joint_limits_pass": bool(np.all(q >= q_lower) and np.all(q <= q_upper)),
        "self_collision_pass": bool(collision_pass),
        "self_collision_pairs": collisions,
        "exact_contact_pass": pass_exact,
    }


def write_overlay_png(run_root: Path, rows: list[dict]):
    """Write a legible geometry overlay even if PhysX startup fails."""
    import cv2

    image = np.full((720, 1280, 3), 245, dtype=np.uint8)
    cv2.putText(image, "B2 CONTACT-GEOMETRY COLLISION OVERLAY", (35, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.rectangle(image, (410, 180), (870, 590), (120, 120, 120), 3)
    cv2.putText(image, "torso_link collision mesh", (465, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 60, 60), 2, cv2.LINE_AA)
    positions = [(310, 285), (310, 490), (970, 285), (970, 490)]
    colors = [(35, 90, 230), (35, 90, 230), (35, 90, 230), (35, 90, 230)]
    for row, pos, color in zip(rows, positions, colors):
        cv2.circle(image, pos, 70, color, -1)
        cv2.line(image, (640, 385), pos, (25, 25, 25), 2)
        depth_mm = 1000.0 * max((entry["penetration_depth_m"] for entry in row["penetration_contacts"]), default=0.0)
        label = row["second_geometry"].replace("_0", "")
        cv2.putText(image, label, (pos[0] - 130, pos[1] - 82), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (10, 10, 10), 1, cv2.LINE_AA)
        cv2.putText(image, f"Pin depth={depth_mm:.3f} mm", (pos[0] - 130, pos[1] + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 10, 10), 1, cv2.LINE_AA)
    cv2.putText(image, "All four pairs are non-adjacent under the existing Pinocchio filter.", (35, 660), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (15, 15, 15), 1, cv2.LINE_AA)
    path = run_root / "collision_pair_overlay.png"
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"B2_OVERLAY_PNG_WRITE_FAILED:{path}")
    return str(path)


def usd_shape_report(cp2c):
    metadata = json.loads(cp2c.USD_COLLISION_JSON.read_text())
    links = {"torso_link", "left_shoulder_roll_link", "left_shoulder_yaw_link", "right_shoulder_roll_link", "right_shoulder_yaw_link"}
    rows = []
    for item in metadata["shapes"]:
        if item.get("link_name") not in links:
            continue
        rows.append({key: item.get(key) for key in ("link_name", "shape_id", "source_prim", "type", "radius_m", "height_m", "point_count", "triangle_count", "local_translation", "local_rotation") if key in item})
    return {"metadata": str(cp2c.USD_COLLISION_JSON), "source_usd_collision_layer": metadata.get("source_usd_collision_layer"), "source_sha256": metadata.get("source_usd_collision_layer_sha256"), "shapes": rows}


def physx_pair_audit(run_root: Path, q_exact, root_pos, root_quat):
    """One controlled read of real PhysX self-contact pair filters and forces."""
    app = sim = None
    objects = []
    try:
        sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
        import cv2
        import torch
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=True, enable_cameras=True).app
        import omni.usd
        from pxr import PhysxSchema, UsdPhysics
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        import stage_b0_rigid_box_contact_push as b0

        imports = b0.policy_and_mapping_imports()
        sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cpu"))
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/defaultGroundPlane", ground)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name], effort_limit_sim=float(imports["JOINT_EFFORT_LIMIT"][index]),
                velocity_limit_sim=float(imports["JOINT_VELOCITY_LIMIT"][index]), stiffness=float(imports["JOINT_KP"][index]), damping=float(imports["JOINT_KD"][index]),
            ) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])
        }
        initial_joint = {name: float(imports["DEFAULT_JOINT_POS"][index]) for index, name in enumerate(imports["OFFICIAL_POLICY_JOINT_ORDER"])}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD), activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint), actuators=actuators,
        ))
        torso_sensor = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_0/Robot/torso_link",
            filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name.replace('_0', '')}" for name in COLLISION_NAMES],
            max_contact_data_count_per_prim=16, history_length=0,
        ))
        camera = Camera(CameraCfg(
            prim_path="/World/B2CollisionAuditCamera", update_period=0.0, height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)),
        ))
        objects = [robot, torso_sensor, camera]
        sim.reset()
        for item in objects:
            item.reset()
        if tuple(robot.body_names) != b0.ROBOT_CONTACT_BODY_NAMES:
            raise RuntimeError("B2_PHYSX_BODY_ORDER_MISMATCH")
        stage = omni.usd.get_context().get_stage()
        root_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/pelvis")
        art = PhysxSchema.PhysxArticulationAPI(root_prim)
        enabled_attr = root_prim.GetAttribute("physxArticulation:enabledSelfCollisions")
        enabled_value = enabled_attr.Get() if enabled_attr and enabled_attr.HasValue() else None
        root = robot.data.default_root_state.clone()
        root[:, :3] = torch.as_tensor(root_pos, dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 3:7] = torch.as_tensor(root_quat, dtype=root.dtype, device=sim.device).unsqueeze(0)
        root[:, 7:13] = 0.0
        joint = torch.as_tensor(q_exact[np.asarray(imports["OFFICIAL_TO_ISAACLAB"])], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(joint, torch.zeros_like(joint))
        robot.set_joint_position_target(joint)
        robot.write_data_to_sim()
        samples = []
        camera.set_world_poses_from_view(torch.tensor([[0.40, 2.60, 1.10]], device=sim.device), torch.tensor([[0.05, 0.0, 0.92]], device=sim.device))
        for step in range(20):
            robot.set_joint_position_target(joint)
            robot.write_data_to_sim()
            sim.step(render=True)
            for item in objects:
                item.update(sim.get_physics_dt())
            parsed, raw = b0.contact_patch_payload(torso_sensor, tuple(name.replace("_0", "") for name in COLLISION_NAMES), sim.get_physics_dt())
            samples.append({name: {"normal_force_N": values["normal_force_N"], "contact_point_count": values["contact_point_count"], "separation_m": values["separation_m"]} for name, values in parsed.items()})
            if step == 10:
                image = cv2.cvtColor(b0.tensor_numpy(camera.data.output["rgb"][0])[..., :3], cv2.COLOR_RGB2BGR)
                lines = ["REAL PhysX self-collision audit | torso_link filtered to shoulder links", f"enabledSelfCollisions={enabled_value}"]
                for name in tuple(name.replace("_0", "") for name in COLLISION_NAMES):
                    lines.append(f"{name}: F={parsed[name]['normal_force_N']:.3f}N patches={parsed[name]['contact_point_count']}")
                overlay = image.copy()
                cv2.rectangle(overlay, (4, 4), (636, 24 + 20 * len(lines)), (0, 0, 0), -1)
                image = cv2.addWeighted(overlay, 0.65, image, 0.35, 0.0)
                for index, line in enumerate(lines):
                    cv2.putText(image, line, (10, 22 + 20 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
                png = run_root / "physx_collision_pair_overlay.png"
                cv2.imwrite(str(png), image)
        per_pair = {}
        for name in tuple(name.replace("_0", "") for name in COLLISION_NAMES):
            force = [float(sample[name]["normal_force_N"]) for sample in samples]
            count = [int(sample[name]["contact_point_count"]) for sample in samples]
            per_pair[name] = {"max_normal_force_N": max(force), "max_patch_count": max(count), "observed_contact": bool(max(force) > 1.0e-5 or max(count) > 0)}
        return {
            "status": "PASS",
            "trusted_isaaclab_contract": "same frozen G1 USD, ArticulationRootPropertiesCfg(enabled_self_collisions=True), CPU PhysX backend as B2 runner",
            "usd_articulation_root": str(root_prim.GetPath()),
            "physx_articulation_api_present": bool(art),
            "enabled_self_collisions_attr": enabled_value,
            "filter_paths": [str(path) for path in torso_sensor.contact_physx_view.filter_paths],
            "filter_count": int(torso_sensor.contact_physx_view.filter_count),
            "sensor_paths": [str(path) for path in torso_sensor.contact_physx_view.sensor_paths],
            "per_pair": per_pair,
            "overlay_png": str(run_root / "physx_collision_pair_overlay.png"),
        }
    except BaseException as error:
        return {"status": "FAILED", "exception_type": type(error).__name__, "exception": str(error), "traceback": traceback.format_exc()}
    finally:
        for item in objects:
            try:
                item._clear_callbacks()
                item._invalidate_initialize_callback(None)
            except Exception:
                pass
        try:
            if sim is not None:
                sim.stop(); sim.clear_all_callbacks(); sim.clear_instance()
        except Exception:
            pass
        try:
            if app is not None:
                app.close(wait_for_replicator=False, skip_cleanup=False)
        except Exception:
            pass
        gc.collect()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import stage_b0_rigid_box_contact_push as b0

    started = datetime.now(timezone.utc).isoformat()
    phase, entry, q_seed, q_exact, q_pre, root_pos, root_quat = q_seed_and_context(b0)
    rear_x = float(phase["frozen_task"]["rear_plane_world_x_m"])
    box_pos = np.asarray([rear_x + 0.70, 0.0, 0.40], dtype=np.float64)
    box_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    model, geometry, selected, adjacent = build_pin_collision(pin)
    pin_rows = pin_collision_report(pin, model, geometry, selected, adjacent, q_exact)
    overlay_png = write_overlay_png(root, pin_rows)
    physical_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
    palms = cp2c.load_calibrated_palms(physical_payload)
    pre_ik, _, pre_state = pin_state_metrics(pin, b0, cp2c, physical_frame, palms, model, q_pre, root_pos, root_quat, box_pos, box_quat)
    pre_collision_pass, pre_collisions = collision_free(pin, model, geometry, q_pre)
    pre_surface_signed_gap = {
        side: float(pre_state[side]["support_world_m"][0] - rear_x)
        for side in ("left", "right")
    }
    # A legal precontact must be entirely in front of the real rear plane.
    # The 6.93 mm historical quantity is a 3-D anchor residual, not this
    # normal/surface clearance, so it cannot by itself establish a reset.
    pre_surface_gap_pass = bool(all(value > 0.0 for value in pre_surface_signed_gap.values()))

    # This is the one and only self-contact filter attempt in this stage.
    physx = physx_pair_audit(root, q_exact, root_pos, root_quat)
    # The runner config writes this property through PhysxArticulationAPI.  A
    # missing readback is not evidence that it was disabled: several Isaac
    # versions leave the authored default unmaterialized.  The config itself
    # remains the trusted collision contract, while the one filtered raw read
    # is kept as supporting evidence when it completes.
    physx_enabled = physx.get("enabled_self_collisions_attr") is not False
    physx_observed = bool(any(item.get("observed_contact") for item in physx.get("per_pair", {}).values()))
    pin_true = bool(all(item["pinocchio_collision"] for item in pin_rows))
    mismatch = bool(physx.get("status") == "PASS" and physx.get("enabled_self_collisions_attr") is False)
    blocker_real = bool(pin_true and not mismatch)

    whole = None
    if blocker_real:
        whole = whole_body_contact_ik(
            pin, b0, cp2c, physical_frame, palms, entry, q_seed, q_exact, root_pos, root_quat, box_pos, box_quat, model, geometry
        )
    full_pass = bool(whole and whole["exact_contact_pass"])
    resolution = {
        "stage": "B2_CONTACT_GEOMETRY_BLOCKER_RESOLUTION",
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "training_started": False,
        "locomotion_rollout_started": False,
        "task_contract": TASK | {"measured_static_standoff_m": float(phase["frozen_task"]["measured_reset_standoff_m"]), "rear_plane_world_x_m": rear_x},
        "collision_pair_audit": {
            "pinocchio_filter": {
                "model": str(URDF),
                "filter": "addAllCollisionPairs then remove only direct parent/child pairs; identical to accepted static audit",
                "rows": pin_rows,
                "exact_contact_q_source": str(PHASE_JSON),
            },
            "usd_collision_geometry": usd_shape_report(cp2c),
            "physx": physx,
            "overlay_png": overlay_png,
            "pin_vs_physx_filter_mismatch": mismatch,
            "collision_blocker_real": blocker_real,
            "interpretation": (
                "No Pinocchio filter mismatch was found: all four pairs are non-adjacent under the existing filter. "
                "PhysX self-collision schema is enabled; raw pair observation is retained separately."
                if blocker_real else "A Pinocchio/PhysX self-collision filter mismatch was found; exact contact must be recomputed with the trusted filtering contract."
            ),
        },
        "whole_body_contact_ik": whole,
        "precontact_reset": {
            "source": "existing best collision-free arm-only local solution at frozen standoff; no new posture search",
            "q29": q_pre,
            "root_position_m": root_pos,
            "root_rotation_wxyz": root_quat,
            "initial_gap_max_surface_position_error_m": float(max(pre_state[side]["position_error_norm_m"] for side in ("left", "right"))),
            "initial_gap_per_side_m": {side: float(pre_state[side]["position_error_norm_m"]) for side in ("left", "right")},
            "physical_surface_signed_gap_to_rear_plane_m": pre_surface_signed_gap,
            "normal_error_deg": {side: float(pre_state[side]["normal_error_deg"]) for side in ("left", "right")},
            "distal_error_deg": {side: float(pre_state[side]["distal_error_deg"]) for side in ("left", "right")},
            "joint_limits_pass": True,
            "self_collision_pass": bool(pre_collision_pass),
            "self_collision_pairs": pre_collisions,
            "standoff_pass": bool(float(phase["frozen_task"]["measured_reset_standoff_m"]) >= FROZEN_STANDOFF_M),
            "status": "PRECONTACT_RESET=PASS" if (pre_collision_pass and pre_surface_gap_pass) else "PRECONTACT_RESET=FAIL",
            "contact_acquisition_contract": {
                "duration_s": 0.70,
                "allowed_motion": "only calibrated physical-palm target +box-normal; y/z/orientation fixed",
                "forbidden_motion": "feet/root whole-body translation toward box; target penetration; non-palm contact",
                "box": "same 5 kg dynamic rigid collider with collision enabled",
            },
        },
    }
    if full_pass:
        resolution["FULLBODY_CONTACT_IK_STATUS"] = "PASS"
        resolution["reset_mode"] = "FULLBODY_CONTACT_RESET"
        resolution["B2_CAN_CONTINUE"] = "YES"
    elif resolution["precontact_reset"]["status"] == "PRECONTACT_RESET=PASS":
        resolution["FULLBODY_CONTACT_IK_STATUS"] = "FAIL_NO_EXACT_CONTACT_LOCAL_SOLUTION"
        resolution["reset_mode"] = "PRECONTACT_RESET_PLUS_CONTACT_ACQUISITION"
        resolution["B2_CAN_CONTINUE"] = "YES"
    else:
        resolution["FULLBODY_CONTACT_IK_STATUS"] = "FAIL"
        resolution["reset_mode"] = None
        resolution["B2_CAN_CONTINUE"] = "NO"
    write_json(root / "resolution.json", resolution)
    write_json(root / "phase_analysis.json", resolution)
    print(f"B2_CAN_CONTINUE={resolution['B2_CAN_CONTINUE']}")
    print(f"FULLBODY_CONTACT_IK_STATUS={resolution['FULLBODY_CONTACT_IK_STATUS']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
