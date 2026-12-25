#!/usr/bin/env python3
"""Independent G1 physics sanity gate.

This process creates only the pinned G1 USD, flat ground, contact sensors,
camera, and explicit position PD actuators. It does not construct an
inference session or a learning pipeline.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
DT = 0.005
ROOT_Z = 0.8
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)
FOOTS = ("left_ankle_roll_link", "right_ankle_roll_link")
JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0] + [0] * 14, dtype=np.float32)
KP = np.array([100, 100, 100, 200, 20, 20, 100, 100, 100, 200, 20, 20, 300, 300, 300, 90, 60, 20, 60, 4, 4, 4, 90, 60, 20, 60, 4, 4, 4], dtype=np.float32)
KD = np.array([2.5, 2.5, 2.5, 5, .2, .1, 2.5, 2.5, 2.5, 5, .2, .1, 5, 5, 5, 2, 1, .4, 1, .2, .2, .2, 2, 1, .4, 1, .2, .2, .2], dtype=np.float32)
EFFORT = np.array([88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50, 25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5], dtype=np.float32)
VELOCITY = np.array([32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 37, 37, 37, 37, 37, 37, 37, 22, 22, 37, 37, 37, 37, 37, 22, 22], dtype=np.float32)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temp, path)


def value(obj):
    if obj is None:
        return None
    if hasattr(obj, "detach"):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (tuple, list)):
        return [value(item) for item in obj]
    try:
        return list(obj)
    except TypeError:
        return obj.item() if hasattr(obj, "item") else obj


def attr(prim, names):
    for name in names:
        item = prim.GetAttribute(name)
        if item and item.IsValid() and item.Get() is not None:
            return value(item.Get())
    return None


def api(prim, schema):
    try:
        return bool(prim.HasAPI(schema))
    except Exception:
        try:
            return bool(schema(prim))
        except Exception:
            return False


def rel(prim, name):
    item = prim.GetRelationship(name)
    return [p.pathString for p in item.GetTargets()] if item and item.IsValid() else []


def collision_paths(stage, path, UsdPhysics, PhysxSchema):
    prefix = path.rstrip("/") + "/"
    return [p.GetPath().pathString for p in stage.Traverse()
            if (p.GetPath().pathString == path or p.GetPath().pathString.startswith(prefix))
            and (api(p, UsdPhysics.CollisionAPI) or api(p, PhysxSchema.PhysxCollisionAPI))]


def collision_container_path(stage, path):
    candidate = path.rstrip("/") + "/collisions"
    return candidate if stage.GetPrimAtPath(candidate).IsValid() else None


def fixed_world_root(stage, root_path):
    rows = []
    for prim in stage.Traverse():
        if "FixedJoint" not in prim.GetTypeName():
            continue
        body0, body1 = rel(prim, "physics:body0"), rel(prim, "physics:body1")
        if (root_path in body0 and not body1) or (root_path in body1 and not body0):
            rows.append({"path": prim.GetPath().pathString, "type": prim.GetTypeName(), "body0": body0, "body1": body1})
    return rows


def video_writer(path, cv2):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / DT, (640, 360))
    if not writer.isOpened():
        raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{path}")
    return writer


def contact_row(robot, contact, step, phase):
    pose = robot.data.root_pose_w[0].detach().cpu().numpy()
    vel = robot.data.root_lin_vel_w[0].detach().cpu().numpy()
    com = robot.data.root_com_pose_w[0].detach().cpu().numpy()
    com_vel = robot.data.root_com_vel_w[0].detach().cpu().numpy()
    forces = contact.data.net_forces_w
    forces = np.zeros((len(contact.body_names), 3), dtype=np.float64) if forces is None else forces[0].detach().cpu().numpy()
    indices = {name: i for i, name in enumerate(contact.body_names)}
    if any(name not in indices for name in FOOTS):
        raise RuntimeError(f"FOOT_CONTACT_SENSOR_MAPPING_FAILED:{contact.body_names}")
    foot = np.array([forces[indices[name]] for name in FOOTS], dtype=np.float64)
    foot_fz = np.maximum(foot[:, 2], 0.0)
    nonfoot_ids = [i for name, i in indices.items() if name not in FOOTS]
    nonfoot = float(np.linalg.norm(forces[nonfoot_ids], axis=1).max()) if nonfoot_ids else 0.0
    return {"phase": phase, "step": step, "time_s": step * DT, "root_x_m": float(pose[0]), "root_y_m": float(pose[1]),
            "root_z_m": float(pose[2]), "root_vx_mps": float(vel[0]), "root_vy_mps": float(vel[1]), "root_vz_mps": float(vel[2]),
            "com_z_m": float(com[2]), "com_vz_mps": float(com_vel[2]), "left_foot_fz_N": float(foot_fz[0]),
            "right_foot_fz_N": float(foot_fz[1]), "foot_fz_sum_N": float(foot_fz.sum()), "nonfoot_max_force_N": nonfoot}


def reset_pose(robot, torch, z):
    pose = robot.data.root_pose_w.clone()
    pose[0, :3] = torch.tensor([0.0, 0.0, z], device=pose.device, dtype=pose.dtype)
    pose[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=pose.device, dtype=pose.dtype)
    zero = torch.zeros((1, 6), device=pose.device, dtype=pose.dtype)
    joints = torch.tensor(DEFAULT, device=pose.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(zero)
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    robot.set_joint_position_target(joints)
    robot.set_joint_velocity_target(torch.zeros_like(joints))
    robot.write_data_to_sim()


def run_phase(name, duration, z, robot, contact, sim, camera, torch, cv2, root):
    reset_pose(robot, torch, z)
    sim.step(render=False)
    robot.update(DT)
    contact.update(DT)
    steps, rows = int(round(duration / DT)), []
    writer = video_writer(root / f"{name}.mp4", cv2)
    marks = {0: "first", steps // 2: "middle", max(steps - 1, 0): "last"}
    try:
        for step in range(steps):
            joints = torch.tensor(DEFAULT, device=robot.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
            robot.set_joint_position_target(joints)
            robot.set_joint_velocity_target(torch.zeros_like(joints))
            robot.write_data_to_sim()
            sim.step(render=True)
            robot.update(DT)
            contact.update(DT)
            camera.update(DT)
            row = contact_row(robot, contact, step, name)
            image = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3]
            image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.putText(image, f"FALCON G1 | PHYSICS SANITY | {name}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .46, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(image, f"t={step * DT:5.3f}s root_z={row['root_z_m']:+.3f} root_vz={row['root_vz_mps']:+.3f}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, .43, (80, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(image, f"foot_fz={row['foot_fz_sum_N']:+.1f}N nonfoot={row['nonfoot_max_force_N']:+.1f}N", (12, 70), cv2.FONT_HERSHEY_SIMPLEX, .43, (180, 255, 180), 1, cv2.LINE_AA)
            writer.write(image)
            rows.append(row)
            if step in marks:
                cv2.imwrite(str(root / f"{name}_{marks[step]}.png"), image)
    finally:
        writer.release()
    with (root / f"{name}_timeseries.csv").open("w", newline="") as stream:
        writer_csv = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    video = root / f"{name}.mp4"
    return rows, {"phase": name, "duration_s": duration, "steps": steps, "simulation_dt_s": DT,
                  "root_z_initial_m": rows[0]["root_z_m"], "root_z_final_m": rows[-1]["root_z_m"],
                  "root_vz_final_mps": rows[-1]["root_vz_mps"], "com_z_initial_m": rows[0]["com_z_m"],
                  "com_z_final_m": rows[-1]["com_z_m"], "video": {"path": str(video), "sha256": sha(video), "size_bytes": video.stat().st_size}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    result = {"status": "BLOCKED_PHYSICS_SANITY", "stage": "PHYSICS_SANITY_GATE", "run_root": str(root),
              "usd_path": str(USD), "usd_sha256": sha(USD) if USD.is_file() else None, "official_onnx_loaded": False,
              "training_started": False}
    app = sim = robot = contact = camera = scene = terrain = None
    try:
        if not USD.is_file():
            raise FileNotFoundError(USD)
        os.environ.setdefault("PYTHONPATH", f"{REPO}/scripts:{REPO}/src")
        sys.path.insert(0, str(REPO / "scripts"))
        import cp1_13r_bootstrap  # noqa: F401
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True).app
        import cv2
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
        from isaaclab.terrains import TerrainImporterCfg
        from pxr import PhysxSchema, UsdGeom, UsdPhysics
        torch.manual_seed(35)
        np.random.seed(35)
        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0", gravity=(0.0, 0.0, -9.81),
                                              physx=PhysxCfg(solver_type=1, max_position_iteration_count=4,
                                                              max_velocity_iteration_count=0, bounce_threshold_velocity=0.5)))
        terrain_cfg = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1,
                                         physics_material=sim_utils.RigidBodyMaterialCfg(friction_combine_mode="multiply",
                                         restitution_combine_mode="multiply", static_friction=1.0, dynamic_friction=1.0,
                                         restitution=0.0), debug_vis=False)
        terrain_cfg.num_envs = 1
        terrain_cfg.env_spacing = 5.0
        terrain = terrain_cfg.class_type(terrain_cfg)
        actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(EFFORT[i]),
                                                velocity_limit_sim=float(VELOCITY[i]), stiffness=float(KP[i]), damping=float(KD[i]))
                     for i, name in enumerate(JOINTS)}
        robot_cfg = ArticulationCfg(prim_path="/World/envs/env_.*/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(USD), activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, kinematic_enabled=False,
                    retain_accelerations=False, linear_damping=0.0, angular_damping=0.0, max_linear_velocity=1000.0,
                    max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,
                    enabled_self_collisions=False, fix_root_link=False, solver_position_iteration_count=4,
                    solver_velocity_iteration_count=0)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ROOT_Z),
                joint_pos={name: float(DEFAULT[i]) for i, name in enumerate(JOINTS)}, joint_vel={".*": 0.0}),
            actuators=actuators)
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=True, filter_collisions=True))
        robot = Articulation(robot_cfg)
        contact = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=DT, track_air_time=True))
        scene.articulations["robot"] = robot
        scene.sensors["contact"] = contact
        scene.clone_environments(copy_from_source=False)
        scene.filter_collisions(global_prim_paths=[terrain_cfg.prim_path])
        camera = Camera(CameraCfg(prim_path="/World/ReviewCamera", update_period=0.0, height=360, width=640, data_types=["rgb"],
                                  spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0))))
        sim.reset()
        scene.reset()
        camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device="cuda:0"), torch.tensor([[0.0, 0.0, 0.65]], device="cuda:0"))
        stage = sim.stage
        prefix = "/World/envs/env_0/Robot/"
        bodies = {p.GetName(): p.GetPath().pathString for p in stage.Traverse() if p.GetPath().pathString.startswith(prefix) and api(p, UsdPhysics.RigidBodyAPI)}
        root_body = bodies.get("pelvis")
        if root_body is None:
            raise RuntimeError(f"ROOT_BODY_NOT_FOUND:{bodies}")
        scene_prim = next((p for p in stage.Traverse() if p.GetTypeName() == "PhysicsScene"), None)
        gdir = value(scene_prim.GetAttribute("physics:gravityDirection").Get()) if scene_prim else None
        gmag = value(scene_prim.GetAttribute("physics:gravityMagnitude").Get()) if scene_prim else None
        gravity_vector = (np.asarray(gdir, dtype=float) * float(gmag)).tolist() if gdir is not None and gmag is not None else None
        fixed = fixed_world_root(stage, root_body)
        root_prim = stage.GetPrimAtPath(root_body)
        root_kinematic_value = attr(root_prim, ("physics:kinematicEnabled",))
        root_kinematic = bool(root_kinematic_value) if root_kinematic_value is not None else False
        contact_names = list(contact.body_names)
        masses = getattr(robot.data, "body_mass", None)
        if masses is None:
            masses = robot.root_physx_view.get_masses()
        total_mass = float(masses[0].sum().item())
        colliders = {name: collision_paths(stage, path, UsdPhysics, PhysxSchema) for name, path in bodies.items()}
        collision_containers = {name: collision_container_path(stage, path) for name, path in bodies.items()}
        disabled = [name for name, path in bodies.items() if attr(stage.GetPrimAtPath(path), ("physxRigidBody:disableGravity", "physx:rigidBody:disableGravity", "physx:disableGravity")) is True]
        audit = {"status": "STATIC_AUDIT_PASS", "physics_scene_prim_path": scene_prim.GetPath().pathString if scene_prim else None,
            "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
            "gravity_direction": gdir, "gravity_magnitude_mps2": gmag, "gravity_vector_mps2": gravity_vector,
            "robot_articulation_prim_path": "/World/envs/env_0/Robot", "robot_root_body_path": root_body,
            "root_free_base": not fixed and not root_kinematic, "world_to_root_fixed_joint_count": len(fixed), "world_to_root_fixed_joints": fixed,
            "root_kinematic": root_kinematic, "articulation_enabled": attr(root_prim, ("physxArticulation:articulationEnabled",)) is True,
            "articulation_root_api": api(root_prim, UsdPhysics.ArticulationRootAPI),
            "physx_articulation_api": api(root_prim, PhysxSchema.PhysxArticulationAPI),
            "fix_root_link": False, "rigid_body_count": len(bodies), "rigid_body_names": sorted(bodies), "disable_gravity_body_names": sorted(disabled),
            "total_mass_kg": total_mass, "ground_prim_path": "/World/ground", "ground_collision_enabled": bool(collision_paths(stage, "/World/ground", UsdPhysics, PhysxSchema)),
            "ground_collision_group": -1, "scene_filter_collisions": bool(scene.cfg.filter_collisions), "scene_global_collision_filter_paths": list(scene._global_prim_paths),
            "robot_ground_collision_allowed_configured": True, "contact_sensor_body_names": contact_names, "foot_names": list(FOOTS),
            "foot_contact_sensor_indices": {name: contact_names.index(name) for name in FOOTS},
            "foot_collider_paths": {name: colliders.get(name, []) or ([collision_containers[name]] if collision_containers.get(name) else []) for name in FOOTS},
            "foot_collision_schema_paths": {name: colliders.get(name, []) for name in FOOTS},
            "foot_collision_container_paths": {name: collision_containers.get(name) for name in FOOTS},
            "foot_collision_evidence": "runtime_collision_schema_or_link_collisions_container",
            "all_body_collider_paths": colliders, "all_body_collision_container_paths": collision_containers, "pd_joint_order": list(JOINTS), "pd_kp": KP.tolist(), "pd_kd": KD.tolist(),
            "pd_effort_limit": EFFORT.tolist(), "pd_velocity_limit": VELOCITY.tolist(), "simulation_dt_s": DT, "gravity_drop_test": "PENDING",
            "ground_support_test": "PENDING", "official_onnx_loaded": False, "no_policy_execution": True, "no_training": True, "no_external_force": True, "no_randomization": True}
        audit["hard_checks"] = {"gravity_exact": gravity_vector is not None and np.allclose(gravity_vector, GRAVITY, atol=1e-4), "meters_per_unit_exact": np.isclose(audit["meters_per_unit"], 1.0),
            "free_root": audit["root_free_base"] and not fixed, "articulation_enabled": audit["articulation_enabled"] and audit["physx_articulation_api"],
            "gravity_enabled_all_bodies": not disabled, "ground_collision": audit["ground_collision_enabled"], "robot_ground_collision_configured": True,
            "feet_and_contact_sensor": all(name in contact_names and collision_containers.get(name) for name in FOOTS)}
        audit["static_hard_checks_pass"] = all(audit["hard_checks"].values())
        gravity_check_names = ("gravity_exact", "meters_per_unit_exact", "free_root", "articulation_enabled", "gravity_enabled_all_bodies")
        audit["gravity_hard_checks_pass"] = all(audit["hard_checks"][name] for name in gravity_check_names)
        atomic(root / "physics_runtime_audit.json", audit)
        root.joinpath("physics_stage_dump.txt").write_text(stage.GetRootLayer().ExportToString() + "\nRUNTIME_PRIMS\n" + "\n".join(f"{p.GetPath().pathString} type={p.GetTypeName()} schemas={p.GetAppliedSchemas()}" for p in stage.Traverse()))
        drop_rows, drop = run_phase("gravity_drop", .10, ROOT_Z + .20, robot, contact, sim, camera, torch, cv2, root)
        expected_drop = .5 * 9.81 * .10 ** 2
        actual_drop = drop["root_z_initial_m"] - drop["root_z_final_m"]
        drop.update({"expected_drop_m": expected_drop, "actual_drop_m": actual_drop, "expected_vz_at_0p10_mps": -.981,
            "gravity_drop_test": "PASS" if audit["gravity_hard_checks_pass"] and actual_drop >= .025 and abs(actual_drop - expected_drop) <= .030 and drop["root_vz_final_mps"] <= -.50 else "FAIL",
            "blocked_status_if_fail": "BLOCKED_GRAVITY_OR_FIXED_BASE", "no_policy_execution": True, "no_external_force": True})
        atomic(root / "gravity_drop_report.json", drop)
        audit["gravity_drop_test"] = drop["gravity_drop_test"]
        atomic(root / "physics_runtime_audit.json", audit)
        if drop["gravity_drop_test"] != "PASS":
            result.update({"status": "BLOCKED_GRAVITY_OR_FIXED_BASE", "primary_reason": "gravity drop did not prove free-base gravity dynamics", "gravity_drop_report": drop})
            atomic(root / "physics_sanity_result.json", result)
            return 2
        support_rows, support = run_phase("ground_support", 1.0, ROOT_Z, robot, contact, sim, camera, torch, cv2, root)
        mass = float(audit["total_mass_kg"])
        expected_weight = mass * 9.81
        foot = np.asarray([r["foot_fz_sum_N"] for r in support_rows], dtype=float)
        nonfoot = np.asarray([r["nonfoot_max_force_N"] for r in support_rows], dtype=float)
        root_z = np.asarray([r["root_z_m"] for r in support_rows], dtype=float)
        both_air = np.asarray([r["left_foot_fz_N"] <= 1 and r["right_foot_fz_N"] <= 1 for r in support_rows])
        ratio = float(np.median(foot) / expected_weight) if expected_weight else 0.0
        support.update({"mass_kg": mass, "expected_weight_N": expected_weight, "foot_fz_sum_median_N": float(np.median(foot)), "foot_fz_sum_mean_N": float(np.mean(foot)),
            "foot_weight_ratio_median": ratio, "foot_weight_ratio_min": float(np.min(foot) / expected_weight), "foot_force_nonzero_fraction": float(np.mean(foot > .05 * expected_weight)),
            "both_feet_air_fraction": float(np.mean(both_air)), "nonfoot_support_fraction": float(np.mean(nonfoot > .10 * expected_weight)), "nonfoot_support_max_N": float(np.max(nonfoot)),
            "robot_ground_collision_observed": bool(np.any(foot > .05 * expected_weight)), "ground_support_test": "PASS" if audit["static_hard_checks_pass"] and .50 <= ratio <= 1.50 and np.mean(foot > .05 * expected_weight) >= .50 and np.mean(nonfoot > .10 * expected_weight) <= .05 and np.min(root_z) > .30 else "FAIL",
            "blocked_status_if_fail": "BLOCKED_GROUND_OR_CONTACT_COLLISION", "no_policy_execution": True, "no_external_force": True})
        atomic(root / "ground_support_report.json", support)
        audit["ground_support_test"] = support["ground_support_test"]
        audit["robot_ground_collision_observed"] = support["robot_ground_collision_observed"]
        atomic(root / "physics_runtime_audit.json", audit)
        result.update({"status": "PHYSICS_SANITY_PASS" if support["ground_support_test"] == "PASS" else "BLOCKED_GROUND_OR_CONTACT_COLLISION", "physics_runtime_audit": audit,
                       "gravity_drop_report": drop, "ground_support_report": support, "next_gate": "OFFICIAL_ONNX_STAND_ONLY" if support["ground_support_test"] == "PASS" else "STOP"})
        atomic(root / "physics_sanity_result.json", result)
        return 0 if result["status"] == "PHYSICS_SANITY_PASS" else 3
    except Exception as exc:
        result.update({"status": "BLOCKED_PHYSICS_SANITY", "error": f"{type(exc).__name__}: {exc}"})
        atomic(root / "physics_sanity_result.json", result)
        return 4
    finally:
        try:
            if sim is not None:
                for item in (contact, robot, camera):
                    if item is not None:
                        item._clear_callbacks()
                        item._invalidate_initialize_callback(None)
                handle = getattr(sim, "_app_control_on_stop_handle", None)
                if handle is not None:
                    handle.unsubscribe()
                    sim._app_control_on_stop_handle = None
                sim.stop()
                sim.clear_all_callbacks()
                sim.clear_instance()
            if "omni" in sys.modules:
                import omni.usd
                omni.usd.get_context().close_stage()
            gc.collect()
        except Exception as exc:
            atomic(root / "physics_cleanup_error.json", {"error": f"{type(exc).__name__}: {exc}"})
        if app is not None:
            try:
                app.close(wait_for_replicator=False, skip_cleanup=False)
            except Exception as exc:
                atomic(root / "physics_app_close_error.json", {"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    raise SystemExit(main())
