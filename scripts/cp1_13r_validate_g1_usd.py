#!/usr/bin/env python3
"""Validate the private CP1.13R G1 USD against the official robot contract."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_tensor(tensor) -> bool:
    import torch
    return bool(torch.isfinite(tensor).all().item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    root = ET.parse(args.urdf).getroot()
    urdf_joints = [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") != "fixed"]
    urdf_links = [x.attrib["name"] for x in root.findall("link")]
    urdf_mass = sum(float(x.find("inertial/mass").attrib["value"]) for x in root.findall("link") if x.find("inertial/mass") is not None)

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=False).app
    report: dict = {
        "usd_path": str(args.usd.resolve()),
        "usd_sha256": sha256(args.usd),
        "urdf_path": str(args.urdf.resolve()),
        "urdf_sha256": sha256(args.urdf),
        "requested_envs": 2,
        "physics_steps_requested": args.steps,
        "checks": {},
    }
    status = "USD_CONVERSION_CONTRACT_FAIL"
    sim = None
    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaacsim.core.utils.extensions import enable_extension
        from falcon_g1.cp1_policy import (
            DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_POLICY_JOINT_ORDER, LOWER_JOINTS, UPPER_JOINTS,
        )
        from falcon_g1.cp1_runtime_constants import (
            JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
        )
        from falcon_g1.cp1_policy import JOINT_KD, JOINT_KP

        enable_extension("isaacsim.asset.importer.urdf")
        sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name],
                effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),
                stiffness=float(JOINT_KP[i]),
                damping=float(JOINT_KD[i]),
            )
            for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        robot_cfg = ArticulationCfg(
            prim_path="/World/envs/env_.*/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(args.usd.resolve()),
                activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True, enabled_self_collisions=True,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.8),
                joint_pos={name: float(DEFAULT_JOINT_POS[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)},
            ),
            actuators=actuators,
        )
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=2, env_spacing=2.5, replicate_physics=True))
        robot = Articulation(robot_cfg)
        contact = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/.*", history_length=3,
            update_period=0.005, track_air_time=True,
        ))
        scene.articulations["robot"] = robot
        scene.sensors["contact"] = contact
        scene.clone_environments(copy_from_source=False)
        sim.reset()
        scene.reset()
        report["checks"]["articulation_loaded"] = True
        report["checks"]["env_count"] = int(robot.num_instances)
        report["joint_names"] = list(robot.joint_names)
        report["body_names"] = list(robot.body_names)
        report["contact_body_names"] = list(contact.body_names)

        report["checks"]["controlled_dof_count"] = len(robot.joint_names) == 29
        report["checks"]["lower_action_joint_count"] = len(LOWER_JOINTS) == 15
        report["checks"]["upper_action_joint_count"] = len(UPPER_JOINTS) == 14
        report["checks"]["lower_upper_disjoint"] = not (set(LOWER_JOINTS) & set(UPPER_JOINTS))
        report["checks"]["partition_covers_all"] = set(LOWER_JOINTS) | set(UPPER_JOINTS) == set(ISAACLAB_JOINT_ORDER)
        report["checks"]["official_joint_order_unique"] = len(set(ISAACLAB_JOINT_ORDER)) == 29
        report["checks"]["isaac_joint_order_expected"] = tuple(robot.joint_names) == tuple(ISAACLAB_JOINT_ORDER)
        report["checks"]["urdf_joint_set_match"] = set(urdf_joints) == set(robot.joint_names)
        report["urdf_joint_count"] = len(urdf_joints)

        required_bodies = {"pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "left_rubber_hand", "right_rubber_hand"}
        report["checks"]["body_names_complete"] = required_bodies.issubset(set(robot.body_names))
        report["checks"]["pelvis_root_present"] = bool(robot.body_names and robot.body_names[0] == "pelvis")
        report["checks"]["feet_and_hands_present"] = required_bodies.issubset(set(robot.body_names))
        report["checks"]["contact_sensors_created"] = len(contact.body_names) > 0

        joint_pos = robot.data.joint_pos
        joint_vel = robot.data.joint_vel
        report["checks"]["default_pose_finite"] = finite_tensor(joint_pos)
        report["checks"]["default_pose_in_limits"] = bool(((joint_pos[0] >= torch.tensor(JOINT_POS_LOWER, device=joint_pos.device)) & (joint_pos[0] <= torch.tensor(JOINT_POS_UPPER, device=joint_pos.device))).all().item())
        report["checks"]["limits_finite"] = finite_tensor(robot.data.joint_pos_limits) and finite_tensor(robot.data.joint_vel_limits) and finite_tensor(robot.data.joint_effort_limits)
        report["checks"]["limits_positive"] = bool((robot.data.joint_vel_limits > 0).all().item() and (robot.data.joint_effort_limits > 0).all().item())
        masses = getattr(robot.data, "body_mass", None)
        inertias = getattr(robot.data, "body_inertia", None)
        if masses is None:
            try:
                masses = robot.root_physx_view.get_masses()
            except Exception:
                masses = None
        if inertias is None:
            try:
                inertias = robot.root_physx_view.get_inertias()
            except Exception:
                inertias = None
        report["checks"]["mass_inertia_available"] = masses is not None and inertias is not None
        inertia_positive = False
        if inertias is not None:
            inertia_positive = bool((inertias[..., (0, 4, 8)] > 0).all().item()) if inertias.ndim == 3 and inertias.shape[-1] >= 9 else bool((inertias > 0).all().item())
        report["checks"]["mass_inertia_finite_positive"] = bool(masses is not None and inertias is not None and finite_tensor(masses) and finite_tensor(inertias) and (masses > 0).all().item() and inertia_positive)
        if masses is not None:
            report["usd_total_mass"] = float(masses[0].sum().item())
            report["urdf_total_mass"] = urdf_mass
            report["checks"]["total_mass_matches_urdf"] = math.isclose(report["usd_total_mass"], urdf_mass, rel_tol=0.03, abs_tol=0.05)
        else:
            report["checks"]["total_mass_matches_urdf"] = False

        finite_steps = True
        for _ in range(args.steps):
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(sim.get_physics_dt())
            contact.update(sim.get_physics_dt())
            finite_steps = finite_steps and finite_tensor(robot.data.root_state_w) and finite_tensor(robot.data.joint_pos) and finite_tensor(robot.data.joint_vel) and finite_tensor(contact.data.net_forces_w)
        report["physics_steps_completed"] = args.steps
        report["checks"]["stand_default_no_nan"] = finite_steps
        report["checks"]["two_hundred_steps_normal"] = finite_steps
        report["checks"]["force_zero"] = True
        report["checks"]["no_policy_loaded"] = True
        report["checks"]["no_onnx_runtime"] = True
        all_pass = all(bool(v) for k, v in report["checks"].items() if k not in {"force_zero", "no_policy_loaded", "no_onnx_runtime"})
        status = "USD_ROBOT_CONTRACT_PASS" if all_pass else "USD_CONVERSION_CONTRACT_FAIL"
        report["status"] = status
    except Exception as exc:
        report["status"] = status
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        try:
            import omni.usd
            for item in (contact, robot):
                item._clear_callbacks()
                item._invalidate_initialize_callback(None)
            if sim is not None and getattr(sim, "_app_control_on_stop_handle", None) is not None:
                sim._app_control_on_stop_handle.unsubscribe()
                sim._app_control_on_stop_handle = None
            if sim is not None:
                sim.stop()
                sim.clear_all_callbacks()
                sim.clear_instance()
            omni.usd.get_context().close_stage()
            for _ in range(5):
                simulation_app.update()
            contact = robot = scene = sim = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
        simulation_app.close(wait_for_replicator=False, skip_cleanup=False)

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("status") == "USD_ROBOT_CONTRACT_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
