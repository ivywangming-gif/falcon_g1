#!/usr/bin/env python3
"""Render V0 contact geometry and smoke the isolated free-base scene.

``contact_geometry_images`` uses a fixed robot root solely to compose the
audited full-rubber-hand +10 mm precontact images.  ``freebase_no_contact``
uses the deployment free-base articulation and moves the same real dynamic box
well away from the robot.  Neither mode walks, acquires contact, pushes, or
optimizes a policy.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
BOX_PRIM = "/World/envs/env_0/Box"
GROUND_PRIM = "/World/defaultGroundPlane"
DT = 0.005
SMOKE_SECONDS = 1.0
FREEBASE_SMOKE_BOX_CENTER_X_M = 4.0
STATIC_RENDER_BOX_MOTION_LIMIT_M = 0.002
FREEBASE_SMOKE_BOX_MOTION_LIMIT_M = 0.010


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def tensor_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def add_cube(stage, path, center, size, color, opacity, Gf, UsdGeom):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.GetDisplayOpacityPrimvar().Set([float(opacity)])


def add_sphere(stage, path, center, radius, color, Gf, UsdGeom):
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    sphere.GetDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])


def camera_pose(rear_x: float, view: str) -> tuple[np.ndarray, np.ndarray]:
    target = np.asarray((rear_x + 0.20, 0.0, 0.70), dtype=np.float64)
    if view == "left":
        return target + np.asarray((-0.55, 2.65, 0.85)), target
    if view == "right":
        return target + np.asarray((-0.55, -2.65, 0.85)), target
    return target + np.asarray((2.10, 2.15, 1.55)), target


def stage_box_contract(stage, UsdPhysics, PhysxSchema) -> dict:
    box = stage.GetPrimAtPath(BOX_PRIM)
    collider = stage.GetPrimAtPath(BOX_PRIM + "/geometry/mesh")
    rigid = UsdPhysics.RigidBodyAPI.Get(stage, BOX_PRIM)
    collision = UsdPhysics.CollisionAPI.Get(stage, str(collider.GetPath()))
    physx_rigid = PhysxSchema.PhysxRigidBodyAPI.Get(stage, BOX_PRIM)

    def attr(api, name):
        try:
            value = getattr(api, name)().Get()
            return value
        except Exception:
            return None

    return {
        "box_prim": str(box.GetPath()) if box and box.IsValid() else None,
        "collider_prim": str(collider.GetPath()) if collider and collider.IsValid() else None,
        "collision_enabled_config": True,
        "collision_api_present": bool(collider and collider.HasAPI(UsdPhysics.CollisionAPI)),
        "collision_enabled_runtime": attr(collision, "GetCollisionEnabledAttr"),
        "rigid_body_schema_present": bool(box and box.HasAPI(UsdPhysics.RigidBodyAPI)),
        "physx_rigid_body_schema_present": bool(box and box.HasAPI(PhysxSchema.PhysxRigidBodyAPI)),
        "kinematic_enabled_config": False,
        "kinematic_enabled_runtime": attr(rigid, "GetKinematicEnabledAttr"),
        "disable_gravity_runtime": attr(physx_rigid, "GetDisableGravityAttr"),
        "gravity_enabled": attr(physx_rigid, "GetDisableGravityAttr") is False,
        "required_contract_pass": bool(
            collider and collider.HasAPI(UsdPhysics.CollisionAPI)
            and box and box.HasAPI(UsdPhysics.RigidBodyAPI)
            and box.HasAPI(PhysxSchema.PhysxRigidBodyAPI)
            and attr(rigid, "GetKinematicEnabledAttr") is False
        ),
    }


def overlay(image, lines, cv2):
    result = image.copy()
    layer = image.copy()
    height = 18 + 19 * len(lines)
    cv2.rectangle(layer, (4, 4), (image.shape[1] - 4, height), (0, 0, 0), -1)
    result = cv2.addWeighted(layer, 0.65, result, 0.35, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(result, line, (10, 20 + 19 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("contact_geometry_images", "freebase_no_contact"),
        required=True,
    )
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    mode = args.mode
    payload = json.loads((run_root / "smoke_input.json").read_text())
    static_images_mode = mode == "contact_geometry_images"
    output_path = run_root / (
        "contact_geometry_render.json" if static_images_mode else "isaaclab_smoke.json"
    )
    app = sim = None
    objects = []
    try:
        sys.path[:0] = [str(REPO / "src"), str(FALCON)]
        import cv2
        import torch
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=True, enable_cameras=True).app
        import omni.usd
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        from falcon_g1.cp1_policy import (
            DEFAULT_JOINT_POS,
            ISAACLAB_JOINT_ORDER,
            OFFICIAL_POLICY_JOINT_ORDER,
            OFFICIAL_TO_ISAACLAB,
            ObservationHistory,
            OnnxReferencePolicy,
        )
        from falcon_g1.cp1_runtime_constants import (
            JOINT_EFFORT_LIMIT,
            JOINT_POS_LOWER,
            JOINT_POS_UPPER,
            JOINT_VELOCITY_LIMIT,
        )
        from falcon_g1.cp1_policy import JOINT_KD, JOINT_KP
        from falcon_g1.vofa_g1_local_executor import (
            HIGH_ACTION_DIM,
            adapt_high_action,
            build_falcon_fields,
            build_falcon_history_frame,
            compose_falcon_pd_target,
        )

        q29 = np.asarray(payload["q29_official"], dtype=np.float64)
        root_pos = np.asarray(payload["root_position_m"], dtype=np.float64)
        root_quat = np.asarray(payload["root_rotation_wxyz"], dtype=np.float64)
        rear_x = float(payload["box_rear_plane_world_x_m"])
        box_dims = np.asarray(payload["box_dimensions_m"], dtype=np.float64)
        if q29.shape != (29,) or root_pos.shape != (3,) or root_quat.shape != (4,):
            raise RuntimeError("V0_SMOKE_INPUT_POSE_SHAPE_INVALID")

        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cpu"))
        ground = sim_utils.GroundPlaneCfg()
        ground.func(GROUND_PRIM, ground)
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
        initial_joint = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True,
                    enabled_self_collisions=True,
                    fix_root_link=static_images_mode,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(root_pos), joint_pos=initial_joint),
            actuators=actuators,
        ))
        # The real dynamic box is deliberately parked far from the robot in
        # both V0 modes.  The static geometry mode renders a separate
        # non-collider diagnostic cuboid at the frozen rear plane; collision
        # acceptance comes only from the offline full-mesh signed-distance
        # audit, never from this image composition pass.
        box = RigidObject(RigidObjectCfg(
            prim_path=BOX_PRIM,
            spawn=sim_utils.CuboidCfg(
                size=tuple(box_dims),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.15,
                    dynamic_friction=0.15,
                    restitution=0.0,
                    friction_combine_mode="average",
                    restitution_combine_mode="average",
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(FREEBASE_SMOKE_BOX_CENTER_X_M, 0.0, 0.40),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
        ))
        cameras = {}
        if static_images_mode:
            cameras = {
                view: Camera(CameraCfg(
                    prim_path=f"/World/V0ContactAudit/{view}Camera",
                    update_period=0.0,
                    height=540,
                    width=720,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955,
                        clipping_range=(0.1, 20.0),
                    ),
                ))
                for view in ("left", "right", "overview")
            }
        objects = [robot, box, *cameras.values()]
        sim.reset()
        for item in objects:
            item.reset()
        if tuple(robot.joint_names) != tuple(ISAACLAB_JOINT_ORDER):
            raise RuntimeError("V0_SMOKE_G1_JOINT_MAPPING_MISMATCH")

        stage = omni.usd.get_context().get_stage()
        if static_images_mode:
            add_cube(
                stage,
                "/World/V0ContactAudit/FrozenStandoffGeometryBox",
                (rear_x + 0.70, 0.0, 0.40),
                box_dims,
                (0.58, 0.31, 0.12),
                0.48,
                Gf,
                UsdGeom,
            )
            add_cube(stage, "/World/V0ContactAudit/RearPlane", (rear_x, 0.0, 0.40), (0.005, 0.70, 0.80), (0.98, 0.58, 0.05), 0.75, Gf, UsdGeom)
            add_cube(stage, "/World/V0ContactAudit/Z072", (rear_x - 0.015, 0.0, 0.72), (0.020, 0.70, 0.008), (0.95, 0.95, 0.08), 0.85, Gf, UsdGeom)
            colors = {
                "selected_patch": (0.10, 0.92, 0.20),
                "full_hand_lead": (0.98, 0.12, 0.12),
                "wrist_chain": (0.98, 0.56, 0.08),
            }
            for side in ("left", "right"):
                markers = payload["markers"][side]
                full_lead = markers.get("full_hand_lead")
                if full_lead is not None:
                    # Cyan: legal full collision support surface. Red: exact
                    # mesh vertex selected by the offline geometry audit.
                    add_cube(
                        stage,
                        f"/World/V0ContactAudit/{side}_allowed_full_hand_surface",
                        full_lead,
                        (0.004, 0.075, 0.075),
                        (0.08, 0.84, 0.90),
                        0.55,
                        Gf,
                        UsdGeom,
                    )
                for name, color in colors.items():
                    point = markers.get(name)
                    if point is not None:
                        add_sphere(stage, f"/World/V0ContactAudit/{side}_{name}", point, 0.016, color, Gf, UsdGeom)

        contract = stage_box_contract(stage, UsdPhysics, PhysxSchema)
        if not contract["required_contract_pass"]:
            raise RuntimeError(f"V0_DYNAMIC_RIGID_BOX_CONTRACT_FAILED:{contract}")

        # Validate the complete high-level residual -> exact FALCON history
        # -> official ONNX -> PD target path, without applying this walking
        # target during V0's intentionally static scene smoke.
        adapted = adapt_high_action(np.zeros(HIGH_ACTION_DIM, dtype=np.float32), q29[15:])
        fields = build_falcon_fields(
            q29_official=q29,
            dq29_official=np.zeros(29, dtype=np.float32),
            base_ang_vel_b=np.zeros(3, dtype=np.float32),
            projected_gravity_b=np.asarray((0.0, 0.0, -1.0), dtype=np.float32),
            previous_falcon_action=np.zeros(29, dtype=np.float32),
            adapted_high_action=adapted,
        )
        history = ObservationHistory.zeros()
        observation = None
        for _ in range(5):
            observation = build_falcon_history_frame(fields, history)
        onnx_action = OnnxReferencePolicy(
            "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx"
        )(observation)[0]
        pd_target = compose_falcon_pd_target(onnx_action, adapted["upper_reference_q"], JOINT_POS_LOWER, JOINT_POS_UPPER)
        if observation is None or observation.shape != (1, 575) or onnx_action.shape != (29,) or pd_target.shape != (29,):
            raise RuntimeError("V0_FALCON_575_TO_29_ADAPTER_CONTRACT_FAILED")

        root_state = robot.data.default_root_state.clone()
        root_state[:, :3] = torch.as_tensor(root_pos, dtype=root_state.dtype, device=sim.device).unsqueeze(0)
        root_state[:, 3:7] = torch.as_tensor(root_quat, dtype=root_state.dtype, device=sim.device).unsqueeze(0)
        root_state[:, 7:] = 0.0
        joint = torch.as_tensor(q29[np.asarray(OFFICIAL_TO_ISAACLAB)], dtype=robot.data.joint_pos.dtype, device=sim.device).unsqueeze(0)
        robot.write_root_pose_to_sim(root_state[:, :7])
        robot.write_root_velocity_to_sim(root_state[:, 7:])
        robot.write_joint_state_to_sim(joint, torch.zeros_like(joint))
        robot.set_joint_position_target(joint)
        box_pose = torch.as_tensor([[FREEBASE_SMOKE_BOX_CENTER_X_M, 0.0, 0.40, 1.0, 0.0, 0.0, 0.0]], dtype=box.data.root_state_w.dtype, device=sim.device)
        box.write_root_pose_to_sim(box_pose)
        box.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=box_pose.dtype, device=sim.device))
        robot.write_data_to_sim()
        box.write_data_to_sim()

        if static_images_mode:
            # Camera pose changes take effect on the following render step.
            for view, camera in cameras.items():
                eye, target = camera_pose(rear_x, view)
                camera.set_world_poses_from_view(
                    torch.as_tensor(eye[None, :], dtype=torch.float32, device=sim.device),
                    torch.as_tensor(target[None, :], dtype=torch.float32, device=sim.device),
                )
        initial_box = tensor_numpy(box.data.root_state_w[0]).astype(np.float64)
        step_count = 1 if static_images_mode else int(round(SMOKE_SECONDS / DT))
        for _ in range(step_count):
            robot.set_joint_position_target(joint)
            robot.write_data_to_sim()
            sim.step(render=True)
            for item in objects:
                item.update(sim.get_physics_dt())
        final_box = tensor_numpy(box.data.root_state_w[0]).astype(np.float64)
        box_delta_m = float(np.linalg.norm(final_box[:3] - initial_box[:3]))
        box_motion_limit_m = STATIC_RENDER_BOX_MOTION_LIMIT_M if static_images_mode else FREEBASE_SMOKE_BOX_MOTION_LIMIT_M
        if box_delta_m > box_motion_limit_m:
            raise RuntimeError(
                f"V0_{mode.upper()}_BOX_MOTION_UNEXPECTED:delta={box_delta_m:.6f},limit={box_motion_limit_m:.6f}"
            )
        images = {}
        if static_images_mode:
            for view, camera in cameras.items():
                camera.update(sim.get_physics_dt())
                image = tensor_numpy(camera.data.output["rgb"][0])[..., :3]
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                lines = [
                    "V0 | REAL G1 USD | FROZEN-STANDOFF GEOMETRY DIAGNOSTIC",
                    "cyan plane: ALLOWED full rubber-hand collider shape_0030/0038",
                    "green: old selected patch lead | red: legal full-hand lead | orange: illegal wrist chain",
                    "brown cube/plane: visual frozen rear face | full hand is through it: NOT A RESET",
                    "yellow: z=0.72 reference | real dynamic collider smoke runs separately, no contact",
                ]
                output = run_root / "contact_geometry_images" / f"{view}.png"
                output.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output), overlay(image, lines, cv2))
                images[view] = str(output)
        result = {
            "status": "PASS",
            "mode": mode,
            "duration_s": float(step_count * DT),
            "robot_static_render_fix_root": static_images_mode,
            "deployment_contract_remains_free_base": True,
            "box_physics_collider_provenance": contract,
            "joint_mapping_pass": True,
            "action_to_falcon_adapter": {
                "high_action_shape": [HIGH_ACTION_DIM],
                "falcon_observation_shape": list(observation.shape),
                "official_onnx_action_shape": list(onnx_action.shape),
                "pd_target_shape": list(pd_target.shape),
                "official_onnx_action_abs_max": float(np.max(np.abs(onnx_action))),
                "pd_target_finite": bool(np.isfinite(pd_target).all()),
                "walking_target_applied_to_robot": False,
            },
            "precontact_gap_provenance": "offline full-mesh signed distances in contact_semantics_audit.json" if static_images_mode else None,
            "static_geometry_visual_box_only": static_images_mode,
            "static_geometry_visual_box_is_collider": False if static_images_mode else None,
            "box_initial_root_state_w": initial_box,
            "box_final_root_state_w": final_box,
            "box_displacement_m": box_delta_m,
            "box_motion_limit_m": box_motion_limit_m,
            "freebase_smoke_box_center_x_m": None if static_images_mode else FREEBASE_SMOKE_BOX_CENTER_X_M,
            "freebase_smoke_box_far_from_robot": None if static_images_mode else True,
            "images": images,
            "no_attach": True,
            "no_ghost": True,
            "no_contact_acquisition": True,
            "no_push": True,
            "no_ppo": True,
        }
        write_json(output_path, result)
        return 0
    except Exception as error:
        write_json(output_path, {"status": "FAIL", "error": str(error), "traceback": traceback.format_exc()})
        return 1
    finally:
        for item in objects:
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
            if app is not None:
                app.close(wait_for_replicator=False, skip_cleanup=False)
        except Exception:
            pass
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
