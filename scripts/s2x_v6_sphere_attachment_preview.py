#!/usr/bin/env python3
"""Static-only preview and transform contract for the V6 attached spheres.

This script instantiates the USD and writes a joint state for rendering, but
never advances the physics clock.  The box/floor are visual-only prims.  It is
therefore safe to run before any V6 dynamic gate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
USD_DEFAULT = REPO / ".cache/s2x_v6_sphere_attached/g1_usd/g1_29dof_sphere_pusher_attached.usda"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
RADIUS = 0.032
HAND_OFFSETS = ((0.033, -0.003, 0.0), (0.033, 0.003, 0.0))
WRIST_TO_HAND_X = 0.04150057
BOX_DIMS = (1.40, 0.70, 0.80)

sys.path[:0] = [str(REPO / "src"), str(FALCON)]


def add_cube(stage, path, center, size, color, opacity, Gf, UsdGeom):
    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.CreateDisplayColorPrimvar().Set([Gf.Vec3f(*map(float, color))])
    cube.CreateDisplayOpacityPrimvar().Set([float(opacity)])
    return cube.GetPrim()


def quat_rotate(q, v):
    # q is scalar-first torch tensor; v is a tensor.
    import torch
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def clean(x):
    import numpy as np
    import torch
    if isinstance(x, torch.Tensor):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, np.integer, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--usd", type=Path, default=USD_DEFAULT)
    args = ap.parse_args()
    import atexit
    atexit.register(lambda: print("V6_PREVIEW_ATEXIT", flush=True))
    out = args.run_root.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Isaac imports intentionally occur only after the app is launched.
    from isaaclab.app import AppLauncher
    print("V6_PREVIEW_BEFORE_APP", flush=True)
    app = AppLauncher(headless=True, enable_cameras=True).app
    print("V6_PREVIEW_AFTER_APP", flush=True)
    sim = robot = None
    cameras = []
    try:
        import cv2
        import omni.usd
        import torch
        from pxr import Gf, UsdGeom
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from falcon_g1.cp1_policy import (
            DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER, JOINT_KP, JOINT_KD,
            OFFICIAL_TO_ISAACLAB,
        )
        from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT
        print("V6_PREVIEW_IMPORTS", flush=True)

        # Create the source prim path explicitly; no env cloning or stepping.
        stage = omni.usd.get_context().get_stage()
        print("V6_PREVIEW_STAGE", flush=True)
        UsdGeom.Xform.Define(stage, "/World/envs")
        UsdGeom.Xform.Define(stage, "/World/envs/env_0")
        sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
        print("V6_PREVIEW_SIM", flush=True)
        old_upper = json.loads(OLD_REF.read_text())["upper_q_14d"]
        full_q = list(DEFAULT_JOINT_POS[:15]) + list(old_upper)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name],
                effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),
                stiffness=float(JOINT_KP[i]),
                damping=float(JOINT_KD[i]),
            ) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(full_q[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(args.usd), activate_contact_sensors=False,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.75), joint_pos=initial),
            actuators=actuators,
        ))
        print("V6_PREVIEW_ROBOT", flush=True)
        # Cameras are only for static capture.
        cam_cfg = lambda path: Camera(CameraCfg(
            prim_path=path, update_period=0.0, height=720, width=960, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=28.0, focus_distance=4.0, horizontal_aperture=20.955,
                clipping_range=(0.05, 30.0))))
        front = cam_cfg("/World/V6StaticFront")
        side = cam_cfg("/World/V6StaticSide")
        close = cam_cfg("/World/V6StaticCloseup")
        cameras = [front, side, close]
        print("V6_PREVIEW_CAMERAS", flush=True)

        sim.reset()
        robot.reset()
        print("V6_PREVIEW_RESET", flush=True)
        # Write OLD reference directly and forward the scene without advancing
        # physics.  This is a static pose preview, not a dynamic experiment.
        q_isaac = torch.as_tensor(full_q, dtype=torch.float32, device=sim.device).view(1, 29)
        q_isaac = q_isaac[:, torch.as_tensor(OFFICIAL_TO_ISAACLAB, dtype=torch.long, device=sim.device)]
        robot.write_root_pose_to_sim(torch.tensor([[0., 0., .75, 1., 0., 0., 0.]], device=sim.device))
        robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=sim.device))
        robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac))
        robot.write_data_to_sim()
        sim.forward()
        robot.update(0.0)
        print("V6_PREVIEW_UPDATED", flush=True)

        names = list(robot.body_names)
        wl, wr = names.index("left_wrist_yaw_link"), names.index("right_wrist_yaw_link")
        hl, hr = names.index("left_rubber_hand"), names.index("right_rubber_hand")
        body_pos = robot.data.body_pos_w[0]
        body_quat = robot.data.body_quat_w[0]
        centers = []
        wrists = []
        surfaces = []
        endpoint = []
        for i, (wi, hi, off) in enumerate(((wl, hl, HAND_OFFSETS[0]), (wr, hr, HAND_OFFSETS[1]))):
            off_t = torch.tensor(off, dtype=torch.float32, device=sim.device)
            center = body_pos[hi] + quat_rotate(body_quat[hi], off_t)
            wrist_end = body_pos[wi] + quat_rotate(body_quat[wi], torch.tensor((WRIST_TO_HAND_X, 0., 0.), device=sim.device))
            surface = center - quat_rotate(body_quat[hi], torch.tensor((RADIUS, 0., 0.), device=sim.device))
            centers.append(center); wrists.append(wrist_end); surfaces.append(surface); endpoint.append(body_pos[hi])
        centers_t = torch.stack(centers); wrists_t = torch.stack(wrists); surfaces_t = torch.stack(surfaces)
        # Gap is measured normal to the terminal arm's +x direction.  At this
        # symmetric reference it is 1 mm; report Euclidean and axial values.
        gaps = torch.linalg.vector_norm(surfaces_t - wrists_t, dim=-1)
        axial_gaps = torch.sum((surfaces_t - wrists_t) * torch.stack([quat_rotate(body_quat[i], torch.tensor((1., 0., 0.), device=sim.device)) for i in (wl, wr)]), dim=-1)
        # Place a visual-only box 8 mm beyond the new sphere fronts.
        rear_x = float(torch.mean(centers_t[:, 0] + RADIUS).item() + 0.008)
        box_center = (rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0)
        add_cube(stage, "/World/V6StaticFloor", (0.8, 0.0, -0.03), (4.8, 4.0, 0.06), (0.18, 0.21, 0.25), 1.0, Gf, UsdGeom)
        add_cube(stage, "/World/V6StaticVisualBox", box_center, BOX_DIMS, (0.55, 0.30, 0.10), 0.32, Gf, UsdGeom)
        add_cube(stage, "/World/V6StaticRearFace", (rear_x, 0.0, 0.40), (0.008, BOX_DIMS[1], BOX_DIMS[2]), (0.98, 0.60, 0.04), 0.70, Gf, UsdGeom)

        all_center = (robot.data.root_pos_w[0, :3] + torch.tensor(box_center, device=sim.device)) * 0.5
        targets = {
            "front": (all_center + torch.tensor((2.9, 3.2, 1.55), device=sim.device), all_center + torch.tensor((0., 0., .62), device=sim.device)),
            "side": (all_center + torch.tensor((3.0, 0.0, 1.35), device=sim.device), all_center + torch.tensor((0.35, 0., .62), device=sim.device)),
            "close": (torch.mean(wrists_t + centers_t, dim=0) + torch.tensor((0.45, 0.85, 0.22), device=sim.device), torch.mean(wrists_t + centers_t, dim=0)),
        }
        for cam, key in zip(cameras, ("front", "side", "close")):
            eye, target = targets[key]
            cam.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
            cam.reset(); cam.update(0.0)
        sim.render()
        payload = {
            "schema": "S2X_V6_SPHERE_ATTACHMENT_STATIC_PREVIEW",
            "dynamic_experiment_started": False,
            "training_started": False,
            "usd": str(args.usd.resolve()),
            "usd_sha256": __import__("hashlib").sha256(args.usd.read_bytes()).hexdigest(),
            "meters_per_unit": 1.0,
            "sphere_radius_m": RADIUS,
            "sphere_local_offsets_hand_frame_m": HAND_OFFSETS,
            "wrist_to_hand_link_x_m": WRIST_TO_HAND_X,
            "wrist_endpoint_world_m": wrists_t,
            "sphere_center_world_m": centers_t,
            "sphere_rear_surface_world_m": surfaces_t,
            "sphere_surface_gap_euclidean_m": gaps,
            "sphere_surface_gap_axial_m": axial_gaps,
            "visible_sphere_arm_gap_max_m": float(torch.max(gaps)),
            "visible_sphere_arm_gap_pass": bool(torch.max(gaps) <= .003),
            "effective_reach_front_world_x_m": centers_t[:, 0] + RADIUS,
            "box_dimensions_m": BOX_DIMS,
            "box_rear_face_x_m": rear_x,
            "sphere_to_box_face_gap_m": rear_x - (centers_t[:, 0] + RADIUS),
            "box_top_z_m": BOX_DIMS[2],
            "render_reference": "OLD_SPHERE_REFERENCE; static only; no physics step",
        }
        (out / "V6_SPHERE_ATTACHMENT_STATIC.json").write_text(json.dumps(clean(payload), indent=2) + "\n")
        # Overlay only text; no marker/debug geometry is added to the asset.
        labels = {
            "front": (front, out / "V6_SPHERE_ATTACHED_FRONT.png"),
            "side": (side, out / "V6_SPHERE_ATTACHED_SIDE.png"),
            "close": (close, out / "V6_SPHERE_ATTACHED_CLOSEUP.png"),
        }
        for key, (cam, path) in labels.items():
            rgb = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype("uint8")
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            lines = [
                f"S2X V6 ATTACHED SPHERE | {key.upper()} | STATIC ONLY",
                "sphere-only; no hand mesh; no dynamics/physics step",
                f"r=32mm | wrist->sphere surface gap L/R={float(axial_gaps[0])*1000:.1f}/{float(axial_gaps[1])*1000:.1f}mm",
                f"sphere center z L/R={float(centers_t[0,2]):.3f}/{float(centers_t[1,2]):.3f}m | rear-face gap=8mm",
                f"effective sphere front x L/R={float((centers_t[0,0]+RADIUS)):.3f}/{float((centers_t[1,0]+RADIUS)):.3f}m",
            ]
            cv2.rectangle(image, (5, 5), (image.shape[1] - 5, 12 + 22 * len(lines)), (0, 0, 0), -1)
            for j, line in enumerate(lines):
                cv2.putText(image, line, (12, 25 + j * 21), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imwrite(str(path), image)
        print(json.dumps(clean(payload), indent=2), flush=True)
        return 0
    finally:
        try:
            if sim is not None:
                sim.stop(); sim.clear_all_callbacks(); sim.clear_instance()
        except Exception:
            pass
        try:
            app.close(wait_for_replicator=False, skip_cleanup=True)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
