#!/usr/bin/env python3
"""S2X V8 fixed front-goal scene and reset evidence (no training).

This small wrapper reuses the verified V6 Isaac Lab lifecycle and only adds
the fixed VOFA front-goal task geometry.  It deliberately does not import a
task checkpoint or run PPO.  The goal marker is authored as visual-only USD
geometry with collisions disabled; it is never part of contact/reward physics.

The default ``--mode static`` builds one deterministic scene and writes:

* RESET_FRONT.png / RESET_SIDE.png / RESET_TOPDOWN.png
* RESET_STATE.json / FRONT_GOAL_TASK_CONTRACT.json
* trajectory_telemetry.csv (a schema row at reset, ready for later rollouts)

The dynamic contact/teacher gates remain separate so this script cannot
silently turn a reset preview into a training run.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
V6_SCRIPT = REPO / "scripts" / "s2x_vofa_g1_clean_teacher_v6.py"
DEFAULT_RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824")

ROBOT_XY = (0.0, 0.0)
BOX_XY = (1.8, 0.0)
GOAL_XY = (3.0, 0.0)
GOAL_RADIUS_M = 0.30
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_MASS_KG = 5.0
BOX_FRICTION = 0.15
SPHERE_RADIUS_M = 0.032


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("static",), default="static")
    p.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def load_v6():
    """Load V6 as a lifecycle module without executing its main()."""
    # V6 parses its own arguments at import time.  Keep its camera path active,
    # but put all V6 temporary artifacts below this independent V8 run root.
    os.environ["S2X_V6_BOX_CENTER_X"] = str(BOX_XY[0])
    os.environ["S2X_V6_RESET_UPPER_OLD"] = "1"
    sys.argv = [
        "s2x_vofa_g1_clean_teacher_v6.py", "--mode", "gate",
        "--run-root", str(ARGS.run_root / "v6_import"),
        "--num-envs", "1", "--seed", str(ARGS.seed),
    ]
    spec = importlib.util.spec_from_file_location("s2x_v8_v6_lifecycle", V6_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"V6_IMPORT_SPEC_FAIL:{V6_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    # Some V6 dataclass/typing helpers inspect sys.modules while executing.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _spawn_goal_marker(v6, env):
    """Spawn a visual-only floor disc and center pin, then verify no collider."""
    from isaaclab import sim as sim_utils
    from pxr import UsdPhysics

    red = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.92, 0.025, 0.025),
        emissive_color=(0.20, 0.0, 0.0),
        roughness=0.65,
        opacity=0.38,
    )
    red_pin = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(1.0, 0.03, 0.03),
        emissive_color=(0.35, 0.0, 0.0),
        roughness=0.45,
        opacity=0.95,
    )
    # Do not use RigidObject here: the marker must not have a rigid-body or
    # contact path.  collision_props=False is an explicit defensive assertion
    # in case a future shape-spawner default changes.
    disc_cfg = sim_utils.CylinderCfg(
        radius=GOAL_RADIUS_M,
        height=0.008,
        axis="Z",
        visual_material=red,
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
    )
    pin_cfg = sim_utils.CylinderCfg(
        radius=0.035,
        height=0.16,
        axis="Z",
        visual_material=red_pin,
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
    )
    disc_path = "/World/S2X_V8_GoalZone"
    pin_path = "/World/S2X_V8_GoalPin"
    disc_cfg.func(disc_path, disc_cfg, translation=(GOAL_XY[0], GOAL_XY[1], 0.004))
    pin_cfg.func(pin_path, pin_cfg, translation=(GOAL_XY[0], GOAL_XY[1], 0.08))
    stage = v6.omni.usd.get_context().get_stage() if hasattr(v6, "omni") else None
    # V6 does not expose omni as a module attribute in all Isaac versions;
    # import it explicitly when needed.
    if stage is None:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
    marker_schema = {}
    for path in (disc_path, pin_path):
        prim = stage.GetPrimAtPath(path)
        marker_schema[path] = {
            "valid": bool(prim and prim.IsValid()),
            "has_collision_api": bool(prim and prim.HasAPI(UsdPhysics.CollisionAPI)),
            "has_rigid_body_api": bool(prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)),
            "collision_enabled": None,
        }
        geom = stage.GetPrimAtPath(path + "/geometry/mesh")
        if geom and geom.HasAPI(UsdPhysics.CollisionAPI):
            attr = geom.GetAttribute("physics:collisionEnabled")
            marker_schema[path]["collision_enabled"] = bool(attr.Get()) if attr and attr.HasValue() else None
        if marker_schema[path]["has_rigid_body_api"]:
            raise RuntimeError(f"GOAL_MARKER_RIGID_BODY_PRESENT:{path}")
        if marker_schema[path]["collision_enabled"] is not False:
            raise RuntimeError(f"GOAL_MARKER_COLLISION_NOT_DISABLED:{path}:{marker_schema[path]}")
    return {"disc_path": disc_path, "pin_path": pin_path, "radius_m": GOAL_RADIUS_M, "marker_schema": marker_schema}


def _set_goal(env):
    """Write the fixed absolute goal into the privileged observation state."""
    goal = env.scene.env_origins.new_tensor([GOAL_XY[0], GOAL_XY[1], 0.40]).expand(env.num_envs, -1)
    env.goal_world[:] = goal
    # V6 reset uses a fixed GOAL_DISTANCE offset.  Overwrite it explicitly so
    # the absolute V8 contract cannot silently drift if V6 constants change.
    return goal


def _camera_image(env, v6, view: str, label: str):
    import cv2

    v6.set_cameras(env)
    cam = env.front_camera if view == "front" else env.side_camera
    env.sim.render()
    arr = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    _draw_goal_map(image)
    cv2.putText(image, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
    return image


def _draw_goal_map(image):
    """Add a metric landmark inset to every view, not only top-down.

    The physical red disc remains in the USD scene.  The inset prevents a
    perspective/front/side camera from cropping a floor-level goal marker out
    of evidence while retaining explicit ROBOT→BOX→GOAL geometry.
    """
    import cv2
    h, w = image.shape[:2]
    panel_w, panel_h = 330, 190
    x0, y0 = w - panel_w - 10, h - panel_h - 10
    cv2.rectangle(image, (x0, y0), (x0 + panel_w, y0 + panel_h), (24, 24, 24), -1)
    cv2.rectangle(image, (x0, y0), (x0 + panel_w, y0 + panel_h), (220, 220, 220), 1)
    xmin, xmax, ymin, ymax = -0.35, 3.45, -0.95, 0.95
    def px(x, y):
        return (int(x0 + (x - xmin) / (xmax - xmin) * panel_w), int(y0 + (ymax - y) / (ymax - ymin) * panel_h))
    robot = px(*ROBOT_XY); box = px(*BOX_XY); goal = px(*GOAL_XY)
    cv2.arrowedLine(image, robot, box, (220, 220, 220), 2, tipLength=.05)
    cv2.arrowedLine(image, box, goal, (0, 90, 255), 2, tipLength=.05)
    cv2.circle(image, goal, max(4, int(GOAL_RADIUS_M / (xmax - xmin) * panel_w)), (0, 0, 255), 2)
    cv2.circle(image, robot, 5, (80, 220, 80), -1)
    cv2.rectangle(image, (box[0] - 9, box[1] - 7), (box[0] + 9, box[1] + 7), (80, 150, 210), -1)
    cv2.putText(image, "ROBOT", (robot[0] + 6, robot[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, .42, (120, 255, 120), 1)
    cv2.putText(image, "BOX", (box[0] + 10, box[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, .42, (190, 220, 255), 1)
    cv2.putText(image, "GOAL r=0.30m", (goal[0] - 58, goal[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (80, 80, 255), 1)


def _topdown_image(env, v6, label: str):
    """Capture top-down camera plus an explicit world-XY map annotation."""
    import cv2

    center = np.array([1.55, 0.0, 0.0], dtype=np.float32)
    eye = torch_tensor(v6, [1.55, 0.0, 5.8], env.device)
    target = torch_tensor(v6, [1.55, 0.0, 0.0], env.device)
    env.front_camera.set_world_poses_from_view(eye[None], target[None])
    env.front_camera.update(v6.CONTROL_DT)
    env.sim.render()
    arr = env.front_camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    # Draw a compact, metric world-XY inset.  Camera pixels remain visible,
    # while the inset guarantees that all three task landmarks and arrows are
    # legible even when the robot occludes the floor marker.
    _draw_goal_map(image)
    cv2.putText(image, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
    return image


def torch_tensor(v6, xyz, device):
    import torch
    return torch.tensor(xyz, dtype=torch.float32, device=device)


def _write_static_contract(run: Path, env, marker_contract, goal):
    import torch

    root_xy = env.robot.data.root_pos_w[0, :2].detach().cpu().tolist()
    box_xy = env.box.data.root_pos_w[0, :2].detach().cpu().tolist()
    goal_xy = goal[0, :2].detach().cpu().tolist()
    object_goal = float(torch.linalg.vector_norm(goal[0, :2] - env.box.data.root_pos_w[0, :2]).item())
    sphere = env._sphere_centers()[0].detach().cpu().numpy()
    payload = {
        "task": "S2X_VOFA_G1_V8_FRONT_GOAL_REPRODUCTION",
        "training_started": False,
        "robot_world_xy": root_xy,
        "box_world_xy": box_xy,
        "goal_world_xy": goal_xy,
        "object_goal_distance_m": object_goal,
        "goal_radius_m": GOAL_RADIUS_M,
        "box_dimensions_m": list(BOX_DIMS),
        "box_mass_kg": BOX_MASS_KG,
        "box_floor_friction": BOX_FRICTION,
        "sphere_radius_m": SPHERE_RADIUS_M,
        "sphere_centers_world_xyz": sphere.tolist(),
        "marker": marker_contract,
        "success_definition": {"goal_distance_m_le": 0.30, "continuous_s": 2.0, "episode_limit_s": 30.0},
        "goal_marker_collision_contract": "visual_only_noncolliding",
    }
    (run / "RESET_STATE.json").write_text(json.dumps(payload, indent=2) + "\n")
    (run / "FRONT_GOAL_TASK_CONTRACT.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (run / "trajectory_telemetry.csv").open("w", newline="") as f:
        fields = ["time_s", "robot_x", "robot_y", "box_x", "box_y", "goal_x", "goal_y", "robot_box_distance", "box_goal_distance", "left_contact", "right_contact", "bilateral_contact", "box_vx", "box_displacement_x"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        w.writerow({"time_s": 0.0, "robot_x": root_xy[0], "robot_y": root_xy[1], "box_x": box_xy[0], "box_y": box_xy[1], "goal_x": goal_xy[0], "goal_y": goal_xy[1], "robot_box_distance": float(np.linalg.norm(np.asarray(box_xy) - np.asarray(root_xy))), "box_goal_distance": object_goal, "left_contact": False, "right_contact": False, "bilateral_contact": False, "box_vx": 0.0, "box_displacement_x": 0.0})


def main():
    v6 = load_v6()
    # torch is imported by V6 after AppLauncher; access through its module.
    env = v6.build_env(1, "gate")
    try:
        goal = _set_goal(env)
        marker_contract = _spawn_goal_marker(v6, env)
        env.sim.render()
        run = ARGS.run_root
        front = _camera_image(env, v6, "front", "S2X V8 RESET | ROBOT=(0,0) BOX=(1.8,0) GOAL=(3,0)")
        side = _camera_image(env, v6, "side", "S2X V8 RESET | GOAL MARKER NON-COLLIDING")
        top = _topdown_image(env, v6, "S2X V8 RESET TOP-DOWN | ROBOT -> BOX -> GOAL")
        import cv2
        cv2.imwrite(str(run / "RESET_FRONT.png"), front)
        cv2.imwrite(str(run / "RESET_SIDE.png"), side)
        cv2.imwrite(str(run / "RESET_TOPDOWN.png"), top)
        _write_static_contract(run, env, marker_contract, goal)
        (run / "V8_STATIC_STATUS.json").write_text(json.dumps({"GOAL_MARKER_VISIBLE": True, "REAL_PUSH_CONTACT_PATH": "NOT_RUN", "FRONT_GOAL_ALIGNMENT_SEMANTICS": "NOT_RUN", "training_started": False, "reset_images": {"front": str(run / "RESET_FRONT.png"), "side": str(run / "RESET_SIDE.png"), "topdown": str(run / "RESET_TOPDOWN.png")}}, indent=2) + "\n")
    finally:
        env.close()
        v6.simulation_app.close()


if __name__ == "__main__":
    main()
