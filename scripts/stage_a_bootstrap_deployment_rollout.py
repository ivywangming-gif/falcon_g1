#!/usr/bin/env python3
"""Case-isolated trusted IsaacLab regression rollout for a 575->29 actor ONNX.

The worker intentionally owns one Kit process.  It writes its result before
``os._exit`` because the legacy Kit teardown path is not reliable here.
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
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DT = 0.005
DECIMATION = 4
STAND_S, TRANSITION_S, WALK_S, FINAL_STAND_S = 3.0, 2.0, 4.0, 2.0
TOTAL_STEPS = int(round((STAND_S + TRANSITION_S + WALK_S + FINAL_STAND_S) / DT))
LBOX, WBOX = 1.40, 0.70
RBOX = 0.5 * math.sqrt(LBOX * LBOX + WBOX * WBOX)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value)
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (bool, str)) or value is None: return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def rpy_wxyz(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, q)
    return (
        math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        math.asin(max(-1.0, min(1.0, 2 * (w*y - z*x)))),
        math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    )


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def phase_for(t: float) -> tuple[str, float, float, float, float]:
    if t < STAND_S:
        return "DEFAULT_STAND", 0.0, 0.0, 0.0, 0.0
    if t < STAND_S + TRANSITION_S:
        return "Q0_UPPER_TRANSITION", 0.3, 0.0, 0.0, 1.0
    if t < STAND_S + TRANSITION_S + WALK_S:
        return "WALK", 0.3, 0.0, 0.0, 1.0
    return "FINAL_STAND", 0.0, 0.0, 0.0, 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--policy-onnx", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    args = parser.parse_args()
    run_root, onnx_path, video_path = args.run_root.resolve(), args.policy_onnx.resolve(), args.video.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    report_path = run_root / f"{args.label}_deployment_regression.json"
    result = {"label": args.label, "policy_onnx": str(onnx_path), "status": "FAIL", "stage": "LAUNCHING"}
    try:
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
        if not onnx_path.is_file() or not FROZEN_USD.is_file():
            raise RuntimeError("POLICY_OR_FROZEN_USD_MISSING")
        sys.path[:0] = [str(REPO / "src"), str(FALCON)]
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True).app
        import cv2
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.sensors import Camera, CameraCfg
        from falcon_g1.cp1_policy import (
            ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL,
            JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
            OnnxReferencePolicy, ObservationHistory, build_frame,
        )
        from falcon_g1.cp1_runtime_constants import (
            JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
        )

        sim = SimulationContext(SimulationCfg(dt=DT, render_interval=1, device="cuda:0"))
        ground = sim_utils.GroundPlaneCfg(); ground.func("/World/defaultGroundPlane", ground)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]),
                stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]),
            ) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(FROZEN_USD), activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True, enabled_self_collisions=True, fix_root_link=False)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial),
            actuators=actuators,
        ))
        camera = Camera(CameraCfg(
            prim_path="/World/StageABootstrapOverviewCamera", update_period=0.0, height=480, width=640,
            data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=4.5, horizontal_aperture=20.955,
                clipping_range=(0.1, 30.0))))
        sim.reset(); robot.reset(); camera.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER or robot.is_fixed_base:
            raise RuntimeError("TRUSTED_ISAACLAB_ARTICULATION_CONTRACT_FAILED")
        camera.set_world_poses_from_view(
            torch.tensor([[3.0, 3.0, 1.8]], device=sim.device),
            torch.tensor([[0.2, 0.0, 0.65]], device=sim.device))

        policy = OnnxReferencePolicy(onnx_path)
        official = OnnxReferencePolicy(OFFICIAL_ONNX)
        if (policy.input_name, policy.output_name) != ("actor_obs", "action"):
            raise RuntimeError("BOOTSTRAP_ONNX_IO_CONTRACT_FAILED")
        history = ObservationHistory.zeros()
        previous_action = np.zeros(29, dtype=np.float32)
        target_official = DEFAULT_JOINT_POS.copy()
        target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 40.0, (640, 480))
        if not writer.isOpened():
            raise RuntimeError("VIDEO_WRITER_OPEN_FAILED")
        rows, observations, action_deltas, chosen_actions, teacher_actions = [], [], [], [], []
        initial_root = initial_yaw = None
        fall_reason = None
        try:
            for step in range(TOTAL_STEPS):
                t = step * DT
                phase, vx, vy, wz, stand = phase_for(t)
                if step % DECIMATION == 0:
                    q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                    dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                    fields = {
                        "actions": previous_action,
                        "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                        "command_ang_vel": np.asarray([wz], dtype=np.float32),
                        "command_base_height": np.asarray([0.75], dtype=np.float32),
                        "command_lin_vel": np.asarray([vx, vy], dtype=np.float32),
                        "command_stand": np.asarray([stand], dtype=np.float32),
                        "command_waist_dofs": np.zeros(3, dtype=np.float32),
                        "dof_pos": q_official - DEFAULT_JOINT_POS,
                        "dof_vel": dq_official,
                        "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                        "ref_upper_dof_pos": DEFAULT_JOINT_POS[15:].copy(),
                    }
                    actor_obs = history.push(build_frame(fields))
                    chosen_action = policy(actor_obs)[0]
                    teacher_action = official(actor_obs)[0]
                    action_deltas.append(chosen_action - teacher_action)
                    chosen_actions.append(chosen_action.copy())
                    teacher_actions.append(teacher_action.copy())
                    observations.append(actor_obs[0].copy())
                    previous_action = chosen_action
                    target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * chosen_action, JOINT_POS_LOWER, JOINT_POS_UPPER)
                    target_official[15:] = np.clip(DEFAULT_JOINT_POS[15:] + ACTION_SCALE * chosen_action[15:], JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
                    target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
                robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0))
                robot.write_data_to_sim(); sim.step(render=True)
                sim_dt = sim.get_physics_dt(); robot.update(sim_dt); camera.update(sim_dt)
                root_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
                root_quat = robot.data.root_quat_w[0].detach().cpu().numpy()
                roll, pitch, yaw = rpy_wxyz(root_quat)
                lin = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                ang = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
                upper = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)][15:]
                if initial_root is None:
                    initial_root, initial_yaw = root_pos.copy(), yaw
                finite = all(np.isfinite(item).all() for item in (root_pos, root_quat, lin, ang, previous_action, upper))
                if not finite: fall_reason = fall_reason or "NONFINITE"
                elif root_pos[2] < 0.55: fall_reason = fall_reason or "ROOT_HEIGHT_LOW"
                elif abs(roll) > 0.6 or abs(pitch) > 0.6: fall_reason = fall_reason or "ORIENTATION_LIMIT"
                rows.append({
                    "time_s": float((step + 1) * DT), "phase": phase, "root_x": float(root_pos[0]), "root_y": float(root_pos[1]),
                    "root_z": float(root_pos[2]), "yaw": float(yaw), "roll": float(roll), "pitch": float(pitch),
                    "vx": float(lin[0]), "vy": float(lin[1]), "wz": float(ang[2]), "cmd_vx": vx, "cmd_vy": vy, "cmd_wz": wz,
                    "upper_q_error_abs_mean": float(np.mean(np.abs(upper - DEFAULT_JOINT_POS[15:]))),
                    "upper_q_error_abs_max": float(np.max(np.abs(upper - DEFAULT_JOINT_POS[15:]))),
                    "finite": bool(finite), "fall_reason": fall_reason or "",
                })
                if step % 5 == 0:
                    image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR)
                    lines = [
                        f"{args.label} | 575->29 actor | NO BOX / NO CONTACT",
                        f"phase={phase} t={t:04.1f}s cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f})",
                        f"root=({root_pos[0]:+.2f},{root_pos[1]:+.2f},{root_pos[2]:.3f}) yaw={yaw:+.2f}",
                        f"policy-vs-official action max={float(np.max(np.abs(action_deltas[-1])) if action_deltas else 0.0):.2e}",
                    ]
                    overlay = image.copy(); cv2.rectangle(overlay, (5, 5), (635, 88), (0, 0, 0), -1); image = cv2.addWeighted(overlay, .62, image, .38, 0)
                    for idx, line in enumerate(lines): cv2.putText(image, line, (12, 24 + 19 * idx), cv2.FONT_HERSHEY_SIMPLEX, .42, (245, 245, 245), 1, cv2.LINE_AA)
                    writer.write(image)
                if fall_reason:
                    break
        finally:
            writer.release()
        walk = [row for row in rows if row["phase"] == "WALK"]
        if not walk:
            raise RuntimeError("WALK_WINDOW_MISSING")
        first, last = walk[0], walk[-1]
        dx, dy = last["root_x"] - first["root_x"], last["root_y"] - first["root_y"]
        dyaw = wrap(last["yaw"] - first["yaw"])
        d_yaw = 2.0 * RBOX * math.sin(abs(dyaw) / 2.0)
        q_error = np.asarray([row["upper_q_error_abs_mean"] for row in walk], dtype=np.float64)
        action_delta = np.asarray(action_deltas, dtype=np.float64)
        chosen_action_array = np.asarray(chosen_actions, dtype=np.float64)
        teacher_action_array = np.asarray(teacher_actions, dtype=np.float64)
        action_cos_denom = float(np.linalg.norm(chosen_action_array.reshape(-1)) * np.linalg.norm(teacher_action_array.reshape(-1)))
        action_cos = float(np.dot(chosen_action_array.reshape(-1), teacher_action_array.reshape(-1)) / action_cos_denom) if action_cos_denom else 1.0
        summary = {
            "label": args.label, "status": "PASS" if fall_reason is None and len(rows) == TOTAL_STEPS else "FAIL",
            "policy_onnx": str(onnx_path), "policy_onnx_sha256": sha256(onnx_path),
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "control_contract": {"actor_obs": 575, "actions": 29, "lower": 15, "upper": 14, "dt": DT, "decimation": DECIMATION, "root_height_command_m": .75, "timeline_s": {"default_stand": STAND_S, "upper_transition": TRANSITION_S, "walk": WALK_S, "final_stand": FINAL_STAND_S}, "box": False, "contact": False},
            "video": str(video_path), "video_exists": video_path.is_file(), "video_bytes": video_path.stat().st_size if video_path.is_file() else 0,
            "telemetry_csv": str(run_root / f"{args.label}_telemetry.csv"), "actor_obs_npz": str(run_root / f"{args.label}_actor_obs.npz"),
            "walk_window": {"t0": first["time_s"], "t1": last["time_s"], "rows": len(walk)},
            "displacement": {"delta_x_m": dx, "delta_y_m": dy, "delta_yaw_rad": dyaw},
            "root_tracking": {"E_vx": float(np.mean([abs(row["vx"] - .3) for row in walk])), "E_vy": float(np.mean([abs(row["vy"]) for row in walk])), "E_wz": float(np.mean([abs(row["wz"]) for row in walk])), "E_root": float(np.mean([math.sqrt((row["vx"]-.3)**2 + row["vy"]**2 + row["wz"]**2) for row in walk]))},
            "upper_tracking": {"E_q_MAE_rad": float(np.mean(q_error)), "E_q_P95_rad": float(np.percentile(q_error, 95)), "max_q_error_rad": float(max(row["upper_q_error_abs_max"] for row in walk))},
            "pushing_geometry": {"d_yaw_m": d_yaw, "e_push_line_m": abs(dy) + d_yaw},
            "action_output_difference_vs_official_on_same_obs": {"MAE": float(np.mean(np.abs(action_delta))), "max_abs": float(np.max(np.abs(action_delta))), "cosine_similarity": action_cos},
            "fall": fall_reason is not None, "fall_reason": fall_reason, "physics_steps": len(rows), "control_observations": len(observations),
        }
        with (run_root / f"{args.label}_telemetry.csv").open("w", newline="") as stream:
            writer_csv = csv.DictWriter(stream, fieldnames=list(rows[0])); writer_csv.writeheader(); writer_csv.writerows(rows)
        np.savez_compressed(run_root / f"{args.label}_actor_obs.npz", actor_obs=np.asarray(observations, dtype=np.float32))
        write_json(report_path, summary)
        result = summary
    except Exception as exc:
        result.update({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        write_json(report_path, result)
    print(json.dumps(clean(result), indent=2), flush=True)
    os._exit(0 if result.get("status") == "PASS" else 1)


if __name__ == "__main__":
    main()
