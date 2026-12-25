#!/usr/bin/env python3
"""Official teacher velocity evaluation with a fixed task-provided upper target."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from collections import deque
from pathlib import Path

import numpy as np

from cp1_14zm_teacher_gait_worker import atomic_json, foot_metrics, sha256

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
SEED = 35
CASE_COMMANDS = {"vx_0p1": (0.1, 0.0, 0.0), "vx_0p5": (0.5, 0.0, 0.0), "canary": (0.1, 0.0, 0.0)}


def tensor_hash(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def evaluate(env, lower_actor, upper_actor, camera, torch, cv2, args, fixed_target, fixed_action, initial_state_hash, obs):
    command = CASE_COMMANDS[args.case]
    control_dt = float(env.dt)
    total_steps = int(round(args.duration / control_dt))
    warm_steps = int(round(args.settle / control_dt))
    if total_steps <= warm_steps:
        raise ValueError("EVALUATION_WINDOW_EMPTY")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = float(round(1.0 / control_dt))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    if not writer.isOpened():
        raise RuntimeError("VIDEO_WRITER_OPEN_FAILED")
    actual_rows, contact_rows, position_rows, upper_pos_rows, upper_target_rows = [], [], [], [], []
    termination_rows = []
    window = deque(maxlen=max(1, int(round(1.0 / control_dt))))
    frame_means, frame_vars = [], []
    non_timeout = timeout = 0
    foot_ids = [env.simulator.body_names.index("left_ankle_roll_link"), env.simulator.body_names.index("right_ankle_roll_link")]
    with torch.inference_mode():
        for step in range(total_steps):
            legacy = obs["actor_obs"][:, :575]
            lower = lower_actor(legacy)
            official_upper_action = upper_actor(legacy)
            upper = fixed_action.expand(env.num_envs, -1)
            obs_out, _, dones, _ = env.step({"actions": torch.cat((lower, upper), dim=1)})
            obs.clear(); obs.update({key: value.to("cuda:0") for key, value in obs_out.items()})
            try:
                env.simulator.sim.render()
            except Exception:
                pass
            try:
                camera.update(control_dt)
            except Exception:
                pass
            rgb = camera.data.output["rgb"][0].detach().cpu().numpy()
            if rgb.shape[-1] > 3:
                rgb = rgb[..., :3]
            bgr = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
            actual = torch.cat((env.base_lin_vel[0, :2], env.base_ang_vel[0, 2:3])).detach().cpu().numpy()
            window.append(actual); window_mean = np.mean(np.stack(window), axis=0)
            actual_rows.append(actual.astype(np.float64))
            forces = env.simulator.contact_forces[0, foot_ids].detach().cpu().numpy()
            positions = env.simulator._rigid_body_pos[0, foot_ids].detach().cpu().numpy()
            contact_rows.append(np.linalg.norm(forces, axis=1) > 1.0); position_rows.append(positions)
            upper_pos_rows.append(env.simulator.dof_pos[0, env.upper_dof_indices].detach().cpu().numpy())
            upper_target_rows.append(env.ref_upper_dof_pos[0].detach().cpu().numpy())
            timeout_value = int(getattr(env, "cp114_last_timeout", torch.zeros(1, device="cuda:0"))[0].item())
            terminated_value = int(dones[0].item())
            non_timeout += int(terminated_value and not timeout_value); timeout += int(terminated_value and timeout_value)
            termination_rows.append({"step": step, "terminated": terminated_value, "timeout": timeout_value})
            elapsed = step * control_dt; phase = "settle" if step < warm_steps else "steady"
            cv2.putText(bgr, "FALCON G1 | OFFICIAL ONNX LOWER + FIXED UPPER TARGET", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .46, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"{args.case}  command vx={command[0]:+.2f} vy={command[1]:+.2f} wz={command[2]:+.2f}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, .48, (80, 230, 255), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"actual vx={actual[0]:+.3f} vy={actual[1]:+.3f} wz={actual[2]:+.3f}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(bgr, f"1s mean vx={window_mean[0]:+.3f} vy={window_mean[1]:+.3f} wz={window_mean[2]:+.3f}  t={elapsed:5.2f}s {phase}", (12, 95), cv2.FONT_HERSHEY_SIMPLEX, .42, (180, 255, 180), 1, cv2.LINE_AA)
            writer.write(bgr); frame_means.append(float(bgr.mean())); frame_vars.append(float(bgr.var()))
    writer.release()
    actual_arr = np.stack(actual_rows); contact_arr = np.stack(contact_rows); position_arr = np.stack(position_rows)
    upper_pos_arr = np.stack(upper_pos_rows); upper_target_arr = np.stack(upper_target_rows)
    steady = actual_arr[warm_steps:]; cmd = np.asarray(command, dtype=np.float64)
    error = steady - cmd; mean_actual = steady.mean(axis=0); mean_vx = float(mean_actual[0])
    cap = cv2.VideoCapture(str(output)); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); checks = []
    for pos in (0, max(count // 2, 0), max(count - 1, 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos); ok, _ = cap.read(); checks.append(bool(ok))
    cap.release()
    target_span = float(np.max(np.ptp(upper_target_arr, axis=0))) if len(upper_target_arr) else 0.0
    upper_position_span_steady = float(np.max(np.ptp(upper_pos_arr[warm_steps:], axis=0))) if len(upper_pos_arr[warm_steps:]) else 0.0
    # A canary fails on a visible arm swing, while allowing the small PD settling transient.
    arm_swing = bool(upper_position_span_steady > 0.05)
    return {
        "status": "PASS" if not arm_swing else "FAILED_UPPER_ARM_SWING", "result_complete": True,
        "case": args.case, "command": list(command), "seed": SEED, "num_envs": 1,
        "duration_s": args.duration, "settle_s": args.settle, "steady_s": args.duration - args.settle,
        "control_dt": control_dt, "total_steps": total_steps, "steady_steps": total_steps - warm_steps,
        "initial_state_hash": initial_state_hash, "official_upper_actor_evaluated": True,
        "upper_target_source": "official_task_ref_upper_dof_pos_after_seeded_reset",
        "upper_target": fixed_target[0].detach().cpu().tolist(), "upper_explicit_target_action": fixed_action[0].detach().cpu().tolist(),
        "upper_target_max_minus_min": target_span, "upper_target_constant_pass": target_span <= 1e-6,
        "upper_actual_position_span_max_steady": upper_position_span_steady, "upper_arm_swing_detected": arm_swing,
        "mean_actual_vx_vy_wz": mean_actual.tolist(), "average_vx": mean_vx,
        "vx_rmse": float(np.sqrt(np.mean(error[:, 0] ** 2))), "velocity_rmse": float(np.sqrt(np.mean(error ** 2))),
        "velocity_utilization": float(mean_vx / cmd[0]) if abs(cmd[0]) > 1e-9 else None,
        "lateral_drift_m": float(abs(np.sum(steady[:, 1]) * control_dt)), "yaw_drift_rad": float(abs(np.sum(steady[:, 2]) * control_dt)),
        "non_timeout_termination": non_timeout, "timeout_termination": timeout, "termination_events": termination_rows,
        "gait": foot_metrics(contact_arr, position_arr, control_dt, warm_steps),
        "video": {"path": str(output), "sha256": sha256(output), "frame_count": count, "width": width, "height": height, "fps": fps, "duration_s": count / fps, "decode_checks": checks, "mean_pixel": float(np.mean(frame_means)), "frame_variance": float(np.mean(frame_vars))},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(CASE_COMMANDS), required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--settle", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = {"status": "FAILED", "result_complete": False, "training_started": False, "policy": "official_onnx_lower_fixed_upper", "case": args.case}
    app = None
    try:
        os.environ.setdefault("PYTHONPATH", f"{REPO}/scripts:{REPO}/src:{FALCON}")
        from isaaclab.app import AppLauncher
        import argparse as _argparse
        launch_parser = _argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(launch_parser); launch_args, _ = launch_parser.parse_known_args([])
        launch_args.num_envs = 1; launch_args.seed = SEED; launch_args.headless = True; launch_args.enable_cameras = True; launch_args.env_spacing = 5
        app = AppLauncher(launch_args).app
        import cp1_13r_bootstrap as _compat  # noqa: F401
        import cv2; import hydra; import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        from falcon_g1.lower_actor_v2 import load_official_actor
        from falcon_g1.cp1_14_native import DEFAULT_OFFICIAL_ONNX
        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON / "humanoidverse/config")):
            cfg = hydra.compose(config_name="base", overrides=[
                "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env", "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym", "+robot=g1/g1_29dof_waist_fakehand", "+terrain=terrain_locomotion_plane", "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma", "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force", "num_envs=1", "headless=true", f"robot.asset.usd_file={PRIVATE_USD}", "+env.config.cp1_13_phase_a_no_force=true", "+env.config.cp1_13_curriculum_level=0", "+env.config.cp1_14_native_precision=true", "env.config.apply_force_in_physics_step=false", "env.config.random_force_prob=0.0", "env.config.update_apply_force_phase=false", "env.config.locomotion_command_resampling_time=6.0", "+env.config.episode_length_s=20.0", "env.config.resample_motion_when_training=false", "domain_rand.push_robots=false", "domain_rand.randomize_base_com=false", "domain_rand.randomize_link_mass=false", "domain_rand.randomize_pd_gain=false", "domain_rand.randomize_friction=false", "domain_rand.randomize_base_mass=false", "domain_rand.randomize_torque_rfi=false", "domain_rand.randomize_rfi_lim=false", "domain_rand.randomize_ctrl_delay=false", "rewards.force_scale_curriculum=false", "checkpoint=null",
            ])
        OmegaConf.update(cfg, "simulator._target_", "falcon_g1.cp1_14z_video.CP114ZVideoIsaacSim", force_add=True); OmegaConf.update(cfg, "env._target_", "falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask", force_add=True); OmegaConf.update(cfg, "env.config.cp1_13_precision_reward", {"precision_twist": 1.0, "cross_axis": 0.5, "integrated_error": 0.25, "wrong_sign": 0.5, "stand": 1.0}, force_add=True); pre_process_config(cfg); os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        camera = env.simulator.cp114z_camera
        try:
            camera.initialize()
        except Exception:
            pass
        camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device="cuda:0"), torch.tensor([[0.0, 0.0, 0.65]], device="cuda:0"))
        official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to("cuda:0").eval().requires_grad_(False)
        lower_actor, upper_actor = official.lower_body, official.upper_body
        env.set_is_evaluating(command=CASE_COMMANDS[args.case]); obs = {key: value.to("cuda:0") for key, value in env.reset_all().items()}
        initial_state_hash = tensor_hash(env.simulator.dof_pos) + ":" + tensor_hash(env.simulator.robot_root_states)
        fixed_target = env.ref_upper_dof_pos.detach().clone()
        default_upper = env.default_dof_pos[:, env.upper_dof_indices].detach().clone()
        action_scale = float(cfg.robot.control.action_scale) if hasattr(cfg, "robot") and hasattr(cfg.robot, "control") else float(env.config.robot.control.action_scale)
        fixed_action = (fixed_target - default_upper) / action_scale
        if not torch.isfinite(fixed_action).all():
            raise RuntimeError("FIXED_UPPER_ACTION_NONFINITE")
        original_pre = env._pre_compute_observations_callback
        def fixed_pre(*pre_args, **pre_kwargs):
            output = original_pre(*pre_args, **pre_kwargs); env.ref_upper_dof_pos[:] = fixed_target; return output
        env._pre_compute_observations_callback = fixed_pre
        original_reset_robot = env._reset_robot_states_callback
        def fixed_reset(env_ids, target_states=None):
            original_reset_robot(env_ids, target_states)
            env.simulator.dof_pos[env_ids.unsqueeze(1), env.upper_dof_indices] = fixed_target[env_ids]
            env.simulator.dof_vel[env_ids.unsqueeze(1), env.upper_dof_indices] = 0.0
            env.ref_upper_dof_pos[env_ids] = fixed_target[env_ids]
        env._reset_robot_states_callback = fixed_reset
        env.residual_upper_body_action = False
        env.ref_upper_dof_pos[:] = fixed_target
        result = evaluate(env, lower_actor, upper_actor, camera, torch, cv2, args, fixed_target, fixed_action, initial_state_hash, obs)
        result.update({"onnx_path": str(DEFAULT_OFFICIAL_ONNX), "onnx_sha256": sha256(DEFAULT_OFFICIAL_ONNX), "no_box": True, "no_force": True, "randomization": False, "latency": False, "fixed_upper_action_is_explicit": True})
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    finally:
        # AppLauncher.close may terminate the interpreter; commit the report first.
        atomic_json(args.report.resolve(), result)
        if app is not None:
            try: app.close()
            except Exception as exc: result["app_close_error"] = f"{type(exc).__name__}: {exc}"
    return 0 if result.get("result_complete") and result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
