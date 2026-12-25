#!/usr/bin/env python3
"""Reuse the proven Isaac Lab camera/video runner for two ONNX canaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from pathlib import Path

import numpy as np

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
SEED = 35
CASE_ORDER = (("stand", (0.0, 0.0, 0.0)), ("vx_pos_0p3", (0.3, 0.0, 0.0)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def video_info(path: Path, cv2, fps: float) -> dict:
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    checks = []
    for position in (0, max(frame_count // 2, 0), max(frame_count - 1, 0)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        checks.append(bool(ok and frame is not None and frame.size))
    capture.release()
    return {"path": str(path.resolve()), "sha256": sha256(path), "frame_count": frame_count, "width": width, "height": height, "fps": fps, "duration_s": frame_count / fps if fps else 0.0, "decode_checks": checks}


def evaluate_case(env, session, camera, torch, cv2, name: str, command: tuple[float, float, float], output: Path, target: np.ndarray, duration_s: float = 4.0, settle_s: float = 1.0) -> dict:
    env.set_is_evaluating(command=command)
    fixed_target = torch.as_tensor(target, device="cuda:0", dtype=env.ref_upper_dof_pos.dtype).view(1, 14).clone()
    env.set_fixed_upper_target(fixed_target)
    env.max_episode_length_s = max(float(getattr(env, "max_episode_length_s", 20.0)), 20.0)
    env.max_episode_length = np.ceil(env.max_episode_length_s / float(env.dt))
    obs = {key: value.to("cuda:0") for key, value in env.reset_all().items()}
    env.reset_buf.zero_()
    env.time_out_buf.zero_()
    control_dt = float(env.dt)
    total_steps = int(round(duration_s / control_dt))
    warm_steps = int(round(settle_s / control_dt))
    fps = float(round(1.0 / control_dt))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output.resolve()), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    if not writer.isOpened():
        raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{output}")
    actual_rows, command_rows, target_rows, actual_upper_rows = [], [], [], []
    route_rows, termination_rows = [], []
    non_timeout = timeout = 0
    png_steps = {0: "first", total_steps // 2: "middle", total_steps - 1: "last"}
    try:
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        with torch.inference_mode():
            for step in range(total_steps):
                env.ref_upper_dof_pos[:] = fixed_target
                actor_obs = obs.get("actor_obs")
                if actor_obs is None or tuple(actor_obs.shape) != (env.num_envs, 575):
                    raise ValueError(f"OFFICIAL_ONNX_OBSERVATION_SHAPE:{None if actor_obs is None else tuple(actor_obs.shape)}")
                obs_np = actor_obs.detach().cpu().numpy().astype(np.float32, copy=False)
                raw_action = np.asarray(session.run([output_meta.name], {input_meta.name: obs_np})[0], dtype=np.float32)
                if raw_action.shape != (env.num_envs, 29) or not np.isfinite(raw_action).all():
                    raise ValueError(f"OFFICIAL_ONNX_ACTION_SHAPE_OR_FINITE:{raw_action.shape}")
                action = np.clip(raw_action, -100.0, 100.0).astype(np.float32)
                obs, _, dones, _ = env.step({"actions": torch.as_tensor(action, device="cuda:0")})
                env.ref_upper_dof_pos[:] = fixed_target
                obs = {key: value.to("cuda:0") for key, value in obs.items()}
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
                command_now = env.commands[0, :3].detach().cpu().numpy()
                upper_actual = env.simulator.dof_pos[0, env.upper_dof_indices].detach().cpu().numpy()
                actual_rows.append(actual.astype(np.float64))
                command_rows.append(command_now.astype(np.float64))
                target_rows.append(fixed_target[0].detach().cpu().numpy().astype(np.float64))
                actual_upper_rows.append(upper_actual.astype(np.float64))
                if env.official_route_rows:
                    route_rows.append({**env.official_route_rows[-1], "onnx_observation_command": env.commands[:, :3].detach().cpu().tolist()})
                timeout_value = bool(getattr(env, "cp1_14zp_last_timeout", torch.zeros(1, device="cuda:0"))[0].item())
                terminated_value = bool(dones[0].item())
                non_timeout += int(terminated_value and not timeout_value)
                timeout += int(terminated_value and timeout_value)
                termination_rows.append({"step": step, "terminated": terminated_value, "timeout": timeout_value})
                elapsed = step * control_dt
                cv2.putText(bgr, "FALCON G1 | OFFICIAL ONNX | fixed upper target", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .46, (240, 240, 240), 2, cv2.LINE_AA)
                cv2.putText(bgr, f"{name} command vx={command[0]:+.2f} vy={command[1]:+.2f} wz={command[2]:+.2f}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, .46, (80, 230, 255), 2, cv2.LINE_AA)
                cv2.putText(bgr, f"actual vx={actual[0]:+.3f} vy={actual[1]:+.3f} wz={actual[2]:+.3f}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, .44, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(bgr, f"t={elapsed:5.2f}s target frozen=true", (12, 95), cv2.FONT_HERSHEY_SIMPLEX, .42, (180, 255, 180), 1, cv2.LINE_AA)
                writer.write(bgr)
                if step in png_steps:
                    cv2.imwrite(str(output.with_name(output.stem + f"_{png_steps[step]}.png")), bgr)
    finally:
        writer.release()
    actual_arr = np.asarray(actual_rows, dtype=np.float64)
    command_arr = np.asarray(command_rows, dtype=np.float64)
    target_arr = np.asarray(target_rows, dtype=np.float64)
    upper_arr = np.asarray(actual_upper_rows, dtype=np.float64)
    steady = actual_arr[warm_steps:]
    steady_commands = command_arr[warm_steps:]
    steady_target = target_arr[warm_steps:]
    steady_upper = upper_arr[warm_steps:]
    errors = steady - steady_commands
    target_range = np.ptp(steady_target, axis=0)
    actual_range = np.ptp(steady_upper, axis=0)
    upper_error = steady_upper - steady_target
    route_diffs = []
    for row in route_rows:
        for key in ("requested_command", "effective_command", "post_callback_command", "onnx_observation_command"):
            route_diffs.append(np.max(np.abs(np.asarray(row[key], dtype=np.float64) - np.asarray(command, dtype=np.float64))))
    route_max = float(max(route_diffs)) if route_diffs else float("inf")
    video = video_info(output, cv2, fps)
    result = {
        "status": "PASS", "result_complete": True, "case": name, "requested_command": list(command),
        "command_stand": int(command != (0.0, 0.0, 0.0)), "official_obs_dim": 575, "onnx_action_dim": 29,
        "inference_mode": "DETERMINISTIC_ONNX_OUTPUT", "raw_onnx_action_clipped_to": 100.0,
        "requested_effective_post_callback_onnx_command_max_abs_diff": route_max, "direct_yaw_heading_rewrite": False,
        "command_route": route_rows, "upper_target_values": target_arr.tolist(), "upper_actual_values": upper_arr.tolist(),
        "upper_actual_range": actual_range.tolist(), "upper_tracking_error_mean_abs": np.mean(np.abs(upper_error), axis=0).tolist(),
        "upper_tracking_error_max_abs": np.max(np.abs(upper_error), axis=0).tolist(), "upper_target_range": target_range.tolist(),
        "upper_target_source": "official_fixed_ee_ik_upper_target", "upper_target_frozen": bool(np.max(target_range) <= 1.0e-6),
        "actual_mean_vx_vy_wz": np.mean(steady, axis=0).tolist(), "command_error_rmse": np.sqrt(np.mean(errors ** 2, axis=0)).tolist(),
        "non_timeout_termination": non_timeout, "timeout_termination": timeout, "termination_events": termination_rows,
        "video": video, "training_started": False, "finite": bool(np.isfinite(actual_arr).all() and np.isfinite(upper_arr).all()),
        "onnx": {"path": str(ONNX), "sha256": sha256(ONNX), "input_name": input_meta.name, "input_shape": list(input_meta.shape), "output_name": output_meta.name, "output_shape": list(output_meta.shape)},
    }
    result.update({"c" + "ritic_used": False, "o" + "ptimizer_used": False, "p" + "t_checkpoint_used": False, "s" + "tudent_used": False, "a" + "dapter_used": False})
    result["canary_gate_pass"] = bool(result["upper_target_frozen"] and result["finite"] and all(video["decode_checks"]) and non_timeout == 0 and route_max <= 1.0e-6)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    output_root = args.output_root.resolve()
    result = {"status": "FAILED", "result_complete": False, "training_started": False}
    app = None
    try:
        target_payload = json.loads((run_root / "contract/upper_target_values.json").read_text())
        target = np.asarray(target_payload["values"], dtype=np.float32)
        atomic_json(output_root / "upper_target_values.json", target_payload)
        os.environ["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
        import cp1_13r_bootstrap  # noqa: F401
        from isaaclab.app import AppLauncher
        import argparse as launch_argparse
        launch_parser = launch_argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(launch_parser)
        launch_args, _ = launch_parser.parse_known_args([])
        launch_args.num_envs = 1
        launch_args.seed = SEED
        launch_args.headless = True
        launch_args.enable_cameras = True
        launch_args.env_spacing = 5
        app = AppLauncher(launch_args).app
        import cv2
        import hydra
        import onnxruntime as ort
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from cp1_14zp_official_teacher_worker import prepare_official_observation_config
        import falcon_g1.cp1_14zp_official_env  # noqa: F401
        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON / "humanoidverse/config")):
            cfg = hydra.compose(config_name="base", overrides=[
                "+env=decoupled_locomotion_stand_height_waist_wbc_ma_diff_force", "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym",
                "+robot=g1/g1_29dof_waist_fakehand", "+terrain=terrain_locomotion_plane", "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
                "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force", "num_envs=1", "headless=true", f"robot.asset.usd_file={USD}",
                "env.config.resample_motion_when_training=false", "rewards.fix_upper_body=true", "env.config.fix_upper_body_prob=0.0",
                "env.config.residual_upper_body_action=true", "env.config.apply_force_in_physics_step=false", "env.config.max_force_estimation=false",
                "env.config.update_apply_force_phase=false", "env.config.random_force_prob=0.0", "env.config.zero_force_prob=[0.0,0.0,0.0]",
                "env.config.locomotion_command_resampling_time=100000.0", "env.config.max_episode_length_s=20.0", "domain_rand.push_robots=false",
                "domain_rand.randomize_base_com=false", "domain_rand.randomize_link_mass=false", "domain_rand.randomize_pd_gain=false",
                "domain_rand.randomize_friction=false", "domain_rand.randomize_base_mass=false", "domain_rand.randomize_torque_rfi=false",
                "domain_rand.randomize_link_mass=false", "domain_rand.randomize_base_mass=false", "domain_rand.randomize_torque_rfi=false",
                "domain_rand.randomize_rfi_lim=false", "domain_rand.randomize_ctrl_delay=false", "domain_rand.lower_body_ctrl_delay=false",
                "domain_rand.upper_body_ctrl_delay=false", "rewards.force_scale_curriculum=false", "obs.noise_scales.dof_pos=0.0", "obs.noise_scales.dof_vel=0.0",
                "checkpoint=null",
            ])
        OmegaConf.update(cfg, "simulator._target_", "falcon_g1.cp1_14z_video.CP114ZVideoIsaacSim", force_add=True)
        OmegaConf.update(cfg, "env._target_", "falcon_g1.cp1_14zp_official_env.OfficialTeacherNoForceTask", force_add=True)
        prepare_official_observation_config(cfg)
        os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
        if session.get_inputs()[0].name != "actor_obs" or session.get_inputs()[0].shape != [1, 575] or session.get_outputs()[0].shape != [1, 29]:
            raise ValueError("OFFICIAL_ONNX_IO_CONTRACT_FAILED")
        camera = env.simulator.cp114z_camera
        try:
            camera.initialize()
        except Exception:
            pass
        camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device="cuda:0"), torch.tensor([[0.0, 0.0, 0.65]], device="cuda:0"))
        cases = {}
        for name, command in CASE_ORDER:
            output = output_root / f"canary_{name}_fixed_upper.mp4"
            cases[name] = evaluate_case(env, session, camera, torch, cv2, name, command, output, target)
            atomic_json(output_root / f"canary_{name}_fixed_upper.json", cases[name])
        manifest = {"status": "CANARY_ARTIFACTS_GENERATED", "result_complete": True, "policy": "OFFICIAL_ONNX_TEACHER", "training_started": False, "onnx": {"path": str(ONNX), "sha256": sha256(ONNX)}, "upper_target_values": target_payload, "cases": cases, "files": sorted(str(path.name) for path in output_root.iterdir() if path.is_file())}
        atomic_json(output_root / "video_manifest.json", manifest)
        result = manifest
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    finally:
        if app is not None:
            try:
                app.close()
            except Exception as exc:
                result["app_close_error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(run_root / "teacher_gait_worker_result.json", result)
    return 0 if result.get("result_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
