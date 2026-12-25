#!/usr/bin/env python3
"""One case of deterministic official FALCON ONNX evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from collections import deque
from pathlib import Path

import numpy as np


REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"
SEED = 35
FIELD_ORDER = (
    "actions",
    "base_ang_vel",
    "command_ang_vel",
    "command_base_height",
    "command_lin_vel",
    "command_stand",
    "command_waist_dofs",
    "dof_pos",
    "dof_vel",
    "projected_gravity",
    "ref_upper_dof_pos",
)
FIELD_SCALES = {
    "actions": 1.0,
    "base_ang_vel": 0.25,
    "command_ang_vel": 1.0,
    "command_base_height": 2.0,
    "command_lin_vel": 1.0,
    "command_stand": 1.0,
    "command_waist_dofs": 1.0,
    "dof_pos": 1.0,
    "dof_vel": 0.05,
    "projected_gravity": 1.0,
    "ref_upper_dof_pos": 1.0,
}
FIELD_DIMS = {
    "actions": 29,
    "base_ang_vel": 3,
    "command_ang_vel": 1,
    "command_base_height": 1,
    "command_lin_vel": 2,
    "command_stand": 1,
    "command_waist_dofs": 3,
    "dof_pos": 29,
    "dof_vel": 29,
    "projected_gravity": 3,
    "ref_upper_dof_pos": 14,
}
CASE_COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "vx_pos_0p3": (0.3, 0.0, 0.0),
    "vx_neg_0p3": (-0.3, 0.0, 0.0),
    "vx_pos_0p4": (0.4, 0.0, 0.0),
    "vx_neg_0p4": (-0.4, 0.0, 0.0),
    "vx_pos_0p5": (0.5, 0.0, 0.0),
    "vx_neg_0p5": (-0.5, 0.0, 0.0),
    "vy_pos_0p3": (0.0, 0.3, 0.0),
    "vy_neg_0p3": (0.0, -0.3, 0.0),
    "vy_pos_0p4": (0.0, 0.4, 0.0),
    "vy_neg_0p4": (0.0, -0.4, 0.0),
    "vy_pos_0p5": (0.0, 0.5, 0.0),
    "vy_neg_0p5": (0.0, -0.5, 0.0),
    "yaw_pos_0p3": (0.0, 0.0, 0.3),
    "yaw_neg_0p3": (0.0, 0.0, -0.3),
    "yaw_pos_0p4": (0.0, 0.0, 0.4),
    "yaw_neg_0p4": (0.0, 0.0, -0.4),
    "yaw_pos_0p5": (0.0, 0.0, 0.5),
    "yaw_neg_0p5": (0.0, 0.0, -0.5),
    "arc_pos_0p3": (0.3, 0.0, 0.3),
    "arc_neg_0p3": (0.3, 0.0, -0.3),
    "arc_pos_0p4": (0.4, 0.0, 0.4),
    "arc_neg_0p4": (0.4, 0.0, -0.4),
    "arc_pos_0p5": (0.5, 0.0, 0.5),
    "arc_neg_0p5": (0.5, 0.0, -0.5),
}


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


class OfficialObservationSerializer:
    def __init__(self, env, torch):
        self.env = env
        self.torch = torch
        self.history = np.zeros((env.num_envs, 575), dtype=np.float32)

    def _numpy(self, tensor):
        return tensor.detach().cpu().numpy().astype(np.float32, copy=False)

    def current_frame(self, previous_action: np.ndarray) -> np.ndarray:
        env = self.env
        fields = {
            "actions": previous_action,
            "base_ang_vel": self._numpy(env.base_ang_vel),
            "command_ang_vel": self._numpy(env.commands[:, 2:3]),
            "command_base_height": self._numpy(env.commands[:, 8:9]),
            "command_lin_vel": self._numpy(env.commands[:, :2]),
            "command_stand": self._numpy(env.commands[:, 4:5]),
            "command_waist_dofs": self._numpy(env.commands[:, 5:8]),
            "dof_pos": self._numpy(env.simulator.dof_pos - env.default_dof_pos),
            "dof_vel": self._numpy(env.simulator.dof_vel),
            "projected_gravity": self._numpy(env.projected_gravity),
            "ref_upper_dof_pos": self._numpy(env.ref_upper_dof_pos),
        }
        chunks = []
        for name in FIELD_ORDER:
            value = fields[name] * FIELD_SCALES[name]
            if tuple(value.shape) != (env.num_envs, FIELD_DIMS[name]):
                raise ValueError(f"official field {name} has shape {value.shape}")
            chunks.append(value)
        frame = np.concatenate(chunks, axis=-1).astype(np.float32, copy=False)
        if frame.shape != (env.num_envs, 115):
            raise ValueError(f"official single frame shape mismatch: {frame.shape}")
        self.history = np.concatenate((self.history[:, 115:], frame), axis=-1)
        return self.history.copy()


def prepare_official_observation_config(cfg) -> None:
    obs = cfg.env.config.obs
    obs_dims = {key: int(value) for item in obs.obs_dims for key, value in item.items()}
    obs.obs_dims = obs_dims
    obs_dim_dict = {name: sum(obs_dims[field.removesuffix("_raw")] for field in fields) for name, fields in obs.obs_dict.items()}
    cfg.robot.algo_obs_dim_dict = obs_dim_dict
    cfg.robot.policy_obs_dim = int(obs_dim_dict["actor_obs"])
    cfg.robot.critic_obs_dim = int(obs_dim_dict["critic_obs"])


def decode_video(path: Path, cv2) -> dict:
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    checks = []
    for index in (0, max(count // 2, 0), max(count - 1, 0)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        checks.append(bool(ok and frame is not None and frame.size))
    capture.release()
    return {"frame_count": count, "width": width, "height": height, "decode_checks": checks}


def finite_stats(array: np.ndarray) -> dict:
    return {"mean": float(np.mean(array)), "p95": float(np.percentile(array, 95)), "max": float(np.max(array))}


def evaluate(env, session, camera, torch, cv2, args, target, report_path: Path) -> dict:
    command = np.asarray(CASE_COMMANDS[args.case], dtype=np.float64)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = float(round(1.0 / float(env.dt)))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    if not writer.isOpened():
        raise RuntimeError("VIDEO_WRITER_OPEN_FAILED")
    serializer = OfficialObservationSerializer(env, torch)
    previous_action = np.zeros((env.num_envs, 29), dtype=np.float32)
    actual_rows = []
    command_rows = []
    upper_actual_rows = []
    upper_target_rows = []
    torque_rows = []
    route_rows = []
    root_height_rows = []
    termination_rows = []
    frame_means = []
    frame_vars = []
    parity_errors = []
    parity_field_max = {name: 0.0 for name in FIELD_ORDER}
    window = deque(maxlen=max(1, int(round(1.0 / float(env.dt)))))
    warm_steps = int(round(args.settle / float(env.dt)))
    total_steps = int(round(args.duration / float(env.dt)))
    non_timeout = 0
    timeout = 0
    foot_ids = [env.simulator.body_names.index("left_ankle_roll_link"), env.simulator.body_names.index("right_ankle_roll_link")]
    obs = {key: value.to("cuda:0") for key, value in env.reset_all().items()}
    with torch.inference_mode():
        for step in range(total_steps):
            frame = serializer.current_frame(previous_action)
            if not np.isfinite(frame).all():
                bad = np.argwhere(~np.isfinite(frame))
                raise ValueError(f"OFFICIAL_OBSERVATION_NONFINITE: shape={frame.shape}, first_bad={bad[:8].tolist()}")
            if "actor_obs" in obs:
                official_frame = obs["actor_obs"].detach().cpu().numpy()
                parity_errors.append(float(np.max(np.abs(frame - official_frame))))
                for history_index in range(5):
                    field_cursor = 0
                    for field_name in FIELD_ORDER:
                        field_width = FIELD_DIMS[field_name]
                        start = history_index * 115 + field_cursor
                        end = start + field_width
                        field_diff = np.max(np.abs(frame[:, start:end] - official_frame[:, start:end]))
                        parity_field_max[field_name] = max(parity_field_max[field_name], float(field_diff))
                        field_cursor += field_width
            raw_action_rows = []
            for env_id in range(env.num_envs):
                raw_action_rows.append(session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: frame[env_id:env_id + 1]})[0][0])
            raw_action = np.asarray(raw_action_rows, dtype=np.float32)
            raw_action_finite = np.isfinite(raw_action)
            if raw_action.shape != (env.num_envs, 29) or not raw_action_finite.all():
                finite_values = raw_action[raw_action_finite]
                raw_range = (float(finite_values.min()), float(finite_values.max())) if finite_values.size else None
                raise ValueError(
                    f"OFFICIAL_ONNX_RAW_ACTION_INVALID: shape={raw_action.shape}, expected={(env.num_envs, 29)}, "
                    f"finite={bool(raw_action_finite.all())}, finite_range={raw_range}, step={step}"
                )
            # Official BasePolicy stores the clipped ONNX output as last_policy_action;
            # the simulator then applies robot.control.action_scale=0.25.
            action = np.clip(raw_action, -100.0, 100.0).astype(np.float32)
            if not np.isfinite(action).all():
                raise ValueError("OFFICIAL_ONNX_POSTPROCESS_NONFINITE")
            previous_action = action.copy()

            obs, _, dones, _ = env.step({"actions": torch.as_tensor(action, device="cuda:0")})
            obs = {key: value.to("cuda:0") for key, value in obs.items()}
            try:
                env.simulator.sim.render()
            except Exception:
                pass
            try:
                camera.update(float(env.dt))
            except Exception:
                pass
            rgb = camera.data.output["rgb"][0].detach().cpu().numpy()
            if rgb.shape[-1] > 3:
                rgb = rgb[..., :3]
            bgr = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
            if bgr.shape[:2] != (360, 640):
                bgr = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
            actual = torch.cat((env.base_lin_vel[:, :2], env.base_ang_vel[:, 2:3]), dim=-1).detach().cpu().numpy()
            window.append(actual[0])
            one_second = np.mean(np.stack(window), axis=0)
            current_command = env.commands[:, :3].detach().cpu().numpy()
            route = env.official_route_rows[-1] if env.official_route_rows else {
                "requested_command": np.repeat(command[None, :], env.num_envs, axis=0).tolist(),
                "effective_command": current_command.tolist(),
                "post_callback_command": current_command.tolist(),
                "command_stand": env.commands[:, 4].detach().cpu().tolist(),
                "tapping": env.tapping_in_place.detach().cpu().tolist(),
            }
            route_rows.append({**route, "onnx_observation_command": current_command.tolist()})
            actual_rows.append(actual)
            command_rows.append(current_command)
            upper_actual_rows.append(env.simulator.dof_pos[:, env.upper_dof_indices].detach().cpu().numpy())
            upper_target_rows.append(env.ref_upper_dof_pos.detach().cpu().numpy())
            torque_rows.append(env.torques.detach().cpu().numpy())
            root_height_rows.append(env.simulator.robot_root_states[:, 2].detach().cpu().numpy())
            terminated = dones.detach().cpu().numpy().astype(bool)
            timeout_mask = env.cp1_14zp_last_timeout.detach().cpu().numpy().astype(bool) if hasattr(env, "cp1_14zp_last_timeout") else np.zeros(env.num_envs, dtype=bool)
            non_timeout += int(np.sum(terminated & ~timeout_mask))
            timeout += int(np.sum(terminated & timeout_mask))
            termination_rows.append({"step": step, "terminated": terminated.tolist(), "timeout": timeout_mask.tolist()})
            elapsed = step * float(env.dt)
            cv2.putText(bgr, "FALCON G1 | OFFICIAL ONNX | fixed upper target", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .46, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"{args.case} requested vx={command[0]:+.2f} vy={command[1]:+.2f} wz={command[2]:+.2f}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, .46, (80, 230, 255), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"actual vx={actual[0,0]:+.3f} vy={actual[0,1]:+.3f} wz={actual[0,2]:+.3f}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, .44, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(bgr, f"1s mean vx={one_second[0]:+.3f} vy={one_second[1]:+.3f} wz={one_second[2]:+.3f} t={elapsed:5.2f}s upper target fixed=true", (12, 95), cv2.FONT_HERSHEY_SIMPLEX, .38, (180, 255, 180), 1, cv2.LINE_AA)
            writer.write(bgr)
            frame_means.append(float(bgr.mean()))
            frame_vars.append(float(bgr.var()))
            if step in (0, total_steps // 2, total_steps - 1):
                cv2.imwrite(str(output.with_name(output.stem + f"_{['first', 'middle', 'last'][[0, total_steps // 2, total_steps - 1].index(step)]}.png")), bgr)
    writer.release()
    actual_arr = np.asarray(actual_rows, dtype=np.float64)
    command_arr = np.asarray(command_rows, dtype=np.float64)
    upper_actual_arr = np.asarray(upper_actual_rows, dtype=np.float64)
    upper_target_arr = np.asarray(upper_target_rows, dtype=np.float64)
    torque_arr = np.asarray(torque_rows, dtype=np.float64)
    steady = actual_arr[warm_steps:]
    steady_commands = command_arr[warm_steps:]
    steady_upper_actual = upper_actual_arr[warm_steps:]
    steady_upper_target = upper_target_arr[warm_steps:]
    error = steady - steady_commands
    upper_error = steady_upper_actual - steady_upper_target
    route_matrix = []
    for row in route_rows:
        for key in ("requested_command", "effective_command", "post_callback_command", "onnx_observation_command"):
            route_matrix.append(np.asarray(row[key], dtype=np.float64))
    route_max_abs = float(max(np.max(np.abs(item - command)) for item in route_matrix)) if route_matrix else float("inf")
    video = decode_video(output, cv2)
    upper_range = np.ptp(steady_upper_actual, axis=0) if len(steady_upper_actual) else np.full(14, np.inf)
    upper_target_range = np.ptp(steady_upper_target, axis=0) if len(steady_upper_target) else np.full(14, np.inf)
    arm_swing_detected = bool(np.max(upper_range) > 0.05)
    one_second_length = min(len(actual_arr), int(round(1.0 / float(env.dt))))
    one_second_window_mean = (
        np.mean(actual_arr[-one_second_length:], axis=(0, 1)).tolist()
        if one_second_length
        else [None, None, None]
    )
    result = {
        "status": "PASS" if not arm_swing_detected else "FAILED_UPPER_ACTUAL_SWING",
        "result_complete": True,
        "case": args.case,
        "requested_command": command.tolist(),
        "effective_command_min": np.min(command_arr, axis=(0, 1)).tolist(),
        "effective_command_max": np.max(command_arr, axis=(0, 1)).tolist(),
        "mode_min": float(np.min([v for row in route_rows for v in row["command_stand"]])) if route_rows else None,
        "mode_max": float(np.max([v for row in route_rows for v in row["command_stand"]])) if route_rows else None,
        "tapping_min": float(np.min([v for row in route_rows for v in row["tapping"]])) if route_rows else None,
        "tapping_max": float(np.max([v for row in route_rows for v in row["tapping"]])) if route_rows else None,
        "command_route": {"rows": route_rows, "max_absolute_difference": route_max_abs, "pass": route_max_abs <= 1.0e-6, "direct_yaw_heading_rewrite": False},
        "simulation_dt": float(env.sim_dt),
        "decimation": int(env.config.simulator.config.sim.control_decimation),
        "control_dt": float(env.dt),
        "duration_s": args.duration,
        "settle_s": args.settle,
        "steady_s": args.duration - args.settle,
        "steps": total_steps,
        "steady_steps": max(total_steps - warm_steps, 0),
        "actual_mean_per_env": np.mean(steady, axis=0).tolist(),
        "command_error_rmse_per_env": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
        "one_second_window_mean": one_second_window_mean,
        "upper_target": target.tolist(),
        "upper_target_max_minus_min": float(np.max(upper_target_range)),
        "upper_target_resample_count": int(getattr(env, "official_upper_target_resample_count", 0)),
        "upper_target_source": "official_fixed_ee_ik_upper_target",
        "upper_actual_joint_error_mean": np.mean(np.abs(upper_error), axis=0).tolist(),
        "upper_actual_joint_error_p95": np.percentile(np.abs(upper_error), 95, axis=0).tolist(),
        "upper_actual_joint_error_max": np.max(np.abs(upper_error), axis=0).tolist(),
        "upper_actual_joint_range": upper_range.tolist(),
        "upper_actual_position_span_max_steady": float(np.max(upper_range)),
        "upper_arm_swing_detected": arm_swing_detected,
        "observation_parity": {"max_absolute_difference": float(max(parity_errors) if parity_errors else np.inf), "field_max_absolute_difference": parity_field_max, "pass": bool(parity_errors and max(parity_errors) <= 1.0e-5)},
        "finite": bool(np.isfinite(actual_arr).all() and np.isfinite(upper_actual_arr).all() and np.isfinite(torque_arr).all()),
        "root_height_min": float(np.min(np.asarray(root_height_rows))),
        "timeout_terminations": timeout,
        "non_timeout_terminations": non_timeout,
        "termination_events": termination_rows,
        "torque_ratio_max": None,
        "inference_mode": "DETERMINISTIC_ONNX_OUTPUT",
        "training_started": False,
        "student_used": False,
        "adapter_used": False,
        "box_used": False,
        "force_used": False,
        "onnx_path": str(ONNX),
        "onnx_sha256": sha256(ONNX),
        "usd_path": str(USD),
        "usd_sha256": sha256(USD),
        "video": {**video, "path": str(output), "sha256": sha256(output), "fps": fps, "mean_pixel": float(np.mean(frame_means)), "frame_variance": float(np.mean(frame_vars))},
    }
    result["canary_gate_pass"] = bool(result["result_complete"] and result["command_route"]["pass"] and result["observation_parity"]["pass"] and result["upper_target_max_minus_min"] <= 1.0e-6 and result["upper_target_resample_count"] == 0 and result["video"]["width"] >= 640 and result["video"]["height"] >= 360 and all(result["video"]["decode_checks"]) and result["non_timeout_terminations"] == 0 and result["finite"] and not arm_swing_detected)
    atomic_json(report_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(["stand", "vx_pos_0p3"] + [name for name in CASE_COMMANDS if name not in {"stand", "vx_pos_0p3"}]), required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--settle", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--contract-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    args = parser.parse_args()
    result = {"status": "FAILED", "result_complete": False, "case": args.case, "training_started": False}
    app = None
    try:
        contract = json.loads((args.contract_root / "contract_audit.json").read_text())
        if contract.get("status") != "PASS_OFFICIAL_CONTRACT_AUDIT":
            raise RuntimeError("OFFICIAL_CONTRACT_AUDIT_NOT_PASS")
        target_payload = json.loads((args.contract_root / "upper_target_values.json").read_text())
        target = np.asarray(target_payload["values"], dtype=np.float32)
        os.environ["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
        import cp1_13r_bootstrap
        from isaaclab.app import AppLauncher
        import argparse as launch_argparse
        launch_parser = launch_argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(launch_parser)
        launch_args, _ = launch_parser.parse_known_args([])
        launch_args.num_envs = args.num_envs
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
        import falcon_g1.cp1_14zp_official_env  # noqa: F401
        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON / "humanoidverse/config")):
            cfg = hydra.compose(config_name="base", overrides=[
                "+env=decoupled_locomotion_stand_height_waist_wbc_ma_diff_force",
                "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym", "+robot=g1/g1_29dof_waist_fakehand",
                "+terrain=terrain_locomotion_plane", "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
                "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force", f"num_envs={args.num_envs}", "headless=true",
                f"robot.asset.usd_file={USD}", "env.config.resample_motion_when_training=false", "rewards.fix_upper_body=true",
                "env.config.fix_upper_body_prob=0.0", "env.config.residual_upper_body_action=true", "env.config.apply_force_in_physics_step=false", "env.config.max_force_estimation=false",
                "env.config.update_apply_force_phase=false", "env.config.random_force_prob=0.0", "env.config.zero_force_prob=[0.0,0.0,0.0]",
                "env.config.locomotion_command_resampling_time=100000.0", "env.config.max_episode_length_s=20.0",
                "domain_rand.push_robots=false", "domain_rand.randomize_base_com=false", "domain_rand.randomize_link_mass=false",
                "domain_rand.randomize_pd_gain=false", "domain_rand.randomize_friction=false", "domain_rand.randomize_base_mass=false",
                "domain_rand.randomize_torque_rfi=false", "domain_rand.randomize_rfi_lim=false", "domain_rand.randomize_ctrl_delay=false",
                "domain_rand.lower_body_ctrl_delay=false", "domain_rand.upper_body_ctrl_delay=false", "rewards.force_scale_curriculum=false",
                "obs.noise_scales.dof_pos=0.0", "obs.noise_scales.dof_vel=0.0", "checkpoint=null",
            ])
        OmegaConf.update(cfg, "simulator._target_", "falcon_g1.cp1_14z_video.CP114ZVideoIsaacSim", force_add=True)
        OmegaConf.update(cfg, "env._target_", "falcon_g1.cp1_14zp_official_env.OfficialTeacherNoForceTask", force_add=True)
        prepare_official_observation_config(cfg)
        os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        env.set_is_evaluating(command=CASE_COMMANDS[args.case])
        env.set_fixed_upper_target(np.repeat(target[None, :], args.num_envs, axis=0))
        camera = env.simulator.cp114z_camera
        try:
            camera.initialize()
        except Exception:
            pass
        camera.set_world_poses_from_view(torch.tensor([[3.0, 3.0, 1.8]], device="cuda:0"), torch.tensor([[0.0, 0.0, 0.65]], device="cuda:0"))
        session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
        if session.get_inputs()[0].shape[-1] != 575 or session.get_outputs()[0].shape[-1] != 29:
            raise RuntimeError("OFFICIAL_ONNX_IO_CONTRACT_MISMATCH")
        result = evaluate(env, session, camera, torch, cv2, args, target, args.report.resolve())
        result.update({"num_envs": args.num_envs, "onnx_sha256_expected": ONNX_SHA, "usd_sha256_expected": USD_SHA})
        atomic_json(args.report.resolve(), result)
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        atomic_json(args.report.resolve(), result)
    finally:
        if app is not None:
            try:
                app.close()
            except Exception as exc:
                result["app_close_error"] = f"{type(exc).__name__}: {exc}"
    return 0 if result.get("canary_gate_pass", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())

