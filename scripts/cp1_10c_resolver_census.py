#!/usr/bin/env python3
"""Run the official Isaac Lab resolver checkpoint through the CP1.10A command harness."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import sys
from types import MethodType

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RSL_SCRIPTS = REPO / "third_party/IsaacLab/scripts/reinforcement_learning/rsl_rl"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(RSL_SCRIPTS))

from isaaclab.app import AppLauncher
import cli_args

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-G1-v0")
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=250)
parser.add_argument("--run-root", type=Path, required=True)
parser.add_argument("--seed", type=int, default=1710)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
ARGS, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(ARGS).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from falcon_g1.cp1_10a_harness import (
    COMMAND_TOLERANCE,
    FixedVelocityCommandInjector,
    TerminationMetrics,
    actor_command_slice,
    command_triplet_error,
)
from falcon_g1.cp1_10c_census import CENSUS_CASES, classify_census_row
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def tensor_policy(observations) -> torch.Tensor:
    if isinstance(observations, Mapping):
        return observations["policy"]
    return observations["policy"]


class PhysicsTelemetry:
    """Capture official task tensors after every 0.005 second scene update."""

    def __init__(self, bare_env, foot_indices: list[int]) -> None:
        self.env = bare_env
        self.robot = bare_env.scene["robot"]
        self.contact = bare_env.scene["contact_forces"]
        self.command_manager = bare_env.command_manager
        self.foot_indices = foot_indices
        self.enabled = False
        self.context: dict[str, torch.Tensor] = {}
        self.records: dict[str, list[np.ndarray]] = {}

    def install(self) -> None:
        original_update = self.env.scene.update
        recorder = self

        def update_and_capture(_scene, dt: float):
            result = original_update(dt)
            if recorder.enabled:
                recorder.capture()
            return result

        self.env.scene.update = MethodType(update_and_capture, self.env.scene)

    def begin(self) -> None:
        self.records = {}
        self.enabled = True

    def end(self) -> dict[str, np.ndarray]:
        self.enabled = False
        return {name: np.stack(values) for name, values in self.records.items()}

    def set_context(self, **values: torch.Tensor) -> None:
        self.context = {name: value.detach().clone() for name, value in values.items()}

    def append(self, name: str, value) -> None:
        array = to_numpy(value) if isinstance(value, torch.Tensor) else np.asarray(value)
        self.records.setdefault(name, []).append(array.copy())

    def capture(self) -> None:
        for name, value in self.context.items():
            self.append(name, value)
        self.append("command_manager_actual_command", self.command_manager.get_command("base_velocity"))
        self.append("root_lin_vel_b", self.robot.data.root_lin_vel_b)
        self.append("root_ang_vel_b", self.robot.data.root_ang_vel_b)
        self.append("root_pos_w", self.robot.data.root_pos_w)
        self.append("heading_w", self.robot.data.heading_w)
        self.append("foot_net_forces_w", self.contact.data.net_forces_w[:, self.foot_indices])
        self.append("applied_torque", self.robot.data.applied_torque)


def sign(value: float, tolerance: float = 1.0e-6) -> int:
    return 1 if value > tolerance else -1 if value < -tolerance else 0


def summarize(
    name: str,
    desired: tuple[float, float, float],
    duration_s: float,
    telemetry: dict[str, np.ndarray],
    termination: TerminationMetrics,
    effort_limits: np.ndarray,
    action_limit: float,
    telemetry_path: Path,
) -> dict:
    command = np.asarray(desired, dtype=np.float64)
    body_linear = np.asarray(telemetry["root_lin_vel_b"], dtype=np.float64)
    yaw_rate = np.asarray(telemetry["root_ang_vel_b"], dtype=np.float64)[..., 2]
    mean_vx = float(body_linear[..., 0].mean())
    mean_vy = float(body_linear[..., 1].mean())
    mean_wz = float(yaw_rate.mean())
    magnitude = float(np.linalg.norm(command[:2]))
    if magnitude > 0.0:
        direction = command[:2] / magnitude
        cross_direction = np.array((-direction[1], direction[0]))
        along = np.sum(body_linear[..., :2] * direction, axis=-1)
        cross = np.sum(body_linear[..., :2] * cross_direction, axis=-1)
        utilization = float(along.mean() / magnitude)
        along_rmse = float(np.sqrt(np.mean(np.square(along - magnitude))))
        cross_rmse = float(np.sqrt(np.mean(np.square(cross))))
    else:
        utilization = float(mean_wz / command[2]) if command[2] else None
        along_rmse = (
            float(np.sqrt(np.mean(np.square(yaw_rate - command[2]))))
            if command[2]
            else float(np.sqrt(np.mean(np.square(body_linear[..., :2]))))
        )
        cross_rmse = float(np.sqrt(np.mean(np.square(body_linear[..., :2]))))
    requested = telemetry["requested_command"]
    views = {
        "command_manager_actual_command": telemetry["command_manager_actual_command"],
        "actor_command_observation": telemetry["actor_command_observation"],
        "reward_command": telemetry["reward_command"],
    }
    errors = {key: float(np.max(np.abs(requested - value))) for key, value in views.items()}
    world_position = np.asarray(telemetry["root_pos_w"], dtype=np.float64)
    displacement = world_position[-1, :, :2] - world_position[0, :, :2]
    displacement_error = displacement - command[:2] * duration_s
    heading = np.unwrap(np.asarray(telemetry["heading_w"], dtype=np.float64), axis=0)
    yaw_error = heading[-1] - heading[0] - command[2] * duration_s
    contact = np.linalg.norm(telemetry["foot_net_forces_w"], axis=-1) > 5.0
    transitions = np.diff(contact.astype(np.int8), axis=0)
    actions = np.asarray(telemetry["policy_action"], dtype=np.float64)
    torque = np.asarray(telemetry["applied_torque"], dtype=np.float64)
    termination_summary = termination.summary(duration_s)
    row = {
        "case": name,
        "duration_s": duration_s,
        "requested_command": list(desired),
        "actual_command": views["command_manager_actual_command"].mean(axis=(0, 1)).tolist(),
        "actor_command": views["actor_command_observation"].mean(axis=(0, 1)).tolist(),
        "reward_command": views["reward_command"].mean(axis=(0, 1)).tolist(),
        "command_harness_errors": errors,
        "command_harness_max_abs_error": max(errors.values()),
        "command_equality": max(errors.values()) <= COMMAND_TOLERANCE,
        "mean_body_vx": mean_vx,
        "mean_body_vy": mean_vy,
        "mean_body_wz": mean_wz,
        "mean_yaw_rate": mean_wz,
        "along_axis_rmse": along_rmse,
        "along_axis_utilization": utilization,
        "yaw_utilization": float(mean_wz / command[2]) if command[2] else None,
        "response_sign": {"vx": sign(mean_vx), "vy": sign(mean_vy), "wz": sign(mean_wz)},
        "requested_sign": {"vx": sign(command[0]), "vy": sign(command[1]), "wz": sign(command[2])},
        "cross_axis_rmse": cross_rmse,
        "integrated_x_error_m": float(displacement_error[:, 0].mean()),
        "integrated_y_error_m": float(displacement_error[:, 1].mean()),
        "integrated_yaw_error_rad": float(yaw_error.mean()),
        "termination_events": termination_summary["termination_event_count"],
        "unique_failed_envs": termination_summary["unique_envs_terminated"],
        "termination_event_count": termination_summary["termination_event_count"],
        "unique_env_failure_count": termination_summary["unique_envs_terminated"],
        "contact_ratio": {"left": float(contact[..., 0].mean()), "right": float(contact[..., 1].mean())},
        "contact_transition_events": int(np.count_nonzero(transitions)),
        "liftoff_events": {
            "left": int(np.count_nonzero(transitions[..., 0] == -1)),
            "right": int(np.count_nonzero(transitions[..., 1] == -1)),
        },
        "action_clip_fraction": float(np.mean(np.abs(actions) >= action_limit)),
        "torque_saturation_fraction": float(np.mean(np.abs(torque) >= effort_limits[None, None, :])),
        "all_finite": all(np.isfinite(value).all() for value in telemetry.values()),
        "telemetry_path": str(telemetry_path),
        **termination_summary,
    }
    row["screening_classification"] = classify_census_row(row)
    return row


@hydra_task_config(ARGS.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg) -> None:
    if ARGS.num_envs != 16 or ARGS.steps != 250:
        raise ValueError("CP1.10C resolver census requires 16 envs and 250 screening steps")
    env_cfg.scene.num_envs = ARGS.num_envs
    env_cfg.seed = ARGS.seed
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.debug_vis = False
    agent_cfg.seed = ARGS.seed
    gym_env = gym.make(ARGS.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(ARGS.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    bare = env.unwrapped
    injector = FixedVelocityCommandInjector(bare.command_manager.get_term("base_velocity"))
    injector.install()
    command_slice = actor_command_slice(bare.observation_manager)
    contact = bare.scene["contact_forces"]
    foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
    foot_indices = [contact.body_names.index(name) for name in foot_names]
    physics = PhysicsTelemetry(bare, foot_indices)
    physics.install()
    action_limit = math.inf if agent_cfg.clip_actions is None else float(agent_cfg.clip_actions)
    effort_limits = to_numpy(bare.scene["robot"].data.joint_effort_limits[0])
    rows = []
    try:
        for case_index, (name, command, _mode) in enumerate(CENSUS_CASES):
            durations = [("5s", ARGS.steps)]
            five_second = None
            for duration_label, control_steps in durations:
                injector.set(command)
                env.reset()
                injector.write()
                metrics = TerminationMetrics(ARGS.num_envs, bare.step_dt)
                physics.begin()
                with torch.no_grad():
                    for _ in range(control_steps):
                        injector.write()
                        observations = env.get_observations()
                        actor_observation = tensor_policy(observations)
                        actual = bare.command_manager.get_command("base_velocity").clone()
                        actor_command = actor_observation[:, command_slice].clone()
                        requested = injector.fixed_command.clone()
                        reward_command = actual.clone()
                        if command_triplet_error(requested, actual, actor_command, reward_command) > COMMAND_TOLERANCE:
                            raise RuntimeError(f"command injection failed for {name}")
                        action = policy(observations)
                        physics.set_context(
                            requested_command=requested,
                            actor_command_observation=actor_command,
                            reward_command=reward_command,
                            policy_action=action,
                        )
                        _, _, dones, _ = env.step(action)
                        reasons = {
                            term_name: to_numpy(bare.termination_manager.get_term(term_name))
                            for term_name in bare.termination_manager.active_terms
                        }
                        metrics.update(to_numpy(dones).astype(bool), reasons)
                telemetry = physics.end()
                path = ARGS.run_root / "telemetry" / duration_label / f"{name}_200hz.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **telemetry)
                five_second = summarize(
                    name, command, control_steps * bare.step_dt, telemetry, metrics,
                    effort_limits, action_limit, path,
                )
            ten_second = None
            if five_second["screening_classification"] in {"PASS", "BORDERLINE"}:
                injector.set(command)
                env.reset()
                injector.write()
                metrics = TerminationMetrics(ARGS.num_envs, bare.step_dt)
                physics.begin()
                with torch.no_grad():
                    for _ in range(500):
                        injector.write()
                        observations = env.get_observations()
                        actor_observation = tensor_policy(observations)
                        actual = bare.command_manager.get_command("base_velocity").clone()
                        actor_command = actor_observation[:, command_slice].clone()
                        requested = injector.fixed_command.clone()
                        action = policy(observations)
                        physics.set_context(
                            requested_command=requested,
                            actor_command_observation=actor_command,
                            reward_command=actual,
                            policy_action=action,
                        )
                        _, _, dones, _ = env.step(action)
                        reasons = {
                            term_name: to_numpy(bare.termination_manager.get_term(term_name))
                            for term_name in bare.termination_manager.active_terms
                        }
                        metrics.update(to_numpy(dones).astype(bool), reasons)
                telemetry = physics.end()
                path = ARGS.run_root / "telemetry/10s" / f"{name}_200hz.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **telemetry)
                ten_second = summarize(
                    name, command, 10.0, telemetry, metrics, effort_limits, action_limit, path,
                )
            rows.append(
                {
                    "case": name,
                    "command": list(command),
                    "five_second": five_second,
                    "ten_second": ten_second,
                    "confirmation_run": ten_second is not None,
                }
            )
        report = {
            "status": "PASS_CENSUS_COMPLETED",
            "source": {
                "policy": "official_isaaclab_resolver_checkpoint",
                "path": str(ARGS.checkpoint),
                "source_iteration": 1499,
            },
            "num_envs": ARGS.num_envs,
            "seed": ARGS.seed,
            "case_count": len(rows),
            "five_second_case_count": len(rows),
            "ten_second_confirmation_count": sum(row["confirmation_run"] for row in rows),
            "command_harness_status": "PASS" if all(
                row["five_second"]["command_equality"]
                and (row["ten_second"] is None or row["ten_second"]["command_equality"])
                for row in rows
            ) else "FAIL",
            "rows": rows,
            "normal_close": True,
        }
        atomic_json(ARGS.run_root / "census.json", report)
    finally:
        physics.enabled = False
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
