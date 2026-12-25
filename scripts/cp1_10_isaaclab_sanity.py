#!/usr/bin/env python3
"""Evaluate the pinned official Isaac Lab G1 flat policy as a CP1.10 physics sanity."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
RSL_SCRIPTS = REPO / "third_party/IsaacLab/scripts/reinforcement_learning/rsl_rl"
sys.path.insert(0, str(RSL_SCRIPTS))

from isaaclab.app import AppLauncher
import cli_args

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-G1-v0")
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--run-root", type=Path, required=True)
parser.add_argument("--seed", type=int, default=1910)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
ARGS, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(ARGS).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
import isaaclab_tasks
from isaaclab_tasks.utils.hydra import hydra_task_config


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@hydra_task_config(ARGS.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg) -> None:
    env_cfg.scene.num_envs = ARGS.num_envs
    env_cfg.seed = ARGS.seed
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.heading_command = False
    agent_cfg.seed = ARGS.seed

    gym_env = gym.make(ARGS.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(ARGS.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    command_term = env.unwrapped.command_manager.get_term("base_velocity")
    robot = env.unwrapped.scene["robot"]
    contact = env.unwrapped.scene["contact_forces"]
    foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
    foot_indices = [contact.body_names.index(name) for name in foot_names]

    cases = [
        ("forward_050", (0.5, 0.0, 0.0)),
        ("yaw_left_025", (0.0, 0.0, 0.25)),
        ("yaw_right_025", (0.0, 0.0, -0.25)),
    ]
    rows = []
    for name, command in cases:
        env.reset()
        fixed = torch.tensor(command, device=env.unwrapped.device).expand(ARGS.num_envs, -1)
        command_term.is_standing_env.fill_(False)
        command_term.is_heading_env.fill_(False)
        initial_position = robot.data.root_pos_w.clone()
        initial_heading = robot.data.heading_w.clone()
        velocities = []
        contacts = []
        fall_count = 0
        with torch.no_grad():
            for _ in range(ARGS.steps):
                command_term.vel_command_b[:] = fixed
                obs = env.get_observations()
                action = policy(obs)
                _, _, dones, _ = env.step(action)
                command_term.vel_command_b[:] = fixed
                velocities.append(
                    torch.stack(
                        (
                            robot.data.root_lin_vel_b[:, 0],
                            robot.data.root_lin_vel_b[:, 1],
                            robot.data.root_ang_vel_b[:, 2],
                        ),
                        dim=-1,
                    ).detach().cpu()
                )
                forces = contact.data.net_forces_w[:, foot_indices]
                contacts.append(
                    (torch.linalg.vector_norm(forces, dim=-1) > 5.0).detach().cpu()
                )
                fall_count += int(dones.sum())
        velocity = torch.stack(velocities)
        foot_contact = torch.stack(contacts)
        mean_velocity = velocity.mean(dim=(0, 1))
        displacement = robot.data.root_pos_w - initial_position
        heading_change = torch.atan2(
            torch.sin(robot.data.heading_w - initial_heading),
            torch.cos(robot.data.heading_w - initial_heading),
        )
        if command[0]:
            utilization = float(mean_velocity[0] / command[0])
            correct_direction = float(mean_velocity[0]) * command[0] > 0.0
        else:
            utilization = float(mean_velocity[2] / command[2])
            correct_direction = float(mean_velocity[2]) * command[2] > 0.0
        rows.append(
            {
                "case": name,
                "command": list(command),
                "signed_mean_vx": float(mean_velocity[0]),
                "signed_mean_vy": float(mean_velocity[1]),
                "signed_mean_yaw_rate": float(mean_velocity[2]),
                "command_utilization": utilization,
                "mean_net_displacement_m": float(torch.linalg.vector_norm(displacement[:, :2], dim=-1).mean()),
                "mean_final_yaw_change": float(heading_change.mean()),
                "fall_count": fall_count,
                "correct_direction": bool(correct_direction),
                "left_contact_ratio": float(foot_contact[..., 0].float().mean()),
                "right_contact_ratio": float(foot_contact[..., 1].float().mean()),
                "contact_force_nonzero": bool(foot_contact.any()),
            }
        )

    forward = rows[0]
    yaw_rows = rows[1:]
    pass_gate = (
        forward["command_utilization"] >= 0.60
        and forward["mean_net_displacement_m"] >= 0.60 * 0.5 * ARGS.steps * env.unwrapped.step_dt
        and all(row["command_utilization"] >= 0.60 for row in yaw_rows)
        and all(row["correct_direction"] for row in rows)
        and all(row["fall_count"] == 0 for row in rows)
        and all(row["contact_force_nonzero"] for row in rows)
    )
    report = {
        "status": "PASS" if pass_gate else "FAIL",
        "PHYSICS_OR_ASSET_STACK_STATUS": "PASS" if pass_gate else "FAIL",
        "task": ARGS.task,
        "checkpoint": str(ARGS.checkpoint),
        "num_envs": ARGS.num_envs,
        "steps": ARGS.steps,
        "duration_s": ARGS.steps * env.unwrapped.step_dt,
        "contact_sensor_body_names": list(contact.body_names),
        "foot_contact_sensor_indices": dict(zip(foot_names, foot_indices)),
        "rows": rows,
    }
    atomic_json(ARGS.run_root / "isaaclab_g1_sanity.json", report)
    env.close()
    if not pass_gate:
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
