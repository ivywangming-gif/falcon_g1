#!/usr/bin/env python3
"""No-training termination/advantage audit for CP1.10D height safety."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import traceback

import numpy as np
import torch

import cp1_10_worker as base


A50 = base.REPO / (
    "runs/falcon_cp1_10c_repair_20260801_094255/"
    "candidate_A_repair/checkpoints/iteration_0050.pt"
)


def quantiles(values: torch.Tensor) -> dict[str, float | int | None]:
    flat = values.detach().float().reshape(-1).cpu()
    if flat.numel() == 0:
        return {"count": 0, "p50": None, "p90": None, "p99": None}
    return {
        "count": flat.numel(),
        "p50": float(torch.quantile(flat, 0.50)),
        "p90": float(torch.quantile(flat, 0.90)),
        "p99": float(torch.quantile(flat, 0.99)),
    }


def main() -> int:
    if base.ARGS.mode != "census" or base.ARGS.num_envs != 16:
        raise ValueError("advantage audit requires --mode census --num-envs 16")
    env = None
    result = {"status": "FAIL"}
    return_code = 1
    try:
        torch.manual_seed(1710)
        env = base.create_env()
        observations, _ = env.reset(seed=1710)
        model, payload = base.build_v2_model(
            observations["critic"].shape[-1], A50, "A", env.device
        )
        model.eval()
        commands = torch.tensor(
            [
                *((0.0, 0.0, 0.0),) * 4,
                *((-0.2, 0.0, 0.0),) * 3,
                *((-0.3, 0.0, 0.0),) * 3,
                *((-0.4, 0.0, 0.0),) * 3,
                *((-0.5, 0.0, 0.0),) * 3,
            ],
            device=env.device,
        )
        modes = torch.tensor(
            [
                *([base.MOVEMENT_MODES["STAND"]] * 4),
                *([base.MOVEMENT_MODES["BACKWARD"]] * 12),
            ],
            dtype=torch.long,
            device=env.device,
        )
        env.set_fixed_commands(commands, modes)
        observations = env._get_observations()
        rows = {
            name: []
            for name in (
                "reward",
                "value",
                "next_value",
                "terminated",
                "timeout",
                "termination_reward_active",
                "pre_step_height",
            )
        }
        height_history = [deque(maxlen=25) for _ in range(env.num_envs)]
        pretermination_height_trajectories = []
        with torch.no_grad():
            for step in range(500):
                value = model.critic(observations["critic"])
                action = base.bounded_policy_mean(
                    model.actor(observations["policy_v2"]), base.ACTION_LIMIT
                )
                pre_height = env.robot.data.root_pos_w[:, 2].clone()
                for env_id, height in enumerate(pre_height.detach().cpu().tolist()):
                    height_history[env_id].append(float(height))
                next_observations, reward, terminated, timeout, _ = env.step(action)
                next_value = model.critic(next_observations["critic"])
                term_reward_active = env.latest_reward_terms["termination"] < 0.0
                for env_id in torch.nonzero(terminated, as_tuple=False).flatten().tolist():
                    pretermination_height_trajectories.append(
                        {
                            "step": step,
                            "env_id": env_id,
                            "reason": (
                                "height"
                                if bool(env.latest_height_termination[env_id])
                                else "tilt"
                            ),
                            "pre_step_height_history": list(height_history[env_id]),
                        }
                    )
                # DirectRLEnv reuses its reset buffers on every step. Clone all
                # rollout tensors so later simulator steps cannot rewrite history.
                rows["reward"].append(reward.clone())
                rows["value"].append(value.clone())
                rows["next_value"].append(next_value.clone())
                rows["terminated"].append(terminated.clone())
                rows["timeout"].append(timeout.clone())
                rows["termination_reward_active"].append(term_reward_active.clone())
                rows["pre_step_height"].append(pre_height)
                observations = next_observations

        tensors = {name: torch.stack(values) for name, values in rows.items()}
        done = tensors["terminated"] | tensors["timeout"]
        advantages, returns = base.generalized_advantage_estimate(
            tensors["reward"],
            done,
            tensors["value"],
            tensors["next_value"][-1],
            gamma=0.99,
            gae_lambda=0.95,
        )
        normalized_advantage = (advantages - advantages.mean()) / (
            advantages.std() + 1.0e-8
        )
        one_step_value_target = tensors["reward"] + 0.99 * tensors[
            "next_value"
        ] * (~done).float()
        value_loss = torch.square(tensors["value"] - returns)
        terminated_mask = tensors["terminated"]
        nonterminated_mask = ~done
        termination_alignment = torch.equal(
            tensors["termination_reward_active"], tensors["terminated"]
        )
        timeout_only = tensors["timeout"] & ~tensors["terminated"]
        timeout_reward_false = not bool(
            tensors["termination_reward_active"][timeout_only].any()
        )
        finite = all(
            torch.isfinite(value).all().item()
            for value in (
                advantages,
                returns,
                normalized_advantage,
                one_step_value_target,
                value_loss,
            )
        )
        result = {
            "status": "PASS" if finite and termination_alignment and timeout_reward_false else "FAIL",
            "training_started": False,
            "optimizer_created": False,
            "backward_called": False,
            "checkpoint": str(A50),
            "source_iteration": payload.get("iteration"),
            "control_steps": 500,
            "num_envs": env.num_envs,
            "terminated_transition_advantage": quantiles(advantages[terminated_mask]),
            "non_terminated_transition_advantage": quantiles(
                advantages[nonterminated_mask]
            ),
            "return_target": quantiles(returns),
            "value_target_one_step": quantiles(one_step_value_target),
            "value_prediction": quantiles(tensors["value"]),
            "ppo_normalized_advantage": quantiles(normalized_advantage),
            "value_loss_around_termination": quantiles(value_loss[terminated_mask]),
            "value_loss_non_terminated": quantiles(value_loss[nonterminated_mask]),
            "termination_event_count": int(terminated_mask.sum()),
            "timeout_only_event_count": int(timeout_only.sum()),
            "termination_reward_exactly_matches_non_timeout_termination": termination_alignment,
            "timeout_never_receives_termination_reward": timeout_reward_false,
            "all_finite": finite,
            "height_trajectory_before_termination": pretermination_height_trajectories,
        }
        return_code = 0 if result["status"] == "PASS" else 1
    except BaseException as error:
        traceback.print_exc()
        result.update(
            status="FAIL", error_type=type(error).__name__, error=str(error)
        )
    finally:
        if env is not None:
            env.close()
        base.atomic_json(base.ARGS.run_root / "advantage_audit.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
