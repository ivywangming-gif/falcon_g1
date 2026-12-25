#!/usr/bin/env python3
"""Residual-only PPO worker for one ten-iteration CP1.10D chunk."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch
from torch import nn

import cp1_10_worker as base
from falcon_g1.cp1_10d_residual import (
    RESIDUAL_SCALE,
    build_candidate_a_residual_repair,
    make_residual_optimizer,
    residual_checkpoint_payload,
)
from falcon_g1.cp1_10d_training import REWARD_WEIGHTS, velocity_tracking_components


def quantiles(value: torch.Tensor) -> dict[str, float]:
    flat = value.detach().float().reshape(-1)
    return {
        "p50": float(torch.quantile(flat, 0.50)),
        "p90": float(torch.quantile(flat, 0.90)),
        "p99": float(torch.quantile(flat, 0.99)),
        "max": float(flat.max()),
        "max_abs": float(flat.abs().max()),
    }


def load_model(env):
    if not base.ARGS.cp1_10d or not base.ARGS.cp1_10b:
        raise ValueError("D worker requires --cp1-10d --cp1-10b")
    if base.ARGS.cp1_10d_stage is None:
        raise ValueError("D worker requires --cp1-10d-stage")
    if base.ARGS.cp1_10i:
        if base.ARGS.num_envs not in (64, 512):
            raise ValueError("CP1.10I requires 64 or 512 environments")
        expected_env = {"SMOKE": 64, "Y1": 512, "Y2": 512}.get(base.ARGS.cp1_10i_stage)
        if expected_env != base.ARGS.num_envs:
            raise ValueError("CP1.10I stage has an invalid environment shape")
        if base.ARGS.cp1_10i_stage == "SMOKE" and base.ARGS.iterations != 2:
            raise ValueError("CP1.10I SMOKE requires exactly 2 iterations")
        if base.ARGS.cp1_10i_stage == "Y1" and base.ARGS.iterations != 2:
            raise ValueError("CP1.10I Y1 chunks require exactly 2 iterations")
        if base.ARGS.cp1_10i_stage == "Y2" and base.ARGS.iterations != 5:
            raise ValueError("CP1.10I Y2 requires exactly 5 iterations")
    else:
        if base.ARGS.num_envs != 512:
            raise ValueError("D training requires num_envs=512")
        if base.ARGS.iterations != 10:
            raise ValueError("D worker chunks are exactly 10 iterations")
    if base.ARGS.candidate != "A":
        raise ValueError("D training permits only Candidate A residual repair")
    if base.ARGS.upper_actor_lr != 0.0:
        raise ValueError("upper actor must remain frozen")
    if base.ARGS.push_probability != 0.0 or base.ARGS.force_probability != 0.0:
        raise ValueError("D primitive repair forbids pushes and external forces")
    if base.ARGS.checkpoint is None:
        raise ValueError("D training requires Candidate A iteration 0000")
    observations, _ = env.reset(seed=base.ARGS.seed)
    model, provenance = build_candidate_a_residual_repair(
        observations["critic"].shape[-1],
        base.ARGS.checkpoint,
        base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
    )
    model = model.to(env.device)
    optimizer = make_residual_optimizer(model, base.ARGS.actor_lr, base.ARGS.critic_lr)
    start_iteration = 0
    if base.ARGS.residual_checkpoint is not None:
        resume = torch.load(
            base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False
        )
        if resume.get("architecture") != model.architecture_name:
            raise ValueError("residual resume architecture mismatch")
        if resume.get("base_checkpoint_provenance") != provenance:
            raise ValueError("residual resume base provenance mismatch")
        model.actor.residual_adapter.load_state_dict(
            resume["residual_adapter"], strict=True
        )
        model.critic.load_state_dict(resume["critic"], strict=True)
        if not torch.equal(resume["log_std_frozen"], model.log_std.detach().cpu()):
            raise ValueError("frozen policy std changed in residual checkpoint")
        optimizer.load_state_dict(resume["optimizer"])
        start_iteration = int(resume["iteration"])
    if base.ARGS.cp1_10i:
        if base.ARGS.cp1_10i_stage == "SMOKE":
            expected_starts = (10,)
        elif base.ARGS.cp1_10i_stage == "Y1":
            expected_starts = (11, 13)
        else:
            expected_starts = (15,)
        if start_iteration not in expected_starts:
            raise ValueError("CP1.10I resume iteration does not match the stage contract")
        max_iteration = {"SMOKE": 12, "Y1": 15, "Y2": 20}[base.ARGS.cp1_10i_stage]
    else:
        max_iteration = 140
    if start_iteration + base.ARGS.iterations > max_iteration:
        raise ValueError("CP1.10D iteration ceiling exceeded")
    return observations, model, optimizer, provenance, start_iteration


def command_key(command: torch.Tensor) -> str:
    values = [float(value) for value in command.detach().cpu()]
    return ",".join(f"{value:+.1f}" for value in values)


def main() -> int:
    env = None
    result = {"status": "FAIL", "training_started": False}
    return_code = 1
    try:
        torch.manual_seed(base.ARGS.seed)
        env = base.create_env()
        if not env.contact_contract_passed:
            raise RuntimeError("validated contact sensor contract is required")
        obs, model, optimizer, provenance, start_iteration = load_model(env)
        result = {
            "status": "RUNNING",
            "training_started": True,
            "architecture": model.architecture_name,
            "stage": base.ARGS.cp1_10d_stage,
            "start_iteration": start_iteration,
            "iterations_completed": start_iteration,
            "base_provenance": provenance,
            "upper_actor_frozen": True,
            "official_lower_frozen": True,
            "residual_only": True,
            "global_positive_reward_fraction_hard_stop": False,
        }
        base.atomic_json(base.ARGS.run_root / "worker_status.json", result)
        hp = base.PpoHyperparameters(
            actor_lr=base.ARGS.actor_lr, critic_lr=base.ARGS.critic_lr
        )
        checkpoints = base.ARGS.run_root / "checkpoints"
        metrics_root = base.ARGS.run_root / "metrics"
        metrics_root.mkdir(parents=True, exist_ok=True)
        initial_lower_sha = base.tensor_state_sha256(model.actor.official_lower)
        initial_upper_sha = base.tensor_state_sha256(model.actor.official_upper)
        termination_history: list[int] = []
        started = time.monotonic()

        for local_iteration in range(1, base.ARGS.iterations + 1):
            global_iteration = start_iteration + local_iteration
            env.set_iteration(global_iteration)
            reward_stats = base.RewardSafetyAccumulator(REWARD_WEIGHTS)
            storage = {
                name: []
                for name in (
                    "actor",
                    "critic",
                    "action",
                    "log_prob",
                    "value",
                    "reward",
                    "done",
                    "mode",
                    "command",
                    "body_velocity",
                    "root_height",
                    "base_mean",
                    "final_mean",
                    "residual",
                )
            }
            per_command_count: defaultdict[str, int] = defaultdict(int)
            per_command_terms: defaultdict[str, defaultdict[str, float]] = defaultdict(
                lambda: defaultdict(float)
            )
            iteration_terminations = 0
            torque_saturation_count = 0
            action_clip_count = 0
            action_sample_count = 0

            for _ in range(hp.num_steps_per_env):
                with torch.no_grad():
                    final_mean, base_mean, residual = model.actor.forward_with_components(
                        obs["policy_v2"]
                    )
                    distribution = model.distribution(obs["policy_v2"])
                    sampled_action = distribution.sample()
                    action = sampled_action.clamp(base.ACTION_MIN if hasattr(base, "ACTION_MIN") else -base.ACTION_LIMIT, base.ACTION_LIMIT)
                    log_prob = distribution.log_prob(sampled_action).sum(-1)
                    value = model.critic(obs["critic"])
                env.residual_action.copy_(residual)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated | truncated
                body_velocity = torch.stack(
                    (
                        env.robot.data.root_lin_vel_b[:, 0],
                        env.robot.data.root_lin_vel_b[:, 1],
                        env.robot.data.root_ang_vel_b[:, 2],
                    ),
                    dim=-1,
                )
                values = {
                    "actor": obs["policy_v2"],
                    "critic": obs["critic"],
                    "action": sampled_action,
                    "log_prob": log_prob,
                    "value": value,
                    "reward": reward,
                    "done": done,
                    "mode": env.command_mode.clone(),
                    "command": env.command.clone(),
                    "body_velocity": body_velocity,
                    "root_height": env.robot.data.root_pos_w[:, 2].clone(),
                    "base_mean": base_mean,
                    "final_mean": final_mean,
                    "residual": residual,
                }
                for name, value_tensor in values.items():
                    storage[name].append(value_tensor)
                reward_stats.update(env.latest_reward_terms, env.latest_reward_active)
                for unique_command in torch.unique(env.command, dim=0):
                    mask = torch.all(torch.isclose(env.command, unique_command), dim=-1)
                    key = command_key(unique_command)
                    count = int(mask.sum())
                    per_command_count[key] += count
                    for name, term in env.latest_reward_terms.items():
                        per_command_terms[key][name] += float(term[mask].sum())
                iteration_terminations += int(terminated.sum())
                action_clip_count += int((sampled_action.abs() >= base.ACTION_LIMIT).sum())
                torque = env.robot.data.applied_torque[:, env.to_official].abs() / env.effort_official
                torque_saturation_count += int((torque >= 1.0).sum())
                action_sample_count += action.numel()
                obs = next_obs

            tensors = {name: torch.stack(value) for name, value in storage.items()}
            finite_rollout = base.finite_observations(obs) and all(
                torch.isfinite(tensors[name]).all()
                for name in ("reward", "value", "action", "root_height", "residual")
            )
            if not finite_rollout:
                result.update(status="EARLY_STOPPED", early_stop_reason="NONFINITE_TENSOR")
                break
            with torch.no_grad():
                next_value = model.critic(obs["critic"])
            advantages, returns = base.generalized_advantage_estimate(
                tensors["reward"],
                tensors["done"],
                tensors["value"],
                next_value,
                hp.gamma,
                hp.gae_lambda,
            )
            critic_explained_variance = base.explained_variance(tensors["value"], returns)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
            flat = {
                key: value.reshape((-1,) + value.shape[2:])
                for key, value in tensors.items()
            }
            flat_advantage = advantages.flatten()
            flat_return = returns.flatten()
            total = flat_advantage.numel()
            mini_batch = max(1, total // hp.num_mini_batches)
            summaries = []
            stop_update = False
            for epoch in range(hp.num_learning_epochs):
                for indices in torch.randperm(total, device=env.device).split(mini_batch):
                    distribution = model.distribution(flat["actor"][indices])
                    new_log_prob = distribution.log_prob(flat["action"][indices]).sum(-1)
                    ratio = torch.exp(new_log_prob - flat["log_prob"][indices])
                    surrogate = torch.minimum(
                        ratio * flat_advantage[indices],
                        ratio.clamp(1.0 - hp.clip_param, 1.0 + hp.clip_param)
                        * flat_advantage[indices],
                    )
                    value = model.critic(flat["critic"][indices])
                    value_loss = torch.square(value - flat_return[indices]).mean()
                    prediction = model.actor(flat["actor"][indices])
                    mirrored_observation = base.mirror_lower_v2_observation(
                        flat["actor"][indices]
                    )
                    mirrored_prediction = model.actor(mirrored_observation)
                    mirrored_target = base.mirror_action(prediction).detach()
                    symmetry_loss = torch.square(
                        mirrored_prediction - mirrored_target
                    ).mean()
                    entropy = distribution.entropy().sum(-1).mean()
                    loss = (
                        -surrogate.mean()
                        + hp.value_coef * value_loss
                        - hp.entropy_coef * entropy
                        + 0.05 * symmetry_loss
                    )
                    approximate_kl = float(
                        (flat["log_prob"][indices] - new_log_prob).mean().abs()
                    )
                    clip_fraction = base.ppo_clip_fraction(ratio, hp.clip_param)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimized_parameters = [
                        parameter
                        for group in optimizer.param_groups
                        for parameter in group["params"]
                    ]
                    nn.utils.clip_grad_norm_(optimized_parameters, hp.max_grad_norm)
                    optimizer.step()
                    summaries.append(
                        (
                            float(loss),
                            float(value_loss),
                            float(entropy),
                            approximate_kl,
                            float(symmetry_loss),
                            clip_fraction,
                        )
                    )
                    if base.kl_early_stop(approximate_kl, base.ARGS.desired_kl):
                        stop_update = True
                        break
                if stop_update:
                    break
            means = np.asarray(summaries, dtype=np.float64).mean(axis=0)
            termination_history.append(iteration_terminations)
            worsening = (
                len(termination_history) >= 3
                and termination_history[-3] < termination_history[-2] < termination_history[-1]
            )
            linear_tracking, yaw_tracking = velocity_tracking_components(
                tensors["command"], tensors["body_velocity"]
            )
            stand = tensors["mode"] == base.MOVEMENT_MODES["STAND"]
            linear_command = torch.linalg.vector_norm(tensors["command"][..., :2], dim=-1) > 0
            yaw_command = tensors["command"][..., 2].abs() > 0
            arc = linear_command & yaw_command
            mode_diagnostics = {
                "stand": {
                    "sample_count": int(stand.sum()),
                    "stand_zero_velocity_linear_tracking_mean": float(linear_tracking[stand].mean()) if stand.any() else None,
                    "stand_zero_velocity_yaw_tracking_mean": float(yaw_tracking[stand].mean()) if stand.any() else None,
                    "root_height_mean": float(tensors["root_height"][stand].mean()) if stand.any() else None,
                },
                "vx_vy": {
                    "sample_count": int((linear_command & ~yaw_command).sum()),
                    "linear_tracking_mean": float(linear_tracking[linear_command & ~yaw_command].mean()) if (linear_command & ~yaw_command).any() else None,
                },
                "yaw": {
                    "sample_count": int((yaw_command & ~linear_command).sum()),
                    "yaw_tracking_mean": float(yaw_tracking[yaw_command & ~linear_command].mean()) if (yaw_command & ~linear_command).any() else None,
                },
                "arc": {
                    "sample_count": int(arc.sum()),
                    "linear_tracking_mean": float(linear_tracking[arc].mean()) if arc.any() else None,
                    "yaw_tracking_mean": float(yaw_tracking[arc].mean()) if arc.any() else None,
                },
            }
            reward_summary = reward_stats.summary()
            positive = {
                name: max(float(row["signed_contribution"]), 0.0)
                for name, row in reward_summary.items()
            }
            positive_total = sum(positive.values())
            contribution_fractions = {
                name: value / positive_total if positive_total else 0.0
                for name, value in positive.items()
            }
            i10i_yaw_mask = tensors["command"][..., 2].abs() == 0.1
            i10i_yaw_utilization = (
                tensors["body_velocity"][..., 2]
                * tensors["command"][..., 2].sign()
                / 0.1
            )
            i10i_stand_mask = tensors["mode"] == base.MOVEMENT_MODES["STAND"]
            i10i_stand_speed = (
                float(torch.linalg.vector_norm(tensors["body_velocity"][..., :2], dim=-1)[i10i_stand_mask].mean())
                if i10i_stand_mask.any()
                else 0.0
            )
            i10i_yaw_util_max_abs = (
                float(i10i_yaw_utilization[i10i_yaw_mask].abs().max())
                if i10i_yaw_mask.any()
                else 0.0
            )

            per_command = {
                key: {
                    "sample_count": per_command_count[key],
                    "reward_term_means": {
                        name: value / per_command_count[key]
                        for name, value in sorted(per_command_terms[key].items())
                    },
                }
                for key in sorted(per_command_count)
            }
            lower_sha = base.tensor_state_sha256(model.actor.official_lower)
            upper_sha = base.tensor_state_sha256(model.actor.official_upper)
            frozen_ok = lower_sha == initial_lower_sha and upper_sha == initial_upper_sha
            official_delta = tensors["final_mean"] - tensors["base_mean"]
            fixed_std = model.log_std.exp().clamp(max=0.30)
            kl_to_official = torch.sum(
                torch.square(official_delta) / (2.0 * torch.square(fixed_std)), dim=-1
            )
            metric = {
                "iteration": global_iteration,
                "stage": base.ARGS.cp1_10d_stage,
                "mean_reward": float(tensors["reward"].mean()),
                "loss": float(means[0]),
                "critic_loss": float(means[1]),
                "entropy": float(means[2]),
                "kl_to_previous_policy": float(means[3]),
                "desired_kl": base.ARGS.desired_kl,
                "kl_early_stop_triggered": stop_update,
                "symmetry_loss": float(means[4]),
                "ppo_clip_fraction": float(means[5]),
                "critic_explained_variance": critic_explained_variance,
                "termination_events": iteration_terminations,
                "termination_history_in_chunk": list(termination_history),
                "termination_consecutively_worsening": worsening,
                "action_clip_fraction": action_clip_count / max(action_sample_count, 1),
                "torque_saturation_fraction": torque_saturation_count / max(action_sample_count, 1),
                "kl_to_frozen_official_policy": float(kl_to_official.mean()),
                "action_mse_to_frozen_official_policy": float(torch.square(official_delta).mean()),
                "residual_action": quantiles(tensors["residual"].abs()),
                "official_action": quantiles(tensors["base_mean"].abs()),
                "final_action": quantiles(tensors["final_mean"].abs()),
                "root_height": quantiles(tensors["root_height"]),
                "per_command": per_command,
                "per_command_sample_count_total": sum(per_command_count.values()),
                "mode_conditioned_reward_diagnostics": mode_diagnostics,
                "reward_terms": reward_summary,
                "positive_reward_contribution_fraction_record_only": contribution_fractions,
                "global_positive_reward_fraction_hard_stop": False,
                "official_lower_sha256": lower_sha,
                "upper_actor_sha256": upper_sha,
                "frozen_actor_contract": frozen_ok,
                "residual_scale": RESIDUAL_SCALE,
                "wall_time_s": time.monotonic() - started,
                "cp1_10i_safety": {
                    "yaw_0_1_utilization_max_abs": i10i_yaw_util_max_abs,
                    "stand_horizontal_speed": i10i_stand_speed,
                    "dominant_positive_reward_term": max(contribution_fractions, key=contribution_fractions.get)
                    if contribution_fractions else None,
                    "dominant_positive_reward_fraction": max(contribution_fractions.values())
                    if contribution_fractions else 0.0,
                    "termination_consecutively_worsening": worsening,
                    "all_finite": True,
                    "hard_stop": bool(
                        base.ARGS.cp1_10i
                        and (
                            i10i_yaw_util_max_abs > 2.0
                            or i10i_stand_speed > 0.1
                            or (max(contribution_fractions.values()) if contribution_fractions else 0.0) > 0.5
                        )
                    ),
                },
            }
            scalar_values = [
                value
                for value in metric.values()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ]
            if not all(math.isfinite(float(value)) for value in scalar_values):
                result.update(status="EARLY_STOPPED", early_stop_reason="NONFINITE_METRIC")
                break
            if not frozen_ok:
                result.update(status="EARLY_STOPPED", early_stop_reason="FROZEN_ACTOR_CHANGED")
                break
            metrics_path = metrics_root / f"iteration_{global_iteration:04d}.json"
            base.atomic_json(metrics_path, metric)
            checkpoint = checkpoints / f"iteration_{global_iteration:04d}.pt"
            payload = residual_checkpoint_payload(
                model, optimizer, global_iteration, provenance, metric
            )
            payload.update(
                normalization="FROZEN_OFFICIAL_OBSERVATION_SCALES",
                git_sha=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True
                ).strip(),
                isaac_lab_sha=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=base.REPO / "third_party/IsaacLab",
                    text=True,
                ).strip(),
            )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, checkpoint)
            result.update(
                status="RUNNING",
                iterations_completed=global_iteration,
                latest_metrics=metric,
                latest_checkpoint=str(checkpoint),
            )
            base.atomic_json(base.ARGS.run_root / "worker_status.json", result)
            if base.ARGS.cp1_10i and metric["cp1_10i_safety"]["hard_stop"]:
                reason = (
                    "YAW_0_1_UTILIZATION_GT_2"
                    if i10i_yaw_util_max_abs > 2.0
                    else "STAND_HORIZONTAL_SPEED_GT_0_1"
                    if i10i_stand_speed > 0.1
                    else "POSITIVE_REWARD_TERM_GT_50_PERCENT"
                )
                result.update(status="EARLY_STOPPED", early_stop_reason=reason)
                break
            if worsening:
                result.update(
                    status="EARLY_STOPPED",
                    early_stop_reason="TERMINATION_CONSECUTIVELY_WORSENING",
                )
                break
            if metric["residual_action"]["max_abs"] > RESIDUAL_SCALE + 1.0e-6:
                result.update(status="EARLY_STOPPED", early_stop_reason="RESIDUAL_CAP_BREACH")
                break
            if metric["action_clip_fraction"] >= 0.03:
                result.update(status="EARLY_STOPPED", early_stop_reason="ACTION_CLIP_FRACTION")
                break
            if metric["torque_saturation_fraction"] >= 0.05:
                result.update(status="EARLY_STOPPED", early_stop_reason="TORQUE_SATURATION_FRACTION")
                break

        expected_end = start_iteration + base.ARGS.iterations
        if result.get("iterations_completed") == expected_end:
            result.update(status="COMPLETE", early_stop_reason=None)
            return_code = 0
        result["wall_time_s"] = time.monotonic() - started
    except BaseException as error:
        traceback.print_exc()
        result.update(
            status="FAIL",
            error_type=type(error).__name__,
            error=str(error),
        )
    finally:
        base.atomic_json(base.ARGS.run_root / "worker_status.json", result)
        if env is not None:
            env.close()
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
