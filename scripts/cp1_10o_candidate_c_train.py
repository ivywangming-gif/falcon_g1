#!/usr/bin/env python3
"""Candidate C command-gated pure-yaw training worker.

This worker performs one startup settle followed by a bounded number of PPO
updates.  It never resumes the old shared-residual training stream.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np


def _parse_wrapper_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--max-updates", type=int, required=True)
    parser.add_argument("--save-at", default="2,4")
    parser.add_argument("--smoke", action="store_true")
    wrapper, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return wrapper


WRAPPER = _parse_wrapper_args()

import cp1_10_worker as base  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair  # noqa: E402
from falcon_g1.cp1_10o_candidate_c import (  # noqa: E402
    CandidateCActorCritic,
    make_candidate_c_optimizer,
    pure_yaw_mask,
    state_dict_sha256,
)


I11_SHA = "2452137ef50dd447f4fb9c4421a0b3e47981a4e63767954658d84bb009a48834"
ACTION_LIMIT = 5.0
NUM_COMMANDS = 4


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def balanced_commands(num_envs: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if num_envs % NUM_COMMANDS:
        raise ValueError("num_envs must be divisible by four")
    values = ([0.0, 0.0, 0.1] * (num_envs // NUM_COMMANDS)
              + [0.0, 0.0, -0.1] * (num_envs // NUM_COMMANDS)
              + [0.0, 0.0, 0.2] * (num_envs // NUM_COMMANDS)
              + [0.0, 0.0, -0.2] * (num_envs // NUM_COMMANDS))
    command = torch.tensor(values, dtype=torch.float32, device="cuda:0").reshape(num_envs, 3)
    if offset:
        command = torch.roll(command, shifts=offset % num_envs, dims=0)
    modes = torch.full((num_envs,), base.MOVEMENT_MODES["PURE_YAW"], dtype=torch.long, device=command.device)
    return command, modes


def configure_fixed(env, command: torch.Tensor, modes: torch.Tensor) -> None:
    env.freeze_commands = True
    env.fixed_commands = command.detach().clone()
    env.fixed_modes = modes.detach().clone()
    env.fixed_push = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.target_command[:] = command
    env.command_mode[:] = modes
    env.push_ready.zero_()
    env.command_hold[:] = env.max_episode_length + 1
    env.force_target.zero_()
    env.force_elapsed.zero_()


def configure_stand_before_reset(env) -> tuple[torch.Tensor, torch.Tensor]:
    command = torch.zeros(env.num_envs, 3, device=env.device)
    modes = torch.full((env.num_envs,), base.MOVEMENT_MODES["STAND"], dtype=torch.long, device=env.device)
    env.set_fixed_commands(command, modes)
    return command, modes


def optimizer_step_summary(optimizer: torch.optim.Optimizer) -> dict[str, int]:
    result = {}
    for group in optimizer.param_groups:
        values = []
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            step = state.get("step", 0)
            if torch.is_tensor(step):
                step = step.item()
            values.append(int(step))
        result[str(group.get("name", "unnamed"))] = max(values, default=0)
    return result


def transfer_i11_critic_state(optimizer, i11_payload: dict, model: CandidateCActorCritic) -> None:
    groups = {group.get("name"): group for group in i11_payload.get("optimizer", {}).get("param_groups", [])}
    old_group = groups.get("critic")
    if old_group is None:
        raise ValueError("I11 optimizer has no critic group")
    old_state = i11_payload["optimizer"].get("state", {})
    new_parameters = list(model.critic.parameters())
    if len(new_parameters) != len(old_group["params"]):
        raise ValueError("critic optimizer parameter count changed")
    for parameter, old_id in zip(new_parameters, old_group["params"]):
        state = old_state.get(old_id, {})
        optimizer.state[parameter] = {
            key: value.detach().clone().to(parameter.device) if torch.is_tensor(value) else value
            for key, value in state.items()
        }


def load_model(env):
    observations, _ = env.reset(seed=base.ARGS.seed)
    a0_payload = torch.load(WRAPPER.parent_checkpoint, map_location="cpu", weights_only=False)
    if a0_payload.get("iteration") != 0:
        raise ValueError("Candidate C parent construction requires A0 iteration 0000")
    base_repair, provenance = build_candidate_a_residual_repair(
        observations["critic"].shape[-1], WRAPPER.parent_checkpoint, base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX
    )
    i11_payload = torch.load(base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False)
    if i11_payload.get("iteration") != 11:
        raise ValueError("Candidate C parent must be I11")
    if sha256(base.ARGS.residual_checkpoint) != I11_SHA:
        raise ValueError("I11 SHA mismatch")
    if i11_payload.get("base_checkpoint_provenance") != provenance:
        raise ValueError("I11 base provenance mismatch")
    base_repair.actor.residual_adapter.load_state_dict(i11_payload["residual_adapter"], strict=True)
    base_repair.critic.load_state_dict(i11_payload["critic"], strict=True)
    if not torch.equal(i11_payload["log_std_frozen"], base_repair.log_std.detach().cpu()):
        raise ValueError("I11 frozen official std mismatch")
    model = CandidateCActorCritic(base_repair.actor, base_repair.critic).to(env.device)
    optimizer = make_candidate_c_optimizer(model, yaw_actor_lr=1.0e-4, critic_lr=3.0e-4)
    parent_source = "I11"
    if WRAPPER.resume_checkpoint is not None:
        payload = torch.load(WRAPPER.resume_checkpoint, map_location="cpu", weights_only=False)
        if payload.get("architecture") != model.architecture_name:
            raise ValueError("Candidate C resume architecture mismatch")
        if payload.get("parent_i11_sha256") != I11_SHA:
            raise ValueError("Candidate C resume parent mismatch")
        model.actor.yaw_head.load_state_dict(payload["yaw_head"], strict=True)
        model.actor.shared_residual.load_state_dict(payload["shared_residual"], strict=True)
        model.critic.load_state_dict(payload["critic"], strict=True)
        model.yaw_log_std.data.copy_(payload["yaw_log_std"])
        optimizer.load_state_dict(payload["optimizer"])
        parent_source = f"Candidate C update {payload['update']}"
    else:
        transfer_i11_critic_state(optimizer, i11_payload, model)
    model.actor.official_lower.requires_grad_(False)
    model.actor.official_upper.requires_grad_(False)
    model.actor.shared_residual.requires_grad_(False)
    return observations, model, optimizer, provenance, i11_payload, parent_source


def _safety_arrays(env, reward, terminated, truncated, action, final_action):
    body = torch.stack((
        env.robot.data.root_lin_vel_b[:, 0],
        env.robot.data.root_lin_vel_b[:, 1],
        env.robot.data.root_ang_vel_b[:, 2],
    ), dim=-1)
    torque_ratio = env.robot.data.applied_torque[:, env.to_official].abs() / env.effort_official
    forces = env.contact.data.net_forces_w
    illegal = torch.linalg.vector_norm(forces[:, env.illegal_body_ids], dim=-1).amax(dim=-1) > env.contact_threshold_n
    return {
        "body_velocity": body,
        "terminated": terminated,
        "truncated": truncated,
        "torque_ratio": torque_ratio,
        "torque_saturation": torque_ratio.max(dim=-1).values >= 1.0,
        "illegal_contact": illegal,
        "root_height": env.robot.data.root_pos_w[:, 2].clone(),
        "root_hard": env.robot.data.root_pos_w[:, 2] < 0.55,
        "action_clipped": torch.any(action.abs() >= ACTION_LIMIT, dim=-1),
        "nonfinite": ~(torch.isfinite(body).all(-1) & torch.isfinite(reward) & torch.isfinite(final_action).all(-1)),
    }


def run_settle(env, model: CandidateCActorCritic, observations, target, modes, output: Path) -> dict:
    stand = torch.zeros_like(target)
    stand_modes = torch.full_like(modes, base.MOVEMENT_MODES["STAND"])
    configure_fixed(env, stand, stand_modes)
    # The reset already initialized history with stand, so S0 is a normal continuation.
    records = defaultdict(list)
    failures = []
    for settle_step in range(30):
        if settle_step == 10:
            configure_fixed(env, target, modes)
            env.command.zero_()
            env.target_command[:] = target
        if settle_step >= 10:
            rate = torch.tensor([0.5, 0.5, 0.75], device=env.device) * env.step_dt
            env.command += torch.maximum(torch.minimum(target - env.command, rate), -rate)
        with torch.no_grad():
            action = model.actor.deterministic_action(observations["policy_v2"], env.command)
        final, _official, shared, yaw = model.actor.components(observations["policy_v2"], env.command)
        env.residual_action.copy_(shared + yaw)
        observations, reward, terminated, truncated, _ = env.step(action)
        safety = _safety_arrays(env, reward, terminated, truncated, action, final)
        for name, value in safety.items():
            records[name].append(value.detach().cpu().numpy() if torch.is_tensor(value) else value)
    data = {name: np.stack(values) for name, values in records.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    term_fraction = float(np.any(data["terminated"], axis=0).mean())
    torque_fraction = float(data["torque_saturation"].mean())
    illegal_fraction = float(data["illegal_contact"].mean())
    root_fraction = float(data["root_hard"].mean())
    nonfinite = int(data["nonfinite"].sum())
    if nonfinite:
        failures.append("NONFINITE")
    if term_fraction > 0.01:
        failures.append("TERMINATION_ENV_FRACTION_GT_1_PERCENT")
    if torque_fraction > 0.001:
        failures.append("TORQUE_SATURATION_FRACTION_GT_0.001")
    if illegal_fraction > 0.001:
        failures.append("ILLEGAL_CONTACT_FRACTION_GT_0.001")
    if root_fraction > 0.001:
        failures.append("ROOT_HEIGHT_HARD_EVENT_FRACTION_GT_0.001")
    summary = {
        "status": "PASS" if not failures else "FAIL",
        "steps": 30,
        "s0_steps": 10,
        "s1_steps": 20,
        "duration_s": 0.60,
        "termination_env_fraction": term_fraction,
        "torque_saturation_fraction": torque_fraction,
        "illegal_contact_fraction": illegal_fraction,
        "root_height_hard_event_fraction": root_fraction,
        "nonfinite_count": nonfinite,
        "failures": failures,
        "target_command_hash": tensor_sha(target),
        "telemetry_path": str(output.resolve()),
    }
    return summary, observations


def quantile_stats(values: torch.Tensor) -> dict[str, float | None]:
    value = values.detach().float().reshape(-1)
    if value.numel() == 0:
        return {"p95": None, "p99": None, "p99_9": None, "max": None}
    return {
        "p95": float(torch.quantile(value, 0.95)),
        "p99": float(torch.quantile(value, 0.99)),
        "p99_9": float(torch.quantile(value, 0.999)),
        "max": float(value.max()),
    }


def longest_duration(mask: torch.Tensor) -> int:
    longest = 0
    for env_id in range(mask.shape[1]):
        current = 0
        for value in mask[:, env_id]:
            current = current + 1 if bool(value) else 0
            longest = max(longest, current)
    return longest


def metric_for_iteration(storage: dict[str, list[torch.Tensor]], safety: dict[str, int], env, update: int) -> dict:
    tensors = {name: torch.stack(values) for name, values in storage.items()}
    command = tensors["command"]
    body = tensors["body_velocity"]
    yaw_mask = command[..., 2].abs() >= 0.05
    yaw_rate = body[..., 2]
    utilization = (yaw_rate[yaw_mask] * command[..., 2][yaw_mask].sign() / command[..., 2][yaw_mask].abs()).abs()
    threshold = {}
    for value in (2.0, 5.0, 10.0):
        hit = utilization > value
        threshold[str(int(value))] = {"count": int(hit.sum()), "fraction": float(hit.float().mean()) if hit.numel() else 0.0}
    continuous_3 = longest_duration((torch.abs(body[..., 2]) > 3.0) & yaw_mask) >= 3
    abs4_count = int((torch.abs(body[..., 2]) > 4.0).sum())
    term_env_fraction = float(torch.any(tensors["terminated"], dim=0).float().mean())
    torque_fraction = float(tensors["torque_saturation"].float().mean())
    illegal_fraction = float(tensors["illegal_contact"].float().mean())
    root_fraction = float(tensors["root_hard"].float().mean())
    nonfinite_count = int(tensors["nonfinite"].sum())
    action_clip_fraction = float(tensors["action_clipped"].float().mean())
    physical_hard_stop = bool(
        nonfinite_count > 0
        or term_env_fraction > 0.01
        or torque_fraction > 0.001
        or illegal_fraction > 0.001
        or root_fraction > 0.001
        or (abs4_count > 1)
        or continuous_3
        or action_clip_fraction > 0.001
        or not torch.isfinite(tensors["final_action"]).all()
    )
    return {
        "update": update,
        "sample_count": int(yaw_mask.sum()),
        "abs_yaw_rate": quantile_stats(torch.abs(body[..., 2][yaw_mask])),
        "abs_utilization": quantile_stats(utilization),
        "signed_yaw_rate_mean": float((yaw_rate[yaw_mask] * command[..., 2][yaw_mask].sign()).mean()) if yaw_mask.any() else None,
        "wrong_sign_fraction": float(((yaw_rate[yaw_mask] * command[..., 2][yaw_mask]) < 0).float().mean()) if yaw_mask.any() else None,
        "thresholds": threshold,
        "affected_env_count_gt_2": int(torch.any((torch.abs(yaw_rate) > 2.0) & yaw_mask, dim=0).sum()),
        "longest_gt_2_frames": longest_duration((torch.abs(body[..., 2]) > 2.0) & yaw_mask),
        "longest_gt_2_seconds": longest_duration((torch.abs(body[..., 2]) > 2.0) & yaw_mask) * env.step_dt,
        "termination_count": int(tensors["terminated"].sum()),
        "termination_env_fraction": term_env_fraction,
        "torque_saturation_count": int(tensors["torque_saturation"].sum()),
        "torque_saturation_fraction": torque_fraction,
        "illegal_contact_count": int(tensors["illegal_contact"].sum()),
        "illegal_contact_fraction": illegal_fraction,
        "root_height_hard_event_count": int(tensors["root_hard"].sum()),
        "root_height_hard_event_fraction": root_fraction,
        "root_height_min": float(tensors["root_height"].min()),
        "action_clip_fraction": action_clip_fraction,
        "residual_abs": quantile_stats(torch.abs(tensors["yaw_residual"])),
        "final_action_abs": quantile_stats(torch.abs(tensors["final_action"])),
        "physical_hard_stop": physical_hard_stop,
        "physical_hard_stop_reason": (
            "NONFINITE_OR_PARAMETER" if nonfinite_count else
            "TERMINATION_ENV_FRACTION" if term_env_fraction > 0.01 else
            "TORQUE_SATURATION" if torque_fraction > 0.001 else
            "ILLEGAL_CONTACT" if illegal_fraction > 0.001 else
            "ROOT_HEIGHT" if root_fraction > 0.001 else
            "YAW_RATE_EVENT" if abs4_count > 1 or continuous_3 else
            "ACTION_CLIP" if action_clip_fraction > 0.001 else None
        ),
    }


def save_checkpoint(path: Path, model, optimizer, update: int, provenance: dict, metrics: list[dict], config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": model.architecture_name,
        "update": int(update),
        "yaw_head": model.actor.yaw_head.state_dict(),
        "shared_residual": model.actor.shared_residual.state_dict(),
        "critic": model.critic.state_dict(),
        "yaw_log_std": model.yaw_log_std.detach().cpu(),
        "optimizer": optimizer.state_dict(),
        "parent_i11_sha256": I11_SHA,
        "base_provenance": provenance,
        "config": config,
        "metrics": metrics,
    }, path)


def train_one_update(env, model, optimizer, observations, update: int, config: dict):
    hp = base.PpoHyperparameters(actor_lr=1.0e-4, critic_lr=3.0e-4)
    storage = {name: [] for name in (
        "actor", "critic", "yaw_sample", "log_prob", "value", "reward", "done",
        "command", "mode", "body_velocity", "root_height", "root_hard",
        "terminated", "torque_saturation", "illegal_contact", "action_clipped",
        "nonfinite", "final_action", "yaw_residual",
    )}
    safety = defaultdict(int)
    for _step in range(64):
        with torch.no_grad():
            final_mean, _official, shared, yaw_residual = model.actor.components(observations["policy_v2"], env.command)
            distribution = model.distribution(observations["policy_v2"])
            yaw_sample = distribution.sample()
            action = model.actor.compose(observations["policy_v2"], env.command, yaw_sample).clamp(-ACTION_LIMIT, ACTION_LIMIT)
            log_prob = distribution.log_prob(yaw_sample).sum(-1)
            value = model.critic(observations["critic"])
        env.residual_action.copy_(shared + yaw_residual * pure_yaw_mask(env.command).unsqueeze(-1))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        safety_arrays = _safety_arrays(env, reward, terminated, truncated, action, final_mean)
        values = {
            "actor": observations["policy_v2"], "critic": observations["critic"],
            "yaw_sample": yaw_sample, "log_prob": log_prob, "value": value,
            "reward": reward, "done": done, "command": env.command.clone(),
            "mode": env.command_mode.clone(), "body_velocity": safety_arrays["body_velocity"],
            "root_height": safety_arrays["root_height"], "root_hard": safety_arrays["root_hard"],
            "terminated": terminated, "torque_saturation": safety_arrays["torque_saturation"],
            "illegal_contact": safety_arrays["illegal_contact"], "action_clipped": safety_arrays["action_clipped"],
            "nonfinite": safety_arrays["nonfinite"], "final_action": action,
            "yaw_residual": yaw_residual * pure_yaw_mask(env.command).unsqueeze(-1),
        }
        for name, value_tensor in values.items():
            storage[name].append(value_tensor.detach())
        observations = next_obs
    tensors = {name: torch.stack(values) for name, values in storage.items()}
    if not base.finite_observations(observations):
        raise FloatingPointError("NONFINITE_OBSERVATION")
    with torch.no_grad():
        next_value = model.critic(observations["critic"])
    advantages, returns = base.generalized_advantage_estimate(
        tensors["reward"], tensors["done"], tensors["value"], next_value,
        hp.gamma, hp.gae_lambda,
    )
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
    flat = {key: value.reshape((-1,) + value.shape[2:]) for key, value in tensors.items()}
    flat_adv = advantages.flatten()
    flat_return = returns.flatten()
    total = flat_adv.numel()
    mini_batch = max(1, total // hp.num_mini_batches)
    summaries = []
    for _epoch in range(hp.num_learning_epochs):
        for indices in torch.randperm(total, device=env.device).split(mini_batch):
            distribution = model.distribution(flat["actor"][indices])
            new_log_prob = distribution.log_prob(flat["yaw_sample"][indices]).sum(-1)
            ratio = torch.exp(new_log_prob - flat["log_prob"][indices])
            surrogate = torch.minimum(
                ratio * flat_adv[indices],
                ratio.clamp(1.0 - hp.clip_param, 1.0 + hp.clip_param) * flat_adv[indices],
            )
            value = model.critic(flat["critic"][indices])
            value_loss = torch.square(value - flat_return[indices]).mean()
            entropy = distribution.entropy().sum(-1).mean()
            loss = -surrogate.mean() + hp.value_coef * value_loss - hp.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("NONFINITE_LOSS")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
            nn.utils.clip_grad_norm_(parameters, hp.max_grad_norm)
            optimizer.step()
            summaries.append({"loss": float(loss), "value_loss": float(value_loss), "entropy": float(entropy)})
    metric = metric_for_iteration(storage, {}, env, update)
    metric["optimizer_step_summary"] = optimizer_step_summary(optimizer)
    metric["mean_reward"] = float(tensors["reward"].mean())
    metric["yaw_head_std"] = float(model.yaw_log_std.exp().clamp(max=0.30).mean())
    metric["optimizer_minibatches"] = len(summaries)
    return observations, metric


def main() -> int:
    env = None
    started = time.monotonic()
    result = {"status": "FAIL", "training_started": False, "updates_completed": 0}
    try:
        if base.ARGS.num_envs not in (64, 512):
            raise ValueError("Candidate C requires 64 or 512 environments")
        if base.ARGS.push_probability != 0.0 or base.ARGS.force_probability != 0.0:
            raise ValueError("Candidate C forbids force curriculum")
        random.seed(base.ARGS.seed); np.random.seed(base.ARGS.seed); torch.manual_seed(base.ARGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(base.ARGS.seed)
        env = base.create_env()
        if not env.contact_contract_passed:
            raise RuntimeError("validated contact sensor contract is required")
        configure_stand_before_reset(env)
        observations, model, optimizer, provenance, i11_payload, parent_source = load_model(env)
        target, modes = balanced_commands(env.num_envs)
        config = {
            "architecture": model.architecture_name,
            "parent_i11_sha256": I11_SHA,
            "num_envs": env.num_envs,
            "settle_steps": 30,
            "rollout_steps": 64,
            "control_dt_s": float(env.step_dt),
            "yaw_head_actor_lr": 1.0e-4,
            "critic_lr": 3.0e-4,
            "yaw_head_action_std_initial": 0.05,
            "command_counts": {"+0.1": env.num_envs // 4, "-0.1": env.num_envs // 4, "+0.2": env.num_envs // 4, "-0.2": env.num_envs // 4},
            "command_mapping_sha256": tensor_sha(target),
            "reward_formula_changed": "NO",
            "reward_weights_changed": "NO",
            "physics_changed": "NO",
            "official_actor_changed": "NO",
        }
        run_root = WRAPPER.output_root
        run_root.mkdir(parents=True, exist_ok=True)
        atomic_json(run_root / "resolved_config.json", config)
        base.atomic_json(run_root / "worker_status.json", {
            "status": "RUNNING", "training_started": True, "stage": "SETTLE",
            "parent_source": parent_source, "architecture": model.architecture_name,
            "parent_i11_sha256": I11_SHA,
        })
        settle_summary, observations = run_settle(env, model, observations, target, modes, run_root / "telemetry" / "settle.npz")
        atomic_json(run_root / "settle.json", settle_summary)
        if settle_summary["status"] != "PASS":
            result.update(status="EARLY_STOPPED", early_stop_reason="SETTLE_SAFETY_GATE", settle=settle_summary)
            base.atomic_json(run_root / "worker_status.json", result)
            return 0
        # Keep the same episode/history and the same balanced command allocation.
        configure_fixed(env, target, modes)
        update_start = int(WRAPPER.resume_checkpoint and torch.load(WRAPPER.resume_checkpoint, map_location="cpu", weights_only=False).get("update", 4) or 0)
        metrics = []
        save_at = {int(item) for item in WRAPPER.save_at.split(",") if item.strip()}
        for update in range(update_start + 1, WRAPPER.max_updates + 1):
            env.set_iteration(update)
            observations, metric = train_one_update(env, model, optimizer, observations, update, config)
            metrics.append(metric)
            with (run_root / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metric, sort_keys=True) + "\n")
            if update in save_at or update == WRAPPER.max_updates:
                checkpoint = run_root / "checkpoints" / f"candidate_update_{update:04d}.pt"
                save_checkpoint(checkpoint, model, optimizer, update, provenance, metrics, config)
                latest = str(checkpoint)
            else:
                latest = None
            result.update(status="RUNNING", training_started=True, updates_completed=update, latest_checkpoint=latest, latest_metric=metric)
            base.atomic_json(run_root / "worker_status.json", result)
            if metric["physical_hard_stop"]:
                result.update(status="EARLY_STOPPED", early_stop_reason=metric["physical_hard_stop_reason"])
                break
        if result.get("updates_completed") == WRAPPER.max_updates:
            result.update(status="COMPLETE", early_stop_reason=None)
        result["wall_time_s"] = time.monotonic() - started
        result["parameter_hashes"] = {
            "official_lower": state_dict_sha256(model.actor.official_lower.state_dict()),
            "official_upper": state_dict_sha256(model.actor.official_upper.state_dict()),
            "shared_residual": state_dict_sha256(model.actor.shared_residual.state_dict()),
            "yaw_head": state_dict_sha256(model.actor.yaw_head.state_dict()),
            "critic": state_dict_sha256(model.critic.state_dict()),
        }
        result["optimizer_steps"] = optimizer_step_summary(optimizer)
        base.atomic_json(run_root / "worker_status.json", result)
        return 0
    except BaseException as error:
        result.update(status="FAIL", error_type=type(error).__name__, error=str(error), wall_time_s=time.monotonic() - started)
        base.atomic_json(WRAPPER.output_root / "worker_status.json", result)
        raise
    finally:
        if env is not None:
            env.close()
        base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
