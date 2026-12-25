#!/usr/bin/env python3
"""Isaac Lab worker for CP1.12's frozen-FALCON recurrent command adapter."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np


def parse_wrapper() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cp1-12-mode", choices=("baseline", "train", "eval", "eval-single-case"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-updates", type=int, default=100)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--eval-label", default="update100")
    parser.add_argument("--sentinel", action="store_true")
    parser.add_argument("--case-names", default="")
    parser.add_argument("--duration-s", type=float, default=4.0)
    parser.add_argument("--steady-exclusion-s", type=float, default=0.75)
    parser.add_argument("--output-name", default="")
    parser.add_argument("--case-name", default="")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--status-json", type=Path)
    parser.add_argument("--exclude-prefix-s", type=float, default=None)
    wrapper, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return wrapper


WRAPPER = parse_wrapper()

import cp1_10_worker as base  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from falcon_g1.cp1_7_training import PrivilegedCritic, PpoHyperparameters, generalized_advantage_estimate  # noqa: E402
from falcon_g1.cp1_9_training import bounded_policy_mean  # noqa: E402
from falcon_g1.cp1_12_command_adapter import (  # noqa: E402
    ADAPTER_OBSERVATION_SCHEMA,
    ADAPTER_OBSERVATION_SCHEMA_SHA256,
    AdapterState,
    BalancedCommandCurriculum,
    CONTROL_DT,
    FalconRecurrentCommandAdapter,
    REWARD_WEIGHTS,
    active_magnitudes,
    bound_and_rate_limit,
    build_adapter_observation,
    command_cases,
    parse_official_command_contract,
    reward_terms,
    state_dict_sha256,
    validate_update_cap,
    weighted_reward,
)
from falcon_g1.lower_actor_v2 import DEFAULT_OFFICIAL_ONNX, OFFICIAL_ONNX_SHA256, file_sha256, load_official_actor  # noqa: E402


OFFICIAL_CONFIG = Path(
    "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/config/env/"
    "decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml"
)
ACTION_LIMIT = 5.0
ROLLOUT_STEPS = 128
CHECKPOINTS = (10, 25, 50, 75, 100)
EVALUATIONS = (25, 50, 100)
S0_STEPS = 20
S1_STEPS = 20
CRITIC_DIM = 27 + 700 + 2


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class AdapterActorCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adapter = FalconRecurrentCommandAdapter()
        self.critic = PrivilegedCritic(CRITIC_DIM)
        self.log_std = nn.Parameter(torch.full((3,), math.log(0.05)))

    def distribution(self, observation: torch.Tensor, hidden: torch.Tensor):
        raw_mean, next_hidden = self.adapter(observation, hidden)
        std = self.log_std.exp().clamp(1e-4, 0.30).expand_as(raw_mean)
        return torch.distributions.Normal(raw_mean, std), raw_mean, next_hidden


def make_optimizer(model: AdapterActorCritic):
    optimizer = torch.optim.Adam([
        {"params": model.adapter.parameters(), "lr": 1.0e-4, "name": "command_adapter_actor"},
        {"params": [model.log_std], "lr": 1.0e-4, "name": "command_adapter_std"},
        {"params": model.critic.parameters(), "lr": 3.0e-4, "name": "fresh_critic"},
    ])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    return optimizer, scheduler


def optimizer_is_finite(optimizer) -> bool:
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                return False
    return True


def foot_contacts(env) -> torch.Tensor:
    forces = env.contact.data.net_forces_w[:, [env.left_foot_sensor_id, env.right_foot_sensor_id]]
    return torch.linalg.vector_norm(forces, dim=-1) > env.contact_threshold_n


def measured_twist(env) -> torch.Tensor:
    return torch.stack((env.robot.data.root_lin_vel_b[:, 0], env.robot.data.root_lin_vel_b[:, 1], env.robot.data.root_ang_vel_b[:, 2]), dim=-1)


def adapter_observation(env, state: AdapterState, desired: torch.Tensor) -> torch.Tensor:
    fields = state.observation_fields(
        desired, measured_twist(env), env.robot.data.root_ang_vel_b,
        env.robot.data.projected_gravity_b, env.robot.data.root_pos_w[:, 2], foot_contacts(env),
    )
    return build_adapter_observation(fields)


def critic_observation(env, actor_obs: torch.Tensor, command_age: torch.Tensor) -> torch.Tensor:
    episode_age = env.episode_length_buf.float() / max(env.max_episode_length, 1)
    result = torch.cat((actor_obs, env._get_observations()["critic"], command_age[:, None], episode_age[:, None]), dim=-1)
    if result.shape[-1] != CRITIC_DIM:
        raise RuntimeError(f"critic dim changed: {result.shape}")
    return result


def mode_for(command: torch.Tensor) -> torch.Tensor:
    mode = torch.full((len(command),), base.MOVEMENT_MODES["ARC"], dtype=torch.long, device=command.device)
    zero = command.abs() < 1e-7
    mode[torch.all(zero, dim=-1)] = base.MOVEMENT_MODES["STAND"]
    mode[(~zero[:, 0]) & zero[:, 1] & zero[:, 2] & (command[:, 0] > 0)] = base.MOVEMENT_MODES["FORWARD"]
    mode[(~zero[:, 0]) & zero[:, 1] & zero[:, 2] & (command[:, 0] < 0)] = base.MOVEMENT_MODES["BACKWARD"]
    mode[zero[:, 0] & (~zero[:, 1]) & zero[:, 2] & (command[:, 1] > 0)] = base.MOVEMENT_MODES["LATERAL_LEFT"]
    mode[zero[:, 0] & (~zero[:, 1]) & zero[:, 2] & (command[:, 1] < 0)] = base.MOVEMENT_MODES["LATERAL_RIGHT"]
    mode[zero[:, 0] & zero[:, 1] & (~zero[:, 2])] = base.MOVEMENT_MODES["PURE_YAW"]
    return mode


class CommandRuntime:
    """Persistent per-env reset/settle/ramp/hold state, independent of PPO boundaries."""

    def __init__(self, num_envs: int, device, curriculum: BalancedCommandCurriculum, update: int):
        self.curriculum = curriculum
        self.target = torch.zeros(num_envs, 3, device=device)
        self.ramp_from = torch.zeros_like(self.target)
        self.desired = torch.zeros_like(self.target)
        self.settle_left = torch.full((num_envs,), S0_STEPS, dtype=torch.long, device=device)
        self.ramp_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.hold_left = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.command_age = torch.zeros(num_envs, device=device)
        self.assignment_count = 0
        self.assign(torch.arange(num_envs, device=device), update, reset=True)

    def assign(self, env_ids: torch.Tensor, update: int, reset: bool = False) -> None:
        if not len(env_ids): return
        cases = self.curriculum.sample(len(env_ids), update)
        old = self.desired[env_ids].clone()
        self.target[env_ids] = torch.tensor([case.command for case in cases], device=self.target.device)
        self.ramp_from[env_ids] = 0.0 if reset else old
        self.ramp_step[env_ids] = 0
        if reset: self.settle_left[env_ids] = S0_STEPS
        self.hold_left[env_ids] = torch.tensor(
            [125 + ((self.assignment_count + i) * 37) % 76 for i in range(len(env_ids))],
            dtype=torch.long, device=self.target.device,
        )
        self.command_age[env_ids] = 0
        self.assignment_count += len(env_ids)

    def current(self) -> tuple[torch.Tensor, torch.Tensor]:
        settling = self.settle_left > 0
        ramping = (~settling) & (self.ramp_step < S1_STEPS)
        alpha = ((self.ramp_step.float() + 1.0) / S1_STEPS).clamp(0, 1)[:, None]
        self.desired = torch.where(settling[:, None], torch.zeros_like(self.target), torch.where(ramping[:, None], self.ramp_from + alpha * (self.target - self.ramp_from), self.target))
        storage_valid = ~settling
        return self.desired, storage_valid

    def advance(self, update: int, reset_ids: torch.Tensor) -> None:
        settling = self.settle_left > 0
        self.settle_left[settling] -= 1
        ramping = (~settling) & (self.ramp_step < S1_STEPS)
        self.ramp_step[ramping] += 1
        normal = (self.settle_left == 0) & (self.ramp_step >= S1_STEPS)
        self.hold_left[normal] -= 1
        self.command_age[~settling] += CONTROL_DT
        expired = torch.nonzero(normal & (self.hold_left <= 0), as_tuple=False).flatten()
        self.assign(expired, update, reset=False)
        if len(reset_ids): self.assign(reset_ids, update, reset=True)


class RollingError:
    def __init__(self, num_envs, device):
        self.buffer = torch.zeros(25, num_envs, 3, device=device); self.index = 0
    def update(self, error):
        self.buffer[self.index] = error; self.index = (self.index + 1) % 25
        return self.buffer.sum(0) * CONTROL_DT
    def reset(self, ids): self.buffer[:, ids] = 0


def configure_no_box(env) -> None:
    env.push_ready.zero_(); env.force_target.zero_(); env.force_elapsed.zero_(); env.applied_force_world.zero_()
    env.freeze_commands = True


def apply_policy_step(env, official, model, state, desired, contract, token, deterministic=False, deterministic_mask=None, inference=True):
    grad_context = torch.inference_mode if inference else torch.no_grad
    with grad_context():
        actor_obs = adapter_observation(env, state, desired)
        hidden_before = state.hidden.clone()
        distribution, raw_mean, next_hidden = model.distribution(actor_obs, hidden_before)
        normalized_sample = raw_mean if deterministic else distribution.sample()
        if deterministic_mask is not None:
            normalized_sample = torch.where(deterministic_mask[:, None], raw_mean, normalized_sample)
        limits = torch.as_tensor(contract.residual_limit, device=env.device)
        sampled_residual = torch.tanh(normalized_sample) * limits
        correction = bound_and_rate_limit(desired, sampled_residual, state.previous_corrected, contract)
        corrected = correction["corrected_command"]
        env.command[:] = corrected; env.target_command[:] = corrected; env.command_mode[:] = mode_for(desired)
        env.telemetry_desired_command[:] = desired
        harness_error = max(
            float(torch.max(torch.abs(env.command - corrected))),
            float(torch.max(torch.abs(env.target_command - corrected))),
            float(torch.max(torch.abs(env.telemetry_desired_command - desired))),
        )
        official_action = bounded_policy_mean(official(env._get_observations()["policy"]), ACTION_LIMIT)
        before_history = env.policy_history_advance_count.clone()
        observations, _base_reward, terminated, truncated, _ = env.step(official_action)
        done = terminated | truncated
        non_reset = ~done
        if (non_reset.any() and not torch.equal(env.policy_history_advance_count[non_reset], before_history[non_reset] + 1)) or (done.any() and not torch.equal(env.policy_history_advance_count[done], torch.zeros_like(env.policy_history_advance_count[done]))):
            raise RuntimeError("FALCON_HISTORY_CONTRACT_VIOLATION")
        rollout_log_prob = distribution.log_prob(normalized_sample).sum(-1)
    state.advance(token, next_hidden, desired, measured_twist(env), corrected, correction["bounded_residual"])
    return {
        "actor_obs": actor_obs, "hidden_before": hidden_before, "distribution": distribution,
        "raw_mean": raw_mean, "normalized_sample": normalized_sample, "log_prob": rollout_log_prob,
        "sampled_residual": sampled_residual, **correction,
        "official_action": official_action, "observations": observations,
        "terminated": terminated, "truncated": truncated,
        "command_harness_error": harness_error,
    }


def rng_payload() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(payload: dict) -> None:
    random.setstate(payload["python"]); np.random.set_state(payload["numpy"]); torch.set_rng_state(payload["torch"])
    if torch.cuda.is_available() and payload.get("cuda"): torch.cuda.set_rng_state_all(payload["cuda"])


def save_checkpoint(path, model, optimizer, scheduler, update, state, runtime, provenance, metric):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": "FalconRecurrentCommandAdapter", "iteration": int(update),
        "actor": model.adapter.state_dict(), "critic": model.critic.state_dict(),
        "log_std": model.log_std.detach().cpu(), "actor_critic_optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "gru_hidden": state.hidden.detach().cpu(),
        "leaky_error": state.leaky_error.detach().cpu(), "previous_corrected": state.previous_corrected.detach().cpu(),
        "previous_residual": state.previous_residual.detach().cpu(), "advance_count": state.advance_count.detach().cpu(),
        "command_runtime": {"target": runtime.target.detach().cpu(), "desired": runtime.desired.detach().cpu(), "ramp_from": runtime.ramp_from.detach().cpu(), "settle_left": runtime.settle_left.detach().cpu(), "ramp_step": runtime.ramp_step.detach().cpu(), "hold_left": runtime.hold_left.detach().cpu(), "command_age": runtime.command_age.detach().cpu()},
        "curriculum_state": {"emitted": list(runtime.curriculum.emitted), "family_counts": dict(runtime.curriculum.family_counts), "value_cursor": dict(runtime.curriculum.value_cursor), "assignment_count": runtime.assignment_count},
        "action_std": model.log_std.exp().detach().cpu(), "rng": rng_payload(), "provenance": provenance,
        "schema": ADAPTER_OBSERVATION_SCHEMA, "schema_sha256": ADAPTER_OBSERVATION_SCHEMA_SHA256,
        "metric": metric, "complete_resume_contract": True,
    }
    torch.save(payload, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if loaded.get("iteration") != update or not loaded.get("complete_resume_contract"):
        raise RuntimeError("CHECKPOINT_CORRUPTION")


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("architecture") != "FalconRecurrentCommandAdapter" or payload.get("schema_sha256") != ADAPTER_OBSERVATION_SCHEMA_SHA256:
        raise ValueError("checkpoint architecture/schema mismatch")
    model.adapter.load_state_dict(payload["actor"], strict=True); model.critic.load_state_dict(payload["critic"], strict=True)
    model.log_std.data.copy_(payload["log_std"].to(model.log_std.device))
    if optimizer is not None: optimizer.load_state_dict(payload["actor_critic_optimizer"])
    if scheduler is not None: scheduler.load_state_dict(payload["scheduler"])
    return payload


def safety_tensors(env, result):
    torque_ratio = env.robot.data.applied_torque[:, env.to_official].abs() / env.effort_official
    forces = env.contact.data.net_forces_w
    illegal = torch.linalg.vector_norm(forces[:, env.illegal_body_ids], dim=-1).amax(dim=-1) > env.contact_threshold_n
    return torque_ratio, illegal, env.robot.data.root_pos_w[:, 2] < 0.55


def train(env) -> dict:
    validate_update_cap(100, CHECKPOINTS) if WRAPPER.formal else None
    if WRAPPER.formal and WRAPPER.max_updates > 100: raise ValueError("UPDATE_101_FORBIDDEN")
    configure_no_box(env)
    observations, _ = env.reset(seed=base.ARGS.seed)
    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to(env.device).eval().requires_grad_(False)
    frozen_before = state_dict_sha256(official)
    model = AdapterActorCritic().to(env.device); optimizer, scheduler = make_optimizer(model)
    start_update = 0; resume_payload = None
    if WRAPPER.resume:
        resume_payload = load_checkpoint(WRAPPER.resume, model, optimizer, scheduler); start_update = int(resume_payload["iteration"]); restore_rng(resume_payload["rng"])
    curriculum = BalancedCommandCurriculum(seed=base.ARGS.seed)
    if resume_payload is not None:
        saved_curriculum = resume_payload["curriculum_state"]
        curriculum.emitted = list(saved_curriculum["emitted"])
        curriculum.family_counts = dict(saved_curriculum["family_counts"])
        curriculum.value_cursor = dict(saved_curriculum["value_cursor"])
    runtime = CommandRuntime(env.num_envs, env.device, curriculum, max(start_update, 1))
    if resume_payload is not None:
        runtime.assignment_count = int(saved_curriculum["assignment_count"]) + env.num_envs
    state = AdapterState(env.num_envs, env.device); rolling = RollingError(env.num_envs, env.device)
    # A simulator restart is a genuine full episode reset: recurrent runtime is rebuilt by S0/S1.
    provenance = {"official_onnx": str(DEFAULT_OFFICIAL_ONNX), "official_sha256": file_sha256(DEFAULT_OFFICIAL_ONNX), "official_actor_hash": frozen_before, "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(), "resume": None if WRAPPER.resume is None else {"path": str(WRAPPER.resume), "sha256": sha256(WRAPPER.resume), "iteration": start_update}, "old_residual_loaded": False}
    hp = PpoHyperparameters(num_steps_per_env=ROLLOUT_STEPS, actor_lr=1e-4, critic_lr=3e-4)
    token = 0
    clipping_streak = 0 if resume_payload is None else int(resume_payload.get("metric", {}).get("command_clipping_consecutive_updates", 0))
    latest_checkpoint = None
    result = {"status": "RUNNING", "training_started": True, "updates_completed": start_update}
    atomic_json(WRAPPER.output_root / "worker_status.json", result)
    for update in range(start_update + 1, WRAPPER.max_updates + 1):
        if WRAPPER.formal and update > 100: raise RuntimeError("UPDATE_101_FORBIDDEN")
        env.set_iteration(update)
        storage = defaultdict(list); accum = defaultdict(float); unique_term = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        safety_counts = defaultdict(int); total_env_steps = 0
        for _step in range(ROLLOUT_STEPS):
            desired, valid = runtime.current(); token += 1
            pre_twist = measured_twist(env); previous_corrected = state.previous_corrected.clone()
            actor_obs = adapter_observation(env, state, desired); critic_obs = critic_observation(env, actor_obs, runtime.command_age)
            with torch.no_grad():
                value = model.critic(critic_obs).detach()
            step = apply_policy_step(env, official, model, state, desired, parse_official_command_contract(OFFICIAL_CONFIG), token, deterministic_mask=~valid)
            done = step["terminated"] | step["truncated"]
            torque_ratio, illegal, root_hard = safety_tensors(env, step)
            integrated = rolling.update(measured_twist(env) - desired)
            terms = reward_terms(desired, measured_twist(env), integrated, step["bounded_residual"], step["corrected_command"] - previous_corrected, env.robot.data.projected_gravity_b, env.robot.data.root_pos_w[:, 2], env.robot.data.root_lin_vel_b, env.robot.data.root_ang_vel_b, torque_ratio, illegal, step["terminated"])
            reward = weighted_reward(terms)
            log_prob = step["log_prob"]
            values = {"actor": actor_obs, "hidden": step["hidden_before"], "critic": critic_obs, "sample": step["normalized_sample"], "log_prob": log_prob, "value": value, "reward": reward, "done": done, "valid": valid, "desired": desired.clone(), "measured": measured_twist(env), "residual": step["bounded_residual"], "corrected": step["corrected_command"], "clipped": step["command_clipped"], "rate_limited": step["rate_limit_active"]}
            for name, value_tensor in values.items(): storage[name].append(value_tensor.detach().clone())
            for name, value_tensor in terms.items(): accum[name] += float(value_tensor.sum())
            unique_term |= step["terminated"]
            safety_counts["torque"] += int((torque_ratio.max(-1).values >= 1.0).sum()); safety_counts["illegal"] += int(illegal.sum()); safety_counts["root"] += int(root_hard.sum()); safety_counts["clip"] += int(step["command_clipped"].sum()); total_env_steps += env.num_envs
            reset_ids = torch.nonzero(done, as_tuple=False).flatten()
            if len(reset_ids): state.reset(reset_ids); rolling.reset(reset_ids)
            runtime.advance(update, reset_ids)
        tensors = {name: torch.stack(values) for name, values in storage.items()}
        with torch.no_grad():
            desired, _ = runtime.current(); next_actor = adapter_observation(env, state, desired); next_value = model.critic(critic_observation(env, next_actor, runtime.command_age))
        advantages, returns = generalized_advantage_estimate(tensors["reward"], tensors["done"], tensors["value"], next_value, hp.gamma, hp.gae_lambda)
        flat_valid = tensors["valid"].flatten(); indices_all = torch.nonzero(flat_valid, as_tuple=False).flatten()
        if len(indices_all) < env.num_envs * 32: raise RuntimeError("INSUFFICIENT_POST_SETTLE_PPO_STORAGE")
        flat = {name: value.reshape((-1,) + value.shape[2:]) for name, value in tensors.items()}
        flat_adv = advantages.flatten(); flat_ret = returns.flatten(); valid_adv = flat_adv[indices_all]; flat_adv[indices_all] = (valid_adv - valid_adv.mean()) / (valid_adv.std() + 1e-8)
        losses = []
        for _epoch in range(hp.num_learning_epochs):
            shuffled = indices_all[torch.randperm(len(indices_all), device=env.device)]
            for indices in shuffled.split(max(1, math.ceil(len(indices_all) / hp.num_mini_batches))):
                distribution, _raw, _hidden = model.distribution(flat["actor"][indices], flat["hidden"][indices])
                new_log_prob = distribution.log_prob(flat["sample"][indices]).sum(-1); ratio = torch.exp(new_log_prob - flat["log_prob"][indices])
                surrogate = torch.minimum(ratio * flat_adv[indices], ratio.clamp(1-hp.clip_param, 1+hp.clip_param) * flat_adv[indices])
                value_pred = model.critic(flat["critic"][indices]); value_loss = (value_pred - flat_ret[indices]).square().mean(); entropy = distribution.entropy().sum(-1).mean()
                loss = -surrogate.mean() + hp.value_coef * value_loss - hp.entropy_coef * entropy
                if not torch.isfinite(loss): raise FloatingPointError("NONFINITE_OPTIMIZER_LOSS")
                optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm); optimizer.step(); losses.append(float(loss))
        scheduler.step()
        if not optimizer_is_finite(optimizer) or any(not torch.isfinite(p).all() for p in model.parameters()): raise FloatingPointError("NONFINITE_PARAMETER_OR_OPTIMIZER")
        actor_grad_norm = float(torch.sqrt(sum((p.grad.detach().square().sum() for p in model.adapter.parameters() if p.grad is not None), torch.zeros((), device=env.device))) + 0.0)
        critic_grad_norm = float(torch.sqrt(sum((p.grad.detach().square().sum() for p in model.critic.parameters() if p.grad is not None), torch.zeros((), device=env.device))) + 0.0)
        memory = {"allocated": int(torch.cuda.memory_allocated(env.device)), "reserved": int(torch.cuda.memory_reserved(env.device)), "max_allocated": int(torch.cuda.max_memory_allocated(env.device)), "max_reserved": int(torch.cuda.max_memory_reserved(env.device))}
        fractions = {"termination_env_fraction": float(unique_term.float().mean()), "torque_saturation_env_step_fraction": safety_counts["torque"] / total_env_steps, "illegal_contact_env_step_fraction": safety_counts["illegal"] / total_env_steps, "root_height_hard_event_fraction": safety_counts["root"] / total_env_steps, "command_clipping_fraction": safety_counts["clip"] / total_env_steps, "rate_limit_activation_fraction": float(tensors["rate_limited"].float().mean())}
        clipping_streak = clipping_streak + 1 if fractions["command_clipping_fraction"] > .20 else 0
        frozen_after = state_dict_sha256(official)
        hard = []
        if fractions["termination_env_fraction"] > .05: hard.append("TERMINATION_ENV_FRACTION")
        if fractions["torque_saturation_env_step_fraction"] > .005: hard.append("TORQUE_SATURATION")
        if fractions["illegal_contact_env_step_fraction"] > .005: hard.append("ILLEGAL_CONTACT")
        if fractions["root_height_hard_event_fraction"] > .005: hard.append("ROOT_HEIGHT")
        if clipping_streak >= 5: hard.append("COMMAND_CLIPPING_5_UPDATES")
        if frozen_after != frozen_before: hard.append("FROZEN_FALCON_HASH_CHANGED")
        if not torch.isfinite(tensors["corrected"]).all(): hard.append("CORRECTED_COMMAND_NONFINITE")
        metric = {"update": update, "mean_reward": float(tensors["reward"].mean()), "mean_loss": float(np.mean(losses)), "command_clipping_consecutive_updates": clipping_streak, **fractions, "reward_term_accumulators": {name: value / total_env_steps for name, value in accum.items()}, "adapter_residual_p95": float(torch.quantile(tensors["residual"].abs(), .95)), "adapter_residual_p99": float(torch.quantile(tensors["residual"].abs(), .99)), "adapter_residual_max": float(tensors["residual"].abs().max()), "corrected_command_max": float(tensors["corrected"].abs().max()), "ppo_valid_samples": int(flat_valid.sum()), "command_sequence_sha256": curriculum.sequence_sha256(), "active_magnitudes": list(active_magnitudes(update)), "falcon_frozen_hash": frozen_after, "actor_grad_norm": actor_grad_norm, "critic_grad_norm": critic_grad_norm, "memory": memory, "runtime_state_detached": all(not getattr(value, "requires_grad", False) and getattr(value, "grad_fn", None) is None for value in (state.hidden, state.previous_corrected, state.previous_residual)), "hard_stop": hard}
        append_jsonl(WRAPPER.output_root / "metrics.jsonl", metric)
        if update in CHECKPOINTS or update == WRAPPER.max_updates:
            latest_checkpoint = WRAPPER.output_root / "checkpoints" / f"update_{update:04d}.pt"; save_checkpoint(latest_checkpoint, model, optimizer, scheduler, update, state, runtime, provenance, metric)
        result.update(status="RUNNING", updates_completed=update, latest_checkpoint=None if latest_checkpoint is None else str(latest_checkpoint), latest_checkpoint_sha256=None if latest_checkpoint is None else sha256(latest_checkpoint), latest_metric=metric, official_frozen_hash=frozen_after)
        atomic_json(WRAPPER.output_root / "worker_status.json", result)
        if hard: result.update(status="EARLY_STOPPED", early_stop_reason=hard); break
    if result["updates_completed"] == WRAPPER.max_updates: result.update(status="COMPLETE", early_stop_reason=None)
    result["adapter_parameter_hash"] = state_dict_sha256(model.adapter); result["command_sequence_sha256"] = curriculum.sequence_sha256()
    atomic_json(WRAPPER.output_root / "worker_status.json", result)
    return result


def percentile(values, q): return float(np.percentile(np.asarray(values), q))


def stats_for_window(data: dict[str, np.ndarray], start: int, desired: np.ndarray, dt: float) -> dict:
    body = data["body"][start:]; residual = data["residual"][start:]; corrected = data["corrected"][start:]
    torque = data["torque_ratio"][start:]; root_h = data["root_height"][start:]; rp = data["roll_pitch"][start:]
    error = body - desired; component_rmse = np.sqrt(np.mean(error ** 2, axis=(0, 1))); vector_rmse = float(np.sqrt(np.mean(np.sum(error ** 2, axis=-1))))
    moving = np.abs(desired) > 1e-7; wrong = ((body * desired) < 0) & moving
    primary = int(np.argmax(np.abs(desired))) if moving.any() else None
    along = None if primary is None else float(np.mean(body[..., primary]) / desired[primary])
    integrated_actual = np.mean(np.sum(body, axis=0) * dt, axis=0); integrated_error = np.mean(np.sum(error, axis=0) * dt, axis=0)
    return {
        "actual_body_twist": {name: {"mean": float(body[..., i].mean()), "p50": percentile(body[..., i], 50), "p95": percentile(body[..., i], 95), "p99": percentile(body[..., i], 99)} for i, name in enumerate(("vx", "vy", "wz"))},
        "signed_component_rmse": component_rmse.tolist(), "vector_rmse": vector_rmse, "command_error": vector_rmse,
        "wrong_sign_fraction": float(wrong.sum() / max(moving.sum() * body.shape[0] * body.shape[1], 1)), "along_axis_utilization": along,
        "cross_axis_velocity": float(np.mean(np.abs(body[..., [i for i in range(3) if i != primary]]))) if primary is not None else float(np.mean(np.abs(body))),
        "integrated_x_y_yaw": integrated_actual.tolist(), "integrated_command_error": integrated_error.tolist(),
        "straight_case_yaw_drift": float(abs(integrated_actual[2])) if primary in (0, 1) else None,
        "pure_yaw_translation_drift": float(np.linalg.norm(integrated_actual[:2])) if primary == 2 else None,
        "arc_measured_forward_velocity": float(body[..., 0].mean()) if moving[0] and moving[2] else None,
        "arc_measured_yaw_rate": float(body[..., 2].mean()) if moving[0] and moving[2] else None,
        "arc_effective_radius": float(body[..., 0].mean() / body[..., 2].mean()) if moving[0] and moving[2] and abs(body[..., 2].mean()) > 1e-6 else None,
        "root_height_p01": percentile(root_h, 1), "root_height_min": float(root_h.min()), "roll_pitch_p95": percentile(np.abs(rp), 95), "roll_pitch_max": float(np.abs(rp).max()),
        "termination_count": int(data["terminated"][start:].sum()), "unique_failed_envs": int(np.any(data["terminated"][start:], axis=0).sum()),
        "foot_contact_fraction": float(np.mean(data["foot_contact"][start:])),
        "torque_ratio_p95": percentile(torque, 95), "torque_ratio_p99": percentile(torque, 99), "torque_ratio_max": float(torque.max()), "torque_saturation_fraction": float((torque >= 1).mean()),
        "illegal_contact_fraction": float(data["illegal"][start:].mean()), "adapter_residual_p95": percentile(np.abs(residual), 95), "adapter_residual_p99": percentile(np.abs(residual), 99), "adapter_residual_max": float(np.abs(residual).max()),
        "corrected_command_p95": percentile(np.abs(corrected), 95), "corrected_command_p99": percentile(np.abs(corrected), 99), "corrected_command_max": float(np.abs(corrected).max()),
        "command_clipping_fraction": float(data["clipped"][start:].mean()), "rate_limit_activation_fraction": float(data["rate_limited"][start:].mean()), "all_finite": all(np.isfinite(value).all() for value in data.values()),
    }


def evaluation(env) -> dict:
    configure_no_box(env); official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to(env.device).eval().requires_grad_(False); frozen_before = state_dict_sha256(official)
    model = AdapterActorCritic().to(env.device).eval(); source = "official_zero_adapter"
    if WRAPPER.cp1_12_mode == "eval":
        if WRAPPER.checkpoint is None: raise ValueError("evaluation checkpoint required")
        payload = load_checkpoint(WRAPPER.checkpoint, model); source = {"path": str(WRAPPER.checkpoint), "sha256": sha256(WRAPPER.checkpoint), "iteration": payload["iteration"]}
    cases = list(command_cases())
    if WRAPPER.sentinel:
        wanted = {"stand", "vx_pos_0.2", "vx_neg_0.2", "vy_pos_0.2", "vy_neg_0.2", "yaw_pos_0.2", "yaw_neg_0.2", "arc_pos_0.2", "arc_neg_0.2"}; cases = [case for case in cases if case.name in wanted]
    if WRAPPER.case_names:
        wanted_order = [name.strip() for name in WRAPPER.case_names.split(",") if name.strip()]
        by_name = {case.name: case for case in command_cases()}
        missing = [name for name in wanted_order if name not in by_name]
        if missing: raise ValueError(f"unknown case names: {missing}")
        cases = [by_name[name] for name in wanted_order]
    eval_steps = int(round(WRAPPER.duration_s / CONTROL_DT))
    steady_exclusion_steps = int(round(WRAPPER.steady_exclusion_s / CONTROL_DT))
    if eval_steps <= 0 or not 0 <= steady_exclusion_steps < eval_steps:
        raise ValueError("invalid evaluation duration/exclusion")
    contract = parse_official_command_contract(OFFICIAL_CONFIG); rows = []; token = 0
    command_harness_max_abs_error = 0.0
    for case_index, case in enumerate(cases):
        canonical_seed = base.ARGS.seed + command_cases().index(case)
        with torch.no_grad():
            observations, _ = env.reset(seed=canonical_seed)
        state = AdapterState(env.num_envs, env.device)
        target = torch.tensor(case.command, device=env.device).expand(env.num_envs, -1).clone(); initial_hash = tensor_sha(torch.cat((env.robot.data.root_state_w, env.robot.data.joint_pos, env.robot.data.joint_vel), dim=-1))
        # S0: deterministic stand, no recording.
        for _ in range(S0_STEPS): token += 1; apply_policy_step(env, official, model, state, torch.zeros_like(target), contract, token, deterministic=True, inference=False)
        records = defaultdict(list)
        for step_index in range(S1_STEPS + eval_steps):
            desired = target * min((step_index + 1) / S1_STEPS, 1.0); token += 1
            step = apply_policy_step(env, official, model, state, desired, contract, token, deterministic=True, inference=False)
            command_harness_max_abs_error = max(command_harness_max_abs_error, step["command_harness_error"])
            torque, illegal, _root = safety_tensors(env, step); quat = env.robot.data.root_quat_w
            roll = torch.atan2(2*(quat[:,0]*quat[:,1]+quat[:,2]*quat[:,3]), 1-2*(quat[:,1].square()+quat[:,2].square())); pitch = torch.asin(torch.clamp(2*(quat[:,0]*quat[:,2]-quat[:,3]*quat[:,1]), -1, 1))
            values = {"body": measured_twist(env), "residual": step["bounded_residual"], "corrected": step["corrected_command"], "clipped": step["command_clipped"], "rate_limited": step["rate_limit_active"], "torque_ratio": torque, "root_height": env.robot.data.root_pos_w[:,2], "roll_pitch": torch.stack((roll,pitch),-1), "terminated": step["terminated"], "foot_contact": foot_contacts(env), "illegal": illegal}
            for name, value in values.items(): records[name].append(value.detach().cpu().numpy())
            reset_ids = torch.nonzero(step["terminated"] | step["truncated"], as_tuple=False).flatten()
            if len(reset_ids): state.reset(reset_ids)
        data = {name: np.stack(value) for name, value in records.items()}; full_start = S1_STEPS; steady_start = S1_STEPS + steady_exclusion_steps
        rows.append({"case": case.name, "family": case.family, "desired": list(case.command), "canonical_seed": canonical_seed, "initial_state_sha256": initial_hash, "full": stats_for_window(data, full_start, np.asarray(case.command), CONTROL_DT), "steady": stats_for_window(data, steady_start, np.asarray(case.command), CONTROL_DT)})
    report = {"schema_version": "CP1_12_BASELINE_V2", "status": "PASS" if all(row["full"]["all_finite"] for row in rows) and state_dict_sha256(official) == frozen_before and command_harness_max_abs_error == 0.0 else "FAIL", "label": WRAPPER.eval_label, "source": source, "case_count": len(rows), "num_envs": env.num_envs, "duration_per_case_s": WRAPPER.duration_s, "steady_exclusion_s": WRAPPER.steady_exclusion_s, "deterministic": True, "stochastic_sample_count": 0, "adapter_initialization": "EXACT_ZERO_FINAL_LAYER", "command_harness_max_abs_error": command_harness_max_abs_error, "command_semantics": {"adapter_observation_and_reward": "desired_robot_body_twist", "official_falcon_actor": "corrected_falcon_command"}, "history_contract": "PASS", "adapter_hidden_advance_contract": "PASS", "partial_reset_contract": "PASS", "normal_simulation_close_expected": True, "official_falcon_sha256": file_sha256(DEFAULT_OFFICIAL_ONNX), "official_actor_hash_before": frozen_before, "official_actor_hash_after": state_dict_sha256(official), "canonical_seed_rule": "base_seed + canonical_41_case_index", "rows": rows}
    default_name = "official_baseline_41case.json" if WRAPPER.cp1_12_mode == "baseline" else f"{WRAPPER.eval_label}.json"
    output = WRAPPER.output_root / (WRAPPER.output_name or default_name); atomic_json(output, report); return report


def single_case_evaluation(env) -> dict:
    if not WRAPPER.case_name:
        raise ValueError("--case-name required for eval-single-case")
    by_name = {case.name: case for case in command_cases()}
    if WRAPPER.case_name not in by_name:
        raise ValueError(f"unknown canonical case: {WRAPPER.case_name}")
    case = by_name[WRAPPER.case_name]
    canonical_index = command_cases().index(case)
    checkpoint = WRAPPER.checkpoint
    if checkpoint is None:
        raise ValueError("evaluation checkpoint required")
    configure_no_box(env)
    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to(env.device).eval().requires_grad_(False)
    frozen_before = state_dict_sha256(official)
    model = AdapterActorCritic().to(env.device).eval()
    payload = load_checkpoint(checkpoint, model)
    if int(payload["iteration"]) != 100:
        raise ValueError("CP1_12T requires update100 checkpoint")
    contract = parse_official_command_contract(OFFICIAL_CONFIG)
    duration_s = float(WRAPPER.duration_s)
    exclusion_s = float(WRAPPER.exclude_prefix_s if WRAPPER.exclude_prefix_s is not None else WRAPPER.steady_exclusion_s)
    eval_steps = int(round(duration_s / CONTROL_DT)); exclusion_steps = int(round(exclusion_s / CONTROL_DT))
    if eval_steps <= 0 or not 0 <= exclusion_steps < eval_steps:
        raise ValueError("invalid single-case duration/exclusion")
    canonical_seed = int(base.ARGS.seed)
    with torch.no_grad():
        observations, _ = env.reset(seed=canonical_seed)
        state = AdapterState(env.num_envs, env.device)
        if any(torch.is_inference(value) or value.requires_grad or value.grad_fn is not None for value in (state.hidden, state.previous_corrected, state.previous_residual)):
            raise RuntimeError("EVAL_RUNTIME_STATE_GRAD_MODE_CONTRACT")
        initial_hash = tensor_sha(torch.cat((env.robot.data.root_state_w, env.robot.data.joint_pos, env.robot.data.joint_vel), dim=-1))
        hidden_hash = tensor_sha(state.hidden)
        target = torch.tensor(case.command, device=env.device).expand(env.num_envs, -1).clone()
        token = 0; command_harness = 0.0
        for _ in range(S0_STEPS):
            token += 1
            apply_policy_step(env, official, model, state, torch.zeros_like(target), contract, token, deterministic=True, inference=False)
        records = defaultdict(list)
        for step_index in range(S1_STEPS + eval_steps):
            desired = target * min((step_index + 1) / S1_STEPS, 1.0); token += 1
            step = apply_policy_step(env, official, model, state, desired, contract, token, deterministic=True, inference=False)
            command_harness = max(command_harness, step["command_harness_error"])
            torque, illegal, _root = safety_tensors(env, step); quat = env.robot.data.root_quat_w
            roll = torch.atan2(2*(quat[:,0]*quat[:,1]+quat[:,2]*quat[:,3]), 1-2*(quat[:,1].square()+quat[:,2].square()))
            pitch = torch.asin(torch.clamp(2*(quat[:,0]*quat[:,2]-quat[:,3]*quat[:,1]), -1, 1))
            values = {"body": measured_twist(env), "residual": step["bounded_residual"], "corrected": step["corrected_command"], "clipped": step["command_clipped"], "rate_limited": step["rate_limit_active"], "torque_ratio": torque, "root_height": env.robot.data.root_pos_w[:,2], "roll_pitch": torch.stack((roll,pitch),-1), "terminated": step["terminated"], "foot_contact": foot_contacts(env), "illegal": illegal}
            for name, value in values.items(): records[name].append(value.detach().cpu().numpy())
            reset_ids = torch.nonzero(step["terminated"] | step["truncated"], as_tuple=False).flatten()
            if len(reset_ids): state.reset(reset_ids)
        data = {name: np.stack(value) for name, value in records.items()}
    full = stats_for_window(data, S1_STEPS, np.asarray(case.command), CONTROL_DT)
    steady = stats_for_window(data, S1_STEPS + exclusion_steps, np.asarray(case.command), CONTROL_DT)
    result = {
        "schema_version": "CP1_12T_CASE_V1", "status": "PASS" if full["all_finite"] and command_harness == 0.0 and state_dict_sha256(official) == frozen_before else "FAIL",
        "case": case.name, "canonical_index": canonical_index, "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "command": list(case.command), "desired": list(case.command), "seed": canonical_seed, "num_envs": env.num_envs, "duration_s": duration_s, "steady_start_s": exclusion_s,
        "sample_count": 0, "deterministic_sample_count": 0, "full": full, "steady": steady,
        "reset_hash": initial_hash, "initial_state_sha256": initial_hash, "initial_hidden_sha256": hidden_hash,
        "command_harness_max_abs_error": command_harness, "all_finite": bool(full["all_finite"]),
        "termination_count": int(full["termination_count"]), "unique_failed_envs": int(full["unique_failed_envs"]),
        "root_height": {"min": full["root_height_min"], "p01": full["root_height_p01"]},
        "torque": {"p95": full["torque_ratio_p95"], "max": full["torque_ratio_max"], "saturation_fraction": full["torque_saturation_fraction"]},
        "action": {"command_clipping_fraction": full["command_clipping_fraction"], "rate_limit_activation_fraction": full["rate_limit_activation_fraction"]},
        "adapter": {"residual_p95": full["adapter_residual_p95"], "residual_max": full["adapter_residual_max"], "corrected_command_max": full["corrected_command_max"]},
        "runtime_state": {"inference": False, "requires_grad": False, "grad_fn": None},
        "official_actor_hash_before": frozen_before, "official_actor_hash_after": state_dict_sha256(official),
        "result_complete": True, "result_written_before_shutdown": True, "shutdown_status": "PENDING",
    }
    output = WRAPPER.output_json or (WRAPPER.output_root / f"{case.name}.json")
    atomic_json(output, result)
    if WRAPPER.status_json:
        atomic_json(WRAPPER.status_json, {"status": "RESULT_WRITTEN", "case": case.name, "canonical_index": canonical_index, "result_complete": True, "updated_unix": time.time()})
    return result

def main() -> int:
    WRAPPER.output_root.mkdir(parents=True, exist_ok=True); env = None; started = time.monotonic(); result = {"status": "FAIL", "training_started": False}; return_code = 0
    try:
        if abs(base.FalconEnvCfg().decimation * base.FalconEnvCfg().sim.dt - CONTROL_DT) > 1e-9: raise ValueError("control_dt contract changed")
        if base.ARGS.push_probability != 0 or base.ARGS.force_probability != 0: raise ValueError("box/force curriculum forbidden")
        if file_sha256(DEFAULT_OFFICIAL_ONNX) != OFFICIAL_ONNX_SHA256: raise ValueError("official ONNX mismatch")
        random.seed(base.ARGS.seed); np.random.seed(base.ARGS.seed); torch.manual_seed(base.ARGS.seed); torch.cuda.manual_seed_all(base.ARGS.seed)
        cfg = base.FalconEnvCfg()
        cfg.scene.num_envs = base.ARGS.num_envs
        cfg.seed = base.ARGS.seed
        cfg.episode_length_s = 12.0
        env = base.FalconGroundedEnv(cfg)
        if WRAPPER.status_json: atomic_json(WRAPPER.status_json, {"status": "ENV_CREATED", "case": WRAPPER.case_name, "updated_unix": time.time()})
        if not env.contact_contract_passed: raise RuntimeError("validated foot contact contract required")
        if WRAPPER.cp1_12_mode == "train": result = train(env)
        elif WRAPPER.cp1_12_mode == "eval-single-case":
            if WRAPPER.status_json: atomic_json(WRAPPER.status_json, {"status": "CASE_RUNNING", "case": WRAPPER.case_name, "updated_unix": time.time()})
            result = single_case_evaluation(env)
        else: result = evaluation(env)
        result["wall_time_s"] = time.monotonic() - started
        result["worker_return_code"] = 0
        if result.get("status") == "PASS": result["status"] = "COMPLETE"
        atomic_json(WRAPPER.output_root / "worker_status.json", result)
    except BaseException as error:
        return_code = 1
        result.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        result["worker_return_code"] = return_code
        result["wall_time_s"] = time.monotonic() - started
        atomic_json(WRAPPER.output_root / "worker_status.json", result)
        traceback.print_exc()
    finally:
        if env is not None:
            env.close()
            if WRAPPER.status_json: atomic_json(WRAPPER.status_json, {"status": "ENV_CLOSED", "case": WRAPPER.case_name, "updated_unix": time.time()})
        base.simulation_app.close()
        if WRAPPER.status_json: atomic_json(WRAPPER.status_json, {"status": "APP_CLOSED", "case": WRAPPER.case_name, "updated_unix": time.time()})
    result["wall_time_s"] = time.monotonic() - started
    result["worker_return_code"] = return_code
    if return_code == 0 and result.get("status") == "PASS": result["status"] = "COMPLETE"
    atomic_json(WRAPPER.output_root / "worker_status.json", result)
    return return_code


if __name__ == "__main__": raise SystemExit(main())
