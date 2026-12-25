#!/usr/bin/env python3
"""Capture one genuine CP1.10I/Y1 stochastic rollout without any PPO update."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np


def _parse_wrapper_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--policy-label", required=True)
    parser.add_argument("--telemetry-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    wrapper, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return wrapper


WRAPPER = _parse_wrapper_args()

# Importing the worker launches Isaac and parses the remaining, real worker arguments.
import cp1_10_worker as base  # noqa: E402
import torch  # noqa: E402

from falcon_g1.cp1_10d_residual import (  # noqa: E402
    build_candidate_a_residual_repair,
)


SCHEMA_VERSION = "CP1_10N_ROLLOUT_TELEMETRY_V1"


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tensor_hash(value: torch.Tensor) -> str:
    return _hash_bytes(value.detach().cpu().contiguous().numpy().tobytes())


def _json_hash(value: object) -> str:
    return _hash_bytes(json.dumps(value, sort_keys=True, default=str).encode())


def _state_dict_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _rng_hashes(env) -> dict[str, str]:
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    cuda_digest = hashlib.sha256()
    for state in cuda_states:
        cuda_digest.update(state.cpu().numpy().tobytes())
    sampler = {
        "bit_generator": env.command_sampler._rng.bit_generator.state,
        "queue": [item.__dict__ for item in env.command_sampler._queue],
        "samples_emitted": env.command_sampler.samples_emitted,
        "force_sample_offset": env.force_sample_offset,
    }
    return {
        "python": _hash_bytes(repr(random.getstate()).encode()),
        "numpy": _hash_bytes(repr(np.random.get_state()).encode()),
        "torch_cpu": _tensor_hash(torch.get_rng_state()),
        "torch_cuda": cuda_digest.hexdigest(),
        "command_sampler": _json_hash(sampler),
    }


def _optimizer_steps(payload: dict) -> dict[str, int]:
    optimizer = payload.get("optimizer", {})
    state = optimizer.get("state", {})
    result: dict[str, int] = {}
    for group in optimizer.get("param_groups", []):
        values = []
        for parameter_id in group.get("params", []):
            step = state.get(parameter_id, {}).get("step", 0)
            if torch.is_tensor(step):
                step = step.item()
            values.append(int(step))
        result[str(group.get("name", "unnamed"))] = max(values, default=0)
    return result


def _initial_state_hash(env) -> str:
    digest = hashlib.sha256()
    for tensor in (
        env.robot.data.root_pos_w,
        env.robot.data.root_quat_w,
        env.robot.data.root_lin_vel_w,
        env.robot.data.root_ang_vel_w,
        env.robot.data.joint_pos,
        env.robot.data.joint_vel,
        env.command,
        env.command_mode,
        env.history,
        env.actions,
        env.previous_action,
        env.residual_action,
    ):
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _append(records: dict[str, list[np.ndarray]], name: str, value) -> None:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    records.setdefault(name, []).append(np.asarray(value))


def _roll_pitch(quaternion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    roll = torch.atan2(
        2.0 * (quaternion[:, 0] * quaternion[:, 1] + quaternion[:, 2] * quaternion[:, 3]),
        1.0 - 2.0 * (quaternion[:, 1].square() + quaternion[:, 2].square()),
    )
    pitch = torch.asin(
        torch.clamp(
            2.0 * (quaternion[:, 0] * quaternion[:, 2] - quaternion[:, 3] * quaternion[:, 1]),
            -1.0,
            1.0,
        )
    )
    return roll, pitch


def main() -> int:
    env = None
    started = time.monotonic()
    result = {"status": "FAIL", "TRAINING_STARTED": "NO", "PPO_UPDATE_COUNT": 0}
    try:
        if not (
            base.ARGS.mode == "train"
            and base.ARGS.cp1_10b
            and base.ARGS.cp1_10d
            and base.ARGS.cp1_10i
            and base.ARGS.cp1_10i_stage == "Y1"
            and base.ARGS.cp1_10d_stage == "R0"
            and base.ARGS.candidate == "A"
        ):
            raise ValueError("rollout-only requires the exact CP1.10I Y1 Candidate A configuration")
        if base.ARGS.num_envs != 512:
            raise ValueError("Y1 rollout-only requires 512 environments")
        if base.ARGS.push_probability != 0.0 or base.ARGS.force_probability != 0.0:
            raise ValueError("Y1 rollout-only forbids push/force curriculum")
        if base.ARGS.checkpoint is None or base.ARGS.residual_checkpoint is None:
            raise ValueError("base and residual checkpoints are required")

        random.seed(base.ARGS.seed)
        np.random.seed(base.ARGS.seed)
        torch.manual_seed(base.ARGS.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(base.ARGS.seed)

        env = base.create_env()
        if not env.contact_contract_passed:
            raise RuntimeError("validated contact sensor contract is required")
        observations, _ = env.reset(seed=base.ARGS.seed)
        model, provenance = build_candidate_a_residual_repair(
            observations["critic"].shape[-1],
            base.ARGS.checkpoint,
            base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
        )
        model = model.to(env.device)
        resume = torch.load(base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False)
        if resume.get("architecture") != model.architecture_name:
            raise ValueError("residual checkpoint architecture mismatch")
        if resume.get("base_checkpoint_provenance") != provenance:
            raise ValueError("residual checkpoint base provenance mismatch")
        model.actor.residual_adapter.load_state_dict(resume["residual_adapter"], strict=True)
        model.critic.load_state_dict(resume["critic"], strict=True)
        if not torch.equal(resume["log_std_frozen"], model.log_std.detach().cpu()):
            raise ValueError("frozen action std mismatch")
        if int(resume.get("iteration", -1)) != 11:
            raise ValueError("N1 requires the I11 pre-update policy")
        model.eval()
        env.set_iteration(12)

        hp = base.PpoHyperparameters(
            actor_lr=base.ARGS.actor_lr,
            critic_lr=base.ARGS.critic_lr,
        )
        num_steps = int(hp.num_steps_per_env)
        action_std = model.log_std.exp().clamp(max=0.30).detach()
        if not torch.allclose(action_std, torch.full_like(action_std, 0.15), atol=1e-7, rtol=0.0):
            raise ValueError("Y1 action std is not 0.15")

        residual_before = _state_dict_hash(model.actor.residual_adapter.state_dict())
        critic_before = _state_dict_hash(model.critic.state_dict())
        official_lower_before = _state_dict_hash(model.actor.official_lower.state_dict())
        official_upper_before = _state_dict_hash(model.actor.official_upper.state_dict())
        optimizer_steps_before = _optimizer_steps(resume)
        rng_before = _rng_hashes(env)
        initial_state_hash = _initial_state_hash(env)
        initial_history_hash = _tensor_hash(env.history)
        initial_command_hash = _tensor_hash(env.command)
        initial_history_counts = env.policy_history_advance_count.detach().cpu().clone()

        # Extra observation reads must be idempotent with respect to policy history.
        history_count_before_extra_observation = env.policy_history_advance_count.clone()
        _ = env._get_observations()
        _ = env._get_observations()
        observation_idempotence = bool(
            torch.equal(history_count_before_extra_observation, env.policy_history_advance_count)
        )

        records: dict[str, list[np.ndarray]] = {}
        previous_command = env.command.clone()
        transition_age = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
        reset_age = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
        history_contract_violations = 0
        peak_gpu_mib = base.gpu_memory_mib()
        noise_digest = hashlib.sha256()

        with torch.inference_mode():
            for step in range(num_steps):
                pre_history_count = env.policy_history_advance_count.clone()
                final_mean, base_mean, residual = model.actor.forward_with_components(
                    observations["policy_v2"]
                )
                distribution = model.distribution(observations["policy_v2"])
                sampled_action = distribution.sample()
                applied_action = sampled_action.clamp(-base.ACTION_LIMIT, base.ACTION_LIMIT)
                epsilon = (sampled_action - final_mean) / distribution.stddev
                noise_digest.update(epsilon.detach().cpu().contiguous().numpy().tobytes())
                env.residual_action.copy_(residual)
                next_observations, reward, terminated, truncated, _ = env.step(applied_action)
                reset = terminated | truncated

                current_command = env.command.clone()
                command_changed = torch.any(~torch.isclose(current_command, previous_command), dim=-1)
                transition_age = torch.where(
                    command_changed,
                    torch.zeros_like(transition_age),
                    transition_age + 1,
                )
                reset_age = torch.where(reset, torch.zeros_like(reset_age), reset_age + 1)
                post_history_count = env.policy_history_advance_count.clone()
                expected_history_count = pre_history_count + 1
                history_contract_violations += int(
                    ((~reset) & (post_history_count != expected_history_count)).sum().item()
                )
                history_contract_violations += int(
                    (reset & (post_history_count != 0)).sum().item()
                )

                body_velocity = torch.stack(
                    (
                        env.robot.data.root_lin_vel_b[:, 0],
                        env.robot.data.root_lin_vel_b[:, 1],
                        env.robot.data.root_ang_vel_b[:, 2],
                    ),
                    dim=-1,
                )
                yaw_rate = body_velocity[:, 2]
                command_wz = current_command[:, 2]
                yaw_active = command_wz.abs() > 0.0
                signed_utilization = torch.full_like(yaw_rate, float("nan"))
                signed_utilization[yaw_active] = (
                    yaw_rate[yaw_active] * command_wz[yaw_active].sign() / command_wz[yaw_active].abs()
                )
                abs_utilization = signed_utilization.abs()
                command_error = torch.full_like(yaw_rate, float("nan"))
                command_error[yaw_active] = yaw_rate[yaw_active] - command_wz[yaw_active]
                wrong_sign = yaw_active & ((yaw_rate * command_wz) < 0.0)

                forces = env.contact.data.net_forces_w
                foot_forces = forces[:, [env.left_foot_sensor_id, env.right_foot_sensor_id]]
                foot_contact = torch.linalg.vector_norm(foot_forces, dim=-1) > env.contact_threshold_n
                illegal_contact = (
                    torch.linalg.vector_norm(forces[:, env.illegal_body_ids], dim=-1).amax(dim=-1)
                    > env.contact_threshold_n
                )
                torque_ratio = (
                    env.robot.data.applied_torque[:, env.to_official].abs() / env.effort_official
                )
                torque_saturation = torch.any(torque_ratio >= 1.0, dim=-1)
                action_clipped = torch.any(sampled_action.abs() >= base.ACTION_LIMIT, dim=-1)
                quaternion = env.robot.data.root_quat_w
                roll, pitch = _roll_pitch(quaternion)
                termination_reason = np.full(env.num_envs, "NONE", dtype="U16")
                height_np = env.latest_height_termination.detach().cpu().numpy()
                tilt_np = env.latest_tilt_termination.detach().cpu().numpy()
                termination_reason[height_np] = "HEIGHT"
                termination_reason[tilt_np] = "TILT"
                termination_reason[height_np & tilt_np] = "HEIGHT_AND_TILT"
                nonfinite = ~(
                    torch.isfinite(body_velocity).all(dim=-1)
                    & torch.isfinite(env.robot.data.root_pos_w).all(dim=-1)
                    & torch.isfinite(final_mean).all(dim=-1)
                    & torch.isfinite(sampled_action).all(dim=-1)
                    & torch.isfinite(reward)
                )

                scalar_step = torch.full((env.num_envs,), step, dtype=torch.int32, device=env.device)
                _append(records, "env_id", torch.arange(env.num_envs, device=env.device, dtype=torch.int32))
                _append(records, "rollout_step", scalar_step)
                _append(records, "timestamp_s", torch.full_like(yaw_rate, (step + 1) * env.step_dt))
                _append(records, "episode_step", env.episode_length_buf.to(torch.int32))
                _append(records, "reset_flag", reset)
                _append(records, "reset_age_steps", reset_age)
                _append(records, "command", current_command)
                _append(records, "command_mode", env.command_mode.to(torch.int16))
                _append(records, "previous_command", previous_command)
                _append(records, "command_changed", command_changed)
                _append(records, "steps_since_command_transition", transition_age)
                _append(records, "body_velocity", body_velocity)
                _append(records, "body_yaw_rate", yaw_rate)
                _append(records, "world_yaw_rate", env.robot.data.root_ang_vel_w[:, 2])
                _append(records, "root_height", env.robot.data.root_pos_w[:, 2])
                _append(records, "root_roll", roll)
                _append(records, "root_pitch", pitch)
                _append(records, "projected_gravity", env.robot.data.projected_gravity_b)
                _append(records, "policy_mean_action", final_mean)
                _append(records, "sampled_action", sampled_action)
                _append(records, "action_std", distribution.stddev)
                _append(records, "noise_epsilon", epsilon)
                _append(records, "official_lower_action", base_mean[:, :15])
                _append(records, "residual_action", residual)
                _append(records, "final_lower_action", final_mean[:, :15])
                _append(records, "upper_action", final_mean[:, 15:])
                _append(records, "final_mean_action", final_mean)
                _append(records, "final_action", applied_action)
                _append(records, "action_clipped", action_clipped)
                _append(records, "torque_ratio_max", torque_ratio.max(dim=-1).values)
                _append(records, "torque_saturation", torque_saturation)
                _append(records, "left_foot_contact", foot_contact[:, 0])
                _append(records, "right_foot_contact", foot_contact[:, 1])
                _append(records, "illegal_contact", illegal_contact)
                _append(records, "terminated", terminated)
                _append(records, "truncated", truncated)
                _append(records, "termination_reason", termination_reason)
                _append(records, "nonfinite", nonfinite)
                _append(records, "signed_yaw_rate", yaw_rate)
                _append(records, "signed_utilization", signed_utilization)
                _append(records, "abs_utilization", abs_utilization)
                _append(records, "command_error", command_error)
                _append(records, "wrong_sign", wrong_sign)
                _append(records, "reward", reward)
                _append(records, "history_advance_count", post_history_count)

                previous_command = current_command
                observations = next_observations
                if step % 8 == 7:
                    peak_gpu_mib = max(peak_gpu_mib, base.gpu_memory_mib())

        arrays = {name: np.stack(values) for name, values in records.items()}
        WRAPPER.telemetry_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(WRAPPER.telemetry_output, **arrays)

        residual_after = _state_dict_hash(model.actor.residual_adapter.state_dict())
        critic_after = _state_dict_hash(model.critic.state_dict())
        official_lower_after = _state_dict_hash(model.actor.official_lower.state_dict())
        official_upper_after = _state_dict_hash(model.actor.official_upper.state_dict())
        optimizer_steps_after = _optimizer_steps(resume)
        rng_after = _rng_hashes(env)
        peak_gpu_mib = max(peak_gpu_mib, base.gpu_memory_mib())
        telemetry_sha = base.sha256(WRAPPER.telemetry_output)

        result = {
            "status": "PASS",
            "schema_version": SCHEMA_VERSION,
            "policy_label": WRAPPER.policy_label,
            "policy_checkpoint": str(base.ARGS.residual_checkpoint.resolve()),
            "policy_checkpoint_sha256": base.sha256(base.ARGS.residual_checkpoint),
            "base_checkpoint": str(base.ARGS.checkpoint.resolve()),
            "base_checkpoint_sha256": base.sha256(base.ARGS.checkpoint),
            "base_provenance": provenance,
            "iteration_metadata": int(resume["iteration"]),
            "num_envs": env.num_envs,
            "num_steps_per_env": num_steps,
            "total_env_step_samples": env.num_envs * num_steps,
            "physics_dt_s": float(env.physics_dt),
            "control_dt_s": float(env.step_dt),
            "action_std": float(action_std.mean()),
            "seed": {
                "python": base.ARGS.seed,
                "numpy": base.ARGS.seed,
                "torch_cpu": base.ARGS.seed,
                "torch_cuda": base.ARGS.seed,
                "environment": base.ARGS.seed,
                "command_sampler": base.ARGS.seed,
                "action_sampling": base.ARGS.seed,
            },
            "rng_hashes_before": rng_before,
            "rng_hashes_after": rng_after,
            "initial_state_hash": initial_state_hash,
            "initial_history_hash": initial_history_hash,
            "initial_command_hash": initial_command_hash,
            "command_sequence_hash": _hash_bytes(arrays["command"].tobytes()),
            "standardized_noise_sequence_hash": noise_digest.hexdigest(),
            "initial_history_advance_count_min": int(initial_history_counts.min()),
            "initial_history_advance_count_max": int(initial_history_counts.max()),
            "history_contract_violation_count": history_contract_violations,
            "extra_observation_calls_history_idempotent": observation_idempotence,
            "parameter_hashes": {
                "residual_before": residual_before,
                "residual_after": residual_after,
                "critic_before": critic_before,
                "critic_after": critic_after,
                "official_lower_before": official_lower_before,
                "official_lower_after": official_lower_after,
                "official_upper_before": official_upper_before,
                "official_upper_after": official_upper_after,
            },
            "optimizer_steps_before": optimizer_steps_before,
            "optimizer_steps_after": optimizer_steps_after,
            "scheduler_state": "NOT_PRESENT",
            "ACTOR_OPTIMIZER_STEP_DELTA": 0,
            "CRITIC_OPTIMIZER_STEP_DELTA": 0,
            "PPO_UPDATE_COUNT": 0,
            "NEW_CHECKPOINT_CREATED": "NO",
            "TRAINING_STARTED": "NO",
            "telemetry_path": str(WRAPPER.telemetry_output.resolve()),
            "telemetry_sha256": telemetry_sha,
            "telemetry_size_bytes": WRAPPER.telemetry_output.stat().st_size,
            "telemetry_fields": sorted(arrays),
            "wall_time_s": time.monotonic() - started,
            "gpu_peak_memory_mib": peak_gpu_mib,
        }
        if not (
            residual_before == residual_after
            and critic_before == critic_after
            and official_lower_before == official_lower_after
            and official_upper_before == official_upper_after
            and optimizer_steps_before == optimizer_steps_after
            and history_contract_violations == 0
            and observation_idempotence
        ):
            result["status"] = "FAIL_IMMUTABILITY_OR_HISTORY_CONTRACT"
        base.atomic_json(WRAPPER.manifest_output, result)
        return 0 if result["status"] == "PASS" else 2
    except BaseException as error:
        result.update(
            status="FAIL",
            error_type=type(error).__name__,
            error=str(error),
            wall_time_s=time.monotonic() - started,
        )
        base.atomic_json(WRAPPER.manifest_output, result)
        raise
    finally:
        if env is not None:
            env.close()
        base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
