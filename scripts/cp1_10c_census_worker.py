#!/usr/bin/env python3
"""Run one policy through the frozen 41-case CP1.10C deterministic census."""

from __future__ import annotations

import math
from pathlib import Path
import traceback

import numpy as np
import torch

import cp1_10_worker as base


def load_policy(env):
    observations, _ = env.reset(seed=base.ARGS.seed)
    checkpoint = base.ARGS.checkpoint
    if base.ARGS.cp1_10b and base.ARGS.candidate == "legacy":
        model = base.load_official_actor(base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX).to(env.device)
        return model, "policy", {
            "policy": "official_falcon_onnx",
            "path": str(base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX),
            "sha256": base.sha256(base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX),
            "source_iteration": None,
        }
    if base.ARGS.cp1_10b and base.ARGS.candidate == "A":
        if checkpoint is None:
            raise ValueError("Candidate A census requires --checkpoint")
        model, payload = base.build_v2_model(
            observations["critic"].shape[-1], checkpoint, "A", env.device
        )
        return model, "policy_v2", {
            "policy": f"candidate_A_iteration_{int(payload.get('iteration', -1)):04d}",
            "path": str(checkpoint),
            "sha256": base.sha256(checkpoint),
            "source_iteration": payload.get("iteration"),
        }
    if not base.ARGS.cp1_10b and base.ARGS.candidate == "legacy":
        if checkpoint is None:
            raise ValueError("official Isaac Lab resolver census requires --checkpoint")
        model = base.WarmstartedActorCritic(observations["critic"].shape[-1]).to(env.device)
        payload = base.load_checkpoint(model, checkpoint, load_critic=False)
        return model, "policy", {
            "policy": "official_isaaclab_resolver_checkpoint",
            "path": str(checkpoint),
            "sha256": base.sha256(checkpoint),
            "source_iteration": payload.get("iteration"),
        }
    raise ValueError("CP1.10C census permits only official ONNX, official resolver, or Candidate A")


def sign(value: float, tolerance: float = 1.0e-6) -> int:
    return 1 if value > tolerance else -1 if value < -tolerance else 0


def command_error(data: dict[str, np.ndarray]) -> tuple[dict[str, float], dict[str, list[float]]]:
    requested = data["requested_command"]
    keys = (
        "command_manager_actual_command",
        "actor_command_observation",
        "reward_command",
    )
    errors = {key: float(np.max(np.abs(requested - data[key]))) for key in keys}
    means = {key: data[key].mean(axis=(0, 1)).tolist() for key in keys}
    return errors, means


def summarize_case(
    env,
    name: str,
    desired: tuple[float, float, float],
    duration_s: float,
    termination,
    telemetry_path: Path,
) -> dict:
    data = env.last_telemetry_data
    desired_np = np.asarray(desired, dtype=np.float64)
    body_linear = np.asarray(data["body_linear_velocity"], dtype=np.float64)
    yaw_rate = np.asarray(data["body_yaw_rate"], dtype=np.float64)
    mean_vx = float(body_linear[..., 0].mean())
    mean_vy = float(body_linear[..., 1].mean())
    mean_wz = float(yaw_rate.mean())
    linear_magnitude = float(np.linalg.norm(desired_np[:2]))
    if linear_magnitude > 0.0:
        direction = desired_np[:2] / linear_magnitude
        cross_direction = np.array((-direction[1], direction[0]))
        along = np.sum(body_linear[..., :2] * direction, axis=-1)
        cross = np.sum(body_linear[..., :2] * cross_direction, axis=-1)
        utilization = float(along.mean() / linear_magnitude)
        along_rmse = float(np.sqrt(np.mean(np.square(along - linear_magnitude))))
        cross_rmse = float(np.sqrt(np.mean(np.square(cross))))
    else:
        utilization = float(mean_wz / desired_np[2]) if desired_np[2] else None
        along_rmse = (
            float(np.sqrt(np.mean(np.square(yaw_rate - desired_np[2]))))
            if desired_np[2]
            else float(np.sqrt(np.mean(np.square(body_linear[..., :2]))))
        )
        cross_rmse = float(np.sqrt(np.mean(np.square(body_linear[..., :2]))))
    yaw_utilization = float(mean_wz / desired_np[2]) if desired_np[2] else None
    world_position = np.asarray(data["world_position"], dtype=np.float64)
    displacement = world_position[-1, :, :2] - world_position[0, :, :2]
    displacement_error = displacement - desired_np[:2] * duration_s
    world_yaw = np.unwrap(np.asarray(data["world_yaw"], dtype=np.float64), axis=0)
    yaw_change = world_yaw[-1] - world_yaw[0]
    yaw_error = yaw_change - desired_np[2] * duration_s
    contact = np.asarray(data["foot_contact"], dtype=bool)
    transitions = np.diff(contact.astype(np.int8), axis=0)
    errors, means = command_error(data)
    result = {
        "case": name,
        "duration_s": duration_s,
        "requested_command": list(desired),
        "actual_command": means["command_manager_actual_command"],
        "actor_command": means["actor_command_observation"],
        "reward_command": means["reward_command"],
        "command_harness_errors": errors,
        "command_harness_max_abs_error": max(errors.values()),
        "command_equality": max(errors.values()) <= 1.0e-6,
        "mean_body_vx": mean_vx,
        "mean_body_vy": mean_vy,
        "mean_body_wz": mean_wz,
        "mean_yaw_rate": mean_wz,
        "along_axis_rmse": along_rmse,
        "along_axis_utilization": utilization,
        "yaw_utilization": yaw_utilization,
        "response_sign": {"vx": sign(mean_vx), "vy": sign(mean_vy), "wz": sign(mean_wz)},
        "requested_sign": {"vx": sign(desired[0]), "vy": sign(desired[1]), "wz": sign(desired[2])},
        "cross_axis_rmse": cross_rmse,
        "integrated_x_error_m": float(displacement_error[:, 0].mean()),
        "integrated_y_error_m": float(displacement_error[:, 1].mean()),
        "integrated_yaw_error_rad": float(yaw_error.mean()),
        "termination_events": termination.termination_event_count,
        "unique_failed_envs": len(termination.failed_envs),
        "contact_ratio": {
            "left": float(contact[..., 0].mean()),
            "right": float(contact[..., 1].mean()),
        },
        "contact_transition_events": int(np.count_nonzero(transitions)),
        "liftoff_events": {
            "left": int(np.count_nonzero(transitions[..., 0] == -1)),
            "right": int(np.count_nonzero(transitions[..., 1] == -1)),
        },
        "action_clip_fraction": float(np.asarray(data["action_clip"], dtype=bool).mean()),
        "torque_saturation_fraction": float(np.asarray(data["torque_saturation"], dtype=bool).mean()),
        "all_finite": all(np.isfinite(value).all() for value in data.values()),
        "telemetry_path": str(telemetry_path),
        **termination.summary(),
    }
    result["screening_classification"] = base.classify_census_row(result)
    return result


def run_case(env, model, observation_key, case_index, case, control_steps, duration_label):
    name, desired, mode = case
    command = torch.tensor(desired, device=env.device).expand(env.num_envs, -1).clone()
    modes = torch.full((env.num_envs,), mode, dtype=torch.long, device=env.device)
    env.set_fixed_commands(command, modes)
    observations, _ = env.reset(seed=base.ARGS.seed + case_index)
    telemetry_path = base.ARGS.run_root / "telemetry" / duration_label / f"{name}_200hz.npz"
    env.start_telemetry(command)
    termination = base.TerminationMetrics(env.num_envs, env.step_dt)
    with torch.no_grad():
        for step in range(control_steps):
            actor = model.actor if hasattr(model, "actor") else model
            action = base.bounded_policy_mean(actor(observations[observation_key]), base.ACTION_LIMIT)
            observations, _, terminated, truncated, _ = env.step(action)
            reason = {
                env_id: "height" if bool(env.latest_height_termination[env_id]) else "tilt"
                for env_id in torch.nonzero(
                    env.latest_height_termination | env.latest_tilt_termination, as_tuple=False
                ).flatten().tolist()
            }
            termination.update(terminated.cpu().tolist(), truncated.cpu().tolist(), reason, step)
    env.finish_telemetry(telemetry_path)
    return summarize_case(
        env, name, desired, control_steps * env.step_dt, termination, telemetry_path
    )


def main() -> int:
    if base.ARGS.num_envs != 16:
        raise ValueError("CP1.10C census requires exactly 16 environments")
    if base.ARGS.eval_steps != 250:
        raise ValueError("CP1.10C census requires a five-second 250-step screening run")
    return_code = 1
    env = None
    result = {"status": "FAIL"}
    try:
        torch.manual_seed(base.ARGS.seed)
        env = base.create_env()
        model, observation_key, source = load_policy(env)
        model.eval()
        rows = []
        for case_index, case in enumerate(base.CENSUS_CASES):
            five_second = run_case(
                env, model, observation_key, case_index, case, base.ARGS.eval_steps, "5s"
            )
            classification = five_second["screening_classification"]
            ten_second = None
            if classification in {"PASS", "BORDERLINE"}:
                ten_second = run_case(
                    env, model, observation_key, case_index, case, 500, "10s"
                )
            rows.append(
                {
                    "case": case[0],
                    "command": list(case[1]),
                    "five_second": five_second,
                    "ten_second": ten_second,
                    "confirmation_run": ten_second is not None,
                }
            )
        result = {
            "status": "PASS_CENSUS_COMPLETED",
            "source": source,
            "num_envs": env.num_envs,
            "seed": base.ARGS.seed,
            "case_count": len(rows),
            "five_second_case_count": len(rows),
            "ten_second_confirmation_count": sum(row["confirmation_run"] for row in rows),
            "command_harness_status": "PASS" if all(
                row["five_second"]["command_equality"]
                and (row["ten_second"] is None or row["ten_second"]["command_equality"])
                for row in rows
            ) else "FAIL",
            "rows": rows,
            "normal_close": False,
        }
        return_code = 0
    except BaseException as error:
        traceback.print_exc()
        result.update(
            status="FAIL",
            error_type=type(error).__name__,
            error=str(error),
            normal_close=False,
        )
    finally:
        base.atomic_json(base.ARGS.run_root / "census.json", result)
        if env is not None:
            env.close()
            result["normal_close"] = True
        base.atomic_json(base.ARGS.run_root / "census.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
