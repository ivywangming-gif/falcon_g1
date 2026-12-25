#!/usr/bin/env python3
"""Deterministic Candidate C anchor/yaw gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def _parse_wrapper_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--policy-label", required=True)
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    wrapper, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return wrapper


WRAPPER = _parse_wrapper_args()
import cp1_10_worker as base  # noqa: E402
import torch  # noqa: E402
from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair  # noqa: E402
from falcon_g1.cp1_10o_candidate_c import CandidateCActorCritic  # noqa: E402


CASES = [
    ("stand", (0.0, 0.0, 0.0), "STAND"),
    ("yaw_pos_0.1", (0.0, 0.0, 0.1), "PURE_YAW"),
    ("yaw_neg_0.1", (0.0, 0.0, -0.1), "PURE_YAW"),
    ("yaw_pos_0.2", (0.0, 0.0, 0.2), "PURE_YAW"),
    ("yaw_neg_0.2", (0.0, 0.0, -0.2), "PURE_YAW"),
    ("vx_pos_0.2", (0.2, 0.0, 0.0), "FORWARD"),
]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _load_models(env):
    obs, _ = env.reset(seed=base.ARGS.seed)
    base_repair, provenance = build_candidate_a_residual_repair(
        obs["critic"].shape[-1],
        base.ARGS.checkpoint,
        base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
    )
    i11 = torch.load(base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False)
    base_repair.actor.residual_adapter.load_state_dict(i11["residual_adapter"], strict=True)
    base_repair.critic.load_state_dict(i11["critic"], strict=True)
    baseline = CandidateCActorCritic(base_repair.actor, base_repair.critic).to(env.device)
    baseline.eval()
    candidate = None
    if WRAPPER.candidate_checkpoint is not None:
        candidate = CandidateCActorCritic(base_repair.actor, base_repair.critic).to(env.device)
        payload = torch.load(WRAPPER.candidate_checkpoint, map_location="cpu", weights_only=False)
        if payload.get("architecture") != candidate.architecture_name:
            raise ValueError("Candidate C architecture mismatch")
        candidate.actor.yaw_head.load_state_dict(payload["yaw_head"], strict=True)
        candidate.actor.shared_residual.load_state_dict(payload["shared_residual"], strict=True)
        candidate.critic.load_state_dict(payload["critic"], strict=True)
        candidate.yaw_log_std.data.copy_(payload["yaw_log_std"])
        candidate.eval()
    return obs, baseline, candidate, provenance


def main() -> int:
    env = None
    started = time.monotonic()
    try:
        if base.ARGS.num_envs != 4 or base.ARGS.mode not in {"eval", "census"}:
            raise ValueError("Candidate C gate requires eval/census mode with four envs")
        torch.manual_seed(base.ARGS.seed)
        env = base.create_env()
        if not env.contact_contract_passed:
            raise RuntimeError("validated contact contract is required")
        observations, baseline, candidate, provenance = _load_models(env)
        policy = baseline if candidate is None else candidate
        rows = []
        telemetry_root = WRAPPER.output.parent / "telemetry"
        for case_index, (name, desired, mode_name) in enumerate(CASES):
            command = torch.tensor(desired, device=env.device).expand(env.num_envs, -1).clone()
            modes = torch.full((env.num_envs,), base.MOVEMENT_MODES[mode_name], dtype=torch.long, device=env.device)
            env.set_fixed_commands(command, modes)
            observations, _ = env.reset(seed=base.ARGS.seed + case_index)
            env.set_fixed_commands(command, modes)
            observations = env._get_observations()
            env.start_telemetry(command)
            terminations = base.TerminationMetrics(env.num_envs, env.physics_dt)
            candidate_actions = []
            baseline_actions = []
            with torch.no_grad():
                for step in range(100):
                    baseline_action = baseline.actor.deterministic_action(observations["policy_v2"], env.command)
                    action = policy.actor.deterministic_action(observations["policy_v2"], env.command)
                    candidate_actions.append(action.detach().cpu())
                    baseline_actions.append(baseline_action.detach().cpu())
                    observations, reward, terminated, truncated, _ = env.step(action)
                    reason = {}
                    for env_id in torch.nonzero(env.latest_height_termination | env.latest_tilt_termination, as_tuple=False).flatten().tolist():
                        reason[env_id] = "height" if bool(env.latest_height_termination[env_id]) else "tilt"
                    terminations.update(terminated.cpu().tolist(), truncated.cpu().tolist(), reason, step)
            telemetry_path = telemetry_root / f"{name}_200hz.npz"
            env.finish_telemetry(telemetry_path)
            data = env.last_telemetry_data
            body = np.asarray(data["body_linear_velocity"], dtype=np.float64)
            command_error = np.asarray(data["requested_command"] - data["command_manager_actual_command"], dtype=np.float64)
            steady = slice(100, None)  # 0.5 s of physics samples at 200 Hz.
            body_steady = body[steady]
            yaw = body_steady[..., 2]
            desired_np = np.asarray(desired, dtype=np.float64)
            action_delta = np.asarray(torch.stack(candidate_actions)) - np.asarray(torch.stack(baseline_actions))
            if np.linalg.norm(desired_np[:2]) > 0:
                direction = desired_np[:2] / np.linalg.norm(desired_np[:2])
                along = np.sum(body_steady[..., :2] * direction, axis=-1)
                cross_direction = np.asarray([-direction[1], direction[0]])
                cross = np.sum(body_steady[..., :2] * cross_direction, axis=-1)
                rmse = float(np.sqrt(np.mean((along - np.linalg.norm(desired_np[:2])) ** 2)))
                cross_drift = float(np.mean(np.abs(cross)))
                yaw_drift = float(np.mean(np.abs(yaw)))
                signed_mean = float(np.mean(yaw))
            else:
                rmse = float(np.sqrt(np.mean((yaw - desired_np[2]) ** 2))) if desired_np[2] else float(np.sqrt(np.mean(body_steady[..., :2] ** 2)))
                cross_drift = 0.0
                yaw_drift = float(np.mean(np.abs(yaw)))
                signed_mean = float(np.mean(yaw))
            signed_util = float(np.mean(yaw / desired_np[2])) if desired_np[2] else None
            wrong_sign = float(np.mean(yaw * desired_np[2] < 0.0)) if desired_np[2] else None
            row = {
                "case": name,
                "requested_command": list(desired),
                "steady_sample_count": int(body_steady.shape[0] * env.num_envs),
                "signed_yaw_mean": signed_mean,
                "signed_yaw_std": float(np.std(yaw)),
                "signed_utilization_mean": signed_util,
                "wrong_sign_fraction": wrong_sign,
                "command_error_max": float(np.max(np.abs(command_error))),
                "rmse": rmse,
                "cross_axis_drift": cross_drift,
                "yaw_drift": yaw_drift,
                "stand_horizontal_speed": float(np.mean(np.linalg.norm(body_steady[..., :2], axis=-1))) if name == "stand" else None,
                "action_delta_max_abs": float(np.max(np.abs(action_delta))) if candidate is not None else 0.0,
                "action_delta_mean_abs": float(np.mean(np.abs(action_delta))) if candidate is not None else 0.0,
                "action_delta_lower_max_abs": float(np.max(np.abs(action_delta[..., :15]))) if candidate is not None else 0.0,
                "action_delta_upper_max_abs": float(np.max(np.abs(action_delta[..., 15:]))) if candidate is not None else 0.0,
                "all_finite": all(np.isfinite(value).all() for value in data.values()),
                "root_height_min": float(np.asarray(data["root_height"])[steady].min()),
                "termination": terminations.summary(),
                "telemetry_path": str(telemetry_path.resolve()),
            }
            rows.append(row)
        leak = any(
            row["case"] in {"stand", "vx_pos_0.2"} and row["action_delta_max_abs"] > 1.0e-7
            for row in rows
        )
        result = {
            "status": "PASS" if all(row["all_finite"] for row in rows) else "FAIL",
            "policy_label": WRAPPER.policy_label,
            "candidate_checkpoint": None if WRAPPER.candidate_checkpoint is None else str(WRAPPER.candidate_checkpoint.resolve()),
            "candidate_architecture": policy.architecture_name,
            "num_envs": 4,
            "duration_s": 2.0,
            "exclude_prefix_s": 0.5,
            "cases": rows,
            "architecture_gate_leak": "YES" if leak else "NO",
            "command_harness_status": "PASS" if all(row["command_error_max"] <= 1.0e-6 for row in rows) else "FAIL",
            "wall_time_s": time.monotonic() - started,
        }
        atomic_json(WRAPPER.output, result)
        return 0 if result["status"] == "PASS" and not leak else 2
    except BaseException as error:
        atomic_json(WRAPPER.output, {"status": "FAIL", "error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()
        base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
