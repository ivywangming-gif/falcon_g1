#!/usr/bin/env python3
"""Real-rollout actor identity audit for CP1.10D Phase D0."""

from __future__ import annotations

import json
from pathlib import Path
import traceback

import numpy as np
import torch

import cp1_10_worker as base
from falcon_g1.cp1_policy import ACTION_SCALE, OnnxReferencePolicy


A0 = base.REPO / (
    "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/"
    "candidate_A/checkpoints/iteration_0000.pt"
)
A50 = base.REPO / (
    "runs/falcon_cp1_10c_repair_20260801_094255/"
    "candidate_A_repair/checkpoints/iteration_0050.pt"
)


def repeat_physics(value: torch.Tensor, decimation: int) -> np.ndarray:
    return (
        value.detach()
        .cpu()
        .numpy()[None, ...]
        .repeat(decimation, axis=0)
    )


def final_target_official(env, action: torch.Tensor) -> torch.Tensor:
    target = env.default_official + ACTION_SCALE * action
    return torch.maximum(torch.minimum(target, env.upper_official), env.lower_official)


def run_trace(
    env,
    official,
    a0,
    a50,
    onnx_reference,
    mode_name: str,
    zero_added_velocity: bool,
) -> dict:
    commands = torch.tensor(
        [
            *((0.0, 0.0, 0.0),) * 4,
            *((0.3, 0.0, 0.0),) * 3,
            *((0.0, 0.5, 0.0),) * 3,
            *((0.0, 0.0, 0.3),) * 3,
            *((0.3, 0.0, 0.3),) * 3,
        ],
        device=env.device,
    )
    modes = torch.tensor(
        [
            *([base.MOVEMENT_MODES["STAND"]] * 4),
            *([base.MOVEMENT_MODES["FORWARD"]] * 3),
            *([base.MOVEMENT_MODES["LATERAL_LEFT"]] * 3),
            *([base.MOVEMENT_MODES["PURE_YAW"]] * 3),
            *([base.MOVEMENT_MODES["ARC"]] * 3),
        ],
        dtype=torch.long,
        device=env.device,
    )
    env.reset(seed=1710)
    env.set_fixed_commands(commands, modes)
    observations = env._get_observations()
    env.start_telemetry(commands)
    records: dict[str, list[np.ndarray]] = {}
    decimation = env.cfg.decimation
    onnx_import_errors = []

    def add(name: str, value: torch.Tensor) -> None:
        records.setdefault(name, []).append(repeat_physics(value, decimation))

    with torch.no_grad():
        for _step in range(250):
            legacy = observations["policy"]
            real_added = observations["policy_v2"][:, 575:578]
            added = torch.zeros_like(real_added) if zero_added_velocity else real_added
            lower_observation = torch.cat((legacy, added), dim=-1)

            official_raw = official(legacy)
            a0_lower_raw = a0.actor.lower_body(lower_observation)
            a50_lower_raw = a50.actor.lower_body(
                torch.cat((legacy, real_added), dim=-1)
            )
            a0_raw = torch.cat((a0_lower_raw, a0.actor.upper_body(legacy)), dim=-1)
            a50_raw = torch.cat((a50_lower_raw, a50.actor.upper_body(legacy)), dim=-1)
            official_action = base.bounded_policy_mean(official_raw, base.ACTION_LIMIT)
            a0_action = base.bounded_policy_mean(a0_raw, base.ACTION_LIMIT)
            a50_action = base.bounded_policy_mean(a50_raw, base.ACTION_LIMIT)

            onnx_raw = onnx_reference(
                legacy[0:1].detach().cpu().numpy().astype(np.float32, copy=False)
            )
            onnx_import_errors.append(
                np.abs(onnx_raw - official_raw[0:1].detach().cpu().numpy())
            )

            add("legacy_obs_575", legacy)
            add("added_base_velocity_3", added)
            add("real_base_velocity_3", real_added)
            add("official_lower_mean", official_raw[:, :15])
            add("candidate_A0_lower_mean", a0_lower_raw)
            add("candidate_A50_lower_mean", a50_lower_raw)
            add("official_lower_action", official_action[:, :15])
            add("candidate_A0_lower_action", a0_action[:, :15])
            add("candidate_A50_lower_action", a50_action[:, :15])
            add("official_final_joint_target", final_target_official(env, official_action))
            add("candidate_A0_final_joint_target", final_target_official(env, a0_action))
            add("candidate_A50_final_joint_target", final_target_official(env, a50_action))

            observations, _, terminated, truncated, _ = env.step(official_action)
            add("termination", terminated)
            add("timeout", truncated)

    telemetry_path = base.ARGS.run_root / f"identity_{mode_name}_200hz.npz"
    env.finish_telemetry(telemetry_path)
    physics = env.last_telemetry_data
    arrays = {
        name: np.concatenate(chunks, axis=0) for name, chunks in records.items()
    }
    arrays.update(
        {
            "root_height": np.asarray(physics["root_height"]),
            "root_orientation": np.asarray(physics["pelvis_orientation"]),
            "root_position": np.asarray(physics["world_position"]),
            "command": np.asarray(physics["command"]),
        }
    )
    np.savez_compressed(telemetry_path, **arrays)
    lower_mean_error = np.abs(
        arrays["official_lower_mean"] - arrays["candidate_A0_lower_mean"]
    )
    lower_action_error = np.abs(
        arrays["official_lower_action"] - arrays["candidate_A0_lower_action"]
    )
    target_error = np.abs(
        arrays["official_final_joint_target"]
        - arrays["candidate_A0_final_joint_target"]
    )
    a50_error = np.abs(
        arrays["official_lower_action"] - arrays["candidate_A50_lower_action"]
    )
    onnx_error = np.concatenate(onnx_import_errors, axis=0)
    return {
        "mode": mode_name,
        "zero_added_velocity": zero_added_velocity,
        "physics_steps": int(arrays["legacy_obs_575"].shape[0]),
        "num_envs": env.num_envs,
        "telemetry_path": str(telemetry_path),
        "official_vs_A0_lower_mean_max_abs_error": float(lower_mean_error.max()),
        "official_vs_A0_lower_mean_mean_abs_error": float(lower_mean_error.mean()),
        "official_vs_A0_lower_action_max_abs_error": float(lower_action_error.max()),
        "official_vs_A0_final_joint_target_max_abs_error": float(target_error.max()),
        "official_vs_A50_lower_action_max_abs_error": float(a50_error.max()),
        "onnx_reference_vs_imported_actor_max_abs_error": float(onnx_error.max()),
        "termination_events": int(arrays["termination"].sum() / decimation),
        "timeout_events": int(arrays["timeout"].sum() / decimation),
        "all_finite": all(np.isfinite(value).all() for value in arrays.values()),
    }


def main() -> int:
    if base.ARGS.num_envs != 16 or base.ARGS.mode != "census":
        raise ValueError("D0 identity worker requires --mode census --num-envs 16")
    env = None
    result = {"status": "FAIL"}
    return_code = 1
    try:
        torch.manual_seed(1710)
        env = base.create_env()
        observations, _ = env.reset(seed=1710)
        official = base.load_official_actor(
            base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX
        ).to(env.device)
        a0, a0_payload = base.build_v2_model(
            observations["critic"].shape[-1], A0, "A", env.device
        )
        a50, a50_payload = base.build_v2_model(
            observations["critic"].shape[-1], A50, "A", env.device
        )
        official.eval()
        a0.eval()
        a50.eval()
        onnx_reference = OnnxReferencePolicy(
            base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX
        )
        zero_added_velocity = not base.ARGS.adapter
        mode_name = "zero_velocity" if zero_added_velocity else "real_velocity"
        trace = run_trace(
            env,
            official,
            a0,
            a50,
            onnx_reference,
            mode_name,
            zero_added_velocity,
        )
        result = {
            "status": "PASS_IDENTITY_ROLLOUT_COMPLETED",
            "training_started": False,
            "driver_policy": "official_falcon_imported_onnx_actor",
            "a0_source_iteration": a0_payload.get("iteration"),
            "a50_source_iteration": a50_payload.get("iteration"),
            "trace": trace,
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
        if env is not None:
            env.close()
            result["normal_close"] = True
        base.atomic_json(base.ARGS.run_root / "identity_worker.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
