#!/usr/bin/env python3
"""Run one residual checkpoint through the enabled CP1.10D stage census."""

from __future__ import annotations

import traceback

import numpy as np
import torch

import cp1_10_worker as base
import cp1_10c_census_worker as census_base
from falcon_g1.cp1_10d_curriculum import enabled_cases
from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair


def load_policy(env):
    if base.ARGS.checkpoint is None or base.ARGS.residual_checkpoint is None:
        raise ValueError("D census requires A0 --checkpoint and --residual-checkpoint")
    observations, _ = env.reset(seed=base.ARGS.seed)
    model, provenance = build_candidate_a_residual_repair(
        observations["critic"].shape[-1],
        base.ARGS.checkpoint,
        base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
    )
    payload = torch.load(
        base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False
    )
    if payload.get("architecture") != model.architecture_name:
        raise ValueError("D census residual architecture mismatch")
    if payload.get("base_checkpoint_provenance") != provenance:
        raise ValueError("D census base provenance mismatch")
    model.actor.residual_adapter.load_state_dict(payload["residual_adapter"], strict=True)
    model.critic.load_state_dict(payload["critic"], strict=True)
    model = model.to(env.device).eval()
    return model, {
        "policy": "CANDIDATE_A_RESIDUAL_REPAIR",
        "stage": base.ARGS.cp1_10d_stage,
        "path": str(base.ARGS.residual_checkpoint),
        "sha256": base.sha256(base.ARGS.residual_checkpoint),
        "source_iteration": payload.get("iteration"),
        "base_checkpoint_provenance": provenance,
    }


def enhance_row(env, row: dict, desired: tuple[float, float, float]) -> None:
    data = env.last_telemetry_data
    velocity = np.asarray(data["body_velocity"], dtype=np.float64)
    command = np.asarray(desired, dtype=np.float64)
    linear_magnitude = np.linalg.norm(command[:2])
    if linear_magnitude > 0.0:
        direction = command[:2] / linear_magnitude
        along = np.sum(velocity[..., :2] * direction, axis=-1)
        wrong_linear = along < 0.0
    else:
        wrong_linear = np.zeros(velocity.shape[:2], dtype=bool)
    if command[2] != 0.0:
        signed_yaw = velocity[..., 2] * np.sign(command[2])
        wrong_yaw = signed_yaw < 0.0
    else:
        wrong_yaw = np.zeros(velocity.shape[:2], dtype=bool)
    heights = np.asarray(data["root_height"], dtype=np.float64)
    duration = row["duration_s"]
    row.update(
        wrong_sign_linear_duration_s=float(wrong_linear.mean() * duration),
        wrong_sign_yaw_duration_s=float(wrong_yaw.mean() * duration),
        root_height_p01=float(np.quantile(heights, 0.01)),
        root_height_min=float(heights.min()),
    )
    if linear_magnitude > 0.0 and command[2] != 0.0:
        row["arc_linear_utilization"] = row["along_axis_utilization"]
        row["arc_yaw_utilization"] = row["yaw_utilization"]
        row["arc_lateral_drift_mean_abs"] = float(np.abs(velocity[..., 1]).mean())
    row["screening_classification"] = base.classify_census_row(row)


def run_case(env, model, case_index, case, control_steps: int, label: str):
    name, desired, mode = case
    command = torch.tensor(desired, device=env.device).expand(env.num_envs, -1).clone()
    modes = torch.full((env.num_envs,), mode, dtype=torch.long, device=env.device)
    env.set_fixed_commands(command, modes)
    observations, _ = env.reset(seed=base.ARGS.seed + case_index)
    telemetry_path = (
        base.ARGS.run_root / "telemetry" / label / f"{name}_200hz.npz"
    )
    env.start_telemetry(command)
    termination = base.TerminationMetrics(env.num_envs, env.step_dt)
    with torch.no_grad():
        for step in range(control_steps):
            action, _, residual_action = model.actor.forward_with_components(
                observations["policy_v2"]
            )
            env.residual_action.copy_(residual_action)
            observations, _, terminated, truncated, _ = env.step(action)
            reason = {
                env_id: "height"
                if bool(env.latest_height_termination[env_id])
                else "tilt"
                for env_id in torch.nonzero(
                    env.latest_height_termination | env.latest_tilt_termination,
                    as_tuple=False,
                ).flatten().tolist()
            }
            termination.update(
                terminated.cpu().tolist(), truncated.cpu().tolist(), reason, step
            )
    env.finish_telemetry(telemetry_path)
    row = census_base.summarize_case(
        env,
        name,
        desired,
        control_steps * env.step_dt,
        termination,
        telemetry_path,
    )
    enhance_row(env, row, desired)
    return row


def main() -> int:
    if not base.ARGS.cp1_10d or base.ARGS.cp1_10d_stage is None:
        raise ValueError("D census requires --cp1-10d --cp1-10d-stage")
    if base.ARGS.num_envs != 16 or base.ARGS.eval_steps != 250:
        raise ValueError("D census requires 16 envs and 250 screening steps")
    env = None
    result = {"status": "FAIL", "normal_close": False}
    return_code = 1
    try:
        torch.manual_seed(base.ARGS.seed)
        base.ARGS.cp1_10d = False
        try:
            env = base.create_env()
            model, source = load_policy(env)
        finally:
            base.ARGS.cp1_10d = True
        enabled = enabled_cases(base.ARGS.cp1_10d_stage)
        enabled_names = {case[0] for case in enabled}
        cases = base.CENSUS_CASES if base.ARGS.cp1_10d_confirm else enabled
        global_case_index = {case[0]: index for index, case in enumerate(base.CENSUS_CASES)}
        rows = []
        for case in cases:
            case_index = global_case_index[case[0]]
            five_second = run_case(env, model, case_index, case, 250, "5s")
            ten_second = None
            if (
                base.ARGS.cp1_10d_confirm
                and five_second["screening_classification"] in {"PASS", "BORDERLINE"}
            ):
                ten_second = run_case(env, model, case_index, case, 500, "10s")
            if case[0] in enabled_names:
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
            "stage": base.ARGS.cp1_10d_stage,
            "num_envs": env.num_envs,
            "seed": base.ARGS.seed,
            "case_count": len(rows),
            "five_second_case_count": len(rows),
            "ten_second_confirmation_count": sum(
                row["confirmation_run"] for row in rows
            ),
            "full_confirmation_requested": base.ARGS.cp1_10d_confirm,
            "full_frozen_sequence_executed": base.ARGS.cp1_10d_confirm,
            "executed_case_count": len(cases),
            "physics_telemetry_hz": 1.0 / env.physics_dt,
            "command_harness_status": "PASS"
            if all(
                row["five_second"]["command_equality"]
                and (
                    row["ten_second"] is None
                    or row["ten_second"]["command_equality"]
                )
                for row in rows
            )
            else "FAIL",
            "rows": rows,
            "normal_close": False,
        }
        return_code = 0
    except BaseException as error:
        traceback.print_exc()
        result.update(
            status="FAIL", error_type=type(error).__name__, error=str(error)
        )
    finally:
        if env is not None:
            env.close()
            result["normal_close"] = True
        base.atomic_json(base.ARGS.run_root / "census.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
