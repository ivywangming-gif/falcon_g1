#!/usr/bin/env python3
"""No-training repaired paired census for CP1.10F."""

from __future__ import annotations

import traceback

import numpy as np
import torch

import cp1_10_worker as base
import cp1_10c_census_worker as census_base
import cp1_10d_census_worker as d_base
import cp1_10e_audit_worker as e_base
from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair
from falcon_g1.cp1_10e_audit import per_env_metrics
from falcon_g1.cp1_10f_reset import tensor_sha256


CASE_NAMES = (
    "stand",
    "vx_pos_0.2",
    "vx_pos_0.4",
    "vy_neg_0.4",
    "vy_neg_0.5",
    "vy_pos_0.5",
    "arc_neg_0.2",
    "arc_neg_0.3",
    "arc_pos_0.3",
    "arc_pos_0.4",
)


def selected_cases():
    catalog = {case[0]: case for case in base.CENSUS_CASES}
    return [catalog[name] for name in CASE_NAMES]


def load_model(env):
    if base.ARGS.checkpoint is None:
        raise ValueError("CP1.10F requires Candidate A iteration 0")
    probe_command = torch.zeros(env.num_envs, 3, device=env.device)
    probe_mode = torch.full(
        (env.num_envs,), base.MOVEMENT_MODES["STAND"], dtype=torch.long, device=env.device
    )
    env.set_fixed_commands(probe_command, probe_mode)
    observations, _ = env.reset(seed=base.ARGS.seed)
    model, provenance = build_candidate_a_residual_repair(
        observations["critic"].shape[-1],
        base.ARGS.checkpoint,
        base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
    )
    label = "A0_ZERO_RESIDUAL"
    source_iteration = 0
    residual_sha = None
    if base.ARGS.residual_checkpoint is not None:
        payload = torch.load(
            base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False
        )
        if payload.get("architecture") != model.architecture_name:
            raise ValueError("D10 residual architecture mismatch")
        if payload.get("base_checkpoint_provenance") != provenance:
            raise ValueError("D10 base provenance mismatch")
        model.actor.residual_adapter.load_state_dict(
            payload["residual_adapter"], strict=True
        )
        model.critic.load_state_dict(payload["critic"], strict=True)
        source_iteration = int(payload["iteration"])
        if source_iteration != 10:
            raise ValueError("CP1.10F candidate must be D10")
        label = "D10_RESIDUAL"
        residual_sha = base.sha256(base.ARGS.residual_checkpoint)
    return model.to(env.device).eval(), {
        "policy": label,
        "source_iteration": source_iteration,
        "candidate_A0_checkpoint": str(base.ARGS.checkpoint.resolve()),
        "candidate_A0_sha256": base.sha256(base.ARGS.checkpoint),
        "residual_checkpoint": None if base.ARGS.residual_checkpoint is None else str(base.ARGS.residual_checkpoint.resolve()),
        "residual_checkpoint_sha256": residual_sha,
        "base_checkpoint_provenance": provenance,
    }


def run_case(env, model, case, stable_index: int):
    name, desired, mode = case
    env.sim.reset(soft=False)
    command = torch.tensor(desired, device=env.device).expand(env.num_envs, -1).clone()
    modes = torch.full((env.num_envs,), mode, dtype=torch.long, device=env.device)
    env.set_fixed_commands(command, modes)
    observations, _ = env.reset(seed=base.ARGS.seed + stable_index)
    snapshot = e_base.reset_snapshot(env, observations)
    snapshot.update(
        physics_cache_reset="SimulationContext.reset(soft=False)",
        history_sha256=tensor_sha256(env.history),
        policy_observation_sha256=tensor_sha256(observations["policy"]),
        actions_max_abs=float(env.actions.abs().max()),
        previous_action_max_abs=float(env.previous_action.abs().max()),
        residual_action_max_abs=float(env.residual_action.abs().max()),
    )
    repeat_observations = env._get_observations()
    snapshot["repeated_observation_sha256"] = tensor_sha256(
        repeat_observations["policy"]
    )
    snapshot["get_observations_idempotent"] = (
        snapshot["policy_observation_sha256"] == snapshot["repeated_observation_sha256"]
        and snapshot["history_sha256"] == tensor_sha256(env.history)
    )

    telemetry_path = base.ARGS.run_root / "telemetry" / f"{name}_200hz.npz"
    env.start_telemetry(command)
    termination = base.TerminationMetrics(env.num_envs, env.step_dt)
    terminated_records = []
    residual_records = []
    with torch.no_grad():
        for step in range(250):
            action, _, residual = model.actor.forward_with_components(
                observations["policy_v2"]
            )
            env.residual_action.copy_(residual)
            observations, _, terminated, truncated, _ = env.step(action)
            terminated_records.append(terminated.detach().cpu().numpy())
            residual_records.append(residual.detach().cpu().numpy())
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
        env, name, desired, 250 * env.step_dt, termination, telemetry_path
    )
    d_base.enhance_row(env, row, desired)
    audit = {"terminated": np.stack(terminated_records)}
    row["per_env"] = per_env_metrics(
        env.last_telemetry_data,
        audit,
        desired,
        physics_dt=env.physics_dt,
        control_dt=env.step_dt,
    )
    residual_array = np.stack(residual_records)
    row["residual_action"] = {
        "max_abs": float(np.abs(residual_array).max()),
        "p99_abs": float(np.quantile(np.abs(residual_array), 0.99)),
    }
    return {
        "case": name,
        "command": list(desired),
        "reset_seed": base.ARGS.seed + stable_index,
        "five_second": row,
        "reset_snapshot": snapshot,
    }


def main() -> int:
    if base.ARGS.cp1_10f_order is None:
        raise ValueError("census worker requires --cp1-10f-order")
    if base.ARGS.num_envs != 16 or base.ARGS.eval_steps != 250:
        raise ValueError("CP1.10F census requires 16 envs and 250 control steps")
    if base.ARGS.steps not in {1, 2}:
        raise ValueError("CP1.10F census requires --steps 1 or --steps 2 shard")
    env = None
    result = {"status": "FAIL", "training_started": False, "normal_close": False}
    return_code = 1
    try:
        torch.manual_seed(base.ARGS.seed)
        env = base.create_env()
        model, source = load_model(env)
        cases = selected_cases()
        if base.ARGS.cp1_10f_order == "reverse":
            cases = list(reversed(cases))
        full_case_order = [case[0] for case in cases]
        shard_start = (base.ARGS.steps - 1) * 5
        cases = cases[shard_start : shard_start + 5]
        rows = [
            run_case(env, model, case, CASE_NAMES.index(case[0])) for case in cases
        ]
        checks = {
            "shard_case_count_5": len(rows) == 5,
            "all_finite": all(row["five_second"]["all_finite"] for row in rows),
            "command_harness": all(row["five_second"]["command_equality"] for row in rows),
            "reset_actions_zero": all(row["reset_snapshot"]["actions_max_abs"] == 0.0 for row in rows),
            "reset_previous_action_zero": all(row["reset_snapshot"]["previous_action_max_abs"] == 0.0 for row in rows),
            "reset_residual_action_zero": all(row["reset_snapshot"]["residual_action_max_abs"] == 0.0 for row in rows),
            "get_observations_idempotent": all(row["reset_snapshot"]["get_observations_idempotent"] for row in rows),
        }
        result = {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "training_started": False,
            "run_kind": base.ARGS.cp1_10f_order,
            "shard": base.ARGS.steps,
            "full_case_order": full_case_order,
            "source": source,
            "num_envs": env.num_envs,
            "seed": base.ARGS.seed,
            "case_order": [case[0] for case in cases],
            "canonical_case_seed_map": {
                name: base.ARGS.seed + index
                for index, name in enumerate(CASE_NAMES)
            },
            "case_count": len(rows),
            "control_steps_per_case": 250,
            "duration_per_case_s": 250 * env.step_dt,
            "physics_telemetry_hz": 1.0 / env.physics_dt,
            "per_case_physics_cache_reset": "SimulationContext.reset(soft=False)",
            "checks": checks,
            "rows": rows,
            "normal_close": False,
        }
        return_code = 0 if result["status"] == "PASS" else 1
    except BaseException as error:
        traceback.print_exc()
        result.update(error_type=type(error).__name__, error=str(error))
    finally:
        if env is not None:
            env.close()
            result["normal_close"] = True
        if result.get("status") == "PASS" and not result["normal_close"]:
            result["status"] = "FAIL"
            return_code = 1
        base.atomic_json(base.ARGS.run_root / "census.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
