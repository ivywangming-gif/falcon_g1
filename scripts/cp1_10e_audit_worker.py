#!/usr/bin/env python3
"""No-training CP1.10E census with control-step residual audit traces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import torch

import cp1_10_worker as base
import cp1_10c_census_worker as census_base
import cp1_10d_census_worker as d_base
from falcon_g1.cp1_10d_curriculum import enabled_cases


def array_sha256(values: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(values):
        value = np.ascontiguousarray(values[name])
        digest.update(name.encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def reset_snapshot(env, observations: dict[str, torch.Tensor]) -> dict:
    env_ids = torch.arange(env.num_envs, device=env.device)
    values = {
        "root_position_local": (
            env.robot.data.root_pos_w - env.scene.env_origins
        ).detach().cpu().numpy(),
        "root_orientation": env.robot.data.root_quat_w.detach().cpu().numpy(),
        "root_linear_velocity": env.robot.data.root_lin_vel_w.detach().cpu().numpy(),
        "root_angular_velocity": env.robot.data.root_ang_vel_w.detach().cpu().numpy(),
        "joint_position": env.robot.data.joint_pos[env_ids].detach().cpu().numpy(),
        "joint_velocity": env.robot.data.joint_vel[env_ids].detach().cpu().numpy(),
        "history_after_initial_observation": env.history.detach().cpu().numpy(),
        "policy_observation": observations["policy"].detach().cpu().numpy(),
        "policy_v2_observation": observations["policy_v2"].detach().cpu().numpy(),
    }
    return {
        "sha256": array_sha256(values),
        "root_position_local_max_abs_error_from_default": float(
            np.max(np.abs(values["root_position_local"] - np.array([0.0, 0.0, 0.8])))
        ),
        "root_orientation_max_abs_error_from_identity": float(
            np.max(np.abs(values["root_orientation"] - np.array([1.0, 0.0, 0.0, 0.0])))
        ),
        "root_velocity_abs_max": float(
            max(
                np.abs(values["root_linear_velocity"]).max(),
                np.abs(values["root_angular_velocity"]).max(),
            )
        ),
        "history_nonzero_frames_per_env": np.count_nonzero(
            np.any(values["history_after_initial_observation"] != 0.0, axis=-1),
            axis=-1,
        ).tolist(),
    }


def run_case(env, model, case_index, case, control_steps: int):
    name, desired, mode = case
    command = torch.tensor(desired, device=env.device).expand(env.num_envs, -1).clone()
    modes = torch.full((env.num_envs,), mode, dtype=torch.long, device=env.device)
    env.set_fixed_commands(command, modes)
    observations, _ = env.reset(seed=base.ARGS.seed + case_index)
    snapshot = reset_snapshot(env, observations)
    telemetry_path = base.ARGS.run_root / "telemetry" / "5s" / f"{name}_200hz.npz"
    audit_path = base.ARGS.run_root / "audit" / f"{name}_50hz.npz"
    env.start_telemetry(command)
    termination = base.TerminationMetrics(env.num_envs, env.step_dt)
    records: dict[str, list[np.ndarray]] = {}

    def record(key: str, value: torch.Tensor) -> None:
        records.setdefault(key, []).append(value.detach().cpu().numpy())

    with torch.no_grad():
        for step in range(control_steps):
            final_action, base_action, residual_action = model.actor.forward_with_components(
                observations["policy_v2"]
            )
            env.residual_action.copy_(residual_action)
            observations, _, terminated, truncated, _ = env.step(final_action)
            forces = env.contact.data.net_forces_w[
                :, [env.left_foot_sensor_id, env.right_foot_sensor_id]
            ]
            contacts = torch.linalg.vector_norm(forces, dim=-1) > env.contact_threshold_n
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
            record("base_lower_action", base_action[:, :15])
            record("residual_action", residual_action)
            record("final_lower_action", final_action[:, :15])
            record("terminated", terminated)
            record("truncated", truncated)
            record("root_yaw_rate", env.robot.data.root_ang_vel_b[:, 2])
            record("projected_gravity", env.robot.data.projected_gravity_b)
            record("root_height", env.robot.data.root_pos_w[:, 2])
            record("foot_contact", contacts)
    env.finish_telemetry(telemetry_path)
    audit_arrays = {name: np.stack(values) for name, values in records.items()}
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(audit_path, **audit_arrays)
    row = census_base.summarize_case(
        env,
        name,
        desired,
        control_steps * env.step_dt,
        termination,
        telemetry_path,
    )
    d_base.enhance_row(env, row, desired)
    return row, snapshot, audit_path


def main() -> int:
    if not base.ARGS.cp1_10d or base.ARGS.cp1_10d_stage != "R0":
        raise ValueError("E0 audit worker requires CP1.10D R0 mode")
    if base.ARGS.num_envs != 16 or base.ARGS.eval_steps != 250:
        raise ValueError("E0 audit worker requires 16 envs and 250 control steps")
    env = None
    result = {"status": "FAIL", "normal_close": False, "training_started": False}
    return_code = 1
    try:
        torch.manual_seed(base.ARGS.seed)
        base.ARGS.cp1_10d = False
        try:
            env = base.create_env()
            model, source = d_base.load_policy(env)
        finally:
            base.ARGS.cp1_10d = True
        cases = enabled_cases("R0")
        global_case_index = {
            case[0]: index for index, case in enumerate(base.CENSUS_CASES)
        }
        rows = []
        snapshots = {}
        audit_paths = {}
        for case in cases:
            row, snapshot, audit_path = run_case(
                env,
                model,
                global_case_index[case[0]],
                case,
                250,
            )
            rows.append(
                {
                    "case": case[0],
                    "command": list(case[1]),
                    "five_second": row,
                    "ten_second": None,
                    "confirmation_run": False,
                }
            )
            snapshots[case[0]] = snapshot
            audit_paths[case[0]] = str(audit_path.resolve())
        result = {
            "status": "PASS_E0_AUDIT_CENSUS_COMPLETED",
            "training_started": False,
            "source": source,
            "stage": "R0",
            "num_envs": env.num_envs,
            "seed": base.ARGS.seed,
            "case_order": [case[0] for case in cases],
            "case_count": len(rows),
            "control_steps_per_case": 250,
            "evaluation_duration_s": 250 * env.step_dt,
            "physics_dt_s": float(env.physics_dt),
            "control_dt_s": float(env.step_dt),
            "decimation": int(env.cfg.decimation),
            "physics_telemetry_hz": 1.0 / env.physics_dt,
            "reset_contract": {
                "deterministic_eval": True,
                "root_position_local": [0.0, 0.0, 0.8],
                "root_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                "root_velocity": "zero",
                "joint_position": "default_joint_pose",
                "joint_velocity": "zero",
                "history_initialization": "zero_then_one_current_frame",
                "domain_randomization": False,
                "observation_noise": False,
            },
            "physics_contract": {
                "device": str(env.device),
                "replicate_physics": bool(env.scene.cfg.replicate_physics),
                "terrain": "plane",
                "static_friction": 1.0,
                "dynamic_friction": 1.0,
                "restitution": 0.0,
                "env_spacing": float(env.scene.cfg.env_spacing),
            },
            "case_reset_snapshots": snapshots,
            "audit_paths": audit_paths,
            "command_harness_status": "PASS"
            if all(row["five_second"]["command_equality"] for row in rows)
            else "FAIL",
            "rows": rows,
            "normal_close": False,
        }
        return_code = 0
    except BaseException as error:
        traceback.print_exc()
        result.update(error_type=type(error).__name__, error=str(error))
    finally:
        if env is not None:
            env.close()
            result["normal_close"] = True
        base.atomic_json(base.ARGS.run_root / "audit_census.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
