#!/usr/bin/env python3
"""Controlled Stage-A FALCON ONNX-bootstrap worker for Isaac Sim / Isaac Lab.

One worker owns one Kit process.  It always writes its result before process
exit, and it accepts only fresh campaign checkpoints created under its own run
root.  It never spawns a box, contact task, attachment, or force curriculum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
POSTURE_SOURCE = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)
FRAME_JSON = Path(
    "/root/autodl-tmp/robotics/runs/"
    "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
)
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    try:
        import numpy as np
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, (np.floating, float)):
            return float(value)
        if isinstance(value, (np.integer, int)):
            return int(value)
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_postures() -> tuple[dict, dict]:
    source = json.loads(POSTURE_SOURCE.read_text())
    expected = ("Z074_BETA08", "Z074_BETA06", "Z072_BETA08", "Z072_BETA06", "Z074_BETA04")
    found = {}
    for ranked_entry in source.get("ranked_candidates", []):
        entry = ranked_entry.get("candidate", ranked_entry)
        if isinstance(entry, dict) and entry.get("candidate_id"):
            found[entry["candidate_id"]] = entry
    postures = {}
    for name in expected:
        entry = found.get(name)
        if entry is None:
            raise RuntimeError(f"POSTURE_SOURCE_MISSING_{name}")
        upper = entry.get("upper_q_14d")
        if not isinstance(upper, list) or len(upper) != 14:
            raise RuntimeError(f"POSTURE_SOURCE_INVALID_{name}")
        postures[name] = {
            "upper14": [float(value) for value in upper],
            "waist_pitch_rad": float(entry["waist_pitch_joint_rad"]),
            "rank": int(entry.get("rank", -1)),
        }
    provenance = {
        "path": str(POSTURE_SOURCE),
        "sha256": sha256(POSTURE_SOURCE),
        "stage_a0_status": source.get("STAGE_A0_STATUS"),
        "requested_targets": postures,
        "note": "Targets are used only as user-specified no-box locomotion references; no posture search occurs here.",
    }
    return postures, provenance


def load_physical_palm_config(alpha_targets_path: Path | None = None) -> dict:
    """Load the calibrated frame, explicit world-z target, and V2 FK grid."""
    payload = json.loads(FRAME_JSON.read_text())
    offsets, frames = [], []
    for side in ("left", "right"):
        frame = [[float(value) for value in row] for row in payload[side]["frame_from_link"]]
        for row in frame:
            row[0] *= -1.0
            row[1] *= -1.0
        offsets.append([float(value) for value in payload[side]["p_palm_local"]])
        frames.append(frame)
    result = {
        "target_xyz_world": [
            [0.2733273968109406, 0.18, 0.72],
            [0.27312493547623695, -0.18, 0.72],
        ],
        "offset_local": offsets,
        "frame_from_link": frames,
        "provenance": str(FRAME_JSON),
        "frame_sha256": sha256(FRAME_JSON),
        "target_source": "accepted Z072_BETA06 calibrated physical-palm target; x/y pelvis-relative, z explicit WORLD=0.72m",
    }
    if alpha_targets_path is not None:
        alpha_path = alpha_targets_path.resolve()
        if not alpha_path.is_file():
            raise RuntimeError(f"V2_ALPHA_FK_TARGETS_MISSING:{alpha_path}")
        alpha_payload = json.loads(alpha_path.read_text())
        result["alpha_fk_targets"] = {
            "alpha_grid": alpha_payload["alpha_grid"],
            "target_xyz_world": alpha_payload["target_xyz_world"],
            "target_normal_world": alpha_payload["target_normal_world_at_zero_heading"],
            "target_distal_world": alpha_payload["target_distal_world_at_zero_heading"],
            "provenance": alpha_payload.get("provenance", {}),
        }
        result["alpha_fk_targets_path"] = str(alpha_path)
        result["alpha_fk_targets_sha256"] = sha256(alpha_path)
    return result


def load_v4_constraint_calibration(path: Path | str) -> dict:
    """Load only the immutable q0-derived calibration used by Stage-A V4."""
    source = Path(path).resolve()
    if not source.is_file():
        raise RuntimeError(f"V4_CONSTRAINT_CALIBRATION_MISSING:{source}")
    payload = json.loads(source.read_text())
    if payload.get("label") != "STAGE_A_V4_PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT_CALIBRATION":
        raise RuntimeError("V4_CONSTRAINT_CALIBRATION_LABEL_MISMATCH")
    constraints = payload.get("constraints")
    if not isinstance(constraints, dict):
        raise RuntimeError("V4_CONSTRAINT_CALIBRATION_CONSTRAINTS_MISSING")
    root_floor = float(constraints["root_floor_m"])
    slip = float(constraints["slip_threshold_mps"])
    rolling = float(constraints["rolling_window_s"])
    if not (0.0 < root_floor < 1.50) or slip < 0.0 or rolling <= 0.0:
        raise RuntimeError("V4_CONSTRAINT_CALIBRATION_VALUES_INVALID")
    return {
        "path": str(source),
        "sha256": sha256(source),
        "payload": payload,
        "root_floor_m": root_floor,
        "slip_threshold_mps": slip,
        "rolling_window_s": rolling,
    }


def compose_stage_a_config(
    num_envs: int,
    iterations: int,
    postures: dict,
    anchor_total: float,
    lower_actor_lr: float,
    upper_actor_lr: float,
    stage_mode: str,
    curriculum_iteration_start: int,
    a2_posture_id: str = "Z074_BETA08",
    a1d_force_stance: bool = False,
    adapter_action_std: float = 0.20,
    v2_level: int = 1,
    alpha_targets_path: Path | None = None,
    enable_forward_progress: bool = False,
    independent_reward_logging: bool = False,
    fast_inspired_objective: bool = False,
    final_task_training: bool = False,
    v4_constrained_forward: bool = False,
    v4_constraint_calibration: dict | None = None,
    v4_dual_lambda_init: list[float] | None = None,
    v4_partial_lower_base_finetune: bool = False,
):
    import hydra
    from omegaconf import OmegaConf
    from humanoidverse.utils.helpers import pre_process_config

    try:
        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
    except TypeError:
        pass
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON / "humanoidverse/config")):
        config = hydra.compose(
            config_name="base",
            overrides=[
                "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env",
                "+simulator=isaacsim",
                "+domain_rand=domain_rand_rl_gym",
                "+robot=g1/g1_29dof_waist_fakehand",
                "+terrain=terrain_locomotion_plane",
                "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
                "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",
                f"num_envs={int(num_envs)}",
                "headless=true",
                f"robot.asset.usd_file={FROZEN_USD}",
            ],
        )
    # The official source configuration is retained except where a listed
    # campaign contract requires deterministic no-force and official residual-target behavior.
    OmegaConf.update(config, "env._target_", "falcon_g1.stage_a_falcon_backend.StageANoBoxTask", force_add=True)
    algo_target = (
        "falcon_g1.stage_a_falcon_backend.StageAResidualAdapterPPOMultiActorCritic"
        if str(stage_mode).upper() in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}
        else "falcon_g1.stage_a_falcon_backend.StageAFreshPPOMultiActorCritic"
    )
    OmegaConf.update(config, "algo._target_", algo_target, force_add=True)
    if v4_constrained_forward:
        if not final_task_training or not fast_inspired_objective:
            raise ValueError("V4_CONSTRAINED_FORWARD_REQUIRES_FINAL_FAST_TASK")
        if v4_constraint_calibration is None:
            raise ValueError("V4_CONSTRAINT_CALIBRATION_REQUIRED")
        if v4_dual_lambda_init is not None and (
            len(v4_dual_lambda_init) != 4 or any(float(value) < 0.0 for value in v4_dual_lambda_init)
        ):
            raise ValueError("V4_DUAL_INITIAL_VECTOR_INVALID")
    if v4_partial_lower_base_finetune and not v4_constrained_forward:
        raise ValueError("V4_PARTIAL_LOWER_REQUIRES_V4_CONSTRAINED_FORWARD")
    dual_initial = [0.05, 5.0, 10.0, 0.25] if v4_dual_lambda_init is None else [
        float(value) for value in v4_dual_lambda_init
    ]
    v4_cfg = {
        "v4_constrained_forward": bool(v4_constrained_forward),
        "v4_constraint_label": "PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT" if v4_constrained_forward else None,
        "v4_calibration_provenance": (
            {
                "path": v4_constraint_calibration["path"],
                "sha256": v4_constraint_calibration["sha256"],
                "q0_rollout": v4_constraint_calibration["payload"].get("q0_rollout", {}),
            }
            if v4_constrained_forward else None
        ),
        "v4_root_floor_m": float(v4_constraint_calibration["root_floor_m"]) if v4_constrained_forward else None,
        "v4_slip_threshold_mps": float(v4_constraint_calibration["slip_threshold_mps"]) if v4_constrained_forward else None,
        "v4_rolling_window_s": float(v4_constraint_calibration["rolling_window_s"]) if v4_constrained_forward else None,
        "v4_reverse_guard_grace_s": 0.25,
        "v4_reverse_guard_hold_s": 0.50,
        # Independent, bounded duals preserve the raw requested cost units.
        # Their initial scales keep the first constrained rollout comparable
        # to native tracking, rather than overwhelming it with a new term.
        "v4_dual_lambda_init": dual_initial,
        "v4_dual_lambda_max": [0.50, 80.0, 80.0, 5.0],
        "v4_dual_update_per_s": [0.10, 10.0, 10.0, 0.50],
        "v4_lower_allowed_indices": [0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 14],
        "v4_lower_action_bounds": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.12],
        "v4_upper_custom_reference_frozen_zero": bool(v4_constrained_forward),
        "v4_partial_lower_base_finetune": bool(v4_partial_lower_base_finetune),
    }
    OmegaConf.update(
        config,
        "env.config.stage_a",
        {
            "postures": postures,
            "physical_palm_aux_enabled": str(stage_mode).upper() in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"},
            "anchor_total": float(anchor_total),
            "mode": str(stage_mode).upper(),
            "curriculum_iteration_start": int(curriculum_iteration_start),
            "command_relative_torso_orientation": str(stage_mode).upper() in {"A1B", "SAGITTAL", "A1D"} or bool(final_task_training),
            "waist_tracking_scale": 2.0 if str(stage_mode).upper() in {"A1B", "SAGITTAL", "A1D"} else None,
            "a1d_waist_schedule_deg": [[0, 2.0], [15, 4.0], [30, 6.0]],
            "a1d_velocity_levels": [0.0, 0.1, 0.2, 0.3],
            "a1d_velocity_starts": [50, 70, 100],
            "a1d_target_waist_pitch_rad": math.radians(6.0),
            "a1d_force_stance": bool(a1d_force_stance),
            "a2_upper14": [float(value) for value in postures[a2_posture_id]["upper14"]],
            "a2_waist_pitch_rad": float(postures[a2_posture_id]["waist_pitch_rad"]),
            "a2_posture_id": str(a2_posture_id),
            "adapter_upper14": [float(value) for value in postures["Z072_BETA06"]["upper14"]],
            "adapter_waist_pitch_rad": float(postures["Z072_BETA06"]["waist_pitch_rad"]),
            "v2_curriculum_level": int(v2_level),
            "transition_s": 2.5 if final_task_training else 2.0,
            "final_task_training": bool(final_task_training),
            "independent_reward_logging": bool(independent_reward_logging),
            "fast_inspired_objective": bool(fast_inspired_objective),
            "fast_parseval_weight": 1.0e-4,
            "fast_lower_teacher_weight": 0.02,
            "fast_lower_teacher_final_task_ratio": 0.0 if v4_constrained_forward else 0.40,
            "fast_adapter_delta_action_rate_scale": -0.01,
            "fast_com_support_scale": 0.05,
            "fast_foot_slip_scale": -0.01,
            "fast_tracking_min_scale": 0.50,
            "fast_tracking_margin_low_m": 0.02,
            "fast_tracking_margin_high_m": 0.08,
            **v4_cfg,
        },
        force_add=True,
    )
    OmegaConf.update(config, "env.config.apply_force_in_physics_step", False, force_add=True)
    OmegaConf.update(config, "env.config.random_force_prob", 0.0, force_add=True)
    OmegaConf.update(config, "env.config.max_force_estimation", False, force_add=True)
    OmegaConf.update(config, "env.config.update_apply_force_phase", False, force_add=True)
    # Native anchor environments retain the official motion-library sampler;
    # custom A1/A2 environments are persistently overridden after that callback.
    OmegaConf.update(config, "env.config.fix_upper_body_prob", 0.3, force_add=True)
    OmegaConf.update(config, "env.config.apply_waist_pitch_only_when_stance", False, force_add=True)
    OmegaConf.update(config, "env.config.residual_upper_body_action", True, force_add=True)
    # Adaptation envs use an absolute waist reference plus the actor residual;
    # native and q0 anchor envs are masked inside StageANoBoxTask and retain
    # the original default-plus-action semantics.
    OmegaConf.update(config, "env.config.stage_a_waist_reference_residual", True, force_add=True)
    OmegaConf.update(
        config,
        "env.config.stage_a_adapter_target_semantics",
        str(stage_mode).upper() in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"},
        force_add=True,
    )
    OmegaConf.update(config, "env.config.stage_a_adapter_cancel_base_reference_channels", str(stage_mode).upper() in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}, force_add=True)
    OmegaConf.update(config, "env.config.stage_a_adapter_custom_action_std", float(adapter_action_std), force_add=True)
    stage_a_mode_upper = str(stage_mode).upper()
    if stage_a_mode_upper in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
        OmegaConf.update(
            config, "env.config.stage_a.physical_palm", load_physical_palm_config(alpha_targets_path), force_add=True
        )
        for name, scale in (
            ("stage_a_palm_xyz", 0.60),
            ("stage_a_palm_normal", 0.15),
            ("stage_a_palm_distal", 0.15),
            ("stage_a_heading_drift", 0.10),
            ("stage_a_lateral_line", 0.10),
        ):
            OmegaConf.update(config, f"rewards.reward_scales.{name}", scale, force_add=True)
            if name not in config.rewards.reward_groups.lower_body:
                config.rewards.reward_groups.lower_body.append(name)
            if name in {"stage_a_palm_xyz", "stage_a_palm_normal", "stage_a_palm_distal"}:
                if name not in config.rewards.reward_groups.upper_body:
                    config.rewards.reward_groups.upper_body.append(name)
        if stage_a_mode_upper == "RESIDUAL_ADAPTER_V2" or final_task_training:
            for name, scale, group in (
                ("stage_a_waist_tracking", 0.50, "lower_body"),
                # q is deliberately weak: calibrated palm xyz/orientation is
                # the final-task objective, not a joint-space proxy.
                ("stage_a_upper_q_weak", 0.05 if final_task_training else 0.10, "upper_body"),
            ):
                OmegaConf.update(config, f"rewards.reward_scales.{name}", scale, force_add=True)
                if name not in config.rewards.reward_groups[group]:
                    config.rewards.reward_groups[group].append(name)
            if enable_forward_progress:
                OmegaConf.update(config, "rewards.reward_scales.stage_a_forward_progress", 0.20, force_add=True)
                if "stage_a_forward_progress" not in config.rewards.reward_groups.lower_body:
                    config.rewards.reward_groups.lower_body.append("stage_a_forward_progress")
        if fast_inspired_objective:
            # The actor observation list is intentionally untouched. This
            # privileged signal is consumed by fresh critics only.
            if "stage_a_fast_privileged" not in config.obs.obs_dict.critic_obs:
                config.obs.obs_dict.critic_obs.append("stage_a_fast_privileged")
            config.obs.obs_dims.append({"stage_a_fast_privileged": 8})
            OmegaConf.update(config, "obs.obs_scales.stage_a_fast_privileged", 1.0, force_add=True)
            OmegaConf.update(config, "obs.noise_scales.stage_a_fast_privileged", 0.0, force_add=True)
            for name, scale, group in (
                ("stage_a_adapter_delta_action_rate_lower", -0.01, "lower_body"),
                ("stage_a_adapter_delta_action_rate_upper", -0.01, "upper_body"),
                ("stage_a_com_support", 0.05, "lower_body"),
                ("stage_a_foot_slip", -0.01, "lower_body"),
            ):
                OmegaConf.update(config, f"rewards.reward_scales.{name}", scale, force_add=True)
                if name not in config.rewards.reward_groups[group]:
                    config.rewards.reward_groups[group].append(name)
    OmegaConf.update(config, "domain_rand.push_robots", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_pd_gain", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_friction", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_link_mass", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_base_mass", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_base_com", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_torque_rfi", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_rfi_lim", False, force_add=True)
    OmegaConf.update(config, "domain_rand.randomize_ctrl_delay", False, force_add=True)
    OmegaConf.update(config, "rewards.force_scale_curriculum", False, force_add=True)
    OmegaConf.update(config, "rewards.only_positive_rewards", False, force_add=True)
    OmegaConf.update(config, "algo.config.num_learning_iterations", int(iterations), force_add=True)
    OmegaConf.update(config, "algo.config.save_interval", 10_000_000, force_add=True)
    OmegaConf.update(config, "algo.config.schedule", "fixed", force_add=True)
    OmegaConf.update(config, "algo.config.actor_learning_rate", float(lower_actor_lr), force_add=True)
    OmegaConf.update(config, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    if str(stage_mode).upper() in {"A1B", "SAGITTAL", "A1D"}:
        OmegaConf.update(config, "rewards.reward_scales.tracking_waist_dofs_tapping", 2.0, force_add=True)
    pre_process_config(config)
    return config


def actor_artifact(path: Path, expected_key: str, expected_action_dim: int):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "stage", "provenance", "official_onnx", "official_onnx_sha256", "official_falcon_commit",
        "iteration", "critic_present", "optimizer_present", "actor_observation_dim", "body_key",
        "action_dim", "actor_state_dict",
    }
    if not required.issubset(payload):
        raise RuntimeError(f"RECOVERED_ACTOR_METADATA_INCOMPLETE_{expected_key}")
    if payload["body_key"] != expected_key or int(payload["action_dim"]) != expected_action_dim:
        raise RuntimeError(f"RECOVERED_ACTOR_BRANCH_MISMATCH_{expected_key}")
    if int(payload["actor_observation_dim"]) != 575 or payload["critic_present"] or payload["optimizer_present"]:
        raise RuntimeError(f"RECOVERED_ACTOR_PROVENANCE_MISMATCH_{expected_key}")
    if payload["official_onnx_sha256"] != OFFICIAL_SHA:
        raise RuntimeError(f"RECOVERED_ACTOR_ONNX_SHA_MISMATCH_{expected_key}")
    return payload


def flat_parameter_vector(module):
    import torch
    return torch.cat([parameter.detach().flatten().cpu() for parameter in module.parameters()])


def vector_delta(before, module) -> float:
    import torch
    return float(torch.linalg.vector_norm(flat_parameter_vector(module) - before).item())


def module_is_finite(module) -> bool:
    import torch
    return all(bool(torch.isfinite(parameter).all().item()) for parameter in module.parameters())


def module_state_sha256(module) -> str:
    """Stable per-module state hash for checkpoint provenance."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def audit_contract(env, algo, config, stage_root: Path, require_official_actor_match: bool) -> dict:
    import numpy as np
    import torch
    from falcon_g1.cp1_policy import (
        ACTION_SCALE,
        DECIMATION,
        OBSERVATION_DIMS,
        OBSERVATION_ORDER,
        OBSERVATION_SCALES,
        OFFICIAL_POLICY_JOINT_ORDER,
        POLICY_OBSERVATION_DIM,
        SINGLE_FRAME_DIM,
        build_frame,
        JOINT_KD,
        JOINT_KP,
        OnnxReferencePolicy,
    )

    obs = env.reset_all()
    actor_obs = obs["actor_obs"]
    critic_obs = obs["critic_obs"]
    if tuple(actor_obs.shape) != (env.num_envs, POLICY_OBSERVATION_DIM):
        raise RuntimeError(f"ACTOR_OBS_SCHEMA_MISMATCH_{tuple(actor_obs.shape)}")
    if algo.num_act != {"lower_body": 15, "upper_body": 14}:
        raise RuntimeError(f"ACTION_BRANCH_SCHEMA_MISMATCH_{algo.num_act}")
    if int(config.robot.actions_dim) != 29 or int(config.robot.lower_body_actions_dim) != 15 or int(config.robot.upper_body_actions_dim) != 14:
        raise RuntimeError("CONFIG_ACTION_SCHEMA_MISMATCH")
    if abs(float(config.robot.control.action_scale) - ACTION_SCALE) > 1.0e-12:
        raise RuntimeError("ACTION_SCALE_MISMATCH")
    if abs(float(env.sim_dt) - 0.005) > 1.0e-12 or int(config.simulator.config.sim.control_decimation) != DECIMATION:
        raise RuntimeError("DT_OR_DECIMATION_MISMATCH")
    if not bool(config.env.config.residual_upper_body_action):
        raise RuntimeError("OFFICIAL_RESIDUAL_UPPER_MAPPING_MISSING")
    if any(bool(getattr(config.domain_rand, name)) for name in ("randomize_pd_gain", "randomize_friction", "randomize_link_mass", "randomize_base_mass", "randomize_base_com", "randomize_torque_rfi", "randomize_rfi_lim", "randomize_ctrl_delay", "push_robots")):
        raise RuntimeError("IMMUTABLE_PHYSICS_DOMAIN_RANDOMIZATION_ENABLED")

    field_reports = []
    raw = env.obs_buf_dict_raw["actor_obs"]
    sample_count = min(8, env.num_envs)
    for index in range(sample_count):
        fields = {}
        for name in OBSERVATION_ORDER:
            scaled = raw[name][index].detach().cpu().numpy().astype(np.float32)
            fields[name] = scaled / np.float32(OBSERVATION_SCALES[name])
        trusted = build_frame(fields)
        training_current = actor_obs[index, -SINGLE_FRAME_DIM:].detach().cpu().numpy()
        delta = training_current - trusted
        field_reports.append({
            "env_id": index,
            "mae": float(np.mean(np.abs(delta))),
            "max_abs": float(np.max(np.abs(delta))),
            "per_field_max_abs": {
                name: float(np.max(np.abs(delta[sum(OBSERVATION_DIMS[key] for key in OBSERVATION_ORDER[:position]):sum(OBSERVATION_DIMS[key] for key in OBSERVATION_ORDER[:position + 1])])))
                for position, name in enumerate(OBSERVATION_ORDER)
            },
        })
    if max(report["max_abs"] for report in field_reports) > 2.0e-6:
        raise RuntimeError("TRAINING_DEPLOYMENT_CURRENT_FRAME_AUDIT_FAILED")

    previous = actor_obs.detach().clone()
    history_max = []
    for _ in range(3):
        with torch.no_grad():
            action = algo.act_inference(previous)
        next_obs, _, done, _ = env.step({"actions": action})
        active = ~done.bool()
        if torch.any(active):
            history_max.append(float(torch.max(torch.abs(next_obs["actor_obs"][active, :-SINGLE_FRAME_DIM] - previous[active, SINGLE_FRAME_DIM:])).item()))
        previous = next_obs["actor_obs"].detach().clone()
    if not history_max or max(history_max) > 2.0e-6:
        raise RuntimeError("ACTOR_HISTORY_SLIDING_AUDIT_FAILED")

    reference = OnnxReferencePolicy(OFFICIAL_ONNX)
    sample_obs = previous[:sample_count].detach().cpu().numpy().astype(np.float32)
    comparison_obs = sample_obs
    if getattr(algo, "residual_adapter_installed", False):
        from falcon_g1.stage_a_residual_adapter import neutralize_reference_observation
        comparison_tensor = neutralize_reference_observation(previous[:sample_count].detach())
        with torch.no_grad():
            recovered = torch.cat(
                (
                    algo.actors["lower_body"].base_actor.act_inference(comparison_tensor),
                    algo.actors["upper_body"].base_actor.act_inference(comparison_tensor),
                ),
                dim=-1,
            ).cpu().numpy().astype(np.float32)
        comparison_obs = comparison_tensor.detach().cpu().numpy()
    else:
        with torch.no_grad():
            recovered = algo.act_inference(previous[:sample_count]).detach().cpu().numpy().astype(np.float32)
    teacher = np.concatenate([reference(item[None, :]) for item in comparison_obs], axis=0)
    actor_delta = recovered - teacher
    denom = float(np.linalg.norm(recovered.reshape(-1)) * np.linalg.norm(teacher.reshape(-1)))
    actor_numeric = {
        "samples": int(sample_count),
        "MAE": float(np.mean(np.abs(actor_delta))),
        "max_abs": float(np.max(np.abs(actor_delta))),
        "cosine_similarity": float(np.dot(recovered.reshape(-1), teacher.reshape(-1)) / denom) if denom else 1.0,
    }
    if require_official_actor_match and (
        actor_numeric["MAE"] > 1.0e-6
        or actor_numeric["max_abs"] > 1.0e-5
        or actor_numeric["cosine_similarity"] < 0.999999
    ):
        raise RuntimeError("RECOVERED_ACTOR_ENV_OBS_NUMERIC_AUDIT_FAILED")

    name_to_index = {name: position for position, name in enumerate(env.dof_names)}
    if set(name_to_index) != set(OFFICIAL_POLICY_JOINT_ORDER):
        raise RuntimeError("JOINT_NAME_SET_MISMATCH")
    p_gain_by_name = {name: float(env.p_gains[name_to_index[name]].item()) for name in OFFICIAL_POLICY_JOINT_ORDER}
    d_gain_by_name = {name: float(env.d_gains[name_to_index[name]].item()) for name in OFFICIAL_POLICY_JOINT_ORDER}
    expected_p = {name: float(JOINT_KP[position]) for position, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    expected_d = {name: float(JOINT_KD[position]) for position, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    pd_max_error = max(
        max(abs(p_gain_by_name[name] - expected_p[name]) for name in OFFICIAL_POLICY_JOINT_ORDER),
        max(abs(d_gain_by_name[name] - expected_d[name]) for name in OFFICIAL_POLICY_JOINT_ORDER),
    )
    if pd_max_error > 1.0e-6:
        raise RuntimeError("PD_CONSTANT_AUDIT_FAILED")

    return {
        "status": "PASS",
        "actor_obs": {"shape": list(actor_obs.shape), "single_frame_dim": SINGLE_FRAME_DIM, "history": 5, "order": list(OBSERVATION_ORDER)},
        "critic_obs": {"shape": list(critic_obs.shape), "training_only": True},
        "actions": {"concat": 29, "lower": 15, "upper": 14},
        "mapping": {"env_dof_names": list(env.dof_names), "official_policy_order": list(OFFICIAL_POLICY_JOINT_ORDER)},
        "control": {
            "action_scale": float(config.robot.control.action_scale),
            "dt": float(env.sim_dt),
            "decimation": int(config.simulator.config.sim.control_decimation),
            "residual_upper_body_action": True,
            "upper_target_mapping": (
                "adaptation: custom_upper_ref + 0.25 * effective_adapter_residual (neutral base canceled); anchors: ref_upper_dof_pos + 0.25 * action"
                if getattr(algo, "residual_adapter_installed", False)
                else "ref_upper_dof_pos + 0.25 * upper policy action"
            ),
            "waist_reference_residual": bool(config.env.config.get("stage_a_waist_reference_residual", False)),
            "waist_target_mapping": (
                "adaptation: waist_command + 0.25 * effective_adapter_residual (neutral base canceled); "
                "native/q0 anchors: default_joint_pos + 0.25 * waist action"
            ),
        },
        "physics": {"usd": str(FROZEN_USD), "usd_sha256": sha256(FROZEN_USD), "ground": "official terrain_locomotion_plane / grounded", "domain_randomization": "base preset with PD/friction/mass/CoM/RFI/delay/push explicitly disabled"},
        "pd": {"max_abs_error": pd_max_error, "kp_by_name": p_gain_by_name, "kd_by_name": d_gain_by_name},
        "current_frame_training_vs_deployment": field_reports,
        "history_sliding_max_abs": max(history_max),
        "actor_vs_official_onnx_on_training_states": {
            "bootstrap_exact_match_required": bool(require_official_actor_match),
            "metrics": actor_numeric,
        },
    }


def save_checkpoint(algo, path: Path, metadata: dict) -> dict:
    algo.save(str(path), infos={"provenance": "OFFICIAL_ONNX_ACTOR_BOOTSTRAP"})
    sidecar = path.with_suffix(path.suffix + ".json")
    payload = dict(metadata)
    payload.update({
        "checkpoint": str(path),
        "sha256": sha256(path),
        "actor_model_state_sha256": {key: module_state_sha256(module) for key, module in algo.actors.items()},
        "critic_model_state_sha256": {key: module_state_sha256(module) for key, module in algo.critics.items()},
        "optimizers_embedded": True,
        "saved_unix_s": time.time(),
    })
    write_json(sidecar, payload)
    return payload


def validate_resume(path: Path, run_root: Path) -> dict:
    resolved = path.resolve()
    checkpoint_root = (run_root / "checkpoints").resolve()
    if checkpoint_root not in resolved.parents:
        raise RuntimeError("RESUME_CHECKPOINT_OUTSIDE_CURRENT_CAMPAIGN")
    sidecar = resolved.with_suffix(resolved.suffix + ".json")
    if not resolved.is_file() or not sidecar.is_file():
        raise RuntimeError("RESUME_CHECKPOINT_OR_PROVENANCE_MISSING")
    metadata = json.loads(sidecar.read_text())
    if metadata.get("provenance") != "OFFICIAL_ONNX_ACTOR_BOOTSTRAP":
        raise RuntimeError("RESUME_PROVENANCE_NOT_ONNX_BOOTSTRAP")
    if sha256(resolved) != metadata.get("sha256"):
        raise RuntimeError("RESUME_CHECKPOINT_SHA_MISMATCH")
    return metadata


def run_v2_forensic_rollout(env, algo, output_path: Path) -> dict:
    """Exercise reset->2 s custom transition without any PPO update."""
    import torch

    if str(env.stage_a_mode).upper() != "RESIDUAL_ADAPTER_V2":
        raise RuntimeError("V2_FORENSIC_REQUIRES_RESIDUAL_ADAPTER_V2")
    actor_before = {
        key: flat_parameter_vector(module).clone() for key, module in algo.actors.items()
    }
    obs = env.reset_all()
    adaptation_ids = torch.nonzero(env.stage_a_adaptation_mask, as_tuple=False).flatten()
    if adaptation_ids.numel() == 0:
        raise RuntimeError("V2_FORENSIC_NO_ADAPTATION_ENV")
    env_id = int(adaptation_ids[0].item())
    # Keep this selected env in the forced adaptation identity for the target
    # audit. An unretrained full posture can fall before 2 s; allowing that
    # reset to switch the env to a q0 anchor would test sampling, not target
    # persistence. This hook is local to forensic mode and never enters PPO.
    original_assign = env._stage_a_assign

    def forced_forensic_assign(env_ids):
        original_assign(env_ids)
        selected = env_ids == env_id
        if torch.any(selected):
            selected_ids = env_ids[selected]
            env.stage_a_kind[selected_ids] = env._RESIDUAL_ADAPTER_ADAPTATION
            env.stage_a_adaptation_mask[selected_ids] = True
            env.stage_a_alpha[selected_ids] = 1.0
            env.stage_a_waist_fraction[selected_ids] = 1.0
            env.stage_a_velocity_level[selected_ids] = 0.3
            env.stage_a_transition_progress[selected_ids] = 0.0
            env._stage_a_refresh_target_buffers()

    env._stage_a_assign = forced_forensic_assign
    original_check_termination = env._check_termination

    def forensic_check_termination():
        original_check_termination()
        # Target-path evidence must span the full 2 s transition. This does
        # not claim dynamic stability and is explicitly reported as isolated.
        env.reset_buf[env_id] = 0
        env.time_out_buf[env_id] = 0

    env._check_termination = forensic_check_termination
    env.episode_length_buf[env_id] = 0
    env.reset_buf[env_id] = 0
    # Pin one env at alpha=1.0 solely to audit the entire custom target path.
    env.stage_a_alpha[env_id] = 1.0
    env.stage_a_waist_fraction[env_id] = 1.0
    env._stage_a_refresh_target_buffers()
    env.stage_a_transition_progress[env_id] = 0.0
    env.stage_a_target_alpha_effective[env_id] = 0.0
    env._stage_a_apply_persistent_commands()
    env._stage_a_apply_persistent_ref()
    env._compute_observations()
    obs = env.obs_buf_dict
    goal_upper = env.stage_a_target_upper_dof_pos[env_id].detach().clone()
    goal_waist = float(env.stage_a_adapter_waist_pitch.item())
    control_steps = int(math.ceil((env.stage_a_transition_s + 0.50) / float(env.dt)))
    samples, raw_log, weighted_log = [], {}, {}
    max_ref_error = 0.0
    max_waist_error = 0.0
    reset_count = 0

    def snapshot(control_step: int) -> None:
        nonlocal max_ref_error, max_waist_error
        progress = float(env.stage_a_transition_progress[env_id].item())
        expected_upper = goal_upper * progress
        expected_waist = goal_waist * progress
        ref = env.ref_upper_dof_pos[env_id].detach()
        waist = float(env.commands[env_id, 7].item())
        post_callback_ref = env.stage_a_ref_after_override[env_id].detach()
        post_callback_waist = float(env.stage_a_waist_after_override[env_id, 2].item())
        ref_error = float(torch.max(torch.abs(ref - post_callback_ref)).item())
        waist_error = abs(waist - post_callback_waist)
        max_ref_error = max(max_ref_error, ref_error)
        max_waist_error = max(max_waist_error, waist_error)
        state = env._stage_a_palm_state()
        samples.append({
            "control_step": int(control_step),
            "time_s": float(env.episode_length_buf[env_id].item() * env.dt),
            "transition_progress": progress,
            "target_alpha_effective": float(env.stage_a_target_alpha_effective[env_id].item()),
            "command_vx_mps": float(env.commands[env_id, 0].item()),
            "waist_command_rad": waist,
            "expected_waist_command_rad": expected_waist,
            "waist_command_abs_error_rad": waist_error,
            "ref_upper_max_abs_error_rad": ref_error,
            "ref_upper_norm_rad": float(torch.linalg.vector_norm(ref).item()),
            "expected_upper_norm_rad": float(torch.linalg.vector_norm(expected_upper).item()),
            "scheduled_ref_max_abs_error_rad": float(torch.max(torch.abs(ref - expected_upper)).item()),
            "scheduled_waist_abs_error_rad": abs(waist - expected_waist),
            "post_callback_waist_command_rad": post_callback_waist,
            "palm_target_world_z_m": state["target"][env_id, :, 2].detach().cpu().tolist(),
            "palm_target_alpha": float(state["target_alpha"][env_id].item()),
            "root_vx_mps": float(env.base_lin_vel[env_id, 0].item()),
            "root_vy_mps": float(env.base_lin_vel[env_id, 1].item()),
            "root_roll_proxy": float(env.projected_gravity[env_id, 1].item()),
            "root_pitch_proxy": float(env.projected_gravity[env_id, 0].item()),
            "reset_buf": int(env.reset_buf[env_id].item()),
        })

    snapshot(0)
    for step in range(1, control_steps + 1):
        with torch.no_grad():
            actions = algo.act_inference(obs["actor_obs"].to(algo.device))
        obs, _, dones, infos = env.step({"actions": actions})
        for key, value in infos.get("to_log", {}).items():
            if not (key.startswith("stage_a_reward_raw_") or key.startswith("stage_a_reward_weighted_")):
                continue
            scalar = float(value.detach().float().mean().item()) if torch.is_tensor(value) else float(value)
            target = raw_log if key.startswith("stage_a_reward_raw_") else weighted_log
            name = key.removeprefix("stage_a_reward_raw_").removeprefix("stage_a_reward_weighted_")
            target.setdefault(name, []).append(scalar)
        reset_count += int(dones[env_id].item())
        if step in {1, int(round(0.5 / env.dt)), int(round(1.0 / env.dt)), int(round(2.0 / env.dt)), control_steps}:
            snapshot(step)
    expected_terms = (
        "vx", "vy", "yaw", "waist", "upper_q", "palm_xyz", "palm_normal",
        "palm_distal", "heading", "lateral", "torque", "action_rate", "termination",
    )
    raw_mean = {key: float(sum(values) / len(values)) for key, values in raw_log.items() if values}
    weighted_mean = {key: float(sum(values) / len(values)) for key, values in weighted_log.items() if values}
    missing = [key for key in expected_terms if key not in raw_mean or key not in weighted_mean]
    final = samples[-1]
    actor_delta = {
        key: vector_delta(actor_before[key], algo.actors[key]) for key in algo.actors
    }
    positive_tracking_names = (
        "vx", "vy", "yaw", "waist", "upper_q", "palm_xyz", "palm_normal",
        "palm_distal", "heading", "lateral", "waist_custom", "upper_q_weak",
    )
    positive_tracking_total = sum(max(weighted_mean.get(name, 0.0), 0.0) for name in positive_tracking_names)
    custom_names = ("waist_custom", "upper_q_weak", "palm_xyz", "palm_normal", "palm_distal", "heading", "lateral")
    custom_balance = {
        name: (abs(weighted_mean.get(name, 0.0)) / positive_tracking_total if positive_tracking_total > 1.0e-12 else float("inf"))
        for name in custom_names
    }
    balance_failures = [name for name, ratio in custom_balance.items() if ratio > 0.40]
    termination_ratio = abs(weighted_mean.get("termination", 0.0)) / positive_tracking_total if positive_tracking_total > 1.0e-12 else float("inf")
    result = {
        "status": "PASS" if max_ref_error <= 2.0e-6 and max_waist_error <= 2.0e-6 and all(math.isfinite(float(value)) for value in final["palm_target_world_z_m"]) and not missing and not balance_failures and termination_ratio <= 1.0 and max(actor_delta.values()) == 0.0 else "FAIL",
        "contract": {
            "mode": "RESIDUAL_ADAPTER_V2",
            "no_actor_or_critic_update": True,
            "selected_env": env_id,
            "forced_alpha": 1.0,
            "transition_s": float(env.stage_a_transition_s),
            "control_dt_s": float(env.dt),
            "vx_mps": 0.3,
            "world_palm_z_final_m": 0.72,
            "selected_env_reset_suppressed_for_target_audit": True,
        },
        "target_persistence": {
            "max_ref_upper_abs_error_rad": max_ref_error,
            "max_waist_command_abs_error_rad": max_waist_error,
            "final_transition_progress": final["transition_progress"],
            "reset_count_selected_env": reset_count,
        },
        "reward_contribution": {
            "raw_mean": raw_mean,
            "weighted_mean": weighted_mean,
            "missing_required_terms": missing,
            "positive_tracking_weighted_total": positive_tracking_total,
            "custom_weighted_fraction_of_positive_tracking": custom_balance,
            "custom_terms_over_40_percent": balance_failures,
            "termination_abs_fraction_of_positive_tracking": termination_ratio,
        },
        "actor_parameter_delta": actor_delta,
        "deterministic_motion": {
            "root_vx_mean_mps": float(sum(item["root_vx_mps"] for item in samples) / max(len(samples), 1)),
            "root_vx_last_sample_mps": float(samples[-1]["root_vx_mps"]),
            "root_vy_mean_mps": float(sum(item["root_vy_mps"] for item in samples) / max(len(samples), 1)),
            "max_abs_roll_proxy": float(max(abs(item["root_roll_proxy"]) for item in samples)),
            "max_abs_pitch_proxy": float(max(abs(item["root_pitch_proxy"]) for item in samples)),
            "reset_count": int(reset_count),
        },
        "samples": samples,
    }
    write_json(output_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("forensic", "smoke", "capacity", "warmup", "train"))
    parser.add_argument("--num-envs", required=True, type=int)
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--campaign-start-epoch", required=True, type=float)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--anchor-total", type=float, default=0.40)
    parser.add_argument("--lower-actor-lr", type=float, default=5.0e-6)
    parser.add_argument("--upper-actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--stage-mode", choices=("POSTURE", "A1", "A1B", "SAGITTAL", "A1D", "A2", "RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"), default="A1")
    parser.add_argument("--curriculum-iteration-start", type=int, default=0)
    parser.add_argument("--a2-posture-id", choices=("Z074_BETA08", "Z074_BETA06", "Z074_BETA04"), default="Z074_BETA08")
    parser.add_argument("--a1d-force-stance", action="store_true", help="Failure-only A1D rescue: keep adaptation velocity at zero.")
    parser.add_argument("--actor-update-mode", choices=("none", "lower", "upper", "both"), default="both")
    parser.add_argument("--lower-update-contract", choices=("none", "sagittal"), default="none")
    parser.add_argument("--allowed-lower-actions", default="left_hip_pitch_joint,right_hip_pitch_joint,left_knee_joint,right_knee_joint,left_ankle_pitch_joint,right_ankle_pitch_joint,waist_pitch_joint")
    parser.add_argument("--teacher-lower-path", type=Path, default=None)
    parser.add_argument("--unfreeze-last-hidden", action="store_true")
    parser.add_argument("--teacher-strong-weight", type=float, default=0.25)
    parser.add_argument("--teacher-allowed-weight", type=float, default=0.02)
    parser.add_argument("--save-iterations", default=None, help="Comma-separated logical iterations to save")
    parser.add_argument("--bootstrap-artifact-root", type=Path, default=None)
    parser.add_argument("--adapter-action-std", type=float, default=0.20)
    parser.add_argument("--v2-level", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--alpha-fk-targets", type=Path, default=None)
    parser.add_argument("--enable-forward-progress", action="store_true")
    parser.add_argument("--independent-reward-logging", action="store_true")
    parser.add_argument(
        "--fast-inspired-objective", action="store_true",
        help="Opt-in V3B FAST-inspired adapter objective; never changes the frozen actor contract.",
    )
    parser.add_argument(
        "--final-task-training", action="store_true",
        help="Lock RESIDUAL_ADAPTER to the V3 final task: vx=.3, 70/30 final/q0, and a 2.5 s reference transition.",
    )
    parser.add_argument(
        "--v4-constrained-forward", action="store_true",
        help="Apply only the Stage-A V4 calibrated forward/stability PPO-Lagrangian engineering constraint.",
    )
    parser.add_argument(
        "--v4-constraint-calibration", type=Path, default=None,
        help="Immutable q0-derived V4 root/slip calibration JSON.",
    )
    parser.add_argument(
        "--v4-dual-lambda-init", default=None,
        help="Comma-separated persisted V4 dual values for a same-run continuation only.",
    )
    parser.add_argument(
        "--v4-partial-lower-base-finetune", action="store_true",
        help="V4 fallback: freeze zero adapter, train only exact lower base final hidden/output layers; resume only an identical partial branch.",
    )
    parser.add_argument(
        "--allow-v2-level-resume", action="store_true",
        help="Permit a checkpoint created under this same V2 campaign run root at a curriculum boundary.",
    )
    parser.add_argument(
        "--logical-iteration-start", type=int, default=None,
        help="Reset the actor-phase iteration counter after loading a critic warmup checkpoint.",
    )
    args = parser.parse_args()
    if args.anchor_total not in (0.25, 0.30, 0.40, 0.50):
        parser.error("--anchor-total is restricted to 0.25, 0.30, 0.40, or the one 0.50 forgetting fallback")
    if args.lower_actor_lr <= 0.0 or args.upper_actor_lr <= 0.0:
        parser.error("actor learning rates must be positive")
    if args.adapter_action_std <= 0.0:
        parser.error("--adapter-action-std must be positive")
    if args.stage_mode == "RESIDUAL_ADAPTER_V2" and args.alpha_fk_targets is None:
        parser.error("RESIDUAL_ADAPTER_V2 requires --alpha-fk-targets")
    if args.stage_mode == "RESIDUAL_ADAPTER_V2" and args.resume is not None and not args.allow_v2_level_resume:
        parser.error("RESIDUAL_ADAPTER_V2 only permits explicit same-campaign level resume")
    if args.final_task_training:
        if args.stage_mode != "RESIDUAL_ADAPTER":
            parser.error("--final-task-training requires --stage-mode RESIDUAL_ADAPTER")
        if not args.fast_inspired_objective:
            parser.error("--final-task-training requires --fast-inspired-objective")
        if abs(args.anchor_total - 0.30) > 1.0e-6:
            parser.error("--final-task-training requires --anchor-total 0.30")
    if args.v4_constrained_forward:
        if not args.final_task_training or not args.fast_inspired_objective:
            parser.error("--v4-constrained-forward requires the final FAST residual-adapter task")
        if args.v4_constraint_calibration is None:
            parser.error("--v4-constrained-forward requires --v4-constraint-calibration")
        if args.actor_update_mode != "lower":
            parser.error("--v4-constrained-forward requires --actor-update-mode lower (upper is frozen zero)")
    if args.v4_partial_lower_base_finetune:
        if not args.v4_constrained_forward:
            parser.error("--v4-partial-lower-base-finetune requires --v4-constrained-forward")
    v4_dual_lambda_init = None
    if args.v4_dual_lambda_init is not None:
        try:
            v4_dual_lambda_init = [float(value.strip()) for value in args.v4_dual_lambda_init.split(",")]
        except ValueError as exc:
            parser.error(f"--v4-dual-lambda-init must be numeric: {exc}")
        if not args.v4_constrained_forward or len(v4_dual_lambda_init) != 4 or any(value < 0.0 for value in v4_dual_lambda_init):
            parser.error("--v4-dual-lambda-init requires V4 and exactly four nonnegative values")
    run_root = args.run_root.resolve()
    stage_root = run_root / "training" / args.label
    result_path = stage_root / "worker_result.json"
    result = {"status": "FAIL", "mode": args.mode, "label": args.label, "num_envs": args.num_envs, "requested_iterations": args.iterations, "training_started": False}
    env = algo = None
    try:
        if time.time() >= args.deadline_epoch:
            raise RuntimeError("CAMPAIGN_WATCHDOG_EXPIRED_BEFORE_WORKER_START")
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
        if not FROZEN_USD.is_file() or not POSTURE_SOURCE.is_file():
            raise RuntimeError("FROZEN_USD_OR_POSTURE_SOURCE_MISSING")
        stage_root.mkdir(parents=True, exist_ok=True)
        sys.path[:0] = [str(REPO / "src"), str(FALCON)]
        import numpy as np
        import torch
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        from isaaclab.app import AppLauncher
        app_parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(app_parser)
        app_args, _ = app_parser.parse_known_args([])
        app_args.num_envs = int(args.num_envs)
        app_args.headless = True
        app_args.seed = int(args.seed)
        _app = AppLauncher(app_args).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from falcon_g1.stage_a_falcon_backend import (
            StageAFreshPPOMultiActorCritic,
            StageAResidualAdapterPPOMultiActorCritic,
        )

        postures, posture_provenance = load_postures()
        v4_calibration = (
            load_v4_constraint_calibration(args.v4_constraint_calibration)
            if args.v4_constrained_forward else None
        )
        config = compose_stage_a_config(
            args.num_envs,
            args.iterations,
            postures,
            args.anchor_total,
            args.lower_actor_lr,
            args.upper_actor_lr,
            args.stage_mode,
            args.curriculum_iteration_start,
            args.a2_posture_id,
            args.a1d_force_stance,
            args.adapter_action_std,
            args.v2_level,
            args.alpha_fk_targets,
            args.enable_forward_progress,
            args.independent_reward_logging,
            args.fast_inspired_objective,
            args.final_task_training,
            args.v4_constrained_forward,
            v4_calibration,
            v4_dual_lambda_init,
            args.v4_partial_lower_base_finetune,
        )
        os.chdir(FALCON)
        resolved_config_path = stage_root / "resolved_config.yaml"
        OmegaConf.save(config, resolved_config_path, resolve=True)
        resolved_config_sha256 = sha256(resolved_config_path)
        (stage_root / "resolved_config_sha256.txt").write_text(resolved_config_sha256 + "\n")
        git_diff = subprocess.run(
            ["git", "diff", "--binary", "--", "src/falcon_g1/stage_a_falcon_backend.py", "src/falcon_g1/stage_a_residual_adapter.py", "src/falcon_g1/stage_a_isaacsim_runtime.py", "scripts/stage_a_isaaclab_train_worker.py"],
            cwd=REPO, text=True, capture_output=True, check=False,
        )
        git_diff_path = stage_root / "stage_a_git_diff.patch"
        git_diff_path.write_text(git_diff.stdout)
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, capture_output=True, check=False)
        env = instantiate(config=config.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        if not isinstance(algo, StageAFreshPPOMultiActorCritic):
            raise RuntimeError("STAGE_A_PPO_TARGET_MISMATCH")
        algo.setup()
        adapter_mode = str(args.stage_mode).upper() in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}
        adapter_install_kwargs = {
            "custom_action_std": float(config.env.config.get("stage_a_adapter_custom_action_std", 0.20)),
            "cancel_base_reference_channels": bool(
                config.env.config.get("stage_a_adapter_cancel_base_reference_channels", True)
            ),
        }
        if args.v4_constrained_forward:
            stage_cfg = config.env.config.stage_a
            adapter_install_kwargs.update({
                "lower_allowed_indices": tuple(int(value) for value in stage_cfg.v4_lower_allowed_indices),
                "lower_adapter_action_bounds": tuple(float(value) for value in stage_cfg.v4_lower_action_bounds),
                # The custom upper target is a persistent direct PD reference.
                # q0 anchors still retain the official upper actor path.
                "freeze_upper_custom_reference_output": bool(
                    stage_cfg.v4_upper_custom_reference_frozen_zero
                ),
            })

        checkpoints = run_root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        resume_metadata = None
        actor_provenance = {}
        # The deployment contract is always audited. Numerical equality to
        # the frozen ONNX actor is only a hard requirement for the exact
        # recovered bootstrap. Supervised waist bootstrap artifacts are
        # intentionally changed actors and must be audited for schema/PD/
        # mapping compatibility instead.
        require_official_actor_match = False
        artifact_root = (args.bootstrap_artifact_root or (run_root / "artifacts")).resolve()
        if args.resume is not None:
            resume_metadata = validate_resume(args.resume, run_root)
            if args.v4_partial_lower_base_finetune:
                resume_curriculum = resume_metadata.get("curriculum", {})
                if not bool(resume_curriculum.get("v4_partial_lower_base_finetune", False)):
                    raise RuntimeError("V4_PARTIAL_LOWER_RESUME_REQUIRES_SAME_PARTIAL_BRANCH")
            if adapter_mode:
                if not isinstance(algo, StageAResidualAdapterPPOMultiActorCritic):
                    raise RuntimeError("RESIDUAL_ADAPTER_ALGO_TARGET_MISMATCH")
                algo.install_residual_adapters(**adapter_install_kwargs)
                # Construct the immutable exact teacher before checkpoint
                # load.  The saved branch contains only its trainable lower
                # base parameters; the separate exact teacher is deliberately
                # never updated nor serialized as a candidate actor.
                if args.v4_partial_lower_base_finetune:
                    algo.enable_v4_partial_lower_base_finetune()
            algo.load(str(args.resume.resolve()))
            if args.logical_iteration_start is not None:
                algo.current_learning_iteration = int(args.logical_iteration_start)
            actor_provenance = {
                "method": "partial_lower_campaign_resume" if args.v4_partial_lower_base_finetune else "campaign_resume",
                "parent_checkpoint": str(args.resume.resolve()),
                "metadata": resume_metadata,
            }
        else:
            lower_path = artifact_root / "lower_actor_recovered.pt"
            upper_path = artifact_root / "upper_actor_recovered.pt"
            lower = actor_artifact(lower_path, "lower_body", 15)
            upper = actor_artifact(upper_path, "upper_body", 14)
            algo.actors["lower_body"].load_state_dict(lower["actor_state_dict"], strict=True)
            algo.actors["upper_body"].load_state_dict(upper["actor_state_dict"], strict=True)
            require_official_actor_match = bool(
                lower.get("provenance") == "RECOVERED_DIRECTLY_FROM_FROZEN_OFFICIAL_ONNX"
                and upper.get("provenance") == "RECOVERED_DIRECTLY_FROM_FROZEN_OFFICIAL_ONNX"
            )
            actor_provenance = {
                "method": "exact_recovered_actor_weights",
                "lower": {"path": str(lower_path), "sha256": sha256(lower_path), "metadata": {key: lower[key] for key in lower if key != "actor_state_dict"}},
                "upper": {"path": str(upper_path), "sha256": sha256(upper_path), "metadata": {key: upper[key] for key in upper if key != "actor_state_dict"}},
                "critics": "fresh_random; no official critic/optimizer exists in the ONNX artifact",
            }
            if adapter_mode:
                if not isinstance(algo, StageAResidualAdapterPPOMultiActorCritic):
                    raise RuntimeError("RESIDUAL_ADAPTER_ALGO_TARGET_MISMATCH")
                algo.install_residual_adapters(**adapter_install_kwargs)
                if args.v4_partial_lower_base_finetune:
                    algo.enable_v4_partial_lower_base_finetune()
        algo.set_stage_a_learning_rates(lower_actor=args.lower_actor_lr, upper_actor=args.upper_actor_lr, critic=1.0e-4)
        if args.lower_update_contract != "none":
            import copy
            from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER
            teacher_path = args.teacher_lower_path
            if teacher_path is None:
                raise RuntimeError("LOWER_TEACHER_PATH_REQUIRED_FOR_CONSTRAINED_UPDATE")
            teacher_payload = actor_artifact(teacher_path.resolve(), "lower_body", 15)
            teacher_actor = copy.deepcopy(algo.actors["lower_body"])
            teacher_actor.load_state_dict(teacher_payload["actor_state_dict"], strict=True)
            names = [value.strip() for value in args.allowed_lower_actions.split(",") if value.strip()]
            unknown = sorted(set(names) - set(OFFICIAL_POLICY_JOINT_ORDER[:15]))
            if unknown:
                raise RuntimeError(f"LOWER_UPDATE_ACTION_NAME_UNKNOWN:{unknown}")
            allowed_indices = [OFFICIAL_POLICY_JOINT_ORDER.index(name) for name in names]
            algo.configure_lower_update_contract(
                allowed_indices,
                teacher_actor=teacher_actor,
                unfreeze_last_hidden=args.unfreeze_last_hidden,
                teacher_strong_weight=args.teacher_strong_weight,
                teacher_allowed_weight=args.teacher_allowed_weight,
            )
        audit = audit_contract(env, algo, config, stage_root, require_official_actor_match=require_official_actor_match)
        write_json(run_root / "artifacts" / "isaaclab_training_contract_audit.json", audit)
        initial = {"actor_lower": flat_parameter_vector(algo.actors["lower_body"]), "actor_upper": flat_parameter_vector(algo.actors["upper_body"]), "critic_lower": flat_parameter_vector(algo.critics["lower_body"]), "critic_upper": flat_parameter_vector(algo.critics["upper_body"])}
        checkpoint_metadata = {
            "provenance": "OFFICIAL_ONNX_ACTOR_BOOTSTRAP",
            "official_onnx": str(OFFICIAL_ONNX),
            "official_onnx_sha256": OFFICIAL_SHA,
            "falcon_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
            "iteration_label": "BOOTSTRAP_FROM_ONNX" if algo.current_learning_iteration == 0 else f"CAMPAIGN_ITER_{algo.current_learning_iteration}",
            "actor_provenance": actor_provenance,
            "critic_provenance": (
                "fresh critics and fresh AdamW optimizers in this worker"
                if args.resume is None else "critic and optimizer state resumed from the preceding campaign checkpoint"
            ),
            "curriculum": {
                "stage_mode": args.stage_mode,
                "iteration_start": int(args.curriculum_iteration_start),
                "v2_level": int(args.v2_level),
                "v2_transition_s": 2.0,
                "final_task_training": bool(args.final_task_training),
                "final_task_transition_s": 2.5 if args.final_task_training else None,
                "v4_constrained_forward": bool(args.v4_constrained_forward),
                "v4_partial_lower_base_finetune": bool(args.v4_partial_lower_base_finetune),
                "v4_partial_lower_base_contract": (
                    dict(getattr(algo, "v4_partial_lower_base_contract", {}))
                    if args.v4_partial_lower_base_finetune else None
                ),
                "v4_constraint_contract": (
                    {
                        "label": "PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT",
                        "calibration": {
                            "path": v4_calibration["path"],
                            "sha256": v4_calibration["sha256"],
                            "root_floor_m": v4_calibration["root_floor_m"],
                            "slip_threshold_mps": v4_calibration["slip_threshold_mps"],
                            "rolling_window_s": v4_calibration["rolling_window_s"],
                        },
                        "costs": {
                            "reverse": "relu(-mean_vx_window)^2",
                            "root": "relu(h_floor-root_z)^2",
                            "support": "relu(-support_margin_proxy)^2",
                            "slip": "relu(slip-threshold)^2",
                        },
                        "reverse_termination": "after transition+0.25s, 0.5s continuous rolling vx<0 and forward displacement<0",
                        "duals": {
                            "initial": list(config.env.config.stage_a.v4_dual_lambda_init),
                            "maximum": list(config.env.config.stage_a.v4_dual_lambda_max),
                            "update_per_s": list(config.env.config.stage_a.v4_dual_update_per_s),
                        },
                    }
                    if args.v4_constrained_forward else None
                ),
                "final_task_contract": (
                    {
                        "velocity_command_mps": [0.3, 0.0, 0.0],
                        "waist_pitch_rad": float(postures["Z072_BETA06"]["waist_pitch_rad"]),
                        "upper_target": "Z072_BETA06",
                        "upper14_full_precision": postures["Z072_BETA06"]["upper14"],
                        "physical_palm_world_z_m": 0.72,
                        "distribution": {"final_task": 0.70, "q0_default_retention": 0.30},
                        "transition": "episode-local 2.5 s smoothstep; no independent alpha task sampling",
                        "no_box_no_force": True,
                    }
                    if args.final_task_training else None
                ),
                "v2_alpha_targets": str(args.alpha_fk_targets.resolve()) if args.alpha_fk_targets else None,
                "v2_alpha_targets_sha256": sha256(args.alpha_fk_targets.resolve()) if args.alpha_fk_targets and args.alpha_fk_targets.is_file() else None,
                "independent_reward_logging": bool(args.independent_reward_logging),
                "forward_progress_reward_enabled": bool(args.enable_forward_progress),
                "fast_inspired_objective": bool(args.fast_inspired_objective),
                "fast_objective_contract": (
                    {
                        "label": "FAST_INSPIRED_TASK_ADAPTED_KL",
                        "actor_obs_dim": 575,
                        "critic_privileged_dim": 8,
                        "parseval": "adapter hidden linear layers only; final output excluded",
                        "adapter_action_rate": "delta_a[t]-delta_a[t-1] only",
                        "lower_teacher_preservation": "lower locomotion channels only; upper14 and waist exempt",
                        "lower_teacher_final_task_ratio": (
                            0.0 if args.v4_constrained_forward else 0.40
                        ) if args.final_task_training else None,
                        "adaptive_tracking": (
                            "palm/weak-upper-q only, support-aware, [0.50, 1.00]; locomotion and stability unchanged"
                            if args.final_task_training else None
                        ),
                    }
                    if args.fast_inspired_objective else None
                ),
                "a1d_force_stance": bool(args.a1d_force_stance),
                "actor_update_mode": args.actor_update_mode,
                "a2_posture_id": args.a2_posture_id,
                "a2_upper14_full_precision": postures[args.a2_posture_id]["upper14"],
                "a2_waist_pitch_rad": postures[args.a2_posture_id]["waist_pitch_rad"],
                "a1_waist_schedule_deg": {"0-20": [0.0, 4.0], "20-40": [0.0, 6.0], "40-80": [0.0, 8.0]},
                "a1b_waist_schedule_deg": {"0-25": [0.0, 2.0], "25-50": [0.0, 4.0], "50-100": [0.0, 6.0], "100-150": [0.0, 8.0]},
                "a1b_nominal_focus": {"angle_deg": 6.0, "sampling_note": "mixed uniform workspace plus over-sampled 4/6/8 degree points after iteration 100"},
                "sagittal_schedule_deg": {"0-20": [0.0, 3.0], "20+": [0.0, 6.0]},
                "a1d_waist_schedule_deg": {"0-15": [0.0, 2.0], "15-30": [0.0, 4.0], "30+": [0.0, 6.0]},
                "a1d_velocity_schedule_mps": {"0-50": [0.0], "50-70": [0.0, 0.1], "70-100": [0.0, 0.1, 0.2], "100+": [0.0, 0.1, 0.2, 0.3]},
                "a1d_target": {"upper": "default/q0", "waist_pitch_rad": math.radians(6.0), "command": "0 -> 0.1 -> 0.2 -> 0.3 m/s"},
                "a2_alpha_schedule": {"0-25": [0.25, 0.50], "25-50": [0.50, 0.75], "50+": [0.75, 1.0]},
            },
            "training_distribution": (
                {
                    "final_task": 0.70,
                    "q0_default_retention": 0.30,
                    "native_anchor": 0.0,
                    "velocity_command_mps": [0.3, 0.0, 0.0],
                    "independent_alpha_sampling": False,
                }
                if args.final_task_training else {
                    "anchor_total": float(args.anchor_total),
                    "native_anchor": float(args.anchor_total / 2.0),
                    "q0_vx03_anchor": float(args.anchor_total / 2.0),
                    "adaptation_relative_ratio": {"Z074_BETA08": "5/7", "Z074_BETA06": "1/7", "Z072_BETA08": "1/7"},
                }
            ),
            "learning_rates": {"lower_actor": float(args.lower_actor_lr), "upper_actor": float(args.upper_actor_lr), "critic": 1.0e-4},
            "adapter_probe": {"custom_action_std": float(args.adapter_action_std), "fresh_zero_initialized": True},
            "lower_update_contract": {
                "mode": args.lower_update_contract,
                "allowed_action_names": [value.strip() for value in args.allowed_lower_actions.split(",") if value.strip()],
                "teacher_lower_path": str(args.teacher_lower_path) if args.teacher_lower_path else None,
                "unfreeze_last_hidden": bool(args.unfreeze_last_hidden),
                "teacher_strong_weight": float(args.teacher_strong_weight),
                "teacher_allowed_weight": float(args.teacher_allowed_weight),
            },
            "residual_adapter": (
                dict(algo.adapter_output_contract)
                if getattr(algo, "residual_adapter_installed", False) else None
            ),
            "exploration_std": {key: float(actor.std.mean().item()) for key, actor in algo.actors.items()},
            "posture_provenance": posture_provenance,
            "contract_audit": str(run_root / "artifacts" / "isaaclab_training_contract_audit.json"),
            "resolved_config": str(resolved_config_path),
            "resolved_config_sha256": resolved_config_sha256,
            "stage_a_git_diff": {
                "path": str(git_diff_path),
                "sha256": sha256(git_diff_path),
                "returncode": int(git_diff.returncode),
                "head": git_head.stdout.strip() if git_head.returncode == 0 else None,
            },
        }
        bootstrap_path = checkpoints / f"{args.label}_bootstrap_iter{algo.current_learning_iteration:04d}.pt"
        bootstrap_metadata = save_checkpoint(algo, bootstrap_path, checkpoint_metadata)
        checkpoint_records = {"bootstrap": bootstrap_metadata}

        result["training_started"] = args.mode != "forensic"
        if args.mode == "forensic":
            forensic_path = stage_root / "v2_forensic.json"
            result["forensic"] = run_v2_forensic_rollout(env, algo, forensic_path)
            if result["forensic"].get("status") != "PASS":
                raise RuntimeError("V2_FORENSIC_CONTRACT_GATE_FAILED")
        elif args.mode == "smoke":
            if args.fast_inspired_objective:
                # V3B objective smoke is a short, normal PPO update sequence.
                # It intentionally does not reuse the old critic-only/actor
                # split because that split never exercised the new objective.
                algo.set_actor_branch_updates_enabled(True, True)
                actor_before = {key: flat_parameter_vector(algo.actors[key]) for key in algo.actors}
                critic_before = {key: flat_parameter_vector(algo.critics[key]) for key in algo.critics}
                requested_smoke_iterations = min(max(int(args.iterations), 1), 5)
                completed_smoke = algo.learn_bounded(requested_smoke_iterations, args.deadline_epoch)
                actor_delta = {
                    key: vector_delta(actor_before[key], algo.actors[key]) for key in algo.actors
                }
                critic_delta = {
                    key: vector_delta(critic_before[key], algo.critics[key]) for key in algo.critics
                }
                stats = list(algo.stage_a_iteration_stats[-requested_smoke_iterations:])

                def mean_loss(name: str) -> float:
                    values = [float(item.get("loss", {}).get(name, 0.0)) for item in stats]
                    return float(sum(values) / max(len(values), 1))

                raw_mean, weighted_mean = {}, {}
                for item in stats:
                    contribution = item.get("reward_contribution", {})
                    for name, value in contribution.get("raw_mean", {}).items():
                        raw_mean.setdefault(name, []).append(float(value))
                    for name, value in contribution.get("weighted_mean", {}).items():
                        weighted_mean.setdefault(name, []).append(float(value))
                raw_mean = {name: float(sum(values) / len(values)) for name, values in raw_mean.items() if values}
                weighted_mean = {name: float(sum(values) / len(values)) for name, values in weighted_mean.items() if values}
                positive_names = (
                    "vx", "vy", "yaw", "waist", "upper_q", "palm_xyz", "palm_normal",
                    "palm_distal", "heading", "lateral", "com_support",
                )
                penalty_names = (
                    "adapter_delta_action_rate_lower", "adapter_delta_action_rate_upper",
                    "foot_slip", "torque", "torque_upper", "action_rate", "action_rate_upper",
                )
                positive_total = sum(max(weighted_mean.get(name, 0.0), 0.0) for name in positive_names)
                adaptation_penalty_abs = sum(abs(weighted_mean.get(name, 0.0)) for name in penalty_names)
                termination_abs = abs(weighted_mean.get("termination", 0.0))
                smoke_summary = {
                    "status": "PASS" if (
                        completed_smoke
                        and all(value > 0.0 for value in actor_delta.values())
                        and all(value > 0.0 for value in critic_delta.values())
                        and all(bool(item.get("finite", {}).get("actor_obs", False)) for item in stats)
                        and adaptation_penalty_abs <= 10.0 * max(positive_total, 1.0e-6)
                    ) else "FAIL",
                    "updates_requested": requested_smoke_iterations,
                    "updates_completed": len(stats),
                    "completed_without_watchdog": bool(completed_smoke),
                    "parameter_delta": {"actor": actor_delta, "critic": critic_delta},
                    "rl_loss": {
                        "surrogate_lower": mean_loss("Surrogate_lower_body"),
                        "surrogate_upper": mean_loss("Surrogate_upper_body"),
                        "value_lower": mean_loss("Value_lower_body"),
                        "value_upper": mean_loss("Value_upper_body"),
                        "entropy_lower": mean_loss("Entropy_lower_body"),
                        "entropy_upper": mean_loss("Entropy_upper_body"),
                    },
                    "parseval_loss": {
                        "lower_weighted": mean_loss("Parseval_lower_body"),
                        "upper_weighted": mean_loss("Parseval_upper_body"),
                    },
                    "lower_teacher_loss": {
                        "label": "FAST_INSPIRED_TASK_ADAPTED_KL",
                        "lower_weighted": mean_loss("FAST_INSPIRED_TASK_ADAPTED_KL_lower_body"),
                        "upper_weighted": mean_loss("FAST_INSPIRED_TASK_ADAPTED_KL_upper_body"),
                        "scope": "lower locomotion channels only; upper14 and waist exempt",
                    },
                    "reward_metrics": {
                        "delta_action_rate": {
                            "raw_lower": raw_mean.get("adapter_delta_action_rate_lower", 0.0),
                            "raw_upper": raw_mean.get("adapter_delta_action_rate_upper", 0.0),
                            "weighted_lower": weighted_mean.get("adapter_delta_action_rate_lower", 0.0),
                            "weighted_upper": weighted_mean.get("adapter_delta_action_rate_upper", 0.0),
                        },
                        "com_cop_stability_reward": weighted_mean.get("com_support", 0.0),
                        "palm_reward": sum(weighted_mean.get(name, 0.0) for name in ("palm_xyz", "palm_normal", "palm_distal")),
                        "vx": weighted_mean.get("vx", 0.0),
                        "vy": weighted_mean.get("vy", 0.0),
                        "yaw": weighted_mean.get("yaw", 0.0),
                        "termination": weighted_mean.get("termination", 0.0),
                        "old_combined_action_rate_weighted": {
                            "lower": weighted_mean.get("action_rate", 0.0),
                            "upper": weighted_mean.get("action_rate_upper", 0.0),
                        },
                    },
                    "weighted_contribution_balance": {
                        "positive_tracking_total": positive_total,
                        "adaptation_penalty_abs_total": adaptation_penalty_abs,
                        "adaptation_penalty_over_positive": adaptation_penalty_abs / max(positive_total, 1.0e-6),
                        "termination_abs": termination_abs,
                        "termination_over_positive": termination_abs / max(positive_total, 1.0e-6),
                        "gate": "penalty absolute contribution <= 10x positive tracking; termination reported separately",
                    },
                    "telemetry": {
                        "com_cop_distance_m": float(sum(item.get("reward_terms", {}).get("stage_a_fast_com_cop_distance_m", 0.0) for item in stats) / max(len(stats), 1)),
                        "support_margin_proxy_m": float(sum(item.get("reward_terms", {}).get("stage_a_fast_support_margin_proxy_m", 0.0) for item in stats) / max(len(stats), 1)),
                        "foot_slip_mps": float(sum(item.get("reward_terms", {}).get("stage_a_fast_foot_slip_mps", 0.0) for item in stats) / max(len(stats), 1)),
                        "contact_ratio": float(sum(item.get("reward_terms", {}).get("stage_a_fast_contact_ratio", 0.0) for item in stats) / max(len(stats), 1)),
                    },
                    "iteration_stats": stats,
                }
                write_json(stage_root / "objective_smoke.json", smoke_summary)
                if smoke_summary["status"] != "PASS":
                    raise RuntimeError("FAST_OBJECTIVE_SMOKE_GATE_FAILED")
                result["smoke"] = smoke_summary
            else:
                algo.set_actor_updates_enabled(False)
                critic_before = {key: flat_parameter_vector(algo.critics[key]) for key in algo.critics}
                actor_before_critic_only = {key: flat_parameter_vector(algo.actors[key]) for key in algo.actors}
                completed_critic = algo.learn_bounded(1, args.deadline_epoch)
                critic_only_delta = {
                    "actor_lower": vector_delta(actor_before_critic_only["lower_body"], algo.actors["lower_body"]),
                    "actor_upper": vector_delta(actor_before_critic_only["upper_body"], algo.actors["upper_body"]),
                    "critic_lower": vector_delta(critic_before["lower_body"], algo.critics["lower_body"]),
                    "critic_upper": vector_delta(critic_before["upper_body"], algo.critics["upper_body"]),
                }
                algo.set_actor_updates_enabled(True)
                before_actor_smoke = {key: flat_parameter_vector(algo.actors[key]) for key in algo.actors}
                completed_actor = algo.learn_bounded(1, args.deadline_epoch)
                smoke_actor_delta = {
                    "actor_lower": vector_delta(before_actor_smoke["lower_body"], algo.actors["lower_body"]),
                    "actor_upper": vector_delta(before_actor_smoke["upper_body"], algo.actors["upper_body"]),
                }
                if not completed_critic or not completed_actor or critic_only_delta["critic_lower"] <= 0.0 or critic_only_delta["critic_upper"] <= 0.0 or critic_only_delta["actor_lower"] != 0.0 or critic_only_delta["actor_upper"] != 0.0 or smoke_actor_delta["actor_lower"] <= 0.0 or smoke_actor_delta["actor_upper"] <= 0.0:
                    raise RuntimeError("PPO_SMOKE_PARAMETER_DELTA_GATE_FAILED")
                result["smoke"] = {"critic_only_parameter_delta": critic_only_delta, "actor_update_parameter_delta": smoke_actor_delta}
        else:
            if args.mode == "warmup" or args.actor_update_mode == "none":
                algo.set_actor_branch_updates_enabled(False, False)
            elif args.actor_update_mode == "lower":
                algo.set_actor_branch_updates_enabled(True, False)
            elif args.actor_update_mode == "upper":
                algo.set_actor_branch_updates_enabled(False, True)
            else:
                algo.set_actor_branch_updates_enabled(True, True)
            if args.lower_update_contract != "none":
                algo._apply_lower_update_requires_grad()

            def checkpoint_callback(iteration: int, stat: dict) -> None:
                if args.save_iterations:
                    save_iterations = {int(value) for value in args.save_iterations.split(",") if value.strip()}
                elif args.stage_mode in {"A1B", "SAGITTAL", "A1D"}:
                    save_iterations = {15, 25, 40, 60, 75, 100, 125, 150}
                else:
                    save_iterations = {10, 25, 50, 75, 100, 150, 200}
                if args.mode == "train" and iteration in save_iterations:
                    checkpoint_records[str(iteration)] = save_checkpoint(
                        algo,
                        checkpoints / f"{args.label}_iter{iteration:04d}.pt",
                        checkpoint_metadata | {"iteration_label": f"CAMPAIGN_ITER_{iteration}", "iteration_stat": stat},
                    )

            completed = algo.learn_bounded(args.iterations, args.deadline_epoch, on_iteration=checkpoint_callback)
            if not completed:
                result["watchdog_stopped"] = True

        final_delta = {
            "actor_lower": vector_delta(initial["actor_lower"], algo.actors["lower_body"]),
            "actor_upper": vector_delta(initial["actor_upper"], algo.actors["upper_body"]),
            "critic_lower": vector_delta(initial["critic_lower"], algo.critics["lower_body"]),
            "critic_upper": vector_delta(initial["critic_upper"], algo.critics["upper_body"]),
        }
        finite = {"actor_lower": module_is_finite(algo.actors["lower_body"]), "actor_upper": module_is_finite(algo.actors["upper_body"]), "critic_lower": module_is_finite(algo.critics["lower_body"]), "critic_upper": module_is_finite(algo.critics["upper_body"])}
        if not all(finite.values()):
            raise FloatingPointError("NONFINITE_MODEL_PARAMETER")
        if args.actor_update_mode == "lower" and final_delta["actor_upper"] > 1.0e-10:
            raise RuntimeError(f"A1_UPPER_ACTOR_NOT_FROZEN:{final_delta['actor_upper']}")
        if args.actor_update_mode == "none" and max(final_delta["actor_lower"], final_delta["actor_upper"]) > 1.0e-10:
            raise RuntimeError("ACTOR_UPDATE_DISABLED_BUT_PARAMETERS_CHANGED")
        final_path = checkpoints / f"{args.label}_iter{algo.current_learning_iteration:04d}.pt"
        final_metadata = save_checkpoint(algo, final_path, checkpoint_metadata | {"iteration_label": f"CAMPAIGN_ITER_{algo.current_learning_iteration}"})
        checkpoint_records["final"] = final_metadata
        reloaded = torch.load(final_path, map_location="cpu", weights_only=False)
        for key in ("actor_model_state_dict", "critic_model_state_dict", "actor_optimizer_state_dict", "critic_optimizer_state_dict", "iter"):
            if key not in reloaded:
                raise RuntimeError(f"CHECKPOINT_RELOAD_MISSING_{key}")
        write_json(stage_root / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
        result.update({
            "status": "PASS",
            "bootstrap_checkpoint": bootstrap_metadata,
            "final_checkpoint": final_metadata,
            "checkpoint_records": checkpoint_records,
            "resume": resume_metadata,
            "contract_audit": audit,
            "parameter_delta_from_worker_start": final_delta,
            "finite": finite,
            "iterations_completed": int(algo.current_learning_iteration),
            "iteration_stats": str(stage_root / "iteration_stats.json"),
            "campaign_elapsed_s": float(time.time() - args.campaign_start_epoch),
        })
    except Exception as exc:
        result.update({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    finally:
        result["finished_unix_s"] = time.time()
        write_json(result_path, result)
        print(json.dumps(clean(result), indent=2), flush=True)
        os._exit(0 if result.get("status") == "PASS" else 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
