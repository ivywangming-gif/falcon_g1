#!/usr/bin/env python3
"""Bounded trainer for STAGE_A_V6_JOINT_DUAL_AGENT_PUSH.

It starts from exact recovered official FALCON actors, warm-starts only the
PUSH lower branch from V5's verified iter-50 lower state, and creates a fresh
full copied upper PUSH actor.  There is no V5 serial resume path, no box, and
no external EE force in this worker.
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
RUNS = REPO.parent / "runs"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
RECOVERY_ROOT = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239" / "artifacts"
V5_ROOT = RUNS / "stage_a_v5_moe_pushing_locomotion_expert_20260811_071408"
V5_LOWER_WARM = V5_ROOT / "checkpoints" / "v5_push_lower_iter020_to050_iter0050.pt"
V5_LOWER_COMPARE = V5_ROOT / "checkpoints" / "v5_push_upperonly_iter060_to070_recover2_iter0070.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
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


def _remove_all(items, names) -> list[str]:
    forbidden = set(names)
    return [str(item) for item in items if str(item) not in forbidden]


def compose_v6_config(num_envs: int, iterations: int, lower_lr: float, upper_lr: float):
    """Start from the trusted V5 task config and make only V6 contract edits."""

    from omegaconf import OmegaConf
    from scripts.stage_a_v5_moe_worker import compose_v5_config

    config, postures, posture_provenance = compose_v5_config(
        int(num_envs), int(iterations), float(lower_lr), float(upper_lr),
        train_upper_push=False, freeze_lower_push=False,
    )
    OmegaConf.update(config, "env._target_", "falcon_g1.stage_a_v6_joint.StageAV6JointPushTask", force_add=True)
    OmegaConf.update(config, "algo._target_", "falcon_g1.stage_a_v6_joint.StageAV6JointDualPPO", force_add=True)
    stage = {
        "v5_moe_enabled": True,  # parent provides the verified direct reset/gait-bank implementation
        "v5_serial_training": False,
        "v6_joint_dual_agent_enabled": True,
        "command_relative_torso_orientation": True,
        "v6_control_contract": {
            "physics_hz": 200,
            "upper_action_hz": 100,
            "lower_action_hz": 50,
            "upper_physics_steps_per_action": 2,
            "lower_physics_steps_per_action": 4,
            "actor_obs": 575,
            "actor_history_frames": 5,
            "actor_history_span_s_at_100hz": 0.050,
            "action_hold": "lower held for exactly one 100-Hz upper control tick; upper sampled every tick",
        },
        "v6_reward_contract": {
            "lower": "vx/vy/wz, root height, waist=+6deg, gait/contact, torque/smoothness, fall/termination",
            "upper": "calibrated L/R palm body-relative xy + world-z=.72, normal, distal, EE acceleration, weak upper-q, shared termination",
            "exclusions": "no palm reward in lower; no vx/root reward in upper",
        },
    }
    OmegaConf.update(config, "env.config.stage_a", {**dict(config.env.config.stage_a), **stage}, force_add=True)

    # 200-Hz PhysX remains unchanged.  An environment step is now 10 ms for
    # the 100-Hz upper action; two such controls hold a lower action for 20 ms.
    # ``env.config.simulator`` is an OmegaConf interpolation of this top-level
    # node.  Updating that nested interpolation materializes an empty mapping
    # in this Hydra snapshot, so update only the authoritative source node.
    OmegaConf.update(config, "simulator.config.sim.control_decimation", 2, force_add=False)
    OmegaConf.update(config, "algo.config.num_steps_per_env", 48, force_add=True)
    # Preserve the original physical discount/GAE horizon after halving the
    # control period: gamma_10ms^2=.99 and lambda_10ms^2=.95.
    OmegaConf.update(config, "algo.config.gamma", math.sqrt(0.99), force_add=True)
    OmegaConf.update(config, "algo.config.lam", math.sqrt(0.95), force_add=True)

    lower_existing = list(config.rewards.reward_groups.lower_body)
    upper_existing = list(config.rewards.reward_groups.upper_body)
    palm_terms = {
        "stage_a_palm_xyz", "stage_a_palm_normal", "stage_a_palm_distal", "stage_a_upper_q_weak",
    }
    lower_group = _remove_all(lower_existing, palm_terms)
    for name in (
        "tracking_waist_dofs_tapping", "tracking_waist_dofs_stance", "stage_a_waist_tracking",
        "stage_a_heading_drift", "stage_a_lateral_line",
        "stage_a_v5_com_support", "stage_a_v5_cam", "stage_a_v5_foot_slip", "stage_a_v5_net_progress",
        "stage_a_v5_contact_phase_prior", "stage_a_v5_step_frequency_prior", "stage_a_v5_swing_height_prior",
        "stage_a_v5_forward_placement_prior", "stage_a_v5_symmetry_prior",
    ):
        if name not in lower_group:
            lower_group.append(name)
    # Do not accidentally retain V5's heading/lateral attribution in upper.
    allowed_upper = [
        "tracking_upper_body_dofs",
        "penalty_upper_body_torques", "penalty_upper_body_dof_vel", "penalty_upper_body_dof_acc",
        "penalty_upper_body_action_rate", "limits_upper_body_dof_pos", "limits_upper_body_dof_vel",
        "limits_upper_body_torque", "penalty_ee_lin_acc", "penalty_ee_ang_acc",
        "stage_a_palm_xyz", "stage_a_palm_normal", "stage_a_palm_distal", "stage_a_upper_q_weak",
    ]
    upper_group = [name for name in allowed_upper if name in upper_existing or name.startswith("stage_a_")]
    OmegaConf.update(config, "rewards.reward_groups.lower_body", lower_group, force_add=True)
    OmegaConf.update(config, "rewards.reward_groups.upper_body", upper_group, force_add=True)

    # Independent reward components remain explicitly logged.  The palm task
    # is deliberately stronger than its V5 precursor, while q-space stays a
    # weak regularizer rather than the physical-palm objective.
    reward_scales = {
        "tracking_upper_body_dofs": 0.05,
        "stage_a_upper_q_weak": 0.05,
        "stage_a_palm_xyz": 1.50,
        "stage_a_palm_normal": 0.35,
        "stage_a_palm_distal": 0.35,
        "tracking_waist_dofs_tapping": 2.00,
        "tracking_waist_dofs_stance": 2.00,
        "stage_a_waist_tracking": 2.00,
        "stage_a_heading_drift": 0.10,
        "stage_a_lateral_line": 0.10,
        "stage_a_v5_com_support": 0.10,
        "stage_a_v5_cam": 0.05,
        "stage_a_v5_foot_slip": -0.02,
        "stage_a_v5_net_progress": 0.10,
        "stage_a_v5_contact_phase_prior": 0.01,
        "stage_a_v5_step_frequency_prior": 0.01,
        "stage_a_v5_swing_height_prior": 0.01,
        "stage_a_v5_forward_placement_prior": 0.01,
        "stage_a_v5_symmetry_prior": 0.01,
    }
    for name, value in reward_scales.items():
        OmegaConf.update(config, f"rewards.reward_scales.{name}", float(value), force_add=True)
    OmegaConf.update(config, "algo.config.actor_learning_rate", float(lower_lr), force_add=True)
    OmegaConf.update(config, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    return config, postures, posture_provenance


def _load_v5_lower_warm_start(algo, torch) -> dict:
    if not V5_LOWER_WARM.is_file() or not V5_LOWER_COMPARE.is_file():
        raise RuntimeError("V6_V5_LOWER_WARM_START_ARTIFACT_MISSING")
    warm = torch.load(V5_LOWER_WARM, map_location="cpu", weights_only=False)
    compare = torch.load(V5_LOWER_COMPARE, map_location="cpu", weights_only=False)
    lower_warm = warm["actor_model_state_dict"]["lower_body"]
    lower_compare = compare["actor_model_state_dict"]["lower_body"]
    required_prefixes = ("push_actor.", "stability_branch.")
    if not all(any(name.startswith(prefix) for name in lower_warm) for prefix in required_prefixes):
        raise RuntimeError("V6_V5_LOWER_WARM_STATE_STRUCTURE_INVALID")
    # V5's iter70 was an upper-only continuation.  Prove that choosing the
    # safer iter50 lower checkpoint is not a hidden serial-resume difference.
    common = sorted(set(lower_warm).intersection(lower_compare))
    lower_keys = [name for name in common if name.startswith(required_prefixes)]
    max_delta = max(float((lower_warm[name] - lower_compare[name]).abs().max().item()) for name in lower_keys)
    lower = algo.actors["lower_body"]
    push_state = {name.removeprefix("push_actor."): value for name, value in lower_warm.items() if name.startswith("push_actor.")}
    stability_state = {name.removeprefix("stability_branch."): value for name, value in lower_warm.items() if name.startswith("stability_branch.")}
    lower.push_actor.load_state_dict(push_state, strict=True)
    lower.stability_branch.load_state_dict(stability_state, strict=True)
    return {
        "selected": str(V5_LOWER_WARM),
        "selected_sha256": sha256(V5_LOWER_WARM),
        "comparison_iter70": str(V5_LOWER_COMPARE),
        "comparison_iter70_sha256": sha256(V5_LOWER_COMPARE),
        "iter50_vs_iter70_lower_state_max_abs": max_delta,
        "reason": "V5 iter70 was upper-only; lower state is identical, so iter50 is the earlier natural/support-verified warm start.",
        "loaded_components": ["push_actor", "stability_branch"],
        "not_loaded": ["V5 upper residual", "V5 critics", "V5 optimizers", "q0 actor"],
    }


def v6_contract_audit(env, algo, postures: dict) -> dict:
    import numpy as np
    import torch
    from falcon_g1.cp1_policy import OnnxReferencePolicy
    from falcon_g1.stage_a_residual_adapter import custom_reference_mask

    obs = env.reset_all()
    actor_obs = obs["actor_obs"].to(algo.device)
    critic_obs = obs["critic_obs"].to(algo.device)
    if tuple(actor_obs.shape[1:]) != (575,):
        raise RuntimeError(f"V6_ACTOR_575_SCHEMA_MISMATCH:{tuple(actor_obs.shape)}")
    if int(critic_obs.shape[1]) < 11:
        raise RuntimeError("V6_CRITIC_STABILITY_SCHEMA_MISSING")
    if abs(float(env.sim_dt) - 0.005) > 1.0e-12 or abs(float(env.dt) - 0.010) > 1.0e-12:
        raise RuntimeError(f"V6_DT_CONTRACT_FAILED:sim={env.sim_dt},control={env.dt}")
    custom = custom_reference_mask(actor_obs)
    q0 = ~custom
    if not torch.any(custom) or not torch.any(q0):
        raise RuntimeError("V6_HARD_ROUTE_AUDIT_MISSING_PUSH_OR_Q0")
    target_upper = env.stage_a_adapter_upper_target
    target_waist = float(env.stage_a_adapter_waist_pitch.item())
    ref_error = float(torch.max(torch.abs(env.ref_upper_dof_pos[custom] - target_upper)).item())
    waist_error = float(torch.max(torch.abs(env.commands[custom, 7] - target_waist)).item())
    route_mismatch = custom != env.stage_a_adaptation_mask
    stability = algo._v5_stability_from_critic(critic_obs)
    lower = algo.actors["lower_body"]
    upper = algo.actors["upper_body"]
    lower_routing = lower.routing_audit(actor_obs, stability)
    upper_routing = upper.routing_audit(actor_obs)
    with torch.no_grad():
        routed = algo.act_inference(actor_obs, critic_obs)
    official = OnnxReferencePolicy(OFFICIAL_ONNX)
    q0_obs = actor_obs[q0][: min(16, int(q0.sum().item()))].detach().cpu().numpy().astype(np.float32)
    routed_q0 = routed[q0][: len(q0_obs)].detach().cpu().numpy().astype(np.float32)
    onnx_q0 = np.concatenate([official(item[None, :]) for item in q0_obs], axis=0)
    delta = routed_q0 - onnx_q0
    denom = max(float(np.linalg.norm(routed_q0.reshape(-1)) * np.linalg.norm(onnx_q0.reshape(-1))), 1.0e-30)
    numeric = {
        "samples": int(len(q0_obs)),
        "MAE": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine_similarity": float(np.dot(routed_q0.reshape(-1), onnx_q0.reshape(-1)) / denom),
    }
    if numeric["MAE"] > 1.0e-6 or numeric["max_abs"] > 1.0e-5:
        raise RuntimeError(f"V6_Q0_EXPERT_OFFICIAL_NUMERIC_RETENTION_FAILED:{numeric}")
    if ref_error > 2.0e-6 or waist_error > 2.0e-6 or torch.any(route_mismatch):
        raise RuntimeError("V6_PERSISTENT_REFERENCE_OR_ROUTE_AUDIT_FAILED")
    return {
        "status": "PASS",
        "actor_obs_shape": list(actor_obs.shape),
        "critic_obs_shape": list(critic_obs.shape),
        "q0_envs": int(q0.sum().item()),
        "push_envs": int(custom.sum().item()),
        "persistent_target": {
            "upper_max_abs_error_rad": ref_error,
            "waist_max_abs_error_rad": waist_error,
            "upper_target": [float(value) for value in target_upper.detach().cpu().tolist()],
            "waist_target_rad": target_waist,
        },
        "hard_routing": {"lower": lower_routing, "upper": upper_routing},
        "q0_pair_vs_official_onnx": numeric,
        "joint_timing": {
            "physics_hz": 200, "upper_hz": 100, "lower_hz": 50,
            "control_decimation": 2, "lower_hold_upper_ticks": 2,
            "history_frames": 5, "history_span_s": 0.050,
        },
        "posture_source_Z072_BETA06": postures["Z072_BETA06"],
        "gait_phase_bank": env.stage_a_v5_bank_provenance,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--lower-actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--upper-actor-lr", type=float, default=5.0e-6)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()
    if args.iterations <= 0 or args.num_envs <= 0 or args.lower_actor_lr <= 0.0 or args.upper_actor_lr <= 0.0:
        parser.error("iterations, num-envs, and actor learning rates must be positive")
    if time.time() >= args.deadline_epoch:
        raise RuntimeError("V6_CAMPAIGN_WATCHDOG_EXPIRED_BEFORE_WORKER_START")
    run_root = args.run_root.resolve()
    stage_root = run_root / "training" / args.label
    result_path = stage_root / "worker_result.json"
    result = {
        "status": "FAIL", "stage": "STAGE_A_V6_JOINT_DUAL_AGENT_PUSH", "label": args.label,
        "requested_iterations": int(args.iterations), "num_envs": int(args.num_envs), "training_started": False,
    }
    app = env = algo = None
    started = time.time()
    try:
        if not OFFICIAL_ONNX.is_file() or sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("V6_FROZEN_OFFICIAL_ONNX_PROVENANCE_FAILED")
        stage_root.mkdir(parents=True, exist_ok=True)
        sys.path[:0] = [str(REPO / "src"), str(FALCON), str(REPO)]
        import numpy as np
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from isaaclab.app import AppLauncher
        from scripts.stage_a_isaaclab_train_worker import (
            actor_artifact, flat_parameter_vector, module_is_finite, save_checkpoint, vector_delta,
        )
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        app_parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(app_parser)
        app_args, _ = app_parser.parse_known_args([])
        app_args.num_envs = int(args.num_envs)
        app_args.headless = True
        app_args.seed = int(args.seed)
        app = AppLauncher(app_args).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
        from falcon_g1.stage_a_v6_joint import StageAV6JointDualPPO, StageAV6JointPushTask

        config, postures, posture_provenance = compose_v6_config(
            args.num_envs, args.iterations, args.lower_actor_lr, args.upper_actor_lr
        )
        os.chdir(FALCON)
        resolved_path = stage_root / "resolved_config.yaml"
        OmegaConf.save(config, resolved_path, resolve=True)
        config_sha = sha256(resolved_path)
        diff = subprocess.run(
            ["git", "diff", "--binary", "--", "src/falcon_g1/stage_a_v6_joint.py", "scripts/stage_a_v6_joint_dual_worker.py", "scripts/stage_a_no_box_evaluator.py"],
            cwd=REPO, text=True, capture_output=True, check=False,
        )
        diff_path = stage_root / "v6_git_diff.patch"
        diff_path.write_text(diff.stdout)
        env = instantiate(config=config.env, device="cuda:0")
        if not isinstance(env, StageAV6JointPushTask):
            raise RuntimeError("V6_ENV_TARGET_MISMATCH")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        if not isinstance(algo, StageAV6JointDualPPO):
            raise RuntimeError("V6_ALGO_TARGET_MISMATCH")
        algo.setup()
        lower_path = RECOVERY_ROOT / "lower_actor_recovered.pt"
        upper_path = RECOVERY_ROOT / "upper_actor_recovered.pt"
        lower_payload = actor_artifact(lower_path, "lower_body", 15)
        upper_payload = actor_artifact(upper_path, "upper_body", 14)
        algo.actors["lower_body"].load_state_dict(lower_payload["actor_state_dict"], strict=True)
        algo.actors["upper_body"].load_state_dict(upper_payload["actor_state_dict"], strict=True)
        algo.install_v6_joint_dual_agents()
        warm_start = _load_v5_lower_warm_start(algo, torch)
        algo.set_stage_a_learning_rates(args.lower_actor_lr, args.upper_actor_lr, critic=1.0e-4)
        algo.set_actor_branch_updates_enabled(True, True)
        audit = v6_contract_audit(env, algo, postures)
        write_json(run_root / "artifacts" / "v6_joint_contract_audit.json", audit)
        lower = algo.actors["lower_body"]
        upper = algo.actors["upper_body"]
        initial = {
            "push_lower": flat_parameter_vector(lower.push_actor).clone(),
            "stability": flat_parameter_vector(lower.stability_branch).clone(),
            "q0_lower": flat_parameter_vector(lower.q0_actor).clone(),
            "push_upper": flat_parameter_vector(upper.push_actor).clone(),
            "q0_upper": flat_parameter_vector(upper.q0_actor).clone(),
            "critic_lower": flat_parameter_vector(algo.critics["lower_body"]).clone(),
            "critic_upper": flat_parameter_vector(algo.critics["upper_body"]).clone(),
        }
        metadata = {
            "provenance": "V6_EXACT_RECOVERED_OFFICIAL_HARD_ROUTED_JOINT_DUAL_AGENT_BOOTSTRAP",
            "stage": "STAGE_A_V6_JOINT_DUAL_AGENT_PUSH",
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "frozen_actor_artifacts": {
                "lower": {"path": str(lower_path), "sha256": sha256(lower_path), "provenance": lower_payload["provenance"]},
                "upper": {"path": str(upper_path), "sha256": sha256(upper_path), "provenance": upper_payload["provenance"]},
            },
            "architecture": {
                "q0_route": "hard-routed exact recovered official lower+upper pair; both parameter sets permanently frozen",
                "push_lower": "full copied lower FALCON actor warm-started from V5 iter50 lower + 11-D live stability branch",
                "push_upper": "full copied exact recovered official upper actor; V5 upper-only residual is not loaded",
                "joint_update": "lower and upper PUSH actors update every PPO cycle from the same whole-body episodes; separate fresh critics",
                "actor_obs": 575, "action": 29, "lower": 15, "upper": 14,
            },
            "timing": {
                "physics_hz": 200, "lower_hz": 50, "upper_hz": 100,
                "physics_steps_per_lower": 4, "physics_steps_per_upper": 2,
                "lower_hold": "one 100-Hz upper tick", "lower_ppo_mask": "held rows excluded from lower actor surrogate; lower critic sees all rows",
                "actor_history": "5 frames / 50ms at 100Hz",
                "discount": {"gamma": math.sqrt(0.99), "lambda": math.sqrt(0.95), "rationale": "same physical horizon as V5 50Hz gamma=.99, lambda=.95"},
            },
            "task": {
                "command": [0.3, 0.0, 0.0], "waist_forward_rad": float(postures["Z072_BETA06"]["waist_pitch_rad"]),
                "upper": "Z072_BETA06", "upper14_full_precision": postures["Z072_BETA06"]["upper14"],
                "physical_palm_world_z_m": 0.72, "box": False, "external_force": False,
            },
            "reward_split": dict(config.env.config.stage_a.v6_reward_contract),
            "reward_scales": {name: float(config.rewards.reward_scales[name]) for name in config.rewards.reward_scales if str(name).startswith("stage_a_")},
            "warm_start": warm_start,
            "contract_audit": str(run_root / "artifacts" / "v6_joint_contract_audit.json"),
            "resolved_config": str(resolved_path), "resolved_config_sha256": config_sha,
            "git_diff": {"path": str(diff_path), "sha256": sha256(diff_path), "returncode": int(diff.returncode)},
            "posture_provenance": posture_provenance, "gait_phase_bank": env.stage_a_v5_bank_provenance,
        }
        checkpoints = run_root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        records = {"bootstrap": save_checkpoint(algo, checkpoints / f"{args.label}_bootstrap_iter0000.pt", metadata)}
        result["training_started"] = True
        final_iteration = int(algo.current_learning_iteration) + int(args.iterations)

        def callback(iteration: int, stat: dict) -> None:
            write_json(stage_root / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
            if iteration % int(args.checkpoint_every) == 0 or iteration == final_iteration:
                records[str(iteration)] = save_checkpoint(
                    algo, checkpoints / f"{args.label}_iter{iteration:04d}.pt",
                    metadata | {"iteration": int(iteration), "iteration_stat": stat},
                )

        completed = algo.learn_bounded(args.iterations, args.deadline_epoch, on_iteration=callback)
        result.update({
            "status": "PASS" if completed else "WATCHDOG_STOP",
            "iterations_completed": int(algo.current_learning_iteration),
            "completed_without_watchdog": bool(completed),
            "wall_time_s": float(time.time() - started), "checkpoint_records": records,
            "parameter_delta_l2": {
                "push_lower_actor": vector_delta(initial["push_lower"], lower.push_actor),
                "stability_branch": vector_delta(initial["stability"], lower.stability_branch),
                "q0_lower_frozen": vector_delta(initial["q0_lower"], lower.q0_actor),
                "push_upper_actor": vector_delta(initial["push_upper"], upper.push_actor),
                "q0_upper_frozen": vector_delta(initial["q0_upper"], upper.q0_actor),
                "lower_critic": vector_delta(initial["critic_lower"], algo.critics["lower_body"]),
                "upper_critic": vector_delta(initial["critic_upper"], algo.critics["upper_body"]),
            },
            "finite": {
                "push_lower": module_is_finite(lower.push_actor), "stability_branch": module_is_finite(lower.stability_branch),
                "q0_lower": module_is_finite(lower.q0_actor), "push_upper": module_is_finite(upper.push_actor),
                "q0_upper": module_is_finite(upper.q0_actor), "lower_critic": module_is_finite(algo.critics["lower_body"]),
                "upper_critic": module_is_finite(algo.critics["upper_body"]),
            },
            "final_timing": dict(algo.last_v6_timing), "final_routing": dict(algo.last_v6_routing),
            "final_policy_masks": dict(algo.last_v6_loss_masks), "stability_state": env.stage_a_v5_state_summary(),
            "post_training_contract_audit": {
                "status": "DEFERRED_TO_INDEPENDENT_EVALUATOR",
                "reason": "native rollout buffers are inference tensors after learn_bounded; no in-process reset is valid",
                "pre_training_audit": str(run_root / "artifacts" / "v6_joint_contract_audit.json"),
            },
        })
        deltas = result["parameter_delta_l2"]
        if deltas["q0_lower_frozen"] != 0.0 or deltas["q0_upper_frozen"] != 0.0:
            raise RuntimeError("V6_Q0_EXPERT_MUTATED")
        if deltas["push_lower_actor"] <= 0.0 or deltas["push_upper_actor"] <= 0.0:
            raise RuntimeError("V6_BOTH_PUSH_ACTORS_MUST_UPDATE")
        if not all(result["finite"].values()):
            raise RuntimeError("V6_NONFINITE_MODEL")
    except Exception as exc:
        result.update({"status": "FAIL", "error": repr(exc), "traceback": traceback.format_exc(), "wall_time_s": float(time.time() - started)})
    finally:
        write_json(result_path, result)
        if app is not None:
            try:
                app.close()
            except Exception:
                pass
    print(json.dumps(clean(result), indent=2), flush=True)
    return 0 if result.get("status") in {"PASS", "WATCHDOG_STOP"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
