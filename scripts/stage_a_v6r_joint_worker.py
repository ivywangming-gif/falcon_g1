#!/usr/bin/env python3
"""Bounded worker for STAGE_A_V6R_FAITHFUL_FALCON_JOINT_REPAIR.

This worker intentionally has two explicit phases:

* ``critic_warmup``: both PUSH actors are frozen while fresh lower/upper
  critics fit the immutable final-task rollout.
* ``joint``: restore a V6R warm-up checkpoint and jointly update the complete
  lower and upper PUSH actors at the original FALCON 50-Hz control rate.

It never loads V6 actor checkpoints, never resumes discarded V6 iter20/50,
and never creates a box or external hand force.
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


def compose_v6r_config(
    num_envs: int,
    iterations: int,
    lower_lr: float,
    upper_lr: float,
    push_vx_scale: float = 5.0,
):
    """Start from the trusted V5 config and restore the 50-Hz FALCON contract."""

    from omegaconf import OmegaConf
    from scripts.stage_a_v5_moe_worker import compose_v5_config

    config, postures, posture_provenance = compose_v5_config(
        int(num_envs), int(iterations), float(lower_lr), float(upper_lr),
        train_upper_push=False, freeze_lower_push=False,
    )
    OmegaConf.update(config, "env._target_", "falcon_g1.stage_a_v6r_joint.StageAV6RFalconJointTask", force_add=True)
    OmegaConf.update(config, "algo._target_", "falcon_g1.stage_a_v6r_joint.StageAV6RFalconJointPPO", force_add=True)
    stage = {
        "v5_moe_enabled": True,  # trusted direct q0-gait reset and calibrated palm FK
        "v5_serial_training": False,
        "v6r_faithful_joint_enabled": True,
        "command_relative_torso_orientation": True,
        "v6r_push_vx_tracking_sigma": 0.01,
        "v6r_frequency_contract": {
            "physics_hz": 200,
            "lower_action_hz": 50,
            "upper_action_hz": 50,
            "physics_steps_per_action": 4,
            "actor_obs": 575,
            "actor_history_frames": 5,
            "actor_history_span_s": 0.100,
            "previous_action_update_hz": 50,
            "action_hold": "both action branches are sampled at one common 20-ms tick and held for four 5-ms PhysX steps",
        },
        "v6r_reward_contract": {
            "lower": "sharpened vx=.3 tracking (PUSH only), vy/wz, root, waist=+6deg, native gait/contact, torque/action-rate, shared termination",
            "upper": "primary upper14 q tracking to Z072_BETA06; calibrated palm xyz/world-z/normal/distal only low-weight auxiliary; shared termination",
            "exclusions": "no palm term in lower; no vx/vy/yaw/root/waist term in upper",
        },
    }
    OmegaConf.update(config, "env.config.stage_a", {**dict(config.env.config.stage_a), **stage}, force_add=True)

    # This is the exact official actor temporal semantics: 5 ms physics,
    # four physics steps per common policy action, 24 50-Hz steps per PPO
    # rollout, and original physical-horizon gamma/lambda.
    OmegaConf.update(config, "simulator.config.sim.control_decimation", 4, force_add=False)
    OmegaConf.update(config, "algo.config.num_steps_per_env", 24, force_add=True)
    OmegaConf.update(config, "algo.config.gamma", 0.99, force_add=True)
    OmegaConf.update(config, "algo.config.lam", 0.95, force_add=True)
    OmegaConf.update(config, "algo.config.desired_kl", 0.01, force_add=True)
    OmegaConf.update(config, "algo.config.schedule", "fixed", force_add=True)

    palm_terms = {
        "stage_a_palm_xyz", "stage_a_palm_normal", "stage_a_palm_distal", "stage_a_upper_q_weak",
    }
    v5_extra_terms = {
        "stage_a_v5_com_support", "stage_a_v5_cam", "stage_a_v5_foot_slip", "stage_a_v5_net_progress",
        "stage_a_v5_contact_phase_prior", "stage_a_v5_step_frequency_prior", "stage_a_v5_swing_height_prior",
        "stage_a_v5_forward_placement_prior", "stage_a_v5_symmetry_prior",
        "stage_a_heading_drift", "stage_a_lateral_line",
    }
    lower_group = _remove_all(list(config.rewards.reward_groups.lower_body), palm_terms | v5_extra_terms)
    for name in ("tracking_waist_dofs_tapping", "tracking_waist_dofs_stance", "stage_a_waist_tracking"):
        if name not in lower_group:
            lower_group.append(name)
    # This is deliberately the strict FALCON upper-agent partition.  Upper
    # sees neither root/velocity/waist rewards nor any V5 lower priors.
    upper_group = [
        "tracking_upper_body_dofs",
        "penalty_upper_body_torques", "penalty_upper_body_dof_vel", "penalty_upper_body_dof_acc",
        "penalty_upper_body_action_rate", "limits_upper_body_dof_pos", "limits_upper_body_dof_vel",
        "limits_upper_body_torque", "penalty_ee_lin_acc", "penalty_ee_ang_acc",
        "stage_a_upper_q_weak", "stage_a_palm_xyz", "stage_a_palm_normal", "stage_a_palm_distal",
    ]
    OmegaConf.update(config, "rewards.reward_groups.lower_body", lower_group, force_add=True)
    OmegaConf.update(config, "rewards.reward_groups.upper_body", upper_group, force_add=True)

    # The custom PUSH velocity reward is an otherwise-identical exponential
    # with sigma=.01 (implemented in the V6R task).  At vx=.447 it is .115,
    # not the original .916, and at the exact command it is still 1.0.  A
    # scale of 5 makes it the leading positive lower locomotion term at the
    # 50-Hz task dt while retaining the native vy/yaw terms.
    reward_scales = {
        "tracking_lin_vel_x": float(push_vx_scale),
        "tracking_lin_vel_y": 1.5,
        "tracking_ang_vel": 4.0,
        "tracking_waist_dofs_tapping": 2.0,
        "tracking_waist_dofs_stance": 2.0,
        "stage_a_waist_tracking": 2.0,
        # Measured V6R-15 runtime contributions showed these otherwise-native
        # regularizers individually exceeding the repaired vx signal.  Keep
        # all four terms, but scale them so vx is the leading lower tracking
        # objective rather than a secondary reward.
        "penalty_ang_vel_xy": -0.02,
        "penalty_ang_vel_xy_torso": -0.05,
        "penalty_ang_shift_in_zero_command": -0.20,
        # The actor-frozen calibration rollout still measured -0.115 from
        # lower action-rate at -.03 because PPO exploration samples have a
        # much larger step-to-step delta than deterministic deployment. Keep
        # this native term at -.005 so it regularizes without dominating the
        # repaired vx signal during policy-gradient collection.
        "penalty_lower_body_action_rate": -0.005,
        # Upper q is the primary V6R upper-agent objective.  The three
        # calibrated physical-palm auxiliaries are intentionally below 25%
        # of expected q-tracking contribution at initialization.
        # The native full-14D exponential is necessarily small at this OOD
        # target.  Runtime audit at 2x showed both the upper action-rate and
        # EE-acceleration penalties still larger than q tracking.  Retain
        # those native smoothness terms at reduced weights and make the q14
        # target the leading upper objective as this stage requires.
        "tracking_upper_body_dofs": 10.0,
        "stage_a_upper_q_weak": 0.10,
        "stage_a_palm_xyz": 0.05,
        "stage_a_palm_normal": 0.0125,
        "stage_a_palm_distal": 0.0125,
        "penalty_upper_body_action_rate": -0.008,
        "penalty_ee_lin_acc": -0.04,
        "penalty_ee_ang_acc": -0.02,
    }
    # Reward functions are prepared from every nonzero scale, independently
    # of the group list.  These V5-only terms are intentionally outside the
    # faithful V6R split, so disable them explicitly rather than leaving an
    # ungrouped nonzero reward callback behind.
    for name in v5_extra_terms:
        reward_scales[name] = 0.0
    for name, value in reward_scales.items():
        OmegaConf.update(config, f"rewards.reward_scales.{name}", float(value), force_add=True)
    OmegaConf.update(config, "algo.config.actor_learning_rate", float(lower_lr), force_add=True)
    OmegaConf.update(config, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    return config, postures, posture_provenance


def load_v5_lower_warm_start(algo, torch) -> dict:
    if not V5_LOWER_WARM.is_file() or not V5_LOWER_COMPARE.is_file():
        raise RuntimeError("V6R_V5_LOWER_WARM_START_ARTIFACT_MISSING")
    warm = torch.load(V5_LOWER_WARM, map_location="cpu", weights_only=False)
    compare = torch.load(V5_LOWER_COMPARE, map_location="cpu", weights_only=False)
    lower_warm = warm["actor_model_state_dict"]["lower_body"]
    lower_compare = compare["actor_model_state_dict"]["lower_body"]
    required_prefixes = ("push_actor.", "stability_branch.")
    if not all(any(name.startswith(prefix) for name in lower_warm) for prefix in required_prefixes):
        raise RuntimeError("V6R_V5_LOWER_WARM_STATE_STRUCTURE_INVALID")
    common = sorted(set(lower_warm).intersection(lower_compare))
    lower_keys = [name for name in common if name.startswith(required_prefixes)]
    max_delta = max(float((lower_warm[name] - lower_compare[name]).abs().max().item()) for name in lower_keys)
    lower = algo.actors["lower_body"]
    push_state = {
        name.removeprefix("push_actor."): value
        for name, value in lower_warm.items() if name.startswith("push_actor.")
    }
    stability_state = {
        name.removeprefix("stability_branch."): value
        for name, value in lower_warm.items() if name.startswith("stability_branch.")
    }
    lower.push_actor.load_state_dict(push_state, strict=True)
    lower.stability_branch.load_state_dict(stability_state, strict=True)
    return {
        "selected": str(V5_LOWER_WARM), "selected_sha256": sha256(V5_LOWER_WARM),
        "comparison_iter70": str(V5_LOWER_COMPARE), "comparison_iter70_sha256": sha256(V5_LOWER_COMPARE),
        "iter50_vs_iter70_lower_state_max_abs": max_delta,
        "reason": "V5 iter70 was upper-only; V5 iter50 lower is the earlier identical natural/support warm start.",
        "loaded_components": ["push_actor", "stability_branch"],
        "not_loaded": ["V5 upper residual", "V5 critics", "V5 optimizers", "V6 lower", "V6 upper", "q0 actor"],
    }


def frequency_contract_audit(env, algo, postures: dict, config) -> dict:
    import numpy as np
    import torch
    from falcon_g1.cp1_policy import OnnxReferencePolicy
    from falcon_g1.stage_a_residual_adapter import custom_reference_mask

    obs = env.reset_all()
    actor_obs = obs["actor_obs"].to(algo.device)
    critic_obs = obs["critic_obs"].to(algo.device)
    if tuple(actor_obs.shape[1:]) != (575,):
        raise RuntimeError(f"V6R_ACTOR_575_SCHEMA_MISMATCH:{tuple(actor_obs.shape)}")
    if int(critic_obs.shape[1]) < 11:
        raise RuntimeError("V6R_CRITIC_STABILITY_SCHEMA_MISSING")
    checks = {
        "physics_dt_s": abs(float(env.sim_dt) - 0.005) <= 1.0e-12,
        "common_control_dt_s": abs(float(env.dt) - 0.020) <= 1.0e-12,
        "control_decimation": int(config.simulator.config.sim.control_decimation) == 4,
        "rollout_steps": int(config.algo.config.num_steps_per_env) == 24,
        "gamma": abs(float(config.algo.config.gamma) - 0.99) <= 1.0e-12,
        "lambda": abs(float(config.algo.config.lam) - 0.95) <= 1.0e-12,
        "history_frames": int(config.obs.history_length.actor_obs) == 5,
    }
    if not all(checks.values()):
        raise RuntimeError(f"V6R_FREQUENCY_CONTRACT_FAILED:{checks}")
    custom = custom_reference_mask(actor_obs)
    q0 = ~custom
    if not torch.any(custom) or not torch.any(q0):
        raise RuntimeError("V6R_HARD_ROUTE_AUDIT_MISSING_PUSH_OR_Q0")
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
        "samples": int(len(q0_obs)), "MAE": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine_similarity": float(np.dot(routed_q0.reshape(-1), onnx_q0.reshape(-1)) / denom),
    }
    if numeric["MAE"] > 1.0e-6 or numeric["max_abs"] > 1.0e-5:
        raise RuntimeError(f"V6R_Q0_EXPERT_OFFICIAL_NUMERIC_RETENTION_FAILED:{numeric}")
    if ref_error > 2.0e-6 or waist_error > 2.0e-6 or torch.any(route_mismatch):
        raise RuntimeError("V6R_PERSISTENT_REFERENCE_OR_ROUTE_AUDIT_FAILED")
    return {
        "status": "PASS",
        "checks": checks,
        "actor_obs_shape": list(actor_obs.shape), "critic_obs_shape": list(critic_obs.shape),
        "q0_envs": int(q0.sum().item()), "push_envs": int(custom.sum().item()),
        "persistent_target": {
            "upper_max_abs_error_rad": ref_error, "waist_max_abs_error_rad": waist_error,
            "upper_target": [float(value) for value in target_upper.detach().cpu().tolist()],
            "waist_target_rad": target_waist,
        },
        "hard_routing": {"lower": lower_routing, "upper": upper_routing},
        "q0_pair_vs_official_onnx": numeric,
        "frequency": {
            "physics_hz": 200, "lower_hz": 50, "upper_hz": 50,
            "physics_steps_per_action": 4, "actor_history_frames": 5,
            "actor_history_span_s": 0.100, "previous_action_update_hz": 50,
            "history_contract": "one new observation frame per common 20-ms policy tick, giving five frames over 100 ms",
            "action_hold_contract": "one lower and one upper action sampled each common control tick, each held across four 5-ms physics steps",
        },
        "posture_source_Z072_BETA06": postures["Z072_BETA06"],
        "gait_phase_bank": env.stage_a_v5_bank_provenance,
    }


def restore_checkpoint(algo, checkpoint_path: Path, torch) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected = {
        "actor_model_state_dict", "critic_model_state_dict", "actor_optimizer_state_dict",
        "critic_optimizer_state_dict", "iter",
    }
    if not expected.issubset(payload):
        raise RuntimeError("V6R_RESUME_CHECKPOINT_STRUCTURE_INVALID")
    if set(payload["actor_model_state_dict"]) != {"lower_body", "upper_body"}:
        raise RuntimeError("V6R_RESUME_ACTOR_KEYS_INVALID")
    for key in algo.keys:
        algo.actors[key].load_state_dict(payload["actor_model_state_dict"][key], strict=True)
        algo.critics[key].load_state_dict(payload["critic_model_state_dict"][key], strict=True)
        algo.actor_optimizers[key].load_state_dict(payload["actor_optimizer_state_dict"][key])
        algo.critic_optimizers[key].load_state_dict(payload["critic_optimizer_state_dict"][key])
    algo.current_learning_iteration = int(payload["iter"])
    return {
        "path": str(checkpoint_path), "sha256": sha256(checkpoint_path), "iteration": int(payload["iter"]),
        "contract": "V6R-only checkpoint restored after rebuilding exact recovered/Q0 hard routes; V6 checkpoints rejected by caller provenance.",
    }


def critic_warmup_gate(stats: list[dict]) -> dict:
    if not stats:
        return {"status": "FAIL", "reason": "NO_CRITIC_STATS"}
    output = {"status": "PASS", "keys": {}}
    for key in ("lower_body", "upper_body"):
        values = [float(item["critic_diagnostics"][key]["explained_variance"]) for item in stats]
        tail = values[-min(5, len(values)):]
        head = values[:min(5, len(values))]
        positive_tail = sum(value > 0.0 for value in tail) >= max(1, len(tail) - 1)
        non_regressing = float(sum(tail) / len(tail)) >= float(sum(head) / len(head)) - 0.02
        item = {
            "ev_series": values, "head_mean": float(sum(head) / len(head)), "tail_mean": float(sum(tail) / len(tail)),
            "positive_tail": bool(positive_tail), "non_regressing_tail": bool(non_regressing),
            "pass": bool(positive_tail and non_regressing),
        }
        output["keys"][key] = item
        output["status"] = "PASS" if output["status"] == "PASS" and item["pass"] else "FAIL"
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--phase", required=True, choices=("critic_warmup", "joint"))
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--lower-actor-lr", type=float, default=2.5e-6)
    parser.add_argument("--upper-actor-lr", type=float, default=1.25e-6)
    parser.add_argument(
        "--push-vx-scale",
        type=float,
        default=5.0,
        help="PUSH-only repaired vx tracking scale; the q0 route retains the official reward scale.",
    )
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument(
        "--freeze-lower-actor",
        action="store_true",
        help="Keep the PUSH lower actor fixed while retaining its actions in the shared rollout.",
    )
    parser.add_argument(
        "--freeze-upper-actor",
        action="store_true",
        help="Keep the PUSH upper actor fixed while retaining its actions in the shared rollout.",
    )
    args = parser.parse_args()
    if (
        args.iterations <= 0
        or args.num_envs <= 0
        or args.lower_actor_lr <= 0.0
        or args.upper_actor_lr <= 0.0
        or args.push_vx_scale <= 0.0
    ):
        parser.error("iterations, num-envs, learning rates, and push-vx-scale must be positive")
    if args.phase == "critic_warmup" and args.resume_checkpoint is not None:
        parser.error("critic_warmup starts fresh; --resume-checkpoint is only for joint")
    if args.phase == "joint" and args.resume_checkpoint is None:
        parser.error("joint requires the current V6R critic-warmup checkpoint")
    if args.phase == "critic_warmup" and (args.freeze_lower_actor or args.freeze_upper_actor):
        parser.error("critic_warmup already freezes both actors; do not pass actor-freeze flags")
    if args.phase == "joint" and args.freeze_lower_actor and args.freeze_upper_actor:
        parser.error("joint phase requires at least one trainable PUSH actor")
    if time.time() >= args.deadline_epoch:
        raise RuntimeError("V6R_CAMPAIGN_WATCHDOG_EXPIRED_BEFORE_WORKER_START")

    run_root = args.run_root.resolve()
    stage_root = run_root / "training" / args.label
    result_path = stage_root / "worker_result.json"
    result = {
        "status": "FAIL", "stage": "STAGE_A_V6R_FAITHFUL_FALCON_JOINT_REPAIR", "label": args.label,
        "phase": args.phase, "requested_iterations": int(args.iterations), "num_envs": int(args.num_envs),
        "training_started": False,
    }
    app = env = algo = None
    started = time.time()
    try:
        if not OFFICIAL_ONNX.is_file() or sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("V6R_FROZEN_OFFICIAL_ONNX_PROVENANCE_FAILED")
        if args.resume_checkpoint is not None:
            resume_resolved = args.resume_checkpoint.resolve()
            if not resume_resolved.is_file() or run_root / "checkpoints" not in resume_resolved.parents:
                raise RuntimeError("V6R_RESUME_MUST_BE_CURRENT_RUN_CHECKPOINT")
            if "v6r" not in resume_resolved.name.lower():
                raise RuntimeError("V6R_REJECTED_NON_V6R_RESUME_CHECKPOINT")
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
        from falcon_g1.stage_a_v6r_joint import StageAV6RFalconJointPPO, StageAV6RFalconJointTask

        config, postures, posture_provenance = compose_v6r_config(
            args.num_envs,
            args.iterations,
            args.lower_actor_lr,
            args.upper_actor_lr,
            args.push_vx_scale,
        )
        os.chdir(FALCON)
        resolved_path = stage_root / "resolved_config.yaml"
        OmegaConf.save(config, resolved_path, resolve=True)
        config_sha = sha256(resolved_path)
        diff = subprocess.run(
            ["git", "diff", "--binary", "--", "src/falcon_g1/stage_a_v6r_joint.py", "scripts/stage_a_v6r_joint_worker.py", "scripts/stage_a_no_box_evaluator.py"],
            cwd=REPO, text=True, capture_output=True, check=False,
        )
        diff_path = stage_root / "v6r_git_diff.patch"
        diff_path.write_text(diff.stdout)
        env = instantiate(config=config.env, device="cuda:0")
        if not isinstance(env, StageAV6RFalconJointTask):
            raise RuntimeError("V6R_ENV_TARGET_MISMATCH")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        if not isinstance(algo, StageAV6RFalconJointPPO):
            raise RuntimeError("V6R_ALGO_TARGET_MISMATCH")
        algo.setup()
        lower_path = RECOVERY_ROOT / "lower_actor_recovered.pt"
        upper_path = RECOVERY_ROOT / "upper_actor_recovered.pt"
        lower_payload = actor_artifact(lower_path, "lower_body", 15)
        upper_payload = actor_artifact(upper_path, "upper_body", 14)
        algo.actors["lower_body"].load_state_dict(lower_payload["actor_state_dict"], strict=True)
        algo.actors["upper_body"].load_state_dict(upper_payload["actor_state_dict"], strict=True)
        algo.install_v6r_joint_agents()
        warm_start = load_v5_lower_warm_start(algo, torch)
        algo.set_stage_a_learning_rates(args.lower_actor_lr, args.upper_actor_lr, critic=1.0e-4)
        resume = None
        if args.resume_checkpoint is not None:
            resume = restore_checkpoint(algo, args.resume_checkpoint.resolve(), torch)
        audit = frequency_contract_audit(env, algo, postures, config)
        write_json(run_root / "artifacts" / "frequency_contract_audit.json", audit)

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
        if args.phase == "critic_warmup":
            actor_updates = {"lower_body": False, "upper_body": False}
        else:
            actor_updates = {
                "lower_body": not bool(args.freeze_lower_actor),
                "upper_body": not bool(args.freeze_upper_actor),
            }
        algo.set_actor_branch_updates_enabled(**actor_updates)

        metadata = {
            "provenance": "V6R_EXACT_RECOVERED_OFFICIAL_HARD_ROUTED_50HZ_JOINT_DUAL_AGENT",
            "stage": "STAGE_A_V6R_FAITHFUL_FALCON_JOINT_REPAIR",
            "phase": args.phase,
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "frozen_actor_artifacts": {
                "lower": {"path": str(lower_path), "sha256": sha256(lower_path), "provenance": lower_payload["provenance"]},
                "upper": {"path": str(upper_path), "sha256": sha256(upper_path), "provenance": upper_payload["provenance"]},
            },
            "architecture": {
                "q0_route": "hard-routed exact recovered official lower+upper pair; permanently frozen",
                "push_lower": "full recovered lower warm-started only from V5 iter50 lower plus live 11-D stability branch",
                "push_upper": "full exact recovered official upper actor; no V6 upper checkpoint",
                "joint_update": "lower and upper PUSH actors share every rollout; actor-update mask is recorded for this bounded branch",
                "actor_update_mask": actor_updates,
                "actor_obs": 575, "action": 29, "lower": 15, "upper": 14,
            },
            "timing": dict(config.env.config.stage_a.v6r_frequency_contract),
            "task": {
                "command": [0.3, 0.0, 0.0], "waist_forward_rad": float(postures["Z072_BETA06"]["waist_pitch_rad"]),
                "upper": "Z072_BETA06", "upper14_full_precision": postures["Z072_BETA06"]["upper14"],
                "physical_palm_world_z_m": 0.72, "box": False, "external_force": False,
            },
            "reward_split": dict(config.env.config.stage_a.v6r_reward_contract),
            "reward_velocity_repair": {
                "formula": "exp(-(vx_cmd-vx)^2/sigma)", "push_sigma": 0.01, "q0_anchor_sigma": 0.25,
                "push_scale": float(args.push_vx_scale), "reason": "original sigma=.25 yields raw=.916 at vx=.447 for cmd=.3; V6R must not reward visible overspeed as near-perfect tracking",
            },
            "reward_ordering_repair": {
                "pre_repair_evidence": "V6R-15 runtime: torso-rate=-.484, yaw-zero=-.114, lower-action-rate=-.086 versus vx=+.036; upper-action-rate=-.027 versus q14=+.0032 and q-weak=+.0015. The first post-repair frozen rollout still had lower action-rate=-.115 from exploration noise versus vx=+.036.",
                "lower": "retain native regularizers but reduce their individual scales so repaired vx tracking is the leading lower tracking objective; lower action-rate=-.005 after frozen-rollout calibration",
                "upper": "q14 tracking scale=10; upper action-rate and EE acceleration scales=.008/.04/.02 so q14 is the leading upper objective; palm auxiliaries remain low weight",
            },
            "reward_scales": {name: float(config.rewards.reward_scales[name]) for name in config.rewards.reward_scales if str(name).startswith("stage_a_") or str(name).startswith("tracking_")},
            "actor_update_mask": actor_updates,
            "warm_start": warm_start, "resume": resume,
            "frequency_contract_audit": str(run_root / "artifacts" / "frequency_contract_audit.json"),
            "resolved_config": str(resolved_path), "resolved_config_sha256": config_sha,
            "git_diff": {"path": str(diff_path), "sha256": sha256(diff_path), "returncode": int(diff.returncode)},
            "posture_provenance": posture_provenance, "gait_phase_bank": env.stage_a_v5_bank_provenance,
            "v6_discarded": ["iter20", "iter50"], "v6_iter10": "diagnostic only; not loaded",
        }
        checkpoints = run_root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        records = {}
        if args.resume_checkpoint is None:
            records["bootstrap"] = save_checkpoint(algo, checkpoints / f"{args.label}_bootstrap_iter0000.pt", metadata)
        else:
            records["resumed_from"] = resume
        result["training_started"] = True
        initial_iteration = int(algo.current_learning_iteration)
        final_iteration = initial_iteration + int(args.iterations)

        def callback(iteration: int, stat: dict) -> None:
            phase_iteration = int(iteration) - initial_iteration
            stat["v6r_phase"] = args.phase
            stat["v6r_phase_iteration"] = phase_iteration
            write_json(stage_root / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
            if phase_iteration % int(args.checkpoint_every) == 0 or iteration == final_iteration:
                records[str(phase_iteration)] = save_checkpoint(
                    algo,
                    checkpoints / f"{args.label}_{args.phase}_iter{phase_iteration:04d}.pt",
                    metadata | {"iteration": int(iteration), "phase_iteration": phase_iteration, "iteration_stat": stat},
                )

        completed = algo.learn_bounded(args.iterations, args.deadline_epoch, on_iteration=callback)
        deltas = {
            "push_lower_actor": vector_delta(initial["push_lower"], lower.push_actor),
            "stability_branch": vector_delta(initial["stability"], lower.stability_branch),
            "q0_lower_frozen": vector_delta(initial["q0_lower"], lower.q0_actor),
            "push_upper_actor": vector_delta(initial["push_upper"], upper.push_actor),
            "q0_upper_frozen": vector_delta(initial["q0_upper"], upper.q0_actor),
            "lower_critic": vector_delta(initial["critic_lower"], algo.critics["lower_body"]),
            "upper_critic": vector_delta(initial["critic_upper"], algo.critics["upper_body"]),
        }
        new_stats = algo.stage_a_iteration_stats[-int(args.iterations):]
        critic_gate = critic_warmup_gate(new_stats) if args.phase == "critic_warmup" else None
        result.update({
            "status": "PASS" if completed else "WATCHDOG_STOP", "iterations_completed": int(algo.current_learning_iteration),
            "phase_iterations_completed": int(algo.current_learning_iteration) - initial_iteration,
            "completed_without_watchdog": bool(completed), "wall_time_s": float(time.time() - started),
            "checkpoint_records": records, "parameter_delta_l2": deltas,
            "finite": {
                "push_lower": module_is_finite(lower.push_actor), "stability_branch": module_is_finite(lower.stability_branch),
                "q0_lower": module_is_finite(lower.q0_actor), "push_upper": module_is_finite(upper.push_actor),
                "q0_upper": module_is_finite(upper.q0_actor), "lower_critic": module_is_finite(algo.critics["lower_body"]),
                "upper_critic": module_is_finite(algo.critics["upper_body"]),
            },
            "critic_warmup_gate": critic_gate, "final_timing": dict(algo.last_v6r_timing),
            "final_routing": dict(algo.last_v6r_routing), "final_policy_masks": dict(algo.last_v6r_loss_masks),
            "stability_state": env.stage_a_v5_state_summary(),
        })
        if deltas["q0_lower_frozen"] != 0.0 or deltas["q0_upper_frozen"] != 0.0:
            raise RuntimeError("V6R_Q0_EXPERT_MUTATED")
        if args.phase == "critic_warmup":
            if deltas["push_lower_actor"] != 0.0 or deltas["stability_branch"] != 0.0 or deltas["push_upper_actor"] != 0.0:
                raise RuntimeError("V6R_CRITIC_WARMUP_ACTOR_MUTATED")
            if deltas["lower_critic"] <= 0.0 or deltas["upper_critic"] <= 0.0:
                raise RuntimeError("V6R_CRITIC_WARMUP_CRITIC_DID_NOT_UPDATE")
        else:
            expected_deltas = {
                "push_lower_actor": bool(actor_updates["lower_body"]),
                "stability_branch": bool(actor_updates["lower_body"]),
                "push_upper_actor": bool(actor_updates["upper_body"]),
            }
            for name, should_update in expected_deltas.items():
                if should_update and deltas[name] <= 0.0:
                    raise RuntimeError(f"V6R_EXPECTED_ACTOR_COMPONENT_DID_NOT_UPDATE:{name}")
                if not should_update and deltas[name] != 0.0:
                    raise RuntimeError(f"V6R_FROZEN_ACTOR_COMPONENT_MUTATED:{name}")
        if not all(result["finite"].values()):
            raise RuntimeError("V6R_NONFINITE_MODEL")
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
