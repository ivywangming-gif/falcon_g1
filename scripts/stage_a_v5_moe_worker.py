#!/usr/bin/env python3
"""One-IsaacLab-process worker for STAGE_A_V5_MOE_PUSHING_LOCOMOTION_EXPERT.

This worker starts only from the exact recovered official actors.  It has no
resume path, no box, no force, and no posture search.  q0 and push routing is
hard-coded by the existing 575-D reference fields, so q0 behavior remains a
separate immutable expert while the copied push lower network is trainable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def compose_v5_config(
    num_envs: int,
    iterations: int,
    lower_lr: float,
    upper_lr: float,
    train_upper_push: bool = False,
    freeze_lower_push: bool = False,
):
    """Reuse the native Stage-A config then make only V5-scoped edits."""

    from omegaconf import OmegaConf
    from scripts.stage_a_isaaclab_train_worker import compose_stage_a_config, load_postures

    postures, posture_provenance = load_postures()
    config = compose_stage_a_config(
        num_envs=int(num_envs),
        iterations=int(iterations),
        postures=postures,
        anchor_total=0.30,
        lower_actor_lr=float(lower_lr),
        upper_actor_lr=float(upper_lr),
        stage_mode="RESIDUAL_ADAPTER",
        curriculum_iteration_start=0,
        independent_reward_logging=True,
        fast_inspired_objective=False,
        final_task_training=False,
        v4_constrained_forward=False,
    )
    OmegaConf.update(config, "env._target_", "falcon_g1.stage_a_v5_moe.StageAV5MoEPushTask", force_add=True)
    OmegaConf.update(config, "algo._target_", "falcon_g1.stage_a_v5_moe.StageAV5MoEPPOMultiActorCritic", force_add=True)
    stage = {
        "v5_moe_enabled": True,
        # The immutable task commands a +6 degree forward torso pitch.  Keep
        # the upstream roll stabilization, but score pitch relative to that
        # command so the inherited horizontal-torso penalty cannot oppose the
        # V5 target.
        "command_relative_torso_orientation": True,
        "v5_q0_gait_bank": str(
            RUNS / "stage_a_v3b_sim_native_dynamics_fast_policy_prep_20260810_152500/"
            "q0_official_raw_physx_raw_physx_trace.npz"
        ),
        "v5_q0_gait_bank_min_s": 5.0,
        "v5_q0_gait_bank_max_s": 9.0,
        # When a previously validated lower expert is frozen for a targeted
        # upper correction, remove posture advantage coupling into that lower
        # actor altogether.  The independent posture critic remains active
        # for the trainable upper residual.
        "v5_locomotion_advantage_weight": 1.0 if freeze_lower_push else 0.75,
        "v5_posture_advantage_weight": 0.0 if freeze_lower_push else 0.25,
        "v5_contract": {
            "task": "vx=.3,vy=0,wz=0; waist=+6deg; upper=Z072_BETA06; calibrated palm world-z=.72",
            "reset": "direct final target from verified q0 vx=.3 gait phase; no q0-to-target interpolation",
            "q0_expert": "exact recovered official lower/upper, frozen, hard route only",
            "push_expert": "whole copied lower FALCON MLP trainable; 11-D zero-init stability branch",
            "upper_push": (
                "PUSH-only zero-init residual enabled only after lower-gait PASS; direct persistent Z072_BETA06 reference"
                if train_upper_push else
                "frozen zero residual with direct persistent Z072_BETA06 reference"
            ),
            "lower_push_frozen_for_upper_correction": bool(freeze_lower_push),
            "no_box_no_force": True,
            "no_v4_q0_floor_or_reverse_termination": True,
        },
    }
    OmegaConf.update(config, "env.config.stage_a", {**dict(config.env.config.stage_a), **stage}, force_add=True)
    # Keep only a real actor-independent 11-D branch in critic observations.
    if "stage_a_v5_stability" not in config.obs.obs_dict.critic_obs:
        config.obs.obs_dict.critic_obs.append("stage_a_v5_stability")
    OmegaConf.update(config, "obs.obs_dims.stage_a_v5_stability", 11, force_add=True)
    OmegaConf.update(config, "obs.obs_scales.stage_a_v5_stability", 1.0, force_add=True)
    OmegaConf.update(config, "obs.noise_scales.stage_a_v5_stability", 0.0, force_add=True)
    # compose_stage_a_config has already processed the original dimensions.
    # Update the derived critic dimension directly; actor remains exactly 575.
    if int(config.robot.algo_obs_dim_dict.actor_obs) != 115:
        raise RuntimeError("V5_ACTOR_SINGLE_FRAME_SCHEMA_CHANGED")
    config.robot.algo_obs_dim_dict.critic_obs = int(config.robot.algo_obs_dim_dict.critic_obs) + 11
    # The Stage-A physical objective belongs to the posture critic. The
    # original upper-q reward is deliberately weakened below the calibrated
    # palm xyz/orientation terms; it is not the task proxy.
    lower_group = config.rewards.reward_groups.lower_body
    upper_group = config.rewards.reward_groups.upper_body
    posture_terms = (
        "stage_a_palm_xyz", "stage_a_palm_normal", "stage_a_palm_distal",
        "stage_a_heading_drift", "stage_a_lateral_line",
        "tracking_waist_dofs_tapping", "tracking_waist_dofs_stance",
    )
    for name in posture_terms:
        while name in lower_group:
            lower_group.remove(name)
        if name not in upper_group:
            upper_group.append(name)
    reward_specs = (
        ("tracking_upper_body_dofs", 0.05, "upper_body"),
        ("stage_a_waist_tracking", 0.50, "upper_body"),
        ("stage_a_upper_q_weak", 0.05, "upper_body"),
        ("stage_a_palm_xyz", 1.00, "upper_body"),
        ("stage_a_palm_normal", 0.25, "upper_body"),
        ("stage_a_palm_distal", 0.25, "upper_body"),
        ("stage_a_heading_drift", 0.10, "upper_body"),
        ("stage_a_lateral_line", 0.10, "upper_body"),
        ("stage_a_v5_com_support", 0.10, "lower_body"),
        ("stage_a_v5_cam", 0.05, "lower_body"),
        ("stage_a_v5_foot_slip", -0.02, "lower_body"),
        ("stage_a_v5_net_progress", 0.10, "lower_body"),
        ("stage_a_v5_contact_phase_prior", 0.01, "lower_body"),
        ("stage_a_v5_step_frequency_prior", 0.01, "lower_body"),
        ("stage_a_v5_swing_height_prior", 0.01, "lower_body"),
        ("stage_a_v5_forward_placement_prior", 0.01, "lower_body"),
        ("stage_a_v5_symmetry_prior", 0.01, "lower_body"),
    )
    for name, scale, group in reward_specs:
        OmegaConf.update(config, f"rewards.reward_scales.{name}", float(scale), force_add=True)
        target_group = config.rewards.reward_groups[group]
        if name not in target_group:
            target_group.append(name)
    if train_upper_push:
        # Waist is an element of the lower 15-D controller.  Once the upper
        # residual is activated, keep waist-only reward credit with the lower
        # critic so the upper expert learns only calibrated palm xyz/orientation
        # (with the deliberately weak upper-q regularizer), not a proxy it
        # cannot actuate.
        for name in ("tracking_waist_dofs_tapping", "tracking_waist_dofs_stance", "stage_a_waist_tracking"):
            while name in upper_group:
                upper_group.remove(name)
            if name not in lower_group:
                lower_group.append(name)
    # V5 uses a full trainable push actor, not a frozen+delta adapter. Native
    # action-rate therefore remains the official full-action smoothness term.
    OmegaConf.update(config, "algo.config.actor_learning_rate", float(lower_lr), force_add=True)
    OmegaConf.update(config, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    return config, postures, posture_provenance


def v5_contract_audit(env, algo, postures: dict, *, require_zero_upper_push: bool = True) -> dict:
    import numpy as np
    import torch
    from falcon_g1.cp1_policy import OnnxReferencePolicy
    from falcon_g1.stage_a_residual_adapter import custom_reference_mask

    obs = env.reset_all()
    actor_obs = obs["actor_obs"].to(algo.device)
    critic_obs = obs["critic_obs"].to(algo.device)
    if tuple(actor_obs.shape[1:]) != (575,):
        raise RuntimeError(f"V5_ACTOR_575_SCHEMA_MISMATCH:{tuple(actor_obs.shape)}")
    if int(critic_obs.shape[1]) < 11:
        raise RuntimeError("V5_CRITIC_STABILITY_SCHEMA_MISSING")
    custom = custom_reference_mask(actor_obs)
    q0 = ~custom
    if not torch.any(custom) or not torch.any(q0):
        raise RuntimeError("V5_HARD_ROUTE_AUDIT_MISSING_PUSH_OR_Q0")
    target_upper = env.stage_a_adapter_upper_target
    target_waist = float(env.stage_a_adapter_waist_pitch.item())
    expected_push = env.stage_a_adaptation_mask
    route_mismatch = custom != expected_push
    ref_error = torch.max(torch.abs(env.ref_upper_dof_pos[custom] - target_upper)).item()
    waist_error = torch.max(torch.abs(env.commands[custom, 7] - target_waist)).item()
    stability = algo._v5_stability_from_critic(critic_obs)
    lower = algo.actors["lower_body"]
    upper = algo.actors["upper_body"]
    routing = lower.routing_audit(actor_obs, stability)
    with torch.no_grad():
        upper_action = upper.act_inference(actor_obs)
        policy_action = algo.act_inference(actor_obs, critic_obs)
    upper_push_max = float(upper_action[custom].abs().max().item())
    official = OnnxReferencePolicy(OFFICIAL_ONNX)
    q0_obs = actor_obs[q0][: min(16, int(q0.sum().item()))].detach().cpu().numpy().astype(np.float32)
    torch_q0 = policy_action[q0][: len(q0_obs)].detach().cpu().numpy().astype(np.float32)
    onnx_q0 = np.concatenate([official(item[None, :]) for item in q0_obs], axis=0)
    delta = torch_q0 - onnx_q0
    denom = max(float(np.linalg.norm(torch_q0.reshape(-1)) * np.linalg.norm(onnx_q0.reshape(-1))), 1.0e-30)
    numeric = {
        "samples": int(len(q0_obs)),
        "MAE": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine_similarity": float(np.dot(torch_q0.reshape(-1), onnx_q0.reshape(-1)) / denom),
    }
    if numeric["MAE"] > 1.0e-6 or numeric["max_abs"] > 1.0e-5:
        raise RuntimeError(f"V5_Q0_EXPERT_OFFICIAL_NUMERIC_RETENTION_FAILED:{numeric}")
    if (
        ref_error > 2.0e-6
        or waist_error > 2.0e-6
        or (require_zero_upper_push and upper_push_max > 1.0e-7)
        or torch.any(route_mismatch)
    ):
        audit_detail = {
            "ref_error": float(ref_error),
            "waist_error": float(waist_error),
            "upper_push_max": float(upper_push_max),
            "route_push_count": int(custom.sum().item()),
            "expected_push_count": int(expected_push.sum().item()),
            "route_vs_expected_mismatch_count": int(route_mismatch.sum().item()),
            "ref_error_expected_push": float(torch.max(torch.abs(env.ref_upper_dof_pos[expected_push] - target_upper)).item()) if torch.any(expected_push) else None,
            "waist_error_expected_push": float(torch.max(torch.abs(env.commands[expected_push, 7] - target_waist)).item()) if torch.any(expected_push) else None,
        }
        raise RuntimeError(f"V5_DIRECT_REFERENCE_OR_ZERO_UPPER_ROUTE_AUDIT_FAILED:{audit_detail}")
    return {
        "status": "PASS",
        "actor_obs_shape": list(actor_obs.shape),
        "critic_obs_shape": list(critic_obs.shape),
        "q0_envs": int(q0.sum().item()),
        "push_envs": int(custom.sum().item()),
        "persistent_target": {
            "upper_max_abs_error_rad": float(ref_error),
            "waist_max_abs_error_rad": float(waist_error),
            "target_upper": [float(value) for value in target_upper.detach().cpu().tolist()],
            "target_waist_rad": target_waist,
        },
        "hard_routing": routing,
        "upper_push_action_max_abs": upper_push_max,
        "upper_push_zero_residual_required": bool(require_zero_upper_push),
        "q0_moe_vs_official_onnx": numeric,
        "stability_state_provenance": getattr(env, "stage_a_v5_state_provenance", "not_reported"),
        "gait_phase_bank": getattr(env, "stage_a_v5_bank_provenance", {}),
        "no_action_kl": True,
        "posture_source_Z072_BETA06": postures["Z072_BETA06"],
    }


def restore_v5_continuation(algo, checkpoint_path: Path, torch) -> dict:
    """Restore a current-V5 checkpoint while safely adding the new upper residual.

    Iter-50 predates the trainable upper residual and therefore contains only
    the exact frozen q0 upper plus an epsilon PUSH standard deviation.  Lower
    actor/critics/optimizers are restored exactly; the newly introduced
    zero-initialized upper residual and its optimizer intentionally start
    fresh.  No V4 or legacy residual checkpoint is accepted here.
    """

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected = {
        "actor_model_state_dict", "critic_model_state_dict",
        "actor_optimizer_state_dict", "critic_optimizer_state_dict", "iter",
    }
    if not expected.issubset(payload):
        raise RuntimeError("V5_RESUME_CHECKPOINT_STRUCTURE_INVALID")
    if int(payload["iter"]) <= 0:
        raise RuntimeError("V5_RESUME_CHECKPOINT_ITERATION_INVALID")
    actors = payload["actor_model_state_dict"]
    if set(actors) != {"lower_body", "upper_body"}:
        raise RuntimeError("V5_RESUME_ACTOR_KEYS_INVALID")
    algo.actors["lower_body"].load_state_dict(actors["lower_body"], strict=True)
    upper_result = algo.actors["upper_body"].load_state_dict(actors["upper_body"], strict=False)
    allowed_missing = {
        "push_residual.0.weight", "push_residual.0.bias",
        "push_residual.2.weight", "push_residual.2.bias",
    }
    missing = set(upper_result.missing_keys)
    unexpected = set(upper_result.unexpected_keys)
    if missing - allowed_missing or unexpected:
        raise RuntimeError(
            "V5_RESUME_UPPER_COMPATIBILITY_INVALID:"
            f"missing={sorted(missing)},unexpected={sorted(unexpected)}"
        )
    for key in algo.keys:
        algo.critics[key].load_state_dict(payload["critic_model_state_dict"][key], strict=True)
        algo.critic_optimizers[key].load_state_dict(payload["critic_optimizer_state_dict"][key])
    # The lower optimizer owns the unchanged PUSH lower expert and stability
    # branch, so its accumulated Adam state remains valid.  Upper deliberately
    # starts a fresh optimizer for the newly introduced residual parameters.
    algo.actor_optimizers["lower_body"].load_state_dict(payload["actor_optimizer_state_dict"]["lower_body"])
    algo.current_learning_iteration = int(payload["iter"])
    return {
        "path": str(checkpoint_path),
        "sha256": sha256(checkpoint_path),
        "iteration": int(payload["iter"]),
        "contract": "current V5 hard-MoE continuation only; no V4/residual checkpoint accepted",
        "upper_residual_state": "fresh_zero_initialized_from_preupper_iter50",
        "upper_missing_keys_allowed": sorted(missing),
        "upper_optimizer": "fresh_for_push_residual_only",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--lower-actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--upper-actor-lr", type=float, default=1.0e-5)
    parser.add_argument(
        "--train-upper-push", action="store_true",
        help="Enable only the zero-init PUSH upper residual after an analyzed lower-gait PASS.",
    )
    parser.add_argument(
        "--freeze-lower-push", action="store_true",
        help="Targeted retry only: preserve an already validated PUSH lower expert while training upper residual.",
    )
    parser.add_argument(
        "--upper-push-exploration-std", type=float, default=0.10,
        help="Fixed small exploration std for the trainable PUSH upper residual only.",
    )
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument(
        "--resume-v5-checkpoint", type=Path, default=None,
        help="Continue only a checkpoint produced by this V5 hard-MoE worker after an analyzed phase boundary.",
    )
    args = parser.parse_args()
    if args.iterations <= 0 or args.num_envs <= 0 or args.lower_actor_lr <= 0.0 or args.upper_actor_lr <= 0.0:
        parser.error("iterations, num-envs, and actor learning rates must be positive")
    if args.train_upper_push and not (0.0 < args.upper_push_exploration_std <= 0.25):
        parser.error("--upper-push-exploration-std must be in (0, 0.25]")
    if args.freeze_lower_push and not args.train_upper_push:
        parser.error("--freeze-lower-push requires --train-upper-push")
    if args.resume_v5_checkpoint is not None and not args.resume_v5_checkpoint.is_file():
        parser.error("--resume-v5-checkpoint does not exist")
    if time.time() >= args.deadline_epoch:
        raise RuntimeError("V5_CAMPAIGN_WATCHDOG_EXPIRED_BEFORE_WORKER_START")
    run_root = args.run_root.resolve()
    stage_root = run_root / "training" / args.label
    result_path = stage_root / "worker_result.json"
    result = {
        "status": "FAIL", "stage": "STAGE_A_V5_MOE_PUSHING_LOCOMOTION_EXPERT",
        "label": args.label, "requested_iterations": int(args.iterations),
        "num_envs": int(args.num_envs), "training_started": False,
    }
    app = env = algo = None
    started = time.time()
    try:
        if not OFFICIAL_ONNX.is_file() or sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("V5_FROZEN_OFFICIAL_ONNX_PROVENANCE_FAILED")
        stage_root.mkdir(parents=True, exist_ok=True)
        sys.path[:0] = [str(REPO / "src"), str(FALCON), str(REPO)]
        import numpy as np
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from isaaclab.app import AppLauncher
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
        from falcon_g1.stage_a_v5_moe import StageAV5MoEPPOMultiActorCritic, StageAV5MoEPushTask
        from scripts.stage_a_isaaclab_train_worker import (
            actor_artifact, flat_parameter_vector, module_is_finite, save_checkpoint, vector_delta,
        )

        config, postures, posture_provenance = compose_v5_config(
            args.num_envs, args.iterations, args.lower_actor_lr, args.upper_actor_lr,
            train_upper_push=bool(args.train_upper_push), freeze_lower_push=bool(args.freeze_lower_push),
        )
        os.chdir(FALCON)
        resolved_path = stage_root / "resolved_config.yaml"
        OmegaConf.save(config, resolved_path, resolve=True)
        config_sha = sha256(resolved_path)
        git_diff = subprocess.run(
            ["git", "diff", "--binary", "--", "src/falcon_g1/stage_a_v5_moe.py", "scripts/stage_a_v5_moe_worker.py", "src/falcon_g1/stage_a_falcon_backend.py", "scripts/stage_a_no_box_evaluator.py"],
            cwd=REPO, text=True, capture_output=True, check=False,
        )
        diff_path = stage_root / "v5_git_diff.patch"
        diff_path.write_text(git_diff.stdout)
        env = instantiate(config=config.env, device="cuda:0")
        if not isinstance(env, StageAV5MoEPushTask):
            raise RuntimeError("V5_ENV_TARGET_MISMATCH")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        if not isinstance(algo, StageAV5MoEPPOMultiActorCritic):
            raise RuntimeError("V5_ALGO_TARGET_MISMATCH")
        algo.setup()
        lower_path = RECOVERY_ROOT / "lower_actor_recovered.pt"
        upper_path = RECOVERY_ROOT / "upper_actor_recovered.pt"
        lower_payload = actor_artifact(lower_path, "lower_body", 15)
        upper_payload = actor_artifact(upper_path, "upper_body", 14)
        algo.actors["lower_body"].load_state_dict(lower_payload["actor_state_dict"], strict=True)
        algo.actors["upper_body"].load_state_dict(upper_payload["actor_state_dict"], strict=True)
        algo.install_v5_moe()
        algo.set_stage_a_learning_rates(
            lower_actor=args.lower_actor_lr, upper_actor=args.upper_actor_lr, critic=1.0e-4
        )
        algo.set_actor_branch_updates_enabled(not bool(args.freeze_lower_push), False)
        resume_metadata = None
        if args.resume_v5_checkpoint is not None:
            resume_path = args.resume_v5_checkpoint.resolve()
            resume_metadata = restore_v5_continuation(algo, resume_path, torch)
            # Reassert V5's architectural freeze after restoration, then
            # apply the requested phase learning rates rather than retaining
            # the prior lower-only rate from the checkpoint optimizer.
            algo.set_actor_branch_updates_enabled(not bool(args.freeze_lower_push), False)
            algo.set_stage_a_learning_rates(
                lower_actor=args.lower_actor_lr, upper_actor=args.upper_actor_lr, critic=1.0e-4
            )
        # This audit is intentionally before any potential upper unfreeze.  A
        # resume from the pre-upper iter50 checkpoint has four newly missing
        # residual tensors and must prove exact zero output.  A continuation
        # from an already-trained upper checkpoint must instead preserve the
        # exact reference/routing while allowing its established correction.
        upper_residual_already_trained = bool(
            args.train_upper_push
            and resume_metadata is not None
            and not resume_metadata.get("upper_missing_keys_allowed", [])
        )
        audit = v5_contract_audit(
            env, algo, postures, require_zero_upper_push=not upper_residual_already_trained
        )
        write_json(run_root / "artifacts" / "v5_moe_contract_audit.json", audit)
        initial_push = flat_parameter_vector(algo.actors["lower_body"].push_actor).clone()
        initial_branch = flat_parameter_vector(algo.actors["lower_body"].stability_branch).clone()
        initial_q0 = flat_parameter_vector(algo.actors["lower_body"].q0_actor).clone()
        initial_upper_push = flat_parameter_vector(algo.actors["upper_body"].push_residual).clone()
        initial_critic_lower = flat_parameter_vector(algo.critics["lower_body"]).clone()
        initial_critic_upper = flat_parameter_vector(algo.critics["upper_body"]).clone()
        if args.train_upper_push:
            algo.enable_v5_upper_push_training(float(args.upper_push_exploration_std))
        checkpoints = run_root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        metadata = {
            "provenance": "V5_EXACT_RECOVERED_OFFICIAL_MOE_BOOTSTRAP",
            "stage": "STAGE_A_V5_MOE_PUSHING_LOCOMOTION_EXPERT",
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "frozen_actor_artifacts": {
                "lower": {"path": str(lower_path), "sha256": sha256(lower_path), "provenance": lower_payload["provenance"]},
                "upper": {"path": str(upper_path), "sha256": sha256(upper_path), "provenance": upper_payload["provenance"]},
            },
            "architecture": {
                "lower_q0": "exact recovered official FALCON lower, immutable hard route",
                "lower_push": "whole copied lower FALCON MLP + trainable std; 11-D zero-init stability feature branch fused before final output",
                "gate": "hard from latest existing 575-D ref fields: q0 refs -> q0 expert, nonzero waist/upper ref -> push expert",
                "upper": (
                    "q0 exact frozen upper; PUSH-only zero-init residual trainable after lower-gait PASS; "
                    "direct persistent Z072_BETA06 PD reference"
                    if args.train_upper_push else
                    "q0 exact frozen upper; push route frozen-zero upper residual and direct persistent Z072_BETA06 PD reference"
                ),
                "actor_obs": 575, "action": 29, "stability_branch_input": 11,
                "no_learned_soft_gate": True, "no_action_kl": True,
            },
            "phase": {
                "train_lower_push": not bool(args.freeze_lower_push),
                "lower_push_frozen": bool(args.freeze_lower_push),
                "train_upper_push_residual": bool(args.train_upper_push),
                "lower_actor_lr": float(args.lower_actor_lr),
                "upper_actor_lr": float(args.upper_actor_lr),
                "upper_push_exploration_std": float(args.upper_push_exploration_std) if args.train_upper_push else 0.0,
            },
            "final_task": {
                "command": [0.3, 0.0, 0.0], "waist_forward_rad": float(postures["Z072_BETA06"]["waist_pitch_rad"]),
                "upper": "Z072_BETA06", "upper14_full_precision": postures["Z072_BETA06"]["upper14"],
                "physical_palm_world_z_m": 0.72, "box": False, "force": False,
                "training_reset": "direct final target from q0 vx=.3 gait-phase root/lower state; no transition",
            },
            "reward": {
                "official_core": "vx/vy/yaw, root/balance, torque/action-rate, fall/contact retained",
                "weak_gait_features": "contact phase, step-frequency transition, swing height, forward placement, symmetry; each scale=.01",
                "multi_critic": "separately normalized locomotion/stability and posture advantages; lower actor combination 0.75/0.25",
                "upper_phase": (
                    "upper residual receives calibrated palm xyz/normal/distal plus weak upper-q regularization; waist reward remains with lower"
                    if args.train_upper_push else "upper residual frozen zero"
                ),
                "no_v4_q0_floor": True, "no_v4_half_second_reverse_termination": True,
            },
            "contract_audit": str(run_root / "artifacts" / "v5_moe_contract_audit.json"),
            "resolved_config": str(resolved_path), "resolved_config_sha256": config_sha,
            "git_diff": {"path": str(diff_path), "sha256": sha256(diff_path), "returncode": int(git_diff.returncode)},
            "posture_provenance": posture_provenance,
            "gait_phase_bank": env.stage_a_v5_bank_provenance,
            "resume": resume_metadata,
        }
        bootstrap_name = (
            f"{args.label}_resumed_from_iter{int(algo.current_learning_iteration):04d}.pt"
            if resume_metadata is not None else f"{args.label}_bootstrap_iter0000.pt"
        )
        records = {"bootstrap": save_checkpoint(algo, checkpoints / bootstrap_name, metadata)}
        result["training_started"] = True
        final_iteration = int(algo.current_learning_iteration) + int(args.iterations)

        def callback(iteration: int, stat: dict) -> None:
            write_json(stage_root / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
            # ``iteration`` is the global PPO iteration after resume, whereas
            # ``args.iterations`` is the requested delta.  Always save the
            # actual phase endpoint even when it is not a multiple of the
            # checkpoint cadence (e.g. 50 -> 70).
            if iteration % int(args.checkpoint_every) == 0 or iteration == final_iteration:
                records[str(iteration)] = save_checkpoint(
                    algo, checkpoints / f"{args.label}_iter{iteration:04d}.pt",
                    metadata | {"iteration": int(iteration), "iteration_stat": stat},
                )

        completed = algo.learn_bounded(args.iterations, args.deadline_epoch, on_iteration=callback)
        push = algo.actors["lower_body"].push_actor
        branch = algo.actors["lower_body"].stability_branch
        q0 = algo.actors["lower_body"].q0_actor
        result.update({
            "status": "PASS" if completed else "WATCHDOG_STOP",
            "iterations_completed": int(algo.current_learning_iteration),
            "completed_without_watchdog": bool(completed),
            "wall_time_s": float(time.time() - started),
            "checkpoint_records": records,
            "parameter_delta_l2": {
                "push_lower_actor": vector_delta(initial_push, push),
                "stability_branch": vector_delta(initial_branch, branch),
                "q0_lower_frozen": vector_delta(initial_q0, q0),
                "push_upper_residual": vector_delta(initial_upper_push, algo.actors["upper_body"].push_residual),
                "locomotion_stability_critic": vector_delta(initial_critic_lower, algo.critics["lower_body"]),
                "posture_critic": vector_delta(initial_critic_upper, algo.critics["upper_body"]),
            },
            "finite": {
                "push_lower": module_is_finite(push), "stability_branch": module_is_finite(branch),
                "q0_lower": module_is_finite(q0), "critic_lower": module_is_finite(algo.critics["lower_body"]),
                "push_upper_residual": module_is_finite(algo.actors["upper_body"].push_residual),
                "critic_upper": module_is_finite(algo.critics["upper_body"]),
            },
            "final_routing": dict(algo.last_v5_routing),
            "final_multi_critic": dict(algo.last_v5_multi_critic),
            "stability_state": env.stage_a_v5_state_summary(),
        })
        # ``learn_bounded`` leaves the native rollout buffers in
        # ``torch.inference_mode``.  Calling ``env.reset_all`` here would be a
        # second, out-of-contract reset and IsaacLab correctly rejects its
        # in-place buffer write.  The pre-training audit already proves exact
        # q0 routing/reference injection; final q0 numeric retention is
        # instead verified by the independent deployment evaluator.  Do not
        # turn an otherwise completed checkpoint into a false training FAIL by
        # attempting that forbidden post-rollout reset.
        result["post_training_contract_audit"] = {
            "status": "DEFERRED_TO_INDEPENDENT_EVALUATOR",
            "reason": "native rollout buffers are inference tensors after learn_bounded; no in-process reset is valid",
            "pre_training_audit": str(run_root / "artifacts" / "v5_moe_contract_audit.json"),
        }
        if result["parameter_delta_l2"]["q0_lower_frozen"] != 0.0:
            raise RuntimeError("V5_Q0_EXPERT_MUTATED")
        if not args.freeze_lower_push and result["parameter_delta_l2"]["push_lower_actor"] <= 0.0:
            raise RuntimeError("V5_PUSH_EXPERT_DID_NOT_UPDATE")
        if args.freeze_lower_push and result["parameter_delta_l2"]["push_lower_actor"] != 0.0:
            raise RuntimeError("V5_FROZEN_PUSH_LOWER_MUTATED")
        if args.train_upper_push and result["parameter_delta_l2"]["push_upper_residual"] <= 0.0:
            raise RuntimeError("V5_PUSH_UPPER_RESIDUAL_DID_NOT_UPDATE")
        if not all(result["finite"].values()):
            raise RuntimeError("V5_NONFINITE_MODEL")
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
