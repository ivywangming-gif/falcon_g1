#!/usr/bin/env python3
"""Bounded V6S straight-gait recovery worker.

The worker restores exactly the user-selected V6R start checkpoint and keeps
the V6R hard-routed dual-agent architecture intact.  It only swaps in the
V6S task's measured PUSH-only lower reward calibration.  A lower-only phase
freezes the upper PUSH actor while retaining its action/target in the shared
rollout; a later joint phase re-enables both actors at the same 50-Hz tick.
"""

from __future__ import annotations

import argparse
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
V6R_ROOT = RUNS / "stage_a_v6r_faithful_falcon_joint_repair_20260811_113427"
V6R_START = V6R_ROOT / "checkpoints" / "v6r_final_upper_only_after15_joint_iter0010.pt"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def source_worker_imports():
    sys.path[:0] = [str(REPO), str(REPO / "src"), str(FALCON)]
    from scripts.stage_a_v6r_joint_worker import (  # noqa: PLC0415
        clean,
        frequency_contract_audit,
        restore_checkpoint,
        sha256,
        write_json,
    )
    return clean, frequency_contract_audit, restore_checkpoint, sha256, write_json


def forensic_calibration(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if payload.get("stage") != "STAGE_A_V6S_STRAIGHT_GAIT_AND_PALM_RECOVERY":
        raise RuntimeError("V6S_FORENSIC_STAGE_MISMATCH")
    classification = payload["gait_failure_classification"]
    if not bool(classification.get("symmetry_reward_required", False)):
        raise RuntimeError("V6S_SYMMETRY_REWARD_NOT_EVIDENCE_GATED")
    q0 = payload["q0_official"]
    feet = q0["feet"]
    symmetry = q0["symmetry"]
    root = payload["v6s_root_orientation_reference"]

    def finite(value, fallback):
        try:
            numeric = float(value)
            return numeric if numeric >= 0.0 else fallback
        except (TypeError, ValueError):
            return fallback

    # Tolerances are derived from the observed q0 left/right WALK differences
    # with a 2x measurement allowance, never a q0 action imitation. Floors
    # only avoid numerically singular reward curves when q0 is nearly exact.
    stance = max(0.02, 2.0 * finite(symmetry["contact_fraction_abs"], 0.01))
    step = max(0.025, 2.0 * finite(symmetry["step_length_median_abs_m"], 0.01))
    swing = max(0.010, 2.0 * finite(symmetry["swing_clearance_median_abs_m"], 0.005))
    rom_values = [finite(value, 0.05) for value in symmetry["joint_ROM_abs_rad"].values()]
    rom = max(0.04, 2.0 * float(sum(rom_values) / max(len(rom_values), 1)))
    touchdown = [
        float(feet[side]["touchdown_x_relative_root_m"]["median"] or 0.0)
        for side in ("left", "right")
    ]
    step_lengths = [
        float(feet[side]["step_length_proxy_m"]["median"] or 0.0)
        for side in ("left", "right")
    ]
    return {
        "source": str(path.resolve()),
        "classification": classification,
        "q0_root_pitch_target_rad": float(root["root_pitch_target_rad"]),
        "root_roll_sigma_rad": max(0.04, 1.25 * float(root["root_roll_q0_abs_p95_rad"])),
        "root_pitch_sigma_rad": max(0.04, 1.25 * float(root["root_pitch_q0_abs_p95_rad"])),
        "symmetry_stance_target_abs": float(symmetry["contact_fraction_abs"]),
        "symmetry_stance_sigma": stance,
        "symmetry_step_sigma_m": step,
        "symmetry_swing_sigma_m": swing,
        "symmetry_rom_sigma_rad": rom,
        "q0_touchdown_x_relative_root_m": touchdown,
        "q0_step_length_proxy_m": step_lengths,
        "derivation": "q0 WALK 5-9s property statistics only; no q0 action/joint target is copied into PUSH reward",
    }


def compose_v6s_config(num_envs: int, iterations: int, lower_lr: float, upper_lr: float, calibration: dict):
    """Reuse V6R config, preserving its actor/physics contract exactly."""

    from omegaconf import OmegaConf
    from scripts.stage_a_v6r_joint_worker import compose_v6r_config

    # Restore official vx reward scale +2.0.  The new separate +3.0 narrow
    # term retains the previous V6R target-peak (+5.0) without replacing the
    # official term.
    config, postures, posture_provenance = compose_v6r_config(
        int(num_envs), int(iterations), float(lower_lr), float(upper_lr), push_vx_scale=2.0
    )
    OmegaConf.update(config, "env._target_", "falcon_g1.stage_a_v6s_straight.StageAV6SStraightGaitTask", force_add=True)
    OmegaConf.update(config, "algo._target_", "falcon_g1.stage_a_v6s_straight.StageAV6SStraightGaitPPO", force_add=True)
    stage = {
        "v6s_straight_gait_enabled": True,
        "v6s_fixed_vx_sigma": 0.01,
        "v6s_heading_sigma_rad": 0.20,
        "v6s_lateral_line_sigma_m": 0.25,
        "v6s_q0_root_pitch_target_rad": calibration["q0_root_pitch_target_rad"],
        "v6s_root_roll_sigma_rad": calibration["root_roll_sigma_rad"],
        "v6s_root_pitch_sigma_rad": calibration["root_pitch_sigma_rad"],
        "v6s_symmetry_enabled": True,
        "v6s_symmetry_stance_target_abs": calibration["symmetry_stance_target_abs"],
        "v6s_symmetry_stance_sigma": calibration["symmetry_stance_sigma"],
        "v6s_symmetry_step_sigma_m": calibration["symmetry_step_sigma_m"],
        "v6s_symmetry_swing_sigma_m": calibration["symmetry_swing_sigma_m"],
        "v6s_symmetry_rom_sigma_rad": calibration["symmetry_rom_sigma_rad"],
        "v6s_q0_touchdown_x_relative_root_m": calibration["q0_touchdown_x_relative_root_m"],
        "v6s_q0_step_length_proxy_m": calibration["q0_step_length_proxy_m"],
        "v6s_reward_contract": {
            "lower": (
                "official vx reward retained + PUSH-only narrow vx=.3 term; relative-start-heading, lateral-line, "
                "q0-root-orientation, and evidence-gated property symmetry terms; native lower gait/stability retained"
            ),
            "upper": "unchanged V6R primary upper14 q target with calibrated palm xyz/world-z/normal/distal low-weight auxiliary",
            "no_reward_leakage": "palm/upper objectives remain upper only; new straight-gait terms are lower only",
        },
    }
    OmegaConf.update(config, "env.config.stage_a", {**dict(config.env.config.stage_a), **stage}, force_add=True)
    lower_group = list(config.rewards.reward_groups.lower_body)
    v6s_terms = (
        "stage_a_v6s_fixed_vx",
        "stage_a_v6s_heading",
        "stage_a_v6s_lateral_line",
        "stage_a_v6s_root_orientation",
        "stage_a_v6s_symmetry_stance_duration",
        "stage_a_v6s_symmetry_step_length",
        "stage_a_v6s_symmetry_swing_height",
        "stage_a_v6s_symmetry_lower_rom",
    )
    for name in v6s_terms:
        if name not in lower_group:
            lower_group.append(name)
    OmegaConf.update(config, "rewards.reward_groups.lower_body", lower_group, force_add=True)
    reward_scales = {
        "tracking_lin_vel_x": 2.0,
        "stage_a_v6s_fixed_vx": 3.0,
        "stage_a_v6s_heading": 0.20,
        "stage_a_v6s_lateral_line": 0.20,
        "stage_a_v6s_root_orientation": 0.15,
        # Four bounded property terms sum to .10, deliberately far below the
        # combined +5 velocity target peak and below any native primary term.
        "stage_a_v6s_symmetry_stance_duration": 0.025,
        "stage_a_v6s_symmetry_step_length": 0.025,
        "stage_a_v6s_symmetry_swing_height": 0.025,
        "stage_a_v6s_symmetry_lower_rom": 0.025,
    }
    for name, scale in reward_scales.items():
        OmegaConf.update(config, f"rewards.reward_scales.{name}", float(scale), force_add=True)
    OmegaConf.update(config, "algo.config.actor_learning_rate", float(lower_lr), force_add=True)
    OmegaConf.update(config, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    return config, postures, posture_provenance, reward_scales


def allowed_resume(path: Path, run_root: Path) -> bool:
    resolved = path.resolve()
    if resolved == V6R_START.resolve():
        return True
    return (run_root / "checkpoints") in resolved.parents


def contribution_audit(stats: list[dict]) -> dict:
    names = (
        "stage_a_v6s_fixed_vx", "stage_a_v6s_heading", "stage_a_v6s_lateral_line", "stage_a_v6s_root_orientation",
        "stage_a_v6s_symmetry_stance_duration", "stage_a_v6s_symmetry_step_length",
        "stage_a_v6s_symmetry_swing_height", "stage_a_v6s_symmetry_lower_rom",
    )
    records = []
    for item in stats:
        values = item.get("reward_contribution", {}).get("weighted_mean", {})
        official = abs(float(values.get("tracking_lin_vel_x", 0.0)))
        narrow = abs(float(values.get("stage_a_v6s_fixed_vx", 0.0)))
        velocity_total = max(official + narrow, 1.0e-8)
        new_terms = {name: float(values.get(name, 0.0)) for name in names}
        records.append({
            "iteration": int(item.get("iteration", -1)),
            "velocity_weighted_abs_total": velocity_total,
            "new_terms_weighted": new_terms,
            "any_nonvelocity_term_exceeds_velocity_total": any(
                abs(value) > velocity_total for name, value in new_terms.items() if name != "stage_a_v6s_fixed_vx"
            ),
        })
    return {
        "records": records,
        "pass": bool(records) and not any(item["any_nonvelocity_term_exceeds_velocity_total"] for item in records),
        "criterion": "no individual V6S heading/line/root/symmetry term may exceed combined official+narrow velocity contribution",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--phase", required=True, choices=("lower_stabilization", "joint"))
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--resume-checkpoint", required=True, type=Path)
    parser.add_argument("--forensic", required=True, type=Path)
    parser.add_argument("--lower-actor-lr", type=float, default=1.25e-6)
    parser.add_argument("--upper-actor-lr", type=float, default=6.25e-7)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--seed", type=int, default=67)
    args = parser.parse_args()
    if min(args.iterations, args.num_envs, args.checkpoint_every) <= 0 or args.lower_actor_lr <= 0.0 or args.upper_actor_lr <= 0.0:
        parser.error("iterations, envs, checkpoint cadence, and learning rates must be positive")
    if time.time() >= args.deadline_epoch:
        raise RuntimeError("V6S_CAMPAIGN_WATCHDOG_EXPIRED_BEFORE_WORKER_START")
    clean, frequency_contract_audit, restore_checkpoint, sha256, write_json = source_worker_imports()
    run_root = args.run_root.resolve()
    resume_path = args.resume_checkpoint.resolve()
    if not allowed_resume(resume_path, run_root) or not resume_path.is_file():
        raise RuntimeError("V6S_RESUME_MUST_BE_EXACT_V6R_START_OR_CURRENT_RUN_CHECKPOINT")
    if not args.forensic.resolve().is_file():
        raise RuntimeError("V6S_FORENSIC_MISSING")
    stage_root = run_root / "training" / args.label
    result_path = stage_root / "worker_result.json"
    result = {
        "status": "FAIL", "stage": "STAGE_A_V6S_STRAIGHT_GAIT_AND_PALM_RECOVERY", "label": args.label,
        "phase": args.phase, "requested_iterations": int(args.iterations), "training_started": False,
    }
    app = env = algo = None
    started = time.time()
    try:
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("V6S_FROZEN_OFFICIAL_ONNX_PROVENANCE_FAILED")
        calibration = forensic_calibration(args.forensic.resolve())
        stage_root.mkdir(parents=True, exist_ok=True)
        sys.path[:0] = [str(REPO / "src"), str(FALCON), str(REPO)]
        import numpy as np
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from isaaclab.app import AppLauncher
        from scripts.stage_a_isaaclab_train_worker import actor_artifact, flat_parameter_vector, module_is_finite, save_checkpoint, vector_delta
        from scripts.stage_a_v6r_joint_worker import RECOVERY_ROOT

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
        from falcon_g1.stage_a_v6s_straight import StageAV6SStraightGaitPPO, StageAV6SStraightGaitTask

        config, postures, posture_provenance, reward_scales = compose_v6s_config(
            args.num_envs, args.iterations, args.lower_actor_lr, args.upper_actor_lr, calibration
        )
        os.chdir(FALCON)
        resolved_path = stage_root / "resolved_config.yaml"
        OmegaConf.save(config, resolved_path, resolve=True)
        diff = subprocess.run(
            ["git", "diff", "--binary", "--", "src/falcon_g1/stage_a_v6s_straight.py", "scripts/stage_a_v6s_straight_worker.py", "scripts/stage_a_no_box_evaluator.py"],
            cwd=REPO, text=True, capture_output=True, check=False,
        )
        diff_path = stage_root / "v6s_git_diff.patch"
        diff_path.write_text(diff.stdout)
        env = instantiate(config=config.env, device="cuda:0")
        if not isinstance(env, StageAV6SStraightGaitTask):
            raise RuntimeError("V6S_ENV_TARGET_MISMATCH")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        if not isinstance(algo, StageAV6SStraightGaitPPO):
            raise RuntimeError("V6S_ALGO_TARGET_MISMATCH")
        algo.setup()
        lower_path = RECOVERY_ROOT / "lower_actor_recovered.pt"
        upper_path = RECOVERY_ROOT / "upper_actor_recovered.pt"
        lower_payload = actor_artifact(lower_path, "lower_body", 15)
        upper_payload = actor_artifact(upper_path, "upper_body", 14)
        algo.actors["lower_body"].load_state_dict(lower_payload["actor_state_dict"], strict=True)
        algo.actors["upper_body"].load_state_dict(upper_payload["actor_state_dict"], strict=True)
        algo.install_v6r_joint_agents()
        resume = restore_checkpoint(algo, resume_path, torch)
        algo.set_stage_a_learning_rates(args.lower_actor_lr, args.upper_actor_lr, critic=1.0e-4)
        audit = frequency_contract_audit(env, algo, postures, config)
        audit.update({"stage": "V6S", "reward_semantics": "official vx retained + separate PUSH-only narrow term"})
        write_json(run_root / "artifacts" / "frequency_contract_audit.json", audit)
        actor_updates = {"lower_body": True, "upper_body": args.phase == "joint"}
        algo.set_actor_branch_updates_enabled(**actor_updates)

        lower, upper = algo.actors["lower_body"], algo.actors["upper_body"]
        initial = {
            "push_lower": flat_parameter_vector(lower.push_actor).clone(),
            "stability": flat_parameter_vector(lower.stability_branch).clone(),
            "q0_lower": flat_parameter_vector(lower.q0_actor).clone(),
            "push_upper": flat_parameter_vector(upper.push_actor).clone(),
            "q0_upper": flat_parameter_vector(upper.q0_actor).clone(),
        }
        metadata = {
            "stage": "STAGE_A_V6S_STRAIGHT_GAIT_AND_PALM_RECOVERY",
            "phase": args.phase,
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
            "start_checkpoint": {"path": str(resume_path), "sha256": sha256(resume_path), "required_exact_v6r_start": str(V6R_START)},
            "architecture": {
                "q0_route": "exact recovered official lower+upper pair, hard-routed and frozen",
                "push_route": "unchanged V6R full lower + full upper independent actors/critics in one whole-body rollout",
                "actor_updates": actor_updates,
                "actor_obs": 575, "action": 29, "lower": 15, "upper": 14,
            },
            "timing": dict(config.env.config.stage_a.v6r_frequency_contract),
            "task": {
                "command": [0.3, 0.0, 0.0], "waist_forward_rad": float(postures["Z072_BETA06"]["waist_pitch_rad"]),
                "upper": "Z072_BETA06", "upper14_full_precision": postures["Z072_BETA06"]["upper14"],
                "physical_palm_world_z_m": 0.72, "box": False, "external_force": False,
            },
            "reward": {"scales": reward_scales, "calibration": calibration, "contract": dict(config.env.config.stage_a.v6s_reward_contract)},
            "frequency_contract_audit": str(run_root / "artifacts" / "frequency_contract_audit.json"),
            "resolved_config": str(resolved_path), "resolved_config_sha256": sha256(resolved_path),
            "git_diff": {"path": str(diff_path), "sha256": sha256(diff_path), "returncode": int(diff.returncode)},
            "posture_provenance": posture_provenance,
            "no_box_no_force": True,
        }
        checkpoints = run_root / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        records = {"resumed_from": resume}
        result["training_started"] = True
        initial_iteration = int(algo.current_learning_iteration)
        final_iteration = initial_iteration + int(args.iterations)

        def callback(iteration: int, stat: dict) -> None:
            phase_iteration = int(iteration) - initial_iteration
            stat["v6s_phase"] = args.phase
            stat["v6s_phase_iteration"] = phase_iteration
            write_json(stage_root / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
            if phase_iteration % int(args.checkpoint_every) == 0 or int(iteration) == final_iteration:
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
        }
        stats = algo.stage_a_iteration_stats[-int(args.iterations):]
        contributions = contribution_audit(stats)
        expected = {"push_lower_actor": True, "stability_branch": True, "push_upper_actor": actor_updates["upper_body"]}
        for name, should_update in expected.items():
            if should_update and deltas[name] <= 0.0:
                raise RuntimeError(f"V6S_EXPECTED_ACTOR_COMPONENT_DID_NOT_UPDATE:{name}")
            if not should_update and deltas[name] != 0.0:
                raise RuntimeError(f"V6S_FROZEN_ACTOR_COMPONENT_MUTATED:{name}")
        if deltas["q0_lower_frozen"] != 0.0 or deltas["q0_upper_frozen"] != 0.0:
            raise RuntimeError("V6S_Q0_EXPERT_MUTATED")
        result.update({
            "status": "PASS" if completed and contributions["pass"] else "REWARD_CONTRIBUTION_AUDIT_FAIL",
            "iterations_completed": int(algo.current_learning_iteration),
            "phase_iterations_completed": int(algo.current_learning_iteration) - initial_iteration,
            "completed_without_watchdog": bool(completed), "wall_time_s": float(time.time() - started),
            "checkpoint_records": records, "parameter_delta_l2": deltas,
            "finite": {
                "push_lower": module_is_finite(lower.push_actor), "stability_branch": module_is_finite(lower.stability_branch),
                "q0_lower": module_is_finite(lower.q0_actor), "push_upper": module_is_finite(upper.push_actor),
                "q0_upper": module_is_finite(upper.q0_actor),
            },
            "reward_contribution_audit": contributions,
            "final_timing": dict(algo.last_v6r_timing), "final_routing": dict(algo.last_v6r_routing),
            "final_policy_masks": dict(algo.last_v6r_loss_masks), "stability_state": env.stage_a_v5_state_summary(),
        })
        if not all(result["finite"].values()):
            raise RuntimeError("V6S_NONFINITE_MODEL")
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
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
