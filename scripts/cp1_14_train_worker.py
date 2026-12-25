#!/usr/bin/env python3
"""CP1.14 ONNX-initialized native lower actor training worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")
ONNX = FALCON_ROOT / "sim2real/models/falcon/g1_29dof.onnx"
MODEL100 = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt")
MODEL100_SHA = "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5"
TRACE_MODEL102 = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14y_signal_trace_20260803_105729/trace_256/model_102.pt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--updates", type=int, required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint-interval", type=int, default=10)
    args = ap.parse_args()
    run_root = Path(args.run_root); stage_root = run_root / args.stage
    stage_root.mkdir(parents=True, exist_ok=True)
    result = {"stage": args.stage, "num_envs": args.num_envs, "updates": args.updates, "training_started": False, "checkpoint_loaded": False, "onnx_path": str(ONNX), "onnx_sha256": sha256(ONNX)}
    try:
        os.environ.setdefault("PYTHONPATH", str(FALCON_ROOT))
        import argparse as _argparse
        from isaaclab.app import AppLauncher
        parser = _argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(parser)
        app_args, _ = parser.parse_known_args([])
        app_args.num_envs=args.num_envs; app_args.seed=35; app_args.headless=True; app_args.env_spacing=20
        simulation_app = AppLauncher(app_args).app
        import cp1_13r_bootstrap as _compat  # noqa: F401
        import hydra
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        OmegaConf.register_new_resolver("len", lambda x: len(x), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON_ROOT / "humanoidverse/config")):
            config = hydra.compose(config_name="base", overrides=[
                "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env",
                "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym", "+robot=g1/g1_29dof_waist_fakehand",
                "+terrain=terrain_locomotion_plane", "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
                "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force", f"num_envs={args.num_envs}", "headless=true",
                f"robot.asset.usd_file={PRIVATE_USD}", "+env.config.cp1_13_phase_a_no_force=true", "+env.config.cp1_13_curriculum_level=0",
                "+env.config.cp1_14_native_precision=true", "env.config.apply_force_in_physics_step=false", "env.config.random_force_prob=0.0",
                "env.config.update_apply_force_phase=false", "env.config.locomotion_command_resampling_time=6.0",
                "+env.config.episode_length_s=20.0", "domain_rand.push_robots=false", "rewards.force_scale_curriculum=false", "checkpoint=null",
                f"algo.config.num_learning_iterations={args.updates}", f"algo.config.save_interval={args.checkpoint_interval}", "algo.config.num_steps_per_env=128",
                "algo.config.init_noise_std.lower_body=0.05", "algo.config.init_noise_std.upper_body=0.05",
            ])
        OmegaConf.update(config, "env._target_", "falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask", force_add=True)
        OmegaConf.update(config, "algo._target_", "falcon_g1.cp1_14_native.CP114NativePPO", force_add=True)
        OmegaConf.update(config, "env.config.cp1_13_precision_reward", {"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0}, force_add=True)
        pre_process_config(config); os.chdir(FALCON_ROOT)
        OmegaConf.save(config, stage_root / "resolved_config.yaml", resolve=True)
        config_sha = sha256(stage_root / "resolved_config.yaml")
        env = instantiate(config=config.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root)); algo.setup()
        algo.cp1_14_metrics_path = run_root / "metrics.jsonl"
        module_metadata = algo.module_metadata()
        resolved_payload = OmegaConf.to_container(config, resolve=True)
        resolved_payload["cp1_14s_logger_contract"] = module_metadata
        (stage_root / "resolved_config.json").write_text(json.dumps(resolved_payload, indent=2) + "\n")
        (run_root / "resolved_config.json").write_text(json.dumps(resolved_payload, indent=2) + "\n")
        result.update({
            "logger_contract_version": module_metadata["logger_contract_version"],
            "module_metadata": module_metadata,
            "observation_schema": algo.observation_schema.to_dict(),
            "observation_schema_sha256": algo.observation_schema.sha256,
            "legacy_actor_obs_dim": algo.observation_schema.legacy_actor_dim,
            "extra_precision_obs_dim": algo.observation_schema.extra_precision_dim,
            "student_lower_obs_dim": algo.observation_schema.student_lower_dim,
            "critic_obs_dim": algo.observation_schema.critic_dim,
            "storage_dims": {key: int(getattr(algo.storage, key).shape[-1]) for key in ("actor_obs", "actor_obs_lower", "critic_obs")},
        })
        algo.resume_metadata = {
            "route":"ONNX_INITIALIZED_NATIVE_LOWER_FINETUNE", "official_onnx":str(ONNX), "official_onnx_sha256":sha256(ONNX),
            "teacher_lower_sha256":algo.teacher_lower_sha256, "teacher_upper_sha256":algo.teacher_upper_sha256,
            "usd_sha256":sha256(PRIVATE_USD), "config_sha256":config_sha, "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=run_root.parent.parent,text=True).strip(),
            "old_checkpoint_loaded":False, "external_warmstart_used":False, "onnx_runtime_created":False,
            "logger_contract_version":module_metadata["logger_contract_version"], "module_metadata":module_metadata,
            "observation_schema_sha256":algo.observation_schema.sha256,
        }
        import torch
        with torch.no_grad():
            schema = algo.observation_schema
            probe = torch.randn(64, schema.student_lower_dim, device="cuda:0")
            probe[:, schema.legacy_actor_dim:] = 0.0
            init_error = float((algo.actors["lower_body"].act_inference(probe) - algo.teacher_lower(probe[:, :schema.legacy_actor_dim])).abs().max().item())
        result.update({"student_teacher_init_max_abs_error":init_error,"teacher_lower_frozen":all(not p.requires_grad for p in algo.teacher_lower.parameters()),"upper_actor_frozen":all(not p.requires_grad for p in algo.actors["upper_body"].parameters()),"precision_projection_norm":float(algo.actors["lower_body"].actor.precision_projection_norm().item()),"actor_keys":list(algo.actors),"action_dims":{"lower_body":15,"upper_body":14},"critic_keys":list(algo.critics),"started_at":time.time()})
        if init_error > 1e-6: raise RuntimeError(f"STUDENT_TEACHER_INIT_EQUIVALENCE:{init_error}")
        initial_learning_iteration = 0
        if args.checkpoint:
            checkpoint_path=Path(args.checkpoint).resolve()
            allowed_external = checkpoint_path == MODEL100.resolve()
            if checkpoint_path.parent.parent != run_root.resolve() and not allowed_external:
                raise ValueError("checkpoint must belong to this campaign or be the authorized formal model_100")
            if checkpoint_path == TRACE_MODEL102.resolve():
                raise ValueError("TRACE_MODEL102_FORBIDDEN_AS_Y1_PARENT")
            if allowed_external and sha256(checkpoint_path) != MODEL100_SHA:
                raise ValueError("MODEL100_SHA_MISMATCH")
            algo.load(checkpoint_path); result["checkpoint_loaded"] = True; result["resume_checkpoint_sha256"] = sha256(checkpoint_path)
            initial_learning_iteration = int(algo.current_learning_iteration)
            result["resume_checkpoint_update"] = initial_learning_iteration
        result["initial_learning_iteration"] = initial_learning_iteration
        result["training_started"] = True
        algo.learn()
        evidence = algo.contract_evidence()
        checkpoints = sorted(str(p) for p in stage_root.glob("model_*.pt"))
        reload_checkpoint = stage_root / f"model_{algo.current_learning_iteration}.pt"
        checkpoint_reload_pass = reload_checkpoint.is_file()
        if checkpoint_reload_pass:
            algo.load(reload_checkpoint)
            checkpoint_reload_pass = int(algo.current_learning_iteration) == initial_learning_iteration + int(result["updates"])
        metrics_path = run_root / "metrics.jsonl"
        metric_tail = json.loads(metrics_path.read_text().splitlines()[-1]) if metrics_path.is_file() and metrics_path.read_text().splitlines() else None
        result.update({
            "contract_evidence": evidence,
            "metrics_tail": metric_tail,
            "checkpoint_reload_pass": bool(checkpoint_reload_pass),
            "completed": True,
            "current_learning_iteration": int(algo.current_learning_iteration),
            "checkpoint_candidates": checkpoints,
            "teacher_lower_sha256": algo.teacher_lower_sha256,
            "teacher_upper_sha256": algo.teacher_upper_sha256,
        })
        if args.stage == "smoke":
            required = {
                "transition_insertions": evidence.get("transition_insertions", 0) > 0,
                "student_batch_581": evidence.get("lower_body_batch_input_dim") == 581,
                "teacher_batch_575": evidence.get("teacher_batch_input_dim") == 575,
                "upper_batch_575": evidence.get("upper_body_batch_input_dim") == 575,
                "critic_batch_resolved": evidence.get("critic_batch_input_dim") == evidence.get("storage_dims", {}).get("critic_obs"),
                "precision_gradient_finite": evidence.get("precision_projection_gradient_finite", False),
                "precision_gradient_nonzero": evidence.get("precision_projection_gradient_norm_max", 0.0) > 0.0,
                "legacy_gradient_finite": evidence.get("legacy_lower_gradient_finite", False),
                "critic_gradient_finite": evidence.get("critic_lower_body_gradient_finite", False) and evidence.get("critic_upper_body_gradient_finite", False),
                "teacher_grad_all_none": evidence.get("teacher_grad_all_none", False),
                "upper_grad_all_none": evidence.get("upper_grad_all_none", False),
                "teacher_hash_unchanged": evidence.get("teacher_lower_hash_unchanged", False) and evidence.get("teacher_upper_hash_unchanged", False),
                "upper_hash_unchanged": evidence.get("upper_actor_hash_unchanged", False),
                "storage_no_live_graph": evidence.get("storage_no_live_graph", False),
                "checkpoint_reload": bool(checkpoint_reload_pass),
                "logger_contract_version": metric_tail is not None and metric_tail.get("logger_contract_version") == "CP1.14S_FROZEN_MODULE_LOGGER_V1",
                "lower_legacy_lr": metric_tail is not None and metric_tail.get("lower_legacy_lr") == 5e-6,
                "lower_precision_lr": metric_tail is not None and metric_tail.get("lower_precision_projection_lr") == 1e-4,
                "critic_lr": metric_tail is not None and metric_tail.get("critic_lr") == 1e-4,
                "upper_logging_frozen": metric_tail is not None and metric_tail.get("upper_logging_state") == "FROZEN",
                "teacher_logging_frozen": metric_tail is not None and metric_tail.get("teacher_logging_state") == "FROZEN_TEACHER",
                "upper_optimizer_absent": not evidence.get("upper_optimizer_member", True),
                "teacher_optimizer_absent": not evidence.get("teacher_optimizer_member", True),
                "student_parameters_updated": evidence.get("student_lower_hash_changed", False),
                "legacy_lower_updated": evidence.get("legacy_lower_hash_changed", False),
                "precision_projection_updated": evidence.get("precision_projection_norm", 0.0) > 0.0,
                "critics_updated": all(evidence.get("critic_hash_changed", {}).values()),
            }
            result["smoke_contract"] = required
            if not all(required.values()):
                failed = [key for key, value in required.items() if not value]
                raise RuntimeError("CP1.14 smoke contract failed: " + ",".join(failed))
    except Exception as exc:
        result.update({"completed":False,"error":type(exc).__name__+": "+str(exc),"traceback":traceback.format_exc()})
    finally:
        (stage_root / "worker_result.json").write_text(json.dumps(result,indent=2)+"\n")
        os._exit(0 if result.get("completed") else 1)


if __name__ == "__main__":
    raise SystemExit(main())
