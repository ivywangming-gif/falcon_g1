#!/usr/bin/env python3
"""Run the isolated CP1.14Y model_100 two-update learning-signal trace."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path


REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX = FALCON_ROOT / "sim2real/models/falcon/g1_29dof.onnx"
PARENT = REPO / "runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"
PARENT_SHA = "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    args = parser.parse_args()
    run_root = Path(args.run_root).resolve()
    stage_root = run_root / args.stage
    stage_root.mkdir(parents=True, exist_ok=True)
    worker_result_path = stage_root / "worker_result.json"
    result = {
        "stage": args.stage,
        "num_envs": args.num_envs,
        "updates": 2,
        "parent_checkpoint": str(PARENT),
        "parent_checkpoint_sha256": sha256(PARENT),
        "parent_update": 100,
        "policy_route": "ONNX_INITIALIZED_NATIVE_LOWER_FINETUNE",
        "training_started": False,
        "formal_training_started": False,
        "box_used": False,
        "force_enabled": False,
        "completed": False,
    }
    try:
        if result["parent_checkpoint_sha256"] != PARENT_SHA:
            raise ValueError("PARENT_CHECKPOINT_SHA_MISMATCH")
        if sha256(ONNX) != ONNX_SHA:
            raise ValueError("OFFICIAL_ONNX_SHA_MISMATCH")
        os.environ.setdefault("PYTHONPATH", f"{REPO / 'scripts'}:{REPO / 'src'}:{FALCON_ROOT}")
        import argparse as _argparse
        from isaaclab.app import AppLauncher

        launcher_parser = _argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(launcher_parser)
        app_args, _ = launcher_parser.parse_known_args([])
        app_args.num_envs = args.num_envs
        app_args.seed = 35
        app_args.headless = True
        app_args.env_spacing = 20
        _simulation_app = AppLauncher(app_args).app

        import cp1_13r_bootstrap as _compat  # noqa: F401
        import hydra
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from falcon_g1.cp1_14_signal_trace import TRACE_CONTRACT_VERSION
        from falcon_g1.cp1_14_native import state_dict_sha256

        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON_ROOT / "humanoidverse/config")):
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
                    f"num_envs={args.num_envs}",
                    "headless=true",
                    f"robot.asset.usd_file={PRIVATE_USD}",
                    "+env.config.cp1_13_phase_a_no_force=true",
                    "+env.config.cp1_13_curriculum_level=0",
                    "+env.config.cp1_14_native_precision=true",
                    "env.config.apply_force_in_physics_step=false",
                    "env.config.random_force_prob=0.0",
                    "env.config.update_apply_force_phase=false",
                    "env.config.locomotion_command_resampling_time=6.0",
                    "+env.config.episode_length_s=20.0",
                    "domain_rand.push_robots=false",
                    "rewards.force_scale_curriculum=false",
                    "checkpoint=null",
                    "algo.config.num_learning_iterations=2",
                    "algo.config.save_interval=1000",
                    "algo.config.num_steps_per_env=128",
                    "algo.config.init_noise_std.lower_body=0.05",
                    "algo.config.init_noise_std.upper_body=0.05",
                ],
            )
        OmegaConf.update(config, "env._target_", "falcon_g1.cp1_14y_native.CP114YSignalTraceTask", force_add=True)
        OmegaConf.update(config, "algo._target_", "falcon_g1.cp1_14y_native.CP114YSignalTracePPO", force_add=True)
        OmegaConf.update(
            config,
            "env.config.cp1_13_precision_reward",
            {"precision_twist": 1.0, "cross_axis": 0.5, "integrated_error": 0.25, "wrong_sign": 0.5, "stand": 1.0},
            force_add=True,
        )
        from humanoidverse.utils.helpers import pre_process_config

        pre_process_config(config)
        resolved_reward_scales = OmegaConf.to_container(config.rewards.reward_scales, resolve=True)
        precision_reward_weights = OmegaConf.to_container(config.env.config.cp1_13_precision_reward, resolve=True)
        os.chdir(FALCON_ROOT)
        OmegaConf.save(config, stage_root / "resolved_config.yaml", resolve=True)
        resolved_payload = OmegaConf.to_container(config, resolve=True)
        atomic_json(stage_root / "resolved_config.json", resolved_payload)

        env = instantiate(config=config.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        algo.setup()
        algo.cp1_14_metrics_path = stage_root / "training_metrics.jsonl"
        parent_payload = torch.load(PARENT, map_location="cpu", weights_only=False)
        parent_actor_steps = [
            int(state["step"].item())
            for state in parent_payload["actor_optimizer_state_dict"]["lower_body"]["state"].values()
        ]
        algo.load(PARENT)
        if int(algo.current_learning_iteration) != 100:
            raise ValueError("PARENT_UPDATE_NOT_100")
        algo.resume_metadata = {
            **dict(parent_payload.get("provenance", {})),
            "route": "ONNX_INITIALIZED_NATIVE_LOWER_FINETUNE",
            "parent_checkpoint": str(PARENT),
            "parent_checkpoint_sha256": PARENT_SHA,
            "parent_update": 100,
            "trace_only": True,
            "promotion_authorized": False,
            "trace_contract_version": TRACE_CONTRACT_VERSION,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        }
        algo.enable_signal_trace(stage_root / "metrics.jsonl")
        result.update({
            "training_started": True,
            "trace_contract_version": TRACE_CONTRACT_VERSION,
            "initial_learning_iteration": int(algo.current_learning_iteration),
            "student_obs_dim": algo.observation_schema.student_lower_dim,
            "teacher_obs_dim": algo.observation_schema.legacy_actor_dim,
            "upper_obs_dim": algo.observation_schema.legacy_actor_dim,
            "optimizer_parent_step_min": min(parent_actor_steps),
            "optimizer_parent_step_max": max(parent_actor_steps),
            "started_at": time.time(),
        })
        algo.learn()
        if int(algo.current_learning_iteration) != 102:
            raise RuntimeError("TRACE_UPDATE_COUNT_MISMATCH")
        summary = algo.signal_trace_summary()
        summary.update({
            "status": "COMPLETE",
            "result_complete": True,
            "parent_checkpoint": str(PARENT),
            "parent_checkpoint_sha256": PARENT_SHA,
            "parent_update": 100,
            "final_update": 102,
            "num_envs": args.num_envs,
            "updates": 2,
            "reward_audit": {
                "resolved_official_reward_scales": resolved_reward_scales,
                "precision_reward_weights": precision_reward_weights,
                "precision_reward_physical_scale": 0.10,
                "axis_error_normalized_before_vector_huber": True,
                "mixed_unit_unscaled_norm": False,
                "reward_source": str(REPO / "src/falcon_g1/cp1_13_precision_reward.py"),
                "reward_source_sha256": sha256(REPO / "src/falcon_g1/cp1_13_precision_reward.py"),
                "reward_component_measurement": "episode_sum_delta_after_single_real_reward_call",
                "reward_recomputed_for_telemetry": False,
            },
            "no_box": True,
            "no_force": True,
            "teacher_lower_sha256": state_dict_sha256(algo.teacher_lower),
            "teacher_upper_sha256": state_dict_sha256(algo.teacher_upper),
            "upper_actor_sha256": state_dict_sha256(algo.actors["upper_body"]),
            "storage_no_live_graph": algo.contract_evidence().get("storage_no_live_graph"),
            "action_delta_finite": all(
                torch.isfinite(torch.tensor(row["teacher_action_mse"]))
                for row in algo._cp114_signal_rows
            ),
            "formal_training_started": False,
            "next_training_authorized": False,
        })
        atomic_json(stage_root / "signal_summary.json", summary)
        final_checkpoint = stage_root / "model_102.pt"
        if not final_checkpoint.is_file():
            raise FileNotFoundError("TRACE_FINAL_CHECKPOINT_MISSING")
        final_payload = torch.load(final_checkpoint, map_location="cpu", weights_only=False)
        if final_payload.get("trace_only") is not True or final_payload.get("promotion_authorized") is not False:
            raise ValueError("TRACE_CHECKPOINT_PROMOTION_CONTRACT_FAILURE")
        result.update({
            "completed": True,
            "result_complete": True,
            "current_learning_iteration": int(algo.current_learning_iteration),
            "signal_summary_path": str(stage_root / "signal_summary.json"),
            "metrics_path": str(stage_root / "metrics.jsonl"),
            "trace_checkpoint": str(final_checkpoint),
            "trace_checkpoint_sha256": sha256(final_checkpoint),
            "trace_checkpoint_promotion_authorized": False,
            "teacher_lower_sha256": state_dict_sha256(algo.teacher_lower),
            "teacher_upper_sha256": state_dict_sha256(algo.teacher_upper),
            "finished_at": time.time(),
        })
    except Exception as exc:
        result.update({
            "completed": False,
            "result_complete": False,
            "error": type(exc).__name__ + ": " + str(exc),
            "traceback": traceback.format_exc(),
            "finished_at": time.time(),
        })
    finally:
        atomic_json(worker_result_path, result)
        os._exit(0 if result.get("completed") else 1)


if __name__ == "__main__":
    raise SystemExit(main())
