#!/usr/bin/env python3
"""Personal CP1.13R fresh-FALCON worker; no checkpoint except explicit resume."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path


FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    run_root = Path(args.run_root)
    stage_root = run_root / args.stage
    stage_root.mkdir(parents=True, exist_ok=True)
    result = {"stage": args.stage, "num_envs": args.num_envs, "updates": args.updates, "training_started": False, "checkpoint_loaded": False}
    env = None
    simulation_app = None
    try:
        os.environ.setdefault("PYTHONPATH", str(FALCON_ROOT))
        import argparse as _argparse
        from isaaclab.app import AppLauncher
        app_parser = _argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(app_parser)
        app_args, _ = app_parser.parse_known_args([])
        app_args.num_envs = args.num_envs
        app_args.seed = 35
        app_args.headless = True
        app_args.env_spacing = 20
        simulation_app = AppLauncher(app_args).app
        # Re-bind legacy FALCON aliases after IsaacSim owns omni.
        import cp1_13r_bootstrap as _compat  # noqa: F401
        import hydra
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        OmegaConf.register_new_resolver("len", lambda x: len(x), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON_ROOT / "humanoidverse/config")):
            config = hydra.compose(config_name="base", overrides=[
                "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env",
                "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym",
                "+robot=g1/g1_29dof_waist_fakehand", "+terrain=terrain_locomotion_plane",
                "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
                "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",
                f"num_envs={args.num_envs}", "headless=true",
                f"robot.asset.usd_file={PRIVATE_USD}",
                "+env.config.cp1_13_phase_a_no_force=true",
                "+env.config.cp1_13_curriculum_level=0",
                "env.config.apply_force_in_physics_step=false", "env.config.random_force_prob=0.0",
                "env.config.update_apply_force_phase=false", "env.config.locomotion_command_resampling_time=3.0",
                "domain_rand.push_robots=false", "rewards.force_scale_curriculum=false", "checkpoint=null",
                f"algo.config.num_learning_iterations={args.updates}", "algo.config.save_interval=50",
            ])
        OmegaConf.update(config, "env._target_", "falcon_g1.cp1_13_falcon_backend.CP113PhaseANoForceTask", force_add=True)
        OmegaConf.update(config, "env.config.cp1_13_precision_reward", {"precision_twist": 1.0, "cross_axis": 0.5, "integrated_error": 0.25, "wrong_sign": 0.5, "stand": 1.0}, force_add=True)
        OmegaConf.update(config, "algo._target_", "falcon_g1.cp1_13_falcon_backend.CP113FreshPPOMultiActorCritic", force_add=True)
        pre_process_config(config)
        os.chdir(FALCON_ROOT)
        OmegaConf.save(config, stage_root / "resolved_config.yaml", resolve=True)
        (stage_root / "resolved_config_sha256.txt").write_text(__import__("hashlib").sha256((stage_root / "resolved_config.yaml").read_bytes()).hexdigest() + "\n")
        env = instantiate(config=config.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(stage_root))
        algo.setup()
        if args.checkpoint:
            algo.load(args.checkpoint)
            result["checkpoint_loaded"] = True
        result["training_started"] = True
        result["actor_parameter_counts"] = {k: sum(p.numel() for p in a.parameters()) for k, a in algo.actors.items()}
        result["actor_keys"] = list(algo.actors)
        result["action_dims"] = {k: int(v) for k, v in algo.num_act.items()}
        result["started_at"] = time.time()
        algo.learn()
        result["completed"] = True
        result["current_learning_iteration"] = int(algo.current_learning_iteration)
        result["checkpoint_candidates"] = sorted(str(p) for p in stage_root.glob("model_*.pt"))
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
        result["traceback"] = traceback.format_exc()
        result["completed"] = False
    finally:
        # Write before Kit shutdown, which may terminate Python control flow.
        (stage_root / "worker_result.json").write_text(json.dumps(result, indent=2) + "\n")
        # Process exit after result write releases the isolated Kit/GPU context.
        # Kit close is unreliable with the legacy namespace adapter; process
        # exit after sim.stop releases the isolated GPU context.
        os._exit(0 if result.get("completed") else 1)
    return 0 if result.get("completed") else 1

if __name__ == "__main__":
    raise SystemExit(main())
