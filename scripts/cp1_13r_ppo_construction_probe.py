"""No-training CP1.13R task/PPO construction probe."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import instantiate
from omegaconf import OmegaConf

FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")
REPORT = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/reports/cp1_13r/ppo_construction_probe.json")


def main() -> int:
    os.environ.setdefault("PYTHONPATH", str(FALCON_ROOT))
    OmegaConf.register_new_resolver("len", lambda x: len(x), replace=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=1)
    args, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args

    from isaaclab.app import AppLauncher

    app_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(app_parser)
    app_args, _ = app_parser.parse_known_args([])
    app_args.num_envs = args.num_envs
    app_args.seed = 35
    app_args.headless = True
    app_args.env_spacing = 20
    app_launcher = AppLauncher(app_args)
    simulation_app = app_launcher.app

    # IsaacSim must own omni during startup; inject FALCON aliases afterwards.
    import cp1_13r_bootstrap  # noqa: F401

    result = {"ppo_constructed": False, "training_started": False, "num_envs": args.num_envs}
    env = None
    try:
        from humanoidverse.utils.helpers import pre_process_config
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
                    "env._target_=falcon_g1.cp1_13_falcon_backend.CP113PhaseANoForceTask",
                    "+env.config.cp1_13_phase_a_no_force=true",
                    "env.config.apply_force_in_physics_step=false",
                    "env.config.random_force_prob=0.0",
                    "env.config.update_apply_force_phase=false",
                    "rewards.force_scale_curriculum=false",
                    "checkpoint=null",
                ],
            )
        OmegaConf.update(config, "env._target_", "falcon_g1.cp1_13_falcon_backend.CP113PhaseANoForceTask", force_add=True)
        OmegaConf.update(config, "algo._target_", "falcon_g1.cp1_13_falcon_backend.CP113FreshPPOMultiActorCritic", force_add=True)
        OmegaConf.update(config, "env.config.cp1_13_phase_a_no_force", True, force_add=True)
        OmegaConf.update(config, "env.config.cp1_13_curriculum_level", 0, force_add=True)
        OmegaConf.update(config, "env.config.cp1_13_precision_reward", {"precision_twist": 1.0, "cross_axis": 0.5, "integrated_error": 0.25, "wrong_sign": 0.5, "stand": 1.0}, force_add=True)
        OmegaConf.update(config, "env.config.locomotion_command_resampling_time", 3.0, force_add=True)
        OmegaConf.update(config, "domain_rand.push_robots", False, force_add=True)
        result["env_target"] = str(config.env._target_)
        result["phase_a_flag"] = bool(config.env.config.get("cp1_13_phase_a_no_force", False))
        pre_process_config(config)
        os.chdir(FALCON_ROOT)
        result["actor_obs_dim"] = int(config.robot.algo_obs_dim_dict.actor_obs)
        result["critic_obs_dim"] = int(config.robot.algo_obs_dim_dict.critic_obs)
        result["resolved"] = True
        device = "cuda:0"
        env = instantiate(config=config.env, device=device)
        result.update({"task_constructed": True, "num_dofs": int(env.num_dofs), "num_bodies": int(len(env.body_names))})
        algo = instantiate(device=device, env=env, config=config.algo, log_dir=None)
        algo.setup()
        obs = env.reset_all()
        obs = {k: v.to(device) for k, v in obs.items()}
        with __import__("torch").inference_mode():
            actions = algo._multi_actor_critic_rollout_step(obs)
            getter_a = env._get_obs_base_ang_vel().clone()
            getter_b = env._get_obs_base_ang_vel().clone()
            obs_before = env.obs_buf_dict["actor_obs"].clone()
            step_actions = __import__("torch").cat([actions["lower_body"], actions["upper_body"]], dim=1)
            next_obs, rewards, dones, infos = env.step({"actions": step_actions})
            next_actor_obs = next_obs["actor_obs"].clone()
            next_obs_finite = bool(all(__import__("torch").isfinite(v).all().item() for v in next_obs.values()))
            env.reset_envs_idx(__import__("torch").tensor([0], device=device))
            partial_obs, _, _, _ = env.step({"actions": __import__("torch").zeros_like(step_actions)})
        history_shift = obs_before[:, 115:] - next_actor_obs[:, :460]
        all_force = __import__("torch").cat([env.left_ee_apply_force, env.right_ee_apply_force, env.apply_force_tensor.flatten(1)], dim=1)
        result.update({"ppo_constructed": True, "actor_keys": list(algo.actors), "action_dims": {k: int(v) for k, v in algo.num_act.items()}, "obs_shapes": {k: list(v.shape) for k, v in obs.items()}, "action_shapes": {k: list(v.shape) for k, v in actions.items()}, "lower_input_dim": int(algo.actors["lower_body"].actor.input_dim), "upper_input_dim": int(algo.actors["upper_body"].actor.input_dim), "getter_idempotent": bool(__import__("torch").equal(getter_a, getter_b)), "history_one_step_max_abs_error": float(history_shift.abs().max().item()), "history_one_step_exact": bool(__import__("torch").allclose(history_shift, __import__("torch").zeros_like(history_shift), atol=0.0, rtol=0.0)), "force_max_abs": float(all_force.abs().max().item()), "joint_action_finite": bool(__import__("torch").isfinite(step_actions).all().item()), "next_obs_finite": next_obs_finite, "partial_reset_finite": bool(all(__import__("torch").isfinite(v).all().item() for v in partial_obs.values())), "partial_reset_done": True})
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
        result["traceback"] = traceback.format_exc()
    finally:
        # Persist the result before closing IsaacSim; SimulationApp.close may
        # terminate Kit extensions before Python regains control.
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        try:
            if env is not None and getattr(env, "simulator", None) is not None:
                env.simulator.sim.stop()
        except Exception:
            pass
        try:
            from isaaclab.sim import SimulationContext
            SimulationContext.clear_instance()
        except Exception:
            pass
        try:
            simulation_app.close()
        except Exception:
            pass
    return 0 if result.get("ppo_constructed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
