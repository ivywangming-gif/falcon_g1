#!/usr/bin/env python3
"""Case-isolated deterministic CP1.13R evaluator; no training and no force."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path

FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--command", required=True, help="vx,vy,wz")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-envs", type=int, default=2)
    ap.add_argument("--duration", type=float, default=3.0)
    args = ap.parse_args()
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    command = [float(x) for x in args.command.split(",")]
    result = {"case": args.case, "command": command, "num_envs": args.num_envs, "duration_s": args.duration, "training_started": False, "checkpoint": args.checkpoint}
    env = None; app = None
    try:
        os.environ.setdefault("PYTHONPATH", str(FALCON_ROOT))
        from isaaclab.app import AppLauncher
        import argparse as _argparse
        x = _argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(x)
        app_args, _ = x.parse_known_args([]); app_args.num_envs=args.num_envs; app_args.seed=35; app_args.headless=True; app_args.env_spacing=20
        app = AppLauncher(app_args).app
        import cp1_13r_bootstrap as _compat  # noqa: F401
        import hydra, torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        OmegaConf.register_new_resolver("len", lambda y: len(y), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON_ROOT / "humanoidverse/config")):
            cfg = hydra.compose(config_name="base", overrides=[
                "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env", "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym",
                "+robot=g1/g1_29dof_waist_fakehand", "+terrain=terrain_locomotion_plane", "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma", "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",
                f"num_envs={args.num_envs}", "headless=true", f"robot.asset.usd_file={PRIVATE_USD}", "+env.config.cp1_13_phase_a_no_force=true", "+env.config.cp1_13_curriculum_level=0",
                "env.config.apply_force_in_physics_step=false", "env.config.random_force_prob=0.0", "env.config.update_apply_force_phase=false", "domain_rand.push_robots=false", "rewards.force_scale_curriculum=false", "checkpoint=null",
            ])
        OmegaConf.update(cfg, "env._target_", "falcon_g1.cp1_13_falcon_backend.CP113PhaseANoForceTask", force_add=True)
        OmegaConf.update(cfg, "algo._target_", "falcon_g1.cp1_13_falcon_backend.CP113FreshPPOMultiActorCritic", force_add=True)
        OmegaConf.update(cfg, "env.config.cp1_13_precision_reward", {"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0}, force_add=True)
        pre_process_config(cfg); os.chdir(FALCON_ROOT)
        env = instantiate(config=cfg.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=cfg.algo, log_dir=None); algo.setup(); algo.load(args.checkpoint)
        env.set_is_evaluating(command=command)
        obs = {k:v.to("cuda:0") for k,v in env.reset_all().items()}
        steps = int(round(args.duration / env.dt)); warmup = int(round(0.75 / env.dt))
        errors=[]; actuals=[]; terminations=0; force_max=0.0
        with torch.inference_mode():
            for step in range(steps):
                env.commands[:, :3] = torch.tensor(command, device="cuda:0").view(1,3)
                action_dict = algo.act_inference(obs)
                actions = torch.cat([action_dict["lower_body"], action_dict["upper_body"]], dim=1)
                obs, _, dones, _ = env.step({"actions": actions})
                obs = {k:v.to("cuda:0") for k,v in obs.items()}
                env.commands[:, :3] = torch.tensor(command, device="cuda:0").view(1,3)
                actual = torch.cat([env.base_lin_vel[:,0:2], env.base_ang_vel[:,2:3]], dim=1)
                err = actual - torch.tensor(command, device="cuda:0").view(1,3)
                if step >= warmup: errors.append(err.detach().cpu()); actuals.append(actual.detach().cpu())
                terminations += int(dones.sum().item())
                force_max=max(force_max,float(torch.cat([env.left_ee_apply_force,env.right_ee_apply_force,env.apply_force_tensor.flatten(1)],1).abs().max().item()))
        e=torch.cat(errors); a=torch.cat(actuals)
        result.update({"status":"PASS", "steps":steps, "steady_steps":max(0,steps-warmup), "actual_mean":a.mean(0).tolist(), "command_error_rmse":torch.sqrt(torch.mean(e.square(),0)).tolist(), "command_error_norm":float(torch.linalg.vector_norm(e,dim=1).mean().item()), "termination_events":terminations, "force_max_abs":force_max, "finite":bool(torch.isfinite(e).all().item())})
    except Exception as exc:
        result.update({"status":"FAIL", "error":type(exc).__name__+": "+str(exc), "traceback":traceback.format_exc()})
    finally:
        output.write_text(json.dumps(result, indent=2)+"\n")
        # Process exit after result write releases the isolated Kit/GPU context.
        os._exit(0 if result.get("status")=="PASS" else 1)
    return 0 if result.get("status")=="PASS" else 1
if __name__=="__main__": raise SystemExit(main())
