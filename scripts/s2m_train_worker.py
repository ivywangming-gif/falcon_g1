#!/usr/bin/env python3
"""S2M 12/17 fixed-upper Push-FALCON worker.

Modes are intentionally separate so a one-env contract and the 64-env smoke
never share a simulator process with the 512-env pilot.  This worker only
loads the recovered official lower actor; S2J/S2K/S2L checkpoints are rejected
by construction (there is no resume argument).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ART = Path("/root/autodl-tmp/robotics/runs/stage_a_falcon_onnx_bootstrap_and_isaaclab_finetune_20260809_074657/artifacts")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
LOWER_ARTIFACT = ART / "lower_actor_recovered.pt"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def clean(value):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
    except Exception:
        pass
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def build_config(num_envs: int, iterations: int):
    import hydra
    from omegaconf import OmegaConf, open_dict
    from humanoidverse.utils.helpers import pre_process_config

    try:
        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
    except TypeError:
        pass
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON / "humanoidverse/config")):
        cfg = hydra.compose(config_name="base", overrides=[
            "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env",
            "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym",
            "+robot=g1/g1_29dof_waist_fakehand", "+terrain=terrain_locomotion_plane",
            "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
            "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",
            f"num_envs={int(num_envs)}", "headless=true", f"robot.asset.usd_file={USD}",
        ])

    from stage_a_isaaclab_train_worker import load_postures
    load_postures()  # registers the upstream IsaacLab compatibility shims
    OmegaConf.update(cfg, "env._target_", "falcon_g1.s2m_backend.S2MFixedPushTask", force_add=True)
    OmegaConf.update(cfg, "algo._target_", "falcon_g1.s2m_backend.S2MFixedUpperPPO", force_add=True)

    # robot/rewards/obs under env.config are `${robot}`, `${rewards}`,
    # `${obs}` interpolations.  Mutating those nested paths replaces the
    # interpolation node and silently drops the complete source config.  Edit
    # the top-level source nodes while they are still intact.
    robot = cfg.robot
    official_names = [str(x) for x in robot.dof_names]
    lower_names = official_names[:12]
    upper_names = official_names[12:29]
    with open_dict(robot):
        robot.lower_body_actions_dim = 12
        robot.upper_body_actions_dim = 17
        robot.actions_dim = 29
        robot.body_keys = ["lower_body", "upper_body"]
        robot.lower_dof_names = lower_names
        robot.upper_dof_names = upper_names
        # Keep the runtime names and all auxiliary named lists explicit; old
        # waist entries are not part of the lower branch anymore.
        robot.policy_obs_dim = 621
        robot.critic_obs_dim = 621

    # Fixed upper reference and deterministic command contract.
    for key, value in {
        "apply_force_in_physics_step": False,
        "random_force_prob": 0.0,
        "max_force_estimation": False,
        "update_apply_force_phase": False,
        "residual_upper_body_action": True,
        "fix_upper_body_prob": 0.0,
        "resample_motion_when_training": False,
    }.items():
        OmegaConf.update(cfg, f"env.config.{key}", value, force_add=True)
    with open_dict(cfg.rewards):
        cfg.rewards.fix_upper_body = True
    OmegaConf.update(cfg, "env.config.termination.terminate_when_motion_end", False, force_add=True)
    OmegaConf.update(cfg, "env.config.termination.terminate_when_low_upper_dof_tracking", False, force_add=True)

    # No external force/domain randomization in M1; locomotion/stability reward
    # formulas remain the official ones.  The only added term is weak and
    # shared through the lower reward buffer.
    OmegaConf.update(cfg, "domain_rand.push_robots", False, force_add=True)
    for name in ("randomize_pd_gain", "randomize_friction", "randomize_link_mass", "randomize_base_mass", "randomize_base_com", "randomize_torque_rfi", "randomize_rfi_lim", "randomize_ctrl_delay"):
        OmegaConf.update(cfg, f"domain_rand.{name}", False, force_add=True)
    rewards = cfg.rewards
    with open_dict(rewards):
        rewards.force_scale_curriculum = False
        rewards.command_height_scale_curriculum = False
        rewards.upper_body_motion_scale_curriculum = False
        rewards.only_positive_rewards = False
    with open_dict(rewards.reward_scales):
        rewards.reward_scales["s2m_palm_geometry"] = 0.15
    lower_group = list(rewards.reward_groups.lower_body)
    if "s2m_palm_geometry" not in lower_group:
        lower_group.append("s2m_palm_geometry")
    with open_dict(rewards.reward_groups):
        rewards.reward_groups.lower_body = lower_group

    # Official PPO recipe as the starting point; only the new lower branch is
    # trainable.  The fixed upper branch's actor LR is recorded as zero.
    OmegaConf.update(cfg, "algo.config.num_learning_iterations", int(iterations), force_add=True)
    OmegaConf.update(cfg, "algo.config.num_steps_per_env", 24, force_add=True)
    OmegaConf.update(cfg, "algo.config.num_learning_epochs", 5, force_add=True)
    OmegaConf.update(cfg, "algo.config.num_mini_batches", 4, force_add=True)
    OmegaConf.update(cfg, "algo.config.actor_learning_rate", 1.0e-5, force_add=True)
    OmegaConf.update(cfg, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    OmegaConf.update(cfg, "algo.config.schedule", "fixed", force_add=True)
    OmegaConf.update(cfg, "algo.config.desired_kl", None, force_add=True)
    OmegaConf.update(cfg, "algo.config.init_at_random_ep_len", False, force_add=True)
    OmegaConf.update(cfg, "algo.config.save_interval", 10000000, force_add=True)

    pre_process_config(cfg)
    # The physical task manually builds a 575-D legacy history plus 46 explicit
    # 12/17 task fields, so override the parser's derived dimension (which sees
    # the stock YAML field list) after validation.
    with open_dict(cfg.robot):
        cfg.robot.algo_obs_dim_dict = {"actor_obs": 621, "critic_obs": 621}
    with open_dict(cfg.obs):
        cfg.obs.history_length = {"actor_obs": 1, "critic_obs": 1}
    return cfg


def actor_payload(path: Path):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("official_onnx_sha256") != ONNX_SHA or payload.get("body_key") != "lower_body" or int(payload.get("action_dim", -1)) != 15:
        raise RuntimeError("S2M_OFFICIAL_LOWER_PAYLOAD_CONTRACT_FAIL")
    if int(payload.get("actor_observation_dim", -1)) != 575 or payload.get("critic_present") or payload.get("optimizer_present"):
        raise RuntimeError("S2M_OFFICIAL_LOWER_PAYLOAD_NOT_CLEAN")
    return payload


def save_checkpoint(algo, root: Path, label: str, metadata: dict):
    path = root / "checkpoints" / f"{label}_iter{int(algo.current_learning_iteration):04d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    algo.save(str(path), infos={"provenance": "S2M_OFFICIAL_LOWER_WARMSTART_FIXED_UPPER"})
    side = dict(metadata)
    side.update({"checkpoint": str(path), "saved_unix_s": time.time()})
    dump(path.with_suffix(path.suffix + ".json"), side)
    return side


def run_continuous_canary(env, algo, seconds: float = 3.0):
    import torch
    obs = env.reset_all()
    steps = max(1, int(round(seconds / float(env.dt))))
    done = False
    step_index = -1
    for step_index in range(steps):
        with torch.no_grad():
            action = algo.act_inference(obs["actor_obs"])
        obs, _reward, dones, _extras = env.step({"actions": action})
        if bool(dones.any().item()):
            done = True
            break
    metrics = env.s2m_canary_metrics()
    metrics.update({"steps": int(step_index + 1), "fall": bool(done or metrics.get("fall_events", 0) > 0)})
    metrics["pass"] = bool(
        not metrics["fall"]
        and 0.24 <= metrics["root_vx_last_window_mps"] <= 0.36
        and metrics["palm_position_error_m"] <= 0.05
        and metrics["palm_normal_error_deg"] <= 15.0
    )
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("contract", "smoke", "train"), required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = args.run_root.resolve()
    stage = root / "training" / args.label
    stage.mkdir(parents=True, exist_ok=True)
    result = {"status": "FAIL", "mode": args.mode, "label": args.label, "num_envs": args.num_envs, "training_started": False}
    app = env = algo = None
    try:
        import torch
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
        from isaaclab.app import AppLauncher
        parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(parser)
        app_args, _ = parser.parse_known_args([])
        app_args.num_envs = int(args.num_envs)
        app_args.headless = True
        app_args.seed = int(args.seed)
        app = AppLauncher(app_args).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        cfg = build_config(args.num_envs, args.iterations)
        OmegaConf.save(cfg, stage / "resolved_config.yaml", resolve=True)
        os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=cfg.algo, log_dir=str(stage))
        algo.setup()
        payload = actor_payload(LOWER_ARTIFACT)
        warm = algo.load_official_lower(payload, LOWER_ARTIFACT)
        contract = env.s2m_contract_snapshot()
        if contract["status"] != "PASS":
            raise RuntimeError("S2M_MAPPING_CONTRACT_FAIL")
        dump(stage / "mapping_contract.json", contract)
        dump(stage / "warmstart_contract.json", warm)
        if args.mode == "contract":
            obs = env.reset_all()
            zero12 = torch.zeros(args.num_envs, 12, device=env.device)
            full = env.compose_full_action(zero12) if hasattr(env, "compose_full_action") else torch.cat((zero12, torch.zeros(args.num_envs, 17, device=env.device)), dim=-1)
            if tuple(full.shape) != (args.num_envs, 29) or float(full[:, 12:].abs().max().item()) > 1.0e-7:
                raise RuntimeError("S2M_ACTION_COMPOSITION_CONTRACT_FAIL")
            result.update({"status": "PASS", "contract": contract, "warmstart": warm, "obs_shape": {k: list(v.shape) for k, v in obs.items()}, "training_started": False})
            dump(stage / "worker_result.json", result)
            print(json.dumps(clean(result), indent=2), flush=True)
            return 0

        # Zero-training lower probe is included in the smoke artifact: the
        # explicit warm-start network must match old lower rows 0:11 on zero
        # task columns, already checked by build_warmstarted_lower.
        algo.set_actor_branch_updates_enabled(True, False)
        metadata = {
            "provenance": "S2M_OFFICIAL_LOWER_WARMSTART_FIXED_UPPER",
            "official_onnx_sha256": ONNX_SHA,
            "falcon_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
            "lower_actor_source": str(LOWER_ARTIFACT),
            "lower_action_dim": 12,
            "fixed_upper_target_dim": 17,
            "fixed_upper_target": contract["fixed_upper_target"],
            "action_composition": "official 12 leg actor + 17 zero upper residual -> named reorder -> 29D PD",
            "command": [0.3, 0.0, 0.0],
            "walking_flag": 1,
            "box": False,
            "contact": False,
            "force": False,
            "lower_actor_lr": 1.0e-5,
            "upper_actor_lr": 0.0,
            "critic_lr": 1.0e-4,
            "ppo": {"rollout_steps": 24, "epochs": 5, "minibatches": 4},
            "weak_palm_reward_scale": 0.15,
            "observation_dim": 621,
        }
        if args.mode == "smoke":
            before = {name: p.detach().clone() for name, p in algo.actors["lower_body"].named_parameters()}
            complete = algo.learn_bounded(args.iterations, time.time() + 3600.0)
            stats = list(algo.stage_a_iteration_stats[-args.iterations:])
            finite = bool(stats) and all(all(bool(v) for v in item.get("finite", {}).values()) for item in stats)
            changed = any(float((p.detach() - before[name]).abs().max().item()) > 0.0 for name, p in algo.actors["lower_body"].named_parameters())
            result.update({"status": "PASS" if complete and len(stats) == args.iterations and finite and changed else "FAIL", "training_started": False,
                           "smoke": {"updates_completed": len(stats), "complete": bool(complete), "finite": finite, "lower_changed": changed, "stats": stats}})
            dump(stage / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
            if result["status"] == "PASS":
                result["checkpoint"] = save_checkpoint(algo, root, args.label, metadata)
        else:
            # u0 continuous canary, then up to 20 updates.  A callback saves
            # every five updates and records the canary without changing the
            # fixed upper/reference distribution.
            result["training_started"] = True
            result["canaries"] = {"u0": run_continuous_canary(env, algo)}
            records = {}
            def callback(iteration, stat):
                if int(iteration) % 5 == 0:
                    records[f"u{int(iteration)}"] = {
                        "canary": env.s2m_canary_metrics(),
                        "loss": stat.get("loss", {}),
                        "grad_norm": stat.get("grad_norm", {}),
                    }
                    save_checkpoint(algo, root, args.label, metadata | {"iteration": int(iteration), "canary": records[f"u{int(iteration)}"]["canary"]})
            # Reset once after u0 so learn_bounded starts from a clean episode.
            algo._stage_a_obs_dict = None
            algo.learn_bounded(args.iterations, time.time() + 3600.0, on_iteration=callback)
            result["canaries"].update(records)
            result["iterations_completed"] = int(algo.current_learning_iteration)
            result["checkpoint"] = save_checkpoint(algo, root, args.label, metadata | {"iteration": int(algo.current_learning_iteration)})
            result["status"] = "PASS" if int(algo.current_learning_iteration) >= args.iterations else "FAIL"
            dump(stage / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats, "canaries": result["canaries"]})
        dump(stage / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result.get("status") == "PASS" else 1
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        dump(stage / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        return 1
    finally:
        try:
            if app is not None:
                app.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
